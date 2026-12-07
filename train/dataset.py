"""Sharded dataset index, hard-negative mining, and contrastive batch sampler."""

from __future__ import annotations

import collections
import json
import mmap
import random
import re
import struct
import threading
import zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from train.features_aug import (
    CLIP_SAMPLES,
    WaveformAugmentor,
    align_and_pad_clip,
    align_and_pad_stereo,
    random_onset_crop_stereo,
)

_REAL_SHARD_RE = re.compile(r"^shard_(\d+)\.json$")
_MUT_SHARD_RE = re.compile(r"^shard_mut_(\d+)\.json$")


def _mmap_uncompressed_npz(
    npz_path: Path,
    load_side: bool,
) -> tuple[mmap.mmap | None, np.ndarray, np.ndarray | None, np.ndarray]:
    """Zero-copy mmap reader for uncompressed (ZIP_STORED) .npz shard files."""
    with zipfile.ZipFile(npz_path, "r") as zf:
        infos = {zi.filename: zi for zi in zf.infolist()}
        need = ["audio_flat.npy", "offsets.npy"]
        has_side = load_side and "side_flat.npy" in infos
        if has_side:
            need.append("side_flat.npy")
        if not all(m in infos and infos[m].compress_type == zipfile.ZIP_STORED for m in need):
            with np.load(npz_path, allow_pickle=False) as d:
                flat = np.asarray(d["audio_flat"], dtype=np.float16)
                side_flat = np.asarray(d["side_flat"], dtype=np.float16) if (load_side and "side_flat" in d.files) else None
                offs = np.asarray(d["offsets"], dtype=np.int64)
            return None, flat, side_flat, offs

    parsed: dict[str, tuple[tuple[int, ...], bool, np.dtype[Any], int]] = {}
    with open(npz_path, "rb") as f:
        for member in need:
            zi = infos[member]
            f.seek(zi.header_offset)
            lh = f.read(30)
            if len(lh) < 30 or lh[:4] != b"PK\x03\x04":
                raise ValueError(f"Invalid ZIP local header for {member} in {npz_path}")
            fn_len, ex_len = struct.unpack("<HH", lh[26:30])
            f.seek(zi.header_offset + 30 + fn_len + ex_len)
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(f)
            else:
                shape, fortran_order, dtype = np.lib.format._read_array_header(f, version)
            parsed[member] = (tuple(shape), bool(fortran_order), dtype, f.tell())

        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def _view(name: str) -> np.ndarray:
        shape, fortran_order, dtype, off = parsed[name]
        return np.ndarray(shape, dtype=dtype, buffer=mm, offset=off, order="F" if fortran_order else "C")

    flat = _view("audio_flat.npy")
    side_flat = _view("side_flat.npy") if has_side else None
    offs = np.array(_view("offsets.npy"), dtype=np.int64, copy=True)
    return mm, flat, side_flat, offs


class ShardAudioIndex:
    """Reads completed shard_*.json / shard_*.npz pairs safely (ignoring *.tmp)."""

    def __init__(
        self,
        dataset_dir: Path,
        splits: set[str],
        sources: set[str] | None = None,
        max_shards: int | None = None,
        max_views_per_preset: int | None = None,
        preload_ram: bool = True,
        load_side: bool = False,
        include_tweak_views: bool = True,
        tweak_drop_ids_path: Path | None = None,
        mut_groups: set[str] | None = None,
        pilot_max_presets: int | None = None,
        pilot_seed: int = 42,
        max_cached_shards: int = 32,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.preload_ram = bool(preload_ram)
        self.load_side = bool(load_side)
        self._shard_paths: list[Path] = []
        self._shard_cache: collections.OrderedDict[int, tuple[np.ndarray, np.ndarray | None, np.ndarray]] = (
            collections.OrderedDict()
        )
        self._mmaps: list[mmap.mmap] = []
        self._mmap_shards: dict[int, tuple[np.ndarray, np.ndarray | None, np.ndarray]] = {}
        self._cache_lock = threading.RLock()
        self._max_cached_shards = max(4, int(max_cached_shards))

        self.views: list[dict[str, Any]] = []
        self._clips: list[np.ndarray] = []
        self._sides: list[np.ndarray | None] = []
        self.presets: list[dict[str, Any]] = []
        self.preset_id_to_idx: dict[str, int] = {}
        self.path_to_preset_idx: dict[str, int] = {}

        tweak_drop_ids: set[str] = set()
        if tweak_drop_ids_path is not None and tweak_drop_ids_path.is_file():
            try:
                td = json.loads(tweak_drop_ids_path.read_text(encoding="utf-8"))
                tweak_drop_ids = {str(x) for x in td.get("dropped_preset_ids", [])}
            except Exception:
                tweak_drop_ids = set()

        all_json = sorted(self.dataset_dir.glob("shard_*.json"))
        real_jsons = [jp for jp in all_json if _REAL_SHARD_RE.match(jp.name)]
        if max_shards is not None:
            real_jsons = real_jsons[:max_shards]
        mut_jsons = [jp for jp in all_json if _MUT_SHARD_RE.match(jp.name)] if mut_groups else []
        shard_jsons = real_jsons + mut_jsons

        # Pass 1: read lightweight JSON metadata so stratified pilots & filtering avoid loading unused shards
        raw_by_preset: dict[str, list[tuple[int, int, dict[str, Any]]]] = collections.defaultdict(list)
        shard_meta_cache: list[tuple[int, Path, bool]] = []  # (shard_idx, npz_p, is_mut)

        for jp in shard_jsons:
            npz_p = jp.with_suffix(".npz")
            if not npz_p.is_file():
                continue
            try:
                rows = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue

            is_mut = bool(_MUT_SHARD_RE.match(jp.name))
            shard_idx = len(self._shard_paths)
            self._shard_paths.append(npz_p)
            shard_meta_cache.append((shard_idx, npz_p, is_mut))

            for k, row in enumerate(rows):
                sp = str(row.get("split", ""))
                src = str(row.get("source", ""))
                if sp not in splits:
                    continue
                if sources is not None and src not in sources:
                    continue
                if is_mut and mut_groups is not None:
                    if str(row.get("mut_group", "")) not in mut_groups:
                        continue
                pid = str(row["preset_id"])
                if int(row.get("tweak", 0)) == 1:
                    if not include_tweak_views or pid in tweak_drop_ids:
                        continue
                raw_by_preset[pid].append((shard_idx, k, row))

        # Keep presets with >= 2 surviving views and apply max_views_per_preset
        eligible_by_preset: dict[str, list[tuple[int, int, dict[str, Any]]]] = {}
        for pid, items in raw_by_preset.items():
            if max_views_per_preset is not None and len(items) > max_views_per_preset:
                items = items[:max_views_per_preset]
            if len(items) >= 2:
                eligible_by_preset[pid] = items

        # Stratified pilot subsampling across (domain, synth) over real presets first so
        # adding mutants never evicts real presets from the pilot comparison baseline.
        real_eligible = {
            pid: items for pid, items in eligible_by_preset.items() if str(items[0][2].get("source", "")) == "real"
        }
        mut_eligible = {
            pid: items for pid, items in eligible_by_preset.items() if str(items[0][2].get("source", "")) != "real"
        }

        kept_pids: list[str]
        if pilot_max_presets is not None and pilot_max_presets > 0 and len(real_eligible) > pilot_max_presets:
            prng = random.Random(pilot_seed)
            buckets: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
            for pid, items in real_eligible.items():
                first = items[0][2]
                buckets[(str(first.get("domain", "core")), str(first.get("synth", "serum1")))].append(pid)
            for lst in buckets.values():
                lst.sort()
                prng.shuffle(lst)
            bkeys = sorted(buckets.keys())
            picked: list[str] = []
            while len(picked) < pilot_max_presets and any(buckets[bk] for bk in bkeys):
                for bk in bkeys:
                    if buckets[bk] and len(picked) < pilot_max_presets:
                        picked.append(buckets[bk].pop())

            if mut_eligible:
                pilot_frac = pilot_max_presets / float(len(real_eligible))
                n_mut_keep = max(1, int(round(len(mut_eligible) * pilot_frac)))
                m_rng = random.Random(pilot_seed + 1337)
                m_buckets: dict[str, list[str]] = collections.defaultdict(list)
                for pid, items in mut_eligible.items():
                    m_buckets[str(items[0][2].get("mut_group", "other"))].append(pid)
                for lst in m_buckets.values():
                    lst.sort()
                    m_rng.shuffle(lst)
                m_keys = sorted(m_buckets.keys())
                m_picked: list[str] = []
                while len(m_picked) < n_mut_keep and any(m_buckets[mk] for mk in m_keys):
                    for mk in m_keys:
                        if m_buckets[mk] and len(m_picked) < n_mut_keep:
                            m_picked.append(m_buckets[mk].pop())
                picked.extend(m_picked)

            kept_pids = picked
        else:
            kept_pids = list(eligible_by_preset.keys())

        kept_pid_set = set(kept_pids)
        needed_views_by_shard: dict[int, list[tuple[str, int, dict[str, Any]]]] = collections.defaultdict(list)
        for pid in kept_pids:
            for shard_idx, k, row in eligible_by_preset[pid]:
                needed_views_by_shard[shard_idx].append((pid, k, row))

        # Pass 2: load audio clips / offsets only for needed shards
        by_preset_global: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
        raw_clips_per_view: list[tuple[int, int, int, int]] = []

        for shard_idx, npz_p, _ in shard_meta_cache:
            entries = needed_views_by_shard.get(shard_idx)
            if not entries:
                continue
            with np.load(npz_p, allow_pickle=False) as d:
                offs = np.asarray(d["offsets"], dtype=np.int64)
                flat: np.ndarray | None = np.asarray(d["audio_flat"], dtype=np.float16) if self.preload_ram else None
                side_flat: np.ndarray | None = None
                if self.preload_ram and self.load_side and "side_flat" in d.files:
                    side_flat = np.asarray(d["side_flat"], dtype=np.float16)

            for pid, k, row in entries:
                if pid not in kept_pid_set:
                    continue
                v_global_idx = len(self.views)
                self.views.append(row)
                s0, s1 = int(offs[k]), int(offs[k + 1])
                if self.preload_ram and flat is not None:
                    self._clips.append(flat[s0:s1].copy())
                    if self.load_side:
                        self._sides.append(side_flat[s0:s1].copy() if side_flat is not None else None)
                else:
                    raw_clips_per_view.append((shard_idx, k, s0, s1))
                by_preset_global[pid].append((v_global_idx, row))

        self._lazy_loc = raw_clips_per_view

        for pid in kept_pids:
            items = by_preset_global.get(pid, [])
            if len(items) < 2:
                continue
            p_idx = len(self.presets)
            first = items[0][1]
            view_indices = [vi for vi, _ in items]
            rep_pair = [vi for vi, r in items if int(r.get("repeat_group", -1)) == 0]
            single_idxs = [vi for vi, r in items if str(r.get("view_type", "single")) == "single"]
            tweak_idxs = [vi for vi, r in items if int(r.get("tweak", 0)) == 1 or str(r.get("view_type", "")) == "tweak"]
            chord_idxs = [vi for vi, r in items if str(r.get("view_type", "")) == "chord"]
            phrase_idxs = [vi for vi, r in items if str(r.get("view_type", "")) == "phrase"]
            gid = int(first.get("group_id", -1))
            eff_group = gid if gid >= 0 else -(p_idx + 1)

            rec = {
                "preset_idx": p_idx,
                "preset_id": pid,
                "source": str(first["source"]),
                "split": str(first["split"]),
                "domain": str(first.get("domain", "core")),
                "pack_id": str(first["pack_id"]),
                "synth": str(first["synth"]),
                "category": str(first.get("category", "other")),
                "is_bass": bool(first.get("is_bass", False)),
                "is_arp": bool(first.get("is_arp", False)),
                "is_mono": bool(first.get("is_mono", first.get("is_bass", False))),
                "s2_tags": list(first.get("s2_tags", [])),
                "base_preset_path": str(first.get("base_preset_path", "")),
                "group_id": eff_group,
                "view_indices": view_indices,
                "repeat_pair": rep_pair[:2] if len(rep_pair) >= 2 else [],
                "single_indices": single_idxs,
                "tweak_indices": tweak_idxs,
                "chord_indices": chord_idxs,
                "phrase_indices": phrase_idxs,
                "view_notes": {vi: int(r.get("note", 60)) for vi, r in items},
            }
            self.presets.append(rec)
            self.preset_id_to_idx[pid] = p_idx
            if rec["source"] == "real" and rec["base_preset_path"]:
                self.path_to_preset_idx[rec["base_preset_path"]] = p_idx

    def __len__(self) -> int:
        return len(self.presets)

    def _get_lazy_shard(self, shard_idx: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        with self._cache_lock:
            mm_cached = self._mmap_shards.get(shard_idx)
            if mm_cached is not None:
                return mm_cached
            cached = self._shard_cache.get(shard_idx)
            if cached is not None:
                self._shard_cache.move_to_end(shard_idx)
                return cached
        mm, flat, side_flat, offs = _mmap_uncompressed_npz(self._shard_paths[shard_idx], self.load_side)
        loaded = (flat, side_flat, offs)
        with self._cache_lock:
            if mm is not None:
                existing_mm = self._mmap_shards.get(shard_idx)
                if existing_mm is not None:
                    mm.close()
                    return existing_mm
                self._mmap_shards[shard_idx] = loaded
                self._mmaps.append(mm)
                return loaded
            existing = self._shard_cache.get(shard_idx)
            if existing is not None:
                self._shard_cache.move_to_end(shard_idx)
                return existing
            self._shard_cache[shard_idx] = loaded
            if len(self._shard_cache) > self._max_cached_shards:
                self._shard_cache.popitem(last=False)
        return loaded

    def close(self) -> None:
        with self._cache_lock:
            self._mmap_shards.clear()
            self._shard_cache.clear()
            for mm in self._mmaps:
                try:
                    mm.close()
                except Exception:
                    pass
            self._mmaps.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def get_clip(self, view_idx: int) -> np.ndarray:
        if self.preload_ram:
            return self._clips[view_idx]
        shard_idx, _, s0, s1 = self._lazy_loc[view_idx]
        flat, _, _ = self._get_lazy_shard(shard_idx)
        return flat[s0:s1]

    def get_stereo_clip(self, view_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
        if self.preload_ram:
            side = self._sides[view_idx] if self.load_side else None
            return self._clips[view_idx], side
        shard_idx, _, s0, s1 = self._lazy_loc[view_idx]
        flat, side_flat, _ = self._get_lazy_shard(shard_idx)
        side = side_flat[s0:s1] if (self.load_side and side_flat is not None) else None
        return flat[s0:s1], side


def compute_fp_hard_negatives(
    index: ShardAudioIndex,
    metadata_path: Path,
    fingerprints_path: Path,
    top_k: int = 15,
) -> dict[int, list[int]]:
    """Precompute top-K nearest non-identical train presets from existing fingerprints.npy."""
    if not metadata_path.is_file() or not fingerprints_path.is_file():
        return {}

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    meta_presets = meta.get("presets", [])
    a2p = np.asarray(meta.get("anchor_to_preset", []), dtype=np.int64)
    fps = np.load(str(fingerprints_path)).astype(np.float32)
    if fps.size == 0 or a2p.size != fps.shape[0]:
        return {}

    n_meta = len(meta_presets)
    mean_fp = np.zeros((n_meta, fps.shape[1]), dtype=np.float32)
    np.add.at(mean_fp, a2p, fps)
    norms = np.linalg.norm(mean_fp, axis=1, keepdims=True)
    mean_fp /= np.maximum(norms, 1e-8)

    matched_pidxs: list[int] = []
    matched_vecs: list[np.ndarray] = []
    matched_gids: list[int] = []
    for meta_i, item in enumerate(meta_presets):
        p_idx = index.path_to_preset_idx.get(str(item.get("preset_path", "")))
        if p_idx is not None:
            matched_pidxs.append(p_idx)
            matched_vecs.append(mean_fp[meta_i])
            matched_gids.append(index.presets[p_idx]["group_id"])

    if len(matched_pidxs) < top_k + 2:
        return {}

    mat = np.stack(matched_vecs)
    sim = mat @ mat.T
    gids_arr = np.asarray(matched_gids, dtype=np.int64)
    hn_map: dict[int, list[int]] = {}
    k_fetch = min(len(matched_pidxs) - 1, top_k + 8)
    for row_i, p_idx in enumerate(matched_pidxs):
        row = sim[row_i].copy()
        row[gids_arr == gids_arr[row_i]] = -2.0
        top_loc = np.argpartition(-row, k_fetch)[:k_fetch]
        top_loc = top_loc[np.argsort(-row[top_loc])]
        hn_map[p_idx] = [matched_pidxs[int(j)] for j in top_loc[:top_k] if row[int(j)] > -1.0]
    return hn_map


class PresetBatchSampler(Sampler[list[tuple[int, int]]]):
    """Yields batches of P distinct presets x K views with hard-negative clustering, oversampling & register/view-type mixing."""

    def __init__(
        self,
        index: ShardAudioIndex,
        batch_presets: int = 64,
        views_per_preset: int = 2,
        hard_neg_prob: float = 0.50,
        repeat_pair_prob: float = 0.25,
        ibenji_bass_oversample: float = 1.0,
        mix_view_types: bool = True,
        register_window: int | None = None,
        asymmetric_aug: bool = False,
        seed: int = 42,
    ) -> None:
        self.index = index
        self.batch_presets = min(batch_presets, len(index))
        self.views_per_preset = views_per_preset
        self.hard_neg_prob = hard_neg_prob
        self.repeat_pair_prob = repeat_pair_prob
        self.ibenji_bass_oversample = max(1.0, float(ibenji_bass_oversample))
        self.mix_view_types = bool(mix_view_types)
        self.register_window = register_window
        self.asymmetric_aug = bool(asymmetric_aug)
        self.seed = seed
        self._epoch = 0
        self.hard_neg_map: dict[int, list[int]] = {}

        self._ibenji_bass_idxs = [
            i
            for i, p in enumerate(self.index.presets)
            if p.get("domain") in ("complex_v2", "complex_new") and p.get("is_bass", False)
        ]

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def set_hard_negatives(self, hn_map: dict[int, list[int]]) -> None:
        self.hard_neg_map = hn_map

    def _epoch_order_len(self) -> int:
        extra = int(round((self.ibenji_bass_oversample - 1.0) * len(self._ibenji_bass_idxs)))
        return len(self.index) + max(0, extra)

    def __len__(self) -> int:
        if self.batch_presets <= 0:
            return 0
        return max(1, self._epoch_order_len() // self.batch_presets)

    def _pick_views(self, preset_rec: dict[str, Any], rng: random.Random) -> list[int]:
        v_idxs = preset_rec["view_indices"]
        rep = preset_rec["repeat_pair"]
        k = self.views_per_preset
        if k >= 2 and rep and rng.random() < self.repeat_pair_prob:
            chosen = list(rep[:2])
            if k > 2:
                rem = [v for v in v_idxs if v not in chosen]
                chosen.extend(rng.choices(rem or v_idxs, k=k - 2))
            return chosen

        single_pool = preset_rec.get("single_indices", []) + preset_rec.get("tweak_indices", [])
        poly_pool = preset_rec.get("chord_indices", []) + preset_rec.get("phrase_indices", [])
        notes = preset_rec.get("view_notes", {})

        cand_pool = v_idxs
        if self.register_window is not None and self.register_window > 0 and len(v_idxs) >= 2 and rng.random() < 0.80:
            v0 = rng.choice(v_idxs)
            n0 = int(notes.get(v0, 60))
            near = [v for v in v_idxs if abs(int(notes.get(v, 60)) - n0) <= self.register_window]
            if len(near) >= 2:
                cand_pool = near

        if self.mix_view_types and k >= 2 and rng.random() < 0.70:
            s_cands = [v for v in cand_pool if v in single_pool] or single_pool
            p_cands = [v for v in cand_pool if v in poly_pool] or poly_pool
            if s_cands and p_cands:
                # Guarantee mix of single-note/tweak and chord/phrase views in the batch
                v_a = rng.choice(s_cands)
                v_b = rng.choice(p_cands)
                chosen = [v_a, v_b]
                if k > 2:
                    rem = [v for v in cand_pool if v not in chosen]
                    chosen.extend(rng.choices(rem or cand_pool, k=k - 2))
                return chosen

        if len(cand_pool) >= k:
            return rng.sample(cand_pool, k)
        return rng.choices(cand_pool, k=k)

    def _pick_views_with_roles(self, preset_rec: dict[str, Any], rng: random.Random) -> list[tuple[int, str]]:
        """Pick 4 views with explicit asymmetric roles: anchor, light, calibrated_single, calibrated_loop."""
        all_views = list(preset_rec["view_indices"])
        single_list = list(preset_rec.get("single_indices", []))
        tweak_list = list(preset_rec.get("tweak_indices", []))
        poly_list = list(preset_rec.get("chord_indices", [])) + list(preset_rec.get("phrase_indices", []))
        rep = list(preset_rec.get("repeat_pair", []))
        notes = preset_rec.get("view_notes", {})

        if len(rep) >= 2 and rng.random() < self.repeat_pair_prob:
            v0, role0 = rep[0], "anchor"
            v1, role1 = rep[1], "light"
        else:
            v0 = rng.choice(single_list or all_views)
            role0 = "anchor"
            n0 = int(notes.get(v0, 60))
            diff_singles = [v for v in single_list if v != v0 and int(notes.get(v, 60)) != n0]
            other_singles = [v for v in single_list if v != v0]
            v1 = rng.choice(diff_singles or other_singles or all_views)
            role1 = "light"

        pool2 = [v for v in (single_list + tweak_list) if v not in (v0, v1)]
        if not pool2:
            pool2 = [v for v in all_views if v not in (v0, v1)] or all_views
        v2 = rng.choice(pool2)

        if poly_list:
            v3 = rng.choice(poly_list)
        else:
            pool3 = [v for v in all_views if v not in (v0, v1, v2)] or all_views
            v3 = rng.choice(pool3)

        return [(v0, role0), (v1, role1), (v2, "calibrated_single"), (v3, "calibrated_loop")]

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        rng = random.Random(self.seed + self._epoch * 9973)
        order = list(range(len(self.index)))
        if self.ibenji_bass_oversample > 1.0 and self._ibenji_bass_idxs:
            extra_f = self.ibenji_bass_oversample - 1.0
            n_full = int(extra_f)
            frac = extra_f - n_full
            for _ in range(n_full):
                order.extend(self._ibenji_bass_idxs)
            if frac > 0.0:
                for pi in self._ibenji_bass_idxs:
                    if rng.random() < frac:
                        order.append(pi)
        n_total = len(order)
        rng.shuffle(order)

        cursor = 0
        n_batches = len(self)
        for _ in range(n_batches):
            batch_presets: list[int] = []
            seen_groups: set[int] = set()

            while len(batch_presets) < self.batch_presets:
                if cursor >= n_total:
                    rng.shuffle(order)
                    cursor = 0
                anchor_p = order[cursor]
                cursor += 1
                gid = self.index.presets[anchor_p]["group_id"]
                if gid in seen_groups:
                    continue
                batch_presets.append(anchor_p)
                seen_groups.add(gid)

                neighbors = self.hard_neg_map.get(anchor_p)
                if neighbors and rng.random() < self.hard_neg_prob:
                    cand_ns = neighbors[:]
                    rng.shuffle(cand_ns)
                    added = 0
                    for np_idx in cand_ns:
                        if len(batch_presets) >= self.batch_presets or added >= 3:
                            break
                        ngid = self.index.presets[np_idx]["group_id"]
                        if ngid not in seen_groups:
                            batch_presets.append(np_idx)
                            seen_groups.add(ngid)
                            added += 1

            batch_items: list[tuple[int, int] | tuple[int, int, str]] = []
            for p_idx in batch_presets:
                prec = self.index.presets[p_idx]
                if self.asymmetric_aug and self.views_per_preset == 4:
                    for v_idx, role in self._pick_views_with_roles(prec, rng):
                        batch_items.append((p_idx, v_idx, role))
                else:
                    for v_idx in self._pick_views(prec, rng):
                        batch_items.append((p_idx, v_idx))
            yield batch_items


class ContrastivePresetDataset(Dataset[tuple[torch.Tensor, int, int, int, torch.Tensor, torch.Tensor]]):
    """Applies on-the-fly stereo/mono augmentations, phrase onset cropping, chord mixing & distractors."""

    def __init__(
        self,
        index: ShardAudioIndex,
        augmentor: WaveformAugmentor,
        harmonic_chords: bool = False,
        stereo_ms: bool = False,
        bg_distractor_prob: float = 0.0,
        aux_table: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        aux_dim: int = 0,
    ) -> None:
        self.index = index
        self.augmentor = augmentor
        self.harmonic_chords = bool(harmonic_chords)
        self.stereo_ms = bool(stereo_ms)
        self.bg_distractor_prob = float(bg_distractor_prob)
        self.aux_table = aux_table
        self.aux_dim = int(aux_dim)
        self._empty_aux = torch.zeros(self.aux_dim, dtype=torch.float32) if self.aux_dim > 0 else torch.zeros(0, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.index.views)

    def _pick_bg_distractor(
        self,
        cur_gid: int,
        cur_note: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray | None] | None:
        n_presets = len(self.index.presets)
        if n_presets < 4:
            return None
        for _ in range(8):
            rp = int(rng.integers(0, n_presets))
            bprec = self.index.presets[rp]
            if bprec["group_id"] == cur_gid:
                continue
            v_list = bprec["view_indices"]
            diff_reg = [vi for vi in v_list if abs(int(bprec["view_notes"].get(vi, 60)) - cur_note) >= 12]
            pick_vi = diff_reg[int(rng.integers(0, len(diff_reg)))] if diff_reg else v_list[int(rng.integers(0, len(v_list)))]
            bm, bs = self.index.get_stereo_clip(pick_vi)
            if bm.size > int(1.25 * CLIP_SAMPLES):
                bm_f, bs_f = random_onset_crop_stereo(bm, bs, rng, CLIP_SAMPLES)
                return bm_f, (bs_f if self.stereo_ms else None)
            bm_a, bs_a = align_and_pad_stereo(bm, bs, CLIP_SAMPLES)
            return bm_a, (bs_a if self.stereo_ms else None)
        return None

    def __getitem__(self, item: tuple[int, int] | tuple[int, int, str]) -> tuple[torch.Tensor, int, int, int, torch.Tensor, torch.Tensor]:
        if len(item) == 3:
            p_idx, v_idx, role = item
        else:
            p_idx, v_idx = item
            role = None
        prec = self.index.presets[p_idx]
        vrow = self.index.views[v_idx]
        raw_mid, raw_side = self.index.get_stereo_clip(v_idx)
        rng = np.random.default_rng()

        vtype = str(vrow.get("view_type", "single"))
        if vtype in ("phrase", "chord") and raw_mid.size > int(1.15 * CLIP_SAMPLES):
            raw_mid, raw_side_cropped = random_onset_crop_stereo(raw_mid, raw_side, rng, CLIP_SAMPLES)
            raw_side = raw_side_cropped if self.stereo_ms else None

        # Only single-note views make sense as harmonic chord siblings (and never on anchor role)
        sib_idxs = [si for si in prec.get("single_indices", prec["view_indices"]) if si != v_idx]
        cur_note = int(vrow.get("note", 60))
        if self.harmonic_chords and sib_idxs and vtype == "single" and role != "anchor":
            in_octave = []
            other_distinct = []
            same_note = []
            for si in sib_idxs:
                sn = int(self.index.views[si].get("note", 60))
                diff = abs(sn - cur_note)
                if 2 <= diff <= 12:
                    in_octave.append(si)
                elif diff > 0:
                    other_distinct.append(si)
                else:
                    same_note.append(si)
            ordered = (in_octave + other_distinct + same_note)[:4]
        else:
            ordered = sib_idxs[:4] if (sib_idxs and vtype == "single" and role != "anchor") else []

        sib_mids: list[np.ndarray] | None = None
        sib_sides: list[np.ndarray | None] | None = None
        if ordered:
            pairs = [self.index.get_stereo_clip(si) for si in ordered]
            sib_mids = [p[0] for p in pairs]
            sib_sides = [p[1] for p in pairs] if self.stereo_ms else None

        bg_dist = None
        allow_bg = (role in ("calibrated_single", "calibrated_loop")) if role is not None else True
        if allow_bg and self.bg_distractor_prob > 0.0 and rng.random() < self.bg_distractor_prob:
            bg_dist = self._pick_bg_distractor(int(prec["group_id"]), cur_note, rng)

        bpm_raw = vrow.get("bpm")
        bpm = float(bpm_raw) if bpm_raw is not None else None

        wav = self.augmentor.augment_stereo(
            raw_mid,
            raw_side,
            rng,
            chord_siblings=sib_mids,
            chord_siblings_side=sib_sides,
            view_type=vtype,
            bpm=bpm,
            bg_distractor=bg_dist,
            stereo_ms=self.stereo_ms,
            strength_override=role,
        )

        if self.aux_table is not None and self.aux_dim > 0 and prec.get("source") == "real":
            entry = self.aux_table.get(prec["base_preset_path"])
            if entry is not None:
                aux_y = torch.from_numpy(entry[0])
                aux_m = torch.from_numpy(entry[1])
            else:
                aux_y = self._empty_aux
                aux_m = self._empty_aux
        else:
            aux_y = self._empty_aux
            aux_m = self._empty_aux

        return torch.from_numpy(wav), int(p_idx), int(prec["group_id"]), cur_note, aux_y, aux_m


class EvalClipDataset(Dataset[tuple[torch.Tensor, int]]):
    """Deterministic clean clip loader for validation / online hard-negative embedding."""

    def __init__(self, index: ShardAudioIndex, view_pairs: list[tuple[int, int]], stereo_ms: bool = False) -> None:
        self.index = index
        self.view_pairs = view_pairs
        self.stereo_ms = bool(stereo_ms)

    def __len__(self) -> int:
        return len(self.view_pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        p_idx, v_idx = self.view_pairs[idx]
        if self.stereo_ms:
            m, s = self.index.get_stereo_clip(v_idx)
            m_a, s_a = align_and_pad_stereo(m, s, CLIP_SAMPLES)
            return torch.from_numpy(np.stack([m_a, s_a], axis=0).astype(np.float32)), int(p_idx)
        clip = align_and_pad_clip(self.index.get_clip(v_idx), CLIP_SAMPLES)
        return torch.from_numpy(clip), int(p_idx)
