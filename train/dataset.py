"""Sharded dataset index, hard-negative mining, and contrastive batch sampler."""

from __future__ import annotations

import collections
import json
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from train.features_aug import CLIP_SAMPLES, WaveformAugmentor, align_and_pad_clip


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
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.preload_ram = preload_ram
        self._shard_paths: list[Path] = []
        self._shard_cache: collections.OrderedDict[int, tuple[np.ndarray, np.ndarray]] = collections.OrderedDict()
        self._max_cached_shards = 16

        self.views: list[dict[str, Any]] = []
        self._clips: list[np.ndarray] = []
        self.presets: list[dict[str, Any]] = []
        self.preset_id_to_idx: dict[str, int] = {}
        self.path_to_preset_idx: dict[str, int] = {}

        shard_jsons = sorted(self.dataset_dir.glob("shard_*.json"))
        if max_shards is not None:
            shard_jsons = shard_jsons[:max_shards]

        by_preset: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
        raw_clips_per_view: list[tuple[int, int, int, int]] = []  # (shard_idx, k, shard_off0, shard_off1)

        for jp in shard_jsons:
            npz_p = jp.with_suffix(".npz")
            if not npz_p.is_file():
                continue
            try:
                rows = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue

            shard_idx = len(self._shard_paths)
            self._shard_paths.append(npz_p)

            flat: np.ndarray | None = None
            offs: np.ndarray | None = None
            if preload_ram:
                with np.load(npz_p, allow_pickle=False) as d:
                    flat = np.asarray(d["audio_flat"], dtype=np.float16)
                    offs = np.asarray(d["offsets"], dtype=np.int64)
            else:
                with np.load(npz_p, allow_pickle=False) as d:
                    offs = np.asarray(d["offsets"], dtype=np.int64)

            for k, row in enumerate(rows):
                sp = str(row.get("split", ""))
                src = str(row.get("source", ""))
                if sp not in splits:
                    continue
                if sources is not None and src not in sources:
                    continue
                pid = str(row["preset_id"])
                v_global_idx = len(self.views)
                self.views.append(row)
                if preload_ram and flat is not None and offs is not None:
                    self._clips.append(flat[int(offs[k]) : int(offs[k + 1])].copy())
                else:
                    assert offs is not None
                    raw_clips_per_view.append((shard_idx, k, int(offs[k]), int(offs[k + 1])))
                by_preset[pid].append((v_global_idx, row))

        self._lazy_loc = raw_clips_per_view

        for pid, items in by_preset.items():
            if max_views_per_preset is not None and len(items) > max_views_per_preset:
                items = items[:max_views_per_preset]
            if len(items) < 2:
                continue

            p_idx = len(self.presets)
            first = items[0][1]
            view_indices = [vi for vi, _ in items]
            rep_pair = [vi for vi, r in items if int(r.get("repeat_group", -1)) == 0]
            gid = int(first.get("group_id", -1))
            # Unique positive-group key: real duplicates share >=0 group_id; synthetic patches are singleton
            eff_group = gid if gid >= 0 else -(p_idx + 1)

            rec = {
                "preset_idx": p_idx,
                "preset_id": pid,
                "source": str(first["source"]),
                "split": str(first["split"]),
                "domain": str(first.get("domain", "core")),
                "pack_id": str(first["pack_id"]),
                "synth": str(first["synth"]),
                "is_bass": bool(first.get("is_bass", False)),
                "is_arp": bool(first.get("is_arp", False)),
                "base_preset_path": str(first.get("base_preset_path", "")),
                "group_id": eff_group,
                "view_indices": view_indices,
                "repeat_pair": rep_pair[:2] if len(rep_pair) >= 2 else [],
            }
            self.presets.append(rec)
            self.preset_id_to_idx[pid] = p_idx
            if rec["source"] == "real" and rec["base_preset_path"]:
                self.path_to_preset_idx[rec["base_preset_path"]] = p_idx

    def __len__(self) -> int:
        return len(self.presets)

    def get_clip(self, view_idx: int) -> np.ndarray:
        if self.preload_ram:
            return self._clips[view_idx]
        shard_idx, _, s0, s1 = self._lazy_loc[view_idx]
        cached = self._shard_cache.get(shard_idx)
        if cached is None:
            with np.load(self._shard_paths[shard_idx], allow_pickle=False) as d:
                flat = np.asarray(d["audio_flat"], dtype=np.float16)
                offs = np.asarray(d["offsets"], dtype=np.int64)
            cached = (flat, offs)
            self._shard_cache[shard_idx] = cached
            if len(self._shard_cache) > self._max_cached_shards:
                self._shard_cache.popitem(last=False)
        else:
            self._shard_cache.move_to_end(shard_idx)
        return cached[0][s0:s1]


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

    # Mean-pooled unit-normalized preset fingerprint for fast all-pairs similarity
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

    mat = np.stack(matched_vecs)  # [M, D]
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
    """Yields batches of P distinct presets x K views with hard-negative clustering & repeat pairs."""

    def __init__(
        self,
        index: ShardAudioIndex,
        batch_presets: int = 64,
        views_per_preset: int = 2,
        hard_neg_prob: float = 0.50,
        repeat_pair_prob: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.index = index
        self.batch_presets = min(batch_presets, len(index))
        self.views_per_preset = views_per_preset
        self.hard_neg_prob = hard_neg_prob
        self.repeat_pair_prob = repeat_pair_prob
        self.seed = seed
        self._epoch = 0
        self.hard_neg_map: dict[int, list[int]] = {}

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def set_hard_negatives(self, hn_map: dict[int, list[int]]) -> None:
        self.hard_neg_map = hn_map

    def __len__(self) -> int:
        if self.batch_presets <= 0:
            return 0
        return max(1, len(self.index) // self.batch_presets)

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
        if len(v_idxs) >= k:
            return rng.sample(v_idxs, k)
        return rng.choices(v_idxs, k=k)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        rng = random.Random(self.seed + self._epoch * 9973)
        n_total = len(self.index)
        order = list(range(n_total))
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

                # Pack up to 3 hard-negative neighbors alongside this anchor preset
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

            batch_items: list[tuple[int, int]] = []
            for p_idx in batch_presets:
                prec = self.index.presets[p_idx]
                for v_idx in self._pick_views(prec, rng):
                    batch_items.append((p_idx, v_idx))
            yield batch_items


class ContrastivePresetDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Applies on-the-fly waveform augmentations (plus optional same-preset chord mixing)."""

    def __init__(
        self,
        index: ShardAudioIndex,
        augmentor: WaveformAugmentor,
        harmonic_chords: bool = False,
    ) -> None:
        self.index = index
        self.augmentor = augmentor
        self.harmonic_chords = bool(harmonic_chords)

    def __len__(self) -> int:
        return len(self.index.views)

    def __getitem__(self, item: tuple[int, int]) -> tuple[torch.Tensor, int, int]:
        p_idx, v_idx = item
        prec = self.index.presets[p_idx]
        raw = self.index.get_clip(v_idx)
        sib_idxs = [si for si in prec["view_indices"] if si != v_idx]
        if self.harmonic_chords and sib_idxs:
            cur_note = int(self.index.views[v_idx].get("note", 60))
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
            ordered = in_octave + other_distinct + same_note
            sib_clips = [self.index.get_clip(si) for si in ordered[:4]]
        else:
            sib_clips = [self.index.get_clip(si) for si in sib_idxs[:4]] if sib_idxs else None

        rng = np.random.default_rng()
        wav = self.augmentor.augment(raw, rng, chord_siblings=sib_clips)
        return torch.from_numpy(wav), int(p_idx), int(prec["group_id"])


class EvalClipDataset(Dataset[tuple[torch.Tensor, int]]):
    """Deterministic clean clip loader for validation / online hard-negative embedding."""

    def __init__(self, index: ShardAudioIndex, view_pairs: list[tuple[int, int]]) -> None:
        self.index = index
        self.view_pairs = view_pairs  # list of (preset_idx, view_idx)

    def __len__(self) -> int:
        return len(self.view_pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        p_idx, v_idx = self.view_pairs[idx]
        clip = align_and_pad_clip(self.index.get_clip(v_idx), CLIP_SAMPLES)
        return torch.from_numpy(clip), int(p_idx)
