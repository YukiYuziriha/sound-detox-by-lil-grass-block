"""Preset search: pitch-shift-tolerant timbre fingerprints blended with CLAP similarity."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from config import AppConfig, load_config
from src.embedder import ClapEmbedder, get_audio_duration, AudioTooLongError
from src import features as F
from src.timbre import TimbreEmbedder

_ARP_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(arp|arps|arpeggio|arpeggiator|seq|sequence|sequences)(?:$|[\s_\-/\\)\].])",
    re.IGNORECASE,
)


class SilentQueryError(ValueError):
    """The query audio contains no signal to match."""


class IndexBusyError(RuntimeError):
    """Index files on disk are mid-update and do not belong together yet."""


def is_arp_preset(item: dict[str, Any]) -> bool:
    """Return True if a preset appears to be an arpeggiator/sequencer patch."""
    if item.get("is_arp"):
        return True
    name = str(item.get("preset_name", ""))
    path_str = str(item.get("preset_path", ""))
    if _ARP_PATTERN.search(name):
        return True
    for part in Path(path_str).parts:
        if _ARP_PATTERN.search(part):
            return True
    return False


class PresetSearchEngine:
    """Loads timbre.npy + fingerprints.npy + clap.npy + metadata.json and finds Top-K presets."""

    # Global fixed blend weights tuned across clean, low-bass, realistic, and user real samples.
    TIMBRE_WEIGHT = 1.0
    FP_WEIGHT = 0.25
    CLAP_WEIGHT = 0.30
    CLAP_WEIGHT_LOW = 0.08
    CLAP_RAMP_SLOT_LO = 1.5  # <= ~A1 -> CLAP_WEIGHT_LOW
    CLAP_RAMP_SLOT_HI = 3.5  # >= ~A2 -> CLAP_WEIGHT
    ANCHOR_SOFTMAX_TAU = 0.05

    def __init__(
        self,
        config: AppConfig | None = None,
        embedder: ClapEmbedder | None = None,
        timbre: TimbreEmbedder | None = None,
    ) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self.timbre = timbre or TimbreEmbedder()
        self._timbre: np.ndarray | None = None
        self._fingerprints: np.ndarray | None = None
        self._clap: np.ndarray | None = None
        self._presets: list[dict[str, Any]] = []
        self._anchor_to_preset: np.ndarray = np.zeros(0, dtype=np.int64)
        self._anchor_slots: np.ndarray = np.zeros(0, dtype=np.int64)
        self._max_anchors: int = 0
        self._group_ids: np.ndarray = np.zeros(0, dtype=np.int64)
        self._group_members: dict[int, list[int]] = {}
        self._loaded_mtime: float = 0.0

    @property
    def timbre_path(self) -> Path:
        return self.config.index_dir / "timbre.npy"

    @property
    def fingerprints_path(self) -> Path:
        return self.config.index_dir / "fingerprints.npy"

    @property
    def clap_path(self) -> Path:
        return self.config.index_dir / "clap.npy"

    @property
    def metadata_path(self) -> Path:
        return self.config.index_dir / "metadata.json"

    def _clear(self) -> None:
        self._timbre = None
        self._fingerprints = None
        self._clap = None
        self._presets = []
        self._anchor_to_preset = np.zeros(0, dtype=np.int64)
        self._anchor_slots = np.zeros(0, dtype=np.int64)
        self._max_anchors = 0
        self._group_ids = np.zeros(0, dtype=np.int64)
        self._group_members = {}
        self._loaded_mtime = 0.0

    def reload_if_needed(self) -> None:
        """Load or hot-reload index files when updated on disk."""
        paths = (self.timbre_path, self.fingerprints_path, self.clap_path, self.metadata_path)
        if not all(p.is_file() for p in paths):
            self._clear()
            return

        mtime = max(p.stat().st_mtime for p in paths)
        if self._fingerprints is not None and self._timbre is not None and mtime <= self._loaded_mtime:
            return

        raw_meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict) or int(raw_meta.get("feature_version", 0)) != F.FEATURE_VERSION:
            self._clear()
            return

        self._timbre = np.load(str(self.timbre_path)).astype(np.float32).reshape(-1, F.TIMBRE_DIM)
        self._fingerprints = np.load(str(self.fingerprints_path)).astype(np.float32).reshape(-1, F.FEATURE_DIM)
        self._clap = np.load(str(self.clap_path)).astype(np.float32)
        self._presets = list(raw_meta.get("presets", []))
        self._anchor_to_preset = np.asarray(raw_meta.get("anchor_to_preset", []), dtype=np.int64)
        n_presets = len(self._presets)
        slots = np.zeros(self._anchor_to_preset.size, dtype=np.int64)
        seen = np.zeros(n_presets, dtype=np.int64)
        for idx, pidx in enumerate(self._anchor_to_preset.tolist()):
            if 0 <= pidx < n_presets:
                slots[idx] = seen[pidx]
                seen[pidx] += 1
        self._anchor_slots = slots
        self._max_anchors = int(seen.max()) if seen.size else 0
        group_ids = [int(p.get("group_id", i)) for i, p in enumerate(self._presets)]
        self._group_ids = np.asarray(group_ids, dtype=np.int64)
        members: dict[int, list[int]] = {}
        for idx, gid in enumerate(group_ids):
            members.setdefault(gid, []).append(idx)
        self._group_members = members
        self._loaded_mtime = mtime

    def stats(self) -> dict[str, int]:
        """Return counts of indexed presets by synth."""
        self.reload_if_needed()
        s1 = sum(1 for m in self._presets if m.get("synth") == "serum1")
        s2 = sum(1 for m in self._presets if m.get("synth") == "serum2")
        return {"total": len(self._presets), "serum1": s1, "serum2": s2}

    def _index_consistent(self) -> bool:
        """True when timbre / fingerprints / clap / metadata loaded from disk belong to the same export."""
        if self._timbre is None or self._fingerprints is None or self._clap is None:
            return False
        n = len(self._presets)
        a2p = self._anchor_to_preset
        return (
            self._clap.shape[0] == n
            and a2p.size == self._fingerprints.shape[0]
            and a2p.size == self._timbre.shape[0]
            and (a2p.size == 0 or (int(a2p.min()) >= 0 and int(a2p.max()) < n))
        )

    def aggregate_anchor_scores(self, anchor_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Aggregate per-anchor similarities into (preset_scores, best_anchor_slot)."""
        n_presets = len(self._presets)
        if n_presets == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
        if self._max_anchors <= 1:
            fp_scores = np.full(n_presets, -1.0, dtype=np.float32)
            np.maximum.at(fp_scores, self._anchor_to_preset, anchor_scores)
            return fp_scores, np.zeros(n_presets, dtype=np.int64)

        mat = np.full((n_presets, self._max_anchors), -1e9, dtype=np.float32)
        mat[self._anchor_to_preset, self._anchor_slots] = anchor_scores
        valid_mask = mat > -1e8
        mx = mat.max(axis=1, keepdims=True)
        ex = np.where(valid_mask, np.exp((mat - mx) / self.ANCHOR_SOFTMAX_TAU), 0.0)
        denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        has_any = valid_mask.any(axis=1)
        fp_scores = np.where(
            has_any,
            (ex * np.where(valid_mask, mat, 0.0)).sum(axis=1) / denom[:, 0],
            -1.0,
        ).astype(np.float32)
        best_slot = mat.argmax(axis=1)
        return fp_scores, best_slot

    def effective_clap_weight(self, fp_scores: np.ndarray, best_slot: np.ndarray) -> float:
        """Attenuate CLAP weight when the query lands in the low bass register far from C4."""
        if self._max_anchors < len(F.ANCHOR_NOTES) // 2 or fp_scores.size == 0:
            return float(self.CLAP_WEIGHT)
        m = min(5, int(fp_scores.size))
        top_idx = np.argpartition(-fp_scores, m - 1)[:m]
        med_slot = float(np.median(best_slot[top_idx]))
        span = max(self.CLAP_RAMP_SLOT_HI - self.CLAP_RAMP_SLOT_LO, 1e-6)
        alpha = float(np.clip((med_slot - self.CLAP_RAMP_SLOT_LO) / span, 0.0, 1.0))
        return float(self.CLAP_WEIGHT_LOW + alpha * (self.CLAP_WEIGHT - self.CLAP_WEIGHT_LOW))

    def score_all(self, query_audio: Path) -> np.ndarray:
        """Blended similarity (roughly 0..1) of the query against every indexed preset."""
        if not self._index_consistent():
            # Loaded while the indexer was replacing index files: load again.
            self._loaded_mtime = 0.0
            self.reload_if_needed()
            if not self._index_consistent():
                raise IndexBusyError("The preset index is being updated. Try again in a moment.")
        assert self._timbre is not None and self._fingerprints is not None and self._clap is not None
        y = F.load_mono(query_audio)
        if y.size == 0 or not np.isfinite(y).all() or float(np.max(np.abs(y))) < 1e-5:
            raise SilentQueryError("The sample is silent (or unreadable), so there is nothing to match.")

        q_timbre = self.timbre.embed_waveform(y)
        t_scores, _ = self.aggregate_anchor_scores(self._timbre @ q_timbre)

        q = F.query_fingerprints(y)  # [n_shifts, D]
        anchor_scores = (self._fingerprints @ q.T).max(axis=1)
        fp_scores, best_slot = self.aggregate_anchor_scores(anchor_scores)

        clap_q = self.embedder.embed_file(query_audio, apply_dereverb=False)
        clap_scores = self._clap @ clap_q
        cw = self.effective_clap_weight(fp_scores, best_slot)
        denom = self.TIMBRE_WEIGHT + self.FP_WEIGHT + cw
        return (self.TIMBRE_WEIGHT * t_scores + self.FP_WEIGHT * fp_scores + cw * clap_scores) / denom

    def _format_also_in(self, primary_idx: int, gid: int) -> tuple[list[dict[str, str]], str]:
        """Return structured sibling locations and compact summary text for duplicates in gid."""
        siblings = [i for i in self._group_members.get(gid, []) if i != primary_idx]
        if not siblings:
            return [], ""
        primary_name = str(self._presets[primary_idx].get("preset_name", ""))
        also_in: list[dict[str, str]] = []
        parts: list[str] = []
        for idx in siblings:
            sib = self._presets[idx]
            sib_path = str(sib.get("preset_path", ""))
            sib_name = str(sib.get("preset_name", Path(sib_path).stem))
            sib_lib = str(sib.get("library_name", ""))
            sib_synth = str(sib.get("synth", "serum1"))
            parent_folder = Path(sib_path).parent.name if sib_path else sib_lib
            also_in.append(
                {
                    "preset_name": sib_name,
                    "library_name": sib_lib,
                    "synth": sib_synth,
                    "preset_path": sib_path,
                }
            )
            parts.append(f"{sib_name} ({parent_folder})" if sib_name != primary_name else parent_folder)
        return also_in, ", ".join(parts)

    def search(
        self,
        query_audio: Path,
        top_k: int | None = None,
        synth_filter: str = "all",
        exclude_arps: bool = True,
    ) -> list[dict[str, Any]]:
        """Find Top-K Serum presets that best match a reference audio file."""
        limit = self.config.max_query_duration_sec
        if limit:
            dur = get_audio_duration(query_audio)
            if dur > limit:
                raise AudioTooLongError(
                    f"Sample duration ({dur:.1f}s) exceeds the {limit:.0f}s limit. "
                    f"Please trim the sample to <= {limit:.0f}s."
                )

        self.reload_if_needed()
        if self._fingerprints is None or len(self._presets) == 0:
            return []

        k_req = int(top_k if top_k is not None else self.config.default_top_k)
        norm_filter = (synth_filter or "all").lower()
        valid = np.asarray(
            [
                i
                for i, item in enumerate(self._presets)
                if not (norm_filter in ("serum1", "serum2") and item.get("synth") != norm_filter)
                and not (exclude_arps and is_arp_preset(item))
            ],
            dtype=np.int64,
        )
        if valid.size == 0:
            return []

        scores = self.score_all(query_audio)

        best_by_group: dict[int, tuple[int, float]] = {}
        for orig_i in valid.tolist():
            gid = int(self._group_ids[orig_i])
            sc = float(scores[orig_i])
            cur = best_by_group.get(gid)
            if cur is None or sc > cur[1]:
                best_by_group[gid] = (orig_i, sc)

        rep_indices = np.asarray([pair[0] for pair in best_by_group.values()], dtype=np.int64)
        rep_scores = np.asarray([pair[1] for pair in best_by_group.values()], dtype=np.float32)

        k = max(1, min(k_req, rep_indices.size))
        top_local = np.argpartition(-rep_scores, k - 1)[:k]
        top_local = top_local[np.argsort(-rep_scores[top_local], kind="stable")]

        results: list[dict[str, Any]] = []
        for rank, loc_i in enumerate(top_local, start=1):
            orig_i = int(rep_indices[loc_i])
            item = self._presets[orig_i]
            val = float(rep_scores[loc_i])
            gid = int(self._group_ids[orig_i])
            also_in, also_in_text = self._format_also_in(orig_i, gid)
            results.append(
                {
                    "rank": rank,
                    "preset_name": item.get("preset_name", Path(item["preset_path"]).stem),
                    "synth": item.get("synth", "serum1"),
                    "library_name": item.get("library_name", ""),
                    "extension": item.get("extension", ""),
                    "score_pct": round(max(0.0, min(100.0, val * 100.0)), 1),
                    "cosine": round(val, 4),
                    "preset_path": item["preset_path"],
                    "preview_wav_path": item["preview_wav"],
                    "group_id": gid,
                    "also_in": also_in,
                    "also_in_text": also_in_text,
                }
            )
        return results
