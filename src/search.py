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

_ARP_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(arp|arps|arpeggio|arpeggiator|seq|sequence|sequences)(?:$|[\s_\-/\\)\].])",
    re.IGNORECASE,
)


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
    """Loads fingerprints.npy + clap.npy + metadata.json and finds Top-K matching presets."""

    # Weight of CLAP (overall "kind of sound") next to the timbre fingerprint (exact patch).
    # On the evaluation set: fingerprint alone 91% top-1, CLAP alone 72%, blended 94% / 98% top-5.
    CLAP_WEIGHT = 0.3

    def __init__(self, config: AppConfig | None = None, embedder: ClapEmbedder | None = None) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self._fingerprints: np.ndarray | None = None
        self._clap: np.ndarray | None = None
        self._presets: list[dict[str, Any]] = []
        self._anchor_to_preset: np.ndarray = np.zeros(0, dtype=np.int64)
        self._loaded_mtime: float = 0.0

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
        self._fingerprints = None
        self._clap = None
        self._presets = []
        self._anchor_to_preset = np.zeros(0, dtype=np.int64)
        self._loaded_mtime = 0.0

    def reload_if_needed(self) -> None:
        """Load or hot-reload index files when updated on disk."""
        paths = (self.fingerprints_path, self.clap_path, self.metadata_path)
        if not all(p.is_file() for p in paths):
            self._clear()
            return

        mtime = max(p.stat().st_mtime for p in paths)
        if self._fingerprints is not None and mtime <= self._loaded_mtime:
            return

        raw_meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict) or int(raw_meta.get("feature_version", 0)) != F.FEATURE_VERSION:
            self._clear()
            return

        self._fingerprints = np.load(str(self.fingerprints_path)).astype(np.float32).reshape(-1, F.FEATURE_DIM)
        self._clap = np.load(str(self.clap_path)).astype(np.float32)
        self._presets = list(raw_meta.get("presets", []))
        self._anchor_to_preset = np.asarray(raw_meta.get("anchor_to_preset", []), dtype=np.int64)
        self._loaded_mtime = mtime

    def stats(self) -> dict[str, int]:
        """Return counts of indexed presets by synth."""
        self.reload_if_needed()
        s1 = sum(1 for m in self._presets if m.get("synth") == "serum1")
        s2 = sum(1 for m in self._presets if m.get("synth") == "serum2")
        return {"total": len(self._presets), "serum1": s1, "serum2": s2}

    def score_all(self, query_audio: Path) -> np.ndarray:
        """Blended similarity (roughly 0..1) of the query against every indexed preset."""
        assert self._fingerprints is not None and self._clap is not None
        y = F.load_mono(query_audio)
        q = F.query_fingerprints(y)  # [n_shifts, D]
        anchor_scores = (self._fingerprints @ q.T).max(axis=1)
        fp_scores = np.full(len(self._presets), -1.0, dtype=np.float32)
        np.maximum.at(fp_scores, self._anchor_to_preset, anchor_scores)

        clap_q = self.embedder.embed_file(query_audio, apply_dereverb=False)
        clap_scores = self._clap @ clap_q
        return (fp_scores + self.CLAP_WEIGHT * clap_scores) / (1.0 + self.CLAP_WEIGHT)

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
        sub = scores[valid]
        k = max(1, min(k_req, valid.size))
        top_local = np.argpartition(-sub, k - 1)[:k]
        top_local = top_local[np.argsort(-sub[top_local])]

        results: list[dict[str, Any]] = []
        for rank, loc_i in enumerate(top_local, start=1):
            orig_i = int(valid[loc_i])
            item = self._presets[orig_i]
            val = float(scores[orig_i])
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
                }
            )
        return results
