"""Cosine-similarity search engine with multi-octave max-pooling over Serum 1 & Serum 2 embeddings."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from config import AppConfig, load_config
from src.embedder import ClapEmbedder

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
    """Loads embeddings.npy + metadata.json and finds Top-K sonically similar presets."""

    def __init__(self, config: AppConfig | None = None, embedder: ClapEmbedder | None = None) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self._embeddings: np.ndarray | None = None
        self._presets: list[dict[str, Any]] = []
        self._anchor_to_preset: np.ndarray = np.zeros(0, dtype=np.int64)
        self._loaded_mtime: float = 0.0

    @property
    def embeddings_path(self) -> Path:
        return self.config.index_dir / "embeddings.npy"

    @property
    def metadata_path(self) -> Path:
        return self.config.index_dir / "metadata.json"

    def reload_if_needed(self) -> None:
        """Load or hot-reload index files when updated on disk."""
        if not self.embeddings_path.is_file() or not self.metadata_path.is_file():
            self._embeddings = None
            self._presets = []
            self._anchor_to_preset = np.zeros(0, dtype=np.int64)
            self._loaded_mtime = 0.0
            return

        mtime = max(self.embeddings_path.stat().st_mtime, self.metadata_path.stat().st_mtime)
        if self._embeddings is not None and mtime <= self._loaded_mtime:
            return

        embs = np.load(str(self.embeddings_path)).astype(np.float32)
        raw_meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if embs.ndim == 1 and embs.size > 0:
            embs = embs.reshape(1, -1)

        if isinstance(raw_meta, dict):
            presets = list(raw_meta.get("presets", []))
            a2p = np.asarray(raw_meta.get("anchor_to_preset", []), dtype=np.int64)
        else:
            presets = list(raw_meta)
            a2p = np.arange(len(presets), dtype=np.int64)

        self._embeddings = embs
        self._presets = presets
        self._anchor_to_preset = a2p
        self._loaded_mtime = mtime

    def stats(self) -> dict[str, int]:
        """Return counts of indexed presets by synth."""
        self.reload_if_needed()
        s1 = sum(1 for m in self._presets if m.get("synth") == "serum1")
        s2 = sum(1 for m in self._presets if m.get("synth") == "serum2")
        return {"total": len(self._presets), "serum1": s1, "serum2": s2}

    def search(
        self,
        query_audio: Path,
        top_k: int | None = None,
        synth_filter: str = "all",
        exclude_arps: bool = True,
    ) -> list[dict[str, Any]]:
        """Find Top-K sonically similar Serum presets for a reference audio file."""
        self.reload_if_needed()
        if self._embeddings is None or len(self._presets) == 0 or self._anchor_to_preset.size == 0:
            return []

        k_req = int(top_k if top_k is not None else self.config.default_top_k)
        query_vec = self.embedder.embed_file(
            query_audio,
            enforce_max_duration=self.config.max_query_duration_sec,
            apply_dereverb=True,
        )

        anchor_scores = self._embeddings @ query_vec
        preset_scores = np.full(len(self._presets), -1.0, dtype=np.float32)
        np.maximum.at(preset_scores, self._anchor_to_preset, anchor_scores)

        norm_filter = (synth_filter or "all").lower()
        valid_indices: list[int] = []
        for i, item in enumerate(self._presets):
            if norm_filter in ("serum1", "serum2") and item.get("synth") != norm_filter:
                continue
            if exclude_arps and is_arp_preset(item):
                continue
            valid_indices.append(i)

        if not valid_indices:
            return []

        idx_arr = np.asarray(valid_indices, dtype=np.int64)
        sub_scores = preset_scores[idx_arr]
        k = max(1, min(k_req, len(valid_indices)))
        top_local = np.argpartition(-sub_scores, k - 1)[:k]
        top_local = top_local[np.argsort(-sub_scores[top_local])]

        results: list[dict[str, Any]] = []
        for rank, loc_i in enumerate(top_local, start=1):
            orig_i = int(idx_arr[loc_i])
            item = self._presets[orig_i]
            cos_val = float(preset_scores[orig_i])
            score_pct = round(max(0.0, min(100.0, cos_val * 100.0)), 1)
            results.append(
                {
                    "rank": rank,
                    "preset_name": item.get("preset_name", Path(item["preset_path"]).stem),
                    "synth": item.get("synth", "serum1"),
                    "library_name": item.get("library_name", ""),
                    "extension": item.get("extension", ""),
                    "score_pct": score_pct,
                    "cosine": round(cos_val, 4),
                    "preset_path": item["preset_path"],
                    "preview_wav_path": item["preview_wav"],
                }
            )
        return results
