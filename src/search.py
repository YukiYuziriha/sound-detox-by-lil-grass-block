"""Cosine-similarity search engine over indexed Serum 1 & Serum 2 CLAP embeddings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from config import AppConfig, load_config
from src.embedder import ClapEmbedder


class PresetSearchEngine:
    """Loads embeddings.npy + metadata.json and finds Top-K sonically similar presets."""

    def __init__(self, config: AppConfig | None = None, embedder: ClapEmbedder | None = None) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self._embeddings: np.ndarray | None = None
        self._metadata: list[dict[str, Any]] = []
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
            self._metadata = []
            self._loaded_mtime = 0.0
            return

        mtime = max(self.embeddings_path.stat().st_mtime, self.metadata_path.stat().st_mtime)
        if self._embeddings is not None and mtime <= self._loaded_mtime:
            return

        embs = np.load(str(self.embeddings_path)).astype(np.float32)
        meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if embs.ndim == 1 and embs.size > 0:
            embs = embs.reshape(1, -1)
        self._embeddings = embs
        self._metadata = meta
        self._loaded_mtime = mtime

    def stats(self) -> dict[str, int]:
        """Return counts of indexed presets by synth."""
        self.reload_if_needed()
        s1 = sum(1 for m in self._metadata if m.get("synth") == "serum1")
        s2 = sum(1 for m in self._metadata if m.get("synth") == "serum2")
        return {"total": len(self._metadata), "serum1": s1, "serum2": s2}

    def search(
        self,
        query_audio: Path,
        top_k: int = 10,
        synth_filter: str = "all",
    ) -> list[dict[str, Any]]:
        """Find Top-K sonically similar Serum presets for a reference audio file."""
        self.reload_if_needed()
        if self._embeddings is None or len(self._metadata) == 0:
            return []

        query_vec = self.embedder.embed_file(query_audio)
        scores = self._embeddings @ query_vec

        valid_indices: list[int] = []
        norm_filter = (synth_filter or "all").lower()
        for i, item in enumerate(self._metadata):
            if norm_filter in ("serum1", "serum2") and item.get("synth") != norm_filter:
                continue
            valid_indices.append(i)

        if not valid_indices:
            return []

        idx_arr = np.asarray(valid_indices, dtype=np.int64)
        sub_scores = scores[idx_arr]
        k = max(1, min(int(top_k), len(valid_indices)))
        top_local = np.argpartition(-sub_scores, k - 1)[:k]
        top_local = top_local[np.argsort(-sub_scores[top_local])]

        results: list[dict[str, Any]] = []
        for rank, loc_i in enumerate(top_local, start=1):
            orig_i = int(idx_arr[loc_i])
            item = self._metadata[orig_i]
            cos_val = float(scores[orig_i])
            # Map cosine similarity [-1, 1] -> [0, 100]% clamped (typical CLAP audio match ~0.4-0.95)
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
