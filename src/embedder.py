"""CLAP audio embedding extractor (Phase 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ClapEmbedder:
    """Extracts L2-normalized CLAP audio embeddings (Phase 1)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        raise NotImplementedError("Phase 1 CLAP embedder is not implemented yet.")

    def embed_file(self, audio_path: Path) -> Any:
        """Compute L2-normalized embedding for an audio file."""
        raise NotImplementedError("Phase 1 CLAP embedder is not implemented yet.")
