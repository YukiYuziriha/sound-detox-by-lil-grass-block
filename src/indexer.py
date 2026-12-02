"""Resumable batch preset indexer (Phase 1)."""

from __future__ import annotations

from pathlib import Path


def run_index(presets_dir: Path, **kwargs: object) -> None:
    """Scan presets, render previews in isolated subprocesses, and build vector index (Phase 1)."""
    raise NotImplementedError("Phase 1 batch indexer is not implemented yet.")
