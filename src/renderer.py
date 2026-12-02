"""Headless VST preset renderer (Phase 1)."""

from __future__ import annotations

from pathlib import Path


def render_preset_preview(
    plugin_path: Path,
    preset_path: Path,
    output_wav: Path,
    **kwargs: object,
) -> Path:
    """Render a single .fxp preset to a normalized WAV preview (Phase 1)."""
    raise NotImplementedError("Phase 1 renderer is not implemented yet. Run Phase 0 test_vst.py first.")
