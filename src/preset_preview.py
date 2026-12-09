"""Audio for a preset file dropped on the plugin, so it can be used as a search reference."""

from __future__ import annotations

import contextlib
import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf

from config import AppConfig
from src.deep_match import render_candidates
from src.features import FEATURE_SR

PREVIEW_NOTE = (60, 100, 0.0, 2.0)  # note, velocity, start, duration
PREVIEW_TOTAL_SEC = 3.0


def _indexed_preview(cfg: AppConfig, preset: Path) -> Path | None:
    db = cfg.index_dir / "presets.db"
    if not db.is_file():
        return None
    try:
        with contextlib.closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)) as conn:
            row = conn.execute(
                "SELECT preview_wav FROM presets WHERE preset_path = ? AND preview_wav != '' LIMIT 1",
                (str(preset.resolve()),),
            ).fetchone()
    except sqlite3.Error:
        return None
    return Path(row[0]) if row and Path(row[0]).is_file() else None


def preset_preview_wav(cfg: AppConfig, preset: Path) -> Path:
    """The rendered preview of a preset: the indexed one if it exists, else a fresh Serum 2 render."""
    cached = _indexed_preview(cfg, preset)
    if cached is not None:
        return cached
    stat = preset.stat()
    key = hashlib.sha1(f"{preset.resolve()}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()[:16]
    out = cfg.cache_dir / "dropped" / f"{key}.wav"
    if out.is_file():
        return out
    audio = render_candidates(cfg, [{"preset_path": str(preset)}], [PREVIEW_NOTE], PREVIEW_TOTAL_SEC)[0]
    if audio is None or not np.any(audio):
        raise RuntimeError(f"Could not render {preset.name} with Serum 2 (is it set up, and is the preset silent?)")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio.astype(np.float32), FEATURE_SR, subtype="PCM_16")
    return out
