"""Application configuration loader using config.json and .env overrides."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


@dataclass
class AppConfig:
    """Resolved application configuration with pathlib.Path fields."""

    serum_plugin_path: Path = Path("C:/Program Files/Common Files/VST3/Xfer/Serum.vst3")
    presets_dir: Path | None = None
    cache_dir: Path = PROJECT_ROOT / "data" / "previews"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    sample_rate: int = 48000
    note_midi: int = 60
    note_velocity: int = 100
    note_duration: float = 2.0
    tail_duration: float = 1.0
    render_backend: str = "auto"
    render_timeout_sec: int = 15
    clap_model: str = "laion/larger_clap_music_and_speech"


def _resolve_path(value: str | Path | None, base_dir: Path) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load configuration from config.json and apply .env / environment overrides."""
    load_dotenv(PROJECT_ROOT / ".env")

    cfg = AppConfig()
    target_path = config_path or DEFAULT_CONFIG_PATH

    if target_path.exists():
        raw = json.loads(target_path.read_text(encoding="utf-8"))
        if raw.get("serum_plugin_path"):
            resolved = _resolve_path(raw["serum_plugin_path"], PROJECT_ROOT)
            if resolved is not None:
                cfg.serum_plugin_path = resolved
        if "presets_dir" in raw:
            cfg.presets_dir = _resolve_path(raw.get("presets_dir"), PROJECT_ROOT)
        if raw.get("cache_dir"):
            resolved = _resolve_path(raw["cache_dir"], PROJECT_ROOT)
            if resolved is not None:
                cfg.cache_dir = resolved
        if raw.get("index_dir"):
            resolved = _resolve_path(raw["index_dir"], PROJECT_ROOT)
            if resolved is not None:
                cfg.index_dir = resolved
        if "sample_rate" in raw:
            cfg.sample_rate = int(raw["sample_rate"])
        if "note_midi" in raw:
            cfg.note_midi = int(raw["note_midi"])
        if "note_velocity" in raw:
            cfg.note_velocity = int(raw["note_velocity"])
        if "note_duration" in raw:
            cfg.note_duration = float(raw["note_duration"])
        if "tail_duration" in raw:
            cfg.tail_duration = float(raw["tail_duration"])
        if raw.get("render_backend"):
            cfg.render_backend = str(raw["render_backend"])
        if "render_timeout_sec" in raw:
            cfg.render_timeout_sec = int(raw["render_timeout_sec"])
        if raw.get("clap_model"):
            cfg.clap_model = str(raw["clap_model"])

    env_plugin = os.getenv("SERUM_PLUGIN_PATH")
    if env_plugin:
        resolved = _resolve_path(env_plugin, PROJECT_ROOT)
        if resolved is not None:
            cfg.serum_plugin_path = resolved

    env_presets = os.getenv("SERUM_PRESETS_DIR")
    if env_presets:
        cfg.presets_dir = _resolve_path(env_presets, PROJECT_ROOT)

    env_cache = os.getenv("SERUM_CACHE_DIR")
    if env_cache:
        resolved = _resolve_path(env_cache, PROJECT_ROOT)
        if resolved is not None:
            cfg.cache_dir = resolved

    env_index = os.getenv("SERUM_INDEX_DIR")
    if env_index:
        resolved = _resolve_path(env_index, PROJECT_ROOT)
        if resolved is not None:
            cfg.index_dir = resolved

    env_backend = os.getenv("SERUM_RENDER_BACKEND")
    if env_backend:
        cfg.render_backend = env_backend.strip()

    env_sr = os.getenv("SERUM_SAMPLE_RATE")
    if env_sr:
        cfg.sample_rate = int(env_sr)

    env_clap = os.getenv("CLAP_MODEL")
    if env_clap:
        cfg.clap_model = env_clap.strip()

    return cfg
