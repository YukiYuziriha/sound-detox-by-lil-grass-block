"""Application configuration loader, saver, and standard-path auto-detector."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


@dataclass
class PresetLibraryConfig:
    """Single Serum preset library folder configuration."""

    name: str
    synth: str  # "serum1" or "serum2"
    path: Path
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "synth": self.synth,
            "path": str(self.path),
            "enabled": self.enabled,
        }


@dataclass
class AppConfig:
    """Resolved application configuration with pathlib.Path fields."""

    serum1_plugin_path: Path | None = None
    serum2_plugin_path: Path | None = None
    preset_libraries: list[PresetLibraryConfig] = field(default_factory=list)
    cache_dir: Path = PROJECT_ROOT / "data" / "previews"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    sample_rate: int = 48000
    note_midi: int = 60
    note_velocity: int = 100
    note_duration: float = 2.0
    tail_duration: float = 1.0
    timbre_notes: list[int] = field(default_factory=lambda: [48, 60, 72])
    timbre_note_duration: float = 1.2
    timbre_tail_duration: float = 0.15
    dry_timbre_render: bool = True
    max_query_duration_sec: float = 20.0
    default_top_k: int = 7
    render_backend: str = "auto"
    render_timeout_sec: int = 20
    batch_size_per_worker: int = 25
    clap_model: str = "laion/clap-htsat-unfused"
    backend_host: str = "127.0.0.1"
    backend_port: int = 8765

    @property
    def serum_plugin_path(self) -> Path:
        """Backwards-compatible alias for Phase 0 test_vst.py."""
        if self.serum1_plugin_path is not None:
            return self.serum1_plugin_path
        if self.serum2_plugin_path is not None:
            return self.serum2_plugin_path
        return Path("C:/Program Files/Common Files/VST3/Xfer/Serum.vst3")

    def to_dict(self) -> dict[str, Any]:
        return {
            "serum1_plugin_path": str(self.serum1_plugin_path) if self.serum1_plugin_path else "",
            "serum2_plugin_path": str(self.serum2_plugin_path) if self.serum2_plugin_path else "",
            "preset_libraries": [lib.to_dict() for lib in self.preset_libraries],
            "cache_dir": str(self.cache_dir),
            "index_dir": str(self.index_dir),
            "sample_rate": self.sample_rate,
            "note_midi": self.note_midi,
            "note_velocity": self.note_velocity,
            "note_duration": self.note_duration,
            "tail_duration": self.tail_duration,
            "timbre_notes": list(self.timbre_notes),
            "timbre_note_duration": self.timbre_note_duration,
            "timbre_tail_duration": self.timbre_tail_duration,
            "dry_timbre_render": self.dry_timbre_render,
            "max_query_duration_sec": self.max_query_duration_sec,
            "default_top_k": self.default_top_k,
            "render_timeout_sec": self.render_timeout_sec,
            "batch_size_per_worker": self.batch_size_per_worker,
            "clap_model": self.clap_model,
            "backend_host": self.backend_host,
            "backend_port": self.backend_port,
        }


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


def _documents_dir() -> Path:
    """Return current user's Documents directory without hardcoding usernames."""
    if sys.platform == "win32":
        onedrive_docs = Path.home() / "OneDrive" / "Documents"
        std_docs = Path.home() / "Documents"
        if std_docs.is_dir():
            return std_docs
        if onedrive_docs.is_dir():
            return onedrive_docs
    return Path.home() / "Documents"


def detect_default_paths() -> dict[str, Any]:
    """Scan standard OS locations for Serum 1 / Serum 2 plugins and preset libraries."""
    if sys.platform == "win32":
        prog_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        common_vst3 = Path(os.environ.get("CommonProgramFiles", str(prog_files / "Common Files"))) / "VST3"

        serum1_candidates = [
            prog_files / "VstPlugins" / "Xfer" / "Serum_x64.dll",
            prog_files / "VstPlugins" / "Serum_x64.dll",
            prog_files / "Steinberg" / "VstPlugins" / "Xfer" / "Serum_x64.dll",
            prog_files / "Steinberg" / "VstPlugins" / "Serum_x64.dll",
            prog_files / "Common Files" / "VST2" / "Serum_x64.dll",
            common_vst3 / "Xfer" / "Serum.vst3",
            common_vst3 / "Serum.vst3",
        ]
        serum2_candidates = [
            common_vst3 / "Serum2.vst3",
            common_vst3 / "Xfer" / "Serum2.vst3",
        ]
    elif sys.platform == "darwin":
        audio_plugs = Path("/Library/Audio/Plug-Ins")
        serum1_candidates = [
            audio_plugs / "VST3" / "Serum.vst3",
            audio_plugs / "VST" / "Serum.vst",
        ]
        serum2_candidates = [
            audio_plugs / "VST3" / "Serum2.vst3",
        ]
    else:
        serum1_candidates = [Path.home() / ".vst3" / "Serum.vst3", Path("/usr/lib/vst3/Serum.vst3")]
        serum2_candidates = [Path.home() / ".vst3" / "Serum2.vst3", Path("/usr/lib/vst3/Serum2.vst3")]

    serum1_plugin = next((p for p in serum1_candidates if p.exists()), None)
    serum2_plugin = next((p for p in serum2_candidates if p.exists()), None)

    docs = _documents_dir()
    libraries: list[dict[str, Any]] = []
    s1_presets = docs / "Xfer" / "Serum Presets" / "Presets"
    if s1_presets.is_dir():
        libraries.append(
            {
                "name": "Serum 1 Presets",
                "synth": "serum1",
                "path": str(s1_presets),
                "enabled": True,
            }
        )
    s2_presets = docs / "Xfer" / "Serum 2 Presets" / "Presets"
    if s2_presets.is_dir():
        libraries.append(
            {
                "name": "Serum 2 Presets",
                "synth": "serum2",
                "path": str(s2_presets),
                "enabled": True,
            }
        )

    return {
        "serum1_plugin_path": str(serum1_plugin) if serum1_plugin else "",
        "serum2_plugin_path": str(serum2_plugin) if serum2_plugin else "",
        "preset_libraries": libraries,
    }


def load_config(config_path: Path | None = None, auto_detect_if_empty: bool = True) -> AppConfig:
    """Load configuration from config.json, auto-detect missing defaults, and apply .env overrides."""
    load_dotenv(PROJECT_ROOT / ".env")

    cfg = AppConfig()
    target_path = config_path or DEFAULT_CONFIG_PATH

    if target_path.exists():
        raw = json.loads(target_path.read_text(encoding="utf-8"))
        if raw.get("serum1_plugin_path"):
            cfg.serum1_plugin_path = _resolve_path(raw["serum1_plugin_path"], PROJECT_ROOT)
        elif raw.get("serum_plugin_path"):
            cfg.serum1_plugin_path = _resolve_path(raw["serum_plugin_path"], PROJECT_ROOT)

        if raw.get("serum2_plugin_path"):
            cfg.serum2_plugin_path = _resolve_path(raw["serum2_plugin_path"], PROJECT_ROOT)

        libs: list[PresetLibraryConfig] = []
        for item in raw.get("preset_libraries", []):
            p = _resolve_path(item.get("path"), PROJECT_ROOT)
            if p is not None:
                libs.append(
                    PresetLibraryConfig(
                        name=str(item.get("name") or p.name),
                        synth=str(item.get("synth") or "serum1"),
                        path=p,
                        enabled=bool(item.get("enabled", True)),
                    )
                )
        if not libs and raw.get("presets_dir"):
            p = _resolve_path(raw.get("presets_dir"), PROJECT_ROOT)
            if p is not None:
                libs.append(PresetLibraryConfig(name="Presets", synth="serum1", path=p, enabled=True))
        cfg.preset_libraries = libs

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
        if isinstance(raw.get("timbre_notes"), list) and raw["timbre_notes"]:
            cfg.timbre_notes = [int(n) for n in raw["timbre_notes"]]
        if "timbre_note_duration" in raw:
            cfg.timbre_note_duration = float(raw["timbre_note_duration"])
        if "timbre_tail_duration" in raw:
            cfg.timbre_tail_duration = float(raw["timbre_tail_duration"])
        if "dry_timbre_render" in raw:
            cfg.dry_timbre_render = bool(raw["dry_timbre_render"])
        if "max_query_duration_sec" in raw:
            cfg.max_query_duration_sec = float(raw["max_query_duration_sec"])
        if "default_top_k" in raw:
            cfg.default_top_k = int(raw["default_top_k"])
        if "render_timeout_sec" in raw:
            cfg.render_timeout_sec = int(raw["render_timeout_sec"])
        if "batch_size_per_worker" in raw:
            cfg.batch_size_per_worker = int(raw["batch_size_per_worker"])
        if raw.get("clap_model"):
            cfg.clap_model = str(raw["clap_model"])
        if raw.get("backend_host"):
            cfg.backend_host = str(raw["backend_host"])
        if "backend_port" in raw:
            cfg.backend_port = int(raw["backend_port"])

    if auto_detect_if_empty:
        detected = detect_default_paths()
        if cfg.serum1_plugin_path is None and detected["serum1_plugin_path"]:
            cfg.serum1_plugin_path = Path(detected["serum1_plugin_path"])
        if cfg.serum2_plugin_path is None and detected["serum2_plugin_path"]:
            cfg.serum2_plugin_path = Path(detected["serum2_plugin_path"])
        if not cfg.preset_libraries:
            for item in detected["preset_libraries"]:
                cfg.preset_libraries.append(
                    PresetLibraryConfig(
                        name=item["name"],
                        synth=item["synth"],
                        path=Path(item["path"]),
                        enabled=bool(item["enabled"]),
                    )
                )

    env_s1 = os.getenv("SERUM1_PLUGIN_PATH") or os.getenv("SERUM_PLUGIN_PATH")
    if env_s1:
        cfg.serum1_plugin_path = _resolve_path(env_s1, PROJECT_ROOT)
    env_s2 = os.getenv("SERUM2_PLUGIN_PATH")
    if env_s2:
        cfg.serum2_plugin_path = _resolve_path(env_s2, PROJECT_ROOT)
    env_presets = os.getenv("SERUM_PRESETS_DIR")
    if env_presets:
        p = _resolve_path(env_presets, PROJECT_ROOT)
        if p is not None and not any(lib.path == p for lib in cfg.preset_libraries):
            cfg.preset_libraries.append(PresetLibraryConfig(name="Env Presets", synth="serum1", path=p, enabled=True))

    if os.getenv("SERUM_CACHE_DIR"):
        resolved = _resolve_path(os.getenv("SERUM_CACHE_DIR"), PROJECT_ROOT)
        if resolved is not None:
            cfg.cache_dir = resolved
    if os.getenv("SERUM_INDEX_DIR"):
        resolved = _resolve_path(os.getenv("SERUM_INDEX_DIR"), PROJECT_ROOT)
        if resolved is not None:
            cfg.index_dir = resolved
    if os.getenv("SERUM_SAMPLE_RATE"):
        cfg.sample_rate = int(os.environ["SERUM_SAMPLE_RATE"])
    if os.getenv("CLAP_MODEL"):
        cfg.clap_model = os.environ["CLAP_MODEL"].strip()
    if os.getenv("SERUM_FINDER_HOST"):
        cfg.backend_host = os.environ["SERUM_FINDER_HOST"].strip()
    if os.getenv("SERUM_FINDER_PORT"):
        cfg.backend_port = int(os.environ["SERUM_FINDER_PORT"])

    return cfg


def save_config(cfg: AppConfig, config_path: Path | None = None) -> Path:
    """Persist configuration to config.json."""
    target = config_path or DEFAULT_CONFIG_PATH
    target.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return target
