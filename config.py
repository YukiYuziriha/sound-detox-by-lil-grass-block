"""Application configuration loader, saver, and standard-path auto-detector."""

from __future__ import annotations

import json
import os
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

# Rough peak RAM of one render worker (Python + librosa/scipy + DawDreamer + a loaded Serum 1/2 instance)
# and what to leave free for the OS, the DAW and the indexer's own CLAP/timbre models.
RENDER_WORKER_MEM_BYTES = 900 * 1024 * 1024
RENDER_MEM_HEADROOM_BYTES = 1536 * 1024 * 1024


def available_memory_bytes() -> int | None:
    """Memory that new processes can still use right now, or None if it cannot be determined."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemoryStatusEx()
            st.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            # Windows does not overcommit: allocations fail (MemoryError) once the commit limit
            # (RAM + page file) is used up, so respect both free RAM and remaining commit.
            return int(min(st.ullAvailPhys, st.ullAvailPageFile))
        if hasattr(os, "sysconf"):
            page = int(os.sysconf("SC_PAGE_SIZE"))
            if "SC_AVPHYS_PAGES" in os.sysconf_names:
                return int(os.sysconf("SC_AVPHYS_PAGES")) * page
            # macOS has no "available" counter here; it compresses/swaps instead of failing,
            # so budget against half of physical RAM.
            if "SC_PHYS_PAGES" in os.sysconf_names:
                return int(os.sysconf("SC_PHYS_PAGES")) * page // 2
    except Exception:
        return None
    return None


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
    max_query_duration_sec: float = 20.0
    default_top_k: int = 7
    render_backend: str = "auto"  # used by test_vst.py
    render_timeout_sec: int = 20
    batch_size_per_worker: int = 10
    render_workers: int = 0  # 0 = auto (half the CPU threads, max 8); always capped by free memory
    disable_s2_clips: bool = True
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
        if sys.platform == "darwin":
            return Path("/Library/Audio/Plug-Ins/VST3/Serum.vst3")
        return Path("C:/Program Files/Common Files/VST3/Xfer/Serum.vst3")

    def cpu_render_workers(self) -> int:
        """Worker count from the config / CPU alone, ignoring memory."""
        if self.render_workers > 0:
            return self.render_workers
        return max(1, min(8, (os.cpu_count() or 2) // 2))

    def effective_render_workers(self, available_bytes: int | None = None) -> int:
        """Parallel render workers that fit in the memory free right now (at least 1)."""
        workers = self.cpu_render_workers()
        avail = available_memory_bytes() if available_bytes is None else available_bytes
        if avail is None:
            return workers
        by_memory = (int(avail) - RENDER_MEM_HEADROOM_BYTES) // RENDER_WORKER_MEM_BYTES
        return max(1, min(workers, int(by_memory)))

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
            "max_query_duration_sec": self.max_query_duration_sec,
            "default_top_k": self.default_top_k,
            "render_timeout_sec": self.render_timeout_sec,
            "batch_size_per_worker": self.batch_size_per_worker,
            "render_workers": self.render_workers,
            "disable_s2_clips": self.disable_s2_clips,
            "clap_model": self.clap_model,
            "backend_host": self.backend_host,
            "backend_port": self.backend_port,
        }


def resolve_path(value: str | Path | None, base_dir: Path = PROJECT_ROOT) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


_resolve_path = resolve_path


def norm_path_key(path_str: str | Path) -> str:
    """Normalize a filesystem path key across OS case rules and macOS NFD/NFC Unicode forms."""
    return unicodedata.normalize("NFC", os.path.normcase(os.path.normpath(str(path_str))))


def atomic_replace(src: Path, dst: Path, retries: int = 12, delay_sec: float = 0.05) -> None:
    """Replace dst with src atomically, retrying transient Windows sharing/AV locks."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise
            time.sleep(delay_sec)


def _win32_known_documents_dir() -> Path | None:
    """Query Windows FOLDERID_Documents via SHGetKnownFolderPath (honors OneDrive KFM)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", wintypes.BYTE * 8),
            ]

        folder_id = _GUID(
            0xFDD39AD0,
            0x238F,
            0x46AF,
            (wintypes.BYTE * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7),
        )
        ptr = ctypes.c_wchar_p()
        hr = ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(folder_id), 0, None, ctypes.byref(ptr))
        if hr == 0 and ptr.value:
            try:
                p = Path(ptr.value)
                if p.is_dir():
                    return p
            finally:
                ctypes.windll.ole32.CoTaskMemFree(ptr)
    except Exception:
        pass
    return None


def _documents_candidates() -> list[Path]:
    """Candidate Documents directories in priority order (known folder, ~/Documents, OneDrive)."""
    candidates: list[Path] = []
    if sys.platform == "win32":
        known = _win32_known_documents_dir()
        if known is not None:
            candidates.append(known)
        candidates.append(Path.home() / "Documents")
        candidates.append(Path.home() / "OneDrive" / "Documents")
    else:
        candidates.append(Path.home() / "Documents")

    unique: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        key = os.path.normcase(str(p.resolve())) if p.exists() else os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _documents_dir() -> Path:
    """Return current user's Documents directory without hardcoding usernames."""
    for p in _documents_candidates():
        if p.is_dir():
            return p
    return Path.home() / "Documents"


def _find_docs_subdir(*parts: str) -> Path | None:
    """Find the first candidate Documents directory containing the given subpath."""
    for base in _documents_candidates():
        cand = base.joinpath(*parts)
        if cand.is_dir():
            return cand
    return None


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
        audio_plugs_sys = Path("/Library/Audio/Plug-Ins")
        audio_plugs_usr = Path.home() / "Library" / "Audio" / "Plug-Ins"
        serum1_candidates = [
            audio_plugs_sys / "VST" / "Serum.vst",
            audio_plugs_sys / "VST3" / "Serum.vst3",
            audio_plugs_sys / "VST3" / "Xfer" / "Serum.vst3",
            audio_plugs_usr / "VST" / "Serum.vst",
            audio_plugs_usr / "VST3" / "Serum.vst3",
            audio_plugs_usr / "VST3" / "Xfer" / "Serum.vst3",
        ]
        serum2_candidates = [
            audio_plugs_sys / "VST3" / "Serum2.vst3",
            audio_plugs_sys / "VST3" / "Xfer" / "Serum2.vst3",
            audio_plugs_usr / "VST3" / "Serum2.vst3",
            audio_plugs_usr / "VST3" / "Xfer" / "Serum2.vst3",
        ]
    else:
        serum1_candidates = [Path.home() / ".vst3" / "Serum.vst3", Path("/usr/lib/vst3/Serum.vst3")]
        serum2_candidates = [Path.home() / ".vst3" / "Serum2.vst3", Path("/usr/lib/vst3/Serum2.vst3")]

    serum1_plugin = next((p for p in serum1_candidates if p.exists()), None)
    serum2_plugin = next((p for p in serum2_candidates if p.exists()), None)

    libraries: list[dict[str, Any]] = []
    if sys.platform == "darwin":
        s1_presets = next(
            (
                p
                for p in (
                    Path("/Library/Audio/Presets/Xfer Records/Serum Presets/Presets"),
                    Path.home() / "Library" / "Audio" / "Presets" / "Xfer Records" / "Serum Presets" / "Presets",
                    _find_docs_subdir("Xfer", "Serum Presets", "Presets"),
                )
                if p is not None and p.is_dir()
            ),
            None,
        )
        s2_presets = next(
            (
                p
                for p in (
                    Path("/Library/Audio/Presets/Xfer Records/Serum 2 Presets/Presets"),
                    Path.home() / "Library" / "Audio" / "Presets" / "Xfer Records" / "Serum 2 Presets" / "Presets",
                    _find_docs_subdir("Xfer", "Serum 2 Presets", "Presets"),
                )
                if p is not None and p.is_dir()
            ),
            None,
        )
    else:
        s1_presets = _find_docs_subdir("Xfer", "Serum Presets", "Presets")
        s2_presets = _find_docs_subdir("Xfer", "Serum 2 Presets", "Presets")
    if s1_presets is not None:
        libraries.append(
            {
                "name": "Serum 1 Presets",
                "synth": "serum1",
                "path": str(s1_presets),
                "enabled": True,
            }
        )
    if s2_presets is not None:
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
        raw: Any = None
        try:
            # utf-8-sig: tolerate a BOM (PowerShell 5.1 / Notepad write one)
            raw = json.loads(target_path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            print(f"[config] Warning: ignoring unreadable config {target_path}: {exc}", file=sys.stderr)
            raw = None
        if not isinstance(raw, dict):
            if raw is not None:
                print(f"[config] Warning: expected JSON object in {target_path}, using defaults.", file=sys.stderr)
            raw = {}
    else:
        raw = {}

    if raw:
        if raw.get("serum1_plugin_path"):
            cfg.serum1_plugin_path = _resolve_path(raw["serum1_plugin_path"], PROJECT_ROOT)
        elif raw.get("serum_plugin_path"):
            cfg.serum1_plugin_path = _resolve_path(raw["serum_plugin_path"], PROJECT_ROOT)

        if raw.get("serum2_plugin_path"):
            cfg.serum2_plugin_path = _resolve_path(raw["serum2_plugin_path"], PROJECT_ROOT)

        libs: list[PresetLibraryConfig] = []
        raw_libs = raw.get("preset_libraries", [])
        if isinstance(raw_libs, list):
            for item in raw_libs:
                if not isinstance(item, dict):
                    continue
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
        if "max_query_duration_sec" in raw:
            cfg.max_query_duration_sec = float(raw["max_query_duration_sec"])
        if "default_top_k" in raw:
            cfg.default_top_k = int(raw["default_top_k"])
        if "render_timeout_sec" in raw:
            cfg.render_timeout_sec = int(raw["render_timeout_sec"])
        if "batch_size_per_worker" in raw:
            cfg.batch_size_per_worker = int(raw["batch_size_per_worker"])
        if "render_workers" in raw:
            cfg.render_workers = int(raw["render_workers"])
        if "disable_s2_clips" in raw:
            cfg.disable_s2_clips = bool(raw["disable_s2_clips"])
        if raw.get("clap_model"):
            cfg.clap_model = str(raw["clap_model"])
        if raw.get("backend_host"):
            cfg.backend_host = str(raw["backend_host"])
        if "backend_port" in raw:
            cfg.backend_port = int(raw["backend_port"])

    if auto_detect_if_empty:
        detected = detect_default_paths()
        if (
            cfg.serum1_plugin_path is None
            and "serum1_plugin_path" not in raw
            and "serum_plugin_path" not in raw
            and detected["serum1_plugin_path"]
        ):
            cfg.serum1_plugin_path = Path(detected["serum1_plugin_path"])
        if (
            cfg.serum2_plugin_path is None
            and "serum2_plugin_path" not in raw
            and detected["serum2_plugin_path"]
        ):
            cfg.serum2_plugin_path = Path(detected["serum2_plugin_path"])
        if not cfg.preset_libraries and "preset_libraries" not in raw:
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
    # Write-then-rename so a crash mid-write never leaves a truncated config.json
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    atomic_replace(tmp, target)
    return target
