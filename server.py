"""Local FastAPI HTTP backend for the Serum Finder VST3 plugins."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Disable tqdm/HF progress bars when running headless under pythonw.exe
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _app_data_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))) / "SerumFinder"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "SerumFinder"
    return Path.home() / ".config" / "SerumFinder"


_MAX_SERVER_LOG_BYTES = 5 * 1024 * 1024  # 5 MB


def _is_tty(stream) -> bool:
    try:
        return stream is not None and stream.isatty()
    except (AttributeError, ValueError, OSError):
        return False


def _stdio_is_discarded() -> bool:
    """True when output would be lost: None (Windows pythonw.exe) or the null device."""
    if sys.stdout is None or sys.stderr is None:
        return True
    if sys.platform == "win32":
        return False
    try:
        null = os.stat(os.devnull)
        return any(
            (os.fstat(fd).st_ino, os.fstat(fd).st_dev) == (null.st_ino, null.st_dev) for fd in (1, 2)
        )
    except OSError:
        return False


def _redirect_stdio_to_log() -> None:
    """Send all output to a rotated server.log when nobody else is capturing it.

    Started by the plugin, stdout/stderr are None (Windows pythonw.exe) or /dev/null (macOS),
    so without this a crash during startup leaves no trace. The plugin also passes
    --log-to-file explicitly. The OS-level fds 1/2 are redirected too, so native libraries
    (torch, onnxruntime) and faulthandler also land in the log.
    """
    if "--log-to-file" not in sys.argv[1:] and not _stdio_is_discarded():
        return
    log_dir = _app_data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "server.log"
    try:
        if log_path.is_file() and log_path.stat().st_size >= _MAX_SERVER_LOG_BYTES:
            os.replace(log_path, log_dir / "server.log.1")
    except OSError:
        pass
    log_file = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)
    for fd in (1, 2):
        try:
            os.dup2(log_file.fileno(), fd)
        except OSError:
            pass
    sys.stdout = log_file
    sys.stderr = log_file
    try:
        import faulthandler

        faulthandler.enable(file=log_file)
    except Exception:
        pass


_redirect_stdio_to_log()


# ---------------------------------------------------------------------------
# Startup status file: lets the plugin show what the server is doing while it is not
# answering HTTP yet (heavy imports + model loading can take a minute on a cold start)
# and why it died if it never comes up.
# ---------------------------------------------------------------------------
import time as _time

_STARTUP_STARTED = _time.time()


def _write_startup_status(stage: str, error: str = "") -> None:
    """Write startup.json atomically. Never raises: status reporting must not kill the server."""
    try:
        import json as _json

        base_dir = _app_data_dir()
        base_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "stage": stage,
            "error": error,
            "started": _STARTUP_STARTED,
            "updated": _time.time(),
        }
        target = base_dir / "startup.json"
        tmp = base_dir / f"startup.json.{os.getpid()}.tmp"
        tmp.write_text(_json.dumps(payload), encoding="utf-8")
        for _attempt in range(20):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:  # plugin reading it at this exact moment (Windows)
                _time.sleep(0.05)
        tmp.unlink(missing_ok=True)
    except Exception:
        pass


def _short_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text[:300]


def _startup_excepthook(exc_type, exc, tb) -> None:
    _write_startup_status("error", _short_error(exc))
    sys.__excepthook__(exc_type, exc, tb)


def _port_is_free(host: str, port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if sys.platform == "win32":
            # Without this Windows lets a second socket share a port that is already listening
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # same as uvicorn
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def _exit_if_port_taken(host: str, port: int) -> None:
    if _port_is_free(host, port):
        return
    msg = f"port {port} is in use"
    print(f"Startup failed: {msg} (another backend or app is listening on it)", flush=True)
    _write_startup_status("error", msg)
    sys.exit(1)


sys.excepthook = _startup_excepthook
print(
    f"\n=== Serum Finder backend starting: pid {os.getpid()}, "
    f"{_time.strftime('%Y-%m-%d %H:%M:%S')}, Python {sys.version.split()[0]}, {sys.platform} ===",
    flush=True,
)
if __name__ == "__main__":
    # Fail in a second, not after the heavy imports below, when the port is already taken.
    from config import load_config as _load_config_early

    _early_cfg = _load_config_early()
    _exit_if_port_taken(_early_cfg.backend_host, _early_cfg.backend_port)
_write_startup_status("importing")
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from contextlib import asynccontextmanager
from dataclasses import replace
import hashlib
import json
import math
import sqlite3
import subprocess
import tempfile
import threading
import traceback
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StrictFloat, StrictInt

from config import (
    LIBRARY_SOURCES,
    PROJECT_ROOT,
    AppConfig,
    PresetLibraryConfig,
    atomic_replace,
    detect_default_paths,
    is_serum2_plugin,
    load_config,
    resolve_path,
    save_config,
)
from src.embedder import AudioTooLongError, ClapEmbedder, InvalidAudioError
from src.index_eta import IndexEta
from src.indexer import PresetIndexer
from src.search import (
    MAX_TOP_K,
    VALID_SYNTH_FILTERS,
    FeedbackResultNotFoundError,
    IndexBusyError,
    PresetSearchEngine,
    SilentQueryError,
)
from src.timbre import TimbreEmbedder

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
_UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB
_CONFIG_REFRESH_WAIT_SEC = 2.5

_state_lock = threading.Lock()
_export_lock = threading.Lock()
_refresh_cond = threading.Condition(_state_lock)
_refresh_gen: int = 0
_refresh_completed_gen: int = 0
_refresh_worker_active: bool = False
_refresh_thread: threading.Thread | None = None
_write_startup_status("loading")
_config: AppConfig = load_config()
_embedder: ClapEmbedder = ClapEmbedder(model_name=_config.clap_model)
_timbre: TimbreEmbedder = TimbreEmbedder()
_search_engine: PresetSearchEngine = PresetSearchEngine(config=_config, embedder=_embedder, timbre=_timbre)
_index_stop_event: threading.Event | None = None
_index_thread: threading.Thread | None = None
_index_eta: IndexEta = IndexEta()  # time-left estimate of the running indexing job
_index_status: dict[str, Any] = {
    "running": False,
    "total": 0,
    "indexed": 0,
    "rendered": 0,
    "failed": 0,
    "pending": 0,
    "current_preset": "",
    "logs": [],
}


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    write_backend_discovery_file(_config)
    _write_startup_status("ready")
    yield


app = FastAPI(title="Serum Finder Local Backend", version="1.0.0", lifespan=_lifespan)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": f"Backend error ({type(exc).__name__}): {exc}"},
    )


def write_backend_discovery_file(cfg: AppConfig) -> None:
    """Publish backend location and python executables to %APPDATA%/SerumFinder/backend.json."""
    base_dir = _app_data_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    py_exe = Path(sys.executable)
    if py_exe.name.lower() == "pythonw.exe" and py_exe.with_name("python.exe").is_file():
        # Started windowless by the plugin: still publish the console interpreter as python_exe
        py_exe = py_exe.with_name("python.exe")
    pyw_exe = py_exe.with_name("pythonw.exe")
    payload = {
        "project_root": str(PROJECT_ROOT),
        "python_exe": str(py_exe),
        "pythonw_exe": str(pyw_exe) if pyw_exe.is_file() else str(py_exe),
        "server_script": str(PROJECT_ROOT / "server.py"),
        "host": cfg.backend_host,
        "port": cfg.backend_port,
    }
    target = base_dir / "backend.json"
    tmp = base_dir / "backend.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    atomic_replace(tmp, target)


def _append_log(msg: str) -> None:
    with _state_lock:
        logs = _index_status.setdefault("logs", [])
        logs.append(msg)
        if len(logs) > 200:
            del logs[: len(logs) - 200]


class LibraryInput(BaseModel):
    name: str
    synth: str = "serum2"
    path: str
    enabled: bool = True
    source: str = "preset"


class ConfigUpdateRequest(BaseModel):
    serum2_plugin_path: str = ""
    preset_libraries: list[LibraryInput] = []


class SearchPathRequest(BaseModel):
    path: str
    top_k: int = 7
    synth: str = "all"
    exclude_arps: bool = True
    include_samples: bool = True
    include_presets: bool = True
    deep_match: bool = False
    start_sec: float | None = None
    end_sec: float | None = None


class SearchFeedbackRequest(BaseModel):
    reference_path: str
    start_sec: StrictFloat | None = None
    end_sec: StrictFloat | None = None
    result_path: str
    source: Literal["sample", "preset"]
    rating: StrictInt


class IndexStartRequest(BaseModel):
    limit: int | None = None
    retry_failed: bool = False


class RevealRequest(BaseModel):
    path: str


class PresetPreviewRequest(BaseModel):
    path: str


def _lib_signature(libs: list[PresetLibraryConfig]) -> list[tuple[str, str, str, str, bool]]:
    return [
        (
            lib.name,
            lib.synth,
            lib.source,
            os.path.normcase(os.path.normpath(str(lib.path))),
            bool(lib.enabled),
        )
        for lib in libs
    ]


def _validate_search_params(
    top_k: int,
    synth: str,
    start_sec: float | None,
    end_sec: float | None,
) -> tuple[int, str]:
    if top_k < 1 or top_k > MAX_TOP_K:
        raise HTTPException(
            status_code=400,
            detail=f"top_k must be between 1 and {MAX_TOP_K} (got {top_k}).",
        )
    norm_synth = (synth or "all").strip().lower()
    if norm_synth not in VALID_SYNTH_FILTERS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid synth filter {synth!r}; expected one of: all, serum1, serum2.",
        )
    if start_sec is not None and (not math.isfinite(start_sec) or start_sec < 0.0):
        raise HTTPException(status_code=400, detail="start_sec must be a finite non-negative number.")
    if end_sec is not None and (not math.isfinite(end_sec) or end_sec <= 0.0):
        raise HTTPException(status_code=400, detail="end_sec must be a finite positive number.")
    if start_sec is not None and end_sec is not None and end_sec <= start_sec:
        raise HTTPException(status_code=400, detail="Selected audio region is empty.")
    return top_k, norm_synth


def _refresh_worker() -> None:
    """Single coalescing worker that serializes config-triggered index exports."""
    global _refresh_completed_gen, _refresh_worker_active
    try:
        while True:
            with _refresh_cond:
                if _refresh_completed_gen >= _refresh_gen:
                    _refresh_worker_active = False
                    return
                target_gen = _refresh_gen
                if _index_status["running"]:
                    _refresh_completed_gen = target_gen
                    _refresh_worker_active = False
                    _refresh_cond.notify_all()
                    return

            with _export_lock:
                with _state_lock:
                    indexing_now = bool(_index_status["running"])
                    cfg_snapshot = _config
                if not indexing_now and (cfg_snapshot.index_dir / "presets.db").is_file():
                    try:
                        indexer = PresetIndexer(config=cfg_snapshot, embedder=_embedder, timbre=_timbre)
                        indexer.export_index()
                        _search_engine.reload_if_needed()
                    except Exception as exc:
                        print(
                            f"[server] Warning: failed to refresh index after library change: {exc}",
                            file=sys.stderr,
                        )

            with _refresh_cond:
                if target_gen > _refresh_completed_gen:
                    _refresh_completed_gen = target_gen
                _refresh_cond.notify_all()
                if _refresh_completed_gen >= _refresh_gen:
                    _refresh_worker_active = False
                    return
    except BaseException:
        with _refresh_cond:
            _refresh_worker_active = False
            _refresh_cond.notify_all()
        raise


@app.get("/health")
def health() -> dict[str, Any]:
    stats = _search_engine.stats()
    with _state_lock:
        indexing = bool(_index_status["running"])
    return {
        "status": "ok",
        "indexed_count": stats["total"],
        "serum1_count": stats["serum1"],
        "serum2_count": stats["serum2"],
        "sample_count": stats["sample"],
        "preset_count": stats["preset"],
        "model_loaded": _embedder.is_loaded,
        "indexing": indexing,
    }


@app.get("/config")
def get_config() -> dict[str, Any]:
    with _state_lock:
        return _config.to_dict()


@app.get("/detect-paths")
def get_detected_paths() -> dict[str, Any]:
    return detect_default_paths()


@app.post("/config")
def update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
    global _config, _refresh_gen, _refresh_worker_active, _refresh_thread
    parsed_libs: list[PresetLibraryConfig] = []
    for lib in req.preset_libraries:
        resolved_lib = resolve_path(lib.path, PROJECT_ROOT)
        if resolved_lib is None:
            continue
        norm_synth = lib.synth.strip().lower()
        if norm_synth != "serum2":
            raise HTTPException(status_code=400, detail="Only 'serum2' libraries are supported.")
        source = lib.source.strip().lower()
        if source not in LIBRARY_SOURCES:
            raise HTTPException(status_code=400, detail="Library source must be 'sample' or 'preset'.")
        parsed_libs.append(
            PresetLibraryConfig(
                name=lib.name.strip() or resolved_lib.name,
                synth=norm_synth,
                source=source,
                path=resolved_lib,
                enabled=bool(lib.enabled),
            )
        )

    s2_path = resolve_path(req.serum2_plugin_path, PROJECT_ROOT)
    if s2_path is not None and not is_serum2_plugin(s2_path):
        raise HTTPException(status_code=400, detail="Plugin path must point to Serum2.vst3.")

    target_gen: int | None = None
    with _refresh_cond:
        if _index_status["running"]:
            raise HTTPException(status_code=409, detail="Stop indexing before changing configuration.")

        old_libs = _lib_signature(_config.preset_libraries)
        new_libs = _lib_signature(parsed_libs)
        new_config = replace(_config, serum2_plugin_path=s2_path, preset_libraries=parsed_libs)
        save_config(new_config)
        _config = new_config
        _search_engine.config = new_config
        result = _config.to_dict()
        libs_changed = old_libs != new_libs
        db_exists = (_config.index_dir / "presets.db").is_file()
        if libs_changed and db_exists:
            _refresh_gen += 1
            target_gen = _refresh_gen
            if not _refresh_worker_active:
                _refresh_worker_active = True
                _refresh_thread = threading.Thread(target=_refresh_worker, daemon=True)
                _refresh_thread.start()
            # Wait briefly so normal libraries refresh synchronously before returning,
            # while large libraries never exceed the plugin's HTTP timeout.
            _refresh_cond.wait_for(
                lambda: _refresh_completed_gen >= target_gen,
                timeout=_CONFIG_REFRESH_WAIT_SEC,
            )

    return result


@app.post("/search-path")
def search_presets_by_path(req: SearchPathRequest) -> dict[str, Any]:
    top_k, norm_synth = _validate_search_params(req.top_k, req.synth, req.start_sec, req.end_sec)
    target = Path(req.path).expanduser()
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Audio file not found: {target}")
    try:
        results = _search_engine.search(
            query_audio=target,
            top_k=top_k,
            synth_filter=norm_synth,
            exclude_arps=req.exclude_arps,
            include_samples=req.include_samples,
            include_presets=req.include_presets,
            deep_match=req.deep_match,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
        )
        stats = _search_engine.stats()
        return {"results": results, "indexed_total": stats["total"]}
    except (AudioTooLongError, SilentQueryError, InvalidAudioError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IndexBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/search-feedback")
def set_search_feedback(req: SearchFeedbackRequest) -> dict[str, Any]:
    _validate_search_params(1, "all", req.start_sec, req.end_sec)
    if any(not path.strip() or "\0" in path for path in (req.reference_path, req.result_path)):
        raise HTTPException(status_code=400, detail="Reference and result paths must be non-empty file paths.")
    try:
        reference = Path(req.reference_path).expanduser()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail="Invalid reference path.") from exc
    try:
        _search_engine.set_feedback(
            reference, Path(req.result_path), req.source, req.rating,
            start_sec=req.start_sec, end_sec=req.end_sec,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IndexBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FeedbackResultNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        traceback.print_exc()
        raise HTTPException(status_code=503, detail="Could not save search feedback.") from exc
    return {"ok": True, "rating": req.rating}


@app.post("/search")
async def search_presets(
    file: UploadFile = File(...),
    top_k: int = Form(7),
    synth: str = Form("all"),
    exclude_arps: bool = Form(True),
    start_sec: float | None = Form(None),
    end_sec: float | None = Form(None),
    include_samples: bool = Form(True),
    include_presets: bool = Form(True),
    deep_match: bool = Form(False),
) -> dict[str, Any]:
    top_k_val, norm_synth = _validate_search_params(top_k, synth, start_sec, end_sec)
    suffix = Path(file.filename or "query.wav").suffix or ".wav"
    tmp_path: Path | None = None
    total_bytes = 0
    digest = hashlib.sha256()

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tmp_path = Path(tf.name)
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded audio file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB size limit.",
                    )
                digest.update(chunk)
                tf.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        # Search is CPU-bound and synchronous: keep it off the asyncio event loop
        results = await run_in_threadpool(
            _search_engine.search,
            query_audio=tmp_path,
            top_k=top_k_val,
            synth_filter=norm_synth,
            exclude_arps=exclude_arps,
            include_samples=include_samples,
            include_presets=include_presets,
            deep_match=deep_match,
            query_sha256=digest.hexdigest(),
            start_sec=start_sec,
            end_sec=end_sec,
        )
        stats = _search_engine.stats()
        return {"results": results, "indexed_total": stats["total"]}
    except (AudioTooLongError, SilentQueryError, InvalidAudioError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IndexBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/index/start")
def start_indexing(req: IndexStartRequest | None = None) -> dict[str, Any]:
    global _index_thread, _index_stop_event, _index_eta
    req = req or IndexStartRequest()
    if req.limit is not None and req.limit < 1:
        raise HTTPException(status_code=400, detail="limit must be >= 1.")

    with _state_lock:
        if _index_status["running"]:
            return {"started": False, "message": "Indexing already running."}
        cfg_snapshot = _config

    # Seed counts from DB before reporting running=True so polling during library scan
    # after a cold start shows real counts instead of zeros.
    seed_counts = PresetIndexer(config=cfg_snapshot, read_only=True).get_counts()

    with _state_lock:
        if _index_status["running"]:
            return {"started": False, "message": "Indexing already running."}
        _index_stop_event = threading.Event()
        _index_status["running"] = True
        _index_status.update(seed_counts)
        _index_status["current_preset"] = "Scanning libraries..."
        _index_status["logs"] = ["Starting indexing job..."]
        _index_eta = IndexEta()
        _index_eta.update(seed_counts.get("pending", 0))
        eta = _index_eta

    def _progress_cb(info: dict[str, Any]) -> None:
        with _state_lock:
            for key in ("total", "indexed", "rendered", "failed", "pending", "current_preset"):
                if key in info:
                    _index_status[key] = info[key]
            if "pending" in info:
                eta.update(info["pending"])
            if info.get("log"):
                logs = _index_status["logs"]
                logs.append(str(info["log"]))
                if len(logs) > 200:
                    del logs[: len(logs) - 200]

    def _worker() -> None:
        try:
            # Wait for any in-flight config-triggered export to finish before indexing
            with _export_lock:
                pass
            with _state_lock:
                cfg = _config
            indexer = PresetIndexer(config=cfg, embedder=_embedder, timbre=_timbre)
            indexer.run(
                limit=req.limit,
                retry_failed=req.retry_failed,
                stop_event=_index_stop_event,
                progress_cb=_progress_cb,
            )
            _search_engine.reload_if_needed()
        except Exception as exc:
            _append_log(f"Indexer error: {exc}")
        finally:
            with _state_lock:
                _index_status["running"] = False
                _index_status["current_preset"] = ""

    _index_thread = threading.Thread(target=_worker, daemon=True)
    _index_thread.start()
    return {"started": True}


@app.post("/index/stop")
def stop_indexing() -> dict[str, Any]:
    with _state_lock:
        was_running = bool(_index_status["running"])
        if was_running and _index_stop_event is not None:
            _index_stop_event.set()
    if was_running:
        _append_log("Stop requested by user...")
    return {"stopping": was_running}


@app.get("/index/status")
def index_status() -> dict[str, Any]:
    with _state_lock:
        if _index_status["running"]:
            status = dict(_index_status)
            status["logs"] = list(_index_status.get("logs", []))
            # seconds left (0 = saving the index), None while the speed is still being measured
            status["eta_seconds"] = _index_eta.eta_seconds()
            return status
        cfg = _config

    db_counts = PresetIndexer(config=cfg, read_only=True).get_counts()
    with _state_lock:
        status = dict(_index_status)
        if not status["running"]:
            status.update(db_counts)
        status["logs"] = list(_index_status.get("logs", []))
        status["eta_seconds"] = _index_eta.eta_seconds() if status["running"] else None
        return status


@app.post("/preset-preview")
def preset_preview(req: PresetPreviewRequest) -> dict[str, Any]:
    """Audio for a dropped preset file (its indexed preview, else a fresh render) to use as a reference."""
    from src.preset_preview import preset_preview_wav

    target = Path(req.path).expanduser()
    if not target.is_file() or target.suffix.lower() not in (".serumpreset", ".fxp"):
        raise HTTPException(status_code=400, detail=f"Not a Serum preset file: {target.name}")
    try:
        return {"path": str(preset_preview_wav(_config, target))}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/reveal")
def reveal_in_explorer(req: RevealRequest) -> dict[str, Any]:
    target = Path(req.path)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {target}")

    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(target)])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target.parent)])
    return {"ok": True}


def main() -> None:
    cfg = load_config()
    _write_startup_status("binding")
    _exit_if_port_taken(cfg.backend_host, cfg.backend_port)  # taken while we were importing?
    has_tty = _is_tty(sys.stderr)
    uvicorn.run(
        app,
        host=cfg.backend_host,
        port=cfg.backend_port,
        log_level="info",
        log_config=uvicorn.config.LOGGING_CONFIG if has_tty else None,
    )


if __name__ == "__main__":
    main()
