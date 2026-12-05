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


def _ensure_stdio_for_pythonw() -> None:
    """Redirect None stdout/stderr (from Windows pythonw.exe) to a log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = _app_data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / "server.log", "a", encoding="utf-8", errors="replace", buffering=1)
    if sys.stdout is None:
        sys.stdout = log_file
    if sys.stderr is None:
        sys.stderr = log_file


_ensure_stdio_for_pythonw()

import json
import subprocess
import tempfile
import threading
import traceback
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import (
    PROJECT_ROOT,
    AppConfig,
    PresetLibraryConfig,
    atomic_replace,
    detect_default_paths,
    load_config,
    save_config,
)
from src.embedder import AudioTooLongError, ClapEmbedder, InvalidAudioError
from src.indexer import PresetIndexer
from src.search import IndexBusyError, PresetSearchEngine, SilentQueryError
from src.timbre import TimbreEmbedder

app = FastAPI(title="Serum Finder Local Backend", version="1.0.0")

_state_lock = threading.Lock()
_config: AppConfig = load_config()
_embedder: ClapEmbedder = ClapEmbedder(model_name=_config.clap_model)
_timbre: TimbreEmbedder = TimbreEmbedder()
_search_engine: PresetSearchEngine = PresetSearchEngine(config=_config, embedder=_embedder, timbre=_timbre)
_index_stop_event: threading.Event | None = None
_index_thread: threading.Thread | None = None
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
    synth: str
    path: str
    enabled: bool = True


class ConfigUpdateRequest(BaseModel):
    serum1_plugin_path: str = ""
    serum2_plugin_path: str = ""
    preset_libraries: list[LibraryInput] = []


class SearchPathRequest(BaseModel):
    path: str
    top_k: int = 7
    synth: str = "all"
    exclude_arps: bool = True
    start_sec: float | None = None
    end_sec: float | None = None


class IndexStartRequest(BaseModel):
    limit: int | None = None
    retry_failed: bool = False


class RevealRequest(BaseModel):
    path: str


@app.on_event("startup")
def on_startup() -> None:
    write_backend_discovery_file(_config)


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
    global _config, _status_indexer
    with _state_lock:
        if _index_status["running"]:
            raise HTTPException(status_code=409, detail="Stop indexing before changing configuration.")

        old_libs = [(os.path.normcase(str(l.path)), bool(l.enabled)) for l in _config.preset_libraries]
        _config.serum1_plugin_path = Path(req.serum1_plugin_path).expanduser() if req.serum1_plugin_path.strip() else None
        _config.serum2_plugin_path = Path(req.serum2_plugin_path).expanduser() if req.serum2_plugin_path.strip() else None
        _config.preset_libraries = [
            PresetLibraryConfig(
                name=lib.name.strip() or Path(lib.path).name,
                synth=lib.synth if lib.synth in ("serum1", "serum2") else "serum1",
                path=Path(lib.path).expanduser(),
                enabled=lib.enabled,
            )
            for lib in req.preset_libraries
            if lib.path.strip()
        ]
        new_libs = [(os.path.normcase(str(l.path)), bool(l.enabled)) for l in _config.preset_libraries]
        save_config(_config)
        _search_engine.config = _config
        result = _config.to_dict()
        libs_changed = old_libs != new_libs
        db_exists = (_config.index_dir / "presets.db").is_file()
        if libs_changed and db_exists:
            if _status_indexer is None or _status_indexer.config is not _config:
                _status_indexer = PresetIndexer(config=_config, embedder=_embedder, timbre=_timbre)
            export_indexer = _status_indexer
        else:
            export_indexer = None

    if export_indexer is not None:
        try:
            export_indexer.export_index()
            _search_engine.reload_if_needed()
        except Exception as exc:
            print(f"[server] Warning: failed to refresh index after library change: {exc}", file=sys.stderr)
    return result


@app.post("/search-path")
def search_presets_by_path(req: SearchPathRequest) -> dict[str, Any]:
    target = Path(req.path).expanduser()
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Audio file not found: {target}")
    try:
        results = _search_engine.search(
            query_audio=target,
            top_k=req.top_k,
            synth_filter=req.synth,
            exclude_arps=req.exclude_arps,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
        )
        stats = _search_engine.stats()
        return {"results": results, "indexed_total": stats["total"]}
    except (AudioTooLongError, SilentQueryError, InvalidAudioError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IndexBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/search")
async def search_presets(
    file: UploadFile = File(...),
    top_k: int = Form(7),
    synth: str = Form("all"),
    exclude_arps: bool = Form(True),
    start_sec: float | None = Form(None),
    end_sec: float | None = Form(None),
) -> dict[str, Any]:
    suffix = Path(file.filename or "query.wav").suffix or ".wav"
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(data)
        tmp_path = Path(tf.name)

    try:
        # Search is CPU-bound and synchronous: keep it off the asyncio event loop
        results = await run_in_threadpool(
            _search_engine.search,
            query_audio=tmp_path,
            top_k=top_k,
            synth_filter=synth,
            exclude_arps=exclude_arps,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        stats = _search_engine.stats()
        return {"results": results, "indexed_total": stats["total"]}
    except (AudioTooLongError, SilentQueryError, InvalidAudioError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except IndexBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/index/start")
def start_indexing(req: IndexStartRequest | None = None) -> dict[str, Any]:
    global _index_thread, _index_stop_event
    req = req or IndexStartRequest()

    with _state_lock:
        if _index_status["running"]:
            return {"started": False, "message": "Indexing already running."}
        _index_stop_event = threading.Event()
        _index_status["running"] = True
        _index_status["current_preset"] = "Scanning libraries..."
        _index_status["logs"] = ["Starting indexing job..."]

    def _progress_cb(info: dict[str, Any]) -> None:
        with _state_lock:
            for key in ("total", "indexed", "rendered", "failed", "pending", "current_preset"):
                if key in info:
                    _index_status[key] = info[key]
            if info.get("log"):
                logs = _index_status["logs"]
                logs.append(str(info["log"]))
                if len(logs) > 200:
                    del logs[: len(logs) - 200]

    def _worker() -> None:
        try:
            indexer = PresetIndexer(config=_config, embedder=_embedder, timbre=_timbre)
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
    should_log = False
    with _state_lock:
        if _index_stop_event is not None:
            _index_stop_event.set()
            should_log = bool(_index_status["running"])
    if should_log:
        _append_log("Stop requested by user...")
    return {"stopping": True}


_status_indexer: PresetIndexer | None = None


@app.get("/index/status")
def index_status() -> dict[str, Any]:
    global _status_indexer
    # One cached indexer: constructing one runs schema checks on every 600 ms poll
    with _state_lock:
        if _status_indexer is None or _status_indexer.config is not _config:
            _status_indexer = PresetIndexer(config=_config, embedder=_embedder, timbre=_timbre)
        indexer = _status_indexer
    db_counts = indexer.get_counts()
    with _state_lock:
        status = dict(_index_status)
        if not status["running"]:
            status.update(db_counts)
        status["logs"] = list(_index_status.get("logs", []))
        return status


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
    has_tty = hasattr(sys.stderr, "isatty") and sys.stderr.isatty()
    uvicorn.run(
        app,
        host=cfg.backend_host,
        port=cfg.backend_port,
        log_level="info",
        log_config=uvicorn.config.LOGGING_CONFIG if has_tty else None,
    )


if __name__ == "__main__":
    main()
