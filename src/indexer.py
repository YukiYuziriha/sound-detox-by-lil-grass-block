"""Resumable sample and Serum 2 indexer (SQLite features and a shared NPY search index)."""

from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import hashlib
import json
import os
import queue
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

import librosa
import numpy as np

from config import (
    PROJECT_ROOT, AppConfig, active_library_entries, atomic_replace, available_memory_bytes, is_serum2_plugin,
    load_config, match_library_entry,
)
from src import features as F
from src.duplicates import compute_preset_hashes, group_duplicates
from src.embedder import ClapEmbedder, InvalidAudioError, load_and_preprocess_audio, preprocess_clap_waveform
from src.features import ANCHOR_NOTES, FEATURE_DIM, FEATURE_VERSION, TIMBRE_DIM
from src.library_scan import LibraryFolderPolicy, reference_takes_directory
from src.timbre import TIMBRE_CLIP_SAMPLES, TimbreEmbedder

SUPPORTED_EXTENSIONS = {".fxp", ".serumpreset"}
_SAMPLE_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff", ".aifc", ".mp3"}
_PREVIEW_FILENAME = re.compile(r"[0-9a-f]{12}_.+\.wav", re.IGNORECASE)
_MID_RUN_EXPORT_INTERVAL_SEC = 30.0
_MAX_OOM_RETRIES = 3
_OOM_BACKOFF_SEC = 3.0
_OUT_OF_MEMORY_HELP = (
    "Out of memory: the computer ran out of RAM while indexing. Close other programs "
    "(browser, DAW) and press Resume; indexing continues where it stopped. If it happens again, "
    'set "render_workers": 2 in config.json or enlarge the Windows page file.'
)


def _free_memory_note() -> str:
    avail = available_memory_bytes()
    return f" ({avail / 1024**3:.1f} GB RAM free)" if avail is not None else ""
# CSLS hub statistics (upstream Serum Finder v3 search). Cost grows with N_anchors^2, so mid-run exports
# only compute them while the index is small; the final export always does.
CSLS_K = 50
_HUB_CHUNK_ROWS = 128
_HUB_CHUNK_ROWS_LOW_MEM = 16
_HUB_MIDRUN_MAX_ANCHORS = 20_000


def compute_csls_hub_mean(
    timbre_mat: np.ndarray,
    anchor_to_preset: np.ndarray,
    group_ids: np.ndarray,
    k: int = CSLS_K,
    chunk_size: int = _HUB_CHUNK_ROWS,
) -> np.ndarray:
    """Per-anchor mean cosine to its top-k impostor (other duplicate-group) anchors."""
    n_anc = int(timbre_mat.shape[0])
    if n_anc == 0:
        return np.zeros(0, dtype=np.float32)
    t = np.ascontiguousarray(timbre_mat, dtype=np.float32)
    anc_gids = np.asarray(group_ids, dtype=np.int64)[np.asarray(anchor_to_preset, dtype=np.int64)]
    hub_mean = np.zeros(n_anc, dtype=np.float32)
    k_take = min(max(1, int(k)), n_anc)
    kth = n_anc - k_take
    for start in range(0, n_anc, max(1, int(chunk_size))):
        end = min(n_anc, start + max(1, int(chunk_size)))
        sim = t[start:end] @ t.T
        sim[anc_gids[start:end, None] == anc_gids[None, :]] = -2.0  # same group is not an impostor
        sim.partition(kth, axis=1)
        top = sim[:, kth:]
        valid = top > -1.5
        counts = valid.sum(axis=1)
        sums = np.where(valid, top, 0.0).sum(axis=1, dtype=np.float64)
        hub_mean[start:end] = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
        del sim, top, valid
    return hub_mean

# Render workers run in parallel (up to 8). Without these caps numpy/OpenBLAS/MKL/numba size
# their thread pools to every core in *each* worker, so 8 workers oversubscribe the CPU many
# times over and starve the user's foreground apps (users saw lost keystrokes system-wide
# while indexing). One thread per worker keeps total load ~= worker count. Must be set via
# the child's environment: the pools are sized when numpy/numba are first imported.
_WORKER_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned[:64] or "preset"


def _preview_path_for(cache_dir: Path, preset_path: Path) -> Path:
    digest = hashlib.sha1(str(preset_path).encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{digest}_{_safe_filename(preset_path.stem)}.wav"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PresetIndexer:
    """Resumable SQLite-backed preset scanner, crash-isolated renderer, and CLAP indexer."""

    def __init__(
        self,
        config: AppConfig | None = None,
        embedder: ClapEmbedder | None = None,
        timbre: TimbreEmbedder | None = None,
        read_only: bool = False,
    ) -> None:
        self.config = config or load_config()
        self.read_only = bool(read_only)
        self.anchor_dir = self.config.cache_dir / "_anchors"
        self.db_path = self.config.index_dir / "presets.db"
        self._last_scan_stats: dict[str, int] = {"added": 0, "modified": 0, "removed": 0, "renamed": 0}
        if self.read_only:
            self.embedder = embedder
            self.timbre = timbre
            return
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self.timbre = timbre or TimbreEmbedder()
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        self.anchor_dir.mkdir(parents=True, exist_ok=True)
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Connection that commits on success, rolls back on error and is always closed.

        (sqlite3's own `with conn:` only commits; it never closes the handle.)
        """
        if self.read_only:
            raise RuntimeError("Cannot open a writable SQLite connection on a read_only PresetIndexer.")
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextlib.contextmanager
    def _connect_readonly(self) -> Iterator[sqlite3.Connection]:
        """Strictly read-only SQLite connection that never creates or mutates presets.db."""
        uri = self.db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS presets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    preset_path TEXT UNIQUE NOT NULL,
                    preset_name TEXT NOT NULL,
                    synth TEXT NOT NULL,
                    library_name TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    preview_wav TEXT NOT NULL,
                    anchor_wavs TEXT DEFAULT '[]',
                    anchor_notes TEXT DEFAULT '[]',
                    embedding_count INTEGER DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'pending',
                    error TEXT DEFAULT '',
                    embedding BLOB,
                    file_mtime REAL DEFAULT 0,
                    file_size INTEGER DEFAULT -1,
                    updated_at REAL NOT NULL
                )
                """
            )
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(presets)").fetchall()}
            if "source" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN source TEXT NOT NULL DEFAULT 'preset'")
            if "anchor_wavs" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN anchor_wavs TEXT DEFAULT '[]'")
            if "anchor_notes" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN anchor_notes TEXT DEFAULT '[]'")
            if "preview_note" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN preview_note INTEGER DEFAULT 60")
            if "embedding_count" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN embedding_count INTEGER DEFAULT 1")
            if "fingerprints" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN fingerprints BLOB")
            if "timbre_embs" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN timbre_embs BLOB")
            if "file_hash" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN file_hash TEXT DEFAULT ''")
            if "content_hash" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN content_hash TEXT DEFAULT ''")
            if "file_mtime" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN file_mtime REAL DEFAULT 0")
            if "file_size" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN file_size INTEGER DEFAULT -1")
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            # Only stamp feature_version on a brand-new empty DB. Never destructively wipe
            # existing embeddings from __init__(); upgrades happen explicitly in run().
            row = conn.execute("SELECT value FROM meta WHERE key = 'feature_version'").fetchone()
            if row is None:
                cnt = int(conn.execute("SELECT COUNT(*) FROM presets").fetchone()[0])
                if cnt == 0:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES ('feature_version', ?)",
                        (str(FEATURE_VERSION),),
                    )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_presets_status ON presets(status)")
            conn.commit()

    def _ensure_feature_version(
        self, progress_cb: Callable[[dict[str, Any]], None] | None = None
    ) -> bool:
        """Accept a current or empty DB; refuse older or newer ones instead of rewriting them in place."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'feature_version'").fetchone()
            if row is not None:
                db_ver = int(row["value"])
                if db_ver == FEATURE_VERSION:
                    return False
                if db_ver > FEATURE_VERSION:
                    raise RuntimeError(
                        f"Index database uses newer feature_version={db_ver} "
                        f"(this backend supports {FEATURE_VERSION}); refusing to wipe embeddings."
                    )
            else:
                db_ver = 0
                cnt = int(conn.execute("SELECT COUNT(*) FROM presets").fetchone()[0])
                if cnt == 0:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES ('feature_version', ?)",
                        (str(FEATURE_VERSION),),
                    )
                    conn.commit()
                    return False

            raise RuntimeError(
                f"This index was built with feature_version {db_ver} but this backend needs {FEATURE_VERSION} "
                "(new timbre model). The existing index is left untouched: set index_dir and cache_dir "
                "to new folders (for example data/index-v3 and data/previews-v3) and index again."
            )

    def _sync_pipeline_config(self) -> bool:
        """Requeue only the features affected by a model, render or converter change."""
        from src.legacy_converter import CONVERTER_ENV, CONVERTER_REVISION, LegacyConversionError, _converter_path

        def stamp(path: Path | None) -> list[Any] | None:
            if path is None:
                return None
            try:
                st = path.stat()
                return [str(path), st.st_mtime_ns, st.st_size]
            except OSError:
                return [str(path), None, None]

        plugin = self.config.serum2_plugin_path
        binaries = []
        if plugin is not None and plugin.is_dir():
            binaries = [stamp(p) for p in sorted((plugin / "Contents").glob("*/*")) if p.is_file()]
        try:
            converter = _converter_path()
        except (LegacyConversionError, OSError, RuntimeError):
            converter = None
        specs = (
            ("clap_config", self.config.clap_model, "1", self.config.clap_model != AppConfig.clap_model),
            ("sample_config", self.config.max_query_duration_sec or 20.0, "source = 'sample'", False),
            ("render_config", [stamp(plugin), binaries, self.config.sample_rate, self.config.note_midi,
                               self.config.note_velocity, self.config.note_duration, self.config.tail_duration],
             "source = 'preset'", False),
            ("legacy_config", [CONVERTER_REVISION, os.getenv(CONVERTER_ENV), stamp(converter)],
             "source = 'preset' AND lower(extension) = '.fxp'", True),
        )
        changed = False
        with self._connect() as conn:
            for key, spec, scope, invalidate_missing in specs:
                value = json.dumps(spec)
                prior = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
                if prior is not None and prior[0] == value:
                    continue
                if prior is not None or invalidate_missing:
                    cur = conn.execute(
                        "UPDATE presets SET status = 'pending', embedding = NULL, fingerprints = NULL, "
                        "timbre_embs = NULL, anchor_wavs = '[]', anchor_notes = '[]', error = '' "
                        f"WHERE synth = 'serum2' AND status != 'pending' AND ({scope})"
                    )
                    changed |= cur.rowcount > 0
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
        return changed

    def get_counts(self, active_only: bool = True) -> dict[str, int]:
        counts = {"total": 0, "pending": 0, "rendered": 0, "indexed": 0, "failed": 0}
        if not self.db_path.is_file():
            return counts
        entries = active_library_entries(self.config) if active_only else []
        if active_only and not entries:
            return counts
        try:
            with self._connect_readonly() as conn:
                if active_only:
                    cols = {r["name"] for r in conn.execute("PRAGMA table_info(presets)")}
                    source = "source" if "source" in cols else "'preset' AS source"
                    rows = conn.execute(
                        f"SELECT preset_path, status, {source} FROM presets WHERE synth = 'serum2'"
                    )
                    for row in rows:
                        if not match_library_entry(row["preset_path"], row["source"], entries):
                            continue
                        st = str(row["status"])
                        counts["total"] += 1
                        if st in counts:
                            counts[st] += 1
                else:
                    rows = conn.execute(
                        "SELECT status, COUNT(*) AS cnt FROM presets WHERE synth = 'serum2' GROUP BY status"
                    ).fetchall()
                    for row in rows:
                        st = str(row["status"])
                        cnt = int(row["cnt"])
                        counts["total"] += cnt
                        if st in counts:
                            counts[st] = cnt
        except sqlite3.OperationalError:
            return {"total": 0, "pending": 0, "rendered": 0, "indexed": 0, "failed": 0}
        return counts

    def scan_libraries(self) -> int:
        """Merge configured roots by source; requeue changed files and prune ineligible rows."""
        now = time.time()
        inserted = 0
        modified = 0
        removed = 0
        renamed = 0

        entries = active_library_entries(self.config)
        accessible_entries = [e for e in entries if e[3]]
        policies = {e[1]: LibraryFolderPolicy(e[1]) for e in accessible_entries}
        cache_root = self.config.cache_dir.resolve()
        takes_root = reference_takes_directory()

        with self._connect() as conn:
            # Old FXP renders are not Serum 2 renders. Rediscover their original paths
            # as pending if they are under a configured preset root.
            removed += conn.execute("DELETE FROM presets WHERE synth != 'serum2'").rowcount
            existing_rows = conn.execute(
                """
                SELECT id, preset_path, library_name, status, file_hash, source,
                       file_mtime, file_size, anchor_wavs
                FROM presets
                """
            ).fetchall()
            existing_by_key = {
                (r["source"], os.path.normcase(os.path.normpath(r["preset_path"]))): r for r in existing_rows
            }
            seen_keys: set[tuple[str, str]] = set()
            stale_files: list[Path] = []

            for _prefix, lib_root, _lib_name, _is_dir, source in accessible_entries:
                extensions = _SAMPLE_EXTENSIONS if source == "sample" else SUPPORTED_EXTENSIONS
                policy = policies[lib_root]
                for path in sorted(lib_root.rglob("*")):
                    if path.suffix.lower() not in extensions or not path.is_file():
                        continue
                    if not policy.allows(path.parent, source):
                        continue
                    try:
                        resolved_path = path.resolve()
                        st = resolved_path.stat()
                    except (OSError, RuntimeError):
                        continue
                    if resolved_path.suffix.lower() not in extensions:
                        continue
                    if takes_root is not None and resolved_path.is_relative_to(takes_root):
                        continue  # App-managed references are not library candidates.
                    if (source == "sample" and resolved_path.parent == cache_root
                            and _PREVIEW_FILENAME.fullmatch(resolved_path.name)):
                        continue  # Do not feed generated preset previews back in as samples.
                    resolved = str(resolved_path)
                    norm_key = (source, os.path.normcase(os.path.normpath(resolved)))
                    if norm_key in seen_keys:
                        continue
                    matched = match_library_entry(resolved, source, entries)
                    if matched is None:
                        continue  # Symlink target outside the enabled roots for this source.
                    seen_keys.add(norm_key)
                    eff_lib_name = matched[2]
                    file_mtime = float(st.st_mtime)
                    file_size = int(st.st_size)

                    prev = existing_by_key.get(norm_key)
                    if prev is None:
                        preview_wav = resolved if source == "sample" else str(
                            _preview_path_for(self.config.cache_dir, resolved_path)
                        )
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO presets
                            (preset_path, preset_name, synth, source, library_name, extension, preview_wav,
                             anchor_wavs, anchor_notes, embedding_count, status, error, file_mtime, file_size, updated_at)
                            VALUES (?, ?, 'serum2', ?, ?, ?, ?, '[]', '[]', 1, 'pending', '', ?, ?, ?)
                            """,
                            (
                                resolved,
                                resolved_path.stem,
                                source,
                                eff_lib_name,
                                resolved_path.suffix,
                                preview_wav,
                                file_mtime,
                                file_size,
                                now,
                            ),
                        )
                        if cur.rowcount > 0:
                            inserted += 1
                        continue

                    row_id = int(prev["id"])
                    if str(prev["library_name"]) != eff_lib_name:
                        conn.execute(
                            "UPDATE presets SET library_name = ?, updated_at = ? WHERE id = ?",
                            (eff_lib_name, now, row_id),
                        )
                        renamed += 1

                    old_size = int(prev["file_size"]) if prev["file_size"] is not None else -1
                    old_mtime = float(prev["file_mtime"] or 0.0)
                    old_hash = str(prev["file_hash"] or "")
                    row_status = str(prev["status"])

                    file_changed = False
                    stat_update_needed = False
                    if old_size >= 0:
                        if old_size != file_size or old_mtime != file_mtime:
                            stat_update_needed = True
                            try:
                                new_hash = _file_sha256(resolved_path)
                            except OSError:
                                continue  # Retry the stat/hash check on the next scan.
                            file_changed = new_hash != old_hash
                    else:
                        # First scan after adding file_mtime/file_size columns: verify existing
                        # indexed rows against stored file_hash once without invalidating unchanged ones.
                        stat_update_needed = True
                        if old_hash and row_status == "indexed":
                            try:
                                new_hash = _file_sha256(resolved_path)
                            except OSError:
                                continue
                            if new_hash != old_hash:
                                file_changed = True

                    if file_changed:
                        if source == "preset":
                            stale_files.extend(Path(p) for p in json.loads(prev["anchor_wavs"] or "[]"))
                        conn.execute(
                            """
                            UPDATE presets
                            SET status = 'pending', embedding = NULL, fingerprints = NULL, timbre_embs = NULL,
                                anchor_wavs = '[]', anchor_notes = '[]', file_hash = '', content_hash = '',
                                error = '', file_mtime = ?, file_size = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (file_mtime, file_size, now, row_id),
                        )
                        modified += 1
                    elif stat_update_needed:
                        conn.execute(
                            "UPDATE presets SET file_mtime = ?, file_size = ? WHERE id = ?",
                            (file_mtime, file_size, row_id),
                        )

            for norm_key, prev in existing_by_key.items():
                if norm_key in seen_keys:
                    continue
                preset_path_str = str(prev["preset_path"])
                source = prev["source"]
                path = Path(preset_path_str)
                configured_roots = [entry for entry in entries if match_library_entry(preset_path_str, source, [entry])]
                if not any(entry[3] for entry in configured_roots):
                    continue
                if path.is_file() and any(
                    not entry[3] or policies[entry[1]].allows(path.parent, source)
                    for entry in configured_roots
                ):
                    continue
                conn.execute("DELETE FROM presets WHERE id = ?", (int(prev["id"]),))
                removed += 1
                if prev["source"] == "preset":
                    stale_files.extend(Path(p) for p in json.loads(prev["anchor_wavs"] or "[]"))

            conn.commit()

        for sf_path in stale_files:
            self._remove_anchor(sf_path)

        self._last_scan_stats = {
            "added": inserted,
            "modified": modified,
            "removed": removed,
            "renamed": renamed,
        }
        return inserted

    def reset_failed_to_pending(self) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE presets SET status = 'pending', error = '', updated_at = ? WHERE status = 'failed'",
                (time.time(),),
            )
            conn.commit()
            return cur.rowcount

    def _update_row(
        self,
        row_id: int,
        status: str,
        preview_wav: str | None = None,
        anchor_wavs: list[str] | None = None,
        anchor_notes: list[int] | None = None,
        error: str = "",
        preview_note: int | None = None,
    ) -> None:
        with self._connect() as conn:
            if preview_note is not None:
                conn.execute("UPDATE presets SET preview_note = ? WHERE id = ?", (int(preview_note), row_id))
            if preview_wav is not None:
                if anchor_notes is not None:
                    conn.execute(
                        "UPDATE presets SET status = ?, preview_wav = ?, anchor_wavs = ?, anchor_notes = ?, error = ?, updated_at = ? WHERE id = ?",
                        (
                            status,
                            preview_wav,
                            json.dumps(anchor_wavs or []),
                            json.dumps([int(n) for n in anchor_notes]),
                            error,
                            time.time(),
                            row_id,
                        ),
                    )
                else:
                    conn.execute(
                        "UPDATE presets SET status = ?, preview_wav = ?, anchor_wavs = ?, error = ?, updated_at = ? WHERE id = ?",
                        (status, preview_wav, json.dumps(anchor_wavs or []), error, time.time(), row_id),
                    )
            else:
                conn.execute(
                    "UPDATE presets SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                    (status, error, time.time(), row_id),
                )
            conn.commit()

    def _remove_anchor(self, path: Path) -> None:
        try:
            if path.suffix == ".npz" and path.parent.resolve() == self.anchor_dir.resolve():
                path.unlink(missing_ok=True)
        except (OSError, RuntimeError):
            pass

    def _run_render_batch(
        self,
        synth_kind: str,
        items: list[dict[str, Any]],
        stop_event: threading.Event | None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        if synth_kind != "serum2":
            raise ValueError(f"Unsupported render host: {synth_kind}")
        plugin_path = self.config.serum2_plugin_path
        if plugin_path is None or not is_serum2_plugin(plugin_path) or not plugin_path.exists():
            msg = f"Plugin not configured or missing for {synth_kind}: {plugin_path}"
            for item in items:
                self._update_row(item["id"], "failed", error=msg)
            if progress_cb:
                progress_cb({**self.get_counts(), "log": msg})
            return

        idx = 0
        init_failures = 0
        last_init_error = ""
        while idx < len(items):
            if stop_event is not None and stop_event.is_set():
                break
            if init_failures >= 2:
                # The host failed to start twice in a row: it will not start for the rest either
                reason = f" ({last_init_error})" if last_init_error else ""
                err_msg = f"Host initialization failed twice for {synth_kind}{reason}; skipped the rest of this batch"
                for rem in items[idx:]:
                    self._update_row(rem["id"], "failed", error=err_msg)
                idx = len(items)
                if progress_cb:
                    progress_cb({**self.get_counts(), "log": err_msg})
                break

            sub_items = items[idx:]
            job = {
                "synth": synth_kind,
                "plugin_path": str(plugin_path),
                "sample_rate": self.config.sample_rate,
                "note_midi": self.config.note_midi,
                "note_velocity": self.config.note_velocity,
                "note_duration": self.config.note_duration,
                "tail_duration": self.config.tail_duration,
                "anchor_dir": str(self.anchor_dir),
                "items": sub_items,
            }
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", encoding="utf-8", delete=False
            ) as tf:
                json.dump(job, tf)
                manifest_path = Path(tf.name)

            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "src.render_worker", str(manifest_path)],
                cwd=str(PROJECT_ROOT),
                # On Windows the worker watches SERUM_FINDER_PARENT_PID via WaitForSingleObject
                # (avoiding synchronous stdin pipe locks); POSIX keeps the stdin-EOF pipe open.
                stdin=subprocess.DEVNULL if sys.platform == "win32" else subprocess.PIPE,
                env={
                    **os.environ,
                    **_WORKER_THREAD_ENV,
                    "PYTHONUTF8": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "SERUM_FINDER_PARENT_PID": str(os.getpid()),
                    "SERUM_FINDER_PARENT_PIPE": "1",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                # Below-normal priority so indexing yields to the DAW and the rest of the desktop
                # (it still uses all idle CPU). The venv launcher's child inherits this class.
                # POSIX lowers its own priority via os.nice() in src/render_worker.py.
                creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            )

            line_queue: queue.Queue[str | None] = queue.Queue()
            # Drain stderr continuously: an unread pipe fills up (a few KB of Serum/JUCE
            # logging) and blocks the worker until the render timeout kills it.
            stderr_tail: collections.deque[str] = collections.deque(maxlen=20)

            def _reader() -> None:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line_queue.put(raw_line)
                line_queue.put(None)

            def _stderr_reader() -> None:
                assert proc.stderr is not None
                for err_line in proc.stderr:
                    stderr_tail.append(err_line.rstrip())

            reader_t = threading.Thread(target=_reader, daemon=True)
            stderr_t = threading.Thread(target=_stderr_reader, daemon=True)
            reader_t.start()
            stderr_t.start()

            ready = False
            processed_in_worker = 0
            try:
                while idx < len(items):
                    if stop_event is not None and stop_event.is_set():
                        proc.kill()
                        break

                    per_item_budget = float(self.config.render_timeout_sec) + float(len(ANCHOR_NOTES) * 3)
                    timeout_sec = 60.0 if not ready else per_item_budget
                    # Wait in short slices so a stop request is honoured within ~0.5 s
                    deadline = time.monotonic() + timeout_sec
                    raw_line = None
                    got_line = False
                    while True:
                        if stop_event is not None and stop_event.is_set():
                            break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        try:
                            raw_line = line_queue.get(timeout=min(0.5, remaining))
                            got_line = True
                            break
                        except queue.Empty:
                            continue
                    if not got_line and stop_event is not None and stop_event.is_set():
                        proc.kill()
                        break
                    if not got_line:
                        proc.kill()
                        if not ready:
                            init_failures += 1
                            last_init_error = f"Host initialization timed out for {synth_kind}"
                            if progress_cb:
                                progress_cb({**self.get_counts(), "log": f"{last_init_error} (attempt {init_failures}/2)"})
                            if init_failures < 2 and (stop_event is None or not stop_event.is_set()):
                                time.sleep(1.0)
                        else:
                            cur_item = items[idx]
                            err_msg = f"Render timed out (>{timeout_sec:.0f}s): {Path(cur_item['preset_path']).name}"
                            self._update_row(cur_item["id"], "failed", error=err_msg)
                            if progress_cb:
                                progress_cb({**self.get_counts(), "log": err_msg})
                            idx += 1
                        break

                    if raw_line is None:
                        # stdout closed: the worker is exiting. Wait for its exit code and drain stderr
                        # before reading stderr_tail.
                        try:
                            code = proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            code = proc.wait()
                        stderr_t.join(timeout=1.0)
                        detail = f": {stderr_tail[-1]}" if stderr_tail else ""
                        if not ready:
                            init_failures += 1
                            last_init_error = f"Worker exited before ready (code {code}){detail}"
                            if progress_cb:
                                progress_cb({**self.get_counts(), "log": f"{last_init_error} (attempt {init_failures}/2)"})
                            if init_failures < 2 and (stop_event is None or not stop_event.is_set()):
                                time.sleep(1.0)
                        elif idx < len(items):
                            cur_item = items[idx]
                            err_msg = (
                                f"Worker exited (code {code}) on {Path(cur_item['preset_path']).name}{detail}"
                            )
                            self._update_row(cur_item["id"], "failed", error=err_msg)
                            if progress_cb:
                                progress_cb({**self.get_counts(), "log": err_msg})
                            idx += 1
                        break

                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    try:
                        msg = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    ev = msg.get("event")
                    if ev == "ready":
                        ready = True
                        init_failures = 0
                        last_init_error = ""
                        stderr_tail.clear()
                        continue
                    if ev == "init_error":
                        err_msg = f"Host init error ({synth_kind}): {msg.get('error')}"
                        for rem in items[idx:]:
                            self._update_row(rem["id"], "failed", error=err_msg)
                        idx = len(items)
                        if progress_cb:
                            progress_cb({**self.get_counts(), "log": err_msg})
                        break
                    if ev == "item":
                        cur_item = items[idx]
                        st = msg.get("status", "failed")
                        if st == "rendered":
                            raw_notes = msg.get("anchor_notes")
                            parsed_notes = [int(n) for n in raw_notes] if isinstance(raw_notes, list) else []
                            self._update_row(
                                cur_item["id"],
                                "rendered",
                                preview_wav=msg.get("preview_wav"),
                                anchor_wavs=[msg["features_path"]] if msg.get("features_path") else [],
                                anchor_notes=parsed_notes,
                                preview_note=msg.get("preview_note"),
                            )
                        else:
                            self._update_row(cur_item["id"], "failed", error=str(msg.get("error", "Render failed")))
                        idx += 1
                        processed_in_worker += 1
                        stderr_tail.clear()
                        if progress_cb:
                            name = Path(cur_item["preset_path"]).name
                            log_line = f"[{synth_kind}] {st}: {name}" + (
                                f" ({msg.get('error')})" if st == "failed" else ""
                            )
                            progress_cb({**self.get_counts(), "current_preset": name, "log": log_line})
            finally:
                try:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
                reader_t.join(timeout=1.0)
                stderr_t.join(timeout=1.0)
                for pipe in (proc.stdout, proc.stderr, proc.stdin):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
                manifest_path.unlink(missing_ok=True)

            if processed_in_worker == 0 and idx >= len(items):
                break

    def _embed_rendered(
        self,
        stop_event: threading.Event | None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
    ) -> int:
        """Attach rendered fingerprints, ONNX timbre embeddings, and preview CLAP embeddings."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, preset_path, preset_name, preview_wav, anchor_wavs,
                       COALESCE(anchor_notes, '[]') AS anchor_notes
                FROM presets
                WHERE status = 'rendered' AND synth = 'serum2' AND source = 'preset'
                ORDER BY id ASC
                """
            ).fetchall()

        entries = active_library_entries(self.config)
        rows = [r for r in rows if match_library_entry(r["preset_path"], "preset", entries)]
        if not rows:
            return 0

        if progress_cb:
            progress_cb(
                {
                    **self.get_counts(),
                    "current_preset": "Loading CLAP + timbre models...",
                    "log": f"Embedding {len(rows)} rendered presets...",
                }
            )

        # Pre-load models before touching any rows or .npz files so model-init failures
        # (missing weights, offline HF cache miss, OOM) never mark rendered presets failed
        # or delete their rendered .npz artefacts.
        assert self.embedder is not None and self.timbre is not None
        if hasattr(self.embedder, "load"):
            self.embedder.load()
        if hasattr(self.timbre, "load"):
            self.timbre.load()

        embedded_total = 0
        batch_size = 16
        for start in range(0, len(rows), batch_size):
            if stop_event is not None and stop_event.is_set():
                break

            ready: list[tuple[sqlite3.Row, np.ndarray, np.ndarray, list[int], Path, np.ndarray | None]] = []
            use_predecoded = hasattr(self.embedder, "embed_waveforms")

            for r in rows[start : start + batch_size]:
                feat_paths = [Path(p) for p in json.loads(str(r["anchor_wavs"] or "[]"))]
                preview = Path(str(r["preview_wav"]))
                fps: np.ndarray | None = None
                clips: np.ndarray | None = None
                anchor_notes: list[int] = []
                try:
                    db_notes = json.loads(str(r["anchor_notes"] or "[]"))
                    if isinstance(db_notes, list):
                        anchor_notes = [int(n) for n in db_notes]
                except Exception:
                    anchor_notes = []

                if feat_paths and feat_paths[0].suffix == ".npz" and feat_paths[0].is_file():
                    try:
                        with np.load(str(feat_paths[0]), allow_pickle=False) as d:
                            fps = np.asarray(d["fingerprints"], dtype=np.float16).reshape(-1, FEATURE_DIM)
                            clips = np.asarray(d["clips"], dtype=np.float16).reshape(-1, TIMBRE_CLIP_SAMPLES)
                            if "anchor_notes" in d:
                                anchor_notes = [int(n) for n in np.asarray(d["anchor_notes"]).ravel().tolist()]
                    except Exception:
                        fps, clips = None, None
                if (
                    fps is None
                    or clips is None
                    or fps.shape[0] == 0
                    or fps.shape[0] != clips.shape[0]
                    or not preview.is_file()
                ):
                    # Missing/legacy/corrupt artefacts: delete corrupt .npz and render this preset again
                    if feat_paths:
                        self._remove_anchor(feat_paths[0])
                    self._update_row(int(r["id"]), "pending", preview_wav=str(preview), anchor_wavs=[], anchor_notes=[])
                    continue

                decoded_wf: np.ndarray | None = None
                if use_predecoded:
                    try:
                        decoded_wf = load_and_preprocess_audio(preview, apply_dereverb=False)
                    except (InvalidAudioError, OSError) as audio_exc:
                        err_msg = f"Embed audio error ({type(audio_exc).__name__}): {audio_exc}"
                        self._update_row(int(r["id"]), "failed", error=err_msg)
                        self._remove_anchor(feat_paths[0])
                        if progress_cb:
                            progress_cb({**self.get_counts(), "log": f"{r['preset_name']}: {err_msg}"})
                        continue

                ready.append((r, fps, clips, anchor_notes, feat_paths[0], decoded_wf))

            if not ready:
                continue

            try:
                if use_predecoded:
                    clap_vecs = self.embedder.embed_waveforms([wf for _, _, _, _, _, wf in ready if wf is not None])
                else:
                    clap_vecs = self.embedder.embed_batch(
                        [Path(str(r["preview_wav"])) for r, _, _, _, _, _ in ready],
                        batch_size=16,
                        apply_dereverb=False,
                    )
                all_clips = np.vstack([clips for _, _, clips, _, _, _ in ready]).astype(np.float32)
                all_timbre = self.timbre.embed_waveforms(all_clips, batch_size=64).astype(np.float16)
                per_item_embs: list[
                    tuple[sqlite3.Row, np.ndarray, np.ndarray, list[int], Path, np.ndarray, np.ndarray]
                ] = []
                t_offset = 0
                for (r, fps, clips, notes, feat_path, _wf), clap_vec in zip(ready, clap_vecs):
                    n_anc = int(clips.shape[0])
                    t_embs = all_timbre[t_offset : t_offset + n_anc]
                    t_offset += n_anc
                    per_item_embs.append((r, fps, clips, notes, feat_path, clap_vec, t_embs))
            except (InvalidAudioError, OSError) as batch_audio_exc:
                # Per-file audio failure in embed_batch fallback: isolate bad files without losing good ones
                per_item_embs = []
                for r, fps, clips, notes, feat_path, _wf in ready:
                    try:
                        clap_vec = self.embedder.embed_batch(
                            [Path(str(r["preview_wav"]))], batch_size=1, apply_dereverb=False
                        )[0]
                        t_embs = self.timbre.embed_waveforms(
                            clips.astype(np.float32), batch_size=64
                        ).astype(np.float16)
                        per_item_embs.append((r, fps, clips, notes, feat_path, clap_vec, t_embs))
                    except (InvalidAudioError, OSError) as item_exc:
                        err_msg = f"Embed error ({type(item_exc).__name__}): {item_exc}"
                        self._update_row(int(r["id"]), "failed", error=err_msg)
                        self._remove_anchor(feat_path)
                        if progress_cb:
                            progress_cb(
                                {**self.get_counts(), "log": f"{r['preset_name']}: {err_msg} (batch: {batch_audio_exc})"}
                            )
            except Exception as model_exc:
                # Model/OOM/runtime failure: NEVER delete .npz files or mark rendered presets failed.
                if progress_cb:
                    progress_cb(
                        {
                            **self.get_counts(),
                            "log": f"Model embedding failed ({type(model_exc).__name__}): {model_exc}; rendered artefacts preserved.",
                        }
                    )
                raise

            if not per_item_embs:
                continue

            now = time.time()
            with self._connect() as conn:
                for r, fps, _clips, notes, _feat_path, clap_vec, t_embs in per_item_embs:
                    conn.execute(
                        """
                        UPDATE presets
                        SET status = 'indexed', embedding = ?, fingerprints = ?, timbre_embs = ?, embedding_count = ?,
                            anchor_wavs = '[]', anchor_notes = ?, error = '', updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            clap_vec.astype(np.float32).tobytes(),
                            fps.tobytes(),
                            t_embs.tobytes(),
                            int(fps.shape[0]),
                            json.dumps(notes if len(notes) == int(fps.shape[0]) else []),
                            now,
                            int(r["id"]),
                        ),
                    )
                conn.commit()
            for _r, _fps, _clips, _notes, feat_path, _cv, _te in per_item_embs:
                self._remove_anchor(feat_path)

            embedded_total += len(per_item_embs)
            if progress_cb:
                last_name = str(per_item_embs[-1][0]["preset_name"])
                progress_cb(
                    {
                        **self.get_counts(),
                        "current_preset": f"Embedded {last_name}",
                        "log": f"Embedded batch {start + 1}..{start + len(ready)} / {len(rows)}",
                    }
                )
        return embedded_total

    def _embed_samples(
        self,
        rows: list[sqlite3.Row],
        stop_event: threading.Event | None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
    ) -> int:
        """Store each original audio file as one non-pitched anchor in the shared index."""
        assert self.embedder is not None and self.timbre is not None
        ready = []
        for row in rows:
            if stop_event is not None and stop_event.is_set():
                break
            path = Path(row["preset_path"])
            try:
                before = path.stat()
                audio, sr = librosa.load(
                    str(path), sr=None, mono=True, duration=self.config.max_query_duration_sec or 20.0
                )
                if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
                    raise InvalidAudioError("Sample is silent, empty or contains NaN/Inf.")
                file_hash = _file_sha256(path)
                after = path.stat()
                if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
                    continue  # Do not commit features against bytes edited during the read.
                feature_audio = F.to_mono_feature_sr(audio, int(sr))
                if not feature_audio.size or np.max(np.abs(feature_audio)) < 1e-5:
                    raise InvalidAudioError("Sample is silent after resampling.")
                fp = F.fingerprint(F.spectrogram(feature_audio))
                clap_audio = preprocess_clap_waveform(audio, sr=int(sr), apply_dereverb=False)
            except (OSError, EOFError, ValueError, RuntimeError) as exc:
                self._update_row(row["id"], "failed", error=str(exc))
                if progress_cb:
                    progress_cb({**self.get_counts(), "log": f"[sample] failed: {path.name} ({exc})"})
                continue
            ready.append((row, file_hash, feature_audio, fp, clap_audio))

        if not ready:
            return 0
        # Model failures leave the batch pending rather than blaming valid audio files.
        clap_vecs = self.embedder.embed_waveforms([r[4] for r in ready])
        timbre_vecs = self.timbre.embed_waveforms([r[2] for r in ready])
        with self._connect() as conn:
            for (row, file_hash, _, fp, _), clap, timbre in zip(ready, clap_vecs, timbre_vecs, strict=True):
                conn.execute(
                    """
                    UPDATE presets SET status = 'indexed', embedding = ?, fingerprints = ?, timbre_embs = ?,
                        embedding_count = 1, file_hash = ?, error = '', updated_at = ? WHERE id = ?
                    """,
                    (clap.astype(np.float32).tobytes(), fp.astype(np.float16).tobytes(),
                     timbre.astype(np.float16).tobytes(), file_hash, time.time(), row["id"]),
                )
        if progress_cb:
            progress_cb({**self.get_counts(), "current_preset": Path(ready[-1][0]["preset_path"]).name,
                         "log": f"Indexed {len(ready)} samples."})
        return len(ready)

    def _recover_from_oom(self, progress_cb: Callable[[dict[str, Any]], None] | None, what: str) -> None:
        """Free what Python can and give the OS a moment to reclaim killed workers' memory."""
        gc.collect()
        if progress_cb:
            try:
                progress_cb({**self.get_counts(), "log": f"Low memory while {what}{_free_memory_note()}."})
            except MemoryError:
                pass
        time.sleep(_OOM_BACKOFF_SEC)
        gc.collect()

    def _embed_rendered_oom_safe(
        self,
        stop_event: threading.Event | None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
    ) -> int:
        """_embed_rendered, retried once after freeing memory. Rendered artefacts survive either way."""
        try:
            return self._embed_rendered(stop_event=stop_event, progress_cb=progress_cb)
        except MemoryError:
            self._recover_from_oom(progress_cb, "embedding; retrying")
            return self._embed_rendered(stop_event=stop_event, progress_cb=progress_cb)

    def _still_pending(self, chunks: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
        """The items of these chunks whose DB status is still 'pending' (not rendered/failed yet)."""
        ids = [int(it["id"]) for items in chunks for it in items]
        if not ids:
            return []
        with self._connect() as conn:
            pending = {
                int(r[0])
                for r in conn.execute(
                    f"SELECT id FROM presets WHERE status = 'pending' AND id IN ({','.join('?' * len(ids))})",
                    ids,
                ).fetchall()
            }
        return [left for items in chunks if (left := [it for it in items if int(it["id"]) in pending])]

    def export_index(self, compute_hub_stats: bool = True) -> int:
        """Atomically export timbre.npy + fingerprints.npy + clap.npy + hub_mean.npy + metadata.json."""
        with self._connect() as conn:
            row_ver = conn.execute("SELECT value FROM meta WHERE key = 'feature_version'").fetchone()
            if row_ver is not None and int(row_ver["value"]) != FEATURE_VERSION:
                raise RuntimeError(
                    f"Refusing to export index: database feature_version={row_ver['value']} != {FEATURE_VERSION}."
                )
            rows = conn.execute(
                """
                SELECT id, preset_path, preset_name, synth, source, extension, preview_wav,
                       embedding, fingerprints, timbre_embs, file_hash, content_hash,
                       COALESCE(anchor_notes, '[]') AS anchor_notes,
                       COALESCE(preview_note, 60) AS preview_note
                FROM presets
                WHERE status = 'indexed' AND synth = 'serum2'
                      AND embedding IS NOT NULL AND fingerprints IS NOT NULL AND timbre_embs IS NOT NULL
                ORDER BY id ASC
                """
            ).fetchall()

        active_entries = active_library_entries(self.config)
        note_to_slot = {int(n): i for i, n in enumerate(ANCHOR_NOTES)}
        presets_meta: list[dict[str, Any]] = []
        anchor_to_preset: list[int] = []
        anchor_slots: list[int] = []
        fp_chunks: list[np.ndarray] = []
        timbre_chunks: list[np.ndarray] = []
        clap_vecs: list[np.ndarray] = []
        hashes: list[tuple[str, str]] = []
        preset_indices: list[int] = []
        hash_updates: list[tuple[str, str, int]] = []

        for r in rows:
            preset_path_str = str(r["preset_path"])
            source = r["source"]
            matched_lib = match_library_entry(preset_path_str, source, active_entries)
            if matched_lib is None:
                continue
            _lib_prefix, lib_root, lib_name, lib_is_dir, _source = matched_lib
            if (source == "sample" or lib_is_dir) and not os.path.isfile(preset_path_str):
                # A sample must be playable from the original; preserve offline preset previews.
                continue
            fps = np.frombuffer(r["fingerprints"], dtype=np.float16)
            t_embs = np.frombuffer(r["timbre_embs"], dtype=np.float16)
            clap = np.frombuffer(r["embedding"], dtype=np.float32)
            if (
                fps.size == 0
                or fps.size % FEATURE_DIM != 0
                or t_embs.size % TIMBRE_DIM != 0
                or clap.size == 0
            ):
                continue
            fps = fps.reshape(-1, FEATURE_DIM)
            t_embs = t_embs.reshape(-1, TIMBRE_DIM)
            if fps.shape[0] != t_embs.shape[0]:
                continue
            synth_str = str(r["synth"])
            file_hash = str(r["file_hash"] or "")
            content_hash = str(r["content_hash"] or "")
            if source == "preset" and (not file_hash or not content_hash):
                try:
                    file_hash, content_hash = compute_preset_hashes(Path(preset_path_str), synth_str)
                except OSError:
                    pass
                if file_hash or content_hash:
                    hash_updates.append((file_hash, content_hash, int(r["id"])))

            try:
                rel_path = Path(os.path.relpath(preset_path_str, str(lib_root))).as_posix()
            except ValueError:
                rel_path = Path(preset_path_str).name

            n_anc = int(fps.shape[0])
            stored_notes: list[int] = []
            try:
                raw_notes = json.loads(str(r["anchor_notes"] or "[]"))
                if isinstance(raw_notes, list):
                    stored_notes = [int(n) for n in raw_notes]
            except Exception:
                stored_notes = []
            if len(stored_notes) == n_anc and all(n in note_to_slot for n in stored_notes):
                preset_slots = [note_to_slot[n] for n in stored_notes]
            elif n_anc == len(ANCHOR_NOTES):
                preset_slots = list(range(len(ANCHOR_NOTES)))
            else:
                preset_slots = [-1] * n_anc

            preset_idx = len(presets_meta)
            presets_meta.append(
                {
                    "preset_path": preset_path_str,
                    "rel_path": rel_path,
                    "preset_name": str(r["preset_name"]),
                    "synth": synth_str,
                    "source": source,
                    "file_hash": file_hash,
                    "library_name": lib_name,
                    "extension": str(r["extension"]),
                    "preview_wav": preset_path_str if source == "sample" else str(r["preview_wav"]),
                    "preview_note": int(r["preview_note"]),
                }
            )
            if source == "preset":
                preset_indices.append(preset_idx)
                hashes.append((file_hash, content_hash))
            fp_chunks.append(fps)
            timbre_chunks.append(t_embs)
            clap_vecs.append(clap)
            anchor_to_preset.extend([preset_idx] * n_anc)
            anchor_slots.extend(preset_slots)

        if hash_updates:
            with self._connect() as conn:
                conn.executemany(
                    "UPDATE presets SET file_hash = ?, content_hash = ? WHERE id = ?",
                    hash_updates,
                )
                conn.commit()

        group_ids, groups = group_duplicates(
            hashes, [fp_chunks[i] for i in preset_indices], expected_anchors=len(ANCHOR_NOTES)
        )
        duplicate_groups = [[preset_indices[i] for i in members] for members in groups]
        for i, item in enumerate(presets_meta):
            item["group_id"] = len(group_ids) + i  # Samples are always independent results.
        for i, gid in zip(preset_indices, group_ids):
            presets_meta[i]["group_id"] = int(gid)

        fp_mat = np.concatenate(fp_chunks, axis=0) if fp_chunks else np.zeros((0, FEATURE_DIM), dtype=np.float16)
        timbre_mat = (
            np.concatenate(timbre_chunks, axis=0) if timbre_chunks else np.zeros((0, TIMBRE_DIM), dtype=np.float16)
        )
        clap_mat = np.vstack(clap_vecs).astype(np.float32) if clap_vecs else np.zeros((0, 512), dtype=np.float32)
        hub_mean = np.zeros(timbre_mat.shape[0], dtype=np.float32)  # zeros = CSLS off for search
        if timbre_mat.shape[0] and (compute_hub_stats or timbre_mat.shape[0] <= _HUB_MIDRUN_MAX_ANCHORS):
            gids = np.asarray([m["group_id"] for m in presets_meta], dtype=np.int64)
            for rows in (_HUB_CHUNK_ROWS, _HUB_CHUNK_ROWS_LOW_MEM):
                try:
                    hub_mean = compute_csls_hub_mean(
                        timbre_mat, np.asarray(anchor_to_preset, dtype=np.int64), gids, chunk_size=rows
                    )
                    break
                except MemoryError:
                    gc.collect()
        idx = self.config.index_dir
        tmp_suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_paths: list[tuple[Path, Path]] = []
        try:
            for name, arr in (
                ("timbre.npy", timbre_mat), ("fingerprints.npy", fp_mat), ("clap.npy", clap_mat),
                ("hub_mean.npy", hub_mean),
            ):
                tmp_file = idx / f"{name}{tmp_suffix}"
                tmp_paths.append((tmp_file, idx / name))
                with open(tmp_file, "wb") as f:
                    np.save(f, arr)
            meta_payload = {
                "feature_version": FEATURE_VERSION,
                "timbre_dim": TIMBRE_DIM,
                "presets": presets_meta,
                "anchor_to_preset": anchor_to_preset,
                "anchor_slots": anchor_slots,
                "duplicate_groups": duplicate_groups,
            }
            meta_tmp = idx / f"metadata.json{tmp_suffix}"
            tmp_paths.append((meta_tmp, idx / "metadata.json"))
            meta_tmp.write_text(json.dumps(meta_payload, separators=(",", ":")), encoding="utf-8")

            # metadata.json last: the search engine reloads when it changes
            for src_tmp, dst_final in tmp_paths:
                atomic_replace(src_tmp, dst_final)
        except BaseException:
            for src_tmp, _dst in tmp_paths:
                src_tmp.unlink(missing_ok=True)
            raise
        (idx / "embeddings.npy").unlink(missing_ok=True)  # pre-v2 index file
        return len(presets_meta)

    def run(
        self,
        limit: int | None = None,
        retry_failed: bool = False,
        stop_event: threading.Event | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, int]:
        """Scan both sources, resume pending features, and publish the mixed index."""
        migrated = self._ensure_feature_version(progress_cb=progress_cb)
        config_changed = self._sync_pipeline_config()
        added = self.scan_libraries()
        scan_stats = dict(self._last_scan_stats)
        if retry_failed:
            self.reset_failed_to_pending()

        if progress_cb:
            extras: list[str] = [f"+{added} new"]
            if scan_stats["modified"]:
                extras.append(f"~{scan_stats['modified']} modified")
            if scan_stats["removed"]:
                extras.append(f"-{scan_stats['removed']} removed")
            if scan_stats["renamed"]:
                extras.append(f"{scan_stats['renamed']} renamed")
            progress_cb({**self.get_counts(), "log": f"Library scan complete ({', '.join(extras)})."})

        if migrated or config_changed or scan_stats["modified"] or scan_stats["removed"] or scan_stats["renamed"]:
            self.export_index(compute_hub_stats=False)  # Never serve invalidated features if subsequent model loading fails.
        dirty = False
        last_export_t = time.monotonic()

        # Embed any leftover rendered rows from an interrupted run first so rows with
        # missing/corrupt .npz artefacts are reset to 'pending' and rendered in this same run.
        if stop_event is None or not stop_event.is_set():
            if self._embed_rendered_oom_safe(stop_event, progress_cb) > 0:
                dirty = True

        entries = active_library_entries(self.config)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, preset_path, source, preview_wav FROM presets "
                "WHERE status = 'pending' AND synth = 'serum2' ORDER BY id ASC"
            ).fetchall()

        active_rows = [r for r in rows if match_library_entry(r["preset_path"], r["source"], entries)]
        if limit is not None and limit > 0:
            active_rows = active_rows[: int(limit)]

        def publish_if_due() -> None:
            nonlocal dirty, last_export_t
            now_mono = time.monotonic()
            if dirty and (not (self.config.index_dir / "metadata.json").is_file()
                          or now_mono - last_export_t >= _MID_RUN_EXPORT_INTERVAL_SEC):
                self.export_index(compute_hub_stats=False)
                dirty = False
                last_export_t = time.monotonic()

        samples = [r for r in active_rows if r["source"] == "sample"]
        for start in range(0, len(samples), 16):
            if stop_event is not None and stop_event.is_set():
                break
            if self._embed_samples(samples[start : start + 16], stop_event, progress_cb):
                dirty = True
            publish_if_due()

        render_items = [
            {"id": r["id"], "preset_path": r["preset_path"], "output_wav": r["preview_wav"]}
            for r in active_rows if r["source"] == "preset"
        ]
        chunk_size = max(1, int(self.config.batch_size_per_worker))
        chunk_queue: collections.deque[list[dict[str, Any]]] = collections.deque(
            render_items[i : i + chunk_size] for i in range(0, len(render_items), chunk_size)
        )

        # Render in rounds and periodically publish the index so search works while indexing
        # without rewriting hundreds of megabytes on every short batch. The worker count is
        # re-checked against free memory every round (the CLAP/timbre models stay loaded in this
        # process after the first embed), and halved after an out-of-memory error.
        worker_cap = self.config.cpu_render_workers()
        last_workers = 0
        consecutive_oom = 0
        while chunk_queue:
            if stop_event is not None and stop_event.is_set():
                break
            workers = max(1, min(worker_cap, self.config.effective_render_workers()))
            if progress_cb and workers != last_workers:
                progress_cb({**self.get_counts(), "log": f"Rendering with {workers} parallel workers{_free_memory_note()}..."})
            last_workers = workers
            round_chunks = [chunk_queue.popleft() for _ in range(min(workers, len(chunk_queue)))]

            mem_error: MemoryError | None = None
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self._run_render_batch, "serum2", items, stop_event, progress_cb)
                    for items in round_chunks
                ]
                for fut in futures:
                    try:
                        fut.result()
                    except MemoryError as exc:
                        mem_error = exc
            if mem_error is not None:
                consecutive_oom += 1
                if workers <= 1 and consecutive_oom > _MAX_OOM_RETRIES:
                    raise mem_error
                worker_cap = max(1, workers // 2)
                self._recover_from_oom(progress_cb, f"rendering with {workers} workers; retrying with {worker_cap}")
                # Put back whatever this round did not get to, so nothing is skipped in this run
                chunk_queue.extendleft(reversed(self._still_pending(round_chunks)))
                continue

            if stop_event is None or not stop_event.is_set():
                try:
                    embedded = self._embed_rendered_oom_safe(stop_event, progress_cb)
                except MemoryError:
                    consecutive_oom += 1
                    if consecutive_oom > _MAX_OOM_RETRIES:
                        raise
                    worker_cap = max(1, workers // 2)
                    continue  # rendered rows stay 'rendered' and are embedded after the next round
                consecutive_oom = 0
                if embedded > 0:
                    dirty = True
                publish_if_due()

        stopped = stop_event is not None and stop_event.is_set()
        if not stopped:
            if self._embed_rendered_oom_safe(stop_event, progress_cb) > 0:
                dirty = True

        index_missing = not all(
            (self.config.index_dir / fname).is_file()
            for fname in ("timbre.npy", "fingerprints.npy", "clap.npy", "metadata.json")
        )
        counts = self.get_counts()
        if dirty or index_missing or not stopped:
            exported = self.export_index()
            counts = self.get_counts()
            if progress_cb:
                progress_cb({**counts, "current_preset": "", "log": f"Index saved ({exported} items ready)."})
        elif progress_cb:
            progress_cb({**counts, "current_preset": "", "log": "Indexing stopped."})
        return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch index samples and Serum 2 presets.")
    parser.add_argument("--limit", type=int, default=None, help="Max pending samples and presets to process in this run.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously failed samples and presets.")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Re-export index files (fingerprints/clap/metadata + duplicate groups) without rendering.",
    )
    parser.add_argument(
        "--json-progress",
        action="store_true",
        help="Print one JSON object per progress update (used by SoundDetoxSetup.exe).",
    )
    args = parser.parse_args()

    cfg = load_config()
    indexer = PresetIndexer(config=cfg)
    if args.export_only:
        exported = indexer.export_index()
        meta = json.loads((cfg.index_dir / "metadata.json").read_text(encoding="utf-8"))
        dup_groups = len(meta.get("duplicate_groups", []))
        print(f"Exported {exported} items ({dup_groups} duplicate groups).")
        return 0
    lock = threading.Lock()

    def _print_progress(info: dict[str, Any]) -> None:
        with lock:
            if args.json_progress:
                payload = {
                    k: info.get(k)
                    for k in ("total", "pending", "rendered", "indexed", "failed", "current_preset", "log")
                    if k in info
                }
                print(json.dumps(payload, ensure_ascii=True), flush=True)
            elif info.get("log"):
                line = str(info["log"])
                enc = sys.stdout.encoding or "utf-8"
                print(line.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)

    try:
        counts = indexer.run(limit=args.limit, retry_failed=args.retry_failed, progress_cb=_print_progress)
    except MemoryError:
        gc.collect()
        print(_OUT_OF_MEMORY_HELP, file=sys.stderr, flush=True)
        if args.json_progress:
            print(json.dumps({"log": _OUT_OF_MEMORY_HELP}, ensure_ascii=True), flush=True)
        return 1
    except Exception as exc:
        import traceback

        traceback.print_exc(file=sys.stderr)
        if args.json_progress:
            print(json.dumps({"log": f"Error ({type(exc).__name__}): {exc}"}, ensure_ascii=True), flush=True)
        return 1
    if args.json_progress:
        print(json.dumps({**counts, "done": True}), flush=True)
    else:
        print(f"Summary: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
