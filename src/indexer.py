"""Resumable batch preset indexer (multi-note rendering + timbre fingerprints + CLAP, SQLite/NPY index)."""

from __future__ import annotations

import argparse
import collections
import contextlib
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

import numpy as np

from config import PROJECT_ROOT, AppConfig, atomic_replace, load_config
from src.duplicates import compute_preset_hashes, group_duplicates
from src.embedder import ClapEmbedder
from src.features import ANCHOR_NOTES, FEATURE_DIM, FEATURE_VERSION, TIMBRE_DIM
from src.timbre import TIMBRE_CLIP_SAMPLES, TimbreEmbedder

SUPPORTED_EXTENSIONS = {".fxp", ".serumpreset"}


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return cleaned[:64] or "preset"


def _preview_path_for(cache_dir: Path, preset_path: Path) -> Path:
    digest = hashlib.sha1(str(preset_path).encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{digest}_{_safe_filename(preset_path.stem)}.wav"


def _effective_synth(preset_path: Path) -> str:
    """Route .fxp presets to Serum 1 host and .SerumPreset to Serum 2 host."""
    return "serum2" if preset_path.suffix.lower() == ".serumpreset" else "serum1"


class PresetIndexer:
    """Resumable SQLite-backed preset scanner, crash-isolated renderer, and CLAP indexer."""

    def __init__(
        self,
        config: AppConfig | None = None,
        embedder: ClapEmbedder | None = None,
        timbre: TimbreEmbedder | None = None,
    ) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self.timbre = timbre or TimbreEmbedder()
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        self.anchor_dir = self.config.cache_dir / "_anchors"
        self.anchor_dir.mkdir(parents=True, exist_ok=True)
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.config.index_dir / "presets.db"
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Connection that commits on success, rolls back on error and is always closed.

        (sqlite3's own `with conn:` only commits; it never closes the handle.)
        """
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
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
                    embedding_count INTEGER DEFAULT 1,
                    status TEXT NOT NULL DEFAULT 'pending',
                    error TEXT DEFAULT '',
                    embedding BLOB,
                    updated_at REAL NOT NULL
                )
                """
            )
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(presets)").fetchall()}
            if "anchor_wavs" not in cols:
                conn.execute("ALTER TABLE presets ADD COLUMN anchor_wavs TEXT DEFAULT '[]'")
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
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            row = conn.execute("SELECT value FROM meta WHERE key = 'feature_version'").fetchone()
            if row is None or int(row["value"]) != FEATURE_VERSION:
                # Index built with an older matching algorithm: everything must be re-rendered
                conn.execute(
                    "UPDATE presets SET status = 'pending', embedding = NULL, fingerprints = NULL, "
                    "timbre_embs = NULL, anchor_wavs = '[]', error = '' WHERE status IN ('indexed', 'rendered', 'failed')"
                )
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('feature_version', ?)", (str(FEATURE_VERSION),)
                )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_presets_status ON presets(status)")
            conn.commit()

    def get_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM presets GROUP BY status"
            ).fetchall()
        counts = {"total": 0, "pending": 0, "rendered": 0, "indexed": 0, "failed": 0}
        for row in rows:
            st = str(row["status"])
            cnt = int(row["cnt"])
            counts["total"] += cnt
            if st in counts:
                counts[st] = cnt
        return counts

    def scan_libraries(self) -> int:
        """Scan configured preset libraries and insert newly discovered presets as pending."""
        now = time.time()
        inserted = 0
        with self._connect() as conn:
            for lib in self.config.preset_libraries:
                if not lib.enabled or not lib.path.is_dir():
                    continue
                for path in sorted(lib.path.rglob("*")):
                    if not path.is_file():
                        continue
                    ext_lower = path.suffix.lower()
                    if ext_lower not in SUPPORTED_EXTENSIONS:
                        continue
                    resolved = str(path.resolve())
                    preview_wav = str(_preview_path_for(self.config.cache_dir, path.resolve()))
                    synth = _effective_synth(path)
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO presets
                        (preset_path, preset_name, synth, library_name, extension, preview_wav, anchor_wavs, embedding_count, status, error, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, '[]', 1, 'pending', '', ?)
                        """,
                        (
                            resolved,
                            path.stem,
                            synth,
                            lib.name,
                            path.suffix,
                            preview_wav,
                            now,
                        ),
                    )
                    if cur.rowcount > 0:
                        inserted += 1
            conn.commit()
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
        error: str = "",
    ) -> None:
        with self._connect() as conn:
            if preview_wav is not None:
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

    def _plugin_for_synth(self, synth_kind: str) -> Path | None:
        if synth_kind == "serum2":
            return self.config.serum2_plugin_path
        return self.config.serum1_plugin_path

    def _active_library_prefixes(self) -> list[str]:
        """Normalized directory prefixes for all enabled preset libraries in config."""
        prefixes: list[str] = []
        for lib in self.config.preset_libraries:
            if not lib.enabled:
                continue
            try:
                resolved = str(lib.path.resolve())
            except OSError:
                resolved = str(lib.path)
            norm = os.path.normcase(os.path.normpath(resolved))
            if not norm.endswith(os.sep):
                norm += os.sep
            prefixes.append(norm)
        return prefixes

    @staticmethod
    def _in_library_prefixes(preset_path: str, prefixes: list[str]) -> bool:
        if not prefixes:
            return False
        norm = os.path.normcase(os.path.normpath(preset_path))
        return any(norm.startswith(pref) for pref in prefixes)

    def _run_render_batch(
        self,
        synth_kind: str,
        items: list[dict[str, Any]],
        stop_event: threading.Event | None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        plugin_path = self._plugin_for_synth(synth_kind)
        if plugin_path is None or not plugin_path.exists():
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
                    "SERUM_FINDER_PARENT_PID": str(os.getpid()),
                    "SERUM_FINDER_PARENT_PIPE": "1",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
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
                            self._update_row(
                                cur_item["id"],
                                "rendered",
                                preview_wav=msg.get("preview_wav"),
                                anchor_wavs=[msg["features_path"]] if msg.get("features_path") else [],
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
    ) -> None:
        """Attach rendered fingerprints, ONNX timbre embeddings, and preview CLAP embeddings."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, preset_name, preview_wav, anchor_wavs FROM presets WHERE status = 'rendered' ORDER BY id ASC"
            ).fetchall()

        if not rows:
            return

        if progress_cb:
            progress_cb(
                {
                    **self.get_counts(),
                    "current_preset": "Loading CLAP + timbre models...",
                    "log": f"Embedding {len(rows)} rendered presets...",
                }
            )

        batch_size = 16
        for start in range(0, len(rows), batch_size):
            if stop_event is not None and stop_event.is_set():
                break

            ready: list[tuple[sqlite3.Row, np.ndarray, np.ndarray, Path]] = []
            for r in rows[start : start + batch_size]:
                feat_paths = [Path(p) for p in json.loads(str(r["anchor_wavs"] or "[]"))]
                preview = Path(str(r["preview_wav"]))
                fps: np.ndarray | None = None
                clips: np.ndarray | None = None
                if feat_paths and feat_paths[0].suffix == ".npz" and feat_paths[0].is_file():
                    try:
                        with np.load(str(feat_paths[0]), allow_pickle=False) as d:
                            fps = np.asarray(d["fingerprints"], dtype=np.float16).reshape(-1, FEATURE_DIM)
                            clips = np.asarray(d["clips"], dtype=np.float16).reshape(-1, TIMBRE_CLIP_SAMPLES)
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
                    if feat_paths and feat_paths[0].suffix == ".npz":
                        feat_paths[0].unlink(missing_ok=True)
                    self._update_row(int(r["id"]), "pending", preview_wav=str(preview), anchor_wavs=[])
                    continue
                ready.append((r, fps, clips, feat_paths[0]))

            if not ready:
                continue

            try:
                clap_vecs = self.embedder.embed_batch(
                    [Path(str(r["preview_wav"])) for r, _, _, _ in ready], batch_size=16, apply_dereverb=False
                )
                all_clips = np.vstack([clips for _, _, clips, _ in ready]).astype(np.float32)
                all_timbre = self.timbre.embed_waveforms(all_clips, batch_size=64).astype(np.float16)
                per_item_embs: list[tuple[sqlite3.Row, np.ndarray, np.ndarray, Path, np.ndarray, np.ndarray]] = []
                t_offset = 0
                for (r, fps, clips, feat_path), clap_vec in zip(ready, clap_vecs):
                    n_anc = int(clips.shape[0])
                    t_embs = all_timbre[t_offset : t_offset + n_anc]
                    t_offset += n_anc
                    per_item_embs.append((r, fps, clips, feat_path, clap_vec, t_embs))
            except Exception as batch_exc:
                # Batch embedding failed (e.g. one corrupt WAV): isolate per preset instead of aborting
                per_item_embs = []
                for r, fps, clips, feat_path in ready:
                    try:
                        clap_vec = self.embedder.embed_batch(
                            [Path(str(r["preview_wav"]))], batch_size=1, apply_dereverb=False
                        )[0]
                        t_embs = self.timbre.embed_waveforms(
                            clips.astype(np.float32), batch_size=64
                        ).astype(np.float16)
                        per_item_embs.append((r, fps, clips, feat_path, clap_vec, t_embs))
                    except Exception as item_exc:
                        err_msg = f"Embed error ({type(item_exc).__name__}): {item_exc}"
                        self._update_row(int(r["id"]), "failed", error=err_msg)
                        feat_path.unlink(missing_ok=True)
                        if progress_cb:
                            progress_cb({**self.get_counts(), "log": f"{r['preset_name']}: {err_msg} (batch: {batch_exc})"})

            if not per_item_embs:
                continue

            now = time.time()
            with self._connect() as conn:
                for r, fps, _clips, _feat_path, clap_vec, t_embs in per_item_embs:
                    conn.execute(
                        """
                        UPDATE presets
                        SET status = 'indexed', embedding = ?, fingerprints = ?, timbre_embs = ?, embedding_count = ?,
                            anchor_wavs = '[]', error = '', updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            clap_vec.astype(np.float32).tobytes(),
                            fps.tobytes(),
                            t_embs.tobytes(),
                            int(fps.shape[0]),
                            now,
                            int(r["id"]),
                        ),
                    )
                conn.commit()
            for _r, _fps, _clips, feat_path, _cv, _te in per_item_embs:
                feat_path.unlink(missing_ok=True)

            if progress_cb:
                last_name = str(per_item_embs[-1][0]["preset_name"])
                progress_cb(
                    {
                        **self.get_counts(),
                        "current_preset": f"Embedded {last_name}",
                        "log": f"Embedded batch {start + 1}..{start + len(ready)} / {len(rows)}",
                    }
                )

    def export_index(self) -> int:
        """Atomically export timbre.npy + fingerprints.npy + clap.npy + metadata.json."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, preset_path, preset_name, synth, library_name, extension, preview_wav,
                       embedding, fingerprints, timbre_embs, file_hash, content_hash
                FROM presets
                WHERE status = 'indexed' AND embedding IS NOT NULL AND fingerprints IS NOT NULL AND timbre_embs IS NOT NULL
                ORDER BY id ASC
                """
            ).fetchall()

        enabled_prefixes = self._active_library_prefixes()
        presets_meta: list[dict[str, Any]] = []
        anchor_to_preset: list[int] = []
        fp_chunks: list[np.ndarray] = []
        timbre_chunks: list[np.ndarray] = []
        clap_vecs: list[np.ndarray] = []
        hashes: list[tuple[str, str]] = []
        hash_updates: list[tuple[str, str, int]] = []

        for r in rows:
            preset_path_str = str(r["preset_path"])
            if not self._in_library_prefixes(preset_path_str, enabled_prefixes):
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
            if not file_hash or not content_hash:
                file_hash, content_hash = compute_preset_hashes(Path(preset_path_str), synth_str)
                if file_hash or content_hash:
                    hash_updates.append((file_hash, content_hash, int(r["id"])))

            preset_idx = len(presets_meta)
            presets_meta.append(
                {
                    "preset_path": preset_path_str,
                    "preset_name": str(r["preset_name"]),
                    "synth": synth_str,
                    "library_name": str(r["library_name"]),
                    "extension": str(r["extension"]),
                    "preview_wav": str(r["preview_wav"]),
                }
            )
            hashes.append((file_hash, content_hash))
            fp_chunks.append(fps)
            timbre_chunks.append(t_embs)
            clap_vecs.append(clap)
            anchor_to_preset.extend([preset_idx] * fps.shape[0])

        if hash_updates:
            with self._connect() as conn:
                conn.executemany(
                    "UPDATE presets SET file_hash = ?, content_hash = ? WHERE id = ?",
                    hash_updates,
                )
                conn.commit()

        group_ids, duplicate_groups = group_duplicates(hashes, fp_chunks, expected_anchors=len(ANCHOR_NOTES))
        for item, gid in zip(presets_meta, group_ids):
            item["group_id"] = int(gid)

        fp_mat = np.vstack(fp_chunks) if fp_chunks else np.zeros((0, FEATURE_DIM), dtype=np.float16)
        timbre_mat = np.vstack(timbre_chunks) if timbre_chunks else np.zeros((0, TIMBRE_DIM), dtype=np.float16)
        clap_mat = np.vstack(clap_vecs).astype(np.float32) if clap_vecs else np.zeros((0, 512), dtype=np.float32)
        idx = self.config.index_dir
        for name, arr in (("timbre.npy", timbre_mat), ("fingerprints.npy", fp_mat), ("clap.npy", clap_mat)):
            with open(idx / f"{name}.tmp", "wb") as f:
                np.save(f, arr)
        meta_payload = {
            "feature_version": FEATURE_VERSION,
            "timbre_dim": TIMBRE_DIM,
            "presets": presets_meta,
            "anchor_to_preset": anchor_to_preset,
            "duplicate_groups": duplicate_groups,
        }
        (idx / "metadata.json.tmp").write_text(json.dumps(meta_payload), encoding="utf-8")

        # metadata.json last: the search engine reloads when it changes
        atomic_replace(idx / "timbre.npy.tmp", idx / "timbre.npy")
        atomic_replace(idx / "fingerprints.npy.tmp", idx / "fingerprints.npy")
        atomic_replace(idx / "clap.npy.tmp", idx / "clap.npy")
        atomic_replace(idx / "metadata.json.tmp", idx / "metadata.json")
        (idx / "embeddings.npy").unlink(missing_ok=True)  # pre-v2 index file
        return len(presets_meta)

    def run(
        self,
        limit: int | None = None,
        retry_failed: bool = False,
        stop_event: threading.Event | None = None,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, int]:
        """Scan libraries, render pending presets in isolated batches, embed, and export index."""
        added = self.scan_libraries()
        if retry_failed:
            self.reset_failed_to_pending()

        if progress_cb:
            progress_cb({**self.get_counts(), "log": f"Library scan complete (+{added} new presets)."})

        # Embed any leftover rendered rows from an interrupted run first so rows with
        # missing/corrupt .npz artefacts are reset to 'pending' and rendered in this same run.
        if stop_event is None or not stop_event.is_set():
            self._embed_rendered(stop_event=stop_event, progress_cb=progress_cb)

        enabled_prefixes = self._active_library_prefixes()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, preset_path, synth, preview_wav FROM presets WHERE status = 'pending' ORDER BY synth ASC, id ASC"
            ).fetchall()

        active_rows = [r for r in rows if self._in_library_prefixes(str(r["preset_path"]), enabled_prefixes)]
        if limit is not None and limit > 0:
            active_rows = active_rows[: int(limit)]

        by_synth: dict[str, list[dict[str, Any]]] = {"serum1": [], "serum2": []}
        for r in active_rows:
            by_synth.setdefault(str(r["synth"]), []).append(
                {
                    "id": int(r["id"]),
                    "preset_path": str(r["preset_path"]),
                    "output_wav": str(r["preview_wav"]),
                }
            )

        chunk_size = max(1, int(self.config.batch_size_per_worker))
        chunks = [
            (synth_kind, by_synth[synth_kind][start : start + chunk_size])
            for synth_kind in ("serum1", "serum2")
            for start in range(0, len(by_synth.get(synth_kind, [])), chunk_size)
        ]
        workers = self.config.effective_render_workers()
        if progress_cb and chunks:
            progress_cb({**self.get_counts(), "log": f"Rendering with {workers} parallel workers..."})

        # Render in rounds and publish the index after each round, so search works while indexing
        for round_start in range(0, len(chunks), workers):
            if stop_event is not None and stop_event.is_set():
                break
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(self._run_render_batch, synth_kind, items, stop_event, progress_cb)
                    for synth_kind, items in chunks[round_start : round_start + workers]
                ]
                for fut in futures:
                    fut.result()
            if stop_event is None or not stop_event.is_set():
                self._embed_rendered(stop_event=stop_event, progress_cb=progress_cb)
                self.export_index()

        if stop_event is None or not stop_event.is_set():
            self._embed_rendered(stop_event=stop_event, progress_cb=progress_cb)

        exported = self.export_index()
        counts = self.get_counts()
        if progress_cb:
            progress_cb({**counts, "current_preset": "", "log": f"Index saved ({exported} presets ready)."})
        return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch index Serum 1 & Serum 2 presets.")
    parser.add_argument("--limit", type=int, default=None, help="Max pending presets to render in this run.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry previously failed presets.")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Re-export index files (fingerprints/clap/metadata + duplicate groups) without rendering.",
    )
    parser.add_argument(
        "--json-progress",
        action="store_true",
        help="Print one JSON object per progress update (used by SerumFinderSetup.exe).",
    )
    args = parser.parse_args()

    cfg = load_config()
    indexer = PresetIndexer(config=cfg)
    if args.export_only:
        exported = indexer.export_index()
        meta = json.loads((cfg.index_dir / "metadata.json").read_text(encoding="utf-8"))
        dup_groups = len(meta.get("duplicate_groups", []))
        print(f"Exported {exported} presets ({dup_groups} duplicate groups).")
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
