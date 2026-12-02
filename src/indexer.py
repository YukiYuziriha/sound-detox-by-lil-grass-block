"""Resumable batch preset indexer (rendering + CLAP embedding + SQLite/NPY index)."""

from __future__ import annotations

import argparse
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
from pathlib import Path
from typing import Any, Callable

import numpy as np

from config import AppConfig, load_config
from src.embedder import ClapEmbedder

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

    def __init__(self, config: AppConfig | None = None, embedder: ClapEmbedder | None = None) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.config.index_dir / "presets.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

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
                    status TEXT NOT NULL DEFAULT 'pending',
                    error TEXT DEFAULT '',
                    embedding BLOB,
                    updated_at REAL NOT NULL
                )
                """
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
                        (preset_path, preset_name, synth, library_name, extension, preview_wav, status, error, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 'pending', '', ?)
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

    def _update_row(self, row_id: int, status: str, preview_wav: str | None = None, error: str = "") -> None:
        with self._connect() as conn:
            if preview_wav is not None:
                conn.execute(
                    "UPDATE presets SET status = ?, preview_wav = ?, error = ?, updated_at = ? WHERE id = ?",
                    (status, preview_wav, error, time.time(), row_id),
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
        while idx < len(items):
            if stop_event is not None and stop_event.is_set():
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
                "items": sub_items,
            }
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", encoding="utf-8", delete=False
            ) as tf:
                json.dump(job, tf)
                manifest_path = Path(tf.name)

            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "src.render_worker", str(manifest_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            line_queue: queue.Queue[str | None] = queue.Queue()

            def _reader() -> None:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line_queue.put(raw_line)
                line_queue.put(None)

            reader_t = threading.Thread(target=_reader, daemon=True)
            reader_t.start()

            ready = False
            processed_in_worker = 0
            try:
                while idx < len(items):
                    if stop_event is not None and stop_event.is_set():
                        proc.kill()
                        break

                    timeout_sec = 45.0 if not ready else float(self.config.render_timeout_sec)
                    try:
                        raw_line = line_queue.get(timeout=timeout_sec)
                    except queue.Empty:
                        # Worker hung on plugin init or current item
                        proc.kill()
                        if not ready:
                            err_msg = f"Host initialization timed out for {synth_kind}"
                            self._update_row(items[idx]["id"], "failed", error=err_msg)
                            if progress_cb:
                                progress_cb({**self.get_counts(), "log": err_msg})
                            idx += 1
                        else:
                            cur_item = items[idx]
                            err_msg = f"Render timed out (>{timeout_sec:.0f}s): {Path(cur_item['preset_path']).name}"
                            self._update_row(cur_item["id"], "failed", error=err_msg)
                            if progress_cb:
                                progress_cb({**self.get_counts(), "log": err_msg})
                            idx += 1
                        break

                    if raw_line is None:
                        # Worker exited (either completed or crashed)
                        if idx < len(items) and proc.poll() not in (0, None):
                            cur_item = items[idx]
                            err_msg = f"Worker crashed (code {proc.returncode}) on {Path(cur_item['preset_path']).name}"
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
                            self._update_row(cur_item["id"], "rendered", preview_wav=msg.get("preview_wav"))
                        else:
                            self._update_row(cur_item["id"], "failed", error=str(msg.get("error", "Render failed")))
                        idx += 1
                        processed_in_worker += 1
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
                manifest_path.unlink(missing_ok=True)

            if processed_in_worker == 0 and idx >= len(items):
                break

    def _embed_rendered(
        self,
        stop_event: threading.Event | None,
        progress_cb: Callable[[dict[str, Any]], None] | None,
    ) -> None:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, preset_name, preview_wav FROM presets WHERE status = 'rendered' ORDER BY id ASC"
            ).fetchall()

        if not rows:
            return

        if progress_cb:
            progress_cb({**self.get_counts(), "current_preset": "Loading CLAP model...", "log": f"Embedding {len(rows)} rendered previews..."})

        batch_size = 16
        for start in range(0, len(rows), batch_size):
            if stop_event is not None and stop_event.is_set():
                break

            batch = rows[start : start + batch_size]
            valid_rows: list[sqlite3.Row] = []
            valid_paths: list[Path] = []
            for r in batch:
                p = Path(str(r["preview_wav"]))
                if p.is_file():
                    valid_rows.append(r)
                    valid_paths.append(p)
                else:
                    self._update_row(int(r["id"]), "failed", error="Preview WAV missing before embedding")

            if not valid_paths:
                continue

            vecs = self.embedder.embed_batch(valid_paths, batch_size=len(valid_paths))
            now = time.time()
            with self._connect() as conn:
                for r, vec in zip(valid_rows, vecs):
                    conn.execute(
                        "UPDATE presets SET status = 'indexed', embedding = ?, error = '', updated_at = ? WHERE id = ?",
                        (vec.astype(np.float32).tobytes(), now, int(r["id"])),
                    )
                conn.commit()

            if progress_cb:
                last_name = str(valid_rows[-1]["preset_name"])
                progress_cb(
                    {
                        **self.get_counts(),
                        "current_preset": f"Embedded {last_name}",
                        "log": f"Embedded batch {start + 1}..{start + len(valid_rows)} / {len(rows)}",
                    }
                )

    def export_index(self) -> int:
        """Atomically export indexed embeddings and metadata to embeddings.npy + metadata.json."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT preset_path, preset_name, synth, library_name, extension, preview_wav, embedding
                FROM presets
                WHERE status = 'indexed' AND embedding IS NOT NULL
                ORDER BY id ASC
                """
            ).fetchall()

        metadata: list[dict[str, Any]] = []
        vectors: list[np.ndarray] = []
        for r in rows:
            blob = r["embedding"]
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.size == 0:
                continue
            vectors.append(vec)
            metadata.append(
                {
                    "preset_path": str(r["preset_path"]),
                    "preset_name": str(r["preset_name"]),
                    "synth": str(r["synth"]),
                    "library_name": str(r["library_name"]),
                    "extension": str(r["extension"]),
                    "preview_wav": str(r["preview_wav"]),
                }
            )

        mat = np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 512), dtype=np.float32)
        emb_tmp = self.config.index_dir / "embeddings.npy.tmp"
        meta_tmp = self.config.index_dir / "metadata.json.tmp"
        with open(emb_tmp, "wb") as f:
            np.save(f, mat)
        meta_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        os.replace(emb_tmp, self.config.index_dir / "embeddings.npy")
        os.replace(meta_tmp, self.config.index_dir / "metadata.json")
        return len(metadata)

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

        with self._connect() as conn:
            query = "SELECT id, preset_path, synth, preview_wav FROM presets WHERE status = 'pending' ORDER BY synth ASC, id ASC"
            if limit is not None and limit > 0:
                rows = conn.execute(query + " LIMIT ?", (int(limit),)).fetchall()
            else:
                rows = conn.execute(query).fetchall()

        by_synth: dict[str, list[dict[str, Any]]] = {"serum1": [], "serum2": []}
        for r in rows:
            by_synth.setdefault(str(r["synth"]), []).append(
                {
                    "id": int(r["id"]),
                    "preset_path": str(r["preset_path"]),
                    "output_wav": str(r["preview_wav"]),
                }
            )

        chunk_size = max(1, int(self.config.batch_size_per_worker))
        for synth_kind in ("serum1", "serum2"):
            synth_items = by_synth.get(synth_kind, [])
            for start in range(0, len(synth_items), chunk_size):
                if stop_event is not None and stop_event.is_set():
                    break
                self._run_render_batch(
                    synth_kind=synth_kind,
                    items=synth_items[start : start + chunk_size],
                    stop_event=stop_event,
                    progress_cb=progress_cb,
                )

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
    args = parser.parse_args()

    cfg = load_config()
    indexer = PresetIndexer(config=cfg)

    def _print_progress(info: dict[str, Any]) -> None:
        if info.get("log"):
            print(info["log"], flush=True)

    counts = indexer.run(limit=args.limit, retry_failed=args.retry_failed, progress_cb=_print_progress)
    print(f"Summary: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
