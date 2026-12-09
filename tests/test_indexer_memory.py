"""Indexer behaviour when the machine runs low on memory (MemoryError on Windows)."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import config as cfg_mod
from config import AppConfig, PresetLibraryConfig
from src import indexer as indexer_mod
from src.indexer import PresetIndexer

GB = 1024**3


class _NoModel:
    def load(self) -> None:  # pragma: no cover - never reached without rendered rows
        raise AssertionError("models must not load when nothing is rendered")


def _make_indexer(root: Path, n_presets: int, render_workers: int) -> PresetIndexer:
    lib_dir = root / "lib"
    lib_dir.mkdir()
    for i in range(n_presets):
        (lib_dir / f"P{i:03d}.SerumPreset").write_bytes(f"preset-{i}".encode())
    cfg = AppConfig(
        preset_libraries=[PresetLibraryConfig(name="L1", synth="serum2", path=lib_dir, enabled=True)],
        cache_dir=root / "cache",
        index_dir=root / "index",
        batch_size_per_worker=10,
        render_workers=render_workers,
    )
    return PresetIndexer(config=cfg, embedder=_NoModel(), timbre=_NoModel())


class TestRenderWorkersFitMemory(unittest.TestCase):
    def test_worker_count_is_capped_by_free_memory(self) -> None:
        cfg = AppConfig(render_workers=8)
        self.assertEqual(cfg.effective_render_workers(available_bytes=64 * GB), 8)
        # 4 GB free: (4 GB - 1.5 GB headroom) / 0.9 GB per worker -> 2
        self.assertEqual(cfg.effective_render_workers(available_bytes=4 * GB), 2)
        # Almost nothing free: still renders, one worker at a time
        self.assertEqual(cfg.effective_render_workers(available_bytes=GB // 2), 1)

    def test_unknown_memory_falls_back_to_cpu_count(self) -> None:
        cfg = AppConfig(render_workers=3)
        with mock.patch.object(cfg_mod, "available_memory_bytes", return_value=None):
            self.assertEqual(cfg.effective_render_workers(), 3)

    def test_available_memory_is_reported_on_this_os(self) -> None:
        avail = cfg_mod.available_memory_bytes()
        self.assertIsNotNone(avail)
        self.assertGreater(int(avail or 0), 0)


class TestIndexerSurvivesMemoryError(unittest.TestCase):
    def test_round_with_memory_error_is_retried_with_fewer_workers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = _make_indexer(Path(td), n_presets=25, render_workers=4)
            lock = threading.Lock()
            calls: list[int] = []

            def fake_render(synth: str, items: list[dict[str, Any]], stop_event: Any, progress_cb: Any) -> None:
                with lock:
                    calls.append(len(items))
                    first = len(calls) == 1
                if first:
                    # Two presets got through before the allocation failed
                    for it in items[:2]:
                        idx._update_row(it["id"], "failed", error="render failed")
                    raise MemoryError()
                for it in items:
                    idx._update_row(it["id"], "failed", error="render failed")

            logs: list[str] = []
            with (
                mock.patch.object(idx, "_run_render_batch", side_effect=fake_render),
                mock.patch.object(cfg_mod, "available_memory_bytes", return_value=64 * GB),
                mock.patch.object(indexer_mod, "_OOM_BACKOFF_SEC", 0.0),
            ):
                counts = idx.run(progress_cb=lambda info: logs.append(str(info.get("log", ""))))

            self.assertEqual(counts["pending"], 0)
            self.assertEqual(counts["failed"], 25)  # nothing skipped, nothing rendered twice
            self.assertEqual(sum(calls), 25 + 8)  # the interrupted chunk's 8 leftovers were re-queued
            self.assertTrue(any("Rendering with 4 parallel workers" in m for m in logs))
            self.assertTrue(any("Low memory while rendering with 4 workers" in m for m in logs))
            self.assertTrue(any("Rendering with 2 parallel workers" in m for m in logs))

    def test_persistent_memory_error_gives_up_without_losing_progress(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = _make_indexer(Path(td), n_presets=5, render_workers=1)

            def always_oom(*_a: Any, **_k: Any) -> None:
                raise MemoryError()

            with (
                mock.patch.object(idx, "_run_render_batch", side_effect=always_oom),
                mock.patch.object(indexer_mod, "_OOM_BACKOFF_SEC", 0.0),
            ):
                with self.assertRaises(MemoryError):
                    idx.run()
            self.assertEqual(idx.get_counts()["pending"], 5)


if __name__ == "__main__":
    unittest.main()
