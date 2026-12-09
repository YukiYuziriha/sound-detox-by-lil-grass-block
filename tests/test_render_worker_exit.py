"""Render worker crashes seen on macOS (Python quit unexpectedly) and AppleDouble junk files."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from config import AppConfig, PresetLibraryConfig
from src import indexer as indexer_mod
from src.indexer import PresetIndexer


class _NoModel:
    def load(self) -> None:  # pragma: no cover
        raise AssertionError("models must not load during a scan")


class TestAppleDoubleFilesAreNotPresets(unittest.TestCase):
    def test_scan_skips_dot_underscore_files(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            lib = root / "lib" / "Pack"
            lib.mkdir(parents=True)
            (lib / "BASS 1.fxp").write_bytes(b"real")
            (lib / "._BASS 1.fxp").write_bytes(b"\x00\x05\x16\x07junk")
            (lib / "LEAD.SerumPreset").write_bytes(b"real2")
            (lib / "._LEAD.SerumPreset").write_bytes(b"\x00\x05\x16\x07junk")
            cfg = AppConfig(
                preset_libraries=[
                    PresetLibraryConfig(name="L1", synth="serum1", path=root / "lib", enabled=True)
                ],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            idx = PresetIndexer(config=cfg, embedder=_NoModel(), timbre=_NoModel())
            idx.scan_libraries()
            conn = sqlite3.connect(str(idx.db_path))
            try:
                names = sorted(Path(r[0]).name for r in conn.execute("SELECT preset_path FROM presets"))
            finally:
                conn.close()
            self.assertEqual(names, ["BASS 1.fxp", "LEAD.SerumPreset"])


class TestWorkerExitReason(unittest.TestCase):
    def test_posix_signal_and_macos_exit_codes(self) -> None:
        with mock.patch.object(indexer_mod.sys, "platform", "darwin"):
            self.assertEqual(indexer_mod._worker_exit_reason(-11), " (Serum crashed: SIGSEGV)")
            self.assertEqual(indexer_mod._worker_exit_reason(10), " (Serum crashed: SIGBUS)")
            self.assertEqual(indexer_mod._worker_exit_reason(0), "")
            self.assertEqual(indexer_mod._worker_exit_reason(1), "")
            self.assertEqual(indexer_mod._worker_exit_reason(3), "")
        with mock.patch.object(indexer_mod.sys, "platform", "linux"):
            self.assertEqual(indexer_mod._worker_exit_reason(11), "")
            self.assertEqual(indexer_mod._worker_exit_reason(-6), " (Serum crashed: SIGABRT)")

    def test_windows_ntstatus(self) -> None:
        with mock.patch.object(indexer_mod.sys, "platform", "win32"):
            self.assertEqual(indexer_mod._worker_exit_reason(0xC0000005), " (Serum crashed: access violation)")
            self.assertEqual(indexer_mod._worker_exit_reason(11), "")


class TestStdinWatcherDoesNotAbortShutdown(unittest.TestCase):
    """The old watcher blocked in sys.stdin.buffer.read(); closing stdin at shutdown then aborted."""

    def _run(self, read_expr: str) -> subprocess.CompletedProcess[str]:
        code = textwrap.dedent(
            f"""
            import os, sys, threading, time
            fd = sys.stdin.fileno()
            def watch():
                while {read_expr}:
                    pass
            threading.Thread(target=watch, daemon=True).start()
            time.sleep(0.3)
            """
        )
        # Keep our end of stdin open until the child has exited, like the indexer does
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            proc.wait(timeout=20)
            err = proc.stderr.read() if proc.stderr else ""
        finally:
            for pipe in (proc.stdin, proc.stderr):
                if pipe:
                    pipe.close()
        return subprocess.CompletedProcess(proc.args, proc.returncode, "", err)

    def test_raw_fd_watcher_exits_cleanly(self) -> None:
        res = self._run("os.read(fd, 4096)")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("Fatal Python error", res.stderr)


class TestWorkerRunExitsWithMainCode(unittest.TestCase):
    def test_missing_manifest_exits_2_without_finalization(self) -> None:
        root = Path(__file__).resolve().parents[1]
        res = subprocess.run(
            [sys.executable, "-X", "utf8", "-u", "-m", "src.render_worker"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn("Missing job manifest path", res.stdout)


if __name__ == "__main__":
    unittest.main()
