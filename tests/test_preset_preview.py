import contextlib
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from config import load_config
from src import preset_preview


class PresetPreviewTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        (root / "index").mkdir()
        self.cfg = replace(load_config(), index_dir=root / "index", cache_dir=root / "cache")
        self.preset = root / "lead.SerumPreset"
        self.preset.write_bytes(b"x")

    def tearDown(self):
        self._tmp.cleanup()

    def test_indexed_preset_uses_its_cached_preview(self):
        wav = Path(self._tmp.name) / "p.wav"
        wav.write_bytes(b"w")
        with contextlib.closing(sqlite3.connect(self.cfg.index_dir / "presets.db")) as conn:
            conn.execute("CREATE TABLE presets (preset_path TEXT, preview_wav TEXT)")
            conn.execute("INSERT INTO presets VALUES (?, ?)", (str(self.preset.resolve()), str(wav)))
            conn.commit()
        with mock.patch.object(preset_preview, "render_candidates") as render:
            self.assertEqual(preset_preview.preset_preview_wav(self.cfg, self.preset), wav)
            render.assert_not_called()

    def test_unindexed_preset_is_rendered_once_then_cached(self):
        audio = np.sin(np.linspace(0, 200, 22050 * 3)).astype(np.float32)
        with mock.patch.object(preset_preview, "render_candidates", return_value=[audio]) as render:
            first = preset_preview.preset_preview_wav(self.cfg, self.preset)
            second = preset_preview.preset_preview_wav(self.cfg, self.preset)
        self.assertEqual(first, second)
        self.assertTrue(first.is_file())
        self.assertEqual(render.call_count, 1)

    def test_failed_or_silent_render_raises(self):
        with mock.patch.object(preset_preview, "render_candidates", return_value=[None]):
            with self.assertRaises(RuntimeError):
                preset_preview.preset_preview_wav(self.cfg, self.preset)


if __name__ == "__main__":
    unittest.main()
