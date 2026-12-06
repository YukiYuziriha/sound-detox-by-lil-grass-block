"""Synthetic sample-library regressions; no VST or model downloads needed."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from config import AppConfig, PresetLibraryConfig, load_config, save_config
from src import indexer as indexer_module
from src.indexer import PresetIndexer
from src.search import PresetSearchEngine
from test_backend_fixes import (
    _asgi_json, _asgi_request, _DummyEmbedder, _DummyTimbre, _seed_indexed_preset, _write_test_wav,
)


class TestSampleSearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.samples = self.root / "cache" / "originals"
        self.samples.mkdir(parents=True)
        self.lib = PresetLibraryConfig("Samples", "", self.samples, source="sample")
        self.cfg = AppConfig(
            preset_libraries=[self.lib],
            cache_dir=self.samples.parent,
            index_dir=self.root / "index",
        )
        self.embedder = _DummyEmbedder()
        self.timbre = _DummyTimbre()
        self.indexer = PresetIndexer(self.cfg, self.embedder, self.timbre)
        self.engine = PresetSearchEngine(self.cfg, self.embedder, self.timbre)

    @unittest.skipUnless(sys.platform == "win32", "Windows junctions")
    def test_sample_walk_skips_junction_without_path_is_junction(self):
        query = _write_test_wav(self.samples / "kit" / "hit.wav")
        junction = self.samples / "alias"
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(query.parent)],
            capture_output=True,
        )
        if result.returncode:
            self.skipTest(f"Could not create filesystem junction: {result.stderr!r}")
        self.addCleanup(junction.rmdir)
        with mock.patch.object(Path, "is_junction", create=True, side_effect=AssertionError("requires Python 3.12")):
            self.assertEqual(list(indexer_module._sample_paths(self.samples)), [query])

    def test_sample_only_index_is_published_before_run_finishes(self):
        for i in range(4):
            _write_test_wav(self.samples / f"hit{i}.wav")
        observed = []
        clock = mock.Mock(wraps=indexer_module.time)
        clock.monotonic.return_value = 0.0
        embed = self.embedder.embed_waveforms

        def embed_batch(audio):
            observed.append(self.engine.stats()["samples"])
            clock.monotonic.return_value += 15.0
            return embed(audio)

        with (
            mock.patch.object(indexer_module, "_SAMPLE_BATCH_SIZE", 1),
            mock.patch.object(indexer_module, "time", clock),
            mock.patch.object(self.embedder, "embed_waveforms", side_effect=embed_batch),
        ):
            self.indexer.run()
        # Publish immediately on cold start, then coalesce until the 30s interval elapses.
        self.assertEqual(observed, [0, 1, 1, 3])
        self.assertEqual(self.engine.stats()["samples"], 4)

    def test_sample_batches_interleave_with_preset_render_rounds(self):
        self.cfg.preset_libraries.append(PresetLibraryConfig("Presets", "serum1", self.samples))
        self.cfg.render_workers = self.cfg.batch_size_per_worker = 1
        for name in ("s1.fxp", "s2.SerumPreset"):
            (self.samples / name).write_bytes(b"not a real preset")
        for i in range(3):
            _write_test_wav(self.samples / f"hit{i}.wav")
        observed = []
        embed = self.embedder.embed_waveforms

        def render_batch(synth, items, stop_event, progress_cb):
            observed.append(synth)
            self.indexer._update_row(items[0]["id"], "failed")

        def embed_batch(audio):
            observed.append("sample")
            return embed(audio)

        with (
            mock.patch.object(indexer_module, "_SAMPLE_BATCH_SIZE", 1),
            mock.patch.object(self.indexer, "_run_render_batch", side_effect=render_batch),
            mock.patch.object(self.embedder, "embed_waveforms", side_effect=embed_batch),
        ):
            counts = self.indexer.run()
        self.assertEqual(observed, ["serum1", "sample", "serum2", "sample", "sample"])
        self.assertEqual((counts["indexed"], counts["failed"]), (3, 2))

    def test_sample_formats_reindex_and_safe_prune_without_vst(self):
        nested = self.samples / "drums"
        wav = _write_test_wav(nested / "hit.WAV")
        y, sr = sf.read(str(wav))
        valid = [wav]
        for suffix, fmt in (("flac", "FLAC"), ("aif", "AIFF"), ("aiff", "AIFF"), ("mp3", "MP3")):
            path = nested / ("hit." + suffix)
            sf.write(str(path), y, sr, format=fmt)
            valid.append(path)
        corrupt = nested / "broken.wav"
        corrupt.write_bytes(b"not audio")
        (nested / "ignore.fxp").write_bytes(b"not a sample")
        originals = {p: p.read_bytes() for p in [*valid, corrupt]}

        with mock.patch.object(self.indexer, "_run_render_batch", side_effect=AssertionError("sample render")):
            counts = self.indexer.run()
            self.assertEqual((counts["total"], counts["indexed"], counts["failed"]), (6, 5, 1))
            results = self.engine.search(wav, top_k=10)
            self.assertEqual({Path(r["preset_path"]) for r in results}, set(valid))
            self.assertTrue(all(r["source"] == "sample" and r["preset_path"] == r["preview_wav_path"] for r in results))
            self.assertEqual({p: p.read_bytes() for p in originals}, originals)
            self.assertEqual(list(self.indexer.anchor_dir.iterdir()), [])

            _write_test_wav(wav, dur_sec=0.25, freq=330)
            self.assertEqual(self.indexer.scan_libraries(), 0)
            self.assertEqual(self.indexer.get_counts()["pending"], 1)
            self.assertEqual(self.indexer.run()["indexed"], 5)

            moved = self.root / "drive-offline"
            self.samples.rename(moved)
            self.indexer.run()
            self.assertEqual(self.indexer.get_counts(active_only=False)["indexed"], 5)
            self.assertEqual(self.engine.stats()["samples"], 0)
            moved.rename(self.samples)

            wav.unlink()
            self.assertEqual(self.indexer.run()["indexed"], 4)
            self.assertEqual(self.indexer.get_counts(active_only=False)["total"], 5)
            self.assertEqual({p: p.read_bytes() for p in originals if p != wav}, {p: b for p, b in originals.items() if p != wav})

    def test_mixed_ranking_and_source_local_filters(self):
        # Same root is allowed for both sources; only their own file types are considered.
        self.cfg.preset_libraries.append(PresetLibraryConfig("Presets", "serum1", self.samples))
        query = _write_test_wav(self.samples / "arp hit.wav", freq=220)
        presets = [("Bass.fxp", "serum1"), ("Lead.SerumPreset", "serum2"), ("Arp.fxp", "serum1")]
        for seed, (filename, synth) in enumerate(presets, start=1):
            path = self.samples / filename
            path.write_bytes(filename.encode())
            _seed_indexed_preset(self.indexer, path, synth=synth, seed=seed)
        self.assertEqual(self.indexer.export_index(), 3)
        preset_hits = self.engine.search(query)
        with mock.patch.object(self.indexer, "_run_render_batch", side_effect=AssertionError("unexpected render")):
            self.assertEqual(self.indexer.run()["indexed"], 4)
        hits = self.engine.search(query, top_k=3)
        self.assertEqual([r["source"] for r in hits], ["sample", "preset", "preset"])
        self.assertEqual(self.engine.search(query, top_k=1), hits[:1])
        self.assertEqual([r["synth"] for r in self.engine.search(query, synth_filter="serum2")], ["", "serum2"])
        self.assertEqual(self.engine.search(query, include_presets=False), hits[:1])
        self.assertEqual(self.engine.search(query, include_samples=False), preset_hits)
        self.assertEqual(self.engine.search(query, include_samples=False, include_presets=False), [])
        self.assertEqual(self.engine.stats(), {"total": 4, "samples": 1, "serum1": 2, "serum2": 1})

        self.lib.enabled = False
        self.assertEqual(self.indexer.export_index(), 3)
        self.assertEqual(self.indexer.get_counts()["indexed"], 3)
        self.assertEqual(self.indexer.get_counts(active_only=False)["indexed"], 4)
        self.assertTrue(query.is_file())

    def test_path_and_upload_contract(self):
        import server

        query = _write_test_wav(self.samples / "hit.wav")
        self.indexer.run()
        with mock.patch.multiple(server, _search_engine=self.engine, _embedder=self.embedder):
            status, health = _asgi_json(server.app, "GET", "/health")
            self.assertEqual((status, health["sample_count"], health["indexed_count"]), (200, 1, 1))
            status, response = _asgi_json(server.app, "POST", "/search-path", {"path": str(query)})
            self.assertEqual(status, 200)
            self.assertEqual(response["results"][0]["source"], "sample")
            self.assertEqual(response["results"][0]["preview_wav_path"], str(query))
            status, response = _asgi_json(
                server.app, "POST", "/search-path", {"path": str(query), "include_samples": False}
            )
            self.assertEqual((status, response["results"]), (200, []))

            def upload(field, value):
                body = (
                    b'--test\r\nContent-Disposition: form-data; name="' + field + b'"\r\n\r\n' + value
                    + b'\r\n--test\r\nContent-Disposition: form-data; name="file"; filename="query.wav"\r\n'
                    b'Content-Type: audio/wav\r\n\r\n' + query.read_bytes() + b'\r\n--test--\r\n'
                )
                status, _, raw = _asgi_request(
                    server.app, "POST", "/search", body, [(b"content-type", b"multipart/form-data; boundary=test")]
                )
                self.assertEqual(status, 200)
                return json.loads(raw)["results"]

            self.assertEqual(upload(b"include_samples", b"false"), [])
            self.assertEqual(upload(b"include_presets", b"false")[0]["source"], "sample")

    def test_config_posts_sample_without_synth_and_round_trips_legacy_library(self):
        import server

        config_path = self.root / "config.json"
        # No DB: config changes don't need to schedule an export in this test.
        self.cfg.index_dir = self.root / "empty_index"
        with (
            mock.patch.multiple(server, _config=self.cfg, _search_engine=self.engine),
            mock.patch.object(server, "save_config", side_effect=lambda cfg: save_config(cfg, config_path)),
        ):
            status, config = _asgi_json(server.app, "POST", "/config", {"preset_libraries": [
                {"name": "Hits", "path": str(self.samples), "source": "sample"},
                {"name": "Old", "path": str(self.root), "synth": "serum2"},
            ]})
        self.assertEqual(status, 200)
        self.assertEqual(config["preset_libraries"][0]["source"], "sample")
        self.assertNotIn("source", config["preset_libraries"][1])
        cfg = load_config(config_path, auto_detect_if_empty=False)
        self.assertEqual(
            [(lib.source, lib.synth) for lib in cfg.preset_libraries],
            [("sample", ""), ("preset", "serum2")],
        )

    def test_legacy_preset_database_and_export_need_no_reindex(self):
        query = _write_test_wav(self.samples / "query.wav")
        self.cfg.preset_libraries = [PresetLibraryConfig("Old", "serum1", self.samples)]
        preset = self.samples / "Legacy.fxp"
        preset.write_bytes(b"legacy preset")
        _seed_indexed_preset(self.indexer, preset)
        with self.indexer._connect() as conn:
            conn.execute("ALTER TABLE presets DROP COLUMN source")
        self.assertEqual(PresetIndexer(self.cfg, read_only=True).get_counts()["indexed"], 1)

        indexer = PresetIndexer(self.cfg, self.embedder, self.timbre)
        self.assertEqual(indexer.export_index(), 1)
        meta_path = self.engine.metadata_path
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["presets"][0].pop("source"), "preset")
        meta_path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(self.engine.search(query, include_samples=False)[0]["source"], "preset")
        self.assertEqual(self.engine.search(query, include_presets=False), [])
