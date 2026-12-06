"""Mixed-library regression tests without a live plugin or downloaded CLAP weights."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

import server
from config import AppConfig, PresetLibraryConfig, load_config
from src import features as F
from src.indexer import PresetIndexer
from src.search import PresetSearchEngine
from src.timbre import align_and_pad_clip
from test_backend_fixes import _asgi_json, _asgi_multipart, _DummyEmbedder, _DummyTimbre, _seed_indexed_preset


def _signal(path: Path, freq: float, length: float = 0.8) -> Path:
    t = np.arange(int(F.FEATURE_SR * length)) / F.FEATURE_SR
    audio = 0.5 * np.sin(2 * np.pi * freq * t) * np.exp(-2 * t)
    audio += 0.12 * np.sin(6 * np.pi * freq * t)
    sf.write(path, audio, F.FEATURE_SR)
    return path


class TestMixedLibrary(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.library = self.root / "library"
        self.library.mkdir()
        self.sample_root = PresetLibraryConfig("Samples", "serum2", self.library, source="sample")
        self.preset_root = PresetLibraryConfig("Presets", "serum2", self.library)
        self.cfg = AppConfig(cache_dir=self.root / "cache", index_dir=self.root / "index",
                             preset_libraries=[self.sample_root], render_workers=1)
        self.clap = _DummyEmbedder()
        self.timbre = _DummyTimbre()
        self.index = PresetIndexer(self.cfg, self.clap, self.timbre)
        self.search = PresetSearchEngine(self.cfg, self.clap, self.timbre)

    def test_sample_only_formats_incremental_and_stop_resume(self) -> None:
        sample = _signal(self.library / "ARP one-shot.WAV", 125, 0.13)
        loop = _signal(self.library / "loop.flac", 330, 2)
        _signal(self.library / "higher.aiff", 640)
        if "MP3" in sf.available_formats():
            _signal(self.library / "another.mp3", 990)
        bad = self.library / "broken.wav"
        bad.write_bytes(b"not audio")
        (self.library / "native.SerumPreset").write_bytes(b"not a sample")
        expected = 3 + int("MP3" in sf.available_formats())

        stop = threading.Event()
        def stop_after_first(info):
            if info.get("indexed") == 1:
                stop.set()

        with mock.patch.object(PresetIndexer, "_run_render_batch", side_effect=AssertionError("VST not needed")):
            self.assertEqual(self.index.run(limit=1, stop_event=stop, progress_cb=stop_after_first)["indexed"], 1)
            reopened = PresetIndexer(self.cfg, self.clap, self.timbre)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore", FutureWarning)
                counts = reopened.run()
            self.assertEqual(counts, {"total": expected + 1, "indexed": expected, "failed": 1,
                                      "rendered": 0, "pending": 0})

            with mock.patch.object(reopened, "_embed_samples", wraps=reopened._embed_samples) as embed:
                reopened.run()
                os.utime(sample, (sample.stat().st_atime, sample.stat().st_mtime + 10))
                reopened.run()
                embed.assert_not_called()  # A touch with unchanged bytes does not re-embed.
                _signal(sample, 147, 0.2)
                self.assertEqual(reopened.run()["indexed"], expected)
                self.assertEqual(embed.call_count, 1)

            loop.unlink()
            self.assertEqual(reopened.run()["indexed"], expected - 1)
            self.assertEqual(self.search.stats()["sample"], expected - 1)
            self.assertEqual(list(self.cfg.cache_dir.glob("*.wav")), [])

    def test_captured_reference_is_not_a_library_candidate(self) -> None:
        takes = self.library / "SerumFinder" / "Reference Takes"
        takes.mkdir(parents=True)
        captured = _signal(takes / "Take.wav", 220)
        _signal(self.library / "loop.wav", 330)
        with mock.patch("src.indexer.reference_takes_directory", return_value=takes.resolve()):
            counts = self.index.run()
        self.assertEqual(counts["total"], 1)
        self.assertEqual(counts["indexed"], 1)
        self.assertTrue(captured.is_file())

    def test_serum_layout_keeps_pack_samples_and_prunes_indexed_assets(self) -> None:
        serum = self.library / "Synth Data"

        def audio(relative_path: str, frequency: float) -> Path:
            path = self.library / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            return _signal(path, frequency)

        table = audio("Synth Data/TaBLeS/Table.wav", 420)
        regular = audio("Tables/Table Percussion.wav", 190)
        # The old scanner included the wavetable; simulate upgrading an existing index.
        self.assertEqual(self.index.run()["indexed"], 2)
        original = table.read_bytes()

        pack = "Synth Data/Presets/Downloaded/Presets & Wavetables"
        loops = audio(f"{pack}/Loops/Loop.wav", 210)
        one_shot = audio(f"{pack}/One-Shots/Kick.aiff", 220)
        ambiguous = audio(f"{pack}/Extra.wav", 240)
        wavetable = audio(f"{pack}/Pack Wavetables/Shape.wav", 440)
        audio(f"{pack}/Single-Cycle Waveforms/Shape.wav", 490)
        audio(f"{pack}/Noise Osc Samples/Noise.wav", 500)
        audio("Synth Data/Samples/Sample.wav", 260)
        audio("Synth Data/Impulses/Room.flac", 520)
        audio("Synth Data/Multisamples/Keys.flac", 540)
        for folder in ("MACOSX", "__MACOSX"):
            metadata = audio(f"{pack}/{folder}/Fake.wav", 580).with_suffix(".fxp")
            metadata.touch()
        preset = loops.parent.parent / "Native.SerumPreset"
        preset.touch()
        legacy = table.with_suffix(".fxp")
        legacy.touch()  # An audio-only exclusion does not hide presets.
        self.cfg.preset_libraries.append(self.preset_root)
        self.index.scan_libraries()

        def paths(source: str) -> set[Path]:
            with self.index._connect() as conn:
                return {Path(row[0]) for row in conn.execute(
                    "SELECT preset_path FROM presets WHERE source = ?", (source,),
                )}

        expected = {regular, loops, one_shot, ambiguous, serum / "Samples" / "Sample.wav"}
        self.assertEqual(paths("sample"), expected)
        self.assertEqual(paths("preset"), {preset, legacy})
        self.assertEqual(self.index.export_index(), 1)
        self.assertEqual(self.search.stats()["sample"], 1)
        self.assertEqual(table.read_bytes(), original)

        explicit = PresetLibraryConfig("Explicit samples", "serum2", wavetable.parent, source="sample")
        self.cfg.preset_libraries.append(explicit)
        self.index.scan_libraries()
        self.assertEqual(paths("sample"), expected | {wavetable})
        self.cfg.preset_libraries.remove(explicit)
        self.index.scan_libraries()
        self.assertEqual(paths("sample"), expected)
        self.assertTrue(wavetable.is_file())

    def test_overlapping_roots_source_changes_and_safe_removal(self) -> None:
        nested = self.library / "nested"
        nested.mkdir()
        sample = _signal(nested / "sample.wav", 250)
        file_hash = hashlib.sha256(sample.read_bytes()).hexdigest()
        narrow = PresetLibraryConfig("Nested Samples", "serum2", nested, source="sample")
        self.cfg.preset_libraries = [self.sample_root, narrow, self.preset_root]
        native = nested / "Native.SerumPreset"
        native.write_bytes(b"native data")
        self.index.scan_libraries()
        self.assertEqual(self.index.get_counts()["total"], 2)
        with self.index._connect() as conn:
            self.assertEqual([tuple(r) for r in conn.execute(
                "SELECT source, library_name FROM presets ORDER BY source"
            )], [("preset", "Presets"), ("sample", "Nested Samples")])

        self.index.run(limit=1)  # The most-specific sample root is scanned first.
        self.cfg.preset_libraries.remove(narrow)
        self.assertEqual(self.index.export_index(), 1)
        result, = self.search.search(_signal(self.root / "query.wav", 251))
        self.assertEqual(result["library_name"], "Samples")
        self.cfg.preset_libraries.remove(self.sample_root)
        self.assertEqual(self.search.stats()["sample"], 0)  # No wait for background export.
        self.assertEqual(self.index.export_index(), 0)
        self.assertEqual(hashlib.sha256(sample.read_bytes()).hexdigest(), file_hash)
        self.assertTrue(native.is_file())
        self.cfg.preset_libraries.append(narrow)
        self.assertEqual(self.index.export_index(), 1)  # Cache can be reused after re-adding the root.

    def test_mixed_rank_filters_arp_duplicates_and_reference_exclusion(self) -> None:
        arp_sample = _signal(self.library / "ARP sample.wav", 120)
        native = self.library / "Tone.SerumPreset"
        legacy = self.library / "Legacy.fxp"
        arp = self.library / "ARP preset.SerumPreset"
        for path in (native, legacy, arp):
            path.write_bytes(path.name.encode() if path == arp else b"duplicate preset data")
        self.cfg.preset_libraries.append(self.preset_root)
        rendered_paths = []

        def render(synth, items, stop_event, progress_cb):
            self.assertEqual(synth, "serum2")
            for item in items:
                path = Path(item["preset_path"])
                rendered_paths.append(path)
                preview = _signal(Path(item["output_wav"]), 830 if path == arp else 1300)
                audio = F.load_mono(preview)
                fp = F.fingerprint(F.spectrogram(audio))
                features = self.index.anchor_dir / f"{item['id']}.npz"
                np.savez(features, fingerprints=[fp, fp], clips=[align_and_pad_clip(audio)] * 2)
                self.index._update_row(item["id"], "rendered", str(preview), [str(features)], [60, 66])

        with mock.patch.object(self.index, "_run_render_batch", side_effect=render):
            self.assertEqual(self.index.run()["indexed"], 4)
        self.assertCountEqual(rendered_paths, [native, legacy, arp])
        q_sample = _signal(self.root / "query-sample.wav", 121)
        q_preset = _signal(self.root / "query-preset.wav", 1298)
        self.assertEqual(self.search.search(q_sample, top_k=1)[0]["source"], "sample")
        self.assertEqual(self.search.search(q_preset, top_k=1)[0]["source"], "preset")
        both = self.search.search(q_sample)
        self.assertEqual([r["source"] for r in both], ["sample", "preset"])
        self.assertEqual(both[0]["preview_path"], str(arp_sample))
        self.assertEqual(both[0]["preview_wav_path"], str(arp_sample))
        self.assertEqual(both[0]["path"], both[0]["preset_path"])
        self.assertEqual(len(both[1]["also_in"]), 1)
        self.assertEqual([r["source"] for r in self.search.search(q_sample, include_samples=False)], ["preset"])
        self.assertEqual([r["source"] for r in self.search.search(q_sample, include_presets=False)], ["sample"])
        self.assertEqual(self.search.search(q_sample, include_samples=False, include_presets=False), [])
        self.assertEqual(self.search.search(arp_sample, include_presets=False), [])
        self.assertEqual(len(self.search.search(q_sample, exclude_arps=False)), 3)

        with mock.patch.multiple(server, _config=self.cfg, _search_engine=self.search, _embedder=self.clap):
            status, health = _asgi_json(server.app, "GET", "/health")
            self.assertEqual((status, health["sample_count"], health["preset_count"], health["indexed_count"]),
                             (200, 1, 3, 4))
            for flags, sources in (({}, ["sample", "preset"]), ({"synth": "serum2"}, ["sample", "preset"]),
                                   ({"include_samples": False}, ["preset"]),
                                   ({"include_presets": False}, ["sample"]),
                                   ({"include_samples": False, "include_presets": False}, [])):
                status, response = _asgi_json(server.app, "POST", "/search-path", {"path": str(q_sample), **flags})
                self.assertEqual(status, 200)
                self.assertEqual([row["source"] for row in response["results"]], sources)
            status, response = _asgi_multipart(server.app, "/search", {"include_presets": "false"},
                                               ("file", "renamed.wav", arp_sample.read_bytes()))
            self.assertEqual((status, response["results"]), (200, []))

    def test_migrate_old_db_and_snapshot_without_reusing_serum1_features(self) -> None:
        native = self.library / "Native.SerumPreset"
        legacy = self.library / "Old.fxp"
        native.write_bytes(b"native")
        legacy.write_bytes(b"old")
        self.cfg.preset_libraries.append(self.preset_root)
        native_id = _seed_indexed_preset(self.index, native, seed=3)
        old_id = _seed_indexed_preset(self.index, legacy, seed=4)
        self.assertEqual(self.index.export_index(), 2)
        meta_path = self.cfg.index_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for row in meta["presets"]:
            del row["source"]
            if row["preset_path"] == str(legacy):
                row["synth"] = "serum1"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with self.index._connect() as conn:
            conn.execute("UPDATE presets SET synth = 'serum1' WHERE id = ?", (old_id,))
            conn.execute("ALTER TABLE presets DROP COLUMN source")
            native_vector = conn.execute("SELECT embedding FROM presets WHERE id = ?", (native_id,)).fetchone()[0]

        self.assertEqual(self.search.stats()["preset"], 1)
        self.assertEqual(self.search._anchor_to_preset.tolist(), [0] * len(F.ANCHOR_NOTES))
        self.assertEqual(PresetIndexer(self.cfg, read_only=True).get_counts()["indexed"], 1)
        reopened = PresetIndexer(self.cfg, self.clap, self.timbre)
        self.assertEqual(reopened.export_index(), 1)
        reopened.scan_libraries()
        with reopened._connect() as conn:
            rows = conn.execute("SELECT id, synth, source, status, embedding FROM presets ORDER BY id").fetchall()
        self.assertEqual(tuple(rows[0]), (native_id, "serum2", "preset", "indexed", native_vector))
        self.assertEqual(tuple(rows[1])[1:], ("serum2", "preset", "pending", None))
        self.assertNotEqual(rows[1]["id"], old_id)

    def test_converter_change_requeues_only_fxp(self) -> None:
        self.cfg.preset_libraries.append(self.preset_root)
        native = self.library / "Native.SerumPreset"
        legacy = self.library / "Legacy.fxp"
        native.write_bytes(b"native")
        legacy.write_bytes(b"legacy")
        self.index._sync_pipeline_config()
        _seed_indexed_preset(self.index, native)
        _seed_indexed_preset(self.index, legacy)
        self.assertFalse(self.index._sync_pipeline_config())
        with mock.patch("src.legacy_converter.CONVERTER_REVISION", "new-revision"):
            self.assertTrue(self.index._sync_pipeline_config())
        with self.index._connect() as conn:
            statuses = {r["extension"].lower(): r["status"] for r in conn.execute("SELECT extension, status FROM presets")}
        self.assertEqual(statuses, {".serumpreset": "indexed", ".fxp": "pending"})

    def test_load_mixed_config_ignores_old_runtime(self) -> None:
        cfg_path = self.root / "config.json"
        cfg_path.write_text(json.dumps({
            "serum1_plugin_path": str(self.root / "Serum.vst3"),
            "serum2_plugin_path": "",
            "preset_libraries": [
                {"path": str(self.library), "synth": "serum1"},
                self.sample_root.to_dict(),
                {"path": str(self.library), "synth": "serum2"},
            ],
        }), encoding="utf-8")
        with mock.patch.dict(os.environ, {"SERUM1_PLUGIN_PATH": "Serum.vst3", "SERUM2_PLUGIN_PATH": ""}):
            cfg = load_config(cfg_path, auto_detect_if_empty=False)
        self.assertIsNone(cfg.serum2_plugin_path)
        self.assertNotIn("serum1_plugin_path", cfg.to_dict())
        self.assertEqual([(lib.synth, lib.source) for lib in cfg.preset_libraries],
                         [("serum2", "sample"), ("serum2", "preset")])
