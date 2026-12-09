"""Serum 2 renderer and FXP worker tests; no installed plugin or converter needed."""

import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from scripts.capture_serum2_init import extract_init_frame
from src import legacy_converter, render_worker, renderer


class LocalInitCaptureTests(unittest.TestCase):
    @staticmethod
    def snapshot(component: str, fmt: int = 2) -> tuple[bytes, bytes]:
        frame = bytes.fromhex("28b52ffd") + b"synthetic"
        header = json.dumps({"component": component}).encode()
        record = b"XferJson\0" + struct.pack("<Q", len(header)) + header + struct.pack("<II", 40, fmt) + frame
        alphabet = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
        value = int.from_bytes(record, "little")
        encoded = "".join(alphabet[(value >> bit) & 63] for bit in range(0, len(record) * 8, 6))
        xml = f"<VST3PluginState><IComponent>{len(record)}.{encoded}</IComponent></VST3PluginState>".encode()
        return b"VC2!" + struct.pack("<I", len(xml)) + xml, frame

    def test_extracts_processor_frame_from_snapshot(self):
        state, frame = self.snapshot("processor")
        self.assertEqual(extract_init_frame(state), frame)

    def test_rejects_controller_unknown_format_and_truncation(self):
        wrong_component, _ = self.snapshot("controller")
        wrong_format, _ = self.snapshot("processor", fmt=1)
        state, _ = self.snapshot("processor")
        for invalid in (wrong_component, wrong_format, state[:-1]):
            with self.subTest(state=invalid), self.assertRaises(ValueError):
                extract_init_frame(invalid)


class ConverterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.preset = self.root / "-été Bass.FXP"
        self.preset.write_bytes(b"original FXP")
        self.exe = self.root / "converter with spaces.exe"
        self.exe.touch()
        env = patch.dict(os.environ, {legacy_converter.CONVERTER_ENV: str(self.exe)})
        env.start()
        self.addCleanup(env.stop)

    def test_explicit_output_and_disposable_input(self):
        def run(args, **kwargs):
            self.assertEqual(args, [str(self.exe.resolve()), "convert-fxp", "--out",
                                    str(self.scratch.resolve()), str(self.scratch.resolve() / "preset.fxp")])
            self.assertEqual(kwargs["cwd"], self.scratch.resolve())
            self.assertEqual(kwargs["timeout"], legacy_converter.CONVERTER_TIMEOUT_SEC)
            staged = Path(args[-1])
            self.assertEqual(staged.read_bytes(), self.preset.read_bytes())
            staged.write_bytes(b"converter altered only the staged copy")
            (self.scratch / "preset.SerumPreset").write_bytes(b"native file")
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(legacy_converter.subprocess, "run", side_effect=run):
            output = legacy_converter.convert_fxp(self.preset, self.scratch)
        self.assertEqual(output.read_bytes(), b"native file")
        self.assertEqual(self.preset.read_bytes(), b"original FXP")
        self.assertFalse(self.preset.with_suffix(".SerumPreset").exists())

    def test_missing_converter_is_explicit(self):
        os.environ.pop(legacy_converter.CONVERTER_ENV)
        with patch.object(legacy_converter, "_BUNDLED_CONVERTER", self.root / "absent.exe"):
            with self.assertRaisesRegex(legacy_converter.LegacyConversionError, "SOUND_DETOX_FXP_CONVERTER"):
                legacy_converter.convert_fxp(self.preset, self.scratch)
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_invalid_override_does_not_fall_back_to_bundle(self):
        os.environ[legacy_converter.CONVERTER_ENV] = str(self.root / "absent.exe")
        with patch.object(legacy_converter, "_BUNDLED_CONVERTER", self.exe):
            with self.assertRaisesRegex(legacy_converter.LegacyConversionError, "does not name a converter file"):
                legacy_converter.convert_fxp(self.preset, self.scratch)

    def test_timeout(self):
        with patch.object(legacy_converter.subprocess, "run", side_effect=subprocess.TimeoutExpired([], 10)):
            with self.assertRaisesRegex(legacy_converter.LegacyConversionError, "timed out"):
                legacy_converter.convert_fxp(self.preset, self.scratch)

    def test_nonzero_exit_propagates_diagnostic(self):
        result = subprocess.CompletedProcess([], 1, "", "invalid FXP chunk")
        with patch.object(legacy_converter.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(legacy_converter.LegacyConversionError, "invalid FXP chunk"):
                legacy_converter.convert_fxp(self.preset, self.scratch)

    def test_zero_exit_without_output_is_failure(self):
        with patch.object(legacy_converter.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
            with self.assertRaisesRegex(legacy_converter.LegacyConversionError, "did not produce a SerumPreset"):
                legacy_converter.convert_fxp(self.preset, self.scratch)


class RendererTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plugin = self.root / "Serum2.vst3"
        self.plugin.touch()
        self.preview = self.root / "preview.wav"
        self.state = b"init"
        self.loads = []

        def load_state(path):
            data = Path(path).read_bytes()
            self.loads.append(data)
            if data != b"ignored":
                self.state = data

        synth = SimpleNamespace(
            save_state=lambda path: Path(path).write_bytes(self.state),
            load_state=load_state,
            clear_midi=Mock(),
            add_midi_note=Mock(),
            get_audio=Mock(return_value=np.full((2, 1024), 0.1, dtype=np.float32)),
        )
        engine = SimpleNamespace(make_plugin_processor=Mock(return_value=synth), load_graph=Mock(), render=Mock())
        self.decode = Mock(side_effect=lambda path: ({}, Path(path).read_bytes()))
        modules = {
            "dawdreamer": SimpleNamespace(RenderEngine=Mock(return_value=engine)),
            "serum2_preset_loader": SimpleNamespace(decode_preset_file=self.decode, convert_preset_tree=lambda tree: tree),
            "src.features": SimpleNamespace(
                ANCHOR_NOTES=[48, 60], ANCHOR_NOTE_SEC=1.0, ANCHOR_TAIL_SEC=0.1,
                fingerprint=lambda x: np.array([x.max()]), spectrogram=lambda x: x,
                to_mono_feature_sr=lambda x, sr: x.mean(axis=0),
            ),
        }
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(sys.modules, modules))
        stack.enter_context(patch.object(renderer, "_ascii_temp_dir", return_value=self.root))
        self.session = renderer.BatchHostSession("serum2", self.plugin)

    def test_native_bypasses_converter_and_reuses_decoded_state(self):
        src = self.root / "native.SerumPreset"
        src.write_bytes(b"native state")
        with patch.object(renderer, "convert_fxp") as convert:
            path, feats, clips, notes = self.session.render_preset(src, self.preview)
        convert.assert_not_called()
        self.decode.assert_called_once_with(str(src))
        self.assertEqual(self.loads, [b"init", b"native state", b"native state"])
        self.assertEqual(path, self.preview)
        self.assertEqual(sf.info(path).channels, 2)
        self.assertEqual(feats.dtype, np.float32)
        self.assertEqual(clips.shape, (2, 22050))
        self.assertEqual(notes, [48, 60])

    def test_legacy_converts_once_and_cleans_scratch(self):
        src = self.root / "legacy.fxp"
        src.write_bytes(b"original FXP")

        def convert(source, scratch):
            self.assertEqual(source, src)
            converted = scratch / "preset.SerumPreset"
            converted.write_bytes(b"legacy state")
            return converted

        with patch.object(renderer, "convert_fxp", side_effect=convert) as converter:
            self.session.render_preset(src, self.preview)
        converter.assert_called_once()
        self.decode.assert_called_once()
        scratch = converter.call_args.args[1]
        self.assertFalse(scratch.exists())
        self.assertEqual(self.loads, [b"init", b"legacy state", b"legacy state"])
        self.assertEqual(src.read_bytes(), b"original FXP")

    def test_ignored_load_does_not_render_previous_patch_or_init(self):
        self.state = b"previous state"
        src = self.root / "rejected.fxp"

        def convert(source, scratch):
            converted = scratch / "preset.SerumPreset"
            converted.write_bytes(b"ignored")
            return converted

        with patch.object(renderer, "convert_fxp", side_effect=convert) as converter:
            with self.assertRaisesRegex(RuntimeError, "state did not change from init.*rejected.fxp"):
                self.session.render_preset(src, self.preview)
        self.assertEqual(self.loads, [b"init", b"ignored"])
        self.assertFalse(converter.call_args.args[1].exists())
        self.assertFalse(self.preview.exists())

    def test_rejects_non_serum2_and_non_vst3_hosts(self):
        with self.assertRaisesRegex(ValueError, "Only the Serum 2 VST3"):
            renderer.BatchHostSession("serum1", self.plugin)
        for name in ("Serum2.dll", "Serum.vst3"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Expected a Serum 2 VST3"):
                renderer.BatchHostSession("serum2", self.plugin.with_name(name))


class WorkerTests(unittest.TestCase):
    def test_item_failure_keeps_protocol_and_allows_next_item(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {
                "synth": "serum2", "plugin_path": "Serum2.vst3", "anchor_dir": str(root),
                "items": [
                    {"id": 4, "preset_path": "bad.fxp", "output_wav": str(root / "bad.wav")},
                    {"id": 5, "preset_path": "good.SerumPreset", "output_wav": str(root / "good.wav")},
                ],
            }
            manifest = root / "job.json"
            manifest.write_text(json.dumps(job), encoding="utf-8")
            host = Mock()
            host.last_preview_note = 60
            host.render_preset.side_effect = [
                legacy_converter.LegacyConversionError("converter unavailable"),
                (root / "good.wav", np.ones((1, 2)), np.ones((1, 22050)), [60]),
            ]
            features = SimpleNamespace(fingerprint=lambda x: x, spectrogram=lambda x: x,
                                       to_mono_feature_sr=lambda x, sr: x)
            stdout = io.StringIO()
            with (
                patch.object(sys, "argv", ["worker", str(manifest)]),
                patch.object(render_worker, "_exit_when_parent_dies"),
                patch.object(render_worker, "BatchHostSession", return_value=host),
                patch.dict(sys.modules, {"src.features": features}),
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(render_worker.main(), 0)
            ready, first, second = map(json.loads, stdout.getvalue().splitlines())
            self.assertEqual(ready, {"event": "ready"})
            self.assertEqual(first, {"event": "item", "id": 4, "status": "failed", "error": "converter unavailable"})
            self.assertEqual(second, {
                "event": "item", "id": 5, "status": "rendered", "anchor_notes": [60], "preview_note": 60,
                "preview_wav": str(root / "good.wav"), "features_path": str(root / "5.npz"),
            })
            self.assertFalse((root / "4.npz").exists())
            with np.load(second["features_path"]) as data:
                self.assertEqual(data["fingerprints"].dtype, np.float16)
                self.assertEqual(data["clips"].dtype, np.float16)
                np.testing.assert_array_equal(data["anchor_notes"], np.array([60], dtype=np.int16))


if __name__ == "__main__":
    unittest.main()
