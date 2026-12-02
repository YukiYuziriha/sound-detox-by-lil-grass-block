"""Headless VST preset renderer and audio post-processor for Serum 1 and Serum 2."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


class SilentRenderError(RuntimeError):
    """Raised when a rendered preset produces only silence."""


@dataclass
class FxpInfo:
    """Parsed metadata and opaque chunk payload from a Steinberg .fxp file."""

    magic: bytes
    fx_magic: bytes
    version: int
    fx_id: bytes
    fx_version: int
    num_params: int
    program_name: str
    chunk: bytes


def resolve_vst3_path(plugin_path: Path) -> Path:
    """Resolve a .vst3 bundle directory to its platform binary if needed."""
    if not plugin_path.exists():
        raise FileNotFoundError(f"Plugin path not found: {plugin_path}")

    if plugin_path.is_file():
        return plugin_path

    if plugin_path.is_dir() and plugin_path.suffix.lower() == ".vst3":
        if sys.platform == "win32":
            arch_dir = plugin_path / "Contents" / "x86_64-win"
            candidate = arch_dir / plugin_path.name
            if candidate.is_file():
                return candidate
            if arch_dir.is_dir():
                matches = sorted(arch_dir.glob("*.vst3"))
                if matches:
                    return matches[0]
        elif sys.platform == "darwin":
            macos_dir = plugin_path / "Contents" / "MacOS"
            if macos_dir.is_dir():
                files = [p for p in sorted(macos_dir.iterdir()) if p.is_file()]
                if files:
                    return files[0]
        else:
            linux_dir = plugin_path / "Contents" / "x86_64-linux"
            if linux_dir.is_dir():
                matches = sorted(linux_dir.glob("*.so"))
                if matches:
                    return matches[0]

    return plugin_path


def parse_fxp(preset_path: Path) -> FxpInfo:
    """Parse a Steinberg .fxp file and extract its opaque FPCh chunk."""
    data = preset_path.read_bytes()
    if len(data) < 60:
        raise ValueError(f"FXP file too small ({len(data)} bytes): {preset_path}")

    magic = data[0:4]
    if magic != b"CcnK":
        raise ValueError(f"Invalid FXP header magic {magic!r} in {preset_path}")

    fx_magic = data[8:12]
    version, fx_id, fx_version, num_params = struct.unpack(">I4sII", data[12:28])
    program_name = data[28:56].split(b"\x00", 1)[0].decode("utf-8", errors="replace")

    if fx_magic == b"FPCh":
        chunk_size = struct.unpack(">I", data[56:60])[0]
        chunk_end = 60 + chunk_size
        if chunk_end > len(data):
            raise ValueError(f"Truncated FPCh chunk in {preset_path}")
        return FxpInfo(
            magic=magic,
            fx_magic=fx_magic,
            version=version,
            fx_id=fx_id,
            fx_version=fx_version,
            num_params=num_params,
            program_name=program_name,
            chunk=data[60:chunk_end],
        )

    raise ValueError(f"Unsupported FXP type {fx_magic!r} in {preset_path}")


def build_vstpreset(template_preset_data: bytes, chunk: bytes) -> bytes:
    """Wrap an opaque Serum 1 FPCh chunk into a Steinberg .vstpreset container."""
    if len(template_preset_data) < 48 or template_preset_data[:4] != b"VST3":
        raise ValueError("Plugin preset_data does not contain a valid 48-byte VST3 preset header.")
    header_prefix = template_preset_data[:40]
    comp_offset = 48
    comp_len = len(chunk)
    list_offset = comp_offset + comp_len
    footer = b"List" + struct.pack("<I", 1) + b"Comp" + struct.pack("<QQ", comp_offset, comp_len)
    return header_prefix + struct.pack("<Q", list_offset) + chunk + footer


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Return float32 array with shape (2, num_samples)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] == 1:
        return np.repeat(arr, 2, axis=0)
    if arr.shape[0] > 2:
        return arr[:2]
    return arr


def postprocess_audio(audio: np.ndarray, sample_rate: int, target_dbfs: float = -1.0) -> np.ndarray:
    """Reject silent renders, trim excessive trailing silence, and normalize to -1 dBFS."""
    stereo = ensure_stereo(audio)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak < 1e-4:
        raise SilentRenderError(f"Rendered audio is silent (peak={peak:.2e}).")

    abs_mono = np.max(np.abs(stereo), axis=0)
    active = np.where(abs_mono > 1e-3)[0]
    if active.size > 0:
        min_samples = int(0.25 * sample_rate)
        tail_margin = int(0.15 * sample_rate)
        end_idx = min(stereo.shape[1], max(min_samples, int(active[-1]) + tail_margin))
        stereo = stereo[:, :end_idx]

    target_peak = float(10.0 ** (target_dbfs / 20.0))
    scale = target_peak / peak
    return np.clip(stereo * scale, -1.0, 1.0).astype(np.float32)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write (channels, samples) float32 audio to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.T.astype(np.float32), sample_rate, subtype="PCM_16")
    return path


def _strip_serum2_time_fx(tree: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow-copied Serum 2 preset tree with Reverb/Delay/Convolution modules removed."""
    dry_tree = dict(tree)
    for rack_key in ("FXRack0", "FXRack1", "FXRack2"):
        rack = dry_tree.get(rack_key)
        if not isinstance(rack, dict):
            continue
        fx_list = rack.get("FX")
        if not isinstance(fx_list, list):
            continue
        filtered_fx = [
            mod
            for mod in fx_list
            if not (
                isinstance(mod, dict)
                and any(
                    any(tok in str(k).lower() for tok in ("reverb", "delay", "conv"))
                    for k in mod.keys()
                )
            )
        ]
        new_rack = dict(rack)
        new_rack["FX"] = filtered_fx
        dry_tree[rack_key] = new_rack
    return dry_tree


class BatchHostSession:
    """Keeps a single Serum 1 or Serum 2 host alive across a batch of presets."""

    _SERUM1_TIME_FX_PARAM_NAMES = {"rev enable", "dly enable", "verb wet", "dly_wet"}

    def __init__(
        self,
        synth_kind: str,
        plugin_path: Path,
        sample_rate: int = 48000,
        note_midi: int = 60,
        note_velocity: int = 100,
        note_duration: float = 2.0,
        tail_duration: float = 1.0,
    ) -> None:
        self.synth_kind = synth_kind
        self.plugin_path = resolve_vst3_path(plugin_path)
        self.sample_rate = sample_rate
        self.note_midi = note_midi
        self.note_velocity = note_velocity
        self.note_duration = note_duration
        self.tail_duration = tail_duration
        self.total_duration = note_duration + tail_duration

        self._mode: str = ""
        self._engine: Any = None
        self._synth: Any = None
        self._pb_plugin: Any = None
        self._pb_pd0: bytes = b""
        self._s1_dry_param_indices: list[int] = []
        self._init_session()

    def _init_session(self) -> None:
        ext = self.plugin_path.suffix.lower()
        if self.synth_kind == "serum2":
            import dawdreamer as dd

            self._mode = "dawdreamer_serum2"
            self._engine = dd.RenderEngine(self.sample_rate, 512)
            self._synth = self._engine.make_plugin_processor("serum2", str(self.plugin_path))
            self._engine.load_graph([(self._synth, [])])
        elif ext == ".dll":
            import dawdreamer as dd

            self._mode = "dawdreamer_vst2"
            self._engine = dd.RenderEngine(self.sample_rate, 512)
            self._synth = self._engine.make_plugin_processor("serum1", str(self.plugin_path))
            self._engine.load_graph([(self._synth, [])])
            for p in self._synth.get_plugin_parameters_description():
                if str(p.get("name", "")).strip().lower() in self._SERUM1_TIME_FX_PARAM_NAMES:
                    self._s1_dry_param_indices.append(int(p["index"]))
        elif ext == ".vst3":
            import pedalboard

            self._mode = "pedalboard_vst3"
            self._pb_plugin = pedalboard.load_plugin(str(self.plugin_path))
            pd0 = self._pb_plugin.preset_data
            if pd0 is None or len(pd0) < 48:
                raise RuntimeError("Serum.vst3 did not expose a valid preset_data header.")
            self._pb_pd0 = pd0
        else:
            raise ValueError(f"Unsupported plugin file extension: {self.plugin_path}")

    def _render_note_dawdreamer(self, note: int, note_dur: float, tail_dur: float) -> np.ndarray:
        self._synth.clear_midi()
        self._synth.add_midi_note(int(note), self.note_velocity, 0.0, float(note_dur))
        self._engine.render(float(note_dur + tail_dur))
        return self._synth.get_audio().copy()

    def _render_note_pedalboard(self, note: int, note_dur: float, tail_dur: float) -> np.ndarray:
        midi_events = [
            (bytes([0x90, int(note) & 0x7F, self.note_velocity & 0x7F]), 0.0),
            (bytes([0x80, int(note) & 0x7F, 0]), float(note_dur)),
        ]
        return self._pb_plugin(
            midi_events,
            duration=float(note_dur + tail_dur),
            sample_rate=self.sample_rate,
            num_channels=2,
            reset=False,
        )

    def _bypass_serum1_time_fx(self) -> None:
        if self._mode == "dawdreamer_vst2":
            for idx in self._s1_dry_param_indices:
                try:
                    self._synth.set_parameter(idx, 0.0)
                except Exception:
                    pass
        elif self._mode == "pedalboard_vst3" and self._pb_plugin is not None:
            for attr in ("rev_enable", "dly_enable", "verb_wet", "dly_wet"):
                if hasattr(self._pb_plugin, attr):
                    try:
                        setattr(self._pb_plugin, attr, 0.0)
                    except Exception:
                        pass

    def _load_serum2_blob(self, state_blob: bytes) -> None:
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(state_blob)
            tmp_state = tf.name
        try:
            self._synth.load_state(tmp_state)
        finally:
            if os.path.exists(tmp_state):
                os.unlink(tmp_state)

    def render_preset(
        self,
        preset_path: Path,
        output_wav: Path,
        dry_anchor_dir: Path | None = None,
        timbre_notes: list[int] | None = None,
        timbre_note_duration: float = 1.2,
        timbre_tail_duration: float = 0.15,
        dry_timbre_render: bool = True,
    ) -> tuple[Path, list[Path]]:
        """Render wet audition WAV and optional dry multi-octave timbre anchor WAVs."""
        ext = preset_path.suffix.lower()
        notes = timbre_notes or [48, 60, 72]
        anchor_paths: list[Path] = []
        wet_audio: np.ndarray | None = None
        wet_ok = False

        if self._mode == "dawdreamer_vst2":
            self._synth.load_preset(str(preset_path))
            raw_wet = self._render_note_dawdreamer(self.note_midi, self.note_duration, self.tail_duration)
            try:
                wet_audio = postprocess_audio(raw_wet, self.sample_rate)
                write_wav(output_wav, wet_audio, self.sample_rate)
                wet_ok = True
            except SilentRenderError:
                wet_audio = None

            if dry_timbre_render and dry_anchor_dir is not None:
                self._bypass_serum1_time_fx()
                for n in notes:
                    raw_dry = self._render_note_dawdreamer(n, timbre_note_duration, timbre_tail_duration)
                    try:
                        proc = postprocess_audio(raw_dry, self.sample_rate)
                        ap = dry_anchor_dir / f"{output_wav.stem}_n{n}.wav"
                        write_wav(ap, proc, self.sample_rate)
                        anchor_paths.append(ap)
                    except SilentRenderError:
                        continue

        elif self._mode == "pedalboard_vst3":
            fxp_info = parse_fxp(preset_path)
            vp_bytes = build_vstpreset(self._pb_pd0, fxp_info.chunk)
            with tempfile.NamedTemporaryFile(suffix=".vstpreset", delete=False) as tf:
                tf.write(vp_bytes)
                tmp_vp = tf.name
            try:
                self._pb_plugin.load_preset(tmp_vp)
            finally:
                if os.path.exists(tmp_vp):
                    os.unlink(tmp_vp)

            raw_wet = self._render_note_pedalboard(self.note_midi, self.note_duration, self.tail_duration)
            try:
                wet_audio = postprocess_audio(raw_wet, self.sample_rate)
                write_wav(output_wav, wet_audio, self.sample_rate)
                wet_ok = True
            except SilentRenderError:
                wet_audio = None

            if dry_timbre_render and dry_anchor_dir is not None:
                self._bypass_serum1_time_fx()
                for n in notes:
                    raw_dry = self._render_note_pedalboard(n, timbre_note_duration, timbre_tail_duration)
                    try:
                        proc = postprocess_audio(raw_dry, self.sample_rate)
                        ap = dry_anchor_dir / f"{output_wav.stem}_n{n}.wav"
                        write_wav(ap, proc, self.sample_rate)
                        anchor_paths.append(ap)
                    except SilentRenderError:
                        continue

        elif self._mode == "dawdreamer_serum2":
            if ext != ".serumpreset":
                raise ValueError(f"Serum 2 host expects .SerumPreset, got {preset_path.name}")
            import serum2_preset_loader

            _, tree = serum2_preset_loader.decode_preset_file(str(preset_path))
            wet_blob = serum2_preset_loader.convert_preset_tree(tree)
            self._load_serum2_blob(wet_blob)
            raw_wet = self._render_note_dawdreamer(self.note_midi, self.note_duration, self.tail_duration)
            try:
                wet_audio = postprocess_audio(raw_wet, self.sample_rate)
                write_wav(output_wav, wet_audio, self.sample_rate)
                wet_ok = True
            except SilentRenderError:
                wet_audio = None

            if dry_timbre_render and dry_anchor_dir is not None:
                try:
                    dry_tree = _strip_serum2_time_fx(tree)
                    dry_blob = serum2_preset_loader.convert_preset_tree(dry_tree)
                    self._load_serum2_blob(dry_blob)
                except Exception:
                    # Fallback: keep wet tree if stripped conversion fails on an edge-case preset
                    pass
                for n in notes:
                    raw_dry = self._render_note_dawdreamer(n, timbre_note_duration, timbre_tail_duration)
                    try:
                        proc = postprocess_audio(raw_dry, self.sample_rate)
                        ap = dry_anchor_dir / f"{output_wav.stem}_n{n}.wav"
                        write_wav(ap, proc, self.sample_rate)
                        anchor_paths.append(ap)
                    except SilentRenderError:
                        continue
        else:
            raise RuntimeError(f"Unknown host mode: {self._mode}")

        if not wet_ok:
            if anchor_paths:
                # Preset was silent on default C3 (e.g. keysplit), salvage non-silent octave as preview
                data, sr = sf.read(str(anchor_paths[0]), dtype="float32")
                write_wav(output_wav, ensure_stereo(data.T), sr)
            else:
                raise SilentRenderError(f"Rendered audio is silent across all octaves for {preset_path.name}")

        return output_wav, anchor_paths
