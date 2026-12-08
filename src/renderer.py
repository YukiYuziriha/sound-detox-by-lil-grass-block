"""Headless VST preset renderer and audio post-processor for Serum 1 and Serum 2."""

from __future__ import annotations

import copy
import os
import struct
import sys
import tempfile
import time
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
            # macOS .vst3 / .vst packages are bundles; pedalboard & dawdreamer load the bundle path directly
            return plugin_path
        else:
            linux_dir = plugin_path / "Contents" / "x86_64-linux"
            if linux_dir.is_dir():
                matches = sorted(linux_dir.glob("*.so"))
                if matches:
                    return matches[0]

    return plugin_path


def _win32_short_path(path: Path) -> Path | None:
    """Return an ASCII 8.3 short path on Windows when available, or None."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        raw = str(path)
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(raw, buf, len(buf))
        if n > 0 and n < len(buf) and buf.value.isascii():
            return Path(buf.value)
    except Exception:
        pass
    return None


def _ascii_temp_dir() -> Path:
    """A writable temp folder whose path is pure ASCII.

    %TEMP% lives under the user profile, so it is non-ASCII for e.g. Cyrillic Windows
    usernames, which is exactly the case the ASCII copy is meant to work around.
    """
    raw_tmp = Path(tempfile.gettempdir())
    candidates: list[Path] = [raw_tmp]
    if sys.platform == "win32":
        if not str(raw_tmp).isascii():
            short_tmp = _win32_short_path(raw_tmp)
            if short_tmp is not None:
                candidates.append(short_tmp)
        candidates.append(Path(os.environ.get("ProgramData", "C:/ProgramData")) / "SerumFinder" / "tmp")
        candidates.append(Path(os.environ.get("PUBLIC", "C:/Users/Public")) / "SerumFinder" / "tmp")
        candidates.append(Path(os.environ.get("SystemRoot", "C:/Windows")) / "Temp" / "SerumFinder")
        candidates.append(Path(os.environ.get("SystemDrive", "C:") + "/") / "SerumFinderTmp")
    else:
        candidates.append(Path("/tmp/SerumFinder"))
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "tmp")
    for cand in candidates:
        if not str(cand).isascii():
            continue
        try:
            cand.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=cand):
                pass
            return cand
        except OSError:
            continue
    return raw_tmp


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
    """Reject silent renders, normalize to -1 dBFS, and trim excessive trailing silence."""
    stereo = ensure_stereo(audio)
    if stereo.size and not np.isfinite(stereo).all():
        raise RuntimeError("Rendered audio contains NaN/Inf samples.")
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak < 1e-4:
        raise SilentRenderError(f"Rendered audio is silent (peak={peak:.2e}).")

    target_peak = float(10.0 ** (target_dbfs / 20.0))
    scale = target_peak / peak
    normalized = np.clip(stereo * scale, -1.0, 1.0).astype(np.float32)

    # Trim trailing silence relative to the normalized peak (-60 dB below target_peak)
    # so quiet presets are not truncated before normalization.
    abs_mono = np.max(np.abs(normalized), axis=0)
    active = np.where(abs_mono > target_peak * 1e-3)[0]
    if active.size > 0:
        min_samples = int(0.25 * sample_rate)
        tail_margin = int(0.15 * sample_rate)
        end_idx = min(normalized.shape[1], max(min_samples, int(active[-1]) + tail_margin))
        normalized = normalized[:, :end_idx]

    return normalized


PREVIEW_LOW_MIDI = 36  # C2 low-register audition preview


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write (channels, samples) float32 audio to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.T.astype(np.float32), sample_rate, subtype="PCM_16")
    return path


def write_mp3(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write (channels, samples) float32 audio to a 256 kbps CBR MP3 file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(path),
        audio.T.astype(np.float32),
        sample_rate,
        format="MP3",
        subtype="MPEG_LAYER_III",
        bitrate_mode="CONSTANT",
        compression_level=0.25,
    )
    return path


def _write_preview_file(path: Path, audio: np.ndarray, sample_rate: int, delete_stale_wav: bool = True) -> Path:
    """Write a preview file (MP3 256 kbps for .mp3 targets, WAV otherwise) and optionally clean legacy .wav."""
    if path.suffix.lower() == ".mp3":
        write_mp3(path, audio, sample_rate)
        if delete_stale_wav:
            path.with_suffix(".wav").unlink(missing_ok=True)
    else:
        write_wav(path, audio, sample_rate)
    return path


class BatchHostSession:
    """Keeps a single Serum 1 or Serum 2 host alive across a batch of presets.

    Presets are rendered exactly as they ship (with their own FX), because that is what a
    user hears and bounces. Stripping reverb/delay made the index sound different from the
    queries and crashed Serum 2 on many presets.
    """

    def __init__(
        self,
        synth_kind: str,
        plugin_path: Path,
        sample_rate: int = 48000,
        note_midi: int = 60,
        note_velocity: int = 100,
        note_duration: float = 2.0,
        tail_duration: float = 1.0,
        disable_s2_clips: bool = True,
    ) -> None:
        self.synth_kind = synth_kind
        self.plugin_path = resolve_vst3_path(plugin_path)
        self.sample_rate = sample_rate
        self.note_midi = note_midi
        self.note_velocity = note_velocity
        self.note_duration = note_duration
        self.tail_duration = tail_duration
        self.total_duration = note_duration + tail_duration
        self.disable_s2_clips = bool(disable_s2_clips)

        self._mode: str = ""
        self._engine: Any = None
        self._synth: Any = None
        self._pb_plugin: Any = None
        self._pb_pd0: bytes = b""
        self._s2_cache_key: str = ""
        self._s2_cache_blob: bytes = b""
        self._init_session()

    def _init_session(self) -> None:
        load_path = self.plugin_path
        if sys.platform == "win32" and not str(load_path).isascii():
            load_path = _win32_short_path(load_path) or load_path
        ext = load_path.suffix.lower()
        if self.synth_kind == "serum2":
            import dawdreamer as dd

            self._mode = "dawdreamer_serum2"
            self._engine = dd.RenderEngine(self.sample_rate, 512)
            self._synth = self._engine.make_plugin_processor("serum2", str(load_path))
            self._engine.load_graph([(self._synth, [])])
        elif ext in (".dll", ".vst"):
            import dawdreamer as dd

            self._mode = "dawdreamer_vst2"
            self._engine = dd.RenderEngine(self.sample_rate, 512)
            self._synth = self._engine.make_plugin_processor("serum1", str(load_path))
            self._engine.load_graph([(self._synth, [])])
        elif ext == ".vst3":
            import pedalboard

            self._mode = "pedalboard_vst3"
            self._pb_plugin = pedalboard.load_plugin(str(load_path))
            pd0 = self._pb_plugin.preset_data
            if pd0 is None or len(pd0) < 48:
                raise RuntimeError("Serum.vst3 did not expose a valid preset_data header.")
            self._pb_pd0 = pd0
        else:
            raise ValueError(f"Unsupported plugin file extension: {self.plugin_path}")

    def load_preset(self, preset_path: Path) -> None:
        """Load a preset into the running host."""
        ext = preset_path.suffix.lower()
        if self._mode == "dawdreamer_vst2":
            if str(preset_path).isascii():
                ok = self._synth.load_preset(str(preset_path))
            else:
                # DawDreamer cannot open non-ASCII paths on Windows: load an ASCII-named copy
                with tempfile.NamedTemporaryFile(suffix=".fxp", delete=False, dir=_ascii_temp_dir()) as tf:
                    tf.write(preset_path.read_bytes())
                    tmp_fxp = tf.name
                try:
                    ok = self._synth.load_preset(tmp_fxp)
                finally:
                    if os.path.exists(tmp_fxp):
                        os.unlink(tmp_fxp)
            if not ok:
                raise RuntimeError(f"Serum rejected preset {preset_path.name}")
        elif self._mode == "pedalboard_vst3":
            fxp_info = parse_fxp(preset_path)
            vp_bytes = build_vstpreset(self._pb_pd0, fxp_info.chunk)
            with tempfile.NamedTemporaryFile(suffix=".vstpreset", delete=False, dir=_ascii_temp_dir()) as tf:
                tf.write(vp_bytes)
                tmp_vp = tf.name
            try:
                self._pb_plugin.load_preset(tmp_vp)
            finally:
                if os.path.exists(tmp_vp):
                    os.unlink(tmp_vp)
        elif self._mode == "dawdreamer_serum2":
            if ext != ".serumpreset":
                raise ValueError(f"Serum 2 host expects .SerumPreset, got {preset_path.name}")
            import serum2_preset_loader

            if self._s2_cache_key != str(preset_path):
                _, tree = serum2_preset_loader.decode_preset_file(str(preset_path))
                if (
                    self.disable_s2_clips
                    and isinstance(tree.get("ClipPlayer0"), dict)
                    and isinstance(tree["ClipPlayer0"].get("plainParams"), dict)
                    and tree["ClipPlayer0"]["plainParams"].get("kParamEnabled", 0.0) != 0.0
                ):
                    tree = copy.deepcopy(tree)
                    tree["ClipPlayer0"]["plainParams"]["kParamEnabled"] = 0.0
                self._s2_cache_blob = serum2_preset_loader.convert_preset_tree(tree)
                self._s2_cache_key = str(preset_path)
            blob = self._s2_cache_blob
            # DawDreamer cannot open non-ASCII paths on Windows (e.g. Cyrillic %TEMP%)
            with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=_ascii_temp_dir()) as tf:
                tf.write(blob)
                tmp_state = tf.name
            try:
                self._synth.load_state(tmp_state)
            finally:
                if os.path.exists(tmp_state):
                    os.unlink(tmp_state)
        else:
            raise RuntimeError(f"Unknown host mode: {self._mode}")

    def render_note(self, note: int, note_dur: float, tail_dur: float, velocity: int | None = None) -> np.ndarray:
        """Render one held MIDI note with the currently loaded preset -> (channels, samples)."""
        vel = int(velocity if velocity is not None else self.note_velocity) & 0x7F
        if self._mode in ("dawdreamer_vst2", "dawdreamer_serum2"):
            self._synth.clear_midi()
            self._synth.add_midi_note(int(note), vel, 0.0, float(note_dur))
            self._engine.render(float(note_dur + tail_dur))
            return np.asarray(self._synth.get_audio(), dtype=np.float32).copy()
        midi_events = [
            (bytes([0x90, int(note) & 0x7F, vel]), 0.0),
            (bytes([0x80, int(note) & 0x7F, 0]), float(note_dur)),
        ]
        return np.asarray(
            self._pb_plugin(
                midi_events,
                duration=float(note_dur + tail_dur),
                sample_rate=self.sample_rate,
                num_channels=2,
                reset=False,
            ),
            dtype=np.float32,
        )

    def render_events(
        self,
        events: list[tuple[int, int, float, float]],
        total_dur: float,
    ) -> np.ndarray:
        """Render a sequence of (midi, velocity, start_sec, dur_sec) events -> (channels, samples)."""
        if self._mode in ("dawdreamer_vst2", "dawdreamer_serum2"):
            self._synth.clear_midi()
            for midi_n, vel, st_sec, dur_sec in events:
                self._synth.add_midi_note(
                    int(midi_n),
                    int(vel) & 0x7F,
                    max(0.0, float(st_sec)),
                    max(0.03, float(dur_sec)),
                )
            self._engine.render(float(total_dur))
            return np.asarray(self._synth.get_audio(), dtype=np.float32).copy()

        midi_events: list[tuple[bytes, float]] = []
        for midi_n, vel, st_sec, dur_sec in events:
            t0 = max(0.0, float(st_sec))
            t1 = t0 + max(0.03, float(dur_sec))
            v = int(vel) & 0x7F
            m = int(midi_n) & 0x7F
            midi_events.append((bytes([0x90, m, v]), t0))
            midi_events.append((bytes([0x80, m, 0]), t1))
        midi_events.sort(key=lambda item: item[1])
        return np.asarray(
            self._pb_plugin(
                midi_events,
                duration=float(total_dur),
                sample_rate=self.sample_rate,
                num_channels=2,
                reset=False,
            ),
            dtype=np.float32,
        )

    def render_preset(
        self,
        preset_path: Path,
        output_preview: Path,
        output_low_preview: Path | None = None,
        delete_stale_wav: bool = True,
    ) -> tuple[Path, Path | None, np.ndarray, np.ndarray, list[int], np.ndarray]:
        """Render dual-register audition MP3s, timbre fingerprints, 1 s clips, and in-memory CLAP waveform.

        The preset is reloaded before each note so LFOs, glide, delay/reverb tails and
        voice state from the previous note never leak into the next one; a user bouncing a
        note in a DAW always starts from a freshly loaded patch too.

        Returns (preview_mid_path, preview_low_path, fingerprints [n_anchors, FEATURE_DIM],
                 clips [n_anchors, 22050], anchor_notes, clap_waveform).
        """
        from src.embedder import preprocess_clap_waveform
        from src.features import ANCHOR_NOTE_SEC, ANCHOR_NOTES, ANCHOR_TAIL_SEC, fingerprint, spectrogram, to_mono_feature_sr
        from src.timbre import align_and_pad_clip

        notes = list(ANCHOR_NOTES)
        if self.note_midi not in notes:
            notes.append(self.note_midi)
        if output_low_preview is not None and PREVIEW_LOW_MIDI not in notes:
            notes.append(PREVIEW_LOW_MIDI)

        wet_ok = False
        written_low: Path | None = None
        clap_proc: np.ndarray | None = None
        feats: list[np.ndarray] = []
        clips: list[np.ndarray] = []
        used_notes: list[int] = []
        fallback_proc: np.ndarray | None = None
        fallback_dist: int = 10**9

        def _render_pass(settle_sec: float = 0.0) -> None:
            nonlocal wet_ok, written_low, clap_proc, fallback_proc, fallback_dist
            for n in notes:
                self.load_preset(preset_path)
                if settle_sec > 0.0:
                    time.sleep(settle_sec)
                is_mid_preview = n == self.note_midi
                is_low_preview = output_low_preview is not None and n == PREVIEW_LOW_MIDI
                if is_mid_preview or is_low_preview:
                    # The audition note doubles as an anchor: its first WINDOW_SEC is the same audio
                    raw = self.render_note(n, self.note_duration, self.tail_duration)
                else:
                    raw = self.render_note(n, ANCHOR_NOTE_SEC, ANCHOR_TAIL_SEC)
                try:
                    proc = postprocess_audio(raw, self.sample_rate)
                except SilentRenderError:
                    continue
                dist = abs(int(n) - int(self.note_midi))
                if dist < fallback_dist:
                    fallback_dist = dist
                    fallback_proc = proc
                if is_mid_preview:
                    _write_preview_file(output_preview, proc, self.sample_rate, delete_stale_wav=delete_stale_wav)
                    wet_ok = True
                    clap_proc = proc
                if is_low_preview and output_low_preview is not None:
                    _write_preview_file(output_low_preview, proc, self.sample_rate, delete_stale_wav=delete_stale_wav)
                    written_low = output_low_preview
                if n in ANCHOR_NOTES:
                    mono = to_mono_feature_sr(proc, self.sample_rate)
                    feats.append(fingerprint(spectrogram(mono)))
                    clips.append(align_and_pad_clip(mono))
                    used_notes.append(int(n))

        _render_pass(settle_sec=0.0)
        if not feats and self._mode == "dawdreamer_serum2":
            # Serum 2 multisample/drum-kit patches can load sample assets asynchronously on load_state()
            _render_pass(settle_sec=0.2)

        if not feats:
            raise SilentRenderError(f"Rendered audio is silent across all notes for {preset_path.name}")
        if not wet_ok:
            # Silent on the default note (e.g. keysplit): try rendering a longer preview on a
            # note that already sounded, and fall back to the saved non-silent audio if the reload
            # misses (e.g. async Serum 2 multisample reload).
            alt_note = used_notes[len(used_notes) // 2]
            try:
                self.load_preset(preset_path)
                if self._mode == "dawdreamer_serum2":
                    time.sleep(0.15)
                alt = postprocess_audio(
                    self.render_note(alt_note, self.note_duration, self.tail_duration),
                    self.sample_rate,
                )
                _write_preview_file(output_preview, alt, self.sample_rate, delete_stale_wav=delete_stale_wav)
                clap_proc = alt
            except SilentRenderError:
                assert fallback_proc is not None
                _write_preview_file(output_preview, fallback_proc, self.sample_rate, delete_stale_wav=delete_stale_wav)
                clap_proc = fallback_proc

        if output_low_preview is not None and written_low is None:
            output_low_preview.unlink(missing_ok=True)
            if delete_stale_wav:
                output_low_preview.with_suffix(".wav").unlink(missing_ok=True)

        assert clap_proc is not None
        clap_waveform = preprocess_clap_waveform(clap_proc, sr=self.sample_rate, apply_dereverb=False)

        return (
            output_preview,
            written_low,
            np.stack(feats).astype(np.float32),
            np.stack(clips).astype(np.float16),
            used_notes,
            clap_waveform.astype(np.float32),
        )
