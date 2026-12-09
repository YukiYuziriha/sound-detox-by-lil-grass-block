"""Headless VST preset renderer and audio post-processor for Serum 2."""

from __future__ import annotations

import hashlib
import os
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from src.legacy_converter import convert_fxp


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


def _ascii_temp_dir() -> Path:
    """A writable temp folder whose path is pure ASCII.

    %TEMP% lives under the user profile, so it is non-ASCII for e.g. Cyrillic Windows
    usernames, which is exactly the case the ASCII copy is meant to work around.
    """
    candidates = [Path(tempfile.gettempdir())]
    if sys.platform == "win32":
        candidates.append(Path(os.environ.get("PUBLIC", "C:/Users/Public")) / "SerumFinder" / "tmp")
        candidates.append(Path(os.environ.get("SystemDrive", "C:") + "/") / "SerumFinderTmp")
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "tmp")
    for cand in candidates:
        if not str(cand).isascii():
            continue
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir())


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


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write (channels, samples) float32 audio to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.T.astype(np.float32), sample_rate, subtype="PCM_16")
    return path


class BatchHostSession:
    """Keeps a single Serum 2 VST3 host alive across a batch of presets.

    Presets are rendered with their own FX, because that is what a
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
    ) -> None:
        if synth_kind != "serum2":
            raise ValueError(f"Only the Serum 2 VST3 is supported, got {synth_kind!r}")
        resolved = plugin_path.resolve()
        if any(path.name.casefold() != "serum2.vst3" for path in (plugin_path, resolved)):
            raise ValueError(f"Expected a Serum 2 VST3 plugin path, got {plugin_path}")
        self.synth_kind = synth_kind
        self.plugin_path = resolve_vst3_path(resolved)
        if sys.platform == "win32" and self.plugin_path.name.casefold() != "serum2.vst3":
            raise ValueError(f"Expected Serum2.vst3 inside {plugin_path}, got {self.plugin_path.name}")
        self.sample_rate = sample_rate
        self.note_midi = note_midi
        self.note_velocity = note_velocity
        self.note_duration = note_duration
        self.tail_duration = tail_duration
        self.total_duration = note_duration + tail_duration
        self.last_preview_note = note_midi  # the note the last preview WAV actually sounds at

        import dawdreamer as dd

        self._engine = dd.RenderEngine(self.sample_rate, 512)
        self._synth = self._engine.make_plugin_processor("serum2", str(self.plugin_path))
        self._engine.load_graph([(self._synth, [])])
        # Absorb the lazy first-render initialization before capturing the init patch.
        self.render_note(48, 0.05, 0.05, velocity=127)
        with tempfile.TemporaryDirectory(dir=_ascii_temp_dir(), prefix="serum2-init-") as tmp:
            init_path = Path(tmp) / "init.bin"
            self._synth.save_state(str(init_path))
            self._init_state = init_path.read_bytes()
            if not self._init_state:
                raise RuntimeError("Serum 2 did not expose its initial state")
        self._init_digest = hashlib.sha256(self._init_state).digest()

    def _prepare_state(self, preset_path: Path, scratch: Path) -> Path:
        ext = preset_path.suffix.lower()
        if ext == ".fxp":
            native_path = convert_fxp(preset_path, scratch)
        elif ext == ".serumpreset":
            native_path = preset_path
        else:
            raise ValueError(f"Serum 2 host expects .SerumPreset or .fxp, got {preset_path.name}")

        import serum2_preset_loader

        state_path = scratch / "preset.bin"
        try:
            _, tree = serum2_preset_loader.decode_preset_file(str(native_path))
            state = serum2_preset_loader.convert_preset_tree(tree)
        except Exception as exc:
            raise RuntimeError(f"Could not decode Serum 2 state for {preset_path.name}: {exc}") from exc
        if not state:
            raise RuntimeError(f"Empty Serum 2 state for {preset_path.name}")
        state_path.write_bytes(state)
        return state_path

    def _plugin_state_digest(self, scratch: Path) -> bytes:
        snapshot = scratch / "snapshot.bin"
        snapshot.unlink(missing_ok=True)
        self._synth.save_state(str(snapshot))
        digest = hashlib.sha256()
        with snapshot.open("rb") as state:
            if snapshot.stat().st_size == 0:
                raise RuntimeError("Serum 2 returned an empty state snapshot")
            for block in iter(lambda: state.read(1024 * 1024), b""):
                digest.update(block)
        snapshot.unlink()
        return digest.digest()

    def _load_state(self, state_path: Path) -> None:
        # DawDreamer 0.9 returns None, not a success boolean.
        if self._synth.load_state(str(state_path)) is False:
            raise RuntimeError("Serum 2 rejected the component state")

    def _load_verified(self, preset_path: Path, scratch: Path, state_path: Path) -> None:
        # Start each new patch from a known state, so a no-op load cannot render either
        # the previous preset or the non-silent init patch. This is not a fidelity check.
        init_path = scratch / "init.bin"
        init_path.write_bytes(self._init_state)
        self._load_state(init_path)
        if self._plugin_state_digest(scratch) != self._init_digest:
            raise RuntimeError(f"Could not reset Serum 2 before loading {preset_path.name}")
        self._load_state(state_path)
        if self._plugin_state_digest(scratch) == self._init_digest:
            raise RuntimeError(f"Serum 2 state did not change from init for {preset_path.name}")

    def load_preset(self, preset_path: Path) -> None:
        """Load a native or legacy preset into the running host."""
        with tempfile.TemporaryDirectory(dir=_ascii_temp_dir(), prefix="serum2-preset-") as tmp:
            scratch = Path(tmp)
            self._load_verified(preset_path, scratch, self._prepare_state(preset_path, scratch))

    def render_note(self, note: int, note_dur: float, tail_dur: float, velocity: int | None = None) -> np.ndarray:
        """Render one held MIDI note with the currently loaded preset -> (channels, samples)."""
        vel = int(velocity if velocity is not None else self.note_velocity) & 0x7F
        self._synth.clear_midi()
        self._synth.add_midi_note(int(note), vel, 0.0, float(note_dur))
        if self._engine.render(float(note_dur + tail_dur)) is False:
            raise RuntimeError("Serum 2 host render failed")
        return np.asarray(self._synth.get_audio(), dtype=np.float32).copy()

    def render_events(self, events: list[tuple[int, int, float, float]], total_dur: float) -> np.ndarray:
        """Render (note, velocity, start_sec, dur_sec) events with the loaded preset -> (channels, samples)."""
        self._synth.clear_midi()
        for note, vel, start, dur in events:
            self._synth.add_midi_note(int(note), int(vel) & 0x7F, float(start), float(dur))
        if self._engine.render(float(total_dur)) is False:
            raise RuntimeError("Serum 2 host render failed")
        return np.asarray(self._synth.get_audio(), dtype=np.float32).copy()

    def render_preset(self, preset_path: Path, output_wav: Path) -> tuple[Path, np.ndarray, np.ndarray, list[int]]:
        """Render the audition WAV, timbre fingerprint, and 1 s clip at every anchor note.

        The preset is reloaded before each note so LFOs, glide, delay/reverb tails and
        voice state from the previous note never leak into the next one; a user bouncing a
        note in a DAW always starts from a freshly loaded patch too.

        Returns (preview_wav, fingerprints [n_anchors, FEATURE_DIM], clips [n_anchors, 22050], anchor_notes).
        """
        with tempfile.TemporaryDirectory(dir=_ascii_temp_dir(), prefix="serum2-preset-") as tmp:
            scratch = Path(tmp)
            state_path = self._prepare_state(preset_path, scratch)
            self._load_verified(preset_path, scratch, state_path)
            return self._render_anchors(preset_path, state_path, output_wav)

    def _render_anchors(
        self, preset_path: Path, state_path: Path, output_wav: Path
    ) -> tuple[Path, np.ndarray, np.ndarray, list[int]]:
        from src.features import ANCHOR_NOTE_SEC, ANCHOR_NOTES, ANCHOR_TAIL_SEC, fingerprint, spectrogram, to_mono_feature_sr
        from src.timbre import align_and_pad_clip

        notes = list(ANCHOR_NOTES)
        if self.note_midi not in notes:
            notes.append(self.note_midi)

        preview: np.ndarray | None = None
        feats: list[np.ndarray] = []
        clips: list[np.ndarray] = []
        used_notes: list[int] = []
        fallback_proc: np.ndarray | None = None
        fallback_dist: int = 10**9
        fallback_note: int = self.note_midi
        self.last_preview_note = self.note_midi

        def _render_pass(settle_sec: float = 0.0) -> None:
            nonlocal preview, fallback_proc, fallback_dist, fallback_note
            for i, n in enumerate(notes):
                if i != 0 or settle_sec > 0.0:
                    self._load_state(state_path)
                if settle_sec > 0.0:
                    time.sleep(settle_sec)
                is_preview = n == self.note_midi
                if is_preview:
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
                    fallback_note = int(n)
                if is_preview:
                    preview = proc
                if n in ANCHOR_NOTES:
                    mono = to_mono_feature_sr(proc, self.sample_rate)
                    feats.append(fingerprint(spectrogram(mono)))
                    clips.append(align_and_pad_clip(mono))
                    used_notes.append(int(n))

        _render_pass(settle_sec=0.0)
        if not feats:
            # Serum 2 multisample/drum-kit patches can load sample assets asynchronously on load_state()
            _render_pass(settle_sec=0.2)

        if not feats:
            raise SilentRenderError(f"Rendered audio is silent across all notes for {preset_path.name}")
        if preview is None:
            # Silent on the default note (e.g. keysplit): try rendering a longer preview on a
            # note that already sounded, and fall back to the saved non-silent audio if the reload
            # misses (e.g. async Serum 2 multisample reload).
            alt_note = used_notes[len(used_notes) // 2]
            try:
                self._load_state(state_path)
                time.sleep(0.15)
                preview = postprocess_audio(
                    self.render_note(alt_note, self.note_duration, self.tail_duration),
                    self.sample_rate,
                )
                self.last_preview_note = alt_note
            except SilentRenderError:
                assert fallback_proc is not None
                preview = fallback_proc
                self.last_preview_note = fallback_note

        fingerprints = np.stack(feats).astype(np.float32)
        aligned_clips = np.stack(clips).astype(np.float16)
        write_wav(output_wav, preview, self.sample_rate)
        return output_wav, fingerprints, aligned_clips, used_notes
