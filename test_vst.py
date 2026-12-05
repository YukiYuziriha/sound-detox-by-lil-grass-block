"""Phase 0: Standalone VST3/VST2 & FXP Smoke Test for Xfer Serum.

Verifies that headless preset loading actually renders the target `.fxp` patch
rather than silent audio or the default init saw wave, before building the
batch indexer in Phase 1.
"""

from __future__ import annotations

import argparse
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

from config import load_config


@dataclass
class FxpInfo:
    """Parsed metadata and chunk payload from a Steinberg .fxp preset file."""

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
            raise ValueError(
                f"Truncated FPCh chunk in {preset_path}: expected {chunk_end} bytes, got {len(data)}"
            )
        chunk = data[60:chunk_end]
        return FxpInfo(
            magic=magic,
            fx_magic=fx_magic,
            version=version,
            fx_id=fx_id,
            fx_version=fx_version,
            num_params=num_params,
            program_name=program_name,
            chunk=chunk,
        )

    if fx_magic in (b"FxCk", b"FxBk", b"FBCh"):
        raise ValueError(
            f"Unsupported FXP type {fx_magic!r} in {preset_path}; expected Serum 'FPCh' chunk preset."
        )

    raise ValueError(f"Unknown FXP fxMagic {fx_magic!r} in {preset_path}")


def build_vstpreset(template_preset_data: bytes, chunk: bytes) -> bytes:
    """Wrap an opaque Serum FPCh chunk into a Steinberg .vstpreset container."""
    if len(template_preset_data) < 48 or template_preset_data[:4] != b"VST3":
        raise ValueError("Plugin preset_data does not contain a valid 48-byte VST3 preset header.")

    header_prefix = template_preset_data[:40]
    comp_offset = 48
    comp_len = len(chunk)
    list_offset = comp_offset + comp_len
    footer = b"List" + struct.pack("<I", 1) + b"Comp" + struct.pack("<QQ", comp_offset, comp_len)
    return header_prefix + struct.pack("<Q", list_offset) + chunk + footer


def _db(val: float) -> float:
    return float(20.0 * np.log10(max(val, 1e-12)))


def _audio_metrics(audio: np.ndarray, sample_rate: int) -> dict[str, float]:
    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    mono = arr.mean(axis=0) if arr.ndim == 2 else arr
    if mono.size == 0:
        return {"peak": 0.0, "peak_db": -240.0, "rms": 0.0, "rms_db": -240.0, "centroid_hz": 0.0}

    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / sample_rate)
    spec_sum = float(np.sum(spec))
    centroid_hz = float(np.sum(freqs * spec) / spec_sum) if spec_sum > 1e-12 else 0.0
    return {
        "peak": peak,
        "peak_db": _db(peak),
        "rms": rms,
        "rms_db": _db(rms),
        "centroid_hz": centroid_hz,
    }


def _spectral_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    mono_a = a.mean(axis=0) if a.ndim == 2 else a
    mono_b = b.mean(axis=0) if b.ndim == 2 else b
    n = min(mono_a.size, mono_b.size)
    if n == 0:
        return 0.0
    mag_a = np.log1p(np.abs(np.fft.rfft(mono_a[:n])))
    mag_b = np.log1p(np.abs(np.fft.rfft(mono_b[:n])))
    denom = float(np.linalg.norm(mag_a) * np.linalg.norm(mag_b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(mag_a, mag_b) / denom)


def compare_renders(
    init_audio: np.ndarray,
    preset_audio: np.ndarray,
    sample_rate: int,
) -> dict[str, Any]:
    """Compare preset audio against init patch using phase-invariant spectral and level metrics."""
    init_m = _audio_metrics(init_audio, sample_rate)
    preset_m = _audio_metrics(preset_audio, sample_rate)
    spec_cos = _spectral_cosine_similarity(init_audio, preset_audio)

    rms_db_diff = preset_m["rms_db"] - init_m["rms_db"]
    peak_db_diff = preset_m["peak_db"] - init_m["peak_db"]
    centroid_diff_hz = preset_m["centroid_hz"] - init_m["centroid_hz"]

    is_non_silent = preset_m["peak"] > 1e-4
    is_distinct = (
        abs(rms_db_diff) > 0.5
        or abs(peak_db_diff) > 0.5
        or abs(centroid_diff_hz) > 100.0
        or spec_cos < 0.99
    )
    return {
        "init": init_m,
        "preset": preset_m,
        "rms_db_diff": rms_db_diff,
        "peak_db_diff": peak_db_diff,
        "centroid_diff_hz": centroid_diff_hz,
        "spectral_cosine_sim": spec_cos,
        "is_non_silent": is_non_silent,
        "preset_loaded_verified": bool(is_non_silent and is_distinct),
    }


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.shape[0] == 1:
        return np.repeat(arr, 2, axis=0)
    if arr.shape[0] > 2:
        return arr[:2]
    return arr


def _render_pedalboard(
    plugin_path: Path,
    fxp_info: FxpInfo,
    raw_fxp_bytes: bytes,
    sample_rate: int,
    note: int,
    velocity: int,
    note_duration: float,
    tail_duration: float,
    inspect_state: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], str]:
    import pedalboard

    resolved_path = resolve_vst3_path(plugin_path)
    if resolved_path.suffix.lower() != ".vst3":
        raise RuntimeError(f"Pedalboard only supports .vst3 plugins, got: {resolved_path}")

    t_load0 = time.perf_counter()
    plugin = pedalboard.load_plugin(str(resolved_path))
    load_sec = time.perf_counter() - t_load0

    total_duration = note_duration + tail_duration
    midi_events = [
        (bytes([0x90, note & 0x7F, velocity & 0x7F]), 0.0),
        (bytes([0x80, note & 0x7F, 0]), note_duration),
    ]

    if inspect_state:
        rs = plugin.raw_state
        pd = plugin.preset_data
        print(f"[inspect] plugin={plugin.name} version={plugin.version} load_time={load_sec:.2f}s")
        print(f"[inspect] raw_state len={len(rs)} head={rs[:96]!r}")
        if pd is not None:
            print(f"[inspect] preset_data len={len(pd)} head={pd[:64]!r}")

    init_audio = _ensure_stereo(
        plugin(
            midi_events,
            duration=total_duration,
            sample_rate=sample_rate,
            num_channels=2,
            reset=True,
        )
    )

    pd0 = plugin.preset_data
    strategies: list[tuple[str, Any]] = []

    if pd0 is not None and len(pd0) >= 48 and pd0[:4] == b"VST3":
        def _load_wrapped_vstpreset() -> None:
            vstpreset_bytes = build_vstpreset(pd0, fxp_info.chunk)
            with tempfile.NamedTemporaryFile(suffix=".vstpreset", delete=False) as tf:
                tf.write(vstpreset_bytes)
                tmp_path = tf.name
            try:
                # Do NOT call plugin.reset() after load_preset(); Serum.vst3 drops
                # loaded wavetable/oscillator buffers on post-load reset.
                plugin.load_preset(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        strategies.append(("vstpreset_chunk_wrapper", _load_wrapped_vstpreset))

    def _assign_raw_state_chunk() -> None:
        plugin.raw_state = fxp_info.chunk

    def _assign_raw_state_fxp() -> None:
        plugin.raw_state = raw_fxp_bytes

    strategies.append(("raw_state_chunk", _assign_raw_state_chunk))
    strategies.append(("raw_state_fxp", _assign_raw_state_fxp))

    last_comparison: dict[str, Any] = {}
    last_audio = init_audio
    last_strategy = "none"

    for idx, (strategy_name, apply_fn) in enumerate(strategies):
        if idx > 0:
            plugin = pedalboard.load_plugin(str(resolved_path))
        try:
            apply_fn()
            preset_audio = _ensure_stereo(
                plugin(
                    midi_events,
                    duration=total_duration,
                    sample_rate=sample_rate,
                    num_channels=2,
                    reset=False,
                )
            )
            cmp = compare_renders(init_audio, preset_audio, sample_rate)
            last_comparison = cmp
            last_audio = preset_audio
            last_strategy = f"pedalboard:{strategy_name} (load={load_sec:.2f}s)"
            if cmp["preset_loaded_verified"]:
                return init_audio, preset_audio, cmp, last_strategy
        except Exception as exc:
            print(f"[pedalboard] Strategy '{strategy_name}' failed: {exc}")

    return init_audio, last_audio, last_comparison, last_strategy


def _render_dawdreamer(
    plugin_path: Path,
    preset_path: Path,
    sample_rate: int,
    note: int,
    velocity: int,
    note_duration: float,
    tail_duration: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], str]:
    import dawdreamer as dd

    target_path = resolve_vst3_path(plugin_path)
    total_duration = note_duration + tail_duration

    t_load0 = time.perf_counter()
    engine = dd.RenderEngine(sample_rate, 512)
    synth = engine.make_plugin_processor("serum", str(target_path))
    engine.load_graph([(synth, [])])
    load_sec = time.perf_counter() - t_load0

    synth.add_midi_note(note, velocity, 0.0, note_duration)
    engine.render(total_duration)
    init_audio = _ensure_stereo(synth.get_audio().copy())

    synth.load_preset(str(preset_path))
    synth.clear_midi()
    synth.add_midi_note(note, velocity, 0.0, note_duration)
    engine.render(total_duration)
    preset_audio = _ensure_stereo(synth.get_audio().copy())

    cmp = compare_renders(init_audio, preset_audio, sample_rate)
    return init_audio, preset_audio, cmp, f"dawdreamer:{target_path.name} (load={load_sec:.2f}s)"


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write (channels, samples) float32 audio to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio.T, -1.0, 1.0).astype(np.float32)
    sf.write(str(path), clipped, sample_rate, subtype="FLOAT")


def main() -> int:
    cfg = load_config()

    parser = argparse.ArgumentParser(
        description="Phase 0: Smoke test headless Serum preset rendering from a .fxp file."
    )
    parser.add_argument(
        "--plugin",
        type=Path,
        default=cfg.serum_plugin_path,
        help="Path to Serum.vst3 bundle/binary or Serum_x64.dll (defaults to config).",
    )
    parser.add_argument(
        "--preset",
        type=Path,
        required=True,
        help="Path to a .fxp Serum preset file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test_out.wav"),
        help="Output WAV path for the rendered preset (default: test_out.wav).",
    )
    parser.add_argument(
        "--init-output",
        type=Path,
        default=None,
        help="Optional WAV path to save the default init patch render for A/B listening.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "pedalboard", "dawdreamer"),
        default=cfg.render_backend if cfg.render_backend in ("auto", "pedalboard", "dawdreamer") else "auto",
        help="VST host backend to use (default: auto).",
    )
    parser.add_argument("--sample-rate", type=int, default=cfg.sample_rate, help="Sample rate in Hz.")
    parser.add_argument("--note", type=int, default=cfg.note_midi, help="MIDI note number (60 = C3/Middle C).")
    parser.add_argument("--velocity", type=int, default=cfg.note_velocity, help="MIDI velocity (1-127).")
    parser.add_argument("--note-duration", type=float, default=cfg.note_duration, help="Note hold duration (s).")
    parser.add_argument("--tail-duration", type=float, default=cfg.tail_duration, help="Release tail duration (s).")
    parser.add_argument(
        "--inspect-state",
        action="store_true",
        help="Print diagnostic dump of plugin raw_state and preset_data headers.",
    )
    args = parser.parse_args()

    plugin_path = args.plugin.expanduser().resolve()
    preset_path = args.preset.expanduser().resolve()
    if not plugin_path.exists():
        print(f"ERROR: Plugin path does not exist: {plugin_path}", file=sys.stderr)
        return 1
    if not preset_path.is_file():
        print(f"ERROR: Preset .fxp file does not exist: {preset_path}", file=sys.stderr)
        return 1

    raw_fxp_bytes = preset_path.read_bytes()
    fxp_info = parse_fxp(preset_path)
    print(
        f"Parsed FXP: program={fxp_info.program_name!r}, fxID={fxp_info.fx_id!r}, "
        f"chunk_bytes={len(fxp_info.chunk)}"
    )

    backend = args.backend
    resolved_plugin = resolve_vst3_path(plugin_path)
    is_vst2_dll = resolved_plugin.suffix.lower() == ".dll"

    init_audio: np.ndarray | None = None
    preset_audio: np.ndarray | None = None
    cmp: dict[str, Any] = {}
    used_backend = ""

    if backend == "pedalboard" or (backend == "auto" and not is_vst2_dll):
        try:
            init_audio, preset_audio, cmp, used_backend = _render_pedalboard(
                plugin_path=plugin_path,
                fxp_info=fxp_info,
                raw_fxp_bytes=raw_fxp_bytes,
                sample_rate=args.sample_rate,
                note=args.note,
                velocity=args.velocity,
                note_duration=args.note_duration,
                tail_duration=args.tail_duration,
                inspect_state=args.inspect_state,
            )
        except Exception as exc:
            print(f"[pedalboard] Failed: {exc}")
            if backend == "pedalboard":
                return 1

    if (
        backend == "dawdreamer"
        or (backend == "auto" and (is_vst2_dll or not cmp.get("preset_loaded_verified", False)))
    ):
        if backend == "auto" and not is_vst2_dll and cmp and not cmp.get("preset_loaded_verified", False):
            print("[auto] Pedalboard did not verify preset change; falling back to dawdreamer...")
        init_audio, preset_audio, cmp, used_backend = _render_dawdreamer(
            plugin_path=plugin_path,
            preset_path=preset_path,
            sample_rate=args.sample_rate,
            note=args.note,
            velocity=args.velocity,
            note_duration=args.note_duration,
            tail_duration=args.tail_duration,
        )

    assert init_audio is not None and preset_audio is not None

    write_wav(args.output, preset_audio, args.sample_rate)
    if args.init_output is not None:
        write_wav(args.init_output, init_audio, args.sample_rate)

    duration_s = preset_audio.shape[1] / args.sample_rate
    init_m = cmp["init"]
    preset_m = cmp["preset"]
    print("\n=== Phase 0 Smoke Test Results ===")
    print(f"Backend:          {used_backend}")
    print(f"Output WAV:       {args.output.resolve()} ({preset_audio.shape[0]}ch, {args.sample_rate}Hz, {duration_s:.2f}s)")
    if args.init_output is not None:
        print(f"Init WAV:         {args.init_output.resolve()}")
    print(
        f"Init metrics:     peak={init_m['peak']:.4f} ({init_m['peak_db']:.2f} dBFS), "
        f"rms={init_m['rms']:.4f} ({init_m['rms_db']:.2f} dBFS), "
        f"centroid={init_m['centroid_hz']:.1f} Hz"
    )
    print(
        f"Preset metrics:   peak={preset_m['peak']:.4f} ({preset_m['peak_db']:.2f} dBFS), "
        f"rms={preset_m['rms']:.4f} ({preset_m['rms_db']:.2f} dBFS), "
        f"centroid={preset_m['centroid_hz']:.1f} Hz"
    )
    print(
        f"Comparison:       dRMS={cmp['rms_db_diff']:+.2f} dB, dPeak={cmp['peak_db_diff']:+.2f} dB, "
        f"dCentroid={cmp['centroid_diff_hz']:+.1f} Hz, spec_cos={cmp['spectral_cosine_sim']:.4f}"
    )
    print(f"Non-silent:       {cmp['is_non_silent']}")
    print(f"Preset verified:  {cmp['preset_loaded_verified']}")

    return 0 if cmp["preset_loaded_verified"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
