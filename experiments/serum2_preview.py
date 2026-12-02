"""One-preset Windows smoke harness; deliberately avoids Serum/JUCE DLL teardown.

uv run --no-project --python 3.12 --with serum-render==0.7.2 --with dawdreamer==0.9.0 --with serum2-preset-loader==0.7.0 python experiments/serum2_preview.py --help
"""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

SAMPLE_RATE = 48_000


def worker(args):
    from serum_render.engine import EngineHost
    from serum_render.formats import PresetFormat
    from serum_render.jobs import Job

    host = EngineHost(None, args.plugin, SAMPLE_RATE)
    audio, _ = host.render(Job(str(args.preset), PresetFormat.SERUM2,
                               note=args.note, velocity=args.velocity,
                               duration=args.duration, tail=args.tail,
                               multisample_wait=args.multisample_wait))
    import soundfile as sf

    sf.write(args.output, audio.T, SAMPLE_RATE, subtype="FLOAT")
    # The receipt is evidence that the WAV writer returned and closed the file.
    # Do not let Python unload the plug-in, even on a normal successful render.
    args.output.with_suffix(".ready").touch(exist_ok=False)
    threading.Event().wait()


def supervise(args, original_argv):
    from soundfile import SoundFile
    import numpy as np

    if os.name != "nt":
        raise ValueError("this teardown probe is Windows-only")
    if args.preset.suffix.lower() != ".serumpreset" or not args.preset.is_file():
        raise ValueError("expected an existing .SerumPreset file")
    if args.output.suffix.lower() != ".wav" or args.output.exists():
        raise ValueError("expected a new .wav output path (no overwrite)")
    if not args.plugin.exists() or args.plugin.suffix.lower() != ".vst3":
        raise ValueError("expected the installed Serum 2 .vst3 path")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="serum2-") as temp:
        temp = Path(temp)
        staged = temp / "render.wav"
        deadline = time.monotonic() + args.timeout
        command = [sys.executable, "-u", __file__, *original_argv,
                   "--worker-output", str(staged)]
        # A plug-in helper can inherit redirected handles on Windows; don't
        # pass handles to files the supervisor needs to delete or rename.
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as child:
            try:
                while not staged.with_suffix(".ready").exists():
                    status = child.poll()
                    if status is not None:
                        error = staged.with_suffix(".error")
                        if error.is_file():
                            raise RuntimeError(error.read_text(encoding="utf-8"))
                        raise RuntimeError(f"worker exited before handoff: 0x{status & 0xFFFFFFFF:08X}")
                    if time.monotonic() >= deadline:
                        raise RuntimeError("worker timed out before handoff")
                    time.sleep(0.025)
                if child.poll() is not None:
                    raise RuntimeError("worker did not stay alive through handoff")
            finally:
                if child.poll() is None:
                    child.kill()  # Windows TerminateProcess, not Python/CRT exit.
                child.wait(timeout=5)
        expected = round(SAMPLE_RATE * (args.duration + args.tail))
        with SoundFile(staged) as wav:
            if (wav.samplerate, wav.channels, wav.subtype) != (SAMPLE_RATE, 2, "FLOAT"):
                raise RuntimeError("unexpected WAV format")
            if abs(wav.frames - expected) > 1:
                raise RuntimeError(f"unexpected WAV duration ({wav.frames} vs {expected} frames)")
            audio = wav.read(dtype="float32", always_2d=True)
        if abs(len(audio) - expected) > 1 or not np.isfinite(audio).all():
            raise RuntimeError("truncated WAV or non-finite samples")
        peak = float(np.abs(audio).max())
        if peak <= 1e-5:
            raise RuntimeError("silent render; check the patch's usable note range and assets")
        # On Windows rename fails rather than replacing an existing destination.
        staged.rename(args.output)
    print(f"Validated {args.output.name}: {len(audio)} frames, 2 channels, peak {peak:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("preset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--note", type=int, default=48, choices=range(128), metavar="0..127")
    parser.add_argument("--velocity", type=int, default=96, choices=range(1, 128), metavar="1..127")
    parser.add_argument("--duration", type=float, default=1)
    parser.add_argument("--tail", type=float, default=2)
    parser.add_argument("--multisample-wait", type=float, default=10)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not all(math.isfinite(x) for x in (args.duration, args.tail, args.multisample_wait, args.timeout)):
        parser.error("durations and timeout must be finite")
    if not 0 < args.duration <= 30 or not 0 <= args.tail <= 30:
        parser.error("note length must be >0 and <=30 seconds; tail must be 0..30 seconds")
    if args.timeout <= 0 or args.multisample_wait < 0:
        parser.error("timeout must be positive and settle wait must be nonnegative")
    if args.worker_output:
        args.output = args.worker_output
        try:
            worker(args)
        except Exception as error:
            args.output.with_suffix(".error").write_text(
                f"{type(error).__name__}: {error}", encoding="utf-8")
            raise
    else:
        try:
            supervise(args, sys.argv[1:])
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            parser.exit(1, f"Render failed: {error}\n")


if __name__ == "__main__":
    main()
