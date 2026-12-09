"""Crash-isolated worker subprocess entrypoint for rendering a batch of Serum presets."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

from src.renderer import BatchHostSession


def _exit_when_parent_dies() -> None:
    """Exit at once when the indexer process terminates.

    On Windows we wait on the parent PID handle via Win32 WaitForSingleObject rather than
    blocking on stdin.buffer.read(), which holds the synchronous pipe lock and can deadlock
    CRT GetFileType(stdin) calls during librosa/scipy imports.
    """
    if sys.platform == "win32":
        raw_pid = os.environ.get("SERUM_FINDER_PARENT_PID", "").strip()
        if not raw_pid:
            return
        try:
            parent_pid = int(raw_pid)
        except ValueError:
            return

        def _watch_win32() -> None:
            try:
                import ctypes

                k32 = ctypes.windll.kernel32
                handle = k32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
                if not handle:
                    os._exit(3)
                try:
                    k32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE
                finally:
                    k32.CloseHandle(handle)
            except Exception:
                pass
            os._exit(3)

        threading.Thread(target=_watch_win32, daemon=True).start()
        return

    if os.environ.get("SERUM_FINDER_PARENT_PIPE") != "1" or sys.stdin is None:
        return

    try:
        stdin_fd = sys.stdin.fileno()
    except Exception:
        return

    def _watch() -> None:
        # Read the raw fd, never sys.stdin.buffer: a thread blocked in BufferedReader.read()
        # holds the buffer lock, and closing sys.stdin at interpreter shutdown then aborts with
        # "Fatal Python error: _enter_buffered_busy" (a "Python quit unexpectedly" dialog on macOS).
        try:
            while os.read(stdin_fd, 4096):
                pass
        except Exception:
            pass
        os._exit(3)

    threading.Thread(target=_watch, daemon=True).start()


# Signals a native crash inside Serum ends the worker with.
_NATIVE_CRASH_SIGNALS = ("SIGSEGV", "SIGBUS", "SIGILL", "SIGFPE", "SIGABRT")


def _exit_quietly_on_native_crash() -> None:
    """macOS: a preset that crashes Serum must not pop up "Python quit unexpectedly".

    Serum starts AppKit inside the worker, so macOS treats the worker as an app: every native
    crash writes a .ips report and shows a crash dialog over Setup. The indexer already isolates
    the crash (the preset is marked failed and a new worker takes the rest). Route the fatal
    signals straight to libc ``_exit(signum)``: it is async-signal-safe and has the handler
    signature ``void(int)``, so the worker ends with exit code = signal number and the system
    never sees a crash.
    """
    if sys.platform != "darwin":
        return
    try:
        import ctypes
        import signal as _signal

        libc = ctypes.CDLL(None)
        exit_addr = ctypes.cast(libc["_exit"], ctypes.c_void_p).value
        if not exit_addr:
            return
        libc.signal.restype = ctypes.c_void_p
        libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
        for name in _NATIVE_CRASH_SIGNALS:
            signum = getattr(_signal, name, None)
            if signum is not None:
                libc.signal(int(signum), exit_addr)
    except Exception:
        pass


def _suppress_windows_crash_dialogs() -> None:
    """Prevent Windows GPF modal popups from blocking crash-isolated render workers."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        # SEM_FAILCRITICALERRORS (0x0001) | SEM_NOGPFAULTERRORBOX (0x0002)
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    except Exception:
        pass


def _lower_priority_posix() -> None:
    """Yield CPU to the user's foreground apps (Windows gets BELOW_NORMAL from the indexer's Popen)."""
    if sys.platform == "win32":
        return
    try:
        os.nice(10)
    except Exception:
        pass


def main() -> int:
    _lower_priority_posix()
    _suppress_windows_crash_dialogs()
    _exit_quietly_on_native_crash()
    _exit_when_parent_dies()
    if len(sys.argv) < 2:
        print(json.dumps({"fatal": "Missing job manifest path"}), flush=True)
        return 2

    manifest_path = Path(sys.argv[1])
    job = json.loads(manifest_path.read_text(encoding="utf-8"))

    synth_kind = job["synth"]
    plugin_path = Path(job["plugin_path"])
    items = job["items"]
    anchor_dir = Path(job["anchor_dir"])
    anchor_dir.mkdir(parents=True, exist_ok=True)

    try:
        session = BatchHostSession(
            synth_kind=synth_kind,
            plugin_path=plugin_path,
            sample_rate=int(job.get("sample_rate", 48000)),
            note_midi=int(job.get("note_midi", 60)),
            note_velocity=int(job.get("note_velocity", 100)),
            note_duration=float(job.get("note_duration", 2.0)),
            tail_duration=float(job.get("tail_duration", 1.0)),
            disable_s2_clips=bool(job.get("disable_s2_clips", True)),
        )
        # Loading the plugin may install its own crash handlers; ours must win
        _exit_quietly_on_native_crash()
        # Pre-warm librosa/numba JIT before signalling ready so item #1 does not absorb compile cost
        from src.features import fingerprint, spectrogram, to_mono_feature_sr

        sr_warm = int(job.get("sample_rate", 48000))
        _dummy = np.zeros(sr_warm // 2, dtype=np.float32)
        _dummy[0] = 1.0
        fingerprint(spectrogram(to_mono_feature_sr(_dummy, sr_warm)))
        print(json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        return 1

    delete_stale_wav = bool(job.get("delete_stale_wav", True))
    for item in items:
        preset_path = Path(item["preset_path"])
        output_wav = Path(item["output_wav"])
        raw_low = item.get("output_low_wav")
        output_low = Path(raw_low) if raw_low else None
        try:
            _, written_low, feats, clips, notes, clap_wf = session.render_preset(
                preset_path,
                output_wav,
                output_low_preview=output_low,
                delete_stale_wav=delete_stale_wav,
            )
            feat_path = anchor_dir / f"{item['id']}.npz"
            np.savez(
                str(feat_path),
                fingerprints=feats.astype(np.float16),
                clips=clips.astype(np.float16),
                anchor_notes=np.asarray(notes, dtype=np.int16),
                clap_waveform=clap_wf.astype(np.float32),
            )
            print(
                json.dumps(
                    {
                        "event": "item",
                        "id": item["id"],
                        "status": "rendered",
                        "preview_wav": str(output_wav),
                        "preview_low_wav": str(written_low) if written_low is not None else "",
                        "features_path": str(feat_path),
                        "anchor_notes": notes,
                    }
                ),
                flush=True,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "event": "item",
                        "id": item["id"],
                        "status": "failed",
                        "error": str(exc),
                    }
                ),
                flush=True,
            )

    return 0


def _run() -> None:
    """Run main() and leave without interpreter finalization.

    Every result is already printed and flushed. Normal shutdown would tear down Serum, the
    plugin host and the stdin watcher thread, and each of those can crash at exit (macOS then
    shows "Python quit unexpectedly" although the batch finished fine).
    """
    try:
        code = main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 1
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None:
                stream.flush()
        except Exception:
            pass
    os._exit(int(code or 0))


if __name__ == "__main__":
    _run()
