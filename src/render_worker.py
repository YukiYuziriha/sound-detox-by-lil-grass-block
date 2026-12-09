"""Crash-isolated worker for rendering native and legacy presets in Serum 2."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

from src.renderer import BatchHostSession, postprocess_audio


def _exit_immediately(status: int) -> None:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        # os._exit still enters the Windows DLL detach path; Serum/JUCE can crash there.
        k32.TerminateProcess(k32.GetCurrentProcess(), status)
    os._exit(status)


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
                from ctypes import wintypes

                k32 = ctypes.windll.kernel32
                k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                k32.OpenProcess.restype = wintypes.HANDLE
                k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                handle = k32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
                if not handle:
                    _exit_immediately(3)
                try:
                    k32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE
                finally:
                    k32.CloseHandle(handle)
            except Exception:
                pass
            _exit_immediately(3)

        threading.Thread(target=_watch_win32, daemon=True).start()
        return

    if os.environ.get("SERUM_FINDER_PARENT_PIPE") != "1" or sys.stdin is None:
        return

    def _watch() -> None:
        try:
            while sys.stdin.buffer.read(4096):
                pass
        except Exception:
            pass
        os._exit(3)

    threading.Thread(target=_watch, daemon=True).start()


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


def _isolate_gui_desktop() -> None:
    """Run on a private desktop so plugin windows (Serum 2 opens one) never steal the user's focus."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        k32, u32 = ctypes.windll.kernel32, ctypes.windll.user32
        u32.CreateDesktopW.restype = ctypes.c_void_p
        u32.SetThreadDesktop.argtypes = [ctypes.c_void_p]
        desk = u32.CreateDesktopW(f"SoundDetoxRender{k32.GetCurrentProcessId()}", None, None, 0, 0x10000000, None)
        if desk:
            u32.SetThreadDesktop(desk)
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
    _isolate_gui_desktop()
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
        )
        # Pre-warm librosa/numba JIT before signalling ready so item #1 does not absorb compile cost
        from src.features import fingerprint, spectrogram, to_mono_feature_sr

        sr_warm = int(job.get("sample_rate", 48000))
        _dummy = np.zeros(sr_warm // 2, dtype=np.float32)
        _dummy[0] = 1.0
        fingerprint(spectrogram(to_mono_feature_sr(_dummy, sr_warm)))
        print(json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        if __name__ == "__main__" and sys.platform == "win32":
            _exit_immediately(1)
        return 1

    for item in items:
        preset_path = Path(item["preset_path"])
        output_wav = Path(item["output_wav"])
        try:
            if "events" in job:  # Deep Match: render the transcribed notes, keep the audio only
                session.load_preset(preset_path)
                raw = session.render_events([tuple(e) for e in job["events"]], float(job["total_dur"]))
                audio = to_mono_feature_sr(postprocess_audio(raw, sr_warm), sr_warm)
                np.save(str(anchor_dir / f"{item['id']}.npy"), audio.astype(np.float32))
                print(json.dumps({"event": "item", "id": item["id"], "status": "rendered"}), flush=True)
                continue
            _, feats, clips, notes = session.render_preset(preset_path, output_wav)
            feat_path = anchor_dir / f"{item['id']}.npz"
            np.savez(
                str(feat_path),
                fingerprints=feats.astype(np.float16),
                clips=clips.astype(np.float16),
                anchor_notes=np.asarray(notes, dtype=np.int16),
            )
            print(
                json.dumps(
                    {
                        "event": "item",
                        "id": item["id"],
                        "status": "rendered",
                        "preview_wav": str(output_wav),
                        "features_path": str(feat_path),
                        "anchor_notes": notes,
                        "preview_note": int(session.last_preview_note),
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

    if __name__ == "__main__" and sys.platform == "win32":
        # The item messages and artifacts are complete. Exit while the host is still alive.
        _exit_immediately(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
