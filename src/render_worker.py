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
    """The indexer keeps our stdin open; EOF means it is gone, so stop rendering at once.

    Without this, killing the indexer (installer Pause / Close) leaves up to 8 orphaned
    Serum hosts rendering in the background.
    """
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


def main() -> int:
    _suppress_windows_crash_dialogs()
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
        print(json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        return 1

    for item in items:
        preset_path = Path(item["preset_path"])
        output_wav = Path(item["output_wav"])
        try:
            _, feats, notes = session.render_preset(preset_path, output_wav)
            feat_path = anchor_dir / f"{item['id']}.npy"
            np.save(str(feat_path), feats.astype(np.float16))
            print(
                json.dumps(
                    {
                        "event": "item",
                        "id": item["id"],
                        "status": "rendered",
                        "preview_wav": str(output_wav),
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


if __name__ == "__main__":
    raise SystemExit(main())
