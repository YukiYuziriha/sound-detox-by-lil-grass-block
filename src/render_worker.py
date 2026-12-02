"""Crash-isolated worker subprocess entrypoint for rendering a batch of Serum presets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.renderer import BatchHostSession


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"fatal": "Missing job manifest path"}), flush=True)
        return 2

    manifest_path = Path(sys.argv[1])
    job = json.loads(manifest_path.read_text(encoding="utf-8"))

    synth_kind = job["synth"]
    plugin_path = Path(job["plugin_path"])
    items = job["items"]
    anchor_dir = Path(job["anchor_dir"]) if job.get("anchor_dir") else None
    timbre_notes = [int(n) for n in job.get("timbre_notes", [48, 60, 72])]
    timbre_note_duration = float(job.get("timbre_note_duration", 1.2))
    timbre_tail_duration = float(job.get("timbre_tail_duration", 0.15))
    dry_timbre_render = bool(job.get("dry_timbre_render", True))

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
            _, anchor_paths = session.render_preset(
                preset_path,
                output_wav,
                dry_anchor_dir=anchor_dir,
                timbre_notes=timbre_notes,
                timbre_note_duration=timbre_note_duration,
                timbre_tail_duration=timbre_tail_duration,
                dry_timbre_render=dry_timbre_render,
            )
            print(
                json.dumps(
                    {
                        "event": "item",
                        "id": item["id"],
                        "status": "rendered",
                        "preview_wav": str(output_wav),
                        "anchor_wavs": [str(p) for p in anchor_paths],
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
