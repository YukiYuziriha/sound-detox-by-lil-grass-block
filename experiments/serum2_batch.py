# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["serum-render==0.7.2", "dawdreamer==0.9.0", "serum2-preset-loader==0.7.0"]
# ///
"""Render a folder with the installed Serum 2, using disposable workers."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


DEFAULT_PLUGIN = Path(r"C:\Program Files\Common Files\VST3\Serum2.vst3")


def preview_path(preset, root, output):
    return (output / preset.relative_to(root)).with_suffix(".wav")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("presets", type=Path, help="directory to scan recursively")
    p.add_argument("output", type=Path, help="separate directory for generated stereo WAVs")
    p.add_argument("--plugin", type=Path, default=DEFAULT_PLUGIN)
    p.add_argument("--limit", type=int, help="render at most this many new previews")
    p.add_argument("--timeout", type=float, default=60, help="per-preset timeout in seconds")
    args = p.parse_args()
    root, output = args.presets.resolve(), args.output.resolve()
    if os.name != "nt" or not root.is_dir() or not args.plugin.exists():
        p.error("requires Windows, an existing preset directory and an installed Serum 2 VST3")
    if output.is_relative_to(root) or root.is_relative_to(output):
        p.error("use a separate preview directory outside the preset tree")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if not 0 < args.timeout < float("inf"):
        p.error("--timeout must be positive and finite")
    presets = sorted((x for x in root.rglob("*.SerumPreset") if x.is_file()),
                     key=lambda x: str(x.relative_to(root)).casefold())
    if not presets:
        p.error("no .SerumPreset files found (legacy .fxp files are not included)")
    skipped = rendered = failed = 0
    preview = Path(__file__).with_name("serum2_preview.py")
    for preset in presets:
        target = preview_path(preset, root, output)
        if target.exists():
            skipped += 1
            continue
        if args.limit is not None and rendered + failed >= args.limit:
            break
        if not target.resolve().is_relative_to(output):
            print(f"Failed: preview path escapes output: {target}", file=sys.stderr, flush=True)
            failed += 1
            continue
        print(f"[{rendered + failed + 1}] {preset.relative_to(root)}", flush=True)
        cmd = [sys.executable, str(preview), str(preset), str(target),
               "--plugin", str(args.plugin), "--timeout", str(args.timeout)]
        try:
            result = subprocess.run(cmd, check=False)
        except KeyboardInterrupt:
            print("\nInterrupted; completed previews are kept. Rerun to resume.", file=sys.stderr)
            return 130
        if result.returncode == 0:
            rendered += 1
        else:
            failed += 1
    remaining = len(presets) - rendered - skipped - failed
    print(f"{rendered} rendered, {skipped} existing, {failed} failed, {remaining} not attempted.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
