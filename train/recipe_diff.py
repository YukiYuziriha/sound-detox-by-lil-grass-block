"""Compare training recipes (G2) between two `train_args.json` files or `.pt` checkpoints.

Usage:
    .venv-train\\Scripts\\python.exe -m train.recipe_diff <left_path> <right_path>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def _load_recipe(path: Path) -> tuple[str, dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if "args" in data:
            merged: dict[str, Any] = dict(data["args"])
            for k in ("schedule_epochs", "schedule_warmup", "git_commit"):
                if k in data:
                    merged[k] = data[k]
            if isinstance(data.get("model_config"), dict):
                for k, v in data["model_config"].items():
                    merged.setdefault(k, v)
            return str(p), merged
        return str(p), dict(data)

    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    cfg = dict(ck.get("config", {}))
    for k in ("epoch", "best_epoch", "schedule_epochs", "schedule_warmup"):
        if k in ck and k not in cfg:
            cfg[k] = ck[k]
    return str(p), cfg


def diff_recipes(left_path: Path, right_path: Path) -> list[tuple[str, Any, Any]]:
    _, left = _load_recipe(left_path)
    _, right = _load_recipe(right_path)
    all_keys = sorted(set(left.keys()) | set(right.keys()))
    diffs: list[tuple[str, Any, Any]] = []
    for k in all_keys:
        lv = left.get(k, "<missing>")
        rv = right.get(k, "<missing>")
        if lv != rv:
            diffs.append((k, lv, rv))
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    args = ap.parse_args()

    diffs = diff_recipes(args.left, args.right)
    print(f"Recipe diff:\n  A = {args.left}\n  B = {args.right}")
    if not diffs:
        print("  (identical)")
        return 0
    for k, lv, rv in diffs:
        print(f"  {k:28s}: {lv!r}  -->  {rv!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
