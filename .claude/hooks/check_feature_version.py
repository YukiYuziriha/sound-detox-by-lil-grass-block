"""PostToolUse hook: warn when src/features.py code changes but FEATURE_VERSION does not.

The indexer and search engine only rebuild / reject a stale index when FEATURE_VERSION
changes, so editing the fingerprint without bumping it silently compares new query
fingerprints against old index fingerprints.

Compares the working copy against HEAD with docstrings and comments stripped (via AST),
so pure documentation edits never trigger it. Stdlib only.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

TARGET = "src/features.py"


def _normalized(source: str) -> tuple[str, int | None]:
    """(AST dump without docstrings and FEATURE_VERSION, FEATURE_VERSION value)."""
    tree = ast.parse(source)
    version = None
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            body.pop(0)
    kept = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "FEATURE_VERSION" for t in stmt.targets):
            if isinstance(stmt.value, ast.Constant):
                version = stmt.value.value
            continue
        kept.append(stmt)
    tree.body = kept
    return ast.dump(tree), version


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return 0
    file_path = str((payload.get("tool_input") or {}).get("file_path", "")).replace("\\", "/")
    if not file_path.lower().endswith(TARGET):
        return 0

    root = Path(payload.get("cwd") or ".")
    work = root / TARGET
    try:
        head_src = subprocess.run(
            ["git", "show", f"HEAD:{TARGET}"], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True
        ).stdout
        head_code, head_ver = _normalized(head_src)
        work_code, work_ver = _normalized(work.read_text(encoding="utf-8"))
    except Exception:
        return 0  # no HEAD copy, syntax error mid-edit, etc.: stay quiet

    if head_code != work_code and head_ver == work_ver:
        print(json.dumps({
            "decision": "block",
            "reason": (
                f"src/features.py code differs from HEAD but FEATURE_VERSION is still {work_ver}. "
                "If this change affects fingerprints, bump FEATURE_VERSION so the indexer re-renders "
                "and search rejects the stale index. If the change does not affect fingerprint "
                "values (pure refactor), or you are about to bump it, ignore this."
            ),
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
