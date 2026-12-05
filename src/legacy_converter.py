"""Opt-in Serum FXP conversion via the standalone flp-extract-fxp CLI."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

CONVERTER_ENV = "SOUND_DETOX_FXP_CONVERTER"
CONVERTER_REVISION = "4398d17ee578ec488a808e83b90e61cf1c719f4d"
CONVERTER_TIMEOUT_SEC = 10
_BUNDLED_CONVERTER = Path(__file__).resolve().parent.parent / "tools" / "flp-extract-fxp.exe"
_LOG = logging.getLogger(__name__)


class LegacyConversionError(RuntimeError):
    """The legacy preset could not be converted to a Serum 2 preset."""


def _converter_path() -> Path:
    configured = os.environ.get(CONVERTER_ENV)
    if configured is not None:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise LegacyConversionError(f"{CONVERTER_ENV} does not name a converter file: {path}")
        return path
    if os.name == "nt" and _BUNDLED_CONVERTER.is_file():
        return _BUNDLED_CONVERTER
    raise LegacyConversionError(
        f"Legacy FXP conversion is disabled: set {CONVERTER_ENV} to flp-extract-fxp "
        f"built at {CONVERTER_REVISION}, or install the bundled Windows converter."
    )


def convert_fxp(source: Path, scratch: Path) -> Path:
    """Convert one FXP in an empty, caller-owned scratch directory."""
    if source.suffix.lower() != ".fxp":
        raise ValueError(f"Expected a .fxp file, got {source.name}")
    executable = _converter_path()
    scratch = scratch.resolve()
    staged = scratch / "preset.fxp"
    output = scratch / "preset.SerumPreset"
    # The converter only needs the bytes. A disposable input also isolates the original
    # and makes the converter's sanitized output filename deterministic.
    with source.open("rb") as src, staged.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    try:
        result = subprocess.run(
            [str(executable), "convert-fxp", "--out", str(scratch), str(staged)],
            cwd=scratch,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=CONVERTER_TIMEOUT_SEC,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except subprocess.TimeoutExpired as exc:
        raise LegacyConversionError(
            f"FXP converter timed out after {CONVERTER_TIMEOUT_SEC}s for {source.name}"
        ) from exc
    except OSError as exc:
        raise LegacyConversionError(f"Could not run FXP converter for {source.name}: {exc}") from exc
    if result.returncode:
        detail = (result.stderr.strip() or result.stdout.strip())[-500:]
        raise LegacyConversionError(
            f"FXP converter failed for {source.name} (exit {result.returncode}): {detail}"
        )
    if not output.is_file() or output.stat().st_size == 0:
        raise LegacyConversionError(f"FXP converter did not produce a SerumPreset for {source.name}")
    for line in (result.stdout + "\n" + result.stderr).splitlines():
        if line.startswith("warning:"):
            _LOG.warning("FXP conversion of %s: %s", source.name, line)
    return output
