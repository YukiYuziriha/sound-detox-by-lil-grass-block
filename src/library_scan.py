"""Classify folder contents without opening audio or modifying the library."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import NamedTuple


def reference_takes_directory() -> Path | None:
    """The app-managed WAV folder, mirrored in LibraryFolderScan.h."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        return None
    try:
        return (base / "SerumFinder" / "Reference Takes").resolve()
    except (OSError, RuntimeError):
        return None


class _FolderState(NamedTuple):
    serum_root: bool = False
    in_presets: bool = False
    sample_asset: bool = False
    metadata: bool = False
    in_serum: bool = False


def _is_serum_root(folder: Path) -> bool:
    try:
        children = {p.name.lower() for p in folder.iterdir() if p.is_dir()}
    except OSError:
        return False
    return {"presets", "tables"} <= children and bool(children & {"impulses", "multisamples", "noises"})


def _is_preset_pack_asset(name: str) -> bool:
    words = " " + " ".join(re.findall(r"[a-z0-9]+", name)) + " "
    if " noise osc " in words:
        return True
    if any(token in words for token in (" presets ", " samples ", " loops ", " one shots ")):
        return False  # A mixed pack title is not an asset directory.
    return any(token in words for token in (" wavetable ", " wavetables ", " single cycle "))


class LibraryFolderPolicy:
    """Rules are relative to the selected root; keep in sync with LibraryFolderScan.h."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._states: dict[Path, _FolderState] = {}

    def _state(self, folder: Path) -> _FolderState:
        cached = self._states.get(folder)
        if cached is not None:
            return cached
        parent = _FolderState() if folder == self.root else self._state(folder.parent)
        name = folder.name.lower()
        metadata = parent.metadata or name == "__macosx" or (parent.in_serum and name == "macosx")
        serum_root = not (parent.in_serum or metadata) and _is_serum_root(folder)
        in_presets = parent.in_presets or (parent.serum_root and name == "presets")
        sample_asset = parent.sample_asset or (
            parent.serum_root and name in {"tables", "impulses", "multisamples", "noises"}
        ) or (parent.in_presets and _is_preset_pack_asset(name))
        state = _FolderState(serum_root, in_presets, sample_asset, metadata, serum_root or parent.in_serum)
        self._states[folder] = state
        return state

    def allows(self, folder: Path, source: str) -> bool:
        state = self._state(folder)
        return not state.metadata and (source != "sample" or not state.sample_asset)
