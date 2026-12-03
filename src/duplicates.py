"""Duplicate preset detection across file hashes, synth chunks/trees, and fingerprints."""

from __future__ import annotations

import hashlib
import json
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.renderer import parse_fxp

FINGERPRINT_DUP_THRESHOLD = 0.99
_S2_METADATA_KEYS = frozenset(
    {"metadata", "name", "preset_name", "author", "description", "notes", "comment", "tags", "category"}
)


def _strip_s2_metadata(obj: Any) -> Any:
    """Recursively drop name/author/metadata fields from a decoded Serum 2 preset tree."""
    if isinstance(obj, dict):
        return {
            k: _strip_s2_metadata(v)
            for k, v in obj.items()
            if str(k).lower() not in _S2_METADATA_KEYS
        }
    if isinstance(obj, list):
        return [_strip_s2_metadata(x) for x in obj]
    return obj


def compute_preset_hashes(preset_path: Path, synth: str) -> tuple[str, str]:
    """Return (file_sha256, content_hash) for a Serum 1 (.fxp) or Serum 2 (.SerumPreset) file."""
    if not preset_path.is_file():
        return ("", "")

    raw = preset_path.read_bytes()
    file_hash = hashlib.sha256(raw).hexdigest()
    ext = preset_path.suffix.lower()

    if ext == ".fxp":
        try:
            chunk = parse_fxp(preset_path).chunk
            payload = chunk
            if chunk[:1] == b"x":
                try:
                    payload = zlib.decompress(chunk)
                except zlib.error:
                    payload = chunk
            content_hash = "fxp:" + hashlib.sha256(payload).hexdigest()
        except Exception:
            content_hash = "raw:" + file_hash
    elif ext == ".serumpreset":
        try:
            import serum2_preset_loader

            _, tree = serum2_preset_loader.decode_preset_file(str(preset_path))
            clean = _strip_s2_metadata(tree)
            blob = json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            content_hash = "s2:" + hashlib.sha256(blob).hexdigest()
        except Exception:
            content_hash = "raw:" + file_hash
    else:
        content_hash = "raw:" + file_hash

    return (file_hash, content_hash)


def group_duplicates(
    hashes: list[tuple[str, str]],
    fp_chunks: list[np.ndarray],
    expected_anchors: int,
    fp_threshold: float = FINGERPRINT_DUP_THRESHOLD,
) -> tuple[list[int], list[list[int]]]:
    """Group duplicate presets using exact hashes and >fp_threshold all-anchor fingerprint similarity.

    Returns (group_ids_per_preset, duplicate_groups_with_len_ge_2).
    """
    n = len(hashes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_file: dict[str, int] = {}
    seen_content: dict[str, int] = {}
    for i, (fh, ch) in enumerate(hashes):
        if fh:
            if fh in seen_file:
                union(seen_file[fh], i)
            else:
                seen_file[fh] = i
        if ch:
            if ch in seen_content:
                union(seen_content[ch], i)
            else:
                seen_content[ch] = i

    if expected_anchors > 0:
        full_idxs = [
            i for i, fp in enumerate(fp_chunks) if fp.ndim == 2 and fp.shape[0] == expected_anchors
        ]
        if len(full_idxs) >= 2:
            mat = np.stack([fp_chunks[i].astype(np.float32) for i in full_idxs])  # (K, A, D)
            flat = mat.reshape(len(full_idxs), -1)
            mean_sim = (flat @ flat.T) / float(expected_anchors)
            rows, cols = np.where(np.triu(mean_sim > fp_threshold, 1))
            for r, c in zip(rows, cols):
                per_anchor = np.einsum("ij,ij->i", mat[r], mat[c])
                if float(per_anchor.min()) > fp_threshold:
                    union(full_idxs[int(r)], full_idxs[int(c)])

    components: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        components[find(i)].append(i)

    group_ids = [0] * n
    duplicate_groups: list[list[int]] = []
    for gid, root in enumerate(sorted(components.keys())):
        members = sorted(components[root])
        for m in members:
            group_ids[m] = gid
        if len(members) >= 2:
            duplicate_groups.append(members)

    return group_ids, duplicate_groups
