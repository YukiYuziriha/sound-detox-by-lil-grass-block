"""Duplicate preset detection across file hashes, synth chunks/trees, and fingerprints."""

from __future__ import annotations

import hashlib
import json
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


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
    """Return (file_sha256, content_hash) for a native or legacy Serum preset."""
    if not preset_path.is_file():
        return ("", "")

    raw = preset_path.read_bytes()
    file_hash = hashlib.sha256(raw).hexdigest()
    ext = preset_path.suffix.lower()

    if ext == ".fxp":
        try:
            end = 60 + int.from_bytes(raw[56:60], "big")
            if len(raw) < 60 or raw[:4] != b"CcnK" or raw[8:12] != b"FPCh" or end > len(raw):
                raise ValueError("Invalid FXP chunk")
            chunk = raw[60:end]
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
        k = len(full_idxs)
        if k >= 2:
            # Tiled single-anchor pre-screen: min_a dot(r[a], c[a]) > fp_threshold requires
            # dot(r[a0], c[a0]) > fp_threshold for any single anchor a0. Computing only the
            # upper-triangle tiles of one anchor cuts FLOPs ~10-20x and peak RAM ~40x while
            # remaining lossless (with a small float32 rounding margin).
            a0 = expected_anchors // 2
            screen_thresh = fp_threshold - 1e-4
            block_size = 1024
            anchor0 = np.stack([fp_chunks[i][a0].astype(np.float32) for i in full_idxs])  # (K, D)
            cand_pairs: list[tuple[int, int]] = []
            for r0 in range(0, k, block_size):
                r1 = min(k, r0 + block_size)
                block_r = anchor0[r0:r1]
                for c0 in range(r0, k, block_size):
                    c1 = min(k, c0 + block_size)
                    sim = block_r @ anchor0[c0:c1].T
                    if r0 == c0:
                        rr, cc = np.where(np.triu(sim > screen_thresh, 1))
                    else:
                        rr, cc = np.where(sim > screen_thresh)
                    if rr.size:
                        for dr, dc in zip(rr.tolist(), cc.tolist()):
                            cand_pairs.append((r0 + dr, c0 + dc))

            fp_cache: dict[int, np.ndarray] = {}

            def _get_fp(pos: int) -> np.ndarray:
                arr = fp_cache.get(pos)
                if arr is None:
                    arr = fp_chunks[full_idxs[pos]].astype(np.float32)
                    fp_cache[pos] = arr
                return arr

            for r, c in cand_pairs:
                idx_r, idx_c = full_idxs[r], full_idxs[c]
                if find(idx_r) == find(idx_c):
                    continue
                per_anchor = np.einsum("ij,ij->i", _get_fp(r), _get_fp(c))
                if float(per_anchor.min()) > fp_threshold:
                    union(idx_r, idx_c)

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
