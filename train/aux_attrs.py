"""Preset attribute extraction and JSON cache builder for P4 training-only auxiliary head.

Generates `data/train/preset_aux_attrs.json` under `.venv` (which has `serum2_preset_loader`),
while exposing a lightweight pure-Python `load_aux_attr_table()` helper usable in `.venv-train`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "train" / "splits.json"
DEFAULT_AUX_ATTRS_PATH = PROJECT_ROOT / "data" / "train" / "preset_aux_attrs.json"

AUX_CATEGORIES: tuple[str, ...] = (
    "bass",
    "lead",
    "pluck",
    "pad",
    "synth",
    "fx",
    "keys",
    "chords",
    "drum",
    "brass",
    "vox",
    "guitar",
    "other",
)
AUX_S2_TAGS: tuple[str, ...] = (
    "Wavetable",
    "Spectral",
    "Granular",
    "Sample",
    "Multisample",
    "Embedded-Data",
)
AUX_S2_FLAGS: tuple[str, ...] = (
    "s2_sub",
    "s2_noise",
    "s2_unison",
    "s2_fx_dist",
    "s2_fx_reverb",
    "s2_fx_comp",
    "s2_fx_delay",
    "s2_fx_mod_hyper",
)
AUX_NAMES: tuple[str, ...] = (
    tuple(f"cat:{c}" for c in AUX_CATEGORIES)
    + ("mode:is_mono",)
    + tuple(f"tag:{t}" for t in AUX_S2_TAGS)
    + AUX_S2_FLAGS
)
AUX_DIM = len(AUX_NAMES)  # 28

_CAT_TO_POS = {c: i for i, c in enumerate(AUX_CATEGORIES)}


def _infer_is_mono(rec: dict[str, Any]) -> bool:
    tags = {str(t).lower() for t in rec.get("s2_tags", [])}
    if "mono" in tags and "poly" not in tags:
        return True
    if "poly" in tags:
        return False
    name = str(rec.get("preset_name", "")).lower()
    if any(tok in name for tok in ("mono", "legato", "808", "sub", "reese")):
        return True
    return bool(rec.get("is_bass", False))


def _fx_unit_active(fn: str, fb: Any) -> bool:
    if not isinstance(fb, dict):
        return False
    pp = fb.get("plainParams")
    if isinstance(pp, str):
        return True
    if not isinstance(pp, dict):
        return True
    if float(pp.get("kParamEnable", 1.0)) < 0.5:
        return False
    wet = pp.get("kParamWet")
    if fn == "FXHyperD":
        dwet = pp.get("kParamDimEWet")
        return (wet is None or float(wet) > 1.0) or (dwet is not None and float(dwet) > 1.0)
    return (wet is None) or (float(wet) > 1.0)


def _extract_s2_engine_fx_flags(tree: dict[str, Any]) -> list[int]:
    """Return 8 binary flags matching AUX_S2_FLAGS from a decoded Serum 2 preset tree."""
    o3_pp = tree.get("Oscillator3", {}).get("plainParams") if isinstance(tree.get("Oscillator3"), dict) else None
    o4_pp = tree.get("Oscillator4", {}).get("plainParams") if isinstance(tree.get("Oscillator4"), dict) else None
    noise_on = isinstance(o3_pp, dict) and float(o3_pp.get("kParamEnable", 0.0)) >= 0.5
    sub_on = isinstance(o4_pp, dict) and float(o4_pp.get("kParamEnable", 0.0)) >= 0.5

    uni_on = False
    for oi in range(3):
        onode = tree.get(f"Oscillator{oi}")
        if not isinstance(onode, dict):
            continue
        opp = onode.get("plainParams")
        if isinstance(opp, dict):
            en = float(opp.get("kParamEnable", 1.0 if oi == 0 else 0.0)) >= 0.5
            uni = float(opp.get("kParamUnison", 1.0))
            if en and uni > 1.5:
                uni_on = True
                break

    dist_on = rev_on = comp_on = dly_on = mod_on = False
    for rk in ("FXRack0", "FXRack1", "FXRack2"):
        rack = tree.get(rk)
        if not isinstance(rack, dict):
            continue
        for it in rack.get("FX") or []:
            if not isinstance(it, dict):
                continue
            for fn, fb in it.items():
                if not fn.startswith("FX") or not _fx_unit_active(fn, fb):
                    continue
                if fn == "FXDistortion":
                    dist_on = True
                elif fn in ("FXReverb", "FXConv"):
                    rev_on = True
                elif fn == "FXComp":
                    comp_on = True
                elif fn == "FXDelay":
                    dly_on = True
                elif fn in ("FXChorus", "FXPhaser", "FXFlanger", "FXHyperD"):
                    mod_on = True

    return [
        int(sub_on),
        int(noise_on),
        int(uni_on),
        int(dist_on),
        int(rev_on),
        int(comp_on),
        int(dly_on),
        int(mod_on),
    ]


def build_aux_attr_cache(
    splits_path: Path = DEFAULT_SPLITS_PATH,
    out_path: Path = DEFAULT_AUX_ATTRS_PATH,
) -> dict[str, Any]:
    """Extract 28-dim binary attributes + validity masks for every preset in splits.json."""
    import serum2_preset_loader

    t0 = time.monotonic()
    sp_data = json.loads(splits_path.read_text(encoding="utf-8"))
    presets: dict[str, dict[str, Any]] = sp_data["presets"]

    entries: dict[str, dict[str, list[int]]] = {}
    pos_counts = np.zeros(AUX_DIM, dtype=np.int64)
    val_counts = np.zeros(AUX_DIM, dtype=np.int64)
    decode_errors = 0

    for p_path, rec in presets.items():
        y = [0] * AUX_DIM
        m = [0] * AUX_DIM

        # 1. Category (13) + Voice mode (1) -> valid for all presets
        cat = str(rec.get("category", "other")).lower()
        if cat in _CAT_TO_POS:
            y[_CAT_TO_POS[cat]] = 1
        elif cat == "arp":
            y[_CAT_TO_POS["other"]] = 1
        for i in range(len(AUX_CATEGORIES)):
            m[i] = 1

        y[len(AUX_CATEGORIES)] = int(_infer_is_mono(rec))
        m[len(AUX_CATEGORIES)] = 1

        # 2. S2 synthesis tags (6) + decoded S2 engine/FX flags (8)
        if str(rec.get("synth")) == "serum2":
            tags_set = set(rec.get("s2_tags", []))
            tag_off = len(AUX_CATEGORIES) + 1
            for ti, tname in enumerate(AUX_S2_TAGS):
                y[tag_off + ti] = int(tname in tags_set)
                m[tag_off + ti] = 1

            flag_off = tag_off + len(AUX_S2_TAGS)
            try:
                _, tree = serum2_preset_loader.decode_preset_file(p_path)
                flags = _extract_s2_engine_fx_flags(tree)
                for fi, fv in enumerate(flags):
                    y[flag_off + fi] = int(fv)
                    m[flag_off + fi] = 1
            except Exception:
                decode_errors += 1

        entries[p_path] = {"y": y, "m": m}
        pos_counts += np.asarray(y, dtype=np.int64)
        val_counts += np.asarray(m, dtype=np.int64)

    stats = {
        name: {
            "positives": int(pos_counts[i]),
            "valid": int(val_counts[i]),
            "rate": round(float(pos_counts[i]) / max(1, int(val_counts[i])), 4),
        }
        for i, name in enumerate(AUX_NAMES)
    }
    payload = {
        "aux_dim": AUX_DIM,
        "names": list(AUX_NAMES),
        "n_presets": len(entries),
        "decode_errors": decode_errors,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "stats": stats,
        "presets": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def load_aux_attr_table(path: Path = DEFAULT_AUX_ATTRS_PATH) -> tuple[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load precomputed aux attribute targets + masks keyed by base_preset_path."""
    data = json.loads(path.read_text(encoding="utf-8"))
    dim = int(data["aux_dim"])
    table: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p_path, row in data["presets"].items():
        y = np.asarray(row["y"], dtype=np.float32)
        m = np.asarray(row["m"], dtype=np.float32)
        table[p_path] = (y, m)
    return dim, table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_AUX_ATTRS_PATH)
    args = ap.parse_args()

    payload = build_aux_attr_cache(args.splits, args.out)
    print(
        f"Saved aux attributes cache to {args.out}: "
        f"presets={payload['n_presets']}, dim={payload['aux_dim']}, "
        f"decode_errors={payload['decode_errors']}, elapsed={payload['elapsed_sec']:.1f}s"
    )
    for name, st in payload["stats"].items():
        print(f"  {name:20s}: pos={st['positives']:5d} / {st['valid']:5d} ({st['rate']:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
