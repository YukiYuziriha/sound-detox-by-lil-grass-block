"""Musical micro-tweak knob perturbation helpers for Serum 1 and Serum 2.

Shared by Stage 0 `tweak-heldout` evaluation and Stage 1/3 micro-tweak positive views.
Addresses 2-4 musically relevant knobs:
- Filter cutoff & resonance
- Amp envelope decay & release
- Active FX wet (reverb, delay, distortion, chorus)
- Macros 1-4
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

# Serum 1 parameter indices (all normalized 0..1)
_S1_CUTOFF = 45
_S1_RESO = 46
_S1_FILTER_ON = 216
_S1_ENV1_DEC = 37
_S1_ENV1_REL = 39
_S1_FX_WET: tuple[tuple[str, int, int], ...] = (
    ("reverb_wet", 160, 81),
    ("delay_wet", 158, 124),
    ("dist_wet", 154, 96),
    ("chorus_wet", 157, 116),
)
_S1_MACROS: tuple[tuple[str, int], ...] = (
    ("macro1", 218),
    ("macro2", 219),
    ("macro3", 220),
    ("macro4", 221),
)

_S2_FX_WET_NAMES: dict[str, str] = {
    "FXReverb": "reverb_wet",
    "FXDelay": "delay_wet",
    "FXDistortion": "dist_wet",
    "FXChorus": "chorus_wet",
}


def _signed_delta(rng: np.random.Generator, amp_range: tuple[float, float]) -> float:
    lo, hi = float(amp_range[0]), float(amp_range[1])
    mag = float(rng.uniform(lo, hi))
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return sign * mag


def build_s1_micro_tweak_overrides(
    synth: Any,
    rng: np.random.Generator,
    amp_range: tuple[float, float] = (0.05, 0.08),
    n_knobs_range: tuple[int, int] = (2, 4),
) -> tuple[dict[int, float], list[str], list[str]]:
    """Build parameter overrides for an already-loaded Serum 1 preset.

    Returns (overrides {param_idx: new_val}, applied_knob_names, skipped_knob_names).
    """
    candidates: list[tuple[str, int]] = []
    skipped: list[str] = []

    try:
        filt_on = float(synth.get_parameter(_S1_FILTER_ON)) >= 0.5
    except Exception:
        filt_on = False
    if filt_on:
        candidates.append(("filter_cutoff", _S1_CUTOFF))
        candidates.append(("filter_reso", _S1_RESO))
    else:
        skipped.extend(["filter_cutoff", "filter_reso"])

    candidates.append(("amp_decay", _S1_ENV1_DEC))
    candidates.append(("amp_release", _S1_ENV1_REL))

    for label, en_idx, wet_idx in _S1_FX_WET:
        try:
            if float(synth.get_parameter(en_idx)) >= 0.5:
                candidates.append((label, wet_idx))
            else:
                skipped.append(label)
        except Exception:
            skipped.append(label)

    for label, m_idx in _S1_MACROS:
        candidates.append((label, m_idx))

    if not candidates:
        return {}, [], skipped

    k_lo = max(1, min(len(candidates), int(n_knobs_range[0])))
    k_hi = max(k_lo, min(len(candidates), int(n_knobs_range[1])))
    n_pick = int(rng.integers(k_lo, k_hi + 1))
    picked_idxs = rng.choice(len(candidates), size=n_pick, replace=False)

    overrides: dict[int, float] = {}
    applied: list[str] = []
    for ci in picked_idxs.tolist():
        label, p_idx = candidates[ci]
        try:
            cur = float(synth.get_parameter(p_idx))
        except Exception:
            skipped.append(label)
            continue
        delta = _signed_delta(rng, amp_range)
        new_val = float(np.clip(cur + delta, 0.0, 1.0))
        if p_idx == _S1_ENV1_DEC:
            new_val = max(0.05, new_val)
        if abs(new_val - cur) < 1e-4:
            # Flip direction if pinned at 0 or 1
            new_val = float(np.clip(cur - delta, 0.0, 1.0))
            if p_idx == _S1_ENV1_DEC:
                new_val = max(0.05, new_val)
        overrides[p_idx] = new_val
        applied.append(label)

    return overrides, applied, skipped


def build_s2_micro_tweak_tree(
    tree: dict[str, Any],
    rng: np.random.Generator,
    amp_range: tuple[float, float] = (0.05, 0.08),
    n_knobs_range: tuple[int, int] = (2, 4),
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Deep-copy a Serum 2 tree and micro-tweak 2-4 musical knobs in plainParams.

    Respects S2 normalized scales:
    - VoiceFilter0 kParamFreq, Env0 kParamDecay/kParamRelease: [0, 1]
    - VoiceFilter0 kParamReso, Macro0..3 kParamValue, FX* kParamWet: [0, 100]
    """
    mutated = copy.deepcopy(tree)
    candidates: list[tuple[str, dict[str, Any], str, float, float]] = []
    skipped: list[str] = []

    # 1. VoiceFilter0 cutoff & resonance
    vf0 = mutated.get("VoiceFilter0")
    vf0_pp = vf0.get("plainParams") if isinstance(vf0, dict) else None
    if isinstance(vf0_pp, dict) and float(vf0_pp.get("kParamEnable", 1.0)) >= 0.5:
        for key, label, scale, floor_v in (
            ("kParamFreq", "filter_cutoff", 1.0, 0.0),
            ("kParamReso", "filter_reso", 100.0, 0.0),
        ):
            val = vf0_pp.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                candidates.append((label, vf0_pp, key, scale, floor_v))
            else:
                skipped.append(label)
    else:
        skipped.extend(["filter_cutoff", "filter_reso"])

    # 2. Amp Env (Env0) decay & release
    env0 = mutated.get("Env0")
    env0_pp = env0.get("plainParams") if isinstance(env0, dict) else None
    if isinstance(env0_pp, dict):
        for key, label, floor_v in (("kParamDecay", "amp_decay", 0.02), ("kParamRelease", "amp_release", 0.005)):
            val = env0_pp.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                candidates.append((label, env0_pp, key, 1.0, floor_v))
            else:
                skipped.append(label)
    else:
        skipped.extend(["amp_decay", "amp_release"])

    # 3. FX wet across FXRack0..2
    seen_fx: set[str] = set()
    for rack_key in ("FXRack0", "FXRack1", "FXRack2"):
        rack = mutated.get(rack_key)
        if not isinstance(rack, dict):
            continue
        for fx_item in rack.get("FX") or []:
            if not isinstance(fx_item, dict):
                continue
            for fx_name, fx_body in fx_item.items():
                label = _S2_FX_WET_NAMES.get(fx_name)
                if label is None or label in seen_fx or not isinstance(fx_body, dict):
                    continue
                fpp = fx_body.get("plainParams")
                if not isinstance(fpp, dict):
                    skipped.append(label)
                    continue
                if float(fpp.get("kParamEnable", 1.0)) < 0.5:
                    skipped.append(label)
                    continue
                wet_val = fpp.get("kParamWet")
                if isinstance(wet_val, (int, float)) and not isinstance(wet_val, bool):
                    candidates.append((label, fpp, "kParamWet", 100.0, 0.0))
                    seen_fx.add(label)
                else:
                    skipped.append(label)

    # 4. Macros 1-4 (Macro0..Macro3)
    for mi in range(4):
        label = f"macro{mi + 1}"
        mnode = mutated.get(f"Macro{mi}")
        mpp = mnode.get("plainParams") if isinstance(mnode, dict) else None
        if isinstance(mpp, dict) and isinstance(mpp.get("kParamValue"), (int, float)) and not isinstance(mpp.get("kParamValue"), bool):
            candidates.append((label, mpp, "kParamValue", 100.0, 0.0))
        else:
            skipped.append(label)

    if not candidates:
        return mutated, [], skipped

    k_lo = max(1, min(len(candidates), int(n_knobs_range[0])))
    k_hi = max(k_lo, min(len(candidates), int(n_knobs_range[1])))
    n_pick = int(rng.integers(k_lo, k_hi + 1))
    picked_idxs = rng.choice(len(candidates), size=n_pick, replace=False)

    applied: list[str] = []
    for ci in picked_idxs.tolist():
        label, pp, key, scale, floor_v = candidates[ci]
        cur = float(pp[key])
        # Handle rare normalized [0,1] values gracefully if >1 never seen, else use scale
        eff_scale = 1.0 if (scale == 1.0 or cur <= 1.0 and key == "kParamFreq") else scale
        delta = _signed_delta(rng, amp_range) * eff_scale
        new_val = float(np.clip(cur + delta, floor_v, eff_scale))
        if abs(new_val - cur) < 1e-4 * eff_scale:
            new_val = float(np.clip(cur - delta, floor_v, eff_scale))
        pp[key] = new_val
        applied.append(label)

    return mutated, applied, skipped
