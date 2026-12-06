"""Real drum-loop manifest builder, stem-leakage guard, deduplication, and tempo-matched mixer."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_LOOPS_DIR = PROJECT_ROOT / "data" / "train" / "drum_loops"
DEFAULT_EVAL_LOOPS_DIR = PROJECT_ROOT / "data" / "eval" / "drum_loops"
DEFAULT_DRUM_MANIFEST_PATH = PROJECT_ROOT / "data" / "train" / "drum_loops_manifest.json"

# Examples:
#   KSHMR Hip Hop Loop - Full - 100BPM - Bricks.wav
#   KSHMR Afro House Drum Loop - Hats - 120BPM - Kalahari.wav
#   KSHMR Hip Hop Drum Loop - 100BPM - Brickwork.wav
_KSHMR_RE = re.compile(
    r"^KSHMR\s+(?P<genre>.+?)\s+(?:Drum\s+)?Loop\s*-\s*"
    r"(?:(?P<stem>[A-Za-z][A-Za-z\s]*?)\s*-\s*)?"
    r"(?P<bpm>\d{2,3})\s*BPM\s*-\s*(?P<name>.+)$",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_drum_loop_filename(path: Path, folder_genre_hint: str = "") -> dict[str, Any]:
    stem_name = path.stem
    m = _KSHMR_RE.match(stem_name)
    if m:
        genre = re.sub(r"\s+", " ", m.group("genre").strip())
        stem = (m.group("stem") or "Full").strip().title()
        bpm = float(int(m.group("bpm")))
        loop_name = re.sub(r"\s+", " ", m.group("name").strip())
        parsed = True
    else:
        genre = folder_genre_hint or "Unknown"
        stem = "Full"
        bpm_m = re.search(r"(\d{2,3})\s*BPM", stem_name, re.IGNORECASE)
        bpm = float(int(bpm_m.group(1))) if bpm_m else 120.0
        loop_name = stem_name
        parsed = False

    return {
        "genre": genre,
        "stem": stem,
        "bpm": bpm,
        "loop_name": loop_name,
        "group_key": f"{_norm_key(genre)}::{_norm_key(loop_name)}" if parsed else "",
        "parsed": parsed,
    }


def _scan_dir(root: Path, split_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not root.is_dir():
        return [], []
    wavs = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".aif", ".aiff")])
    seen_sha: dict[str, dict[str, Any]] = {}
    kept: list[dict[str, Any]] = []
    dups: list[dict[str, Any]] = []

    for p in wavs:
        rel = p.relative_to(root)
        folder_hint = rel.parts[0] if len(rel.parts) > 1 else ""
        meta = parse_drum_loop_filename(p, folder_genre_hint=folder_hint)
        sha = _sha256(p)
        if not meta["group_key"]:
            meta["group_key"] = f"sha:{sha}"
        info = sf.info(str(p))
        rec = {
            "path": str(p.resolve()),
            "rel_path": rel.as_posix(),
            "split": split_name,
            "genre": meta["genre"],
            "stem": meta["stem"],
            "bpm": meta["bpm"],
            "loop_name": meta["loop_name"],
            "group_key": meta["group_key"],
            "sha256": sha,
            "duration_sec": round(float(info.frames) / max(1, int(info.samplerate)), 3),
            "sr": int(info.samplerate),
            "channels": int(info.channels),
        }
        if sha in seen_sha:
            dups.append({"kept": seen_sha[sha]["rel_path"], "dropped": rec["rel_path"], "sha256": sha})
            continue
        seen_sha[sha] = rec
        kept.append(rec)
    return kept, dups


def build_drum_loops_manifest(
    train_dir: Path = DEFAULT_TRAIN_LOOPS_DIR,
    eval_dir: Path = DEFAULT_EVAL_LOOPS_DIR,
    out_path: Path = DEFAULT_DRUM_MANIFEST_PATH,
) -> dict[str, Any]:
    """Scan user-split train/eval drum loops, dedup by SHA-256, and enforce stem leakage guard."""
    eval_raw, eval_dups = _scan_dir(eval_dir, "eval")
    train_raw, train_dups = _scan_dir(train_dir, "train")

    eval_groups = {r["group_key"] for r in eval_raw}
    eval_shas = {r["sha256"] for r in eval_raw}

    train_kept: list[dict[str, Any]] = []
    excluded_leakage: list[dict[str, Any]] = []
    for r in train_raw:
        if r["group_key"] in eval_groups or r["sha256"] in eval_shas:
            excluded_leakage.append(
                {
                    "rel_path": r["rel_path"],
                    "group_key": r["group_key"],
                    "reason": "sha_overlap" if r["sha256"] in eval_shas else "stem_group_overlap_with_eval",
                }
            )
            continue
        train_kept.append(r)

    # Strict assertions
    assert not ({r["group_key"] for r in train_kept} & {r["group_key"] for r in eval_raw}), "Drum loop group leakage!"
    assert not ({r["sha256"] for r in train_kept} & {r["sha256"] for r in eval_raw}), "Drum loop SHA leakage!"

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_genre: dict[str, int] = defaultdict(int)
        by_stem: dict[str, int] = defaultdict(int)
        for r in rows:
            by_genre[r["genre"]] += 1
            by_stem[r["stem"]] += 1
        total_min = sum(r["duration_sec"] for r in rows) / 60.0
        bpms = [r["bpm"] for r in rows]
        return {
            "count": len(rows),
            "total_minutes": round(total_min, 2),
            "bpm_min": min(bpms) if bpms else 0.0,
            "bpm_max": max(bpms) if bpms else 0.0,
            "by_genre": dict(sorted(by_genre.items())),
            "by_stem": dict(sorted(by_stem.items())),
        }

    payload = {
        "train_dir": str(train_dir),
        "eval_dir": str(eval_dir),
        "train_stats": _stats(train_kept),
        "eval_stats": _stats(eval_raw),
        "train_sha_dups_dropped": train_dups,
        "eval_sha_dups_dropped": eval_dups,
        "excluded_train_for_leakage": excluded_leakage,
        "train": train_kept,
        "eval": eval_raw,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_stereo_loop(path: str | Path, target_sr: int = 22050) -> np.ndarray:
    """Load a drum loop WAV as stereo float32 [2, samples] at target_sr."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # data is [samples, channels]
    if data.shape[1] == 1:
        stereo = np.repeat(data.T, 2, axis=0)
    else:
        stereo = data[:, :2].T.copy()
    if int(sr) != int(target_sr):
        ch0 = librosa.resample(stereo[0], orig_sr=int(sr), target_sr=int(target_sr))
        ch1 = librosa.resample(stereo[1], orig_sr=int(sr), target_sr=int(target_sr))
        stereo = np.stack([ch0, ch1], axis=0).astype(np.float32)
    return stereo.astype(np.float32)


def select_and_match_drum_loop(
    loops: list[dict[str, Any]],
    target_bpm: float | None,
    rng: np.random.Generator,
    target_sr: int = 22050,
    audio_cache: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select a drum loop, optionally tempo-matching within +-8% via time-stretch, returning [2, N] stereo."""
    if not loops:
        raise ValueError("Empty drum loop list.")

    chosen: dict[str, Any] | None = None
    eff_rate = 1.0

    if target_bpm is not None and target_bpm > 0:
        exact = []
        stretchable = []
        for lp in loops:
            lbpm = float(lp["bpm"])
            for cand_bpm in (lbpm, lbpm * 2.0, lbpm * 0.5):
                if cand_bpm <= 0:
                    continue
                ratio = float(target_bpm) / cand_bpm
                if 0.97 <= ratio <= 1.03:
                    exact.append((lp, 1.0))
                    break
                if 0.92 <= ratio <= 1.08:
                    stretchable.append((lp, ratio))
                    break
        if exact:
            chosen, eff_rate = exact[int(rng.integers(0, len(exact)))]
        elif stretchable:
            chosen, eff_rate = stretchable[int(rng.integers(0, len(stretchable)))]

    if chosen is None:
        chosen = loops[int(rng.integers(0, len(loops)))]
        eff_rate = 1.0

    key = chosen["path"]
    if audio_cache is not None and key in audio_cache:
        stereo = audio_cache[key]
    else:
        stereo = load_stereo_loop(key, target_sr=target_sr)
        if audio_cache is not None:
            audio_cache[key] = stereo

    if abs(eff_rate - 1.0) > 0.005:
        c0 = librosa.effects.time_stretch(stereo[0], rate=eff_rate)
        c1 = librosa.effects.time_stretch(stereo[1], rate=eff_rate)
        m = min(c0.size, c1.size)
        stereo = np.stack([c0[:m], c1[:m]], axis=0).astype(np.float32)

    return stereo, {
        "loop_file": chosen["rel_path"],
        "genre": chosen["genre"],
        "stem": chosen["stem"],
        "loop_bpm": chosen["bpm"],
        "stretch_rate": round(eff_rate, 4),
    }


def mix_stereo_at_snr(synth_stereo: np.ndarray, drum_stereo: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Mix [2, N] synth stereo with [2, M] drum stereo loop at requested SNR (dB synth-over-drums)."""
    n = synth_stereo.shape[1]
    if drum_stereo.shape[1] < n:
        reps = (n // drum_stereo.shape[1]) + 1
        drum_stereo = np.tile(drum_stereo, (1, reps))
    max_off = max(1, drum_stereo.shape[1] - n)
    off = int(rng.integers(0, max_off)) if max_off > 1 else 0
    d_seg = drum_stereo[:, off : off + n]

    s_mid = synth_stereo.mean(axis=0)
    d_mid = d_seg.mean(axis=0)
    s_rms = max(float(np.sqrt(np.mean(s_mid ** 2))), 1e-5)
    d_rms = max(float(np.sqrt(np.mean(d_mid ** 2))), 1e-5)
    scale = (s_rms / d_rms) / (10.0 ** (float(snr_db) / 20.0))
    return (synth_stereo + scale * d_seg).astype(np.float32)


if __name__ == "__main__":
    m = build_drum_loops_manifest()
    print("Drum loops manifest saved to", DEFAULT_DRUM_MANIFEST_PATH)
    print("  Train:", m["train_stats"])
    print("  Eval :", m["eval_stats"])
    print("  Train SHA dups dropped:", len(m["train_sha_dups_dropped"]), m["train_sha_dups_dropped"])
    print("  Eval SHA dups dropped :", len(m["eval_sha_dups_dropped"]), m["eval_sha_dups_dropped"])
    print("  Excluded train (leakage guard):", m["excluded_train_for_leakage"])
