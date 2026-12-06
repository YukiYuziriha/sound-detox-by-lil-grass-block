"""Stage 4.1 query note analysis using Basic Pitch ONNX (Apache-2.0, zero TensorFlow) + pYIN fallback.

Clean-room NumPy/SciPy + onnxruntime implementation referencing `basic-pitch 0.4.0`
(Spotify AB, Apache-2.0) `nmp.onnx` (~230 KB).
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import argrelmax

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_BP_ONNX = PROJECT_ROOT / "data" / "train" / "models" / "basic_pitch_nmp.onnx"
DEFAULT_SHIP_BP_ONNX = PROJECT_ROOT / "models" / "basic_pitch_nmp.onnx"

BP_SR = 22050
BP_FFT_HOP = 256
BP_ANNOT_FPS = BP_SR // BP_FFT_HOP  # 86
BP_ANNOT_FRAMES = 172
BP_WIN_SAMPLES = 43844
BP_OVERLAP_FRAMES = 30
BP_OVERLAP_SAMPLES = BP_OVERLAP_FRAMES * BP_FFT_HOP  # 7680
BP_HOP_SIZE = BP_WIN_SAMPLES - BP_OVERLAP_SAMPLES  # 36164
BP_MIDI_OFFSET = 21
BP_MAX_FREQ_IDX = 87

_NOTE_PC_MAP = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3,
    "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
    "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}


def resolve_bp_onnx_path(explicit: Path | None = None) -> Path:
    if explicit is not None and explicit.is_file():
        return explicit
    if DEFAULT_SHIP_BP_ONNX.is_file():
        return DEFAULT_SHIP_BP_ONNX
    if DEFAULT_TRAIN_BP_ONNX.is_file():
        return DEFAULT_TRAIN_BP_ONNX
    raise FileNotFoundError(
        f"Basic Pitch ONNX model not found at {DEFAULT_SHIP_BP_ONNX} or {DEFAULT_TRAIN_BP_ONNX}"
    )


def _model_frames_to_time(n_frames: int) -> np.ndarray:
    orig_t = np.arange(n_frames, dtype=np.float64) * (BP_FFT_HOP / float(BP_SR))
    win_nums = np.floor(np.arange(n_frames, dtype=np.float64) / float(BP_ANNOT_FRAMES))
    win_offset = (BP_FFT_HOP / float(BP_SR)) * (BP_ANNOT_FRAMES - (BP_WIN_SAMPLES / float(BP_FFT_HOP))) + 0.0018
    return orig_t - win_offset * win_nums


def _get_inferred_onsets(onsets: np.ndarray, frames: np.ndarray, n_diff: int = 2) -> np.ndarray:
    diffs = []
    for n in range(1, n_diff + 1):
        padded = np.concatenate([np.zeros((n, frames.shape[1]), dtype=np.float32), frames], axis=0)
        diffs.append(padded[n:, :] - padded[:-n, :])
    frame_diff = np.min(diffs, axis=0)
    frame_diff[frame_diff < 0] = 0.0
    frame_diff[:n_diff, :] = 0.0
    mx_diff = float(np.max(frame_diff))
    if mx_diff > 1e-8:
        frame_diff = float(np.max(onsets)) * frame_diff / mx_diff
    return np.maximum(onsets, frame_diff)


def _decode_polyphonic_notes(
    frames: np.ndarray,
    onsets: np.ndarray,
    onset_thresh: float = 0.45,
    frame_thresh: float = 0.25,
    min_note_len: int = 8,
    infer_onsets: bool = True,
    min_freq: float | None = 27.5,
    max_freq: float | None = 4200.0,
    melodia_trick: bool = True,
    energy_tol: int = 11,
) -> list[tuple[int, int, int, float]]:
    if frames.shape[0] < 4:
        return []
    n_frames = frames.shape[0]
    on = onsets.copy()
    fr = frames.copy()

    if max_freq is not None:
        max_idx = max(1, min(88, int(round(float(librosa.hz_to_midi(max_freq)) - BP_MIDI_OFFSET))))
        on[:, max_idx:] = 0.0
        fr[:, max_idx:] = 0.0
    if min_freq is not None:
        min_idx = max(0, min(87, int(round(float(librosa.hz_to_midi(min_freq)) - BP_MIDI_OFFSET))))
        on[:, :min_idx] = 0.0
        fr[:, :min_idx] = 0.0

    if infer_onsets:
        on = _get_inferred_onsets(on, fr)

    peak_mat = np.zeros_like(on)
    peaks = argrelmax(on, axis=0)
    peak_mat[peaks] = on[peaks]
    onset_idx = np.where(peak_mat >= onset_thresh)
    onset_time_idx = onset_idx[0][::-1]
    onset_freq_idx = onset_idx[1][::-1]

    rem = fr.copy()
    events: list[tuple[int, int, int, float]] = []

    for note_start, freq_idx in zip(onset_time_idx.tolist(), onset_freq_idx.tolist()):
        if note_start >= n_frames - 1:
            continue
        i = note_start + 1
        k = 0
        while i < n_frames - 1 and k < energy_tol:
            if rem[i, freq_idx] < frame_thresh:
                k += 1
            else:
                k = 0
            i += 1
        i -= k
        if i - note_start <= min_note_len:
            continue
        rem[note_start:i, freq_idx] = 0.0
        if freq_idx < BP_MAX_FREQ_IDX:
            rem[note_start:i, freq_idx + 1] = 0.0
        if freq_idx > 0:
            rem[note_start:i, freq_idx - 1] = 0.0
        amp = float(np.mean(fr[note_start:i, freq_idx]))
        events.append((note_start, i, freq_idx + BP_MIDI_OFFSET, amp))

    if melodia_trick:
        shape = rem.shape
        while float(np.max(rem)) > frame_thresh:
            i_mid, freq_idx = np.unravel_index(int(np.argmax(rem)), shape)
            rem[i_mid, freq_idx] = 0.0
            i = i_mid + 1
            k = 0
            while i < n_frames - 1 and k < energy_tol:
                k = k + 1 if rem[i, freq_idx] < frame_thresh else 0
                rem[i, freq_idx] = 0.0
                if freq_idx < BP_MAX_FREQ_IDX:
                    rem[i, freq_idx + 1] = 0.0
                if freq_idx > 0:
                    rem[i, freq_idx - 1] = 0.0
                i += 1
            i_end = i - 1 - k

            i = i_mid - 1
            k = 0
            while i > 0 and k < energy_tol:
                k = k + 1 if rem[i, freq_idx] < frame_thresh else 0
                rem[i, freq_idx] = 0.0
                if freq_idx < BP_MAX_FREQ_IDX:
                    rem[i, freq_idx + 1] = 0.0
                if freq_idx > 0:
                    rem[i, freq_idx - 1] = 0.0
                i -= 1
            i_start = i + 1 + k
            if i_end - i_start <= min_note_len:
                continue
            amp = float(np.mean(fr[i_start:i_end, freq_idx]))
            events.append((i_start, i_end, freq_idx + BP_MIDI_OFFSET, amp))

    return events


class BasicPitchONNX:
    """Lightweight CPU ONNX Runtime wrapper for Spotify Basic Pitch (`nmp.onnx`)."""

    def __init__(self, onnx_path: Path | None = None, threads: int = 4) -> None:
        self.onnx_path = resolve_bp_onnx_path(onnx_path)
        self.threads = int(threads)
        self._sess: Any = None
        self._in_name: str = "serving_default_input_2:0"
        self._out_names: list[str] = [
            "StatefulPartitionedCall:1",  # note
            "StatefulPartitionedCall:2",  # onset
            "StatefulPartitionedCall:0",  # contour
        ]

    def _get_session(self) -> Any:
        if self._sess is not None:
            return self._sess
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            self.onnx_path.read_bytes(),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return self._sess

    def predict_frames(self, y_22k: np.ndarray, max_sec: float = 8.0) -> dict[str, np.ndarray]:
        """Run batched Basic Pitch ONNX inference -> {'note': [T, 88], 'onset': [T, 88], 'contour': [T, 264]}."""
        arr = np.nan_to_num(np.asarray(y_22k, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        max_samples = int(max_sec * BP_SR)
        if arr.size > max_samples:
            arr = arr[:max_samples]
        orig_len = arr.size
        if orig_len < 512:
            return {
                "note": np.zeros((0, 88), dtype=np.float32),
                "onset": np.zeros((0, 88), dtype=np.float32),
                "contour": np.zeros((0, 264), dtype=np.float32),
            }

        # Normalize peak so very quiet renders activate properly
        pk = float(np.max(np.abs(arr)))
        if pk > 1e-6:
            arr = arr / pk * 0.9

        padded = np.concatenate([np.zeros(BP_OVERLAP_SAMPLES // 2, dtype=np.float32), arr], axis=0)
        windows = []
        for i in range(0, padded.shape[0], BP_HOP_SIZE):
            w = padded[i : i + BP_WIN_SAMPLES]
            if w.size < BP_WIN_SAMPLES:
                w = np.pad(w, (0, BP_WIN_SAMPLES - w.size))
            windows.append(w[:, None])
        batch = np.stack(windows, axis=0).astype(np.float32)  # [W, 43844, 1]

        sess = self._get_session()
        note_w, onset_w, cont_w = sess.run(self._out_names, {self._in_name: batch})
        n_olap = BP_OVERLAP_FRAMES // 2  # 15
        n_out_frames = max(1, int(np.floor(orig_len * (float(BP_ANNOT_FPS) / float(BP_SR)))))

        def _unwrap(arr_3d: np.ndarray) -> np.ndarray:
            trimmed = arr_3d[:, n_olap:-n_olap, :]
            flat = trimmed.reshape(trimmed.shape[0] * trimmed.shape[1], trimmed.shape[2])
            return flat[:n_out_frames, :].astype(np.float32)

        return {
            "note": _unwrap(np.asarray(note_w)),
            "onset": _unwrap(np.asarray(onset_w)),
            "contour": _unwrap(np.asarray(cont_w)),
        }


def _spectral_polyphony_hint(y_22k: np.ndarray) -> int:
    """Fast sinusoidal-peak harmonicity check for distinguishing 1-note vs >=2-note chords."""
    if y_22k.size < 2048:
        return 1
    pk = float(np.max(np.abs(y_22k)))
    if pk < 1e-6:
        return 1
    above = np.flatnonzero(np.abs(y_22k / pk) > 0.05)
    st = int(above[0]) if above.size else 0
    seg = y_22k[st : st + 4096]
    if seg.size < 4096:
        seg = np.pad(seg, (0, 4096 - seg.size))
    mag = np.abs(np.fft.rfft(seg * np.hanning(4096)))
    freqs = np.fft.rfftfreq(4096, d=1.0 / BP_SR)
    mask = (freqs >= 35.0) & (freqs <= 2500.0)
    m_sub = mag[mask]
    f_sub = freqs[mask]
    if m_sub.size < 10:
        return 1
    pks = argrelmax(m_sub, order=3)[0]
    if pks.size < 2:
        return 1
    m_max = float(np.max(m_sub[pks]))
    strong = pks[m_sub[pks] >= 0.25 * m_max]
    if strong.size <= 1:
        return 1
    f_strong = np.sort(f_sub[strong])
    f0 = f_strong[0]
    non_harm = sum(1 for f in f_strong[1:] if abs((f / f0) - round(f / f0)) > 0.08)
    return 1 + min(3, non_harm // 2)


def analyze_query_notes(
    y: np.ndarray,
    sr: int = BP_SR,
    bp: BasicPitchONNX | None = None,
    use_pyin_fallback: bool = True,
) -> dict[str, Any]:
    """Extract note events, primary pitch, confidence, and polyphony estimate from a query waveform."""
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if int(sr) != BP_SR:
        arr = librosa.resample(arr, orig_sr=int(sr), target_sr=BP_SR).astype(np.float32)

    if bp is None:
        bp = BasicPitchONNX()

    preds = bp.predict_frames(arr)
    note_mat = preds["note"]
    onset_mat = preds["onset"]
    times_s = _model_frames_to_time(note_mat.shape[0]) if note_mat.shape[0] > 0 else np.zeros(0)

    raw_evs = _decode_polyphonic_notes(note_mat, onset_mat)
    events: list[dict[str, Any]] = []
    for s_f, e_f, midi_n, amp in raw_evs:
        if e_f <= s_f or s_f >= times_s.size:
            continue
        t0 = max(0.0, float(times_s[s_f]))
        t1 = max(t0 + 0.05, float(times_s[min(e_f, times_s.size - 1)]))
        events.append(
            {
                "midi": int(midi_n),
                "start_sec": round(t0, 4),
                "end_sec": round(t1, 4),
                "dur_sec": round(t1 - t0, 4),
                "amp": round(float(amp), 4),
                "velocity": int(np.clip(round(float(amp) * 127.0), 30, 120)),
            }
        )
    events.sort(key=lambda e: (e["start_sec"], e["midi"]))

    # Estimate instantaneous polyphony across frames with active notes
    if note_mat.shape[0] > 0:
        max_act_per_midi = np.max(note_mat, axis=0)
        # Active note count per frame (after merging adjacent +/-1 bins)
        sim_poly = 1
        if events:
            t_grid = np.linspace(0.0, max((e["end_sec"] for e in events), default=1.0), num=40)
            cnts = [sum(1 for e in events if e["start_sec"] <= tg < e["end_sec"] - 0.03) for tg in t_grid]
            sim_poly = max(1, int(max(cnts)))
        else:
            sim_poly = _spectral_polyphony_hint(arr)
    else:
        max_act_per_midi = np.zeros(88, dtype=np.float32)
        sim_poly = 1

    # Primary pitch & confidence
    midi_weights = np.zeros(88, dtype=np.float32)
    for ev in events:
        b = ev["midi"] - BP_MIDI_OFFSET
        if 0 <= b < 88:
            # Prefer notes starting near query onset for single-note anchor alignment
            pos_w = 1.5 if ev["start_sec"] <= 0.35 else 1.0
            midi_weights[b] += float(ev["amp"] * max(0.1, ev["dur_sec"]) * pos_w)

    bp_max_act = float(np.max(max_act_per_midi)) if max_act_per_midi.size else 0.0
    primary_midi: int | None = None
    conf = 0.0
    source = "basic_pitch"

    if float(np.sum(midi_weights)) > 1e-6:
        best_b = int(np.argmax(midi_weights))
        primary_midi = best_b + BP_MIDI_OFFSET
        concentration = float(midi_weights[best_b] / max(float(np.sum(midi_weights)), 1e-6))
        conf = float(np.clip(0.55 * bp_max_act + 0.45 * concentration, 0.0, 1.0))
        if sim_poly >= 2:
            conf *= 0.70  # lower single-pitch confidence on chords
    elif use_pyin_fallback and arr.size >= 2048:
        source = "pyin_fallback"
        try:
            f0, voiced_flag, voiced_prob = librosa.pyin(
                arr[: min(arr.size, int(2.0 * BP_SR))],
                fmin=float(librosa.midi_to_hz(24)),
                fmax=float(librosa.midi_to_hz(96)),
                sr=BP_SR,
                frame_length=2048,
                hop_length=512,
            )
            valid = np.isfinite(f0) & (voiced_prob > 0.35)
            if np.any(valid):
                midis = np.round(librosa.hz_to_midi(f0[valid])).astype(int)
                vals, cnts = np.unique(midis, return_counts=True)
                primary_midi = int(vals[int(np.argmax(cnts))])
                conf = float(np.clip(np.mean(voiced_prob[valid]) * 0.85, 0.0, 0.85))
                events = [
                    {
                        "midi": primary_midi,
                        "start_sec": 0.0,
                        "end_sec": round(min(1.5, arr.size / float(BP_SR)), 3),
                        "dur_sec": round(min(1.5, arr.size / float(BP_SR)), 3),
                        "amp": 0.75,
                        "velocity": 96,
                    }
                ]
        except Exception:
            pass

    # Find cleanest solo segment in loops (one note sounding alone)
    solo_range: tuple[int, int] | None = None
    if len(events) >= 2:
        best_solo_score = -1.0
        for ev in events:
            t0, t1 = ev["start_sec"], ev["end_sec"]
            overlap_other = any(
                (o is not ev) and (min(t1, o["end_sec"]) - max(t0, o["start_sec"]) > 0.04)
                for o in events
            )
            if not overlap_other and (t1 - t0) >= 0.15:
                sc = ev["amp"] * (t1 - t0)
                if sc > best_solo_score:
                    best_solo_score = sc
                    solo_range = (max(0, int((t0 - 0.005) * BP_SR)), min(arr.size, int((t0 + 1.0) * BP_SR)))

    return {
        "source": source,
        "primary_midi": primary_midi,
        "confidence": round(float(conf), 4),
        "polyphony": int(sim_poly),
        "is_polyphonic": bool(sim_poly >= 2),
        "events": events,
        "solo_sample_range": solo_range,
    }


def _parse_pc(token: str) -> int | None:
    m = re.match(r"^([A-Ga-g][#b]?)(\d?)$", token.strip())
    if not m:
        return None
    return _NOTE_PC_MAP.get(m.group(1).upper())


def _benchmark_cli(bp_onnx: Path | None, threads: int) -> int:
    from src import features as F

    bp = BasicPitchONNX(bp_onnx, threads=threads)
    eval_root = PROJECT_ROOT / "data" / "eval"

    # 1. Ground-truth pitch check on 45 real_samples
    rs_dir = eval_root / "real_samples"
    manifest = json.loads((rs_dir / "manifest.json").read_text(encoding="utf-8"))
    lat_ms: list[float] = []
    exact_pc = 0
    oct_or_fifth = 0
    evaluated = 0
    misses: list[str] = []

    for it in manifest["items"]:
        pcs = [_parse_pc(tok) for tok in it.get("notes", [])]
        pcs = [p for p in pcs if p is not None]
        if not pcs:
            continue
        y = F.load_mono(rs_dir / it["file"], sr=BP_SR)
        t0 = time.perf_counter()
        res = analyze_query_notes(y, sr=BP_SR, bp=bp, use_pyin_fallback=True)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        evaluated += 1
        pm = res["primary_midi"]
        if pm is None:
            misses.append(f"{it['file']} ({it['preset_name']}): pred=None vs {it['notes']}")
            continue
        pred_pc = pm % 12
        if pred_pc in pcs:
            exact_pc += 1
            oct_or_fifth += 1
        elif any(((pred_pc - p) % 12) in (0, 7, 5) for p in pcs):
            oct_or_fifth += 1
            misses.append(f"{it['file']} ({it['preset_name']}): pred={pm}(pc={pred_pc}) vs {it['notes']} [5th/4th]")
        else:
            misses.append(f"{it['file']} ({it['preset_name']}): pred={pm}(pc={pred_pc}, src={res['source']}, conf={res['confidence']}) vs {it['notes']}")

    print(f"=== BasicPitch ONNX Pitch Validation on real_samples (n={evaluated}) ===")
    print(f"  Pitch-class (octave-invariant) exact: {exact_pc}/{evaluated} ({exact_pc/max(1,evaluated):.1%})")
    print(f"  With octave/fifth tolerance         : {oct_or_fifth}/{evaluated} ({oct_or_fifth/max(1,evaluated):.1%})")
    print(f"  Median latency ({threads}t)                 : {statistics.median(lat_ms):.2f} ms")
    for m in misses[:12]:
        print("   miss:", m)

    # 2. Polyphony classification check: 50 polyphony-heldout (>=2 notes) vs 50 pitch-offset-sweep (1 note)
    poly_dir = eval_root / "polyphony-heldout"
    single_dir = eval_root / "pitch-offset-sweep"
    poly_items = [x for x in json.loads((poly_dir / "manifest.json").read_text("utf-8"))["items"] if not x.get("is_mono")][:50]
    sing_items = json.loads((single_dir / "manifest.json").read_text("utf-8"))["items"][:50]

    tp_poly = sum(
        1 for it in poly_items
        if analyze_query_notes(F.load_mono(poly_dir / it["file"], sr=BP_SR), sr=BP_SR, bp=bp, use_pyin_fallback=False)["is_polyphonic"]
    )
    tn_sing = sum(
        1 for it in sing_items
        if not analyze_query_notes(F.load_mono(single_dir / it["file"], sr=BP_SR), sr=BP_SR, bp=bp, use_pyin_fallback=False)["is_polyphonic"]
    )
    print(f"\n=== Polyphony Detection Check ===")
    print(f"  Poly queries flagged is_polyphonic : {tp_poly}/{len(poly_items)} ({tp_poly/len(poly_items):.1%})")
    print(f"  Single notes kept monophonic       : {tn_sing}/{len(sing_items)} ({tn_sing/len(sing_items):.1%})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bp-onnx", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    if args.benchmark:
        return _benchmark_cli(args.bp_onnx, args.threads)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
