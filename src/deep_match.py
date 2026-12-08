"""Opt-in Deep Match shortlist re-ranker (Basic Pitch ONNX note transcription + warm Serum re-render).

Uses Spotify Basic Pitch (`models/basic_pitch_nmp.onnx`, Apache-2.0) to transcribe the
user's query audio, re-renders the Top-K fast shortlist through Serum 1/2 with the
transcribed MIDI notes, and re-scores candidates with onset-gated timbre, multi-resolution
STFT correlation, and explicit envelope descriptors.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
from scipy.signal import argrelmax

from config import PROJECT_ROOT, AppConfig
from src import features as F
from src.renderer import BatchHostSession, SilentRenderError, postprocess_audio
from src.timbre import TIMBRE_SR, TimbreEmbedder, align_and_pad_clip, extract_onset_gated_windows

DEFAULT_BP_ONNX_PATH = PROJECT_ROOT / "models" / "basic_pitch_nmp.onnx"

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

ENV_DIM = 32


def extract_envelope_descriptor(y_22k: np.ndarray, sr: int = TIMBRE_SR) -> tuple[np.ndarray, float]:
    """Compute a 32-dim L2-normalized envelope/transient/gate vector and reliability confidence."""
    arr = np.nan_to_num(np.asarray(y_22k, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-6 or arr.size < int(0.06 * sr):
        return np.zeros(ENV_DIM, dtype=np.float32), 0.0

    norm = arr / peak
    above = np.flatnonzero(np.abs(norm) > 10.0 ** (-40.0 / 20.0))
    onset = max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))
    sig = norm[onset:]
    if sig.size < int(0.05 * sr):
        return np.zeros(ENV_DIM, dtype=np.float32), 0.0

    hop = max(16, int(round(0.005 * sr)))
    w_300 = sig[: int(0.30 * sr)]
    n_blk = max(4, w_300.size // hop)
    blk = w_300[: n_blk * hop].reshape(n_blk, hop)
    rms_blk = np.sqrt(np.mean(blk * blk, axis=1) + 1e-10)
    db_blk = 20.0 * np.log10(np.maximum(rms_blk, 1e-4))
    db_max = float(np.max(db_blk))
    curve_01 = np.clip((db_blk - (db_max - 50.0)) / 50.0, 0.0, 1.0)
    x_old = np.linspace(0.0, 1.0, curve_01.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, 24, dtype=np.float32)
    curve_24 = np.interp(x_new, x_old, curve_01).astype(np.float32)

    rms_peak = max(float(np.max(rms_blk)), 1e-6)
    rel_blk = rms_blk / rms_peak
    idx_10 = int(np.argmax(rel_blk >= 0.10))
    idx_90 = int(np.argmax(rel_blk >= 0.90))
    atk_10_90 = float(max(0, idx_90 - idx_10)) / max(1.0, float(n_blk))
    peak_pos = float(np.argmax(rel_blk)) / max(1.0, float(n_blk))

    pk_i = int(np.argmax(rms_blk))
    post = curve_01[pk_i:]
    decay_slope = float(np.clip((post[0] - post[-1]) * 1.5, -1.0, 1.0)) if post.size >= 4 else 0.0

    w_150 = sig[: int(0.15 * sr)]
    n_fft = 512
    f_hop = 128
    n_stft = max(2, (w_150.size - n_fft) // f_hop + 1) if w_150.size >= n_fft else 0
    if n_stft >= 2:
        win = np.hanning(n_fft).astype(np.float32)
        mags = []
        for fi in range(min(n_stft, 24)):
            fr = w_150[fi * f_hop : fi * f_hop + n_fft] * win
            mag = np.abs(np.fft.rfft(fr))
            s = float(np.sum(mag))
            mags.append(mag / s if s > 1e-8 else mag)
        mags_arr = np.stack(mags, axis=0)
        flux = float(np.mean(np.maximum(0.0, np.diff(mags_arr, axis=0)).sum(axis=1)))
        flux_sharp = float(np.clip(flux * 2.5, 0.0, 1.0))
    else:
        flux_sharp = 0.5

    s_lo = int(0.50 * sr)
    s_hi = min(sig.size, int(1.00 * sr))
    if s_hi - s_lo >= hop:
        sust_rms = float(np.sqrt(np.mean(sig[s_lo:s_hi] ** 2) + 1e-10))
        sustain_ratio = float(np.clip(sust_rms / rms_peak, 0.0, 1.5))
    else:
        sustain_ratio = 0.0

    w_1s = sig[: int(1.00 * sr)]
    hop_g = max(32, int(round(0.015 * sr)))
    ng = max(4, w_1s.size // hop_g)
    g_rms = np.sqrt(np.mean(w_1s[: ng * hop_g].reshape(ng, hop_g) ** 2, axis=1) + 1e-10)
    g_rel = g_rms / max(float(np.max(g_rms)), 1e-6)
    gate_dips = 0
    dip_depths: list[float] = []
    for gi in range(1, ng - 1):
        left_hi = float(np.max(g_rel[max(0, gi - 4) : gi]))
        right_hi = float(np.max(g_rel[gi + 1 : min(ng, gi + 5)]))
        if g_rel[gi] < 0.35 * min(left_hi, right_hi) and min(left_hi, right_hi) > 0.15:
            gate_dips += 1
            dip_depths.append(1.0 - float(g_rel[gi] / min(left_hi, right_hi)))
    gate_count_norm = float(np.clip(gate_dips / 6.0, 0.0, 1.0))
    gate_depth = float(np.mean(dip_depths)) if dip_depths else 0.0
    active_frac = float(np.mean(np.abs(w_1s) > 0.05))

    scalars = np.array(
        [
            atk_10_90,
            peak_pos,
            decay_slope,
            flux_sharp,
            sustain_ratio,
            gate_count_norm,
            gate_depth,
            active_frac,
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([curve_24, scalars], axis=0).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    norm_v = float(np.linalg.norm(vec))
    if norm_v > 1e-8:
        vec /= norm_v

    dur_sec = sig.size / float(sr)
    conf = float(np.clip((dur_sec - 0.12) / 0.45, 0.0, 1.0))
    return vec, conf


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
        self.onnx_path = Path(onnx_path) if onnx_path is not None else DEFAULT_BP_ONNX_PATH
        self.threads = int(threads)
        self._lock = threading.Lock()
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
        with self._lock:
            if self._sess is not None:
                return self._sess
            if not self.onnx_path.is_file():
                raise FileNotFoundError(f"Basic Pitch ONNX model not found: {self.onnx_path}")
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            # Pass raw bytes so non-ASCII Windows paths never hit ORT C-runtime path issues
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
        batch = np.stack(windows, axis=0).astype(np.float32)

        sess = self._get_session()
        note_w, onset_w, cont_w = sess.run(self._out_names, {self._in_name: batch})
        n_olap = BP_OVERLAP_FRAMES // 2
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


def analyze_query_notes(
    y: np.ndarray,
    sr: int = BP_SR,
    bp: BasicPitchONNX | None = None,
    use_pyin_fallback: bool = True,
) -> dict[str, Any]:
    """Extract transcribed note events and primary pitch from a query waveform."""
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

    midi_weights = np.zeros(88, dtype=np.float32)
    for ev in events:
        b = ev["midi"] - BP_MIDI_OFFSET
        if 0 <= b < 88:
            pos_w = 1.5 if ev["start_sec"] <= 0.35 else 1.0
            midi_weights[b] += float(ev["amp"] * max(0.1, ev["dur_sec"]) * pos_w)

    primary_midi: int | None = None
    if float(np.sum(midi_weights)) > 1e-6:
        primary_midi = int(np.argmax(midi_weights)) + BP_MIDI_OFFSET
    elif use_pyin_fallback and arr.size >= 2048:
        try:
            f0, _vf, voiced_prob = librosa.pyin(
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

    return {"primary_midi": primary_midi, "events": events}


def events_to_render_args(
    analysis: dict[str, Any],
    query_dur_sec: float,
) -> tuple[list[tuple[int, int, float, float]], float]:
    """Convert note analysis into sanitized render_events() args."""
    raw_evs = list(analysis.get("events", []))
    max_cap_sec = min(3.8, max(0.8, query_dur_sec + 0.15))

    filtered: list[tuple[int, int, float, float]] = []
    if raw_evs:
        t_shift = max(0.0, min(float(ev["start_sec"]) for ev in raw_evs) - 0.02)
        for ev in raw_evs:
            s = max(0.0, float(ev["start_sec"]) - t_shift)
            if s >= max_cap_sec - 0.15:
                continue
            d = max(0.08, min(float(ev["dur_sec"]), max_cap_sec - s))
            vel = int(np.clip(int(ev.get("velocity", 96)), 35, 120))
            filtered.append((int(ev["midi"]), vel, s, d))

    if not filtered:
        pm = int(analysis.get("primary_midi") or 60)
        filtered = [(pm, 100, 0.0, min(1.5, max(0.5, query_dur_sec)))]

    if len(filtered) > 24:
        filtered.sort(key=lambda e: (-e[1], e[2]))
        filtered = filtered[:24]
        filtered.sort(key=lambda e: (e[2], e[0]))

    end_max = max(s + d for _, _, s, d in filtered)
    total_dur = min(4.2, end_max + 0.25)
    return filtered, float(total_dur)


def _onset_offset_sample(y: np.ndarray, sr: int = TIMBRE_SR) -> int:
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk < 1e-6:
        return 0
    above = np.flatnonzero(np.abs(y / pk) > 0.01)
    return max(0, (int(above[0]) if above.size else 0) - int(0.005 * sr))


def _multi_res_spectral_sim(y_q: np.ndarray, y_c: np.ndarray, sr: int = TIMBRE_SR) -> float:
    """Multi-resolution (512 & 2048) onset-aligned log-STFT cosine similarity in [-1, 1]."""
    aq = y_q[_onset_offset_sample(y_q, sr) :]
    ac = y_c[_onset_offset_sample(y_c, sr) :]
    n = min(aq.size, ac.size, int(3.5 * sr))
    if n < 512:
        return 0.0
    aq = aq[:n]
    ac = ac[:n]

    sims: list[float] = []
    for n_fft, hop in ((512, 256), (2048, 512)):
        if n < n_fft:
            continue
        win = np.hanning(n_fft).astype(np.float32)
        n_fr = max(1, (n - n_fft) // hop + 1)
        idx = (np.arange(n_fr)[:, None] * hop) + np.arange(n_fft)[None, :]
        lq = np.log10(np.abs(np.fft.rfft(aq[idx] * win[None, :], axis=1)) + 1e-4)
        lc = np.log10(np.abs(np.fft.rfft(ac[idx] * win[None, :], axis=1)) + 1e-4)
        vq = np.concatenate([lq.mean(axis=0), lq.std(axis=0)], axis=0)
        vc = np.concatenate([lc.mean(axis=0), lc.std(axis=0)], axis=0)
        vq -= vq.mean()
        vc -= vc.mean()
        d1 = float(np.dot(vq, vc) / max(float(np.linalg.norm(vq) * np.linalg.norm(vc)), 1e-8))

        fq = lq.reshape(-1) - float(lq.mean())
        fc = lc.reshape(-1) - float(lc.mean())
        d2 = float(np.dot(fq, fc) / max(float(np.linalg.norm(fq) * np.linalg.norm(fc)), 1e-8))
        sims.append(0.5 * (d1 + d2))
    return float(np.mean(sims)) if sims else 0.0


class WarmRenderPool:
    """Thread-safe holder for warm Serum 1 / Serum 2 sessions used during Deep Match."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._s1: BatchHostSession | None = None
        self._s2: BatchHostSession | None = None

    def _get_session_locked(self, synth: str) -> BatchHostSession | None:
        if synth == "serum2":
            if self._s2 is None and self.cfg.serum2_plugin_path and self.cfg.serum2_plugin_path.exists():
                self._s2 = BatchHostSession(
                    "serum2",
                    self.cfg.serum2_plugin_path,
                    sample_rate=self.cfg.sample_rate,
                    disable_s2_clips=bool(self.cfg.disable_s2_clips),
                )
            return self._s2
        if self._s1 is None and self.cfg.serum1_plugin_path and self.cfg.serum1_plugin_path.exists():
            self._s1 = BatchHostSession(
                "serum1",
                self.cfg.serum1_plugin_path,
                sample_rate=self.cfg.sample_rate,
                disable_s2_clips=bool(self.cfg.disable_s2_clips),
            )
        return self._s1

    def render_candidates(
        self,
        presets: Sequence[dict[str, Any]],
        events: list[tuple[int, int, float, float]],
        total_dur: float,
    ) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = [None] * len(presets)
        with self._lock:
            for idx, rec in enumerate(presets):
                synth = str(rec.get("synth", "serum1"))
                ppath = Path(str(rec.get("preset_path", "")))
                if not ppath.is_file():
                    continue
                sess = self._get_session_locked(synth)
                if sess is None:
                    continue
                try:
                    sess.load_preset(ppath)
                    raw = sess.render_events(events, total_dur)
                    proc = postprocess_audio(raw, self.cfg.sample_rate)
                    out[idx] = F.to_mono_feature_sr(proc, self.cfg.sample_rate)
                except SilentRenderError:
                    out[idx] = None
                except Exception:
                    out[idx] = None
        return out


class DeepMatcher:
    """Opt-in shortlist re-ranker combining Basic Pitch transcription with Serum re-rendering."""

    def __init__(self, bp_onnx_path: Path | None = None) -> None:
        self.bp = BasicPitchONNX(onnx_path=bp_onnx_path)
        self._pool: WarmRenderPool | None = None
        self._pool_sig: tuple[str, str, int, bool] | None = None

    def _get_pool(self, cfg: AppConfig) -> WarmRenderPool:
        sig = (
            str(cfg.serum1_plugin_path or ""),
            str(cfg.serum2_plugin_path or ""),
            int(cfg.sample_rate),
            bool(cfg.disable_s2_clips),
        )
        if self._pool is None or self._pool_sig != sig:
            self._pool = WarmRenderPool(cfg)
            self._pool_sig = sig
        return self._pool

    def rerank_shortlist(
        self,
        y_22k: np.ndarray,
        candidates: Sequence[dict[str, Any]],
        fast_scores: np.ndarray,
        timbre_embedder: TimbreEmbedder,
        cfg: AppConfig,
    ) -> list[int]:
        """Return re-ranked local indices into `candidates` (`0..len(candidates)-1`)."""
        k = len(candidates)
        if k <= 1:
            return list(range(k))
        if not self.bp.onnx_path.is_file():
            return list(range(k))

        analysis = analyze_query_notes(y_22k, sr=BP_SR, bp=self.bp, use_pyin_fallback=True)
        events, total_dur = events_to_render_args(analysis, y_22k.size / float(TIMBRE_SR))
        cand_renders = self._get_pool(cfg).render_candidates(candidates, events, total_dur)

        valid_idxs = [i for i, c in enumerate(cand_renders) if c is not None and c.size >= 512]
        if not valid_idxs:
            return list(range(k))

        s_emb = np.full(k, -1.0, dtype=np.float32)
        s_spec = np.full(k, -1.0, dtype=np.float32)
        s_env = np.full(k, -1.0, dtype=np.float32)

        q_wins = extract_onset_gated_windows(y_22k, sr=TIMBRE_SR, max_windows=4)
        q_embs = timbre_embedder.embed_waveforms(q_wins, batch_size=len(q_wins)).astype(np.float32)
        q_env, _ = extract_envelope_descriptor(y_22k, sr=TIMBRE_SR)

        c_primary = [align_and_pad_clip(cand_renders[i]) for i in valid_idxs]  # type: ignore[arg-type]
        c_embs0 = timbre_embedder.embed_waveforms(c_primary, batch_size=min(32, len(c_primary))).astype(np.float32)

        for local_j, ci in enumerate(valid_idxs):
            yc = cand_renders[ci]
            assert yc is not None
            emb_scores = [float(np.max(q_embs @ c_embs0[local_j]))]
            if len(q_wins) > 1:
                c_on = _onset_offset_sample(yc)
                c_wins_extra = [yc[c_on : c_on + TIMBRE_SR]]
                if yc.size > int(1.2 * TIMBRE_SR):
                    c_wins_extra.extend(extract_onset_gated_windows(yc, sr=TIMBRE_SR, max_windows=4)[1:])
                if len(c_wins_extra) > 1:
                    ce_all = timbre_embedder.embed_waveforms(c_wins_extra, batch_size=len(c_wins_extra)).astype(np.float32)
                    sim_ww = q_embs @ ce_all.T
                    emb_scores.append(float(np.mean(np.max(sim_ww, axis=1))))
            s_emb[ci] = float(np.max(emb_scores))
            s_spec[ci] = _multi_res_spectral_sim(y_22k, yc, sr=TIMBRE_SR)
            c_env, _ = extract_envelope_descriptor(yc, sr=TIMBRE_SR)
            s_env[ci] = float(np.dot(q_env, c_env))

        fast_sub = np.asarray(fast_scores, dtype=np.float32)
        fast_norm = (fast_sub - fast_sub.min()) / max(float(fast_sub.max() - fast_sub.min()), 1e-6)
        deep_raw = 0.50 * s_emb + 0.35 * s_spec + 0.15 * s_env
        combo = np.where(s_emb > -0.9, 0.35 * fast_norm + 0.65 * deep_raw, 0.35 * fast_norm - 1.0)
        return np.argsort(-combo, kind="stable").tolist()
