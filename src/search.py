"""Preset search: pitch-shift-tolerant timbre fingerprints blended with CLAP similarity."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np

from config import AppConfig, load_config, norm_path_key
from src.embedder import AudioTooLongError, ClapEmbedder, InvalidAudioError, get_audio_duration
from src import features as F
from src.timbre import TimbreEmbedder, extract_onset_gated_windows

MAX_TOP_K = 100
VALID_SYNTH_FILTERS = frozenset({"all", "serum1", "serum2"})

_ARP_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(arp|arps|arpeggio|arpeggiator|seq|sequence|sequences)(?:$|[\s_\-/\\)\].])",
    re.IGNORECASE,
)


class SilentQueryError(ValueError):
    """The query audio contains no signal to match."""


class IndexBusyError(RuntimeError):
    """Index files on disk are mid-update and do not belong together yet."""


def _relative_preset_parts(
    path_str: str,
    rel_path: str = "",
    library_roots: Sequence[Path] | None = None,
) -> tuple[str, ...]:
    """Return path segments inside the preset library, excluding parent/OS/user directories."""
    if rel_path:
        return Path(rel_path).parts
    if not path_str:
        return ()

    p = Path(path_str)
    if library_roots:
        norm_p = norm_path_key(path_str)
        best_rel: str | None = None
        best_len = -1
        for root in library_roots:
            try:
                root_str = str(root.resolve())
            except OSError:
                root_str = str(root)
            norm_r = norm_path_key(root_str)
            if not norm_r.endswith(os.sep):
                norm_r += os.sep
            if norm_p.startswith(norm_r) and len(norm_r) > best_len:
                best_len = len(norm_r)
                best_rel = norm_p[len(norm_r) :]
        if best_rel is not None:
            return Path(best_rel).parts

    parts = p.parts
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx].lower() == "presets":
            return parts[idx + 1 :]
    if p.is_absolute() and len(parts) > 2:
        if parts[1].lower() in ("users", "home") and len(parts) > 3:
            return parts[3:]
        return parts[1:]
    return parts


def is_arp_preset(item: dict[str, Any], library_roots: Sequence[Path] | None = None) -> bool:
    """Return True if a preset appears to be an arpeggiator/sequencer patch."""
    if item.get("is_arp"):
        return True
    name = str(item.get("preset_name", ""))
    if _ARP_PATTERN.search(name):
        return True
    rel_path = str(item.get("rel_path", ""))
    path_str = str(item.get("preset_path", ""))
    for part in _relative_preset_parts(path_str, rel_path=rel_path, library_roots=library_roots):
        if _ARP_PATTERN.search(part):
            return True
    return False


@dataclass(frozen=True)
class _IndexSnapshot:
    """Immutable, validated view of the on-disk search index."""

    timbre: np.ndarray
    fingerprints: np.ndarray
    clap: np.ndarray
    presets: list[dict[str, Any]]
    anchor_to_preset: np.ndarray
    anchor_slots: np.ndarray
    slot_known: np.ndarray
    max_anchors: int
    group_ids: np.ndarray
    group_members: dict[int, list[int]]
    mtime: float
    file_sig: tuple[tuple[int, int], ...]
    hub_mean: np.ndarray | None = None
    hub_mean_avg: float = 0.0


def _snapshot_consistent(snap: _IndexSnapshot) -> bool:
    n = len(snap.presets)
    a2p = snap.anchor_to_preset
    slots = snap.anchor_slots
    return (
        snap.clap.shape[0] == n
        and snap.slot_known.size == n
        and a2p.size == snap.fingerprints.shape[0]
        and a2p.size == snap.timbre.shape[0]
        and slots.size == a2p.size
        and (a2p.size == 0 or (int(a2p.min()) >= 0 and int(a2p.max()) < n))
        and (slots.size == 0 or (int(slots.min()) >= 0 and int(slots.max()) < snap.max_anchors))
    )


class PresetSearchEngine:
    """Loads timbre.npy + fingerprints.npy + clap.npy + metadata.json and finds Top-K presets."""

    # Global fixed blend weights tuned on 15.3k 100%-CLAP live v6 Stage 7 benchmarks.
    TIMBRE_WEIGHT = 1.0
    FP_WEIGHT = 0.10
    CLAP_WEIGHT = 0.30
    CLAP_WEIGHT_LOW = 0.08
    CLAP_RAMP_SLOT_LO = 1.5  # <= ~A1 -> CLAP_WEIGHT_LOW
    CLAP_RAMP_SLOT_HI = 3.5  # >= ~A2 -> CLAP_WEIGHT
    ANCHOR_SOFTMAX_TAU = 0.05
    WINDOW_SOFTMAX_TAU = 0.05
    MAX_QUERY_WINDOWS = 6
    CSLS_BETA = 0.50
    PREVIEW_SPLIT_MIDI = 48  # C3 midpoint between C2 (36) low and C4 (60) mid previews

    def __init__(
        self,
        config: AppConfig | None = None,
        embedder: ClapEmbedder | None = None,
        timbre: TimbreEmbedder | None = None,
    ) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self.timbre = timbre or TimbreEmbedder()
        self._lock = threading.Lock()
        self._snapshot: _IndexSnapshot | None = None
        self._index_busy: bool = False
        self._deep_matcher: Any = None

    # Backwards-compatible read-only views for evaluation scripts
    @property
    def _timbre(self) -> np.ndarray | None:
        snap = self._snapshot
        return snap.timbre if snap is not None else None

    @property
    def _fingerprints(self) -> np.ndarray | None:
        snap = self._snapshot
        return snap.fingerprints if snap is not None else None

    @property
    def _clap(self) -> np.ndarray | None:
        snap = self._snapshot
        return snap.clap if snap is not None else None

    @property
    def _presets(self) -> list[dict[str, Any]]:
        snap = self._snapshot
        return snap.presets if snap is not None else []

    @property
    def _anchor_to_preset(self) -> np.ndarray:
        snap = self._snapshot
        return snap.anchor_to_preset if snap is not None else np.zeros(0, dtype=np.int64)

    @property
    def _anchor_slots(self) -> np.ndarray:
        snap = self._snapshot
        return snap.anchor_slots if snap is not None else np.zeros(0, dtype=np.int64)

    @property
    def _max_anchors(self) -> int:
        snap = self._snapshot
        return snap.max_anchors if snap is not None else 0

    @property
    def _group_ids(self) -> np.ndarray:
        snap = self._snapshot
        return snap.group_ids if snap is not None else np.zeros(0, dtype=np.int64)

    @property
    def _group_members(self) -> dict[int, list[int]]:
        snap = self._snapshot
        return snap.group_members if snap is not None else {}

    @property
    def _loaded_mtime(self) -> float:
        snap = self._snapshot
        return snap.mtime if snap is not None else 0.0

    @property
    def timbre_path(self) -> Path:
        return self.config.index_dir / "timbre.npy"

    @property
    def fingerprints_path(self) -> Path:
        return self.config.index_dir / "fingerprints.npy"

    @property
    def clap_path(self) -> Path:
        return self.config.index_dir / "clap.npy"

    @property
    def metadata_path(self) -> Path:
        return self.config.index_dir / "metadata.json"

    @property
    def hub_mean_path(self) -> Path:
        return self.config.index_dir / "hub_mean.npy"

    def _clear(self) -> None:
        self._snapshot = None
        self._index_busy = False

    def _read_snapshot(
        self, mtime: float, file_sig: tuple[tuple[int, int], ...]
    ) -> tuple[str, _IndexSnapshot | None]:
        """Read all index files into a candidate snapshot -> ('ok' | 'invalid_version' | 'inconsistent', snap)."""
        try:
            raw_meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return "inconsistent", None

        if not isinstance(raw_meta, dict) or int(raw_meta.get("feature_version", 0)) != F.FEATURE_VERSION:
            return "invalid_version", None

        try:
            timbre = np.load(str(self.timbre_path)).astype(np.float32).reshape(-1, F.TIMBRE_DIM)
            fingerprints = np.load(str(self.fingerprints_path)).astype(np.float32).reshape(-1, F.FEATURE_DIM)
            clap = np.load(str(self.clap_path)).astype(np.float32)
        except (OSError, ValueError, EOFError):
            return "inconsistent", None

        presets = list(raw_meta.get("presets", []))
        anchor_to_preset = np.asarray(raw_meta.get("anchor_to_preset", []), dtype=np.int64)
        n_presets = len(presets)
        n_grid = len(F.ANCHOR_NOTES)
        slots = np.zeros(anchor_to_preset.size, dtype=np.int64)
        slot_known = np.zeros(n_presets, dtype=bool)
        raw_slots = raw_meta.get("anchor_slots")

        by_preset: list[list[int]] = [[] for _ in range(n_presets)]
        for idx, pidx in enumerate(anchor_to_preset.tolist()):
            if 0 <= pidx < n_presets:
                by_preset[pidx].append(idx)

        has_raw_slots = isinstance(raw_slots, list) and len(raw_slots) == anchor_to_preset.size
        for pidx, idxs in enumerate(by_preset):
            if not idxs:
                continue
            assigned_known = False
            if has_raw_slots:
                cand_slots = [int(raw_slots[i]) for i in idxs]
                if all(0 <= s < n_grid for s in cand_slots) and len(set(cand_slots)) == len(cand_slots):
                    for i, s in zip(idxs, cand_slots):
                        slots[i] = s
                    assigned_known = True
            if not assigned_known:
                for seq_s, i in enumerate(idxs):
                    slots[i] = seq_s
                # Without stored anchor_slots, only full-grid presets are pitch-aligned to ANCHOR_NOTES
                assigned_known = not has_raw_slots and len(idxs) == n_grid
            slot_known[pidx] = assigned_known

        max_anchors = int(slots.max()) + 1 if slots.size else 0
        group_ids_list = [int(p.get("group_id", i)) for i, p in enumerate(presets)]
        group_ids = np.asarray(group_ids_list, dtype=np.int64)
        members: dict[int, list[int]] = {}
        for idx, gid in enumerate(group_ids_list):
            members.setdefault(gid, []).append(idx)

        hub_mean: np.ndarray | None = None
        hub_mean_avg = 0.0
        if self.hub_mean_path.is_file():
            try:
                cand_hm = np.load(str(self.hub_mean_path)).astype(np.float32).ravel()
                if (
                    cand_hm.size == timbre.shape[0]
                    and np.isfinite(cand_hm).all()
                    and cand_hm.size > 0
                    and float(np.max(np.abs(cand_hm))) > 1e-6
                ):
                    hub_mean = cand_hm
                    hub_mean_avg = float(np.mean(cand_hm))
            except (OSError, ValueError, EOFError):
                hub_mean = None

        snap = _IndexSnapshot(
            timbre=timbre,
            fingerprints=fingerprints,
            clap=clap,
            presets=presets,
            anchor_to_preset=anchor_to_preset,
            anchor_slots=slots,
            slot_known=slot_known,
            max_anchors=max_anchors,
            group_ids=group_ids,
            group_members=members,
            mtime=mtime,
            file_sig=file_sig,
            hub_mean=hub_mean,
            hub_mean_avg=hub_mean_avg,
        )
        if not _snapshot_consistent(snap):
            return "inconsistent", None
        return "ok", snap

    def reload_if_needed(self) -> None:
        """Thread-safely load or hot-reload index files when updated on disk."""
        with self._lock:
            paths = (self.timbre_path, self.fingerprints_path, self.clap_path, self.metadata_path)
            if not all(p.is_file() for p in paths):
                self._clear()
                return

            try:
                stats = [p.stat() for p in paths]
                mtime = max(st.st_mtime for st in stats)
                hm_sig = (self.hub_mean_path.stat().st_mtime_ns, self.hub_mean_path.stat().st_size) if self.hub_mean_path.is_file() else (0, -1)
                file_sig = tuple((st.st_mtime_ns, st.st_size) for st in stats) + (hm_sig,)
            except OSError:
                return

            if self._snapshot is not None and file_sig == self._snapshot.file_sig:
                return

            for attempt in range(2):
                status, cand = self._read_snapshot(mtime, file_sig)
                if status == "ok" and cand is not None:
                    self._snapshot = cand
                    self._index_busy = False
                    return
                if status == "invalid_version":
                    self._clear()
                    return
                if attempt == 0:
                    time.sleep(0.05)
                    try:
                        stats = [p.stat() for p in paths]
                        mtime = max(st.st_mtime for st in stats)
                        hm_sig = (self.hub_mean_path.stat().st_mtime_ns, self.hub_mean_path.stat().st_size) if self.hub_mean_path.is_file() else (0, -1)
                        file_sig = tuple((st.st_mtime_ns, st.st_size) for st in stats) + (hm_sig,)
                    except OSError:
                        break

            # Keep serving the previous valid snapshot if an export is currently mid-replace.
            if self._snapshot is None:
                self._index_busy = True

    def _ensure_snapshot(self) -> _IndexSnapshot | None:
        self.reload_if_needed()
        with self._lock:
            snap = self._snapshot
            busy = self._index_busy
        if snap is None and busy:
            raise IndexBusyError("The preset index is being updated. Try again in a moment.")
        return snap

    def stats(self) -> dict[str, int]:
        """Return counts of indexed presets by synth."""
        self.reload_if_needed()
        snap = self._snapshot
        presets = snap.presets if snap is not None else []
        s1 = sum(1 for m in presets if m.get("synth") == "serum1")
        s2 = sum(1 for m in presets if m.get("synth") == "serum2")
        return {"total": len(presets), "serum1": s1, "serum2": s2}

    def _index_consistent(self) -> bool:
        """True when timbre / fingerprints / clap / metadata loaded from disk belong to the same export."""
        snap = self._snapshot
        return snap is not None and _snapshot_consistent(snap)

    def _aggregate_anchor_scores(
        self, anchor_scores: np.ndarray, snap: _IndexSnapshot
    ) -> tuple[np.ndarray, np.ndarray]:
        n_presets = len(snap.presets)
        if n_presets == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
        if snap.max_anchors <= 1:
            fp_scores = np.full(n_presets, -1.0, dtype=np.float32)
            np.maximum.at(fp_scores, snap.anchor_to_preset, anchor_scores)
            return fp_scores, np.zeros(n_presets, dtype=np.int64)

        mat = np.full((n_presets, snap.max_anchors), -1e9, dtype=np.float32)
        mat[snap.anchor_to_preset, snap.anchor_slots] = anchor_scores
        valid_mask = mat > -1e8
        mx = mat.max(axis=1, keepdims=True)
        ex = np.where(valid_mask, np.exp((mat - mx) / self.ANCHOR_SOFTMAX_TAU), 0.0)
        denom = np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        has_any = valid_mask.any(axis=1)
        fp_scores = np.where(
            has_any,
            (ex * np.where(valid_mask, mat, 0.0)).sum(axis=1) / denom[:, 0],
            -1.0,
        ).astype(np.float32)
        best_slot = mat.argmax(axis=1)
        return fp_scores, best_slot

    def aggregate_anchor_scores(self, anchor_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Aggregate per-anchor similarities into (preset_scores, best_anchor_slot)."""
        snap = self._snapshot
        if snap is None:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int64)
        return self._aggregate_anchor_scores(anchor_scores, snap)

    def _effective_clap_weight(
        self,
        fp_scores: np.ndarray,
        best_slot: np.ndarray,
        max_anchors: int,
        slot_known: np.ndarray | None = None,
    ) -> float:
        if max_anchors < len(F.ANCHOR_NOTES) // 2 or fp_scores.size == 0:
            return float(self.CLAP_WEIGHT)
        m = min(5, int(fp_scores.size))
        top_idx = np.argpartition(-fp_scores, m - 1)[:m]
        if slot_known is not None and slot_known.size == best_slot.size:
            known_slots = best_slot[top_idx][slot_known[top_idx]]
            if known_slots.size == 0:
                return float(self.CLAP_WEIGHT)
            med_slot = float(np.median(known_slots))
        else:
            med_slot = float(np.median(best_slot[top_idx]))
        span = max(self.CLAP_RAMP_SLOT_HI - self.CLAP_RAMP_SLOT_LO, 1e-6)
        alpha = float(np.clip((med_slot - self.CLAP_RAMP_SLOT_LO) / span, 0.0, 1.0))
        return float(self.CLAP_WEIGHT_LOW + alpha * (self.CLAP_WEIGHT - self.CLAP_WEIGHT_LOW))

    def effective_clap_weight(self, fp_scores: np.ndarray, best_slot: np.ndarray) -> float:
        """Attenuate CLAP weight when the query lands in the low bass register far from C4."""
        snap = self._snapshot
        return self._effective_clap_weight(
            fp_scores,
            best_slot,
            self._max_anchors,
            slot_known=snap.slot_known if snap is not None else None,
        )

    def _resolve_query_window(
        self,
        query_audio: Path,
        start_sec: float | None,
        end_sec: float | None,
    ) -> tuple[float, float | None]:
        """Validate optional query slice [start_sec, end_sec] and return (offset_sec, duration_sec)."""
        s_val: float | None = None
        e_val: float | None = None
        if start_sec is not None:
            s_val = float(start_sec)
            if not math.isfinite(s_val) or s_val < 0.0:
                raise InvalidAudioError("start_sec must be a finite non-negative number.")
        if end_sec is not None:
            e_val = float(end_sec)
            if not math.isfinite(e_val) or e_val <= 0.0:
                raise InvalidAudioError("end_sec must be a finite positive number.")

        file_dur = get_audio_duration(query_audio)
        limit = self.config.max_query_duration_sec

        if s_val is not None or e_val is not None:
            s = s_val if s_val is not None else 0.0
            e = e_val if e_val is not None else file_dur
            if file_dur > 0.0:
                s = min(s, file_dur)
                e = min(e, file_dur)
            if e <= s:
                raise InvalidAudioError("Selected audio region is empty.")
            sel_dur = e - s
            if limit and sel_dur > limit + 0.05:
                raise AudioTooLongError(
                    f"Selected region ({sel_dur:.1f}s) exceeds the {limit:.0f}s window limit."
                )
            return s, sel_dur

        return 0.0, (float(limit) if (limit and file_dur > limit) else None)

    def _decode_query_audio(
        self,
        query_audio: Path,
        offset_sec: float = 0.0,
        duration_sec: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Decode query audio once -> (y_feature_sr_22k, y_native, native_sr)."""
        try:
            y_raw, native_sr = librosa.load(
                str(query_audio),
                sr=None,
                mono=True,
                offset=max(0.0, float(offset_sec)),
                duration=duration_sec,
            )
            y_native = np.asarray(y_raw, dtype=np.float32)
        except Exception as exc:
            raise InvalidAudioError(f"Failed to decode audio file: {exc}") from exc
        if y_native.size > 0 and not np.isfinite(y_native).all():
            raise InvalidAudioError("The sample contains invalid (NaN/Inf) audio samples.")
        if y_native.size == 0 or float(np.max(np.abs(y_native))) < 1e-5:
            raise SilentQueryError("The sample is silent (or unreadable), so there is nothing to match.")

        if int(native_sr) == F.FEATURE_SR:
            y = y_native
        else:
            y = librosa.resample(y_native, orig_sr=int(native_sr), target_sr=F.FEATURE_SR).astype(np.float32)
        if y.size == 0 or float(np.max(np.abs(y))) < 1e-5:
            raise SilentQueryError("The sample is silent (or unreadable), so there is nothing to match.")
        return y, y_native, int(native_sr)

    def _score_with_slots(
        self,
        query_audio: Path,
        snap: _IndexSnapshot,
        y: np.ndarray,
        y_native: np.ndarray,
        native_sr: int,
        offset_sec: float = 0.0,
        duration_sec: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        wins = extract_onset_gated_windows(y, sr=F.FEATURE_SR, max_windows=self.MAX_QUERY_WINDOWS)
        if hasattr(self.timbre, "embed_waveforms"):
            q_embs = self.timbre.embed_waveforms(wins, batch_size=len(wins)).astype(np.float32)
        else:
            q_embs = np.stack([self.timbre.embed_waveform(w) for w in wins], axis=0).astype(np.float32)

        raw_anc = q_embs @ snap.timbre.T  # [W, N_anc]
        hub_term = (
            (float(self.CSLS_BETA) * (snap.hub_mean - float(snap.hub_mean_avg))).astype(np.float32)
            if (snap.hub_mean is not None and self.CSLS_BETA > 0.0)
            else None
        )

        w_scores: list[np.ndarray] = []
        w_slots: list[np.ndarray] = []
        for wi in range(q_embs.shape[0]):
            a_sc = raw_anc[wi] if hub_term is None else (raw_anc[wi] - hub_term)
            ps_w, bs_w = self._aggregate_anchor_scores(a_sc, snap)
            w_scores.append(ps_w)
            w_slots.append(bs_w)

        if len(w_scores) == 1:
            t_scores = w_scores[0]
            t_best_slot = w_slots[0]
        else:
            mat_wn = np.stack(w_scores, axis=0)
            mx = np.max(mat_wn, axis=0, keepdims=True)
            ex = np.exp((mat_wn - mx) / self.WINDOW_SOFTMAX_TAU)
            t_scores = (np.sum(ex * mat_wn, axis=0) / np.maximum(np.sum(ex, axis=0), 1e-12)).astype(np.float32)
            best_win = np.argmax(mat_wn, axis=0)
            t_best_slot = np.stack(w_slots, axis=0)[best_win, np.arange(len(snap.presets))]

        fp_scores: np.ndarray | None = None
        slot_ref_scores = t_scores
        clap_slot = t_best_slot
        if float(self.FP_WEIGHT) > 0.0:
            q = F.query_fingerprints(y)  # [n_shifts, D]
            anchor_scores = (snap.fingerprints @ q.T).max(axis=1)
            fp_scores, fp_best_slot = self._aggregate_anchor_scores(anchor_scores, snap)
            slot_ref_scores = fp_scores
            clap_slot = fp_best_slot

        if hasattr(self.embedder, "embed_waveform"):
            clap_q = self.embedder.embed_waveform(y_native, sr=int(native_sr), apply_dereverb=False)
        else:
            clap_q = self.embedder.embed_file(
                query_audio,
                apply_dereverb=False,
                offset_sec=offset_sec,
                duration_sec=duration_sec,
            )
        clap_scores = snap.clap @ clap_q
        cw = self._effective_clap_weight(slot_ref_scores, clap_slot, snap.max_anchors, slot_known=snap.slot_known)
        num = self.TIMBRE_WEIGHT * t_scores + cw * clap_scores
        denom = self.TIMBRE_WEIGHT + cw
        if fp_scores is not None and float(self.FP_WEIGHT) > 0.0:
            num = num + self.FP_WEIGHT * fp_scores
            denom = denom + self.FP_WEIGHT
        return (num / denom).astype(np.float32), t_best_slot

    def _score_all_for_snapshot(
        self,
        query_audio: Path,
        snap: _IndexSnapshot,
        offset_sec: float = 0.0,
        duration_sec: float | None = None,
    ) -> np.ndarray:
        y, y_native, native_sr = self._decode_query_audio(
            query_audio, offset_sec=offset_sec, duration_sec=duration_sec
        )
        scores, _ = self._score_with_slots(
            query_audio,
            snap,
            y=y,
            y_native=y_native,
            native_sr=native_sr,
            offset_sec=offset_sec,
            duration_sec=duration_sec,
        )
        return scores

    def score_all(
        self,
        query_audio: Path,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> np.ndarray:
        """Blended similarity (roughly 0..1) of the query against every indexed preset."""
        offset_sec, duration_sec = self._resolve_query_window(query_audio, start_sec, end_sec)
        snap = self._ensure_snapshot()
        if snap is None:
            raise IndexBusyError("The preset index is not loaded yet.")
        return self._score_all_for_snapshot(
            query_audio, snap, offset_sec=offset_sec, duration_sec=duration_sec
        )

    def _format_also_in(
        self,
        primary_idx: int,
        gid: int,
        snap: _IndexSnapshot | None = None,
        valid_set: set[int] | None = None,
    ) -> tuple[list[dict[str, str]], str]:
        """Return structured sibling locations and compact summary text for duplicates in gid."""
        active = snap if snap is not None else self._snapshot
        if active is None:
            return [], ""
        siblings = [
            i
            for i in active.group_members.get(gid, [])
            if i != primary_idx and (valid_set is None or i in valid_set)
        ]
        if not siblings:
            return [], ""
        primary_name = str(active.presets[primary_idx].get("preset_name", ""))
        also_in: list[dict[str, str]] = []
        parts: list[str] = []
        for idx in siblings:
            sib = active.presets[idx]
            sib_path = str(sib.get("preset_path", ""))
            sib_name = str(sib.get("preset_name", Path(sib_path).stem))
            sib_lib = str(sib.get("library_name", ""))
            sib_synth = str(sib.get("synth", "serum1"))
            parent_folder = (Path(sib_path).parent.name if sib_path else "") or sib_lib
            also_in.append(
                {
                    "preset_name": sib_name,
                    "library_name": sib_lib,
                    "synth": sib_synth,
                    "preset_path": sib_path,
                }
            )
            if sib_name != primary_name:
                parts.append(f"{sib_name} ({parent_folder})" if parent_folder else sib_name)
            elif parent_folder:
                parts.append(parent_folder)
        return also_in, ", ".join(parts)

    def search(
        self,
        query_audio: Path,
        top_k: int | None = None,
        synth_filter: str = "all",
        exclude_arps: bool = True,
        start_sec: float | None = None,
        end_sec: float | None = None,
        deep_match: bool = False,
        deep_match_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Find Top-K Serum presets that best match a reference audio file."""
        k_req = int(top_k if top_k is not None else self.config.default_top_k)
        if k_req < 1 or k_req > MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K} (got {k_req}).")
        norm_filter = (synth_filter or "all").strip().lower()
        if norm_filter not in VALID_SYNTH_FILTERS:
            raise ValueError(
                f"Invalid synth filter {synth_filter!r}; expected one of: all, serum1, serum2."
            )

        offset_sec, duration_sec = self._resolve_query_window(query_audio, start_sec, end_sec)

        snap = self._ensure_snapshot()
        if snap is None or len(snap.presets) == 0:
            return []

        library_roots = [lib.path for lib in self.config.preset_libraries]
        valid = np.asarray(
            [
                i
                for i, item in enumerate(snap.presets)
                if not (norm_filter in ("serum1", "serum2") and item.get("synth") != norm_filter)
                and not (exclude_arps and is_arp_preset(item, library_roots=library_roots))
            ],
            dtype=np.int64,
        )
        if valid.size == 0:
            return []

        y, y_native, native_sr = self._decode_query_audio(
            query_audio, offset_sec=offset_sec, duration_sec=duration_sec
        )
        scores, best_slot = self._score_with_slots(
            query_audio,
            snap,
            y=y,
            y_native=y_native,
            native_sr=native_sr,
            offset_sec=offset_sec,
            duration_sec=duration_sec,
        )
        valid_list = valid.tolist()
        valid_set = set(valid_list)

        best_by_group: dict[int, tuple[int, float]] = {}
        for orig_i in valid_list:
            gid = int(snap.group_ids[orig_i])
            sc = float(scores[orig_i])
            cur = best_by_group.get(gid)
            if cur is None or sc > cur[1]:
                best_by_group[gid] = (orig_i, sc)

        rep_indices = np.asarray([pair[0] for pair in best_by_group.values()], dtype=np.int64)
        rep_scores = np.asarray([pair[1] for pair in best_by_group.values()], dtype=np.float32)

        k = max(1, min(k_req, rep_indices.size))
        n_rerank = max(k, min(int(deep_match_k), rep_indices.size)) if deep_match else k
        top_local = np.argpartition(-rep_scores, n_rerank - 1)[:n_rerank]
        top_local = top_local[np.argsort(-rep_scores[top_local], kind="stable")]

        if deep_match and n_rerank > 1:
            try:
                if self._deep_matcher is None:
                    from src.deep_match import DeepMatcher

                    self._deep_matcher = DeepMatcher()
                cand_items = [snap.presets[int(rep_indices[loc_i])] for loc_i in top_local]
                cand_scores = rep_scores[top_local]
                rerank_order = self._deep_matcher.rerank_shortlist(
                    y_22k=y,
                    candidates=cand_items,
                    fast_scores=cand_scores,
                    timbre_embedder=self.timbre,
                    cfg=self.config,
                )
                top_local = top_local[np.asarray(rerank_order, dtype=np.int64)]
            except Exception as exc:
                import sys

                print(f"[search] Deep Match fallback to fast search: {exc}", file=sys.stderr)

        top_local = top_local[:k]

        results: list[dict[str, Any]] = []
        for rank, loc_i in enumerate(top_local, start=1):
            orig_i = int(rep_indices[loc_i])
            item = snap.presets[orig_i]
            val = float(rep_scores[loc_i])
            gid = int(snap.group_ids[orig_i])
            also_in, also_in_text = self._format_also_in(orig_i, gid, snap=snap, valid_set=valid_set)
            mid_path = str(item.get("preview_wav", ""))
            low_path = str(item.get("preview_low_wav", ""))
            slot_i = int(best_slot[orig_i]) if best_slot.size > orig_i else -1
            is_low_reg = (
                bool(low_path)
                and bool(snap.slot_known[orig_i])
                and 0 <= slot_i < len(F.ANCHOR_NOTES)
                and F.ANCHOR_NOTES[slot_i] < self.PREVIEW_SPLIT_MIDI
                and os.path.isfile(low_path)
            )
            chosen_preview = low_path if is_low_reg else mid_path
            results.append(
                {
                    "rank": rank,
                    "preset_name": item.get("preset_name", Path(item["preset_path"]).stem),
                    "synth": item.get("synth", "serum1"),
                    "library_name": item.get("library_name", ""),
                    "extension": item.get("extension", ""),
                    "score_pct": round(max(0.0, min(100.0, val * 100.0)), 1),
                    "cosine": round(val, 4),
                    "preset_path": item["preset_path"],
                    "preview_wav_path": chosen_preview,
                    "preview_mid_path": mid_path,
                    "preview_low_path": low_path,
                    "preview_register": "low" if is_low_reg else "mid",
                    "group_id": gid,
                    "also_in": also_in,
                    "also_in_text": also_in_text,
                }
            )
        return results
