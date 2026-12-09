"""Shared sample and preset search using timbre embeddings, fingerprints and CLAP."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np

from config import AppConfig, LibraryEntry, active_library_entries, load_config, match_library_entry
from src.embedder import AudioTooLongError, ClapEmbedder, InvalidAudioError, get_audio_duration
from src import features as F, search_feedback as feedback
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


class FeedbackResultNotFoundError(LookupError):
    """The result is not indexed in an enabled library or its original is missing."""


def _path_key(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def _result_identity(item: dict[str, Any]) -> tuple[str, str, str]:
    return item.get("source", "preset"), _path_key(item["preset_path"]), item.get("file_hash", "")


def _original_exists(item: dict[str, Any]) -> bool:
    try:
        return Path(item["preset_path"]).is_file()
    except OSError:
        return False


def _active_original(item: dict[str, Any], entries: list[LibraryEntry]) -> bool:
    source, original = item.get("source", "preset"), item["preset_path"]
    if not match_library_entry(original, source, entries) or not _original_exists(item):
        return False
    try:
        resolved = str(Path(original).resolve(strict=True))
    except (OSError, RuntimeError):
        return False
    return match_library_entry(resolved, source, entries) is not None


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
        norm_p = os.path.normcase(os.path.normpath(path_str))
        best_rel: str | None = None
        best_len = -1
        for root in library_roots:
            try:
                root_str = str(root.resolve())
            except OSError:
                root_str = str(root)
            norm_r = os.path.normcase(os.path.normpath(root_str))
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
    if item.get("source", "preset") != "preset":
        return False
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

    # Upstream v3 blend weights (Serum Finder c6f23cf); tuned on presets only, re-check on mixed pools.
    TIMBRE_WEIGHT = 1.0
    FP_WEIGHT = 0.10
    CLAP_WEIGHT = 0.30
    CLAP_WEIGHT_LOW = 0.08
    CLAP_RAMP_SLOT_LO = 1.5  # <= ~A1 -> CLAP_WEIGHT_LOW
    CLAP_RAMP_SLOT_HI = 3.5  # >= ~A2 -> CLAP_WEIGHT
    ANCHOR_SOFTMAX_TAU = 0.05
    WINDOW_SOFTMAX_TAU = 0.05
    MAX_QUERY_WINDOWS = 6
    DEEP_POOL = 30  # fast-ranked results handed to Deep Match
    CSLS_BETA = 0.50

    def __init__(
        self,
        config: AppConfig | None = None,
        embedder: ClapEmbedder | None = None,
        timbre: TimbreEmbedder | None = None,
    ) -> None:
        self.config = config or load_config()
        self.embedder = embedder or ClapEmbedder(model_name=self.config.clap_model)
        self.timbre = timbre or TimbreEmbedder()
        self._deep = None
        self._lock = threading.Lock()
        self._snapshot: _IndexSnapshot | None = None
        self._index_busy: bool = False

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

    def _hub_sig(self) -> tuple[tuple[int, int], ...]:
        try:
            st = self.hub_mean_path.stat()
        except OSError:
            return ((0, -1),)
        return ((st.st_mtime_ns, st.st_size),)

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
        if (clap.ndim != 2 or clap.shape[0] != n_presets
                or anchor_to_preset.ndim != 1
                or anchor_to_preset.size != fingerprints.shape[0]
                or anchor_to_preset.size != timbre.shape[0]
                or np.any(anchor_to_preset < 0) or np.any(anchor_to_preset >= n_presets)):
            return "inconsistent", None

        raw_slots = raw_meta.get("anchor_slots")
        has_raw_slots = isinstance(raw_slots, list) and len(raw_slots) == anchor_to_preset.size
        # An upstream snapshot can predate any database migration. Drop Serum 1 rows
        # and their matrix entries before scoring, including the adaptive CLAP blend.
        keep = np.asarray([p.get("synth") == "serum2" for p in presets], dtype=bool)
        if not keep.all():
            anchors = keep[anchor_to_preset]
            presets = [p for p, retained in zip(presets, keep) if retained]
            clap, timbre, fingerprints = clap[keep], timbre[anchors], fingerprints[anchors]
            anchor_to_preset = (np.cumsum(keep) - 1)[anchor_to_preset[anchors]]
            if has_raw_slots:
                raw_slots = [slot for slot, retained in zip(raw_slots, anchors) if retained]
            n_presets = len(presets)
        n_grid = len(F.ANCHOR_NOTES)
        slots = np.zeros(anchor_to_preset.size, dtype=np.int64)
        slot_known = np.zeros(n_presets, dtype=bool)

        by_preset: list[list[int]] = [[] for _ in range(n_presets)]
        for idx, pidx in enumerate(anchor_to_preset.tolist()):
            if 0 <= pidx < n_presets:
                by_preset[pidx].append(idx)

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
            slot_known[pidx] = assigned_known and presets[pidx].get("source", "preset") == "preset"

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
                cand = np.load(str(self.hub_mean_path)).astype(np.float32).ravel()
                if cand.size == timbre.shape[0] and np.isfinite(cand).all() and float(np.max(np.abs(cand))) > 1e-6:
                    hub_mean, hub_mean_avg = cand, float(np.mean(cand))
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
                file_sig = tuple((st.st_mtime_ns, st.st_size) for st in stats) + self._hub_sig()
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
                        file_sig = tuple((st.st_mtime_ns, st.st_size) for st in stats) + self._hub_sig()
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
        """Count searchable items by source while preserving the old synth counters."""
        self.reload_if_needed()
        snap = self._snapshot
        entries = active_library_entries(self.config)
        counts = {"sample": 0, "preset": 0}
        for item in snap.presets if snap is not None else []:
            source = item.get("source", "preset")
            if match_library_entry(item["preset_path"], source, entries):
                counts[source] += 1
        return {"total": sum(counts.values()), "serum1": 0, "serum2": counts["preset"], **counts}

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
        if file_dur <= 0.0:
            raise InvalidAudioError("The reference audio has no frames.")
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
            # An explicit whole-file selection and an untrimmed search share a key.
            if s == 0.0 and e == file_dur and (not limit or file_dur <= limit):
                return 0.0, None
            return s, sel_dur

        return 0.0, (float(limit) if (limit and file_dur > limit) else None)

    def _timbre_scores(self, y: np.ndarray, snap: _IndexSnapshot) -> tuple[np.ndarray, np.ndarray]:
        """v3 timbre score: onset-gated query windows, CSLS hub correction, softmax over windows."""
        wins = extract_onset_gated_windows(y, sr=F.FEATURE_SR, max_windows=self.MAX_QUERY_WINDOWS)
        q_embs = self.timbre.embed_waveforms(wins, batch_size=len(wins)).astype(np.float32)
        hub_term = None
        if snap.hub_mean is not None and self.CSLS_BETA > 0.0:
            hub_term = (self.CSLS_BETA * (snap.hub_mean - snap.hub_mean_avg)).astype(np.float32)
        scores, slots = [], []
        for q in q_embs:
            raw = snap.timbre @ q
            sc, sl = self._aggregate_anchor_scores(raw if hub_term is None else raw - hub_term, snap)
            scores.append(sc)
            slots.append(sl)
        if len(scores) == 1:
            return scores[0], slots[0]
        mat = np.stack(scores, axis=0)
        ex = np.exp((mat - mat.max(axis=0, keepdims=True)) / self.WINDOW_SOFTMAX_TAU)
        t_scores = (np.sum(ex * mat, axis=0) / np.maximum(np.sum(ex, axis=0), 1e-12)).astype(np.float32)
        best_slots = np.stack(slots, axis=0)[np.argmax(mat, axis=0), np.arange(mat.shape[1])]
        return t_scores, best_slots

    def _score_all_for_snapshot(
        self,
        query_audio: Path,
        snap: _IndexSnapshot,
        offset_sec: float = 0.0,
        duration_sec: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        try:
            # Decode once at native sample rate and resample in memory for 22.05 kHz and 48 kHz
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

        t_scores, timbre_slots = self._timbre_scores(y, snap)

        q = F.query_fingerprints(y)  # [n_shifts, D]
        anchor_scores = (snap.fingerprints @ q.T).max(axis=1)
        fp_scores, best_slot = self._aggregate_anchor_scores(anchor_scores, snap)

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
        # Only pitched presets can inform the upstream pitch-dependent CLAP weight.
        # Apply the resulting weight to every candidate, including samples.
        pitched = np.asarray([p.get("source", "preset") == "preset" for p in snap.presets], dtype=bool)
        cw = self._effective_clap_weight(
            fp_scores[pitched], best_slot[pitched], snap.max_anchors, slot_known=snap.slot_known[pitched]
        )
        denom = self.TIMBRE_WEIGHT + self.FP_WEIGHT + cw
        return (self.TIMBRE_WEIGHT * t_scores + self.FP_WEIGHT * fp_scores + cw * clap_scores) / denom, timbre_slots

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
        scores, _ = self._score_all_for_snapshot(
            query_audio, snap, offset_sec=offset_sec, duration_sec=duration_sec
        )
        return scores

    def set_feedback(
        self,
        reference: Path,
        result: Path,
        source: str,
        rating: int,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> None:
        """Validate against indexed originals; never decode or hash the submitted result path."""
        if source not in {"sample", "preset"} or type(rating) is not int or rating not in {-1, 0, 1}:
            raise ValueError("Invalid feedback source or rating.")
        if not result.is_absolute():
            raise ValueError("result_path must be an absolute indexed original path.")
        snap = self._ensure_snapshot()
        cfg = self.config
        entries = active_library_entries(cfg)
        result_key = _path_key(str(result))
        for item in snap.presets if snap is not None else ():
            identity = _result_identity(item)
            if identity[:2] != (source, result_key):
                continue
            if _active_original(item, entries):
                offset, duration = self._resolve_query_window(reference, start_sec, end_sec)
                key = feedback.query_key(reference, offset, duration)
                feedback.FeedbackStore(cfg.index_dir).set(key, identity, rating)
                return
            break
        raise FeedbackResultNotFoundError("Result is not an available indexed original in an enabled library.")

    @staticmethod
    def _rank_with_feedback(
        snap: _IndexSnapshot,
        scores: np.ndarray,
        timbre_slots: np.ndarray,
        candidates: np.ndarray,
        rated: dict[int, int],
    ) -> np.ndarray:
        # For a preset use the timbre anchor closest to this query, not an average of
        # dissimilar pitches. Samples have a single anchor. Missing anchors vote zero.
        anchors = np.full(len(snap.presets), -1, dtype=np.int64)
        best = snap.anchor_slots == timbre_slots[snap.anchor_to_preset]
        anchors[snap.anchor_to_preset[best]] = np.flatnonzero(best)

        def vectors(indices: np.ndarray) -> np.ndarray:
            rows = anchors[indices]
            out = np.zeros((len(rows), snap.timbre.shape[1]), dtype=np.float32)
            out[rows >= 0] = snap.timbre[rows[rows >= 0]]
            return out

        def examples(sign: int) -> np.ndarray:
            indices = [i for i, rating in rated.items() if rating == sign][:feedback.MAX_EXAMPLES_PER_SIGN]
            return vectors(np.asarray(indices, dtype=np.int64))

        good, bad = examples(1), examples(-1)
        adjusted = scores[candidates].copy()
        for start in range(0, len(candidates), 4096):
            chunk = slice(start, start + 4096)
            adjusted[chunk] += feedback.neighborhood_adjustments(vectors(candidates[chunk]), good, bad)
        adjusted += np.asarray([
            feedback.DIRECT_BOOST if rated.get(i) == 1 else
            -feedback.DIRECT_PENALTY if rated.get(i) == -1 else 0.0 for i in candidates
        ], dtype=np.float32)
        return adjusted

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
            if i != primary_idx and (valid_set is None or i in valid_set) and _original_exists(active.presets[i])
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
            sib_synth = str(sib.get("synth", "serum2"))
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
        include_samples: bool = True,
        include_presets: bool = True,
        query_sha256: str | None = None,
        deep_match: bool = False,
    ) -> list[dict[str, Any]]:
        """Find the top matches across selected sources before truncating to Top-K.

        deep_match re-renders the preset shortlist with the notes heard in the query and re-ranks it.
        """
        k_req = int(top_k if top_k is not None else self.config.default_top_k)
        if k_req < 1 or k_req > MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K} (got {k_req}).")
        norm_filter = (synth_filter or "all").strip().lower()
        if norm_filter not in VALID_SYNTH_FILTERS:
            raise ValueError(
                f"Invalid synth filter {synth_filter!r}; expected one of: all, serum1, serum2."
            )

        if not (include_samples or include_presets) or norm_filter == "serum1":
            return []

        offset_sec, duration_sec = self._resolve_query_window(query_audio, start_sec, end_sec)
        snap = self._ensure_snapshot()
        if snap is None or len(snap.presets) == 0:
            return []

        entries = active_library_entries(self.config)
        sources = {source for source, include in (("sample", include_samples), ("preset", include_presets)) if include}
        query_path_key = _path_key(str(query_audio.resolve()))
        valid_list = []
        for i, item in enumerate(snap.presets):
            source = item.get("source", "preset")
            if source not in sources:
                continue
            matched = match_library_entry(item["preset_path"], source, entries)
            if matched is None:
                continue
            if source == "sample" and query_sha256 and query_sha256 == item.get("file_hash"):
                continue  # Multipart uploads do not carry the original local path.
            if any(_path_key(p) == query_path_key
                   for p in (item["preset_path"], item["preview_wav"])):
                continue
            if exclude_arps and source == "preset":
                # The most specific enabled root may have changed since the last export.
                rel_path = os.path.relpath(item["preset_path"], matched[1])
                if is_arp_preset({**item, "rel_path": rel_path}):
                    continue
            valid_list.append(i)
        if not valid_list:
            return []

        votes = {}
        store = feedback.FeedbackStore(self.config.index_dir)
        if store.path.is_file():
            key = feedback.query_key(query_audio, offset_sec, duration_sec, digest=query_sha256)
            try:
                votes = store.load(key)
            except sqlite3.Error:
                logging.getLogger(__name__).exception("Could not load search feedback; using baseline ranking")
        rated: dict[int, int] = {}
        if votes:
            by_identity = {_result_identity(snap.presets[i]): i for i in valid_list}
            for identity, rating in votes.items():
                i = by_identity.get(identity)
                if i is not None and _active_original(snap.presets[i], entries):
                    rated[i] = rating

        scores, timbre_slots = self._score_all_for_snapshot(
            query_audio, snap, offset_sec=offset_sec, duration_sec=duration_sec
        )
        candidates = np.asarray(valid_list, dtype=np.int64)
        adjusted = (self._rank_with_feedback(snap, scores, timbre_slots, candidates, rated)
                    if rated else scores[candidates])
        valid_set = set(valid_list)
        results: list[dict[str, Any]] = []
        seen_groups: set[int] = set()
        limit = max(k_req, self.DEEP_POOL) if deep_match else k_req
        for loc_i in np.argsort(-adjusted, kind="stable"):
            orig_i = int(candidates[loc_i])
            item = snap.presets[orig_i]
            gid = int(snap.group_ids[orig_i])
            # Check originals lazily: missing paths cannot win a group or consume a top-k slot.
            if gid in seen_groups or not _original_exists(item):
                continue
            seen_groups.add(gid)
            val = float(scores[orig_i])
            also_in, also_in_text = self._format_also_in(orig_i, gid, snap=snap, valid_set=valid_set)
            results.append(
                {
                    "rank": len(results) + 1,
                    "rating": rated.get(orig_i, 0),
                    "preset_name": item.get("preset_name", Path(item["preset_path"]).stem),
                    "synth": item.get("synth", "serum2"),
                    "source": item.get("source", "preset"),
                    "library_name": match_library_entry(
                        item["preset_path"], item.get("source", "preset"), entries
                    )[2],
                    "extension": item.get("extension", ""),
                    "score_pct": round(max(0.0, min(100.0, val * 100.0)), 1),
                    "cosine": round(val, 4),
                    "preset_path": item["preset_path"],
                    "preview_wav_path": item["preview_wav"],
                    "path": item["preset_path"],
                    "preview_path": item["preview_wav"],
                    "preview_root": int(item.get("preview_note", 60)),
                    "group_id": gid,
                    "also_in": also_in,
                    "also_in_text": also_in_text,
                }
            )
            if len(results) == limit:
                break
        if deep_match:
            results = self._deep_rerank(results, query_audio, offset_sec, duration_sec)[:k_req]
            for rank, r in enumerate(results, 1):
                r["rank"] = rank
        return results

    def _deep_rerank(
        self, results: list[dict[str, Any]], query_audio: Path, offset_sec: float, duration_sec: float | None
    ) -> list[dict[str, Any]]:
        """Reorder the preset results among their own slots; samples keep their positions."""
        slots = [i for i, r in enumerate(results) if r["source"] == "preset" and r["synth"] == "serum2"]
        if len(slots) < 2:
            return results
        from src.deep_match import DeepMatcher

        y, _ = librosa.load(str(query_audio), sr=F.FEATURE_SR, mono=True, offset=max(0.0, offset_sec), duration=duration_sec)
        if self._deep is None:
            self._deep = DeepMatcher()
        shortlist = [results[i] for i in slots]
        order = self._deep.rerank_shortlist(
            y.astype(np.float32), shortlist, np.asarray([r["cosine"] for r in shortlist], dtype=np.float32),
            self.timbre, self.config,
        )
        out = list(results)
        for slot, j in zip(slots, order):
            out[slot] = shortlist[j]
        return out
