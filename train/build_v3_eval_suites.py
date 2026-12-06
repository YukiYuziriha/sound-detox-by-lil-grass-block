"""Build Stage 0 held-out gallery and 5 new v3 evaluation suites with zero leakage.

Suites created under `data/eval/`:
- `v3_heldout_gallery`: ~360 stratified held-out (val/test) presets across core, complex_v2, new_v3
- `polyphony-heldout`: >= 160 real rendered 2/3/4-note chords (Mono vs Poly stratified)
- `loops-heldout`: >= 160 2-8 s rhythmic loops (clean + tempo-matched eval drum loops/stems)
- `pitch-offset-sweep`: ~336 single-note queries covering semitone offsets 0..6 across MIDI 24..90
- `envelope-variants`: >= 150 length/velocity/release-cut + near-identical variant pair queries
- `tweak-heldout`: >= 160 micro-tweak queries at mild (+-5-8%) and strong (+-10-15%) strengths

Run under the app venv:
    .venv\\Scripts\\python.exe -m train.build_v3_eval_suites --workers 8
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import json
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from config import PROJECT_ROOT, load_config
from src.embedder import ClapEmbedder
from src.features import ANCHOR_NOTES, FEATURE_DIM, FEATURE_SR, fingerprint, spectrogram, to_mono_feature_sr
from src.renderer import BatchHostSession, SilentRenderError, _ascii_temp_dir, postprocess_audio, write_wav
from train.drum_loops import DEFAULT_DRUM_MANIFEST_PATH, mix_stereo_at_snr, select_and_match_drum_loop
from train.micro_tweak import build_s1_micro_tweak_overrides, build_s2_micro_tweak_tree
from train.midi_utils import (
    DEFAULT_MIDI_ROOT,
    DEFAULT_MIDI_SPLIT_PATH,
    beats_to_seconds,
    cap_polyphony,
    extract_bottom_voice,
    extract_middle_block,
    extract_top_voice,
    generate_procedural_chord,
    generate_procedural_mono,
    parse_midi_beats,
    render_events,
    slice_beat_events,
    transpose_to_register,
)
from train.render_dataset import onset_align_clip
from train.split import DEFAULT_SPLITS_PATH

WORKER_PREFIX = "__V3EV_JSON__:"
ANCHOR_NOTE_SEC = 1.95
ANCHOR_TAIL_SEC = 0.25

_VARIANT_SUFFIX_RE = re.compile(
    r"^(?P<base>.+?)\s*(?:\(|\[)?\b(main|performance|perf|note\s*gate|gated|dry|wet|v\d+)\b(?:\)|\])?$",
    re.IGNORECASE,
)


def _keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _suppress_windows_crash_dialogs() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    except Exception:
        pass


def _is_mono_preset(rec: dict[str, Any]) -> bool:
    tags = {str(t).lower() for t in rec.get("s2_tags", [])}
    if "mono" in tags and "poly" not in tags:
        return True
    if "poly" in tags:
        return False
    name = str(rec.get("preset_name", "")).lower()
    if any(tok in name for tok in ("mono", "legato", "808", "sub", "reese")):
        return True
    if rec.get("is_bass", False):
        return True
    return False


def _find_heldout_near_pairs(records: list[dict[str, Any]], max_pairs: int = 16) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Find pairs of held-out presets in the same pack sharing a base name (e.g. Main vs Performance/Note Gate)."""
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        stem = str(r.get("preset_name", "")).strip()
        m = _VARIANT_SUFFIX_RE.match(stem)
        if m:
            base = re.sub(r"\s+", " ", m.group("base").strip(" -_")).lower()
            if len(base) >= 3:
                by_bucket[(r["pack_id"], base)].append(r)

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for (_pack, _base), grp in sorted(by_bucket.items()):
        if len(grp) >= 2:
            # Prefer distinct group_ids if possible, or any distinct preset_paths
            grp_sorted = sorted(grp, key=lambda x: x["preset_name"])
            pairs.append((grp_sorted[0], grp_sorted[1]))
            if len(pairs) >= max_pairs:
                break
    return pairs


def _select_gallery_presets(
    splits_data: dict[str, Any],
    seed: int,
    domain_targets: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Select ~360 stratified val/test non-arp presets + reserve candidates + near-identical pairs."""
    targets = domain_targets or {"core": 80, "complex_v2": 100, "new_v3": 180}
    rng = random.Random(seed)
    all_heldout = [
        r
        for r in splits_data["presets"].values()
        if r["split"] in ("val", "test") and not r.get("is_arp", False)
    ]

    near_pairs = _find_heldout_near_pairs(all_heldout, max_pairs=16)
    chosen_paths: set[str] = set()
    selected: list[dict[str, Any]] = []

    for a, b in near_pairs:
        for r in (a, b):
            if r["preset_path"] not in chosen_paths:
                chosen_paths.add(r["preset_path"])
                selected.append(r)

    # Fill domain targets proportionally across split (val/test) and category
    by_dom: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_heldout:
        if r["preset_path"] not in chosen_paths:
            by_dom[str(r.get("domain", "core"))].append(r)

    reserves: list[dict[str, Any]] = []
    for dom, target_n in targets.items():
        cands = by_dom.get(dom, [])
        already = sum(1 for r in selected if r.get("domain") == dom)
        need = max(0, target_n - already)
        # Stratify by (split, category)
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for r in cands:
            buckets[(r["split"], str(r.get("category", "other")))].append(r)
        for lst in buckets.values():
            rng.shuffle(lst)
        keys = sorted(buckets.keys())
        picked_dom: list[dict[str, Any]] = []
        while len(picked_dom) < need and any(buckets[k] for k in keys):
            for k in keys:
                if buckets[k] and len(picked_dom) < need:
                    picked_dom.append(buckets[k].pop())
        selected.extend(picked_dom)
        rem = [r for k in keys for r in buckets[k]]
        rng.shuffle(rem)
        reserves.extend(rem)

    rng.shuffle(reserves)
    return selected + reserves, near_pairs


def _load_s2_tree(sess: BatchHostSession, tree: dict[str, Any]) -> None:
    import serum2_preset_loader

    blob = serum2_preset_loader.convert_preset_tree(tree)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=_ascii_temp_dir()) as tf:
        tf.write(blob)
        tmp_state = tf.name
    try:
        sess._synth.load_state(tmp_state)
    finally:
        if os.path.exists(tmp_state):
            os.unlink(tmp_state)


def _postprocess_to_22k_stereo(audio: np.ndarray, sr: int) -> np.ndarray:
    proc = postprocess_audio(audio, sr)  # [2, N] at sr
    if sr != FEATURE_SR:
        import librosa

        c0 = librosa.resample(proc[0], orig_sr=sr, target_sr=FEATURE_SR)
        c1 = librosa.resample(proc[1], orig_sr=sr, target_sr=FEATURE_SR)
        proc = np.stack([c0, c1], axis=0).astype(np.float32)
    return proc.astype(np.float32)


def _worker_render_gallery(sess: BatchHostSession, req: dict[str, Any], sample_rate: int, tmp_dir: Path) -> dict[str, Any]:
    preset_path = Path(req["preset_path"])
    synth = str(req["synth"])
    fps: list[np.ndarray] = []
    clips: list[np.ndarray] = []
    used_notes: list[int] = []
    preview_proc: np.ndarray | None = None
    fallback_proc: np.ndarray | None = None
    fallback_dist = 10**9

    def _pass(settle: float = 0.0) -> None:
        nonlocal preview_proc, fallback_proc, fallback_dist
        for n in ANCHOR_NOTES:
            sess.load_preset(preset_path)
            if settle > 0.0:
                time.sleep(settle)
            raw = sess.render_note(n, ANCHOR_NOTE_SEC, ANCHOR_TAIL_SEC, 100)
            try:
                proc = postprocess_audio(raw, sample_rate)
                mono = to_mono_feature_sr(proc, sample_rate)
                clip = onset_align_clip(raw, sample_rate)
            except SilentRenderError:
                continue
            fps.append(fingerprint(spectrogram(mono)).astype(np.float16))
            clips.append(clip)
            used_notes.append(int(n))
            if n == 60:
                preview_proc = proc
            d = abs(int(n) - 60)
            if d < fallback_dist:
                fallback_dist = d
                fallback_proc = proc

    _pass(0.0)
    if not fps and synth == "serum2":
        _pass(0.2)
    if not fps:
        raise SilentRenderError(f"All anchor notes silent for {preset_path.name}")
    if preview_proc is None:
        preview_proc = fallback_proc
    assert preview_proc is not None

    fd_wav, wav_name = tempfile.mkstemp(prefix="prev_", suffix=".wav", dir=str(tmp_dir))
    os.close(fd_wav)
    write_wav(Path(wav_name), preview_proc, sample_rate)

    offsets = np.zeros(len(clips) + 1, dtype=np.int64)
    pos = 0
    for i, c in enumerate(clips):
        pos += c.size
        offsets[i + 1] = pos
    audio_flat = np.concatenate(clips).astype(np.float16)
    fp_mat = np.stack(fps).astype(np.float16)

    fd_npz, npz_name = tempfile.mkstemp(prefix="gal_", suffix=".npz", dir=str(tmp_dir))
    os.close(fd_npz)
    with open(npz_name, "wb") as f:
        np.savez(f, audio_flat=audio_flat, offsets=offsets, fingerprints=fp_mat)

    return {"ok": True, "npz_path": npz_name, "preview_wav": wav_name, "anchor_notes": used_notes}


def _worker_render_query(
    sess: BatchHostSession,
    req: dict[str, Any],
    sample_rate: int,
    eval_drum_loops: list[dict[str, Any]],
    drum_cache: dict[str, np.ndarray],
) -> dict[str, Any]:
    preset_path = Path(req["preset_path"])
    synth = str(req["synth"])
    task = str(req["task"])
    q_out = Path(req["out_path"])
    q_out.parent.mkdir(parents=True, exist_ok=True)
    extra_meta: dict[str, Any] = {}

    if task == "tweak":
        import serum2_preset_loader

        rng = np.random.default_rng(int(req["tweak_seed"]))
        lo, hi = float(req["amp_lo"]), float(req["amp_hi"])
        if synth == "serum1":
            sess.load_preset(preset_path)
            if sess._mode == "dawdreamer_vst2":
                overrides, applied, skipped = build_s1_micro_tweak_overrides(sess._synth, rng, (lo, hi))
                for k, v in overrides.items():
                    sess._synth.set_parameter(k, v)
            else:
                applied, skipped = [], ["pedalboard_vst3_unsupported"]
        else:
            _, tree = serum2_preset_loader.decode_preset_file(str(preset_path))
            mut_tree, applied, skipped = build_s2_micro_tweak_tree(tree, rng, (lo, hi))
            _load_s2_tree(sess, mut_tree)
            time.sleep(0.05)

        if not applied:
            raise RuntimeError("No tweakable knobs found")
        raw = sess.render_note(int(req["note"]), float(req["length"]), 0.35, int(req["velocity"]))
        proc = _postprocess_to_22k_stereo(raw, sample_rate)
        mono = proc.mean(axis=0)
        sf.write(str(q_out), mono, FEATURE_SR, format="MP3")
        extra_meta = {"tweaked_knobs": applied, "skipped_knobs": skipped}
    else:
        sess.load_preset(preset_path)
        if synth == "serum2":
            time.sleep(0.05)
        events = [tuple(e) for e in req["events"]]
        raw = render_events(sess, events, float(req["total_dur"]))
        proc = _postprocess_to_22k_stereo(raw, sample_rate)

        if req.get("release_cut_sec"):
            cut_n = int(float(req["release_cut_sec"]) * FEATURE_SR)
            if 0 < cut_n < proc.shape[1]:
                proc = proc[:, :cut_n].copy()
                fade = min(int(0.005 * FEATURE_SR), proc.shape[1] // 4)
                if fade > 1:
                    proc[:, -fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        if req.get("has_drums"):
            rng = np.random.default_rng(int(req["drum_seed"]))
            stem_filter = req.get("drum_stem_mode", "any")
            if stem_filter == "full":
                cands = [lp for lp in eval_drum_loops if lp["stem"].lower() == "full"] or eval_drum_loops
            elif stem_filter == "stem":
                cands = [lp for lp in eval_drum_loops if lp["stem"].lower() != "full"] or eval_drum_loops
            else:
                cands = eval_drum_loops
            d_stereo, d_info = select_and_match_drum_loop(
                cands,
                target_bpm=float(req["bpm"]) if req.get("bpm") else None,
                rng=rng,
                target_sr=FEATURE_SR,
                audio_cache=drum_cache,
            )
            mixed = mix_stereo_at_snr(proc, d_stereo, float(req["snr_db"]), rng)
            peak = float(np.max(np.abs(mixed)))
            if peak > 1e-6:
                mixed = np.clip(mixed / peak * 0.89125, -1.0, 1.0)
            mono = mixed.mean(axis=0).astype(np.float32)
            extra_meta = d_info
        else:
            mono = proc.mean(axis=0).astype(np.float32)

        if float(np.max(np.abs(mono))) < 1e-5:
            raise SilentRenderError("Query audio silent after processing")
        sf.write(str(q_out), mono, FEATURE_SR, format="MP3")

    return {"ok": True, **extra_meta}


def _worker_main(synth_kind: str, plugin_path: str, sample_rate: int, tmp_dir: str) -> int:
    _suppress_windows_crash_dialogs()
    tmp_root = Path(tmp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)
    cmd_q: queue.Queue[str | None] = queue.Queue()

    def _stdin_reader() -> None:
        try:
            for line in sys.stdin:
                cmd_q.put(line)
        except Exception:
            pass
        if os.environ.get("SERUM_FINDER_PARENT_PIPE") == "1":
            os._exit(3)
        cmd_q.put(None)

    threading.Thread(target=_stdin_reader, daemon=True).start()

    try:
        sess = BatchHostSession(synth_kind, Path(plugin_path), sample_rate=sample_rate)
        drum_manifest = json.loads(DEFAULT_DRUM_MANIFEST_PATH.read_text(encoding="utf-8"))
        eval_drum_loops: list[dict[str, Any]] = drum_manifest["eval"]
        drum_cache: dict[str, np.ndarray] = {}
        print(WORKER_PREFIX + json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(WORKER_PREFIX + json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        return 1

    while True:
        raw_line = cmd_q.get()
        if raw_line is None:
            break
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            if req["task"] == "gallery":
                res = _worker_render_gallery(sess, req, sample_rate, tmp_root)
            else:
                res = _worker_render_query(sess, req, sample_rate, eval_drum_loops, drum_cache)
            print(WORKER_PREFIX + json.dumps({"event": "result", **res}), flush=True)
        except Exception as exc:
            if req.get("out_path"):
                Path(req["out_path"]).unlink(missing_ok=True)
            print(
                WORKER_PREFIX + json.dumps({"event": "result", "ok": False, "error": f"{type(exc).__name__}: {exc}"}),
                flush=True,
            )
    return 0


class _WorkerProc:
    def __init__(self, synth_kind: str, plugin_path: Path, sample_rate: int, tmp_dir: Path) -> None:
        self.synth_kind = synth_kind
        self.plugin_path = plugin_path
        self.sample_rate = sample_rate
        self.tmp_dir = tmp_dir
        self.proc: subprocess.Popen[str] | None = None
        self.line_q: queue.Queue[str | None] = queue.Queue()
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=15)
        self._start()

    def _start(self) -> None:
        line_q: queue.Queue[str | None] = queue.Queue()
        stderr_tail: collections.deque[str] = collections.deque(maxlen=15)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "train.build_v3_eval_suites",
                "--worker",
                self.synth_kind,
                str(self.plugin_path),
                str(self.sample_rate),
                str(self.tmp_dir),
            ],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "SERUM_FINDER_PARENT_PIPE": "1"},
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.proc = proc
        self.line_q = line_q
        self.stderr_tail = stderr_tail
        assert proc.stdout is not None and proc.stderr is not None

        def _ro() -> None:
            assert proc.stdout is not None
            for ln in proc.stdout:
                line_q.put(ln)
            line_q.put(None)

        def _re() -> None:
            assert proc.stderr is not None
            for ln in proc.stderr:
                stderr_tail.append(ln.rstrip())

        threading.Thread(target=_ro, daemon=True).start()
        threading.Thread(target=_re, daemon=True).start()

        msg = self._recv(45.0)
        if not msg or msg.get("event") != "ready":
            self.close()
            raise RuntimeError(f"Worker init failed for {self.synth_kind}: {msg}; stderr={list(stderr_tail)[-3:]}")

    def _recv(self, timeout_sec: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_sec
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            try:
                raw = self.line_q.get(timeout=min(0.5, rem))
            except queue.Empty:
                continue
            if raw is None:
                return None
            s = raw.strip()
            if s.startswith(WORKER_PREFIX):
                return json.loads(s[len(WORKER_PREFIX) :])

    def run_item(self, req: dict[str, Any], timeout_sec: float = 90.0) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self._start()
        assert self.proc is not None and self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            msg = self._recv(timeout_sec)
        except Exception as exc:
            msg = None
            err = f"I/O error: {exc}"
        else:
            err = f"Worker crashed or timed out (>{timeout_sec:.0f}s)"
        if msg is None:
            detail = f": {self.stderr_tail[-1]}" if self.stderr_tail else ""
            self.close()
            return {"ok": False, "error": err + detail}
        return msg

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=3.0)
        except Exception:
            pass
        self.proc = None


def _run_parallel_jobs(
    jobs: list[dict[str, Any]],
    plugins: dict[str, Path],
    sample_rate: int,
    tmp_dir: Path,
    workers: int,
    label: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Execute render jobs across crash-isolated worker threads; return list of (job, resp) for ok items."""
    q: queue.Queue[dict[str, Any]] = queue.Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    fails = 0
    t0 = time.monotonic()

    def _thread_fn() -> None:
        nonlocal fails
        active_synth = "serum2"
        wp = _WorkerProc(active_synth, plugins[active_synth], sample_rate, tmp_dir)
        try:
            while True:
                try:
                    job = q.get_nowait()
                except queue.Empty:
                    break
                if job["synth"] != active_synth:
                    wp.close()
                    active_synth = job["synth"]
                    wp = _WorkerProc(active_synth, plugins[active_synth], sample_rate, tmp_dir)
                resp = wp.run_item(job, timeout_sec=90.0)
                with lock:
                    if resp.get("ok"):
                        results.append((job, resp))
                    else:
                        fails += 1
                    total_done = len(results) + fails
                    if total_done % 25 == 0 or total_done == len(jobs):
                        print(
                            f"  [{label}] {total_done}/{len(jobs)} (ok={len(results)}, fail={fails}, {time.monotonic() - t0:.1f}s)",
                            flush=True,
                        )
        finally:
            wp.close()

    threads = [threading.Thread(target=_thread_fn, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _register_range_for_category(cat: str) -> tuple[int, int]:
    if cat in ("bass",):
        return (24, 42)
    if cat in ("lead", "pluck", "guitar"):
        return (55, 76)
    return (45, 68)


def _save_suite_manifest_and_clap(
    out_dir: Path,
    suite_name: str,
    seed: int,
    items: list[dict[str, Any]],
    clap_embedder: ClapEmbedder,
    extra: dict[str, Any] | None = None,
) -> None:
    audio_paths = [out_dir / it["file"] for it in items]
    q_clap = clap_embedder.embed_batch(audio_paths, batch_size=16, apply_dereverb=False).astype(np.float32)
    np.savez(
        out_dir / "clap_cache.npz",
        clap_model=np.array(clap_embedder.model_name),
        files=np.array([it["file"] for it in items]),
        embeddings=q_clap,
    )
    payload = {"suite": suite_name, "seed": seed, "count": len(items), **(extra or {}), "items": items}
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved suite {suite_name}: {len(items)} queries -> {out_dir}", flush=True)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) >= 6 and sys.argv[1] == "--worker":
        return _worker_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--midi-split", type=Path, default=DEFAULT_MIDI_SPLIT_PATH)
    ap.add_argument("--drum-manifest", type=Path, default=DEFAULT_DRUM_MANIFEST_PATH)
    ap.add_argument("--eval-root", type=Path, default=PROJECT_ROOT / "data" / "eval")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=202604)
    args = ap.parse_args()

    _keep_awake(True)
    t_all = time.monotonic()
    try:
        cfg = load_config()
        plugins: dict[str, Path] = {}
        for k, p in (("serum1", cfg.serum1_plugin_path), ("serum2", cfg.serum2_plugin_path)):
            if p is None or not p.exists():
                raise FileNotFoundError(f"Configured {k} plugin not found: {p}")
            plugins[k] = p

        splits_data = json.loads(args.splits.read_text(encoding="utf-8"))
        midi_split = json.loads(args.midi_split.read_text(encoding="utf-8"))
        eval_root = args.eval_root.resolve()
        gal_dir = eval_root / "v3_heldout_gallery"
        gal_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = gal_dir / "_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # 1. Select & render ~360 stratified held-out gallery presets (+ reserve replacement on silent fail)
        domain_targets = {"core": 80, "complex_v2": 100, "new_v3": 180}
        pool_list, near_pairs = _select_gallery_presets(splits_data, seed=args.seed, domain_targets=domain_targets)
        # Render first 395 candidates (~360 target + 35 buffer for silent/crashing patches), then trim to domain targets
        gal_jobs = [
            {"task": "gallery", "preset_path": r["preset_path"], "synth": r["synth"], "rec": r}
            for r in pool_list[:410]
        ]
        print(f"Rendering held-out gallery ({len(gal_jobs)} candidates, target=360) ...", flush=True)
        gal_ok_raw = _run_parallel_jobs(gal_jobs, plugins, cfg.sample_rate, tmp_dir, args.workers, "gallery")

        # Keep near-pair members first, then fill domain targets
        near_paths = {r["preset_path"] for a, b in near_pairs for r in (a, b)}
        kept_gallery: list[tuple[dict[str, Any], dict[str, Any]]] = []
        dom_counts: dict[str, int] = {"core": 0, "complex_v2": 0, "new_v3": 0}
        extra_buffer: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for job, resp in gal_ok_raw:
            rec = job["rec"]
            dom = str(rec.get("domain", "core"))
            if rec["preset_path"] in near_paths:
                kept_gallery.append((rec, resp))
                dom_counts[dom] = dom_counts.get(dom, 0) + 1
            else:
                extra_buffer.append((rec, resp))

        for rec, resp in extra_buffer:
            dom = str(rec.get("domain", "core"))
            if dom_counts.get(dom, 0) < domain_targets.get(dom, 100):
                kept_gallery.append((rec, resp))
                dom_counts[dom] = dom_counts.get(dom, 0) + 1
            else:
                Path(resp["npz_path"]).unlink(missing_ok=True)
                Path(resp["preview_wav"]).unlink(missing_ok=True)

        print(f"Gallery ready: {len(kept_gallery)} presets {dom_counts}", flush=True)

        gallery_clips: list[np.ndarray] = []
        gallery_fps: list[np.ndarray] = []
        gallery_presets_meta: list[dict[str, Any]] = []
        anchor_to_preset: list[int] = []
        preview_wavs: list[Path] = []
        ok_paths: set[str] = set()

        for p_idx, (rec, resp) in enumerate(kept_gallery):
            with np.load(resp["npz_path"], allow_pickle=False) as d:
                flat = np.asarray(d["audio_flat"], dtype=np.float16)
                offs = np.asarray(d["offsets"], dtype=np.int64)
                fps = np.asarray(d["fingerprints"], dtype=np.float16).reshape(-1, FEATURE_DIM)
            for k in range(len(offs) - 1):
                gallery_clips.append(flat[int(offs[k]) : int(offs[k + 1])].copy())
            gallery_fps.append(fps)
            anchor_to_preset.extend([p_idx] * fps.shape[0])
            Path(resp["npz_path"]).unlink(missing_ok=True)
            preview_wavs.append(Path(resp["preview_wav"]))

            ok_paths.add(rec["preset_path"])
            gallery_presets_meta.append(
                {
                    "preset_path": rec["preset_path"],
                    "preset_name": rec["preset_name"],
                    "synth": rec["synth"],
                    "split": rec["split"],
                    "domain": rec.get("domain", "core"),
                    "pack_id": rec["pack_id"],
                    "vendor_key": rec["vendor_key"],
                    "category": rec.get("category", "other"),
                    "is_bass": bool(rec.get("is_bass", False)),
                    "is_drum": bool(rec.get("is_drum", False)),
                    "is_fx": bool(rec.get("is_fx", False)),
                    "is_mono": _is_mono_preset(rec),
                    "group_id": int(rec["group_id"]),
                    "s2_tags": rec.get("s2_tags", []),
                    "s2_version": rec.get("s2_version", ""),
                    "anchor_notes": resp["anchor_notes"],
                }
            )

        clap_embedder = ClapEmbedder(model_name=cfg.clap_model)
        gallery_clap = clap_embedder.embed_batch(preview_wavs, batch_size=16, apply_dereverb=False).astype(np.float32)

        offsets_all = np.zeros(len(gallery_clips) + 1, dtype=np.int64)
        pos = 0
        for i, c in enumerate(gallery_clips):
            pos += c.size
            offsets_all[i + 1] = pos
        with open(gal_dir / "gallery_clips.npz", "wb") as f:
            np.savez(f, audio_flat=np.concatenate(gallery_clips).astype(np.float16), offsets=offsets_all)
        np.save(gal_dir / "gallery_fp.npy", np.vstack(gallery_fps).astype(np.float16))
        np.save(gal_dir / "gallery_clap.npy", gallery_clap)
        (gal_dir / "gallery_meta.json").write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "anchor_notes": ANCHOR_NOTES,
                    "domain_counts": dom_counts,
                    "presets": gallery_presets_meta,
                    "anchor_to_preset": anchor_to_preset,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # Load eval-only MIDI files (zero train leakage)
        midi_root = Path(midi_split["midi_root"])
        eval_midi: dict[str, list[tuple[str, list[tuple[int, int, float, float]], float | None]]] = {}
        for subname, info in midi_split["subfolders"].items():
            eval_midi[subname] = []
            for finfo in info["eval"]:
                mp = midi_root / finfo["rel_path"]
                evs, fn_bpm, _ = parse_midi_beats(mp)
                if evs:
                    eval_midi[subname].append((finfo["rel_path"], evs, fn_bpm))

        rng = random.Random(args.seed + 100)
        gal_non_drum = [p for p in gallery_presets_meta if not p["is_drum"] and not p["is_fx"]]
        mono_pool = [p for p in gal_non_drum if p["is_mono"]]
        poly_pool = [p for p in gal_non_drum if not p["is_mono"]]
        rng.shuffle(mono_pool)
        rng.shuffle(poly_pool)

        all_query_jobs: list[dict[str, Any]] = []

        # --- Suite 1: polyphony-heldout (>= 160, target 180) ---
        poly_dir = eval_root / "polyphony-heldout"
        poly_dir.mkdir(parents=True, exist_ok=True)
        # Take ~60 mono + ~120 poly (balanced across domains)
        poly_targets = mono_pool[:60] + poly_pool[:120]
        if len(poly_targets) < 180:
            rem = [p for p in gal_non_drum if p not in poly_targets]
            rng.shuffle(rem)
            poly_targets.extend(rem[: 180 - len(poly_targets)])

        for qi, prec in enumerate(poly_targets):
            q_rng = random.Random(900000 + qi)
            reg = _register_range_for_category(prec["category"])
            src_choice = qi % 4
            if src_choice == 0 and eval_midi.get("chords"):
                rel_p, bevs, fn_bpm = eval_midi["chords"][qi % len(eval_midi["chords"])]
                sl = slice_beat_events(bevs, n_bars=1.0, rng=q_rng)
                sl = transpose_to_register(sl, reg[0], reg[1], q_rng)
                bpm = fn_bpm or float(q_rng.randint(95, 145))
                evs, tot_dur = beats_to_seconds(sl, bpm)
                # Keep first chord onset window (~1.8s)
                evs = [(n, v, st, min(d, 1.5)) for n, v, st, d in evs if st <= 0.45] or evs[:4]
                tot_dur = round(max(st + d for _, _, st, d in evs) + 0.4, 3)
                p_src = f"chords/{Path(rel_p).name}"
                poly_n = len({n for n, _, _, _ in evs})
                voicing = "midi"
                strummed = False
            elif src_choice == 1 and eval_midi.get("full"):
                rel_p, bevs, fn_bpm = eval_midi["full"][qi % len(eval_midi["full"])]
                mid_evs = extract_middle_block(bevs, min_voices=2, max_voices=4) if (qi % 2 == 0) else cap_polyphony(bevs, max_voices=5)
                sl = slice_beat_events(mid_evs, n_bars=1.0, rng=q_rng)
                sl = transpose_to_register(sl, reg[0], reg[1], q_rng)
                bpm = fn_bpm or float(q_rng.randint(100, 145))
                evs, _ = beats_to_seconds(sl, bpm)
                evs = [(n, v, st, min(d, 1.4)) for n, v, st, d in evs if st <= 0.5] or evs[:4]
                tot_dur = round(max(st + d for _, _, st, d in evs) + 0.4, 3)
                p_src = "full/middle" if (qi % 2 == 0) else "full/capped"
                poly_n = min(6, max(2, len({n for n, _, st, _ in evs if st <= 0.15})))
                voicing = "midi"
                strummed = False
            else:
                evs, tot_dur, pmeta = generate_procedural_chord(q_rng, register_range=reg)
                p_src = "procedural"
                poly_n = pmeta["polyphony"]
                voicing = pmeta["voicing"]
                strummed = pmeta["strummed"]

            fname = f"p{qi:04d}.mp3"
            all_query_jobs.append(
                {
                    "suite": "polyphony-heldout",
                    "task": "events",
                    "preset_path": prec["preset_path"],
                    "synth": prec["synth"],
                    "out_path": str(poly_dir / fname),
                    "events": evs,
                    "total_dur": tot_dur,
                    "meta": {
                        "file": fname,
                        "preset_path": prec["preset_path"],
                        "preset_name": prec["preset_name"],
                        "synth": prec["synth"],
                        "split": prec["split"],
                        "domain": prec["domain"],
                        "category": prec["category"],
                        "group_id": prec["group_id"],
                        "is_mono": prec["is_mono"],
                        "s2_tags": prec["s2_tags"],
                        "pattern_source": p_src,
                        "polyphony": poly_n,
                        "voicing": voicing,
                        "strummed": strummed,
                        "notes": [e[0] for e in evs],
                    },
                }
            )

        # --- Suite 2: loops-heldout (>= 160, target 180) ---
        loops_dir = eval_root / "loops-heldout"
        loops_dir.mkdir(parents=True, exist_ok=True)
        loop_targets = list(gal_non_drum)
        rng.shuffle(loop_targets)
        loop_targets = loop_targets[:180]
        proc_styles = ("offbeat", "straight_8ths", "straight_16ths", "gated", "repeated_note", "legato_glide")

        for qi, prec in enumerate(loop_targets):
            q_rng = random.Random(910000 + qi)
            cat = prec["category"]
            reg = (24, 43) if cat == "bass" else ((55, 80) if cat in ("lead", "pluck", "guitar") else (45, 75))
            bpm = float(q_rng.randint(95, 172))
            gated = False

            if cat == "bass":
                mode = qi % 3
                if mode == 0 and eval_midi.get("bass"):
                    rel_p, bevs, fn_bpm = eval_midi["bass"][qi % len(eval_midi["bass"])]
                    bpm = fn_bpm or bpm
                    sl = transpose_to_register(slice_beat_events(bevs, 2.0, q_rng), 24, 43, q_rng)
                    evs, tot_dur = beats_to_seconds(sl, bpm)
                    p_src = f"bass/{Path(rel_p).name}"
                elif mode == 1 and eval_midi.get("full"):
                    rel_p, bevs, fn_bpm = eval_midi["full"][qi % len(eval_midi["full"])]
                    bpm = fn_bpm or bpm
                    bot = extract_bottom_voice(bevs)
                    sl = transpose_to_register(slice_beat_events(bot, 2.0, q_rng), 24, 43, q_rng)
                    evs, tot_dur = beats_to_seconds(sl, bpm)
                    p_src = "full/bottom"
                else:
                    style = proc_styles[qi % len(proc_styles)]
                    gated = style == "gated"
                    evs, tot_dur, p_src = generate_procedural_mono(style, (24, 43), bpm, q_rng, n_bars=2)
            elif cat in ("lead", "pluck", "guitar"):
                mode = qi % 3
                if mode == 0 and eval_midi.get("lead"):
                    rel_p, bevs, fn_bpm = eval_midi["lead"][qi % len(eval_midi["lead"])]
                    bpm = fn_bpm or bpm
                    sl = transpose_to_register(slice_beat_events(bevs, 2.0, q_rng), 55, 78, q_rng)
                    evs, tot_dur = beats_to_seconds(sl, bpm)
                    p_src = f"lead/{Path(rel_p).name}"
                elif mode == 1 and eval_midi.get("full"):
                    rel_p, bevs, fn_bpm = eval_midi["full"][qi % len(eval_midi["full"])]
                    bpm = fn_bpm or bpm
                    top = extract_top_voice(bevs)
                    sl = transpose_to_register(slice_beat_events(top, 2.0, q_rng), 55, 78, q_rng)
                    evs, tot_dur = beats_to_seconds(sl, bpm)
                    p_src = "full/top"
                else:
                    style = proc_styles[qi % len(proc_styles)]
                    gated = style == "gated"
                    evs, tot_dur, p_src = generate_procedural_mono(style, (55, 78), bpm, q_rng, n_bars=2)
            else:
                mode = qi % 3
                if mode == 0 and eval_midi.get("chords"):
                    rel_p, bevs, fn_bpm = eval_midi["chords"][qi % len(eval_midi["chords"])]
                    bpm = fn_bpm or bpm
                    sl = transpose_to_register(slice_beat_events(bevs, 2.0, q_rng), 45, 72, q_rng)
                    evs, tot_dur = beats_to_seconds(sl, bpm)
                    p_src = f"chords/{Path(rel_p).name}"
                elif mode == 1 and eval_midi.get("full"):
                    rel_p, bevs, fn_bpm = eval_midi["full"][qi % len(eval_midi["full"])]
                    bpm = fn_bpm or bpm
                    mid = extract_middle_block(bevs, 2, 4)
                    sl = transpose_to_register(slice_beat_events(mid, 2.0, q_rng), 45, 72, q_rng)
                    evs, tot_dur = beats_to_seconds(sl, bpm)
                    p_src = "full/middle"
                else:
                    style = proc_styles[qi % len(proc_styles)]
                    gated = style == "gated"
                    evs, tot_dur, p_src = generate_procedural_mono(style, (48, 72), bpm, q_rng, n_bars=2)

            # Cap total loop duration to [2.0, 7.5] sec
            tot_dur = max(2.0, min(7.5, float(tot_dur)))
            evs = [(n, v, st, d) for n, v, st, d in evs if st < tot_dur - 0.35] or [(evs[0][0], evs[0][1], 0.0, 1.0)]

            has_drums = (qi % 2 == 1)
            drum_stem_mode = "full" if (qi % 4 == 1) else "stem"
            snr_db = [0.0, 3.0, 6.0, 10.0][(qi // 2) % 4] if has_drums else None
            fname = f"l{qi:04d}.mp3"
            all_query_jobs.append(
                {
                    "suite": "loops-heldout",
                    "task": "events",
                    "preset_path": prec["preset_path"],
                    "synth": prec["synth"],
                    "out_path": str(loops_dir / fname),
                    "events": evs,
                    "total_dur": tot_dur,
                    "has_drums": has_drums,
                    "drum_stem_mode": drum_stem_mode,
                    "snr_db": snr_db,
                    "bpm": bpm,
                    "drum_seed": 920000 + qi,
                    "meta": {
                        "file": fname,
                        "preset_path": prec["preset_path"],
                        "preset_name": prec["preset_name"],
                        "synth": prec["synth"],
                        "split": prec["split"],
                        "domain": prec["domain"],
                        "category": prec["category"],
                        "group_id": prec["group_id"],
                        "is_mono": prec["is_mono"],
                        "s2_tags": prec["s2_tags"],
                        "pattern_source": p_src,
                        "has_drums": has_drums,
                        "drum_stem_mode": drum_stem_mode if has_drums else "none",
                        "snr_db": snr_db,
                        "bpm": round(bpm, 1),
                        "gated": gated,
                    },
                }
            )

        # --- Suite 3: pitch-offset-sweep (48 presets x 7 offsets 0..6 = 336 queries across MIDI 24..90) ---
        sweep_dir = eval_root / "pitch-offset-sweep"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        # Sample 48 presets stratified across domains (12 core, 14 complex_v2, 22 new_v3)
        sweep_presets: list[dict[str, Any]] = []
        for dom, cnt in (("core", 12), ("complex_v2", 14), ("new_v3", 22)):
            cands = [p for p in gal_non_drum if p["domain"] == dom]
            rng.shuffle(cands)
            sweep_presets.extend(cands[:cnt])

        # Candidate notes per offset 0..6 from nearest anchor in ANCHOR_NOTES (within MIDI 24..90)
        notes_by_offset: dict[int, list[int]] = collections.defaultdict(list)
        for mnote in range(24, 91):
            dist = min(abs(mnote - a) for a in ANCHOR_NOTES)
            if 0 <= dist <= 6:
                notes_by_offset[dist].append(mnote)

        qi_sw = 0
        for pi, prec in enumerate(sweep_presets):
            for off in range(7):
                cands_n = notes_by_offset[off]
                # Rotate across register bands for 0..3; 4..6 naturally sit at 82..84 (upper octave)
                mnote = cands_n[(pi + off) % len(cands_n)]
                nearest_a = min(ANCHOR_NOTES, key=lambda a: abs(mnote - a))
                reg_band = "low" if mnote <= 42 else ("mid" if mnote <= 66 else "high")
                fname = f"s{qi_sw:04d}_off{off}.mp3"
                qi_sw += 1
                all_query_jobs.append(
                    {
                        "suite": "pitch-offset-sweep",
                        "task": "events",
                        "preset_path": prec["preset_path"],
                        "synth": prec["synth"],
                        "out_path": str(sweep_dir / fname),
                        "events": [(mnote, 100, 0.0, 1.0)],
                        "total_dur": 1.35,
                        "meta": {
                            "file": fname,
                            "preset_path": prec["preset_path"],
                            "preset_name": prec["preset_name"],
                            "synth": prec["synth"],
                            "split": prec["split"],
                            "domain": prec["domain"],
                            "category": prec["category"],
                            "group_id": prec["group_id"],
                            "s2_tags": prec["s2_tags"],
                            "note": mnote,
                            "nearest_anchor": nearest_a,
                            "semitone_offset": off,
                            "register_band": reg_band,
                        },
                    }
                )

        # --- Suite 4: envelope-variants (>= 150 queries, incl. near_pair) ---
        env_dir = eval_root / "envelope-variants"
        env_dir.mkdir(parents=True, exist_ok=True)
        env_pool = list(gal_non_drum)
        rng.shuffle(env_pool)
        env_variants = ["len_0.15s", "len_0.35s", "len_1.2s", "vel_50", "vel_127", "release_cut"]
        qi_env = 0
        for prec in env_pool[:150]:
            vtype = env_variants[qi_env % len(env_variants)]
            q_rng = random.Random(930000 + qi_env)
            reg = _register_range_for_category(prec["category"])
            note = q_rng.randint(reg[0], reg[1])
            vel = 50 if vtype == "vel_50" else (127 if vtype == "vel_127" else q_rng.randint(80, 115))
            dur = 0.15 if vtype == "len_0.15s" else (0.35 if vtype == "len_0.35s" else (1.20 if vtype == "len_1.2s" else 0.90))
            rel_cut = 0.32 if vtype == "release_cut" else None
            tot_dur = round(dur + (0.10 if vtype == "release_cut" else 0.35), 3)
            fname = f"e{qi_env:04d}_{vtype}.mp3"
            qi_env += 1
            all_query_jobs.append(
                {
                    "suite": "envelope-variants",
                    "task": "events",
                    "preset_path": prec["preset_path"],
                    "synth": prec["synth"],
                    "out_path": str(env_dir / fname),
                    "events": [(note, vel, 0.0, dur)],
                    "total_dur": tot_dur,
                    "release_cut_sec": rel_cut,
                    "meta": {
                        "file": fname,
                        "preset_path": prec["preset_path"],
                        "preset_name": prec["preset_name"],
                        "synth": prec["synth"],
                        "split": prec["split"],
                        "domain": prec["domain"],
                        "category": prec["category"],
                        "group_id": prec["group_id"],
                        "s2_tags": prec["s2_tags"],
                        "variant_type": vtype,
                        "is_near_pair": False,
                        "note": note,
                        "velocity": vel,
                        "length": dur,
                    },
                }
            )
        # Add near-identical pair queries (both members rendered at a non-anchor note)
        for a, b in near_pairs:
            if a["preset_path"] not in ok_paths or b["preset_path"] not in ok_paths:
                continue
            for src_r, partner_r in ((a, b), (b, a)):
                q_rng = random.Random(935000 + qi_env)
                note = q_rng.randint(36, 72)
                fname = f"e{qi_env:04d}_near_pair.mp3"
                qi_env += 1
                all_query_jobs.append(
                    {
                        "suite": "envelope-variants",
                        "task": "events",
                        "preset_path": src_r["preset_path"],
                        "synth": src_r["synth"],
                        "out_path": str(env_dir / fname),
                        "events": [(note, 100, 0.0, 1.0)],
                        "total_dur": 1.35,
                        "meta": {
                            "file": fname,
                            "preset_path": src_r["preset_path"],
                            "preset_name": src_r["preset_name"],
                            "synth": src_r["synth"],
                            "split": src_r["split"],
                            "domain": src_r.get("domain", "core"),
                            "category": src_r.get("category", "other"),
                            "group_id": int(src_r["group_id"]),
                            "s2_tags": src_r.get("s2_tags", []),
                            "variant_type": "near_pair",
                            "is_near_pair": True,
                            "pair_partner_path": partner_r["preset_path"],
                            "pair_partner_group_id": int(partner_r["group_id"]),
                            "note": note,
                        },
                    }
                )

        # --- Suite 5: tweak-heldout (85 presets x 2 strengths = 170 queries) ---
        tweak_dir = eval_root / "tweak-heldout"
        tweak_dir.mkdir(parents=True, exist_ok=True)
        # Prefer presets from S1/S2 balanced
        tw_s1 = [p for p in gal_non_drum if p["synth"] == "serum1"]
        tw_s2 = [p for p in gal_non_drum if p["synth"] == "serum2"]
        rng.shuffle(tw_s1)
        rng.shuffle(tw_s2)
        tw_presets = tw_s1[:25] + tw_s2[:65]
        if len(tw_presets) < 85:
            rem = [p for p in gal_non_drum if p not in tw_presets]
            tw_presets.extend(rem[: 85 - len(tw_presets)])
        tw_presets = tw_presets[:85]

        qi_tw = 0
        for pi, prec in enumerate(tw_presets):
            q_rng = random.Random(940000 + pi)
            reg = _register_range_for_category(prec["category"])
            note = q_rng.randint(reg[0], reg[1])
            while note in ANCHOR_NOTES:
                note = q_rng.randint(reg[0], reg[1])
            for level, amp_lo, amp_hi in (("mild", 0.05, 0.08), ("strong", 0.10, 0.15)):
                fname = f"t{qi_tw:04d}_{level}.mp3"
                qi_tw += 1
                all_query_jobs.append(
                    {
                        "suite": "tweak-heldout",
                        "task": "tweak",
                        "preset_path": prec["preset_path"],
                        "synth": prec["synth"],
                        "out_path": str(tweak_dir / fname),
                        "note": note,
                        "length": 1.1,
                        "velocity": 100,
                        "amp_lo": amp_lo,
                        "amp_hi": amp_hi,
                        "tweak_seed": 950000 + qi_tw,
                        "meta": {
                            "file": fname,
                            "preset_path": prec["preset_path"],
                            "preset_name": prec["preset_name"],
                            "synth": prec["synth"],
                            "split": prec["split"],
                            "domain": prec["domain"],
                            "category": prec["category"],
                            "group_id": prec["group_id"],
                            "s2_tags": prec["s2_tags"],
                            "tweak_level": level,
                            "amp_range": [amp_lo, amp_hi],
                            "note": note,
                        },
                    }
                )

        print(f"Rendering {len(all_query_jobs)} total query items across 5 new eval suites ...", flush=True)
        q_ok = _run_parallel_jobs(all_query_jobs, plugins, cfg.sample_rate, eval_root / "_tmp_q", args.workers, "queries")
        shutil.rmtree(eval_root / "_tmp_q", ignore_errors=True)

        by_suite: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for job, resp in q_ok:
            item = dict(job["meta"])
            for k in ("tweaked_knobs", "skipped_knobs", "loop_file", "genre", "stem", "loop_bpm", "stretch_rate"):
                if k in resp:
                    item[k] = resp[k]
            by_suite[job["suite"]].append(item)

        suite_dirs = {
            "polyphony-heldout": poly_dir,
            "loops-heldout": loops_dir,
            "pitch-offset-sweep": sweep_dir,
            "envelope-variants": env_dir,
            "tweak-heldout": tweak_dir,
        }
        for sname, sdir in suite_dirs.items():
            _save_suite_manifest_and_clap(sdir, sname, args.seed, by_suite[sname], clap_embedder)

        print(f"All 5 Stage 0 eval suites completed in {time.monotonic() - t_all:.1f}s")
        return 0
    finally:
        _keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())
