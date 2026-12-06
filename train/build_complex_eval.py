"""Build the Stage 0 held-out complex evaluation suite (gallery + clean & realistic queries).

Run under the app venv (which owns dawdreamer, serum2_preset_loader, and CLAP):
    .venv\\Scripts\\python.exe -m train.build_complex_eval --workers 8 --out data/eval/complex-heldout-200
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import random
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
from src.renderer import BatchHostSession, SilentRenderError, postprocess_audio, write_wav
from train.build_realistic_eval import _apply_fx_and_context, _make_events, _render_events
from train.drums import load_or_build_drum_bank
from train.render_dataset import onset_align_clip
from train.split import DEFAULT_SPLITS_PATH

WORKER_PREFIX = "__CE_JSON__:"
ANCHOR_NOTE_SEC = 1.95
ANCHOR_TAIL_SEC = 0.25
QUERY_NOTES = [n for n in range(ANCHOR_NOTES[0], ANCHOR_NOTES[-1] + 1) if n not in ANCHOR_NOTES]
BASS_LOW_NOTES = [n for n in range(21, 40) if n not in ANCHOR_NOTES]


def _suppress_windows_crash_dialogs() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
    except Exception:
        pass


def _render_gallery_and_query(
    sess: BatchHostSession,
    req: dict[str, Any],
    sample_rate: int,
    drum_loops: np.ndarray,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Render 10-anchor gallery clips/fingerprints/preview + 1 query MP3 for a single preset."""
    preset_path = Path(req["preset_path"])
    synth = str(req["synth"])

    fps: list[np.ndarray] = []
    clips: list[np.ndarray] = []
    used_notes: list[int] = []
    preview_proc: np.ndarray | None = None
    fallback_proc: np.ndarray | None = None
    fallback_dist = 10**9

    def _gallery_pass(settle_sec: float = 0.0) -> None:
        nonlocal preview_proc, fallback_proc, fallback_dist
        for n in ANCHOR_NOTES:
            sess.load_preset(preset_path)
            if settle_sec > 0.0:
                time.sleep(settle_sec)
            raw = sess.render_note(n, ANCHOR_NOTE_SEC, ANCHOR_TAIL_SEC, 100)
            try:
                proc = postprocess_audio(raw, sample_rate)
            except SilentRenderError:
                continue
            mono = to_mono_feature_sr(proc, sample_rate)
            try:
                clip = onset_align_clip(raw, sample_rate)
            except SilentRenderError:
                continue
            fp = fingerprint(spectrogram(mono)).astype(np.float16)
            fps.append(fp)
            clips.append(clip)
            used_notes.append(int(n))
            if n == 60:
                preview_proc = proc
            dist = abs(int(n) - 60)
            if dist < fallback_dist:
                fallback_dist = dist
                fallback_proc = proc

    _gallery_pass(settle_sec=0.0)
    if not fps and synth == "serum2":
        _gallery_pass(settle_sec=0.2)
    if not fps:
        raise SilentRenderError(f"All anchor notes silent for {preset_path.name}")

    if preview_proc is None:
        preview_proc = fallback_proc
    assert preview_proc is not None

    # Render the query MP3 (clean or realistic FX)
    q_mode = str(req["query_mode"])
    q_path = Path(req["query_out_path"])
    q_path.parent.mkdir(parents=True, exist_ok=True)
    sess.load_preset(preset_path)
    if synth == "serum2":
        time.sleep(0.05)

    if q_mode == "clean":
        q_note = int(req["note"])
        q_len = float(req["length"])
        q_vel = int(req["velocity"])
        q_raw = sess.render_note(q_note, q_len, 0.4, q_vel)
        q_proc = postprocess_audio(q_raw, sample_rate)
        sf.write(str(q_path), q_proc.T, sample_rate, format="MP3")
    else:
        events = [tuple(e) for e in req["events"]]
        q_raw = _render_events(sess, events, float(req["total_dur"]))
        np_rng = np.random.default_rng(int(req["item_seed"]))
        q_y = _apply_fx_and_context(
            q_raw,
            sample_rate,
            str(req["context_type"]),
            req.get("snr_db"),
            drum_loops,
            np_rng,
        )
        sf.write(str(q_path), q_y, FEATURE_SR, format="MP3")

    # Write temporary preview WAV for CLAP and temporary NPZ for gallery clips/fps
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

    return {
        "ok": True,
        "npz_path": npz_name,
        "preview_wav": wav_name,
        "anchor_notes": used_notes,
    }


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
        drum_loops = load_or_build_drum_bank()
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
            res = _render_gallery_and_query(sess, req, sample_rate, drum_loops, tmp_root)
            print(WORKER_PREFIX + json.dumps({"event": "result", **res}), flush=True)
        except Exception as exc:
            q_out = Path(req["query_out_path"])
            if q_out.exists():
                q_out.unlink(missing_ok=True)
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
                "train.build_complex_eval",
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


def _stratified_order(records: list[dict[str, Any]], target_n: int, rng: random.Random) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select target_n stratified proportionally across pack_id, returning (primary, reserve)."""
    by_pack: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_pack[r["pack_id"]].append(r)
    for lst in by_pack.values():
        rng.shuffle(lst)

    total = len(records)
    packs = sorted(by_pack.keys())
    raw_quotas = {p: len(by_pack[p]) * target_n / total for p in packs}
    quotas = {p: min(len(by_pack[p]), max(1, int(raw_quotas[p]))) for p in packs}

    while sum(quotas.values()) > target_n:
        # Trim pack with largest excess over raw_quota
        cand = max((p for p in packs if quotas[p] > 1), key=lambda p: quotas[p] - raw_quotas[p])
        quotas[cand] -= 1
    while sum(quotas.values()) < target_n:
        cand = max((p for p in packs if quotas[p] < len(by_pack[p])), key=lambda p: raw_quotas[p] - quotas[p])
        quotas[cand] += 1

    primary: list[dict[str, Any]] = []
    reserve: list[dict[str, Any]] = []
    for p in packs:
        q = quotas[p]
        primary.extend(by_pack[p][:q])
        reserve.extend(by_pack[p][q:])
    rng.shuffle(primary)
    rng.shuffle(reserve)
    return primary, reserve


def _assign_query_spec(rec: dict[str, Any], q_idx: int, is_realistic: bool, ct_hint: str, rng: random.Random) -> dict[str, Any]:
    if not is_realistic:
        if rec.get("is_bass") and rng.random() < 0.50:
            note = rng.choice(BASS_LOW_NOTES)
            ct = "clean_bass_low"
        else:
            note = rng.choice(QUERY_NOTES)
            ct = "clean_bass_low" if (rec.get("is_bass") and note <= 45) else "clean"
        length = round(rng.uniform(0.5, 1.8), 2)
        vel = rng.randint(70, 127)
        return {
            "query_mode": "clean",
            "context_type": ct,
            "note": note,
            "length": length,
            "velocity": vel,
            "notes": [note],
            "snr_db": None,
        }

    root_note = rng.randint(28, 76)
    vel = rng.randint(70, 127)
    events, total_dur = _make_events(ct_hint, root_note, vel, rng)
    snr_db = rng.choice([3.0, 6.0, 10.0]) if ct_hint == "drum_mix" else None
    return {
        "query_mode": "realistic",
        "context_type": ct_hint,
        "events": events,
        "total_dur": total_dur,
        "notes": [e[0] for e in events],
        "velocity": vel,
        "snr_db": snr_db,
        "item_seed": 202600 + q_idx,
    }


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) >= 6 and sys.argv[1] == "--worker":
        return _worker_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "eval" / "complex-heldout-200")
    ap.add_argument("--n-per-split", type=int, default=100, help="Target presets per held-out split (val + test).")
    ap.add_argument("--realistic-frac", type=float, default=0.30, help="Fraction of realistic/FX queries per split.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = load_config()
    load_or_build_drum_bank()
    plugins = {"serum1": cfg.serum1_plugin_path, "serum2": cfg.serum2_plugin_path}
    for k, p in plugins.items():
        if p is None or not p.exists():
            raise FileNotFoundError(f"Configured {k} plugin not found: {p}")

    splits_data = json.loads(args.splits.read_text(encoding="utf-8"))
    candidates_by_split: dict[str, list[dict[str, Any]]] = {"val": [], "test": []}
    for rec in splits_data["presets"].values():
        if rec.get("domain") in ("complex_v2", "complex_new") and rec.get("split") in ("val", "test") and not rec.get("is_arp", False):
            candidates_by_split[rec["split"]].append(rec)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    pools: dict[str, collections.deque[dict[str, Any]]] = {}
    for sp in ("val", "test"):
        primary, reserve = _stratified_order(candidates_by_split[sp], args.n_per_split, rng)
        pools[sp] = collections.deque(primary + reserve)
        print(f"Split {sp}: {len(candidates_by_split[sp])} non-arp complex candidates -> target {args.n_per_split}")

    # Assign balanced realistic slots (30% of n_per_split across 4 context types) per split
    realistic_types = ["melody", "chord", "drum_mix", "cut_tail"]
    n_real_per_split = int(round(args.n_per_split * args.realistic_frac))
    slot_specs: dict[str, list[tuple[bool, str]]] = {}
    for sp in ("val", "test"):
        slots: list[tuple[bool, str]] = []
        for i in range(args.n_per_split):
            if i < n_real_per_split:
                slots.append((True, realistic_types[i % len(realistic_types)]))
            else:
                slots.append((False, "clean"))
        rng.shuffle(slots)
        slot_specs[sp] = slots

    # Dispatch render jobs across worker threads, refilling from reserve on silent/failed presets.
    pool_lock = threading.Lock()
    done_by_split: dict[str, list[dict[str, Any]]] = {"val": [], "test": []}
    failed_count = {"val": 0, "test": 0}
    slot_cursors = {"val": 0, "test": 0}
    seq_counter = 0

    def _next_job(preferred_synth: str | None = None) -> tuple[str, dict[str, Any], tuple[bool, str], int] | None:
        with pool_lock:
            for sp in ("val", "test"):
                if len(done_by_split[sp]) >= args.n_per_split:
                    continue
                if not pools[sp]:
                    continue
                # Try matching preferred_synth first to avoid restarting a worker unnecessarily
                chosen_idx = None
                if preferred_synth is not None:
                    for i, cand in enumerate(pools[sp]):
                        if cand["synth"] == preferred_synth:
                            chosen_idx = i
                            break
                if chosen_idx is None:
                    chosen_idx = 0
                cand = pools[sp][chosen_idx]
                del pools[sp][chosen_idx]
                s_idx = slot_cursors[sp] % len(slot_specs[sp])
                slot_cursors[sp] += 1
                nonlocal seq_counter
                job_seq = seq_counter
                seq_counter += 1
                return sp, cand, slot_specs[sp][s_idx], job_seq
            return None

    t0 = time.monotonic()

    def _worker_thread(worker_idx: int) -> None:
        # Start with serum2 (vast majority of held-out complex presets)
        active_synth = "serum2"
        wp = _WorkerProc(active_synth, plugins[active_synth], cfg.sample_rate, tmp_dir)  # type: ignore[arg-type]
        try:
            while True:
                picked = _next_job(preferred_synth=active_synth)
                if picked is None:
                    break
                sp, rec, (is_real, ct_hint), job_seq = picked
                with pool_lock:
                    if len(done_by_split[sp]) >= args.n_per_split:
                        continue

                if rec["synth"] != active_synth:
                    wp.close()
                    active_synth = rec["synth"]
                    wp = _WorkerProc(active_synth, plugins[active_synth], cfg.sample_rate, tmp_dir)  # type: ignore[arg-type]

                q_rng = random.Random(args.seed * 10000 + job_seq)
                q_spec = _assign_query_spec(rec, job_seq, is_real, ct_hint, q_rng)
                q_fname = f"c{job_seq:04d}_{sp}_{q_spec['context_type']}.mp3"
                q_out = out_dir / q_fname

                req = {
                    "preset_path": rec["preset_path"],
                    "synth": rec["synth"],
                    "query_out_path": str(q_out),
                    **q_spec,
                }
                resp = wp.run_item(req, timeout_sec=90.0)
                if not resp.get("ok"):
                    with pool_lock:
                        failed_count[sp] += 1
                    continue

                with pool_lock:
                    if len(done_by_split[sp]) >= args.n_per_split:
                        # Clean up surplus artifacts
                        Path(resp["npz_path"]).unlink(missing_ok=True)
                        Path(resp["preview_wav"]).unlink(missing_ok=True)
                        q_out.unlink(missing_ok=True)
                        continue
                    done_by_split[sp].append(
                        {
                            "rec": rec,
                            "q_fname": q_fname,
                            "q_spec": q_spec,
                            "npz_path": resp["npz_path"],
                            "preview_wav": resp["preview_wav"],
                            "anchor_notes": resp["anchor_notes"],
                        }
                    )
                    n_done = len(done_by_split["val"]) + len(done_by_split["test"])
                    if n_done % 20 == 0:
                        print(
                            f"  rendered {n_done}/{args.n_per_split * 2} "
                            f"(val={len(done_by_split['val'])}, test={len(done_by_split['test'])}, "
                            f"fails={failed_count['val'] + failed_count['test']}, {time.monotonic() - t0:.1f}s)",
                            flush=True,
                        )
        finally:
            wp.close()

    threads = [threading.Thread(target=_worker_thread, args=(i,), daemon=True) for i in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    all_done = done_by_split["val"] + done_by_split["test"]
    if len(done_by_split["val"]) < args.n_per_split or len(done_by_split["test"]) < args.n_per_split:
        raise RuntimeError(
            f"Could not reach target counts: val={len(done_by_split['val'])}, test={len(done_by_split['test'])}"
        )

    # Assemble gallery arrays + compute CLAP embeddings once
    print(f"Assembling gallery & computing CLAP embeddings for {len(all_done)} presets ...", flush=True)
    gallery_clips: list[np.ndarray] = []
    gallery_fps: list[np.ndarray] = []
    gallery_presets_meta: list[dict[str, Any]] = []
    anchor_to_preset: list[int] = []
    preview_wavs: list[Path] = []
    query_items: list[dict[str, Any]] = []

    for p_idx, item in enumerate(all_done):
        rec = item["rec"]
        with np.load(item["npz_path"], allow_pickle=False) as d:
            flat = np.asarray(d["audio_flat"], dtype=np.float16)
            offs = np.asarray(d["offsets"], dtype=np.int64)
            fps = np.asarray(d["fingerprints"], dtype=np.float16).reshape(-1, FEATURE_DIM)
        for k in range(len(offs) - 1):
            gallery_clips.append(flat[int(offs[k]) : int(offs[k + 1])].copy())
        gallery_fps.append(fps)
        anchor_to_preset.extend([p_idx] * fps.shape[0])
        Path(item["npz_path"]).unlink(missing_ok=True)

        preview_wavs.append(Path(item["preview_wav"]))
        gallery_presets_meta.append(
            {
                "preset_path": rec["preset_path"],
                "preset_name": rec["preset_name"],
                "synth": rec["synth"],
                "split": rec["split"],
                "domain": rec["domain"],
                "pack_id": rec["pack_id"],
                "vendor_key": rec["vendor_key"],
                "is_bass": bool(rec.get("is_bass", False)),
                "is_drum": bool(rec.get("is_drum", False)),
                "is_fx": bool(rec.get("is_fx", False)),
                "group_id": int(rec["group_id"]),
                "s2_tags": rec.get("s2_tags", []),
                "s2_version": rec.get("s2_version", ""),
                "anchor_notes": item["anchor_notes"],
            }
        )
        qs = item["q_spec"]
        query_items.append(
            {
                "file": item["q_fname"],
                "preset_path": rec["preset_path"],
                "preset_name": rec["preset_name"],
                "synth": rec["synth"],
                "split": rec["split"],
                "pack_id": rec["pack_id"],
                "is_bass": bool(rec.get("is_bass", False)),
                "s2_tags": rec.get("s2_tags", []),
                "context_type": qs["context_type"],
                "query_mode": qs["query_mode"],
                "snr_db": qs.get("snr_db"),
                "notes": qs["notes"],
                "note": qs["notes"][0],
                "length": qs.get("length"),
                "velocity": qs["velocity"],
            }
        )

    clap_embedder = ClapEmbedder(model_name=cfg.clap_model)
    gallery_clap = clap_embedder.embed_batch(preview_wavs, batch_size=16, apply_dereverb=False).astype(np.float32)
    query_clap = clap_embedder.embed_batch([out_dir / qi["file"] for qi in query_items], batch_size=16, apply_dereverb=False).astype(np.float32)

    offsets_all = np.zeros(len(gallery_clips) + 1, dtype=np.int64)
    pos = 0
    for i, c in enumerate(gallery_clips):
        pos += c.size
        offsets_all[i + 1] = pos
    audio_flat_all = np.concatenate(gallery_clips).astype(np.float16)
    fp_mat_all = np.vstack(gallery_fps).astype(np.float16)

    with open(out_dir / "gallery_clips.npz", "wb") as f:
        np.savez(f, audio_flat=audio_flat_all, offsets=offsets_all)
    np.save(out_dir / "gallery_fp.npy", fp_mat_all)
    np.save(out_dir / "gallery_clap.npy", gallery_clap)
    (out_dir / "gallery_meta.json").write_text(
        json.dumps(
            {
                "anchor_notes": ANCHOR_NOTES,
                "presets": gallery_presets_meta,
                "anchor_to_preset": anchor_to_preset,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    np.savez(
        out_dir / "clap_cache.npz",
        clap_model=np.array(cfg.clap_model),
        files=np.array([qi["file"] for qi in query_items]),
        embeddings=query_clap,
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "mode": "complex_heldout",
                "n_val": len(done_by_split["val"]),
                "n_test": len(done_by_split["test"]),
                "failed_candidates": failed_count,
                "items": query_items,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"Saved complex held-out suite to {out_dir} in {time.monotonic() - t0:.1f}s "
        f"(presets={len(gallery_presets_meta)}, anchors={fp_mat_all.shape[0]}, fails={failed_count})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
