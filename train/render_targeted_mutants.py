"""Targeted rare-category & iBenji bass mutant renderer for Stage 3 pilot P0b(b).

Strictly train-seeded (zero val/test leakage), writes into `shard_mut_*.npz/.json`
inside the target dataset directory, and enforces a >=0.99 all-anchor fingerprint
distinctness guard against the parent preset.

Run under the app venv:
    .venv\\Scripts\\python.exe -u -m train.render_targeted_mutants --out data/train/dataset_v3
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import PROJECT_ROOT, load_config
from src.duplicates import FINGERPRINT_DUP_THRESHOLD
from src.features import FEATURE_SR, fingerprint, spectrogram
from src.renderer import BatchHostSession, SilentRenderError
from train.midi_utils import DEFAULT_MIDI_SPLIT_PATH, render_events
from train.render_dataset import (
    MAX_CLIP_SEC,
    MIN_VIEWS_PER_PRESET,
    TAIL_SEC,
    _build_s1_mutation_overrides,
    _disable_s2_clips_in_tree,
    _is_mono_record,
    _keep_awake,
    _load_s2_blob,
    _load_train_midi_bank,
    _mutate_s2_tree,
    _suppress_windows_crash_dialogs,
    onset_align_stereo_clip,
    sample_views_v3,
    scan_existing_shards,
    write_shard,
)
from train.split import DEFAULT_SPLITS_PATH

WORKER_PREFIX = "__TMUT_JSON__:"
GUARD_NOTES = (36, 48, 60, 72)


def _select_targeted_bases(
    splits_path: Path,
    n_rare: int,
    n_ibenji: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Select strictly train-split non-arp base presets for rare categories/tags and iBenji basses."""
    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    all_train = [
        r
        for r in splits_data["presets"].values()
        if r["split"] == "train" and not r.get("is_arp", False)
    ]
    for r in all_train:
        assert r["split"] == "train"

    rng = random.Random(seed)
    rare_cats = {"guitar", "vox", "brass", "keys", "chords"}
    rare_s2_tags = {"Granular", "Spectral", "Sample", "Multisample"}

    rare_pool = [
        r
        for r in all_train
        if r.get("category") in rare_cats or bool(set(r.get("s2_tags", [])) & rare_s2_tags)
    ]
    ibenji_pool = [
        r
        for r in all_train
        if r.get("domain") in ("complex_v2", "complex_new") and r.get("is_bass", False)
    ]
    if not rare_pool and n_rare > 0:
        raise RuntimeError("No train rare-category/S2-tag presets found.")
    if not ibenji_pool and n_ibenji > 0:
        raise RuntimeError("No train complex_v2 bass presets found.")

    specs: list[dict[str, Any]] = []
    # Balance rare_pool across category/tag buckets
    rare_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rare_pool:
        cat = str(r.get("category", "other"))
        if cat in rare_cats:
            rare_buckets[cat].append(r)
        else:
            tags = sorted(set(r.get("s2_tags", [])) & rare_s2_tags)
            rare_buckets[tags[0] if tags else "rare_tag"].append(r)
    for lst in rare_buckets.values():
        rng.shuffle(lst)
    b_keys = sorted(rare_buckets.keys())
    cursors = {k: 0 for k in b_keys}

    for i in range(n_rare):
        k = b_keys[i % len(b_keys)]
        lst = rare_buckets[k]
        base = lst[cursors[k] % len(lst)]
        cursors[k] += 1
        specs.append({"base": base, "mut_group": "rare_cat", "bucket": k, "idx": i})

    rng.shuffle(ibenji_pool)
    for i in range(n_ibenji):
        base = ibenji_pool[i % len(ibenji_pool)]
        specs.append({"base": base, "mut_group": "ibenji_bass", "bucket": "ibenji_bass", "idx": i})

    return specs


def _worker_main(synth_kind: str, plugin_path: str, sample_rate: int, tmp_dir: str, dup_thresh: float) -> int:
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
        safe_s1_indices: list[int] = []
        if synth_kind == "serum1" and sess._mode == "dawdreamer_vst2":
            desc = sess._synth.get_plugin_parameters_description()
            safe_s1_indices = [
                int(d["index"])
                for d in desc
                if not d.get("isBoolean", False)
                and not d.get("isDiscrete", False)
                and not d["name"].startswith("Mod")
                and not d["name"].startswith("LFO Bus")
                and int(d["index"]) not in {0, 3, 4, 10, 16, 17, 23, 28, 44, 80, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 170, 171, 178, 179, 212, 213, 214, 215, 216, 227, 315}
            ]
        print(WORKER_PREFIX + json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(WORKER_PREFIX + json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        return 1

    parent_fp_cache: dict[str, dict[int, np.ndarray]] = {}

    while True:
        raw_line = cmd_q.get()
        if raw_line is None:
            break
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        preset_id = str(req["preset_id"])
        base_path = Path(req["base_preset_path"])
        patch_seed = int(req["patch_seed"])
        np_rng = np.random.default_rng(patch_seed)

        try:
            s1_overrides: dict[int, float] | None = None
            s2_blob: bytes | None = None
            parent_s2_blob: bytes | None = None

            if synth_kind == "serum1":
                sess.load_preset(base_path)
                s1_overrides = _build_s1_mutation_overrides(sess, safe_s1_indices, np_rng, frac_range=(0.20, 0.35))
            else:
                import serum2_preset_loader

                _, tree = serum2_preset_loader.decode_preset_file(str(base_path))
                tree = _disable_s2_clips_in_tree(tree)
                parent_s2_blob = serum2_preset_loader.convert_preset_tree(tree)
                mut_tree = _mutate_s2_tree(tree, np_rng, frac_range=(0.20, 0.35))
                s2_blob = serum2_preset_loader.convert_preset_tree(mut_tree)

            # Distinctness guard: check 4 anchor fingerprints against parent preset
            p_fps = parent_fp_cache.get(str(base_path))
            if p_fps is None:
                p_fps = {}
                for gn in GUARD_NOTES:
                    if synth_kind == "serum1":
                        sess.load_preset(base_path)
                    else:
                        assert parent_s2_blob is not None
                        _load_s2_blob(sess, parent_s2_blob, tmp_root)
                    try:
                        raw_p = sess.render_note(gn, 0.7, 0.1, 100)
                        mid_p, _ = onset_align_stereo_clip(raw_p, sample_rate, max_sec=1.0)
                        p_fps[gn] = fingerprint(spectrogram(mid_p.astype(np.float32)))
                    except SilentRenderError:
                        continue
                parent_fp_cache[str(base_path)] = p_fps

            mut_sims: list[float] = []
            for gn, p_fp in p_fps.items():
                if synth_kind == "serum1":
                    assert s1_overrides is not None
                    sess.load_preset(base_path)
                    for k, val in s1_overrides.items():
                        sess._synth.set_parameter(k, val)
                else:
                    assert s2_blob is not None
                    _load_s2_blob(sess, s2_blob, tmp_root)
                try:
                    raw_m = sess.render_note(gn, 0.7, 0.1, 100)
                    mid_m, _ = onset_align_stereo_clip(raw_m, sample_rate, max_sec=1.0)
                    m_fp = fingerprint(spectrogram(mid_m.astype(np.float32)))
                    mut_sims.append(float(np.dot(p_fp, m_fp)))
                except SilentRenderError:
                    continue

            if mut_sims and float(min(mut_sims)) > dup_thresh:
                print(
                    WORKER_PREFIX
                    + json.dumps(
                        {
                            "event": "result",
                            "preset_id": preset_id,
                            "ok": False,
                            "rejected_dup": True,
                            "error": f"Too close to parent (min_fp={min(mut_sims):.4f} > {dup_thresh})",
                        }
                    ),
                    flush=True,
                )
                continue

            mid_clips: list[np.ndarray] = []
            side_clips: list[np.ndarray] = []
            kept_views: list[dict[str, Any]] = []
            for v in req["views"]:
                if synth_kind == "serum1":
                    assert s1_overrides is not None
                    sess.load_preset(base_path)
                    for k, val in s1_overrides.items():
                        sess._synth.set_parameter(k, val)
                else:
                    assert s2_blob is not None
                    _load_s2_blob(sess, s2_blob, tmp_root)

                if "events" in v and v["events"]:
                    raw = render_events(sess, [tuple(e) for e in v["events"]], float(v["total_dur"]))
                else:
                    raw = sess.render_note(int(v["note"]), float(v["length"]), TAIL_SEC, int(v["velocity"]))

                max_sec = float(v.get("max_sec", MAX_CLIP_SEC))
                try:
                    mid_c, side_c = onset_align_stereo_clip(raw, sample_rate, max_sec=max_sec)
                except SilentRenderError:
                    continue

                meta_v = {k: val for k, val in v.items() if k != "events"}
                meta_v["rms"] = round(float(np.sqrt(np.mean(mid_c.astype(np.float32) ** 2))), 6)
                meta_v["side_rms"] = round(float(np.sqrt(np.mean(side_c.astype(np.float32) ** 2))), 6)
                mid_clips.append(mid_c)
                side_clips.append(side_c)
                kept_views.append(meta_v)

            if len(mid_clips) < MIN_VIEWS_PER_PRESET:
                print(
                    WORKER_PREFIX + json.dumps({"event": "result", "preset_id": preset_id, "ok": False, "error": "Too few views"}),
                    flush=True,
                )
                continue

            kept_rgs = [int(kv["repeat_group"]) for kv in kept_views]
            if kept_rgs.count(0) < 2:
                for kv in kept_views:
                    if kv["repeat_group"] == 0:
                        kv["repeat_group"] = -1

            offsets = np.zeros(len(mid_clips) + 1, dtype=np.int64)
            pos = 0
            for i, c in enumerate(mid_clips):
                pos += c.size
                offsets[i + 1] = pos
            fd, npz_name = tempfile.mkstemp(prefix="tmut_", suffix=".npz", dir=str(tmp_root))
            os.close(fd)
            with open(npz_name, "wb") as f:
                np.savez(
                    f,
                    audio_flat=np.concatenate(mid_clips).astype(np.float16),
                    side_flat=np.concatenate(side_clips).astype(np.float16),
                    offsets=offsets,
                )
            print(
                WORKER_PREFIX + json.dumps({"event": "result", "preset_id": preset_id, "ok": True, "npz_path": npz_name, "views": kept_views}),
                flush=True,
            )
        except Exception as exc:
            print(
                WORKER_PREFIX + json.dumps({"event": "result", "preset_id": preset_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}),
                flush=True,
            )
    return 0


class _MutWorker:
    def __init__(self, synth_kind: str, plugin_path: Path, sample_rate: int, tmp_dir: Path, dup_thresh: float) -> None:
        self.synth_kind = synth_kind
        self.plugin_path = plugin_path
        self.sample_rate = sample_rate
        self.tmp_dir = tmp_dir
        self.dup_thresh = dup_thresh
        self.proc: subprocess.Popen[str] | None = None
        self.line_q: queue.Queue[str | None] = queue.Queue()
        self._start()

    def _start(self) -> None:
        line_q: queue.Queue[str | None] = queue.Queue()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "train.render_targeted_mutants",
                "--worker",
                self.synth_kind,
                str(self.plugin_path),
                str(self.sample_rate),
                str(self.tmp_dir),
                str(self.dup_thresh),
            ],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "SERUM_FINDER_PARENT_PIPE": "1"},
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self.proc = proc
        self.line_q = line_q
        assert proc.stdout is not None

        def _ro() -> None:
            assert proc.stdout is not None
            for ln in proc.stdout:
                line_q.put(ln)
            line_q.put(None)

        threading.Thread(target=_ro, daemon=True).start()
        msg = self._recv(45.0)
        if not msg or msg.get("event") != "ready":
            self.close()
            raise RuntimeError(f"MutWorker init failed for {self.synth_kind}: {msg}")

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

    def run_job(self, job: dict[str, Any], timeout_sec: float = 120.0) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            self._start()
        assert self.proc is not None and self.proc.stdin is not None
        try:
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
            msg = self._recv(timeout_sec)
        except Exception as exc:
            msg = None
            err = f"I/O error: {exc}"
        else:
            err = f"Worker timeout/crash (>{timeout_sec:.0f}s)"
        if msg is None:
            self.close()
            return {"ok": False, "error": err}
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


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) >= 7 and sys.argv[1] == "--worker":
        return _worker_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], float(sys.argv[6]))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "train" / "dataset_v3")
    ap.add_argument("--splits", type=Path, default=DEFAULT_SPLITS_PATH)
    ap.add_argument("--midi-split", type=Path, default=DEFAULT_MIDI_SPLIT_PATH)
    ap.add_argument("--n-rare", type=int, default=650)
    ap.add_argument("--n-ibenji", type=int, default=250)
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=100)
    ap.add_argument("--dup-thresh", type=float, default=FINGERPRINT_DUP_THRESHOLD)
    ap.add_argument("--seed", type=int, default=202607)
    args = ap.parse_args()

    cfg = load_config()
    plugins = {"serum1": cfg.serum1_plugin_path, "serum2": cfg.serum2_plugin_path}
    for k, p in plugins.items():
        if p is None or not p.exists():
            raise FileNotFoundError(f"Missing {k} plugin: {p}")

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_mut"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    done_ids, next_shard_idx = scan_existing_shards(out_dir, prefix="shard_mut_")
    train_midi = _load_train_midi_bank(args.midi_split)
    specs = _select_targeted_bases(args.splits, args.n_rare, args.n_ibenji, args.seed)

    jobs: list[dict[str, Any]] = []
    for sp in specs:
        base = sp["base"]
        assert base["split"] == "train"
        src = "mutated_s2" if base["synth"] == "serum2" else "mutated_s1"
        pid = f"{src}:{sp['mut_group']}:{args.seed}:{sp['idx']:05d}"
        if pid in done_ids:
            continue
        prng = random.Random(f"{args.seed}:{pid}")
        is_mono = _is_mono_record(base)
        jobs.append(
            {
                "preset_id": pid,
                "source": src,
                "split": "train",
                "domain": "synthetic",
                "mut_group": sp["mut_group"],
                "pack_id": f"synthetic/{sp['mut_group']}",
                "synth": base["synth"],
                "preset_name": f"{base['preset_name']}__tmut_{sp['idx']:05d}",
                "base_preset_path": base["preset_path"],
                "category": str(base.get("category", "other")),
                "is_arp": False,
                "is_bass": bool(base.get("is_bass", False)),
                "is_mono": is_mono,
                "s2_tags": base.get("s2_tags", []),
                "group_id": -1,
                "patch_seed": prng.randrange(1, 2**31),
                "views": sample_views_v3(args.views, {**base, "source": src, "is_mono": is_mono}, train_midi, prng, add_tweak_view=False),
            }
        )

    print(
        f"Targeted mutants plan: total={len(specs)}, already_done={len(done_ids)}, pending={len(jobs)}, dup_thresh={args.dup_thresh}",
        flush=True,
    )
    if not jobs:
        return 0

    _keep_awake(True)
    try:
        by_synth: dict[str, queue.Queue[dict[str, Any] | None]] = {"serum1": queue.Queue(), "serum2": queue.Queue()}
        for j in jobs:
            by_synth[j["synth"]].put(j)
        n_s1, n_s2 = by_synth["serum1"].qsize(), by_synth["serum2"].qsize()
        w_s2 = 0 if n_s2 == 0 else (min(args.workers, n_s2) if n_s1 == 0 else max(1, min(n_s2, int(round(args.workers * n_s2 / (n_s1 + n_s2))))))
        w_s1 = 0 if n_s1 == 0 else min(args.workers - w_s2, n_s1)
        for _ in range(w_s1):
            by_synth["serum1"].put(None)
        for _ in range(w_s2):
            by_synth["serum2"].put(None)

        lock = threading.Lock()
        buf_mid: list[np.ndarray] = []
        buf_side: list[np.ndarray] = []
        buf_meta: list[dict[str, Any]] = []
        buf_presets = 0
        shard_counter = next_shard_idx
        counters = {"ok": 0, "fail": 0, "rejected_dup": 0}
        t0 = time.monotonic()

        def _flush(force: bool = False) -> None:
            nonlocal buf_mid, buf_side, buf_meta, buf_presets, shard_counter
            if not buf_meta or (not force and buf_presets < args.shard_size):
                return
            npz_p, _ = write_shard(out_dir, shard_counter, buf_mid, buf_side, buf_meta, prefix="shard_mut_")
            print(
                f"[shard_mut_{shard_counter:05d}] saved {len(buf_meta)} views from {buf_presets} mutants "
                f"({npz_p.stat().st_size / (1024*1024):.1f} MB) | ok={counters['ok']} rej_dup={counters['rejected_dup']} fail={counters['fail']}",
                flush=True,
            )
            shard_counter += 1
            buf_mid, buf_side, buf_meta, buf_presets = [], [], [], 0

        def _thread_fn(sk: str) -> None:
            nonlocal buf_presets
            wp = _MutWorker(sk, plugins[sk], cfg.sample_rate, tmp_dir, args.dup_thresh)  # type: ignore[arg-type]
            q = by_synth[sk]
            try:
                while True:
                    job = q.get()
                    if job is None:
                        break
                    resp = wp.run_job(job, timeout_sec=120.0)
                    if not resp.get("ok"):
                        with lock:
                            if resp.get("rejected_dup"):
                                counters["rejected_dup"] += 1
                            else:
                                counters["fail"] += 1
                        continue
                    npz_p = Path(resp["npz_path"])
                    try:
                        with np.load(npz_p, allow_pickle=False) as d:
                            flat = np.asarray(d["audio_flat"], dtype=np.float16)
                            side_f = np.asarray(d["side_flat"], dtype=np.float16)
                            offs = np.asarray(d["offsets"], dtype=np.int64)
                        item_mid = [flat[int(offs[k]) : int(offs[k + 1])].copy() for k in range(len(offs) - 1)]
                        item_side = [side_f[int(offs[k]) : int(offs[k + 1])].copy() for k in range(len(offs) - 1)]
                    finally:
                        npz_p.unlink(missing_ok=True)
                    rows = [
                        {
                            "preset_id": job["preset_id"],
                            "source": job["source"],
                            "split": "train",
                            "domain": "synthetic",
                            "mut_group": job["mut_group"],
                            "pack_id": job["pack_id"],
                            "synth": job["synth"],
                            "preset_name": job["preset_name"],
                            "base_preset_path": job["base_preset_path"],
                            "category": job["category"],
                            "is_arp": False,
                            "is_bass": job["is_bass"],
                            "is_mono": job["is_mono"],
                            "s2_tags": job["s2_tags"],
                            "group_id": -1,
                            "view_type": kv.get("view_type", "single"),
                            "tweak": 0,
                            "note": int(kv["note"]),
                            "notes": kv.get("notes", [int(kv["note"])]),
                            "velocity": int(kv["velocity"]),
                            "length": float(kv["length"]),
                            "bpm": kv.get("bpm"),
                            "pattern_source": kv.get("pattern_source", "single_note"),
                            "repeat_group": int(kv["repeat_group"]),
                            "rms": float(kv["rms"]),
                            "side_rms": float(kv.get("side_rms", 0.0)),
                        }
                        for kv in resp["views"]
                    ]
                    with lock:
                        buf_mid.extend(item_mid)
                        buf_side.extend(item_side)
                        buf_meta.extend(rows)
                        buf_presets += 1
                        counters["ok"] += 1
                        _flush(force=False)
            finally:
                wp.close()

        threads = [threading.Thread(target=_thread_fn, args=("serum1",), daemon=True) for _ in range(w_s1)] + [
            threading.Thread(target=_thread_fn, args=("serum2",), daemon=True) for _ in range(w_s2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        with lock:
            _flush(force=True)
        elapsed = time.monotonic() - t0
        tot_attempted = counters["ok"] + counters["rejected_dup"] + counters["fail"]
        rej_pct = counters["rejected_dup"] / max(1, tot_attempted) * 100.0
        print(
            f"Targeted mutants completed in {elapsed:.1f}s: ok={counters['ok']}, "
            f"rejected_dup={counters['rejected_dup']} ({rej_pct:.1f}%), fail={counters['fail']}",
            flush=True,
        )
        return 0
    finally:
        _keep_awake(False)


if __name__ == "__main__":
    raise SystemExit(main())
