"""Preset-matching accuracy benchmark for Serum Finder.

Picks N random indexed presets (seeded), bounces each the way a user would -- a single
note on a NON-anchor pitch, random length 0.5-1.8 s, random velocity, MP3-encoded --
then searches the index with it and reports how often the source preset ranks #1 / Top-5.

Query bounces depend only on the presets, not on the fingerprint code, so they are cached
in data/eval/queries-<seed>-<n>/ and reused: after a features.py / search.py change,
re-index, then re-run this and only the search half runs again. Pass --rerender to
force fresh bounces (e.g. after the library changed).

Run from the repo root:
    .\\.venv\\Scripts\\python.exe .claude\\skills\\eval-matching\\scripts\\eval_matching.py
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from config import load_config  # noqa: E402
from src import features as F  # noqa: E402
from src.renderer import BatchHostSession, SilentRenderError, postprocess_audio  # noqa: E402
from src.search import PresetSearchEngine, is_arp_preset  # noqa: E402

QUERY_NOTES = [n for n in range(F.ANCHOR_NOTES[0], F.ANCHOR_NOTES[-1] + 1) if n not in F.ANCHOR_NOTES]
BASS_LOW_NOTES = [n for n in range(21, 40) if n not in F.ANCHOR_NOTES]

_BASS_PATTERN = re.compile(
    r"(?:^|[\s_\-/\\(\[])(ba|bs|bass|basses|sub|subbass|808|reese|wobble|growl)(?:$|[\s_\-/\\)\].])",
    re.IGNORECASE,
)


def is_bass_preset(item: dict) -> bool:
    """Return True if a preset looks like a bass/sub/808 patch by name or parent folder."""
    name = str(item.get("preset_name", ""))
    parent_name = Path(str(item.get("preset_path", ""))).parent.name
    return bool(_BASS_PATTERN.search(name) or _BASS_PATTERN.search(parent_name))


_WORKER_PREFIX = "__SF_JSON__:"


def _run_render_worker(synth: str, plugin_path: str, sample_rate: int) -> int:
    """Persistent crash-isolated subprocess that renders single-note MP3 queries over stdin/stdout."""
    try:
        sess = BatchHostSession(synth, Path(plugin_path), sample_rate=sample_rate)
        print(_WORKER_PREFIX + json.dumps({"event": "ready"}), flush=True)
    except Exception as exc:
        print(_WORKER_PREFIX + json.dumps({"event": "init_error", "error": str(exc)}), flush=True)
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        try:
            sess.load_preset(Path(req["preset_path"]))
            audio = postprocess_audio(
                sess.render_note(int(req["note"]), float(req["length"]), 0.4, int(req["velocity"])),
                sample_rate,
            )
            sf.write(str(req["out_path"]), audio.T, sample_rate, format="MP3")
            print(_WORKER_PREFIX + json.dumps({"ok": True}), flush=True)
        except SilentRenderError:
            print(_WORKER_PREFIX + json.dumps({"ok": False, "silent": True}), flush=True)
        except Exception as exc:
            print(_WORKER_PREFIX + json.dumps({"ok": False, "silent": False, "error": str(exc)}), flush=True)
    return 0


def _read_worker_msg(proc: subprocess.Popen[str]) -> dict | None:
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if not line:
            return None
        line = line.strip()
        if line.startswith(_WORKER_PREFIX):
            return json.loads(line[len(_WORKER_PREFIX) :])


def render_queries(
    engine: PresetSearchEngine,
    candidates: list[int],
    n: int,
    seed: int,
    out_dir: Path,
    notes: list[int] = QUERY_NOTES,
) -> list[dict]:
    """Bounce up to n presets (in seeded order) to MP3 queries in crash-isolated workers."""
    cfg = engine.config
    rng = random.Random(seed)
    order = candidates[:]
    rng.shuffle(order)
    out_dir.mkdir(parents=True, exist_ok=True)

    plugins = {"serum1": cfg.serum1_plugin_path, "serum2": cfg.serum2_plugin_path}
    workers: dict[str, subprocess.Popen[str]] = {}

    def _get_worker(synth_kind: str) -> subprocess.Popen[str] | None:
        proc = workers.get(synth_kind)
        if proc is not None and proc.poll() is None:
            return proc
        plugin_path = plugins.get(synth_kind)
        if plugin_path is None:
            return None
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--render-worker",
                synth_kind,
                str(plugin_path),
                str(cfg.sample_rate),
            ],
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        msg = _read_worker_msg(proc)
        if not msg or msg.get("event") != "ready":
            proc.kill()
            proc.wait(timeout=3)
            raise RuntimeError(f"Render worker init failed for {synth_kind}: {msg}")
        workers[synth_kind] = proc
        return proc

    items: list[dict] = []
    try:
        for idx in order:
            if len(items) >= n:
                break
            meta = engine._presets[idx]
            synth = meta.get("synth", "serum1")
            preset_path = Path(meta["preset_path"])
            if not preset_path.is_file() or plugins.get(synth) is None:
                continue

            note = rng.choice(notes)
            length = round(rng.uniform(0.5, 1.8), 2)
            velocity = rng.randint(70, 127)
            out = out_dir / f"q{len(items):04d}.mp3"

            proc = _get_worker(synth)
            if proc is None or proc.stdin is None:
                continue
            try:
                proc.stdin.write(
                    json.dumps(
                        {
                            "preset_path": str(preset_path),
                            "note": note,
                            "length": length,
                            "velocity": velocity,
                            "out_path": str(out),
                        }
                    )
                    + "\n"
                )
                proc.stdin.flush()
                resp = _read_worker_msg(proc)
            except Exception as exc:
                resp = None
                print(f"  skip {meta['preset_name']}: worker I/O error ({exc})", file=sys.stderr)

            if resp is None:
                code = proc.poll()
                proc.kill()
                proc.wait(timeout=3)
                workers.pop(synth, None)
                print(f"  skip {meta['preset_name']}: worker crashed (code {code})", file=sys.stderr)
                continue
            if not resp.get("ok"):
                if not resp.get("silent"):
                    print(f"  skip {meta['preset_name']}: {resp.get('error', 'render failed')}", file=sys.stderr)
                continue

            items.append(
                {
                    "file": out.name,
                    "preset_path": str(preset_path),
                    "preset_name": meta["preset_name"],
                    "synth": synth,
                    "note": note,
                    "length": length,
                    "velocity": velocity,
                }
            )
            if len(items) % 25 == 0:
                print(f"  rendered {len(items)}/{n}", flush=True)
    finally:
        for proc in workers.values():
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
    return items


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) >= 5 and sys.argv[1] == "--render-worker":
        return _run_render_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=200, help="number of query presets (default 200)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--subset", type=int, default=None, help="rank against a deterministic K-preset subset of non-arp presets containing the queried presets")
    ap.add_argument("--bass-low", action="store_true", help="query bass presets bounced on low non-anchor notes A0..D#2 (MIDI 21..39)")
    ap.add_argument("--no-collapse", action="store_true", help="disable duplicate-group collapsing when computing ranks")
    ap.add_argument("--rerender", action="store_true", help="ignore cached query bounces")
    ap.add_argument("--sweep", action="store_true", help="also report top-1/top-5/top-7 across CLAP weights")
    ap.add_argument("--show-misses", type=int, default=10, help="list this many top-1 misses (default 10)")
    ap.add_argument("--json", type=Path, help="also write the full results to this JSON file")
    args = ap.parse_args()

    cfg = load_config()
    engine = PresetSearchEngine(cfg)
    engine.reload_if_needed()
    if engine._fingerprints is None:
        print(
            f"ERROR: no usable index in {cfg.index_dir} for FEATURE_VERSION={F.FEATURE_VERSION}. "
            "Run `.venv\\Scripts\\python.exe -m src.indexer` first.",
            file=sys.stderr,
        )
        return 2

    presets = engine._presets
    path_to_idx = {p["preset_path"]: i for i, p in enumerate(presets)}
    # Mirror the plugin default (Hide Arps on): arps are neither queried nor ranked.
    valid = np.asarray([i for i, p in enumerate(presets) if not is_arp_preset(p)], dtype=np.int64)
    valid_set = {int(i) for i in valid}

    if args.bass_low:
        query_candidates = [int(i) for i in valid if is_bass_preset(presets[int(i)])]
        query_notes = BASS_LOW_NOTES
        qdir = REPO_ROOT / "data" / "eval" / f"queries-bass-low-{args.seed}-{args.n}"
        mode = "bass-low"
    else:
        query_candidates = [int(i) for i in valid]
        query_notes = QUERY_NOTES
        qdir = REPO_ROOT / "data" / "eval" / f"queries-{args.seed}-{args.n}"
        mode = "standard"

    manifest_path = qdir / "manifest.json"
    t0 = time.time()
    if manifest_path.is_file() and not args.rerender:
        items = json.loads(manifest_path.read_text(encoding="utf-8"))["items"]
        print(f"Reusing {len(items)} cached queries from {qdir}")
    else:
        print(f"Rendering {args.n} queries ({mode}, {len(query_candidates)} candidates) into {qdir} ...")
        items = render_queries(engine, query_candidates, args.n, args.seed, qdir, notes=query_notes)
        manifest_path.write_text(
            json.dumps({"seed": args.seed, "n": args.n, "mode": mode, "items": items}, indent=1),
            encoding="utf-8",
        )
        print(f"  done in {time.time() - t0:.0f}s")

    scored_items: list[tuple[dict, int]] = []
    for it in items:
        tgt = path_to_idx.get(it["preset_path"])
        if tgt is not None and tgt in valid_set:
            scored_items.append((it, tgt))

    if args.subset is not None:
        subset_k = max(1, min(int(args.subset), int(valid.size)))
        pool_list: list[int] = []
        seen_pool: set[int] = set()
        for _, tgt in scored_items:
            if tgt not in seen_pool:
                pool_list.append(tgt)
                seen_pool.add(tgt)
        if len(pool_list) > subset_k:
            pool_list = pool_list[:subset_k]
            pool_set = set(pool_list)
            scored_items = [(it, tgt) for it, tgt in scored_items if tgt in pool_set]
        elif len(pool_list) < subset_k:
            rem = [int(i) for i in valid if int(i) not in seen_pool]
            random.Random(args.seed + 1).shuffle(rem)
            pool_list.extend(rem[: subset_k - len(pool_list)])
        pool = np.asarray(sorted(pool_list), dtype=np.int64)
    else:
        pool = valid
    pool_pos = {int(orig_i): pos for pos, orig_i in enumerate(pool)}
    if args.no_collapse or engine._group_ids.size != len(presets):
        pool_gids = np.arange(pool.size, dtype=np.int64)
    else:
        pool_gids = engine._group_ids[pool]
    unique_gids, inv_idx = np.unique(pool_gids, return_inverse=True)
    n_groups = int(unique_gids.size)
    group_info = f", unique_groups={n_groups}" if n_groups < pool.size else ""
    print(
        f"Index: {len(presets)} presets, {valid.size} non-arp, pool={pool.size}{group_info}, "
        f"mode={mode}, FEATURE_VERSION={F.FEATURE_VERSION}"
    )

    if not scored_items:
        print("ERROR: no queries could be scored.", file=sys.stderr)
        return 2

    # Cache per-query CLAP embeddings on disk so subset/sweep re-runs avoid CPU CLAP inference.
    item_files = [it["file"] for it in items]
    clap_cache_path = qdir / "clap_cache.npz"
    clap_by_file: dict[str, np.ndarray] = {}
    if clap_cache_path.is_file() and not args.rerender and item_files:
        try:
            with np.load(clap_cache_path, allow_pickle=False) as cached:
                cached_model = str(cached["clap_model"].item())
                cached_files = [str(f) for f in cached["files"].tolist()]
                cached_embs = np.asarray(cached["embeddings"], dtype=np.float32)
                if (
                    cached_model == cfg.clap_model
                    and cached_files == item_files
                    and cached_embs.ndim == 2
                    and cached_embs.shape[0] == len(item_files)
                ):
                    clap_by_file = {f: cached_embs[idx] for idx, f in enumerate(cached_files)}
        except Exception:
            clap_by_file = {}

    if not clap_by_file and item_files:
        emb_rows = [
            engine.embedder.embed_file(qdir / fname, apply_dereverb=False).astype(np.float32)
            for fname in item_files
        ]
        emb_mat = np.stack(emb_rows).astype(np.float32)
        np.savez(
            clap_cache_path,
            clap_model=np.array(cfg.clap_model),
            files=np.array(item_files),
            embeddings=emb_mat,
        )
        clap_by_file = {fname: emb_mat[idx] for idx, fname in enumerate(item_files)}

    # Score components separately (same math as PresetSearchEngine.score_all) so the
    # model-only / fingerprint-only / CLAP-only numbers and the weight sweep come for free.
    assert engine._timbre is not None
    t_all, fp_all, clap_all, cw_all, targets, kept = [], [], [], [], [], []
    for it, tgt in scored_items:
        qpath = qdir / it["file"]
        y = F.load_mono(qpath)
        q_timbre = engine.timbre.embed_waveform(y)
        t_scores, _ = engine.aggregate_anchor_scores(engine._timbre @ q_timbre)
        q = F.query_fingerprints(y)
        anchor_scores = (engine._fingerprints @ q.T).max(axis=1)
        fp, best_slot = engine.aggregate_anchor_scores(anchor_scores)
        cw_q = engine.effective_clap_weight(fp, best_slot)
        clap = engine._clap @ clap_by_file[it["file"]]
        t_all.append(t_scores[pool])
        fp_all.append(fp[pool])
        clap_all.append(clap[pool])
        cw_all.append(cw_q)
        targets.append(pool_pos[tgt])
        kept.append(it)
    if not kept:
        print("ERROR: no queries could be scored.", file=sys.stderr)
        return 2
    t_m, fp_m, clap_m, tg = np.stack(t_all), np.stack(fp_all), np.stack(clap_all), np.asarray(targets)
    cw_vec = np.asarray(cw_all, dtype=np.float32)[:, None]
    tg_group = inv_idx[tg]

    def ranks(scores: np.ndarray) -> np.ndarray:
        if n_groups < pool.size:
            g_scores = np.full((scores.shape[0], n_groups), -np.inf, dtype=np.float32)
            for q_i in range(scores.shape[0]):
                np.maximum.at(g_scores[q_i], inv_idx, scores[q_i])
            own = g_scores[np.arange(len(tg_group)), tg_group][:, None]
            return 1 + (g_scores > own).sum(axis=1)
        own = scores[np.arange(len(tg)), tg][:, None]
        return 1 + (scores > own).sum(axis=1)

    def summary(r: np.ndarray) -> str:
        return (
            f"top-1 {np.mean(r == 1):6.1%}   "
            f"top-5 {np.mean(r <= 5):6.1%}   "
            f"top-7 {np.mean(r <= 7):6.1%}   "
            f"median rank {int(np.median(r))}"
        )

    w = engine.CLAP_WEIGHT
    wm, wf = engine.TIMBRE_WEIGHT, engine.FP_WEIGHT
    blended = (wm * t_m + wf * fp_m + cw_vec * clap_m) / (wm + wf + cw_vec)
    r_blend, r_mod, r_fp, r_clap = ranks(blended), ranks(t_m), ranks(fp_m), ranks(clap_m)

    print(f"\nResults on {len(kept)} queries (seed {args.seed}, mode={mode}, pool={pool.size}):")
    print(f"  blended (m={wm}, fp={wf}, cw={engine.CLAP_WEIGHT_LOW}..{w}): {summary(r_blend)}")
    print(f"  model only:              {summary(r_mod)}")
    print(f"  fingerprint only:        {summary(r_fp)}")
    print(f"  CLAP only:               {summary(r_clap)}")
    for synth in sorted({it["synth"] for it in kept}):
        mask = np.asarray([it["synth"] == synth for it in kept])
        print(f"  blended, {synth} ({mask.sum()}):    {summary(r_blend[mask])}")

    if args.sweep:
        print("\nCLAP weight sweep:")
        for sw in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0):
            print(f"  w={sw:<4} {summary(ranks((wm * t_m + wf * fp_m + sw * clap_m) / (wm + wf + sw)))}")

    misses = [i for i in np.argsort(-r_blend) if r_blend[i] > 1][: args.show_misses]
    if misses:
        print(f"\nWorst top-1 misses (of {int((r_blend > 1).sum())}):")
        for i in misses:
            it = kept[i]
            best = presets[int(pool[int(np.argmax(blended[i]))])]["preset_name"]
            print(f"  rank {r_blend[i]:>4}  {it['preset_name']}  (note {it['note']}, {it['length']}s, vel {it['velocity']})"
                  f"  -> got {best}")

    if args.json:
        args.json.write_text(json.dumps({
            "feature_version": F.FEATURE_VERSION,
            "timbre_weight": wm,
            "fp_weight": wf,
            "clap_weight": w,
            "clap_weight_low": engine.CLAP_WEIGHT_LOW,
            "anchor_softmax_tau": engine.ANCHOR_SOFTMAX_TAU,
            "seed": args.seed,
            "mode": mode,
            "subset": args.subset,
            "pool_size": int(pool.size),
            "unique_groups": int(n_groups),
            "collapsed": not args.no_collapse,
            "n": len(kept),
            "top1": float(np.mean(r_blend == 1)),
            "top5": float(np.mean(r_blend <= 5)),
            "top7": float(np.mean(r_blend <= 7)),
            "median_rank": int(np.median(r_blend)),
            "model_top1": float(np.mean(r_mod == 1)),
            "model_top5": float(np.mean(r_mod <= 5)),
            "model_top7": float(np.mean(r_mod <= 7)),
            "fp_top1": float(np.mean(r_fp == 1)),
            "fp_top5": float(np.mean(r_fp <= 5)),
            "fp_top7": float(np.mean(r_fp <= 7)),
            "clap_top1": float(np.mean(r_clap == 1)),
            "clap_top5": float(np.mean(r_clap <= 5)),
            "clap_top7": float(np.mean(r_clap <= 7)),
            "queries": [dict(it, rank=int(r)) for it, r in zip(kept, r_blend)],
        }, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
