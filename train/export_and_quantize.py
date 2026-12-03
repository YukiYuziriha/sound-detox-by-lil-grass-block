"""Export TimbreEncoder ONNX, benchmark FP32/FP16/INT8 quantization, and sweep global blend weights."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from src import features as F
from train.dataset import EvalClipDataset, ShardAudioIndex
from train.eval_model import (
    _aggregate_anchor_scores,
    _compute_ranks,
    _is_arp_preset,
    _resolve_index_dir,
    _select_anchor_views,
)
from train.eval_real_samples import SPLITS_PATH, resolve_manifest
from train.features_aug import SR, AudioFrontend, align_and_pad_clip
from train.model import TimbreEncoder, benchmark_onnx_cpu, export_onnx

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _CqtCalibReader(CalibrationDataReader):
    """Stream real CQT spectrograms [1, C, 96, 88] for static INT8 calibration."""

    def __init__(self, specs: np.ndarray, input_name: str = "spec") -> None:
        self._specs = specs.astype(np.float32, copy=False)
        self._name = input_name
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= self._specs.shape[0]:
            return None
        item = {self._name: self._specs[self._idx : self._idx + 1]}
        self._idx += 1
        return item

    def rewind(self) -> None:
        self._idx = 0


def _make_ort_session(onnx_path: Path, threads: int = 8) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _run_ort_batches(sess: ort.InferenceSession, specs: np.ndarray, batch_size: int = 128) -> np.ndarray:
    outs: list[np.ndarray] = []
    for start in range(0, specs.shape[0], batch_size):
        out = sess.run(["emb"], {"spec": specs[start : start + batch_size]})[0]
        outs.append(np.asarray(out, dtype=np.float32))
    return np.vstack(outs) if outs else np.zeros((0, 0), dtype=np.float32)


def _load_real_specs(
    real_idx: ShardAudioIndex,
    frontend: AudioFrontend,
    n_samples: int,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = len(real_idx.views)
    picks = rng.choice(total, size=min(n_samples, total), replace=False)
    clips: list[torch.Tensor] = []
    for vi in picks.tolist():
        wav = real_idx.get_clip(int(vi))
        clips.append(torch.from_numpy(align_and_pad_clip(wav)))
    with torch.no_grad():
        return frontend(torch.stack(clips, dim=0)).cpu().numpy().astype(np.float32)


def _eval_onnx_retrieval(
    onnx_path: Path,
    frontend_cpu: AudioFrontend,
    real_idx: ShardAudioIndex,
    presets: list[dict[str, Any]],
    valid_idx: np.ndarray,
    group_ids: np.ndarray,
    gallery_pairs: list[tuple[int, int]],
    g_a2p_arr: np.ndarray,
    g_slots_arr: np.ndarray,
    query_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    n_anchors: int = 10,
) -> dict[str, dict[str, float]]:
    """Evaluate Model-only retrieval accuracy for an ONNX file on precomputed query spectrograms."""
    ds_gal = EvalClipDataset(real_idx, gallery_pairs)
    gal_specs_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(ds_gal), 256):
            wavs = torch.stack([ds_gal[j][0] for j in range(start, min(len(ds_gal), start + 256))], dim=0)
            gal_specs_parts.append(frontend_cpu(wavs).cpu().numpy().astype(np.float32))
    gal_specs = np.vstack(gal_specs_parts)

    sess = _make_ort_session(onnx_path, threads=8)
    gal_vecs = _run_ort_batches(sess, gal_specs, batch_size=256)

    out: dict[str, dict[str, float]] = {}
    for name, (q_specs, targets, inv_idx, n_groups) in query_specs.items():
        q_vecs = _run_ort_batches(sess, q_specs, batch_size=64)
        scores_all = np.zeros((q_vecs.shape[0], len(valid_idx)), dtype=np.float32)
        for qi in range(q_vecs.shape[0]):
            m_anc = gal_vecs @ q_vecs[qi]
            m_preset, _ = _aggregate_anchor_scores(m_anc, g_a2p_arr, g_slots_arr, len(presets), n_anchors, tau=0.05)
            scores_all[qi] = m_preset[valid_idx]
        ranks = _compute_ranks(scores_all, targets, inv_idx, n_groups)
        out[name] = {
            "n": int(ranks.size),
            "t1": float(np.mean(ranks == 1)),
            "t5": float(np.mean(ranks <= 5)),
            "t7": float(np.mean(ranks <= 7)),
            "med": int(np.median(ranks)),
        }
    return out


def _precompute_suite_matrices(
    suite_name: str,
    qdir: Path,
    items: list[dict[str, Any]],
    frontend_cpu: AudioFrontend,
    onnx_sess: ort.InferenceSession,
    gal_vecs: np.ndarray,
    g_a2p_arr: np.ndarray,
    g_slots_arr: np.ndarray,
    fp_mat: np.ndarray,
    clap_mat: np.ndarray,
    a2p_fp: np.ndarray,
    fp_slots: np.ndarray,
    fp_max_anchors: int,
    presets: list[dict[str, Any]],
    valid_idx: np.ndarray,
    path_to_idx: dict[str, int],
    group_ids: np.ndarray,
    n_anchors: int = 10,
) -> dict[str, Any]:
    clap_by_file: dict[str, np.ndarray] = {}
    clap_cache_path = qdir / "clap_cache.npz"
    if clap_cache_path.is_file():
        with np.load(clap_cache_path, allow_pickle=False) as c:
            for fn, vec in zip(c["files"].tolist(), c["embeddings"]):
                clap_by_file[str(fn)] = np.asarray(vec, dtype=np.float32)

    valid_pos = {int(orig_i): pos for pos, orig_i in enumerate(valid_idx.tolist())}
    _, inv_idx = np.unique(group_ids[valid_idx], return_inverse=True)
    n_groups = int(inv_idx.max()) + 1

    scored: list[tuple[dict[str, Any], int]] = []
    for it in items:
        tgt = path_to_idx.get(it["preset_path"])
        if tgt is not None and tgt in valid_pos:
            scored.append((it, tgt))

    q_specs_list: list[np.ndarray] = []
    f_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    cw_list: list[float] = []
    targets: list[int] = []

    for it, tgt in scored:
        qpath = qdir / it["file"]
        y, _ = librosa.load(str(qpath), sr=SR, mono=True)
        y_arr = np.asarray(y, dtype=np.float32)
        clip = align_and_pad_clip(y_arr)
        with torch.no_grad():
            spec = frontend_cpu(torch.from_numpy(clip).unsqueeze(0)).cpu().numpy()[0]
        q_specs_list.append(spec)

        q_fp = F.query_fingerprints(y_arr)
        fp_anchor = (fp_mat @ q_fp.T).max(axis=1)
        fp_preset, best_slot = _aggregate_anchor_scores(fp_anchor, a2p_fp, fp_slots, len(presets), fp_max_anchors, tau=0.05)

        top_fp = np.argpartition(-fp_preset, min(5, fp_preset.size) - 1)[: min(5, fp_preset.size)]
        med_slot = float(np.median(best_slot[top_fp]))
        alpha = float(np.clip((med_slot - 1.5) / 2.0, 0.0, 1.0))
        cw_q = 0.08 + alpha * (0.30 - 0.08)

        c_q = clap_by_file.get(it["file"])
        c_preset = (clap_mat @ c_q) if c_q is not None else np.zeros(len(presets), dtype=np.float32)

        f_list.append(fp_preset[valid_idx])
        c_list.append(c_preset[valid_idx])
        cw_list.append(cw_q)
        targets.append(valid_pos[tgt])

    q_specs = np.stack(q_specs_list).astype(np.float32)
    q_vecs = _run_ort_batches(onnx_sess, q_specs, batch_size=64)
    m_list: list[np.ndarray] = []
    for qi in range(q_vecs.shape[0]):
        m_anc = gal_vecs @ q_vecs[qi]
        m_preset, _ = _aggregate_anchor_scores(m_anc, g_a2p_arr, g_slots_arr, len(presets), n_anchors, tau=0.05)
        m_list.append(m_preset[valid_idx])

    return {
        "name": suite_name,
        "q_specs": q_specs,
        "m_mat": np.stack(m_list).astype(np.float32),
        "f_mat": np.stack(f_list).astype(np.float32),
        "c_mat": np.stack(c_list).astype(np.float32),
        "cw_vec": np.asarray(cw_list, dtype=np.float32)[:, None],
        "targets": np.asarray(targets, dtype=np.int64),
        "inv_idx": inv_idx,
        "n_groups": n_groups,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=PROJECT_ROOT / "data/train/checkpoints/full_all_b32/best.pt")
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "data/train/dataset")
    ap.add_argument("--onnx-out", type=Path, default=PROJECT_ROOT / "models/timbre_encoder_v1.onnx")
    ap.add_argument("--quant-dir", type=Path, default=PROJECT_ROOT / "data/train/checkpoints/full_all_b32")
    ap.add_argument("--json", type=Path, default=PROJECT_ROOT / "data/train/checkpoints/full_all_b32/export_and_blend.json")
    args = ap.parse_args()

    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    mcfg = ckpt["config"]
    fe_cpu = AudioFrontend(
        feature_type=mcfg["feature_type"],
        use_pitch_channel=bool(mcfg.get("use_pitch_channel", False)),
    ).to("cpu").eval()
    enc_cpu = TimbreEncoder(
        in_ch=int(mcfg["in_ch"]),
        base_ch=int(mcfg["base_ch"]),
        emb_dim=int(mcfg["emb_dim"]),
        pool=str(mcfg["pool"]),
        dropout=0.0,
    ).to("cpu").eval()
    enc_cpu.load_state_dict(ckpt["model_state"])

    # 1. Export canonical FP32 ONNX
    fp32_path = export_onnx(enc_cpu, args.onnx_out, in_ch=int(mcfg["in_ch"]))
    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_path.stat().st_size / (1024 * 1024):.2f} MB)")

    real_idx = ShardAudioIndex(args.dataset_dir, splits={"train", "val", "test"}, sources={"real"}, preload_ram=True)
    specs_16 = _load_real_specs(real_idx, fe_cpu, n_samples=16, seed=101)
    with torch.no_grad():
        pt_embs_16 = enc_cpu(torch.from_numpy(specs_16)).numpy()

    variants: dict[str, dict[str, Any]] = {}

    def _profile_variant(tag: str, path: Path) -> None:
        sess = _make_ort_session(path, threads=8)
        embs = _run_ort_batches(sess, specs_16, batch_size=16)
        max_diff = float(np.max(np.abs(embs - pt_embs_16)))
        lat4 = benchmark_onnx_cpu(path, in_ch=int(mcfg["in_ch"]), n_runs=40, threads=4)
        lat8 = benchmark_onnx_cpu(path, in_ch=int(mcfg["in_ch"]), n_runs=40, threads=8)
        size_mb = path.stat().st_size / (1024 * 1024)
        variants[tag] = {
            "path": str(path),
            "size_mb": round(size_mb, 3),
            "cpu_ms_4t": round(lat4, 2),
            "cpu_ms_8t": round(lat8, 2),
            "max_abs_diff_vs_pt": max_diff,
        }
        print(f"  [{tag:5s}] size={size_mb:.2f} MB | lat(4t/8t)={lat4:.2f}/{lat8:.2f} ms | max_diff={max_diff:.2e}")

    _profile_variant("fp32", fp32_path)
    if variants["fp32"]["max_abs_diff_vs_pt"] > 1e-4:
        raise RuntimeError(f"FP32 ONNX max_abs_diff too high: {variants['fp32']['max_abs_diff_vs_pt']}")

    # 2. FP16 weights export
    args.quant_dir.mkdir(parents=True, exist_ok=True)
    fp16_path = args.quant_dir / "timbre_encoder_v1_fp16.onnx"
    try:
        from onnxruntime.transformers import float16

        model_onnx = onnx.load(str(fp32_path))
        model_fp16 = float16.convert_float_to_float16(model_onnx, keep_io_types=True, disable_shape_infer=False)
        onnx.save(model_fp16, str(fp16_path))
        _profile_variant("fp16", fp16_path)
    except Exception as exc:
        print(f"  [fp16 ] skipped: {exc}")
        variants["fp16"] = {"error": str(exc)}

    # 3. Static INT8 QDQ export
    int8_path = args.quant_dir / "timbre_encoder_v1_int8.onnx"
    pre_path = args.quant_dir / "timbre_encoder_v1_pre.onnx"
    try:
        calib_specs = _load_real_specs(real_idx, fe_cpu, n_samples=256, seed=202)
        quant_pre_process(str(fp32_path), str(pre_path))
        quantize_static(
            model_input=str(pre_path),
            model_output=str(int8_path),
            calibration_data_reader=_CqtCalibReader(calib_specs),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        )
        _profile_variant("int8", int8_path)
    except Exception as exc:
        print(f"  [int8 ] failed: {exc}")
        variants["int8"] = {"error": str(exc)}
    finally:
        pre_path.unlink(missing_ok=True)

    # 4. Prepare index metadata & gallery pairs (10 anchors)
    index_dir = _resolve_index_dir()
    raw_meta = json.loads((index_dir / "metadata.json").read_text(encoding="utf-8"))
    presets = raw_meta["presets"]
    fp_mat = np.load(str(index_dir / "fingerprints.npy")).astype(np.float32).reshape(-1, F.FEATURE_DIM)
    clap_mat = np.load(str(index_dir / "clap.npy")).astype(np.float32)
    a2p_fp = np.asarray(raw_meta["anchor_to_preset"], dtype=np.int64)
    splits_by_path = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))["presets"]

    valid_idx = np.asarray([i for i, p in enumerate(presets) if not _is_arp_preset(p)], dtype=np.int64)
    path_to_idx = {p["preset_path"]: i for i, p in enumerate(presets)}
    group_ids = np.asarray([int(p.get("group_id", i)) for i, p in enumerate(presets)], dtype=np.int64)

    fp_slots = np.zeros(a2p_fp.size, dtype=np.int64)
    seen = np.zeros(len(presets), dtype=np.int64)
    for idx, pidx in enumerate(a2p_fp.tolist()):
        fp_slots[idx] = seen[pidx]
        seen[pidx] += 1
    fp_max_anchors = int(seen.max()) if seen.size else 0

    gallery_pairs: list[tuple[int, int]] = []
    g_a2p: list[int] = []
    g_slots: list[int] = []
    for orig_i in valid_idx.tolist():
        ds_pidx = real_idx.path_to_preset_idx.get(presets[orig_i]["preset_path"])
        if ds_pidx is None:
            continue
        picked = _select_anchor_views(real_idx.presets[ds_pidx]["view_indices"], real_idx.views, 10)
        for s_i, vi in enumerate(picked):
            gallery_pairs.append((ds_pidx, vi))
            g_a2p.append(orig_i)
            g_slots.append(s_i)
    g_a2p_arr = np.asarray(g_a2p, dtype=np.int64)
    g_slots_arr = np.asarray(g_slots, dtype=np.int64)

    # Encode gallery once with FP32 ONNX for the global blend sweep
    ds_gal = EvalClipDataset(real_idx, gallery_pairs)
    gal_specs_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(ds_gal), 256):
            wavs = torch.stack([ds_gal[j][0] for j in range(start, min(len(ds_gal), start + 256))], dim=0)
            gal_specs_parts.append(fe_cpu(wavs).cpu().numpy().astype(np.float32))
    gal_specs = np.vstack(gal_specs_parts)
    sess_fp32 = _make_ort_session(fp32_path, threads=8)
    gal_vecs_fp32 = _run_ort_batches(sess_fp32, gal_specs, batch_size=256)

    suite_defs: list[tuple[str, Path, list[dict[str, Any]]]] = []
    for sname in (
        "queries-1234-200",
        "queries-5678-100",
        "queries-bass-low-1234-200",
        "queries-bass-low-5678-100",
        "queries-realistic-1234-120",
    ):
        qdir = PROJECT_ROOT / "data" / "eval" / sname
        manifest = json.loads((qdir / "manifest.json").read_text(encoding="utf-8"))
        suite_defs.append((sname, qdir, manifest["items"]))

    real_dir = PROJECT_ROOT / "data" / "eval" / "real_samples"
    real_items = resolve_manifest(real_dir, presets, splits_by_path)
    suite_defs.append(("real_samples", real_dir, real_items))

    print("\nPrecomputing suite score matrices (FP32 ONNX + FP + CLAP) ...", flush=True)
    suites_data: dict[str, dict[str, Any]] = {}
    for sname, qdir, items in suite_defs:
        suites_data[sname] = _precompute_suite_matrices(
            sname,
            qdir,
            items,
            fe_cpu,
            sess_fp32,
            gal_vecs_fp32,
            g_a2p_arr,
            g_slots_arr,
            fp_mat,
            clap_mat,
            a2p_fp,
            fp_slots,
            fp_max_anchors,
            presets,
            valid_idx,
            path_to_idx,
            group_ids,
            n_anchors=10,
        )

    # Retrieval comparison for FP32 vs FP16 vs INT8
    quant_suites = {
        k: (
            suites_data[k]["q_specs"],
            suites_data[k]["targets"],
            suites_data[k]["inv_idx"],
            suites_data[k]["n_groups"],
        )
        for k in ("queries-1234-200", "queries-bass-low-1234-200", "queries-realistic-1234-120")
    }
    print("\nComparing ONNX variants (Model-only, 10 anchors):", flush=True)
    for tag in ("fp32", "fp16", "int8"):
        v = variants.get(tag, {})
        if "path" not in v:
            continue
        t0 = time.perf_counter()
        ret = _eval_onnx_retrieval(
            Path(v["path"]),
            fe_cpu,
            real_idx,
            presets,
            valid_idx,
            group_ids,
            gallery_pairs,
            g_a2p_arr,
            g_slots_arr,
            quant_suites,
            n_anchors=10,
        )
        v["retrieval"] = ret
        print(
            f"  {tag:5s} ({time.perf_counter() - t0:.1f}s) | "
            f"mid={ret['queries-1234-200']['t1']:.1%}/{ret['queries-1234-200']['t5']:.1%} | "
            f"bass={ret['queries-bass-low-1234-200']['t1']:.1%}/{ret['queries-bass-low-1234-200']['t5']:.1%} | "
            f"real120={ret['queries-realistic-1234-120']['t1']:.1%}/{ret['queries-realistic-1234-120']['t5']:.1%}"
        )

    # 5. Global fixed blend sweep across all 6 suites simultaneously
    grid_results: list[dict[str, Any]] = []
    for wf in (0.0, 0.15, 0.25, 0.35, 0.50, 0.60):
        for wc in (0.0, 0.50, 0.80, 1.00):
            per_suite: dict[str, dict[str, float]] = {}
            t1s, t5s, t7s = [], [], []
            for sname, sd in suites_data.items():
                sc = sd["m_mat"] + wf * sd["f_mat"] + wc * sd["cw_vec"] * sd["c_mat"]
                r = _compute_ranks(sc, sd["targets"], sd["inv_idx"], sd["n_groups"])
                m1 = float(np.mean(r == 1))
                m5 = float(np.mean(r <= 5))
                m7 = float(np.mean(r <= 7))
                per_suite[sname] = {"t1": m1, "t5": m5, "t7": m7}
                t1s.append(m1)
                t5s.append(m5)
                t7s.append(m7)
            grid_results.append(
                {
                    "w_model": 1.0,
                    "w_fp": wf,
                    "w_clap_scale": wc,
                    "macro_t1": float(np.mean(t1s)),
                    "macro_t5": float(np.mean(t5s)),
                    "macro_t7": float(np.mean(t7s)),
                    "per_suite": per_suite,
                }
            )

    grid_results.sort(key=lambda x: (x["macro_t1"], x["macro_t5"], x["macro_t7"]), reverse=True)
    print("\nGlobal Fixed Blend Sweep (Macro-Avg across 6 full-pool suites, 10 anchors):")
    for rec in grid_results[:8]:
        ps = rec["per_suite"]
        print(
            f"  (1.0, {rec['w_fp']:.2f}, {rec['w_clap_scale']:.2f}) -> "
            f"Macro T1={rec['macro_t1']:.2%} T5={rec['macro_t5']:.2%} T7={rec['macro_t7']:.2%} | "
            f"f1234={ps['queries-1234-200']['t1']:.1%} f5678={ps['queries-5678-100']['t1']:.1%} "
            f"b1234={ps['queries-bass-low-1234-200']['t1']:.1%} b5678={ps['queries-bass-low-5678-100']['t1']:.1%} "
            f"real120={ps['queries-realistic-1234-120']['t1']:.1%} user22={ps['real_samples']['t1']:.1%}"
        )

    clap_free = [r for r in grid_results if r["w_clap_scale"] == 0.0]
    best_no_clap = clap_free[0]
    ps = best_no_clap["per_suite"]
    print("\nBest CLAP-free Blend (w_clap_scale = 0.0):")
    print(
        f"  (1.0, {best_no_clap['w_fp']:.2f}, 0.00) -> "
        f"Macro T1={best_no_clap['macro_t1']:.2%} T5={best_no_clap['macro_t5']:.2%} T7={best_no_clap['macro_t7']:.2%} | "
        f"f1234={ps['queries-1234-200']['t1']:.1%} f5678={ps['queries-5678-100']['t1']:.1%} "
        f"b1234={ps['queries-bass-low-1234-200']['t1']:.1%} b5678={ps['queries-bass-low-5678-100']['t1']:.1%} "
        f"real120={ps['queries-realistic-1234-120']['t1']:.1%} user22={ps['real_samples']['t1']:.1%}"
    )

    payload = {
        "ckpt": str(args.ckpt),
        "onnx_variants": variants,
        "global_blend_top": grid_results,
        "best_global_blend": grid_results[0],
        "best_clap_free_blend": best_no_clap,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved export + blend summary to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
