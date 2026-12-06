"""Stage 0 Serum 2 version, silent-INIT fallback, external-WAV, and Clip toggle guard.

Run under the app venv:
    .venv\\Scripts\\python.exe -m train.check_serum_guard --json data/train/logs/serum_guard_v3.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import serum2_preset_loader

from config import PROJECT_ROOT, load_config
from src.features import fingerprint, spectrogram, to_mono_feature_sr
from src.renderer import BatchHostSession, SilentRenderError, _ascii_temp_dir, postprocess_audio
from src.search import is_arp_preset


def _scan_serumpresets(roots: list[Path]) -> tuple[dict[str, list[Path]], Counter[str], int, list[Path], list[Path], list[Path]]:
    by_ver: dict[str, list[Path]] = defaultdict(list)
    ver_counts: Counter[str] = Counter()
    read_errors = 0
    stickz_presets: list[Path] = []
    acid_presets: list[Path] = []
    clip_presets: list[Path] = []

    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for dp, dns, fns in os.walk(root, followlinks=False):
            p = Path(dp)
            dns[:] = [d for d in sorted(dns) if not (p / d).is_symlink() and not (p / d).is_junction()]
            for fn in sorted(fns):
                if not fn.lower().endswith(".serumpreset"):
                    continue
                fp = (p / fn).resolve()
                norm = os.path.normcase(str(fp))
                if norm in seen:
                    continue
                seen.add(norm)
                try:
                    meta = serum2_preset_loader.read_preset_metadata(str(fp))
                except Exception:
                    read_errors += 1
                    continue
                ver = str(meta.get("version"))
                ver_counts[ver] += 1
                by_ver[ver].append(fp)

                fp_str = str(fp)
                tags = [str(t) for t in (meta.get("tags") or [])]
                if "Stickz - Legacy (Analog Presets)" in fp_str:
                    stickz_presets.append(fp)
                if "Acid Sound Kit" in fp_str:
                    acid_presets.append(fp)
                if "Clip" in tags:
                    clip_presets.append(fp)

    return by_ver, ver_counts, read_errors, stickz_presets, acid_presets, clip_presets


def _find_clip_keys(node: Any, prefix: str = "") -> list[tuple[str, Any]]:
    hits: list[tuple[str, Any]] = []
    if isinstance(node, dict):
        for k, v in node.items():
            kl = str(k).lower()
            path = f"{prefix}.{k}" if prefix else str(k)
            if "clip" in kl or "seq" in kl or "arp" in kl or "play" in kl:
                if not isinstance(v, (dict, list)) or len(str(v)) < 160:
                    hits.append((path, v))
            if isinstance(v, (dict, list)):
                hits.extend(_find_clip_keys(v, path))
    elif isinstance(node, list):
        for i, v in enumerate(node[:8]):
            if isinstance(v, (dict, list)):
                hits.extend(_find_clip_keys(v, f"{prefix}[{i}]"))
    return hits


def _disable_clips_in_tree(tree: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Best-effort inspect/disable clip playback flags in a decoded Serum 2 preset tree."""
    t = copy.deepcopy(tree)
    changes: list[str] = []

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            pp = node.get("plainParams")
            if isinstance(pp, dict):
                for k in list(pp.keys()):
                    kl = k.lower()
                    if "clip" in kl and ("enable" in kl or "on" in kl or "play" in kl or "active" in kl):
                        old = pp[k]
                        pp[k] = 0.0 if isinstance(old, float) else 0
                        changes.append(f"{path}.plainParams.{k}: {old} -> {pp[k]}")
            for k, v in list(node.items()):
                kl = str(k).lower()
                if kl in ("clipenabled", "clipplay", "clipactive", "clipsenabled"):
                    old = v
                    node[k] = False if isinstance(v, bool) else 0
                    changes.append(f"{path}.{k}: {old} -> {node[k]}")
                elif k != "plainParams" and isinstance(v, (dict, list)):
                    _walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, list):
            for i, v in enumerate(node):
                if isinstance(v, (dict, list)):
                    _walk(v, f"{path}[{i}]")

    _walk(t, "")
    return t, changes


def _render_fp(sess: BatchHostSession, note: int = 60, dur: float = 1.0, tail: float = 0.2) -> tuple[np.ndarray, float]:
    raw = sess.render_note(note, dur, tail, 100)
    proc = postprocess_audio(raw, sess.sample_rate)
    mono = to_mono_feature_sr(proc, sess.sample_rate)
    rms = float(np.sqrt(np.mean(mono ** 2)))
    fp = fingerprint(spectrogram(mono))
    return fp, rms


def _load_tree(sess: BatchHostSession, tree: dict[str, Any]) -> None:
    blob = serum2_preset_loader.convert_preset_tree(tree)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False, dir=_ascii_temp_dir()) as tf:
        tf.write(blob)
        tmp_state = tf.name
    try:
        sess._synth.load_state(tmp_state)
    finally:
        if os.path.exists(tmp_state):
            os.unlink(tmp_state)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config()
    if cfg.serum2_plugin_path is None or not cfg.serum2_plugin_path.exists():
        raise FileNotFoundError(f"Serum 2 plugin not found: {cfg.serum2_plugin_path}")

    roots = [lib.path.resolve() for lib in cfg.preset_libraries if lib.enabled and lib.path.is_dir()]
    by_ver, ver_counts, read_errors, stickz_presets, acid_presets, clip_presets = _scan_serumpresets(roots)

    print(f"Scanned .SerumPreset files: {sum(ver_counts.values())}, metadata read_errors={read_errors}")
    print("Version distribution:", dict(sorted(ver_counts.items())))

    sess = BatchHostSession("serum2", cfg.serum2_plugin_path, sample_rate=cfg.sample_rate)
    init_fp, init_rms = _render_fp(sess)
    print(f"INIT patch rendered: rms={init_rms:.4f}")

    prev_fp = init_fp
    version_results: list[dict[str, Any]] = []
    all_ok = read_errors == 0

    for ver in sorted(by_ver.keys()):
        cands = by_ver[ver]
        non_arp = [p for p in cands if not is_arp_preset({"preset_name": p.stem, "preset_path": str(p)})]
        ordered = non_arp + [p for p in cands if p not in non_arp]

        tested_for_ver = 0
        for p in ordered:
            if tested_for_ver >= 2:
                break
            try:
                _, tree = serum2_preset_loader.decode_preset_file(str(p))
                _load_tree(sess, tree)
                time.sleep(0.05)
                fp, rms = _render_fp(sess)
            except SilentRenderError:
                continue
            except Exception as exc:
                version_results.append({"version": ver, "preset": str(p), "ok": False, "error": str(exc)})
                all_ok = False
                tested_for_ver += 1
                continue

            cos_init = float(np.dot(fp, init_fp))
            cos_prev = float(np.dot(fp, prev_fp))
            ok = (cos_init < 0.99) and (cos_prev < 0.99)
            if not ok:
                all_ok = False
            version_results.append(
                {
                    "version": ver,
                    "preset": p.name,
                    "path": str(p),
                    "rms": round(rms, 4),
                    "cos_init": round(cos_init, 4),
                    "cos_prev": round(cos_prev, 4),
                    "ok": ok,
                }
            )
            print(
                f"  ver={ver:18s} | {p.name[:34]:34s} | cos_init={cos_init:.4f} | cos_prev={cos_prev:.4f} | ok={ok}"
            )
            prev_fp = fp
            tested_for_ver += 1

        if tested_for_ver == 0:
            version_results.append({"version": ver, "preset": str(ordered[0]), "ok": False, "error": "All candidates silent"})
            all_ok = False

    # External-WAV reference check
    ext_wav_results: list[dict[str, Any]] = []
    for pack_label, cands in (("Stickz - Legacy", stickz_presets), ("Acid Sound Kit", acid_presets)):
        non_arp = [p for p in cands if not is_arp_preset({"preset_name": p.stem, "preset_path": str(p)})]
        checked = 0
        for p in non_arp:
            if checked >= 4:
                break
            try:
                _, tree = serum2_preset_loader.decode_preset_file(str(p))
                _load_tree(sess, tree)
                time.sleep(0.1)
                fp, rms = _render_fp(sess)
                cos_init = float(np.dot(fp, init_fp))
                ok = cos_init < 0.99
                ext_wav_results.append({"pack": pack_label, "preset": p.name, "rms": round(rms, 4), "cos_init": round(cos_init, 4), "ok": ok})
                print(f"  ext_wav [{pack_label}] {p.name[:32]:32s} | cos_init={cos_init:.4f} | ok={ok}")
                checked += 1
            except SilentRenderError:
                ext_wav_results.append({"pack": pack_label, "preset": p.name, "ok": False, "error": "silent"})
                checked += 1
            except Exception as exc:
                ext_wav_results.append({"pack": pack_label, "preset": p.name, "ok": False, "error": str(exc)})
                checked += 1

    # Serum 2 Clip tree inspection & toggle test
    clip_results: list[dict[str, Any]] = []
    print(f"\nInspecting {min(3, len(clip_presets))} Clip-tagged presets (of {len(clip_presets)}):")
    for p in clip_presets[:3]:
        try:
            _, tree = serum2_preset_loader.decode_preset_file(str(p))
            top_keys = [k for k in tree.keys() if "clip" in k.lower() or "seq" in k.lower() or "arp" in k.lower()]
            clip_hits = _find_clip_keys(tree)
            # Also check specifically inside Clip / Main / Global keys
            clip_section_keys = list(tree["Clip"].keys()) if isinstance(tree.get("Clip"), dict) else None
            clip_plain = tree["Clip"].get("plainParams") if isinstance(tree.get("Clip"), dict) else None
            mod_tree, changes = _disable_clips_in_tree(tree)

            _load_tree(sess, tree)
            time.sleep(0.05)
            fp_orig, _ = _render_fp(sess)

            cos_diff = None
            toggle_ok = False
            if changes:
                _load_tree(sess, mod_tree)
                time.sleep(0.05)
                fp_mod, _ = _render_fp(sess)
                cos_diff = round(float(np.dot(fp_orig, fp_mod)), 4)
                toggle_ok = True

            rec = {
                "preset": p.name,
                "top_keys": top_keys,
                "clip_section_keys": clip_section_keys,
                "clip_plain_params": clip_plain,
                "sample_clip_hits": clip_hits[:20],
                "changes_applied": changes,
                "toggle_ok": toggle_ok,
                "cos_orig_vs_clip_off": cos_diff,
            }
            clip_results.append(rec)
            print(f"  {p.name}: top_keys={top_keys}, clip_section_keys={clip_section_keys}, clip_plain={clip_plain}, changes={changes}, cos_diff={cos_diff}")
        except Exception as exc:
            clip_results.append({"preset": p.name, "error": str(exc)})
            print(f"  {p.name}: error={exc}")

    report = {
        "serum2_loader_version": getattr(serum2_preset_loader, "__version__", "unknown"),
        "processor_format_version": getattr(serum2_preset_loader, "PROCESSOR_FORMAT_VERSION", None),
        "processor_product_version": getattr(serum2_preset_loader, "PROCESSOR_PRODUCT_VERSION", None),
        "total_serumpresets": int(sum(ver_counts.values())),
        "read_errors": read_errors,
        "version_distribution": dict(sorted(ver_counts.items())),
        "all_ok": all_ok,
        "version_results": version_results,
        "ext_wav_results": ext_wav_results,
        "clip_results": clip_results,
    }
    print(f"\nSERUM_GUARD ALL_OK={all_ok}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.json}")

    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
