"""Bundle VST3/AU (Serum Finder + Serum Finder Capture), the desktop app, ONNX model, and Python backend into a zip payload for SerumFinderSetup."""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
from pathlib import Path
import zipfile

_SKIP_SUFFIXES = {".tmp", ".pdb", ".ilk", ".exp", ".lib"}
_SKIP_NAMES = {".ds_store"}


def _collect_bundle_entries(
    bundle_dir: Path,
    bundle_root_name: str,
    entries: list[tuple[str, bytes, int]],
) -> None:
    for f in sorted(bundle_dir.rglob("*")):
        if not f.is_file():
            continue
        if f.name.lower() in _SKIP_NAMES or f.suffix.lower() in _SKIP_SUFFIXES:
            continue
        rel = Path(bundle_root_name) / f.relative_to(bundle_dir)
        mode = stat.S_IMODE(f.stat().st_mode)
        entries.append((rel.as_posix(), f.read_bytes(), mode))


def _zip_has_version(zip_path: Path, expected_digest: str) -> bool:
    if not zip_path.is_file():
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return zf.read("payload_version.txt").decode("utf-8").strip() == expected_digest
    except (OSError, KeyError, zipfile.BadZipFile, UnicodeDecodeError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--vst3-dir", type=Path, required=True)
    ap.add_argument("--au-dir", type=Path, default=None)
    ap.add_argument("--capture-vst3-dir", type=Path, default=None, help="'Serum Finder Capture.vst3' (audio effect)")
    ap.add_argument("--capture-au-dir", type=Path, default=None, help="'Serum Finder Capture.component' (macOS)")
    ap.add_argument(
        "--app-path",
        type=Path,
        default=None,
        help="Standalone desktop app: 'Serum Finder.exe' (Windows) or the 'Serum Finder.app' bundle (macOS)",
    )
    ap.add_argument("--out-zip", type=Path, required=True)
    ap.add_argument("--out-rc", type=Path, default=None)
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    vst3 = args.vst3_dir.resolve()
    if not vst3.is_dir():
        raise FileNotFoundError(f"Missing VST3 bundle directory: {vst3}")

    entries: list[tuple[str, bytes, int]] = []
    _collect_bundle_entries(vst3, "Serum Finder.vst3", entries)

    if args.au_dir is not None:
        au = args.au_dir.resolve()
        if not au.is_dir():
            raise FileNotFoundError(f"Missing AU component directory: {au}")
        _collect_bundle_entries(au, "Serum Finder.component", entries)

    for opt, root_name in (
        (args.capture_vst3_dir, "Serum Finder Capture.vst3"),
        (args.capture_au_dir, "Serum Finder Capture.component"),
    ):
        if opt is None:
            continue
        bundle = opt.resolve()
        if not bundle.is_dir():
            raise FileNotFoundError(f"Missing capture plugin bundle: {bundle}")
        _collect_bundle_entries(bundle, root_name, entries)

    if args.app_path is not None:
        app = args.app_path.resolve()
        if app.is_dir():
            _collect_bundle_entries(app, "Serum Finder.app", entries)
        elif app.is_file():
            entries.append(("Serum Finder.exe", app.read_bytes(), 0o755))
        else:
            raise FileNotFoundError(f"Missing standalone app: {app}")

    for model_name in ("timbre_encoder_v3.onnx", "basic_pitch_nmp.onnx"):
        onnx_path = repo / "models" / model_name
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
        entries.append((f"models/{model_name}", onnx_path.read_bytes(), 0o644))

    for name in ("config.py", "server.py", "index_library.py", "requirements.txt"):
        p = repo / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing runtime file: {p}")
        entries.append((name, p.read_bytes(), 0o644))

    src_dir = repo / "src"
    for p in sorted(src_dir.glob("*.py")):
        if p.name == "preprocess.py":
            continue  # opt-in research/eval module, unused by runtime backend
        entries.append((f"src/{p.name}", p.read_bytes(), 0o644))

    hasher = hashlib.sha256()
    for arcname, data, _mode in sorted(entries, key=lambda x: x[0]):
        hasher.update(arcname.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(data)
    digest = hasher.hexdigest()
    entries.append(("payload_version.txt", f"{digest}\n".encode("utf-8"), 0o644))

    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    rc_text: str | None = None
    if args.out_rc is not None:
        args.out_rc.parent.mkdir(parents=True, exist_ok=True)
        zip_fwd = args.out_zip.resolve().as_posix()
        rc_text = (
            f"// sha256: {digest}\n"
            "#undef WIN32_LEAN_AND_MEAN\n"
            "#define WIN32_LEAN_AND_MEAN\n"
            "#include <windows.h>\n\n"
            "VS_VERSION_INFO VERSIONINFO\n"
            "FILEVERSION  1,5,1,0\n"
            "BEGIN\n"
            "  BLOCK \"StringFileInfo\"\n"
            "  BEGIN\n"
            "    BLOCK \"040904E4\"\n"
            "    BEGIN\n"
            "      VALUE \"CompanyName\",  \"SerumFinder\\0\"\n"
            "      VALUE \"FileDescription\",  \"SerumFinderSetup\\0\"\n"
            "      VALUE \"FileVersion\",  \"1.5.1\\0\"\n"
            "      VALUE \"ProductName\",  \"SerumFinderSetup\\0\"\n"
            "      VALUE \"ProductVersion\",  \"1.5.1\\0\"\n"
            "    END\n"
            "  END\n\n"
            "  BLOCK \"VarFileInfo\"\n"
            "  BEGIN\n"
            "    VALUE \"Translation\", 0x409, 1252\n"
            "  END\n"
            "END\n\n"
            f'101 RCDATA "{zip_fwd}"\n'
        )
        if args.out_zip.is_file() and args.out_rc.is_file() and args.out_rc.read_text(encoding="utf-8") == rc_text:
            zip_mb = args.out_zip.stat().st_size / (1024 * 1024)
            print(f"Standalone payload up to date: {len(entries)} files, {zip_mb:.2f} MB (sha256={digest[:12]})")
            return 0
    elif _zip_has_version(args.out_zip, digest):
        zip_mb = args.out_zip.stat().st_size / (1024 * 1024)
        print(f"Standalone payload up to date: {len(entries)} files, {zip_mb:.2f} MB (sha256={digest[:12]})")
        return 0

    tmp_zip = args.out_zip.with_suffix(".zip.tmp")
    fixed_dt = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, data, mode in entries:
            zi = zipfile.ZipInfo(arcname, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(zi, data)
    os.replace(tmp_zip, args.out_zip)

    if args.out_rc is not None and rc_text is not None:
        args.out_rc.write_text(rc_text, encoding="utf-8")

    zip_mb = args.out_zip.stat().st_size / (1024 * 1024)
    print(f"Packed standalone payload: {len(entries)} files, {zip_mb:.2f} MB (sha256={digest[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
