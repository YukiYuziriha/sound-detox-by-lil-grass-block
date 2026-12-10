"""Bundle Sound Detox's plugin, ONNX model, Python backend and local Windows tools."""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import struct
import sys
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


def _read_windows_x64_binary(path: Path) -> bytes:
    binary = path.read_bytes()
    if binary[:2] == b"MZ" and len(binary) >= 0x40:
        pe_offset, = struct.unpack_from("<I", binary, 0x3C)
        if binary[pe_offset:pe_offset + 6] == b"PE\0\0\x64\x86":
            return binary
    raise ValueError(f"Expected a Windows x64 binary: {path}")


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
    ap.add_argument("--clap-file", type=Path)
    ap.add_argument("--clap-source-dir", type=Path)
    ap.add_argument("--standalone-file", type=Path)
    ap.add_argument("--out-zip", type=Path, required=True)
    ap.add_argument("--out-rc", type=Path, default=None)
    ap.add_argument("--version", default="1.3.0")
    ap.add_argument("--local-fxp-build-dir", type=Path, default=None)
    args = ap.parse_args()
    windows_inputs = (args.clap_file, args.clap_source_dir, args.standalone_file)
    if args.out_rc is not None:
        if args.au_dir is not None or None in windows_inputs:
            ap.error("A Windows payload requires CLAP, its license source directory, and Standalone, and cannot include AU")
    elif any(path is not None for path in windows_inputs):
        ap.error("Windows CLAP and Standalone files require --out-rc")

    repo = args.repo_root.resolve()
    vst3 = args.vst3_dir.resolve()
    if not vst3.is_dir():
        raise FileNotFoundError(f"Missing VST3 bundle directory: {vst3}")

    fonts = repo / "plugin" / "Resources" / "fonts"
    entries: list[tuple[str, bytes, int]] = [
        ("licenses/SoundDetox-AGPL.txt", (repo / "LICENSE").read_bytes(), 0o644),
        ("licenses/Lilex-OFL.txt", (fonts / "Lilex-OFL.txt").read_bytes(), 0o644),
        ("licenses/Unbounded-OFL.txt", (fonts / "OFL.txt").read_bytes(), 0o644),
        ("licenses/BasicPitch-LICENSE.txt", (repo / "models" / "BasicPitch-LICENSE.txt").read_bytes(), 0o644),
        ("licenses/BasicPitch-NOTICE.txt", (repo / "models" / "BasicPitch-NOTICE.txt").read_bytes(), 0o644),
    ]
    _collect_bundle_entries(vst3, "Sound Detox.vst3", entries)

    if args.out_rc is not None:
        entries.append(("Sound Detox.clap", _read_windows_x64_binary(args.clap_file), 0o755))
        entries.append(("SoundDetox.exe", _read_windows_x64_binary(args.standalone_file), 0o755))
        for name, source in (("clap-juce-extensions", "LICENSE.md"),
                             ("clap", "clap-libs/clap/LICENSE"),
                             ("clap-helpers", "clap-libs/clap-helpers/LICENSE")):
            entries.append((f"licenses/{name}.txt", (args.clap_source_dir / source).read_bytes(), 0o644))

    if args.au_dir is not None:
        au = args.au_dir.resolve()
        if not au.is_dir():
            raise FileNotFoundError(f"Missing AU component directory: {au}")
        _collect_bundle_entries(au, "Sound Detox.component", entries)

    for model in ("timbre_encoder_v3.onnx", "basic_pitch_nmp.onnx"):
        onnx_path = repo / "models" / model
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
        entries.append((f"models/{model}", onnx_path.read_bytes(), 0o644))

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

    if args.local_fxp_build_dir is not None:
        if args.out_rc is None or args.au_dir is not None or os.environ.get("GITHUB_ACTIONS") == "true":
            ap.error("The FXP converter may only be bundled into a local Windows installer")
        sys.path.insert(0, str(repo))
        from src.legacy_converter import CONVERTER_REVISION

        build = args.local_fxp_build_dir / "fxp-converter"
        converter = build / "cargo-target/x86_64-pc-windows-msvc/release/flp-extract-fxp.exe"
        entries.append(("tools/flp-extract-fxp.exe", _read_windows_x64_binary(converter), 0o755))
        entries.append(("tools/flp-extract-fxp-LICENSE.txt", (build / CONVERTER_REVISION / "LICENSE").read_bytes(), 0o644))
        entries.append(("tools/flp-extract-fxp-SOURCE.txt", (
            f"https://github.com/pycabbage/flp-extract-fxp/tree/{CONVERTER_REVISION}\n"
            "Built from the pinned source for local use; not cleared for redistribution.\n"
        ).encode("utf-8"), 0o644))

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
            f"FILEVERSION  {args.version.replace('.', ',')},0\n"
            f"PRODUCTVERSION  {args.version.replace('.', ',')},0\n"
            "BEGIN\n"
            "  BLOCK \"StringFileInfo\"\n"
            "  BEGIN\n"
            "    BLOCK \"040904E4\"\n"
            "    BEGIN\n"
            "      VALUE \"CompanyName\",  \"lil grass block\\0\"\n"
            "      VALUE \"FileDescription\",  \"Sound Detox Setup\\0\"\n"
            f'      VALUE "FileVersion",  "{args.version}\\0"\n'
            "      VALUE \"ProductName\",  \"Sound Detox Setup\\0\"\n"
            f'      VALUE "ProductVersion",  "{args.version}\\0"\n'
            "    END\n"
            "  END\n\n"
            "  BLOCK \"VarFileInfo\"\n"
            "  BEGIN\n"
            "    VALUE \"Translation\", 0x409, 1252\n"
            "  END\n"
            "END\n\n"
            f'101 RCDATA "{zip_fwd}"\n'
        )
        if args.out_rc.is_file() and args.out_rc.read_text(encoding="utf-8") == rc_text and _zip_has_version(args.out_zip, digest):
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
