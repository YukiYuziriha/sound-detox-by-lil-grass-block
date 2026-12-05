"""Bundle VST3, ONNX model, and Python backend into a zip RCDATA payload for SerumFinderSetup.exe."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import zipfile


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--vst3-dir", type=Path, required=True)
    ap.add_argument("--out-zip", type=Path, required=True)
    ap.add_argument("--out-rc", type=Path, required=True)
    args = ap.parse_args()

    repo = args.repo_root.resolve()
    vst3 = args.vst3_dir.resolve()
    if not vst3.is_dir():
        raise FileNotFoundError(f"Missing VST3 bundle directory: {vst3}")

    entries: list[tuple[str, bytes]] = []

    for f in sorted(vst3.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix.lower() in {".tmp", ".pdb", ".ilk", ".exp", ".lib"}:
            continue
        rel = Path("Serum Finder.vst3") / f.relative_to(vst3)
        entries.append((rel.as_posix(), f.read_bytes()))

    onnx_path = repo / "models" / "timbre_encoder_v2.onnx"
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")
    entries.append(("models/timbre_encoder_v2.onnx", onnx_path.read_bytes()))

    for name in ("config.py", "server.py", "index_library.py", "requirements.txt"):
        p = repo / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing runtime file: {p}")
        entries.append((name, p.read_bytes()))

    src_dir = repo / "src"
    for p in sorted(src_dir.glob("*.py")):
        if p.name == "preprocess.py":
            continue  # opt-in research/eval module, unused by runtime backend
        entries.append((f"src/{p.name}", p.read_bytes()))

    hasher = hashlib.sha256()
    for arcname, data in sorted(entries, key=lambda x: x[0]):
        hasher.update(arcname.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(data)
    digest = hasher.hexdigest()
    entries.append(("payload_version.txt", f"{digest}\n".encode("utf-8")))

    args.out_zip.parent.mkdir(parents=True, exist_ok=True)
    args.out_rc.parent.mkdir(parents=True, exist_ok=True)
    zip_fwd = args.out_zip.resolve().as_posix()
    rc_text = (
        f"// sha256: {digest}\n"
        "#undef WIN32_LEAN_AND_MEAN\n"
        "#define WIN32_LEAN_AND_MEAN\n"
        "#include <windows.h>\n\n"
        "VS_VERSION_INFO VERSIONINFO\n"
        "FILEVERSION  1,0,0,0\n"
        "BEGIN\n"
        "  BLOCK \"StringFileInfo\"\n"
        "  BEGIN\n"
        "    BLOCK \"040904E4\"\n"
        "    BEGIN\n"
        "      VALUE \"CompanyName\",  \"SerumFinder\\0\"\n"
        "      VALUE \"FileDescription\",  \"SerumFinderSetup\\0\"\n"
        "      VALUE \"FileVersion\",  \"1.0.0\\0\"\n"
        "      VALUE \"ProductName\",  \"SerumFinderSetup\\0\"\n"
        "      VALUE \"ProductVersion\",  \"1.0.0\\0\"\n"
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

    tmp_zip = args.out_zip.with_suffix(".zip.tmp")
    fixed_dt = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, data in entries:
            zi = zipfile.ZipInfo(arcname, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
    os.replace(tmp_zip, args.out_zip)

    args.out_rc.write_text(rc_text, encoding="utf-8")

    zip_mb = args.out_zip.stat().st_size / (1024 * 1024)
    print(f"Packed standalone payload: {len(entries)} files, {zip_mb:.2f} MB (sha256={digest[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
