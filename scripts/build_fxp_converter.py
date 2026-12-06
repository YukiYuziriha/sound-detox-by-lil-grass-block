"""Build the pinned FXP converter for a local Windows installer, not redistribution."""

from pathlib import Path
import os
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.legacy_converter import CONVERTER_REVISION

URL = "https://github.com/pycabbage/flp-extract-fxp.git"
TARGET = "x86_64-pc-windows-msvc"


def run(*args: str, cwd: Path, capture: bool = False, env: dict | None = None) -> str:
    return subprocess.run(args, cwd=cwd, check=True, text=True, env=env,
                          stdout=subprocess.PIPE if capture else None).stdout or ""


def main() -> None:
    if os.name != "nt" or len(sys.argv) != 2:
        raise SystemExit("Usage on Windows: build_fxp_converter.py BUILD_DIRECTORY")
    root = Path(sys.argv[1]).resolve() / "fxp-converter"
    source = root / CONVERTER_REVISION
    source.mkdir(parents=True, exist_ok=True)
    if not (source / ".git").is_dir():
        run("git", "init", cwd=source)
    have_commit = subprocess.run(["git", "cat-file", "-e", f"{CONVERTER_REVISION}^{{commit}}"],
                                 cwd=source, stderr=subprocess.DEVNULL).returncode == 0
    if not have_commit:
        run("git", "fetch", "--depth", "1", URL, CONVERTER_REVISION, cwd=source)
    run("git", "checkout", "--detach", CONVERTER_REVISION, cwd=source)
    if (run("git", "rev-parse", "HEAD", cwd=source, capture=True).strip() != CONVERTER_REVISION
            or run("git", "status", "--porcelain", "--untracked-files=all", cwd=source, capture=True)):
        raise RuntimeError(f"FXP converter source is not a clean checkout of {CONVERTER_REVISION}")

    env = os.environ.copy()
    env.pop("ZSTD_SYS_USE_PKG_CONFIG", None)
    target_dir = root / "cargo-target"
    run("cargo", "build", "--locked", "--release", "--bin", "flp-extract-fxp",
        "--target", TARGET, "--target-dir", str(target_dir), cwd=source, env=env)
    print(f"Pinned FXP converter built: {target_dir / TARGET / 'release' / 'flp-extract-fxp.exe'}")


if __name__ == "__main__":
    main()
