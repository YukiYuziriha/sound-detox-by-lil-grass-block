# Agent rules for Serum Finder

Instructions for any AI agent (Claude, Gemini, Codex, Cursor, ...) working in this repo.
`CLAUDE.md` and `GEMINI.md` import this file; edit rules here only.

## Read the bug history first

Before any work on the plugin, the installer, the backend (`server.py`, `src/`), `requirements.txt`
or the build scripts, read [BUG_HISTORY.md](BUG_HISTORY.md) in the project root. It lists the bugs
already fixed, their real causes and the rules that keep them fixed (Cyrillic paths, Intel Macs,
Rosetta, inherited DAW handles, CPU / memory limits while indexing, line endings, ...).
Do not undo or repeat any of them. After fixing a new bug, add an entry there (symptom, cause,
fix commit, rule). The file is local and git-ignored; if it is missing, ask the owner for it.

## Build outputs never go into git

- Installers and plugin bundles are built by GitHub Actions
  ([.github/workflows/build-installers.yml](.github/workflows/build-installers.yml)) and published
  to the `latest` GitHub Release. Do not commit them.
- Never stage `SerumFinderSetup.exe`, `Serum Finder.vst3/`, `*.component/`, `*.app/`, `*.dmg`,
  `payload.zip`, `dist/`, `plugin/build*/`. They are in `.gitignore`; never use `git add -f` on them.
- The local `SerumFinderSetup.exe` and `Serum Finder.vst3/` in the project root are the owner's
  local Windows test build. Leave them on disk; do not delete them and do not commit them.
- Before every commit, run `git status --short` and check that no build output is staged.

## Rebuild before every push that touches the installer

"Installer sources" = anything packed into the installers: `plugin/**`, `src/*.py`, `server.py`,
`config.py`, `index_library.py`, `requirements.txt`, `models/timbre_encoder_v2.onnx`,
plus `scripts/build_macos.sh` and the workflow file.

If the commits you are about to push change any of these:

1. **Windows (local, before pushing):** rebuild and verify.
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
   ```
   It must end with `OK: SerumFinderSetup.exe ...`. A failing build blocks the push.
2. **macOS (cannot be built on the owner's machine; there is no Mac):** read every change for
   macOS impact before pushing: `#if JUCE_MAC` / `JUCE_WINDOWS` branches in
   `plugin/Installer/Main.cpp` and `plugin/Source/`, the `elseif(APPLE)` block in
   `plugin/CMakeLists.txt`, `scripts/build_macos.sh`, and macOS paths in `config.py` / `server.py`.
   Windows-only code (registry, `.exe`, `\\` paths, PowerShell) must stay behind a Windows guard,
   and macOS shell scripts must keep LF line endings.
   The macOS CI job then runs `scripts/validate_macos_plugins.sh` (auval + pluginval on the AU and
   VST3, natively and as x86_64 under Rosetta) and `scripts/smoke_backend.sh` (Intel-Mac wheel check,
   pip install, imports, `/health`). Treat a failure there as a real macOS bug, not CI noise; its
   logs are in the `SerumFinder-macOS-validation-logs` artifact. `scripts/smoke_backend.sh` also runs
   on Windows (Git Bash); `SMOKE_VENV_PYTHON=.venv/Scripts/python.exe` reuses the local venv.
3. **After pushing:** confirm the "Build Installers (Windows & macOS)" Actions run for that commit
   finished with `success` and that the `latest` release now has both `SerumFinderSetup.exe` and
   `SerumFinderSetup-macOS.dmg`. Without `gh`:
   ```
   curl -s "https://api.github.com/repos/eternalyouthy/serum-finder/actions/runs?per_page=3"
   ```
   If the macOS job failed, fix it and push again; do not leave `main` with a broken macOS build.

The pre-push hook in [.githooks/pre-push](.githooks/pre-push) enforces the "no build outputs" rule and,
on Windows, blocks pushing installer changes while the local `SerumFinderSetup.exe` is older than
those sources. Enable it once per clone: `git config core.hooksPath .githooks`. Never bypass it
with `--no-verify`.

## Payload must match the platform

- The macOS `.dmg` must contain only macOS binaries (Universal `arm64` + `x86_64` VST3, AU, setup
  app) plus the model and Python backend. No `x86_64-win`, `.exe`, `.dll`, `.ico`.
- The Windows `.exe` must contain only the Windows VST3. No `.component`, `Contents/MacOS/`, `.icns`.
- Both checks run in CI (`scripts/build_macos.sh` and the Windows job) and in `scripts/build_windows.ps1`.
  Keep them when editing those files.
- The macOS DMG is larger than the Windows exe because every macOS binary is Universal (two
  architectures) and it ships both VST3 and AU. That is expected.
