# Sound Detox development guidelines

Adapted from the sibling Heaven repository (`../plug1/AGENTS.md`). `CLAUDE.md` and `GEMINI.md` point here. Apply these rules to all work in this repository, including delegated tasks.

## Product and interface

- Build a practical audio tool. Prefer obvious actions, useful defaults, and honest status. Do not make the user classify inputs the app can reliably identify. Reuse shared UI components and sizing tokens; check text fit with real fonts, narrow and wide layouts, and Windows DPI scaling.
- Preserve host shortcuts. Ordinary controls should not take over transport keys; acquire focus only for deliberate input and release it on commit/cancel when applicable.
- Ask only when a consequential design decision is unclear, especially destructive workflows, sonic goals, or major UI/architecture changes. A request for a plan is not permission to implement it.
- Keep audio processing, host state and presentation separate. Do not allocate, lock, do I/O, or touch UI objects in the audio callback. Preserve identifiers, state recall and library settings unless a change explicitly requires migration.
- Never overwrite or modify original samples or presets without explicit permission. Do not launch or terminate the user's DAW, overwrite a loaded bundle, or bypass a lock; ask the user to close the host when needed.

## Validate, commit and push without a reminder

- For completed changes, validate, commit, and push to the existing GitHub repository as part of delivery. Do not stop after editing or rebuilding and wait for a separate push request. Respect an explicit instruction to keep work local or not to commit. Do not stage unrelated user work, change remotes, or force-push.
- Documentation and tooling-only changes still get relevant lightweight checks, a commit, and a push. Do not rebuild, repackage, install, or bump the release version unless the change warrants it.
- For changes affecting the shipped plugin, backend, or installer, rebuild the affected Windows output and run focused tests before pushing. For installer-affecting changes the Windows build must end with `OK: SerumFinderSetup.exe ...`. Review macOS paths, platform guards and LF shell-script line endings; verify the Windows and macOS Actions jobs for the pushed commit. If CI has not finished, report its actual state and link rather than claiming success. Fix failures caused by the change.
- Verify UI changes in the running UI where practical, not just by compiling. Verify user-visible metadata and installer contents against the actual artifact. Distinguish tests, GUI checks and tests in the user's DAW. If blocked, state what passed and what remains.
- Never commit installers, plugin bundles, generated payloads, build trees, machine-local tools, private sounds or credentials. Check `git status --short` and staged paths before committing. Keep the existing pre-push check enabled (`git config core.hooksPath .githooks`); do not bypass it. GitHub Actions builds artifacts; public release publication is a separate manual step after validation and license review.
- Windows payloads must not include macOS bundles or binaries; macOS payloads must not include Windows bundles or binaries. Keep the payload checks in the build scripts and CI.

## Windows resource limits

- All local Windows configure/build/test/benchmark commands, including subagents', must use Heaven's `tools/Invoke-HalfCpu.ps1` in a dedicated 64-bit PowerShell process. In this workspace it lives at `../plug1/tools/Invoke-HalfCpu.ps1` relative to the Sound Detox repo. If the sibling checkout is absent, obtain the wrapper from the [Heaven repo](https://github.com/YukiYuziriha/heaven-by-lil-grass-block) before running local builds or tests. If the wrapper refuses the topology, report it and stop; do not run unrestricted. Parallel agents use the same wrapper and CPU subset. Do not override job counts. The CPU affinity limits eligible logical processors, not the instantaneous Task Manager percentage.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build_windows.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 uv run --no-project --python 3.12 --with-requirements requirements.txt python -m unittest discover -s tests
```

## GUI testing and captures

- Always use the non-primary second monitor when available. At the start of each GUI test or capture session, enumerate the actual connected displays, primary flags, work areas, and DPI/scaling. Place only test windows on the selected display before interaction or capture, inside its work area; respect negative coordinates and keep owned dialogs and popups there too.
- Never move the user's DAW or unrelated windows, change display settings, or assume a display number. If there is no second monitor, explicitly report primary-monitor fallback. Label offscreen snapshots and automated tests as such.

Finish with what changed, what was actually verified, the pushed commit if applicable, and only the steps the user still needs to take.
