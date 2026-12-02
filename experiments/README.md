# Serum 2 batch preview experiment (Windows x64)

From the repository root, with `uv` installed and Serum 2 already installed and activated:

```powershell
uv run experiments/serum2_batch.py "D:\path\to\presets" "D:\path\to\preview-output" --limit 5
```

Replace both paths with local directories, and keep the output directory outside the source tree. Omit `--limit` to process the whole tree. `--plugin` overrides the standard Serum 2 VST3 location. The first run may download a Python runtime and packages; repeat with `uv run --offline` once dependencies are cached. The app does not install or activate Serum. This experiment handles `.SerumPreset` only, not `.fxp`.

The batch mirrors the source folder hierarchy, writes 48 kHz stereo float WAV, and continues after individual failures. Rerunning skips existing WAVs by path; use a fresh output directory to rerender modified presets. This is not a cache-invalidation system. A nonzero batch status means at least one render failed, not that successfully generated previews should be discarded.

On the test machine Serum 2.1.5 produced audio in DawDreamer but crashed during normal worker shutdown even when no preset was loaded. The smoke harness accepts a preview only after the WAV writer closes it, the supervisor ends the disposable worker and checks the full WAV. It does not repair plug-in teardown, promise sound fidelity to Bitwig, or support parallel runs. This is an experiment against the user's licensed installation, not packaged application code.
