---
name: eval-matching
description: Run the Serum Finder preset-matching accuracy benchmark (top-1 / top-5 / top-7, fingerprint-only, CLAP-only, optional CLAP-weight sweep, --subset, --bass-low). Use after any change to src/features.py, src/search.py, the CLAP blend weight, or the renderer, and before claiming a matching change is an improvement.
---

# Preset-matching benchmark

The script bounces N random indexed presets the way a user would: one note on a pitch that isn't an anchor, 0.5 to 1.8 s long, velocity 70 to 127, MP3-encoded. It then searches the index with each bounce and reports where the source preset ranks. Arp and sequence presets are left out, as in the plugin's default "Hide Arps".

## Run it

From the repo root, always using the venv interpreter:

```powershell
.\.venv\Scripts\python.exe .claude\skills\eval-matching\scripts\eval_matching.py
```

Useful flags:
- `-n 200 --seed 1234`: query count and seed (these are the defaults). Keep them fixed when comparing two versions.
- `--subset 200`: rank against a deterministic 200-preset subset containing the queried presets.
- `--bass-low`: query bass presets bounced on low non-anchor notes A0..D#2 (MIDI 21..39).
- `--sweep`: also reports top-1/top-5/top-7 for CLAP weights 0 to 1. Use this when tuning `PresetSearchEngine.CLAP_WEIGHT`.
- `--show-misses 20`: lists the worst top-1 misses with note, length, velocity and what won instead.
- `--json out.json`: writes per-query ranks so two runs can be diffed.
- `--rerender`: makes fresh bounces (and refreshes cached CLAP query embeddings). Use it only when the preset library or the renderer changed.

Query bounces are cached in `data/eval/queries-<seed>-<n>/` (or `data/eval/queries-bass-low-<seed>-<n>/` for `--bass-low`, gitignored). Later runs only re-run the search, which takes seconds once CLAP embeddings are cached.

## Workflow for a matching change

1. Run the benchmark on the current index **before** editing, so you have a baseline.
2. Make the change. If it affects fingerprints (anything in `src/features.py` beyond comments), bump `FEATURE_VERSION`.
3. Re-index: `.\.venv\Scripts\python.exe -m src.indexer`. This is slow because every preset is re-rendered. Ask the user before starting it.
   The benchmark exits with "no usable index" until the re-index finishes.
4. Re-run with the same `-n` and `--seed` and compare against the baseline.
5. If the headline numbers moved, update them in the README ("How Matching Works") and in the comment on `CLAP_WEIGHT` in `src/search.py`.

## Reading the results

- Report blended top-1 and top-5, and how they changed from the baseline. Differences of about 1 to 2 points on 200 queries are within noise.
   Treat a change as a real improvement only when it holds across a second seed.
- If the fingerprint-only and blended numbers diverge, the CLAP weight is the next thing to tune.
- In the misses list, look for patterns (bass notes, very short notes, Serum 2 only) rather than single presets.
