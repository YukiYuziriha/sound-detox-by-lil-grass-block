# Serum Finder — Algorithm Improvement Progress Log

- **Current `FEATURE_VERSION`:** `3`
- **Current `CLAP_WEIGHT`:** `0.3`
- **Indexed library:** 3,999 presets (3,760 non-arp; 1,102 non-arp bass)
- **Benchmark protocol:** `eval_matching.py` (`seed=1234`, `n=200`, non-arp presets, non-anchor pitches, length `0.5–1.8s`, velocity `70–127`, MP3)

## Results Summary Table

| Stage | Feature Ver | 200-subset (T1 / T5 / T7) | Full library (T1 / T5 / T7) | Bass-low A0..D#2 (T1 / T5 / T7) | Notes |
| --- | --- | --- | --- | --- | --- |
| Stage 0 — Baseline | 3 | 92.5% / 98.0% / 98.5% | 75.5% / 88.0% / 90.5% | 56.5% / 74.0% / 77.5% | Initial baseline (`CLAP_WEIGHT=0.3`, `seed=1234`, `n=200`) |

## Stage Plan

- [done] **Stage 0 — Baseline:** Set up `docs/ALGO_PROGRESS.md`. Run the benchmark on the 200-preset subset, on the full library and on the bass subset (extend the benchmark with a `--bass-low` mode if it lacks one). Record the numbers.
- [pending] **Stage 1 — Collapse duplicate presets (no re-index):** Detect identical presets: same file hash, same Serum 1 FXP chunk, or same Serum 2 parameter tree, ignoring the name. Optionally treat fingerprint similarity > 0.99 at all anchors as a duplicate. Group them in `metadata.json`. In search, return one row per group, showing the other locations as "also in: ..." (extend the API response; keep old fields). Update the plugin row UI to show the extra locations compactly. Measure: count a hit if the true preset or any of its duplicates is returned.
- [pending] **Stage 2 — Parameter tuning with the benchmark:** Sweep, one at a time and then jointly on the best values: `CLAP_WEIGHT` (0–0.6), `MAX_SHIFT` (3–5), `WINDOW_SEC` (0.45–0.8), `N_SEGMENTS`, `DB_RANGE` (40–70), bins per octave (12/24), and how scores are aggregated across anchors (max vs. a soft-max / top-2 mean). Use cached anchor audio so sweeps don't re-render. Ship only clear wins. If the change needs a `FEATURE_VERSION` bump, hold it for the next batched re-index.
- [pending] **Stage 3 — Re-rank by re-rendering ("Refine"):** After the normal search, estimate the query's pitch (median YIN/pYIN over the sustained part), note length (onset to release) and loudness / velocity. Re-render the top 10–20 candidates with exactly that note, length and a velocity guess, using a crash-isolated render worker kept warm by the backend. Compare query vs. render with the same fingerprint (no shift search needed), maybe also a longer window, and re-order the candidates. Expose it as a backend option plus a plugin button "Refine" or an automatic second pass. Target: a large top-1 gain on near-duplicates and low basses, in <= 5 s. Measure on all three benchmark sets.
- [pending] **Stage 4 — Velocity and stability robustness (batched re-index):** Render anchors at two or three velocities (for example 80 / 100 / 127), or at least at 100 and 127 (max over them). For unstable presets, render each anchor twice: detect instability by the similarity between the two renders; store both or a mean fingerprint with lower-weighted time detail. Batch these with any Stage 2 changes into one `FEATURE_VERSION` bump. Ask the user before the full re-index, then run it and re-benchmark.
- [pending] **Stage 5 — Real-world samples:** Build a realistic test set first (2–4 note melodies and chords, reverb/delay, drum loops, cut tails, optional real samples). Then implement query preprocessing: cleanest single-note segment or note-wise voting, chord handling, optional source separation (Demucs, CPU). Measure on the realistic set and on the synthetic set (must not regress).
- [pending] **Stage 6 — Learned embedding (optional, larger):** Train a small audio encoder with a contrastive loss on log-CQT or log-mel. Compare against the current fingerprint and as a blend. Ship only if it beats the best previous pipeline on all benchmark sets, and plan the re-index with the user.

---

## Stage 0 — Baseline

### Plan
- Extend `.claude/skills/eval-matching/scripts/eval_matching.py` to report `top-7` alongside `top-1` and `top-5`, support `--subset K` (deterministic `K`-preset pool containing the queried presets), support `--bass-low` (bass presets bounced on non-anchor notes A0..D#2, MIDI 21..39), cache query CLAP embeddings in `clap_cache.npz` for fast re-scoring, and configure UTF-8 output on Windows.
- Update `.claude/skills/eval-matching/SKILL.md` with the new flags.
- Run three baseline evaluations with `-n 200 --seed 1234 --sweep`:
  1. Full library (`data/eval/stage0_full.json`)
  2. 200-preset subset (`--subset 200`, `data/eval/stage0_subset200.json`)
  3. Bass-low subset (`--bass-low`, `data/eval/stage0_bass_low.json`)
- Record all numbers, miss patterns, and next steps here before moving to Stage 1.

### What Was Done
- Extended `.claude/skills/eval-matching/scripts/eval_matching.py`:
  - Added `top-7` and `median rank` reporting to console output and JSON export.
  - Added `--subset K` to evaluate against a deterministic `K`-preset non-arp pool containing the queried presets.
  - Added `--bass-low` to bounce bass/sub/808/reese presets on low non-anchor notes A0..D#2 (MIDI 21..39, excluding anchors 24, 30, 36) into `data/eval/queries-bass-low-<seed>-<n>/`.
  - Added disk caching of per-query CLAP embeddings (`clap_cache.npz`, keyed by `clap_model` and file list) so re-scoring and `--subset` runs complete in seconds.
  - Configured UTF-8 `stdout`/`stderr` on Windows to avoid encoding crashes on non-ASCII preset names.
- Updated `.claude/skills/eval-matching/SKILL.md` with the new flags and cache layout.
- Ran all three baseline benchmarks (`FEATURE_VERSION=3`, `CLAP_WEIGHT=0.3`, `seed=1234`, `n=200`):
  - `.\.venv\Scripts\python.exe .claude\skills\eval-matching\scripts\eval_matching.py -n 200 --seed 1234 --sweep --show-misses 15 --json data/eval/stage0_full.json`
  - `.\.venv\Scripts\python.exe .claude\skills\eval-matching\scripts\eval_matching.py -n 200 --seed 1234 --subset 200 --sweep --show-misses 10 --json data/eval/stage0_subset200.json`
  - `.\.venv\Scripts\python.exe .claude\skills\eval-matching\scripts\eval_matching.py -n 200 --seed 1234 --bass-low --sweep --show-misses 15 --json data/eval/stage0_bass_low.json`

### Benchmark Results (`FEATURE_VERSION=3`, `CLAP_WEIGHT=0.3`, `seed=1234`, `n=200`)

#### Overall Breakdown

| Suite | Pool | Blended (`w=0.3`) T1 / T5 / T7 (med) | Fingerprint-only T1 / T5 / T7 (med) | CLAP-only T1 / T5 / T7 (med) | Serum 1 T1 / T5 / T7 | Serum 2 T1 / T5 / T7 |
| --- | --- | --- | --- | --- | --- | --- |
| 200-subset (`standard`) | 200 | **92.5% / 98.0% / 98.5%** (1) | 85.5% / 94.0% / 95.5% (1) | 60.5% / 80.5% / 82.5% (1) | 91.9% / 97.5% / 98.1% (160) | 95.0% / 100.0% / 100.0% (40) |
| Full library (`standard`) | 3760 | **75.5% / 88.0% / 90.5%** (1) | 74.5% / 82.5% / 83.5% (1) | 31.0% / 45.0% / 49.5% (8) | 74.4% / 86.2% / 89.4% (160) | 80.0% / 95.0% / 95.0% (40) |
| Bass-low (`A0..D#2`) | 3760 | **56.5% / 74.0% / 77.5%** (1) | 66.0% / 78.5% / 81.0% (1) | 9.5% / 16.0% / 19.5% (54) | 56.0% / 73.7% / 77.1% (175) | 60.0% / 76.0% / 80.0% (25) |

#### CLAP Weight Sweep (`T1 / T5 / T7`, median rank)

| `w` | 200-subset | Full library | Bass-low (`A0..D#2`) |
| --- | --- | --- | --- |
| `0.0` | 85.5% / 94.0% / 95.5% (1) | 74.5% / 82.5% / 83.5% (1) | **66.0%** / 78.5% / **81.0%** (1) |
| `0.1` | 90.0% / 97.5% / 97.5% (1) | **79.0%** / 87.0% / 88.5% (1) | 65.5% / **79.5%** / **81.0%** (1) |
| `0.2` | 91.5% / 98.0% / 98.0% (1) | 78.0% / **89.5%** / **90.5%** (1) | 60.0% / 78.5% / 79.5% (1) |
| `0.3` (current) | **92.5%** / 98.0% / 98.5% (1) | 75.5% / 88.0% / **90.5%** (1) | 56.5% / 74.0% / 77.5% (1) |
| `0.4` | 91.5% / **98.5%** / 98.5% (1) | 70.5% / 85.0% / 90.0% (1) | 50.0% / 69.0% / 73.5% (1) |
| `0.5` | 90.0% / 98.0% / **99.0%** (1) | 69.5% / 83.0% / 85.5% (1) | 47.0% / 64.5% / 70.0% (2) |
| `0.75` | 86.5% / 96.0% / 97.5% (1) | 64.0% / 79.0% / 83.0% (1) | 43.0% / 54.5% / 58.5% (4) |
| `1.0` | 85.5% / 94.5% / 96.5% (1) | 61.5% / 76.0% / 79.5% (1) | 37.0% / 50.5% / 54.0% (5) |

### Key Observations & Miss Analysis
1. **CLAP weight `0.3` hurts on full-library & low-bass queries:** While `w=0.3` was tuned on a 200-preset pool (where it peaks at 92.5% top-1), on the full 3,760 non-arp pool `w=0.1` already beats `w=0.3` on top-1 (+3.5pp: 79.0% vs 75.5%). On `bass-low` (A0..D#2), CLAP alone drops to 9.5% top-1 (median rank 54) because previews are rendered at C4 (MIDI 60), so `CLAP_WEIGHT=0.3` drags bass-low top-1 down by **9.5pp** (66.0% fingerprint-only -> 56.5% blended). Tuning `CLAP_WEIGHT` in Stage 2 (e.g. `0.1–0.2`) looks like an immediate win.
2. **Near-duplicates / pack variants:** Many misses are near-identical patches from the same series (e.g., `PAD Haze I -> PAD Haze II`, `[AM] Legendary ReeseBass UPD 27.01.2025 10 -> [AM] Legendary ReeseBass UPD 10.02.2025 1`, `BASS Sub I -> [AM] Legendary ReeseBass upd 20.01.2025 4`, `[AM] Legendary OtherBass` variants).
3. **Low notes & low velocity:** Worst misses skew heavily toward low MIDI notes (21–39) and low velocities (73–89). Note 21–23 falls below the lowest anchor C1 (MIDI 24), requiring upward pitch shift from the query to C1 and losing sub-fundamental bins below C1.
4. **No dead ends encountered:** All 200 standard queries and 200 bass-low queries rendered and scored cleanly with 0 crashes.

### Decisions & What Is Next
- **Stage 0 complete.** Cached query sets (`data/eval/queries-1234-200/` and `data/eval/queries-bass-low-1234-200/`) and CLAP caches are in place for reproducible cross-stage comparison.
- **Next:** **Stage 1 — Collapse duplicate presets (no re-index)**: detect exact/near-exact duplicates across packs (file hash, FXP chunk, Serum 2 parameter tree, optionally fingerprint similarity > 0.99 across anchors), group them in `metadata.json`, return one row per group with `"also in: ..."` in the API and compact UI row, and re-measure on all three benchmark sets.
