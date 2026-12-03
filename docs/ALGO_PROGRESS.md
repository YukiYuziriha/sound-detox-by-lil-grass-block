# Serum Finder — Algorithm Improvement Progress Log

- **Current `FEATURE_VERSION`:** `3`
- **Current `CLAP_WEIGHT`:** `0.3` (register-aware ramp `0.08..0.30`, `ANCHOR_SOFTMAX_TAU=0.05`)
- **Indexed library:** 3,999 presets (3,760 non-arp; 1,102 non-arp bass)
- **Benchmark protocol:** `eval_matching.py` (`seed=1234`, `n=200`, non-arp presets, non-anchor pitches, length `0.5–1.8s`, velocity `70–127`, MP3)

## Results Summary Table

| Stage | Feature Ver | 200-subset (T1 / T5 / T7) | Full library (T1 / T5 / T7) | Bass-low A0..D#2 (T1 / T5 / T7) | Notes |
| --- | --- | --- | --- | --- | --- |
| Stage 0 — Baseline | 3 | 92.5% / 98.0% / 98.5% | 75.5% / 88.0% / 90.5% | 56.5% / 74.0% / 77.5% | Initial baseline (`CLAP_WEIGHT=0.3`, `seed=1234`, `n=200`) |
| Stage 1 — Collapse duplicates | 3 | 92.5% / 98.0% / 98.5% | 75.5% / 88.0% / 90.5% | 56.5% / 74.0% / 77.5% | 6 duplicate groups collapsed (no re-index); bass-low fp-only T1 +0.5% (66.0% -> 66.5%) |
| Stage 2 — Parameter tuning | 3 | 94.0% / 97.5% / 98.0% | 79.0% / 88.5% / 91.0% | 67.5% / 80.5% / 82.5% | Softmax anchor agg (`tau=0.05`) + register-aware CLAP (`0.08..0.30`); `bass-low` +11.0 pp T1, `full` +3.5 pp T1 |

## Stage Plan

- [done] **Stage 0 — Baseline:** Set up `docs/ALGO_PROGRESS.md`. Run the benchmark on the 200-preset subset, on the full library and on the bass subset (`--bass-low`). Record the numbers.
- [done] **Stage 1 — Collapse duplicate presets (no re-index):** Detect identical presets: same file hash, same Serum 1 FXP chunk, or same Serum 2 parameter tree, ignoring the name. Optionally treat fingerprint similarity > 0.99 at all anchors as a duplicate. Group them in `metadata.json`. In search, return one row per group, showing the other locations as "also in: ..." (extend the API response; keep old fields). Update the plugin row UI to show the extra locations compactly. Measure: count a hit if the true preset or any of its duplicates is returned.
- [done — pre-revision] **Search-time parameter tuning (`05348f6`):** Tuned `ANCHOR_SOFTMAX_TAU=0.05` and register-aware `CLAP_WEIGHT` (`0.08..0.30`). Further hand-tuning of `src/features.py` internals and multi-velocity anchor rendering were dropped in favor of Stage 2.
- [in_progress] **Stage 2 — Learned timbre embedding:** Follow `docs/model-training-prompt.md` and track sub-stages in `docs/MODEL_TRAINING.md` (pack-level held-out split, dataset generation including factory + mutated + random patches, velocity/length/pitch/instability/reverb/noise/drum augmentations, contrastive training, evaluation, and blend tuning).
- [pending] **Stage 3 — Real-world samples (query preprocessing):** Build a realistic test set first (2–4 note melodies and chords, reverb/delay, drum loops, cut tails, optional real samples). Then implement query preprocessing: cleanest single-note segment or note-wise voting, chord handling, optional source separation (Demucs, CPU). Measure on the realistic set and on the synthetic set (must not regress).
- [pending — conditional] **Stage 4 — Re-rank by re-rendering ("Refine"), only if needed:** Decide from the numbers after Stages 2–3. If the true preset is still often #2..#7 behind near-duplicates, estimate pitch/length/velocity, re-render top 10–20 candidates via a warm worker, and re-rank in <= 5 s. Otherwise document why skipped.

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

---

## Stage 1 — Collapse Duplicate Presets (No Re-index)

### Plan
- Add `src/duplicates.py` to detect duplicates by:
  1. Raw file SHA-256 hash;
  2. Serum 1 decompressed FXP chunk SHA-256 hash;
  3. Serum 2 parameter tree SHA-256 hash (stripping metadata/name keys);
  4. Acoustic fingerprint similarity `> 0.99` across all 10 anchors (`min_anchor_sim > 0.99`).
- Cache `file_hash` and `content_hash` in SQLite `presets.db` and export `group_id` per preset + `duplicate_groups` into `metadata.json` via `PresetIndexer.export_index()` (no re-render / no `FEATURE_VERSION` bump; add `--export-only` CLI flag).
- Update `PresetSearchEngine.search()` to filter by `synth_filter` and `exclude_arps` first, collapse valid results by `group_id` (keeping the highest-scoring member), and extend each result item with `"group_id"`, `"also_in"`, and `"also_in_text"` while keeping all existing fields intact.
- Update `eval_matching.py` to count a hit if the target preset or any member of its group is returned (with `--no-collapse` toggle for comparison).
- Update `BackendClient` + `PluginEditor` row UI to show `+N` duplicate badge and `"also in: ..."` subtitle + tooltip, rebuild `SerumFinder_VST3` and `SerumFinderSetup`.
- Export updated `metadata.json`, run unit verification + all 3 benchmarks (`seed=1234`, `n=200`), record results, commit, and push.

### What Was Done
- Created `src/duplicates.py`:
  - `compute_preset_hashes()` computes raw file SHA-256 plus synth-normalized content hash (decompressed Serum 1 FXP chunk or Serum 2 parameter tree with metadata/name keys stripped).
  - `group_duplicates()` merges presets via Union-Find across identical file hashes, identical content hashes, and all-anchor fingerprint cosine similarity `> 0.99` (`min_anchor_sim > 0.99`).
- Updated `src/indexer.py`:
  - Lazily added `file_hash` and `content_hash` columns to SQLite `presets.db` without changing `FEATURE_VERSION` or triggering re-renders.
  - Updated `export_index()` to cache hashes in SQLite and write `group_id` per preset + `duplicate_groups` into `metadata.json`.
  - Added `--export-only` CLI flag to re-export `metadata.json` directly from existing DB rows.
- Updated `src/search.py`:
  - `PresetSearchEngine.search()` filters by `synth_filter` and `exclude_arps` first, then collapses valid candidates by `group_id` (selecting the highest-scoring valid member per group).
  - Kept all existing API fields and added `"group_id"`, `"also_in"`, and `"also_in_text"`. Warm search latency measured at `310.4 ms` (< 0.5 s).
- Updated `.claude/skills/eval-matching/scripts/eval_matching.py`:
  - Added group-level rank computation (counting a hit if any member of the target preset's group is ranked) and `--no-collapse` flag.
- Updated VST3 plugin UI (`plugin/Source/BackendClient.h`, `plugin/Source/BackendClient.cpp`, `plugin/Source/PluginEditor.cpp`):
  - Parsed `also_in_text` and `also_in` count (`duplicateCount`).
  - Added compact `+N` badge on duplicate rows, `"also in: ..."` subtitle prefix, and full tooltip listing all duplicate locations.
  - Rebuilt `SerumFinder_VST3` and `SerumFinderSetup` in Release configuration (`Serum Finder.vst3` and `SerumFinderSetup.exe` updated in repo root).

### Duplicate Inventory on Current Library (3,999 indexed presets)
- Exact raw file hash duplicates: `0` groups
- Exact decompressed Serum 1 FXP chunk duplicates: `0` groups
- Exact stripped Serum 2 tree duplicates: `0` groups
- All-anchor fingerprint similarity `> 0.99`: **6 duplicate groups** (all Serum 1; 5 groups within non-arp `3,760` presets -> `3,755` unique non-arp groups; 1 cross-arp/FX group `FX Tension Pulse [SN]` == `SQ Tension Pulse [SN]`):
  1. `FX Tension Pulse [SN]` (`FX`) == `SQ Tension Pulse [SN]` (`Seq`)
  2. `LD Dubrill [JD]` (`Leads`) == `LD Voxxy [JD]` (`Leads`)
  3. `SYNTH Noise Clean [LFO]` == `SYNTH Noise Panning [LFO]` (`DefRock Sounds - ANALOG`)
  4. `BASS Sub II` (`DefRock Sounds - DEEP HOUSE`) == `BASS Home` (`DefRock Sounds - GARRIX TRIBUTE`)
  5. `[AM] Legendary Hard bass 3` == `[AM] Legendary Hard bass 8` (`Hard bass (27)`)
  6. `[AM] Legendary House bass 29` == `[AM] Legendary House bass 4` (`House bass (36)`)

### Benchmark Results (`FEATURE_VERSION=3`, `CLAP_WEIGHT=0.3`, `seed=1234`, `n=200`)

| Suite | Pool / Groups | Blended (`w=0.3`) T1 / T5 / T7 (med) | Fingerprint-only T1 / T5 / T7 (med) | CLAP-only T1 / T5 / T7 (med) | Delta vs Stage 0 |
| --- | --- | --- | --- | --- | --- |
| 200-subset (`standard`) | 200 / 200 | **92.5% / 98.0% / 98.5%** (1) | 85.5% / 94.0% / 95.5% (1) | 60.5% / 80.5% / 82.5% (1) | Neutral (0.0 / 0.0 / 0.0 pp) |
| Full library (`standard`) | 3760 / 3755 | **75.5% / 88.0% / 90.5%** (1) | 74.5% / 82.5% / 83.5% (1) | 31.0% / 45.0% / 49.5% (8) | Neutral (0.0 / 0.0 / 0.0 pp) |
| Bass-low (`A0..D#2`) | 3760 / 3755 | **56.5% / 74.0% / 77.5%** (1) | **66.5%** / 78.5% / 81.0% (1) | 9.5% / 16.0% / 19.5% (54) | Blended neutral; fp-only T1 **+0.5 pp** |

### Decisions & What Is Next
- **Stage 1 complete.** Infrastructure for exact + acoustic duplicate collapsing is active end-to-end (indexer, search API, eval benchmark, VST3 UI). Notice that many "near-duplicate" patches in the library (e.g., `PAD Haze I` vs `PAD Haze II`, or `[AM] Legendary ReeseBass` variants) differ slightly more than `> 0.99` across all anchors (`0.95–0.985`), so they remain distinct results and are better resolved via parameter tuning (Stage 2) and re-render refinement (Stage 3).
- **Next:** **Stage 2 — Parameter tuning with the benchmark** (`CLAP_WEIGHT`, `MAX_SHIFT`, `WINDOW_SEC`, `N_SEGMENTS`, `DB_RANGE`, bins/octave, anchor aggregation), sweeping first without re-rendering and holding any `FEATURE_VERSION`-bumping changes for the batched Stage 4 re-index.

---

## Stage 2 — Parameter Tuning with the Benchmark

### Plan
- **Category A — Search-time parameters (no `FEATURE_VERSION` bump, no re-index):**
  - Sweep `MAX_SHIFT` (`3, 4, 5`), anchor aggregation (`max`, `top2_mean`, weighted top-2, log-sum-exp, softmax-weighted mean `tau=0.02..0.2`), `CLAP_WEIGHT` (`0.0..0.6`), and register-aware CLAP attenuation for low-bass queries (far from the C4 preview).
  - Ship clear search-time wins in `src/search.py` and mirror in `eval_matching.py`.
  - Validate on all 3 primary benchmark sets (`seed=1234, n=200`) AND on a fresh out-of-sample second seed (`seed=5678, n=100`), plus warm search latency (`< 500 ms`).
- **Category B — Feature-extraction parameters (cached anchor audio, no index mutation):**
  - Render & cache raw mono 22,050 Hz anchor audio (`note_dur=0.9s, tail_dur=0.1s`) for ~290 presets (`subset200` + 100 `bass-low` presets) in `data/eval/anchor_audio_stage2/`.
  - Sweep one at a time and jointly: `WINDOW_SEC` (`0.45..0.80`), `N_SEGMENTS` (`6..20`), `DB_RANGE` (`40..70`), `bins_per_octave` (`12/24`).
  - Do NOT edit `src/features.py` yet — record any clear feature-extraction wins to batch into Stage 4's re-index.

### What Was Done
- **Search-time tuning shipped in `src/search.py` (no `FEATURE_VERSION` bump, no re-index):**
  - `ANCHOR_SOFTMAX_TAU = 0.05`: replaced hard `max` across anchors with softmax-weighted anchor mean (`aggregate_anchor_scores`), rewarding presets that match smoothly across neighboring anchor notes rather than spiking on a single anchor.
  - Register-aware CLAP attenuation (`CLAP_WEIGHT = 0.30` -> `CLAP_WEIGHT_LOW = 0.08` over anchor slot ramp `1.5..3.5`): uses the median best-matching anchor slot of the top-5 fingerprint candidates (`effective_clap_weight`) to detect low-bass queries far from the `C4` CLAP preview and smoothly attenuate CLAP's influence so it stops pulling low basses away from the true timbre match.
  - Kept `MAX_SHIFT = 4` (confirmed optimal vs `3` and `5`).
- **Benchmark reliability & installer Defender fix:**
  - Updated `.claude/skills/eval-matching/scripts/eval_matching.py` to mirror `aggregate_anchor_scores` / `effective_clap_weight` and isolate query rendering inside persistent `--render-worker` subprocesses so single-preset DawDreamer crashes (e.g., `OR - Fantasia Organ` on `seed=5678`) never abort a benchmark run.
  - Updated `plugin/Installer/Main.cpp` and rebuilt `SerumFinderSetup.exe` with an opt-in checkbox (`Allow Python renderer in Windows Defender Controlled Folder Access`) that registers `.venv\Scripts\python*.exe` and the base Python executable via Microsoft's documented `Add-MpPreference -ControlledFolderAccessAllowedApplications` inside the single UAC install step (preventing Defender alerts when Serum writes to `Documents\Xfer\Serum Presets\System\`).
- **Cached-audio feature parameter sweep (`data/eval/sweep_stage2_features.py`):**
  - Rendered and cached raw 10-anchor mono 22,050 Hz audio (`note_dur=0.9s`, `tail_dur=0.1s`) for all 292 unique presets from `queries-1234-200` (200 presets) + first 100 presets of `queries-bass-low-1234-200` into `data/eval/anchor_audio_stage2/`.
  - Ran one-at-a-time and joint sweeps for `WINDOW_SEC`, `N_SEGMENTS`, `DB_RANGE`, and `bins_per_octave` (`src/features.py` left untouched at `FEATURE_VERSION=3`).

### Category A — Search-Time Sweep Highlights (`seed=1234`, `n=200`, `T1 / T5 / T7`)

| Setting | 200-subset | Full library | Bass-low (`A0..D#2`) |
| --- | --- | --- | --- |
| `MAX_SHIFT=3` (`max`, `cw=0.15`) | 90.0% / 97.5% / 97.5% | 77.0% / 87.5% / 89.0% | 62.5% / 79.0% / 80.0% |
| `MAX_SHIFT=4` (`max`, `cw=0.15`) | 91.0% / 97.5% / 97.5% | 77.5% / 88.5% / 89.5% | 62.0% / 79.5% / 80.0% |
| `MAX_SHIFT=5` (`max`, `cw=0.15`) | 91.0% / 97.0% / 97.5% | 76.5% / 88.0% / 90.0% | 61.5% / 79.0% / 81.5% |
| `agg=max`, `cw=0.30` (Stage 1) | 92.5% / 98.0% / 98.5% | 75.5% / 88.0% / 90.5% | 56.5% / 74.0% / 77.5% |
| `agg=top2_mean`, `cw=0.15` | 89.5% / 96.5% / 97.0% | 70.5% / 84.0% / 87.0% | 60.0% / 75.0% / 77.0% |
| `agg=smax_0.05`, `cw=0.15` | 90.5% / 97.5% / 98.0% | 79.0% / 88.5% / 89.5% | 64.5% / 79.0% / 81.5% |
| `agg=smax_0.05`, `cw=0.20` | 92.5% / 97.5% / 98.0% | 78.5% / 90.5% / 91.0% | 63.0% / 79.5% / 81.0% |
| **Shipped:** `smax_0.05`, register `cw=0.08..0.30` (`[1.5, 3.5]`) | **94.0% / 97.5% / 98.0%** | **79.0% / 88.5% / 91.0%** | **67.5% / 80.5% / 82.5%** |

### Primary & Out-of-Sample Validation (`FEATURE_VERSION=3`, warm search latency: `353.1 ms`)

| Suite | Stage 1 (`seed=1234`, `n=200`) | Stage 2 (`seed=1234`, `n=200`) | Delta (`seed=1234`) | Stage 1 (`seed=5678`, `n=100`) | Stage 2 (`seed=5678`, `n=100`) | Delta (`seed=5678`) |
| --- | --- | --- | --- | --- | --- | --- |
| 200-subset (`standard`) | 92.5% / 98.0% / 98.5% | **94.0%** / 97.5% / 98.0% | **+1.5** / -0.5 / -0.5 pp | 90.0% / 96.0% / 96.0% | **90.0% / 96.0% / 96.0%** | 0.0 / 0.0 / 0.0 pp |
| Full library (`standard`) | 75.5% / 88.0% / 90.5% | **79.0% / 88.5% / 91.0%** | **+3.5 / +0.5 / +0.5 pp** | 70.0% / 87.0% / 89.0% | **72.0%** / 86.0% / **90.0%** | **+2.0** / -1.0 / **+1.0 pp** |
| Bass-low (`A0..D#2`) | 56.5% / 74.0% / 77.5% | **67.5% / 80.5% / 82.5%** | **+11.0 / +6.5 / +5.0 pp** | 60.0% / 76.0% / 79.0% | **74.0% / 85.0% / 85.0%** | **+14.0 / +9.0 / +6.0 pp** |

### Category B — Cached-Audio Feature Sweep (292-preset pool, `std200` + `bass100`)

| Experiment | `std200` T1 / T5 / T7 (fp T1) | `bass100` T1 / T5 / T7 (fp T1) | Verdict |
| --- | --- | --- | --- |
| **Baseline** (`0.6s`, `12`, `60 dB`, `12 bpo`) | **90.5% / 97.5% / 98.5%** (83.5%) | 76.0% / **92.0% / 93.0%** (74.0%) | Optimal overall balance |
| `WINDOW_SEC=0.45` | 89.0% / 96.5% / 96.5% (77.0%) | 78.0% / 91.0% / 91.0% (73.0%) | Hurts `std200` (-1.5 pp T1, -6.5 pp fp) |
| `WINDOW_SEC=0.50` | 90.0% / 97.5% / 98.5% (81.0%) | 76.0% / 88.0% / 89.0% (74.0%) | Hurts `bass100` T5/T7 |
| `WINDOW_SEC=0.70` | 90.5% / 96.0% / 98.5% (84.0%) | 75.0% / 91.0% / 91.0% (71.0%) | Slightly worse overall |
| `WINDOW_SEC=0.80` | 89.0% / 94.0% / 95.5% (79.5%) | 73.0% / 83.0% / 88.0% (69.0%) | Dead end (short notes suffer) |
| `N_SEGMENTS=6` | 91.0% / 97.5% / 98.5% (84.0%) | 75.0% / 91.0% / 92.0% (73.0%) | Neutral / -1 pp on bass |
| `N_SEGMENTS=8` | 90.5% / 97.5% / 98.5% (83.0%) | **79.0%** / 91.0% / 91.0% (**76.0%**) | Candidate for Stage 4 (+3 pp bass T1, -1 pp T5; 33% smaller) |
| `N_SEGMENTS=16` | 89.5% / 97.5% / 98.5% (82.5%) | 75.0% / 90.0% / 91.0% (74.0%) | Worse |
| `N_SEGMENTS=20` | 90.5% / 97.5% / 98.5% (82.0%) | 74.0% / 88.0% / 89.0% (71.0%) | Overfits time alignment |
| `DB_RANGE=40.0` | 88.5% / 94.5% / 95.5% (79.0%) | 77.0% / 89.0% / 90.0% (74.0%) | Hurts `std200` |
| `DB_RANGE=50.0` | 89.5% / 96.5% / 98.0% (78.5%) | 78.0% / 92.0% / 92.0% (76.0%) | Hurts `std200` fp (-5.0 pp) |
| `DB_RANGE=70.0` | 88.5% / 98.0% / 98.5% (84.0%) | 70.0% / 89.0% / 92.0% (72.0%) | Hurts `bass100` (-6.0 pp) |
| `BPO=24` (`step=2` / `step=1`) | 89.0% / 95.0–95.5% / 96.0–96.5% | 74.0–75.0% / 92.0% / 93.0% | Worse + 2x larger |
| Joint `w=0.45 s=12 db=50` | 86.0% / 95.0% / 95.5% (76.5%) | 82.0% / 91.0% / 91.0% (74.0%) | Hurts `std200` (-4.5 pp) |
| Joint `w=0.6 s=8 db=50` | 90.0% / 96.0% / 98.0% (80.5%) | 80.0% / 91.0% / 92.0% (80.0%) | Slightly hurts `std200` (-0.5 pp T1, -1.5 pp T5) |

### Decisions & What Is Next
- **Stage 2 (search-time tuning) complete.** Search-time tuning (`ANCHOR_SOFTMAX_TAU=0.05` + register-aware `CLAP_WEIGHT` `0.08..0.30`) delivers big gains on both seeds (`+3.5 pp` full T1, `+11.0 pp` bass-low T1 on `seed=1234`; `+2.0 pp` full T1, `+14.0 pp` bass-low T1 on `seed=5678`) with zero re-indexing and `353.1 ms` warm latency.
- **Feature parameters verdict:** Current `src/features.py` settings (`WINDOW_SEC=0.6`, `DB_RANGE=60.0`, `BINS_PER_OCTAVE=12`, `MAX_SHIFT=4`) are already at the sweet spot; hand-tuning further and multi-velocity anchors were dropped under the revised plan in favor of the learned timbre embedding. `FEATURE_VERSION` remains `3`.
- **Next:** **Stage 2 (Revised Plan) — Learned timbre embedding** (tracked in detail in [`docs/MODEL_TRAINING.md`](file:///C:/Users/rando/Desktop/serum-finder/docs/MODEL_TRAINING.md)).

---

## Stage 2 — Learned Timbre Embedding

### Plan
- Detailed sub-stages (Model Training Stages 0–6) are tracked in [`docs/MODEL_TRAINING.md`](file:///C:/Users/rando/Desktop/serum-finder/docs/MODEL_TRAINING.md) per `docs/model-training-prompt.md`.
- Maintain strict pack/author/duplicate zero-leakage splits via [`train/split.py`](file:///C:/Users/rando/Desktop/serum-finder/train/split.py) (`data/train/splits.json`).
- Generate a multi-source training dataset (`train/render_dataset.py`: real library + factory presets, train-only mutated Serum 1 & Serum 2 patches, and random Serum 1 patches) with pitch C1..C6 (plus A0..B0 bass coverage), velocity 60–127, note length 0.25–2.0 s, and exact repeat pairs for LFO/random-phase instability.
- Train a compact CPU-fast (<10 ms) encoder on GPU (`.venv-train`, RTX 2060) with augmentations covering reverb/delay tails, MP3, gain, noise, truncation, and drum-loop mixing (preparing for Stage 3).
- Tune any blend weights (learned embedding + existing fingerprint + CLAP) on the benchmark before shipping.

### Real-World Samples Baseline (Stage 3 Prep — 22 User Samples)
- User provided 22 real-world audio clips in [`data/eval/real_samples/`](file:///C:/Users/rando/Desktop/serum-finder/data/eval/real_samples/) (`manifest.json`, evaluated via [`train/eval_real_samples.py`](file:///C:/Users/rando/Desktop/serum-finder/train/eval_real_samples.py) against the 3,760 non-arp pool at `FEATURE_VERSION=3`).
- **Baseline (`FEATURE_VERSION=3`, `baseline_v3.json`):**
  - **Overall (`n=22`):** **77.3% T1 / 81.8% T5 / 81.8% T7** (`med=1`)
  - **In-dist (`train`, `n=10`):** **100.0% / 100.0% / 100.0%** (`med=1`)
  - **Held-out (`val+test`, `n=12`):** **58.3% / 66.7% / 66.7%** (`med=1`)
- **All 5 top-1 misses are held-out `val` patches:**
  - `2.wav` (`PD - Detuned & Sad `): rank `5` (`VOX - Peaceful Choir` beat it)
  - `3.wav` (`LD - Just Dance`): rank `8` (`[AM] Legendary Pluck 27` beat it)
  - `7.wav` (`TSP_S2PH_Lead_hype`, Serum 2): rank `25` (`KEY Desert` beat it)
  - `17.wav` (`BA - Reese's Pieces`): rank `11` (`[AM] Legendary ReeseBass upd 20.01.2025 4` beat it — near-duplicate reese)
  - `20.wav` (`CHRD - Got The Loot`, chords): rank `15` (`LD - Carpet Texture` beat it — chord context)
- Note on sample #8 (`8 v1 note c.wav`, `8 v2 note b.wav`): `info about samples.txt` listed `UPD 23.02.2025 1` (absent from library); `[AM] Legendary Synth UPD 03.02.2025 1` ranked `#1` (`0.9459` / `0.8932`) vs `#1352` / `#1488` for `10.02` / `27.01`, confirming `03.02.2025 1`.
