# Serum Finder — Algorithm Improvement Progress Log

- **Current `FEATURE_VERSION`:** `4`
- **Current Blend Weights:** `TIMBRE_WEIGHT = 1.0`, `FP_WEIGHT = 0.25`, register-aware `CLAP_WEIGHT` (`0.08..0.30`), `ANCHOR_SOFTMAX_TAU = 0.05`
- **Indexed library:** 3,988 presets (3,749 non-arp / 3,744 unique groups; 17 silent/timed-out Serum 2 presets excluded)
- **Benchmark protocol:** `eval_matching.py` (`seed=1234`, `n=200`, non-arp presets, non-anchor pitches, length `0.5–1.8s`, velocity `70–127`, MP3)

## Results Summary Table

| Stage | Feature Ver | 200-subset (T1 / T5 / T7) | Full library (T1 / T5 / T7) | Bass-low A0..D#2 (T1 / T5 / T7) | Notes |
| --- | --- | --- | --- | --- | --- |
| Stage 0 — Baseline | 3 | 92.5% / 98.0% / 98.5% | 75.5% / 88.0% / 90.5% | 56.5% / 74.0% / 77.5% | Initial baseline (`CLAP_WEIGHT=0.3`, `seed=1234`, `n=200`) |
| Stage 1 — Collapse duplicates | 3 | 92.5% / 98.0% / 98.5% | 75.5% / 88.0% / 90.5% | 56.5% / 74.0% / 77.5% | 6 duplicate groups collapsed (no re-index); bass-low fp-only T1 +0.5% (66.0% -> 66.5%) |
| Stage 2 — Parameter tuning | 3 | 94.0% / 97.5% / 98.0% | 79.0% / 88.5% / 91.0% | 67.5% / 80.5% / 82.5% | Softmax anchor agg (`tau=0.05`) + register-aware CLAP (`0.08..0.30`); `bass-low` +11.0 pp T1, `full` +3.5 pp T1 |
| Stage 2 — Learned model (`full_all_b32`) | 4 *(eval)* | **100.0% / 100.0% / 100.0%** | **97.0% / 99.0% / 99.5%** | **97.5% / 99.5% / 99.5%** | Global blend `(1.0, 0.25, 1.0)` w/ FP32 ONNX `4.27 MB`; `queries-1234` +18.0 pp T1, `bass-low` +30.0 pp T1 |
| Stage 3 — Real-world queries | 4 *(eval)* | — | **79.2% / 90.8% / 94.2%** *(realistic 120)* | **95.5% / 95.5% / 95.5%** *(user real 22)* | Realistic-120 +53.4 pp T1 vs v3 (`25.8%`); `src/preprocess.py` kept opt-in (see Stage 3 A/B) |
| Stage 6 — Live `v4` production index | 4 *(live)* | **99.0% / 100.0% / 100.0%** | **98.0% / 98.5% / 98.5%** | **96.0% / 99.5% / 99.5%** | `3,988` indexed (`3,749` non-arp); `real_samples (22)` **95.5% / 95.5% / 95.5%**; warm search `392.3 ms` median |

## Stage Plan

- [done] **Stage 0 — Baseline:** Set up `docs/ALGO_PROGRESS.md`. Run the benchmark on the 200-preset subset, on the full library and on the bass subset (`--bass-low`). Record the numbers.
- [done] **Stage 1 — Collapse duplicate presets (no re-index):** Detect identical presets: same file hash, same Serum 1 FXP chunk, or same Serum 2 parameter tree, ignoring the name. Optionally treat fingerprint similarity > 0.99 at all anchors as a duplicate. Group them in `metadata.json`. In search, return one row per group, showing the other locations as "also in: ..." (extend the API response; keep old fields). Update the plugin row UI to show the extra locations compactly. Measure: count a hit if the true preset or any of its duplicates is returned.
- [done — pre-revision] **Search-time parameter tuning (`05348f6`):** Tuned `ANCHOR_SOFTMAX_TAU=0.05` and register-aware `CLAP_WEIGHT` (`0.08..0.30`). Further hand-tuning of `src/features.py` internals and multi-velocity anchor rendering were dropped in favor of Stage 2.
- [done] **Stage 2 — Learned timbre embedding:** Trained `full_all_b32` on 9,897 presets (pack-level zero-leakage split), exported FP32 ONNX (`4.27 MB`), benchmarked FP16/INT8 quantization, and tuned global blend `(1.0, 0.25, 1.0)` before backend integration.
- [done] **Stage 3 — Real-world samples (query preprocessing):** Built 120-query realistic suite (`melody`, `chord`, `drum_mix`, `cut_tail`) + 22 user real samples; implemented and A/B-tested `src/preprocess.py` (kept opt-in because end-to-end model already reaches `79.2% / 94.2%` on realistic-120 without hurting clean synths or adding HPSS latency).
- [done — skipped] **Stage 4 — Re-rank by re-rendering ("Refine"), only if needed:** Evaluated `#2..#7` vs `#8+` miss counts across all suites; skipped because clean full/bass miss rates in `#2..#7` are down to `2.0–6.1%` (already `97.0–97.5%` Top-1, `99.5%` Top-7).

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

### What Was Done (Learned Model, ONNX Export & Blend Selection)
- **Full multi-source dataset & training (`docs/MODEL_TRAINING.md`):** Rendered `9,897 / 9,999` presets (`98,877` views across `real`, train-only `mutated_s1`, `mutated_s2`, and `random_s1`) under a strict zero-leakage pack/author/duplicate split, and trained `full_all_b32` (`TimbreEncoder(cqt, base_ch=32, emb_dim=192, attn_stat)`, `1,113,529` params, `45` epochs on RTX 2060).
- **Synthetic patches helped substantially (`full_real_only_b32` -> `full_all_b32`, Model-only `10` anchors):** `val_real` `89.1% -> 92.3%`, `queries-1234` `89.9% -> 93.0%`, `bass-low-1234` `89.0% -> 97.5%`, `queries-realistic-120` `62.5% -> 74.2%`, `real_samples (22)` `86.4% -> 90.9%`.
- **ONNX Export & Quantization (`models/timbre_encoder_v1.onnx`, `train/export_and_quantize.py`):**
  - **FP32 (canonical):** `4.27 MB`, CPU `11.53 ms` (4t) / **`7.92 ms`** (8t), max diff vs PyTorch `1.79e-7`; Model-only `92.5%` mid / `97.5%` bass / `74.2%` realistic-120.
  - **FP16 weights:** `2.16 MB` (−50%), CPU `11.70 / 8.99 ms`, max diff `2.90e-4`; **0.0 pp loss** (`92.5%` / `97.5%` / `74.2%`).
  - **INT8 static QDQ:** `1.17 MB` (−73%), CPU `13.56 / 10.88 ms`, max diff `1.21e-1`; **−2.5 to −4.0 pp T1** (`89.0%` mid / `93.5%` bass / `71.7%` real120) and slower on this CPU, so **FP32 is kept as canonical** (FP16 remains a 0-loss backup if half disk footprint is ever desired).
- **Global Fixed Blend Selection (Macro-Avg across all 6 full-pool suites, `10` anchors):**
  - Winner: **`(w_model=1.0, w_fp=0.25, w_clap_scale=1.0)`** -> Macro `T1=92.44%`, `T5=96.88%`, `T7=97.69%`.
  - Clean `eval_raw_10a.json` (`10` anchors, `(1.0, 0.25, 1.0)`):
    - `subset200 (1234)` / `(5678)`: **`100.0% / 100.0% / 100.0%`**
    - `queries-1234 (full, n=199)`: **`97.0% / 99.0% / 99.5%`** (Held-out **`98.6% / 100.0% / 100.0%`**; vs v3 `79.4% / 88.9% / 91.5%`)
    - `queries-5678 (full, n=98)`: **`93.9% / 100.0% / 100.0%`** (Best `(1, 0.5, 0.5)` `95.9% / 100.0% / 100.0%`; vs v3 `73.5% / 87.8% / 91.8%`)
    - `bass-low-1234 (n=200)`: **`97.5% / 99.5% / 99.5%`** (Held-out **`98.3% / 100.0% / 100.0%`**; vs v3 `67.5% / 80.5% / 82.5%`)
    - `bass-low-5678 (n=100)`: **`94.0% / 99.0% / 100.0%`** (vs v3 `74.0% / 85.0% / 85.0%`)
    - `real_samples (user, n=22)`: **`95.5% / 95.5% / 95.5%`** (`21/22` Top-1, Held-out **`91.7%`** vs v3 `58.3%`; `(1, 0.6, 0.8)` hits `100.0% T7`)
  - CLAP-free alternative `(1.0, 0.60, 0.0)`: Macro `T1=91.21%` (−1.23 pp vs keeping CLAP), kept in reserve; runtime keeps `(1.0, 0.25, 1.0)`.

---

## Stage 3 — Real-World Samples (Query Preprocessing)

### Realistic Benchmark Suite (`queries-realistic-1234-120`, `n=120`, `pool=3,760`)
Built via [`train/build_realistic_eval.py`](file:///C:/Users/rando/Desktop/serum-finder/train/build_realistic_eval.py) (`melody`, `chord`, `drum_mix`, `cut_tail`, `30` queries each, MP3-encoded).

| Method (`10` anchors, Fixed Blend `(1.0, 0.25, 1.0)` unless noted) | Overall `T1 / T5 / T7` | `melody` (`n=30`) | `chord` (`n=30`) | `drum_mix` (`n=30`) | `cut_tail` (`n=30`) |
| --- | --- | --- | --- | --- | --- |
| Baseline (`v3` fp + CLAP) | 25.8% / 36.7% / 38.3% | 40.0% / 60.0% / 60.0% | 40.0% / 40.0% / 43.3% | 13.3% / 20.0% / 20.0% | 10.0% / 26.7% / 30.0% |
| `full_all_b32` (Model only, raw) | 74.2% / **92.5%** / 92.5% | 76.7% / **96.7%** / 96.7% | 53.3% / **76.7%** / 76.7% | 80.0% / **96.7%** / 96.7% | 86.7% / **100.0% / 100.0%** |
| **`full_all_b32` Blend (raw, default)** | **79.2% / 90.8% / 94.2%** | 83.3% / 93.3% / **100.0%** | 60.0% / **76.7% / 83.3%** | **83.3% / 96.7% / 96.7%** | **90.0%** / 96.7% / 96.7% |
| `full_all_b32` Blend (`--use-preprocess`, tight) | **80.8% / 91.7%** / 94.2% | **90.0% / 96.7% / 100.0%** | **63.3% / 76.7% / 83.3%** | 80.0% / 96.7% / 96.7% | **90.0%** / 96.7% / 96.7% |

### Preprocessing Diagnostics & A/B Verification (`src/preprocess.py`)
- **Initial tuning finding:** Splitting at `delta=0.14` and substituting HPSS harmonic audio globally smeared clean plucks/basses and drum-mixed transients (`queries-1234` `97.0% -> 95.5%`, `bass-low-1234` `97.5% -> 95.0%`, `realistic-120` `79.2% -> 75.8%`).
- **Tightened version (`min_dur_sec=1.60`, `onset_delta=0.28`, `rms_pre <= 0.45 * rms_atk`, primary clip retained with `weight=1.0`, weighted segment averaging, `tail_perc_threshold=0.28`, `add_harmonic_view=False`):**
  - `queries-realistic-1234-120` (`n=120`): **`79.2% -> 80.8%` T1** (`melody` `+6.7 pp`, `chord` `+3.3 pp`), `T5 90.8% -> 91.7%`, `T7 94.2% -> 94.2%` (`prep = 88.7 ms` median).
  - `real_samples` (`n=22`): **`95.5% / 95.5% / 95.5%`** unchanged on Blend; improved `v3` Baseline `77.3% -> 81.8%` (`prep = 211.5 ms`).
  - `queries-bass-low-1234` (`n=200`): `97.5% -> 97.5%` T1 (`0.0 pp`), T5 `99.5% -> 99.0%` (`-0.5 pp`, `prep = 89.9 ms`).
  - `queries-1234-200` (`n=199`): `97.0% -> 96.5%` T1 (`-0.5 pp`, 1 query shifted `#1 -> #2..7`, T5/T7 `99.0% / 99.5%` unchanged, `prep = 98.5 ms`).
- **Decision:** Keep [`src/preprocess.py`](file:///C:/Users/rando/Desktop/serum-finder/src/preprocess.py) strictly **opt-in** (`use_preprocess=False` by default), since end-to-end `full_all_b32` already reaches `79.2% T1 / 94.2% T7` on realistic queries without risking the `-0.5 pp` clean regression or adding `~90–211 ms` preprocessing overhead.

---

## Stage 4 — Re-Rank by Re-Rendering ("Refine") — Decision: SKIPPED

Checked exact miss distributions of the shipped `full_all_b32` + `Fixed (1.0, 0.25, 1.0)` pipeline (`10` anchors, no preprocess):

| Suite | `n` | Top-1 | Top-7 | Misses in `#2..#7` | Misses `#8+` | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `queries-1234` (full) | 199 | 97.0% | 99.5% | **5** (`2.5%`) | 1 (`0.5%`) | Only 5 potential candidates across 199 queries |
| `bass-low-1234` | 200 | 97.5% | 99.5% | **4** (`2.0%`) | 1 (`0.5%`) | Low bass near-duplicate misses almost eliminated |
| `queries-5678` (full) | 98 | 93.9% | 100.0% | **6** (`6.1%`) | 0 (`0.0%`) | 0 misses outside top-7 |
| `bass-low-5678` | 100 | 94.0% | 100.0% | **6** (`6.0%`) | 0 (`0.0%`) | 0 misses outside top-7 |
| `real_samples` (user) | 22 | 95.5% | 95.5% | **0** (`0.0%`) | 1 (`17.wav` @ `#8`) | Zero user misses in `#2..#7` |
| `queries-realistic` | 120 | 79.2% | 94.2% | **18** (`15.0%`) | 7 (`5.8%`) | Mostly `chord` / `drum_mix` contexts where single-note re-rendering fails |

- **Decision:** **Skip Stage 4.** Near-duplicate single-note and bass misses in `#2..#7` are only `2.0–6.1%` (with `0 / 22` in `#2..#7` on the user's real samples), while the `realistic-120` `#2..#7` misses are mostly polyphonic/mixed-drum contexts rather than single-note velocity/pitch mismatches. Maintaining a warm DawDreamer render worker + 2–5 s re-render path is not justified right now.

---

## Stage 6 — Live Production Index Verification (`FEATURE_VERSION = 4`)

- **Index State (`data/index/`):** `3,988` indexed (`3,749` non-arp / `3,744` unique groups; `17` Serum 2 silent/timeout presets failed), `0` pending, `0` rendered, `PRAGMA integrity_check = ok`, `timbre.npy` `float16 (39835, 192)` all finite, `fingerprints.npy` `float16 (39835, 864)`, `clap.npy` `float32 (3988, 512)`.
- **Live Benchmarks (`eval_matching.py` `seed=1234` & `train.eval_real_samples`, `10` anchors, runtime blend `1.0 / 0.25 / 0.08..0.30`):**
  - `subset200` (`n=199`, `pool=200`): **99.0% / 100.0% / 100.0%** (`med=1`; Serum1 `99.4%`, Serum2 `97.4%`; Model-only `98.5%`)
  - `full` (`n=199`, `pool=3,749`): **98.0% / 98.5% / 98.5%** (`med=1`; Serum1 `98.1%`, Serum2 `97.4%`; Model-only `95.5%`; **+19.0 pp T1** vs Stage 2 `v3` `79.0%`)
  - `bass-low` (`n=200`, `pool=3,749`): **96.0% / 99.5% / 99.5%** (`med=1`; Serum1 `97.1%`, Serum2 `88.0%`; Model-only `95.0%`; **+28.5 pp T1** vs Stage 2 `v3` `67.5%`)
  - `real_samples` (`n=22`, `pool=3,749`): **95.5% / 95.5% / 95.5%** (`med=1`; In-dist `100.0%`, Held-out **`91.7%`** vs `v3` `58.3%`; only miss `17.wav` at `#14`)
- **Warm Search Latency (`PresetSearchEngine.search()`, 5 real queries on full `3,988`-preset index):** `372.4 ms` min / **`392.3 ms` median** / `419.3 ms` max (`< 500 ms` target).
