# Sound Detox next stage: upstream sync audit and MIDI playback research

Research and planning only. No production code, index or environment was changed.
Facts below were read from the repos or local data; items marked **[unverified]** need a live test.

- Fork: `feature/search-feedback` @ `27413bb` (code state `1c1e892`). Pinned baseline `9d0233f` is in its history; the fork is 22 commits past it.
- Upstream: `eternalyouthy/serum-finder` `main` @ `c6f23cf` (2026-12-09), 44 commits and 74 files past the baseline (`git diff 9d0233f upstream/main`). Fetched as the `upstream` remote.
- Local library: 2,734 presets indexed, 598 failed, 11,355 samples; `feature_version` 5; 2,734 mid-note WAV previews (1.3 GB); `data/index` 232 MB.

## 1. Upstream audit

| # | Upstream change (commit, files) | Fork today | Verdict | Risk |
|---|---|---|---|---|
| 1 | **Timbre encoder v3** (`1227d11`): `models/timbre_encoder_v3.onnx` (9.5 MB), `src/timbre.py` CQT 96 to 104 bins, ONNX loaded from bytes (non-ASCII paths). Output stays 256-d. | v2 encoder | **Adapt** (the sync core, see section 2) | High |
| 2 | **Search scoring** (`1227d11`, `src/search.py`): onset-gated multi-window query (up to 6 windows, softmax tau 0.05), CSLS hub correction (beta 0.5, `hub_mean.npy`), `FP_WEIGHT` 0.25 to 0.10. | v2 scoring plus fork's mixed-source, feedback and group logic in the same function | **Adapt** | High |
| 3 | **CSLS hub_mean** (`a6b48a9`, `src/indexer.py`): computed at index save, bounded memory, reused if unchanged, OOM fallback to zeros. | none | **Adapt** (hub_mean is over all anchors; samples join the hub pool) | Med |
| 4 | **Feature version 5 to 7** (`1227d11`, `9b477c2`): `src/features.py` constant only. Version change wipes and rebuilds the index from scratch. | v5 | **Adapt**: replace wipe with side-by-side cache (AGENTS.md rule) | High |
| 5 | **Deep Match** (`src/deep_match.py`, Basic Pitch ONNX): transcribes the query, re-renders the top-K through Serum with those notes, re-scores. | none | **Investigate**: renders presets only, so samples in a mixed shortlist cannot be re-scored. Presets-only, opt-in, if adopted. | Med |
| 6 | **Dual MP3 previews** (`1227d11`, `src/renderer.py`): C4 mid and C2 low, 256 kbps MP3, search picks low when the best slot is below C3. | One WAV at `note_midi` 60 (or nearest anchor if silent) | **Investigate**. MP3 is worse for repitch playback (section 4). Keep WAV; consider adding the low register. | Low |
| 7 | **Serum 2 clip players disabled in renders** (`renderer.py`) so embedded loops do not mask timbre. | not disabled | **Adopt directly**, but it changes render output: needs re-render | Low |
| 8 | **CLAP from in-memory render** (`preprocess_clap_waveform`), `embedder.py` calls the feature extractor directly (transformers 4 and 5). | CLAP from preview file | **Adopt directly**, CLAP vectors stay compatible **[unverified]** | Low |
| 9 | **Capture effect** (`1756733`): separate `SerumFinderCapture` VST3 (Fx Analyzer, no MIDI), live waveform. | Fork records in the CLAP effect via `ReferenceCapture` (`plugin/Source/ReferenceCapture.cpp`, 602 lines), plus Windows system audio | **Already implemented**. Fork's single-binary approach differs; keep. | none |
| 10 | **Windows system-audio recording** (`8a2e657`, `SystemAudioRecorder.cpp`) | `ReferenceCapture` standalone endpoints | **Already implemented** | none |
| 11 | **Indexer memory/OOM** (`556ba54`, `15dd76b`): render workers sized to free RAM, below-normal priority, 1 thread each, survive MemoryError. | fork changed `indexer.py` heavily | **Adapt** (worth taking, small) | Low |
| 12 | **Backend autostart/recovery** (`3c3eeda`, `9ba6f69`, `de763d3`): auto-restart dead backend, Restart button, no handle inheritance. | check fork's `BackendClient.cpp` | **Investigate** then likely **Adopt** | Low |
| 13 | **Index time-left** (`src/index_eta.py`, `905e28a`) | none | **Adopt directly** (tiny) | Low |
| 14 | **Render worker macOS crash dialog fix** (`c6f23cf`), macOS CI (`c3b3c49`), Intel Mac (`dad6d9d`) | Windows-only target | **Skip** (AGENTS.md: macOS only on opt-in) | none |
| 15 | **Installer/About/donate/Telegram UI** (`SFAbout.h`, `Installer/Main.cpp`, register play buttons) | fork has its own theme/installer | **Skip** | none |
| 16 | **`train/` (~15 files), eval suites** | `train/` exists | **Skip** except as reference; not needed at runtime | none |
| 17 | **Non-ASCII path fixes** (`83f9114`, `renderer.py` 8.3 short paths) | fork has none of these | **Adopt directly** (Windows user path is ASCII now, but cheap) | Low |

Upstream branches `feat/c1-anchors-and-claude-setup` and `ci/macos-plugin-validation` hold nothing beyond what `main` merged that matters here (**[unverified]**, not diffed in depth).

## 2. ML and search synchronization

**What must move together (one atomic unit):** `models/timbre_encoder_v3.onnx`, `src/timbre.py`, the scoring in `src/search.py` (weights, onset windows, CSLS), `hub_mean.npy` export in `src/indexer.py`, and the `FEATURE_VERSION`. The v3 scoring weights were tuned for v3 vectors; v3 scoring on v2 vectors (or the reverse) gives wrong results. Never mix.

**What changes in stored data (verified from code):**
- Timbre vectors are produced from 1 s clips rendered at 10 anchor notes (`ANCHOR_NOTES` 24..78). The clips live in a per-preset `.npz` that is **deleted after embedding** (`indexer.py` `feat_path.unlink`, in fork and upstream). Local `data/` has only the single mid-note WAV per preset.
- So v3 timbre vectors for presets **cannot be rebuilt from cache**; all 2,734 presets must be re-rendered. Estimate from upstream's own dry run: about 39 presets/min (`49b4d5b`), roughly 70 min **[estimate, hardware-dependent]**.
- Samples have one anchor and are re-embedded straight from the original file: fast, no render.
- Fingerprints (`fingerprints.npy`) and CLAP (`clap.npy`) vectors: `features.py` content is unchanged between 5 and 7 apart from the constant; CLAP model is the same (`laion/clap-htsat-unfused`). Reusing both is likely safe but **[unverified]**: confirm by recomputing a sample of 50 and comparing to stored vectors. The version bump alone would force a rebuild, so the side-by-side plan must handle this explicitly.
- Fork's per-preset preview WAV stays valid for audition. v3 does not need it for scoring.

**Mixed sample/preset search:**
- Samples are single-anchor with `slot_known` false, so pitch anchors do not affect them (already handled in the fork's `_effective_clap_weight` pitched-only logic). Keep it.
- CSLS hub_mean is computed per anchor over the whole matrix. With 11k samples and ~27k preset anchors in one pool, hubness differs from a preset-only pool, so the beta 0.5 tuning is **[unverified]** for mixed. This is the main quality risk and must be measured, not assumed.
- Upstream onset-gated windows apply to the query only, so they work for any candidate type.
- Fork's feedback (`search_feedback.py`) adds timbre-neighbourhood adjustments to the final score using anchor vectors. It depends on vector layout (256-d, same anchors), so it stays compatible with v3 vectors, but stored votes are keyed by result identity, not by vector, so votes survive. Neighbourhood adjustment strength was tuned on v2 score ranges and needs a recheck.
- Source filters are applied before scoring in the fork; unchanged by the sync.

**Migration (satisfies AGENTS.md side-by-side rule):**
1. Branch `sync/upstream-c6f23cf` from the fork branch; merge upstream there (history kept).
2. Put the new index in `data/index-v3/` and previews in `data/previews-v3/`, with the active-index path controlled by a config switch. The old `data/index` and `data/previews` stay untouched for rollback.
3. Replace upstream's "wipe on version change" (`_ensure_feature_version`) with "build into the new directory".
4. Build samples first (fast), presets after (long, resumable).
5. Switch only after the parity and eval checks pass.

**Comparative tests (same fixtures, feedback off):**
- Upstream-parity: run upstream `c6f23cf` and the sync candidate on identical audio and presets, compare vectors and raw cosine before feedback/filter/truncation.
- Baseline: run the `eval-matching` skill on the current fork now, before any change (section 6, step 1).
- Mixed ranking, drum one-shots, drum loops, pitched synth samples, 808s and distorted bass, rendered Serum presets, feedback before/after, indexing time, query latency, peak RAM, disk.
- Profile report per AGENTS.md (checkpoint fingerprints, latency, memory, cache size).

**Expected cost [estimate]:** disk +~100% during build (both indexes; ~230 MB index, ~1.3 GB previews if previews are re-rendered; previews need not be duplicated if the existing WAVs are kept). Query latency: up to 6 timbre windows instead of 1, still ONNX CPU on 1 s clips, small.

**Recommendation:** adopt v3 as an atomic unit on the sync branch, with side-by-side cache, and gate on measured mixed-search quality. Skip Deep Match for now (presets-only).

## 3. MIDI playback: feasibility in the actual code

**Verified current state**
- One JUCE processor, two modes by wrapper: VST3 = instrument, **output only** (no input bus), stereo (`PluginProcessor.cpp:8-12`); CLAP (`clap_juce_extensions`, `CLAP_FEATURES audio-effect`, `CMakeLists.txt:142-145`) = stereo in/out effect with `ReferenceCapture::tap`.
- `acceptsMidi()` returns true everywhere (`PluginProcessor.h:66`) and `NEEDS_MIDI_INPUT TRUE`, but `processBlock` ignores the `MidiBuffer` (`PluginProcessor.cpp:57`). So the plugin already declares note input; nothing consumes it.
- Capture taps dry input first, then audition is mixed on top, so audition cannot contaminate the recording (`PluginProcessor.cpp:64-98`). Preview playback uses a `juce::AudioTransportSource` with `ScopedTryLock` (no blocking in the audio callback).
- Result selection: `resultsListBox.selectRow` / `getSelectedRow()`; Play button is `playMatchAtRow(row)` (`PluginEditor.cpp:269,370,2081-2104,2187`). A highlighted row already exists and is separate from Play, as you want.
- The VST3 has no input bus, so **passthrough and capture exist only in the CLAP build**. Upstream makes the same split (separate Capture VST3). This is the main format finding.

**Bitwig MIDI routing [partly verified, needs a live probe]**
- Forum evidence: audio effects in Bitwig generally need a **Note Receiver** note FX placed before the plugin to get notes, and the plugin must be set up to accept MIDI. No source found confirming that a CLAP/VST3 effect gets upstream notes without it ([KVR Devious Machines routing](https://deviousmachines.freshdesk.com/support/solutions/articles/43000673951-bitwig-midi-routing), [KVR CLAP thread](https://www.kvraudio.com/forum/viewtopic.php?p=8869224)).
- Muting upstream audio and filtering downstream MIDI are different things: SOUND DETOX can only silence what reaches its own input and decline to forward notes. It cannot stop the upstream instrument from having already received the notes. Muting the dry signal inside the plugin (output = sampler only) is the correct and sufficient approach.
- Probe to run first (about 15 minutes in Bitwig): load the current CLAP after an instrument with and without a Note Receiver and log whether `processBlock` receives note events. This one result decides whether the CLAP needs the Note Receiver step documented, or a CLAP-side declaration change.
- Do not try to change the plugin's host-visible type at runtime. Keep the CLAP effect with a note input port.

**Sampler engine: recommend a small custom voice, not JUCE `Synthesiser`**
- JUCE `SamplerVoice` uses linear interpolation, a fixed ADSR, and `SamplerSound` copies the whole sample at construction on the message thread; sound swaps need locking or a new `Synthesiser`. The required behaviour (instant swap, fade, mono 808 glide later, large loops) is easier to guarantee with ~150 lines of own code: N voices, each reading from a refcounted immutable buffer (`std::shared_ptr` swapped via an atomic pointer, buffer released off the audio thread).
- Reuse the existing decode path (`formatManager`, the preview slice decoding already done off-thread at `PluginProcessor.cpp:193`).
- Essential: note-on/off, velocity, repitch by playback rate with cubic or linear interpolation, short attack/release ramp, mono or small polyphony, one-shot and gated, all-notes-off on mode or result change, pitch bend.
- Optional, later: glide/legato for 808s, loop points, auto root-note detection, multisample by register.
- Root note: for samples, parse filename (e.g. `C#2`, `A#1`, `_Fm_`) and metadata first, manual override in the UI, default C4 or unpitched (no repitch) for drums. Not stored in the index today **[verified: absent from metadata.json]**.
- Preset results: the preview root is `note_midi` (60) unless that note rendered silent, in which case the nearest anchor is used (`renderer.py:307-367`); **which note was used is not recorded**, so root note for preset previews is unreliable. Fix: record the actual root in the DB/metadata at render time (small change in `render_preset` return).

**Is WAV vs MP3 important?** Yes for repitch: MP3 adds encoder delay and lossy artifacts that get pitched down 1-2 octaves; the fork's WAV previews are the better source. The 10 anchor clips are 1 s fingerprints, deleted after embedding and too short to use as multisamples. Preview normalization to -1 dBFS and trailing-silence trim (`renderer.py:137-159`) are fine for audition; a long-release patch trimmed short is a limitation to note. Multi-register playback (C2 mid/low) is a later nice-to-have.

**Wiring:** the editor passes the highlighted result to the processor through an atomic request (selected path plus a generation counter), and the sample is decoded on a worker thread, never in `processBlock`. JUCE `SamplerVoice` behaviour above is from JUCE's documented design **[not re-checked against the pinned JUCE version]**.

## 4. Native Serum hosting: go / no-go

**Recommendation: No-go for now.** Evidence:
- JUCE can host VST3 (`AudioPluginFormatManager`/`VST3PluginFormat`), and loading state is `setStateInformation`. But `.SerumPreset` is Serum 2's own format; forum threads show raw `.vstpreset`/chunk loading is fragile and plugin-specific ([JUCE forum on loading chunks](https://forum.juce.com/t/easiest-way-to-load-own-chunk-into-vst3-plugin/61930), [setState before audio](https://forum.juce.com/t/for-vst3-audioplugininstance-setstateinformation-does-not-work-unless-audio-has-processed-beforehand/68696)). The fork's existing path loads Serum 2 presets through DawDreamer in an offline Python process, not in real time.
- Cost: hosting a plugin inside a plugin means plugin lifecycle and message-thread requirements, preset loads that can glitch audio, doubled CPU/RAM per instance, crash blast radius (a Serum crash takes down the DAW project), host/transport/latency forwarding, and state recall for a nested plugin.
- Benefit is small compared to drag-and-drop into Serum. Repitch playback of the rendered preview already gives a usable (and often interesting) audition.
- Revisit only if repitch auditioning proves insufficient in real use; start with a one-day spike limited to "does `.SerumPreset` load via `setStateInformation` at all" before any design.

## 5. Architecture and UX proposal

**Signal flow (CLAP effect):**
```
host input --> [dry] --> ReferenceCapture tap (always dry only)
                |
     mode == Passthrough: out = dry (+ ordinary preview, as today)
     mode == MIDI:        out = SamplerEngine(MIDI) x ramp(gain), dry muted by ramp
                          (+ ordinary preview, as today)
```
- Mode is an atomic enum in the processor, default **Passthrough** (existing instances unchanged), saved in plugin state with the same default if absent.
- Switching mode or result: 5-10 ms gain ramp on dry and on the sampler output, all-notes-off on mode change, no allocation in `processBlock`.
- Capture tap stays on dry in both modes, so recording the original sound keeps working; recording the MIDI-played result is a separate optional feature, not part of the first build.
- Ordinary preview stays on its own path and is independent (its own gain, existing standalone-capture guard).
- Passthrough must stay bit-identical when MIDI mode and preview are inactive: write a test that compares output buffer to input.

**Result change while notes are held:** recommended behaviour is "next note-on uses the new sound; held notes finish on the old buffer with a short release". Immediate retrigger sounds jarring during a sequence; crossfading doubles voices for no real benefit; waiting without releasing holds old buffers alive. This also matches the shared-buffer design above (old buffer freed when its last voice ends).

**UX (minimum):** one small Passthrough | MIDI toggle in the existing header or results footer (same theme tokens); the highlighted row is the MIDI sound; a root-note field shown only when MIDI mode is on and the highlighted result is a sample or preset. No new tab, no "load into sampler" button. Layer mode deferred.

## 6. Roadmap and acceptance criteria

Order (each step its own milestone and commit; sync and features on separate branches):

1. **Baseline** (current fork): run `eval-matching` and record index size, query latency and RAM. Accept: numbers saved in `docs/research/baseline.md`.
2. **Sync branch** `sync/upstream-c6f23cf`: merge upstream, resolve conflicts keeping fork features at the edges (AGENTS.md), side-by-side `index-v3`. Accept: parity report vs upstream, mixed-search eval equal or better than baseline, feedback tests pass, Windows build ends with `OK: SoundDetoxSetup.exe`.
3. **Cherry-picks** that do not need the new model (can land earlier, separate small commits): backend autostart recovery, indexer memory fixes, ETA display, non-ASCII paths.
4. **MIDI probe in Bitwig** (15 min): does the CLAP effect receive notes, with and without Note Receiver. Accept: result recorded; decides CLAP declaration and docs.
5. **Sampler engine + mode switch** (new branch `feature/midi-playback`, after step 2 lands or independently since it touches the plugin only): samples first, then presets via repitched preview. Accept: validation matrix below.
6. **Preset root-note recording** at render time (needed for step 5 presets). Accept: root note stored per preview.
7. Native Serum hosting: **not scheduled**.

**Validation matrix** (A = automated, S = standalone runtime, L = live DAW):
- A: passthrough bit-identical with MIDI/preview inactive; sampler pitch at several notes; note-off and stuck-note tests; all-notes-off on switch; mono and stereo; 44.1/48/96 kHz; buffer sizes 32 to 2048; state save/reload default.
- S: rapid result switching; large file loading; no allocation in `processBlock` (check with a debug allocator hook); editor close/reopen.
- L (Bitwig, CLAP): MIDI arrives after an instrument; mode switching during playback; transport stop; held notes during result change; capture still records dry; preview still independent; CPU and dropouts while loading; project save/reload. VST3: only the instrument build is applicable (no input), so MIDI mode is CLAP-first.
- Existing library and feedback preserved after sync: run `tests/test_search_feedback.py`, `tests/test_mixed_library.py`.

## 7. Decisions needed from you

1. **Sync base:** merge upstream into a branch from `feature/search-feedback` (recommended), or from `main`? Is `feature/search-feedback` ready to be the base?
2. **Preset re-render time:** v3 requires re-rendering all 2,734 presets (~1+ hour, Serum must be closed in your DAW). OK to schedule it after the sync branch is ready?
3. **Deep Match:** skip (recommended, preset-only and re-renders through Serum) or adopt as opt-in preset-only?
4. **MIDI mode scope:** CLAP-only first (recommended, since the VST3 has no audio input), or add an input bus to the VST3 as well?
5. **Preview format:** keep WAV previews (recommended for repitch) or follow upstream's dual MP3 previews?
6. **Native Serum hosting:** confirm no-go for now.
