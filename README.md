# Serum Finder

Local, offline audio-similarity preset finder for **Xfer Serum 1** (`.fxp`) and **Xfer Serum 2** (`.SerumPreset` + `.fxp`), packaged as a native 64-bit **VST3 instrument** for FL Studio and other DAWs, backed by a local Python FastAPI + CLAP (`laion/clap-htsat-unfused`) service.

## How Matching Works

Every preset is rendered (with its own FX, exactly as it ships) at 10 notes, C1..F#5 every 6 semitones, reloading the patch before each note. Each render becomes a fingerprint: a semitone-spaced constant-Q spectrogram of the first 0.6 s after the onset. A dropped sample is fingerprinted the same way and compared against every render, transposed by up to +-4 semitones, so it matches whatever note it was played on. That score is blended with CLAP similarity (`0.3` weight) of the preset preview, which helps rank near-identical patches.

Matching accuracy (preset bounced on a random non-anchor note, random length 0.5-1.6 s and velocity, MP3), searched against a 4,000-preset library: **78% correct preset at #1, 97% in the Top-7**; for bass presets played low (A0..D#2) 60% / 80%, the rest of the Top-7 being near-identical basses. Against a 200-preset library the same test gives 94% at #1 (fingerprint alone 91%, CLAP alone 72%).

Changing the fingerprint bumps `FEATURE_VERSION` in `src/features.py`; the indexer then re-renders the library automatically.

## Install

Run **`SerumFinderSetup.exe`** from the project root. It walks through three steps:

1. **Setup** - checks Python: if the environment or its packages are missing it installs them
   (and can install Python 3.12 per-user via `winget`, or link to python.org). Detects Serum 1 /
   Serum 2 and the preset folders; folders can be added or removed here (each shows how many
   Serum 1 `.fxp` and Serum 2 `.SerumPreset` files it holds; the synth is chosen per file).
2. **Install & index** - copies `Serum Finder.vst3` (one UAC prompt for `Program Files`), then
   renders and fingerprints every preset locally through your Serum: about 1 h per 4,000 presets
   on 16 threads. Pause / resume anytime; closing early asks first, because the plugin only finds
   indexed presets. Later runs index only new presets.
3. **Done** - FL Studio: `Options -> Manage plugins -> Find installed plugins`, then add
   **Serum Finder** to the Channel Rack.

Both apps have dark and light themes (sun / moon button): setup opens light, the plugin opens dark and remembers your choice.

## The Plugin

Load **Serum Finder** in the FL Studio Channel Rack next to Serum / Serum 2. Drop any sample (`<= 20s`), get the Top-7 matching presets, audition previews through the channel, or drag a match (`:: Drag`) straight into Serum. Searching only fingerprints the dropped sample (~0.2 s).

## Build from Source

```powershell
cmake -S plugin -B plugin/build -G "Visual Studio 18 2026" -A x64 -DFETCHCONTENT_BASE_DIR="plugin/_deps"
cmake --build plugin/build --config Release --target SerumFinder_VST3 SerumFinderSetup --parallel
```

## CLI Usage (Optional)

- Batch index Serum 1 & Serum 2 libraries (resumable, crash-isolated, parallel; search works while it runs):
  ```powershell
  .\.venv\Scripts\python.exe index_library.py
  ```
- Start local backend manually (the plugin also auto-starts it via `%APPDATA%\SerumFinder\backend.json`):
  ```powershell
  .\.venv\Scripts\python.exe server.py
  ```
