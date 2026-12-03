# Serum Finder (VST3 Synth + FX + Local CLAP Engine)

Local, offline audio-similarity preset finder for **Xfer Serum 1** (`.fxp`) and **Xfer Serum 2** (`.SerumPreset` + `.fxp`), packaged as two native 64-bit **VST3 plugins** for FL Studio and other DAWs, backed by a local Python FastAPI + CLAP (`laion/clap-htsat-unfused`) service.

## How Matching Works

Every preset is rendered (with its own FX, exactly as it ships) at 10 notes, C1..F#5 every 6 semitones, reloading the patch before each note. Each render becomes a fingerprint: a semitone-spaced constant-Q spectrogram of the first 0.6 s after the onset. A dropped sample is fingerprinted the same way and compared against every render, transposed by up to +-4 semitones, so it matches whatever note it was played on. That score is blended with CLAP similarity (`0.3` weight) of the preset preview, which helps rank near-identical patches.

Matching accuracy on 187 random library presets bounced on non-anchor notes with random length (0.5-1.8 s), velocity and MP3 encoding: **94% correct preset at #1, 98% in the Top-5** (fingerprint alone 91%, CLAP alone 72%, the previous dry-render CLAP pipeline lower still).

Changing the fingerprint bumps `FEATURE_VERSION` in `src/features.py`; the indexer then re-renders the library automatically.

## Two VST3 Plugins (Load Anywhere in FL Studio)

- **`Serum Finder.vst3` (Synth / Generator):** Load directly in the **FL Studio Channel Rack** alongside Serum / Serum 2. Drop any sample (`<= 20s`), get the Top-7 matching presets, audition previews through the channel, or drag matched presets (`:: Drag`) directly into Serum / Serum 2.
- **`Serum Finder FX.vst3` (Effect):** Load on any **Mixer / Master insert** for transparent stereo pass-through + live **Capture Track (3s)** recording straight from the track.

## Quick Install (Minimalist GUI Installer)

1. Ensure Python environment is set up:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Double-click **`SerumFinderSetup.exe`** in the project root:
   - Auto-detects `C:\Program Files\Common Files\VST3`, Serum 1 / Serum 2 plugins, and `Documents\Xfer\Serum Presets\Presets` + `Documents\Xfer\Serum 2 Presets\Presets`.
   - Click **Install** (grants UAC once if installing into `Program Files`).
3. In **FL Studio**: `Options -> Manage plugins -> Find installed plugins` — both `Serum Finder` (Synth) and `Serum Finder FX` (Effect) will appear.

## Build from Source

```powershell
cmake -S plugin -B plugin/build -G "Visual Studio 18 2026" -A x64 -DFETCHCONTENT_BASE_DIR="plugin/_deps"
cmake --build plugin/build --config Release --target SerumFinder_VST3 SerumFinderFX_VST3 SerumFinderSetup --parallel
```

## CLI Usage (Optional)

- Batch index Serum 1 & Serum 2 libraries (resumable, crash-isolated, parallel; search works while it runs):
  ```powershell
  .\.venv\Scripts\python.exe -m src.indexer
  ```
- Start local backend manually (plugins also auto-start it via `%APPDATA%\SerumFinder\backend.json`):
  ```powershell
  .\.venv\Scripts\python.exe server.py
  ```
