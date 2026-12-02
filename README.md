# Serum Finder (VST3 Plugin + Local CLAP Engine)

Local, offline audio-similarity preset finder for **Xfer Serum 1** (`.fxp`) and **Xfer Serum 2** (`.SerumPreset` + `.fxp`), packaged as a native 64-bit **VST3 plugin** (`Serum Finder.vst3`) for FL Studio and other DAWs, backed by a local Python FastAPI + CLAP (`laion/clap-htsat-unfused`) service.

## Architecture

- **VST3 Plugin (`plugin/` -> `Serum Finder.vst3`)**: C++17 / JUCE 8 plugin that runs inside FL Studio as an effect/utility plugin:
  - **Search Tab:** Drag-and-drop any `.wav`/`.mp3`/`.flac` sample (or capture 3.0s directly from the mixer track), filter by `All` / `Serum 1` / `Serum 2`, audition matched presets directly inside the DAW, open the preset folder in Explorer, or drag a matched preset row directly into Serum / Serum 2.
  - **Libraries & Indexer Tab:** Auto-detects or configures Serum 1 & Serum 2 plugin paths and preset folders (`Documents\Xfer\Serum Presets\Presets` & `Documents\Xfer\Serum 2 Presets\Presets`), and starts/pauses resumable indexing with live progress.
- **Local Python Backend (`server.py`, `src/`)**:
  - `src/renderer.py` & `src/render_worker.py`: Crash-isolated subprocess batch renderer supporting Serum 1 (`.dll` via `dawdreamer` or `.vst3` via `pedalboard`) and Serum 2 (`.vst3` via `dawdreamer` + `serum2-preset-loader`).
  - `src/embedder.py`: Extracts L2-normalized 48 kHz CLAP audio embeddings (`laion/clap-htsat-unfused`).
  - `src/indexer.py`: Resumable SQLite (`presets.db`) + `embeddings.npy` / `metadata.json` builder.
  - `src/search.py`: Cosine-similarity Top-K search engine.

## Setup

1. Create a Python 3.10+ virtual environment and install dependencies:
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Build the VST3 plugin (requires Visual Studio with C++ Desktop tools / CMake):
   ```powershell
   cmake -S plugin -B plugin/build -G "Visual Studio 18 2026" -A x64
   cmake --build plugin/build --config Release --target SerumFinder_VST3 --parallel
   ```

3. Install `Serum Finder.vst3` into `C:\Program Files\Common Files\VST3\` and register backend discovery (`%APPDATA%\SerumFinder\backend.json`):
   ```powershell
   .\install_vst3.ps1
   ```

4. In **FL Studio**: open `Options -> Manage plugins` and click **Find installed plugins** — `Serum Finder` (`Serum Finder.vst3`) will appear alongside Serum / Serum 2.

## CLI Usage (Optional)

- **Smoke test a single preset:**
  ```powershell
  .\.venv\Scripts\python.exe test_vst.py --preset "path\to\preset.fxp" --output test_out.wav
  ```
- **Run/resume batch indexing from CLI:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.indexer
  ```
- **Start the backend manually** (the VST3 plugin also auto-launches it via `backend.json`):
  ```powershell
  .\.venv\Scripts\python.exe server.py
  ```
