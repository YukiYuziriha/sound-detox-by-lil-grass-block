<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="plugin/Resources/lockup-dark.png">
    <img src="plugin/Resources/lockup-light.png" alt="Serum Finder" width="440">
  </picture>
</p>

# Serum Finder

Drop an audio sample, get the **Xfer Serum** presets that sound like it. Works offline with your own
libraries: **Serum 1** (`.fxp`) and **Serum 2** (`.SerumPreset` and `.fxp`).

It ships as a 64-bit **VST3 instrument** for FL Studio and other DAWs, plus a Windows setup app. The
matching runs in a local Python service (FastAPI) that the plugin starts on its own.

## How matching works

1. **Indexing.** Every preset is rendered through your own Serum, with its FX as shipped, at 10 notes
   (C1..F#5, every 6 semitones). The patch is reloaded before each note. Each render becomes both a
   semitone-spaced CQT fingerprint and a 192-dim learned ONNX timbre embedding (`models/timbre_encoder_v1.onnx`).
   A C4 preview is also embedded with CLAP (`laion/clap-htsat-unfused`).
2. **Search.** The dropped sample is scored across the learned ONNX timbre encoder (`1.0`),
   pitch-shift-tolerant CQT fingerprint (`0.25`), and register-aware CLAP similarity (`0.08..0.30`).
   A warm search takes ~0.4 s.
3. **Duplicates.** Identical presets (same file, same Serum 1 chunk or Serum 2 parameter tree, or
   near-identical fingerprints) are collapsed into one result, shown as "also in: ...".

Changing the feature schema bumps `FEATURE_VERSION` in `src/features.py` (currently `4`); the indexer
then re-renders the library automatically.

### Accuracy

Benchmarks (`FEATURE_VERSION = 4`, 3,749 non-arp presets across 3,988 indexed patches, `10` anchors):

| Searched against | #1 | Top 5 | Top 7 |
| --- | --- | --- | --- |
| Full library (`seed=1234`, `n=199`) | **98.0%** | **98.5%** | **98.5%** |
| 200-preset subset (`seed=1234`) | **99.0%** | **100.0%** | **100.0%** |
| Bass presets played low (A0..D#2, `n=200`) | **96.0%** | **99.5%** | **99.5%** |
| Real-world contexts (`melody / chord / drums / cut tail`, `n=120`) | **79.2%** | **90.8%** | **94.2%** |
| User real samples (`n=22`) | **95.5%** | **95.5%** | **95.5%** |

Progress, ablations, and training notes are logged in [docs/ALGO_PROGRESS.md](docs/ALGO_PROGRESS.md) and
[docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md).

## Install (Windows)

Download and run the standalone **`SerumFinderSetup.exe`** anywhere on Windows (it bundles the VST3
plugin, ONNX model, and Python backend inside a single executable and unpacks them automatically into
`%LOCALAPPDATA%\SerumFinder`). It has three steps:

1. **Setup.** Checks Python and installs the environment and packages if they are missing (it can
   also install Python 3.12 per user via `winget`, or link to python.org). Finds Serum 1, Serum 2
   and your preset folders; you can add or remove folders. Each folder shows how many Serum 1 and
   Serum 2 presets it holds. An optional checkbox allows the Python renderer through Windows
   Defender Controlled Folder Access, so indexing does not trigger "blocked" alerts.
2. **Install & index.** Copies `Serum Finder.vst3` to the VST3 folder (one UAC prompt for
   `Program Files`), then renders and analyses every preset through your Serum: about 1 hour
   per 4,000 presets on 16 threads. You can pause and resume. Later runs index only new presets.
3. **Done.** Open your DAW (FL Studio, Ableton Live, Reaper, Cubase, Studio One, or any 64-bit VST3
   host), scan for new VST3 plugins, and load **Serum Finder** as a VST3 instrument.

## The plugin

Load **Serum Finder** as a VST3 instrument in your DAW (for example, in the FL Studio Channel Rack or
on an Instrument track) alongside Serum or Serum 2.

- **Search:** drop a sample (up to 20 s) or browse for one, then get the top matches (Top-K 1–20,
  7 by default). Filter by synth (Serum 1 / Serum 2) and hide arp presets. Audition previews through
  the channel, or drag a match (`:: Drag`) straight into Serum.
- **Libraries & Indexer:** add, create or remove preset folders and run the indexer from inside the
  DAW.
- Dark and light themes (moon / sun button). The plugin opens dark and remembers your choice; setup
  opens light. Click the logo for the About panel.

## Build from source

Needs Visual Studio 2026 (C++ workload) and CMake; JUCE is fetched on the first configure.

```powershell
cmake -S plugin -B plugin/build -G "Visual Studio 18 2026" -A x64 -DFETCHCONTENT_BASE_DIR="plugin/_deps"
```

```powershell
cmake --build plugin/build --config Release --target SerumFinder_VST3 SerumFinderSetup --parallel
```

The build copies `SerumFinderSetup.exe` and `Serum Finder.vst3` into the project root. Logo PNG/ICO
files are generated from the mark geometry by `plugin/Resources/make_icons.py` (needs Pillow).

## Command line (optional)

Index the libraries from `config.json` (resumable, crash-isolated, parallel; search works while it
runs):

```powershell
.\.venv\Scripts\python.exe index_library.py
```

Start the backend by hand (the plugin normally starts it via `%APPDATA%\SerumFinder\backend.json`):

```powershell
.\.venv\Scripts\python.exe server.py
```

It listens on `127.0.0.1:8765`. `config.example.json` lists the settings.

## Project layout

| Path | What it is |
| --- | --- |
| `src/` | Rendering (`renderer.py`, `render_worker.py`), fingerprints (`features.py`), CLAP (`embedder.py`), indexing, search and duplicate detection |
| `server.py` | Local FastAPI backend used by the plugin |
| `index_library.py` | Command-line indexer |
| `plugin/Source/` | JUCE VST3 plugin |
| `plugin/Installer/` | `SerumFinderSetup.exe` |
| `plugin/Resources/` | Logo, app icon and fonts |
| `data/` | Index, previews and benchmark output (not in git) |

## License

Serum Finder is licensed under the [GNU AGPL v3](LICENSE). The Unbounded typeface used in the logo
is © The Unbounded Project Authors, licensed under the
[SIL Open Font License 1.1](plugin/Resources/fonts/OFL.txt).

Serum is a product of Xfer Records; Serum Finder is not affiliated with it and needs your own
licensed copy.
