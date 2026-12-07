<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="plugin/Resources/lockup-dark.png">
    <img src="plugin/Resources/lockup-light.png" alt="Serum Finder" width="440">
  </picture>
</p>

# Serum Finder

Drop an audio sample, get the **Xfer Serum** presets that sound like it. Works offline with your own
libraries: **Serum 1** (`.fxp`) and **Serum 2** (`.SerumPreset` and `.fxp`).

It ships as a 64-bit **VST3 instrument** for FL Studio and other DAWs (plus AU on macOS), as a
**desktop app** that runs without a DAW, and with a setup app that installs both. The matching runs
in a local Python service (FastAPI) that the plugin starts on its own.

News and updates: Telegram channel [t.me/serumfinder](https://t.me/serumfinder).

## How matching works

1. **Indexing.** Every preset is rendered through your own Serum, with its FX as shipped, at 10 notes
   (C1..F#5, every 6 semitones). The patch is reloaded before each note. Each render becomes both a
   semitone-spaced CQT spectrogram fingerprint and a 256-dim embedding from a custom **1.7M-parameter**
   (`1,743,123` params) 2D ResNet ONNX timbre encoder (`models/timbre_encoder_v2.onnx`, `6.67 MB`) trained
   from scratch on 96-bin CQT spectrograms. A C4 preview is also embedded with pretrained CLAP
   (`laion/clap-htsat-unfused`).
2. **Search.** The dropped sample is scored across the custom 1.7M-param ONNX timbre encoder (`1.0`),
   pitch-shift-tolerant CQT spectrogram fingerprint (`0.25`), and register-aware pretrained CLAP
   similarity (`0.08..0.30`). A warm search takes ~0.49 s across ~7.6k presets (~0.3 s on 4k presets).
3. **Duplicates.** Identical presets (same file, same Serum 1 chunk or Serum 2 parameter tree, or
   near-identical fingerprints) are collapsed into one result, shown as "also in: ...".

Changing the feature schema bumps `FEATURE_VERSION` in `src/features.py` (currently `5`); the indexer
then re-renders the library automatically.

### Training data & coverage

- **Dataset (`dataset_v2`):** The `1.7M`-parameter timbre encoder (`models/timbre_encoder_v2.onnx`) was
  trained from scratch on **138,446 rendered audio samples** (10 anchor views per patch) from **13,883
  Serum 1 & Serum 2 presets**: `6,946` unique real presets, `5,988` parameter-mutated presets (`3,000`
  Serum 1 + `2,988` Serum 2), and `949` randomized Serum 1 presets (`114,467` train views across `11,460`
  presets under a zero-leakage pack/vendor split, with harmonic chord, drum-mix, reverb, and cut-tail
  augmentations).
- **Genre coverage & limitations:** Training data mainly covers popular mainstream preset packs, EDM,
  and some pop, because the dataset was limited to the author's and iBenji's preset libraries. It was
  **not** trained on phonk synths/presets (for out-of-domain sounds, the CQT spectrogram fingerprints and
  pretrained CLAP still contribute to matching).

### Accuracy

Benchmarks (`timbre_encoder_v2.onnx`, `10` anchors, `1.0 / 0.25 / 0.08..0.30` blend):

| Searched against | #1 | Top 5 | Top 7 |
| --- | --- | --- | --- |
| Full library (`seed=1234`, `n=198`, pool `3,749`) | **97.0%** | **98.5%** | **99.0%** |
| Live 200-preset subset (`FEATURE_VERSION=5`, `seed=1234`, pool `200`) | **98.0%** | **100.0%** | **100.0%** |
| Bass presets played low (A0..D#2, `n=200`, pool `3,749`) | **96.0%** | **99.5%** | **99.5%** |
| Real-world contexts (`melody / chord / drums / cut tail`, `n=119`, pool `3,749`) | **84.9%** | **96.6%** | **98.3%** |
| Held-out complex Serum 2 packs (`combined_full`, `n=200`, pool `3,949`) | **94.0%** | **99.0%** | **99.5%** |
| Live full library (`FEATURE_VERSION=5`, `n=200`, pool `7,248`) | **94.0%** | **97.0%** | **97.5%** |
| Live bass-low (`FEATURE_VERSION=5`, `n=200`, pool `7,248`) | **96.0%** | **99.5%** | **99.5%** |
| User real samples (`n=22`, pool `3,749` Blend) | **95.5%** | **100.0%** | **100.0%** |
| User real samples (`n=45`, live `FEATURE_VERSION=5`, pool `7,260`) | **97.8%** | **97.8%** | **97.8%** |
| User real samples, short `0.35 s` (`n=45`, live pool `7,260`) | **95.6%** | **97.8%** | **97.8%** |

All benchmarks use zero-leakage pack/vendor splits; single-query ONNX inference takes ~11.4 ms on CPU (8 threads).

> **Note:** These figures were measured on the author's preset libraries when the matching preset is present in the index. On your own library, accuracy will differ—especially for sound styles or genres that were not in the training packs, or when searching for a sound whose exact preset is not installed locally (in that case Serum Finder returns the closest-sounding patches from your indexed presets).

## Install (Windows)

Download and run the standalone [**`SerumFinderSetup.exe`**](https://github.com/eternalyouthy/serum-finder/releases/latest/download/SerumFinderSetup.exe) from [GitHub Releases](https://github.com/eternalyouthy/serum-finder/releases/latest) anywhere on Windows (it bundles the VST3
plugin, ONNX model, and Python backend inside a single executable and unpacks them automatically into
`%LOCALAPPDATA%\SerumFinder`). It has three steps:

1. **Setup.** Checks Python and installs the environment and packages if they are missing (it can
   also install Python 3.12 per user via `winget`, or link to python.org). Finds Serum 1, Serum 2
   and your preset folders; you can add or remove folders. Each folder shows how many Serum 1 and
   Serum 2 presets it holds. An optional checkbox allows the Python renderer through Windows
   Defender Controlled Folder Access, so indexing does not trigger "blocked" alerts.
2. **Install & index.** Copies `Serum Finder.vst3` to the VST3 folder (one UAC prompt for
   `Program Files`) and the **Serum Finder** desktop app to `%LOCALAPPDATA%\Programs\Serum Finder`
   with shortcuts on the Desktop and in the Start menu (on macOS the app goes to Applications), then renders and analyses every preset through your Serum: about 1 hour
   per 4,000 presets on 16 threads. You can pause and resume. Later runs index only new presets.
3. **Done.** Open your DAW (FL Studio, Ableton Live, Reaper, Cubase, Studio One, or any 64-bit VST3
   host), scan for new VST3 plugins, and load **Serum Finder** as a VST3 instrument. To search with a
   sound from your project, add the **Serum Finder Capture** effect to the track or the master bus.
   Setup asks for its folder separately (*Capture (FX)*); by default it is the same VST3 folder.

## The plugin

Load **Serum Finder** as a VST3 instrument in your DAW (for example, in the FL Studio Channel Rack or
on an Instrument track) alongside Serum or Serum 2.

- **Search:** drop a sample (up to 20 s) or browse for one, then get the top matches (Top-K 1–20,
  7 by default). Filter by synth (Serum 1 / Serum 2) and hide arp presets. Audition previews through
  the channel, or drag a match (`:: Drag`) straight into Serum.
- **Record from your mix (Serum Finder Capture):** a second plugin, an audio effect installed
  together with the instrument (VST3 on Windows and macOS, plus AU on macOS). Put it on the master
  bus or on any track, press **Record**, play your project, press **Stop**. It searches with what was
  recorded (up to 60 s; silence at both ends is cut). Move the fragment on the waveform and the
  search re-runs. The audio passes through unchanged, with no latency; preset previews you play from
  it are not recorded. On macOS this is the way to search with sound from your projects.
- **Record PC Audio (Windows desktop app):** **Record** starts at once and records what the computer
  plays (the Windows default output). The small arrow next to it picks another output device; the
  choice is remembered.
- While recording, both show the waveform as it comes in (a flat line means nothing is arriving: wrong
  device, or playback not started), and a yellow **Pause** / **Resume** button. Recordings are saved
  as WAV files in the `SerumFinder/Recordings` folder (the newest 30 are kept).
- **Libraries & Indexer:** add, create or remove preset folders and run the indexer from inside the
  DAW. While it runs, it shows about how long is left.
- **Desktop app:** the same window as a standalone program (Desktop / Start menu shortcut on Windows,
  Applications on macOS), for searching without opening a DAW. Previews play through the audio
  output chosen under *Options*.
- Dark and light themes (moon / sun button). The plugin opens dark and remembers your choice; setup
  opens light. The logo (or the *i* button) opens the About panel with links to the Telegram channel
  (news and updates) and GitHub.

## Build from source

Needs Visual Studio 2026 (C++ workload) and CMake; JUCE is fetched on the first configure.

```powershell
cmake -S plugin -B plugin/build -G "Visual Studio 18 2026" -A x64 -DFETCHCONTENT_BASE_DIR="plugin/_deps"
```

```powershell
cmake --build plugin/build --config Release --target SerumFinder_VST3 SerumFinder_Standalone SerumFinderSetup --parallel
```

Or do both steps and verify the embedded payload in one go:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

The build copies `SerumFinderSetup.exe`, `Serum Finder.vst3` and `Serum Finder Capture.vst3` into
the project root for local testing; all are git-ignored (released installers come from GitHub Actions). Logo PNG/ICO
files are generated from the mark geometry by `plugin/Resources/make_icons.py` (needs Pillow).

Contributors: enable the pre-push guard once per clone with `git config core.hooksPath .githooks`
(it blocks committed build outputs and, on Windows, pushing installer changes without a rebuild).

## Install (macOS)

Download [**`SerumFinderSetup-macOS.dmg`**](https://github.com/eternalyouthy/serum-finder/releases/latest/download/SerumFinderSetup-macOS.dmg) from [GitHub Releases](https://github.com/eternalyouthy/serum-finder/releases/latest) (or the latest GitHub Actions build artifact), open it, and launch **`SerumFinderSetup.app`**. It bundles the Universal (`arm64` + `x86_64`) **VST3** and **Audio Unit (AU)** plugins, the ONNX timbre model, and the Python backend into `~/Library/Application Support/SerumFinder`.

- `SerumFinderSetup.exe` is the **Windows** installer and cannot run on a Mac. Use the `.dmg`.
- Open-source CI builds are ad-hoc signed, not notarized by Apple, so macOS blocks the first launch of the downloaded app. Copy `SerumFinderSetup.app` to **Applications**, then:
  - **Recommended on any macOS version, and required on 26 Tahoe:** open **Terminal** and run
    ```
    xattr -cr /Applications/SerumFinderSetup.app && open /Applications/SerumFinderSetup.app
    ```
    This removes the "downloaded from the internet" quarantine flag. After that the app opens with a normal double-click. On Tahoe the block often shows up only as "“SerumFinderSetup” can't be opened" with a single **OK** button, and no **Open Anyway** button appears in Privacy & Security.
  - **Without Terminal, macOS 15 Sequoia:** try to open the app once and click **Done**. Then, within about an hour, go to **System Settings → Privacy & Security**, scroll to **Security**, click **Open Anyway** next to "SerumFinderSetup was blocked…", and confirm with your password or Touch ID. Right-click → Open no longer bypasses Gatekeeper on macOS 15 and later.
  - **Without Terminal, macOS 14 Sonoma and earlier:** right-click (Control-click) `SerumFinderSetup.app` → **Open** → **Open**.
  - If the app still doesn't start after `xattr`, run `/Applications/SerumFinderSetup.app/Contents/MacOS/SerumFinderSetup` in Terminal and include its output in your bug report.
- The setup wizard detects Python 3.10–3.14 (3.12 recommended; 3.10–3.12 on Intel Mac), installs `requirements.txt` into `.venv`, detects Serum 1 / Serum 2 and your preset folders, installs `Serum Finder.vst3` and `Serum Finder.component`, and indexes your presets.

## Build from source (macOS)

Needs Xcode Command Line Tools, CMake (3.22+), Python 3.10–3.14 (3.12 recommended; 3.10–3.12 on Intel Mac), and optionally `ninja` (`brew install ninja`); JUCE is fetched on the first configure.

```bash
./scripts/build_macos.sh
```

This builds a Universal (`arm64;x86_64`) `Serum Finder.vst3`, `Serum Finder.component` (AU), and `dist/macos/SerumFinderSetup-macOS.dmg` (embedding `payload.zip` inside `SerumFinderSetup.app/Contents/Resources/`). Pushing changes on `main` builds both the Windows `.exe` and macOS `.dmg` automatically via [`.github/workflows/build-installers.yml`](.github/workflows/build-installers.yml).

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
