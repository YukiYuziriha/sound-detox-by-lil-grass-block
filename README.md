# Sound Detox by Lil Grass Block

Find samples and Serum presets that sound like what you’re hearing. Drop in an audio clip or record a sound, and Sound Detox searches your own library on your PC.

**[Download Sound Detox for Windows (64-bit)](https://github.com/YukiYuziriha/sound-detox-by-lil-grass-block/releases/latest/download/SoundDetoxSetup.exe)** · [Release notes](https://github.com/YukiYuziriha/sound-detox-by-lil-grass-block/releases/latest)

## What you can do

- **Find samples and presets in one search.** See both together, or filter to just the kind you want.
- **Record sound playing on your PC.** Use the standalone app to grab audio from a browser or another app. Quiet recordings get louder automatically when you stop, without changing your PC’s volume. You can pin Sound Detox on top while you work.
- **Record straight from a synth in Bitwig.** Put the Sound Detox effect after your synth and capture what you’re playing without changing what comes out of the track.
- **Preview sounds and rate the matches.** Mark results as good or bad to get better suggestions for the sound you’re looking for.

## Get started

1. Close your music software if it’s open, then run the installer. Pick what you want to install: **Standalone** to use it on its own, **CLAP** to record from a track, or **VST3** to search with audio files inside your music software. Each has its own checkbox and install location.
2. Click **Add folder** in setup or settings and choose your sample folders or preset packs. Let Sound Detox scan them. You only need an installed, activated copy of **Serum 2** if you want to search Serum presets. First-time setup may need internet access for downloads.
3. Drop an audio clip into Sound Detox or [record one](#record-a-reference-on-windows), then click **Search**. Preview the results and drag out the sample you want.

Already using Sound Detox? Leave your library settings as they are during setup to keep your folders and avoid scanning everything again.

## Record a reference on Windows

- **From your PC:** Open **Sound Detox** from the Start menu. Leave the sound source on **System default** unless the app you want to record plays through a different device. Click **Record**, play the sound, then click **Stop**. Quiet takes are turned up automatically; recordings that are already loud enough are left alone.
- **From a synth in Bitwig:** Add the **Sound Detox CLAP** effect after your synth. Click **Record**, play the synth, then click **Stop**. Sounds you preview in Sound Detox aren’t added to the recording.

After recording, select the part you want to match, listen back, or click **Search**.

## Setup and troubleshooting

- If you installed a plugin and it doesn’t show up, rescan plugins in your music software and check that it scans the folder you chose in setup.
- If a PC recording is silent, check that you picked the device the sound is playing through. ASIO or exclusive audio may bypass Windows system audio recording.
- Recorded takes are saved as WAVs in `%APPDATA%\SerumFinder\Reference Takes`. They aren’t added to your search library.
- **Move sample/preset to Recycle Bin** moves the original file, not just the search result. Check the path before confirming. Removing a library folder from Sound Detox does not delete its files.

## Enable legacy `.fxp` rendering

Native `.SerumPreset` files go directly to Serum 2. For legacy `.fxp` files, the backend uses [flp-extract-fxp at `4398d17`](https://github.com/pycabbage/flp-extract-fxp/tree/4398d17ee578ec488a808e83b90e61cf1c719f4d) to create a disposable native preset, then renders it with the same Serum 2 VST3. Originals are not modified. Conversion or render failures are reported per file; they do not stop the queue.

To build a self-contained **local Windows x64** installer, install Rust with the `x86_64-pc-windows-msvc` target and run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build_windows.ps1 -KeepInstallerInBuildDirectory -BundleLocalFxp
```

This builds the pinned converter from source and embeds it at `tools/flp-extract-fxp.exe`. Run `plugin/build/SoundDetoxSetup_artefacts/Release/SoundDetoxSetup.exe`; a standalone install extracts and uses the converter automatically. Do not redistribute that local build: the converter code is MIT, but its embedded Serum 2-derived data has not been cleared for redistribution. Public CI installers do not include it. For development or non-bundled installs, the backend also accepts an absolute executable path in `SOUND_DETOX_FXP_CONVERTER`. Restart the backend before reindexing after changing the converter.

On Windows with Serum 2.1.5, five real FXPs from three packs rendered without opening a plugin editor, and the input hashes were unchanged. A corrupt FXP was skipped and the queue continued. The converter reported a routing assumption on the tested FXPs; no matching Xfer importer references were available to verify exact fidelity. Broader external-asset support and legacy preset handoff into Serum 2 remain unverified.

## How matching works

Sound Detox builds on [Serum Finder at `9d0233f087005e533ce257967b263a5545d7f341`](https://github.com/eternalyouthy/serum-finder/tree/9d0233f087005e533ce257967b263a5545d7f341). The index uses Serum Finder's pretrained timbre ONNX encoder, pitch-shift-aware CQT fingerprints, and supporting CLAP embeddings. Presets retain multiple MIDI pitch anchors; samples are analyzed from their original audio. Candidates from both sources are scored before truncating to the requested result count. The two checkboxes filter the active search without rebuilding the library, and identical copies of the reference are excluded. The tests verify that either source can rank first on controlled inputs; they do not establish ranking quality on a representative production library.

Ratings are stored locally for the selected reference and region. They adjust ranking without retraining the model or changing the displayed similarity score. Recognized Serum asset folders, such as wavetables and impulses, are skipped in sample searches unless you add them directly.

If you need to run offline, install Python dependencies and cache the `laion/clap-htsat-unfused` checkpoint first, then set `HF_HUB_OFFLINE=1`. The timbre encoder is bundled and matching runs locally. The CLAP model is separate from the CLAP plugin format.

## Build from source

On Windows, run from PowerShell in the repository root with Visual Studio C++ desktop tools, CMake, and Python available:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

The script builds and checks the `SoundDetoxSetup.exe` payload. The CPU-limit wrapper comes from the sibling Heaven checkout; see the [development guidelines](AGENTS.md). See the [fork plan](SERUM_FINDER_FORK_PLAN.md) and [live capture plan](LIVE_CAPTURE_PLAN.md) for release gates and validation status. Backend tests:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 uv run --no-project --python 3.12 --with-requirements requirements.txt python -m unittest discover -s tests -v
```

## License and attribution

Sound Detox is based on [Serum Finder](https://github.com/eternalyouthy/serum-finder) and distributed under the [GNU AGPL v3](LICENSE).

The plugin, standalone app, and installer use a design inspired by [Heaven](https://github.com/YukiYuziriha/heaven-by-lil-grass-block). The bundled `.ZedMono` regular and bold faces are [Lilex](https://github.com/mishamyrt/Lilex), acquired from [Zed revision `344bcda06a42124147911e689684d48a8853ef6b`](https://github.com/zed-industries/zed/tree/344bcda06a42124147911e689684d48a8853ef6b). Lilex is © 2019 The Lilex Project Authors and distributed under the [SIL Open Font License 1.1](plugin/Resources/fonts/Lilex-OFL.txt). The Unbounded typeface is © The Unbounded Project Authors, under the [SIL Open Font License 1.1](plugin/Resources/fonts/OFL.txt).

The separate `flp-extract-fxp` project declares an MIT license for its code; the converter build with embedded Serum 2-derived data is local-only and must not be redistributed.

Before publishing installers, verify redistribution rights for the bundled ONNX model and other assets, include applicable license notices, and make the corresponding source for the exact build available. Passing CI does not replace asset review or the live DAW checks in the linked plans.

Serum is a product of Xfer Records. Sound Detox is not affiliated with Xfer and uses your licensed copy.
