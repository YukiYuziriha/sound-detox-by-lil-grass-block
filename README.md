# Sound Detox by Lil Grass Block

Sound Detox is a Windows x64 CLAP effect, VST3 instrument, and standalone app for finding local audio samples and Serum presets by sound. Search and rendering run on your machine. It searches by audio reference, not text.

## What Sound Detox adds to Serum Finder

Sound Detox forks [Serum Finder at `9d0233f087005e533ce257967b263a5545d7f341`](https://github.com/eternalyouthy/serum-finder/tree/9d0233f087005e533ce257967b263a5545d7f341). It keeps the JUCE plugin, local Python backend, and upstream matching models, and adds:

- **One ranked list for local audio samples and Serum presets.** Both sources compete for the same result slots. The independent **Samples** and **Serum Presets** filters are on by default and don't require reindexing. Use **Add folder** for sample folders, preset packs, or folders containing both.
- **Serum asset exclusions.** Recognized wavetable, impulse, multisample, and oscillator-asset folders don't clutter sample results; add an excluded folder directly to opt it back in.
- **Local feedback and file actions.** Rate good or bad matches to adjust ranking for that reference, or explicitly move a result's original file to the Recycle Bin.
- **A native Windows x64 CLAP audio effect.** Insert it after a synth to record a live search reference. The dry track signal passes through unchanged, and auditions are mixed in after the recording tap.
- **A Windows standalone app with system audio recording.** Record a Windows playback device. Quiet takes automatically get a fixed, peak-safe boost when you stop, without compression. Pin the app to keep it above other windows.
- **Optional local legacy `.fxp` conversion.** Render supported legacy presets with Serum 2 without installing Serum 1. Public installers don't bundle the converter.
- **A shared [Heaven](https://github.com/YukiYuziriha/heaven-by-lil-grass-block) Neon–inspired Flat Signal design** for the plugin, standalone, and setup, with the **Detox D** mark and Zed's **`.ZedMono` (Lilex)** typography (system monospace fallback if the font resources are absent).

## Download and install

**Windows x64 only.** Check [GitHub Releases](https://github.com/YukiYuziriha/sound-detox-by-lil-grass-block/releases) for `SoundDetoxSetup.exe`. If no installer is listed, see [Build from source](#build-from-source). macOS is not a public release target.

1. Close your DAW and any running copy of Sound Detox, then run `SoundDetoxSetup.exe` and follow setup.
2. If you install a plugin, rescan plugins in your DAW. Load **Sound Detox** as a CLAP audio effect for live recording, or as a VST3 instrument for file references. If the CLAP doesn't appear, check that your host scans the CLAP destination you chose.
3. If you install **Standalone**, open **Sound Detox** from the Start menu.

The upcoming Windows setup options are designed to give **VST3**, **CLAP**, and **Standalone** independent checkboxes and destination folders. All three are checked by default. Changing one destination doesn't change the others, and unchecking a format leaves any existing copy of that format untouched. The Windows defaults stay the same:

| Format | Default destination folder |
| --- | --- |
| VST3 | `C:\Program Files\Common Files\VST3` |
| CLAP | `%LOCALAPPDATA%\Programs\Common\CLAP` |
| Standalone | `%LOCALAPPDATA%\Programs\Sound Detox` |

When VST3 is selected, setup is designed to replace old Serum Finder bundles in the selected VST3 folder. On an upgrade, leaving the library settings unchanged preserves the existing library folders and index.

## Index a library and search

1. In setup or Sound Detox settings, use **Add folder**. Sound Detox scans subfolders and registers samples, Serum presets, or both based on the files it finds. For preset indexing, select your installed, activated **Serum 2 VST3**. Samples do not require Serum. Serum 1 is not used.
2. Start indexing and follow the scan and indexing progress. Overlapping roots merge within each source type. Removing a root removes its indexed entries unless another root covers them; it does not delete your files.
3. Drop an audio reference to search, or [record one on Windows](#record-a-reference-on-windows) and click **Search**. Sample results audition and drag out the original audio. Preset results audition a cached render and can be dragged to Serum. Live Bitwig drag handoff still needs a smoke test.

Use **Rate** or right-click a result to mark it **Bad match**, **Good match**, or clear the rating. Ratings are saved locally for that reference audio and selected region. They rerank the rated result and nearby sounds in timbre-vector space without retraining the model; the displayed similarity is still the original score. Unrelated references are unaffected.

To remove a file from disk, right-click its result and choose **Move sample/preset to Recycle Bin**. Check the full path in the confirmation: this moves the original file, which may be used in other projects, not a cached preview or the other copies in a duplicate group. Sound Detox does not fall back to permanent deletion.

When Sound Detox recognizes a Serum library by its folder structure, sample search skips Serum's asset directories (such as `Tables`, `Impulses`, and `Multisamples`) and clearly labeled wavetable, single-cycle, and noise-oscillator directories in preset packs. Pack loops and one-shots remain eligible. The next indexing scan removes newly excluded entries without deleting any source files. To include audio from an otherwise excluded asset folder, add that folder directly.

The installer may download Python dependencies, and the backend may download the supporting `laion/clap-htsat-unfused` checkpoint on first use if it is not already cached. Inference is local. For offline use, prepare those dependencies and cache the checkpoint while online; `HF_HUB_OFFLINE=1` disables Hugging Face network access. The ONNX timbre encoder is already in the build. The LAION CLAP model used for matching is separate from the CLAP plugin format. Current performance and ranking on large mixed libraries have not been benchmarked.

## Record a reference on Windows

- **Bitwig:** Insert the **Sound Detox CLAP audio effect** after your synth. Click **Record** in the reference area, then **Stop**. The track passes through unchanged; auditions are added after the recording tap. The legacy VST3 instrument still uses file references.
- **Standalone:** Open **Sound Detox** from Start. Choose a Windows playback device (or keep **System default**) and click **Record**. This captures that device's shared system mix, not microphone input. On **Stop**, quiet takes get a single gain boost with peak headroom; normal-level takes and near-silence are not boosted. This does not compress the audio or change Windows playback volume. Standalone auditions are unavailable while recording. Native ASIO and exclusive output may bypass the shared mix. Use the pin beside the logo to keep the standalone window on top.

The waveform grows in the reference area while recording. When you stop, select a region, audition it, or click **Search** for samples and presets. Takes are WAVs in `%APPDATA%\SerumFinder\Reference Takes`; they are not added to your search library.

## Enable legacy `.fxp` rendering

Native `.SerumPreset` files go directly to Serum 2. For legacy `.fxp` files, the backend uses [flp-extract-fxp at `4398d17`](https://github.com/pycabbage/flp-extract-fxp/tree/4398d17ee578ec488a808e83b90e61cf1c719f4d) to create a disposable native preset, then renders it with the same Serum 2 VST3. Originals are not modified. Conversion or render failures are reported per file; they do not stop the queue.

To build a self-contained **local Windows x64** installer, install Rust with the `x86_64-pc-windows-msvc` target and run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build_windows.ps1 -KeepInstallerInBuildDirectory -BundleLocalFxp
```

This builds the pinned converter from source and embeds it at `tools/flp-extract-fxp.exe`. Run `plugin/build/SoundDetoxSetup_artefacts/Release/SoundDetoxSetup.exe`; a standalone install extracts and uses the converter automatically. Do not redistribute that local build: the converter code is MIT, but its embedded Serum 2-derived data has not been cleared for redistribution. Public CI installers do not include it. For development or non-bundled installs, the backend also accepts an absolute executable path in `SOUND_DETOX_FXP_CONVERTER`. Restart the backend before reindexing after changing the converter.

On Windows with Serum 2.1.5, five real FXPs from three packs rendered without opening a plugin editor, and the input hashes were unchanged. A corrupt FXP was skipped and the queue continued. The converter reported a routing assumption on the tested FXPs; no matching Xfer importer references were available to verify exact fidelity. Broader external-asset support and legacy preset handoff into Serum 2 remain unverified.

## How matching works

The index uses Serum Finder's pretrained timbre ONNX encoder, pitch-shift-aware CQT fingerprints, and supporting CLAP embeddings. Presets retain multiple MIDI pitch anchors; samples are analyzed from their original audio. Candidates from both sources are scored before truncating to the requested result count. The two checkboxes filter the active search without rebuilding the library, and identical copies of the reference are excluded. The tests verify that either source can rank first on controlled inputs; they do not establish ranking quality on a representative production library.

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

The bundled `.ZedMono` regular and bold faces are [Lilex](https://github.com/mishamyrt/Lilex), acquired from [Zed revision `344bcda06a42124147911e689684d48a8853ef6b`](https://github.com/zed-industries/zed/tree/344bcda06a42124147911e689684d48a8853ef6b). Lilex is © 2019 The Lilex Project Authors and distributed under the [SIL Open Font License 1.1](plugin/Resources/fonts/Lilex-OFL.txt). The Unbounded typeface is © The Unbounded Project Authors, under the [SIL Open Font License 1.1](plugin/Resources/fonts/OFL.txt).

The separate `flp-extract-fxp` project declares an MIT license for its code; the converter build with embedded Serum 2-derived data is local-only and must not be redistributed.

Before publishing installers, verify redistribution rights for the bundled ONNX model and other assets, include applicable license notices, and make the corresponding source for the exact build available. Passing CI does not replace asset review or the live DAW checks in the linked plans.

Serum is a product of Xfer Records. Sound Detox is not affiliated with Xfer and uses your licensed copy.
