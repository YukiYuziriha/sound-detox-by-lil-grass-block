# Sound Detox by Lil Grass Block

Sound Detox is a Windows x64 CLAP effect, VST3 instrument, and standalone app for searching local samples and Serum presets using an audio reference. Search and rendering run locally.

## What Sound Detox adds to Serum Finder

Sound Detox adds the following to [Serum Finder](https://github.com/eternalyouthy/serum-finder).

- **Combined sample and preset search.** Samples and Serum presets share one ranked list. Filter either type without reindexing.
- **MIDI playback mode.** Play preset previews and samples from MIDI notes instead of passing live audio through, with a selectable root note.
- **Preset as a reference.** Drop a `.SerumPreset` or `.fxp` on the plugin to search with its rendered preview (its indexed preview, or a fresh Serum 2 render). Nothing is loaded into a synth.
- **Reference history.** `<` and `>` step back and forward through your references, restoring each selection and re-running the search. The **History** tab lists them like search results, with play, drag and an **Open** button that searches with that reference.
- **Favorites.** Right-click a result and choose **Favorite**. The **Favs** toggle shows your saved results, stored in `%APPDATA%\SerumFinder\favorites.json`.
- **Correct MIDI root for presets.** New renders record the note each preview was rendered at, and MIDI mode plays presets from it. Existing previews assume C4 until you re-render the library.
- **Serum asset exclusions.** Wavetables, impulses, and other recognized Serum assets are excluded from sample results by default.
- **Local feedback and file actions.** Rate good or bad matches to adjust ranking for that reference, or explicitly move a result's original file to the Recycle Bin.
- **CLAP audio effect.** Record references in the Sound Detox CLAP plugin directly after a synth. The track signal passes through and the recording excludes preview audio.
- **Windows standalone improvements.** Quiet system-audio recordings get an automatic gain boost without compression, and the window can stay on top.
- **Optional local legacy `.fxp` conversion.** Render supported legacy presets with Serum 2 without installing Serum 1. Public installers don't bundle the converter.
- **Redesigned interface** shared by the plugin, standalone app, and installer, inspired by [Heaven](https://github.com/YukiYuziriha/heaven-by-lil-grass-block). The plugin has three themes: Neon (default), a Zed-style Tokyo Night, and light. The theme button in the header cycles them and your choice is remembered.

## Download and install

**Windows x64 only.** [Download `SoundDetoxSetup.exe`](https://github.com/YukiYuziriha/sound-detox-by-lil-grass-block/releases/latest/download/SoundDetoxSetup.exe) or view the [release notes](https://github.com/YukiYuziriha/sound-detox-by-lil-grass-block/releases/latest).

1. Close your DAW and any running copy of Sound Detox, then run `SoundDetoxSetup.exe` and follow setup.
2. If you install a plugin, rescan plugins in your DAW. Load **Sound Detox** as a CLAP audio effect for live recording, or as a VST3 instrument for file references. If the CLAP doesn't appear, check that your host scans the CLAP destination you chose.
3. If you install **Standalone**, open **Sound Detox** from the Start menu.

**VST3**, **CLAP**, and **Standalone** each have a checkbox and an editable destination. All three are selected by default. Unchecking a format leaves any existing copy untouched. Default destinations:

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

Use **Rate** or right-click a result to mark it **Bad match**, **Good match**, or clear the rating. Ratings adjust ranking for that reference and selected region without changing the displayed similarity score.

To remove a file from disk, right-click its result and choose **Move sample/preset to Recycle Bin**. Check the full path in the confirmation: this moves the original file, which may be used in other projects, not a cached preview or the other copies in a duplicate group. Sound Detox does not fall back to permanent deletion.

When Sound Detox recognizes a Serum library by its folder structure, sample search skips Serum's asset directories (such as `Tables`, `Impulses`, and `Multisamples`) and clearly labeled wavetable, single-cycle, and noise-oscillator directories in preset packs. Pack loops and one-shots remain eligible. The next indexing scan removes newly excluded entries without deleting any source files. To include audio from an otherwise excluded asset folder, add that folder directly.

Initial setup may need an internet connection to download dependencies and a matching model. Search runs locally.

## Record a reference on Windows

- **Bitwig:** Insert the **Sound Detox CLAP audio effect** after your synth. Click **Record** in the reference area, then **Stop**. The track passes through unchanged; auditions are added after the recording tap. The legacy VST3 instrument still uses file references.
- **Standalone:** Open **Sound Detox** from Start. Choose a Windows playback device (or keep **System default**) and click **Record**. This records system playback, not microphone input. Quiet takes are boosted when you click **Stop**; normal-level recordings are unchanged. Previews are disabled during recording. ASIO and exclusive output may bypass system capture.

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

Sound Detox originally forked Serum Finder at `9d0233f` and merged upstream through `c6f23cf`. The current matching stack comes from Serum Finder, including its v3 ONNX timbre encoder, onset-gated multi-window queries, hubness correction, pitch-shift-aware CQT fingerprints, and supporting CLAP embeddings. The CLAP model is separate from the plugin format. Indexes built with older models are rebuilt. [Original baseline](https://github.com/eternalyouthy/serum-finder/tree/9d0233f087005e533ce257967b263a5545d7f341) · [Merged upstream revision](https://github.com/eternalyouthy/serum-finder/tree/c6f23cf7e155d79fe290d4b59b8c91d4f6dcfe57)

**Deep Match** comes from Serum Finder. Turn on **Deep** to transcribe the notes in your reference and re-rank the leading presets by timbre, spectrum, and envelope after re-rendering them. Sound Detox runs those Serum 2 renders in a separate worker process. Deep Match adds roughly 10 to 40 seconds per search.

Sound Detox also ports Serum Finder's backend auto-restart, startup progress, **Restart** button, memory-aware render worker limits and recovery, and indexing time estimate. Serum Finder also offers track and Windows desktop audio capture, including playback device selection.

Presets retain multiple MIDI pitch anchors, and samples are analyzed from their original audio. Sound Detox scores candidates from both sources before truncating to the requested result count. The two checkboxes filter the active search without rebuilding the library, and identical copies of the reference are excluded. The tests verify that either source can rank first on controlled inputs. Ranking quality on a representative production library remains unverified.

For offline use, install the Python dependencies and cache `laion/clap-htsat-unfused` while online, then set `HF_HUB_OFFLINE=1`. The timbre encoder is bundled.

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

Deep Match uses Spotify's Basic Pitch ONNX model under the Apache License 2.0. [License](models/BasicPitch-LICENSE.txt) · [Notice](models/BasicPitch-NOTICE.txt)

The bundled `.ZedMono` regular and bold faces are [Lilex](https://github.com/mishamyrt/Lilex), acquired from [Zed revision `344bcda06a42124147911e689684d48a8853ef6b`](https://github.com/zed-industries/zed/tree/344bcda06a42124147911e689684d48a8853ef6b). Lilex is © 2019 The Lilex Project Authors and distributed under the [SIL Open Font License 1.1](plugin/Resources/fonts/Lilex-OFL.txt). The Unbounded typeface is © The Unbounded Project Authors, under the [SIL Open Font License 1.1](plugin/Resources/fonts/OFL.txt).

The separate `flp-extract-fxp` project declares an MIT license for its code; the converter build with embedded Serum 2-derived data is local-only and must not be redistributed.

Before publishing installers, verify redistribution rights for the bundled ONNX model and other assets, include applicable license notices, and make the corresponding source for the exact build available. Passing CI does not replace asset review or the live DAW checks in the linked plans.

Serum is a product of Xfer Records. Sound Detox is not affiliated with Xfer and uses your licensed copy.
