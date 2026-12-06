# Sound Detox by Lil Grass Block

Windows x64 CLAP effect, VST3 instrument, and standalone app for finding local audio samples and Serum presets by sound. Drop one audio reference into the plugin in Bitwig and audition **one ranked list**. **Samples** and **Serum Presets** are independent filters, both on by default. Search and rendering run on your machine, not on a server you need to sign up for.

This is a fork of [Serum Finder at `9d0233f`](https://github.com/eternalyouthy/serum-finder/tree/9d0233f087005e533ce257967b263a5545d7f341), replacing the earlier Sound Detox prototype. The fork retains the JUCE plugin, Windows installer, local Python backend, and upstream matching models. Its first build targets the audio-reference workflow; it does not include text search or the prototype's CLAP2/XPU path.

## Run the Windows build

Build from PowerShell in the repository root with Visual Studio C++ desktop tools, CMake, and Python available:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

The CPU-limit wrapper is provided by the sibling Heaven checkout; see [development guidelines](AGENTS.md). Close your DAW and Sound Detox before installing. Run `./SoundDetoxSetup.exe`, then rescan plugins. Setup installs the **Sound Detox** CLAP effect and a standalone Start menu shortcut. The VST3 instrument remains available; setup replaces the old `Serum Finder.vst3` bundle in the selected VST3 folder without moving your existing library settings.

1. In setup or Sound Detox settings, use **Add folder**. Sound Detox checks subfolders and registers samples, Serum presets, or both based on the files it finds. To index presets, select your installed, activated **Serum 2 VST3**. Samples do not require Serum. Serum 1 is not used.
2. Start indexing. The status shows scan and indexing progress while you use the plugin. Overlapping roots merge within each source type. Removing a root removes its indexed entries unless another root covers them; it does not delete your files.
3. Drop an audio reference. A sample result auditions and drags out its original audio; a preset result previews its cached render and can be dragged to Serum. Bitwig drag handoff still needs a live smoke test.

Use **Rate** or right-click a result to mark it **Bad match**, **Good match**, or clear the rating. Ratings are saved locally for that reference audio and selected region. They rerank the rated result and nearby sounds in timbre-vector space without retraining the model; the displayed similarity is still the original score. Unrelated references are unaffected.

To remove a file from disk, right-click its result and choose **Move sample/preset to Recycle Bin** (Trash on macOS). Check the full path in the confirmation: this moves the original file, which may be used in other projects, not a cached preview or the other copies in a duplicate group. Sound Detox does not fall back to permanent deletion.

When Sound Detox recognizes a Serum library by its folder structure, sample search skips Serum's asset directories (such as `Tables`, `Impulses`, and `Multisamples`) and clearly labeled wavetable, single-cycle, and noise-oscillator directories in preset packs. Pack loops and one-shots remain eligible. The next indexing scan removes newly excluded entries without deleting any source files. To include audio from an otherwise excluded asset folder, add that folder directly.

The installer may download Python dependencies, and the backend may download the supporting `laion/clap-htsat-unfused` checkpoint on first use if it is not already cached. Inference is local. For offline use, prepare those dependencies and cache the checkpoint while online; `HF_HUB_OFFLINE=1` disables Hugging Face network access. The ONNX timbre encoder is already in the build. Current performance and ranking on large mixed libraries have not been benchmarked.

## Record a reference on Windows

- **Bitwig:** Insert the **Sound Detox CLAP audio effect** after your synth. Click **Record** in the reference area, then **Stop**. The track passes through unchanged; auditions are added after the recording tap. The legacy VST3 instrument still uses file references.
- **Standalone:** Open **Sound Detox** from Start. Choose a Windows playback device (or keep **System default**) and click **Record**. This captures that device's shared system mix, not microphone input. Standalone auditions are unavailable while recording. Native ASIO and exclusive output may bypass the shared mix. Use the pin beside the logo to keep the standalone window on top.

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

See the [fork plan](SERUM_FINDER_FORK_PLAN.md) for milestones and release gates. The Windows build and payload verifier are in `scripts/build_windows.ps1`. Backend tests:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ../plug1/tools/Invoke-HalfCpu.ps1 uv run --no-project --python 3.12 --with-requirements requirements.txt python -m unittest discover -s tests -v
```

## License and attribution

Sound Detox is based on [Serum Finder](https://github.com/eternalyouthy/serum-finder) and distributed under the [GNU AGPL v3](LICENSE). The Unbounded typeface is © The Unbounded Project Authors, under the [SIL Open Font License 1.1](plugin/Resources/fonts/OFL.txt). The separate `flp-extract-fxp` project declares an MIT license. Keep its notice if redistributing the converter. Verify bundled model and asset redistribution terms before publishing installers.

Serum is a product of Xfer Records. Sound Detox is not affiliated with Xfer and uses your licensed copy.
