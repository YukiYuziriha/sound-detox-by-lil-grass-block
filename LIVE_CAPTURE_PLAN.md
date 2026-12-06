# Sound Detox: live capture, CLAP, and Windows standalone

**Status:** Implemented on `feature/search-feedback`. Automated CLAP passthrough and a Windows standalone loopback smoke test passed; the live Bitwig and deployment checks below are still open.

## Target workflow

- **Bitwig:** Insert Sound Detox CLAP after a synth. The track keeps playing unchanged. Hit **Record** in the existing reference area, see the waveform grow, and hit **Stop** to trim, audition, or search that same waveform.
- **Standalone:** Use the same editor to record what is playing from a selected Windows output device. A pin immediately after the logo keeps the standalone window on top. Do not change plugin window behavior; the Bitwig window issue is already solved.

## 1. CLAP effect and transparent passthrough

- [x] Pin a compatible revision of `clap-juce-extensions` and add a `.clap` build with a stable CLAP ID and audio-effect classification.
- [x] Configure the effect's input/output buses. Pass supported input channels through unchanged by default, both idle and recording. Mix auditions after capture; preview gain applies only to auditions. Report no added processing latency.
- [ ] Preserve the existing VST3 ID and state recall. Validate existing sessions before shipping any VST3 bus or classification change; do not make a breaking migration to add CLAP.
- [ ] Verify mono and stereo routing where supported, sample rates, block sizes, and bypass. Compare dry output with and without the insert, with audition off. Verify synth level stays unchanged when adjusting preview gain and entering or leaving record mode.

## 2. Live recording in the existing reference UI

- [x] Add **Record / Stop**, input level, elapsed time, and a growing waveform to the existing reference area. Recording occupies that area from the first captured frames; Stop makes that same waveform editable in place. No separate recorder tab, modal workflow, or manual re-import.
- [x] Tap the incoming signal before audition mixing. Use preallocated buffering on the host audio thread. Write audio and derive waveform data off that thread; send bounded waveform updates to the UI. Report any capture overrun or write failure rather than silently accepting a damaged take.
- [x] Finalize a successful take as an app-managed local WAV outside indexed library roots. Reuse the existing trim, audition, search, filters, and rating paths. Keep file-drop behavior. Preserve the previous usable reference if recording fails or yields no usable audio. Respect the existing query duration limit without silently truncating the saved take.
- [ ] In Bitwig, place the CLAP after a synth, record a take while auditioning another sound, and verify that the synth passes through and the audition is audible but absent from the capture. Verify that Stop keeps the take in the same UI and that range selection, audition, search, and rating work on it.

## 3. Windows standalone with system-audio capture

- [x] Build and package `SoundDetox.exe` using the same editor, library, and search backend. Add a standalone-only **Always on top** pin immediately after the logo; leave host window behavior untouched.
- [x] Capture the selected **playback endpoint** via WASAPI loopback, not a microphone. Default to the Windows playback endpoint, allow selecting another, and show its name and live level. Do not monitor captured input back into the output. Suppress standalone auditions during capture so they do not contaminate the system-mix take.
- [ ] Test browser playback and Bitwig separately on `VG34VQEL1A`. The supplied FlexASIO configuration shows Windows WASAPI with exclusive mode off. If that is the active configuration in Bitwig, its output should be in that endpoint's shared mix. If only browser audio captures, check Bitwig's active endpoint and driver mode without changing the user's settings. Native ASIO or exclusive output may bypass the shared mix; the in-plugin recorder still captures the host's track input.
- [ ] Verify endpoint changes, unavailable or silent endpoints, and that stopping capture releases the device. Standalone pin/unpin and loopback with a generated tone passed on `VG34VQEL1A`.

## 4. Packaging and delivery gates

- [ ] Verify the Windows installer actually includes the `.clap` and standalone executable, deploys them to discoverable locations, preserves the existing library and VST3, and keeps the optional local FXP bundle intact. Keep the existing public redistribution gate for that converter.
- [ ] Build and test under the repository HalfCpu policy. Do live UI checks on the non-primary monitor when available. Do not move or terminate the user's host, overwrite a loaded bundle, or change FlexASIO settings.
- [ ] Validate in a live Bitwig session and against real Windows playback before calling those workflows done. Report build, unit-test, installer, live DAW, and standalone results separately. Commit and push on the feature branch, not `main`.
