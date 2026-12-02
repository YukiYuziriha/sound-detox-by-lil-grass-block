# Proposed architecture

**Decision pending experiments:** prototype with scripts before choosing runtime packaging. Target a Rust desktop process (egui plus Windows bridge if its keyboard/accessibility behavior passes testing). Keep vendor plugin code out of the desktop process. No hosted services, Python server, or system-wide service.

| Option | Benefits | Tradeoffs / decision |
|---|---|---|
| Rust desktop + isolated renderer + persistent Python ML worker | Responsive ownership of UI, audio and durable jobs; use known host and model APIs without porting immediately. | More process/version contracts and two toolchains. Preferred if A–D pass. Keep Python environments separable if dependencies conflict. |
| Python + Qt desktop + subprocess workers | Fastest path to a testable GUI, established native drag and widgets. NumPy/native audio need not be slow. | Packaging Qt, PyTorch and plugins together is heavier; verify Qt licensing and lifecycle. Good prototype or fallback if egui requires too much platform code. |
| Rust desktop + direct ONNX/OpenVINO; native renderer worker | Smaller steady-state runtime if export and a thin host both prove reliable. | More work on graph/preprocessing parity and host lifecycle; VST2 and redistribution unresolved. Revisit only when measured packaging or runtime cost warrants it. |

```mermaid
flowchart TD
    Roots[Read-only library roots] --> Scan[Discovery and reconciler]
    Scan --> DB[SQLite catalog and durable jobs]
    DB --> Render[Isolated plugin renderer]
    DB --> Decode[Audio decoder and DSP]
    Render --> Cache[Versioned preview cache]
    Cache --> Decode
    Decode --> ML[Persistent local ML worker]
    ML --> DB
    DB --> Index[In-memory exact vector search]
    Index --> UI[Desktop search and browser]
    DB --> UI
    Cache --> Playback[Native audition]
    Roots --> Playback
    UI --> Playback
    UI --> Handoff[Windows file handoff to Bitwig]
```

## Catalog and file identity

- One SQLite writer, short transactions, WAL on a local disk; paged concurrent readers. FTS5 indexes filename, pack, folder tokens and tags separately from acoustic data. Model-generated category scores retain confidence and provenance; user tags override suggestions, not the originals. Keep user collections, favorites and audition history outside regenerable cache state.
- Tables: `roots` (volume identity/availability), `locations` (root, relative path, Windows file ID when available, size, last write, last scan), `items` (stable user-visible identity with type and locations), `content` (byte hash), `performances`, `artifacts`, `features`, `embeddings`, `jobs`, `tags`, `collections`, `favorites`, `auditions`. Deduplicate underlying work by content only where context is interchangeable. Two identical preset files may resolve different relative assets; keep separate render keys in that case. Two identical sounds from different packs remain distinct library locations.
- Walk selected roots recursively. Don't follow junctions/symlinks by default. Coalesce watcher events, then reconcile via rescans after startup/overflow; watchers are hints, not the source of truth. For moves prefer a volume+file ID match; hash-match only when unambiguous. Mark offline or failed roots without deleting entries. Only mark locations missing after a complete successful scan or corroborated delete. Guard overlapping roots, Unicode, case-only renames and unavailability. Hash changed/suspect files rather than re-reading all bytes; offer a full verification sweep for same-size, same-mtime edits. Recheck source fingerprint at artifact commit to reject results produced from a changing file.
- Byte hashes detect exact copies. Decoded PCM hash can detect container changes for identical decoded data under a fixed canonicalization. DSP/embedding fingerprints propose near-duplicate clusters, never deletions. Favor the original readable path for exports.

## Workers, queues and cache

- Versioned newline-delimited control messages on subprocess pipes; log on stderr. Handshake validates schema, capabilities, renderer fingerprint or loaded model ID. Commands carry job ID, input path/identity, output path, performance or preprocessing ID, limits and requested deadline. Results carry status, timings, artifact references and numeric measurements. Keep audio off JSON: use bounded files initially, batch paths and compact vectors, measure I/O before adding shared memory. If native plugin logging pollutes stdout use a separate control pipe or a validated job result file. No listening socket.
- Renderer interface accepts plugin/version, preset and a performance spec (notes/velocities, tempo, host clock, rate, block size, release policy); returns audio/artifacts or structured error. First iteration single fresh process per preset; supervise with per-job deadline and Windows Job Object process-tree cleanup. On failure mark invalid/unsupported, missing asset, activation/UI required, silent or clipped, timeout/crash, or unknown; detect only what evidence supports. Recycle warm workers only once host reset/bleed tests pass. Future synth adapters implement the same contract; workers never talk to Bitwig or share live plugin state.
- ML process keeps model(s) warm, batches compatible lengths with one bounded background queue, and schedules interactive embeddings first between small batches. Track active backend and retries; if GPU fails, switch to validated CPU under the same compatibility plan or rebuild into a distinct namespace. No index mixing incompatible weights, preprocessing, dimensions, or unvalidated backend output. Avoid swapping two large models on every query.
- Job states: `pending`, `running` (leased), `ready`, `retryable`, `blocked`, `cancelled`; distinguish skipped-by-policy and failed from not-yet-run. Dedup keys, claim/finish atomically, expire leases on restart, quarantine repeated faults; allow manual retry after configuration changes. Pause stops dispatch and drains/checkpoints in-flight work, hard stop kills isolated workers at safe boundaries. Users see progress by stage, visibility as results become ready and power/CPU/cache budgets. Start with one renderer, one bounded inference worker, low priority, and a user-controlled DAW-safe pause mode; test actual playback underruns before auto scheduling.
- Use app-owned temporary files with validation and atomic rename, then commit references. A crash may leave an orphan, never a valid pointer to a partial file; reconcile startup temp/orphans without touching source files. Render key: content identity, dependency context (known asset hashes or conservative resource-generation bump), plugin binary/build, loader/adapter version, performance and render spec. Feature/embedding keys add preview/source fingerprint, DSP/preprocessing schema, checkpoint hash, pooling/view/version and precision policy. Keep user annotations when rebuilding; don't invisibly invalidate all previews for an ML model change. No guaranteed external dependency discovery from opaque states: expose refresh by root/pack and treat unresolved dependency state explicitly.
- Preview lossless stereo cache, trial FLAC vs PCM WAV, paged waveform min/max summary, plus cached gain/headroom stats. Prefer original sample decode with bounded read-ahead; permanently cache rendered presets, and sample previews only if latency requires. Cap generated cache with LRU and protect actively playing/exported files. A separate export folder with durable WAV names avoids broken Bitwig references if the preview cache is purged. Label rendered export as audio, not an editable preset.

## Query path and audition

1. Parse visible hard/soft constraints and select candidates using SQL. Free text goes to the chosen text tower, direct reference or external audio goes through identical audio preprocessing. External references stay ephemeral unless explicitly imported. Keyword/metadata and DSP-only modes remain usable with ML disabled.
2. Maintain a packed in-memory normalized vector matrix per namespace keyed by item/performance identity, built from durable SQLite blobs; batch changes and publish snapshots. Score filtered candidates by dot product, use partial top-k, group multiple views by item (compare normalized pooling vs max and control multi-view bias). Never use a text vector in an audio-only embedding space. Estimate one 960d f32 vector at 100k items as ~384 MB before overhead. Profile exact search and filtered subsets first; add HNSW only if latency fails after profiling, and compare filtered recall with the exact oracle.
3. Apply hard feature bounds with explicit unknown policy, then optionally rerank using calibrated DSP distances or rank fusion. Compare relevant segment length/stereo/attack to the reference rather than the absolute render window. DSP baselines: active duration, rise and decay/tail, RMS/peak/crest, log-mel/MFCC summaries, centroid/rolloff, flatness, harmonic energy, YIN-like pitch/confidence, loop key/confidence, and stereo side/mid ratio plus correlation. Document units and windowing; don't invent a key for noise or reliable ADSR for sparse events. Standardize DSP features on the dev subset and gate pitch/width weights by confidence.
4. Display typed filter chips, missing/unindexed counts, and ranked provenance. Debounce edits and discard stale results by request ID. Keep keyboard focus, arrow/enter/play shortcuts, virtual rows and waveform updates independent of indexing. Hold native playback stream open, use decode/read-ahead outside the callback, bounded gain and short transition fades; don't wait on SQLite or ML in the audio callback. Audition gain first compares active RMS or short-hit calibrated envelope plus peak cap; validate longer-clip loudness separately, no destructive normalization. Use default shared WASAPI initially and test device changes and simultaneous Bitwig/ASIO.
5. Windows outbound drag is a platform spike (`IDataObject`/`CF_HDROP` copy semantics, e.g. native Rust `windows` bridge). Verify file import into Bitwig Arranger/Launcher and disk path lifetime; fallback `Reveal/Copy path`. Native Serum preset reveal/manual load remains the baseline even when audio drag works.

## Packaging and privacy

Pin Windows x64 worker/runtime versions (Python 3.12 renderer environment first), native redistributables and artifact hashes in an offline-install manifest. Trial portable distribution before installer; model provisioning is explicit with license/size, from local offline packs or one-time user download, never runtime/cloud inference. Release diagnostics must redact absolute paths by default and exclude activation data and pack names unless the user opts in; no telemetry. Keep the DB and caches under user application data, not Git or original packs. An allowlist of locally chosen plugin paths is not a security sandbox: load only installed, trusted vendor binaries and design for crash containment. See [Risks](RISKS.md).
