# Serum Finder

Local, offline Python application for indexing Xfer Serum `.fxp` preset libraries by rendering headless audio previews, extracting CLAP timbre embeddings, and searching for sonically similar presets from any reference audio sample.

## Setup (Windows)

1. Create a virtual environment using the Python launcher (`py`, Python 3.10+):
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   ```

2. Install Phase 0 dependencies (or full `requirements.txt` for Phases 1–3):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install pedalboard dawdreamer numpy soundfile python-dotenv
   ```
   For the full application (Phases 1–3):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Configure paths without hardcoding user-specific directories:
   - Copy `config.example.json` to `config.json` and update `serum_plugin_path` and `presets_dir`, **or**
   - Set environment variables in `.env` (`SERUM_PLUGIN_PATH`, `SERUM_PRESETS_DIR`, `SERUM_RENDER_BACKEND`, etc.).

## Phase 0: VST & FXP Smoke Test

Before running batch indexing, verify that headless `.fxp` preset loading renders the actual preset audio (and not the default init saw wave):

```powershell
.\.venv\Scripts\python.exe test_vst.py `
  --plugin "C:\Program Files\Common Files\VST3\Xfer\Serum.vst3" `
  --preset "path\to\your\preset.fxp" `
  --output test_out.wav `
  --init-output test_init.wav
```

Options:
- `--backend auto|pedalboard|dawdreamer` (defaults to `auto`)
- `--sample-rate 48000` (or `44100`)
- `--note 60 --velocity 100 --note-duration 2.0 --tail-duration 1.0`
- `--inspect-state` to print a diagnostic dump of the plugin's `raw_state` layout.

Listen to `test_out.wav` and compare it against `test_init.wav` to confirm preset loading works before proceeding to Phase 1.

## Project Structure

- `config.py` / `config.example.json`: Configuration loader (`config.json` and `.env`).
- `test_vst.py`: Phase 0 standalone headless VST & `.fxp` smoke test.
- `src/renderer.py`: Phase 1 subprocess-isolated audio preview renderer.
- `src/embedder.py`: Phase 1 CLAP audio embedding extractor.
- `src/indexer.py`: Phase 1 resumable CLI batch indexer.
- `src/search.py`: Phase 2 cosine-similarity preset search engine.
- `app.py`: Phase 3 Gradio local web UI.
