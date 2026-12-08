"""Comprehensive regression tests for backend, indexer, search, config, and audio fixes."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import soundfile as sf

import config as cfg_mod
import server as srv
from config import AppConfig, PresetLibraryConfig, load_config
from src import features as F
from src.duplicates import group_duplicates
from src.embedder import CLAP_SAMPLE_RATE, InvalidAudioError, load_and_preprocess_audio, preprocess_clap_waveform
from src.indexer import PresetIndexer
from src.renderer import SilentRenderError, postprocess_audio
from src.search import PresetSearchEngine, is_arp_preset
from src.timbre import TIMBRE_CLIP_SAMPLES


def _asgi_request(
    app: Any,
    method: str,
    path: str,
    body: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Minimal zero-dependency ASGI HTTP client for testing FastAPI endpoints in-process."""
    raw_headers = [(k.lower(), v) for k, v in (headers or [])]
    if body and not any(k == b"content-length" for k, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8765),
    }

    sent = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            resp_headers = {
                k.decode("latin1").lower(): v.decode("latin1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    return status_code, resp_headers, b"".join(chunks)


def _asgi_json(app: Any, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = [(b"content-type", b"application/json")] if payload is not None else []
    status, _hdrs, raw = _asgi_request(app, method, path, body=body, headers=headers)
    return status, json.loads(raw.decode("utf-8")) if raw else None


def _asgi_multipart(
    app: Any,
    path: str,
    fields: dict[str, str],
    file_field: tuple[str, str, bytes],
) -> tuple[int, Any]:
    boundary = "----SerumFinderTestBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    fname_key, filename, content = file_field
    parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{fname_key}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + content
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    headers = [(b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii"))]
    status, _hdrs, raw = _asgi_request(app, "POST", path, body=body, headers=headers)
    return status, json.loads(raw.decode("utf-8")) if raw else None


def _write_test_wav(path: Path, sr: int = 48000, dur_sec: float = 0.5, freq: float = 440.0, amp: float = 0.5) -> Path:
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False, dtype=np.float32)
    y = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return path


class _DummyEmbedder:
    is_loaded = True

    def __init__(self, fail_load: Exception | None = None, fail_infer: Exception | None = None) -> None:
        self.fail_load = fail_load
        self.fail_infer = fail_infer
        self.waveform_calls = 0
        self.file_calls = 0

    def load(self) -> None:
        if self.fail_load is not None:
            raise self.fail_load

    def embed_waveforms(self, waveforms: list[np.ndarray]) -> np.ndarray:
        if self.fail_infer is not None:
            raise self.fail_infer
        out = np.ones((len(waveforms), 512), dtype=np.float32)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def embed_waveform(self, waveform: np.ndarray, sr: int = CLAP_SAMPLE_RATE, apply_dereverb: bool = True) -> np.ndarray:
        self.waveform_calls += 1
        wf = preprocess_clap_waveform(waveform, sr=sr, target_sr=CLAP_SAMPLE_RATE, apply_dereverb=apply_dereverb)
        return self.embed_waveforms([wf])[0]

    def embed_file(self, audio_path: Path, **kwargs: Any) -> np.ndarray:
        self.file_calls += 1
        wf = load_and_preprocess_audio(audio_path, apply_dereverb=kwargs.get("apply_dereverb", False))
        return self.embed_waveforms([wf])[0]

    def embed_batch(self, audio_paths: list[Path], batch_size: int = 16, apply_dereverb: bool = True) -> np.ndarray:
        wfs = [load_and_preprocess_audio(p, apply_dereverb=apply_dereverb) for p in audio_paths]
        return self.embed_waveforms(wfs)


class _DummyTimbre:
    is_loaded = True

    def __init__(self, fail_load: Exception | None = None, fail_infer: Exception | None = None) -> None:
        self.fail_load = fail_load
        self.fail_infer = fail_infer

    def load(self) -> None:
        if self.fail_load is not None:
            raise self.fail_load

    def embed_waveforms(self, clips_22k: Any, batch_size: int = 64) -> np.ndarray:
        if self.fail_infer is not None:
            raise self.fail_infer
        n = len(clips_22k)
        out = np.ones((n, F.TIMBRE_DIM), dtype=np.float32)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def embed_waveform(self, y_22k: np.ndarray) -> np.ndarray:
        return self.embed_waveforms([y_22k])[0]


def _seed_indexed_preset(
    indexer: PresetIndexer,
    preset_path: Path,
    library_name: str = "Lib1",
    synth: str = "serum1",
    n_anchors: int = 10,
    anchor_notes: list[int] | None = None,
    seed: int = 1,
) -> int:
    rng = np.random.default_rng(seed)
    fps = rng.standard_normal((n_anchors, F.FEATURE_DIM)).astype(np.float32)
    fps /= np.maximum(np.linalg.norm(fps, axis=1, keepdims=True), 1e-8)
    timbre = rng.standard_normal((n_anchors, F.TIMBRE_DIM)).astype(np.float32)
    timbre /= np.maximum(np.linalg.norm(timbre, axis=1, keepdims=True), 1e-8)
    clap = rng.standard_normal(512).astype(np.float32)
    clap /= max(float(np.linalg.norm(clap)), 1e-8)

    preview = indexer.config.cache_dir / f"{preset_path.stem}.wav"
    _write_test_wav(preview, sr=48000, dur_sec=0.3)

    st = preset_path.stat()
    import hashlib

    raw = preset_path.read_bytes()
    fh = hashlib.sha256(raw).hexdigest()
    ch = "raw:" + fh

    with indexer._connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO presets
            (preset_path, preset_name, synth, library_name, extension, preview_wav, anchor_wavs,
             anchor_notes, embedding_count, status, error, embedding, fingerprints, timbre_embs,
             file_hash, content_hash, file_mtime, file_size, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, '[]', ?, ?, 'indexed', '', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(preset_path.resolve()),
                preset_path.stem,
                synth,
                library_name,
                preset_path.suffix,
                str(preview),
                json.dumps(anchor_notes or []),
                n_anchors,
                clap.astype(np.float32).tobytes(),
                fps.astype(np.float16).tobytes(),
                timbre.astype(np.float16).tobytes(),
                fh,
                ch,
                float(st.st_mtime),
                int(st.st_size),
                time.time(),
            ),
        )
        return int(cur.lastrowid)


class TestBugFixes(unittest.TestCase):
    # --- Bug #1: fast group_duplicates exact parity ---
    def test_group_duplicates_exact_parity_with_bruteforce(self) -> None:
        rng = np.random.default_rng(42)
        n_anchors = 10
        base = rng.standard_normal((12, n_anchors, F.FEATURE_DIM)).astype(np.float32)
        base /= np.linalg.norm(base, axis=-1, keepdims=True)

        # Construct controlled duplicates & near-misses:
        # 0 & 1: nearly identical fingerprints across all 10 anchors (>0.99 cosine in 864-D)
        fp1 = (base[0] + 0.001 * rng.standard_normal(base[0].shape)).astype(np.float32)
        fp1 /= np.linalg.norm(fp1, axis=-1, keepdims=True)
        # 2 & 3: identical on 9 anchors, different on 1 anchor -> NOT a duplicate
        fp3 = base[2].copy()
        fp3[0] = base[9][0]
        # 4 & 5: matched by content hash even with different fingerprints
        # 6: partial anchor preset (only 4 anchors)
        fp_chunks = [
            base[0].astype(np.float16),
            fp1.astype(np.float16),
            base[2].astype(np.float16),
            fp3.astype(np.float16),
            base[4].astype(np.float16),
            base[5].astype(np.float16),
            base[6, :4].astype(np.float16),
            base[7].astype(np.float16),
            base[8].astype(np.float16),
        ]
        hashes = [
            ("fh0", "ch0"),
            ("fh1", "ch1"),
            ("fh2", "ch2"),
            ("fh3", "ch3"),
            ("fh4", "shared_ch"),
            ("fh5", "shared_ch"),
            ("fh6", "ch6"),
            ("fh7", "ch7"),
            ("fh7", "ch8"),  # same file hash as 7
        ]

        gids, groups = group_duplicates(hashes, fp_chunks, expected_anchors=n_anchors)
        self.assertEqual(gids[0], gids[1])
        self.assertNotEqual(gids[2], gids[3])
        self.assertEqual(gids[4], gids[5])
        self.assertEqual(gids[7], gids[8])
        self.assertEqual(sorted(groups), [[0, 1], [4, 5], [7, 8]])

    # --- Bug #2: read-only indexer & feature_version safety ---
    def test_readonly_and_feature_version_never_silently_wipes_db(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_dir = root / "lib"
            lib_dir.mkdir()
            p1 = lib_dir / "Bass.fxp"
            p1.write_bytes(b"preset-bytes-1")
            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="L1", synth="serum1", path=lib_dir, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )

            # Non-existent DB: read_only must NOT create index_dir or presets.db
            ro = PresetIndexer(config=cfg, read_only=True)
            self.assertEqual(ro.get_counts()["total"], 0)
            self.assertFalse((root / "index" / "presets.db").exists())

            # Create indexed row, then simulate older feature_version = 4
            idx = PresetIndexer(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())
            _seed_indexed_preset(idx, p1)
            with idx._connect() as conn:
                conn.execute("UPDATE meta SET value = '4' WHERE key = 'feature_version'")

            # Read-only get_counts AND writable __init__ must NOT wipe embeddings!
            self.assertEqual(PresetIndexer(config=cfg, read_only=True).get_counts()["indexed"], 1)
            idx2 = PresetIndexer(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())
            self.assertEqual(idx2.get_counts()["indexed"], 1)

            # export_index on mismatched feature_version must fail cleanly without wiping
            with self.assertRaises(RuntimeError):
                idx2.export_index()
            self.assertEqual(idx2.get_counts()["indexed"], 1)

            # Newer DB feature_version = 99: run() must refuse downgrade and preserve embeddings!
            with idx2._connect() as conn:
                conn.execute("UPDATE meta SET value = '99' WHERE key = 'feature_version'")
            with self.assertRaises(RuntimeError):
                idx2.run()
            self.assertEqual(idx2.get_counts()["indexed"], 1)

            # Older DB feature_version = 4: _ensure_feature_version() in run() throws the old index
            # away completely (rows, exported files, our previews and anchors), keeps foreign files,
            # and the next scan adds every preset again.
            with idx2._connect() as conn:
                conn.execute("UPDATE meta SET value = '4' WHERE key = 'feature_version'")
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('hub_mean_sig', 'x')")
            cfg.index_dir.mkdir(parents=True, exist_ok=True)
            for name in ("metadata.json", "timbre.npy", "hub_mean.npy"):
                (cfg.index_dir / name).write_text("old", encoding="utf-8")
            old_prev = cfg.cache_dir / "0123456789ab_Bass.mp3"
            old_prev_low = cfg.cache_dir / "0123456789ab_Bass_low.mp3"
            old_wav = cfg.cache_dir / "abcdef012345_Old.wav"
            foreign = cfg.cache_dir / "notes.txt"
            for p in (old_prev, old_prev_low, old_wav, foreign):
                p.write_bytes(b"x")
            idx2.anchor_dir.mkdir(parents=True, exist_ok=True)
            (idx2.anchor_dir / "1.npz").write_bytes(b"x")
            logs: list[str] = []
            upgraded = idx2._ensure_feature_version(progress_cb=lambda d: logs.append(str(d.get("log", ""))))
            self.assertTrue(upgraded)
            self.assertEqual(idx2.get_counts()["total"], 0)
            self.assertEqual(idx2._get_meta("feature_version"), str(F.FEATURE_VERSION))
            self.assertIsNone(idx2._get_meta("hub_mean_sig"))
            for name in ("metadata.json", "timbre.npy", "hub_mean.npy"):
                self.assertFalse((cfg.index_dir / name).exists(), name)
            for p in (old_prev, old_prev_low, old_wav):
                self.assertFalse(p.exists(), p.name)
            self.assertTrue(foreign.exists())
            self.assertFalse(idx2.anchor_dir.exists())
            self.assertTrue(any("from scratch" in m for m in logs))
            self.assertFalse(idx2._ensure_feature_version())  # second call is a no-op
            idx2.scan_libraries()
            self.assertEqual(idx2.get_counts()["pending"], 1)
            self.assertEqual(idx2.get_counts()["indexed"], 0)

            # A DB without rows but with an exported index from an old version is wiped too
            with idx2._connect() as conn:
                conn.execute("DELETE FROM presets")
                conn.execute("UPDATE meta SET value = '4' WHERE key = 'feature_version'")
            (cfg.index_dir / "metadata.json").write_text("old", encoding="utf-8")
            self.assertTrue(idx2._ensure_feature_version())
            self.assertFalse((cfg.index_dir / "metadata.json").exists())

    # --- Bug #3: model failure in _embed_rendered preserves .npz ---
    def test_embed_rendered_model_failure_preserves_npz(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_dir = root / "lib"
            lib_dir.mkdir()
            p1 = lib_dir / "Lead.fxp"
            p1.write_bytes(b"lead-preset")
            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="L1", synth="serum1", path=lib_dir, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            idx = PresetIndexer(
                config=cfg,
                embedder=_DummyEmbedder(fail_load=RuntimeError("no HF cache")),
                timbre=_DummyTimbre(),
            )
            idx.scan_libraries()
            preview = cfg.cache_dir / "lead.wav"
            _write_test_wav(preview, sr=48000, dur_sec=0.3)
            npz_path = idx.anchor_dir / "1.npz"
            np.savez(
                str(npz_path),
                fingerprints=np.ones((3, F.FEATURE_DIM), dtype=np.float16),
                clips=np.ones((3, TIMBRE_CLIP_SAMPLES), dtype=np.float16) * 0.1,
                anchor_notes=np.asarray([60, 66, 72], dtype=np.int16),
            )
            idx._update_row(1, "rendered", preview_wav=str(preview), anchor_wavs=[str(npz_path)], anchor_notes=[60, 66, 72])

            # 1) Model load failure must preserve .npz and keep status == 'rendered'
            with self.assertRaises(RuntimeError):
                idx._embed_rendered(stop_event=None, progress_cb=None)
            self.assertTrue(npz_path.is_file())
            self.assertEqual(idx.get_counts()["rendered"], 1)
            self.assertEqual(idx.get_counts()["failed"], 0)

            # 2) Model inference OOM must also preserve .npz and keep status == 'rendered'
            idx.embedder = _DummyEmbedder()
            idx.timbre = _DummyTimbre(fail_infer=MemoryError("OOM"))
            with self.assertRaises(MemoryError):
                idx._embed_rendered(stop_event=None, progress_cb=None)
            self.assertTrue(npz_path.is_file())
            self.assertEqual(idx.get_counts()["rendered"], 1)
            self.assertEqual(idx.get_counts()["failed"], 0)

            # 3) Corrupt preview WAV isolates just that item -> failed + .npz removed, while healthy succeeds
            p2 = lib_dir / "Corrupt.fxp"
            p2.write_bytes(b"corrupt-preset")
            idx.scan_libraries()
            bad_wav = cfg.cache_dir / "bad.wav"
            bad_wav.write_bytes(b"not a wav file")
            npz_bad = idx.anchor_dir / "2.npz"
            np.savez(
                str(npz_bad),
                fingerprints=np.ones((2, F.FEATURE_DIM), dtype=np.float16),
                clips=np.ones((2, TIMBRE_CLIP_SAMPLES), dtype=np.float16) * 0.1,
                anchor_notes=np.asarray([60, 66], dtype=np.int16),
            )
            idx._update_row(2, "rendered", preview_wav=str(bad_wav), anchor_wavs=[str(npz_bad)], anchor_notes=[60, 66])
            idx.timbre = _DummyTimbre()

            n_emb = idx._embed_rendered(stop_event=None, progress_cb=None)
            self.assertEqual(n_emb, 1)
            self.assertFalse(npz_path.is_file())  # indexed & cleaned
            self.assertFalse(npz_bad.is_file())  # corrupt & cleaned
            counts = idx.get_counts()
            self.assertEqual(counts["indexed"], 1)
            self.assertEqual(counts["failed"], 1)

    # --- Bug #4: postprocess_audio scale-invariant tail trimming ---
    def test_postprocess_audio_scale_invariant_for_quiet_presets(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        # Exponentially decaying tone reaching -30 dB at 2.0s (well above -60 dB relative to peak)
        env = np.exp(-t * 1.8).astype(np.float32)
        base = env * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)

        loud = postprocess_audio(base * 0.5, sr)
        quiet = postprocess_audio(base * 2e-3, sr)
        self.assertEqual(loud.shape, quiet.shape)
        self.assertAlmostEqual(loud.shape[1] / sr, 2.0, places=2)
        self.assertTrue(np.allclose(loud, quiet, atol=1e-5))

        with self.assertRaises(SilentRenderError):
            postprocess_audio(base * 1e-5, sr)

    # --- Bug #5: deleted, modified, and renamed presets/libraries ---
    def test_scan_and_export_handle_modified_deleted_and_renamed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_dir = root / "lib"
            lib_dir.mkdir()
            p1 = lib_dir / "PatchA.fxp"
            p2 = lib_dir / "PatchB.fxp"
            p1.write_bytes(b"patch-A-v1")
            p2.write_bytes(b"patch-B-v1")
            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="OldLib", synth="serum1", path=lib_dir, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            idx = PresetIndexer(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())
            _seed_indexed_preset(idx, p1, library_name="OldLib", seed=1)
            _seed_indexed_preset(idx, p2, library_name="OldLib", seed=2)

            # Verify WAL mode is active (M3)
            with idx._connect() as conn:
                mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            self.assertEqual(mode, "wal")

            # Rename library in config -> export_index immediately uses new name
            cfg.preset_libraries[0].name = "RenamedLib"
            self.assertEqual(idx.export_index(), 2)
            meta = json.loads((cfg.index_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(all(p["library_name"] == "RenamedLib" for p in meta["presets"]))
            self.assertTrue(all(p["rel_path"].endswith(".fxp") for p in meta["presets"]))

            # Delete PatchB on disk -> export_index immediately skips it (while lib_dir exists)
            p2.unlink()
            self.assertEqual(idx.export_index(), 1)

            # Overwrite PatchA with different bytes & newer mtime -> scan_libraries resets it to pending
            p1.write_bytes(b"patch-A-v2-completely-changed")
            future_t = time.time() + 10.0
            os.utime(p1, (future_t, future_t))
            idx.scan_libraries()
            counts = idx.get_counts()
            self.assertEqual(counts["total"], 1)  # PatchB pruned
            self.assertEqual(counts["pending"], 1)  # PatchA queued for re-render
            self.assertEqual(counts["indexed"], 0)
            self.assertEqual(idx._last_scan_stats["modified"], 1)
            self.assertEqual(idx._last_scan_stats["removed"], 1)
            self.assertEqual(idx._last_scan_stats["renamed"], 1)

    # --- Bug #7: true anchor_slots & partial-anchor CLAP weight ---
    def test_anchor_slots_and_partial_anchor_clap_weight(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_dir = root / "lib"
            lib_dir.mkdir()
            p_high = lib_dir / "HighKeysplit.fxp"
            p_high.write_bytes(b"high-keysplit")
            p_legacy = lib_dir / "LegacyPartial.fxp"
            p_legacy.write_bytes(b"legacy-partial")
            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="L1", synth="serum1", path=lib_dir, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            idx = PresetIndexer(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())
            # Preset with 3 known high anchors: MIDI [66, 72, 78] -> slots [7, 8, 9]
            _seed_indexed_preset(idx, p_high, n_anchors=3, anchor_notes=[66, 72, 78], seed=10)
            # Legacy preset with 3 unknown anchors -> exported anchor_slots = [-1, -1, -1]
            _seed_indexed_preset(idx, p_legacy, n_anchors=3, anchor_notes=[], seed=11)
            self.assertEqual(idx.export_index(), 2)

            engine = PresetSearchEngine(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())
            engine.reload_if_needed()
            snap = engine._snapshot
            assert snap is not None
            self.assertEqual(snap.anchor_slots[:3].tolist(), [7, 8, 9])
            self.assertTrue(bool(snap.slot_known[0]))
            self.assertFalse(bool(snap.slot_known[1]))
            self.assertEqual(snap.max_anchors, 10)

            # High preset wins -> best_slot=8, known -> full CLAP_WEIGHT (0.30)
            cw_high = engine._effective_clap_weight(
                np.asarray([0.9, 0.2], dtype=np.float32),
                np.asarray([8, 0], dtype=np.int64),
                snap.max_anchors,
                slot_known=snap.slot_known,
            )
            self.assertAlmostEqual(cw_high, engine.CLAP_WEIGHT, places=5)

            # Only legacy unknown-slot preset in top -> ignored, falls back to CLAP_WEIGHT (0.30), NOT 0.08!
            cw_legacy = engine._effective_clap_weight(
                np.asarray([0.9], dtype=np.float32),
                np.asarray([0], dtype=np.int64),
                10,
                slot_known=np.asarray([False], dtype=bool),
            )
            self.assertAlmostEqual(cw_legacy, engine.CLAP_WEIGHT, places=5)

            # True low bass full-grid preset at slot 0 -> attenuates to CLAP_WEIGHT_LOW (0.08)
            cw_low = engine._effective_clap_weight(
                np.asarray([0.9], dtype=np.float32),
                np.asarray([0], dtype=np.int64),
                10,
                slot_known=np.asarray([True], dtype=bool),
            )
            self.assertAlmostEqual(cw_low, engine.CLAP_WEIGHT_LOW, places=5)

    # --- Bug #8: is_arp_preset relative path matching ---
    def test_is_arp_preset_ignores_parent_paths(self) -> None:
        # Username 'arp' in parent path must NOT hide normal Bass preset
        item_user_arp = {
            "preset_name": "Deep Reese",
            "preset_path": r"C:\Users\arp\Documents\Xfer\Serum Presets\Presets\Bass\Deep Reese.fxp",
        }
        self.assertFalse(is_arp_preset(item_user_arp))

        # Parent directory 'Seq' above custom library root must NOT hide Lead preset
        lib_root = Path(r"D:\Seq\MyLibrary")
        item_custom = {
            "preset_name": "Bright Saw",
            "preset_path": r"D:\Seq\MyLibrary\Leads\Bright Saw.fxp",
        }
        self.assertFalse(is_arp_preset(item_custom, library_roots=[lib_root]))
        self.assertFalse(is_arp_preset({**item_custom, "rel_path": "Leads/Bright Saw.fxp"}))

        # True arp folder inside library or arp in name MUST match
        self.assertTrue(
            is_arp_preset(
                {
                    "preset_name": "Pluck 01",
                    "preset_path": r"D:\Seq\MyLibrary\Arps\Pluck 01.fxp",
                    "rel_path": "Arps/Pluck 01.fxp",
                }
            )
        )
        self.assertTrue(is_arp_preset({"preset_name": "ARP_Neon", "preset_path": r"C:\Lib\ARP_Neon.fxp"}))

    # --- Bug #10: load_config respects explicitly cleared plugin paths ---
    def test_load_config_respects_cleared_plugin_paths(self) -> None:
        fake_detected = {
            "serum1_plugin_path": r"C:\Fake\Serum_x64.dll",
            "serum2_plugin_path": r"C:\Fake\Serum2.vst3",
            "preset_libraries": [{"name": "S1", "synth": "serum1", "path": r"C:\Fake\Presets", "enabled": True}],
        }
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            with mock.patch.object(cfg_mod, "detect_default_paths", return_value=fake_detected):
                # Missing config.json -> auto-detect fills all 3
                c_missing = load_config(config_path=cfg_path, auto_detect_if_empty=True)
                self.assertEqual(str(c_missing.serum1_plugin_path), fake_detected["serum1_plugin_path"])
                self.assertEqual(str(c_missing.serum2_plugin_path), fake_detected["serum2_plugin_path"])
                self.assertEqual(len(c_missing.preset_libraries), 1)

                # Explicitly cleared plugin paths in config.json -> stay None!
                cfg_path.write_text(
                    json.dumps(
                        {
                            "serum1_plugin_path": "",
                            "serum2_plugin_path": "",
                            "preset_libraries": [],
                        }
                    ),
                    encoding="utf-8",
                )
                c_cleared = load_config(config_path=cfg_path, auto_detect_if_empty=True)
                self.assertIsNone(c_cleared.serum1_plugin_path)
                self.assertIsNone(c_cleared.serum2_plugin_path)
                self.assertEqual(c_cleared.preset_libraries, [])

    # --- Minor fixes: CQT warnings, single decode, hot-reload older mtime ---
    def test_cqt_warning_suppressed_and_single_decode_and_backup_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_dir = root / "lib"
            lib_dir.mkdir()
            p1 = lib_dir / "P1.fxp"
            p2 = lib_dir / "P2.fxp"
            p1.write_bytes(b"p1")
            p2.write_bytes(b"p2")
            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="L1", synth="serum1", path=lib_dir, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            emb = _DummyEmbedder()
            timbre = _DummyTimbre()
            idx = PresetIndexer(config=cfg, embedder=emb, timbre=timbre)
            _seed_indexed_preset(idx, p1, seed=1)
            idx.export_index()

            # Snapshot backup files with older mtime
            backup_dir = root / "backup"
            backup_dir.mkdir()
            for fname in ("timbre.npy", "fingerprints.npy", "clap.npy", "metadata.json"):
                dst = backup_dir / fname
                dst.write_bytes((cfg.index_dir / fname).read_bytes())

            # Now export 2 presets (newer mtime)
            _seed_indexed_preset(idx, p2, seed=2)
            idx.export_index()

            engine = PresetSearchEngine(config=cfg, embedder=emb, timbre=timbre)
            self.assertEqual(engine.stats()["total"], 2)

            # Query search uses single decode (embed_waveform, NOT embed_file) & emits 0 n_fft warnings
            q_wav = _write_test_wav(root / "query.wav", sr=44100, dur_sec=0.7, freq=330.0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = engine.search(q_wav, top_k=2)
            self.assertEqual(len(res), 2)
            self.assertEqual(emb.waveform_calls, 1)
            self.assertEqual(emb.file_calls, 0)
            nfft_warns = [w for w in caught if "n_fft=" in str(w.message)]
            self.assertEqual(nfft_warns, [])

            # Restore older backup (set mtime 1 hour in the past) -> reload_if_needed MUST pick it up!
            old_t = time.time() - 3600.0
            for fname in ("timbre.npy", "fingerprints.npy", "clap.npy", "metadata.json"):
                dst = cfg.index_dir / fname
                dst.write_bytes((backup_dir / fname).read_bytes())
                os.utime(dst, (old_t, old_t))
            self.assertEqual(engine.stats()["total"], 1)

    # --- HTTP API integration tests (Bugs #1, #2, #6, #9, M5) ---
    def test_http_api_validation_sync_concurrency_and_upload_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib1 = root / "lib1"
            lib2 = root / "lib2"
            lib1.mkdir()
            lib2.mkdir()
            p1 = lib1 / "A.fxp"
            p2 = lib1 / "B.fxp"
            p3 = lib2 / "C.SerumPreset"
            p1.write_bytes(b"a")
            p2.write_bytes(b"b")
            p3.write_bytes(b"c")

            cfg = AppConfig(
                preset_libraries=[
                    PresetLibraryConfig(name="L1", synth="serum1", path=lib1, enabled=True),
                    PresetLibraryConfig(name="L2", synth="serum2", path=lib2, enabled=True),
                ],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            emb = _DummyEmbedder()
            timbre = _DummyTimbre()
            idx = PresetIndexer(config=cfg, embedder=emb, timbre=timbre)
            _seed_indexed_preset(idx, p1, library_name="L1", synth="serum1", seed=1)
            _seed_indexed_preset(idx, p2, library_name="L1", synth="serum1", seed=2)
            _seed_indexed_preset(idx, p3, library_name="L2", synth="serum2", seed=3)
            idx.export_index()

            q_wav = _write_test_wav(root / "q.wav", sr=48000, dur_sec=0.6)
            engine = PresetSearchEngine(config=cfg, embedder=emb, timbre=timbre)

            # Save server globals and restore in finally
            orig_cfg = srv._config
            orig_emb = srv._embedder
            orig_timbre = srv._timbre
            orig_engine = srv._search_engine
            orig_status = dict(srv._index_status)
            orig_max_upload = srv.MAX_UPLOAD_BYTES
            orig_wait = srv._CONFIG_REFRESH_WAIT_SEC
            saved_configs: list[dict[str, Any]] = []

            try:
                srv._config = cfg
                srv._embedder = emb
                srv._timbre = timbre
                srv._search_engine = engine
                srv._index_status.update(
                    {"running": False, "total": 0, "indexed": 0, "rendered": 0, "failed": 0, "pending": 0, "current_preset": "", "logs": []}
                )

                with mock.patch.object(srv, "save_config", side_effect=lambda c: saved_configs.append(c.to_dict())):
                    # 1) POST /index/stop while idle -> stopping: False
                    st, body = _asgi_json(srv.app, "POST", "/index/stop")
                    self.assertEqual(st, 200)
                    self.assertEqual(body, {"stopping": False})

                    # 2) POST /config disabling lib2 -> /health and /index/status stay in sync (2 == 2)!
                    st, body = _asgi_json(
                        srv.app,
                        "POST",
                        "/config",
                        {
                            "serum1_plugin_path": "",
                            "serum2_plugin_path": "",
                            "preset_libraries": [
                                {"name": "L1", "synth": "serum1", "path": str(lib1), "enabled": True},
                                {"name": "L2", "synth": "serum2", "path": str(lib2), "enabled": False},
                            ],
                        },
                    )
                    self.assertEqual(st, 200)
                    st_h, health = _asgi_json(srv.app, "GET", "/health")
                    st_s, status = _asgi_json(srv.app, "GET", "/index/status")
                    self.assertEqual(st_h, 200)
                    self.assertEqual(st_s, 200)
                    self.assertEqual(health["indexed_count"], 2)
                    self.assertEqual(status["indexed"], 2)
                    self.assertEqual(status["total"], 2)

                    # 3) Trailing slash in POST /config does NOT trigger unnecessary export_index()
                    export_calls = 0
                    orig_export = PresetIndexer.export_index

                    def _counting_export(self_idx: PresetIndexer) -> int:
                        nonlocal export_calls
                        export_calls += 1
                        return orig_export(self_idx)

                    with mock.patch.object(PresetIndexer, "export_index", _counting_export):
                        st, _ = _asgi_json(
                            srv.app,
                            "POST",
                            "/config",
                            {
                                "serum1_plugin_path": "",
                                "serum2_plugin_path": "",
                                "preset_libraries": [
                                    {"name": "L1", "synth": "serum1", "path": str(lib1) + os.sep, "enabled": True},
                                    {"name": "L2", "synth": "serum2", "path": str(lib2) + os.sep, "enabled": False},
                                ],
                            },
                        )
                        self.assertEqual(st, 200)
                        self.assertEqual(export_calls, 0)

                    # 4) Slow export_index in POST /config returns within bounded wait (no 5s timeout)
                    #    and coalesces concurrent updates safely
                    srv._CONFIG_REFRESH_WAIT_SEC = 0.1
                    slow_entered = threading.Event()
                    slow_release = threading.Event()
                    active_exports = 0
                    max_concurrent_exports = 0

                    def _slow_export(self_idx: PresetIndexer) -> int:
                        nonlocal active_exports, max_concurrent_exports
                        active_exports += 1
                        max_concurrent_exports = max(max_concurrent_exports, active_exports)
                        slow_entered.set()
                        slow_release.wait(timeout=2.0)
                        try:
                            return orig_export(self_idx)
                        finally:
                            active_exports -= 1

                    with mock.patch.object(PresetIndexer, "export_index", _slow_export):
                        t0 = time.perf_counter()
                        st, _ = _asgi_json(
                            srv.app,
                            "POST",
                            "/config",
                            {
                                "serum1_plugin_path": "",
                                "serum2_plugin_path": "",
                                "preset_libraries": [
                                    {"name": "L1", "synth": "serum1", "path": str(lib1), "enabled": True},
                                    {"name": "L2", "synth": "serum2", "path": str(lib2), "enabled": True},
                                ],
                            },
                        )
                        elapsed = time.perf_counter() - t0
                        self.assertEqual(st, 200)
                        self.assertLess(elapsed, 1.0)
                        self.assertTrue(slow_entered.wait(timeout=1.0))

                        # Second distinct update while first export is still running -> coalesces with 0 overlap!
                        st2, _ = _asgi_json(
                            srv.app,
                            "POST",
                            "/config",
                            {
                                "serum1_plugin_path": "",
                                "serum2_plugin_path": "",
                                "preset_libraries": [
                                    {"name": "L1", "synth": "serum1", "path": str(lib1), "enabled": True},
                                    {"name": "L2-Coalesced", "synth": "serum2", "path": str(lib2), "enabled": True},
                                ],
                            },
                        )
                        self.assertEqual(st2, 200)
                        slow_release.set()
                        if srv._refresh_thread is not None:
                            srv._refresh_thread.join(timeout=3.0)
                        self.assertEqual(max_concurrent_exports, 1)
                        # Final exported metadata must reflect the second coalesced rename
                        meta = json.loads((cfg.index_dir / "metadata.json").read_text(encoding="utf-8"))
                        self.assertTrue(any(p["library_name"] == "L2-Coalesced" for p in meta["presets"]))

                    srv._CONFIG_REFRESH_WAIT_SEC = 2.5

                    # 5) Input validation on /search-path & /search (NaN, Inf, top_k, synth, upload size)
                    for bad_payload in (
                        {"path": str(q_wav), "top_k": 0},
                        {"path": str(q_wav), "top_k": 100000},
                        {"path": str(q_wav), "synth": "serum3"},
                        {"path": str(q_wav), "start_sec": -0.5},
                        {"path": str(q_wav), "start_sec": 0.4, "end_sec": 0.2},
                    ):
                        st, _ = _asgi_json(srv.app, "POST", "/search-path", bad_payload)
                        self.assertEqual(st, 400, f"Expected 400 for {bad_payload}")

                    # Raw JSON with NaN / Infinity (Python json accepts non-standard tokens)
                    for raw_json in (
                        f'{{"path": {json.dumps(str(q_wav))}, "end_sec": NaN}}',
                        f'{{"path": {json.dumps(str(q_wav))}, "start_sec": NaN}}',
                        f'{{"path": {json.dumps(str(q_wav))}, "end_sec": Infinity}}',
                    ):
                        st, _hdrs, _raw = _asgi_request(
                            srv.app,
                            "POST",
                            "/search-path",
                            body=raw_json.encode("utf-8"),
                            headers=[(b"content-type", b"application/json")],
                        )
                        self.assertIn(st, (400, 422), f"Expected 400/422 for {raw_json}")

                    # Multipart /search with NaN/Inf/bad top_k/bad synth
                    wav_bytes = q_wav.read_bytes()
                    for bad_fields in (
                        {"end_sec": "nan"},
                        {"start_sec": "nan"},
                        {"end_sec": "inf"},
                        {"top_k": "0"},
                        {"top_k": "999"},
                        {"synth": "invalid"},
                    ):
                        st, _ = _asgi_multipart(srv.app, "/search", bad_fields, ("file", "q.wav", wav_bytes))
                        self.assertEqual(st, 400, f"Expected 400 for multipart {bad_fields}")

                    # Upload size cap -> 413 Payload Too Large
                    srv.MAX_UPLOAD_BYTES = 1024
                    st, _ = _asgi_multipart(srv.app, "/search", {}, ("file", "big.wav", b"0" * 2048))
                    self.assertEqual(st, 413)
                    srv.MAX_UPLOAD_BYTES = orig_max_upload

                    # Invalid synth in POST /config -> 400 without mutating config
                    st, _ = _asgi_json(
                        srv.app,
                        "POST",
                        "/config",
                        {
                            "preset_libraries": [{"name": "Bad", "synth": "serum9", "path": str(lib1), "enabled": True}]
                        },
                    )
                    self.assertEqual(st, 400)

                    # Invalid limit in POST /index/start -> 400
                    st, _ = _asgi_json(srv.app, "POST", "/index/start", {"limit": 0})
                    self.assertEqual(st, 400)

                    # 6) GET /index/status skips SQLite when running == True
                    srv._index_status["running"] = True
                    srv._index_status["indexed"] = 42
                    with mock.patch.object(PresetIndexer, "get_counts", side_effect=AssertionError("SQLite polled!")):
                        st, body = _asgi_json(srv.app, "GET", "/index/status")
                        self.assertEqual(st, 200)
                        self.assertEqual(body["indexed"], 42)
                    srv._index_status["running"] = False

                    # 7) POST /index/start seeds counts from DB immediately (no 0/0 flash during scan)
                    block_run = threading.Event()
                    run_started = threading.Event()

                    def _blocked_run(self_idx: PresetIndexer, **kwargs: Any) -> dict[str, int]:
                        run_started.set()
                        block_run.wait(timeout=2.0)
                        return self_idx.get_counts()

                    with mock.patch.object(PresetIndexer, "run", _blocked_run):
                        srv._index_status.update({"total": 0, "indexed": 0, "pending": 0, "failed": 0, "rendered": 0})
                        st, body = _asgi_json(srv.app, "POST", "/index/start", {})
                        self.assertEqual(st, 200)
                        self.assertTrue(body["started"])
                        st_s, live_status = _asgi_json(srv.app, "GET", "/index/status")
                        self.assertEqual(st_s, 200)
                        self.assertTrue(live_status["running"])
                        self.assertEqual(live_status["indexed"], 3)
                        self.assertEqual(live_status["total"], 3)
                        block_run.set()
                        if srv._index_thread is not None:
                            srv._index_thread.join(timeout=3.0)
            finally:
                srv._config = orig_cfg
                srv._embedder = orig_emb
                srv._timbre = orig_timbre
                srv._search_engine = orig_engine
                srv._index_status.clear()
                srv._index_status.update(orig_status)
                srv.MAX_UPLOAD_BYTES = orig_max_upload
                srv._CONFIG_REFRESH_WAIT_SEC = orig_wait

    # --- Minor fix: server.log rotation under pythonw ---
    def test_server_log_rotates_when_over_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td)
            log_path = log_dir / "server.log"
            log_path.write_bytes(b"x" * 2048)
            orig_out, orig_err = srv.sys.stdout, srv.sys.stderr
            orig_max = srv._MAX_SERVER_LOG_BYTES
            try:
                srv._MAX_SERVER_LOG_BYTES = 1024
                srv.sys.stdout = None
                srv.sys.stderr = None
                # _redirect_stdio_to_log also points fds 1/2 and faulthandler at the log:
                # keep those on the test runner's console.
                with mock.patch.object(srv, "_app_data_dir", return_value=log_dir),                         mock.patch.object(srv.os, "dup2"),                         mock.patch("faulthandler.enable"):
                    srv._redirect_stdio_to_log()
                self.assertTrue((log_dir / "server.log.1").is_file())
                self.assertEqual((log_dir / "server.log.1").stat().st_size, 2048)
                self.assertTrue(log_path.is_file())
                self.assertEqual(log_path.stat().st_size, 0)
                if srv.sys.stdout is not None:
                    srv.sys.stdout.close()
            finally:
                srv.sys.stdout = orig_out
                srv.sys.stderr = orig_err
                srv._MAX_SERVER_LOG_BYTES = orig_max

    def test_macos_resolve_vst3_path_and_detect_default_paths(self) -> None:
        from src import renderer as rnd_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vst3_bundle = root / "Library" / "Audio" / "Plug-Ins" / "VST3" / "Serum.vst3"
            (vst3_bundle / "Contents" / "MacOS").mkdir(parents=True)
            (vst3_bundle / "Contents" / "MacOS" / "Serum").write_bytes(b"macho")
            vst_bundle = root / "Library" / "Audio" / "Plug-Ins" / "VST" / "Serum.vst"
            (vst_bundle / "Contents" / "MacOS").mkdir(parents=True)
            (vst_bundle / "Contents" / "MacOS" / "Serum").write_bytes(b"macho")

            with mock.patch.object(rnd_mod.sys, "platform", "darwin"):
                self.assertEqual(rnd_mod.resolve_vst3_path(vst3_bundle), vst3_bundle)
                self.assertEqual(rnd_mod.resolve_vst3_path(vst_bundle), vst_bundle)

            s2_bundle = root / "Library" / "Audio" / "Plug-Ins" / "VST3" / "Serum2.vst3"
            (s2_bundle / "Contents" / "MacOS").mkdir(parents=True)
            s1_presets = root / "Library" / "Audio" / "Presets" / "Xfer Records" / "Serum Presets" / "Presets"
            s2_presets = root / "Library" / "Audio" / "Presets" / "Xfer Records" / "Serum 2 Presets" / "Presets"
            s1_presets.mkdir(parents=True)
            s2_presets.mkdir(parents=True)

            orig_path = cfg_mod.Path

            def _mapped_path(p: str) -> Path:
                if p.startswith("/Library/"):
                    return root / p.lstrip("/")
                return orig_path(p)

            _mapped_path.home = lambda: root / "Users" / "tester"  # type: ignore[attr-defined]

            with (
                mock.patch.object(cfg_mod.sys, "platform", "darwin"),
                mock.patch.object(cfg_mod, "Path", _mapped_path),
            ):
                detected = cfg_mod.detect_default_paths()

            self.assertEqual(Path(detected["serum1_plugin_path"]), vst_bundle)
            self.assertEqual(Path(detected["serum2_plugin_path"]), s2_bundle)
            libs = {item["synth"]: Path(item["path"]) for item in detected["preset_libraries"]}
            self.assertEqual(libs["serum1"], s1_presets)
            self.assertEqual(libs["serum2"], s2_presets)

    def test_pack_payload_macos_au_and_vst3_without_rc(self) -> None:
        import importlib.util
        import subprocess
        import zipfile

        repo_root = Path(__file__).resolve().parent.parent
        pack_script = repo_root / "plugin" / "Installer" / "pack_payload.py"
        spec = importlib.util.spec_from_file_location("pack_payload", pack_script)
        assert spec is not None and spec.loader is not None

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            vst3 = tmp / "Serum Finder.vst3"
            au = tmp / "Serum Finder.component"
            (vst3 / "Contents" / "MacOS").mkdir(parents=True)
            (au / "Contents" / "MacOS").mkdir(parents=True)
            (vst3 / "Contents" / "MacOS" / "Serum Finder").write_bytes(b"vst3bin")
            (vst3 / "Contents" / ".DS_Store").write_bytes(b"junk")
            (au / "Contents" / "MacOS" / "Serum Finder").write_bytes(b"aubin")
            out_zip = tmp / "payload.zip"

            cmd = [
                srv.sys.executable,
                str(pack_script),
                "--repo-root",
                str(repo_root),
                "--vst3-dir",
                str(vst3),
                "--au-dir",
                str(au),
                "--out-zip",
                str(out_zip),
            ]
            res1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("Packed standalone payload:", res1.stdout)
            self.assertTrue(out_zip.is_file())

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("Serum Finder.vst3/Contents/MacOS/Serum Finder", names)
                self.assertIn("Serum Finder.component/Contents/MacOS/Serum Finder", names)
                self.assertIn("payload_version.txt", names)
                self.assertIn("models/timbre_encoder_v3.onnx", names)
                self.assertIn("models/basic_pitch_nmp.onnx", names)
                self.assertNotIn("models/timbre_encoder_v2.onnx", names)
                self.assertNotIn("Serum Finder.vst3/Contents/.DS_Store", names)
                zi = zf.getinfo("Serum Finder.vst3/Contents/MacOS/Serum Finder")
                self.assertNotEqual((zi.external_attr >> 16) & 0o777, 0)

            # Second run with unchanged inputs must hit the incremental up-to-date fast path
            res2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("Standalone payload up to date:", res2.stdout)

    def test_ascii_temp_dir_skips_cyrillic_and_unwritable_candidates(self) -> None:
        from src import renderer as rnd

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cyr_tmp = root / "Пользователь_Олег"
            cyr_tmp.mkdir()
            blocked_dir = root / "blocked_ascii"
            writable_dir = root / "writable_ascii"

            orig_temp_file = rnd.tempfile.TemporaryFile

            def _selective_temp_file(*args: Any, **kwargs: Any) -> Any:
                d = kwargs.get("dir")
                if d is not None and Path(d) == blocked_dir / "SerumFinder" / "tmp":
                    raise PermissionError("Controlled Folder Access simulated block")
                return orig_temp_file(*args, **kwargs)

            with (
                mock.patch.object(rnd.tempfile, "gettempdir", return_value=str(cyr_tmp)),
                mock.patch.object(rnd, "_win32_short_path", return_value=None),
                mock.patch.object(rnd.tempfile, "TemporaryFile", side_effect=_selective_temp_file),
                mock.patch.dict(
                    rnd.os.environ,
                    {
                        "ProgramData": str(blocked_dir),
                        "PUBLIC": str(writable_dir),
                        "SystemRoot": str(blocked_dir),
                        "SystemDrive": str(blocked_dir),
                    },
                    clear=False,
                ),
            ):
                chosen = rnd._ascii_temp_dir()

            self.assertTrue(str(chosen).isascii())
            self.assertEqual(chosen, writable_dir / "SerumFinder" / "tmp")
            self.assertTrue(chosen.is_dir())

    def test_cyrillic_nfd_vs_nfc_path_matching_in_indexer(self) -> None:
        import unicodedata

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nfc_lib = root / unicodedata.normalize("NFC", "Пресеты_Сергей")
            nfc_lib.mkdir()
            preset = nfc_lib / unicodedata.normalize("NFC", "Бас_Йогурт.fxp")
            preset.write_bytes(b"CcnK" + b"\x00" * 60)

            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="RusLib", synth="serum1", path=nfc_lib, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            indexer = PresetIndexer(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())

            nfd_preset_str = unicodedata.normalize("NFD", str(preset.resolve()))
            prefixes = indexer._active_library_prefixes()
            self.assertTrue(indexer._in_library_prefixes(nfd_preset_str, prefixes))

            # Seed row with NFD path (as macOS APFS/HFS+ can yield) and verify NFC library matches it
            _seed_indexed_preset(indexer, preset, library_name="RusLib", synth="serum1")
            with indexer._connect() as conn:
                conn.execute("UPDATE presets SET preset_path = ?", (nfd_preset_str,))

            self.assertEqual(indexer.get_counts()["indexed"], 1)
            with mock.patch("src.indexer.os.path.isfile", return_value=True):
                self.assertEqual(indexer.export_index(), 1)
            self.assertEqual(indexer.scan_libraries(), 0)
            self.assertEqual(indexer.get_counts()["indexed"], 1)

    def test_timbre_embedder_loads_onnx_from_cyrillic_path(self) -> None:
        from src.deep_match import BasicPitchONNX, DEFAULT_BP_ONNX_PATH
        from src.timbre import DEFAULT_ONNX_PATH, TIMBRE_N_BINS, TimbreEmbedder

        if not DEFAULT_ONNX_PATH.is_file():
            self.skipTest("models/timbre_encoder_v3.onnx not present")

        with tempfile.TemporaryDirectory() as td:
            cyr_dir = Path(td) / "Модель_Кириллица"
            cyr_dir.mkdir()
            dst_model = cyr_dir / "timbre_encoder_v3.onnx"
            dst_model.write_bytes(DEFAULT_ONNX_PATH.read_bytes())

            emb = TimbreEmbedder(model_path=dst_model)
            emb.load()
            self.assertTrue(emb.is_loaded)
            spec = emb.extract_spectrograms([np.sin(np.arange(22050, dtype=np.float32) * 0.05)])
            self.assertEqual(spec.shape, (1, 1, TIMBRE_N_BINS, 88))
            self.assertEqual(TIMBRE_N_BINS, 104)

            if DEFAULT_BP_ONNX_PATH.is_file():
                dst_bp = cyr_dir / "basic_pitch_nmp.onnx"
                dst_bp.write_bytes(DEFAULT_BP_ONNX_PATH.read_bytes())
                bp = BasicPitchONNX(onnx_path=dst_bp, threads=2)
                frames = bp.predict_frames(np.zeros(22050, dtype=np.float32))
                self.assertIn("note", frames)

    def test_mp3_preview_write_read_and_in_memory_clap_waveform(self) -> None:
        from src.renderer import write_mp3

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cyr_mp3 = root / "Превью_Кириллица" / "Bass_C2.mp3"
            t = np.linspace(0.0, 1.0, 48000, endpoint=False, dtype=np.float32)
            stereo = np.stack([0.4 * np.sin(2.0 * np.pi * 110.0 * t), 0.4 * np.sin(2.0 * np.pi * 110.0 * t)], axis=0)
            write_mp3(cyr_mp3, stereo, 48000)
            self.assertTrue(cyr_mp3.is_file())
            self.assertFalse(cyr_mp3.with_suffix(".wav").exists())
            decoded, sr = sf.read(str(cyr_mp3))
            self.assertEqual(sr, 48000)
            self.assertGreater(decoded.shape[0], 40000)

            # _embed_rendered uses in-memory clap_waveform without decoding preview MP3
            lib_dir = root / "lib"
            lib_dir.mkdir()
            p1 = lib_dir / "SynthLead.fxp"
            p1.write_bytes(b"CcnK" + b"\x00" * 60)
            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="L1", synth="serum1", path=lib_dir, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            emb = _DummyEmbedder()
            timbre = _DummyTimbre()
            idx = PresetIndexer(config=cfg, embedder=emb, timbre=timbre)
            idx.scan_libraries()
            npz_path = idx.anchor_dir / "1.npz"
            clap_wf = np.ones(48000, dtype=np.float32) * 0.25
            np.savez(
                str(npz_path),
                fingerprints=np.ones((2, F.FEATURE_DIM), dtype=np.float16),
                clips=np.ones((2, TIMBRE_CLIP_SAMPLES), dtype=np.float16) * 0.1,
                anchor_notes=np.asarray([36, 60], dtype=np.int16),
                clap_waveform=clap_wf,
            )
            idx._update_row(
                1,
                "rendered",
                preview_wav=str(cyr_mp3),
                preview_low_wav=str(cyr_mp3),
                anchor_wavs=[str(npz_path)],
                anchor_notes=[36, 60],
            )
            with mock.patch("src.indexer.load_and_preprocess_audio", side_effect=AssertionError("Must not decode MP3!")):
                n_emb = idx._embed_rendered(stop_event=None, progress_cb=None)
            self.assertEqual(n_emb, 1)

    def test_csls_hub_mean_centered_ranking_and_dual_register_preview(self) -> None:
        from src.indexer import compute_csls_hub_mean

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_dir = root / "lib"
            lib_dir.mkdir()
            p1 = lib_dir / "SubBass.fxp"
            p2 = lib_dir / "HighPluck.fxp"
            p1.write_bytes(b"p1")
            p2.write_bytes(b"p2")
            cfg = AppConfig(
                preset_libraries=[PresetLibraryConfig(name="L1", synth="serum1", path=lib_dir, enabled=True)],
                cache_dir=root / "cache",
                index_dir=root / "index",
            )
            idx = PresetIndexer(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())

            # Seed preset 0 with distinct low/mid previews and known anchor slots
            low_mp3 = cfg.cache_dir / "sub_low.mp3"
            mid_mp3 = cfg.cache_dir / "sub.mp3"
            low_mp3.parent.mkdir(parents=True, exist_ok=True)
            low_mp3.write_bytes(b"low-mp3")
            mid_mp3.write_bytes(b"mid-mp3")

            row1 = _seed_indexed_preset(idx, p1, n_anchors=2, anchor_notes=[36, 60], seed=5)
            row2 = _seed_indexed_preset(idx, p2, n_anchors=2, anchor_notes=[36, 60], seed=6)
            with idx._connect() as conn:
                conn.execute("UPDATE presets SET preview_wav = ?, preview_low_wav = ? WHERE id = ?", (str(mid_mp3), str(low_mp3), row1))
                conn.execute("UPDATE presets SET preview_wav = ?, preview_low_wav = ? WHERE id = ?", (str(mid_mp3), "", row2))
            self.assertEqual(idx.export_index(compute_hub_stats=True), 2)
            self.assertTrue((cfg.index_dir / "hub_mean.npy").is_file())
            hm = np.load(str(cfg.index_dir / "hub_mean.npy"))
            self.assertEqual(hm.shape, (4,))
            self.assertTrue(np.isfinite(hm).all())

            # Pure unit check on compute_csls_hub_mean masking same-group anchors
            t_mat = np.eye(4, dtype=np.float32)
            hm_unit = compute_csls_hub_mean(
                t_mat,
                np.asarray([0, 0, 1, 1], dtype=np.int64),
                np.asarray([0, 0, 1, 1], dtype=np.int64),
                k=1,
            )
            self.assertTrue(np.allclose(hm_unit, 0.0))

            # Dual-register preview selection when best anchor lands below PREVIEW_SPLIT_MIDI (48)
            class _SlotTimbre:
                def embed_waveforms(self, clips_22k: Any, batch_size: int = 64) -> np.ndarray:
                    snap = engine._snapshot
                    assert snap is not None
                    # Target preset 0 anchor 0 (MIDI 36)
                    return np.stack([snap.timbre[0]] * len(clips_22k), axis=0)

            engine = PresetSearchEngine(config=cfg, embedder=_DummyEmbedder(), timbre=_SlotTimbre())
            q_wav = _write_test_wav(root / "q_multi.wav", sr=22050, dur_sec=1.5, freq=110.0)
            res = engine.search(q_wav, top_k=2)
            self.assertEqual(len(res), 2)
            self.assertEqual(res[0]["preset_path"], str(p1.resolve()))
            self.assertEqual(res[0]["preview_wav_path"], str(low_mp3))
            self.assertEqual(res[0]["preview_register"], "low")

            # Fallback if hub_mean.npy is deleted
            (cfg.index_dir / "hub_mean.npy").unlink()
            res_no_hub = engine.search(q_wav, top_k=2)
            self.assertEqual(res_no_hub[0]["preset_path"], str(p1.resolve()))

            # deep_match=True flag triggers rerank path and respects /search-path parameter
            with mock.patch("src.deep_match.DeepMatcher.rerank_shortlist", return_value=[1, 0]) as mock_dm:
                res_dm = engine.search(q_wav, top_k=2, deep_match=True)
                self.assertEqual(mock_dm.call_count, 1)
                self.assertEqual(res_dm[0]["preset_path"], str(p2.resolve()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
