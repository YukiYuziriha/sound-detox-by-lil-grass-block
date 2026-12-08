"""CSLS hub_mean at export: same result as the original algorithm, bounded memory, reuse, OOM fallback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from config import AppConfig, PresetLibraryConfig
from src import indexer as indexer_mod
from src.indexer import PresetIndexer, compute_csls_hub_mean
from test_backend_fixes import _DummyEmbedder, _DummyTimbre, _seed_indexed_preset


def _reference_hub_mean(t: np.ndarray, a2p: np.ndarray, gids: np.ndarray, k: int) -> np.ndarray:
    """The 1.5.0 implementation (512-row chunks, argpartition), kept as the reference result."""
    n = t.shape[0]
    t32 = t.astype(np.float32)
    anc_g = gids[a2p]
    out = np.zeros(n, dtype=np.float32)
    k_take = min(max(1, k), n)
    for s in range(0, n, 512):
        e = min(n, s + 512)
        sim = t32[s:e] @ t32.T
        sim[anc_g[s:e, None] == anc_g[None, :]] = -2.0
        idx = np.argpartition(-sim, kth=k_take - 1, axis=1)[:, :k_take]
        vals = np.take_along_axis(sim, idx, axis=1)
        for r in range(e - s):
            v = vals[r][vals[r] > -1.5]
            if v.size:
                out[s + r] = float(np.mean(v))
    return out


def _random_index(n_presets: int, per: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((n_presets * per, 256)).astype(np.float32)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a2p = np.repeat(np.arange(n_presets), per)
    gids = np.arange(n_presets)
    gids[1::7] = gids[0::7][: len(gids[1::7])]  # some duplicate groups
    return t.astype(np.float16), a2p, gids


class TestComputeHubMean(unittest.TestCase):
    def test_matches_reference_for_every_chunk_size(self) -> None:
        t, a2p, gids = _random_index(300, 10)
        ref = _reference_hub_mean(t, a2p, gids, k=50)
        for rows in (1, 16, 128, 4096):
            got = compute_csls_hub_mean(t, a2p, gids, k=50, chunk_size=rows)
            np.testing.assert_allclose(got, ref, atol=1e-5, err_msg=f"chunk_size={rows}")

    def test_k_larger_than_impostors_and_tiny_index(self) -> None:
        t, a2p, gids = _random_index(3, 2)
        np.testing.assert_allclose(
            compute_csls_hub_mean(t, a2p, gids, k=50), _reference_hub_mean(t, a2p, gids, k=50), atol=1e-5
        )
        one = compute_csls_hub_mean(t[:2], a2p[:2], gids, k=50)  # one group only: no impostors
        np.testing.assert_array_equal(one, np.zeros(2, dtype=np.float32))

    def test_progress_reaches_total(self) -> None:
        t, a2p, gids = _random_index(40, 10)
        calls: list[tuple[int, int]] = []
        compute_csls_hub_mean(t, a2p, gids, chunk_size=128, progress=lambda d, n: calls.append((d, n)))
        self.assertEqual(calls[-1], (400, 400))
        self.assertEqual(len(calls), 4)


class TestHubStatsAtExport(unittest.TestCase):
    def _indexer(self, root: Path, n_presets: int) -> PresetIndexer:
        lib_dir = root / "lib"
        lib_dir.mkdir()
        cfg = AppConfig(
            preset_libraries=[PresetLibraryConfig(name="L1", synth="serum1", path=lib_dir, enabled=True)],
            cache_dir=root / "cache",
            index_dir=root / "index",
        )
        idx = PresetIndexer(config=cfg, embedder=_DummyEmbedder(), timbre=_DummyTimbre())
        for i in range(n_presets):
            p = lib_dir / f"P{i:02d}.fxp"
            p.write_bytes(f"preset-{i}".encode())
            _seed_indexed_preset(idx, p, n_anchors=2, anchor_notes=[36, 60], seed=10 + i)
        return idx

    def test_unchanged_index_reuses_saved_hub_mean(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = self._indexer(Path(td), 4)
            idx.export_index(compute_hub_stats=True)
            first = np.load(str(idx.config.index_dir / "hub_mean.npy"))
            self.assertTrue(np.abs(first).max() > 0)
            self.assertIsNotNone(idx._get_meta(indexer_mod._HUB_META_KEY))
            with mock.patch.object(indexer_mod, "compute_csls_hub_mean", side_effect=AssertionError("recomputed")):
                idx.export_index(compute_hub_stats=True)
                idx.export_index(compute_hub_stats=False)  # mid-run export of an unchanged index
            np.testing.assert_array_equal(np.load(str(idx.config.index_dir / "hub_mean.npy")), first)

    def test_changed_index_recomputes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = self._indexer(Path(td), 3)
            idx.export_index(compute_hub_stats=True)
            sig1 = idx._get_meta(indexer_mod._HUB_META_KEY)
            extra = idx.config.preset_libraries[0].path / "New.fxp"
            extra.write_bytes(b"new")
            _seed_indexed_preset(idx, extra, n_anchors=2, anchor_notes=[36, 60], seed=99)
            real = indexer_mod.compute_csls_hub_mean
            with mock.patch.object(indexer_mod, "compute_csls_hub_mean", side_effect=real) as spy:
                idx.export_index(compute_hub_stats=True)
            self.assertEqual(spy.call_count, 1)
            self.assertNotEqual(idx._get_meta(indexer_mod._HUB_META_KEY), sig1)
            self.assertEqual(np.load(str(idx.config.index_dir / "hub_mean.npy")).shape, (8,))

    def test_mid_run_export_skips_large_index(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = self._indexer(Path(td), 3)
            with mock.patch.object(indexer_mod, "_HUB_MIDRUN_MAX_ANCHORS", 2), mock.patch.object(
                indexer_mod, "compute_csls_hub_mean", side_effect=AssertionError("too big for mid-run")
            ):
                idx.export_index(compute_hub_stats=False)
            np.testing.assert_array_equal(np.load(str(idx.config.index_dir / "hub_mean.npy")), np.zeros(6))
            self.assertIsNone(idx._get_meta(indexer_mod._HUB_META_KEY))

    def test_memory_error_retries_smaller_then_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = self._indexer(Path(td), 3)
            real = indexer_mod.compute_csls_hub_mean
            seen: list[int] = []

            def _oom_on_big_chunks(*args, **kwargs):  # type: ignore[no-untyped-def]
                seen.append(kwargs["chunk_size"])
                if kwargs["chunk_size"] > indexer_mod._HUB_CHUNK_ROWS_LOW_MEM:
                    raise MemoryError
                return real(*args, **kwargs)

            with mock.patch.object(indexer_mod, "compute_csls_hub_mean", side_effect=_oom_on_big_chunks):
                self.assertEqual(idx.export_index(compute_hub_stats=True), 3)
            self.assertEqual(seen, [indexer_mod._HUB_CHUNK_ROWS, indexer_mod._HUB_CHUNK_ROWS_LOW_MEM])
            self.assertTrue(np.abs(np.load(str(idx.config.index_dir / "hub_mean.npy"))).max() > 0)

            logs: list[str] = []
            with mock.patch.object(indexer_mod, "compute_csls_hub_mean", side_effect=MemoryError), mock.patch.object(
                indexer_mod, "csls_hub_signature", return_value="changed"
            ):
                self.assertEqual(
                    idx.export_index(compute_hub_stats=True, progress_cb=lambda i: logs.append(str(i.get("log", "")))),
                    3,
                )
            np.testing.assert_array_equal(np.load(str(idx.config.index_dir / "hub_mean.npy")), np.zeros(6))
            self.assertIsNone(idx._get_meta(indexer_mod._HUB_META_KEY))  # next run tries again
            self.assertIn(indexer_mod._HUB_LOW_MEMORY_NOTE, logs)


if __name__ == "__main__":
    unittest.main()
