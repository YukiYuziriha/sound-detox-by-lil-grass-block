"""CSLS hub_mean (v3 search): chunked result equals a brute-force reference; exports stay readable."""

from __future__ import annotations

import unittest

import numpy as np

from src.indexer import compute_csls_hub_mean


def _brute_force(t: np.ndarray, a2p: np.ndarray, gids: np.ndarray, k: int) -> np.ndarray:
    anc_g = gids[a2p]
    out = np.zeros(t.shape[0], dtype=np.float32)
    for i in range(t.shape[0]):
        sims = np.array([t[i] @ t[j] for j in range(t.shape[0]) if anc_g[j] != anc_g[i]])
        out[i] = np.sort(sims)[-k:].mean() if sims.size else 0.0
    return out


class HubMeanTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        t = rng.normal(size=(40, 16)).astype(np.float32)
        self.t = t / np.linalg.norm(t, axis=1, keepdims=True)
        # 10 items: items 0-1 share a duplicate group; items 0-3 have 4 anchors each (pitched), rest 1
        self.a2p = np.repeat(np.arange(10), 4)
        self.gids = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    def test_matches_brute_force_for_any_chunk_size(self) -> None:
        ref = _brute_force(self.t, self.a2p, self.gids, k=5)
        for rows in (1, 7, 128):
            got = compute_csls_hub_mean(self.t, self.a2p, self.gids, k=5, chunk_size=rows)
            np.testing.assert_allclose(got, ref, atol=1e-5)

    def test_empty_matrix(self) -> None:
        out = compute_csls_hub_mean(np.zeros((0, 16), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64))
        self.assertEqual(out.shape, (0,))


if __name__ == "__main__":
    unittest.main()
