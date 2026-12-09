"""Exercise feedback through the HTTP boundary with deterministic indexed vectors."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import server
from config import AppConfig, PresetLibraryConfig
from src import features as F
from src.search import PresetSearchEngine
from src.search_feedback import NEIGHBOR_PENALTY, neighborhood_adjustments
from test_backend_fixes import _asgi_json, _asgi_multipart, _write_test_wav


def _vector(*coords: float) -> np.ndarray:
    out = np.zeros(F.TIMBRE_DIM, dtype=np.float32)
    out[:len(coords)] = coords
    return out


class TestSearchFeedback(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.library = self.root / "library"
        self.library.mkdir()
        self.cfg = AppConfig(index_dir=self.root / "index", preset_libraries=[
            PresetLibraryConfig("Samples", "serum2", self.library, source="sample"),
            PresetLibraryConfig("Presets", "serum2", self.library),
        ])
        self.cfg.index_dir.mkdir()
        self.reference = _write_test_wav(self.root / "reference.wav", sr=F.FEATURE_SR)
        self.other_reference = _write_test_wav(self.root / "other.wav", sr=F.FEATURE_SR, freq=660)
        self.bad = self.library / "ARP A.SerumPreset"
        self.near = self.library / "Near.wav"
        self.other = self.library / "Other.wav"
        self.copy = self.library / "Copy.SerumPreset"
        paths = (self.bad, self.near, self.other, self.copy)
        for path in paths:
            path.touch()  # Indexed results must never be decoded while rating or reranking.
        self.meta = {"feature_version": F.FEATURE_VERSION,
                     "anchor_to_preset": [0, 0, 1, 2, 3], "anchor_slots": [0, 1, 0, 0, 0],
                     "presets": [
                         {"preset_path": str(path), "preview_wav": str(path), "synth": "serum2",
                          "source": "sample" if path.suffix == ".wav" else "preset",
                          "file_hash": path.name, "group_id": group}
                         for path, group in zip(paths, (0, 1, 2, 0), strict=True)
                     ]}
        self._write_meta()
        np.save(self.cfg.index_dir / "timbre.npy", np.stack([
            _vector(1), _vector(0, 1), _vector(0.98, 0.199), _vector(0.85, 0, 0.527), _vector(-0.9, 0, -0.436),
        ]))
        np.save(self.cfg.index_dir / "fingerprints.npy", np.zeros((5, F.FEATURE_DIM), dtype=np.float32))
        np.save(self.cfg.index_dir / "clap.npy", np.zeros((4, 1), dtype=np.float32))
        self.engine = self._engine()
        self.enterContext(mock.patch.object(F, "query_fingerprints", return_value=np.zeros((1, F.FEATURE_DIM))))

    def _engine(self):
        return PresetSearchEngine(self.cfg, mock.Mock(embed_waveform=mock.Mock(return_value=np.ones(1))),
                                  mock.Mock(embed_waveforms=mock.Mock(side_effect=lambda wins, **_: np.stack([_vector(1)] * len(wins)))))

    def _write_meta(self):
        (self.cfg.index_dir / "metadata.json").write_text(json.dumps(self.meta), encoding="utf-8")

    def _rate(self, **overrides):
        payload = {"reference_path": str(self.reference), "start_sec": None, "end_sec": None,
                   "result_path": str(self.bad), "source": "preset", "rating": -1, **overrides}
        with mock.patch.object(server, "_search_engine", self.engine):
            return _asgi_json(server.app, "POST", "/search-feedback", payload)

    def _results(self, **overrides):
        payload = {"path": str(self.reference), "exclude_arps": False, **overrides}
        with mock.patch.object(server, "_search_engine", self.engine):
            status, body = _asgi_json(server.app, "POST", "/search-path", payload)
        self.assertEqual(status, 200, body)
        return body["results"]

    def _paths(self, **overrides):
        return [Path(row["path"]) for row in self._results(**overrides)]

    def test_bad_reranks_unrated_neighbor_before_top_k_and_clear_restores(self):
        baseline = self._results()
        self.assertEqual([Path(row["path"]) for row in baseline], [self.bad, self.near, self.other])
        self.assertEqual([row["rating"] for row in baseline], [0, 0, 0])
        self.assertEqual(self._rate(), (200, {"ok": True, "rating": -1}))
        self.engine = self._engine()  # No process-local state needed to load feedback.
        self.assertEqual(self._paths(top_k=1), [self.other])
        ranked = self._results()
        self.assertEqual([row["rating"] for row in ranked], [0, 0, -1])
        self.assertEqual(ranked[0]["score_pct"], baseline[2]["score_pct"])
        self.assertEqual(self._rate(rating=1), (200, {"ok": True, "rating": 1}))
        self.assertEqual(self._results(top_k=1)[0]["rating"], 1)
        self.assertEqual(self._rate(rating=0), (200, {"ok": True, "rating": 0}))
        self.assertEqual(self._results(), baseline)
        self.assertEqual(self._rate(result_path=str(self.other), source="sample", rating=1)[0], 200)
        self.assertEqual(self._paths(top_k=1), [self.other])

    def test_content_region_and_filter_scope(self):
        alias = self.root / "alias.wav"
        alias.write_bytes(self.reference.read_bytes())
        region = {"start_sec": 0.125, "end_sec": 0.375}
        self.assertEqual(self._rate(**region)[0], 200)
        self.assertEqual(self._paths(path=str(alias), top_k=1, **region), [self.other])
        with mock.patch.object(server, "_search_engine", self.engine):
            status, response = _asgi_multipart(server.app, "/search", {
                "start_sec": "0.125", "end_sec": "0.375", "exclude_arps": "false", "top_k": "1",
            }, ("file", "upload.wav", alias.read_bytes()))
        self.assertEqual(status, 200)
        self.assertEqual(Path(response["results"][0]["path"]), self.other)
        self.assertEqual(self._paths(top_k=1), [self.bad])
        self.assertEqual(self._paths(path=str(self.other_reference), top_k=1, **region), [self.bad])
        self.assertEqual(self._paths(exclude_arps=True, top_k=1, **region), [self.near])
        self.assertEqual(self._paths(include_presets=False, top_k=1, **region), [self.near])
        alias.write_bytes(self.other_reference.read_bytes())
        self.assertEqual(self._paths(path=str(alias), top_k=1, **region), [self.bad])
        self.cfg.preset_libraries[1].enabled = False
        self.assertEqual(self._paths(top_k=1, **region), [self.near])
        self.assertEqual(self._rate(**region)[0], 404)

    def test_invalid_targets_regions_and_deleted_originals(self):
        for overrides, expected in (
            ({"result_path": str(self.other_reference)}, 404),
            ({"result_path": str(self.library / "ghost.wav")}, 404),
            ({"source": "sample"}, 404), ({"rating": True}, 422), ({"rating": 1.0}, 422),
            ({"rating": 2}, 400), ({"source": "other"}, 422), ({"start_sec": "0.2"}, 422),
            ({"start_sec": 0.6}, 400), ({"end_sec": float("inf")}, 400),
            ({"reference_path": str(self.other_reference) + ".missing"}, 400),
        ):
            with self.subTest(overrides=overrides):
                self.assertEqual(self._rate(**overrides)[0], expected)
        self.assertFalse((self.cfg.index_dir / "search-feedback.sqlite3").exists())
        self.assertEqual(self._rate(start_sec=0, end_sec=2)[0], 200)  # Clamped to full file.
        self.assertEqual(self._paths(top_k=1), [self.other])
        self.copy.unlink()
        self.assertEqual(self._results()[-1]["also_in"], [])
        self.bad.unlink()
        self.assertEqual(self._rate()[0], 404)
        self.assertEqual(self._paths(), [self.near, self.other])
        self.near.unlink()
        self.assertEqual(self._paths(top_k=1), [self.other])

    def test_new_indexed_content_at_same_path_does_not_inherit_rating(self):
        self.assertEqual(self._rate()[0], 200)
        self.meta["presets"][0]["file_hash"] = "replacement"
        self._write_meta()
        first = self._results(top_k=1)[0]
        self.assertEqual((Path(first["path"]), first["rating"]), (self.bad, 0))

    def test_neighborhood_is_normalized_bounded_and_non_stacking(self):
        candidates = np.array([[10., 0.], [1., 0.], [0., 1.], [0., 0.]], dtype=np.float32)
        bad = np.array([[2., 0.], [3., 0.]], dtype=np.float32)
        empty = np.empty((0, 2), dtype=np.float32)
        np.testing.assert_allclose(neighborhood_adjustments(candidates, empty, bad),
                                   [-NEIGHBOR_PENALTY, -NEIGHBOR_PENALTY, 0, 0], atol=1e-7)
