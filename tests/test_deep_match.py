import unittest
from unittest import mock

import numpy as np

from config import AppConfig
from src import deep_match
from src.timbre import TIMBRE_SR


def _tone(freq: float, seconds: float = 1.0, sr: int = TIMBRE_SR, harmonics: int = 1) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    y = sum(np.sin(2 * np.pi * freq * h * t) / h for h in range(1, harmonics + 1))
    return (y * np.exp(-1.5 * t) * 0.5).astype(np.float32)


class DeepMatchTests(unittest.TestCase):
    def test_transcribes_a4_as_midi_69(self) -> None:
        analysis = deep_match.analyze_query_notes(_tone(440.0, harmonics=3), sr=TIMBRE_SR)
        self.assertIn(analysis["primary_midi"], (69,))

    def test_render_args_are_bounded_and_never_empty(self) -> None:
        events, total = deep_match.events_to_render_args({"events": [], "primary_midi": None}, 1.0)
        self.assertEqual(len(events), 1)
        self.assertLessEqual(total, 4.2)
        many = {"events": [{"midi": 40 + i, "start_sec": i * 0.1, "dur_sec": 5.0, "velocity": 90} for i in range(40)]}
        events, total = deep_match.events_to_render_args(many, 2.0)
        self.assertLessEqual(len(events), 24)
        self.assertLessEqual(total, 4.2)

    def test_rerank_prefers_the_candidate_that_sounds_like_the_query(self) -> None:
        from src.timbre import TimbreEmbedder

        query = _tone(220.0, harmonics=6)
        renders = [_tone(220.0, harmonics=1), _tone(220.0, harmonics=6), None]
        cands = [{"preset_path": str(i)} for i in range(3)]
        matcher = deep_match.DeepMatcher()
        with mock.patch.object(deep_match, "render_candidates", return_value=renders):
            order = matcher.rerank_shortlist(query, cands, np.array([0.6, 0.6, 0.6], np.float32), TimbreEmbedder(), AppConfig())
        self.assertEqual(order[0], 1)
        self.assertEqual(order[-1], 2)  # a failed render sinks to the bottom


if __name__ == "__main__":
    unittest.main()
