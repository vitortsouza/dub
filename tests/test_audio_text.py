"""Testes de segmentacao de falas e envelope de mixagem."""

from __future__ import annotations

import unittest

import numpy as np

from dubkit.audio import _build_gain_envelope, _srt_time, _speech_intervals
from dubkit.transcribe import build_lines
from dubkit.tts import trim_silence


def words(*items):
    return [{"w": w, "s": s, "e": e} for w, s, e in items]


class BuildLinesTest(unittest.TestCase):
    def test_sentence_split(self):
        ws = words(("Hello", 0.0, 0.4), ("world", 0.4, 0.8), (".", 0.8, 0.85),
                   ("Another", 1.5, 2.0), ("one", 2.0, 2.4), ("!", 2.4, 2.45))
        lines = build_lines(ws)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["text"], "Hello world.")
        self.assertEqual(lines[1]["start"], 1.5)
        self.assertEqual([ln["index"] for ln in lines], [1, 2])

    def test_merges_close_lines(self):
        ws = words(("One", 0.0, 0.3), (".", 0.3, 0.35), ("Two", 0.45, 0.9), (".", 0.9, 0.95))
        lines = build_lines(ws)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["text"], "One. Two.")

    def test_respects_max_words(self):
        ws = words(*[(f"w{i}", i * 0.2, i * 0.2 + 0.15) for i in range(40)])
        lines = build_lines(ws, max_words=10)
        self.assertGreater(len(lines), 1)
        self.assertTrue(all(len(ln["text"].split()) <= 10 for ln in lines))


class MixEnvelopeTest(unittest.TestCase):
    def test_intervals_and_envelope(self):
        lines = [
            {"start": 1.0, "end": 2.0, "tts_dur": 1.0, "fit_speed": 1.0},
            {"start": 2.1, "end": 3.0, "tts_dur": 1.0, "fit_speed": 1.0},
        ]
        intervals = _speech_intervals(lines, 6.0, 0.280)
        self.assertEqual(len(intervals), 1)  # pausa curta fundida
        times, gains = _build_gain_envelope(
            lines, 6.0, low=0.5, high=1.0, attack_ms=50, release_ms=100, min_gap_ms=280)
        self.assertEqual(len(gains), len(times))
        self.assertAlmostEqual(float(gains[0]), 1.0, places=2)
        self.assertAlmostEqual(float(gains[int(1.5 * 100)]), 0.5, delta=0.06)
        self.assertAlmostEqual(float(gains[-1]), 1.0, delta=0.05)
        self.assertTrue(np.all(gains >= 0.5 - 1e-6) and np.all(gains <= 1.0 + 1e-6))

    def test_srt_time(self):
        self.assertEqual(_srt_time(3661.5), "01:01:01,500")
        self.assertEqual(_srt_time(-2), "00:00:00,000")


class TrimSilenceTest(unittest.TestCase):
    def test_keeps_signal(self):
        sr = 48000
        arr = np.zeros((sr, 2), dtype=np.float32)
        arr[sr // 2:sr // 2 + sr // 4] = 0.2
        out = trim_silence(arr)
        self.assertGreater(out.shape[0], 0)
        self.assertLess(out.shape[0], arr.shape[0])

    def test_empty(self):
        arr = np.zeros((0, 2), dtype=np.float32)
        self.assertEqual(trim_silence(arr).shape[0], 0)


if __name__ == "__main__":
    unittest.main()
