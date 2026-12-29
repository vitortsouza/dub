"""Testes de leitura de SRT e fallback de VAD."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dubkit.srt import _energy_speech_mask, detect_language, parse_srt, read_text_auto

SRT = "1\n00:00:01,000 --> 00:00:02,000\nOlá, tudo bem?\n\n2\n00:00:03,000 --> 00:00:04,500\nTchau!\n"


class SrtCharsetTest(unittest.TestCase):
    def test_utf8(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.srt"
            p.write_bytes(SRT.encode("utf-8-sig"))
            cues = parse_srt(p)
        self.assertEqual(cues[0]["text"], "Olá, tudo bem?")
        self.assertEqual(cues[1]["start"], 3.0)

    def test_cp1252_fallback(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "b.srt"
            p.write_bytes(SRT.encode("cp1252"))
            self.assertEqual(read_text_auto(p), SRT)
            self.assertEqual(parse_srt(p)[0]["text"], "Olá, tudo bem?")

    def test_detect_language(self):
        self.assertEqual(detect_language([{"text": "Olá, você não vai fazer isso?"}]), "pt")
        self.assertEqual(detect_language([{"text": "You don't know what you are doing"}]), "en")


class EnergyMaskTest(unittest.TestCase):
    def test_detects_loud_segment(self):
        sr = 16000
        audio = np.zeros(sr * 4, dtype=np.float32)
        audio[sr:2 * sr] = 0.2 * np.sin(np.linspace(0, 2000, sr)).astype(np.float32)
        mask = _energy_speech_mask(audio, sr, int(4 / 0.02) + 1)
        self.assertGreater(mask[sr // 320 + 2], 0)
        self.assertEqual(mask[0], 0)
        self.assertEqual(mask[-3], 0)


if __name__ == "__main__":
    unittest.main()
