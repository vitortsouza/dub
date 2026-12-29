"""Testes de utilitarios (clip, caminhos, SRT)."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dubkit.audio import write_srt
import os
from unittest import mock

from dubkit.utils import PipelineError, clean_env, parse_clip, slugify, to_wsl_path


class ParseClipTest(unittest.TestCase):
    def test_valid_formats(self):
        self.assertEqual(parse_clip("0-90"), (0.0, 90.0))
        self.assertEqual(parse_clip("0:30-2:00"), (30.0, 120.0))
        self.assertEqual(parse_clip("1:00:00-1:00:30"), (3600.0, 3630.0))

    def test_invalid_raises_pipeline_error(self):
        for spec in ("abc-def", "10", "5-2", "-1-5", "0", "1:2:3:4-5", "0-abc"):
            with self.assertRaises(PipelineError, msg=spec):
                parse_clip(spec)


class PathTest(unittest.TestCase):
    def test_windows_to_wsl(self):
        self.assertEqual(to_wsl_path("C:\\Users\\vitor\\a.mp4"), "/mnt/c/Users/vitor/a.mp4")

    def test_slugify(self):
        self.assertEqual(slugify("It's Always Sunny (S17E03)"), "It_s_Always_Sunny_S17E03")
        self.assertEqual(slugify("???"), "video")


class CleanEnvTest(unittest.TestCase):
    def test_strips_secrets_and_cuda_libs(self):
        fake = {"PATH": "/bin", "GEMINI_API_KEY": "secret", "GOOGLE_API_KEY": "secret",
                "DUB_NVIDIA_LIBS": "/x/lib", "LD_LIBRARY_PATH": "/x/lib:/usr/lib"}
        with mock.patch.dict(os.environ, fake, clear=True):
            env = clean_env()
        self.assertNotIn("GEMINI_API_KEY", env)
        self.assertNotIn("GOOGLE_API_KEY", env)
        self.assertNotIn("DUB_NVIDIA_LIBS", env)
        self.assertEqual(env["LD_LIBRARY_PATH"], "/usr/lib")


class WriteSrtTest(unittest.TestCase):
    def test_numbering_has_no_gaps_and_no_overlap(self):
        lines = [
            {"start": 0.0, "end": 1.0, "text": "one", "translated": "one"},
            {"start": 1.1, "end": 2.0, "text": "", "translated": ""},
            {"start": 2.05, "end": 3.0, "text": "three", "translated": "three"},
        ]
        with TemporaryDirectory() as tmp:
            out = write_srt(lines, Path(tmp) / "a.srt")
            content = out.read_text(encoding="utf-8")
        self.assertIn("\n1\n", "\n" + content)
        self.assertIn("\n2\n", "\n" + content)
        self.assertNotIn("\n3\n", "\n" + content)
        # sem fala vazia: primeiro cue termina em 1.0s e o segundo comeca em 2.05s
        self.assertIn("1\n00:00:00,000 --> 00:00:01,000", content)
        self.assertIn("2\n00:00:02,050 --> 00:00:03,000", content)


if __name__ == "__main__":
    unittest.main()
