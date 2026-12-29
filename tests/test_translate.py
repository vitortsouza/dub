"""Testes do guard de traducao completa."""

from __future__ import annotations

import unittest
from unittest import mock

from dubkit import translate
from dubkit.utils import PipelineError


def make_lines(n=3):
    return [{"index": i, "text": f"line {i}", "translated": ""} for i in range(1, n + 1)]


class TranslateGuardTest(unittest.TestCase):
    def setUp(self):
        self.sleep = mock.patch.object(translate.time, "sleep", lambda *_: None)
        self.sleep.start()

    def tearDown(self):
        self.sleep.stop()

    def test_gemini_failure_falls_back_to_google(self):
        def fake_google(lines, source, target, log):
            for ln in lines:
                ln["translated"] = "pt " + ln["text"]
                ln["translation_source"] = "google"
            return len(lines)

        with mock.patch.object(translate.GeminiClient, "generate_json", side_effect=RuntimeError("429")), \
                mock.patch.object(translate, "_google_translate_lines", side_effect=fake_google):
            lines = make_lines()
            translate.translate_lines(lines, gemini_key="k", log=lambda *_: None)
        self.assertTrue(all(ln["translated"] for ln in lines))
        self.assertEqual(sum(1 for ln in lines if ln.get("translation_source") == "google"), 3)

    def test_missing_translation_raises(self):
        with mock.patch.object(translate.GeminiClient, "generate_json", side_effect=RuntimeError("429")), \
                mock.patch.object(translate, "_google_translate_lines", return_value=0):
            lines = make_lines()
            with self.assertRaises(PipelineError):
                translate.translate_lines(lines, gemini_key="k", log=lambda *_: None)

    def test_allow_untranslated_keeps_original(self):
        with mock.patch.object(translate.GeminiClient, "generate_json", side_effect=RuntimeError("429")), \
                mock.patch.object(translate, "_google_translate_lines", return_value=0):
            lines = make_lines()
            translate.translate_lines(lines, gemini_key="k", allow_untranslated=True,
                                      log=lambda *_: None)
        self.assertTrue(all(not ln["translated"] for ln in lines))


if __name__ == "__main__":
    unittest.main()
