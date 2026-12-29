"""Testes unitarios da decisao de conversao de midia."""

from __future__ import annotations

import unittest

from dubkit.media import MediaInfo, decide_strategy


def info(**kwargs) -> MediaInfo:
    base = dict(
        path="x", format_name="matroska,webm", video_codec="h264", video_index=0,
        pix_fmt="yuv420p", audio_codec="aac", audio_index=1, duration=10.0,
        has_video=True, has_audio=True,
    )
    base.update(kwargs)
    return MediaInfo(**base)


class DecideStrategyTest(unittest.TestCase):
    def test_mp4_h264_passthrough(self):
        self.assertEqual(decide_strategy(info(format_name="mov,mp4,m4a,3gp,3g2,mj2")), "passthrough")

    def test_mov_h264_passthrough(self):
        self.assertEqual(decide_strategy(info(format_name="mov,mp4")), "passthrough")

    def test_mkv_h264_remux(self):
        self.assertEqual(decide_strategy(info(format_name="matroska,webm")), "remux")

    def test_webm_vp9_transcode(self):
        self.assertEqual(decide_strategy(info(format_name="matroska,webm", video_codec="vp9")), "transcode")

    def test_ts_mpeg2_transcode(self):
        self.assertEqual(decide_strategy(info(format_name="mpegts", video_codec="mpeg2video")), "transcode")

    def test_avi_mpeg4_remux(self):
        self.assertEqual(decide_strategy(info(format_name="avi", video_codec="mpeg4")), "remux")

    def test_10bit_hevc_transcode(self):
        self.assertEqual(decide_strategy(info(format_name="mov,mp4", video_codec="hevc", pix_fmt="yuv420p10le")), "transcode")

    def test_audio_only_reject(self):
        self.assertEqual(decide_strategy(info(format_name="mp3", video_codec=None, has_video=False)), "reject")


if __name__ == "__main__":
    unittest.main()
