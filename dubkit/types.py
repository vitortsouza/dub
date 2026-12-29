"""Esquema das falas compartilhadas entre as etapas do pipeline."""

from __future__ import annotations

from typing import TypedDict


class Line(TypedDict, total=False):
    index: int
    start: float
    end: float
    text: str
    translated: str
    translation_source: str
    text_fit: str
    gender: str | None
    f0_median: float | None
    voice: str
    tts_window: float
    tts_text: str
    tts_rate: int
    tts_mp3: str
    tts_dur: float
    fit_speed: float
    tts_warn: bool


__all__ = ["Line"]
