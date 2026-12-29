"""Transcricao (faster-whisper) e segmentacao em frases dublaveis."""

from __future__ import annotations

import re
from typing import Callable

from .types import Line
from .utils import PipelineError

SENT_END = re.compile(r"[.!?…]+[\"')\]]*$")
CLAUSE_END = re.compile(r"[,;:]+[\"')\]]*$")
ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vs.", "etc.",
                 "e.g.", "i.e.", "u.s.", "u.k.", "no.", "ok."}
FIX_SPACE = re.compile(r"\s+([,.;:!?…])")


def _is_sentence_end(word: str) -> bool:
    w = word.strip()
    if not SENT_END.search(w):
        return False
    low = w.lower().rstrip("\"')]")
    if low in ABBREVIATIONS:
        return False
    return True


def _join_words(words: list[dict]) -> str:
    text = " ".join(w["w"].strip() for w in words if w["w"].strip())
    return FIX_SPACE.sub(r"\1", re.sub(r"\s+", " ", text)).strip()


def _make_line(words: list[dict], index: int) -> Line:
    start = max(0.0, float(words[0]["s"]))
    end = max(start + 0.05, float(words[-1]["e"]))
    return {
        "index": index,
        "start": round(start, 3),
        "end": round(end, 3),
        "text": _join_words(words),
        "translated": "",
    }


def build_lines(words: list[dict], max_dur: float = 9.0,
                max_words: int = 26, pause: float = 0.85) -> list[Line]:
    """Agrupa palavras com timestamps em frases curtas para dublagem."""
    clean = []
    for w in sorted(words, key=lambda x: (x["s"], x["e"])):
        text = (w.get("w") or "").strip()
        if not text:
            continue
        s = max(0.0, float(w["s"]))
        e = max(s + 0.02, float(w["e"]))
        clean.append({"w": text, "s": s, "e": e})

    lines: list[dict] = []
    cur: list[dict] = []

    def flush() -> None:
        nonlocal cur
        if cur:
            lines.append(_make_line(cur, len(lines) + 1))
            cur = []

    for i, w in enumerate(clean):
        cur.append(w)
        nxt = clean[i + 1] if i + 1 < len(clean) else None
        dur = w["e"] - cur[0]["s"]
        gap = (nxt["s"] - w["e"]) if nxt else 999.0
        if nxt is None:
            flush()
            break

        sentence_end = _is_sentence_end(w["w"])
        too_long = dur >= max_dur or len(cur) >= max_words
        long_pause = gap >= pause and len(cur) >= 2

        if sentence_end and (len(cur) >= 2 or dur >= 0.45):
            flush()
        elif long_pause:
            flush()
        elif too_long:
            # Tenta quebrar na ultima virgula da frase para manter coesao.
            split_at = None
            if len(cur) >= 4:
                for j in range(len(cur) - 1, 1, -1):
                    if CLAUSE_END.search(cur[j - 1]["w"]):
                        split_at = j
                        break
            if split_at and split_at >= 2:
                head, cur = cur[:split_at], cur[split_at:]
                lines.append(_make_line(head, len(lines) + 1))
            else:
                flush()
    flush()

    # Falas que comecam menos de 0,5 s depois da anterior nao tem janela viavel
    # para TTS; funde com a seguinte (mantendo inicio original da primeira).
    merged: list[dict] = []
    i = 0
    while i < len(lines):
        cur = dict(lines[i])
        while i + 1 < len(lines):
            window = lines[i + 1]["start"] - cur["start"]
            span = lines[i + 1]["end"] - cur["start"]
            if window < 0.5 and span <= max_dur * 1.15:
                cur["text"] = (cur["text"] + " " + lines[i + 1]["text"]).strip()
                cur["end"] = lines[i + 1]["end"]
                i += 1
            else:
                break
        merged.append(cur)
        i += 1
    for idx, ln in enumerate(merged, start=1):
        ln["index"] = idx
    return merged


def _resolve_options(model_name: str, requested: str) -> list[tuple[str, str]]:
    options: list[tuple[str, str]] = []
    if requested in ("auto", "cuda"):
        compute = "int8_float16" if any(k in model_name.lower() for k in ("large", "turbo", "medium")) else "float16"
        options.append(("cuda", compute))
    if requested in ("auto", "cpu"):
        options.append(("cpu", "int8"))
    if not options:
        raise PipelineError(f"Device invalido: {requested!r} (use auto, cuda ou cpu)")
    return options


def transcribe(audio_path: str, model_name: str = "large-v3-turbo",
               language: str | None = "en", device: str = "auto",
               log: Callable[[str], None] = print) -> list[Line]:
    """Transcreve o audio e devolve linhas {index,start,end,text,translated}."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise PipelineError(
            "faster-whisper nao instalado. Rode: .venv/bin/python -m pip install -r requirements.txt"
        ) from exc

    last_error: Exception | None = None
    for dev, compute in _resolve_options(model_name, device):
        try:
            log(f"Whisper: carregando modelo '{model_name}' em {dev} ({compute})...")
            whisper = WhisperModel(model_name, device=dev, compute_type=compute)
            segments, info = whisper.transcribe(
                audio_path,
                language=language or None,
                beam_size=5,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                condition_on_previous_text=True,
            )
            words: list[dict] = []
            for seg in segments:
                for w in seg.words or []:
                    if w.word and w.word.strip():
                        words.append({"w": w.word, "s": float(w.start), "e": float(w.end)})
            if not words:
                raise PipelineError("Whisper nao reconheceu nenhuma fala no audio.")
            lines = build_lines(words)
            log(f"Whisper: {len(lines)} falas segmentadas (idioma detectado: {info.language}, {dev}).")
            return lines
        except PipelineError:
            raise
        except Exception as exc:  # noqa: BLE001 - tenta fallback CPU
            last_error = exc
            log(f"Whisper em {dev} falhou: {str(exc).splitlines()[-1][:300]}")
    raise PipelineError(f"Whisper falhou em todos os devices: {last_error}")
