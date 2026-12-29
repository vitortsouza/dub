"""Legenda SRT fornecida pelo usuario: parser, sincronia automatica e idioma.

O alinhamento estima uma transformacao global `video = escala * srt + offset`
comparando os tempos das falas do SRT com a atividade de voz (Silero VAD) do
audio do video, via correlacao cruzada por FFT. Serve para SRTs atrasados ou
adiantados e para versoes com intro/creditos de duracao diferente.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import gender
from .utils import (PipelineError, ffprobe_duration, load_json, log as _log,
                    save_json)

HOP_S = 0.02             # grade de analise do VAD/cues (50 Hz)
MIN_MEDIA_FOR_SCALE = 180.0
SCALE_MIN, SCALE_MAX, SCALE_STEP = 0.94, 1.06, 0.002
FINE_STEP = 0.00025
MIN_SYNC_SCORE = 0.15

_TIME_RE = r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
_TIMING_RE = re.compile(_TIME_RE + r"\s*-->\s*" + _TIME_RE)

_EN_WORDS = {
    "the", "you", "to", "and", "a", "of", "it", "that", "in", "is", "this",
    "what", "for", "i", "not", "on", "with", "he", "she", "they", "we", "me",
    "my", "your", "have", "do", "don't", "it's", "i'm", "you're", "gonna",
    "yeah", "no", "know", "like", "just", "got", "can", "are", "was", "were",
    "be", "at", "all", "so", "but", "has", "had", "will", "would", "could",
    "should", "there", "here", "from", "about", "out", "up", "down", "one",
    "think", "want", "right", "well", "man", "him", "her", "his", "our",
    "they're", "we're", "did", "does", "how", "why", "who", "when", "where",
    "get", "gonna", "wanna", "gotta", "isn't", "don't", "didn't", "can't",
    "won't", "that's", "what's", "there's", "let's", "i'll", "you'll",
}
_PT_WORDS = {
    "que", "voce", "nao", "para", "com", "uma", "um", "os", "as", "do", "da",
    "dos", "das", "no", "na", "nos", "nas", "se", "por", "mais", "como",
    "mas", "foi", "ser", "esta", "isso", "ele", "ela", "eu", "meu", "minha",
    "muito", "bem", "tambem", "ja", "so", "aqui", "entao", "porque", "quando",
    "onde", "quem", "tudo", "nada", "sim", "pra", "pro", "acho", "cara",
    "coisa", "fazer", "vai", "tem", "e", "ta", "tava", "voce", "voces", "nos",
    "dele", "dela", "esse", "essa", "este", "esta", "aquilo", "isso", "sao",
    "estao", "era", "vou", "vamos", "pode", "quer", "quero", "sabe", "sei",
    "ele", "ela", "eles", "elas", "me", "te", "lhe", "nos", "voces", "seu",
    "sua", "seus", "suas", "obrigado", "obrigada", "oi", "ola", "tchau",
}
_PT_DIACRITICS = set("ãõçáéíóúâêôàÃÕÇÁÉÍÓÚÂÊÔÀ")
_STOP_TEXT_RE = re.compile(r"\[[^\]]*\]|\{[^}]*\}|<[^>]+>")
_ALNUM_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+(?:'[A-Za-zÀ-ÿ]+)?")


def _parse_time(h: str, m: str, s: str, frac: str) -> float:
    if len(frac) == 1:
        frac = frac + "00"
    elif len(frac) == 2:
        frac = frac + "0"
    return int(h) * 3600 + int(m) * 60 + int(s) + int(frac[:3]) / 1000.0


def _clean_cue_text(raw: str) -> str:
    """Remove tags de formatacao, locutores entre colchetes e marcas de som."""
    text = _STOP_TEXT_RE.sub(" ", raw)
    text = text.replace("♪", " ").replace("♫", " ")
    parts: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^[-–—]+\s*", "", line)
        line = re.sub(r"\s+[-–—]+$", "", line)
        if line:
            parts.append(line)
    out = re.sub(r"\s+", " ", " ".join(parts)).strip()
    out = re.sub(r"\s+([,.;:!?…])", r"\1", out)
    if not _ALNUM_RE.search(out):
        return ""
    return out


def read_text_auto(path: str | Path) -> str:
    """Le texto tentando UTF-8 (com/sem BOM) e caindo para cp1252/latin-1."""
    data = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def parse_srt(path: str | Path) -> list[dict]:
    """Le um SRT e devolve falas dublaveis com tempos em segundos."""
    raw = read_text_auto(path)
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", raw.strip())
    cues: list[dict] = []
    for block in blocks:
        rows = block.split("\n")
        timing_pos = next((i for i, row in enumerate(rows) if "-->" in row), None)
        if timing_pos is None:
            continue
        match = _TIMING_RE.search(rows[timing_pos])
        if not match:
            continue
        start = _parse_time(*match.groups()[:4])
        end = _parse_time(*match.groups()[4:])
        text = _clean_cue_text("\n".join(rows[timing_pos + 1:]))
        if not text:
            continue
        end = max(end, start + 0.05)
        cues.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    cues.sort(key=lambda c: (c["start"], c["end"]))
    for idx, cue in enumerate(cues, start=1):
        cue["index"] = idx
        cue["translated"] = ""
    return cues


def detect_language(lines: list[dict]) -> str:
    """Heuristica simples: 'pt' se o texto parecer portugues, senao 'en'."""
    en = pt = diacritics = 0
    for ln in lines:
        text = ln.get("text") or ""
        diacritics += sum(1 for ch in text if ch in _PT_DIACRITICS)
        for word in _WORD_RE.findall(text.lower()):
            if word in _PT_WORDS:
                pt += 1
            if word in _EN_WORDS:
                en += 1
    pt_score = pt * 2 + diacritics
    en_score = en * 2
    if pt_score == 0 and en_score == 0:
        return "en"
    return "pt" if pt_score > en_score else "en"


def _file_fingerprint(path: Path) -> dict:
    stat = path.stat()
    digest = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return {"path": str(path), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "sha1": digest.hexdigest()}


def _rasterize_cues(lines: list[dict], scale: float, min_frames: int) -> np.ndarray:
    end_srt = max(float(ln["end"]) for ln in lines)
    n = max(min_frames, int(math.ceil(end_srt * scale / HOP_S)) + 1)
    mask = np.zeros(n, dtype=np.float32)
    for ln in lines:
        start = max(0.0, float(ln["start"]) * scale)
        end = max(start + 0.02, float(ln["end"]) * scale)
        i0 = max(0, int(round(start / HOP_S)))
        i1 = min(n, int(round(end / HOP_S)))
        if i1 > i0:
            mask[i0:i1] = 1.0
    return mask


def _best_shift(cue_mask: np.ndarray, speech_mask: np.ndarray) -> tuple[float, int]:
    """Retorna (score, lag em frames) maximizando overlap cue x fala."""
    m, n = cue_mask.size, speech_mask.size
    size = 1 << int(math.ceil(math.log2(max(2, m + n - 1))))
    cue_fft = np.fft.rfft(cue_mask, size)
    speech_fft = np.fft.rfft(speech_mask, size)
    corr = np.fft.irfft(speech_fft * np.conj(cue_fft), size)
    lags = np.arange(size)
    lags = np.where(lags > size // 2, lags - size, lags)
    valid = (lags >= -(m - 1)) & (lags <= n - 1)
    valid_lags = lags[valid]
    values = corr[valid]
    pos = int(np.argmax(values))
    total = float(cue_mask.sum())
    if total <= 0:
        return 0.0, 0
    return float(values[pos] / total), int(valid_lags[pos])


def _energy_speech_mask(audio: np.ndarray, sr: int, n: int) -> np.ndarray:
    """Fallback simples de atividade de fala por energia (RMS) quando o VAD falha."""
    frame = max(1, int(HOP_S * sr))
    mask = np.zeros(n, dtype=np.float32)
    usable = (audio.size // frame) * frame
    if usable <= 0:
        return mask
    frames = audio[:usable].reshape(-1, frame).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    if rms.size == 0:
        return mask
    threshold = max(0.004, float(np.percentile(rms, 95)) * 0.12)
    active = rms >= threshold
    # fecha buracos curtos (< 300 ms) para nao fragmentar frases
    gap = max(1, int(0.30 / HOP_S))
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return mask
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap:
            active[a:b] = True
    mask[:active.size] = active.astype(np.float32)
    return mask


def _build_speech_mask(media_path: str | Path,
                       log: Callable[[str], None] = _log) -> tuple[np.ndarray, float]:
    """Decodifica o video em 16 kHz mono e roda Silero VAD (faster-whisper)."""
    audio = gender.decode_mono(media_path)
    duration = audio.size / float(gender.SR)
    n = max(1, int(math.ceil(duration / HOP_S)))
    mask = np.zeros(n, dtype=np.float32)
    if duration <= 0:
        return mask, 0.0
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        chunks = get_speech_timestamps(
            audio,
            vad_options=VadOptions(threshold=0.5, min_silence_duration_ms=500, speech_pad_ms=30),
            sampling_rate=gender.SR,
        )
    except Exception as exc:  # noqa: BLE001 - VAD indisponivel: usa energia
        log(f"SRT sync: VAD indisponivel ({str(exc)[:160]}); usando detector de energia simples.")
        return _energy_speech_mask(audio, gender.SR, n), duration
    frame = HOP_S * gender.SR
    for ch in chunks:
        i0 = max(0, int(round(ch["start"] / frame)))
        i1 = min(n, int(round(ch["end"] / frame)))
        if i1 > i0:
            mask[i0:i1] = 1.0
    return mask, duration


def estimate_sync(lines: list[dict], media_path: str | Path, *, log: Callable[[str], None] = _log,
                  cache_path: Path | None = None, cache_video: str | Path | None = None,
                  cache_srt: str | Path | None = None) -> dict:
    """Estima escala/offset que alinham tempos do SRT ao video (video = escala*srt + offset)."""
    meta = None
    if cache_path and cache_srt and cache_video:
        meta = {"srt": _file_fingerprint(Path(cache_srt)),
                "video": _file_fingerprint(Path(cache_video))}
        cached = load_json(Path(cache_path))
        if isinstance(cached, dict) and cached.get("meta") == meta and isinstance(cached.get("sync"), dict):
            info = cached["sync"]
            log(f"SRT sync: reaproveitando ajuste em cache (escala {info['scale']:.5f}, "
                f"offset {info['offset']:+.2f}s, aderencia {info['score']:.1%}).")
            return info

    speech_mask, duration = _build_speech_mask(media_path, log=log)
    if not np.any(speech_mask):
        info = {"scale": 1.0, "offset": 0.0, "score": 0.0, "baseline": 0.0,
                "duration": duration, "adjusted": False}
        log("SRT sync: VAD nao detectou fala no video; mantendo tempos originais do SRT.")
        return info

    base_mask = _rasterize_cues(lines, 1.0, speech_mask.size)
    base_score, base_lag = _best_shift(base_mask, speech_mask)

    def eval_scale(scale: float) -> tuple[float, int]:
        return _best_shift(_rasterize_cues(lines, scale, speech_mask.size), speech_mask)

    if duration >= MIN_MEDIA_FOR_SCALE:
        scales = np.arange(SCALE_MIN, SCALE_MAX + SCALE_STEP / 2, SCALE_STEP)
        scored = [(eval_scale(float(sc))[0], float(sc)) for sc in scales]
        best_coarse_score, best_coarse_scale = max(scored)
        fine = np.arange(max(SCALE_MIN, best_coarse_scale - SCALE_STEP),
                         min(SCALE_MAX, best_coarse_scale + SCALE_STEP) + FINE_STEP / 2,
                         FINE_STEP)
        fine_scored = [(eval_scale(float(sc))[0], float(sc)) for sc in fine]
        best_score, best_scale = max(fine_scored)
    else:
        best_score, best_scale = eval_scale(1.0)

    _, best_lag = eval_scale(best_scale)
    offset = best_lag * HOP_S
    scale = best_scale
    # Baseline "sem ajuste" = tempos originais em offset zero.
    zero_mask = _rasterize_cues(lines, 1.0, speech_mask.size)
    n_common = min(zero_mask.size, speech_mask.size)
    overlap0 = float(np.dot(zero_mask[:n_common], speech_mask[:n_common]))
    no_adjust_score = overlap0 / max(1e-9, float(zero_mask.sum()))

    if best_score < MIN_SYNC_SCORE:
        log(f"SRT sync: confianca baixa (aderencia {best_score:.1%}); mantendo tempos originais do SRT.")
        info = {"scale": 1.0, "offset": 0.0, "score": best_score,
                "baseline": no_adjust_score, "duration": duration, "adjusted": False}
    else:
        snap = abs(scale - 1.0) <= 0.0005 and abs(offset) <= 0.05
        if snap:
            scale, offset = 1.0, 0.0
        info = {"scale": round(scale, 5), "offset": round(offset, 3),
                "score": round(best_score, 4), "baseline": round(no_adjust_score, 4),
                "duration": round(duration, 2), "adjusted": bool(not snap)}
        if snap:
            log(f"SRT sync: SRT ja esta alinhado (aderencia {no_adjust_score:.1%}; "
                f"melhor ajuste seria escala {best_scale:.5f}, offset {best_lag * HOP_S:+.2f}s).")
        else:
            log(f"SRT sync: ajuste estimado video = {scale:.5f}*srt {offset:+.2f}s "
                f"(aderencia {best_score:.1%}; sem ajuste {no_adjust_score:.1%}).")

    if cache_path and meta is not None:
        save_json(Path(cache_path), {"meta": meta, "sync": info})
    return info


def _merge_close(lines: list[dict], min_window: float = 0.40, max_span: float = 12.0) -> list[dict]:
    merged: list[dict] = []
    for ln in sorted(lines, key=lambda x: (x["start"], x["end"])):
        if merged:
            cur = merged[-1]
            if (ln["start"] - cur["start"] < min_window
                    and ln["end"] - cur["start"] <= max_span):
                cur["text"] = (cur["text"].rstrip() + " " + ln["text"].lstrip()).strip()
                cur["end"] = max(cur["end"], ln["end"])
                continue
        merged.append(dict(ln))
    for idx, ln in enumerate(merged, start=1):
        ln["index"] = idx
    return merged


def prepare_lines(srt_path: str | Path, *, video_path: str | Path, total_clip: float,
                  clip_range: tuple[float, float] | None = None,
                  cache_path: Path | None = None,
                  srt_lang: str | None = None,
                  log: Callable[[str], None] = _log) -> tuple[list[dict], str, dict]:
    """Parseia o SRT, sincroniza com o video, recorta para o trecho e detecta idioma."""
    srt_path = Path(srt_path)
    cues = parse_srt(srt_path)
    if not cues:
        raise PipelineError(f"Nenhuma fala dublavel encontrada no SRT: {srt_path}")

    full_duration = ffprobe_duration(video_path)
    info = estimate_sync(cues, video_path, log=log, cache_path=cache_path,
                         cache_video=video_path, cache_srt=srt_path)
    scale = float(info.get("scale", 1.0))
    offset = float(info.get("offset", 0.0))

    mapped: list[dict] = []
    start_clip = clip_range[0] if clip_range else 0.0
    limit = total_clip - (0.8 if clip_range else 0.2)
    for ln in cues:
        start = scale * float(ln["start"]) + offset - start_clip
        end = scale * float(ln["end"]) + offset - start_clip
        if start >= limit or end <= 0.0:
            continue
        start = max(0.0, start)
        end = min(total_clip, end)
        if end - start < 0.12:
            continue
        mapped.append({"start": round(start, 3), "end": round(max(end, start + 0.05), 3),
                       "text": ln["text"], "translated": ""})

    if not mapped:
        raise PipelineError(
            f"SRT sem falas dentro do trecho processado ({total_clip:.1f}s apos alinhamento): {srt_path.name}")
    lines = _merge_close(mapped)

    if srt_lang in ("pt", "en"):
        lang = srt_lang
        log(f"SRT: {len(lines)} falas no trecho; idioma forcado: {lang} (--srt-lang).")
    else:
        lang = detect_language(lines)
    if lang == "pt":
        for ln in lines:
            ln["translated"] = ln["text"]
            ln["translation_source"] = "srt"
        log(f"SRT: {len(lines)} falas no trecho; idioma {'forcado' if srt_lang else 'detectado'} pt-BR (texto usado como traducao).")
    else:
        log(f"SRT: {len(lines)} falas no trecho; idioma {'forcado' if srt_lang else 'detectado'} ingles (sera traduzido para pt-BR).")
    log(f"SRT: tempo no video = {scale:.5f} * tempo_srt {offset:+.2f}s "
        f"(duracao do video {full_duration:.1f}s).")
    return lines, lang, info


__all__ = ["parse_srt", "detect_language", "estimate_sync", "prepare_lines"]
