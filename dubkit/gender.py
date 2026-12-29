"""Deteccao de genero por pitch (F0) no stem vocal do Demucs.

Usa o algoritmo de pitch do Praat (parselmouth, mais estavel) quando instalado,
com fallback para YIN proprio em numpy. O limiar default (220 Hz) favorece o
masculino para vozes masculinas nao graves; casos incertos caem no masculino.
Voices with F0 < 165 Hz tend to be classified as male regardless of threshold.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from .config import DEFAULT_GENDER_THRESHOLD
from .utils import PipelineError, clean_env, log as _log

try:
    import parselmouth
except Exception:  # noqa: BLE001
    parselmouth = None

SR = 16000
FRAME = 640          # 40 ms
HOP = 160            # 10 ms
FMIN = 70.0
FMAX = 350.0
YIN_THRESHOLD = 0.28
MIN_RMS = 0.006
MIN_VOICED_FRAMES = 8


def decode_mono(path: str | Path, sr: int = SR) -> np.ndarray:
    """Decodifica qualquer audio para float32 mono em `sr` via ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
        "-ar", str(sr), "-f", "f32le", "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=clean_env(), timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"ffmpeg excedeu 300s decodificando {path}") from exc
    if proc.returncode != 0:
        raise PipelineError(f"ffmpeg falhou decodificando {path}: "
                            f"{proc.stderr.decode('utf-8', 'replace')[-400:]}")
    if len(proc.stdout) < 4:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)


def _estimate_f0_praat(samples: np.ndarray, sr: int) -> tuple[float | None, int]:
    """Pitch via Praat (parselmouth); devolve (mediana F0 em Hz, quadros voiced)."""
    if samples.size < int(sr * 0.08):
        return None, 0
    snd = parselmouth.Sound(samples.astype(np.float64), sampling_frequency=float(sr))
    pitch = snd.to_pitch_ac(
        time_step=0.01, pitch_floor=FMIN, pitch_ceiling=FMAX, very_accurate=True,
        silence_threshold=0.03, octave_jump_cost=0.35, voiced_unvoiced_cost=0.14,
    )
    freqs = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    freqs = freqs[freqs > 0]
    if freqs.size < MIN_VOICED_FRAMES:
        return None, int(freqs.size)
    return float(np.median(freqs)), int(freqs.size)


def estimate_f0(samples: np.ndarray, sr: int = SR) -> tuple[float | None, int]:
    """Mede F0 no trecho (Praat se disponivel, senao YIN); (mediana Hz, voiced)."""
    if parselmouth is not None:
        return _estimate_f0_praat(samples, sr)
    return _estimate_f0_yin(samples, sr)


def _estimate_f0_yin(samples: np.ndarray, sr: int = SR) -> tuple[float | None, int]:
    """YIN vetorizado por quadros; devolve (mediana F0 em Hz, quadros voiced)."""
    if samples.size < FRAME:
        return None, 0
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP].copy()
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    if rms.size == 0:
        return None, 0
    floor = max(MIN_RMS, float(np.percentile(rms, 95)) * 0.08)
    keep = rms >= floor
    if not np.any(keep):
        return None, 0
    x = frames[keep].astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)

    max_tau = min(int(sr / FMIN), FRAME - 32)
    min_tau = max(2, int(sr / FMAX))
    win = FRAME - max_tau
    nfft = 1 << int(np.ceil(np.log2(FRAME + win)))
    window = x[:, :win]
    spec_x = np.fft.rfft(x, n=nfft, axis=1)
    spec_w = np.fft.rfft(window, n=nfft, axis=1)
    corr = np.fft.irfft(spec_x * np.conj(spec_w), n=nfft, axis=1)[:, :max_tau + 1]

    sq = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x * x, axis=1)], axis=1)
    taus = np.arange(max_tau + 1)
    e_tau = sq[:, taus + win] - sq[:, taus]
    e0 = e_tau[:, 0:1]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * corr)
    diff[:, 0] = 0.0
    cum = np.cumsum(diff[:, 1:], axis=1)
    cmnd = np.ones_like(diff)
    cmnd[:, 1:] = diff[:, 1:] * taus[1:] / np.maximum(cum, 1e-9)

    f0s: list[float] = []
    for row in cmnd:
        seg = row[min_tau:max_tau + 1]
        hits = np.flatnonzero(seg < YIN_THRESHOLD)
        if hits.size == 0:
            continue
        tau = int(hits[0] + min_tau)
        # preferir o minimo local da vizinhanca imediata
        while tau + 1 <= max_tau and row[tau + 1] < row[tau]:
            tau += 1
        if 1 <= tau < max_tau:
            left, center, right = row[tau - 1], row[tau], row[tau + 1]
            denom = left - 2.0 * center + right
            if abs(denom) > 1e-12:
                tau_f = tau + 0.5 * (left - right) / denom
            else:
                tau_f = float(tau)
        else:
            tau_f = float(tau)
        if tau_f <= 0:
            continue
        f0 = sr / tau_f
        if FMIN <= f0 <= FMAX:
            f0s.append(float(f0))
    if len(f0s) < MIN_VOICED_FRAMES:
        return None, len(f0s)
    return float(np.median(f0s)), len(f0s)


def detect_genders(lines: list[dict], vocals_wav: str | Path, *,
                   threshold: float = DEFAULT_GENDER_THRESHOLD,
                   log: Callable[[str], None] = _log) -> dict:
    """Mede F0 de cada fala no stem vocal e grava line['gender']/['f0_median']."""
    samples = decode_mono(vocals_wav)
    duration = samples.size / SR
    if duration <= 0:
        raise PipelineError("stem vocal vazio para deteccao de genero")

    for ln in lines:
        start = max(0.0, float(ln["start"]) - 0.02)
        end = min(duration, float(ln["end"]) + 0.02)
        if end - start < 0.15:
            ln["f0_median"] = None
            ln["gender"] = None
            continue
        chunk = samples[int(start * SR):int(end * SR)]
        f0, voiced = estimate_f0(chunk)
        ln["f0_median"] = round(f0, 1) if f0 is not None else None
        ln["gender"] = None if f0 is None else ("female" if f0 >= threshold else "male")

    # Falas sem pitch confiavel herdam o vizinho conhecido (turno continuo).
    for i, ln in enumerate(lines):
        if ln.get("gender"):
            continue
        prev = next((lines[j]["gender"] for j in range(i - 1, -1, -1) if lines[j].get("gender")), None)
        nxt = next((lines[j]["gender"] for j in range(i + 1, len(lines)) if lines[j].get("gender")), None)
        ln["gender"] = prev if (prev and (prev == nxt or not nxt)) else (nxt or "male")

    female = sum(1 for ln in lines if ln["gender"] == "female")
    male = len(lines) - female
    f_fem = [ln["f0_median"] for ln in lines if ln["gender"] == "female" and ln.get("f0_median")]
    f_mal = [ln["f0_median"] for ln in lines if ln["gender"] == "male" and ln.get("f0_median")]
    extra = ""
    if f_fem:
        extra += f"; F0 mediana fem {np.median(f_fem):.0f} Hz"
    if f_mal:
        extra += f"; masc {np.median(f_mal):.0f} Hz"
    engine = "Praat" if parselmouth is not None else "YIN"
    log(f"Genero ({engine}): {female} falas femininas, {male} masculinas "
        f"(limiar {threshold:.0f} Hz{extra}).")
    return {"female": female, "male": male}


__all__ = ["detect_genders", "estimate_f0", "decode_mono"]
