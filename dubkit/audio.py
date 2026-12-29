"""Operacoes de audio/video: extracao, Demucs, mixagem, SRT e mux."""

from __future__ import annotations

import math
import shutil
import sys
import textwrap
import uuid
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from .config import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH
from .types import Line
from .utils import (PipelineError, env_float, ffprobe_duration, file_fingerprint,
                    load_json, log as _log, remove_quietly, run_cmd, run_checked,
                    save_json)


def make_clip(video: str | Path, start: float, end: float, out: str | Path,
              log: Callable[[str], None] = _log) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out.with_suffix(out.suffix + ".meta.json")
    meta = {"input": file_fingerprint(video), "start": round(float(start), 3),
            "end": round(float(end), 3), "version": 1}
    if (out.exists() and out.stat().st_size > 1000
            and load_json(meta_path) == meta):
        log(f"Recorte de teste: reutilizando {out.name} em cache.")
        return out
    log(f"Recorte de teste: {start:.1f}s -> {end:.1f}s em {out.name}...")
    run_checked([
        "ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        "-i", str(video), "-map", "0:v:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:a", "aac", "-b:a", "160k", "-ac", str(CHANNELS),
        "-movflags", "+faststart", str(out),
    ], what="recorte do video", timeout=1800)
    save_json(meta_path, meta)
    return out


def extract_audio(video: str | Path, out_wav: str | Path,
                  log: Callable[[str], None] = _log) -> Path:
    out = Path(out_wav)
    if out.exists() and out.stat().st_size > 1000:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    log("Extraindo audio original (48 kHz estereo)...")
    run_checked([
        "ffmpeg", "-y", "-v", "error", "-i", str(video), "-vn",
        "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out),
    ], what="extracao de audio", timeout=1800)
    return out


def separate_background(orig_audio: str | Path, work_dir: Path,
                        device: str = "auto", log: Callable[[str], None] = _log) -> Path | None:
    """Roda Demucs (htdemucs) e devolve o WAV no_vocals; None se falhar."""
    orig_audio = Path(orig_audio)
    out_dir = work_dir / "demucs"
    result = out_dir / "htdemucs" / orig_audio.stem / "no_vocals.wav"
    if result.exists() and result.stat().st_size > 1000:
        log("Demucs: reutilizando trilha separada em cache.")
        return result

    if shutil.which("ffmpeg") is None:
        log("Aviso: ffmpeg ausente; pulando Demucs.")
        return None

    if device == "cpu":
        attempts = ["cpu"]
    elif device == "cuda":
        attempts = ["cuda"]
    else:
        attempts = ["cuda", "cpu"]

    for dev in attempts:
        if result.parent.exists():
            shutil.rmtree(result.parent, ignore_errors=True)
        log(f"Demucs: separando voz/trilha com htdemucs em {dev} "
            f"(demora alguns minutos; o audio original continua intacto)...")
        cmd = [
            sys.executable, "-m", "demucs", "--two-stems", "vocals",
            "-n", "htdemucs", "-d", dev, "-o", str(out_dir), str(orig_audio),
        ]
        try:
            proc = run_cmd(cmd, timeout=env_float("DUB_DEMUCS_TIMEOUT", 7200))
        except PipelineError as exc:
            log(f"Demucs em {dev} falhou: {exc}")
            continue
        if proc.returncode == 0 and result.exists() and result.stat().st_size > 1000:
            log("Demucs: trilha sem voz gerada.")
            return result
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        log(f"Demucs em {dev} falhou: {' | '.join(tail)[-400:]}")
    log("Aviso: Demucs falhou; vou usar o audio original bem baixo como fundo.")
    return None


def _speech_intervals(lines: list[Line], total_dur: float, min_gap: float) -> list[tuple[float, float]]:
    """Intervalos de fala dublada (usa a duracao real do clipe, limitada pela proxima fala)."""
    ordered = sorted((ln for ln in lines if float(ln.get("start", 0)) < total_dur),
                     key=lambda l: float(l["start"]))
    raw: list[list[float]] = []
    for i, ln in enumerate(ordered):
        start = max(0.0, float(ln["start"]))
        nxt = float(ordered[i + 1]["start"]) if i + 1 < len(ordered) else total_dur
        if ln.get("tts_dur"):
            dur = float(ln["tts_dur"]) / max(1.0, float(ln.get("fit_speed") or 1.0))
        else:
            dur = float(ln.get("end", start + 1.0)) - start
        end = min(total_dur, start + max(0.05, dur), max(start + 0.05, nxt - 0.012))
        if end <= start:
            continue
        if raw and start - raw[-1][1] < min_gap:
            raw[-1][1] = max(raw[-1][1], end)
        else:
            raw.append([start, end])
    return [(a, b) for a, b in raw]


def _build_gain_envelope(lines: list[Line], total_dur: float, *, low: float, high: float,
                         attack_ms: float, release_ms: float, min_gap_ms: float,
                         ctrl_hz: float = 100.0) -> tuple[np.ndarray, np.ndarray]:
    """Curva de ganho (baixo durante fala, alto nas pausas) com ataque/release suaves."""
    n = max(2, int(math.ceil(total_dur * ctrl_hz)) + 1)
    active = np.zeros(n, dtype=bool)
    attack_s = max(0.0, attack_ms / 1000.0)
    release_s = max(0.0, release_ms / 1000.0)
    for start, end in _speech_intervals(lines, total_dur, min_gap_ms / 1000.0):
        i0 = max(0, int(math.floor((start - attack_s) * ctrl_hz)))
        i1 = min(n, int(math.ceil(end * ctrl_hz)) + 1)
        if i1 > i0:
            active[i0:i1] = True
    hop = 1.0 / ctrl_hz
    # Constante de tempo = tempo de subida/descida / 3 (~95% em 3 constantes).
    ka = 1.0 if attack_s <= 0 else 1.0 - math.exp(-hop / (attack_s / 3.0))
    kr = 1.0 if release_s <= 0 else 1.0 - math.exp(-hop / (release_s / 3.0))
    gains = np.empty(n, dtype=np.float32)
    cur = float(high)
    for i in range(n):
        target = low if active[i] else high
        k = ka if target < cur else kr
        cur += (target - cur) * k
        gains[i] = cur
    times = np.arange(n, dtype=np.float64) / ctrl_hz
    return times, gains


def _apply_gain_envelope(bg_wav: str | Path, out_wav: Path, lines: list[Line], *,
                         low: float, high: float, attack_ms: float, release_ms: float,
                         min_gap_ms: float = 280.0) -> Path:
    """Aplica a curva de ganho ao WAV de fundo, em blocos (economia de RAM)."""
    with wave.open(str(bg_wav), "rb") as src:
        nch, width, sr, nframes = src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getnframes()
        if width != 2:
            raise PipelineError(f"fundo em formato inesperado (sample width {width})")
        total_dur = nframes / float(sr)
        times, gains = _build_gain_envelope(
            lines, total_dur, low=low, high=high, attack_ms=attack_ms,
            release_ms=release_ms, min_gap_ms=min_gap_ms,
        )
        block = 500_000
        with wave.open(str(out_wav), "wb") as dst:
            dst.setnchannels(nch)
            dst.setsampwidth(width)
            dst.setframerate(sr)
            pos = 0
            while pos < nframes:
                count = min(block, nframes - pos)
                raw = src.readframes(count)
                arr = np.frombuffer(raw, dtype="<i2").reshape(-1, nch).astype(np.float32)
                t0 = (pos + np.arange(count, dtype=np.float64)) / float(sr)
                gain = np.interp(t0, times, gains).astype(np.float32)[:, None]
                out = np.clip(arr * gain, -32768.0, 32767.0).astype("<i2")
                dst.writeframes(out.tobytes())
                pos += count
    return out_wav


def mix_tracks(voice_wav: str | Path, bg_wav: str | Path | None, out_wav: str | Path,
               *, bg_volume: float = 0.55, duck: bool = True,
               lines: list[Line] | None = None, gap_volume: float | None = None,
               attack_ms: float = 150.0, release_ms: float = 350.0,
               min_gap_ms: float = 280.0, total_duration: float | None = None,
               log: Callable[[str], None] = _log) -> Path:
    """Mistura a voz dublada com o fundo.

    Se `lines` e `gap_volume` forem passados, o fundo fica em `bg_volume`
    durante as falas e sobe para `gap_volume` nas pausas (envelope explicito).
    Caso contrario, mantem o ducking antigo por sidechain.
    """
    out = Path(out_wav)
    log("Mixando voz dublada + fundo...")
    # Ancora a duracao final na do video para evitar drift do loudnorm/amix.
    anchor = ""
    if total_duration and total_duration > 0:
        anchor = f",apad=whole_dur={total_duration:.3f},atrim=end={total_duration:.3f}"
    if bg_wav:
        bg_input = Path(bg_wav)
        if lines is not None and gap_volume is not None:
            log(f"Mixagem: fundo {bg_volume:.2f} durante a dublagem, {gap_volume:.2f} nas pausas "
                f"(attack {attack_ms:.0f}ms, release {release_ms:.0f}ms).")
            bg_input = _apply_gain_envelope(
                bg_input, out.with_suffix(".bg.wav"), lines, low=bg_volume, high=gap_volume,
                attack_ms=attack_ms, release_ms=release_ms, min_gap_ms=min_gap_ms,
            )
            fc = (
                "[0:a][1:a]amix=inputs=2:normalize=0:duration=longest,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11{anchor}[a]"
            )
        elif duck:
            fc = (
                f"[1:a]volume={bg_volume:.3f}[bg];"
                "[0:a]asplit=2[voice][sc];"
                "[bg][sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=400:makeup=1[bgd];"
                "[voice][bgd]amix=inputs=2:normalize=0:duration=longest,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11{anchor}[a]"
            )
        else:
            fc = (
                f"[1:a]volume={bg_volume:.3f}[bg];"
                "[0:a][bg]amix=inputs=2:normalize=0:duration=longest,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11{anchor}[a]"
            )
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(voice_wav), "-i", str(bg_input),
               "-filter_complex", fc, "-map", "[a]", "-ar", str(SAMPLE_RATE),
               "-c:a", "pcm_s16le", str(out)]
        run_checked(cmd, what="mixagem de audio", timeout=3600)
        if bg_input != Path(bg_wav):
            try:
                bg_input.unlink()
            except OSError:
                pass
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(voice_wav),
               "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11{anchor}", "-ar", str(SAMPLE_RATE),
               "-c:a", "pcm_s16le", str(out)]
        run_checked(cmd, what="mixagem de audio", timeout=3600)
    return out


def _srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(lines: list[Line], out_srt: str | Path) -> Path:
    out = Path(out_srt)
    chunks = []
    number = 0
    for pos, ln in enumerate(lines):
        text = (ln.get("text_fit") or ln.get("translated") or "").strip()
        if not text:
            continue
        start = float(ln["start"])
        end = max(float(ln["end"]), start + 0.6)
        if pos + 1 < len(lines):
            next_start = float(lines[pos + 1]["start"])
            end = min(end, max(start + 0.05, next_start - 0.02))
        end = max(end, start + 0.05)
        number += 1
        wrapped = "\n".join(textwrap.wrap(text, width=44) or [text])
        chunks.append(f"{number}\n{_srt_time(start)} --> {_srt_time(end)}\n{wrapped}\n")
    out.write_text("\n".join(chunks), encoding="utf-8")
    return out


def mux_output(video: str | Path, audio_wav: str | Path, out_mp4: str | Path,
               *, srt_path: str | Path | None = None, embed_subs: bool = False,
               burn_subs: bool = False, work_dir: Path | None = None,
               log: Callable[[str], None] = _log) -> Path:
    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    log("Muxando video dublado (video copiado sem re-encode)...")
    tmp_out = out.with_name(out.stem + ".tmp" + out.suffix)
    base = ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(audio_wav)]

    if burn_subs and srt_path:
        work = Path(work_dir or out.parent)
        work.mkdir(parents=True, exist_ok=True)
        safe_srt = work / f"subs_{uuid.uuid4().hex[:8]}.srt"
        shutil.copyfile(srt_path, safe_srt)
        cmd = base + [
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", f"scale=trunc(iw/2)*2:trunc(ih/2)*2,subtitles={safe_srt.name}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE),
            "-movflags", "+faststart", str(tmp_out.resolve()),
        ]
        proc = run_cmd(cmd, cwd=work, timeout=env_float("DUB_MUX_TIMEOUT", 10800))
        remove_quietly(safe_srt)
        if proc.returncode != 0:
            remove_quietly(tmp_out)
            raise PipelineError(f"mux com legendas queimadas falhou: {(proc.stderr or '')[-800:]}")
    elif embed_subs and srt_path:
        cmd = base + [
            "-i", str(srt_path),
            "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE),
            "-c:s", "mov_text", "-metadata:s:s:0", "language=por",
            "-movflags", "+faststart", str(tmp_out),
        ]
        try:
            run_checked(cmd, what="mux com legenda embutida", timeout=3600)
        except PipelineError:
            remove_quietly(tmp_out)
            raise
    else:
        cmd = base + [
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(SAMPLE_RATE),
            "-movflags", "+faststart", str(tmp_out),
        ]
        try:
            run_checked(cmd, what="mux final", timeout=3600)
        except PipelineError:
            remove_quietly(tmp_out)
            raise
    tmp_out.replace(out)
    return out
