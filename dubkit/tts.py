"""Sintese de voz (edge-tts) com ajuste de duracao e montagem da trilha dublada."""

from __future__ import annotations

import asyncio
import hashlib
import math
import random
import subprocess
import time
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from .config import CHANNELS, SAMPLE_RATE, SAMPLE_WIDTH
from .utils import PipelineError, clean_env, env_float, log as _log, run_checked

MAX_RATE = 50           # teto do rate nativo do edge-tts para falas que estouram
MAX_RUBBERBAND = 1.35   # aceleracao maxima via rubberband (falas longas)
SHORT_RUBBERBAND = 1.65 # falas curtas (<= 1 s) toleram acelerar mais
SHORT_CLIP_DUR = 1.0
BUMP_RATIO = 1.30       # acima disso, re-sintetiza com rate maior
CONDENSE_RATIO = 1.38   # acima do teto do rubberband, tenta encurtar com Gemini
GUARD = 0.05            # folga minima antes da proxima fala
TARGET_RMS_DB = -19.0
TRIM_DB = -48.0


def _clip_key(text: str, voice: str, rate: int) -> str:
    raw = f"{voice}|{rate}|{text}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _clip_path(tts_dir: Path, index: int, text: str, voice: str, rate: int) -> Path:
    return tts_dir / f"l{index:04d}_{_clip_key(text, voice, rate)}.mp3"


async def _synth_all(jobs: list[dict], concurrency: int, log: Callable[[str], None]) -> None:
    if not jobs:
        return
    try:
        import edge_tts
    except ImportError as exc:
        raise PipelineError("edge-tts nao instalado.") from exc

    sem = asyncio.Semaphore(max(1, concurrency))
    progress = {"done": 0, "synthesized": 0, "total": len(jobs), "started": time.monotonic()}
    errors: list[str] = []

    async def one(job: dict) -> None:
        out = Path(job["out"])
        if out.exists() and out.stat().st_size > 800 and not job.get("force"):
            progress["done"] += 1
            return
        rate_str = f"{int(job['rate']):+d}%"
        async with sem:
            last: Exception | None = None
            tmp = out.with_suffix(".part")
            for attempt in range(1, 6):
                try:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    if tmp.exists():
                        tmp.unlink()
                    comm = edge_tts.Communicate(job["text"], job["voice"], rate=rate_str)
                    await asyncio.wait_for(comm.save(str(tmp)),
                                           timeout=env_float("DUB_TTS_TIMEOUT", 90.0))
                    if not tmp.exists() or tmp.stat().st_size < 200:
                        raise PipelineError("edge-tts devolveu audio vazio")
                    tmp.replace(out)
                    last = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last = exc
                    if tmp.exists():
                        try:
                            tmp.unlink()
                        except OSError:
                            pass
                    wait = 1.5 * attempt + random.random()
                    log(f"edge-tts: falha na fala {job['index']} (tentativa {attempt}): "
                        f"{str(exc).splitlines()[-1][:160]}; retry em {wait:.1f}s")
                    await asyncio.sleep(wait)
            if last is not None:
                errors.append(f"fala {job['index']}: {str(last)[:200]}")
                return
            progress["synthesized"] += 1
            progress["done"] += 1
            if progress["done"] % 20 == 0 or progress["done"] == progress["total"]:
                elapsed = max(0.1, time.monotonic() - progress["started"])
                rate = progress["done"] / elapsed
                remaining = progress["total"] - progress["done"]
                eta = remaining / rate if rate > 0 else 0.0
                log(f"edge-tts: {progress['done']}/{progress['total']} falas "
                    f"({progress['synthesized']} novas; {elapsed / 60:.1f} min decorridos, "
                    f"restante ~{eta / 60:.1f} min)")

    await asyncio.gather(*(one(job) for job in jobs))
    if errors:
        raise PipelineError("edge-tts falhou em algumas falas: " + "; ".join(errors[:3]))


def _run_jobs_sync(jobs: list[dict], concurrency: int, log: Callable[[str], None]) -> None:
    asyncio.run(_synth_all(jobs, concurrency, log))


def decode_clip(path: str | Path, tempo: float = 1.0) -> np.ndarray:
    """Decodifica mp3 para float32 estereo 48k, opcionalmente com rubberband."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if tempo and abs(tempo - 1.0) > 0.002:
        tempo = max(0.5, min(2.0, float(tempo)))
        cmd += ["-af", f"rubberband=tempo={tempo:.4f}"]
    cmd += ["-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=clean_env(), timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"ffmpeg excedeu 120s decodificando {path}") from exc
    if proc.returncode != 0:
        raise PipelineError(f"ffmpeg falhou decodificando {path}: {proc.stderr.decode('utf-8', 'replace')[-400:]}")
    data = proc.stdout
    if len(data) < 8:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.frombuffer(data, dtype="<f4").reshape(-1, 2).astype(np.float32, copy=True)
    return arr


def trim_silence(arr: np.ndarray, threshold_db: float = TRIM_DB,
                 lead_pad: float = 0.025, tail_pad: float = 0.02) -> np.ndarray:
    if arr.size == 0:
        return arr
    threshold = 10.0 ** (threshold_db / 20.0)
    mask = np.max(np.abs(arr), axis=1) > threshold
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    lead = int(lead_pad * SAMPLE_RATE)
    tail = int(tail_pad * SAMPLE_RATE)
    start = max(0, int(idx[0]) - lead)
    end = min(arr.shape[0], int(idx[-1]) + 1 + tail)
    return arr[start:end]


def measure_clip(path: str | Path) -> float:
    arr = trim_silence(decode_clip(path))
    return float(arr.shape[0]) / SAMPLE_RATE


def _window_for(line: dict, next_start: float | None, total_duration: float,
                guard: float) -> float:
    end_limit = next_start if next_start is not None else total_duration
    return max(0.25, float(end_limit) - float(line["start"]) - guard)


def synthesize_timed(lines: list[dict], total_duration: float, *,
                     voice: str = "pt-BR-AntonioNeural", base_rate: int = 5,
                     tts_dir: Path, concurrency: int = 4, force: bool = False,
                     condense_cb: Callable[[list[dict]], int] | None = None,
                     log: Callable[[str], None] = _log) -> None:
    """Sintetiza todas as falas e calcula o ajuste de tempo de cada uma."""
    tts_dir.mkdir(parents=True, exist_ok=True)
    lines = [ln for ln in lines if (ln.get("translated") or ln.get("text") or "").strip()]
    if not lines:
        raise PipelineError("Nenhuma fala para dublar.")

    # Janela de cada fala = tempo ate o inicio da proxima fala (ou fim do video)
    for i, ln in enumerate(lines):
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) else None
        ln["tts_window"] = _window_for(ln, nxt, total_duration, guard=GUARD)
        ln["tts_text"] = (ln.get("text_fit") or ln.get("translated") or ln.get("text") or "").strip()
        ln["voice"] = ln.get("voice") or voice
        ln["tts_rate"] = int(base_rate)

    def prep_job(ln: dict) -> dict:
        path = _clip_path(tts_dir, ln["index"], ln["tts_text"], ln["voice"], ln["tts_rate"])
        ln["tts_mp3"] = str(path)
        return {"index": ln["index"], "text": ln["tts_text"], "voice": ln["voice"],
                "rate": ln["tts_rate"], "out": str(path), "force": force}

    def measure_all(selected: list[dict]) -> None:
        for ln in selected:
            try:
                ln["tts_dur"] = round(measure_clip(ln["tts_mp3"]), 3)
            except Exception as exc:  # noqa: BLE001
                raise PipelineError(f"Falha ao medir fala {ln['index']}: {exc}") from exc

    # Fase 1: sintese na velocidade base
    counts: dict[str, int] = {}
    for ln in lines:
        counts[ln["voice"]] = counts.get(ln["voice"], 0) + 1
    vozes_txt = ", ".join(f"{name} x{count}" for name, count in counts.items())
    log(f"TTS: {len(lines)} falas (vozes: {vozes_txt}; rate base +{base_rate}%, "
        f"concorrencia {concurrency})...")
    _run_jobs_sync([prep_job(ln) for ln in lines], concurrency, log)
    log("TTS: sintese base concluida; medindo duracoes...")
    measure_all(lines)

    ratio = lambda ln: ln["tts_dur"] / max(0.05, ln["tts_window"])  # noqa: E731

    # Fase 2a: encurtar texto (Gemini) para falas muito longas
    if condense_cb is not None:
        overflow = [ln for ln in lines if ratio(ln) > CONDENSE_RATIO
                    and (ln["tts_dur"] - ln["tts_window"]) > 0.35
                    and not ln.get("text_fit")]  # nao encurta duas vezes a mesma fala
        if overflow:
            log(f"TTS: {len(overflow)} falas passam de {CONDENSE_RATIO:.2f}x a janela; tentando encurtar com Gemini...")
            payload = []
            for ln in overflow:
                target = int(len(ln["tts_text"]) * (ln["tts_window"] / ln["tts_dur"]) * 0.96)
                payload.append({"index": ln["index"], "text": ln.get("text", ""),
                                "translated": ln["tts_text"],
                                "target_chars": max(8, target)})
            old = {ln["index"]: ln["tts_text"] for ln in overflow}
            condense_cb(payload)
            changed = []
            for item in payload:
                ln = next(x for x in overflow if x["index"] == item["index"])
                new_text = (item.get("text_fit") or "").strip()
                if new_text and len(new_text) < len(old[ln["index"]]) * 0.95:
                    ln["text_fit"] = new_text
                    ln["tts_text"] = new_text
                    ln["tts_rate"] = int(base_rate)
                    changed.append(ln)
                else:
                    ln.pop("text_fit", None)
            if changed:
                log(f"TTS: re-sintetizando {len(changed)} falas encurtadas...")
                _run_jobs_sync([prep_job(ln) for ln in changed], concurrency, log)
                measure_all(changed)

    # Fase 3: falas que ainda estouram sao re-sintetizadas com rate maior
    # (poucas, ~15%; sobras pequenas ficam para o rubberband local)
    bump = []
    for ln in lines:
        r = ratio(ln)
        if r > BUMP_RATIO:
            target = min(MAX_RATE, int(base_rate) + int(math.ceil((r / MAX_RUBBERBAND - 1.0) * 100)) + 2)
            if target > ln["tts_rate"]:
                ln["tts_rate"] = target
                bump.append(ln)
    if bump:
        log(f"TTS: re-sintetizando {len(bump)} falas com rate maior (+{BUMP_RATIO:.0%} de estouro)...")
        _run_jobs_sync([prep_job(ln) for ln in bump], concurrency, log)
        measure_all(bump)

    # Fase 4: ajuste residual via rubberband local (sem novas chamadas de rede)
    condens = resynthed = rubber = trimmed = 0
    speeds: list[float] = []
    for ln in lines:
        r = ratio(ln)
        cap = SHORT_RUBBERBAND if ln["tts_dur"] <= SHORT_CLIP_DUR else MAX_RUBBERBAND
        if r > 1.005:
            ln["fit_speed"] = round(min(r, cap), 3)
            speeds.append(ln["fit_speed"])
            if ln["fit_speed"] > 1.01:
                rubber += 1
            # so e corte de verdade se, mesmo com rubberband maximo, sobrar folga
            ln["tts_warn"] = bool(r > cap + 0.01)
            if ln["tts_warn"]:
                trimmed += 1
        else:
            ln["fit_speed"] = 1.0
            ln["tts_warn"] = False
        if ln.get("text_fit"):
            condens += 1
        if ln["tts_rate"] > int(base_rate):
            resynthed += 1

    worst = max(lines, key=ratio)
    avg_speed = sum(speeds) / len(speeds) if speeds else 1.0
    log(f"TTS: ajustes — {condens} encurtadas pelo Gemini, {resynthed} com rate maior, "
        f"{rubber} aceleradas via rubberband (media {avg_speed:.2f}x), {trimmed} com risco de corte.")
    log(f"TTS: maior estouro: fala {worst['index']} ratio {ratio(worst):.2f} "
        f"(dur {worst['tts_dur']:.2f}s / janela {worst['tts_window']:.2f}s)")


def render_voice_track(lines: list[dict], total_duration: float, out_wav: Path,
                       log: Callable[[str], None] = _log) -> dict:
    """Monta um WAV 48k estereo com as falas dubladas ancoradas no tempo original."""
    sr = SAMPLE_RATE
    total_samples = int(round(total_duration * sr))
    raw_path = out_wav.with_suffix(".raw")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    track = np.memmap(raw_path, dtype=np.int16, mode="w+", shape=(total_samples, CHANNELS))
    track[:] = 0

    ordered = sorted(lines, key=lambda l: l["start"])
    placed = 0
    cut = 0
    skipped_no_mp3 = 0
    skipped_out_of_range = 0
    skipped_empty = 0
    for i, ln in enumerate(ordered):
        mp3 = ln.get("tts_mp3")
        if not mp3 or not Path(mp3).exists():
            skipped_no_mp3 += 1
            log(f"Aviso: fala {ln['index']} start={ln.get('start')} sem audio TTS valido; ignorada.")
            continue
        arr = trim_silence(decode_clip(mp3, tempo=float(ln.get("fit_speed") or 1.0)))
        if arr.size == 0:
            skipped_empty += 1
            log(f"Aviso: fala {ln['index']} start={ln.get('start')} com audio TTS vazio; ignorada.")
            continue

        # Normaliza RMS por fala, respeitando headroom
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        if rms > 1e-6:
            gain = (10.0 ** (TARGET_RMS_DB / 20.0)) / rms
            peak = float(np.max(np.abs(arr))) * gain
            if peak > 0.92:
                gain *= 0.92 / peak
            arr = arr * np.float32(gain)

        # Nunca invade a proxima fala: corta com fade se ainda sobrar
        nxt_start = ordered[i + 1]["start"] if i + 1 < len(ordered) else total_duration
        max_samples = int(round((nxt_start - ln["start"] - 0.012) * sr))
        max_samples = max(48, min(max_samples, total_samples))
        if arr.shape[0] > max_samples:
            arr = arr[:max_samples].copy()
            fade = min(int(0.045 * sr), arr.shape[0])
            if fade > 0:
                ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
                arr[-fade:] *= ramp
            cut += 1

        pos = int(round(float(ln["start"]) * sr))
        if pos >= total_samples:
            continue
        end = min(total_samples, pos + arr.shape[0])
        n = end - pos
        if n <= 0:
            continue
        track[pos:end] = np.clip(arr[:n] * 32767.0, -32768, 32767).astype(np.int16)
        placed += 1

    track.flush()
    del track

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(sr)
        with open(raw_path, "rb") as rf:
            while True:
                chunk = rf.read(1 << 20)
                if not chunk:
                    break
                wf.writeframes(chunk)
    try:
        raw_path.unlink()
    except OSError:
        pass
    if cut:
        log(f"TTS: {cut} falas cortadas no limite da proxima (fade aplicado).")
    return {"placed": placed, "cut": cut}


def list_pt_voices(log: Callable[[str], None] = _log) -> list[str]:
    """Lista vozes pt-BR disponiveis no edge-tts (para --list-voices)."""
    try:
        import edge_tts
    except ImportError as exc:
        raise PipelineError("edge-tts nao instalado.") from exc

    async def _list() -> list[str]:
        return sorted(v["ShortName"] for v in await edge_tts.list_voices() if v["Locale"].startswith("pt-BR"))

    voices = asyncio.run(_list())
    log("Vozes pt-BR no edge-tts: " + ", ".join(voices))
    return voices


__all__ = ["synthesize_timed", "render_voice_track", "list_pt_voices", "decode_clip", "trim_silence"]
