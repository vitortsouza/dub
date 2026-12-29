"""Deteccao de formato e normalizacao da fonte para MP4 compativel.

O mux final copia o video sem re-encode (`-c:v copy`), entao a fonte precisa
estar em um container/codec aceito pelo MP4. Este modulo decide entre:
- passthrough: o arquivo original ja serve;
- remux: container incompativel, mas codec de video compativel (rapido);
- transcode: codec/pix_fmt incompativel (re-encoda para H.264 yuv420p);
- reject: arquivo sem stream de video (ex.: mp3).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .utils import (PipelineError, env_float, log as _log, load_json, run_cmd,
                    run_checked, save_json)

# Codecs de video que o MP4 aceita sem re-encode.
MP4_COMPATIBLE_CODECS = {"h264", "hevc", "mpeg4", "av1"}
# Containers que o ffmpeg trata como MP4/MOV na saida.
MP4_COMPATIBLE_FORMATS = {"mp4", "mov", "m4a", "3gp", "3g2", "mj2"}
# Formatos de pixel seguros para tocadores comuns (8 bits 4:2:0).
MP4_COMPATIBLE_PIX_FMTS = {"yuv420p", "yuvj420p"}

COMPAT_VERSION = 1


@dataclass
class MediaInfo:
    path: str
    format_name: str
    video_codec: str | None
    video_index: int | None
    pix_fmt: str | None
    audio_codec: str | None
    audio_index: int | None
    duration: float
    has_video: bool
    has_audio: bool


def _probe_json(path: str | Path) -> dict:
    out = run_checked([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ], what=f"ffprobe ({Path(path).name})")
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"ffprobe devolveu JSON invalido para {path}") from exc


def probe_media(path: str | Path) -> MediaInfo:
    data = _probe_json(path)
    fmt = data.get("format") or {}
    streams = data.get("streams") or []

    video = next(
        (s for s in streams
         if s.get("codec_type") == "video"
         and not (s.get("disposition") or {}).get("attached_pic")),
        None,
    )
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = 0.0
    for raw in (fmt.get("duration"), (video or {}).get("duration"), (audio or {}).get("duration")):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            duration = value
            break

    return MediaInfo(
        path=str(Path(path)),
        format_name=str(fmt.get("format_name") or ""),
        video_codec=(video or {}).get("codec_name"),
        video_index=int(video["index"]) if video is not None else None,
        pix_fmt=(video or {}).get("pix_fmt"),
        audio_codec=(audio or {}).get("codec_name"),
        audio_index=int(audio["index"]) if audio is not None else None,
        duration=duration,
        has_video=video is not None,
        has_audio=audio is not None,
    )


def decide_strategy(info: MediaInfo) -> str:
    """Decide como obter uma fonte MP4 compativel: passthrough/remux/transcode/reject."""
    if not info.has_video:
        return "reject"
    formats = set((info.format_name or "").split(","))
    if (formats & MP4_COMPATIBLE_FORMATS
            and info.video_codec in MP4_COMPATIBLE_CODECS
            and (info.pix_fmt or "").lower() in MP4_COMPATIBLE_PIX_FMTS):
        return "passthrough"
    if (info.video_codec in MP4_COMPATIBLE_CODECS
            and (info.pix_fmt or "").lower() in MP4_COMPATIBLE_PIX_FMTS):
        return "remux"
    return "transcode"


def available_encoders() -> set[str]:
    proc = run_cmd(["ffmpeg", "-hide_banner", "-encoders"])
    names: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("V"):
            names.add(parts[1])
    return names


def _video_encode_args(encoder: str) -> list[str]:
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]


def _source_meta(video: Path, strategy: str) -> dict:
    stat = video.stat()
    return {
        "version": COMPAT_VERSION,
        "input_path": str(video.resolve()),
        "input_size": stat.st_size,
        "input_mtime_ns": stat.st_mtime_ns,
        "strategy": strategy,
    }


def _validate_output(out: Path, expected_duration: float) -> MediaInfo:
    info = probe_media(out)
    if not info.has_video:
        raise PipelineError(f"arquivo convertido sem stream de video: {out}")
    if expected_duration > 0 and info.duration > 0:
        tolerance = max(1.0, expected_duration * 0.005)
        if abs(info.duration - expected_duration) > tolerance:
            raise PipelineError(
                f"conversao alterou a duracao ({expected_duration:.2f}s -> {info.duration:.2f}s): {out}")
    return info


def prepare_compatible_source(video: str | Path, work_dir: Path,
                              log: Callable[[str], None] = _log) -> Path:
    """Devolve um caminho de video que o mux MP4 aceita com `-c:v copy`.

    - Arquivo ja compativel: devolve o proprio caminho.
    - Container/codec incompativel: gera `work_dir/source_compatible.mp4`
      (remux rapido quando so o container muda; transcode H.264 quando precisa),
      com cache validado por caminho/tamanho/mtime da entrada.
    """
    video = Path(video)
    info = probe_media(video)
    strategy = decide_strategy(info)
    label = f"{info.format_name or '?'}/{info.video_codec or '?'}"

    if strategy == "reject":
        raise PipelineError(
            f"entrada sem stream de video ({label}): {video.name}. "
            "Informe um arquivo de video (mp4, mkv, webm, avi, mov, ts...).")

    if strategy == "passthrough":
        if info.format_name.split(",")[0] not in ("mp4", "mov"):
            log(f"Formato: {label} compativel com MP4; usando o original.")
        return video

    work_dir.mkdir(parents=True, exist_ok=True)
    out = work_dir / "source_compatible.mp4"
    meta_path = work_dir / "source_compat.json"
    meta = _source_meta(video, strategy)

    if out.exists() and out.stat().st_size > 1000 and load_json(meta_path) == meta:
        try:
            cached = probe_media(out)
            if cached.has_video and cached.duration > 0:
                log(f"Formato: reutilizando fonte convertida em cache ({out.name}, {label}).")
                return out
        except PipelineError:
            pass

    if shutil.disk_usage(work_dir).free < 500 * 1024 * 1024:
        raise PipelineError(
            f"espaco insuficiente em {work_dir} para a conversao (minimo 500 MB livres).")

    map_args = ["-map", f"0:{info.video_index}"]
    if info.has_audio:
        map_args += ["-map", f"0:{info.audio_index}"]
    common = ["ffmpeg", "-y", "-v", "error", "-nostats", "-i", str(video), *map_args,
              "-sn", "-dn", "-map_metadata", "0"]
    # -ac 2 evita falha do encoder AAC com layouts 5.1/7.1 vindos de MKV/TS.
    audio_args = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"] if info.has_audio else ["-an"]

    if strategy == "remux":
        log(f"Formato: {label} -> remuxando para MP4 sem re-encode do video (rapido)...")
        attempts: list[tuple[str, list[str]]] = [("copia", ["-c:v", "copy"])]
    else:
        encoders = available_encoders()
        plan: list[tuple[str, list[str]]] = []
        if "h264_nvenc" in encoders:
            plan.append(("h264_nvenc", _video_encode_args("h264_nvenc")))
        plan.append(("libx264", _video_encode_args("libx264")))
        log(f"Formato: {label} incompativel com MP4 -> convertendo para MP4/H.264 "
            f"({plan[0][0]}; demora alguns minutos)...")
        attempts = plan

    tmp = out.with_name("source_compatible.tmp.mp4")
    last_err = ""
    for enc_name, enc_args in attempts:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        cmd = common + enc_args + audio_args + [
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-movflags", "+faststart", str(tmp),
        ]
        if strategy == "remux":
            # sem filtro de video no remux
            cmd = common + enc_args + audio_args + ["-movflags", "+faststart", str(tmp)]
        limit = 1800 if strategy == "remux" else env_float("DUB_TRANSCODE_TIMEOUT", 10800)
        try:
            proc = run_cmd(cmd, timeout=limit)
        except PipelineError as exc:
            last_err = str(exc)
            log(f"Formato: falha na conversao ({last_err[:250]}); tentando alternativa...")
            continue
        if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1000:
            try:
                _validate_output(tmp, info.duration)
            except PipelineError as exc:
                last_err = str(exc)
                continue
            tmp.replace(out)
            save_json(meta_path, meta)
            converted = probe_media(out)
            log(f"Formato: fonte convertida para MP4 ({converted.video_codec}/{converted.pix_fmt}, "
                f"{converted.duration:.1f}s) em {out.name}.")
            return out
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-4:]
        last_err = f"{enc_name}: {' | '.join(tail)[-600:]}"
        log(f"Formato: falha na conversao ({last_err[:250]}); tentando alternativa...")

    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
    raise PipelineError(f"nao consegui converter {video.name} para MP4: {last_err}")


__all__ = ["MediaInfo", "probe_media", "decide_strategy", "available_encoders",
           "prepare_compatible_source"]
