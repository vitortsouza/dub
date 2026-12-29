"""Utilitarios: log, subprocessos, ffprobe, JSON atomico e caminhos."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable


class PipelineError(RuntimeError):
    pass


def log(msg: str, logfile: Path | None = None) -> None:
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if logfile is not None:
        try:
            with open(logfile, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass


def clean_env() -> dict[str, str]:
    """Ambiente para subprocessos (ffmpeg/ffprobe/demucs) SEM as libs CUDA do pip.

    O bootstrap do dub.py poe os diretorios nvidia/*/lib no LD_LIBRARY_PATH para
    o CTranslate2/Whisper; herdar isso em cada ffmpeg deixa o startup ~5 s mais
    lento (o ffmpeg carrega libs CUDA). Removemos apenas esses diretorios.
    """
    env = os.environ.copy()
    extra = env.pop("DUB_NVIDIA_LIBS", "")
    if extra:
        extras = set(filter(None, extra.split(":")))
        parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and p not in extras]
        if parts:
            env["LD_LIBRARY_PATH"] = ":".join(parts)
        else:
            env.pop("LD_LIBRARY_PATH", None)
    return env


def run_cmd(cmd: Iterable[str], *, cwd: str | Path | None = None,
            timeout: float | None = None, capture: bool = True) -> subprocess.CompletedProcess:
    args = [str(c) for c in cmd]
    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
        timeout=timeout,
        env=clean_env(),
    )
    return proc


def run_checked(cmd: Iterable[str], *, cwd: str | Path | None = None,
                timeout: float | None = None, what: str = "") -> str:
    proc = run_cmd(cmd, cwd=cwd, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise PipelineError(f"{what or 'comando'} falhou (rc={proc.returncode}): {tail}")
    return proc.stdout or ""


def ffprobe_duration(path: str | Path) -> float:
    out = run_checked([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], what="ffprobe")
    try:
        return float(out.strip())
    except ValueError as exc:
        raise PipelineError(f"Nao consegui ler duracao de {path}: {out!r}") from exc


def ensure_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise PipelineError(f"Ferramenta obrigatoria nao encontrada no PATH: {name}")
    return found


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


_WIN_PATH = re.compile(r"^([A-Za-z]):[\\/](.*)$")


def to_wsl_path(value: str) -> str:
    """Aceita C:\\pasta\\arquivo.mp4 e converte para /mnt/c/pasta/arquivo.mp4."""
    match = _WIN_PATH.match(value)
    if not match:
        return value
    drive, rest = match.groups()
    rest = rest.replace("\\", "/")
    return f"/mnt/{drive.lower()}/{rest}"


def normalize_path(value: str) -> Path:
    return Path(to_wsl_path(value)).expanduser()


def slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return slug[:80] or "video"


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}.{ms:03d}"
    return f"{minutes:02d}:{secs:02d}.{ms:03d}"


def parse_clip(spec: str) -> tuple[float, float]:
    """"0-90" ou "1:30-3:00" -> (start, end) em segundos."""
    if "-" not in spec:
        raise PipelineError("--clip espera START-END, ex.: 0-90 ou 0:30-2:00")

    def parse_side(token: str) -> float:
        token = token.strip()
        try:
            if ":" in token:
                parts = [p.strip() for p in token.split(":")]
                if len(parts) == 2:
                    return int(parts[0]) * 60 + float(parts[1])
                if len(parts) == 3:
                    return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                raise PipelineError(f"Tempo invalido: {token!r}")
            return float(token)
        except ValueError as exc:
            raise PipelineError(f"Tempo invalido: {token!r} (use ex.: 0-90 ou 0:30-2:00)") from exc

    left, right = spec.split("-", 1)
    start, end = parse_side(left), parse_side(right)
    if start < 0 or end <= start:
        raise PipelineError(f"Intervalo de --clip invalido: {spec!r}")
    return start, end


def remove_quietly(path: Path | str | None) -> None:
    if not path:
        return
    try:
        Path(path).unlink()
    except OSError:
        pass


def cpu_count() -> int:
    return os.cpu_count() or 4


def fatal(msg: str) -> int:
    print(f"ERRO: {msg}", file=sys.stderr, flush=True)
    return 1
