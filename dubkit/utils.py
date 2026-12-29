"""Utilitarios: log, subprocessos, ffprobe, JSON atomico e caminhos."""

from __future__ import annotations

import atexit
import hashlib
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
    # Subprocessos de terceiros (ffmpeg/demucs) nao precisam de segredos.
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_MODELS"):
        env.pop(name, None)
    return env


def run_cmd(cmd: Iterable[str], *, cwd: str | Path | None = None,
            timeout: float | None = None, capture: bool = True) -> subprocess.CompletedProcess:
    args = [str(c) for c in cmd]
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
            text=True,
            timeout=timeout,
            env=clean_env(),
        )
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(
            f"comando excedeu o tempo limite de {timeout:.0f}s: {' '.join(args[:3])}...") from exc
    except FileNotFoundError as exc:
        raise PipelineError(f"ferramenta nao encontrada no PATH: {args[0]}") from exc
    return proc


def run_checked(cmd: Iterable[str], *, cwd: str | Path | None = None,
                timeout: float | None = None, what: str = "") -> str:
    proc = run_cmd(cmd, cwd=cwd, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise PipelineError(f"{what or 'comando'} falhou (rc={proc.returncode}): {tail}")
    return proc.stdout or ""


def decode_pcm(path: str | Path, *, sr: int, channels: int, tempo: float | None = None,
               timeout: float = 120) -> bytes:
    """Decodifica qualquer audio para float32 PCM (little-endian) via ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn"]
    if tempo and abs(tempo - 1.0) > 0.002:
        speed = max(0.5, min(2.0, float(tempo)))
        cmd += ["-af", f"rubberband=tempo={speed:.4f}"]
    cmd += ["-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=clean_env(), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(f"ffmpeg excedeu {timeout:.0f}s decodificando {path}") from exc
    except FileNotFoundError as exc:
        raise PipelineError("ffmpeg nao encontrado no PATH") from exc
    if proc.returncode != 0:
        raise PipelineError(f"ffmpeg falhou decodificando {path}: "
                            f"{proc.stderr.decode('utf-8', 'replace')[-400:]}")
    return proc.stdout


def env_float(name: str, default: float) -> float:
    try:
        raw = os.environ.get(name)
        return float(raw) if raw not in (None, "") else default
    except ValueError:
        return default


def ffprobe_duration(path: str | Path) -> float:
    out = run_checked([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], what="ffprobe", timeout=60)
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


def file_fingerprint(path: str | Path) -> dict:
    """Identidade barata de um arquivo para validar caches (sem ler o conteudo)."""
    p = Path(path)
    stat = p.stat()
    return {"path": str(p.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def work_slug(video: str | Path) -> str:
    """Nome de pasta de trabalho estavel e unico por caminho de video."""
    p = Path(video)
    digest = hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{slugify(p.stem)}_{digest}"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def is_locked(work_dir: Path) -> bool:
    """True se a pasta de trabalho tem lock de um processo vivo."""
    data = load_json(work_dir / ".lock") or {}
    try:
        pid = int(data.get("pid"))
    except (TypeError, ValueError):
        return False
    return pid != os.getpid() and _pid_alive(pid)


def acquire_lock(work_dir: Path) -> Path:
    """Lock por pasta de trabalho; remove locks de processos que ja morreram."""
    lock = work_dir / ".lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            data = load_json(lock) or {}
            try:
                pid = int(data.get("pid"))
            except (TypeError, ValueError):
                pid = None
            if pid and pid != os.getpid() and _pid_alive(pid):
                raise PipelineError(
                    f"ja existe uma execucao em andamento para este video (PID {pid}); "
                    f"aguarde terminar ou remova o lock: {lock}")
            remove_quietly(lock)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"pid": os.getpid(), "started": time.time()}, fh)
        atexit.register(remove_quietly, lock)
        return lock
    raise PipelineError(f"nao consegui obter lock de execucao: {lock}")


def cpu_count() -> int:
    return os.cpu_count() or 4


def fatal(msg: str) -> int:
    print(f"ERRO: {msg}", file=sys.stderr, flush=True)
    return 1
