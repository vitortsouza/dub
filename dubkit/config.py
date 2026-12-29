"""Configuracao e carregamento de .env (sem imprimir segredos)."""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_VOICE = "pt-BR-AntonioNeural"
DEFAULT_FEMALE_VOICE = "pt-BR-FranciscaNeural"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite",)
DEFAULT_BASE_RATE = 8
DEFAULT_CONCURRENCY = 4
DEFAULT_ORIG_VOLUME = 1.00
DEFAULT_ORIG_GAP_VOLUME = 1.0
DEFAULT_ORIG_ATTACK_MS = 150.0
DEFAULT_ORIG_RELEASE_MS = 350.0
# Vozes masculinas nao graves podem passar de 165 Hz; 190 Hz reduz falsos
# femininos (vozes femininas tipicas ficam acima de ~200 Hz).
DEFAULT_GENDER_THRESHOLD = 230.0
SAMPLE_RATE = 48000
CHANNELS = 2
SAMPLE_WIDTH = 2


def load_env(path: Path | None = None) -> None:
    """Le .env (KEY=VALUE) e define apenas variaveis ainda ausentes no ambiente."""
    env_path = path or (ROOT / ".env")
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key not in os.environ or os.environ[key] == "":
            os.environ[key] = value


def env_str(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def env_int(name: str, default: int) -> int:
    try:
        value = os.environ.get(name)
        return int(value) if value not in (None, "") else default
    except ValueError:
        return default


def gemini_api_key() -> str:
    return env_str("GEMINI_API_KEY") or env_str("GOOGLE_API_KEY")


def gemini_model() -> str:
    return env_str("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def gemini_models() -> list[str]:
    """Modelos de fallback de GEMINI_MODELS (lista separada por virgula/espaco)."""
    raw = env_str("GEMINI_MODELS")
    if not raw:
        return []
    models: list[str] = []
    for name in re.split(r"[,;\s]+", raw):
        name = name.strip()
        if name and name not in models:
            models.append(name)
    return models
