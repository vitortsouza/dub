#!/usr/bin/env bash
# Instala/atualiza o ambiente do dub: venv no ext4 (rapido) com symlink .venv,
# cache de trabalho em ~/.cache/dub-work com symlink work/, e .env a partir do exemplo.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${DUB_VENV:-$HOME/.venvs/dub}"
cd "$PROJECT_DIR"

fail() { echo "ERRO: $*" >&2; exit 1; }
warn() { echo "AVISO: $*" >&2; }

# --- Pre-requisitos do sistema ---
command -v python3 >/dev/null 2>&1 || fail "python3 nao encontrado no PATH."
python3 - <<'PY' || fail "Python 3.10+ e obrigatorio."
import sys
if sys.version_info < (3, 10):
    print(f"Python {sys.version.split()[0]} e antigo; use 3.10+.")
    raise SystemExit(1)
PY
for tool in ffmpeg ffprobe; do
    command -v "$tool" >/dev/null 2>&1 || fail "$tool nao encontrado no PATH (instale: sudo apt install ffmpeg)."
done
if ! ffmpeg -hide_banner -filters 2>/dev/null | grep -q rubberband; then
    warn "ffmpeg sem filtro rubberband; falas longas serao cortadas em vez de aceleradas."
fi
if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep -q libx264; then
    warn "ffmpeg sem libx264; conversao de formatos e --burn-subs podem falhar."
fi
FREE_KB="$(df -Pk "${HOME}" | awk 'NR==2 {print $4}')"
if [ "${FREE_KB:-0}" -lt 5242880 ]; then
    warn "menos de 5 GB livres em $HOME (modelos e cache usam ~3 GB)."
fi

# --- venv e dependencias ---
if [ ! -x "$VENV/bin/python" ]; then
    mkdir -p "$(dirname "$VENV")"
    if command -v uv >/dev/null 2>&1; then
        uv venv "$VENV" --python 3.12
    else
        python3 -m venv "$VENV"
    fi
fi
if [ -e .venv ] && [ ! -L .venv ]; then
    fail ".venv ja existe como pasta real; remova ou mova antes de rodar setup.sh."
fi
ln -sfn "$VENV" .venv

if command -v nvidia-smi >/dev/null 2>&1 || [ "${DUB_INSTALL_GPU:-0}" = "1" ]; then
    REQ_FILE="requirements-gpu.txt"
    LOCK_FILE="requirements-gpu.lock"
else
    REQ_FILE="requirements.txt"
    LOCK_FILE="requirements.lock"
    echo "GPU NVIDIA nao detectada: instalando nucleo sem libs CUDA (force com DUB_INSTALL_GPU=1)."
fi
# Usa o lock quando existir (versoes exatas); senao cai para o requirements com faixas.
if [ -f "$LOCK_FILE" ]; then INSTALL_FILE="$LOCK_FILE"; else INSTALL_FILE="$REQ_FILE"; fi
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV/bin/python" -r "$INSTALL_FILE"
else
    "$VENV/bin/python" -m pip install -r "$INSTALL_FILE"
fi

# --- cache de trabalho e .env ---
mkdir -p "$HOME/.cache/dub-work"
if [ -d work ] && [ ! -L work ]; then
    cp -a work/. "$HOME/.cache/dub-work/" && rm -rf work
fi
[ -e work ] || ln -s "$HOME/.cache/dub-work" work

[ -f .env ] || cp .env.example .env
chmod 600 .env 2>/dev/null || warn "nao consegui aplicar chmod 600 em .env (filesystem sem suporte)."

echo "Pronto. Edite .env (GEMINI_API_KEY) se ainda nao preencheu."
echo "Valide com: .venv/bin/python dub.py --doctor"
