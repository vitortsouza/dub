#!/usr/bin/env bash
# Instala/atualiza o ambiente do dub: venv no ext4 (rapido) com symlink .venv,
# cache de trabalho em ~/.cache/dub-work com symlink work/, e .env a partir do exemplo.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${DUB_VENV:-$HOME/.venvs/dub}"
cd "$PROJECT_DIR"

if [ ! -x "$VENV/bin/python" ]; then
    mkdir -p "$(dirname "$VENV")"
    if command -v uv >/dev/null 2>&1; then
        uv venv "$VENV" --python 3.12
    else
        python3 -m venv "$VENV"
    fi
fi
ln -sfn "$VENV" .venv

if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV/bin/python" -r requirements.txt
else
    "$VENV/bin/python" -m pip install -r requirements.txt
fi

mkdir -p "$HOME/.cache/dub-work"
if [ -d work ] && [ ! -L work ]; then
    cp -a work/. "$HOME/.cache/dub-work/" && rm -rf work
fi
[ -e work ] || ln -s "$HOME/.cache/dub-work" work

[ -f .env ] || cp .env.example .env

echo "Pronto. Edite .env (GEMINI_API_KEY) se ainda nao preencheu."
echo "Valide com: .venv/bin/python dub.py --doctor"
