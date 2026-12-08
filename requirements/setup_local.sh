#!/usr/bin/env bash
# Crée l'environnement virtuel local .venv/ (Python 3.12) et installe les dépendances.
# Usage : ./requirements/setup_local.sh [base|local]   (défaut : local)
set -euo pipefail

PROFILE="${1:-local}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REQ="$REPO_ROOT/requirements/requirements-$PROFILE.txt"
VENV="$REPO_ROOT/.venv"
PY_VERSION="3.12"

if [[ ! -f "$REQ" ]]; then
  echo "Profil inconnu '$PROFILE' (attendu : base ou local)." >&2
  exit 1
fi

if command -v uv >/dev/null 2>&1; then
  # Réutilise .venv/ s'il existe déjà (ex. passage du profil base au profil local)
  [[ -x "$VENV/bin/python" ]] || uv venv "$VENV" --python "$PY_VERSION"
  uv pip install --python "$VENV/bin/python" -r "$REQ"
else
  PY="$(command -v "python$PY_VERSION" || true)"
  if [[ -z "$PY" ]]; then
    echo "Python $PY_VERSION introuvable : installer uv (https://docs.astral.sh/uv/) ou python$PY_VERSION." >&2
    exit 1
  fi
  [[ -x "$VENV/bin/python" ]] || "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install -r "$REQ"
fi

echo "Environnement prêt : source .venv/bin/activate"
