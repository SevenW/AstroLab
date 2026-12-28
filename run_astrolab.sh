#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$(uname -s)" in
  Darwin) DEFAULT_VENV="$HOME/Library/Application Support/AstroLab/venv" ;;
  *)      DEFAULT_VENV="$HOME/.local/share/AstroLab/venv" ;;
esac
VENV="${ASTROLAB_VENV:-$DEFAULT_VENV}"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
  BASE=""
  for c in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
    for p in "$(command -v "$c" 2>/dev/null || true)" "/opt/homebrew/bin/$c" "/usr/local/bin/$c" \
             "/Library/Frameworks/Python.framework/Versions/Current/bin/$c"; do
      if [ -n "$p" ] && [ -x "$p" ] &&
         "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
        BASE="$p"
        break 2
      fi
    done
  done
  if [ -z "$BASE" ]; then
    echo "[AstroLab] Python 3.10+ not found. Install it, e.g.: brew install python@3.12" >&2
    exit 1
  fi
  echo "[AstroLab] Creating virtual environment in $VENV (using $BASE) ..."
  "$BASE" -m venv "$VENV"
fi

if ! cmp -s "$HERE/requirements.txt" "$VENV/requirements.installed" 2>/dev/null; then
  echo "[AstroLab] Installing requirements ..."
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r "$HERE/requirements.txt"
  cp "$HERE/requirements.txt" "$VENV/requirements.installed"
fi

export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m astrolab "$@"
