#!/usr/bin/env bash
# One-time setup: installs MuJoCo into Blender's bundled Python (kept inside this repo) and checks the harness deps.
set -euo pipefail
cd "$(dirname "$0")"
BLENDER=${BLENDER:-blender}
command -v "$BLENDER" >/dev/null || { echo "Blender not found. Install Blender 5.x and put it on PATH (or set BLENDER=/path/to/blender)."; exit 1; }
echo "Using $("$BLENDER" --version | head -1)"
PY=$("$BLENDER" -b --factory-startup --python-expr "import sys; print('PYEXE=' + sys.executable)" 2>/dev/null | sed -n 's/^PYEXE=//p')
[ -n "$PY" ] || { echo "Could not find Blender's Python."; exit 1; }
"$PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
"$PY" -m pip install --target blender/pylibs --no-deps --upgrade "mujoco==4.1.0" "mujoco-core==4.1.0"
PYTHONPATH=blender/pylibs "$PY" -c "import mujoco; print('MuJoCo', mujoco.__version__, 'OK in Blender Python')"
if python3 -c "import PIL" 2>/dev/null; then
  echo "Pillow OK for the harness"
else
  echo "The harness needs Pillow:  python3 -m pip install -r requirements.txt  (or use a venv)"
fi
echo "Done. Try: ./run_blender.sh -- --task sandwich"
