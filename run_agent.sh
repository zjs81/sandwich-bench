#!/usr/bin/env bash
# Run an OpenRouter vision model on the SO-101 sim.
#   ./run_agent.sh <openrouter-model-id> [sandwich|cubes] [--headless] [extra harness args...]
# Starts Blender with the agent server (GUI so you can watch, or headless with --headless) if it
# isn't already listening, then runs the harness.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${1:?usage: ./run_agent.sh <model> [task] [--headless] [harness args]}
TASK=${2:-sandwich}
shift $(( $# >= 2 ? 2 : 1 ))
HEADLESS=0
if [[ "${1:-}" == "--headless" ]]; then HEADLESS=1; shift; fi
PORT=${SO101_PORT:-8765}
if [[ " $* " != *" --base-url "* ]]; then : "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY first (or pass --base-url for a local server)}"; fi
if ! (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then
  if [[ $HEADLESS == 1 ]]; then
    blender -b --python blender/so101_sim.py -- --task "$TASK" --agent "$PORT" > harness/blender_server.log 2>&1 &
  else
    blender --python blender/so101_sim.py -- --task "$TASK" --agent "$PORT" > harness/blender_server.log 2>&1 &
  fi
  echo "started Blender agent server (task=$TASK, port=$PORT); log: harness/blender_server.log"
fi
exec python3 harness/run_agent.py --model "$MODEL" --task "$TASK" --port "$PORT" "$@"
