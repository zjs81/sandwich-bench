#!/usr/bin/env bash
# Launch the SO-ARM101 Blender simulator (Cycles/OptiX + MuJoCo physics)
cd "$(dirname "$0")"
exec blender --python blender/so101_sim.py "$@"
