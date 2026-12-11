# SO-101 agentic harness (OpenRouter vision models)

A vision-language model controls the simulated SO-101 through a skill library. Physics is MuJoCo, the
camera images it sees are Cycles/OptiX renders, and in the GUI you watch it move live.

```bash
export OPENROUTER_API_KEY=sk-or-...
./run_agent.sh openai/gpt-5.1 sandwich                 # opens Blender, watch it work
./run_agent.sh google/gemini-3-pro sandwich --headless # no GUI, faster than real time
./run_agent.sh anthropic/claude-sonnet-5.5 cubes --reasoning medium --max-turns 60
```

Any OpenRouter model with **image input + tool calling** works. Each run is saved to `harness/runs/<time>_<task>_<model>/`:
`transcript.jsonl` (every model message and tool call), `turnNNN_view*.jpg` (exactly what the model saw),
`obsNNN_*.jpg` (full-res renders) and `result.json` (score, turns, cost, tokens).

## Harness

| | |
|---|---|
| Action generator | Skills: an 8-tool library called by the model: `move_to`, `move_pose` and `move_path` (TCP position/orientation targets turned into joint-position chunks by bounded IK, no collision checking), `set_gripper`, `hold` and `release`, plus `locate` and `locate_many` (triangulate 3D points from image points the model picks in the two exterior cameras) |
| Tools | Image tools (`crop`, `zoom`); IK motion; stereo triangulation (`locate`/`locate_many`): geometry only, no learned perception, the model picks the matching image points. Automatic fingertip close-up crops (not called by the model) |
| Context and memory | Images from the two most recent model turns; text and tool history for the whole episode |
| Cameras | `left` and `right` exterior cameras, 1280x960 Cycles renders downscaled to 640x480 with pixel rulers |

## Tasks

* **sandwich**: bread slice on the plate, then ham, cheese and lettuce, then the top slice. The fillings are
  MuJoCo flex **cloth** (7x7/8x8 vertex grids with bending stiffness) and drape and fold for real.
* **cubes**: stack blue on red, then green on blue.

Scoring is privileged ground truth from the physics state (`result.json` → `evaluation`) and is never shown to
the model. The sandwich score is the fraction of these five checks that pass: bottom bread on the plate, then
ham, cheese and lettuce each on the bottom bread, then the top bread on the stack. The order of the fillings
is reported separately.

## Grasp model

`hold` closes the fingers with a torque-limited servo (1 N·m). An object counts as held only if it is
actually pinched between the two finger pads: a rigid body touching both fingers, or cloth vertices inside
the pad gap. A held object is then attached to the fingers. A missed grasp attaches nothing, and everything
else (gravity, collisions, cloth draping, toppling) stays physical.

## Options

`--reasoning low|medium|high|''`, `--max-turns`, `--time-limit` (seconds), `--samples` (render samples per
camera), `--instruction "..."` (custom task text), `--port`.

## Stopping a run early

`touch harness/runs/STOP` ends the current run cleanly after the model's current turn: it is still scored and
its recording is saved. Remove the file before starting another run.

## Recording and animation

Every run saves `recording.npz` (every physics frame plus the agent's commands). Render it:

```bash
blender -b --python blender/render_recording.py -- --run harness/runs/<run>            # MP4 from the hero camera
blender --python blender/render_recording.py -- --run harness/runs/<run> --gui         # scrub it in Blender
```
