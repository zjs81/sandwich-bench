# Sandwich Bench agent harness

A vision-language model controls the simulated SO-101 through a skill library. Physics is MuJoCo, the
camera images it sees are Cycles/OptiX renders, and in the GUI you watch it move live.

```bash
export OPENROUTER_API_KEY=sk-or-...
./run_agent.sh anthropic/claude-haiku-5.5 sandwich --reasoning high      # opens Blender, watch it work
./run_agent.sh deepseek/deepseek-v4.1-flash-1017 sandwich --headless      # no GUI, faster than real time
./run_agent.sh <model> cubes --max-turns 60                               # gripper-only cube stacking
```

Any OpenRouter model with **image input + tool calling** works, as does any OpenAI-compatible server (see
"Local models" below). Each run is saved to `harness/runs/<time>_<task>_<model>/`:
* `transcript.jsonl`: every model message, tool call, its reasoning and its token usage
* `turnNNN_view*.jpg`: exactly what the model saw
* `obsNNN_*.jpg`: full-res renders
* `result.json`: score, turns, cost, tokens
* `recording.npz`: every physics frame, for replay

## Harness

| | |
|---|---|
| Skills | `move_to`, `move_pose`, `move_path`: TCP position/orientation targets turned into joint-position chunks by bounded IK, with no collision checking. Plus `set_gripper`, `set_suction` (extend/retract the cup), `hold` / `release` (acting on the active tool), and `locate` / `locate_many` (triangulate 3D points from image points the model picks in both exterior cameras) |
| Image tools | `crop`, `zoom`. Points picked in a crop can be passed to `locate` via its crop id. Automatic tool close-ups are attached to every observation |
| Context | Images from the two most recent model turns; full text and tool history for the episode |
| Cameras | `left` and `right` exterior cameras: 1280×960 Cycles renders, sent at 640×480 with pixel rulers |
| Robot state | What a real SO-101 knows: forward kinematics of the encoder readings (with calibration error), the gripper servo's position and load, and a vacuum-sensor reading. Never object positions |

## Tasks

* **sandwich**: bread slice on the plate, then ham, cheese and lettuce, then the top slice. The fillings
  are MuJoCo flex cloth with bending stiffness, so they drape and fold. Item and plate positions are
  randomised each episode.
* **cubes**: stack blue on red, then green on blue, with the gripper.

Scoring uses the true physics state (`result.json` → `evaluation`) and is never shown to the model. The
sandwich score is the fraction of five checks that pass:
1. A bread slice is on the plate.
2. The ham is on that bread.
3. The cheese is on that bread.
4. The lettuce is on that bread.
5. The second bread slice is on top of the stack.

The order of the fillings is reported separately.

## Grasping is physical

* **Gripper:** a torque-limited servo closes rubber-padded fingers, and the object is held by friction
  only. A bad grasp slips. `hold` reports what the servo measures: finger opening, load, and whether it
  stalled on something.
* **Suction cup:** it sits on a linear actuator (Actuonix L12-30-style, 30 mm stroke) outside the fixed
  finger. A seal forms only where a surface covers the lip. The vacuum (60 kPa × lip area) holds the
  sealed patch, and the item peels off if holding it needs more than that force. The sensor reports
  `sealed`, `partial seal` or `no seal`. Release gives a gentle blow-off puff.

Nothing is ever attached by the harness. Gravity, collisions, cloth draping and toppling are all physical.

## Options

* `--reasoning low|medium|high|''`
* `--max-turns`, `--time-limit` (seconds)
* `--samples`: render samples per camera image
* `--instruction "..."`: custom task text
* `--port`
* `--seed`: repeatable scenes
* `--no-realism`: no randomisation, calibration errors or image noise

### Local models

Point the harness at any OpenAI-compatible server (llama.cpp `llama-server`, Unsloth, vLLM, Ollama):

```bash
python3 harness/run_agent.py --base-url http://127.0.0.1:8080/v1 --model <name your server reports> --task sandwich
```

* **Server setup:** for llama.cpp, start the server with the model's `--mmproj`, `--jinja`, and a large
  `-c` context.
* **API key:** use `--api-key` or `LLM_API_KEY` if the server needs one. Your OpenRouter key is never sent
  to other servers.
* **Thinking:** recorded from either `reasoning` or `reasoning_content`.
* **Small-context options:**
  * `--view-size 448x336`
  * `--no-closeups`
  * `--max-history-turns N`

  These change the benchmark conditions, so label results that use them.

## Stopping a run early

`touch harness/runs/STOP` ends the current run cleanly after the model's current turn. The run is still
scored and its recording saved. Remove the file before starting another run. If the simulator fails
(for example the GPU runs out of memory), the run also ends cleanly and is scored.

## Recording and animation

```bash
blender -b --python blender/render_recording.py -- --run harness/runs/<run>                  # MP4, Cycles
blender -b --python blender/render_recording.py -- --run harness/runs/<run> --engine eevee   # ~10x faster EEVEE
blender --python blender/render_recording.py -- --run harness/runs/<run> --gui               # scrub it in Blender
python3 tools/agent_view_gallery.py harness/runs/<run>                                       # what the model saw, per turn
```
