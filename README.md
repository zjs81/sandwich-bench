# Sandwich Bench

**Can a vision-language model make a sandwich with a real-scale robot arm?**

Sandwich Bench is a photorealistic, physics-based benchmark in which an AI model controls a simulated
**SO-101** robot arm (the open-source arm from TheRobotStudio / Hugging Face LeRobot) through a small
skill library, using only what a real robot would have: two camera images, joint encoders, a gripper
servo and a vacuum sensor. The task is to build a sandwich (bread, ham, cheese, lettuce, bread) on a
plate. The ham, cheese and lettuce are simulated cloth.

![Claude Haiku 5.5 building the sandwich](docs/images/sandwich.gif)

*Claude Haiku 5.5 completing the task (5/5) in 33 turns, for $0.09 of API calls. Replay of the
recorded physics, rendered with Cycles. Full run: [`examples/haiku-5.5-sandwich`](examples/haiku-5.5-sandwich).*

![Four frames from the run](docs/images/sandwich_frames.jpg)

---

## How it works

```mermaid
flowchart TD
    M["AI model<br/>(OpenRouter, images + tools)"]
    H["Harness<br/>run_agent.py"]
    S["Agent server in Blender<br/>agent_server.py"]
    P["MuJoCo physics"]
    R["Cycles renders<br/>(2 cameras)"]
    M -- "tool calls" --> H
    H -- "images + results" --> M
    H -- "JSON over localhost" --> S
    S --> P
    S --> R
```

1. **The harness** sends the task, the tool definitions and the current camera images to the model
   through the OpenRouter chat API.
2. The model answers with **tool calls** (`move_to`, `hold`, `locate`, …).
3. The harness forwards each call to the **agent server** running inside Blender. The server runs the
   skill in **MuJoCo**: inverse kinematics, servo motion profiles, contacts, cloth and suction.
4. After every action the server renders the two exterior cameras with **Cycles (OptiX)** and returns the
   results. The model sees the new images and decides what to do next.
5. When the model calls `finish` (or runs out of turns), the harness scores the final physics state and
   saves everything: transcript, every image the model saw, and a frame-by-frame recording of the
   physics for replay.

In the Blender GUI you watch the arm move in real time; with `blender -b` it runs headless and faster
than real time.

### The robot and the physics

* **Arm:** the official SO-101 MJCF model (TheRobotStudio), with STS3215 position servos (torque-limited)
  and joint limits. The collision hulls of the fingers are split into slabs so the jaw gap is accurate.
* **Gripper:** pure friction through rubber finger pads. Nothing is ever "attached": a bad grasp slips.
* **Suction tool:** an 18 mm silicone bellows cup on a micro linear actuator (modelled on an Actuonix
  L12-30: 30 mm stroke, about 23 mm/s) clamped to the outside of the fixed finger. Retracted, the gripper
  is free to use; extended, the cup reaches 8 mm below the fingertips. A seal only forms where a surface
  actually covers the lip. The vacuum (60 kPa × lip area, about 15 N) clamps the sealed patch, and the
  seal peels off if holding the item ever needs more than that. Porous bread seals but holds less
  firmly. Release gives a gentle blow-off puff.
* **Food:** bread slices are rigid bodies (6 g). Ham, cheese and lettuce are MuJoCo *flex* cloth with
  bending stiffness: they sag, drape over the bread and fold.
* **Realism:** these are on by default (`--no-realism` turns them off):
  * random placement of every item and the plate each episode;
  * about 1° servo calibration error, so the arm lands a few millimetres from where it believes it is;
  * camera calibration error in `locate`;
  * sensor noise on the images.

  The model only gets encoder-based kinematics, the vacuum-sensor reading and the gripper servo's
  position and load. It never gets object positions.

---

## What the AI sees

Every turn the model gets the **left** and **right** exterior cameras (rendered at 1280×960, sent as
640×480 with pixel rulers on the borders) and **automatic close-ups around the tool**, plus any crops or
zooms it asked for. Images from the two most recent turns stay in context; the full text and tool
history is kept for the whole episode.

![What the agent saw after turn 19](docs/images/agent_view_turn19.jpg)

*What Claude Haiku 5.5 saw after turn 19: the suction cup sitting on the pink ham slice. Its response
below the images was to press 3 mm lower, which sealed the ham.*

`python3 tools/agent_view_gallery.py harness/runs/<run>` builds a page like this for every turn of a run.

---

## The tools

| Tool | What it does |
|---|---|
| `move_to(x, y, z, yaw_deg?)` | Move the TCP to a point (metres, robot frame), tool pointing down. Bounded IK, executed as joint-position chunks, **no collision checking**. |
| `move_pose(x, y, z, yaw_deg, tilt_deg)` | Same, with an orientation (5-DOF arm: best effort). |
| `move_path(waypoints[])` | Several moves in sequence. |
| `set_gripper(opening_mm)` | Finger opening, 0 to about 80 mm. |
| `set_suction(extended)` | Extend or retract the suction cup. The TCP follows the active tool. |
| `hold()` / `release()` | Pump on/off (cup extended) or close/open the fingers (cup retracted). |
| `locate(left, right)` / `locate_many(points[])` | Stereo triangulation: the model picks the **same point** in both camera images and gets its 3D position. Geometry only, no learned perception. |
| `crop(...)` / `zoom(...)` | Inspect part of an image at higher resolution. Points picked in a crop can be passed to `locate`. |
| `observe()` / `finish(summary)` | Fresh images / end the episode. |

### A real tool call

Turn 20 of the Haiku run. The model had just failed to seal on the ham three times and decided to press
lower:

```json
{
  "content": "The cup is now centred over the ham at z≈0.004, but the pump still reads \"no seal\". I'll press a little lower, to z≈0.001, and try the pump again.",
  "tool_calls": [
    { "type": "function", "function": { "name": "move_to", "arguments": "{\"x\": 0.1559, \"y\": -0.1199, \"z\": 0.001}" } },
    { "type": "function", "function": { "name": "hold", "arguments": "{}" } }
  ]
}
```

What the simulator returned:

```json
{
  "name": "move_to",
  "result": {
    "waypoints": [{ "target": [0.1559, -0.1199, 0.001], "reached_pos": [0.1558, -0.1198, 0.0009],
                    "error_mm": 0.1, "orientation_error_deg": 1.7, "status": "reached" }],
    "state": {
      "tcp_m": [0.1558, -0.1198, 0.0009],
      "joints_deg": { "shoulder_pan": 46.4, "shoulder_lift": 17.0, "elbow_flex": 4.3,
                      "wrist_flex": 70.5, "wrist_roll": 0.0, "gripper": 20.1 },
      "active_tool": "suction cup (extended)",
      "vacuum_sensor": "sealed (strong vacuum)",
      "finger_opening_mm": 39.7,
      "gripper_servo_load_Nm": 0.0
    }
  }
}
{
  "name": "hold",
  "result": { "vacuum_sensor": "sealed (strong vacuum)", "state": { "...": "same as above" } }
}
```

The `reached_pos` and `tcp_m` values are what the robot *believes* (forward kinematics of its encoder
readings), not the true pose. After these results, the harness attached the new camera images and the
model carried the ham to the plate.

---

## Scoring

Scoring uses the true physics state and is never shown to the model. The score is the fraction of five
checks that pass:

1. A bread slice is on the plate.
2. The ham is on that bread.
3. The cheese is on that bread.
4. The lettuce is on that bread.
5. The second bread slice is on top of the stack.

Whether the fillings are in the order ham → cheese → lettuce is reported separately, as is an
optional human **looks** rating (1–5) stored in each run's `human_rating.json`. Each run's
`result.json` holds the score, turns, wall time, token counts and API cost.

### Results so far

Full table with per-layer results and tool usage: **[LEADERBOARD.md](LEADERBOARD.md)**
(regenerate it with `python3 tools/leaderboard.py`).

| Model | Score | Looks (human) | Turns | Time | Cost | Run |
|---|---|---|---|---|---|---|
| Tencent HY4 Flash (reasoning: high) | **5/5** | ★★★☆☆ 3/5 | 30 | 6 min | $0.008 | [`examples/hy4-flash-sandwich`](examples/hy4-flash-sandwich) |
| MiniMax M3.1 Flash (reasoning: high) | **5/5** | ★★★★★ 5/5 | 49 | 12 min | $0.07 | [`examples/minimax-m3.1-flash-sandwich`](examples/minimax-m3.1-flash-sandwich) |
| Claude Haiku 5.5 (reasoning: high) | **5/5** | ★★★★★ 5/5 | 33 | 12 min | $0.09 | [`examples/haiku-5.5-sandwich`](examples/haiku-5.5-sandwich) |
| DeepSeek V4.1 Flash 1017 (reasoning: high) | **3/5** | ★★★★☆ 4/5 | 71 | 14 min | $0.07 | [`examples/deepseek-v4.1-flash-sandwich`](examples/deepseek-v4.1-flash-sandwich) |
| DeepSeek V4.1 Flash 1214 (reasoning: high) | **2/5** | N/A (DNF) | 80 (limit, DNF) | 23 min | $0.12 | [`examples/deepseek-v4.1-flash-1214-sandwich`](examples/deepseek-v4.1-flash-1214-sandwich) |

**Looks (human)** is a separate, subjective rating of how well put together the finished sandwich looks:
alignment, neatness, nothing hanging off. A person judges it by eye from the final render. It doesn't
change the ranking, which uses the physics score. It records what the physics checks can't: HY4 Flash
passes every check, but its stack is visibly askew, while Haiku's is neat.

**Tencent HY4 Flash** got a first-try suction seal on four of the five items. Every carry was one
`move_path` (up, across, down), with low releases of 1.6–3.4 cm, and it finished in half Haiku's time
for less than a tenth of the cost.

![Tencent HY4 Flash building the sandwich (EEVEE render)](docs/images/hy4.gif)

*Tencent HY4 Flash's 5/5 run, rendered with EEVEE at 2× speed. Full video:
[`examples/hy4-flash-sandwich/animation_eevee.mp4`](examples/hy4-flash-sandwich/animation_eevee.mp4).*

**MiniMax M3.1 Flash** made the neatest-looking sandwich alongside Haiku: every layer is within about
1.4 cm of the same centre, in the right order. It spent its first ~18 turns only triangulating before
touching anything, then used suction for every item.

![MiniMax M3.1 Flash building the sandwich (EEVEE render)](docs/images/minimax-m3.1.gif)

*MiniMax M3.1 Flash's 5/5 run, rendered with EEVEE at 2× speed. Full video:
[`examples/minimax-m3.1-flash-sandwich/animation_eevee.mp4`](examples/minimax-m3.1-flash-sandwich/animation_eevee.mp4).*

**DeepSeek V4.1 Flash** got the bottom bread, ham and cheese right.
* **Lettuce:** it landed about 3 cm off-centre, with more than half hanging off the stack.
* **Top bread:** it ended up 2.8 cm off-centre (the check allows 2.5 cm).
* **Tool use:** it was the only model to mix tools. It picked the rigid bread with the gripper,
  re-gripping deeper after the first grip slipped. It used suction for the floppy slices, and switched
  the top bread to suction when its finger grip failed.
* **Weakness:** it released slices from 4–5 cm up and judged the stack "correctly layered" from a zoomed
  view, missing the off-centre layers.

![DeepSeek V4.1 Flash building the sandwich (EEVEE render)](docs/images/deepseek.gif)

*DeepSeek V4.1 Flash's run, rendered with EEVEE at 2× speed. Watch the lettuce land off-centre and
hang off the stack. Full video: [`examples/deepseek-v4.1-flash-sandwich/animation_eevee.mp4`](examples/deepseek-v4.1-flash-sandwich/animation_eevee.mp4).*

**DeepSeek V4.1 Flash 1214** did not finish (DNF): it hit the 80-turn limit while lifting the cheese,
with the bottom bread on the plate and the ham on it. It has no looks rating, since there is no finished
sandwich to judge.
* **Self-correction:** unlike 1017, it noticed its own mistakes. When the ham's release pushed the
  bottom bread about 4 cm off the plate, it moved the ham back to the mat, re-centred the bread and
  placed the ham again, flat and centred.
* **Weakness:** each recovery cost about 30 turns, and it spent its first 20 turns only measuring. The
  blow-off puff on release kept shoving the light, floppy slices around.

![DeepSeek V4.1 Flash 1214 attempting the sandwich (EEVEE render)](docs/images/deepseek-1214.gif)

*DeepSeek V4.1 Flash 1214's run, rendered with EEVEE at 2× speed. Watch the ham's release drag the bread
off-centre, and the recovery. Full video: [`examples/deepseek-v4.1-flash-1214-sandwich/animation_eevee.mp4`](examples/deepseek-v4.1-flash-1214-sandwich/animation_eevee.mp4).*

#### What the successful run cost

The whole 5/5 run cost **$0.0905** in API calls (from its `result.json`):

| | Tokens | Price (Claude Haiku 5.5 on OpenRouter) | Cost |
|---|---|---|---|
| Input (prompt) | 763,158 | $0.10 per million | $0.0763 |
| Output (completion, incl. 20,165 reasoning) | 28,390 | $0.50 per million | $0.0142 |
| **Total** | | | **$0.0905** |

* That is about **$0.003 per turn** over 33 turns, and about 12 minutes of wall time. Most of the time
  goes to rendering camera images and the model's thinking, not to the motion: the arm only moved for
  about 66 seconds.
* **Input dominates.** Every turn re-sends the conversation: the system prompt and tool definitions,
  the full text and tool history, and the images from the last two turns. That's 4 images per
  observation (two cameras plus two tool close-ups), each a few hundred to about a thousand tokens. So
  each turn sends about 23k input tokens on average, and the amount grows slowly as the history gets
  longer.
* **Output is small:** short comments and tool calls, plus the model's hidden reasoning (high effort,
  about 610 tokens per turn, 20k in total).
* Cost scales with turns and with the model's prices. A model that is 10× more expensive per token, or
  that needs 3× more turns, costs proportionally more. Every run's `result.json` records its tokens and
  cost, and `transcript.jsonl` logs the usage of every call.

Earlier runs used older builds of the simulator, which had physics bugs since fixed, so their scores
are not comparable. Pull requests with new runs are welcome: include the `result.json` and the
`transcript.jsonl`.

---

## Quick start

**Requirements:**
* Blender 5.x on your `PATH` (or `BLENDER=/path/to/blender`).
* Python 3.10+ with Pillow for the harness.
* An NVIDIA RTX GPU is recommended: Cycles uses OptiX. It falls back to CUDA or CPU, but the viewport
  and the camera renders get much slower.
* An OpenRouter API key for running models.

```bash
git clone https://github.com/zjs81/sandwich-bench && cd sandwich-bench
./setup.sh                                   # installs MuJoCo into Blender's Python (inside this repo)
python3 -m pip install -r requirements.txt   # Pillow for the harness

# 1) Just play with the arm: physics + RTX viewport, sidebar tab "SO-101"
./run_blender.sh -- --task sandwich

# 2) Let a model try (opens Blender so you can watch; add --headless to run without a window)
export OPENROUTER_API_KEY=sk-or-...
./run_agent.sh anthropic/claude-haiku-5.5 sandwich --reasoning high
```

Each run is saved to `harness/runs/<time>_<task>_<model>/`:
* `transcript.jsonl`: every message and tool call
* `turnNNN_view*.jpg`: exactly what the model saw
* `result.json`: score, turns, tokens, cost
* `recording.npz`: every physics frame

Useful options:
* `--max-turns`, `--time-limit` (seconds), `--samples` (render samples per camera image)
* `--seed` (repeatable scenes), `--no-realism`
* `--instruction "..."` for a custom task

`touch harness/runs/STOP` ends a run cleanly, still scoring it and saving the recording. Delete the file
before the next run.

There's also a **cubes** task (`./run_agent.sh <model> cubes`): stack three cubes using the gripper only.

### Local models (llama.cpp, Unsloth, vLLM, Ollama…)

Any OpenAI-compatible server with vision and tool calling works. For llama.cpp, start `llama-server` with
the model's `--mmproj` and `--jinja`, plus a large enough `-c` context: runs need tens of thousands of
tokens.

```bash
python3 harness/run_agent.py --base-url http://127.0.0.1:8080/v1 --model <name your server reports> --task sandwich
# if the server needs a key:  --api-key ...  or  export LLM_API_KEY=...   (your OpenRouter key is never sent to it)
```

The model's thinking is recorded whether the server returns it as `reasoning` or `reasoning_content`.

Options for small context windows:
* `--view-size 448x336`
* `--no-closeups`
* `--max-history-turns N`

These change what the model sees, so label any results that use them. The leaderboard uses the
defaults. Also keep GPU memory in mind: the camera renders need about 1–2 GB of VRAM next to your model.
Switching the Blender viewport to Solid shading frees the viewport's share, and the model still gets
the same Cycles renders.

### Render a run as a video

```bash
blender -b --python blender/render_recording.py -- --run harness/runs/<run>            # MP4, hero camera
blender -b --python blender/render_recording.py -- --run harness/runs/<run> --camera left --res 1920x1080 --samples 64 --every 1
blender -b --python blender/render_recording.py -- --run harness/runs/<run> --engine eevee   # ~10x faster EEVEE render
blender --python blender/render_recording.py -- --run harness/runs/<run> --gui         # scrub it in Blender; tool calls are timeline markers
```

---

## Toward a real robot

The harness only talks to the simulator through a small JSON protocol over localhost (authenticated by a
per-session token stored in a private per-user folder): `move`,
`gripper`, `suction`, `hold`, `release`, `triangulate`, `observe`, `state` (see
`blender/agent_server.py`). The skills use the robot's own URDF and the readings a real SO-101 provides.
A real-hardware backend would implement the same commands with:
* the LeRobot SO-101 follower driver;
* two calibrated USB cameras;
* a small vacuum pump with a pressure sensor.

The harness and the model prompts would carry over unchanged.

---

## Repository layout

```
blender/
  sim_core.py           MuJoCo model + physics: IK, servos, suction, cloth, scoring, recording
  so101_sim.py          Blender scene: materials, cameras, live viewport, sidebar UI, keyboard teleop
  agent_server.py       skill server the harness talks to (runs inside Blender)
  render_recording.py   replay a run's recording and render it to MP4
  so101/                official SO-101 MJCF + CAD meshes (Apache-2.0, TheRobotStudio)
harness/run_agent.py    the agent loop (OpenRouter, tools, context, logging, scoring)
tools/agent_view_gallery.py   per-turn gallery of what the model saw
examples/               a complete example run (transcript, result, videos)
public/                 HDRIs and textures (CC0) + SO-101 meshes for the web viewer
index.html, src/        a lightweight browser viewer of the arm (three.js, WebGPU path tracing, no physics)
```

## Credits and licenses

Code: MIT (see `LICENSE`). SO-101 model and meshes © TheRobotStudio, Apache-2.0. HDRIs and textures
from Poly Haven, CC0. Physics: MuJoCo (Apache-2.0). See `THIRD_PARTY_NOTICES.md`.
