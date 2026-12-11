#!/usr/bin/env python3
"""Agentic harness: drive the SO-101 Blender/MuJoCo simulator with an OpenRouter vision model.

Design (after "silos-0"-style skill harnesses):
  * Action generator = an 8-tool skill library called by the model:
      move_to, move_pose, move_path   (TCP position/orientation targets -> bounded IK -> joint chunks,
                                       no collision checking)
      set_gripper, hold, release
      locate, locate_many             (stereo triangulation from image points the model picks in the
                                       two exterior cameras; geometry only, no learned perception)
  * Image tools: crop / zoom (model-callable), plus automatic fingertip close-up crops.
  * Context: images from the two most recent model turns; full text + tool history.

Usage:
  export OPENROUTER_API_KEY=...
  ./run_blender.sh -- --task sandwich --agent          # GUI, watch it live (or use -b for headless)
  python3 harness/run_agent.py --model openai/gpt-5.1 --task sandwich

To end a run cleanly (it still scores and saves the recording): touch harness/runs/STOP
(or <run dir>/STOP). Delete harness/runs/STOP before the next run.
"""
import argparse
import base64
import datetime as dt
import io
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

VIEW_W, VIEW_H = 640, 480  # what the model sees (the server renders 1280x960)
SCALE = 2.0  # model pixel -> render pixel (1280 / VIEW_W)
CLOSEUPS = True

TASKS = {
    "sandwich": (
        "Make a sandwich on the white plate. Final stack from the bottom: one slice of bread on the plate, "
        "then the ham (pink), then the cheese (orange), then the lettuce (green), then the second slice of bread on top. "
        "The ham, cheese and lettuce are thin, floppy slices (cloth-like). Call finish when the sandwich is done."
    ),
    "cubes": "Stack the blue cube on top of the red cube, then put the green cube on top of the blue cube. Call finish when done.",
}

SYSTEM = """You control a real-scale SO-101 robot arm (5-DOF + parallel gripper) on a desk, through tools.

COORDINATES (metres): robot base at the origin. +x points straight out in front of the robot, +y to the robot's left,
+z up. The desk/mat surface is z = 0.0015. The green cutting mat has a 1 cm grid (thicker lines every 5 cm) and is
centred at x = 0.14, y = 0. The arm reaches roughly 0.10-0.32 m from the base.

{TOOL}

PERCEPTION: you see two exterior cameras, "left" and "right" (photorealistic renders, 640x480, with pixel rulers on
the borders), plus automatic close-up crops around the fingertips. To get 3D coordinates of something, pick the SAME
physical point in both images and call locate (or locate_many). It triangulates geometrically; ray_gap_mm tells you how
consistent your two picks were (small = good). You can also call crop/zoom to inspect a region at higher resolution;
crops have ids and you can pass a crop id with a point so it is mapped back to the full image.

MOTION: moves run bounded inverse kinematics with NO collision checking, so plan safe paths: lift up (z >= 0.06) before
travelling sideways, and descend vertically onto targets. Each motion result reports the reached position and an
error; large errors mean unreachable or blocked. Work step by step and check the images after every action.
"""


class ModelAPIError(Exception):
    pass


TOOL_TEXT = {
    "jaw": """GRIPPER: a parallel gripper (one fixed finger, one swinging finger). Positions you command are for the TCP, the
point centred between the two finger pads; the fingertips extend about 12 mm below it when pointing down. The TCP sits at
the centre of the current opening, so set the opening (set_gripper) BEFORE moving in. Max opening is about 80 mm. To pick
something: open wider than it, put the TCP so the object is between the pads, then hold. hold closes the fingers; you
only learn from the gripper servo whether it stalled on something (opening + load), exactly like the real robot. Grip is
pure friction: a bad grasp slips. release opens the fingers. yaw_deg sets the horizontal direction along which the
fingers close, measured from +x towards +y (0 = along x, 90 = along y); omit it to keep the current wrist roll.""",
    "suction": """TOOLS: a parallel gripper (one fixed finger, one swinging finger; max opening ~80 mm) AND an 18 mm silicone
suction cup on a small linear actuator (Actuonix L12, 30 mm stroke) clamped to the outside of the fixed finger, with a
vacuum pump. The cup starts RETRACTED (2 cm above the fingertips, out of the way); set_suction(extended=true) lowers it
8 mm below the fingertips (~1.3 s), set_suction(extended=false) raises it. The TCP you command follows the active tool:
the centre of the cup lip while the cup is extended, otherwise the point between the finger pads (fingertips ~12 mm below
it). hold/release act on the active tool: cup extended -> pump on/off (with a blow-off puff on release); cup retracted ->
close/open the fingers.
SUCTION: put the cup over the CENTRE of a flat item, descend until the lip presses onto the top surface (aim at the
surface or 1-2 mm into it; the actuator gives a little), then hold. The vacuum sensor reports "sealed", "partial seal"
(lip partly off the item: it will likely drop) or "no seal". Thin floppy slices and smooth surfaces seal well; porous
bread seals but holds less firmly.
GRIPPER: retract the cup first. Set the opening wider than the object BEFORE moving in, put the TCP so the object is
between the pads, then hold. You only learn from the servo whether it stalled on something (opening + load). Grip is pure
friction. yaw_deg sets the horizontal direction along which the fingers close (0 = along x, 90 = along y).""",
}

# ------------------------------------------------------------------ sim client
class SimClient:
    def __init__(self, host, port):
        for _ in range(120):
            try:
                self.sock = socket.create_connection((host, port), timeout=600)
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit(f"Could not connect to the simulator at {host}:{port}. Start it with: ./run_blender.sh -- --task <task> --agent")
        self.f = self.sock.makefile("rwb")
        self.n = 0
        tok_file = os.path.join(os.environ.get("XDG_RUNTIME_DIR") or os.path.join(os.path.expanduser("~"), ".cache"), "sandwich-bench", "agent_token")
        try:
            with open(tok_file) as fh:
                self.token = fh.read().strip()
        except OSError:
            raise SystemExit(f"No agent token at {tok_file}: start the simulator with --agent first.")

    def call(self, cmd, **args):
        self.n += 1
        self.f.write((json.dumps({"id": self.n, "cmd": cmd, "args": args, "token": self.token}) + "\n").encode())
        self.f.flush()
        r = json.loads(self.f.readline())
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        return r["result"]


# ------------------------------------------------------------------ images
_font = None


def font(size=12):
    global _font
    if _font is None:
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
            if os.path.exists(p):
                _font = ImageFont.truetype(p, size)
                break
        else:
            _font = ImageFont.load_default()
    return _font


def add_rulers(img, step=40):
    """Tick marks + labels on all borders so the model can read pixel coordinates."""
    d = ImageDraw.Draw(img)
    w, h = img.size
    for x in range(0, w, step):
        L = 10 if x % (step * 2) == 0 else 5
        d.line([(x, 0), (x, L)], fill=(255, 255, 255), width=1)
        d.line([(x, h - L), (x, h)], fill=(255, 255, 255), width=1)
        if x % (step * 2) == 0 and x:
            d.text((x + 2, 1), str(x), fill=(255, 255, 0), font=font())
    for y in range(0, h, step):
        L = 10 if y % (step * 2) == 0 else 5
        d.line([(0, y), (L, y)], fill=(255, 255, 255), width=1)
        d.line([(w - L, y), (w, y)], fill=(255, 255, 255), width=1)
        if y % (step * 2) == 0 and y:
            d.text((2, y + 1), str(y), fill=(255, 255, 0), font=font())
    return img


def to_data_url(img, quality=88):
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


class Vision:
    """Holds the latest full-resolution renders, makes model views, crops and zooms."""

    def __init__(self, run_dir):
        self.full = {}
        self.crops = {}
        self.n_crops = 0
        self.run_dir = run_dir
        self.n_obs = 0

    def ingest(self, obs, noise=0.0):
        self.full = {k: Image.open(io.BytesIO(base64.b64decode(v))).convert("RGB") for k, v in obs["images"].items()}
        if noise > 0:
            # camera sensor noise (the renders are otherwise perfectly clean)
            import random

            for k, im in self.full.items():
                n = Image.effect_noise(im.size, noise * 255).convert("L")
                self.full[k] = Image.blend(im, Image.merge("RGB", (n, n, n)), 0.06)
        self.fingertips = obs.get("fingertips", {})
        self.n_obs += 1
        for k, im in self.full.items():
            im.save(os.path.join(self.run_dir, f"obs{self.n_obs:03d}_{k}.jpg"), quality=90)

    def views(self):
        out = []
        for k in ("left", "right"):
            if k in self.full:
                v = add_rulers(self.full[k].resize((VIEW_W, VIEW_H), Image.LANCZOS))
                out.append((f"camera '{k}' ({VIEW_W}x{VIEW_H})", v))
        for k, ft in (self.fingertips.items() if CLOSEUPS else []):
            r = max(60, ft["radius_px"])
            box = (ft["u"] - r, ft["v"] - r, ft["u"] + r, ft["v"] + r)
            try:
                out.append(self.make_crop(k, box, label=f"tool close-up, camera '{k}'"))
            except ValueError:
                pass  # the tool is outside this camera's view: no close-up
        return out

    def make_crop(self, cam, box_full, label, out_size=320):
        x0, y0, x1, y1 = [int(round(v)) for v in box_full]
        W, H = self.full[cam].size
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError("crop region is empty or outside the image")
        self.n_crops += 1
        cid = f"c{self.n_crops}"
        crop = self.full[cam].crop((x0, y0, x1, y1))
        s = out_size / max(crop.size)
        crop = crop.resize((max(1, int(crop.size[0] * s)), max(1, int(crop.size[1] * s))), Image.LANCZOS)
        self.crops[cid] = {"cam": cam, "x0": x0, "y0": y0, "scale": s}
        add_rulers(crop, step=40)
        return (f"{label} [crop id {cid}: {crop.size[0]}x{crop.size[1]} px, covers {cam} view x {x0 / SCALE:.0f}-{x1 / SCALE:.0f}, y {y0 / SCALE:.0f}-{y1 / SCALE:.0f}]", crop)

    def to_full(self, cam, pt):
        """Model point -> full-res render pixel. pt = {x, y, crop_id?} in model view pixels or crop pixels."""
        if pt.get("crop_id"):
            c = self.crops[pt["crop_id"]]
            if c["cam"] != cam:
                raise ValueError(f"crop {pt['crop_id']} is from camera {c['cam']}, not {cam}")
            return [c["x0"] + pt["x"] / c["scale"], c["y0"] + pt["y"] / c["scale"]]
        return [pt["x"] * SCALE, pt["y"] * SCALE]


# ------------------------------------------------------------------ tools
def _num(desc):
    return {"type": "number", "description": desc}


POS = {"x": _num("metres"), "y": _num("metres"), "z": _num("metres")}
PT = {
    "type": "object",
    "properties": {"x": _num("pixel x"), "y": _num("pixel y"), "crop_id": {"type": "string", "description": "optional: id of a crop these pixels refer to"}},
    "required": ["x", "y"],
}


def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": required}}}


TOOLS = [
    fn("move_to", "Move the TCP (between the finger pads) to a position, fingers pointing down. Optional yaw_deg rotates the fingers about vertical.", {**POS, "yaw_deg": _num("optional finger yaw, degrees")}, ["x", "y", "z"]),
    fn("move_pose", "Move the TCP to a position with an orientation: yaw_deg about vertical, tilt_deg = approach tilt outward from straight down (5-DOF arm: best effort).", {**POS, "yaw_deg": _num("degrees"), "tilt_deg": _num("degrees, 0 = straight down")}, ["x", "y", "z"]),
    fn(
        "move_path",
        "Move the TCP through a sequence of waypoints in order (e.g. lift, travel, descend).",
        {"waypoints": {"type": "array", "items": {"type": "object", "properties": {**POS, "yaw_deg": _num("optional"), "tilt_deg": _num("optional")}, "required": ["x", "y", "z"]}}},
        ["waypoints"],
    ),
    fn("set_gripper", "Set the finger opening in millimetres (0-80). Do this before approaching an object.", {"opening_mm": _num("finger opening, mm")}, ["opening_mm"]),
    fn("set_suction", "Extend or retract the suction cup on its linear actuator (if the robot has one). Extended: the cup is the active tool; retracted: the gripper is.", {"extended": {"type": "boolean"}}, ["extended"]),
    fn("hold", "Grasp: close the fingers (gripper) or switch the vacuum pump on (suction cup). Reports the gripper/vacuum sensor reading.", {}, []),
    fn("release", "Let go: open the fingers (gripper) or switch the vacuum off (suction cup).", {"opening_mm": _num("optional finger opening after release, mm (gripper only)")}, []),
    fn(
        "locate",
        "Triangulate the 3D position (metres) of ONE physical point you identified in both exterior cameras.",
        {"left": {**PT, "description": "the point in the 'left' camera image (or a crop of it)"}, "right": {**PT, "description": "the same point in the 'right' camera image (or a crop of it)"}},
        ["left", "right"],
    ),
    fn(
        "locate_many",
        "Triangulate several points at once. Each item: the same physical point picked in both cameras.",
        {"points": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}, "left": PT, "right": PT}, "required": ["left", "right"]}}},
        ["points"],
    ),
    fn(
        "crop",
        "Inspect a rectangular region of a camera image at higher resolution (returns an image with a crop id).",
        {"camera": {"type": "string", "enum": ["left", "right"]}, "x0": _num("px"), "y0": _num("px"), "x1": _num("px"), "y1": _num("px")},
        ["camera", "x0", "y0", "x1", "y1"],
    ),
    fn(
        "zoom",
        "Zoom into a camera image around a point (factor 2-6). Returns an image with a crop id.",
        {"camera": {"type": "string", "enum": ["left", "right"]}, "x": _num("px"), "y": _num("px"), "factor": _num("2-6")},
        ["camera", "x", "y"],
    ),
    fn("observe", "Get fresh camera images (images are attached automatically after every action anyway).", {}, []),
    fn("finish", "Declare the task finished (or that you give up).", {"summary": {"type": "string"}}, ["summary"]),
]
MOTION_TOOLS = {"move_to", "move_pose", "move_path", "set_gripper", "set_suction", "hold", "release"}


class Agent:
    def __init__(self, args):
        self.a = args
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = os.path.join(args.runs, f"{stamp}_{args.task}_{re.sub(r'[^A-Za-z0-9._-]+', '_', args.model)}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.sim = SimClient(args.host, args.port)
        self.vis = Vision(self.run_dir)
        self.local = bool(args.base_url) and "openrouter.ai" not in args.base_url
        self.url = (args.base_url.rstrip("/") if args.base_url else "https://openrouter.ai/api/v1") + "/chat/completions"
        # never send the OpenRouter key to a different server
        self.key = args.api_key or os.environ.get("LLM_API_KEY") or (None if self.local else os.environ.get("OPENROUTER_API_KEY"))
        if not self.key and not self.local:
            raise SystemExit("Set OPENROUTER_API_KEY (or use --base-url for a local OpenAI-compatible server)")
        self.messages = []
        self.image_turn = {}  # message index -> model turn the images belong to
        self.cost = 0.0
        self.lost_s = 0.0  # wall time lost to failed/retried API requests (network), excluded from the run's time
        self.tokens = {"prompt": 0, "completion": 0}
        self.log = open(os.path.join(self.run_dir, "transcript.jsonl"), "w")

    # -------------------------------------------------- logging
    def record(self, kind, **data):
        self.log.write(json.dumps({"t": round(time.time(), 2), "kind": kind, **data}) + "\n")
        self.log.flush()

    def say(self, *a):
        print(*a, flush=True)

    # -------------------------------------------------- tool execution
    def run_tool(self, name, args):
        """Returns (text_result, extra_images[list of (label, PIL)])."""
        sim, vis = self.sim, self.vis
        if name in ("move_to", "move_pose"):
            wp = {"pos": [args["x"], args["y"], args["z"]], "yaw_deg": args.get("yaw_deg"), "tilt_deg": args.get("tilt_deg")}
            return json.dumps(sim.call("move", waypoints=[wp])), []
        if name == "move_path":
            wps = [{"pos": [w["x"], w["y"], w["z"]], "yaw_deg": w.get("yaw_deg"), "tilt_deg": w.get("tilt_deg")} for w in args["waypoints"]]
            return json.dumps(sim.call("move", waypoints=wps)), []
        if name == "set_gripper":
            return json.dumps(sim.call("gripper", opening_mm=float(args["opening_mm"]))), []
        if name == "set_suction":
            return json.dumps(sim.call("suction", extended=bool(args.get("extended", True)))), []
        if name == "hold":
            return json.dumps(sim.call("hold")), []
        if name == "release":
            return json.dumps(sim.call("release", **({"opening_mm": args["opening_mm"]} if args.get("opening_mm") else {}))), []
        if name in ("locate", "locate_many"):
            items = [args] if name == "locate" else args["points"]
            pts = [{"left": vis.to_full("left", p["left"]), "right": vis.to_full("right", p["right"])} for p in items]
            res = sim.call("triangulate", points=pts)["points"]
            for it, r in zip(items, res):
                if r and it.get("label"):
                    r["label"] = it["label"]
            return json.dumps(res[0] if name == "locate" else res), []
        if name == "crop":
            box = [args["x0"] * SCALE, args["y0"] * SCALE, args["x1"] * SCALE, args["y1"] * SCALE]
            label, img = vis.make_crop(args["camera"], box, "crop")
            return f"crop returned: {label}", [(label, img)]
        if name == "zoom":
            f = min(6.0, max(2.0, float(args.get("factor", 3))))
            hw, hh = VIEW_W / f / 2 * SCALE, VIEW_H / f / 2 * SCALE
            cx, cy = args["x"] * SCALE, args["y"] * SCALE
            label, img = vis.make_crop(args["camera"], (cx - hw, cy - hh, cx + hw, cy + hh), f"zoom x{f:g}", out_size=640)
            return f"zoom returned: {label}", [(label, img)]
        if name == "observe":
            return "fresh images attached", []
        raise ValueError(f"unknown tool {name}")

    def observation_message(self, turn, header, extra=()):
        obs = self.sim.call("observe", samples=self.a.samples)
        self.vis.ingest(obs, noise=0.0 if self.a.no_realism else 0.25)
        parts = [{"type": "text", "text": header + f"\nRobot state: {json.dumps(obs['state'])}"}]
        for j, (label, img) in enumerate(list(self.vis.views()) + list(extra)):
            img.save(os.path.join(self.run_dir, f"turn{turn:03d}_view{j}.jpg"), quality=85)
            parts.append({"type": "text", "text": label})
            parts.append({"type": "image_url", "image_url": {"url": to_data_url(img)}})
        self.image_turn[len(self.messages)] = turn
        self.messages.append({"role": "user", "content": parts})

    # -------------------------------------------------- context management
    def context(self, turn):
        """Keep images only from the two most recent model turns; text history is kept in full
        (or only the last --max-history-turns turns, for small local models)."""
        msgs = list(enumerate(self.messages))
        if self.a.max_history_turns:
            # keep the task + initial observation, then the last N assistant turns with their tool results/images
            starts = [i for i, m in msgs if m["role"] == "assistant"]
            if len(starts) > self.a.max_history_turns:
                cut = starts[-self.a.max_history_turns]
                head = [(i, m) for i, m in msgs if i < starts[0]]
                msgs = head + [(i, m) for i, m in msgs if i >= cut]
        out = []
        for i, m in msgs:
            if i in self.image_turn and self.image_turn[i] < turn - 2 and isinstance(m["content"], list):
                parts = [p if p["type"] == "text" else {"type": "text", "text": "[older image removed]"} for p in m["content"]]
                out.append({**m, "content": parts})
            else:
                out.append(m)
        return out

    # -------------------------------------------------- model call
    def chat(self, turn):
        body = {
            "model": self.a.model,
            "messages": [{"role": "system", "content": SYSTEM.replace("{TOOL}", TOOL_TEXT["suction" if self.a.task == "sandwich" else "jaw"]).replace("640x480", f"{VIEW_W}x{VIEW_H}")}] + self.context(turn),
            "tools": TOOLS,
            "tool_choice": "auto",
            "max_tokens": self.a.max_tokens,
        }
        if not self.local:
            body["usage"] = {"include": True}  # OpenRouter cost reporting
        if self.a.reasoning and not self.local:
            body["reasoning"] = {"effort": self.a.reasoning}
        if self.a.temperature is not None:
            body["temperature"] = self.a.temperature
        data = json.dumps(body).encode()
        for attempt in range(6):
            t_attempt = time.time()
            headers = {"Content-Type": "application/json"}
            if self.key:
                headers["Authorization"] = f"Bearer {self.key}"
            if not self.local:
                headers["X-Title"] = "SO-101 sim agent harness"
            req = urllib.request.Request(self.url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    resp = json.loads(r.read())
                if "error" in resp:
                    raise RuntimeError(resp["error"])
                u = resp.get("usage", {})
                self.record("usage", usage=u)
                self.cost += float(u.get("cost") or 0)
                self.tokens["prompt"] += u.get("prompt_tokens", 0)
                self.tokens["completion"] += u.get("completion_tokens", 0)
                return resp["choices"][0]["message"]
            except (urllib.error.URLError, RuntimeError, TimeoutError) as e:
                detail = e.read().decode()[:500] if isinstance(e, urllib.error.HTTPError) else str(e)[:500]
                self.say(f"  ! OpenRouter error (attempt {attempt + 1}): {detail}")
                if isinstance(e, urllib.error.HTTPError) and e.code in (400, 401, 402, 403, 404):
                    raise ModelAPIError(f"HTTP {e.code}: {detail}")
                time.sleep(min(60, 3 * 2**attempt))
                # time lost to a failed request + its retry wait is not the model's time
                self.lost_s += time.time() - t_attempt
                self.record("api_failure", attempt=attempt + 1, detail=detail[:300], lost_s=round(time.time() - t_attempt, 1))
        raise ModelAPIError("OpenRouter kept failing")

    # -------------------------------------------------- episode
    def run(self):
        a = self.a
        self.say(f"run dir: {self.run_dir}")
        self.sim.call("reset", realism=not a.no_realism, seed=a.seed)
        task_text = a.instruction or TASKS[a.task]
        self.record("start", model=a.model, task=a.task, instruction=task_text, args=vars(a))
        self.messages.append({"role": "user", "content": f"TASK: {task_text}"})
        self.observation_message(0, "Initial observation.")
        finished, summary, t0 = False, "", time.time()
        nudges = 0
        stop_reason = "max_turns"
        turn = 0
        for turn in range(1, a.max_turns + 1):
            if os.path.exists(os.path.join(self.run_dir, "STOP")) or os.path.exists(os.path.join(os.path.dirname(self.run_dir), "STOP")):
                stop_reason = "stopped by user (STOP file)"
                self.say(stop_reason)
                break
            try:
                msg = self.chat(turn)
            except ModelAPIError as e:
                stop_reason = f"model API error: {e}"[:400]
                self.say("stopping:", stop_reason)
                break
            calls = msg.get("tool_calls") or []
            text = (msg.get("content") or "").strip()
            keep = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                keep["tool_calls"] = calls
            if msg.get("reasoning_details"):
                keep["reasoning_details"] = msg["reasoning_details"]
            self.messages.append(keep)
            # OpenRouter returns thinking as "reasoning"; llama.cpp / vLLM style servers as "reasoning_content"
            reasoning = msg.get("reasoning") or msg.get("reasoning_content")
            self.record("assistant", turn=turn, content=text, tool_calls=calls, reasoning=reasoning)
            if text:
                self.say(f"[{turn}] model: {text[:300]}")
            if not calls:
                nudges += 1
                if nudges > 2:
                    break
                self.messages.append({"role": "user", "content": "Continue by calling a tool (call finish when the task is complete)."})
                continue
            nudges = 0
            extra, moved = [], False
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if name == "finish":
                    finished, summary = True, args.get("summary", "")
                    result = "ok"
                else:
                    try:
                        result, imgs = self.run_tool(name, args)
                        extra += imgs
                        moved |= name in MOTION_TOOLS
                    except Exception as e:
                        result = f"ERROR: {e}"
                self.say(f"[{turn}]   {name}({json.dumps(args)[:160]}) -> {str(result)[:200]}")
                self.record("tool", turn=turn, name=name, args=args, result=result)
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": str(result)})
            if finished:
                stop_reason = "model called finish"
                break
            names = {c["function"]["name"] for c in calls}
            if moved or "observe" in names or extra:
                try:
                    self.observation_message(turn, "Observation after your actions." if moved else "Requested images.", extra)
                except RuntimeError as e:  # simulator/renderer failure (e.g. GPU out of memory): end the run cleanly
                    stop_reason = f"simulator error: {e}"[:400]
                    self.say("stopping:", stop_reason)
                    break
            if time.time() - t0 - self.lost_s > a.time_limit:
                self.say("time limit reached")
                stop_reason = "time limit"
                break
        # ---- scoring (privileged, never shown to the model)
        result = self.sim.call("evaluate")
        try:
            self.sim.call("save_recording", path=os.path.join(self.run_dir, "recording.npz"))
            self.say(f"recording saved; render it with: blender -b --python blender/render_recording.py -- --run {self.run_dir}")
        except Exception as e:
            self.say("could not save recording:", e)
        try:
            self.observation_message(a.max_turns + 1, "final")  # saves final renders
        except Exception as e:
            self.say("final render failed:", e)
        summary_out = {
            "model": a.model,
            "task": a.task,
            "finished_by_model": finished,
            "stop_reason": stop_reason,
            "model_summary": summary,
            "turns": turn,
            "wall_s": round(time.time() - t0, 1),
            "active_s": round(time.time() - t0 - self.lost_s, 1),
            "api_lost_s": round(self.lost_s, 1),
            "cost_usd": round(self.cost, 4),
            "tokens": self.tokens,
            "evaluation": result,
        }
        json.dump(summary_out, open(os.path.join(self.run_dir, "result.json"), "w"), indent=2)
        self.record("end", **summary_out)
        self.say(json.dumps({k: v for k, v in summary_out.items() if k != "evaluation"}, indent=2))
        self.say("evaluation:", json.dumps({k: v for k, v in result.items() if k != "positions"}, indent=2))
        return summary_out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model id: an OpenRouter id (e.g. anthropic/claude-haiku-5.5), or whatever your local server calls the model")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint base, e.g. http://127.0.0.1:8080/v1 for llama-server (default: OpenRouter)")
    p.add_argument("--api-key", default=None, help="API key for --base-url servers that need one (or set LLM_API_KEY)")
    p.add_argument("--view-size", default="640x480", help="camera image size sent to the model, e.g. 448x336 for small local models")
    p.add_argument("--no-closeups", action="store_true", help="do not attach the automatic tool close-up crops (fewer images per turn)")
    p.add_argument("--max-history-turns", type=int, default=0, help="keep only the last N turns of history (0 = all); helps small context windows")
    p.add_argument("--task", default="sandwich", choices=sorted(TASKS))
    p.add_argument("--instruction", help="override the task instruction text")
    p.add_argument("--reasoning", default="high", help="reasoning effort (low/medium/high, or '' to omit)")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--max-turns", type=int, default=80)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--time-limit", type=float, default=3600, help="seconds")
    p.add_argument("--samples", type=int, default=24, help="Cycles samples per agent camera render")
    p.add_argument("--seed", type=int, default=None, help="scene randomisation seed (default: random)")
    p.add_argument("--no-realism", action="store_true", help="disable randomised placement, calibration errors and image noise")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--runs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"))
    a = p.parse_args()
    global VIEW_W, VIEW_H, SCALE, CLOSEUPS
    VIEW_W, VIEW_H = map(int, a.view_size.lower().split("x"))
    SCALE = 1280.0 / VIEW_W
    CLOSEUPS = not a.no_closeups
    if not a.reasoning:
        a.reasoning = None
    Agent(a).run()


if __name__ == "__main__":
    main()
