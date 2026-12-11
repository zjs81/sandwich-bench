"""Agent skill server running inside Blender.

JSON-lines over TCP (localhost). The external harness (harness/run_agent.py) connects, and
each request is executed on Blender's main thread. In the GUI the physics advances in real
time so you can watch the agent; with `blender -b` it runs as fast as possible.

Skills (mirrors the 8-tool library: move_to / move_pose / move_path, set_gripper, hold,
release, locate / locate_many):
  move      waypoints [{pos:[x,y,z], yaw_deg?, tilt_deg?}] -> bounded IK -> joint-position chunks
  gripper   opening_mm
  hold      close until stall, attach what is pinched between the fingertips
  release   detach, open
  triangulate  [{left:[u,v], right:[u,v]}] (full-res pixels) -> 3D points
  observe   render the exterior cameras (Cycles/OptiX) + fingertip crop boxes
  evaluate  privileged task score (harness only, never shown to the model)
"""
import base64
import json
import math
import os
import queue
import socket
import tempfile
import threading
import time

import bpy
import numpy as np

from sim_core import angle_for_gap, gap_for_angle

RENDER_W, RENDER_H = 1280, 960
FPS = 60
CHUNK_RAD = 0.25  # max joint change per motion chunk
TMP = tempfile.mkdtemp(prefix="so101_agent_")

_requests = queue.Queue()
_state = {}


# ------------------------------------------------------------------ camera geometry
def cam_model(cam):
    """Pinhole intrinsics + world pose for an agent camera at the render resolution."""
    fx = cam.data.lens / cam.data.sensor_width * RENDER_W
    M = np.array(cam.matrix_world)
    return {"fx": fx, "fy": fx, "cx": RENDER_W / 2, "cy": RENDER_H / 2, "R": M[:3, :3], "t": M[:3, 3]}


def project(cm, p):
    pc = cm["R"].T @ (np.asarray(p) - cm["t"])
    if pc[2] >= 0:
        return None
    return [cm["cx"] + cm["fx"] * pc[0] / -pc[2], cm["cy"] - cm["fy"] * pc[1] / -pc[2], -pc[2]]


def calibrated(cm, err):
    """The camera model the robot *believes* (true pose/intrinsics plus calibration error)."""
    if not err:
        return cm
    from mathutils import Euler

    R = np.array(Euler(err["rot"].tolist()).to_matrix()) @ cm["R"]
    return {**cm, "R": R, "t": cm["t"] + err["t"], "fx": cm["fx"] * err["f"], "fy": cm["fy"] * err["f"]}


def ray(cm, u, v):
    d = np.array([(u - cm["cx"]) / cm["fx"], -(v - cm["cy"]) / cm["fy"], -1.0])
    d = cm["R"] @ d
    return cm["t"], d / np.linalg.norm(d)


def triangulate(c1, uv1, c2, uv2):
    o1, d1 = ray(c1, *uv1)
    o2, d2 = ray(c2, *uv2)
    # closest points between two rays
    w = o1 - o2
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-9:
        return None, None
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


# ------------------------------------------------------------------ rendering
def render(cam, samples=24):
    sc = bpy.context.scene
    r = sc.render
    saved = (sc.camera, r.resolution_x, r.resolution_y, r.resolution_percentage, sc.cycles.samples, r.filepath, r.image_settings.file_format)
    try:
        sc.camera = cam
        r.resolution_x, r.resolution_y, r.resolution_percentage = RENDER_W, RENDER_H, 100
        sc.cycles.samples = samples
        r.image_settings.file_format = "JPEG"
        r.image_settings.quality = 92
        path = os.path.join(TMP, f"{cam.name}.jpg")
        r.filepath = path
        bpy.ops.render.render(write_still=True)
        with open(path, "rb") as f:
            return f.read()
    finally:
        (sc.camera, r.resolution_x, r.resolution_y, r.resolution_percentage, sc.cycles.samples, r.filepath, r.image_settings.file_format) = saved


# ------------------------------------------------------------------ skills (generators: one yield per frame)
def _run_frames(sim, seconds):
    for _ in range(max(1, int(seconds * FPS))):
        sim.step(1 / FPS)
        yield


def _settle(sim, joints=slice(0, 5), tol=0.01, timeout=4.0):
    t = 0.0
    while t < timeout:
        sim.step(1 / FPS)
        t += 1 / FPS
        if sim.settled(tol, joints):
            return True
        yield
    return False


def approach_vector(pos, tilt_deg):
    """Approach direction: straight down at tilt 0, tilting outward (away from the base) as tilt grows."""
    if not tilt_deg:
        return np.array([0.0, 0.0, -1.0])
    rad = np.array([pos[0], pos[1], 0.0])
    n = np.linalg.norm(rad)
    rad = rad / n if n > 1e-6 else np.array([1.0, 0, 0])
    t = math.radians(tilt_deg)
    return np.array([rad[0] * math.sin(t), rad[1] * math.sin(t), -math.cos(t)])


def skill_move(sim, args, out):
    report = []
    for wp in args["waypoints"]:
        target = np.array(wp["pos"], float)
        yaw = math.radians(wp["yaw_deg"]) if wp.get("yaw_deg") is not None else None
        appr = approach_vector(target, wp.get("tilt_deg") or 0.0)
        # bounded IK from several seeds (current command, home pose, a neutral pose); keep the best
        best = None
        seeds = [sim.target.copy(), sim.home.copy(), np.array([math.atan2(target[1], target[0]), 0.0, 0.0, 1.2, sim.target[4], sim.target[5]])]
        for seed in seeds:
            sol = sim.solve_ik(target, iters=250, yaw=yaw, approach=appr, yaw_period=math.pi, seed=seed, w_orient=0.012)
            err = float(np.linalg.norm(sim.ik_data.site_xpos[sim.site] - target))
            dz = sim.ik_data.site_xmat[sim.site].reshape(3, 3)[:, 2]
            orient_err = float(np.linalg.norm(-dz - appr))
            cost = err + 0.01 * orient_err + 0.002 * float(np.abs(sol[:5] - sim.target[:5]).sum())
            if best is None or cost < best[0]:
                best = (cost, sol, err)
        _, sol, ik_err = best
        start = sim.target[:5].copy()
        n_chunks = max(1, int(math.ceil(np.max(np.abs(sol[:5] - start)) / CHUNK_RAD)))
        for k in range(1, n_chunks + 1):
            sim.target[:5] = start + (sol[:5] - start) * k / n_chunks
            yield from _settle(sim, tol=0.05 if k < n_chunks else 0.008, timeout=3.0)
        yield from _run_frames(sim, 0.15)
        got = sim.believed_tcp()  # what the robot knows: FK of its encoder readings
        err = float(np.linalg.norm(got - target))
        dz = -sim.ik_data.site_xmat[sim.site].reshape(3, 3)[:, 2]
        tilt_off = math.degrees(math.acos(float(np.clip(dz @ appr, -1, 1))))
        status = "reached" if err < 0.006 else ("unreachable (closest IK solution)" if ik_err > 0.006 else "blocked or deflected (contact?)")
        report.append({"target": [round(x, 4) for x in target], "reached_pos": [round(float(x), 4) for x in got], "error_mm": round(err * 1000, 1), "orientation_error_deg": round(tilt_off, 1), "status": status})
    out["result"] = {"waypoints": report}


def skill_suction(sim, args, out):
    """Extend/retract the suction cup on its linear actuator (~1.3 s full stroke)."""
    if not sim.has_suction:
        out["result"] = {"note": "no suction tool is fitted for this task"}
        return
    ext = bool(args.get("extended", True))
    sim.set_suction_extended(ext)
    sim.set_tcp_for_gap(gap_for_angle(sim.target[5]))
    yield from _run_frames(sim, 1.5)
    out["result"] = {"suction_cup": "extended (TCP = cup lip)" if ext else "retracted (TCP = between the finger pads)", "slide_mm": round(sim.slide_pos() * 1000, 1)}


def skill_gripper(sim, args, out):
    gap = float(args["opening_mm"]) / 1000.0
    sim.set_tcp_for_gap(gap)  # (stays on the cup lip while the suction cup is extended)
    sim.target[5] = float(np.clip(angle_for_gap(gap), sim.lower[5], sim.upper[5]))
    yield from _settle(sim, joints=slice(5, 6), tol=0.02, timeout=1.5)
    out["result"] = {"opening_mm": round(gap_for_angle(sim.q()[5]) * 1000, 1)}


def vacuum_reading(sim):
    """What a vacuum-line pressure sensor would say."""
    if not sim.vacuum:
        return "pump off"
    return "sealed (strong vacuum)" if sim.seal >= 0.6 else ("partial seal (leaking)" if sim.seal > 0.1 else "no seal (pump running, open air)")


def gripping_reading(sim):
    """Infer a grasp from the gripper servo only: position and load, as LeRobot can read them."""
    q = sim.q()[5]
    opening = gap_for_angle(q) * 1000
    load = abs(float(sim.data.actuator_force[5]))
    limit = float(sim.model.actuator_forcerange[5][1])
    stalled = sim.target[5] < q - 0.05 and load > 0.6 * limit
    return opening, load, stalled


def skill_hold(sim, args, out):
    if sim.tool == "suction":
        sim.set_vacuum(True)
        yield from _run_frames(sim, 0.4)
        out["result"] = {"vacuum_sensor": vacuum_reading(sim)}
        return
    _state["open_before_hold"] = gap_for_angle(sim.target[5])
    sim.target[5] = sim.lower[5]
    yield from _run_frames(sim, 0.8)
    opening, load, stalled = gripping_reading(sim)
    out["result"] = {
        "finger_opening_mm": round(opening, 1),
        "gripper_servo_load_Nm": round(load, 2),
        "note": "fingers stalled on something (servo under load)" if stalled else "fingers closed fully - probably nothing between them",
    }


def skill_release(sim, args, out):
    if sim.tool == "suction":
        sim.set_vacuum(False)
        yield from _run_frames(sim, 0.5)
        out["result"] = {"vacuum_sensor": vacuum_reading(sim)}
        return
    gap = float(args.get("opening_mm") or max(_state.get("open_before_hold", 0.05) * 1000, 40)) / 1000
    sim.set_tcp_for_gap(gap)
    sim.target[5] = float(np.clip(angle_for_gap(gap), sim.lower[5], sim.upper[5]))
    yield from _run_frames(sim, 0.6)
    out["result"] = {"opening_mm": round(gap_for_angle(sim.q()[5]) * 1000, 1)}


def skill_wait(sim, args, out):
    yield from _run_frames(sim, float(args.get("seconds", 0.5)))
    out["result"] = {"ok": True}


# ------------------------------------------------------------------ request handling
def robot_state(sim):
    q = sim.q()
    st = {
        "tcp_m": [round(float(x), 4) for x in sim.believed_tcp()],
        "joints_deg": {n: round(math.degrees(float(v)), 1) for n, v in zip(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"], q)},
        "active_tool": "suction cup (extended)" if sim.tool == "suction" else "parallel gripper",
    }
    if sim.has_suction:
        st["suction_cup"] = "extended" if sim.tool == "suction" else "retracted"
        st["vacuum_sensor"] = vacuum_reading(sim)
    opening, load, stalled = gripping_reading(sim)
    st["finger_opening_mm"] = round(opening, 1)
    st["gripper_servo_load_Nm"] = round(load, 2)
    return st


def handle(req, out):
    """Generator executing one request; fills out['result'] or out['error']."""
    S = _state["STATE"]
    sim = S["sim"]
    cmd = req.get("cmd")
    args = req.get("args", {})
    S["agent_status"] = cmd
    if cmd in ("move", "gripper", "suction", "hold", "release", "wait"):
        sim.record_event(cmd + (" " + json.dumps(args)[:120] if args else ""))
    if cmd == "info":
        cams = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in cam_model(c).items()} for k, c in S["agent_cams"].items()}
        out["result"] = {"task": sim.task_name, "render_size": [RENDER_W, RENDER_H], "cameras": cams}
    elif cmd == "reset":
        realism = bool(args.get("realism", True))
        sim.rng = np.random.default_rng(args.get("seed"))
        sim.randomize_scene = realism
        sim.joint_offset[:] = 0
        sim.reset()
        sim.unpin()
        sim.set_tcp_for_gap(gap_for_angle(sim.target[5]))
        # camera extrinsic/intrinsic calibration error used by locate (the renders themselves are exact)
        _state["cam_err"] = {
            k: {"rot": sim.rng.normal(0, math.radians(0.25), 3) if realism else np.zeros(3), "t": sim.rng.normal(0, 0.0015, 3) if realism else np.zeros(3), "f": 1 + (sim.rng.normal(0, 0.005) if realism else 0)}
            for k in S["agent_cams"]
        }
        _state["sync"](sim)
        sim.start_recording()
        sim.record_event("reset")
        yield from _run_frames(sim, 0.5)
        out["result"] = robot_state(sim)
    elif cmd == "save_recording":
        # only inside <repo>/harness/runs, only .npz: never an arbitrary path from the client
        runs = os.path.realpath(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness", "runs"))
        target = os.path.realpath(str(args.get("path", "")))
        if not target.endswith(".npz") or os.path.commonpath([runs, target]) != runs:
            out["error"] = "recordings can only be saved as .npz inside harness/runs"
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            out["result"] = {"path": sim.save_recording(target)}
    elif cmd == "state":
        out["result"] = robot_state(sim)
    elif cmd == "observe":
        _state["sync"](sim)
        bpy.context.view_layer.update()
        res = {"images": {}, "fingertips": {}, "state": robot_state(sim)}
        tcp = sim.grasp_pos()
        for name in args.get("cams", ["left", "right"]):
            cam = S["agent_cams"][name]
            res["images"][name] = base64.b64encode(render(cam, int(args.get("samples", 24)))).decode()
            cm = cam_model(cam)
            pr = project(cm, tcp + np.array([0, 0, -0.006]))
            if pr:
                res["fingertips"][name] = {"u": pr[0], "v": pr[1], "radius_px": cm["fx"] * 0.035 / pr[2]}
        out["result"] = res
    elif cmd == "triangulate":
        cams = {k: calibrated(cam_model(c), _state.get("cam_err", {}).get(k)) for k, c in S["agent_cams"].items()}
        pts = []
        for p in args["points"]:
            X, gap = triangulate(cams["left"], p["left"], cams["right"], p["right"])
            pts.append(None if X is None else {"xyz_m": [round(float(x), 4) for x in X], "ray_gap_mm": round(gap * 1000, 1)})
        out["result"] = {"points": pts}
    elif cmd == "move":
        yield from skill_move(sim, args, out)
    elif cmd == "gripper":
        yield from skill_gripper(sim, args, out)
    elif cmd == "suction":
        yield from skill_suction(sim, args, out)
    elif cmd == "hold":
        yield from skill_hold(sim, args, out)
    elif cmd == "release":
        yield from skill_release(sim, args, out)
    elif cmd == "wait":
        yield from skill_wait(sim, args, out)
    elif cmd == "evaluate":
        out["result"] = sim.evaluate_sandwich() if sim.task_name == "sandwich" else {"cubes": [sim.cube_pos(i).round(4).tolist() for i in range(len(sim.cube_ids))]}
    else:
        out["error"] = f"unknown command {cmd!r}"
    if "result" in out and cmd in ("move", "gripper", "suction", "hold", "release", "wait"):
        out["result"]["state"] = robot_state(sim)
    S["agent_status"] = "idle"


# ------------------------------------------------------------------ transport
def token_path():
    """Per-user private location (XDG runtime dir is 0700 tmpfs); the repo's drive may not honour chmod."""
    base = os.environ.get("XDG_RUNTIME_DIR") or os.path.join(os.path.expanduser("~"), ".cache")
    d = os.path.join(base, "sandwich-bench")
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.chmod(d, 0o700)
    return os.path.join(d, "agent_token")


TOKEN_FILE = token_path()


def _make_token():
    """Random per-session token in an owner-only file; clients must send it with every request."""
    import secrets

    tok = secrets.token_hex(24)
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(tok)
    os.chmod(TOKEN_FILE, 0o600)
    return tok


AUTH_TIMEOUT_S = 5.0  # an unauthenticated client must send a valid request within this time
MAX_LINE = 1 << 20  # 1 MiB per request line


def _serve(port):
    import hmac

    token = _make_token()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(4)
    print(f"[SO-101 agent] listening on 127.0.0.1:{port}")
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            continue
        authed = False
        try:
            # until the client authenticates, it gets a short deadline (an idle socket cannot block the server)
            conn.settimeout(AUTH_TIMEOUT_S)
            f = conn.makefile("rwb")
            while True:
                line = f.readline(MAX_LINE)
                if not line:
                    break
                try:
                    req = json.loads(line)
                except ValueError:
                    req = None
                if not isinstance(req, dict) or not hmac.compare_digest(str(req.get("token", "")), token):
                    rid = req.get("id") if isinstance(req, dict) else None
                    f.write((json.dumps({"id": rid, "ok": False, "error": "unauthorized"}) + "\n").encode())
                    f.flush()
                    break
                if not authed:
                    authed = True
                    conn.settimeout(None)  # long-running skills/renders are fine once authenticated
                    _state["STATE"]["agent_control"] = True
                done = threading.Event()
                box = {"req": req, "out": {}, "done": done}
                _requests.put(box)
                done.wait()
                resp = {"id": req.get("id"), "ok": "error" not in box["out"], **box["out"]}
                f.write((json.dumps(resp) + "\n").encode())
                f.flush()
        except Exception as e:  # never let one bad client kill the server thread
            print("[SO-101 agent] connection closed:", type(e).__name__, e)
        finally:
            try:
                conn.close()
            except OSError:
                pass
            if authed:
                _state["STATE"]["agent_control"] = False


def _pump():
    """Main-thread timer (GUI): advance the active request one frame per call, in real time."""
    job = _state.get("job")
    if job is None:
        try:
            box = _requests.get_nowait()
        except queue.Empty:
            return 1 / FPS
        box["gen"] = handle(box["req"], box["out"])
        _state["job"] = job = box
    try:
        t0 = time.perf_counter()
        next(job["gen"])
        _state["sync"](_state["STATE"]["sim"])
        return max(0.0, 1 / FPS - (time.perf_counter() - t0))
    except StopIteration:
        _state["sync"](_state["STATE"]["sim"])
        _state["job"] = None
        job["done"].set()
        return 0.0
    except Exception as e:  # report errors to the client instead of killing the timer
        import traceback

        traceback.print_exc()
        job["out"]["error"] = f"{type(e).__name__}: {e}"
        _state["job"] = None
        job["done"].set()
        return 1 / FPS


def start(STATE, sync, port=8765):
    _state.update(STATE=STATE, sync=sync)
    threading.Thread(target=_serve, args=(port,), daemon=True).start()
    if bpy.app.background:
        # headless: run requests synchronously on the main thread, as fast as possible
        while True:
            box = _requests.get()
            try:
                for _ in handle(box["req"], box["out"]):
                    pass
                sync(STATE["sim"])
            except Exception as e:
                import traceback

                traceback.print_exc()
                box["out"]["error"] = f"{type(e).__name__}: {e}"
            box["done"].set()
    else:
        bpy.app.timers.register(_pump, first_interval=0.5, persistent=True)
