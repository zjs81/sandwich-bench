"""Replay a recorded agent run in Blender and render it as an animation.

Every physics frame the agent produced (arm, bread, cloth, suction) is stored in
<run>/recording.npz by the agent server. This rebuilds the scene and drives it from that file.

  # render an MP4 (headless, Cycles/OptiX)
  blender -b --python blender/render_recording.py -- --run harness/runs/<run> [--camera hero|left|right]
        [--res 1280x720] [--samples 32] [--every 2] [--start 0] [--end N] [--engine cycles|eevee]

  # open it in the Blender UI to scrub/play the timeline (tool calls appear as timeline markers)
  blender --python blender/render_recording.py -- --run harness/runs/<run> --gui
"""
import json
import os
import subprocess
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "pylibs"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco  # noqa: E402
import so101_sim  # noqa: E402
from sim_core import Sim  # noqa: E402


def args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    o = {"run": None, "camera": "hero", "res": "1280x720", "samples": 32, "every": 2, "start": 0, "end": None, "gui": False, "engine": "cycles"}
    i = 0
    while i < len(argv):
        k = argv[i].lstrip("-")
        if k == "gui":
            o["gui"] = True
        else:
            o[k] = argv[i + 1]
            i += 1
        i += 1
    if not o["run"]:
        raise SystemExit("--run <run dir> is required")
    return o


def main():
    o = args()
    run = os.path.abspath(o["run"])
    rec = np.load(os.path.join(run, "recording.npz"))
    meta = json.loads(str(rec["meta"]))
    qpos = rec["qpos"]
    every = max(1, int(o["every"]))
    start = int(o["start"])
    end = int(o["end"]) if o["end"] else len(qpos)
    frames = list(range(start, min(end, len(qpos)), every))
    print(f"[replay] {len(qpos)} recorded frames @ {meta['fps']} fps -> {len(frames)} output frames")

    so101_sim.register()
    sim = Sim(task=meta["task"])
    if meta.get("plate_pos"):
        pid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "plate")
        sim.model.geom_pos[pid] = meta["plate_pos"]
    so101_sim.STATE["sim"] = sim
    so101_sim.build_scene(sim)

    def apply(frame_idx):
        k = frames[max(0, min(len(frames) - 1, frame_idx))]
        sim.data.qpos[:] = qpos[k]
        mujoco.mj_forward(sim.model, sim.data)
        so101_sim.sync_transforms(sim)

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, len(frames)
    scene.render.fps = int(round(meta["fps"] / every)) if o["gui"] else int(meta["fps"])
    for idx, text in meta.get("events", []):
        # map recorded frame index to output frame
        out_f = 1 + int(np.searchsorted(frames, idx))
        scene.timeline_markers.new(text[:60], frame=out_f)

    def handler(scn, depsgraph=None):
        apply(scn.frame_current - 1)

    bpy.app.handlers.frame_change_pre.clear()
    bpy.app.handlers.frame_change_pre.append(handler)
    scene.frame_set(1)

    cams = {"hero": bpy.data.objects.get("Camera"), **{k: v for k, v in so101_sim.STATE.get("agent_cams", {}).items()}}
    scene.camera = cams[o["camera"]]

    if o["gui"]:
        bpy.app.timers.register(so101_sim.setup_view, first_interval=0.3)
        print("[replay] press Space in the viewport to play; markers show the agent's tool calls")
        return

    w, h = map(int, o["res"].split("x"))
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = w, h, 100
    if o["engine"].lower() == "eevee":
        # EEVEE: real-time rasteriser with screen-space ray tracing; ~10x faster than Cycles, slightly less physically exact
        scene.render.engine = "BLENDER_EEVEE"
        ee = scene.eevee
        ee.taa_render_samples = int(o["samples"])
        ee.use_raytracing = True
        ee.use_shadows = True
        if hasattr(ee, "ray_tracing_method"):
            ee.ray_tracing_method = "SCREEN"
        if hasattr(ee, "use_fast_gi"):
            ee.use_fast_gi = True
    else:
        scene.cycles.samples = int(o["samples"])
    out_dir = os.path.join(run, f"frames_{o['camera']}{'_eevee' if o['engine'].lower() == 'eevee' else ''}")
    os.makedirs(out_dir, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.join(out_dir, "f_")
    bpy.ops.render.render(animation=True)
    mp4 = os.path.join(run, f"animation_{o['camera']}{'_eevee' if o['engine'].lower() == 'eevee' else ''}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(scene.render.fps), "-i", os.path.join(out_dir, "f_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", mp4],
        check=True,
    )
    print(f"[replay] wrote {mp4}")


main()
