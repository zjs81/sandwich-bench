"""SO-101 physics core (MuJoCo). No Blender dependency, so it can be tested standalone.

- Official SO-101 MJCF (TheRobotStudio) with STS3215 position servos (torque-limited).
- Gripper collision hulls are rebuilt from slabs of the real jaw meshes so the jaw gap is accurate.
- Desk, cutting mat and weighted cubes with friction; grasping is purely physical (squeeze + friction).
- Damped-least-squares IK, servo motion profiles and a scripted pick-and-place task.
"""
import json
import os
import re
import struct

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT_DIR = os.path.join(HERE, "so101")
ASSETS = os.path.join(ROBOT_DIR, "assets")
CACHE = os.path.join(HERE, "cache")

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
IK_JOINTS = 4  # pan, lift, elbow, wrist_flex
VMAX = 3.6  # rad/s, STS3215 @ 7.4 V with margin
AMAX = 22.0  # rad/s^2
CUBE_COLORS = [(0.62, 0.03, 0.03), (0.03, 0.16, 0.62), (0.03, 0.42, 0.12)]


# ---------------------------------------------------------------- STL helpers
def read_stl(path):
    with open(path, "rb") as f:
        data = f.read()
    n = struct.unpack_from("<I", data, 80)[0]
    if 84 + n * 50 == len(data):
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
        return rec["v"].astype(np.float64)
    # ascii fallback
    verts = [list(map(float, l.split()[1:4])) for l in data.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
    return np.array(verts).reshape(-1, 3, 3)


def write_stl(path, tris):
    tris = np.asarray(tris, dtype=np.float32)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tris
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


def slab_split(tris, n):
    """Split a mesh into n overlapping slabs along its longest axis (cheap convex decomposition)."""
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    ax = int(np.argmax(hi - lo))
    c = tris[:, :, ax]
    edges = np.linspace(lo[ax], hi[ax], n + 1)
    out = []
    for i in range(n):
        sel = (c.max(1) >= edges[i]) & (c.min(1) <= edges[i + 1])
        if sel.sum() >= 4:
            out.append(tris[sel])
    return out


# ---------------------------------------------------------------- model
# ---------------------------------------------------------------- sandwich scene
# layout in the robot frame (x forward, y left, metres); mat top is z = 0.0015
SANDWICH = {
    "plate": (0.22, 0.0),
    "bread_bottom": (0.15, 0.125),
    "bread_top": (0.255, 0.125),
    "ham": (0.135, -0.12),
    "cheese": (0.225, -0.135),
    "lettuce": (0.30, -0.05),
}
CLOTH = {  # name: (rgba, grid count, spacing, mass, bending stiffness)
    "ham": ("0.85 0.45 0.45 1", 7, 0.0075, 0.006, 3e4),
    "cheese": ("0.98 0.75 0.25 1", 7, 0.0075, 0.007, 8e4),
    "lettuce": ("0.35 0.7 0.25 1", 8, 0.0072, 0.004, 6e4),  # crisp leaf: stiffer than ham
}
BREAD = (0.024, 0.024, 0.007)  # half sizes
# Retractable suction tool: Actuonix L12-30 micro linear actuator clamped to the outside of the fixed finger.
SLIDE_X = -0.045  # actuator/cup axis in the gripper frame (outside the fixed finger, which ends at x = -0.018..-0.035)
LIP_RETRACTED = -0.083  # cup lip z (gripper frame) when retracted: 2 cm above the fingertips (z = -0.105)
STROKE = 0.030  # 30 mm stroke -> extended lip at z = -0.113, 8 mm below the fingertips
SLIDE_SPEED = 0.023  # m/s (L12-30, 50:1 gearing, light load)
CUP_POS = (SLIDE_X, 0.0, LIP_RETRACTED - STROKE)  # lip when extended (gripper frame)
CUP_R = 0.009
BELLOWS = 0.006  # bellows travel: the lip can be pushed up this far before the cup body is hard
BELLOWS_DAMP = 0.6  # N s/m on a held rigid body (bellows/air damping)
BELLOWS_DAMP_V = 0.01  # per cloth vertex
CLOTH_HOLD_CAP = 0.5  # max clamp force per sealed cloth vertex (N); a sealed slice holds far more than its weight
CLOTH_CLAMP_K = 300.0  # N/m: pressure clamp stiffness holding the sealed patch on the lip
VACUUM_KPA = 60.0  # small diaphragm pump
STAND = (0.014, 0.014, 0.015)
PLATE = (0.055, 0.004)


def sandwich_world():
    px, py = SANDWICH["plate"]
    w = [f'<geom name="plate" type="cylinder" pos="{px} {py} {0.0015 + PLATE[1]}" size="{PLATE[0]} {PLATE[1]}" friction="1.0 0.01 0.001" rgba="0.95 0.95 0.93 1" conaffinity="3"/>']
    for b in ("bread_bottom", "bread_top"):
        x, y = SANDWICH[b]
        w.append(
            f'<body name="{b}" pos="{x} {y} {0.0015 + BREAD[2]}"><freejoint name="{b}_free"/>'
            f'<geom name="{b}" type="box" size="{BREAD[0]} {BREAD[1]} {BREAD[2]}" mass="0.006" friction="1.3 0.02 0.002" condim="4" rgba="0.85 0.65 0.35 1" conaffinity="3"/></body>'
        )
    for c, (rgba, n, sp, mass, young) in CLOTH.items():
        x, y = SANDWICH[c]
        off = (n - 1) * sp / 2
        w.append(
            f'<flexcomp name="{c}" type="grid" count="{n} {n} 1" spacing="{sp} {sp} {sp}" pos="{x} {y} {0.0015 + 0.0016}" '
            f'radius="0.0012" dim="2" mass="{mass}" rgba="{rgba}">'
            f'<edge equality="true" damping="{0.008 if c == "lettuce" else 0.002}"/>'
            f'<elasticity young="{young}" poisson="0.2" thickness="0.002" elastic2d="bend"/>'
            f'<contact condim="3" friction="1.5" selfcollide="none" solref="0.004 1" contype="1" conaffinity="3"/></flexcomp>'
        )
    return "\n    ".join(w)


def pin_constraints(body1="gripper"):
    eq = []
    for c, (_, n, *_r) in CLOTH.items():
        for i in range(n * n):
            eq.append(f'<connect name="pin_{c}_{i}" body1="{body1}" body2="{c}_{i}" anchor="0 0 0" active="false" solref="0.004 1"/>')
    for b in ("bread_bottom", "bread_top"):
        eq.append(f'<weld name="hold_{b}" body1="{body1}" body2="{b}" active="false" solref="0.004 1"/>')
    return "<equality>" + "".join(eq) + "</equality>"


def build_xml(cube_mass=0.025, cube_size=0.025, n_slabs=6, task="cubes"):
    os.makedirs(CACHE, exist_ok=True)
    xml = open(os.path.join(ROBOT_DIR, "so101_new_calib.xml")).read()
    xml = xml.replace('meshdir="assets"', f'meshdir="{ASSETS}"')

    # finer collision hulls for the fingers
    extra_assets = []
    for mesh in ["wrist_roll_follower_so101_v1", "moving_jaw_so101_v1"]:
        tris = read_stl(os.path.join(ASSETS, mesh + ".stl"))
        names = []
        for i, part in enumerate(slab_split(tris, n_slabs)):
            name = f"{mesh}_slab{i}"
            write_stl(os.path.join(CACHE, name + ".stl"), part)
            extra_assets.append(f'<mesh name="{name}" file="{os.path.join(CACHE, name + ".stl")}"/>')
            names.append(name)
        pat = re.compile(r'(\s*)<geom type="mesh" class="collision"([^>]*)mesh="' + mesh + r'"([^>]*)/>')
        m = pat.search(xml)
        assert m, mesh
        repl = "".join(
            f'{m.group(1)}<geom type="mesh" class="collision"{m.group(2)}mesh="{n}" friction="0.5 0.01 0.001" condim="4"{m.group(3)}/>' for n in names
        )
        xml = xml[: m.start()] + repl + xml[m.end():]

    # Rubber finger pads (measured from the CAD: flat inner faces ~12 x 10 mm at the fingertips).
    # Fixed pad in the gripper frame (inner face at x = -7.9 mm); moving pad in the jaw frame
    # (inner face at x_j = -12.3 mm). Many SO-101 builds add grip tape / silicone pads here.
    pad = 'friction="1.6 0.02 0.002" condim="6" solref="0.003 1" solimp="0.95 0.99 0.0005" rgba="0.1 0.1 0.1 1" group="3"'
    xml = xml.replace(
        "<!-- Frame gripperframe -->",
        f'<geom name="pad_fixed" type="box" pos="-0.0094 -0.0002 -0.0962" size="0.0015 0.0058 0.0088" {pad} PADBITS/>\n<!-- Frame gripperframe -->',
    )
    xml = xml.replace(
        '<geom type="mesh" class="visual" pos="-5.55112e-17 -5.55112e-17 0.0189"',
        f'<geom name="pad_jaw" type="box" pos="-0.0108 -0.0755 0.0189" size="0.0015 0.0095 0.0058" {pad} PADBITS/>\n<geom type="mesh" class="visual" pos="-5.55112e-17 -5.55112e-17 0.0189"',
    )
    xml = xml.replace("PADBITS", 'contype="2" conaffinity="2"' if task == "sandwich" else "")

    # grasp site: centred between the jaw pads, ~1.4 cm behind the fingertips (gripper frame: jaws along -Z)
    xml = xml.replace(
        "<!-- Frame gripperframe -->",
        f'<site name="grasp" pos="{-0.0079 + cube_size / 2 + 0.002} -0.0002 -0.088" size="0.002" group="4"/>\n<!-- Frame gripperframe -->',
    )

    h = cube_size / 2
    cubes = sandwich_world() if task == "sandwich" else "".join(
        f"""
    <body name="cube{i}" pos="{0.20 + (0.04 if i == 1 else 0.0)} {0.09 - 0.09 * i} {h}" euler="0 0 {(i - 1) * 0.35}">
      <freejoint name="cube{i}_free"/>
      <geom name="cube{i}" type="box" size="{h} {h} {h}" mass="{cube_mass}" friction="1.2 0.02 0.002" condim="4" rgba="{c[0]} {c[1]} {c[2]} 1"/>
    </body>"""
        for i, c in enumerate(CUBE_COLORS)
    )
    world = f"""
    <geom name="desk" type="box" pos="0.1 0 -0.02" size="0.8 0.45 0.02" friction="0.9 0.01 0.001" rgba="0.4 0.25 0.15 1" conaffinity="3"/>
    <geom name="mat" type="box" pos="0.14 0 -0.0085" size="0.15 0.225 0.01" friction="0.8 0.01 0.001" rgba="0.1 0.3 0.2 1" conaffinity="3"/>
    <light pos="0 0 2" dir="0 0 -1" directional="true"/>{cubes}
"""
    xml = xml.replace("<worldbody>", "<worldbody>" + world, 1)
    # base sits on the mat
    xml = xml.replace('<body name="base" pos="0 0 0"', '<body name="base" pos="0 0 0.0015"', 1)
    xml = xml.replace("<asset>", "<asset>" + "".join(extra_assets), 1)
    if task == "sandwich":
        # vacuum clamp: inactive connect constraints between the cup and each cloth vertex; switched on for the
        # patch that seals under the lip, and released when the vacuum can no longer supply the holding force
        xml = xml.replace("<equality/>", pin_constraints("suction"))
        xml = xml.replace(
            "</actuator>",
            f'<position name="suction_slide" joint="suction_slide" kp="600" kv="15" ctrlrange="0 {STROKE}" forcerange="-40 40"/></actuator>',
        )
        # arm geoms: contype 2 / conaffinity 2; world objects: contype 1 / conaffinity 3.
        xml = xml.replace('<geom type="mesh" class="collision"', '<geom type="mesh" class="collision" contype="2" conaffinity="2"')
        # actuator housing (static, on the gripper) + sliding rod/cup body (slide joint along the finger axis)
        cup = (
            f'<geom name="suction_housing" type="box" pos="{SLIDE_X} 0 -0.045" size="0.0075 0.009 0.025" mass="0.02" '
            'friction="0.5 0.01 0.001" contype="2" conaffinity="2" group="3"/>'
            f'<body name="suction" pos="{SLIDE_X} 0 {LIP_RETRACTED}">'
            '<joint name="suction_slide" type="slide" axis="0 0 -1" range="0 ' + f"{STROKE}" + '" damping="2" armature="0.01"/>'
            '<inertial pos="0 0 0.01" mass="0.012" diaginertia="2e-6 2e-6 1e-6"/>'
            f'<geom name="suction_cup" type="cylinder" pos="0 0 0.004" size="{CUP_R} 0.004" '
            # firm silicone lip; the give comes from the position-controlled actuator (~600 N/m) being pushed back
            'friction="1.3 0.02 0.002" condim="4" solref="0.003 1" contype="2" conaffinity="2" group="3"/>'
            '<geom name="suction_rod" type="cylinder" pos="0 0 0.02" size="0.002 0.012" contype="2" conaffinity="2" group="3"/>'
            '<site name="cup" pos="0 0 0" size="0.002" group="4"/>'
            '</body>'
        )
        xml = xml.replace("<!-- Frame gripperframe -->", cup + "\n<!-- Frame gripperframe -->")
    xml = xml.replace(
        '<compiler angle="radian"',
        (
            '<option timestep="0.002" integrator="Euler" cone="elliptic" impratio="10" noslip_iterations="5"/><size memory="256M"/>'
            if task == "sandwich"
            else '<option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3"/>'
        )
        + '\n  <compiler angle="radian"',
        1,
    )
    return xml


def wrap_quarter(x):
    x = (x + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return x


class Sim:
    def __init__(self, cube_mass=0.025, cube_size=0.025, task="cubes"):
        self.cube_size = cube_size
        self.task_name = task
        self.model = mujoco.MjModel.from_xml_string(build_xml(cube_mass, cube_size, task=task))
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = [m.jnt_qposadr[m.joint(n).id] for n in JOINTS]
        self.dadr = [m.jnt_dofadr[m.joint(n).id] for n in JOINTS]
        self.lower = np.array([m.jnt_range[m.joint(n).id][0] for n in JOINTS])
        self.upper = np.array([m.jnt_range[m.joint(n).id][1] for n in JOINTS])
        self.site = m.site("grasp").id
        self.gripper_body = m.body("gripper").id
        n_cubes = 3 if task == "cubes" else 0
        self.cube_ids = [m.body(f"cube{i}").id for i in range(n_cubes)]
        self.cube_qadr = [m.jnt_qposadr[m.joint(f"cube{i}_free").id] for i in range(n_cubes)]
        # initial state of everything (rigid bodies and cloth), used by reset
        self.init_qpos = self.data.qpos.copy()
        self.cube_home = [self.data.qpos[a : a + 7].copy() for a in self.cube_qadr]
        self.target = np.zeros(6)  # commanded joint targets (what the user/IK asks for)
        self.profile = np.zeros(6)  # smoothed setpoint sent to the servos
        self.pvel = np.zeros(6)
        self.speed = 1.0
        self.mode = "joints"  # joints | ik | demo
        self.ik_target = np.array([0.2, 0.0, 0.1])
        self.task = None
        self.task_speed = 1.0
        self.time = 0.0
        self.has_suction = task == "sandwich"
        self.tool = "jaw"  # "suction" while the cup is extended
        self.slide_target = 0.0
        self.slide_cmd = 0.0
        self.vacuum = False
        self.seal = 0.0
        self.joint_offset = np.zeros(6)  # true encoder calibration error (realism)
        self.randomize_scene = False
        self.rng = np.random.default_rng()
        self.rec = None
        self.init_agent()
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.init_qpos
        self.pinned = []
        self.vacuum = False
        self.seal = 0.0
        self._clamp_off()
        self.slide_target = self.slide_cmd = 0.0
        self.tool = "jaw"
        if self.randomize_scene and self.task_name == "sandwich":
            self.randomize()
        self.target[:] = 0
        q = self.solve_ik(np.array([0.17, 0.0, 0.11]), iters=300)
        self.home = q.copy()
        self.home[4] = 0
        self.home[5] = 0.35
        self.set_joints(self.home)
        self.target[:] = self.home
        self.profile[:] = self.home
        self.pvel[:] = 0
        self.data.ctrl[:6] = self.home
        mujoco.mj_forward(self.model, self.data)
        self.task = None

    def reset_cubes(self):
        for a, home in zip(self.cube_qadr, self.cube_home):
            self.data.qpos[a : a + 7] = home
            dof = self._dof(a)
            self.data.qvel[dof : dof + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        if self.mode == "demo":
            self.start_demo()

    def _dof(self, qadr):
        for j in range(self.model.njnt):
            if self.model.jnt_qposadr[j] == qadr:
                return self.model.jnt_dofadr[j]
        return 0

    def set_joints(self, q):
        for a, v, o in zip(self.qadr, q, self.joint_offset):
            self.data.qpos[a] = v + o
        mujoco.mj_forward(self.model, self.data)

    def q(self):
        """Joint angles as the encoders report them (true angle minus calibration error)."""
        return np.array([self.data.qpos[a] for a in self.qadr]) - self.joint_offset

    def set_target(self, i, v):
        self.target[i] = float(np.clip(v, self.lower[i], self.upper[i]))

    def grasp_pos(self):
        return self.data.site_xpos[self.site].copy()

    def cube_pos(self, i):
        return self.data.xpos[self.cube_ids[i]].copy()

    def cube_yaw(self, i):
        R = self.data.xmat[self.cube_ids[i]].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])

    def held_cube(self):
        """A cube counts as held if both jaws touch it and it is off the ground."""
        m, d = self.model, self.data
        jaw = m.body("moving_jaw_so101_v1").id
        for k, cid in enumerate(self.cube_ids):
            touch_fixed = touch_jaw = False
            for c in d.contact[: d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if cid in (b1, b2):
                    other = b2 if b1 == cid else b1
                    touch_fixed |= other == self.gripper_body
                    touch_jaw |= other == jaw
            if touch_fixed and touch_jaw:
                return k
        return None

    # ------------------------------------------------------------ IK
    def solve_ik(self, target, top_down=True, iters=60, yaw=None, seed=None, approach=None, yaw_period=np.pi / 2, w_orient=0.06):
        """Bounded DLS IK for the grasp site (joint limits respected, active set at limits).

        Position is solved with pan/lift/elbow/wrist_flex; if `yaw` is given, wrist_roll aligns the
        finger closing axis. Because the TCP sits off the roll axis, the two are alternated.
        """
        m, d = self.model, self.ik_data
        d.qpos[:] = self.data.qpos
        q = (self.target if seed is None else seed).copy()
        for a, v in zip(self.qadr, q):
            d.qpos[a] = v
        down = np.array([0.0, 0.0, -1.0]) if approach is None else np.asarray(approach, float) / np.linalg.norm(approach)
        w = w_orient if top_down else 0.0
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        cols = self.dadr[:IK_JOINTS]
        ra = self.qadr[4]
        P = yaw_period

        def wrapP(x):
            return (x + P / 2) % P - P / 2

        def position_pass(n):
            for _ in range(n):
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                p = d.site_xpos[self.site]
                appr = -d.site_xmat[self.site].reshape(3, 3)[:, 2]
                ep = target - p
                er = np.cross(appr, down) * w
                if np.linalg.norm(ep) < 1e-4 and (not top_down or appr @ down > 0.9995):
                    break
                mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
                J = np.vstack([jacp[:, cols], jacr[:, cols] * w])
                e = np.concatenate([ep, er])
                dq = J.T @ np.linalg.solve(J @ J.T + 2e-4 * np.eye(6), e)
                qcur = np.array([d.qpos[self.qadr[k]] for k in range(IK_JOINTS)])
                blocked = ((qcur <= self.lower[:IK_JOINTS] + 1e-4) & (dq < 0)) | ((qcur >= self.upper[:IK_JOINTS] - 1e-4) & (dq > 0))
                if blocked.any():
                    Jb = J.copy()
                    Jb[:, blocked] = 0
                    dq = Jb.T @ np.linalg.solve(Jb @ Jb.T + 2e-4 * np.eye(6), e)
                    dq[blocked] = 0
                dq = np.clip(dq, -0.2, 0.2)
                for k in range(IK_JOINTS):
                    a = self.qadr[k]
                    d.qpos[a] = np.clip(d.qpos[a] + dq[k], self.lower[k], self.upper[k])

        def roll_pass():
            for _ in range(6):
                mujoco.mj_kinematics(m, d)
                Rg = d.xmat[self.gripper_body].reshape(3, 3)
                e0 = wrapP(yaw - np.arctan2(Rg[1, 0], Rg[0, 0]))
                if abs(e0) < 1e-4:
                    return
                r0 = d.qpos[ra]
                d.qpos[ra] = r0 + 0.01
                mujoco.mj_kinematics(m, d)
                Rg = d.xmat[self.gripper_body].reshape(3, 3)
                de = (wrapP(yaw - np.arctan2(Rg[1, 0], Rg[0, 0])) - e0) / 0.01
                d.qpos[ra] = np.clip(r0 - (e0 / de if abs(de) > 1e-3 else 0), self.lower[4], self.upper[4])

        position_pass(iters)
        if yaw is not None:
            for _ in range(4):
                roll_pass()
                position_pass(max(30, iters // 3))
        out = q.copy()
        out[:5] = [d.qpos[a] for a in self.qadr[:5]]
        return out

    # ------------------------------------------------------------ stepping
    def step(self, dt):
        """Advance the simulation by dt seconds of wall time."""
        m, d = self.model, self.data
        if self.mode == "ik":
            sol = self.solve_ik(self.ik_target, iters=12)
            self.target[:IK_JOINTS] = sol[:IK_JOINTS]
        elif self.mode == "demo":
            self.run_task(dt)
        n = max(1, int(round(min(dt, 1 / 20) / m.opt.timestep)))
        h = m.opt.timestep
        sp = self.speed * (self.task_speed if self.mode == "demo" else 1.0)
        vmax, amax = VMAX * sp, AMAX * sp**2
        for _ in range(n):
            # trapezoidal servo setpoint profile
            err = self.target - self.profile
            vdes = np.sign(err) * np.minimum(vmax, np.sqrt(2 * amax * np.abs(err)) * 0.95)
            self.pvel += np.clip(vdes - self.pvel, -amax * h, amax * h)
            nxt = self.profile + self.pvel * h
            over = ((err > 0) & (nxt > self.target)) | ((err < 0) & (nxt < self.target))
            nxt[over] = self.target[over]
            self.pvel[over] = 0
            self.profile = nxt
            d.ctrl[:6] = self.profile + self.joint_offset
            if self.has_suction:
                self.slide_cmd += np.clip(self.slide_target - self.slide_cmd, -SLIDE_SPEED * h, SLIDE_SPEED * h)
                d.ctrl[6] = self.slide_cmd
                self.apply_suction()
                self._cup_solid()
            mujoco.mj_step(m, d)
        self.time += n * h
        if self.rec is not None and self.time >= self.rec["next"]:
            self.record_frame()
        if getattr(self, "restore_collisions_at", None) is not None and self.time >= self.restore_collisions_at:
            self.restore_collisions_at = None
            held = {m.eq_obj2id[e] for e in getattr(self, "pinned", [])}
            for name, bid in getattr(self, "rigid", {}).items():
                if bid not in held:
                    for g in range(m.ngeom):
                        if m.geom_bodyid[g] == bid:
                            m.geom_conaffinity[g] = 3

    def settled(self, tol=0.01, joints=slice(0, 5)):
        q = self.q()
        return bool(np.all(np.abs(self.profile[joints] - self.target[joints]) < 1e-6) and np.all(np.abs(q[joints] - self.target[joints]) < tol))

    # ------------------------------------------------------------ scripted pick & place
    def start_demo(self):
        self.mode = "demo"
        self.task = {"queue": [], "cur": None, "wait": 0.0, "phase": None, "t": 0.0}

    def stop_demo(self):
        self.mode = "joints"
        self.task = None

    def _plan(self):
        t = self.task
        order = sorted(range(3), key=lambda i: -self.cube_home[i][1])  # by home y
        if t["phase"] in (None, "done"):
            t["phase"], t["idx"], t["order"] = "stack", 1, order
        if t["phase"] == "stack":
            if t["idx"] >= 3:
                t["phase"], t["idx"] = "unstack", 2
            else:
                base, cube = t["order"][0], t["order"][t["idx"]]
                bp = self.cube_pos(base)
                dest = np.array([bp[0], bp[1], self.cube_home[base][2] + self.cube_size * t["idx"] + 0.002])
                self._pick_place(cube, dest, lambda b=base: self.cube_yaw(b))
                t["idx"] += 1
                return
        if t["phase"] == "unstack":
            if t["idx"] < 1:
                t["phase"] = "done"
                t["queue"].append({"joints": self.home.copy(), "wait": 1.0})
                return
            cube = t["order"][t["idx"]]
            home = self.cube_home[cube]
            w, x, y, z = home[3:7]
            hyaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self._pick_place(cube, home[:3].copy(), lambda v=hyaw: v)
            t["idx"] -= 1

    def _pick_place(self, cube, dest, dest_yaw):
        q = self.task["queue"]
        hover = np.array([0, 0, 0.06])
        lift = np.array([0, 0, 0.006])  # grasp a little above centre so the fingertips clear the mat
        open_ = 0.8
        cy = lambda: self.cube_yaw(cube)
        # where the cube actually sits relative to the grasp site once held
        held_off = lambda: self.cube_pos(cube) - self.grasp_pos()
        q.append({"grip": open_, "wait": 0.1})
        q.append({"to": lambda: self.cube_pos(cube) + lift + hover, "yaw": cy})
        q.append({"to": lambda: self.cube_pos(cube) + lift, "yaw": cy, "tol": 0.006, "speed": 0.5})
        q.append({"grip": self.lower[5], "wait": 0.5})
        q.append({"to": lambda: self.cube_pos(cube) - held_off() + hover, "check": cube, "speed": 0.45})
        q.append({"place": (cube, lambda: dest + hover + [0, 0, 0.01]), "place_yaw": (cube, dest_yaw), "speed": 0.45})
        q.append({"place": (cube, lambda: dest + [0, 0, 0.002]), "keep_yaw": True, "tol": 0.006, "speed": 0.3})
        q.append({"grip": open_, "wait": 0.35})
        q.append({"to": lambda: self.grasp_pos() + hover, "speed": 0.6})

    def run_task(self, dt):
        t = self.task
        cur = t["cur"]
        if cur is not None:
            t["t"] += dt
            if "grip" in cur:
                done = t["t"] > cur.get("wait", 0.1)
            else:
                done = self.settled(cur.get("tol", 0.015)) or t["t"] > 3.0
            if not done:
                return
            if cur.get("check") is not None and self.held_cube() != cur["check"]:
                # missed the grasp: drop the rest of this pick and re-plan it
                t["queue"].clear()
                if t["phase"] == "stack":
                    t["idx"] -= 1
                elif t["phase"] == "unstack":
                    t["idx"] += 1
            t["cur"] = None
        if not t["queue"]:
            self._plan()
        if not t["queue"]:
            return
        s = t["queue"].pop(0)
        t["cur"], t["t"] = s, 0.0
        self.task_speed = s.get("speed", 1.0)
        if "grip" in s:
            self.target[5] = s["grip"]
        if "joints" in s:
            self.target[:] = s["joints"]
        if "place" in s:
            # put the held cube's centre (not the grasp site) on the destination, accounting for
            # where it actually sits in the jaws, expressed in the gripper frame
            cube, dest_fn = s["place"]
            Rg = self.data.xmat[self.gripper_body].reshape(3, 3)
            off_local = Rg.T @ (self.cube_pos(cube) - self.grasp_pos())
            dest = dest_fn()
            yaw = None
            if "place_yaw" in s:
                _, dy = s["place_yaw"]
                yaw = np.arctan2(Rg[1, 0], Rg[0, 0]) + (dy() - self.cube_yaw(cube))
                self.task["place_yaw_val"] = yaw
            elif s.get("keep_yaw"):
                yaw = self.task.get("place_yaw_val")
            target = dest - Rg @ off_local
            for _ in range(3):
                sol = self.solve_ik(target, iters=150, yaw=yaw)
                Rp = self.ik_data.xmat[self.gripper_body].reshape(3, 3)
                target = dest - Rp @ off_local
            self.target[:5] = sol[:5]
        if "to" in s:
            yaw = s["yaw"]() if "yaw" in s else None
            sol = self.solve_ik(s["to"](), iters=150, yaw=yaw)
            self.target[:5] = sol[:5]


# ====================================================================== agent-facing helpers
# fingertip pad gap (m) vs gripper angle (rad), measured from the jaw meshes ~1-2 cm above the tips
GAP_TABLE_A = np.array([-0.1745, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
GAP_TABLE_G = np.array([0.0034, 0.0178, 0.0303, 0.0428, 0.0546, 0.0712, 0.082])
GAP_PER_RAD = 0.07


def angle_for_gap(gap_m):
    return float(np.interp(gap_m, GAP_TABLE_G, GAP_TABLE_A))


def gap_for_angle(a):
    return float(np.interp(a, GAP_TABLE_A, GAP_TABLE_G))


def _sim_extras():
    def init_agent(self):
        m = self.model
        self.cloth = {}
        for c in CLOTH:
            fid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, c)
            if fid < 0:
                continue
            a, n = m.flex_vertadr[fid], m.flex_vertnum[fid]
            eqs = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"pin_{c}_{i}") for i in range(n)]
            self.cloth[c] = {"fid": fid, "adr": a, "n": n, "eq": eqs, "bodies": m.flex_vertbodyid[a : a + n].copy()}
        self.rigid = {}
        for b in ("bread_bottom", "bread_top"):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if bid >= 0:
                self.rigid[b] = bid
        self.pinned = []
        self._suction_bodies = [b for info in self.cloth.values() for b in info["bodies"]] + list(self.rigid.values())

    def cloth_verts(self, c):
        info = self.cloth[c]
        return self.data.flexvert_xpos[info["adr"] : info["adr"] + info["n"]].copy()

    def gripper_gap(self):
        return gap_for_angle(self.q()[5])

    def pinch(self):
        """Pin cloth vertices that are squeezed between the fingertips (call after closing)."""
        d, m = self.data, self.model
        Rg = d.xmat[self.gripper_body].reshape(3, 3)
        pg = d.xpos[self.gripper_body]
        a = self.q()[5]
        x_hi = -0.0079 + gap_for_angle(a) + 0.004  # moving-jaw inner face (gripper frame) + margin
        for c, info in self.cloth.items():
            local = (self.cloth_verts(c) - pg) @ Rg  # world -> gripper frame
            inside = (local[:, 0] > -0.0079 - 0.004) & (local[:, 0] < x_hi) & (np.abs(local[:, 1]) < 0.012) & (local[:, 2] > -0.11) & (local[:, 2] < -0.06)
            for i in np.nonzero(inside)[0]:
                e = info["eq"][i]
                m.eq_data[e, 0:3] = local[i]
                m.eq_data[e, 3:6] = 0
                d.eq_active[e] = 1
                self.pinned.append(e)
        return len(self.pinned)

    def hold_now(self):
        """Attach whatever is pinched between the fingers. Returns the names attached."""
        self.unpin()
        got = self.attach_rigid()
        if got or True:
            self.target[5] = self.q()[5]  # hold the current opening instead of squeezing further
        before = {c for c in self.cloth if any(self.data.eq_active[e] for e in self.cloth[c]["eq"])}
        self.pinch()
        got += [c for c in self.cloth if any(self.data.eq_active[e] for e in self.cloth[c]["eq"]) and c not in before]
        return got

    def attach_rigid(self):
        """Weld rigid objects that both jaws are touching to the gripper (the 'hold' skill)."""
        m, d = self.model, self.data
        jaw = m.body("moving_jaw_so101_v1").id
        got = []
        for name, bid in self.rigid.items():
            tf = tj = False
            for con in d.contact[: d.ncon]:
                b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
                if bid in (b1, b2):
                    o = b2 if b1 == bid else b1
                    tf |= o == self.gripper_body
                    tj |= o == jaw
            if tf and tj:
                e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"hold_{name}")
                R1 = d.xmat[self.gripper_body].reshape(3, 3)
                p1, p2 = d.xpos[self.gripper_body], d.xpos[bid]
                q1inv = np.zeros(4)
                mujoco.mju_negQuat(q1inv, d.xquat[self.gripper_body])
                rq = np.zeros(4)
                mujoco.mju_mulQuat(rq, q1inv, d.xquat[bid])
                m.eq_data[e, 0:3] = 0
                m.eq_data[e, 3:6] = R1.T @ (p2 - p1)
                m.eq_data[e, 6:10] = rq
                m.eq_data[e, 10] = 1
                d.eq_active[e] = 1
                self.pinned.append(e)
                got.append(name)
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] == bid:
                        m.geom_conaffinity[g] = 1
        return got

    def unpin(self):
        for e in self.pinned:
            self.data.eq_active[e] = 0
        self.pinned = []
        # restore finger collisions for released rigid bodies once the fingers have moved clear
        self.restore_collisions_at = self.time + 0.5

    def held_objects(self):
        """Names of objects in the gripper: pinned cloth, or rigid bodies touched by both jaws."""
        out = set()
        for c, info in self.cloth.items():
            if any(self.data.eq_active[e] for e in info["eq"]):
                out.add(c)
        m, d = self.model, self.data
        jaw = m.body("moving_jaw_so101_v1").id
        for name, bid in self.rigid.items():
            e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"hold_{name}")
            if e >= 0 and d.eq_active[e]:
                out.add(name)
                continue
            tf = tj = False
            for con in d.contact[: d.ncon]:
                b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
                if bid in (b1, b2):
                    o = b2 if b1 == bid else b1
                    tf |= o == self.gripper_body
                    tj |= o == jaw
            if tf and tj:
                out.add(name)
        return sorted(out)

    def object_positions(self):
        """Privileged ground truth (for scoring/logging only, never shown to the agent)."""
        out = {n: self.data.xpos[b].copy() for n, b in self.rigid.items()}
        for c in self.cloth:
            out[c] = self.cloth_verts(c).mean(0)
        return out

    def evaluate_sandwich(self):
        P = self.object_positions()
        pid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plate")
        px, py = self.model.geom_pos[pid][:2]
        plate_top = 0.0015 + 2 * PLATE[1]
        # the two slices are identical: the base is whichever slice is lower and closer to the plate centre
        # base = the slice nearest the plate centre (a slice lying flat on the mat is lower, but not the base);
        # if both are on the plate, the lower one
        dist = {b: float(np.hypot(P[b][0] - px, P[b][1] - py)) for b in ("bread_bottom", "bread_top")}
        on_plate = [b for b in dist if dist[b] < PLATE[0]]
        slices = sorted(on_plate, key=lambda b: P[b][2]) if len(on_plate) == 2 else sorted(dist, key=dist.get)
        bb, bt = P[slices[0]], P[slices[1]]
        res = {"base_slice": slices[0]}
        res["bottom_bread_on_plate"] = bool(np.hypot(bb[0] - px, bb[1] - py) < PLATE[0] - 0.01 and bb[2] < plate_top + BREAD[2] + 0.006)
        order = ["ham", "cheese", "lettuce"]
        for c in order:
            v = self.cloth_verts(c)
            cen = v.mean(0)
            frac_over = np.mean((np.abs(v[:, 0] - bb[0]) < BREAD[0] + 0.006) & (np.abs(v[:, 1] - bb[1]) < BREAD[1] + 0.006) & (v[:, 2] > bb[2]))
            res[f"{c}_on_bottom_bread"] = bool(frac_over > 0.5 and cen[2] > bb[2] + BREAD[2] - 0.002)
        res["top_bread_on_stack"] = bool(np.hypot(bt[0] - bb[0], bt[1] - bb[1]) < 0.025 and bt[2] > bb[2] + 2 * BREAD[2] + 0.001)
        zs = [P[c][2] for c in order]
        res["fillings_in_order_ham_cheese_lettuce"] = bool(all(res[f"{c}_on_bottom_bread"] for c in order) and zs[0] <= zs[1] + 0.001 and zs[1] <= zs[2] + 0.001)
        keys = ["bottom_bread_on_plate", "ham_on_bottom_bread", "cheese_on_bottom_bread", "lettuce_on_bottom_bread", "top_bread_on_stack"]
        res["score"] = round(sum(res[k] for k in keys) / len(keys), 3)
        res["success"] = bool(all(res[k] for k in keys))
        res["positions"] = {k: [round(float(x), 4) for x in v] for k, v in P.items()}
        return res

    def set_grip_force(self, newton_m):
        """Torque limit of the gripper servo (LeRobot also limits the gripper torque)."""
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
        self.model.actuator_forcerange[aid] = [-newton_m, newton_m]

    def set_tcp_for_gap(self, gap_m):
        """Agent TCP: midpoint between the fingertip pads for a given opening (gripper frame).
        With the suction tool the TCP is the centre of the cup lip instead."""
        if self.tool == "suction":
            self.model.site_pos[self.site] = CUP_POS
        else:
            self.model.site_pos[self.site] = [-0.0079 + max(gap_m, 0.004) / 2, -0.0002, -0.092]
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------ suction cup
    def cup_frame(self):
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "cup")
        c = self.data.site_xpos[sid].copy()
        n = -self.data.site_xmat[sid].reshape(3, 3)[:, 2]  # points out of the cup (approach direction)
        return c, n

    def _clamp_on(self, c, n):
        """Activate the vacuum clamp: pin the sealed patch flat onto the lip (in the cup body's frame)."""
        m, d = self.model, self.data
        sb = m.body("suction").id
        Rs = d.xmat[sb].reshape(3, 3)
        ps = d.xpos[sb]
        self._clamp_eqs = []
        for name, idx in self._locked.items():
            info = self.cloth[name]
            v = self.cloth_verts(name)
            for i in idx:
                p = v[i].copy()
                ax = (p - c) @ n
                p = p - n * (ax - 0.0004)  # flatten onto the lip plane
                e = info["eq"][i]
                m.eq_data[e, 0:3] = Rs.T @ (p - ps)
                m.eq_data[e, 3:6] = 0
                d.eq_active[e] = 1
                self._clamp_eqs.append(e)

    def _clamp_off(self):
        for e in getattr(self, "_clamp_eqs", []):
            self.data.eq_active[e] = 0
        self._clamp_eqs = []
        self._locked = None
        rw = getattr(self, "_rigid_weld", None)
        if rw is not None:
            self.data.eq_active[rw[1]] = 0
        self._rigid_weld = None

    def _clamp_update(self, c, n, f_full):
        """The clamp holds only while the vacuum can supply the force: if the constraint force needed to keep the
        patch on the lip exceeds pressure x area, the slice peels off (seal breaks)."""
        d = self.data
        eqs = set(getattr(self, "_clamp_eqs", []))
        if not eqs:
            self._locked = None
            return
        tot = 0.0
        for r in range(d.nefc):
            if d.efc_type[r] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[r] in eqs:
                tot += abs(d.efc_force[r])
        self.clamp_force = tot
        if tot > 0.85 * f_full:
            self._clamp_off()

    def _cup_solid(self):
        """The cup is a solid body: cloth vertices that slip inside its volume (between coarse mesh
        vertices) are pushed back out through the lip, so a leaf can never thread over the cup."""
        d = self.data
        c, n = self.cup_frame()
        for name, info in self.cloth.items():
            rel = self.cloth_verts(name) - c
            ax = rel @ n  # >0 below the lip, <0 inside/above
            lat = np.linalg.norm(rel - np.outer(ax, n), axis=1)
            inside = (ax < -0.0015) & (ax > -0.04) & (lat < CUP_R + 0.0012)
            for i in np.nonzero(inside)[0]:
                depth = -ax[i] - 0.0015
                d.xfrc_applied[info["bodies"][i], :3] += n * min(0.4, 400.0 * depth)

    def apply_suction(self):
        """Vacuum force = pressure difference x sealed area, only where a surface seals the cup lip."""
        m, d = self.model, self.data
        for b in self._suction_bodies:
            d.xfrc_applied[b] = 0
        self._cup_solid_pending = True
        self.seal = 0.0
        if not self.vacuum:
            if self.time < getattr(self, "blowoff_until", 0.0):
                self._blowoff()
            return
        c, n = self.cup_frame()
        v_cup = self._body_vel(self.gripper_body)
        area = np.pi * CUP_R**2
        f_full = VACUUM_KPA * 1e3 * area  # ~15 N for a perfect seal
        best = 0.0
        # cloth: the patch that sealed against the lip is clamped there by pressure until it peels off
        R = self.data.site_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "cup")].reshape(3, 3)
        locked = getattr(self, "_locked", None)
        if locked is None:
            locked = {}
            for name, info in self.cloth.items():
                v = self.cloth_verts(name)
                rel = v - c
                ax = rel @ n
                lat_v = rel - np.outer(ax, n)
                # the patch of material lying flat at the lip covers the cup; with a coarse mesh that
                # patch includes the vertices just beyond the rim, which the rim pins down too
                sp = CLOTH[name][2]
                latn = np.linalg.norm(lat_v, axis=1)
                eng = (latn < CUP_R + 0.7 * sp) & (ax > -0.003) & (ax < 0.0025)
                covered = latn.min() < 0.75 * sp  # some material near the centre: the lip is fully covered
                if eng.sum() >= 3 and covered:
                    idx = np.nonzero(eng)[0]
                    locked[name] = idx
            self._locked = locked if locked else None
            if self._locked:
                self._clamp_on(c, n)
            if self._locked is None:
                # lip only partly on a slice (its edge): a leaking, weak seal
                for name, info in self.cloth.items():
                    rel = self.cloth_verts(name) - c
                    ax = rel @ n
                    latn = np.linalg.norm(rel - np.outer(ax, n), axis=1)
                    k = int(((latn < CUP_R) & (ax > -0.003) & (ax < 0.0025)).sum())
                    if k:
                        best = max(best, 0.15 * min(k, 3))
        if self._locked:
            self._clamp_update(c, n, f_full)
            if self._locked:
                best = max(best, 0.85)
        # rigid bodies (bread): when the lip seals flat on a face, the pressure clamps the slice to the cup
        # (weld in its current pose); it lets go when holding it needs more than the (leaky) vacuum can give
        rw = getattr(self, "_rigid_weld", None)
        if rw is not None:
            name, e = rw
            ftot = ttot = 0.0
            k = 0
            for r in range(d.nefc):
                if d.efc_type[r] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and d.efc_id[r] == e:
                    if k < 3:
                        ftot += d.efc_force[r] ** 2
                    else:
                        ttot += d.efc_force[r] ** 2
                    k += 1
            f_max = f_full * 0.45  # porous bread leaks
            if np.sqrt(ftot) > f_max or np.sqrt(ttot) > f_max * CUP_R:
                d.eq_active[e] = 0
                self._rigid_weld = None
            else:
                best = max(best, 0.7)
        else:
            for name, bid in self.rigid.items():
                R = d.xmat[bid].reshape(3, 3)
                loc = R.T @ (c - d.xpos[bid])
                nl = R.T @ n
                face = int(np.argmax(np.abs(nl)))
                if abs(nl[face]) < 0.94:
                    continue
                half = BREAD
                gap = abs(loc[face]) - half[face]
                others = [i for i in range(3) if i != face]
                inside = all(abs(loc[i]) < half[i] - CUP_R * 0.6 for i in others)
                if inside and -0.003 < gap < 0.0025:
                    e = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"hold_{name}")
                    sb = m.body("suction").id
                    R1 = d.xmat[sb].reshape(3, 3)
                    q1inv = np.zeros(4)
                    mujoco.mju_negQuat(q1inv, d.xquat[sb])
                    rq = np.zeros(4)
                    mujoco.mju_mulQuat(rq, q1inv, d.xquat[bid])
                    m.eq_data[e, 0:3] = 0
                    m.eq_data[e, 3:6] = R1.T @ (d.xpos[bid] - d.xpos[sb])
                    m.eq_data[e, 6:10] = rq
                    m.eq_data[e, 10] = 1
                    d.eq_active[e] = 1
                    self._rigid_weld = (name, e)
                    best = max(best, 0.7)
                    break
        self.seal = best

    def set_suction_extended(self, extended):
        """Drive the linear actuator. The active tool (and TCP) follows: cup lip when extended, fingers when retracted."""
        self.slide_target = STROKE if extended else 0.0
        if not extended:
            self.set_vacuum(False)
        self.tool = "suction" if extended else "jaw"

    def slide_pos(self):
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "suction_slide")
        return float(self.data.qpos[self.model.jnt_qposadr[jid]]) if jid >= 0 else 0.0

    def set_vacuum(self, on):
        """Pump on/off. Switching off gives a short blow-off puff, like most vacuum kits."""
        if self.vacuum and not on:
            self.blowoff_until = self.time + 0.1
        if not on:
            self._clamp_off()
        self.vacuum = bool(on)

    def _blowoff(self):
        """A short, gentle puff that only breaks the seal: ~1x an item's weight for 0.1 s, never a launch."""
        d, m = self.data, self.model
        c, n = self.cup_frame()
        g = 9.81
        for name, info in self.cloth.items():
            rel = self.cloth_verts(name) - c
            ax = rel @ n
            lat = np.linalg.norm(rel - np.outer(ax, n), axis=1)
            for i in np.nonzero((lat < CUP_R) & (ax > -0.003) & (ax < 0.004))[0]:
                b = info["bodies"][i]
                d.xfrc_applied[b, :3] = n * m.body_mass[b] * g
        for name, bid in self.rigid.items():
            rel = d.xpos[bid] - c
            if np.linalg.norm(rel - (rel @ n) * n) < 0.02 and -0.015 < rel @ n < 0.02:
                d.xfrc_applied[bid, :3] = n * m.body_mass[bid] * g

    def _body_vel(self, b):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        return v[3:]

    def _rel_vel(self, b, v_cup):
        return self._body_vel(b) - v_cup

    # ------------------------------------------------------------ realism
    def randomize(self):
        """Jitter where things start (bread, fillings, plate) and the servos' calibration."""
        m, d, rng = self.model, self.data, self.rng
        pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plate")
        if not hasattr(self, "_plate0"):
            self._plate0 = m.geom_pos[pid].copy()
        m.geom_pos[pid] = self._plate0 + [rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), 0]
        for name, bid in self.rigid.items():
            jid = m.body_jntadr[bid]
            a = m.jnt_qposadr[jid]
            d.qpos[a : a + 2] += rng.uniform(-0.012, 0.012, 2)
            yaw = rng.uniform(-0.45, 0.45)
            d.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for name, info in self.cloth.items():
            shift = rng.uniform(-0.012, 0.012, 2)
            yaw = rng.uniform(-0.6, 0.6)
            Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            bodies = info["bodies"]
            pos0 = np.array([m.body_pos[b] + [d.qpos[m.jnt_qposadr[m.body_jntadr[b] + k]] for k in range(3)] for b in bodies])
            cen = pos0[:, :2].mean(0)
            new = pos0.copy()
            new[:, :2] = (pos0[:, :2] - cen) @ Rz.T + cen + shift
            for b, p in zip(bodies, new):
                for k in range(3):
                    d.qpos[m.jnt_qposadr[m.body_jntadr[b] + k]] = p[k] - m.body_pos[b][k]
        self.joint_offset[:5] = rng.normal(0, np.radians(0.8), 5)

    def believed_tcp(self):
        """TCP from forward kinematics of the encoder readings (what a real robot knows)."""
        d = self.ik_data
        d.qpos[:] = self.data.qpos
        for a, v in zip(self.qadr, self.q()):
            d.qpos[a] = v
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy()

    # ------------------------------------------------------------ recording
    def start_recording(self, fps=30):
        self.rec = {"fps": fps, "next": self.time, "t": [], "qpos": [], "vac": [], "events": []}
        self.record_frame()

    def record_frame(self):
        r = self.rec
        r["t"].append(self.time)
        r["qpos"].append(self.data.qpos.astype(np.float32).copy())
        r["vac"].append(float(self.seal) if self.vacuum else -1.0)
        r["next"] = self.time + 1.0 / r["fps"]

    def record_event(self, text):
        if self.rec is not None:
            self.rec["events"].append((len(self.rec["t"]), text))

    def save_recording(self, path):
        r = self.rec
        if not r or not r["t"]:
            return None
        pid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plate")
        meta = {"task": self.task_name, "fps": r["fps"], "events": r["events"], "plate_pos": self.model.geom_pos[pid].tolist() if pid >= 0 else None}
        np.savez_compressed(path, t=np.array(r["t"]), qpos=np.array(r["qpos"]), vac=np.array(r["vac"]), meta=json.dumps(meta))
        return path

    for f in (_clamp_on, _clamp_off, _clamp_update, _cup_solid, set_suction_extended, slide_pos, set_vacuum, _blowoff, _body_vel, _rel_vel, apply_suction, cup_frame, randomize, believed_tcp, start_recording, record_frame, record_event, save_recording, hold_now, attach_rigid, set_grip_force, set_tcp_for_gap, init_agent, cloth_verts, gripper_gap, pinch, unpin, held_objects, object_positions, evaluate_sandwich):
        setattr(Sim, f.__name__, f)


_sim_extras()
