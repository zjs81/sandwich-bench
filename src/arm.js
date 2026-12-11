// Arm controller: servo dynamics (STS3215-like), damped-least-squares IK,
// a simple grasp model and a scripted pick-and-place task.
import * as THREE from 'three/webgpu';

export const JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];
const IK_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex'];

// STS3215 @7.4V: ~0.22 s / 60deg no-load. Keep a margin for load.
const VMAX = 3.6; // rad/s
const AMAX = 22; // rad/s^2

const _v = new THREE.Vector3();
const _w = new THREE.Vector3();

function solve(A, b) {
  // Gaussian elimination with partial pivoting, A is n x n (array of arrays)
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
    [M[i], M[p]] = [M[p], M[i]];
    const d = M[i][i] || 1e-12;
    for (let r = i + 1; r < n; r++) {
      const f = M[r][i] / d;
      for (let c = i; c <= n; c++) M[r][c] -= f * M[i][c];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = M[i][n];
    for (let c = i + 1; c < n; c++) s -= M[i][c] * x[c];
    x[i] = s / (M[i][i] || 1e-12);
  }
  return x;
}

export class ArmController {
  constructor(model, scene) {
    this.model = model;
    this.scene = scene;
    this.joints = model.joints;
    this.graspLocal = new THREE.Vector3(-0.0079 + 0.0125, -0.0002, -0.09);
    this.gripperLink = model.links.gripper_link;
    this.cmd = {};
    this.vel = {};
    for (const n of JOINTS) {
      this.cmd[n] = 0;
      this.vel[n] = 0;
    }
    this.cubes = [];
    this.held = null;
    this.gripStop = null;
    this.mode = 'joints'; // joints | ik | demo
    this.ikTarget = new THREE.Vector3(0.2, 0.08, 0);
    this.ikTopDown = true;
    this.speed = 1;
    this.moved = true;
    this.task = null;
  }

  // ---------- kinematics helpers ----------
  // Grasp point: centred between the jaw pads, 1.4 cm back from the fingertips
  // (gripper_link frame: jaws extend along -Z, fixed-jaw inner face at x = -7.9 mm).
  ee(out = new THREE.Vector3()) {
    return this.gripperLink.localToWorld(out.copy(this.graspLocal));
  }
  tcp(out) {
    return this.ee(out);
  }
  approach(out = new THREE.Vector3()) {
    this.gripperLink.getWorldDirection(out); // local +Z
    return out.negate();
  }
  // world yaw of the jaw closing axis (gripper local X) projected on the table
  jawYaw() {
    const e = this.gripperLink.matrixWorld.elements;
    return Math.atan2(-e[2], e[0]);
  }
  actual() {
    const o = {};
    for (const n of JOINTS) o[n] = this.joints[n].angle;
    return o;
  }
  apply(angles) {
    for (const n in angles) this.joints[n].setAngle(angles[n]);
    this.model.robot.updateMatrixWorld(true);
  }

  /** Solve IK for the commanded pose. Optionally align the jaws to a yaw (mod 90deg). Returns position error (m). */
  solveIK(target, topDown = true, iters = 40, yaw = null) {
    const saved = this.actual();
    const q = {};
    for (const n of JOINTS) q[n] = this.cmd[n];
    this.apply(q);
    const down = new THREE.Vector3(0, -1, 0);
    const wDir = topDown ? 0.05 : 0;
    const p = new THREE.Vector3();
    const d = new THREE.Vector3();
    const p1 = new THREE.Vector3();
    const d1 = new THREE.Vector3();
    const eps = 1e-4;
    let err = Infinity;
    for (let it = 0; it < iters; it++) {
      this.ee(p);
      this.approach(d);
      const e = [target.x - p.x, target.y - p.y, target.z - p.z, (down.x - d.x) * wDir, (down.y - d.y) * wDir, (down.z - d.z) * wDir];
      err = Math.hypot(e[0], e[1], e[2]);
      if (err < 1e-4 && (!topDown || d.dot(down) > 0.9995)) break;
      const J = IK_JOINTS.map((n) => {
        const j = this.joints[n];
        const a0 = j.angle;
        j.setAngle(a0 + eps);
        this.model.robot.updateMatrixWorld(true);
        this.ee(p1);
        this.approach(d1);
        j.setAngle(a0);
        return [(p1.x - p.x) / eps, (p1.y - p.y) / eps, (p1.z - p.z) / eps, ((d1.x - d.x) / eps) * wDir, ((d1.y - d.y) / eps) * wDir, ((d1.z - d.z) / eps) * wDir];
      });
      this.model.robot.updateMatrixWorld(true);
      const n = IK_JOINTS.length;
      const lambda2 = 0.0002;
      const JtJ = Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => J[r].reduce((s, v, k) => s + v * J[c][k], 0) + (r === c ? lambda2 : 0)));
      const Jte = J.map((col) => col.reduce((s, v, k) => s + v * e[k], 0));
      const dq = solve(JtJ, Jte);
      const maxStep = 0.2;
      IK_JOINTS.forEach((nm, i) => {
        const j = this.joints[nm];
        j.setAngle(j.angle + Math.max(-maxStep, Math.min(maxStep, dq[i])));
      });
      this.model.robot.updateMatrixWorld(true);
    }
    if (yaw !== null) {
      // rotate the wrist so the jaws close on a pair of the cube's faces
      const roll = this.joints.wrist_roll;
      const wrap = (x) => {
        x = ((x % (Math.PI / 2)) + Math.PI / 2) % (Math.PI / 2);
        return x > Math.PI / 4 ? x - Math.PI / 2 : x;
      };
      for (let k = 0; k < 6; k++) {
        const e0 = wrap(yaw - this.jawYaw());
        if (Math.abs(e0) < 1e-4) break;
        const r0 = roll.angle;
        roll.setAngle(r0 + 0.01);
        this.model.robot.updateMatrixWorld(true);
        const de = (wrap(yaw - this.jawYaw()) - e0) / 0.01;
        roll.setAngle(r0 - (Math.abs(de) > 1e-3 ? e0 / de : 0));
        this.model.robot.updateMatrixWorld(true);
      }
      this.cmd.wrist_roll = roll.angle;
    }
    for (const n of IK_JOINTS) this.cmd[n] = this.joints[n].angle;
    this.apply(saved);
    return err;
  }

  // ---------- simulation ----------
  setCommand(name, v) {
    const j = this.joints[name];
    this.cmd[name] = Math.min(j.upper, Math.max(j.lower, v));
  }

  settled(tol = 0.01) {
    return JOINTS.every((n) => {
      const target = n === 'gripper' && this.gripStop !== null ? Math.max(this.cmd[n], this.gripStop) : this.cmd[n];
      return Math.abs(this.joints[n].angle - target) < tol && Math.abs(this.vel[n]) < 0.05;
    });
  }

  step(dt) {
    if (this.mode === 'ik') this.solveIK(this.ikTarget, this.ikTopDown, 8);
    if (this.mode === 'demo') this.runTask(dt);

    let moved = false;
    const vmax = VMAX * this.speed;
    const amax = AMAX * this.speed * this.speed;
    for (const n of JOINTS) {
      const j = this.joints[n];
      let target = this.cmd[n];
      // jaw blocked by a held object
      if (n === 'gripper' && this.gripStop !== null) target = Math.max(target, this.gripStop);
      const err = target - j.angle;
      const vDes = Math.sign(err) * Math.min(vmax, Math.sqrt(2 * amax * Math.abs(err)) * 0.95);
      const dv = Math.max(-amax * dt, Math.min(amax * dt, vDes - this.vel[n]));
      this.vel[n] += dv;
      let next = j.angle + this.vel[n] * dt;
      if ((err > 0 && next > target) || (err < 0 && next < target)) {
        next = target;
        this.vel[n] = 0;
      }
      if (Math.abs(next - j.angle) > 1e-7) {
        j.setAngle(next);
        moved = true;
      }
    }
    if (moved) this.model.robot.updateMatrixWorld(true);
    this.updateGrasp();
    if (this.updateCubes(dt)) moved = true;
    this.moved = this.moved || moved;
    return moved;
  }

  // ---------- grasping ----------
  // Jaw contact is tested against the real moving-jaw mesh: while the gripper closes around a
  // cube, the jaw stops at the first angle where its surface touches the cube.
  initJawContact() {
    const jawLink = this.model.links.moving_jaw_so101_v1_link;
    const mesh = jawLink.children.find((o) => o.isMesh);
    const pos = mesh.geometry.attributes.position;
    const tipW = this.ee(new THREE.Vector3());
    const toLink = new THREE.Matrix4().copy(jawLink.matrixWorld).invert().multiply(mesh.matrixWorld);
    const tipLocal = jawLink.worldToLocal(tipW.clone());
    this.jawPts = [];
    for (let i = 0; i < pos.count; i++) {
      const v = new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(toLink);
      if (v.distanceTo(tipLocal) < 0.045) this.jawPts.push(v);
    }
    this.jawLink = jawLink;
  }

  jawTouches(cube) {
    const m = new THREE.Matrix4().copy(cube.matrixWorld).invert().multiply(this.jawLink.matrixWorld);
    const h = cube.userData.size / 2 + 0.0004;
    for (const p of this.jawPts) {
      _v.copy(p).applyMatrix4(m);
      if (Math.abs(_v.x) < h && Math.abs(_v.y) < h && Math.abs(_v.z) < h) return true;
    }
    return false;
  }

  updateGrasp() {
    const g = this.joints.gripper;
    if (this.held) {
      if (this.cmd.gripper > this.gripStop + 0.04) {
        const c = this.held;
        this.scene.attach(c);
        c.userData.vy = 0;
        c.userData.falling = true;
        this.held = null;
        this.gripStop = null;
      }
      return;
    }
    if (this.vel.gripper >= -1e-3 || !this.jawPts) return;
    const gp = this.ee(new THREE.Vector3());
    for (const c of this.cubes) {
      if (c.userData.falling) continue;
      const local = c.worldToLocal(gp.clone());
      const h = c.userData.size / 2;
      if (Math.abs(local.x) > h + 0.008 || Math.abs(local.y) > h + 0.008 || Math.abs(local.z) > h + 0.008) continue;
      if (this.jawTouches(c)) {
        this.gripStop = g.angle + 0.002;
        this.vel.gripper = 0;
        this.held = c;
        this.gripperLink.attach(c);
      }
      break;
    }
  }

  updateCubes(dt) {
    let any = false;
    for (const c of this.cubes) {
      if (!c.userData.falling) continue;
      any = true;
      const h = c.userData.size / 2;
      let floor = h;
      for (const o of this.cubes) {
        if (o === c || o.userData.falling || o === this.held) continue;
        const oh = o.userData.size / 2;
        if (Math.abs(o.position.x - c.position.x) < oh + h - 0.004 && Math.abs(o.position.z - c.position.z) < oh + h - 0.004 && o.position.y < c.position.y) {
          floor = Math.max(floor, o.position.y + oh + h);
        }
      }
      c.userData.vy -= 9.81 * dt;
      c.position.y += c.userData.vy * dt;
      // settle rotation to upright, keep yaw
      const e = new THREE.Euler().setFromQuaternion(c.quaternion, 'YXZ');
      const up = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, e.y, 0, 'YXZ'));
      c.quaternion.slerp(up, Math.min(1, dt * 12));
      if (c.position.y <= floor) {
        c.position.y = floor;
        c.quaternion.copy(up);
        c.userData.falling = false;
      }
      c.updateMatrixWorld(true);
    }
    return any;
  }

  // ---------- scripted task ----------
  startDemo() {
    this.mode = 'demo';
    this.task = { queue: [], wait: 0 };
  }

  planNext() {
    // alternately stack cubes on the first one, then put them back on their homes
    const t = this.task;
    const free = this.cubes;
    if (!t.phase || t.phase === 'unstack-done') {
      t.phase = 'stack';
      t.order = [...free].sort((a, b) => a.userData.home.z - b.userData.home.z);
      t.idx = 1;
    }
    if (t.phase === 'stack') {
      if (t.idx >= t.order.length) {
        t.phase = 'unstack';
        t.idx = t.order.length - 1;
      } else {
        const base = t.order[0];
        const cube = t.order[t.idx];
        const h = cube.userData.size;
        const y = base.userData.home.y + base.userData.size / 2 + h * (t.idx - 1) + h / 2 + 0.001;
        const dest = new THREE.Vector3(base.position.x, y, base.position.z);
        this.pickPlace(cube, dest, () => new THREE.Euler().setFromQuaternion(base.quaternion, 'YXZ').y);
        t.idx++;
        return;
      }
    }
    if (t.phase === 'unstack') {
      if (t.idx < 1) {
        t.phase = 'unstack-done';
        this.queueHome();
        return;
      }
      const cube = t.order[t.idx];
      this.pickPlace(cube, cube.userData.home.clone(), () => cube.userData.homeYaw);
      t.idx--;
    }
  }

  pickPlace(cube, dest, destYaw) {
    const q = this.task.queue;
    const open = 0.75;
    const hover = 0.06;
    const cubeYaw = () => new THREE.Euler().setFromQuaternion(cube.quaternion, 'YXZ').y;
    const yaw = cubeYaw;
    // while carrying, turn the wrist so the cube lands with the destination's yaw
    const placeYaw = () => this.jawYaw() + (destYaw() - cubeYaw());
    q.push({ grip: open });
    q.push({ to: () => cube.position.clone().add(new THREE.Vector3(0, hover, 0)), yaw });
    q.push({ to: () => cube.position.clone(), yaw, slow: true });
    q.push({ grip: this.joints.gripper.lower, wait: 0.2 });
    q.push({ to: () => cube.position.clone().add(new THREE.Vector3(0, hover, 0)) });
    q.push({ to: () => dest.clone().add(new THREE.Vector3(0, hover + 0.01, 0)), yaw: placeYaw });
    q.push({ to: () => dest.clone().add(new THREE.Vector3(0, 0.0015, 0)), slow: true });
    q.push({ grip: open, wait: 0.25 });
    q.push({ to: () => dest.clone().add(new THREE.Vector3(0, hover, 0)) });
  }

  queueHome() {
    this.task.queue.push({ joints: { ...this.homePose }, wait: 1.2 });
  }

  runTask(dt) {
    const t = this.task;
    if (t.current) {
      if (!this.settled(t.current.slow ? 0.004 : 0.012)) return;
      t.wait -= dt;
      if (t.wait > 0) return;
      t.current = null;
    }
    if (!t.queue.length) this.planNext();
    const s = t.queue.shift();
    if (!s) return;
    t.current = s;
    t.wait = s.wait ?? 0.08;
    if (s.grip !== undefined) this.cmd.gripper = s.grip;
    if (s.joints) Object.assign(this.cmd, s.joints);
    if (s.to) {
      const yaw = s.yaw ? s.yaw() : null;
      this.solveIK(s.to(), true, 80, yaw);
    }
  }
}
