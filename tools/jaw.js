(() => {
  const s = window.__sim, T = s.THREE;
  const gl = s.model.links.gripper_link, mj = s.model.links.moving_jaw_so101_v1_link;
  const tcpL = gl.worldToLocal(s.arm.tcp());
  const wristL = gl.worldToLocal(s.model.joints.wrist_flex.getWorldPosition(new T.Vector3()));
  const fixedMesh = gl.children.find(o => o.name.startsWith('wrist_roll_follower'));
  const jawMesh = mj.children.find(o => o.isMesh);
  const pts = (mesh, frame) => { const p = mesh.geometry.attributes.position, out = []; const m = new T.Matrix4().copy(frame.matrixWorld).invert().multiply(mesh.matrixWorld); for (let i = 0; i < p.count; i += 3) out.push(new T.Vector3().fromBufferAttribute(p, i).applyMatrix4(m)); return out; };
  const fixed = pts(fixedMesh, gl);
  // fixed-jaw points within 5 cm of tcp
  const near = fixed.filter(v => v.distanceTo(tcpL) < 0.05);
  const res = { tcpL: tcpL.toArray().map(x => +x.toFixed(4)), wristL: wristL.toArray().map(x => +x.toFixed(4)), fixedBox: new T.Box3().setFromPoints(near), angles: [] };
  for (const a of [-0.17, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]) {
    s.model.joints.gripper.setAngle(a); s.model.robot.updateMatrixWorld(true);
    const mv = pts(jawMesh, gl).filter(v => v.distanceTo(tcpL) < 0.05);
    res.angles.push([a, new T.Box3().setFromPoints(mv)]);
  }
  return JSON.stringify(res, (k, v) => typeof v === 'number' ? +v.toFixed(4) : v);
})()
