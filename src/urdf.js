// Minimal URDF loader for the SO-101 description: builds an Object3D tree of
// links and revolute joints with STL visuals.
import { Group, Mesh, Vector3, Euler, Quaternion } from 'three/webgpu';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { prepareGeometry } from './materials.js';

const parseVec = (s, d = [0, 0, 0]) => (s ? s.trim().split(/\s+/).map(Number) : d);

function applyOrigin(obj, el) {
  const o = el && el.querySelector(':scope > origin');
  const xyz = parseVec(o?.getAttribute('xyz'));
  const rpy = parseVec(o?.getAttribute('rpy'));
  obj.position.set(...xyz);
  // URDF rpy is extrinsic X-Y-Z == intrinsic Z-Y-X
  obj.quaternion.setFromEuler(new Euler(rpy[0], rpy[1], rpy[2], 'ZYX'));
}

export class Joint extends Group {
  constructor(name, axis, lower, upper) {
    super();
    this.name = name;
    this.axis = new Vector3(...axis).normalize();
    this.lower = lower;
    this.upper = upper;
    this.angle = 0;
    this.motion = new Group(); // rotates about axis
    this.add(this.motion);
    this._q = new Quaternion();
  }
  setAngle(a) {
    this.angle = Math.min(this.upper, Math.max(this.lower, a));
    this.motion.quaternion.setFromAxisAngle(this.axis, this.angle);
    return this.angle;
  }
}

export async function loadURDF(url, materialFor) {
  const base = url.substring(0, url.lastIndexOf('/') + 1);
  const xml = new DOMParser().parseFromString(await (await fetch(url)).text(), 'text/xml');
  const robot = xml.querySelector('robot');

  // load unique meshes once
  const stl = new STLLoader();
  const files = [...new Set([...robot.querySelectorAll('visual mesh')].map((m) => m.getAttribute('filename')))];
  const geoms = {};
  await Promise.all(
    files.map(async (f) => {
      const g = await stl.loadAsync(base + f);
      geoms[f] = prepareGeometry(g, f);
    }),
  );

  const links = {};
  for (const l of robot.querySelectorAll(':scope > link')) {
    const g = new Group();
    g.name = l.getAttribute('name');
    for (const v of l.querySelectorAll(':scope > visual')) {
      const file = v.querySelector('mesh').getAttribute('filename');
      const matName = v.querySelector('material')?.getAttribute('name');
      const mesh = new Mesh(geoms[file], materialFor(matName, file));
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.name = file.split('/').pop();
      applyOrigin(mesh, v);
      g.add(mesh);
    }
    links[g.name] = g;
  }

  const joints = {};
  const childOf = new Set();
  for (const j of robot.querySelectorAll(':scope > joint')) {
    const name = j.getAttribute('name');
    const type = j.getAttribute('type');
    const parent = links[j.querySelector('parent').getAttribute('link')];
    const child = links[j.querySelector('child').getAttribute('link')];
    const lim = j.querySelector('limit');
    const joint = new Joint(
      name,
      parseVec(j.querySelector('axis')?.getAttribute('xyz'), [0, 0, 1]),
      type === 'revolute' ? Number(lim.getAttribute('lower')) : 0,
      type === 'revolute' ? Number(lim.getAttribute('upper')) : 0,
    );
    applyOrigin(joint, j);
    joint.motion.add(child);
    parent.add(joint);
    childOf.add(child.name);
    if (type === 'revolute') joints[name] = joint;
  }

  const rootLink = Object.values(links).find((l) => !childOf.has(l.name));
  const robotObj = new Group();
  robotObj.name = robot.getAttribute('name');
  robotObj.add(rootLink);
  robotObj.rotation.x = -Math.PI / 2; // URDF is Z-up
  return { robot: robotObj, links, joints };
}
