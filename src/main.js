import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { WebGPUPathTracer, OIDNDenoiser } from 'three-gpu-pathtracer/webgpu';
import { PhysicalCamera } from 'three-gpu-pathtracer';
import { initUNetFromURL } from 'oidn-webgpu';
import GUI from 'lil-gui';
import { loadURDF } from './urdf.js';
import { createMaterials, createEnvironmentMaterials, PLA_COLORS } from './materials.js';
import { ArmController, JOINTS } from './arm.js';

const statusEl = document.getElementById('status');
const loadMsg = (t) => (document.getElementById('loadmsg').textContent = t);

const params = {
  renderer: 'Path traced',
  denoise: true,
  maxSamples: 256,
  bounces: 6,
  exposure: 1.0,
  environment: 'Loft studio',
  envRotation: 200,
  envIntensity: 1.0,
  dof: true,
  fStop: 5.6,
  filamentColor: 'HF Yellow',
  layerLines: 0.55,
  keyLight: 6,
  speed: 1,
};
const ENVS = { 'Loft studio': 'hdri/studio.hdr', 'Small room': 'hdri/room.hdr' };

async function main() {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser. Use a recent Chrome/Edge (or enable WebGPU flags).');

  // ---------- renderer ----------
  const renderer = new THREE.WebGPURenderer({ antialias: true, trackTimestamp: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = params.exposure;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  document.body.appendChild(renderer.domElement);
  await renderer.init();
  if (!renderer.backend.isWebGPUBackend) throw new Error('A WebGPU device could not be created (renderer fell back to WebGL).');

  const scene = new THREE.Scene();
  const overlay = new THREE.Scene(); // gizmos, never path traced

  const camera = new PhysicalCamera(32, innerWidth / innerHeight, 0.01, 50);
  camera.position.set(0.55, 0.32, 0.5);
  camera.fStop = params.fStop;
  camera.apertureBlades = 7;

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0.08, 0.1, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.minDistance = 0.12;
  controls.maxDistance = 3;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.update();

  // ---------- environment ----------
  loadMsg('Loading environment…');
  const hdrLoader = new HDRLoader();
  const envCache = {};
  async function setEnv(name) {
    const tex = envCache[name] ?? (envCache[name] = await hdrLoader.loadAsync(ENVS[name]));
    tex.mapping = THREE.EquirectangularReflectionMapping;
    scene.environment = tex;
    scene.background = tex;
    applyEnvRotation();
  }
  function applyEnvRotation() {
    const r = THREE.MathUtils.degToRad(params.envRotation);
    scene.environmentRotation.set(0, r, 0);
    scene.backgroundRotation.set(0, r, 0);
    scene.environmentIntensity = params.envIntensity;
    scene.backgroundIntensity = params.envIntensity;
  }
  await setEnv(params.environment);

  // soft key light (a large lamp up and to the side)
  const key = new THREE.SpotLight(0xfff1e0, params.keyLight, 0, THREE.MathUtils.degToRad(40), 0.8, 2);
  key.position.set(-0.55, 1.15, 0.65);
  key.target.position.set(0.1, 0, 0);
  key.radius = 0.18; // path tracer: area-light softness
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.bias = -0.0002;
  key.shadow.normalBias = 0.002;
  key.shadow.radius = 6;
  key.shadow.camera.near = 0.3;
  key.shadow.camera.far = 3;
  scene.add(key, key.target);

  // ---------- desk ----------
  loadMsg('Loading materials…');
  const envMats = await createEnvironmentMaterials();
  const desk = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.04, 0.9), envMats.wood);
  desk.position.set(0.1, -0.0215, 0);
  desk.receiveShadow = true;
  scene.add(desk);
  const mat = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.0015, 0.3), envMats.mat);
  mat.position.set(0.14, -0.00075, 0);
  mat.rotation.y = Math.PI / 2;
  mat.receiveShadow = true;
  scene.add(mat);

  // ---------- robot ----------
  loadMsg('Loading SO-ARM101 meshes…');
  const mats = createMaterials();
  const model = await loadURDF('so101/so101_new_calib.urdf', (name) => (name === 'sts3215' ? mats.servo : mats.pla));
  scene.add(model.robot);
  model.robot.updateMatrixWorld(true);
  // sit the base on the desk surface
  const bb = new THREE.Box3().setFromObject(model.robot);
  model.robot.position.y = -bb.min.y;
  model.robot.updateMatrixWorld(true);

  // ---------- props ----------
  const arm = new ArmController(model, scene);
  const cubeColors = [0xc81e1e, 0x1c5fc8, 0x1f9a4a];
  const cubeSize = 0.025;
  const cubeGeo = new THREE.BoxGeometry(cubeSize, cubeSize, cubeSize, 1, 1, 1);
  roundBox(cubeGeo, 0.0022);
  cubeColors.forEach((col, i) => {
    const m = new THREE.MeshPhysicalMaterial({ color: col, roughness: 0.35, clearcoat: 0.4, clearcoatRoughness: 0.2, normalMap: mats.layer, normalScale: new THREE.Vector2(0.4, 0.4) });
    const c = new THREE.Mesh(cubeGeo, m);
    c.castShadow = c.receiveShadow = true;
    c.position.set(0.2 + (i === 1 ? 0.04 : 0), cubeSize / 2, -0.09 + i * 0.09);
    c.rotation.y = (i - 1) * 0.35;
    c.userData = { size: cubeSize, home: c.position.clone(), homeYaw: c.rotation.y };
    scene.add(c);
    arm.cubes.push(c);
  });

  // ---------- IK gizmo ----------
  const targetMarker = new THREE.Mesh(new THREE.SphereGeometry(0.006, 24, 16), new THREE.MeshBasicMaterial({ color: 0x55ddff, transparent: true, opacity: 0.85, depthTest: false }));
  targetMarker.renderOrder = 10;
  overlay.add(targetMarker);
  const gizmo = new TransformControls(camera, renderer.domElement);
  gizmo.setSize(0.7);
  gizmo.attach(targetMarker);
  overlay.add(gizmo.getHelper());
  gizmo.addEventListener('dragging-changed', (e) => (controls.enabled = !e.value));
  gizmo.addEventListener('objectChange', () => {
    targetMarker.position.y = Math.max(0.005, targetMarker.position.y);
    arm.ikTarget.copy(targetMarker.position);
  });
  const setGizmoVisible = (v) => {
    targetMarker.visible = v;
    gizmo.getHelper().visible = v;
    gizmo.enabled = v;
  };

  // home pose
  // ready pose: gripper hovering over the workspace, pointing down (solved with IK from the zero pose)
  arm.solveIK(new THREE.Vector3(0.17, 0.11, 0), true, 200);
  const home = { ...arm.cmd, wrist_roll: 0, gripper: 0.35 };
  Object.assign(arm.cmd, home);
  arm.apply(home);
  arm.homePose = home;
  arm.initJawContact();

  // ---------- path tracer ----------
  loadMsg('Building acceleration structures…');
  const pt = new WebGPUPathTracer(renderer);
  pt.maxBounces = params.bounces;
  pt.maxSamples = params.maxSamples;
  pt.minSamples = 1;
  pt.renderDelay = 0;
  pt.fadeDuration = 120;
  pt.filterGlossyFactor = 0.5;
  pt.dynamicLowRes = false;
  // count path-traced frames since the last reset; the raster view stays up until enough have accumulated
  let ptFrames = 0;
  const ptReset = pt.reset.bind(pt);
  pt.reset = () => {
    ptFrames = 0;
    ptReset();
  };
  let denoiser = null;
  function setDenoise(on) {
    if (on && !denoiser) denoiser = new OIDNDenoiser({ initUNetFromURL, auxWeightsUrl: 'weights/rt_hdr_alb_nrm.tza' });
    pt.setDenoiser(on ? denoiser : null);
  }
  setDenoise(params.denoise);
  let samples = 0;
  let stage = '';
  pt.addEventListener('progress', (e) => {
    stage = e.stage;
    if (e.samples) samples = e.samples.avg;
  });
  pt.addEventListener('complete', () => (stage = 'complete'));
  await pt.setScene(scene, camera);

  // ---------- GUI ----------
  const gui = new GUI({ title: 'SO-ARM101 Sim' });
  const fMode = gui.addFolder('Control');
  const modeParam = { mode: 'Joints' };
  const jointCtrls = {};
  fMode
    .add(modeParam, 'mode', ['Joints', 'IK target', 'Pick & place demo'])
    .name('Mode')
    .onChange(setMode)
    .listen();
  fMode.add(params, 'speed', 0.2, 2, 0.05).name('Servo speed').onChange((v) => (arm.speed = v));
  fMode.add({ home: () => { setMode('Joints'); Object.assign(arm.cmd, home); } }, 'home').name('Home pose');
  fMode.add({ reset: () => resetCubes() }, 'reset').name('Reset cubes');
  const fJ = gui.addFolder('Joints (commanded)');
  for (const n of JOINTS) {
    const j = model.joints[n];
    jointCtrls[n] = fJ
      .add(arm.cmd, n, j.lower, j.upper, 0.001)
      .name(n.replace('_', ' '))
      .listen()
      .onChange(() => modeParam.mode !== 'Joints' && n !== 'gripper' && setMode('Joints'));
  }
  const fR = gui.addFolder('Rendering');
  fR.add(params, 'renderer', ['Path traced', 'Raster (fast)']).name('Renderer');
  fR.add(params, 'denoise').name('AI denoiser (OIDN)').onChange(setDenoise);
  fR.add(params, 'maxSamples', 16, 2048, 1).name('Max samples').onChange((v) => (pt.maxSamples = v));
  fR.add(params, 'bounces', 1, 12, 1).name('Bounces').onChange((v) => {
    pt.maxBounces = v;
    pt.reset();
  });
  fR.add(params, 'exposure', 0.2, 3, 0.01).name('Exposure').onChange((v) => (renderer.toneMappingExposure = v));
  fR.add(params, 'dof').name('Depth of field').onChange(() => { updateCam(); });
  fR.add(params, 'fStop', 1.4, 22, 0.1).name('f-stop').onChange(() => updateCam());
  const fS = gui.addFolder('Scene');
  fS.add(params, 'environment', Object.keys(ENVS)).name('HDRI').onChange(async (v) => {
    await setEnv(v);
    pt.updateEnvironment();
  });
  fS.add(params, 'envRotation', 0, 360, 1).name('HDRI rotation').onChange(() => {
    applyEnvRotation();
    pt.updateEnvironment();
  });
  fS.add(params, 'envIntensity', 0, 3, 0.01).name('HDRI intensity').onChange(() => {
    applyEnvRotation();
    pt.updateEnvironment();
  });
  fS.add(params, 'keyLight', 0, 30, 0.1).name('Key light').onChange((v) => {
    key.intensity = v;
    pt.updateLights();
  });
  fS.add(params, 'filamentColor', Object.keys(PLA_COLORS)).name('Filament').onChange((v) => {
    mats.pla.color.setHex(PLA_COLORS[v]);
    pt.updateMaterials();
  });
  fS.add(params, 'layerLines', 0, 1.5, 0.01).name('Layer lines').onChange((v) => {
    mats.pla.normalScale.set(v, v);
    pt.updateMaterials();
  });
  fJ.close();
  fS.close();

  function setMode(m) {
    modeParam.mode = m;
    arm.mode = m === 'IK target' ? 'ik' : m === 'Pick & place demo' ? 'demo' : 'joints';
    if (arm.mode === 'demo') arm.startDemo();
    if (arm.mode === 'ik') {
      arm.ikTarget.copy(arm.tcp());
      targetMarker.position.copy(arm.ikTarget);
    }
    setGizmoVisible(arm.mode === 'ik');
  }
  setMode('Joints');

  function resetCubes() {
    if (arm.held) {
      scene.attach(arm.held);
      arm.held = null;
      arm.gripStop = null;
    }
    arm.cubes.forEach((c, i) => {
      c.position.copy(c.userData.home);
      c.rotation.set(0, (i - 1) * 0.35, 0);
      c.userData.falling = false;
      c.updateMatrixWorld(true);
    });
    if (arm.mode === 'demo') arm.startDemo();
    arm.moved = true;
  }

  addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
      e.preventDefault();
      setMode(arm.mode === 'demo' ? 'Joints' : 'Pick & place demo');
    }
  });

  // ---------- camera / focus ----------
  let camDirty = true;
  function updateCam() {
    camera.fStop = params.dof ? params.fStop : 1e6;
    camera.focusDistance = camera.position.distanceTo(controls.target);
    camDirty = true;
  }
  controls.addEventListener('change', updateCam);
  updateCam();

  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
    camDirty = true;
  });

  // ---------- loop ----------
  const timer = new THREE.Timer();
  let lastMode = params.renderer;
  let lastMotion = 0;
  let ptStale = true;
  let fps = 60;
  // Compile the path-tracing kernels up front: compilation blocks the main thread, so do it
  // behind the loading screen instead of mid-simulation. Fall back to raster if it takes too long.
  loadMsg('Compiling path tracer kernels… (first run can take ~30 s)');
  await new Promise((resolve) => {
    const t0 = performance.now();
    let frames = 0;
    renderer.setAnimationLoop(() => {
      pt.renderToCanvas = false;
      pt.renderSample();
      if (!pt.compiling) frames++;
      if (frames > 3 || performance.now() - t0 > 120000) {
        renderer.setAnimationLoop(null);
        if (pt.compiling) console.warn('Path tracer still compiling after 120 s; continuing with raster preview.');
        resolve();
      }
    });
  });
  document.getElementById('loading').classList.add('done');

  renderer.setAnimationLoop(() => {
    timer.update();
    const dt = Math.min(timer.getDelta(), 1 / 30);
    fps = fps * 0.95 + (1 / Math.max(dt, 1e-3)) * 0.05;
    controls.update();

    // fixed sub-steps for the servo model
    const sub = 4;
    for (let i = 0; i < sub; i++) arm.step(dt / sub);
    if (arm.mode === 'ik') targetMarker.position.copy(arm.ikTarget);

    const pathTraced = params.renderer === 'Path traced';
    const now = performance.now();
    if (arm.moved || camDirty || lastMode !== params.renderer) lastMotion = now;
    // Hybrid: rasterize while anything moves, path trace once the scene has been still for a moment.
    const still = now - lastMotion > 200;
    let showingPT = false;
    if (pathTraced && still) {
      if (ptStale) {
        pt.updateTransforms();
        pt.updateCamera();
        ptStale = false;
        ptFrames = 0;
      }
      showingPT = !pt.compiling && ptFrames >= 20;
      pt.renderToCanvas = showingPT;
      pt.renderSample();
      if (!pt.compiling) ptFrames++;
      if (!showingPT) renderer.render(scene, camera);
    } else {
      ptStale = true;
      renderer.render(scene, camera);
    }
    arm.moved = false;
    camDirty = false;
    lastMode = params.renderer;

    if (overlay.children.some((o) => o.visible)) {
      renderer.autoClear = false;
      renderer.clearDepth();
      renderer.render(overlay, camera);
      renderer.autoClear = true;
    }

    const tcp = arm.tcp();
    statusEl.textContent = pathTraced && !showingPT
      ? (pt.compiling && still ? 'Compiling path tracer… (raster preview)' : `Raster preview (moving) · ${fps.toFixed(0)} fps`)
      : pathTraced
      ? `Path traced · ${stage === 'complete' ? 'converged' : stage || 'rendering'} · ${Math.floor(samples)} spp${params.denoise ? ' · denoised' : ''}`
      : `Raster · ${fps.toFixed(0)} fps`;
    statusEl.textContent += ` · TCP ${(tcp.x * 100).toFixed(1)}, ${(tcp.y * 100).toFixed(1)}, ${(tcp.z * 100).toFixed(1)} cm${arm.held ? ' · holding cube' : ''}`;
  });

  // debug / automation hook
  window.__sim = { THREE, scene, camera, controls, arm, model, pt, params, setMode, renderer, updateCam, get samples() { return samples; }, get stage() { return stage; } };
}

// bevel a box's edges by pushing vertices toward a rounded shape (cheap rounded cube)
function roundBox(geo, r) {
  geo.computeBoundingBox();
  const h = geo.boundingBox.max.x;
  const g2 = new THREE.BoxGeometry(h * 2, h * 2, h * 2, 12, 12, 12);
  const p = g2.attributes.position;
  const nrm = g2.attributes.normal;
  const v = new THREE.Vector3();
  const inner = h - r;
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i);
    const c = new THREE.Vector3(Math.max(-inner, Math.min(inner, v.x)), Math.max(-inner, Math.min(inner, v.y)), Math.max(-inner, Math.min(inner, v.z)));
    const d = v.clone().sub(c);
    if (d.lengthSq() > 1e-12) {
      d.setLength(r);
      const n = d.clone().normalize();
      nrm.setXYZ(i, n.x, n.y, n.z);
    }
    p.setXYZ(i, c.x + d.x, c.y + d.y, c.z + d.z);
  }
  geo.copy(g2);
  geo.computeTangents();
}

main().catch((err) => {
  console.error(err);
  const box = document.getElementById('loadmsg');
  box.textContent = '';
  const div = document.createElement('div');
  div.id = 'error';
  div.textContent = `Failed to start: ${err.message}`;
  box.appendChild(div);
});
