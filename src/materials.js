// Materials and geometry preparation for a physically plausible look:
// FDM-printed PLA with visible layer lines, matte servo housings, wood desk, cutting mat.
import * as THREE from 'three/webgpu';
import { mergeVertices, toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

const LAYER_H = 0.0002; // 0.2 mm layer height
const LINE_W = 0.00045; // extrusion width on top surfaces
const LAYERS_PER_TILE = 32;

// ---------- geometry ----------
// Smooth the faceted STL normals (keeping hard edges), then project per-face UVs so the
// layer-line normal map runs along the print direction (the part's thinnest axis, as
// printed flat on the bed).
export function prepareGeometry(src) {
  src.deleteAttribute('normal');
  const merged = mergeVertices(src, 1e-6);
  const g = toCreasedNormals(merged, THREE.MathUtils.degToRad(35));

  g.computeBoundingBox();
  const size = g.boundingBox.getSize(new THREE.Vector3()).toArray();
  const a = size.indexOf(Math.min(...size)); // layer (build) axis
  const b = (a + 1) % 3;
  const c = (a + 2) % 3;

  const pos = g.attributes.position;
  const uv = new Float32Array(pos.count * 2);
  const p = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
  const n = new THREE.Vector3();
  const sideScale = 1 / (LAYER_H * LAYERS_PER_TILE);
  const topScale = 1 / (LINE_W * LAYERS_PER_TILE);
  const k = Math.SQRT1_2;
  for (let i = 0; i < pos.count; i += 3) {
    for (let j = 0; j < 3; j++) p[j].fromBufferAttribute(pos, i + j);
    n.subVectors(p[2], p[1]).cross(new THREE.Vector3().subVectors(p[0], p[1])).normalize();
    const na = n.getComponent(a);
    const nb = n.getComponent(b);
    const nc = n.getComponent(c);
    for (let j = 0; j < 3; j++) {
      const v = p[j].toArray();
      let u, w;
      if (Math.abs(na) > 0.75) {
        // top / bottom skin: diagonal extrusion lines
        u = (v[b] * k + v[c] * k) * topScale;
        w = (v[b] * k - v[c] * k) * topScale;
      } else {
        // walls: horizontal layer lines
        u = (Math.abs(nb) > Math.abs(nc) ? v[c] : v[b]) * sideScale;
        w = v[a] * sideScale;
      }
      uv[(i + j) * 2] = u;
      uv[(i + j) * 2 + 1] = w;
    }
  }
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  const indexed = mergeVertices(g, 1e-6);
  indexed.computeTangents();
  indexed.computeBoundingBox();
  indexed.computeBoundingSphere();
  return indexed;
}

// ---------- procedural textures ----------
function rng(seed) {
  return () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
}

function layerNormalMap() {
  const W = 64;
  const PX = 16; // pixels per layer
  const H = LAYERS_PER_TILE * PX;
  const rand = rng(7);
  const amp = Array.from({ length: LAYERS_PER_TILE }, () => 0.75 + rand() * 0.5);
  const wob = Array.from({ length: LAYERS_PER_TILE }, () => rand() * Math.PI * 2);
  const height = (x, y) => {
    const yy = ((y % H) + H) % H;
    const l = Math.floor(yy / PX);
    const t = (yy % PX) / PX;
    const bead = Math.sqrt(Math.max(0, 1 - (2 * t - 1) ** 2));
    return bead * amp[l] * (1 + 0.08 * Math.sin((x / W) * Math.PI * 2 + wob[l]));
  };
  const data = new Uint8Array(W * H * 4);
  const s = 2.2;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dx = (height(x + 1, y) - height(x - 1, y)) * 0.5;
      const dy = (height(x, y + 1) - height(x, y - 1)) * 0.5;
      const nv = new THREE.Vector3(-dx * s, -dy * s, 1).normalize();
      const i = (y * W + x) * 4;
      data[i] = (nv.x * 0.5 + 0.5) * 255;
      data[i + 1] = (nv.y * 0.5 + 0.5) * 255;
      data[i + 2] = (nv.z * 0.5 + 0.5) * 255;
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function cuttingMatTexture() {
  // 450 x 300 mm self-healing mat, generated per pixel (no 2D canvas dependency)
  const W = 2048;
  const H = Math.round((W * 300) / 450);
  const data = new Uint8Array(W * H * 4);
  const base = [0x1d, 0x4a, 0x3c];
  const line = [214, 230, 205];
  const pxPerMm = W / 450;
  // value noise for mottling
  const G = 64;
  const rand = rng(11);
  const grid = Array.from({ length: (G + 1) * (G + 1) }, () => rand());
  const noise = (u, v) => {
    const x = u * G, y = v * G;
    const xi = Math.floor(x), yi = Math.floor(y);
    const fx = x - xi, fy = y - yi;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const g = (i, j) => grid[Math.min(G, j) * (G + 1) + Math.min(G, i)];
    return (g(xi, yi) * (1 - sx) + g(xi + 1, yi) * sx) * (1 - sy) + (g(xi, yi + 1) * (1 - sx) + g(xi + 1, yi + 1) * sx) * sy;
  };
  const lineAlpha = (mm, major) => {
    const d = Math.abs(mm - Math.round(mm)) * pxPerMm * 10; // distance to nearest cm line in px
    const w = major ? 1.6 : 0.7;
    return Math.max(0, Math.min(1, w + 0.5 - d));
  };
  for (let y = 0; y < H; y++) {
    const ymm = y / pxPerMm;
    for (let x = 0; x < W; x++) {
      const xmm = x / pxPerMm;
      const n = noise(x / W, y / H) * 0.6 + noise((x / W) * 7.3 % 1, (y / H) * 7.3 % 1) * 0.4;
      const shade = 0.9 + n * 0.2;
      let r = base[0] * shade, g = base[1] * shade, b = base[2] * shade;
      const cx = xmm / 10, cy = ymm / 10;
      const ax = lineAlpha(cx, Math.round(cx) % 5 === 0);
      const ay = lineAlpha(cy, Math.round(cy) % 5 === 0);
      let a = Math.max(ax, ay) * 0.55;
      // dashed diagonals
      const t1 = Math.abs(ymm - (xmm * 300) / 450);
      const t2 = Math.abs(ymm - (300 - (xmm * 300) / 450));
      const dash = (xmm % 6) < 3.5;
      const da = dash ? Math.max(0, 1 - Math.min(t1, t2) * pxPerMm * 0.6) * 0.5 : 0;
      r = r * (1 - a) + line[0] * a;
      g = g * (1 - a) + line[1] * a;
      b = b * (1 - a) + line[2] * a;
      r = r * (1 - da) + 240 * da;
      g = g * (1 - da) + 200 * da;
      b = b * (1 - da) + 80 * da;
      const i = (y * W + x) * 4;
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

// ---------- materials ----------
export const PLA_COLORS = {
  'HF Yellow': 0xf2c21b,
  'Matte White': 0xe9e6df,
  'Galaxy Black': 0x1b1b1d,
  Orange: 0xf26a1b,
  'Sky Blue': 0x3a8fd6,
  Red: 0xc4231e,
};

export function createMaterials() {
  const layer = layerNormalMap();
  const pla = new THREE.MeshPhysicalMaterial({
    color: PLA_COLORS['HF Yellow'],
    roughness: 0.42,
    metalness: 0,
    normalMap: layer,
    normalScale: new THREE.Vector2(0.55, 0.55),
    specularIntensity: 0.6,
    ior: 1.46,
  });
  pla.name = 'PLA';
  const servo = new THREE.MeshPhysicalMaterial({
    color: 0x0f0f10,
    roughness: 0.58,
    metalness: 0,
    specularIntensity: 0.55,
    clearcoat: 0.08,
    clearcoatRoughness: 0.5,
  });
  servo.name = 'STS3215';
  return { pla, servo, layer };
}

export async function createEnvironmentMaterials() {
  const tl = new THREE.TextureLoader();
  const load = (f, srgb) =>
    tl.loadAsync(f).then((t) => {
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.repeat.set(2.2, 1.2);
      t.anisotropy = 8;
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      return t;
    });
  const [diff, nor, rough] = await Promise.all([
    load('textures/wood_diff.jpg', true),
    load('textures/wood_nor_gl.jpg', false),
    load('textures/wood_rough.jpg', false),
  ]);
  const wood = new THREE.MeshPhysicalMaterial({
    map: diff,
    normalMap: nor,
    roughnessMap: rough,
    roughness: 1,
    clearcoat: 0.12,
    clearcoatRoughness: 0.45,
  });
  wood.name = 'Wood';
  const mat = new THREE.MeshPhysicalMaterial({
    map: cuttingMatTexture(),
    roughness: 0.78,
    specularIntensity: 0.35,
  });
  mat.name = 'CuttingMat';
  return { wood, mat };
}
