// The lab in 3-D: real point cloud (reveal-by-keyframe shader), real TSDF mesh,
// Sionna ray-traced WiFi (beads, iso-surfaces, ray streams), field-on-floor,
// a procedural TurtleBot2e, routers with wavefronts, measurement beads and trails.
// Frame mapping: lab (x, y, z) → three (x, z − floorZ, −y)  [Sionna z is already above floor].
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { loadDataset, assetURL, fetchBinary } from '../engine/assets.js';
import { lut } from '../shared/colormaps.js';
import { semGroup } from '../shared/semantic.js';

export const toThree = (x, y, h = 0) => new THREE.Vector3(x, h, -y);

export function lutTexture(name = 'viridis') {
  const L = lut(name), data = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) { data[i * 4] = L[i * 3]; data[i * 4 + 1] = L[i * 3 + 1]; data[i * 4 + 2] = L[i * 3 + 2]; data[i * 4 + 3] = 255; }
  const t = new THREE.DataTexture(data, 256, 1, THREE.RGBAFormat);
  t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
  return t;
}

const SRGB2LIN = 'vec3 s2l(vec3 c){ return mix(c/12.92, pow((c+0.055)/1.055, vec3(2.4)), step(0.04045, c)); }';

// ------------------------------------------------------------------ points ----
/** Undo a gzip wrapper (the .pcz files are gzip streams; a host may also have unpacked them already). */
async function gunzip(buf) {
  const u8 = new Uint8Array(buf);
  if (u8[0] !== 0x1f || u8[1] !== 0x8b) return buf;
  if (typeof DecompressionStream === 'undefined') throw new Error('This browser cannot unpack the scan. Please use a current browser.');
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}

/** Decode a .pcz body (see tools/export_lab3d.py): nine byte planes of n values each, the voxel-index deltas
 *  (x, y, z as low and high bytes) and the colour deltas (r, g, b), in the Morton order of the voxels. */
export function decodePCZ(buf, meta) {
  const n = meta.count, b = new Uint8Array(buf);
  if (b.length !== 9 * n) throw new Error(`scan file has ${b.length} bytes, expected ${9 * n}`);
  const pos = new Float32Array(n * 3), col = new Uint8Array(n * 3);
  const lo = meta.bboxMin, v = meta.voxel, fz = meta.floorZ;
  let qx = 0, qy = 0, qz = 0, r = 0, g = 0, bl = 0;
  for (let i = 0; i < n; i++) {
    qx = (qx + (b[i] | (b[n + i] << 8))) & 0xffff;
    qy = (qy + (b[2 * n + i] | (b[3 * n + i] << 8))) & 0xffff;
    qz = (qz + (b[4 * n + i] | (b[5 * n + i] << 8))) & 0xffff;
    r = (r + b[6 * n + i]) & 0xff; g = (g + b[7 * n + i]) & 0xff; bl = (bl + b[8 * n + i]) & 0xff;
    // lab (x, y, z) → three (x, z − floorZ, −y), at the voxel centre
    pos[i * 3] = lo[0] + (qx + 0.5) * v;
    pos[i * 3 + 1] = lo[2] + (qz + 0.5) * v - fz;
    pos[i * 3 + 2] = -(lo[1] + (qy + 0.5) * v);
    col[i * 3] = r; col[i * 3 + 1] = g; col[i * 3 + 2] = bl;
  }
  return { pos, col };
}

/** The lab's dense scan as opaque round points, one per voxel (2 cm or 2.5 cm), in the capture's own colours.
 *  Floor points under the field layer are dropped (uFloorCut), so the field reads cleanly on the floor. */
export async function loadPoints(id) {
  const meta = await (await fetch(assetURL(`pc/points-${id}.pcz.json`))).json();
  const { pos, col } = decodePCZ(await gunzip(await fetchBinary(`pc/${meta.file}`)), meta);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3, true));
  g.computeBoundingSphere();
  const lo = meta.bboxMin, hi = meta.bboxMax;
  const mat = new THREE.ShaderMaterial({
    vertexColors: true, toneMapped: false,
    uniforms: {
      uSize: { value: 1.5 * meta.voxel }, uScale: { value: 1000 }, uMaxPx: { value: 28 }, uClip: { value: hi[2] - meta.floorZ + 1 },
      uFieldTex: { value: null }, uFieldBox: { value: new THREE.Vector4(0, 0, 1, 1) }, uFloorCut: { value: -1 },
    },
    vertexShader: /* glsl */`
      uniform float uSize, uScale, uMaxPx, uClip, uFloorCut; uniform sampler2D uFieldTex; uniform vec4 uFieldBox;
      varying vec3 vColor;
      void main(){
        vColor = color;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp(uSize * uScale / max(-mv.z, 0.1), 1.0, uMaxPx);
        bool cut = position.y > uClip;
        if (position.y < uFloorCut) {
          vec2 uv = (vec2(position.x, -position.z) - uFieldBox.xy) / uFieldBox.zw;
          cut = cut || (uv.x > 0.0 && uv.y > 0.0 && uv.x < 1.0 && uv.y < 1.0 && texture2D(uFieldTex, uv).a > 0.5);
        }
        if (cut) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; }
      }`,
    fragmentShader: /* glsl */`
      varying vec3 vColor;
      ${SRGB2LIN}
      void main(){
        vec2 d = gl_PointCoord - 0.5; if (dot(d, d) > 0.25) discard;
        gl_FragColor = vec4(s2l(vColor), 1.0);
        #include <colorspace_fragment>
      }`,
  });
  const pts = new THREE.Points(g, mat);
  pts.frustumCulled = false;
  pts.userData = { meta, count: meta.count, lo, hi };
  return pts;
}

// -------------------------------------------------------------------- mesh ----
const meshFiles = new Map();
/** Start fetching a mesh file early (idle prefetch); loadMesh() reuses the same request. */
export function fetchMesh(file) {
  if (!meshFiles.has(file)) meshFiles.set(file, fetchBinary(file).catch((e) => { meshFiles.delete(file); throw e; }));
  return meshFiles.get(file);
}

/** The lab's TSDF mesh in the capture's colours, or (semantic: the class list of pc/semantic-<id>.json) in the
 *  colours of the groups its semantic classes fold into (src/shared/semantic.js). */
export async function loadMesh(id, { clay = false, semantic = null, floorZ } = {}) {
  const loader = new GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  const file = `mesh/lab-${id}${semantic ? '-semantic' : ''}.glb`;
  const gltf = await loader.parseAsync(await fetchMesh(file), assetURL('mesh/'));
  const root = new THREE.Group();
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
    // the capture's vertex colours are sRGB bytes; glTF reads COLOR_0 as linear, which washes them out
    const col = o.geometry.attributes.color;
    if (col && semantic) {
      // each vertex carries its class's colour: look the class up, paint its group's colour
      const hex = (r, g, b) => (r << 16) | (g << 8) | b;
      const known = semantic.map((c) => ({ key: parseInt(c.color.slice(1), 16), rgb: [1, 3, 5].map((i) => parseInt(c.color.slice(i, i + 2), 16)), color: new THREE.Color(semGroup(c.name).color) }));
      const table = new Map(known.map((k) => [k.key, k.color]));
      const nearest = (r, g, b) => { let best = known[0], bd = Infinity; for (const k of known) { const d = (k.rgb[0] - r) ** 2 + (k.rgb[1] - g) ** 2 + (k.rgb[2] - b) ** 2; if (d < bd) { bd = d; best = k; } } return best.color; };
      const n = col.count, out = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const r = Math.round(255 * col.getComponent(i, 0)), g = Math.round(255 * col.getComponent(i, 1)), b = Math.round(255 * col.getComponent(i, 2)), k = hex(r, g, b);
        let c = table.get(k);
        if (!c) { c = nearest(r, g, b); table.set(k, c); }
        out[i * 3] = c.r; out[i * 3 + 1] = c.g; out[i * 3 + 2] = c.b;
      }
      o.geometry.setAttribute('color', new THREE.BufferAttribute(out, 3));
    } else if (col) {
      const L = new Float32Array(256);
      for (let i = 0; i < 256; i++) { const c = i / 255; L[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }
      const n = col.count, out = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = col.normalized && col.array instanceof Uint8Array ? L[col.array[i * col.itemSize + c]] : L[Math.round(255 * col.getComponent(i, c))];
      o.geometry.setAttribute('color', new THREE.BufferAttribute(out, 3));
    }
    o.material = clay
      ? new THREE.MeshStandardMaterial({ color: '#e7e2da', roughness: 0.92, metalness: 0.0 })
      : new THREE.MeshStandardMaterial({ vertexColors: true, roughness: semantic ? 0.95 : 0.85, metalness: 0.0, flatShading: false });
  });
  const inner = gltf.scene;
  // GLB stores lab coordinates (z up): rotate into three's y-up frame and lift the floor to 0
  inner.rotation.x = -Math.PI / 2;
  inner.position.y = -(floorZ ?? 0);
  root.add(inner);
  return root;
}

// ------------------------------------------------------------- Sionna RT ----
export async function loadRF3D(key = 'lab') {
  const { meta, arrays } = await loadDataset('rf3d', `rf3d-${key}`);
  const group = new THREE.Group();
  const [lo, hi] = meta.colourRange;
  // beads
  const n = meta.beads;
  const pos = new Float32Array(n * 3), val = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = arrays.beadPos[i * 3], y = arrays.beadPos[i * 3 + 1], z = arrays.beadPos[i * 3 + 2];
    pos[i * 3] = x; pos[i * 3 + 1] = z; pos[i * 3 + 2] = -y;
    val[i] = (arrays.beadDbm[i] - lo) / (hi - lo);
  }
  const bg = new THREE.BufferGeometry();
  bg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  bg.setAttribute('val', new THREE.BufferAttribute(val, 1));
  const beadMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uLut: { value: lutTexture('turbo') }, uTime: { value: 0 }, uSize: { value: 0.16 }, uScale: { value: 1000 }, uOpacity: { value: 0.0 }, uMin: { value: 0.0 } },
    vertexShader: /* glsl */`
      attribute float val; uniform float uTime, uSize, uScale, uMin; varying float vV; varying float vA;
      void main(){ vV = clamp(val, 0.0, 1.0); vec4 mv = modelViewMatrix * vec4(position, 1.0);
        float tw = 0.75 + 0.25 * sin(uTime * 2.0 + position.x * 1.7 + position.z * 1.3);
        vA = smoothstep(uMin, uMin + 0.12, vV) * tw;
        gl_Position = projectionMatrix * mv; gl_PointSize = uSize * (0.35 + vV) * uScale / max(-mv.z, 0.1); }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uLut; uniform float uOpacity; varying float vV; varying float vA;
      ${SRGB2LIN}
      void main(){ vec2 d = gl_PointCoord - 0.5; float r = length(d); if (r > 0.5) discard;
        float glow = pow(1.0 - r * 2.0, 2.2);
        vec3 c = s2l(texture2D(uLut, vec2(vV, 0.5)).rgb);
        gl_FragColor = vec4(c * glow * 1.2, glow * uOpacity * vA);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const beads = new THREE.Points(bg, beadMat); beads.frustumCulled = false;
  group.add(beads);

  // iso-surfaces
  const [blo, bhi] = meta.isoBox;
  const isos = [];
  meta.isos.forEach((iso, lvl) => {
    const q = arrays[`iso${lvl}V`], f = arrays[`iso${lvl}F`];
    const p = new Float32Array(q.length);
    for (let i = 0; i < q.length / 3; i++) {
      const x = blo[0] + q[i * 3] / 65535 * (bhi[0] - blo[0]);
      const y = blo[1] + q[i * 3 + 1] / 65535 * (bhi[1] - blo[1]);
      const z = blo[2] + q[i * 3 + 2] / 65535 * (bhi[2] - blo[2]);
      p[i * 3] = x; p[i * 3 + 1] = z; p[i * 3 + 2] = -y;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(p, 3));
    geo.setIndex(new THREE.BufferAttribute(f.length && f.constructor === Uint16Array ? f : new Uint32Array(f), 1));
    geo.computeVertexNormals();
    const col = new THREE.Color().setRGB(...iso.rgb, THREE.SRGBColorSpace);
    const m = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
      uniforms: { uColor: { value: col }, uOpacity: { value: 0.0 }, uTime: { value: 0 } },
      vertexShader: /* glsl */`varying vec3 vN; varying vec3 vV; varying float vY;
        void main(){ vec4 mv = modelViewMatrix * vec4(position,1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); vY = position.y; gl_Position = projectionMatrix * mv; }`,
      fragmentShader: /* glsl */`uniform vec3 uColor; uniform float uOpacity, uTime; varying vec3 vN; varying vec3 vV; varying float vY;
        void main(){ float fr = pow(1.0 - abs(dot(vN, vV)), 2.0);
          float scan = 0.6 + 0.4 * sin(vY * 9.0 - uTime * 2.2);
          gl_FragColor = vec4(uColor * (0.25 + 1.6 * fr) * scan, (0.06 + 0.5 * fr) * uOpacity);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    });
    const mesh = new THREE.Mesh(geo, m);
    mesh.renderOrder = 2 + lvl;
    isos.push(mesh); group.add(mesh);
  });

  // ray streams
  const pts = arrays.rayPts, start = arrays.rayStart, power = arrays.rayPower;
  const segPos = [], segU = [], segP = [];
  for (let r = 0; r < start.length; r++) {
    const a = start[r], b = r + 1 < start.length ? start[r + 1] : pts.length / 3;
    let L = 0; const lens = [0];
    for (let k = a + 1; k < b; k++) { L += Math.hypot(pts[k * 3] - pts[(k - 1) * 3], pts[k * 3 + 1] - pts[(k - 1) * 3 + 1], pts[k * 3 + 2] - pts[(k - 1) * 3 + 2]); lens.push(L); }
    const pn = Math.max(0, Math.min(1, (power[r] + 110) / 80));
    for (let k = a + 1; k < b; k++) {
      for (const kk of [k - 1, k]) {
        segPos.push(pts[kk * 3], pts[kk * 3 + 2], -pts[kk * 3 + 1]);
        segU.push(lens[kk - a]); segP.push(pn);
      }
    }
  }
  const rg = new THREE.BufferGeometry();
  rg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(segPos), 3));
  rg.setAttribute('u', new THREE.BufferAttribute(new Float32Array(segU), 1));
  rg.setAttribute('pw', new THREE.BufferAttribute(new Float32Array(segP), 1));
  const rayMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uTime: { value: 0 }, uOpacity: { value: 0.0 }, uSpeed: { value: 4.0 }, uColor: { value: new THREE.Color('#fde68a') }, uMinP: { value: 0.0 } },
    vertexShader: /* glsl */`attribute float u; attribute float pw; varying float vU; varying float vP; void main(){ vU = u; vP = pw; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: /* glsl */`uniform float uTime, uOpacity, uSpeed, uMinP; uniform vec3 uColor; varying float vU; varying float vP;
      void main(){ if (vP < uMinP) discard; float ph = fract(vU * 0.18 - uTime * uSpeed * 0.18);
        float pulse = smoothstep(0.0, 0.08, ph) * (1.0 - smoothstep(0.08, 0.35, ph));
        float a = (0.07 + 0.9 * pulse) * (0.25 + 0.75 * vP) * uOpacity;
        gl_FragColor = vec4(uColor * (0.6 + 2.2 * pulse), a);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  const rays = new THREE.LineSegments(rg, rayMat); rays.frustumCulled = false;
  group.add(rays);

  const aps = meta.aps.map((a) => ({ name: a.name, pos: new THREE.Vector3(a.xyz[0], a.xyz[2], -a.xyz[1]) }));
  return { group, beads, isos, rays, aps, meta, setTime(t) { beadMat.uniforms.uTime.value = t; rayMat.uniforms.uTime.value = t; for (const m of isos) m.material.uniforms.uTime.value = t; } };
}

// ------------------------------------------------------------ field floor ----
/**
 * Floor plane textured with a field raster (dBm) through a colormap. The texture is mipmapped (no crawling
 * pixels when the view turns), and the colours run on past the floor's edge with zero opacity, so the
 * filtered edge never darkens; `bleed` rings past the edge stay opaque, for views whose walls cover them.
 */
export function fieldFloor(grid, { cmap = 'viridis', height = 0.03, bleed = 0 } = {}) {
  const w = grid.nx * grid.res, h = grid.ny * grid.res;
  const geo = new THREE.PlaneGeometry(w, h);
  geo.rotateX(-Math.PI / 2);
  const data = new Uint8Array(grid.nx * grid.ny * 4);
  const tex = new THREE.DataTexture(data, grid.nx, grid.ny, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace; tex.magFilter = THREE.LinearFilter; tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true; tex.anisotropy = 8; tex.needsUpdate = true;
  const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, opacity: 0.9, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(toThree(grid.x0 - grid.res / 2 + w / 2, grid.y0 - grid.res / 2 + h / 2, height));
  mesh.renderOrder = 1;
  const L = lut(cmap), nx = grid.nx, ny = grid.ny, ring = new Uint8Array(nx * ny);
  mesh.userData.set = (F, mask, lo, hi, cm = cmap) => {
    const LL = cm === cmap ? L : lut(cm);
    ring.fill(0);
    for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) {
      const k = i * nx + j, p = k * 4;
      const v = F[k];
      if (!Number.isFinite(v) || (mask && !mask[k])) { data[p + 3] = 0; continue; }
      const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo))), li = Math.round(t * 255) * 3;
      data[p] = LL[li]; data[p + 1] = LL[li + 1]; data[p + 2] = LL[li + 2]; data[p + 3] = 235; ring[k] = 1;
    }
    // grow the coloured area outwards, ring by ring, with the mean colour of the cells already coloured
    for (let r = 2; r <= bleed + 2; r++) {
      const add = [];
      for (let i = 0; i < ny; i++) for (let j = 0; j < nx; j++) {
        const k = i * nx + j; if (ring[k]) continue;
        let a = 0, b = 0, c = 0, m = 0;
        for (const [di, dj] of [[0, 1], [0, -1], [1, 0], [-1, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]]) {
          const ii = i + di, jj = j + dj; if (ii < 0 || jj < 0 || ii >= ny || jj >= nx) continue;
          const q = ii * nx + jj; if (!ring[q] || ring[q] === r) continue;
          a += data[q * 4]; b += data[q * 4 + 1]; c += data[q * 4 + 2]; m++;
        }
        if (m) add.push(k, a / m, b / m, c / m);
      }
      for (let q = 0; q < add.length; q += 4) { const k = add[q], p = k * 4; data[p] = add[q + 1]; data[p + 1] = add[q + 2]; data[p + 2] = add[q + 3]; data[p + 3] = r - 1 <= bleed ? 235 : 0; ring[k] = r; }
    }
    tex.needsUpdate = true;
  };
  return mesh;
}

/** A raster as a single-channel texture for the point shader (values normalised to [0,1]). */
export function fieldTexture(grid, F, mask, lo, hi) {
  const data = new Uint8Array(grid.nx * grid.ny * 4);
  for (let k = 0; k < grid.nx * grid.ny; k++) {
    const v = F[k];
    if (!Number.isFinite(v) || (mask && !mask[k])) continue;
    data[k * 4] = Math.round(255 * Math.max(0, Math.min(1, (v - lo) / (hi - lo)))); data[k * 4 + 3] = 255;
  }
  const t = new THREE.DataTexture(data, grid.nx, grid.ny, THREE.RGBAFormat);
  t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearFilter; t.needsUpdate = true;
  return { texture: t, box: new THREE.Vector4(grid.x0 - grid.res / 2, grid.y0 - grid.res / 2, grid.nx * grid.res, grid.ny * grid.res) };
}

// ---------------------------------------------------------------- props ----
export function makeRouter({ color = '#facc15' } = {}) {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.05, 0.17), new THREE.MeshStandardMaterial({ color: '#111827', roughness: 0.4, metalness: 0.3 }));
  body.position.y = 0.025; g.add(body);
  const antMat = new THREE.MeshStandardMaterial({ color: '#1f2937', roughness: 0.5 });
  for (const x of [-0.1, 0, 0.1]) { const a = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.01, 0.2, 8), antMat); a.position.set(x, 0.14, -0.07); a.rotation.x = -0.15; g.add(a); }
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.014, 12, 8), new THREE.MeshBasicMaterial({ color }));
  led.position.set(0.09, 0.052, 0.086); g.add(led);
  // wavefront rings
  const rings = [];
  for (let i = 0; i < 3; i++) {
    const m = new THREE.Mesh(new THREE.RingGeometry(0.96, 1.0, 64), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.0, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }));
    m.rotation.x = -Math.PI / 2; m.position.y = 0.03; g.add(m); rings.push(m);
  }
  const halo = new THREE.Mesh(new THREE.SphereGeometry(0.09, 16, 12), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.35, blending: THREE.AdditiveBlending, depthWrite: false }));
  halo.position.y = 0.06; g.add(halo);
  g.userData.tick = (t, span = 3.2) => {
    rings.forEach((m, i) => { const ph = (t * 0.45 + i / 3) % 1; const s = 0.15 + ph * span; m.scale.set(s, s, s); m.material.opacity = 0.75 * (1 - ph) ** 1.6; });
    halo.material.opacity = 0.25 + 0.15 * Math.sin(t * 3);
  };
  return g;
}

export function makeTurtleBot({ accent = '#22d3ee' } = {}) {
  const g = new THREE.Group();
  const dark = new THREE.MeshStandardMaterial({ color: '#1e293b', roughness: 0.55, metalness: 0.2 });
  const plate = new THREE.MeshStandardMaterial({ color: '#334155', roughness: 0.7, metalness: 0.1 });
  const metal = new THREE.MeshStandardMaterial({ color: '#cbd5e1', roughness: 0.3, metalness: 0.8 });
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.176, 0.176, 0.09, 40), dark); base.position.y = 0.055; g.add(base);
  const bumper = new THREE.Mesh(new THREE.TorusGeometry(0.176, 0.012, 8, 40, Math.PI), new THREE.MeshStandardMaterial({ color: '#0f172a' }));
  bumper.rotation.x = Math.PI / 2; bumper.rotation.z = -Math.PI / 2; bumper.position.y = 0.04; g.add(bumper);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.18, 0.006, 6, 48), new THREE.MeshBasicMaterial({ color: accent }));
  ring.rotation.x = Math.PI / 2; ring.position.y = 0.1; g.add(ring);
  for (const y of [0.16, 0.36, 0.56]) { const p = new THREE.Mesh(new THREE.CylinderGeometry(0.165, 0.165, 0.012, 40), plate); p.position.y = y; g.add(p); }
  for (const a of [0.4, 2.0, 3.6, 5.2]) for (const [y0, y1] of [[0.1, 0.16], [0.16, 0.36], [0.36, 0.56]]) {
    const s = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, y1 - y0, 6), metal);
    s.position.set(0.13 * Math.cos(a), (y0 + y1) / 2, 0.13 * Math.sin(a)); g.add(s);
  }
  const cam = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.045, 0.26), new THREE.MeshStandardMaterial({ color: '#0b1220', roughness: 0.4 }));
  cam.position.set(0.05, 0.6, 0); g.add(cam);
  const lens = new THREE.Mesh(new THREE.CircleGeometry(0.012, 16), new THREE.MeshBasicMaterial({ color: accent }));
  lens.position.set(0.081, 0.6, 0.05); lens.rotation.y = Math.PI / 2; g.add(lens);
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.005, 0.22, 6), metal); mast.position.set(-0.09, 0.67, 0); g.add(mast);
  const tip = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 8), new THREE.MeshBasicMaterial({ color: accent })); tip.position.set(-0.09, 0.79, 0); g.add(tip);
  const glow = new THREE.Mesh(new THREE.CircleGeometry(0.34, 40), new THREE.MeshBasicMaterial({ color: accent, transparent: true, opacity: 0.16, depthWrite: false, blending: THREE.AdditiveBlending }));
  glow.rotation.x = -Math.PI / 2; glow.position.y = 0.012; g.add(glow);
  g.userData.tick = (t) => { tip.material.color.setHSL(0.52, 0.9, 0.55 + 0.2 * Math.sin(t * 6)); };
  return g;
}

/** Instanced measurement beads (RSSI readings) coloured through a colormap. */
export function makeReadings(capacity = 4000, { cmap = 'viridis', radius = 0.045, height = 0.5 } = {}) {
  const geo = new THREE.SphereGeometry(radius, 10, 8);
  const mat = new THREE.MeshBasicMaterial({ toneMapped: false });
  const mesh = new THREE.InstancedMesh(geo, mat, capacity);
  mesh.count = 0;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  const L = lut(cmap), m4 = new THREE.Matrix4(), c = new THREE.Color();
  mesh.userData.set = (readings, lo, hi) => {
    const n = Math.min(readings.length, capacity);
    for (let i = 0; i < n; i++) {
      const [x, y, v] = readings[i];
      m4.makeTranslation(x, height, -y);
      mesh.setMatrixAt(i, m4);
      const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo))), li = Math.round(t * 255) * 3;
      c.setRGB(L[li] / 255, L[li + 1] / 255, L[li + 2] / 255, THREE.SRGBColorSpace);
      mesh.setColorAt(i, c);
    }
    mesh.count = n;
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  };
  mesh.frustumCulled = false;
  return mesh;
}

/** A polyline trail at a fixed height. */
export function makeTrail(color = '#22d3ee', height = 0.04, capacity = 20000) {
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(capacity * 3);
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setDrawRange(0, 0);
  const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.9 }));
  line.frustumCulled = false;
  line.userData.set = (pts) => {
    const n = Math.min(pts.length, capacity);
    for (let i = 0; i < n; i++) { pos[i * 3] = pts[i][0]; pos[i * 3 + 1] = height; pos[i * 3 + 2] = -pts[i][1]; }
    geo.attributes.position.needsUpdate = true; geo.setDrawRange(0, n);
  };
  return line;
}

export function label(text, cls = 'fl-3d-label') {
  const el = document.createElement('div');
  el.className = cls; el.textContent = text;
  return new CSS2DObject(el);
}

/** Smooth camera move (returns a promise). */
export function flyTo(stage, pos, target, duration = 1.6) {
  const cam = stage.camera, ctl = stage.controls;
  const p0 = cam.position.clone(), t0 = ctl ? ctl.target.clone() : new THREE.Vector3();
  const p1 = pos.clone(), t1 = target.clone();
  return new Promise((resolve) => {
    // wall-clock time, not the stage's clamped frame steps: on a slow device the flight ends on time
    // in fewer, larger steps instead of running in slow motion
    let start = null;
    const off = stage.onFrame(() => {
      const now = performance.now();
      start ??= now;
      const k = Math.min(1, (now - start) / 1000 / duration), e = k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
      cam.position.lerpVectors(p0, p1, e);
      if (ctl) ctl.target.lerpVectors(t0, t1, e); else cam.lookAt(t1);
      if (k >= 1) { off(); resolve(); return false; }
      return true;
    });
  });
}
