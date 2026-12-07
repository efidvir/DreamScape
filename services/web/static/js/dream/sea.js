// The living sea. A painted water surface on Gerstner waves (see waves.js), brush strokes
// that ride the swell and travel with the wind, foam where the crests fold, the glitter
// path of the sun or moon, and spray thrown up by breaking crests and by waves on rocks.
// Every sea is drawn from its own seed: its wind, swell, colours and rocks differ.
import * as THREE from 'three';
import { color, solid, dreamClock } from './kit.js';
import { roughen, instanced } from './geo.js';
import { pointsMaterial, dreamU } from './points.js';
import { makeWaves, waveUniforms, SEA_GLSL, seaHeight, seaReach } from './waves.js';

// How rough the sea is with the weather.
const STATE = { clear: 0.75, mist: 0.55, rain: 1.05, snow: 0.85, storm: 1.5 };

// deep, shallow, foam: by the time of day
const WATER = {
  night: ['#04122a', '#123a5e', '#9db8d8'], dawn: ['#173149', '#3d6f8d', '#ffe2d0'],
  day: ['#0a456e', '#2c8fae', '#f2fbff'], dusk: ['#1a1d3b', '#4a4f7b', '#ffd2b0'],
};
const GLITTER = { night: 0.55, dawn: 1.25, day: 1.0, dusk: 1.3 };

const SURFACE_VS = `
${SEA_GLSL}
uniform float uTime;
varying vec3 vW;
#include <fog_pars_vertex>
void main(){
  vec4 w0 = modelMatrix * vec4(position, 1.0);
  vec3 N; float J;
  vW = seaSurface(w0.xz, uTime, N, J);
  vec4 mvPosition = viewMatrix * vec4(vW, 1.0);
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;

const SURFACE_FS = `
${SEA_GLSL}
uniform float uTime, uOpacity, uGlitter, uPaintK;
uniform vec3 uDeep, uShallow, uFoam, uSkyTop, uHorizon, uSunDir, uSunColor;
varying vec3 vW;
#include <fog_pars_fragment>
float h2(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float n2(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }
void main(){
  vec3 N; float J;
  vec3 P = seaSurface(vW.xz, uTime, N, J);      // the normal per pixel keeps far glitter sharp
  vec3 V = normalize(cameraPosition - vW);
  float fres = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  vec3 R = reflect(-V, N); R.y = abs(R.y) + 0.002;   // wave backs mirror the sky, never the sea
  vec3 sky = mix(uHorizon, uSkyTop, smoothstep(0.0, 0.6, R.y));
  float h = P.y - uSeaY;
  vec3 body = mix(uDeep, uShallow, smoothstep(-0.25, 0.45, h)) * (0.55 + 0.45 * max(dot(N, uSunDir), 0.0));
  vec3 col = mix(body, sky, clamp(fres * 0.85, 0.0, 1.0));
  // the glitter path: tight bright flashes for the bloom, and a broad sheen
  float rl = max(dot(R, uSunDir), 0.0);
  // (close by it would blind: it grows with the distance)
  float far = smoothstep(2.0, 10.0, length(cameraPosition.xz - vW.xz));
  col += uSunColor * (pow(rl, 90.0) * 0.8 + pow(rl, 12.0) * 0.03 + pow(rl, 900.0) * 4.0 * far) * uGlitter * (0.35 + 0.65 * far);
  // foam where the water bunches into a crest, lacy and drifting
  float lace = n2(vW.xz * 2.1 + uWind * uTime * 0.25) * n2(vW.xz * 4.7 - uWind.yx * uTime * 0.17);
  float foam = smoothstep(0.8, 0.4, J) * smoothstep(0.1, 0.35, lace + 0.15);
  col = mix(col, uFoam, clamp(foam, 0.0, 1.0) * 0.8);
  // painted: brush streaks laid along the crests
  vec2 along = vec2(-uWind.y, uWind.x);
  float st = 0.0;
  for (int i = -3; i <= 3; i++) st += n2(vW.xz * 1.6 + along * float(i) * 0.55 + uWind * uTime * 0.12);
  col *= 0.84 + 0.3 * (st / 7.0);
  // under a painted place the near water stays alive and melts into the painted sea
  float reach = 1.0 - uPaintK * smoothstep(12.0, 34.0, length(vW.xz - vec2(0.0, 4.0)));
  gl_FragColor = vec4(col, uOpacity * reach);
  #include <fog_fragment>
}`;

function vary(hex, r, hue = 0.035, light = 0.06) {
  const c = color(hex), hsl = {};
  c.getHSL(hsl);
  return c.setHSL((hsl.h + (r() - 0.5) * 2 * hue + 1) % 1, hsl.s, THREE.MathUtils.clamp(hsl.l + (r() - 0.5) * 2 * light, 0.02, 0.97));
}

// Rocks in one of several arrangements, or none: an open sea, a ring round the dreamer,
// a cluster to one side, tall stacks out at sea, stepping stones leading away.
function seaRocks(r, y) {
  const layout = r.pick(['open', 'ring', 'cluster', 'stacks', 'stones', 'ring', 'cluster']);
  const list = [];
  const at = (x, z, s, sy) => list.push({ p: new THREE.Vector3(x, y - 0.1 + 0.18 * s, z), s, sy, rx: r() * 3, ry: r() * 3 });
  if (layout === 'ring') {
    // (round the dreamer, but never between it and the viewer)
    const n = 3 + Math.floor(r() * 4), a0 = r() * 6.28, R = 3.5 + r() * 2.5;
    for (let i = 0; i < n; i++) {
      const a = a0 + (i / n) * 6.28 + (r() - 0.5) * 0.6, s = 0.9 + r() * 1.3;
      at(Math.cos(a) * R, Math.min(0.5, Math.sin(a) * R - 1.5), s, s * (0.5 + 0.4 * r()));
    }
  } else if (layout === 'cluster') {
    const a0 = r.pick([-1, 1]) * (0.6 + r() * 0.8), n = 3 + Math.floor(r() * 4);
    for (let i = 0; i < n; i++) { const a = a0 + (r() - 0.5) * 0.7, R = 4 + r() * 5, s = 1 + r() * 2.4; at(Math.sin(a) * R, -Math.cos(a) * R, s, s * (0.5 + 0.5 * r())); }
  } else if (layout === 'stacks') {
    const n = 1 + Math.floor(r() * 3);
    for (let i = 0; i < n; i++) { const x = (r() - 0.5) * 34, z = -14 - r() * 14, s = 2.2 + r() * 2; at(x, z, s, s * (2.2 + r() * 1.8)); }
  } else if (layout === 'stones') {
    const n = 4 + Math.floor(r() * 4), dx = (r() - 0.5) * 0.7;
    for (let i = 0; i < n; i++) { const s = 0.7 + r() * 0.5; at(dx * i * 1.6 + (r() - 0.5) * 0.6, -2 - i * 1.7, s, s * 0.35); }
  }
  if (!list.length) return { layout, root: null, spots: [] };
  const geo = roughen(new THREE.DodecahedronGeometry(0.5, 1), 0.22, 11);
  const mat = solid(vary('#5f5d66', r, 0.05, 0.08), { glow: 0.06, flat: true, roughness: 1 });
  return { layout, root: instanced(geo, mat, list), spots: list.map((o) => ({ p: o.p.clone(), s: o.s })) };
}

// Spray: white strokes thrown up and falling back, each with its own short life.
class Spray {
  constructor(n, foam) {
    this.n = n; this.next = 0;
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(n * 3), dir = new Float32Array(n * 3), col = new Float32Array(n * 3);
    const nor = new Float32Array(n * 3), glow = new Float32Array(n * 3), size = new Float32Array(n), seed = new Float32Array(n), fade = new Float32Array(n).fill(1);
    for (let i = 0; i < n; i++) {
      pos[i * 3 + 1] = -50; nor[i * 3 + 1] = 1; seed[i] = Math.random(); size[i] = 0.5 + Math.random();
      const c = foam.clone().lerp(new THREE.Color('#ffffff'), Math.random() * 0.6);
      col.set([c.r, c.g, c.b], i * 3); glow.set([c.r * 0.25, c.g * 0.25, c.b * 0.25], i * 3);
    }
    this.pos = new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage);
    this.dirA = new THREE.BufferAttribute(dir, 3).setUsage(THREE.DynamicDrawUsage);
    this.fade = new THREE.BufferAttribute(fade, 1).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', this.pos); g.setAttribute('aScatter', this.pos);
    g.setAttribute('aDir', this.dirA); g.setAttribute('aFade', this.fade);
    g.setAttribute('aColor', new THREE.BufferAttribute(col, 3)); g.setAttribute('aGlow', new THREE.BufferAttribute(glow, 3));
    g.setAttribute('aNormal', new THREE.BufferAttribute(nor, 3));
    g.setAttribute('aSize', new THREE.BufferAttribute(size, 1)); g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
    this.vel = new Float32Array(n * 3); this.life = new Float32Array(n); this.max = new Float32Array(n);
    const m = pointsMaterial(false, 0.09, 0.05);
    m.userData.dreamPoints.uSelfLit.value = 0.5;
    this.points = new THREE.Points(g, m); this.points.frustumCulled = false; this.points.renderOrder = 4;
  }

  burst(x, y, z, count, up, spread, wind) {
    for (let k = 0; k < count; k++) {
      const i = this.next; this.next = (this.next + 1) % this.n;
      const a = Math.random() * 6.283, s = spread * Math.random();
      this.pos.array.set([x + Math.cos(a) * s * 0.3, y, z + Math.sin(a) * s * 0.3], i * 3);
      this.vel.set([Math.cos(a) * s + wind.x * up * 0.25, up * (0.55 + 0.45 * Math.random()), Math.sin(a) * s + wind.y * up * 0.25], i * 3);
      this.life[i] = 0; this.max[i] = 0.9 + Math.random() * 0.9;
    }
  }

  update(dt) {
    const p = this.pos.array, v = this.vel, d = this.dirA.array, f = this.fade.array;
    for (let i = 0; i < this.n; i++) {
      if (this.life[i] >= this.max[i]) { if (f[i] < 1) { f[i] = 1; p[i * 3 + 1] = -50; } continue; }
      this.life[i] += dt;
      v[i * 3 + 1] -= 6.5 * dt;                                  // a dream's gravity, a little slow
      p[i * 3] += v[i * 3] * dt; p[i * 3 + 1] += v[i * 3 + 1] * dt; p[i * 3 + 2] += v[i * 3 + 2] * dt;
      d[i * 3] = v[i * 3]; d[i * 3 + 1] = v[i * 3 + 1]; d[i * 3 + 2] = v[i * 3 + 2];
      const k = this.life[i] / this.max[i];
      f[i] = Math.min(1, Math.max(0, 1 - Math.sin(Math.min(1, k * 1.15) * Math.PI) * 1.1));
    }
    this.pos.needsUpdate = true; this.dirA.needsUpdate = true; this.fade.needsUpdate = true;
  }
}

export function buildSea(r, time, { weather = 'clear' } = {}) {
  const g = new THREE.Group();
  const Y = -0.6;
  const sea = makeWaves(r, (STATE[weather] ?? 0.8) * (0.7 + r() * 0.6));
  const reach = seaReach(sea);
  const [deepHex, shallowHex, foamHex] = WATER[time] || WATER.night;
  const deep = vary(deepHex, r), shallow = vary(shallowHex, r), foam = color(foamHex);
  const W = waveUniforms(sea, Y);

  // the surface
  const fog = THREE.UniformsUtils.clone(THREE.UniformsLib.fog);
  const mat = new THREE.ShaderMaterial({
    transparent: true, fog: true,
    uniforms: { ...fog, ...W, uTime: dreamClock, uOpacity: { value: 1 }, uPaintK: { value: 0 },
      uGlitter: { value: (GLITTER[time] ?? 1) * (0.75 + r() * 0.5) },
      uDeep: { value: deep }, uShallow: { value: shallow }, uFoam: { value: foam },
      uSkyTop: { value: new THREE.Color() }, uHorizon: { value: new THREE.Color() },
      uSunDir: dreamU.uSunDir, uSunColor: dreamU.uSunColor },
    vertexShader: SURFACE_VS, fragmentShader: SURFACE_FS,
  });
  mat.userData.fadeBase = 1; mat.userData.keepUnderPainting = true;
  Object.defineProperty(mat, 'opacity', { get() { return mat.uniforms.uOpacity.value; }, set(v) { mat.uniforms.uOpacity.value = v; } });
  const surface = new THREE.Mesh(new THREE.PlaneGeometry(170, 170, 220, 220).rotateX(-Math.PI / 2), mat);
  surface.position.set(0, 0, -25); surface.frustumCulled = false;
  g.add(surface);

  // brush strokes riding the swell, travelling with the wind across a window round the dreamer
  const N = 7000, WIN = 56, C = new THREE.Vector2(0, -10);
  const pos = new Float32Array(N * 3), sc = new Float32Array(N * 3), dir = new Float32Array(N * 3), nor = new Float32Array(N * 3);
  const col = new Float32Array(N * 3), glow = new Float32Array(N * 3), size = new Float32Array(N), seed = new Float32Array(N);
  const tmp = new THREE.Color(), light = shallow.clone().lerp(foam, 0.35);
  for (let i = 0; i < N; i++) {
    const x = C.x + (r() - 0.5) * WIN, z = C.y + (r() - 0.5) * WIN;
    pos.set([x, Y + 0.07, z], i * 3); sc.set([x, Y + 0.6 + r() * 1.4, z], i * 3);
    nor[i * 3 + 1] = 1; dir.set([-sea.dir.y, 0, sea.dir.x], i * 3);
    const t = r(); tmp.copy(deep).lerp(shallow, t < 0.7 ? t / 0.7 : 1).lerp(light, t > 0.85 ? (t - 0.85) / 0.15 : 0);
    col.set([tmp.r, tmp.g, tmp.b], i * 3); glow.set([tmp.r * 0.05, tmp.g * 0.05, tmp.b * 0.05], i * 3);
    size[i] = 0.55 + 0.9 * r(); seed[i] = r();
  }
  const sg = new THREE.BufferGeometry();
  sg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); sg.setAttribute('aScatter', new THREE.BufferAttribute(sc, 3));
  sg.setAttribute('aDir', new THREE.BufferAttribute(dir, 3)); sg.setAttribute('aNormal', new THREE.BufferAttribute(nor, 3));
  sg.setAttribute('aColor', new THREE.BufferAttribute(col, 3)); sg.setAttribute('aGlow', new THREE.BufferAttribute(glow, 3));
  sg.setAttribute('aSize', new THREE.BufferAttribute(size, 1)); sg.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  const sm = pointsMaterial(false, 0.15, 0.12, { defines: { SEA: '' },
    extra: { ...W, uFoam: { value: foam }, uSeaC: { value: C }, uSeaW: { value: WIN }, uDrift: { value: 0.35 + 0.35 * sea.state },
      uPaintK: mat.uniforms.uPaintK } });
  sm.userData.dreamPoints.uSelfLit.value = 0.45; sm.userData.dreamPoints.uDof.value = 0.3;
  sm.userData.keepUnderPainting = true;
  const strokes = new THREE.Points(sg, sm); strokes.frustumCulled = false; strokes.renderOrder = 1;
  g.add(strokes);

  // rocks, and the spray of waves breaking on them and on their own crests
  const rocks = seaRocks(r, Y);
  if (rocks.root) g.add(rocks.root);
  const spray = new Spray(700, foam);
  spray.points.material.userData.keepUnderPainting = true;
  g.add(spray.points);
  let nextCrest = 1, nextRock = 2;
  const wind = sea.dir;

  return {
    group: g, heightAt: () => Y, sea, rocks: rocks.layout,
    update(t, dt, world) {
      if (world) {
        mat.uniforms.uSkyTop.value.copy(world.skyMat.uniforms.uTop.value);
        mat.uniforms.uHorizon.value.copy(world.skyMat.uniforms.uHorizon.value);
        mat.uniforms.uPaintK.value = world.paintK;
      }
      // a crest somewhere in view breaks now and then; rougher seas break more
      if (t > nextCrest) {
        nextCrest = t + (0.5 + Math.random() * 2.2) / Math.max(0.4, sea.state);
        for (let tries = 0; tries < 6; tries++) {
          const x = (Math.random() - 0.5) * 30, z = 4 - Math.random() * 30;
          const h = seaHeight(sea, x, z, t);
          if (h < reach * 0.45) continue;
          const n = 10 + Math.floor(Math.random() * 18 * sea.state);
          // a breaking wave: a short line of bursts along its crest
          const len = Math.random() < 0.4 ? 3 : 1;
          for (let j = 0; j < len; j++) spray.burst(x - wind.y * j * 0.8, Y + h, z + wind.x * j * 0.8, n, 1.2 + 1.8 * sea.state, 0.5, wind);
          break;
        }
      }
      if (rocks.spots.length && t > nextRock) {
        nextRock = t + 1.5 + Math.random() * 3.5;
        const s = rocks.spots[Math.floor(Math.random() * rocks.spots.length)];
        spray.burst(s.p.x, Y + 0.1, s.p.z, 18 + Math.floor(Math.random() * 22), 2.2 + 1.8 * sea.state, 0.9 + s.s * 0.4, wind);
      }
      spray.update(dt);
    },
  };
}
