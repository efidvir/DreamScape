// The sea's waves, shared by the water surface, the brush strokes riding it and the spray.
// Gerstner waves (GPU Gems 1, chapter 1): every point of the surface turns on a small circle,
// so the crests sharpen and the troughs widen, as real waves do. Each sea gets its own set
// from its seed: the wind, how long and high the swell is, how steep the crests.
import * as THREE from 'three';

export const WAVES = 5;

// A sea state from 0.3 (glassy) to 1.5 (storm).
export function makeWaves(r, state = 1) {
  const wind = r() * Math.PI * 2;
  const L0 = 7 + r() * 8;                        // the longest swell, 7 to 15 m
  const A0 = (0.1 + r() * 0.12) * state;         // and its height
  const waves = [];
  for (let i = 0; i < WAVES; i++) {
    const L = L0 * Math.pow(0.62, i) * (0.88 + r() * 0.24);
    const k = (2 * Math.PI) / L;
    const a = wind + (r() - 0.5) * (0.35 + i * 0.3);
    const A = A0 * Math.pow(0.6, i) * (0.85 + r() * 0.3);
    const Q = (0.9 - i * 0.12) * (0.7 + r() * 0.6);
    // deep water: a wave's speed follows its length; slowed a little, as in a dream
    waves.push({ dx: Math.cos(a), dz: Math.sin(a), Q, A, k, omega: Math.sqrt(9.8 * k) * 0.55, ph: r() * 6.283 });
  }
  // steep crests, but never folding over (the sum of Q·k·A stays below 1)
  const lim = 0.55 + 0.3 * Math.min(1, state);
  const s = waves.reduce((acc, w) => acc + w.Q * w.k * w.A, 0);
  if (s > lim) for (const w of waves) w.Q *= lim / s;
  return { wind, dir: new THREE.Vector2(Math.cos(wind), Math.sin(wind)), waves, state };
}

export function waveUniforms(sea, y) {
  return {
    uWaveA: { value: sea.waves.map((w) => new THREE.Vector4(w.dx, w.dz, w.Q, w.A)) },
    uWaveB: { value: sea.waves.map((w) => new THREE.Vector4(w.k, w.omega, w.ph, 0)) },
    uSeaY: { value: y },
    uWind: { value: sea.dir.clone() },
  };
}

// The surface point over (x, z) at time t, its normal, and how folded it is there
// (J < 1 where the water bunches up into a crest).
export const SEA_GLSL = `
uniform vec4 uWaveA[${WAVES}];
uniform vec4 uWaveB[${WAVES}];
uniform float uSeaY;
uniform vec2 uWind;
vec3 seaSurface(vec2 xz, float t, out vec3 N, out float J) {
  vec3 P = vec3(xz.x, uSeaY, xz.y);
  vec3 n = vec3(0.0, 1.0, 0.0);
  float jxx = 1.0, jzz = 1.0, jxz = 0.0;
  for (int i = 0; i < ${WAVES}; i++) {
    vec4 a = uWaveA[i]; vec4 b = uWaveB[i];
    float f = b.x * dot(a.xy, xz) - b.y * t + b.z;
    float S = sin(f), C = cos(f), kA = b.x * a.w, qa = a.z * a.w;
    P.x += qa * a.x * C; P.z += qa * a.y * C; P.y += a.w * S;
    n.x -= a.x * kA * C; n.z -= a.y * kA * C; n.y -= a.z * kA * S;
    float q = a.z * kA * S;
    jxx -= q * a.x * a.x; jzz -= q * a.y * a.y; jxz -= q * a.x * a.y;
  }
  N = normalize(n);
  J = jxx * jzz - jxz * jxz;
  return P;
}`;

// The height of the water over (x, z), for spray and for things that float.
export function seaHeight(sea, x, z, t) {
  let y = 0;
  for (const w of sea.waves) y += w.A * Math.sin(w.k * (w.dx * x + w.dz * z) - w.omega * t + w.ph);
  return y;
}

// The highest the water ever gets, to tell a crest from a ripple.
export function seaReach(sea) { return sea.waves.reduce((s, w) => s + w.A, 0); }
