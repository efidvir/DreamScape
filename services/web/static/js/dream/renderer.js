// The lens of the dream: camera drift, focus, bloom, depth-of-field and a final
// dream pass (wobble, chromatic fringe, edge haze, grain, flashes, ripples, warps).
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { ShaderPass } from 'three/addons/postprocessing/ShaderPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { snoise } from './kit.js';
import { dreamU } from './points.js';

const _shot = new THREE.Vector3();

const DreamShader = {
  uniforms: {
    tDiffuse: { value: null }, uTime: { value: 0 }, uHaze: { value: 0.8 }, uFlash: { value: 0 },
    uFlashColor: { value: new THREE.Color('#ffffff') }, uRipple: { value: 0 }, uWarp: { value: 0 },
    uDarken: { value: 0 }, uAspect: { value: 1.6 },
    uSpot: { value: 0 }, uSpotC: { value: new THREE.Vector2(0.5, 0.5) }, uDouble: { value: 0 }, uRetro: { value: 0 },
    uMirror: { value: 0 }, uDeep: { value: 0 }, uStorm: { value: 0 }, uFest: { value: 0 }, uPoster: { value: 0 },
    uTense: { value: 0 },
  },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: `
    uniform sampler2D tDiffuse; uniform float uTime, uHaze, uFlash, uRipple, uWarp, uDarken, uAspect, uSpot, uDouble, uRetro;
    uniform float uMirror, uDeep, uStorm, uFest, uPoster, uTense;
    uniform vec3 uFlashColor; uniform vec2 uSpotC;
    varying vec2 vUv;
    float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
    void main(){
      vec2 uv = vUv;
      vec2 c = uv - 0.5; c.x *= uAspect; float r = length(c);
      vec2 dir = normalize(c + 1e-5) * vec2(1.0 / uAspect, 1.0);
      uv += vec2(sin(uv.y * 7.0 + uTime * 0.6), cos(uv.x * 6.0 - uTime * 0.5)) * 0.0022 * uHaze;
      // the deep: everything sways as if seen through water
      uv += vec2(sin(uv.y * 18.0 + uTime * 0.9), sin(uv.x * 14.0 - uTime * 0.7)) * 0.003 * uDeep;
      // the mirror world: the right side is the left one's reflection
      if (uMirror > 0.001 && uv.x > 0.5) uv.x = mix(uv.x, 1.0 - uv.x, step(0.5, uMirror));
      if (uRipple > 0.001) {
        float front = (1.0 - uRipple) * 1.1;
        float w = sin((r - front) * 45.0) * exp(-abs(r - front) * 9.0) * uRipple;
        uv += dir * w * 0.012;
      }
      float ca = (0.0012 + 0.005 * uHaze) * r * r * 2.0 + uWarp * 0.012;
      vec3 col = vec3(texture2D(tDiffuse, uv + dir * ca).r, texture2D(tDiffuse, uv).g, texture2D(tDiffuse, uv - dir * ca).b);
      if (uWarp > 0.001) {
        vec3 acc = col;
        for (int i = 1; i < 10; i++) { float s = 1.0 - float(i) * 0.02 * uWarp; acc += texture2D(tDiffuse, 0.5 + (uv - 0.5) * s).rgb; }
        col = acc / 10.0;
      }
      float edge = smoothstep(0.32, 0.95, r) * (0.3 + 0.7 * uHaze);
      if (edge > 0.01) {
        float k = 0.013 * edge; vec3 b = vec3(0.0);
        b += texture2D(tDiffuse, uv + vec2(k, 0.0)).rgb; b += texture2D(tDiffuse, uv - vec2(k, 0.0)).rgb;
        b += texture2D(tDiffuse, uv + vec2(0.0, k)).rgb; b += texture2D(tDiffuse, uv - vec2(0.0, k)).rgb;
        b += texture2D(tDiffuse, uv + vec2(k, k) * 0.7).rgb; b += texture2D(tDiffuse, uv - vec2(k, k) * 0.7).rgb;
        col = mix(col, b / 6.0, edge * 0.85);
      }
      // doubles: the dream sees double, a drifting ghost of everything
      if (uDouble > 0.001) {
        vec2 g = vec2(0.014 * sin(uTime * 0.23), 0.007 * cos(uTime * 0.17));
        col = mix(col, max(col, texture2D(tDiffuse, uv + g).rgb), 0.45 * uDouble);
      }
      float l = dot(col, vec3(0.299, 0.587, 0.114));
      col = mix(col, vec3(l), 0.15 * uHaze + 0.55 * uDarken + 0.12 * uTense);
      // the cubist layer: flat planes of colour
      if (uPoster > 0.001) col = mix(col, floor(col * 6.0 + 0.5) / 6.0, 0.3 * uPoster);
      // the mirror's seam shimmers where the two worlds meet
      if (uMirror > 0.001) col += vec3(0.55, 0.65, 0.9) * (1.0 - smoothstep(0.0, 0.004, abs(vUv.x - 0.5))) * 0.2 * uMirror
        * (0.6 + 0.4 * sin(vUv.y * 40.0 + uTime * 2.0));
      // the deep: blue-green water, light dancing from above
      if (uDeep > 0.001) {
        float caust = pow(abs(sin(uv.x * 23.0 + uTime * 0.7 + sin(uv.y * 17.0 - uTime * 0.5))
                            * sin(uv.y * 19.0 - uTime * 0.6 + sin(uv.x * 13.0 + uTime * 0.4))), 3.0);
        col = mix(col, col * vec3(0.42, 0.82, 1.0) + vec3(0.0, 0.04, 0.07), 0.75 * uDeep);
        col += vec3(0.3, 0.7, 0.75) * caust * 0.045 * uDeep * smoothstep(0.2, 1.0, uv.y);
      }
      // the storm: grey light and rain slanting across
      if (uStorm > 0.001) {
        col = mix(col, vec3(l) * vec3(0.82, 0.88, 1.0), 0.35 * uStorm);
        float lane = floor((vUv.x + vUv.y * 0.22) * 260.0), h = hash(vec2(lane, 3.0));
        float y = fract(vUv.y * 2.4 + uTime * (1.8 + h) + h * 7.0);
        col += vec3(0.62, 0.68, 0.8) * smoothstep(0.0, 0.05, y) * smoothstep(0.16, 0.05, y) * step(0.62, h) * 0.13 * uStorm;
      }
      // the celebration: warm rose-gold light
      col = mix(col, col * vec3(1.2, 1.03, 0.86) + vec3(0.06, 0.03, 0.012), uFest);
      // retrospect: looking back, the colours fade like an old photograph
      col = mix(col, vec3(l) * vec3(1.08, 0.97, 0.8), 0.4 * uRetro);
      // blackout: only what the dream looks at is lit, by a soft pool of light
      if (uSpot > 0.001) {
        vec2 sc = (uv - uSpotC) * vec2(uAspect, 1.0);
        float pool = smoothstep(0.72, 0.08, length(sc)) * (0.85 + 0.15 * sin(uTime * 1.7));
        col *= mix(1.0, 0.06 + 1.15 * pool, uSpot);
      }
      col *= 1.0 - 0.45 * uDarken;
      col *= mix(1.0, smoothstep(1.08, 0.22, r), 0.78 + 0.16 * uTense);
      col += vec3(0.012, 0.014, 0.022) * uHaze;
      col += (hash(uv * vec2(1931.0, 1087.0) + fract(uTime)) - 0.5) * (0.012 + 0.014 * uHaze);
      col = mix(col, uFlashColor, clamp(uFlash, 0.0, 1.0));
      gl_FragColor = vec4(col, 1.0);
    }`,
};

// A player who has not moved, typed, spoken or heard the dreamer for ten minutes is away: the
// dream goes on at 15 frames a second until they come back, so a page left open stays light.
const AWAY_MS = 10 * 60 * 1000;

export class DreamRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.lastActive = performance.now();
    const wake = () => this.wake();
    for (const ev of ['pointerdown', 'pointermove', 'keydown', 'wheel', 'touchstart', 'focus']) {
      window.addEventListener(ev, wake, { passive: true });
    }
    document.addEventListener('visibilitychange', () => { if (!document.hidden) this.wake(); });
    // The discrete GPU belongs to the storyteller and the voice; on a laptop with two GPUs the
    // soft particle dream runs fine on the integrated one.
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'low-power' });
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.pixelRatio = Math.min(window.devicePixelRatio || 1, 1);   // soft particles need no more
    this.renderer.setPixelRatio(this.pixelRatio);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(55, 16 / 9, 0.1, 1200);
    this.camera.position.set(0, 1.7, 7.2);

    this.home = new THREE.Vector3(0, 1.25, 0);
    this.attention = this.home.clone(); this.look = this.home.clone();
    this.lookNow = this.home.clone(); this.shot = null; this.shotFrom = null;
    this.storytellerBusy = false;   // the storyteller is writing an answer for any page
    this.attendUntil = 0;
    this.focusPoint = this.home; this.moment = null; this.nextMoment = 40;
    this.layer = { kind: '', k: 0 };   // the story's dream layer and how far its look has come in
    this.fx = { pulse: 0, flash: 0, ripple: 0, warp: 0, darken: 0, bloom: 0, passage: 0 };
    this.tense = 0; this.tenseTo = 0;   // the story's tension: calm 0, rising, peak 1
    this.nextBolt = 0;
    this.flashColor = new THREE.Color('#ffffff');
    this.fogBoost = 1; this.haze = 0.85; this.world = null;

    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(512, 512), 0.7, 0.75, 0.2);
    this.composer.addPass(this.bloom);
    this.dreamPass = new ShaderPass(DreamShader);
    this.composer.addPass(this.dreamPass);
    this.composer.addPass(new OutputPass());

    this.timer = new THREE.Timer();
    this.maxDt = 0.1;               // tests on slow software GL raise this to keep real time
    this.elapsed = 0;
    this.frames = 0; this.slowFor = 0;
    this.resize();
    window.addEventListener('resize', () => this.resize());
  }

  resize() {
    const w = window.innerWidth, h = window.innerHeight;
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    this.composer.setPixelRatio(this.pixelRatio);
    this.composer.setSize(w, h);
    this.dreamPass.uniforms.uAspect.value = w / h;
    dreamU.uViewH.value = h * this.pixelRatio;
    dreamU.uAspect.value = w / h;
  }

  // ------------------------------------------------------------------ cues from the world
  attend(pos, animate = true) {
    this.attention.copy(pos);
    if (!animate) this.look.copy(this.home).lerp(pos, 0.35);
    this.attendUntil = this.elapsed + 8;
  }

  // Between turns the camera goes to look at what happens: it glides to a new place that
  // frames the points (and now and then a wide view), stays a while drifting, and comes back
  // to the dreamer when the player speaks. It stays in front of the stage, inside the painted
  // place, and never inside anything.
  frame(points, { wide = false } = {}) {
    if (!points.length) return;
    const c = new THREE.Vector3();
    for (const p of points) c.add(p);
    c.multiplyScalar(1 / points.length);
    let spread = 0;
    for (const p of points) spread = Math.max(spread, p.distanceTo(c));
    const d = THREE.MathUtils.clamp(4 + spread * 1.9 + (wide ? 5 : 0), 4.4, 15);
    this.side = -(this.side || 1);
    const az = THREE.MathUtils.clamp(c.x * 0.03 + this.side * (0.22 + Math.random() * 0.4), -0.9, 0.9);
    const el = wide ? 0.3 + Math.random() * 0.12 : 0.06 + Math.random() * 0.12;
    const pos = new THREE.Vector3(c.x + Math.sin(az) * d * Math.cos(el), c.y + 0.3 + Math.sin(el) * d,
      c.z + Math.cos(az) * d * Math.cos(el));
    pos.x = THREE.MathUtils.clamp(pos.x, -8, 8);
    pos.y = THREE.MathUtils.clamp(pos.y, 0.9, 6.5);
    pos.z = THREE.MathUtils.clamp(pos.z, -2, 12.5);
    this.shotFrom = { pos: this.camera.position.clone(), look: this.lookNow.clone() };
    this.shot = { pos, look: c, t0: this.elapsed, dur: 7 + Math.random() * 3, drift: (Math.random() - 0.5) * 1.2 };
  }

  // Go to exactly this viewpoint and look at that point (the trompe-l'oeil reveal).
  frameFrom(pos, look, dur = 7) {
    this.shotFrom = { pos: this.camera.position.clone(), look: this.lookNow.clone() };
    this.shot = { pos: pos.clone(), look: look.clone(), t0: this.elapsed, dur, drift: 0 };
  }

  comeBack() {
    if (!this.shot || this.shot.home) return;
    this.shotFrom = { pos: this.camera.position.clone(), look: this.lookNow.clone() };
    this.shot = { home: true, t0: this.elapsed, dur: 3.5 };
  }
  pulseClarity() { this.fx.pulse = 1; }
  flash(c, amount = 0.8) { this.flashColor.copy(c); this.fx.flash = Math.max(this.fx.flash, amount); }
  ripple() { this.fx.ripple = 1; }
  warp() { this.fx.warp = 1; }
  darken() { this.fx.darken = 1; }
  bloomBurst(k = 2.5) { this.fx.bloom = Math.max(this.fx.bloom, k); }
  // Through a door of light into the next layer: the dream rushes toward the light, all goes
  // white-gold, and the new layer opens.
  passage() { this.fx.passage = 1; this.flashColor.set('#fff3d8'); }

  // ------------------------------------------------------------------ loop
  wake() { this.lastActive = performance.now(); }
  away(now = performance.now()) { return now - this.lastActive > AWAY_MS; }

  start(onFrame) {
    let last = 0;
    this.renderer.setAnimationLoop((now) => {
      // A slow dream needs no more than 60 frames a second, even on a 144 Hz laptop screen.
      // While the storyteller writes an answer (to this page or to another one open on the
      // same machine), or the page waits behind another window, 30 are enough: the graphics
      // card is the storyteller's. With the player away, 15.
      const easy = (this.world && this.world.thinking) || this.storytellerBusy || !document.hasFocus();
      const gap = this.away(now) ? 1000 / 15 - 2 : easy ? 1000 / 30 - 2 : 1000 / 60 - 2;
      if (now - last < gap) return;
      last = now;
      this.timer.update(now);
      const dt = Math.min(this.maxDt, this.timer.getDelta());
      this.elapsed += dt;
      const t = this.elapsed;
      this.step(t, dt);
      onFrame(t, dt);
      this.composer.render(dt);
      this.watchSpeed(dt, gap / 1000);
    });
  }

  step(t, dt) {
    const fx = this.fx;
    fx.pulse = Math.max(0, fx.pulse - dt / 7);
    fx.flash = Math.max(0, fx.flash - dt * 1.2);
    fx.ripple = Math.max(0, fx.ripple - dt / 2.2);
    fx.warp = Math.max(0, fx.warp - dt / 2.6);
    fx.darken = Math.max(0, fx.darken - dt / 9);
    fx.bloom = Math.max(0, fx.bloom - dt * 0.6);
    fx.passage = Math.max(0, fx.passage - dt / 4.5);
    const door = fx.passage > 0 ? Math.sin((1 - fx.passage) * Math.PI) : 0;
    this.tense += (this.tenseTo - this.tense) * Math.min(1, dt * 0.25);

    // How dreamy the image is: the story's clarity, a slow breath, a sharpening after news,
    // and now and then a moment that comes by itself: a lucid one, when everything is
    // suddenly clear, or a fog that rolls over the mind for a while.
    const clarity = this.world ? this.world.clarityNow : 0.2;
    const breath = 0.5 + 0.5 * Math.sin(t * 0.19) * 0.7 + 0.15 * snoise(t * 0.11, 4);
    const pulse = Math.sin(Math.min(1, (1 - fx.pulse) * 1.3) * Math.PI * 0.5) ;
    const sharpen = fx.pulse > 0 ? (1 - pulse) * 0.6 : 0;
    if (t > this.nextMoment) {
      const lucid = Math.random() < 0.6;
      this.moment = { t0: t, dur: lucid ? 6 + Math.random() * 4 : 8 + Math.random() * 5, k: lucid ? -0.32 : 0.24 };
      this.nextMoment = t + 35 + Math.random() * 50;
    }
    let mood = 0;
    if (this.moment) {
      const m = this.moment, p = (t - m.t0) / m.dur;
      if (p >= 1) this.moment = null; else mood = m.k * Math.sin(p * Math.PI);
    }
    this.haze = THREE.MathUtils.clamp((1 - clarity) * (0.7 + 0.45 * breath) - sharpen + mood, 0.06, 1);
    this.fogBoost = 1 + fx.warp * 1.6 + fx.darken * 0.8;

    // Camera: slow, breathing orbit with a little hand-held sway.
    const sway = Math.sin(t * 0.07) * 0.42 + snoise(t * 0.05, 9) * 0.12;
    const L = this.layer || { kind: '', k: 0 };
    const small = L.kind === 'dollhouse' ? L.k : 0;              // the dreamer shrinks: all looms
    const dist = (7.2 + Math.sin(t * 0.11) * 0.5 - fx.warp * 2.2) * (1 - 0.42 * small) * (1 - 0.12 * this.tense) * (1 - 0.55 * door);
    this.camera.position.set(Math.sin(sway) * dist, (1.65 + Math.sin(t * 0.13) * 0.28 + snoise(t * 0.2, 2) * 0.05) * (1 - 0.6 * small),
      Math.cos(sway) * dist);
    const goal = t < this.attendUntil ? this.home.clone().lerp(this.attention, 0.55) : this.home;
    this.look.lerp(goal, Math.min(1, dt * 0.8));
    this.lookNow.copy(this.look);
    if (this.shot && this.shotFrom) {
      const s = this.shot, p = Math.min(1, (t - s.t0) / s.dur), w = p * p * (3 - 2 * p);
      if (s.home) {
        this.camera.position.lerpVectors(this.shotFrom.pos, this.camera.position, w);
        this.lookNow.lerpVectors(this.shotFrom.look, this.look, w);
        if (p >= 1) this.shot = null;
      } else {
        const held = Math.max(0, t - s.t0 - s.dur);        // a slow drift while it watches
        _shot.copy(s.pos);
        _shot.x += Math.sin(held * 0.06) * s.drift;
        _shot.y += Math.sin(t * 0.13) * 0.12 + snoise(t * 0.2, 3) * 0.04;
        this.camera.position.lerpVectors(this.shotFrom.pos, _shot, w);
        this.lookNow.lerpVectors(this.shotFrom.look, s.look, w);
      }
    }
    // the world turned upside down: the camera rolls over
    const roll = L.kind === 'inversion' ? Math.PI * L.k * L.k * (3 - 2 * L.k) : 0;
    this.camera.up.set(Math.sin(roll), Math.cos(roll), 0);
    this.camera.lookAt(this.lookNow);
    this.camera.fov = 55 + fx.warp * 14 * Math.sin(fx.warp * Math.PI) + 12 * small + 22 * door;
    this.camera.updateProjectionMatrix();

    // Lens.
    const focused = (this.shot && !this.shot.home) || t < this.attendUntil;
    const focusPoint = this.shot && !this.shot.home ? this.shot.look : t < this.attendUntil ? this.attention : this.home;
    this.focusPoint = focusPoint;
    const focus = this.camera.position.distanceTo(focusPoint);
    // Attention: what the dream looks at stays itself; outside it things melt away, more in a
    // deep dream and while something holds the eye.
    this.camera.updateMatrixWorld();
    _shot.copy(focusPoint).project(this.camera);
    dreamU.uAttend.value.set(THREE.MathUtils.clamp(_shot.x, -1, 1), THREE.MathUtils.clamp(_shot.y, -1, 1));
    const scope = (focused ? 0.7 : 0.35) * (0.35 + 0.85 * this.haze);
    dreamU.uScope.value += (scope - dreamU.uScope.value) * Math.min(1, dt * 0.8);
    dreamU.uFocus.value += (focus - dreamU.uFocus.value) * Math.min(1, dt * 2);
    dreamU.uAperture.value = 0.35 + 1.5 * this.haze;
    dreamU.uHaze.value = this.haze;
    this.bloom.strength = 0.5 + 0.35 * this.haze + fx.bloom;
    // Bright places (day, snow, clouds) would bloom everywhere: raise the bar with the fog's brightness.
    const fc = this.scene.fog ? this.scene.fog.color : null;
    const fogLum = fc ? 0.2126 * fc.r + 0.7152 * fc.g + 0.0722 * fc.b : 0;
    this.bloom.threshold = 0.2 + 1.4 * fogLum;
    this.bloom.radius = 0.75;
    const d = this.dreamPass.uniforms;
    d.uTime.value = t; d.uHaze.value = this.haze; d.uFlash.value = fx.flash * fx.flash;
    d.uFlashColor.value.copy(this.flashColor); d.uRipple.value = fx.ripple; d.uWarp.value = Math.sin(fx.warp * Math.PI);
    d.uDarken.value = Math.sin(fx.darken * Math.PI * 0.5);
    d.uSpot.value = L.kind === 'blackout' ? L.k : 0;
    d.uSpotC.value.set(dreamU.uAttend.value.x * 0.5 + 0.5, dreamU.uAttend.value.y * 0.5 + 0.5);
    d.uDouble.value = L.kind === 'doubles' ? L.k : 0;
    d.uRetro.value = L.kind === 'retrospect' ? L.k : 0;
    if (L.kind === 'awakening') this.bloom.strength += 0.35 * L.k;
    d.uMirror.value = L.kind === 'mirror' ? L.k : 0;
    d.uDeep.value = L.kind === 'depths' ? L.k : 0;
    d.uStorm.value = L.kind === 'tempest' ? L.k : 0;
    d.uFest.value = L.kind === 'gathering' ? L.k : 0;
    d.uPoster.value = L.kind === 'cubism' ? L.k : 0;
    dreamU.uCube.value = L.kind === 'cubism' ? L.k : 0;
    d.uTense.value = this.tense;
    if (L.kind === 'gathering') this.bloom.strength += 0.45 * L.k;
    // the storm's lightning, now and then
    if (L.kind === 'tempest' && L.k > 0.5 && t > this.nextBolt) {
      if (this.nextBolt) this.flash(new THREE.Color('#e4ecff'), 0.45 + Math.random() * 0.25);
      this.nextBolt = t + 6 + Math.random() * 14;
    }
    if (door > 0) {                    // the door of light
      d.uFlash.value = Math.max(d.uFlash.value, door * door * door * 0.9);
      d.uFlashColor.value.set('#fff3d8');
      this.bloom.strength += 1.4 * door;
    }
  }

  // Keep it smooth on weaker GPUs: lower resolution, then drop depth-of-field.
  watchSpeed(dt, gap = 0) {
    this.frames++;
    // (a browser holding a page at 30 frames a second, on battery or out of focus, is not slow)
    const slow = dt > Math.max(1 / 26, gap * 1.5);
    if (slow) this.slowFor += dt; else this.slowFor = Math.max(0, this.slowFor - dt * 0.5);
    if (this.slowFor > 4 && this.frames > 240) {
      this.slowFor = 0;
      if (this.pixelRatio > 0.75) { this.pixelRatio = Math.max(0.75, this.pixelRatio - 0.25); this.resize(); }
    }
  }
}
