// The dream's sounds beside the dreamer's voice, all made on the spot (no recordings): a faint
// and mysterious bed of sound, a bell when a stage's riddle becomes clear (a softer chime as it
// moves on, bells ringing up when it resolves, a rising swell through the door of light), and
// the beings and things themselves, each in its own voice, from where it is in the dream: a
// lion purrs and now and then roars, a ball bounces or rolls, people murmur, birds chirp; a
// picture, a stone or a house stays silent. Everything is faint, muffled and drowned in a long
// echo, so it is felt more than heard.

const MINOR = [0, 3, 5, 7, 10], MAJOR = [0, 2, 4, 7, 9];
const BRIGHT = new Set(['whitespace', 'gathering', 'awakening']);

// What a thing sounds like: first by the words of its label, then by its kind; nothing for
// things that make no sound.
const BY_LABEL = [
  [/picture|painting|photo|image|portrait|statue|drawing|poster/, null],
  [/lion|tiger|leopard|panther|jaguar|cheetah/, 'bigcat'], [/\bbear/, 'growl'],
  [/kitten|kitty|\bcats?\b/, 'purr'], [/\bdogs?\b|pupp|hound/, 'bark'], [/wolf|wolves|fox|coyote/, 'howl'],
  [/\bowl/, 'hoot'], [/whale/, 'whale'], [/dolphin/, 'clicks'],
  [/\bballs?\b|marble|bouncing/, 'ball'], [/clock|watch/, 'tick'], [/\bbells?\b|chime/, 'shimmer'],
  [/fire|flame|candle|torch|ember/, 'crackle'], [/ghost|spirit|phantom/, 'ghost'],
  [/dragon|dinosaur|monster|beast/, 'roar'],
  [/person|people|\bman\b|\bmen\b|woman|women|girl|\bboy|child|human|king|queen|witch|wizard|grandm|grandp|mother|father|friend|crowd|stranger/, 'murmur'],
  [/bird|sparrow|robin|lark|gull|dove|crow|raven|parrot|swan|duck/, 'chirp'],
  [/horse|pony|unicorn|deer|reindeer|donkey/, 'hoof'],
  [/fish|shark|octopus|jellyfish|turtle/, 'bubbles'],
  [/fairy|butterfl|firefl|sprite|pixie/, 'twinkle'],
  [/river|stream|waterfall|fountain|brook/, 'water'],
  [/train|engine|ship|boat|rocket|spaceship/, 'hum'],
  [/stone|rock|tree|house|castle|book|map|\bkey/, null],
];
const BY_KIND = {
  cat: 'purr', dog: 'bark', wolf: 'howl', horse: 'hoof', dragon: 'roar', bird: 'chirp', fish: 'bubbles',
  person: 'murmur', ghost: 'ghost', fairy: 'twinkle', butterfly: 'twinkle', fireflies: 'twinkle', fire: 'crackle',
  water: 'water', boat: 'hum', spaceship: 'hum', crystal: 'shimmer', gem: 'shimmer', star: 'shimmer',
  lantern: 'shimmer', portal: 'shimmer', orb: 'shimmer', volcano: 'rumble',
};
// How often each one sounds by itself, in seconds (a range), and how loud.
const EVERY = { chirp: [12, 24], twinkle: [14, 28], murmur: [16, 30], bubbles: [14, 28], water: [18, 34], tick: [20, 40],
  crackle: [14, 28], purr: [16, 30], bigcat: [16, 30], beacon: [26, 50] };
// (levels balanced by ear and by measuring each one rendered offline: all faint, none lost)
const LOUD = { purr: 1.6, bigcat: 1.4, roar: 0.5, growl: 0.55, bark: 0.9, howl: 0.55, hoot: 0.55, chirp: 1.3, hoof: 2,
  clicks: 1.2, whale: 0.35, bubbles: 1, ball: 0.9, tick: 1.6, crackle: 1.6, ghost: 1.4, murmur: 1.6, twinkle: 1.4,
  shimmer: 1.2, water: 1.5, hum: 0.6, rumble: 1.3, beacon: 1.6 };

export function voiceOf(spec) {
  if (!spec) return null;
  if (spec.id === 'beacon') return 'beacon';
  const label = `${spec.label || ''}`.toLowerCase();
  for (const [re, v] of BY_LABEL) if (re.test(label)) return v;
  return BY_KIND[spec.kind] || null;
}

function noiseBuffer(ctx, seconds) {
  const n = Math.floor(ctx.sampleRate * seconds), b = ctx.createBuffer(1, n, ctx.sampleRate), d = b.getChannelData(0);
  for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1;
  return b;
}

// A long, soft echo: decaying noise, darker as it fades.
function impulse(ctx, seconds, decay) {
  const n = Math.floor(ctx.sampleRate * seconds), b = ctx.createBuffer(2, n, ctx.sampleRate);
  for (let c = 0; c < 2; c++) {
    const d = b.getChannelData(c); let lp = 0;
    for (let i = 0; i < n; i++) {
      const k = i / n; lp += (Math.random() * 2 - 1 - lp) * (0.5 - 0.42 * k);
      d[i] = lp * Math.pow(1 - k, decay);
    }
  }
  return b;
}

const rnd = (a, b) => a + Math.random() * (b - a);

export class Soundscape {
  constructor(ctx, out) {
    this.ctx = ctx;
    this.bus = ctx.createGain(); this.bus.gain.value = 0.85;
    this.tone = ctx.createBiquadFilter(); this.tone.type = 'lowpass'; this.tone.frequency.value = 2600; this.tone.Q.value = 0.3;
    this.dry = ctx.createGain(); this.dry.gain.value = 0.45;
    this.wet = ctx.createGain(); this.wet.gain.value = 0.75;
    this.verb = ctx.createConvolver(); this.verb.buffer = impulse(ctx, 4, 2.6);
    this.bus.connect(this.tone);
    this.tone.connect(this.dry).connect(out);
    this.tone.connect(this.verb).connect(this.wet).connect(out);
    this.noise = noiseBuffer(ctx, 2.5);
    this.next = new Map(); this.lastAt = new Map(); this.gapUntil = 0;
    this.quest = ''; this.progress = 0; this.scale = MINOR; this.nextChime = ctx.currentTime + rnd(12, 25);
  }

  // ------------------------------------------------------------------ the mood
  setStage(stage) {
    const t = this.ctx.currentTime;
    this.scale = BRIGHT.has(stage) ? MAJOR : MINOR;
    const cut = { depths: 900, blackout: 1500, tempest: 1800, whitespace: 3800, gathering: 3400, awakening: 3600 }[stage] || 2600;
    this.tone.frequency.setTargetAtTime(cut, t, 2);
    this.wet.gain.setTargetAtTime(stage === 'whitespace' || stage === 'depths' ? 0.95 : 0.75, t, 2);
  }

  duck(seconds) {
    const t = this.ctx.currentTime;
    this.bus.gain.setTargetAtTime(0.35, t, 0.25);
    this.bus.gain.setTargetAtTime(0.85, t + seconds, 1.2);
  }

  // The quiet minute's news: a bell when a riddle becomes clear, a chime as it moves on,
  // bells ringing up when it resolves, a swell through the door of light.
  cue(m) {
    if (m.passage) this.swell();
    if (m.fulfilled) { this.bells([0, 2, 4], 0.45); this.quest = ''; this.progress = 0; return; }
    const quest = m.quest || '';
    if (quest && quest !== this.quest) { this.bell(this.note(0, 2), 0.5, 6); this.progress = m.progress || 0; }
    else if (quest && (m.progress || 0) > this.progress) { this.bell(this.note(2, 3), 0.2, 3); this.progress = m.progress; }
    this.quest = quest;
  }

  note(step, octave) {
    const s = this.scale, i = ((step % s.length) + s.length) % s.length;
    return 110 * Math.pow(2, octave + Math.floor(step / s.length) + s[i] / 12);
  }

  // ------------------------------------------------------------------ every frame
  tick(world, camera, t) {
    const ctx = this.ctx, now = ctx.currentTime;
    this._listen(camera);
    // a far chime now and then, in the dream's scale
    if (now > this.nextChime) {
      this.nextChime = now + rnd(22, 55);
      this.bell(this.note(Math.floor(rnd(0, 5)), 3), 0.05, 7, { x: rnd(-14, 14), y: rnd(2, 8), z: rnd(-22, -8) });
    }
    if (!world) return;
    const beings = [...world.entities.values()];
    if (world.self) beings.push(world.self);
    for (const e of beings) {
      const v = e.sound !== undefined ? e.sound : (e.sound = voiceOf(e.isSelf ? { kind: e.spec.kind, label: e.spec.label } : e.spec));
      if (!v || e.fade < 0.5 || e.dying) continue;
      const key = e.isSelf ? 'self' : e.id;
      if (!this.next.has(key)) { this.next.set(key, now + rnd(1.5, 4.5)); continue; }   // a first sound soon after it comes
      if (now < this.next.get(key)) continue;
      const [a, b] = EVERY[v] || [22, 45];
      this.next.set(key, now + rnd(a, b) * (e.isSelf ? 1.8 : 1));
      if (now < this.gapUntil) continue;
      this.say(e, v);
    }
  }

  // Something the dream does between the player's words: the one who does it is heard.
  act(e) {
    if (!e) return;
    const v = e.sound !== undefined ? e.sound : (e.sound = voiceOf(e.spec));
    const now = this.ctx.currentTime, key = e.isSelf ? 'self' : e.id;
    if (!v || now - (this.lastAt.get(key) || -99) < 5 || now < this.gapUntil) return;
    this.say(e, v);
  }

  say(e, v) {
    const now = this.ctx.currentTime, key = e.isSelf ? 'self' : e.id;
    this.lastAt.set(key, now); this.gapUntil = now + 2.5;
    const p = e.position || { x: 0, y: 1, z: 0 };
    const out = this._at(p, (LOUD[v] || 1) * (e.isSelf ? 0.6 : 1));
    const f = this[`_${v}`];
    if (f) f.call(this, out, now + 0.02, e);
  }

  // ------------------------------------------------------------------ building blocks
  _listen(cam) {
    if (!cam) return;
    const L = this.ctx.listener, p = cam.position, fwd = cam.getWorldDirection(this._fwd || (this._fwd = cam.position.clone()));
    const up = cam.up;
    if (L.positionX) {
      L.positionX.value = p.x; L.positionY.value = p.y; L.positionZ.value = p.z;
      L.forwardX.value = fwd.x; L.forwardY.value = fwd.y; L.forwardZ.value = fwd.z;
      L.upX.value = up.x; L.upY.value = up.y; L.upZ.value = up.z;
    } else {
      L.setPosition(p.x, p.y, p.z); L.setOrientation(fwd.x, fwd.y, fwd.z, up.x, up.y, up.z);
    }
  }

  // A place in the dream that sounds come from, faint and far.
  _at(p, level = 0.45) {
    const ctx = this.ctx, pan = ctx.createPanner();
    pan.panningModel = 'HRTF'; pan.distanceModel = 'inverse'; pan.refDistance = 3; pan.maxDistance = 80; pan.rolloffFactor = 1.1;
    if (pan.positionX) { pan.positionX.value = p.x; pan.positionY.value = p.y; pan.positionZ.value = p.z; } else pan.setPosition(p.x, p.y, p.z);
    const g = ctx.createGain(); g.gain.value = level * 0.32;
    g.connect(pan).connect(this.bus);
    return g;
  }

  _env(dest, t0, attack, peak, hold, release) {
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(Math.max(0.0002, peak), t0 + attack);
    g.gain.setValueAtTime(Math.max(0.0002, peak), t0 + attack + hold);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + attack + hold + release);
    g.connect(dest);
    return g;
  }

  _noise(dest, t0, dur) {
    const s = this.ctx.createBufferSource(); s.buffer = this.noise; s.loop = true;
    s.connect(dest); s.start(t0, Math.random() * 2); s.stop(t0 + dur + 0.05);
    return s;
  }

  _osc(type, freq, dest, t0, dur) {
    const o = this.ctx.createOscillator(); o.type = type; o.frequency.setValueAtTime(freq, t0);
    o.connect(dest); o.start(t0); o.stop(t0 + dur + 0.05);
    return o;
  }

  _filter(type, freq, q, dest) {
    const f = this.ctx.createBiquadFilter(); f.type = type; f.frequency.value = freq; f.Q.value = q; f.connect(dest);
    return f;
  }

  // ------------------------------------------------------------------ bells
  // A struck bell: its partials (hum, prime, tierce, quint, nominal and above), each dying away
  // at its own pace; centred, or from a place in the dream.
  bell(f, level = 0.25, ring = 5, at = null) {
    const ctx = this.ctx, t0 = ctx.currentTime + 0.02;
    const out = at ? this._at(at, level / 0.32) : (() => { const g = ctx.createGain(); g.gain.value = level; g.connect(this.bus); return g; })();
    const parts = [[0.5, 0.5, 1], [1, 1, 0.85], [1.183, 0.45, 0.6], [1.506, 0.35, 0.5], [2, 0.6, 0.45], [2.514, 0.25, 0.3], [3.011, 0.18, 0.25], [4.166, 0.1, 0.18]];
    for (const [r, a, d] of parts) {
      const g = this._env(out, t0, 0.004, a * 0.22, 0, ring * d);
      this._osc('sine', f * r * (1 + rnd(-0.002, 0.002)), g, t0, ring * d + 0.1);
    }
  }

  bells(steps, level) {
    steps.forEach((s, i) => setTimeout(() => this.bell(this.note(s, 2), level * (1 - i * 0.15), 5), i * 380));
  }

  // Through the door of light: a rising rush of air and a shimmer at its top.
  swell() {
    const ctx = this.ctx, t0 = ctx.currentTime + 0.02;
    const out = ctx.createGain(); out.gain.value = 0.35; out.connect(this.bus);
    const bp = this._filter('bandpass', 200, 0.9, this._env(out, t0, 2.2, 0.5, 0.3, 2.2));
    bp.frequency.setValueAtTime(200, t0); bp.frequency.exponentialRampToValueAtTime(2600, t0 + 2.6);
    this._noise(bp, t0, 5);
    setTimeout(() => { for (const s of [0, 2, 4]) this.bell(this.note(s, 3), 0.1, 6); }, 2300);
  }

  // ------------------------------------------------------------------ voices
  _purr(out, t0, e, big = false) {
    // a purr: a low rumble, pulsing about 25 times a second, as the breath goes in and out
    const bp = this._filter('bandpass', big ? 85 : 150, 1.3, out);
    const am = this.ctx.createGain(); am.gain.value = 0.5; am.connect(bp);
    const depth = this.ctx.createGain(); depth.gain.value = 0.45; depth.connect(am.gain);
    this._osc('square', big ? 21 : 26, depth, t0, 3.6);
    for (let k = 0; k < 2; k++) {
      const g = this._env(am, t0 + k * 1.7, 0.5, 0.9, 0.4, 0.7);
      this._noise(g, t0 + k * 1.7, 1.7);
    }
  }

  _roar(out, t0, e, low = 62) {
    // a roar: a rough, falling growl through the throat
    const shaper = this.ctx.createWaveShaper();
    const curve = new Float32Array(256); for (let i = 0; i < 256; i++) { const x = i / 128 - 1; curve[i] = Math.tanh(x * 3); }
    shaper.curve = curve;
    const lp = this._filter('lowpass', 750, 0.7, out);
    const formant = this._filter('bandpass', 380, 1.1, lp);
    shaper.connect(formant);
    const env = this._env(shaper, t0, 0.28, 0.8, 0.7, 1.3);
    const o = this._osc('sawtooth', low * 1.5, env, t0, 2.4);
    o.frequency.exponentialRampToValueAtTime(low, t0 + 2.2);
    const ng = this._env(lp, t0, 0.2, 0.25, 0.6, 1.2);
    this._noise(this._filter('bandpass', 500, 0.8, ng), t0, 2.2);
  }

  _bigcat(out, t0, e) { if (Math.random() < 0.3) this._roar(out, t0, e, 58); else this._purr(out, t0, e, true); }
  _growl(out, t0, e) { this._roar(out, t0, e, 48); }

  _bark(out, t0) {
    for (const d of [0, 0.28]) {
      const g = this._env(this._filter('bandpass', 900, 1.5, out), t0 + d, 0.01, 0.8, 0.05, 0.14);
      this._osc('sawtooth', 380, g, t0 + d, 0.22);
      this._noise(g, t0 + d, 0.2);
    }
  }

  _howl(out, t0) {
    const env = this._env(this._filter('lowpass', 1200, 0.5, out), t0, 0.5, 0.6, 1.4, 0.9);
    const o = this._osc('triangle', 350, env, t0, 2.9);
    o.frequency.linearRampToValueAtTime(620, t0 + 0.9); o.frequency.linearRampToValueAtTime(540, t0 + 1.8); o.frequency.linearRampToValueAtTime(400, t0 + 2.8);
    const vg = this.ctx.createGain(); vg.gain.value = 9; vg.connect(o.frequency);
    this._osc('sine', 5, vg, t0, 2.9);
  }

  _hoot(out, t0) {
    for (const [d, f, len] of [[0, 390, 0.25], [0.55, 365, 0.5]]) {
      const g = this._env(out, t0 + d, 0.06, 0.7, len, 0.3);
      const o = this._osc('sine', f, g, t0 + d, len + 0.4); o.frequency.linearRampToValueAtTime(f * 0.93, t0 + d + len + 0.3);
    }
  }

  _chirp(out, t0) {
    const n = 3 + Math.floor(rnd(0, 4)), base = rnd(2100, 2900);
    for (let i = 0; i < n; i++) {
      const tt = t0 + i * rnd(0.09, 0.16), g = this._env(out, tt, 0.005, 0.4, 0.02, 0.06);
      const o = this._osc('sine', base, g, tt, 0.1); o.frequency.exponentialRampToValueAtTime(base * rnd(1.2, 1.5), tt + 0.07);
    }
  }

  _hoof(out, t0) {
    const bp = this._filter('bandpass', 520, 2, out);
    for (let i = 0; i < 4; i++) this._noise(this._env(bp, t0 + i * 0.27 + rnd(0, 0.04), 0.004, 0.9, 0.01, 0.06), t0 + i * 0.27, 0.12);
    this._noise(this._env(this._filter('bandpass', 700, 0.8, out), t0 + 1.3, 0.05, 0.35, 0.15, 0.3), t0 + 1.3, 0.6);   // a soft snort
  }

  _clicks(out, t0) {
    const bp = this._filter('bandpass', 2600, 3, out);
    for (let i = 0; i < 14; i++) this._noise(this._env(bp, t0 + i * 0.045, 0.002, 0.6, 0.002, 0.02), t0 + i * 0.045, 0.04);
    const g = this._env(out, t0 + 0.8, 0.05, 0.25, 0.3, 0.3);
    const o = this._osc('sine', 1700, g, t0 + 0.8, 0.7); o.frequency.exponentialRampToValueAtTime(2500, t0 + 1.3);
  }

  _whale(out, t0) {
    const env = this._env(this._filter('lowpass', 600, 0.5, out), t0, 0.8, 0.7, 1.6, 1.4);
    const o = this._osc('sine', 170, env, t0, 4);
    o.frequency.linearRampToValueAtTime(260, t0 + 1.4); o.frequency.linearRampToValueAtTime(140, t0 + 3.6);
  }

  _bubbles(out, t0) {
    const n = 4 + Math.floor(rnd(0, 5));
    for (let i = 0; i < n; i++) {
      const tt = t0 + rnd(0, 1.6), g = this._env(out, tt, 0.004, 0.35, 0.01, 0.07), f = rnd(300, 520);
      const o = this._osc('sine', f, g, tt, 0.1); o.frequency.exponentialRampToValueAtTime(f * 2.2, tt + 0.07);
    }
  }

  _ball(out, t0, e) {
    if (Math.random() < 0.35 || /roll/.test(`${e && e.spec ? e.spec.label : ''}`)) {          // rolling along
      const g = this._env(this._filter('lowpass', 320, 0.7, out), t0, 0.4, 0.6, 1.5, 0.8);
      this._noise(g, t0, 2.8);
      return;
    }
    let tt = t0, gap = 0.45, a = 0.9;                // bouncing, lower and quicker each time
    for (let i = 0; i < 6; i++) {
      const g = this._env(this._filter('lowpass', 1200, 0.7, out), tt, 0.003, a, 0.01, 0.12);
      const o = this._osc('sine', 120, g, tt, 0.16); o.frequency.exponentialRampToValueAtTime(55, tt + 0.12);
      this._noise(this._env(g, tt, 0.001, 0.3, 0, 0.02), tt, 0.03);
      tt += gap; gap *= 0.7; a *= 0.72;
    }
  }

  _tick(out, t0) {
    const hp = this._filter('highpass', 2200, 0.7, out);
    for (let i = 0; i < 4; i++) this._noise(this._env(hp, t0 + i, 0.001, 0.5, 0, 0.025), t0 + i, 0.04);
  }

  _crackle(out, t0) {
    const bp = this._filter('bandpass', 2000, 1, out);
    for (let i = 0; i < 18; i++) { const tt = t0 + rnd(0, 2.2); this._noise(this._env(bp, tt, 0.001, rnd(0.2, 0.7), 0, 0.012), tt, 0.03); }
    this._noise(this._env(this._filter('lowpass', 200, 0.7, out), t0, 0.5, 0.4, 1.2, 0.6), t0, 2.4);
  }

  _ghost(out, t0) {
    const bp = this._filter('bandpass', 300, 4, this._env(out, t0, 0.9, 0.6, 1, 1.4));
    bp.frequency.setValueAtTime(300, t0); bp.frequency.exponentialRampToValueAtTime(900, t0 + 1.4); bp.frequency.exponentialRampToValueAtTime(380, t0 + 3.2);
    this._noise(bp, t0, 3.4);
    const g = this._env(out, t0 + 0.4, 0.8, 0.12, 0.8, 1.2);
    this._osc('sine', 220, g, t0 + 0.4, 3);
  }

  _murmur(out, t0) {
    // people talking somewhere: their voices' shape without a single word
    const lp = this._filter('lowpass', 1300, 0.5, out);
    const f1 = this._filter('bandpass', 500, 4, lp), f2 = this._filter('bandpass', 1400, 5, lp);
    const am = this.ctx.createGain(); am.gain.value = 0; am.connect(f1); am.connect(f2);
    const dur = rnd(2.2, 3.6);
    for (let tt = t0; tt < t0 + dur; tt += rnd(0.14, 0.26)) {       // syllables
      am.gain.setTargetAtTime(rnd(0.2, 1), tt, 0.03);
      f1.frequency.setTargetAtTime(rnd(350, 750), tt, 0.04);
      f2.frequency.setTargetAtTime(rnd(1000, 1900), tt, 0.04);
    }
    am.gain.setTargetAtTime(0, t0 + dur, 0.1);
    this._noise(am, t0, dur + 0.3);
  }

  _twinkle(out, t0) {
    const n = 3 + Math.floor(rnd(0, 3));
    for (let i = 0; i < n; i++) {
      const tt = t0 + i * rnd(0.12, 0.3), f = this.note(Math.floor(rnd(0, 10)), 4);
      this._osc('sine', f, this._env(out, tt, 0.004, 0.25, 0, rnd(0.6, 1.2)), tt, 1.3);
    }
  }

  _shimmer(out, t0) {
    const f = this.note(Math.floor(rnd(0, 5)), 3);
    for (const [r, a] of [[1, 0.3], [2.01, 0.15], [3.02, 0.08]]) this._osc('sine', f * r, this._env(out, t0, 0.6, a, 0.4, 2.6), t0, 3.8);
  }

  _water(out, t0) {
    const bp = this._filter('bandpass', 1100, 1.2, this._env(out, t0, 0.6, 0.5, 1.6, 1));
    for (let tt = t0; tt < t0 + 3; tt += 0.12) bp.frequency.setTargetAtTime(rnd(700, 1600), tt, 0.05);
    this._noise(bp, t0, 3.3);
  }

  _hum(out, t0) {
    const env = this._env(this._filter('lowpass', 260, 0.7, out), t0, 1, 0.6, 1.2, 1.2);
    this._osc('sine', rnd(58, 72), env, t0, 3.5);
    this._noise(this._env(env, t0, 1, 0.2, 1.2, 1.2), t0, 3.5);
  }

  _rumble(out, t0) {
    this._noise(this._env(this._filter('lowpass', 120, 0.7, out), t0, 1.2, 0.9, 1, 1.6), t0, 4);
  }

  // The beacon calls: three soft notes from far away, always the same little call.
  _beacon(out, t0) {
    [0, 2, 4].forEach((s, i) => {
      const tt = t0 + i * 0.6;
      this._osc('sine', this.note(s, 3), this._env(out, tt, 0.15, 0.3, 0.2, 1.8), tt, 2.3);
    });
  }
}
