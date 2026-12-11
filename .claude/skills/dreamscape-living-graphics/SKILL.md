---
name: dreamscape-living-graphics
description: How DreamScape's painted dream is drawn and how to make it move, vary and feel like a dream (three.js brush-stroke splats, the living sea, moving paintings, attention and clarity, dream-layer looks). Use for any change under services/web/static/js/dream.
---

# Living graphics for DreamScape

The dream is drawn in brush strokes: every shape is re-drawn as thousands of soft, elongated
splats that share one shader. The goal is a scene that keeps moving, comes out different on
every visit, and behaves like perception in a dream: clear where attention and understanding
are, melting elsewhere. It runs on the player's laptop next to the language model and the voice,
so every effect has to be cheap.

## Map

| File | What it owns |
|---|---|
| `renderer.js` | camera (orbit, shots, dollhouse scale, inversion roll, the door of light), lens (focus, haze, lucid moments, attention scope, tension), bloom and the dream pass (ripple, warp, blackout light pool, doubles ghost, retrospect fade, mirror, deep water, storm and rain, cubist planes, festive light), frame caps |
| `world.js` | the scene: settings (places), entities, paintings and the album of painted places, palettes, the sun, familiarity, stage looks (`_layerLook`, `setArc`), tension (`setTension`), the door of light (`passage`), the beacon's halo, fireworks and the memory paintings of the walk back |
| `points.js` | the one stroke shader (`VS`/`FS`) and its shared uniforms `dreamU`; `pointify` (meshes to strokes), `reliefCloud` (painted things), `paintedSurround` (painted places) and `strokeMotion` (what each painted stroke does) |
| `waves.js`, `sea.js` | the living sea: Gerstner waves shared by the surface shader, the strokes riding it and the spray |
| `settings.js`, `things.js`, `flora.js` | the shapes of places and things, built from a seeded `rng` (the `bedroom` at dawn is where the dreamer wakes) |
| `life.js` | what happens between turns: beats from the director or invented, acted out by `Entity.act` / `_goal` / `reveal` |
| `../soundscape.js` | the dream's sounds, all synthesised: the bed of sound, bells for the riddles, and each being's voice placed where it is (`voiceOf` picks it from the label and the kind) |

## Rules

1. **Everything is strokes.** Draw new elements through `pointsMaterial` (or `pointify` a mesh)
   so they share depth of field, fog, drift, boil, attention and familiarity. Only continuous
   surfaces (sky, sea) are shader meshes, and they get a painted texture (brush streaks).
2. **Everything moves.** Give every element motion in the vertex shader: waves, drift,
   sway, the stepped "boil" of a hand-painted film. A loop is fine as long as it moves. Motion
   belongs in the shader; the CPU moves only small pools such as spray.
3. **Different every time.** Each visit to a place gets its own seed (`applyScene` builds the
   setting with `visit`). Vary layouts, counts, sizes, palettes and wave character from it,
   and pick from several arrangements (see `seaRocks`).
4. **Perception is the game.**
   - clarity (`haze`): from the story's clarity, the layer's floor (`ARC_CLARITY`), a slow breath and lucid or foggy moments;
   - attention (`uScope`, `uAttend`): outside the focus, strokes go out of focus, thin and fade;
   - understanding (`uKnown` per material): a thing not yet understood stays loose, blurred and half-gathered, and comes clear as it is named (`change.named`), watched or acted on;
   - stages (`look.kind`): cubism (blocks that hang apart, `uCube`), doubles, dollhouse, blackout, tempest, depths, inversion, mirror, whitespace, retrospect, gathering and awakening each change the palette, the camera or the dream pass;
   - tension (`DreamRenderer.tense`, from the beats): the lens tightens as a stage's story rises and lets go with a warm bloom when it is released.
5. **Budget.** Pixel ratio stays at 1 or below; frames are capped at 60, at 30 while any answer is written or the page is in the background, and at 15 once the player has been away for ten minutes (`DreamRenderer.away`; input and the dreamer's words call `wake`). Keep about 90k strokes or fewer on screen and one full-screen pass. The near sea is 7k strokes, 700 spray strokes and one 220x220 grid.

## Recipes

- **A painted region that moves**: classify strokes in `strokeMotion` (water, sky, leaves) and add a branch in the `#ifdef LIVING` block of `VS`. Scale amplitudes with distance (`rr`): painted places are 26 to 75 units away.
- **A moving surface**: write the motion once in GLSL (as `SEA_GLSL`) and use it in both the surface material and a `#define` block of the stroke shader, so the strokes ride the surface. Add a CPU twin (`seaHeight`) for anything that must sit on it.
- **Sun and moon**: `dreamU.uSunDir` / `uSunColor` follow the time of day (`SUN` in `world.js`); water glitter uses the reflection vector, sky disc in the sky shader. Fade glitter near the camera to keep it soft.
- **A layer look**: palette changes in `World._layerLook`, screen effects as a uniform of `DreamShader` set in `DreamRenderer.step`, camera changes in `step` from `this.layer`.
- **A new action** (something a being or thing does between turns): add it to the director's `vocab.ACTIONS` and prompt, to `MOVING` in `life.js` if it moves, and to `Entity._goal` (where it goes) or `Entity.act` (how it changes).
- **A sketch becoming its painting**: when a painting arrives while the sketch is on screen, `Entity._sketchStrokes` collects the sketch's strokes and `morphFrom` starts every painted stroke at a nearby one (its place in `aScatter`, its colour, size and light in `aFrom`, `aFromSize`, `uFromLit`, under `#define MORPH`), so the gather (`uForm`) glides the sketch into the painting.
- **Trompe-l'oeil**: `Entity.reveal` scatters strokes along their sight lines from a viewpoint (`uAnaV`, `uAnaK`); the camera goes there with `frameFrom` and the thing snaps together.
- **Between stages**: `World.passage` (on `passage` in the beats) turns toward the beacon, and `DreamRenderer.passage` rushes the camera in, widens the lens and floods the screen white-gold for a few seconds while the new stage's look comes in.
- **The ending**: retrospect floats the album's paintings in an arc beside the dreamer (`_memories`); the gathering bursts festive lights in the sky; at the end `UI.postcard` draws the album and the last words on a canvas the player can keep.

## Checking

Run `python dev/look.py OUT "a line to say" --layers blackout,whitespace` (it starts the GPU-free demo and renders it in headless Chrome with software WebGL; set `CHROME` to a browser if Playwright has none). Read the console lines it prints for shader errors, look at the pictures, and compare two frames to see that things move. Then check on the real laptop: frame time, and the look with real paintings.

## Sources

- Gerstner waves: NVIDIA GPU Gems 1, chapter 1 (https://developer.nvidia.com/gpugems/GPUGems/gpugems_ch01.html); per-pixel normals, glitter and foam from the Jacobian as in https://www.ui-skills.com/skills/mengto/3d-ultra-realistic-water
- Looseness of painted strokes: Media Molecule's Dreams, https://advances.realtimerendering.com/s2015/AlexEvans_SIGGRAPH-2015-sml.pdf
- Brush-stroke jitter to bring a painted picture to life: Blender Studio's Gold, https://studio.blender.org/projects/gold/production-log/281/
- Attention-guided depth of field: https://interaction.postech.ac.kr/wp-content/uploads/2020/07/sklee-diss-final.pdf
- three.js API refreshers: https://github.com/cloudai-x/threejs-skills (shaders, post-processing)
