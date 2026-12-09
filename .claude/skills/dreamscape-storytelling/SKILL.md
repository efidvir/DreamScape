---
name: dreamscape-storytelling
description: The narrative craft of DreamScape's storyteller and quiet director - dream layers after Superliminal, quests as progress clocks, side characters with their own will, continuity across places, understanding-driven clarity. Use when changing services/director prompts, schema, story state or layer rules.
---

# Storytelling for DreamScape

The player talks to a dreamer (the storyteller, a local LLM) inside a lucid dream. The player
leads; the storyteller and its quiet director follow and lean only gently toward the story. The
whole dream is one journey in five acts of about thirteen stages (45 minutes to two hours), from
not knowing where you are to a joyful waking.

## Where things live

| File | What it owns |
|---|---|
| `app/prompt.py` | the storyteller's system prompt and examples (one JSON answer per turn), and `DIRECT`, the director's instructions for the quiet minute |
| `app/schema.py` | JSON schemas for a turn and a direction, and the parsers that keep the model to what is really there |
| `app/story.py` | the session: facts, scene, the stage's mystery (`quest`), wants, layer, destination, beacon, departed beings, who was met and named, the keepsake; `apply` (a turn), `apply_direction` (a quiet minute), `_enter` (a new stage), `tension`, `summary` (what the model sees; the director's sees a little more) |
| `app/vocab.py` | kinds, actions (`ACTIONS`), the journey (`ACTS`, `ARC`, `ACT_OF`, `ARC_WORDS`, `ARC_READY`, `ARC_MYSTERY`) and its pace (`QUEST_STEPS`, `LAYER_MIN`, `LAYER_PACE`, `LAYER_LONG`, `LAYER_MAX`, `QUIET_AFTER_S`) |
| `app/lexicon.py` | reading the player's own words: names, places, travel, effects |
| `app/main.py` | `/turn` (streamed), `/direct`, continuity helpers (`_named`, `_coming_along`) |

## The journey (after Superliminal)

Superliminal's chapters are dream layers, each with a trick of perception, and the way out is
to see differently. Here a stage is a state of mind: whatever place the player makes takes on
its look (page) and its trick (prompt). Five acts, each asking one question (`vocab.ACTS`):

1. Who am I: `induction` (knowing nothing; the player's voice guides), `optical` (sizes and distances deceive; a thing makes sense only from one place), `cubism` (the world in floating blocks; the way on is built from the pieces). In order.
2. What is real: three of `doubles`, `dollhouse`, `blackout` (gentle fears that turn harmless in the light), `labyrinth` (the way loops until you choose to go through), in the order the story fits.
3. What is in the heart: three of `tempest` (a storm with a calm at its centre), `depths` (sinking and learning to breathe), `inversion` (upside down; let go and fall up), `mirror` (befriend your mirror self).
4. Who guided me: `whitespace` (the dreamer understands the destination, and that the beacon was the player's voice), then `retrospect` (earlier places as paintings; the keepsake is chosen).
5. Coming home: `gathering` (everyone met comes back; a celebration), then `awakening` (a room at dawn, the keepsake beside the bed, thanks to the voice, `ending` true).

Each stage holds one small **mystery** (the session's `quest`, three steps: engaged, tried,
resolved; any way the player finds counts). When it resolves, `ready` is set and, once the
stage has lasted `LAYER_MIN` answers, the next quiet minute opens a **door of light** (`_enter`,
`passage` in the beats) into the next stage. The induction resolves by itself once the dreamer
has a form and a place. `Session._may_go` keeps the acts' order and counts. A small model tends
to keep the stage it was given, so the pace is spelled out: after `LAYER_PACE` answers the dream
state names where the dream can go and when, after `LAYER_LONG` it asks the story to resolve the
mystery, and after `LAYER_MAX` the dream moves on by itself. The direction's JSON schema lists
only the stages the dream may be in next and the ids really in the dream, so the model names
only what is there.

The last acts bring their own scenes from code: `retrospect` chooses the keepsake (the object
the player named most, `mentions`), `gathering` brings back everyone `met`, and `awakening`
clears the dream into a `bedroom` at dawn with the keepsake. When the director changes the cast
or the place itself, its result carries the scene and the web sends it to the page.

## Craft rules

- **The player leads**: the dreamer answers what the player says and does and leans gently toward the story. It ends on an image, a sound or a feeling; a question only now and then, at most every other answer (`asked` puts the reminder in the dream state). While the player is quiet (`QUIET_AFTER_S`) the dream drifts calmly and waits.
- **Suspense** (`Session.tension`): calm on arrival and while the player rests, rising as the mystery stirs, peak just before it resolves, release once it has. The storyteller and the director read it in the dream state; the page follows it in the lens.
- **Help from the world**: when the mystery has not moved for three answers, the director's dream state asks for a clue from the world (a being leads, the beacon glows toward something), and the player stays free.
- **Mystery as a clock** (Blades in the Dark): three steps, at most +2 a minute, only ever rising; a resolved mystery is celebrated in the next answer.
- **Wants**: each being wants something small and acts on it; side characters have their own will (`lead`, `leave`, coming back by being added again).
- **Yes, and / yes, but** (a game master's habits): build on what the player says; surprises open questions and keep everything already established.
- **Continuity**: on a move to a new place only what the storyteller keeps, what the player names, and (for "together" with no names) the last exchange's beings come along; scenery stays.
- **Destination and beacon**: the director chooses once what the dream is quietly about and the sign that shows the way (`beacon`, drawn as a far glowing thing that goes wherever the dreamer goes); the destination shows only in hints until the void.
- **Clarity follows understanding**: low at the start, rising as the dreamer understands, highest in the void and at the waking (the page adds a floor per layer).
- **Gentle**: right for any age, in every layer.

## Changing things

- A new action: `vocab.ACTIONS`, the `DIRECT` text, and the page (`life.js`, `world.js`). The parser drops unknown actions and ids.
- A new stage: its act in `vocab.ACTS`, `ARC_WORDS`, `ARC_READY` and `ARC_MYSTERY`; the page's `ARC_CLARITY`, `LOOKS`, a palette in `World._layerLook` and a lens effect in `renderer.js`; the act titles in `ui.js` if a new act.
- Tests: `services/director/tests` (a `FakeLLM` scripts the model; `Session` methods are tested directly). The GPU-free demo (`dev/fakes.py`) plays a scripted director.

## Sources

- Superliminal's layers and perspective theme: https://en.wikipedia.org/wiki/Superliminal
- Façade's drama manager and beats: https://users.soe.ucsc.edu/~michaelm/tenurereview/publications/mateas-tidse2003.pdf
- Progress clocks: https://roll20.net/compendium/BITD/Rules:Progress%20clocks
- A game master's habits: https://skills.sh/jwynia/agent-skills/game-facilitator
- Characters with their own plans: https://arxiv.org/abs/2304.03442
- An LLM drama manager kept on track by storylets: https://arxiv.org/abs/2601.18785
