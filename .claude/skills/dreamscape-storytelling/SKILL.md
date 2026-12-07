---
name: dreamscape-storytelling
description: The narrative craft of DreamScape's storyteller and quiet director - dream layers after Superliminal, quests as progress clocks, side characters with their own will, continuity across places, understanding-driven clarity. Use when changing services/director prompts, schema, story state or layer rules.
---

# Storytelling for DreamScape

The player talks to a dreamer (the storyteller, a local LLM) inside a lucid dream. The player
shapes the dream; the storyteller and its quiet director guide it too. The whole dream is one
slow adventure through layers of a dream, from not knowing where you are to a happy waking.

## Where things live

| File | What it owns |
|---|---|
| `app/prompt.py` | the storyteller's system prompt and examples (one JSON answer per turn), and `DIRECT`, the director's instructions for the quiet minute |
| `app/schema.py` | JSON schemas for a turn and a direction, and the parsers that keep the model to what is really there |
| `app/story.py` | the session: facts, scene, quest, wants, layer, destination, departed beings; `apply` (a turn) and `apply_direction` (a quiet minute); `summary` (what the model sees) |
| `app/vocab.py` | kinds, actions (`ACTIONS`), layers (`ARC`, `TRIALS`, `ARC_WORDS`, `ARC_READY`) and their pace (`LAYER_PACE`, `LAYER_LONG`, `LAYER_MAX`) |
| `app/lexicon.py` | reading the player's own words: names, places, travel, effects |
| `app/main.py` | `/turn` (streamed), `/direct`, continuity helpers (`_named`, `_coming_along`) |

## The layers (after Superliminal)

Superliminal's chapters are dream layers, each with a trick of perception, and the way out is
to see differently. Here a layer is a state of mind: whatever place the player makes takes
on its look (page) and its trick (prompt).

1. Descent: `induction` (knowing nothing; the player's voice guides), `optical` (sizes and distances deceive; a thing makes sense only from one place).
2. Trials, two or three in the order the story fits: `doubles`, `dollhouse`, `blackout` (gentle fears that turn harmless in the light), `labyrinth` (the way loops until you choose to go on).
3. The void: `whitespace`, where the dreamer understands the destination.
4. Return: `retrospect` (looking back), `awakening` (catharsis, happy ending, `ending` true).

`Session._may_go` enforces the order and the pace: one layer at a time, at least two answers
in each, the void after two trials and a finished quest (or three trials), the waking after a
second quest (or a long look back). A small model tends to keep the layer it was given, so the
pace is spelled out (`vocab.LAYER_PACE`, `LAYER_LONG`, `LAYER_MAX`): after three answers the
dream state names where the dream can go on (`Session.onward`), after eight it asks for the
move, and after twelve the dream moves on by itself. The direction's JSON schema lists only the
layers the dream may be in next and the ids really in the dream, so the model names only
what is there. Within those bounds a layer lasts as long as the story needs.

## Craft rules

- **Quest as a clock** (Blades in the Dark): six steps, +1 for a step, +2 for a big one, only ever rising; a finished quest is celebrated in the next answer.
- **Wants**: each being wants something small and acts on it; side characters have their own will (`lead`, `leave`, coming back by being added again).
- **Yes, and / yes, but** (a game master's habits): build on what the player says; surprises open questions and keep everything already established.
- **Continuity**: on a move to a new place only what the storyteller keeps, what the player names, and (for "together" with no names) the last exchange's beings come along; scenery stays.
- **Destination**: the director chooses once what the dream is quietly about; it shows only in hints until the void.
- **Clarity follows understanding**: low at the start, rising as the dreamer understands, highest in the void and at the waking (the page adds a floor per layer).
- **Gentle**: right for any age, in every layer.

## Changing things

- A new action: `vocab.ACTIONS`, the `DIRECT` text, and the page (`life.js`, `world.js`). The parser drops unknown actions and ids.
- A new layer: `vocab.ARC`, `ARC_WORDS` and `ARC_READY`, `_may_go`, the page's `ARC_CLARITY` and `LOOKS`.
- Tests: `services/director/tests` (a `FakeLLM` scripts the model; `Session` methods are tested directly). The GPU-free demo (`dev/fakes.py`) plays a scripted director.

## Sources

- Superliminal's layers and perspective theme: https://en.wikipedia.org/wiki/Superliminal
- Façade's drama manager and beats: https://users.soe.ucsc.edu/~michaelm/tenurereview/publications/mateas-tidse2003.pdf
- Progress clocks: https://roll20.net/compendium/BITD/Rules:Progress%20clocks
- A game master's habits: https://skills.sh/jwynia/agent-skills/game-facilitator
- Characters with their own plans: https://arxiv.org/abs/2304.03442
- An LLM drama manager kept on track by storylets: https://arxiv.org/abs/2601.18785
