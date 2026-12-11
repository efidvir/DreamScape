# DreamScape

A voice-driven lucid dream. You talk to a being that has just woken up in black mist and knows nothing about itself. Whatever you tell it becomes true: it becomes a fairy, the mist becomes a dark forest, it builds a spaceship, flies to the moon, finds a block of cheese… Every turn the dream grows on screen in live 3D, painted in brush strokes that stand in space: things gather out of the fog, sharpen for a moment, and drift back into haze, like a dream half remembered.

Everything runs locally on one GPU laptop, as a set of Docker containers that report their heartbeats to each other. Hebrew and English both work: speech in, speech out, and the story itself.

## How a turn works

```mermaid
flowchart LR
  B["Browser<br/>3D dream, mic, voice"] <-- WebSocket --> W["web<br/>page, turn pipeline, heartbeats"]
  W -- "recorded speech" --> V["voice<br/>Whisper STT · BlueTTS"]
  W -- "player's words" --> D["director<br/>story memory, scene"]
  D -- "chat + JSON schema" --> O["ollama<br/>Gemma 4 E4B"]
  W -- "things, places" --> I["imagery<br/>painter, Dask scheduler"]
  I -. "optional" .-> G["GPU worker<br/>second machine"]
```

1. You hold the glowing orb (or the space bar) and speak. The browser sends the recording to **web**.
2. **voice** transcribes it with ivrit.ai's Hebrew-tuned Whisper.
3. **director** asks the language model for one JSON answer that holds both the dreamer's spoken reply and the scene changes (new setting, things that appear, effects). Ollama's structured outputs guarantee valid JSON, and the director keeps the story's facts and the scene between turns. The model writes the reply early in its answer, and the director streams its first sentence out the moment that sentence is complete. If those first words come out in the wrong language, the director asks again before you hear anything.
4. **voice** starts speaking that first sentence with BlueTTS (a long one is cut at its first comma) while the model is still writing the rest, so the dreamer starts talking about 1.5 seconds after you press Enter, or 2 to 3 seconds after you stop speaking.
5. The scene update follows a second or two later and materialises while the dreamer talks; its light pulses with its voice.

### How the dream is drawn

Everything on screen is made of brush strokes: soft, elongated splats, each turned along the surface it paints and streaked with bristles, overlapping so their colours blend like paint. The renderer knows 14 settings (void, forest, meadow, desert, ocean, mountains, cave, city, space, moon, clouds, snow, underwater, and the bedroom the dreamer wakes in) and 40 kinds of things (fairy, dragon, unicorn, castle, spaceship, cheese, portal, crystals, volcano…), each with colour, size, count, placement and motion. Each one is shaped in 3D, then sampled into thousands of strokes. Its hard geometry is never drawn.

- **Appearing and vanishing:** particles stream in from the surrounding mist when a thing appears and scatter back when it goes. When the dreamer changes form, one cloud dissolves while the next gathers in the same place.
- **Haze:** the dream breathes between hazy and clear. In the haze, particles drift loose and shapes soften, and some dust always floats off the edges.
- **Focus:** each particle blurs by its own distance from the point of attention, like a camera lens. The lens follows whatever just appeared.
- **Paintings:** every new thing, every new form of the dreamer and every new place is also painted by an image model (SD-Turbo) in the **imagery** service. A matting model finds the thing in its painting and a depth model (Depth Anything V2) reads how near each part of it is; the brush direction at every point comes from the painting's own contours. The page lays the painting down stroke by stroke in 3D: a loose underpainting first, then small strokes where the picture is busy, each standing as near as the depth says, with the edges coming apart in fragments. The sketch turns into its painting: every painted stroke starts where one of the sketch's strokes is, in its colour and size, and glides to its place in the picture over a few seconds. A painted thing then turns slowly to face you, so its relief shows as the view drifts. A painted place stands round the dreamer like the inside of a bowl, the sky farthest away, and the sky, fog and light take their colours from it. The sketch shows at once; its painting follows a few seconds later.

Some kinds take their shape from the word that named them: a fish labelled dolphin, whale, shark or octopus is drawn as one, at its own size, and a bear or a rabbit gets its own build. A volcano runs with lava, throws embers and smoke, and erupts as it appears. When the storyteller files something as "other", the director reads its label with the same Hebrew and English word lists (plurals and feminine forms included, so "דולפינים" and "דולפינה" are dolphins) and draws it as the kind it names. Anything still outside the vocabulary appears as a slowly turning glow of its colour until its picture arrives.

### Between your words

The dream keeps living while you are quiet, the way a game master keeps a table going:

- **Who comes along.** When the dream moves to a new place, the storyteller lists who comes with you, and so do your words: "the reindeer and I walk away" brings the reindeer, and "we go together" brings whoever the last exchange was about. Trees, houses and other scenery belong to their place. A journey the storyteller paints as a new place counts as one even when it is the same kind of place.
- **The quiet minute.** A few seconds after each answer, the director asks the same model in the background what happens next: the dream's quest, what each being wants, and two to four beats (who does what, to whom). The page acts them out slowly over the next minute: beings approach, circle, follow, play and rest; things glow, grow, stretch, melt and spin; the camera glides to watch each beat and drifts there. When the plan runs out and you are still quiet, the page asks for more, at most every 40 seconds and for ten minutes after your last words. Your words come first: speaking stops the director's minute, and the camera comes back to the dreamer.
- **You lead.** The dreamer answers what you say and do with what it sees, feels and hears, and leans only gently toward the story. It ends on an image, a sound or a feeling, and asks you something only now and then, at most every other answer; while you are quiet the dream drifts calmly and waits.
- **A mystery in every stage.** Each stage holds one small mystery made of its trick and of what is there (a far tower that is a pebble up close, three lanterns and only one warm, a growl in the dark). The director names it as the stage begins and shows it faintly in the corner with three steps: you engage with it, try something, and the story resolves it, any way you find. Then a door of light opens and the dream rushes through it into the next stage. When you have not moved it for a while, the world offers a clue: a being leads the way, the beacon glows toward something.
- **The beacon.** One sign shows the way through every stage, chosen once with the dream's destination: a far golden light, a humming melody, a white bird. It draws the dreamer gently.
- **Suspense.** Each stage has its own tension: calm on arrival, rising as the mystery stirs (a sound coming closer, a shape half seen), a peak just before it resolves, and a release of warmth and joy. The storyteller tells it that way, and the page follows it with the light and the lens.
- **Side characters have their own will.** Now and then one leads the way, goes off on an errand of its own and leaves the dream for a while, or comes back; the player shapes the dream and the storyteller guides it too.
- **A journey in five acts.** After Superliminal, whose chapters are dream layers with a trick of perception each, the whole dream is one journey of about thirteen stages, 45 minutes to two hours, in five acts that each ask one question:
  1. *Who am I?* Induction (knowing nothing; your voice guides), optical (sizes and distances deceive; a thing snaps together only from one place), cubism (the world comes apart into blocks, and the way on is built from the pieces).
  2. *What is real?* Three of doubles, dollhouse (a change of scale), blackout (fears in the dark that turn gentle in the light) and labyrinth (a way that loops until you choose to go through).
  3. *What is in the heart?* Three of tempest (a storm with a calm at its centre), depths (sinking into deep water and learning to breathe), inversion (the world upside down; you let go and fall up) and mirror (meeting your mirror self and befriending it).
  4. *Who guided me?* Whitespace, a white void where the dreamer understands what the dream was about and that the beacon was your voice all along; then retrospect, where the places you made float back as paintings and the dreamer keeps one thing from the dream.
  5. *Coming home.* The gathering, a celebration where everyone you met comes back and lights burst in the sky; then the awakening, in a room at dawn with that keepsake beside the bed, and a postcard of the journey to keep.

  A stage is a state of mind: whatever place you make takes on its look and its trick. Each act opens with its title, faint on the screen. A stage lasts at least three answers; after a few the dream state names where it can go next, and after fourteen the dream moves on by itself, so every dream finds its way home.

### How the dream looks

- **Clarity follows understanding.** The dream starts hazy and comes clear layer by layer. A thing the dreamer has not understood stays loose and blurred and comes clear as it is named and watched; what lies outside the dream's attention melts away. Now and then a lucid moment sharpens everything, or a fog rolls over the mind.
- **Sound, felt more than heard.** Everything is made on the spot, faint and muffled in a long echo: a slow, mysterious chord with distant chimes; a bell when a stage's riddle becomes clear, a softer chime as it moves on, bells ringing up when it resolves and a rising rush through the door of light; and each being in its own voice, from where it is: a lion purrs and now and then roars, a cat purrs, a dog barks, a wolf howls, an owl hoots, birds chirp, fish bubble, a ball bounces or rolls, a fire crackles, people murmur without a single clear word, and the beacon calls with three soft notes. Pictures, stones and houses stay silent (`services/web/static/js/soundscape.js`).
- **Everything moves.** The sea rolls on Gerstner waves, with brush strokes riding the swell, foam on the crests, the glitter path of the sun or moon and spray from breaking crests and rocks. A painted place keeps moving too: its water rolls and glitters, its sky drifts, its leaves sway, and every stroke shimmers like a hand-painted film.
- **A new place on every visit.** Every visit to a place is built from its own seed: another wind and swell, other colours, other rocks or none.
- **Each layer has a look**: blackout's darkness with a pool of light where the dream looks, the white void, doubles' ghosting, the dollhouse's looming scale, retrospect's faded colours and the gold of the waking.

The craft comes from interactive drama, tabletop play and Superliminal ([about the game](https://en.wikipedia.org/wiki/Superliminal)): Façade's drama manager, which picks the next dramatic beat to shape the story's arc ([Mateas and Stern](https://users.soe.ucsc.edu/~michaelm/tenurereview/publications/mateas-tidse2003.pdf)); progress clocks from Blades in the Dark ([rules](https://roll20.net/compendium/BITD/Rules:Progress%20clocks)); a game master's habits of situations over plots and "yes, and" ([game-facilitator skill](https://skills.sh/jwynia/agent-skills/game-facilitator)); characters that plan their own day ([Generative Agents](https://arxiv.org/abs/2304.03442)); and an LLM drama manager kept on track by storylets ([Dramamancer](https://arxiv.org/abs/2601.18785)).

## Run it

You need Docker Desktop (WSL 2 backend), an NVIDIA driver with WSL support, and about 15 GB of free disk for images and models.

On Windows, double-click **start.bat**: it starts Docker Desktop if it is not running yet (after a restart of the computer, say), builds and starts every container, then opens the page once it answers. From a terminal:

```powershell
copy .env.example .env        # optional: every setting has a default
docker compose up -d --build
```

Open **http://localhost**. The first start downloads the models (Gemma 4 E4B ≈ 6.6 GB, Whisper turbo ≈ 1.6 GB, and the BlueTTS bundle ≈ 0.7 GB). Until they are ready, the page lists what is still loading with its progress, and anything you say or type waits and is answered as soon as the storyteller is ready. The dots in the top corner show each service's heartbeat; hover for details such as tokens per second.

After every start, and whenever its model wakes, the storyteller runs one short warm-up turn, exactly like a real one, so your first turn is as quick as the rest. The first start after the Ollama container is created also compiles GPU code, which makes the first ten minutes or so of play slower; the compiled code is kept in the `ollama` volume for every start after that.

Browsers allow the microphone only on `localhost` or over HTTPS, so speak to the dream from the laptop itself; from another device on the network you can still type. Press F2 to see how long each turn took (speech-to-text, storyteller, voice).

### Live code and checking a running game

`docker-compose.override.yml` runs the web, storyteller and voice services straight from this folder and restarts each one when its code changes, so edits apply without rebuilding. Page files apply on the next page reload. Delete the file to run only the code baked into the images.

- **http://localhost/api/status**: every service's heartbeat, as the page sees it.
- **http://localhost/api/debug/recent**: the storyteller's last raw answers, and what the director filled in from the player's own words (see below). A quiet minute that came to nothing shows here too, with the reason.
- **http://localhost/api/debug/log** and **/api/debug/director/log**: the last log lines of the web service and of the storyteller.
- **http://localhost/api/debug/gpu**: video memory, load, clock, temperature and why the clock is held back, plus the processors' load.
- **http://localhost/api/debug/tts?text=...&lang=he**: how long one sentence takes to synthesize.
- **http://localhost/api/debug/director/models** and **/loaded**: the downloaded models with their sizes, and what is in memory now.
- `POST /api/debug/director/turn` with `{"session_id", "text", "model"}` answers one turn with any downloaded model and reports its speed; `POST /api/debug/director/model` with `{"model"}` plays with another model until the next restart (`LLM_MODEL` makes it stick); `/pull` downloads one alongside, `/unload` frees one; `POST /api/debug/director/context` with `{"n": 8192}` tries another context length until the next restart (`LLM_NUM_CTX` makes it stick).

### When the model misses something

A 4B model sometimes answers beautifully and still leaves the scene unchanged. After each turn the director reads the player's own words (Hebrew and English word lists in `services/director/app/lexicon.py`) and fills what the model left out: the place, what the dreamer is, its voice, weather, time of day and the things named. The model's own choices always win; the dream only moves to a new place when the player names one or travels. The voice reads Hebrew by who speaks and who is spoken to ("אני רוצה" is rotze or rotza, "שלך" shelcha or shelach): the director works out the dreamer's gender from its own words ("אני מרגישה") and the player's from theirs ("אני הולכת") or from how the dreamer addresses them, tells the storyteller how to address the player, and sends both with every sentence to the voice. A turn the model fails twice comes back as a short notice, and the story stays unchanged, so the player can simply say it again. Saying the dreamer wakes up in bed ("אתה מתעורר במיטה", "you wake up in your bed") ends the dream. Words said while the dreamer is still answering are kept and answered right after, and if the storyteller restarts in the middle of a turn, the turn waits for it instead of failing.

### A gentle dream

Whatever the player says becomes true, so the dream keeps itself gentle without ever saying so. Swearing, slurs, sexual words and cruelty or gore dissolve before the storyteller hears them: the player's line on screen shows "…" where those words were, and the storyteller lets the dream drift somewhere softer. The same check runs over everything the dreamer says and over the scene, so its words, its name, the things in the dream and the stored story stay clean. Subtler requests (a cruel plan with no listed word in it, say) are handled by the storyteller's own instructions, and an answer that steps out of the dream ("as an AI…") becomes the picture blurring away. A player who speaks of hurting themselves keeps their words; the dream grows warm and the dreamer answers them with care. The word lists (Hebrew and English, with prefixes, stretched letters and look-alike spellings) are in `services/director/app/guard.py`.

Useful commands:

```powershell
docker compose logs -f director voice   # watch the storyteller and the voice load
docker compose ps                       # health of every container
docker compose down                     # stop (models and dreams stay in volumes)
```

### Video memory on the RTX 4070 Laptop (8 GB)

| Part | Runs on | Approx. |
|---|---|---|
| Gemma 4 E4B (Q4) with a 4K context | GPU | 4.7 GB |
| Whisper large-v3-turbo, ivrit.ai, int8 | GPU | 1.5 GB |
| BlueTTS | GPU (`TTS_DEVICE=cpu` moves it to the processor) | about 0.13 GB |
| The 3D dream in the browser | GPU | 0.3 GB |
| The painter (SD-Turbo, depth, matting) | processor, or a second machine's GPU | none (about 6 GB of memory) |

Measured together on the RTX 4070 Laptop: 7.7 of 8.2 GB in use, so there is room for the game but not for another big GPU program next to it. While nobody plays (no dream page open, or nothing said for ten minutes) the storyteller's model leaves the graphics card ten minutes later and frees its 4.7 GB; it comes back within seconds when a dream opens or you speak. `LLM_MODEL=gemma3:4b` in `.env` frees a gigabyte (6.6 GB in use) at the cost of plainer Hebrew and slower answers. If you already run Ollama on Windows, set `OLLAMA_URL=http://host.docker.internal:11434` in `.env` and the container uses it.

The dream page shares the graphics card with the storyteller, so while an answer is being written it draws 30 frames a second, and it keeps a full 60 the rest of the time. After ten minutes with nothing from the player (no movement, typing or speech, and no answer from the dreamer) it goes on at 15 until they come back.

## Settings (`.env`)

| Variable | Default | What it does |
|---|---|---|
| `WEB_PORT` | `80` | Port of the dream page |
| `LLM_MODEL` | `gemma4:e4b` | Any Ollama model tag; it is pulled automatically on first start. `gemma3:4b` is the lighter choice |
| `STT_MODEL` | `ivrit-ai/whisper-large-v3-turbo-ct2` | Speech-to-text model (faster-whisper) |
| `STT_MODEL_EN` | empty | A second model for English, loaded on the first English utterance |
| `VOICE_NEUTRAL` | `noa,ariel` | The dreamer's voice before it has a gender (two voices averaged) |
| `VOICE_FEMALE` / `VOICE_MALE` | `maya` / `daniel` | Voices once the story gives the dreamer a gender |
| `TTS_SPEED` | `0.95` | Speaking pace |
| `TTS_DEVICE` | `cuda` | The voice on the GPU: a Hebrew line in about 0.3 s against 1.3 s on the processor, so the dreamer starts talking about a second sooner. It falls back to the CPU by itself if the GPU runtime cannot start; `cpu` keeps it there. `POST /api/debug/voice/device` with `{"device": "cuda"}` or `"cpu"` switches a running game, to compare |
| `TTS_GPU_MB` | `900` | Video memory the GPU voice may use |
| `LLM_NUM_CTX` | `8192` | The storyteller's context in tokens: its instructions, examples, the dream so far and its answer. Each prompt is shortened to fit (older lines of the conversation go first), so a smaller value still works with less memory of the story; 8192 costs about 60 MB of video memory more than 4096 |
| `LLM_NUM_THREAD` | `0` | Processor threads for the parts of the model that run on the CPU (0: Ollama decides) |
| `LLM_KEEP_ALIVE` | `10m` | How long the storyteller's model stays in the graphics card once nobody plays (`-1`: always) |
| `IMAGERY_DEVICE` | `cpu` | Where the paintings are made on this machine: `cpu` keeps the graphics card for the storyteller and the voices (a thing takes a few seconds, a place a little longer); `cuda` for a card with 3 GB to spare, together with `IMAGERY_TORCH=cu126` (a 5 GB larger image) |
| `IMAGERY_THREADS` | `0` | Processor threads for painting (0: half the processors, less two). Painting runs at a lower priority than everything else |
| `IMAGERY_URL` | `http://imagery:9030` | Set it empty to turn the paintings off (with `IMAGERY_LOCAL=0`, the painter stays idle) |
| `DASK_BIND` | `127.0.0.1` | `0.0.0.0` lets a GPU worker on your network join (only on a network you trust: the scheduler runs whatever its workers are sent) |

Choose the page language at the bottom (Auto, עברית, English). In Auto the dreamer answers in whatever language you speak.

## Paintings

The imagery service paints on the laptop's processor out of the box. The first start downloads about 3 GB of models (SD-Turbo, the tiny autoencoder, Depth Anything V2 Small and the matting model) into the `models` volume and keeps about 6 GB of memory for them. Finished paintings are kept on disk (the last 400), so a thing or a place dreamt before appears at once. `GET /healthz` on the imagery service (or the dots on the page) shows its state and how long the last painting took, stage by stage. SD-Turbo comes under Stability AI's licence (see stability.ai/license before any commercial use); Depth Anything V2 Small and the matting model (u2net) are Apache-2.0, the tiny autoencoder MIT.

### From the second GPU machine (faster)

The imagery service also runs a Dask scheduler. Another GPU machine can join it as a worker; from then on it does the painting, many times faster, and the laptop's processor stays free.

On the laptop, in `.env`:

```
DASK_BIND=0.0.0.0
```

On the second machine, copy the repository and run:

```powershell
cd worker
copy .env.example .env    # set SCHEDULER_HOST (laptop IP) and WORKER_HOST (this machine's IP)
docker compose up -d --build
```

The images dot turns green when the worker joins. Both machines build the same image, so their Dask versions always match. Port 8786 accepts work from anyone who can reach it, so keep it on your home network.

## Try it without a GPU

Scripted stand-ins for the language model, the voice and the picture painter let you run the real page and director anywhere. The stand-in painter only draws simple shapes; it shows how pictures become particles. Set `NO_PICTURES=1` to see the dream without it.

```powershell
pip install -r services/web/requirements.txt -r services/director/requirements.txt python-multipart pillow
python dev/demo.py              # then open http://localhost:8080
```

Say or type “you are a fairy in a dark forest”, “you build a spaceship and fly to the moon”, “there is a block of cheese”, “you eat it and become the god of the world”. `dev/fakes.py` lists more trigger words (dragon, castle, sea, cat, rain, snow…). `python dev/shots.py` drives that story in a headless browser and saves screenshots (first `pip install playwright` and `playwright install chromium`); `python dev/gallery.py` builds every thing and place and reports any errors; `python dev/look.py` starts the demo itself, says your own lines, steps through the dream's layers and prints shader errors.

## Project layout

```
services/
  web/        page server, WebSocket turn pipeline, heartbeat monitor
    static/js/dream/   Three.js dream: renderer, world, settings, things
  director/   game master over Ollama: prompt, JSON schema, story state (+ tests)
  voice/      faster-whisper STT and BlueTTS TTS
  imagery/    the painter: SD-Turbo, matting and depth, packed for the page; Dask for a GPU worker
worker/       compose file for the second GPU machine
dev/          GPU-free demo, fakes and screenshot script
start.bat     Windows: start everything and open the page
docker-compose.override.yml   live code from this folder (see "Live code")
```

Each service has its own tests: `cd services/<director|web|voice|imagery> && pip install -r requirements-dev.txt && pytest` (the imagery tests check the painter's maths and API without the models).

## What changed from the first version

- The dream is drawn live in the browser with Three.js in brush strokes, with each thing and place painted by an image model and stood up in 3D by its depth. The first version generated a video clip on every turn, which was the slow part.
- One language-model call per turn returns both the reply and the scene, as schema-checked JSON, with the story's facts carried between turns. TinyLlama gave way to Gemma 4 E4B, which tells a coherent story in natural Hebrew and English (Gemma 3 4B remains a lighter option).
- Speech is fully local: Whisper fine-tuned for Hebrew by ivrit.ai, and BlueTTS for Hebrew and English voices. The dreamer starts with a neutral voice and takes on a gendered one when the story decides.
- Every service reports a heartbeat; the web service gathers them and shows them on the page, and Docker health checks watch each container.
- Image generation moved to its own service, which paints on the laptop's processor and keeps the Dask route to the second machine.
- The game says plainly what is still loading and keeps the player's words until it is ready, instead of answering in character that it heard nothing. Failed turns never enter the story, and dreams saved with old fallback lines are cleaned when they load.
- Recordings are decoded with PyAV directly: faster-whisper's own decoder breaks on current PyAV releases.
- The dreamer's words stream out of the language model as soon as they are written, and its first sentence is voiced on its own, which halves the wait before it speaks.
- The storyteller is Gemma 4 E4B. On the same seven stories it wrote more natural Hebrew than Gemma 3 4B and answered faster (53 to 64 tokens a second against 30 to 44); Gemma 3 4B stays one line away in `.env`.
- The dreamer starts talking as soon as its first sentence is written, with a long first sentence cut at its first comma: about 2 to 3 seconds after a typed line.
- The model reads its worked examples with the player's language last, an answer in the wrong language is asked again before anyone hears it, Hebrew answers agree with the dreamer's gender, and the model lists only the facts each line adds.
- While an answer is being written, the dream page draws at half rate; at full rate it shared the graphics card so heavily that the storyteller slowed to a crawl after a few turns.
- The dreamer is easier to see: pale colours are drawn a shade greyer so their shape stays readable, animals turn their side to the viewer, small beings (a bird, a fish) are drawn at least 1.2 m big, mist thins out between the viewer and the dreamer, and snow by night is moonlit blue-grey.
- More words are understood: whales, robots, owls, queens and princesses of somewhere, travel phrases ("takes you to", "יוצא החוצה") and places said with ב or ל ("בעננים").
- The dream goes on between your words: a quiet director gives it a quest, gives each being a wish, and plans what happens next, and the page acts it out with moving beings, changing things and a travelling camera.
- Beings follow the story from place to place: the storyteller and your words decide who comes along, and the rest stays behind.
- The page draws at most 60 frames a second, and 30 while any answer is being written or while it waits behind another window, so a fast laptop screen leaves the graphics card to the storyteller. A page left open with the player away for ten minutes draws 15.
- The dream is one journey in five acts and about thirteen stages, after Superliminal, from not knowing where you are to a joyful waking: a mystery in every stage, a beacon that shows the way, a door of light between stages, suspense that rises and is released, a celebration with everyone met, a keepsake and a postcard. You lead, and the dreamer stops ending every answer with a question.
- The sea and the painted places keep moving, every place is new on every visit, and clarity follows the dreamer's attention and understanding.
- The storyteller works in a context of 8192 tokens, and every prompt is fitted to the context, so a long dream keeps its quiet minutes; the logs of the web service and the storyteller are readable from the browser.
- `.claude/skills` holds two project skills, for the living graphics and for the storytelling; `dev/look.py` starts the GPU-free demo, says chosen lines, steps the dream and its layers in headless Chrome and saves pictures, to check shaders and looks.
- The old Google service-account key files are gone from the tree. They are still in git history and on GitHub, so delete that key in the Google Cloud console.
