"""The dream's visual vocabulary.

The LLM never writes graphics code. It picks from these words, and the browser
renderer (services/web/static/js/dream/) has a builder for every one of them.
Anything outside the list becomes kind "other" with a free-text label.
"""

SETTINGS = [
    "void",        # black mist: the start of every dream
    "bedroom",     # a room at dawn: where the dreamer wakes
    "forest",
    "meadow",
    "desert",
    "ocean",
    "mountains",
    "cave",
    "city",
    "space",
    "moon",        # standing on the moon's surface
    "clouds",      # above the clouds
    "snow",
    "underwater",
]

TIMES = ["night", "dawn", "day", "dusk"]
WEATHER = ["clear", "mist", "rain", "snow", "storm"]

# kind -> one-line hint for the prompt
THINGS = {
    "fairy": "small glowing winged fairy",
    "butterfly": "butterflies",
    "fireflies": "swarm of tiny lights",
    "bird": "birds",
    "fish": "fish",
    "cat": "cat",
    "dog": "dog",
    "wolf": "wolf or fox",
    "horse": "horse, deer or unicorn",
    "dragon": "dragon or big serpent",
    "person": "a human figure",
    "ghost": "spirit or ghost",
    "tree": "trees",
    "flower": "flowers",
    "mushroom": "mushrooms",
    "rock": "rocks or stones",
    "crystal": "crystals",
    "cloud": "clouds",
    "fire": "fire or campfire",
    "water": "pond, lake or river",
    "moon": "a moon in the sky",
    "sun": "a sun",
    "planet": "a planet (Earth, Saturn...)",
    "star": "stars or a shooting star",
    "rainbow": "rainbow",
    "house": "house or hut",
    "castle": "castle or tower",
    "portal": "door, gate or portal",
    "spaceship": "spaceship or rocket",
    "boat": "boat or ship",
    "lantern": "lantern or lamp",
    "cheese": "a block of cheese",
    "food": "fruit, cake or other food",
    "gem": "gem, treasure or coin",
    "crown": "crown",
    "key": "key",
    "book": "book or scroll",
    "sword": "sword or wand",
    "orb": "magic orb or ball of light",
    "volcano": "volcano, lava or an eruption",
    "other": "anything else (describe it in label)",
}

THING_KINDS = list(THINGS.keys())

# What the dreamer itself looks like. "wisp" = a nameless spark of light.
SELF_FORMS = ["wisp"] + [k for k in THING_KINDS if k not in ("fireflies", "rain")]

SIZES = {"tiny": 0.35, "small": 0.65, "medium": 1.0, "large": 1.9, "huge": 4.0}
WHERE = ["center", "near", "far", "left", "right", "above", "ground", "around", "sky"]
MOTIONS = ["still", "float", "drift", "orbit", "buzz", "fly", "swim", "walk", "spin", "pulse"]
EFFECTS = ["none", "sparkle", "flash", "ripple", "warp", "ascend", "darken", "bloom"]

# What the dream does by itself between the player's words, slowly (the page acts it out):
# beings meet, follow, play and rest; objects change shape and light.
ACTIONS = ["approach", "circle", "follow", "flee", "wander", "rest", "play", "look", "rise", "sink",
           "return", "lead", "leave", "reveal", "grow", "shrink", "stretch", "melt", "spin", "glow", "dim"]

# The whole adventure, in five acts that each ask one question. A stage is a state of mind
# with its own trick of perception, after Superliminal's chapters: whatever place the player
# makes takes on the stage's look (page) and trick (prompt). An act plays `play` of its
# stages, in their order when `ordered`, otherwise in the order that fits the story. About
# thirteen stages of five to eight minutes make a journey of 45 minutes to two hours.
ACTS = [
    {"name": "who am I", "stages": ["induction", "optical", "cubism"], "play": 3, "ordered": True},
    {"name": "what is real", "stages": ["doubles", "dollhouse", "blackout", "labyrinth"], "play": 3,
     "ordered": False},
    {"name": "what is in the heart", "stages": ["tempest", "depths", "inversion", "mirror"], "play": 3,
     "ordered": False},
    {"name": "who guided me", "stages": ["whitespace", "retrospect"], "play": 2, "ordered": True},
    {"name": "coming home", "stages": ["gathering", "awakening"], "play": 2, "ordered": True},
]
ARC = [s for act in ACTS for s in act["stages"]]
ACT_OF = {s: i for i, act in enumerate(ACTS) for s in act["stages"]}
TRIALS = tuple(ACTS[1]["stages"])
# Each stage's trick, as the storyteller and the director read it.
ARC_WORDS = {
    "induction": "You have just woken inside the dream and know nothing: not where you are, nor why. The player's voice, from outside the dream, is your guide.",
    "optical": "Things are not what they seem: size and distance trick the eye, a far tower may be a pebble up close, scattered shapes form a picture only from the right place. Seeing differently is how to go on.",
    "cubism": "The world comes apart into blocks and simple shapes: floating cubes, stairs that lead nowhere, pieces of the place hanging in the air. The way on is built from the pieces.",
    "doubles": "Things multiply: doubles and copies appear, and you must find which one is true, or learn that more than one can be.",
    "dollhouse": "Scale shifts: you grow or shrink, houses become rooms and rooms become worlds.",
    "blackout": "Darkness falls: the mind fills the unknown with fears, and each one, seen in the light, turns out gentle or harmless.",
    "labyrinth": "The way loops: the same place keeps coming back until you choose to go on, through it and not around.",
    "tempest": "A storm of feeling: wind, rain and thunder that answer how the dreamer feels. At its centre lies a calm, and the way through is to find it.",
    "depths": "Sinking into deep, dim water where everything slows and glows faintly. The dreamer learns that it can breathe here, and the deep turns friendly.",
    "inversion": "The world turns upside down: the sky lies below, things fall upward, rivers run into the clouds. Letting go and falling up is the way on.",
    "mirror": "A mirror world: everything has its reflection, and the dreamer meets its own mirror self, a little different from itself. Befriending it makes the dreamer whole.",
    "whitespace": "An endless white void, fragments of earlier places drifting in it. Here you understand what the dream has been about, and that the beacon you followed was the voice that guided you all along.",
    "retrospect": "Earlier places come back as paintings, changed and smaller; seen again, they mean something new. You look back on the journey and keep one thing from it.",
    "gathering": "A celebration: everyone met on the journey comes back, the world glows gold and rose, and lights burst in the sky. Joy, thanks and play.",
    "awakening": "Dawn and catharsis: you wake in a real room, warm and safe, with a keepsake from the dream beside you, and thank the voice that brought you home.",
}
# When a stage's story is done and the dream may go on.
ARC_READY = {
    "induction": "the dreamer knows what it is and where it is",
    "optical": "a trick of size, distance or angle has been seen through",
    "cubism": "the way on has been built from the pieces",
    "doubles": "the true one among the doubles has been found, or all of them welcomed",
    "dollhouse": "the dreamer has been both small and big and is at home in either",
    "blackout": "a fear in the dark has turned gentle in the light",
    "labyrinth": "the dreamer has chosen to go on, through the loop",
    "tempest": "the calm at the storm's centre has been found",
    "depths": "the dreamer breathes in the deep and is at ease there",
    "inversion": "the dreamer has let go and fallen upward",
    "mirror": "the dreamer and its mirror self have become friends",
    "whitespace": "the dreamer has understood what the dream is about and who guided it",
    "retrospect": "the earlier places have been seen again and a keepsake chosen",
    "gathering": "everyone has been greeted and thanked",
    "awakening": "the dream has closed warmly",
}
# One small mystery per stage, made of its trick and what is there; these are examples for the
# director, which makes its own from the story.
ARC_MYSTERY = {
    "induction": "a voice in the dark and a faint far light: becoming someone, somewhere",
    "optical": "a far tower that is a pebble up close: finding the place it looks whole from",
    "cubism": "a bridge in floating pieces: building the way across",
    "doubles": "three lanterns alike and only one of them warm: finding the true one",
    "dollhouse": "a door far too small: shrinking to pass through, or growing to lift the roof",
    "blackout": "a growl in the dark: bringing light, and finding a small friendly creature",
    "labyrinth": "the same tree again and again: choosing to walk through it",
    "tempest": "thunder that answers fear: finding the calm at the storm's centre",
    "depths": "sinking slowly: learning to breathe the water",
    "inversion": "the sky beneath your feet: letting go and falling up",
    "mirror": "a reflection that moves on its own: making friends with it",
    "whitespace": "fragments drifting in white: understanding what they were all about",
    "retrospect": "the earlier places, small as paintings: choosing one keepsake",
    "gathering": "everyone you met, coming back: greeting and thanking each",
    "awakening": "a room at dawn: waking, and saying goodbye to the dream",
}
QUEST_STEPS = 3          # a stage's mystery: engaged, tried, resolved
# The pace through the stages, in answers: at least LAYER_MIN in each; after LAYER_PACE the
# dream state names where it can go on, after LAYER_LONG it asks for the move, and after
# LAYER_MAX the dream moves on by itself.
LAYER_MIN, LAYER_PACE, LAYER_LONG, LAYER_MAX = 3, 4, 9, 14
QUIET_AFTER_S = 120      # the player has been quiet this long: the dream drifts calmly and waits
VOICES = ["neutral", "female", "male"]

# Sensible defaults when the model leaves something vague.
DEFAULT_MOTION = {
    "fairy": "buzz", "butterfly": "buzz", "fireflies": "drift", "bird": "fly", "fish": "swim",
    "cat": "walk", "dog": "walk", "wolf": "walk", "horse": "walk", "dragon": "fly",
    "person": "still", "ghost": "float", "cloud": "drift", "spaceship": "float",
    "boat": "float", "star": "pulse", "orb": "float", "lantern": "float", "crystal": "pulse",
    "gem": "spin", "crown": "spin", "key": "spin", "book": "float", "sword": "float",
    "cheese": "float", "food": "float", "planet": "spin", "portal": "pulse",
}
DEFAULT_WHERE = {
    "moon": "sky", "sun": "sky", "planet": "sky", "star": "sky", "rainbow": "sky",
    "cloud": "sky", "bird": "sky", "dragon": "sky", "tree": "around", "flower": "ground",
    "mushroom": "ground", "rock": "ground", "water": "ground", "house": "far", "castle": "far",
    "fireflies": "around", "fire": "near", "portal": "far", "volcano": "far",
}
MAX_COUNT = {"fireflies": 60, "tree": 40, "flower": 40, "star": 40, "mushroom": 24, "rock": 16,
             "butterfly": 12, "bird": 12, "fish": 16, "crystal": 12, "cloud": 10, "volcano": 2}
DEFAULT_MAX_COUNT = 6

MAX_THINGS = 16          # the dream "forgets" its oldest things beyond this
MAX_FACTS = 30
