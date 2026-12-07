"""The dream's visual vocabulary.

The LLM never writes graphics code. It picks from these words, and the browser
renderer (services/web/static/js/dream/) has a builder for every one of them.
Anything outside the list becomes kind "other" with a free-text label.
"""

SETTINGS = [
    "void",        # black mist: the start of every dream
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

# The whole adventure: layers of a dream, after Superliminal's chapters, each a state of mind
# with its own trick of perception. They are not maps: whatever place the player makes takes
# on the layer's look and tricks. Descent (induction, optical), two or three trials chosen
# to fit the story, the void, and the return to waking. No turn or time limit: the director
# moves on one layer at a time, only when the story has truly got there.
ARC = ["induction", "optical", "doubles", "dollhouse", "blackout", "labyrinth", "whitespace", "retrospect", "awakening"]
TRIALS = ("doubles", "dollhouse", "blackout", "labyrinth")
ARC_WORDS = {
    "induction": "You have just woken inside the dream and know nothing: not where you are, nor why. The player's voice, from outside the dream, is your guide.",
    "optical": "Things are not what they seem: size and distance trick the eye, a far mountain may be a pebble up close, scattered shapes form a picture only from the right angle. Seeing differently is how to go on.",
    "doubles": "Things multiply: doubles and copies appear, and you must find which one is true, or learn that more than one can be.",
    "dollhouse": "Scale shifts: you grow or shrink, houses become rooms and rooms become worlds.",
    "blackout": "Darkness falls: the mind fills the unknown with fears, and each one, seen in the light, turns out gentle or harmless.",
    "labyrinth": "The way loops: the same place keeps coming back until you choose to go on, through it and not around.",
    "whitespace": "An endless white void, fragments of earlier places drifting in it. Here you understand what the dream has been about.",
    "retrospect": "Earlier places come back, changed and smaller; seen again, they mean something new. You look back on the journey.",
    "awakening": "Dawn and catharsis: warmth, reunion and peace. You are waking, happily.",
}
# When the story has got through a layer and the dream may go on.
ARC_READY = {
    "induction": "the dreamer knows what it is and where it is",
    "optical": "a trick of size, distance or angle has been seen through",
    "doubles": "the true one among the doubles has been found, or all of them welcomed",
    "dollhouse": "the dreamer has been both small and big and is at home in either",
    "blackout": "a fear in the dark has turned gentle in the light",
    "labyrinth": "the dreamer has chosen to go on, through the loop",
    "whitespace": "the dreamer has understood what the dream is about",
    "retrospect": "the earlier places have been seen again with new eyes",
    "awakening": "the dream has closed warmly",
}
QUEST_STEPS = 6          # a quest's progress runs from 0 to this
# The dream's pace through its layers, in answers: after LAYER_PACE the dream state names where
# it can go on, after LAYER_LONG it asks for the move, after LAYER_MAX the dream moves by itself.
LAYER_PACE, LAYER_LONG, LAYER_MAX = 3, 8, 12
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
