"""Session state: what the dreamer knows about itself and what the dream contains."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import vocab
from .schema import Direction, TurnOutput

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")

# Places with no weather of their own.
NO_WEATHER = {"space", "moon", "underwater", "cave"}

# Things that belong to a place: when the dream moves somewhere else they stay behind
# unless the storyteller says they come along. Beings and objects come along only when they
# are kept, changed or named (see Session.apply).
SCENERY = {"tree", "flower", "mushroom", "rock", "water", "fireflies", "cloud", "house",
           "castle", "fire", "rainbow", "crystal", "portal", "sun", "moon", "planet", "star",
           "other"}
# Plain backdrop, which the journey's ending does not bring back.
BACKGROUND = {"tree", "flower", "mushroom", "rock", "water", "fireflies", "cloud", "star", "rainbow",
              "sun", "moon", "planet"}
BEINGS = {"fairy", "butterfly", "bird", "fish", "cat", "dog", "wolf", "horse", "dragon", "person", "ghost"}
# Things the dream itself keeps: they go wherever the dreamer goes.
OWN = ("beacon", "keepsake")


def _beacon_kind(sign: str) -> str:
    """How the beacon is drawn: a bird, a star, a lantern, drifting lights for a melody, or a
    glowing orb for a light."""
    t = sign.lower()
    for words, kind in ((("bird", "dove", "owl", "swan", "gull", "crane"), "bird"),
                        (("star",), "star"), (("lantern", "lamp", "candle"), "lantern"),
                        (("butterfly", "moth"), "butterfly"), (("fish", "whale", "dolphin"), "fish"),
                        (("song", "melody", "music", "hum", "bell", "chime", "voice"), "fireflies"),
                        (("flame", "fire", "ember"), "fire")):
        if any(w in t for w in words):
            return kind
    return "orb"


@dataclass
class Thing:
    id: str
    kind: str
    label: str = ""
    color: str = ""
    size: str = "medium"
    count: int = 1
    where: str = "around"
    motion: str = "still"
    born: int = 0          # turn number it appeared on


_QUEST_COMMON = {"find", "quest", "quiet", "the", "a", "an", "of", "for", "to", "and", "help", "reach",
                 "learn", "make", "lost", "hidden", "secret", "ancient", "magic", "small", "little", "great"}


def _same_quest(new: str, old: str) -> bool:
    """The director often says the same quest in new words ("a hidden stone" becomes "find
    the ancient moss stone"): they share a word that matters."""
    words = lambda q: {w for w in re.findall(r"[a-z]{3,}", q.lower()) if w not in _QUEST_COMMON}
    return bool(old) and bool(words(new) & words(old))


def _fact_words(fact: str) -> frozenset[str]:
    """A fact's words: one fact repeats another when all its words are in it."""
    return frozenset(re.sub(r"[^\w\s]", " ", fact.lower()).split())


@dataclass
class Session:
    id: str
    lang: str = "he"
    turn: int = 0
    facts: list[str] = field(default_factory=list)
    voice: str = "neutral"
    player: str = ""                 # how the player speaks of themselves: female, male or unknown
    self_form: str = "wisp"
    self_label: str = ""
    self_color: str = "#d8ecff"
    setting: dict = field(default_factory=lambda: {"kind": "void", "time": "night", "weather": "mist"})
    things: dict[str, dict] = field(default_factory=dict)
    clarity: float = 0.12
    ended: bool = False
    # The quiet director's view of the story (written between turns, see apply_direction).
    quest: str = ""                  # what the dream is about now, in short English
    quest_shown: str = ""            # the same in the player's language, for the screen
    progress: int = 0                # 0 .. vocab.QUEST_STEPS
    fulfilled: str = ""              # a quest just completed, until the storyteller celebrates it
    quests_done: int = 0
    wants: dict[str, str] = field(default_factory=dict)
    hint: str = ""                   # what is quietly happening, for the next answer
    directed: int = -1               # the turn the director last looked at
    # The whole adventure: the dream layer it is in (vocab.ARC), the layers it has been
    # through, where it is quietly heading, and the beings who went their own way.
    layer: str = "induction"
    visited: list[str] = field(default_factory=lambda: ["induction"])
    arc_turn: int = 0                # the turn the dream last went to a new layer
    destination: str = ""
    beacon: str = ""                 # the sign that shows the way through every layer
    departed: dict[str, dict] = field(default_factory=dict)
    ready: bool = False              # this layer's mystery is resolved: the door of light opens
    arrived: bool = False            # the dream has just come into a new layer
    moved_turn: int = 0              # the turn the player last moved the mystery on
    asked: bool = False              # the last answer ended with a question
    said_at: float = 0.0             # when the player last spoke
    met: dict[str, dict] = field(default_factory=dict)       # who and what the player brought
    mentions: dict[str, int] = field(default_factory=dict)   # how often the player named each
    keepsake: dict = field(default_factory=dict)             # what the dreamer keeps from the dream
    history: list[dict] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)

    # ------------------------------------------------------------------ views
    def scene(self) -> dict:
        return {
            "self": {"form": self.self_form, "label": self.self_label, "color": self.self_color},
            "setting": dict(self.setting),
            "things": [dict(t) for t in self.things.values()],
            "clarity": round(self.clarity, 3),
            "turn": self.turn,
            "ended": self.ended,
        }

    def summary(self, director: bool = False) -> str:
        """Compact state description for the prompt (the quiet director's sees a little more)."""
        lines = []
        if self.facts:
            lines.append("What the player has established so far:")
            lines += [f"- {f}" for f in self.facts[-vocab.MAX_FACTS:]]
        else:
            lines.append("Nothing is known yet. You do not know who or what you are.")
        me = self.self_form if self.self_form != "wisp" else "a nameless spark of light"
        lines.append(f"Your current form: {me}" + (f" ({self.self_label})" if self.self_label else "")
                     + f", voice: {self.voice}.")
        s = self.setting
        lines.append(f"Setting: {s['kind']}, {s['time']}, {s['weather']}.")
        if self.things:
            lines.append("Things in the dream now (id: kind, label):")
            for t in self.things.values():
                want = self.wants.get(t["id"])
                lines.append(f"- {t['id']}: {t['kind']}" + (f", {t['label']}" if t["label"] else "")
                             + (f", x{t['count']}" if t["count"] > 1 else "")
                             + (f" (wants {want})" if want else ""))
        else:
            lines.append("Things in the dream now: none.")
        if self.departed:
            lines.append("Gone their own way (they may come back): "
                         + ", ".join(d["label"] or d["kind"] for d in list(self.departed.values())[-4:]) + ".")
        act = vocab.ACT_OF.get(self.layer, 0)
        stay = self.turn - self.arc_turn
        lines.append(f"The dream's layer: {self.layer} (act {act + 1} of {len(vocab.ACTS)}, "
                     f"{vocab.ACTS[act]['name']}?), for {stay} answer{'' if stay == 1 else 's'} now. "
                     f"{vocab.ARC_WORDS[self.layer]}")
        if self.arrived:
            lines.append("You have just come through a door of light into this layer: show what is new and strange here.")
        onward = " or ".join(self.onward())
        late = self.layer in ("whitespace", "retrospect", "gathering", "awakening")
        if self.ready and onward:
            lines.append(f"This layer's mystery is resolved: the way on to {onward} is opening.")
        elif onward and stay >= vocab.LAYER_LONG:
            lines.append("The dream has stayed in this layer a long while: let what the player does next resolve its mystery.")
        elif onward and stay >= vocab.LAYER_PACE:
            lines.append(f"The dream can go on to {onward} once {vocab.ARC_READY[self.layer]}.")
        if self.beacon and not late:
            lines.append(f"The beacon, {self.beacon}, shows the way through every layer: the dreamer is drawn to it, never pushed.")
        if self.destination and not late:
            lines.append(f"It is slowly heading for: {self.destination}. Let it show only in signs and hints.")
        elif self.destination:
            lines.append(f"What it was about all along: {self.destination}.")
        if late and self.beacon:
            lines.append(f"The beacon you followed, {self.beacon}, was the player's voice guiding you all along.")
        if self.layer == "gathering" and self.met:
            lines.append("Everyone you met comes back to celebrate: "
                         + ", ".join(m["label"] or m["kind"] for m in list(self.met.values())[-10:])
                         + ". Greet and thank each of them; play, laugh and light up the sky.")
        if self.keepsake and self.layer in ("retrospect", "gathering", "awakening"):
            lines.append(f"You keep one thing from the dream: {self.keepsake['label']}.")
        if self.layer == "awakening":
            lines.append("Wake up in your room at dawn with the keepsake beside you, thank the voice that brought "
                         "you home, close the dream warmly within a few answers, then set ending to true.")
        if self.fulfilled:
            lines.append(f"This layer's mystery is resolved: {self.fulfilled}. Celebrate it: a door of light opens toward the beacon.")
        elif self.quest:
            lines.append(f"This layer's mystery: {self.quest} ({self.progress} of {vocab.QUEST_STEPS}).")
        lines.append(f"Tension now: {self.tension()}.")
        if self.hint:
            lines.append(f"Meanwhile: {self.hint}")
        if director:
            if self.said_at and time.time() - self.said_at >= vocab.QUIET_AFTER_S:
                lines.append("The player has been quiet for a while: the dream drifts calmly and waits. Nothing urgent.")
            elif self.quest and self.turn - max(self.arc_turn, self.moved_turn) >= 3:
                lines.append("The player has not moved the mystery for a while: let the world offer a clue "
                             "(a being leads the way, the beacon glows toward something, a thing reveals itself).")
        elif self.asked:
            lines.append("Your last answer ended with a question: end this one on an image, a sound or a feeling.")
        return "\n".join(lines)

    def tension(self) -> str:
        """How the layer's story stands: calm on arrival and while the player rests, rising as
        the mystery stirs, peak just before it resolves, release once it has."""
        if self.fulfilled or self.ready:
            return "release"
        if self.said_at and time.time() - self.said_at >= vocab.QUIET_AFTER_S:
            return "calm"
        if self.quest and self.progress >= vocab.QUEST_STEPS - 1:
            return "peak"
        if self.turn - self.arc_turn >= 2 or self.progress >= 1:
            return "rising"
        return "calm"

    def now_line(self) -> str:
        """One plain sentence of where and what the dreamer is right now."""
        me = self.self_form if self.self_form != "wisp" else "nameless spark of light"
        if self.self_label:
            me = self.self_label
        a = "an" if me[:1].lower() in "aeiou" else "a"
        kind = self.setting["kind"]
        where = {"void": "in a dark mist", "moon": "on the moon", "space": "in space",
                 "clouds": "above the clouds", "underwater": "under the water",
                 "snow": "in a snowy land", "mountains": "in the mountains",
                 "city": "in a city"}.get(kind, f"in a {kind}")
        return f"You are {a} {me} {where}, at {self.setting['time']}."

    # ------------------------------------------------------------------ updates
    def apply_direction(self, d: Direction) -> dict:
        """What the quiet director decided between turns. Each layer holds one mystery; when the
        player's own way through resolves it, a door of light opens to the next layer (and the
        dream moves on by itself when a layer has lasted long). The destination and the beacon
        are chosen once."""
        added: list[str] = []
        removed: list[str] = []
        if not self.destination and d.destination:
            self.destination = d.destination
        if not self.beacon and d.beacon:
            self.beacon = d.beacon
        if self.beacon and self.layer != "awakening" and "beacon" not in self.things:
            self.things["beacon"] = self._beacon_thing()
            added.append("beacon")
        # The layer's mystery: one, named once, and only moving forward.
        if not self.quest and not self.ready and d.quest not in ("same", ""):
            self.quest, self.progress, self.moved_turn = d.quest, 0, self.turn
        elif self.quest and d.quest not in ("same", "") and _same_quest(d.quest, self.quest):
            self.quest = d.quest                       # the same mystery, said more precisely
        if self.quest:
            # on screen in the player's language: the model's words for it when they are in that
            # language, otherwise the mystery itself
            he = bool(re.search(r"[\u0590-\u05ff]", d.shown))
            if self.lang == "he" and he:
                self.quest_shown = d.shown
            elif not self.quest_shown or self.lang != "he":
                self.quest_shown = self.quest
        done = False
        if self.layer == "induction" and self.quest and self.self_form != "wisp" and self.setting["kind"] != "void":
            # the dreamer knows what it is and where: the induction is done
            self.progress, d.progress = max(self.progress, vocab.QUEST_STEPS - 1), vocab.QUEST_STEPS
        if d.progress is not None and self.quest:
            progress = max(self.progress, min(vocab.QUEST_STEPS, d.progress, self.progress + 2))
            if progress > self.progress:
                self.moved_turn = self.turn
            self.progress = progress
            if self.progress >= vocab.QUEST_STEPS:
                self.fulfilled, done, self.ready = self.quest, True, True
                self.quests_done += 1
                self.quest, self.quest_shown, self.progress = "", "", 0
        self.wants.update({k: v for k, v in d.wants.items() if k in self.things})
        self.hint = d.hint
        # The way on.
        stay, onward, go = self.turn - self.arc_turn, self.onward(), ""
        if onward and stay >= vocab.LAYER_MIN and (
                self.ready or (d.stage in onward and stay >= vocab.LAYER_PACE) or stay >= vocab.LAYER_MAX):
            go = d.stage if d.stage in onward else onward[zlib.crc32(f"{self.id}{len(self.visited)}".encode()) % len(onward)]
        if go:
            a, r = self._enter(go)
            added += [t for t in a if t not in added]
            removed += r
        # A side character may go its own way: it walks off, and the dream remembers it.
        left = []
        for b in d.next:
            t = self.things.get(b["who"])
            if b["does"] == "leave" and t and b["who"] not in left and b["who"] not in OWN:
                self.departed[b["who"]] = {"label": t.get("label", ""), "kind": t.get("kind", "")}
                del self.things[b["who"]]
                self.wants.pop(b["who"], None)
                left.append(b["who"])
        self.directed = self.turn
        self.updated = time.time()
        out = {"quest": self.quest, "shown": self.quest_shown, "progress": self.progress,
               "steps": vocab.QUEST_STEPS, "fulfilled": done, "next": d.next, "wants": dict(self.wants),
               "stage": self.layer, "act": vocab.ACT_OF.get(self.layer, 0), "passage": bool(go),
               "tension": self.tension(), "left": left}
        if added or removed:
            out.update(scene=self.scene(), added=added, removed=removed)
        return out

    def _enter(self, stage: str) -> tuple[list[str], list[str]]:
        """Through the door of light into the next layer. The last acts bring their own scenes:
        the walk back chooses a keepsake, the celebration brings everyone back, and the waking
        is a room at dawn with the keepsake beside the dreamer."""
        self.layer, self.arc_turn, self.moved_turn = stage, self.turn, self.turn
        self.visited.append(stage)
        self.ready, self.arrived, self.hint = False, True, ""
        self.quest, self.quest_shown, self.progress = "", "", 0
        added, removed = [], []
        if stage in ("retrospect", "gathering", "awakening") and not self.keepsake:
            self.keepsake = self._choose_keepsake()
        if stage == "gathering":
            for tid, m in list(self.met.items())[-10:]:
                if tid in self.things or len(self.things) >= vocab.MAX_THINGS:
                    continue
                self.things[tid] = asdict(Thing(id=tid, kind=m["kind"], label=m["label"], color=m["color"],
                                                where="around",
                                                motion=vocab.DEFAULT_MOTION.get(m["kind"], "float"),
                                                born=self.turn))
                self.departed.pop(tid, None)
                added.append(tid)
        if stage == "awakening":
            removed = list(self.things)
            self.things, self.wants = {}, {}
            self.setting = {"kind": "bedroom", "time": "dawn", "weather": "clear"}
            if self.keepsake:
                self.things["keepsake"] = asdict(Thing(
                    id="keepsake", kind=self.keepsake["kind"], label=self.keepsake["label"],
                    color=self.keepsake.get("color", ""), size="small", where="near", born=self.turn))
                added.append("keepsake")
        return added, removed

    def _beacon_thing(self) -> dict:
        kind = _beacon_kind(self.beacon)
        return asdict(Thing(id="beacon", kind=kind, label=self.beacon, color="gold", size="small",
                            count=12 if kind == "fireflies" else 1, where="far",
                            motion="fly" if kind == "bird" else "pulse", born=self.turn))

    def _choose_keepsake(self) -> dict:
        """The thing the player named most, an object if there is one; a being becomes a small
        carved figure of itself."""
        order = list(self.met)
        pool = [t for t in order if self.met[t]["kind"] not in BEINGS] or order
        if not pool:
            return {}
        tid = max(pool, key=lambda t: (self.mentions.get(t, 0), -order.index(t)))
        m = self.met[tid]
        label = m["label"] or m["kind"]
        if m["kind"] in BEINGS:
            return {"kind": "other", "label": f"a small carved figure of the {label}", "color": m.get("color", "")}
        return {"kind": m["kind"], "label": f"the {label} from the dream", "color": m.get("color", "")}

    def note_named(self, ids) -> None:
        """The player named these: the one named most becomes the keepsake."""
        for tid in ids:
            self.mentions[tid] = self.mentions.get(tid, 0) + 1

    def onward(self) -> list[str]:
        """The layers the dream may go on to from here, now."""
        return [v for v in vocab.ARC if v != self.layer and self._may_go(v)]

    def _may_go(self, layer: str) -> bool:
        """Where the dream may go from its layer: within an act, its next stage (in order, or
        any not yet played); once the act has played its stages, into the next act."""
        if layer not in vocab.ARC or layer in self.visited:
            return False
        here = vocab.ACT_OF.get(self.layer, 0)
        act, played = vocab.ACTS[here], [v for v in self.visited if vocab.ACT_OF.get(v) == here]
        if len(played) < act["play"]:
            if vocab.ACT_OF[layer] != here:
                return False
            return layer == act["stages"][len(played)] if act["ordered"] else True
        if here + 1 >= len(vocab.ACTS) or vocab.ACT_OF[layer] != here + 1:
            return False
        nxt = vocab.ACTS[here + 1]
        return layer == nxt["stages"][0] if nxt["ordered"] else True

    def remember(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text, "turn": self.turn})
        self.history = self.history[-40:]

    def forget_replies(self, replies: set[str]) -> bool:
        """Drop every exchange that ended in one of these replies (old fallback lines),
        so the model never learns to keep repeating them."""
        kept: list[dict] = []
        changed = False
        for h in self.history:
            if h["role"] == "assistant" and h["text"] in replies:
                changed = True
                if kept and kept[-1]["role"] == "user":
                    kept.pop()
                continue
            kept.append(h)
        if changed:
            self.history = kept
        return changed

    def apply(self, out: TurnOutput, mentioned: set[str] = frozenset(), moved: bool = False) -> dict:
        """Apply one LLM turn. Returns what changed, for the renderer. `mentioned` holds the
        ids of things the player's words or the reply named (they come along to a new place);
        `moved`: the player went somewhere new that keeps the kind of place (another forest)."""
        self.turn += 1
        self.said_at = time.time()
        self.asked = out.reply.rstrip().rstrip('"\u201d\u05f4').endswith(("?", "\u061f"))
        if self.fulfilled:              # the storyteller has had its turn to celebrate it
            self.fulfilled = ""
        added, changed, removed = [], [], []
        effect = out.effect

        for f in out.facts:
            new = _fact_words(f)
            if not new or any(new <= _fact_words(x) for x in self.facts):
                continue                    # already known, perhaps in more detail
            # a fact that says more replaces the one it extends ("I am a witch" -> "... young witch")
            self.facts = [x for x in self.facts if not _fact_words(x) <= new]
            self.facts.append(f)
        self.facts = self.facts[-vocab.MAX_FACTS:]

        if out.voice != "same":
            self.voice = out.voice

        if out.self_form != "same" and out.self_form != self.self_form:
            self.self_form = out.self_form
            # A new form starts from its own look: the wisp's pale glow or an old label
            # ("a fairy with silver wings") must not carry over to a dragon.
            self.self_label, self.self_color = "", ""
            if effect == "none":
                effect = "sparkle"
        if out.self_label:
            self.self_label = out.self_label
        if out.self_color:
            self.self_color = out.self_color

        new_kind = out.setting_kind
        travelled = new_kind != "same" and new_kind != self.setting["kind"]
        if travelled or moved:
            # A new place: what the storyteller keeps, changes or brings again comes along,
            # and so do the beings the words name; the rest stays behind in the old place.
            # Scenery (trees, houses, the sun) belongs to its place unless it is kept.
            told = set(out.keep) | {a.id for a in out.add}
            along = told | {c.id for c in out.change} | set(mentioned)
            for tid in list(self.things):
                t = self.things[tid]
                if tid in OWN or tid in (told if t["kind"] in SCENERY else along):
                    continue
                del self.things[tid]
                removed.append(tid)
            self.hint = ""
            if effect == "none":
                effect = "warp"
        if travelled:
            self.setting["kind"] = new_kind
            # Rain and snow stay behind on the moon, in space, under water and in caves.
            if out.setting_weather == "same" and new_kind in NO_WEATHER:
                self.setting["weather"] = "clear"
        if out.setting_time != "same":
            self.setting["time"] = out.setting_time
        if out.setting_weather != "same":
            self.setting["weather"] = out.setting_weather

        for rid in out.remove:
            if rid in self.things:
                del self.things[rid]
                removed.append(rid)

        for spec in out.add:
            tid = spec.id
            self.departed.pop(tid, None)          # a being that went its own way is back
            existing = self.things.get(tid)
            if existing and existing["kind"] != spec.kind:
                n = 2
                while f"{tid}-{n}" in self.things:
                    n += 1
                tid = f"{tid}-{n}"
                existing = None
            data = asdict(Thing(id=tid, kind=spec.kind, label=spec.label, color=spec.color,
                                size=spec.size, count=spec.count, where=spec.where,
                                motion=spec.motion, born=self.turn))
            if existing:
                data["born"] = existing["born"]
                self.things[tid] = data
                changed.append(tid)
            else:
                self.things[tid] = data
                added.append(tid)
            if spec.kind not in BACKGROUND and tid not in OWN:
                self.met[tid] = {"label": spec.label, "kind": spec.kind, "color": spec.color}

        for ch in out.change:
            t = self.things.get(ch.id)
            if not t:
                continue
            if ch.color:
                t["color"] = ch.color
            for key in ("size", "where", "motion"):
                val = getattr(ch, key)
                if val != "same":
                    t[key] = val
            if ch.id not in added:
                changed.append(ch.id)

        self.wants = {k: v for k, v in self.wants.items() if k in self.things}
        # The dream forgets its oldest things.
        if len(self.things) > vocab.MAX_THINGS:
            old = sorted((t for t in self.things.values() if t["id"] not in added and t["id"] not in OWN),
                         key=lambda t: t["born"])
            for t in old[: len(self.things) - vocab.MAX_THINGS]:
                del self.things[t["id"]]
                removed.append(t["id"])

        base = min(0.8, 0.12 + 0.06 * self.turn)
        self.clarity = base if out.clarity is None else 0.5 * base + 0.5 * out.clarity
        self.arrived = False            # the storyteller has shown the new layer
        if out.ending:
            self.ended = True
            if effect == "none":
                effect = "ascend"
        self.updated = time.time()
        return {"added": added, "changed": sorted(set(changed)), "removed": removed,
                "effect": effect}


class SessionStore:
    """Sessions live in memory and are mirrored to JSON files so a dream survives restarts."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._mem: dict[str, Session] = {}
        self._lock = threading.Lock()

    def _path(self, sid: str) -> Path:
        return self.root / f"{sid}.json"

    def get(self, sid: str) -> Session | None:
        if not SESSION_ID_RE.fullmatch(sid or ""):
            return None
        with self._lock:
            if sid in self._mem:
                return self._mem[sid]
            p = self._path(sid)
            if p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    sess = Session(**{k: v for k, v in data.items() if k in Session.__dataclass_fields__})
                    self._mem[sid] = sess
                    return sess
                except (OSError, ValueError, TypeError):
                    return None
        return None

    def create(self, sid: str, lang: str) -> Session:
        if not SESSION_ID_RE.fullmatch(sid or ""):
            raise ValueError("bad session id")
        sess = Session(id=sid, lang=lang)
        with self._lock:
            self._mem[sid] = sess
        self.save(sess)
        return sess

    def save(self, sess: Session) -> None:
        tmp = self._path(sess.id).with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(sess), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._path(sess.id))

    def count(self) -> int:
        return len(self._mem)

    @staticmethod
    def blank_summary() -> str:
        return Session(id="warmup").summary()
