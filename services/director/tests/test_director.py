import json
import os
import tempfile

import jsonschema
import pytest

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="dreams-")

from fastapi.testclient import TestClient  # noqa: E402

from app import main, prompt, vocab  # noqa: E402
from app.schema import parse_turn, turn_schema  # noqa: E402
from app.story import SessionStore  # noqa: E402

FAIRY = json.loads(prompt.EXAMPLES[1][1])
MOON = json.loads(prompt.EXAMPLES[2][1])


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def __call__(self, messages, schema, max_tokens=420, temperature=None, model=None):
        """Streams the next answer in small pieces, like Ollama does."""
        self.calls.append(messages)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        text = json.dumps(item, ensure_ascii=False)
        for i in range(0, len(text), 7):
            yield text[i:i + 7]


@pytest.fixture
def client(monkeypatch):
    async def no_prepare(*args, **kwargs):
        return None
    monkeypatch.setattr(main.llm, "prepare", no_prepare)
    monkeypatch.setattr(main.llm, "watch", no_prepare)
    main.llm.state = "ready"
    with TestClient(main.app) as c:
        yield c


def test_examples_match_schema():
    for pictures in (True, False):
        schema = turn_schema(pictures)
        for _, out in prompt.examples(pictures):
            jsonschema.validate(json.loads(out), schema)
    schema = turn_schema()
    for _, out in prompt.EXAMPLES:
        jsonschema.validate(json.loads(out), schema)


def test_parse_turn_survives_garbage():
    out = parse_turn({"reply": 5, "add": [{"kind": "unicornz", "count": 999}, "x"],
                      "setting": {"kind": "mars"}, "clarity": "high", "remove": [None, "A B"]})
    assert out.reply == ""
    assert out.add[0].kind == "other" and out.add[0].count <= 6
    assert out.setting_kind == "same"
    assert out.clarity is None
    assert out.remove == ["a-b"]


def test_story_flow(client, monkeypatch):
    fake = FakeLLM([FAIRY, MOON])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    sid = "test-session-1"
    r = client.post("/session", json={"session_id": sid, "lang": "he"}).json()
    assert r["resumed"] is False and r["reply"] in prompt.OPENINGS["he"]
    assert r["scene"]["setting"]["kind"] == "void"

    r = client.post("/turn", json={"session_id": sid, "text": "את פיה, ואת נמצאת ביער חשוך"}).json()
    assert r["lang"] == "he" and r["voice"] == "female"
    assert r["scene"]["self"]["form"] == "fairy"
    assert r["scene"]["setting"]["kind"] == "forest"
    assert set(r["added"]) == {"tall-trees", "fireflies"}
    assert r["effect"] == "sparkle"

    r = client.post("/turn", json={"session_id": sid,
                                   "text": "You build a spaceship and fly to the moon"}).json()
    kinds = {t["kind"] for t in r["scene"]["things"]}
    assert r["lang"] == "en"
    assert r["scene"]["setting"]["kind"] == "moon"
    assert "tree" not in kinds and "spaceship" in kinds and "planet" in kinds
    assert set(r["removed"]) == {"tall-trees", "fireflies"}
    assert r["effect"] == "warp"
    assert r["scene"]["self"]["form"] == "fairy"      # the dreamer travels along

    # the prompt carries the state and keeps a cacheable prefix: the same system prompt and
    # examples every turn, in an order that only changes with the language
    first, second = fake.calls
    n = 1 + 2 * len(prompt.EXAMPLES)
    assert first[0] == second[0]
    assert sorted(m["content"] for m in first[1:n]) == sorted(m["content"] for m in second[1:n])
    assert (prompt.build_messages("a", [], "x", "en")[:n]
            == prompt.build_messages("b", [{"role": "user", "text": "z"}], "y", "en")[:n])
    assert "tall-trees" in second[-1]["content"]

    # resuming returns the same dream
    r = client.post("/session", json={"session_id": sid, "lang": "he"}).json()
    assert r["resumed"] is True and r["scene"]["setting"]["kind"] == "moon"
    again = SessionStore(os.environ["DATA_DIR"]).get(sid)
    assert again and again.setting["kind"] == "moon" and again.turn == 2


def test_turn_waits_then_asks_to_come_back_when_model_not_ready(client, monkeypatch):
    monkeypatch.setattr(main, "READY_WAIT_S", 0.2)
    main.llm.state, main.llm.detail = "pulling", "downloading gemma3:4b: 40%"
    sid = "test-session-2"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    r = client.post("/turn", json={"session_id": sid, "text": "hello there"})
    assert r.status_code == 503 and r.json()["detail"]["state"] == "pulling"
    main.llm.state = "ready"
    sess = main.store.get(sid)
    assert [h["role"] for h in sess.history] == ["assistant"]     # only the opening line


def test_failed_turn_retries_and_is_never_recorded(client, monkeypatch):
    sid = "test-session-4"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    # first try fails, the retry succeeds
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([ValueError("bad json"), FAIRY]))
    r = client.post("/turn", json={"session_id": sid, "text": "you are a fairy"}).json()
    assert r["fallback"] is False and r["reply"] == FAIRY["reply"]
    # both tries fail: a fallback line comes back, and the story does not change
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([{"reply": ""}, ValueError("still bad")]))
    before = list(main.store.get(sid).history)
    r = client.post("/turn", json={"session_id": sid, "text": "fly to the moon"}).json()
    assert r["fallback"] is True and r["reply"] == prompt.FALLBACK["en"] and r["error"]
    assert main.store.get(sid).history == before


def test_old_fallback_exchanges_are_forgotten(client):
    sid = "test-session-5"
    store = SessionStore(os.environ["DATA_DIR"])
    sess = store.create(sid, "he")
    sess.remember("assistant", prompt.opening_line("he"))
    for _ in range(3):
        sess.remember("user", "את פיה")
        sess.remember("assistant", prompt.FALLBACK["he"])
    store.save(sess)
    main.store._mem.pop(sid, None)
    r = client.post("/session", json={"session_id": sid, "lang": "he"}).json()
    assert r["resumed"] is True and r["reply"] not in prompt.FALLBACK.values()
    assert [h["role"] for h in main.store.get(sid).history] == ["assistant"]


def test_dream_forgets_oldest_things(client, monkeypatch):
    many = []
    for i in range(6):
        many.append({**FAIRY, "reply": "More stones gather around me.", "add": [{"id": f"rock-{i}-{j}", "kind": "rock", "label": "", "color": "",
                                       "size": "small", "count": 1, "where": "ground",
                                       "motion": "still"} for j in range(4)],
                     "setting": {"kind": "same", "time": "same", "weather": "same"}})
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM(many))
    sid = "test-session-3"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    for _ in range(6):
        r = client.post("/turn", json={"session_id": sid, "text": "more rocks"}).json()
    assert len(r["scene"]["things"]) <= 16
    assert all(t["id"].startswith("rock-5") or t["born"] >= 3 for t in r["scene"]["things"])


def test_bad_session_id(client):
    assert client.post("/session", json={"session_id": "../../etc", "lang": "en"}).status_code in (400, 422)


def test_a_turn_with_a_bad_dream_id_is_turned_away_before_it_starts(client, monkeypatch):
    fake = FakeLLM([FAIRY])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    for sid in ("../../etc/passwd", "<script>alert(1)</script>", "abcdefg\n", "x"):
        assert client.post("/turn/stream", json={"session_id": sid, "text": "hello"}).status_code == 422
        assert client.post("/turn", json={"session_id": sid, "text": "hello"}).status_code == 422
    assert fake.calls == []
    assert main.store.get("abcdefg\n") is None
    with pytest.raises(ValueError):
        main.store.create("abcdefg\n", "en")


def test_a_turn_that_breaks_still_ends_with_a_whole_answer(client, monkeypatch):
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([MOON]))

    def broken_nudge(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(main.lexicon, "nudge", broken_nudge)
    sid = "test-session-broken"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    with client.stream("POST", "/turn/stream", json={"session_id": sid, "text": "We fly to the moon"}) as r:
        assert r.status_code == 200
        events = [json.loads(line) for line in r.iter_lines() if line.strip()]
    assert events[-1]["type"] == "final" and events[-1]["fallback"] is True
    assert "disk on fire" in events[-1]["error"]
    assert sum(e["type"] == "final" for e in events) == 1


def test_healthz(client):
    h = client.get("/healthz").json()
    assert h["service"] == "director" and h["status"] == "ok"


def test_lexicon_reads_hebrew_and_english():
    from app.lexicon import read
    h = read("את פיה ואת נמצאת ביער חשוך")
    assert (h.form, h.setting, h.voice) == ("fairy", "forest", "female")
    h = read("את בונה ספינת חלל מעלים וטסה לירח")
    assert h.setting == "moon" and h.things[0][0] == "spaceship" and h.form is None
    assert read("את אוכלת את הגבינה").form is None          # "את ה..." is the object marker
    assert read("יש פה מים").things[0][0] == "water"         # water, not "ים" (sea)
    assert read("ספר לי מה את רואה").things == []            # "tell me", not a book
    h = read("You are a tiny fairy in a dark forest")
    assert (h.form, h.setting) == ("fairy", "forest")
    assert read("you are holding a sword").form is None
    assert read("You become the god of the whole world").effect == "ascend"


def test_scene_follows_the_player_when_the_model_changes_nothing(client, monkeypatch):
    lazy = {"facts": [], "reply": "אני מרגישה את האוויר הסמיך... מה עוד?", "voice": "same",
            "self": {"form": "same", "label": "", "color": ""},
            "setting": {"kind": "same", "time": "same", "weather": "same"},
            "add": [], "change": [], "remove": [], "effect": "none", "clarity": 0.2,
            "backdrop": "", "ending": False}
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([lazy, dict(lazy)]))
    sid = "test-session-6"
    client.post("/session", json={"session_id": sid, "lang": "he"})
    r = client.post("/turn", json={"session_id": sid, "text": "את פיה ואת נמצאת ביער חשוך"}).json()
    assert r["scene"]["self"]["form"] == "fairy" and r["scene"]["setting"]["kind"] == "forest"
    assert r["voice"] == "female" and r["effect"] in ("warp", "sparkle")
    r = client.post("/turn", json={"session_id": sid, "text": "את בונה ספינת חלל וטסה לירח"}).json()
    assert r["scene"]["setting"]["kind"] == "moon"
    assert any(t["kind"] == "spaceship" for t in r["scene"]["things"])
    recent = client.get("/debug/recent").json()
    assert recent[0]["nudged"] and recent[0]["said"].startswith("את בונה")


def test_model_kinds_are_refined_and_not_doubled():
    from app.lexicon import nudge
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", add=[ThingSpec(id="giant-cheese", kind="food",
                                                 label="a huge block of white cheese")])
    nudge(out, "על הירח את מוצאת גבינה ענקית", "moon", "fairy", "female", set(), [])
    assert [t.kind for t in out.add] == ["cheese"]


def test_the_dream_only_moves_when_the_player_travels():
    from app.lexicon import nudge
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", setting_kind="city",
                     add=[ThingSpec(id="castle", kind="castle", label="a castle with a crown")])
    nudge(out, "A castle appears with a golden crown inside", "clouds", "dragon", "male", set(), [])
    assert out.setting_kind == "same" and out.add[0].kind == "castle"
    out = TurnOutput(reply="...", setting_kind="clouds")
    nudge(out, "You wake up and fly above the clouds at dawn", "cave", "dragon", "male", set(), [])
    assert out.setting_kind == "clouds"
    out = TurnOutput(reply="...", setting_kind="moon")
    nudge(out, "את טסה לכוכב רחוק", "forest", "fairy", "female", set(), [])
    assert out.setting_kind == "moon"
    out = TurnOutput(reply="...", setting_kind="cave",
                     add=[ThingSpec(id="dark-cave", kind="other", label="a small dark cave")])
    nudge(out, "You are a tiny dragon sleeping in a dark cave", "void", "wisp", "neutral", set(), [])
    assert out.setting_kind == "cave" and out.add == []


def test_watchdog_reloads_a_model_ollama_dropped(monkeypatch):
    import asyncio
    import httpx
    from app.llm import Ollama
    loaded = {"models": []}
    calls = []

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/api/ps":
            return httpx.Response(200, json=loaded)
        return httpx.Response(200, json={})

    llm = Ollama("http://ollama:11434", "gemma3:4b", keep_alive="-1")
    assert llm.keep_alive == -1
    llm._client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    prepared = []

    async def fake_prepare(warm=None, schema=None):
        prepared.append(1)
        loaded["models"] = [{"name": "gemma3:4b", "model": "gemma3:4b"}]

    llm.prepare = fake_prepare

    async def run():
        task = asyncio.create_task(llm.watch(None, every=0.01))
        await asyncio.sleep(0.05)
        loaded["models"] = []                      # Ollama restarted: the model is gone
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(run())
    assert len(prepared) >= 2 and "/api/ps" in calls


def test_keep_alive_reads_like_ollama():
    from app.llm import keep_alive_seconds
    assert keep_alive_seconds(-1) is None and keep_alive_seconds("-1m") is None
    assert keep_alive_seconds(600) == 600 and keep_alive_seconds("10m") == 600
    assert keep_alive_seconds("1h30m") == 5400 and keep_alive_seconds("45s") == 45
    assert keep_alive_seconds("soon") is None       # not understood: it never rests
    assert main.llm.rest_after == 600               # the game's default: ten minutes


def _resting_llm(loaded, calls, prepared):
    import httpx
    from app.llm import Ollama

    def backend(request: httpx.Request) -> httpx.Response:
        calls.append((request.url.path, json.loads(request.content) if request.content else None))
        if request.url.path == "/api/ps":
            return httpx.Response(200, json=loaded)
        return httpx.Response(200, json={})

    llm = Ollama("http://ollama:11434", "gemma4:e4b", keep_alive="10m")
    llm._client = httpx.AsyncClient(transport=httpx.MockTransport(backend))

    async def fake_prepare(warm=None, schema=None):
        prepared.append(1)
        loaded["models"] = [{"name": "gemma4:e4b", "model": "gemma4:e4b"}]
        llm.state, llm.sent_at = "ready", __import__("time").time()

    llm.prepare = fake_prepare
    return llm


def test_model_rests_while_nobody_plays_and_wakes_for_a_player():
    import asyncio
    import time
    loaded, calls, prepared = {"models": []}, [], []
    llm = _resting_llm(loaded, calls, prepared)

    async def run():
        task = asyncio.create_task(llm.watch(None, every=0.01))
        await asyncio.sleep(0.05)
        assert len(prepared) == 1 and llm.state == "ready"
        llm.present_at = time.time() - 60          # the last page closed a minute ago
        loaded["models"] = []                      # ...and Ollama let the model go
        await asyncio.sleep(0.05)
        assert llm.state == "resting" and len(prepared) == 1
        llm.touch()                                # a dream page opens
        await asyncio.sleep(0.05)
        assert len(prepared) == 2 and llm.state == "ready"
        task.cancel()

    asyncio.run(run())


def test_model_stays_warm_while_someone_plays():
    import asyncio
    import time
    loaded, calls, prepared = {"models": []}, [], []
    llm = _resting_llm(loaded, calls, prepared)

    async def run():
        task = asyncio.create_task(llm.watch(None, every=0.01))
        await asyncio.sleep(0.03)
        llm.sent_at = time.time() - 400            # no request for almost seven minutes
        llm.touch()                                # but the page is open
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(run())
    kept = [body for path, body in calls if path == "/api/generate"]
    assert kept and kept[0]["keep_alive"] == "10m" and kept[0]["options"]["num_ctx"] == llm.num_ctx
    assert len(prepared) == 1


def test_heartbeat_with_players_wakes_a_resting_model(client):
    main.llm.state = "resting"
    main.llm.present_at = 0
    try:
        r = client.get("/healthz", params={"players": 1}).json()
        assert r["status"] == "ok" and r["state"] == "resting"
        assert main.llm.present() and main.llm._wake_asked
        main.llm._wake_asked, main.llm.present_at = False, 0
        client.get("/healthz")                     # the heartbeat with no page open
        assert not main.llm.present() and not main.llm._wake_asked
    finally:
        main.llm.state, main.llm._wake_asked = "ready", False


def test_the_dreamer_is_never_also_a_thing():
    from app.lexicon import nudge
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", add=[ThingSpec(id="fox", kind="dog", label="a small, fluffy fox"),
                                       ThingSpec(id="moon", kind="moon", label="a pale moon")])
    nudge(out, "You are a little fox in a snowy forest at night", "void", "wisp", "neutral", set(), [])
    assert out.self_form == "wolf" and [t.id for t in out.add] == ["moon"]


def test_a_named_being_of_the_dreamers_family_is_not_the_dreamer():
    from app.lexicon import nudge
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", self_form="bird", add=[ThingSpec(id="red-fox", kind="wolf", label="red fox"),
                                                         ThingSpec(id="white-owl", kind="bird", label="white owl")])
    nudge(out, "אני ציפור קטנה ביער, ולידי שועל אדום וינשוף לבן", "void", "wisp", "neutral", set(), [])
    assert [t.id for t in out.add] == ["red-fox", "white-owl"]
    # the dreamer's own word still keeps a second copy of it out
    out = TurnOutput(reply="...", self_form="bird", add=[ThingSpec(id="bird", kind="bird", label="small bird")])
    nudge(out, "I am a small bird in the forest", "void", "wisp", "neutral", set(), [])
    assert "bird" not in [t.id for t in out.add]


def test_now_line_reads_naturally():
    from app.story import Session
    s = Session(id="abcdef")
    assert s.now_line() == "You are a nameless spark of light in a dark mist, at night."
    s.self_form, s.setting["kind"] = "fairy", "moon"
    assert s.now_line() == "You are a fairy on the moon, at night."


def test_reply_streams_before_the_scene(client, monkeypatch):
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([FAIRY]))
    sid = "test-session-7"
    client.post("/session", json={"session_id": sid, "lang": "he"})
    with client.stream("POST", "/turn/stream", json={"session_id": sid, "text": "את פיה ביער חשוך"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line.strip()]
    assert [e["type"] for e in events] == ["first", "reply", "final"]
    assert events[0]["text"] == "פיה... כן. אני מרגישה את הכנפיים שלי רועדות."
    assert events[0]["voice"] == "female" and FAIRY["reply"].startswith(events[0]["text"])
    assert events[1]["reply"] == FAIRY["reply"] and events[1]["voice"] == "female"
    assert events[2]["scene"]["self"]["form"] == "fairy" and events[2]["reply"] == FAIRY["reply"]


def test_spoken_words_survive_a_broken_scene(client, monkeypatch):
    class Broken:
        async def __call__(self, *a, **k):
            yield '{"facts": [], "voice": "same", "reply": "A dragon... I feel my wings.", "self": {"form": "dra'
            raise ValueError("connection dropped")

    monkeypatch.setattr(main.llm, "chat_stream", Broken())
    sid = "test-session-8"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    with client.stream("POST", "/turn/stream", json={"session_id": sid, "text": "You are a dragon"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line.strip()]
    assert events[0]["reply"] == "A dragon... I feel my wings."
    final = events[-1]
    assert final["fallback"] is False and final["scene"]["self"]["form"] == "dragon"


def test_kinds_follow_their_own_labels():
    from app.lexicon import refine_kinds
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", add=[
        ThingSpec(id="k", kind="gem", label="a small golden key"),
        ThingSpec(id="g", kind="person", label="a young girl holding a glowing flashlight"),
        ThingSpec(id="f", kind="dog", label="a small, fluffy fox with white fur"),
        ThingSpec(id="m", kind="rock", label="a jagged mountain peak shrouded in mist"),
        ThingSpec(id="p", kind="portal", label="a shimmering portal to space")])
    refine_kinds(out)
    assert [t.kind for t in out.add] == ["key", "person", "wolf", "rock", "portal"]


def test_things_that_only_repeat_the_place_are_dropped():
    from app.lexicon import nudge
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", setting_kind="cave", add=[
        ThingSpec(id="mouth", kind="house", label="the mouth of a dark cave"),
        ThingSpec(id="girl", kind="person", label="a girl with a lantern")])
    nudge(out, "Then you fly back home to your cave", "space", "dragon", "male", set(), [])
    assert [t.id for t in out.add] == ["girl"]
    out = TurnOutput(reply="...", add=[ThingSpec(id="peak", kind="rock", label="a tall snow-capped mountain")])
    nudge(out, "You are a dragon sleeping on a mountain", "mountains", "dragon", "male", set(), [])
    assert out.add == []


def test_trial_turn_uses_the_chosen_model_and_holds_the_watchdog(client, monkeypatch):
    seen = {}

    class Fake(FakeLLM):
        async def __call__(self, messages, schema, max_tokens=420, temperature=None, model=None):
            seen["model"] = model
            async for piece in FakeLLM.__call__(self, messages, schema, max_tokens, temperature, model):
                yield piece

    monkeypatch.setattr(main.llm, "chat_stream", Fake([FAIRY]))
    sid = "test-trial-1"
    client.post("/session", json={"session_id": sid, "lang": "he"})
    r = client.post("/debug/turn", json={"session_id": sid, "text": "את פיה", "model": "gemma4:e4b"}).json()
    assert seen["model"] == "gemma4:e4b" and r["model"] == "gemma4:e4b"
    assert r["first_words_s"] is not None and r["scene"]["self"]["form"] == "fairy"
    import time as _t
    assert main.llm.hold_until > _t.time()
    main.llm.hold_until = 0


def test_prompt_stays_small_for_long_stories():
    from app.story import Session
    sess = Session(id="long-one")
    for i in range(40):
        sess.remember("user", "מילה " * 400)
        sess.remember("assistant", "word " * 400)
    msgs = prompt.build_messages(sess.summary(), sess.history, "x " * 3000, "he", 8, sess.now_line())
    last = msgs[-1]["content"]
    assert len(last) < 4000 and last.count("…") >= 8


def test_a_fox_stays_a_fox():
    from app.lexicon import nudge
    from app.schema import TurnOutput
    out = TurnOutput(reply="...")
    nudge(out, "You are a little fox in a snowy forest at night", "void", "wisp", "neutral", set(), [])
    assert out.self_form == "wolf" and out.self_label == "fox" and "I am a fox" in out.facts
    out = TurnOutput(reply="...", self_form="wolf", self_label="grey wolf with snowy fur")
    nudge(out, "אתה שועל קטן ביער מושלג", "void", "wisp", "neutral", set(), [])
    assert out.self_label.startswith("fox")


def test_examples_in_the_answer_language_come_last():
    for lang in ("he", "en"):
        exs = prompt.examples(True, lang)
        assert len(exs) == len(prompt.EXAMPLES)
        assert prompt.detect_lang(json.loads(exs[-1][1])["reply"], "x") == lang
        only = prompt.examples(False, lang, only_lang=True)
        assert only and all(prompt.detect_lang(json.loads(a)["reply"], "x") == lang for _, a in only)
    msgs = prompt.build_messages("Nothing is known yet.", [], "You are a dragon", "en", strict_lang=True)
    assert msgs[-1]["content"].endswith(prompt.STRICT_LANG["en"])


def test_an_answer_in_the_wrong_language_is_asked_again(client, monkeypatch):
    dragon_he = {**FAIRY, "reply": "דרקון... אני מרגיש את הכנפיים שלי.", "voice": "same"}
    dragon_en = {**FAIRY, "reply": "A dragon... my wings stir on the cold stone.", "voice": "same"}
    fake = FakeLLM([dragon_he, dragon_en])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    sid = "test-session-lang"
    client.post("/session", json={"session_id": sid, "lang": "he"})
    before = main.stats["wrong_language"]
    with client.stream("POST", "/turn/stream",
                       json={"session_id": sid, "text": "You are a small red dragon"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line.strip()]
    # a single sentence comes out whole, once its closing quote arrives
    assert [e["type"] for e in events] == ["reply", "final"]
    assert events[0]["reply"] == dragon_en["reply"] and events[0]["lang"] == "en"
    assert events[1]["reply"] == dragon_en["reply"]
    assert main.stats["wrong_language"] == before + 1
    assert len(fake.calls) == 2 and fake.calls[1][-1]["content"].endswith(prompt.STRICT_LANG["en"])


def test_others_of_the_dreamers_kind_still_appear():
    from app.lexicon import nudge
    from app.schema import TurnOutput
    out = TurnOutput(reply="...")
    nudge(out, "It starts to snow and three wolves appear", "forest", "wolf", "neutral", set(), [],
          current_label="little fox")
    assert [(t.kind, t.count) for t in out.add] == [("wolf", 3)]
    out = TurnOutput(reply="...")
    nudge(out, "The fox runs to the frozen lake", "forest", "wolf", "neutral", set(), [],
          current_label="little fox")
    assert "wolf" not in [t.kind for t in out.add]
    out = TurnOutput(reply="...")
    nudge(out, "A grey wolf watches you", "forest", "wolf", "neutral", set(), [],
          current_label="little fox")
    assert [t.kind for t in out.add] == ["wolf"]


def test_hebrew_answers_are_asked_to_agree_with_the_dreamers_gender(client, monkeypatch):
    fake = FakeLLM([FAIRY])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    sid = "test-session-gender"
    client.post("/session", json={"session_id": sid, "lang": "he"})
    client.post("/turn", json={"session_id": sid, "text": "את דג קטן בים עמוק"})
    assert fake.calls[0][-1]["content"].endswith(
        "answer in Hebrew only, with no English words" + prompt.HE_GENDER["female"]
        + ", then put all of it into the scene fields.")
    english = prompt.build_messages("x", [], "You are a fish", "en", gender="female")
    assert "feminine" not in english[-1]["content"]


def test_first_sentence_is_spoken_even_when_the_rest_is_lost(client, monkeypatch):
    class Cut:
        def __init__(self):
            self.calls = 0

        async def __call__(self, *a, **k):
            self.calls += 1
            if self.calls == 1:
                yield ('{"facts": [], "voice": "same", "reply": "A long, cold wind runs across '
                       'the stone. Then the')
                raise ValueError("connection dropped")
            yield json.dumps({**MOON, "reply": "Something else entirely.", "add": []})

    monkeypatch.setattr(main.llm, "chat_stream", Cut())
    sid = "test-session-cut"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    with client.stream("POST", "/turn/stream", json={"session_id": sid, "text": "You fly to the moon"}) as r:
        events = [json.loads(line) for line in r.iter_lines() if line.strip()]
    assert [e["type"] for e in events] == ["first", "final"]
    assert events[0]["text"] == "A long, cold wind runs across the stone."
    # the second try only shaped the scene: the words stay the ones already spoken
    assert events[1]["reply"] == events[0]["text"] and events[1]["scene"]["setting"]["kind"] == "moon"


def test_first_sentence_waits_for_a_long_enough_one():
    assert main.first_sentence("Snow... ") == ""
    assert main.first_sentence("Snow... it falls and falls on everything. And") == \
        "Snow... it falls and falls on everything."
    assert main.first_sentence("A single sentence that never ends") == ""


def test_the_named_place_wins_when_the_model_repeats_the_old_one():
    from app.lexicon import nudge
    from app.schema import TurnOutput
    out = TurnOutput(reply="...", setting_kind="mountains")
    nudge(out, "את עולה על הדרקון ועפה איתו מעל העננים", "mountains", "person", "female", set(), [])
    assert out.setting_kind == "clouds"
    out = TurnOutput(reply="...", setting_kind="mountains")
    nudge(out, "בעננים אתם מוצאים ארמון עשוי מקרח", "mountains", "person", "female", set(), [])
    assert out.setting_kind == "clouds"
    out = TurnOutput(reply="...")
    nudge(out, "far away you see a mountain", "forest", "fairy", "female", set(), [])
    assert out.setting_kind == "same"
    out = TurnOutput(reply="...")
    nudge(out, "את רואה הר רחוק", "forest", "fairy", "female", set(), [])
    assert out.setting_kind == "same"


def test_facts_are_not_repeated_and_grow_more_precise():
    from app.schema import TurnOutput
    from app.story import Session
    sess = Session(id="facts-1")
    sess.apply(TurnOutput(reply=".", facts=["I am a witch", "I live in a cabin"]))
    sess.apply(TurnOutput(reply=".", facts=["I am a young witch", "I live in a cabin.", "I am a cat"]))
    sess.apply(TurnOutput(reply=".", facts=["I am a catfish", "i am a witch"]))
    assert sess.facts == ["I live in a cabin", "I am a young witch", "I am a cat", "I am a catfish"]


def test_a_companion_of_the_dreamers_kind_stays_in_the_scene():
    from app.lexicon import nudge
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", self_form="person", add=[ThingSpec(id="snow-queen", kind="person",
                                                                    label="ice queen")])
    nudge(out, "בתוך הארמון יושבת מלכת השלג ומחכה לך", "mountains", "person", "female", set(), [],
          current_label="witch")
    assert "snow-queen" in [t.id for t in out.add]


def test_a_dreamer_filed_as_other_takes_the_shape_it_names():
    from app.lexicon import nudge
    from app.schema import TurnOutput
    out = TurnOutput(reply="...", self_form="other", self_label="old wise owl")
    nudge(out, "אתה ינשוף זקן וחכם שגר בעץ ענק ביער", "void", "wisp", "neutral", set(), [])
    assert out.self_form == "bird"
    out = TurnOutput(reply="...", self_form="other", self_label="a shimmering being")
    nudge(out, "you are a robot", "void", "wisp", "neutral", set(), [])
    assert out.self_form == "person"


def test_weather_stays_behind_when_the_dream_leaves_for_the_moon():
    from app.schema import TurnOutput
    from app.story import Session
    sess = Session(id="weather-1")
    sess.apply(TurnOutput(reply=".", setting_kind="forest", setting_weather="snow"))
    sess.apply(TurnOutput(reply=".", setting_kind="moon"))
    assert sess.setting["weather"] == "clear"
    sess.apply(TurnOutput(reply=".", setting_kind="meadow", setting_weather="rain"))
    sess.apply(TurnOutput(reply=".", setting_kind="mountains"))
    assert sess.setting["weather"] == "rain"


def test_waking_up_in_bed_ends_the_dream():
    from app.lexicon import nudge
    from app.schema import TurnOutput
    for text in ("אתה מתעורר במיטה שלך", "You wake up in your bed", "החלום נגמר"):
        out = TurnOutput(reply="...")
        nudge(out, text, "forest", "fairy", "female", set(), [])
        assert out.ending, text
    out = TurnOutput(reply="...")
    nudge(out, "You wake up and fly to a city made of crystal", "mountains", "dragon", "neutral", set(), [])
    assert not out.ending


def test_things_the_model_drew_under_another_kind_are_not_added_again():
    from app.lexicon import nudge
    from app.schema import ThingSpec, TurnOutput
    out = TurnOutput(reply="...", add=[ThingSpec(id="tree", kind="tree", label="giant tree with glowing fruit")])
    nudge(out, "באי יש עץ ענק עם פירות זוהרים", "ocean", "fish", "female", set(), [])
    assert [t.kind for t in out.add] == ["tree"]


# --------------------------------------------------------------------------- continuity

OCEAN = {"reply": "The sea glitters around me.", "setting": {"kind": "ocean", "time": "night", "weather": "clear"},
         "add": [{"id": "dolphins", "kind": "fish", "label": "dolphins", "color": "blue", "size": "medium",
                  "count": 3, "where": "around", "motion": "swim"},
                 {"id": "whale", "kind": "fish", "label": "giant whale", "color": "grey", "size": "huge",
                  "count": 1, "where": "far", "motion": "swim"},
                 {"id": "red-fox", "kind": "wolf", "label": "red fox", "color": "orange", "size": "small",
                  "count": 1, "where": "near", "motion": "walk"},
                 {"id": "white-owl", "kind": "bird", "label": "white owl", "color": "white", "size": "small",
                  "count": 1, "where": "near", "motion": "float"}]}


def _travel(client, monkeypatch, sid, words, answer):
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([OCEAN, answer]))
    client.post("/session", json={"session_id": sid, "lang": "en"})
    client.post("/turn", json={"session_id": sid, "text": "we are at sea with dolphins, a whale, a fox and an owl"})
    return client.post("/turn", json={"session_id": sid, "text": words}).json()


def test_only_who_comes_along_follows_to_a_new_place(client, monkeypatch):
    forest = {"reply": "We land among snowy pines.", "setting": {"kind": "forest", "time": "dawn", "weather": "snow"},
              "keep": ["white-owl"]}
    r = _travel(client, monkeypatch, "continuity-1", "We fly to a snowy forest", forest)
    ids = {t["id"] for t in r["scene"]["things"]}
    assert ids == {"white-owl"}                                     # the storyteller kept the owl
    assert set(r["removed"]) == {"dolphins", "whale", "red-fox"}


def test_named_beings_come_along_and_together_brings_the_last_ones(client, monkeypatch):
    forest = {"reply": "Pines and snow.", "setting": {"kind": "forest", "time": "dawn", "weather": "snow"}}
    r = _travel(client, monkeypatch, "continuity-2", "The fox and I run to the forest", forest)
    assert {t["id"] for t in r["scene"]["things"]} == {"red-fox"}
    # in Hebrew, by the animal's name
    r = _travel(client, monkeypatch, "continuity-3", "השועל ואני טסים ליער", {**forest, "reply": "אורנים ושלג."})
    assert {t["id"] for t in r["scene"]["things"]} == {"red-fox"}
    # "together": whoever the last exchange was about
    calm = {"reply": "The owl lands on my shoulder.", "change": [{"id": "white-owl", "color": "", "size": "same",
                                                                    "where": "near", "motion": "same"}]}
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([OCEAN, calm, forest]))
    sid = "continuity-4"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    client.post("/turn", json={"session_id": sid, "text": "we are at sea with dolphins, a whale, a fox and an owl"})
    client.post("/turn", json={"session_id": sid, "text": "the owl lands on your shoulder"})
    r = client.post("/turn", json={"session_id": sid, "text": "we fly together to the forest"}).json()
    assert {t["id"] for t in r["scene"]["things"]} == {"white-owl"}


def test_walking_away_together_is_a_journey(client, monkeypatch):
    # "walk away ... to a frozen lake" moves the dream; the fox the words name comes along,
    # though the last exchange was about everyone at sea.
    lake = {"reply": "Ice stretches under the stars.", "setting": {"kind": "snow", "time": "night", "weather": "clear"},
            "keep": [], "backdrop": "a frozen lake under the stars"}
    r = _travel(client, monkeypatch, "continuity-5", "The fox and I walk away together to a frozen lake", lake)
    assert r["scene"]["setting"]["kind"] == "snow"
    assert {t["id"] for t in r["scene"]["things"]} == {"red-fox"}
    # rising to the mountains is a journey: it warps there (the beam of light is for gods)
    peaks = {"reply": "We rise above the frozen silence.", "effect": "ascend",
             "setting": {"kind": "mountains", "time": "dawn", "weather": "snow"}, "keep": ["red-fox"]}
    r = _travel(client, monkeypatch, "continuity-8", "Only the fox and I fly away to the snowy mountains", peaks)
    assert r["effect"] == "warp" and {t["id"] for t in r["scene"]["things"]} == {"red-fox"}


def test_a_painted_journey_of_the_same_kind_is_a_new_place(client, monkeypatch):
    # The storyteller stays at sea but paints a new place for the journey: still a new place.
    cove = {"reply": "We reach a quiet cove.", "keep": ["dolphins"], "backdrop": "a quiet cove at night"}
    r = _travel(client, monkeypatch, "continuity-6", "we swim away to a hidden cove", cove)
    assert r["scene"]["setting"]["kind"] == "ocean"
    assert {t["id"] for t in r["scene"]["things"]} == {"dolphins"}
    # A new picture without a journey changes nothing about who is here.
    sky = {"reply": "The sky turns violet.", "backdrop": "a violet sky over the sea"}
    r = _travel(client, monkeypatch, "continuity-7", "the sky turns violet", sky)
    assert len(r["scene"]["things"]) == 4


def test_travel_words():
    from app import lexicon
    for words in ("The reindeer and I walk away together to a frozen lake", "I follow the fox into the cave",
                  "we go back home", "I wander off into the mist", "השועל ואני הולכים לאגם", "בואו נלך מכאן"):
        assert lexicon.travels(words), words
    for words in ("the fox walks to me", "the fox comes back to me", "I see a mountain far away",
                  "I stay here and watch", "I fall asleep"):
        assert not lexicon.travels(words), words


def test_scenery_stays_in_its_place_unless_kept():
    from app.schema import TurnOutput
    from app.story import Session
    s = Session(id="scenery-1")
    s.things = {"pines": {"id": "pines", "kind": "tree", "label": "pines", "color": "", "size": "large",
                          "count": 9, "where": "around", "motion": "still", "born": 1}}
    out = TurnOutput(reply="x", setting_kind="moon")
    assert s.apply(out, mentioned={"pines"})["removed"] == ["pines"]     # named, but it belongs to the forest


# --------------------------------------------------------------------------- the director

def test_a_layers_mystery_grows_step_by_step_and_opens_the_door():
    from app.schema import Direction, TurnOutput
    from app.story import Session
    s = Session(id="mystery-1")
    s.turn = 1
    s.things = {"red-fox": {"id": "red-fox", "kind": "wolf", "label": "red fox", "color": "", "size": "small",
                            "count": 1, "where": "near", "motion": "walk", "born": 1}}
    r = s.apply_direction(Direction(quest="find the moon's lost song", shown="find the lost song", progress=5,
                                    wants={"red-fox": "to show the way", "ghost": "x"}))
    assert r["quest"] == "find the moon's lost song" and r["progress"] == 2 and r["steps"] == 3
    assert s.wants == {"red-fox": "to show the way"} and r["tension"] == "peak"
    s.apply_direction(Direction(quest="a different riddle", progress=0))      # one mystery a layer
    assert s.quest == "find the moon's lost song" and s.progress == 2
    s.apply_direction(Direction(quest="find the lost song of the moon", progress=2))     # said anew
    assert s.quest == "find the lost song of the moon"
    r = s.apply_direction(Direction(quest="same", progress=3))
    assert r["fulfilled"] and s.fulfilled == "find the lost song of the moon" and not s.quest and s.ready
    assert "mystery is resolved" in s.summary() and r["tension"] == "release"
    assert r["stage"] == "induction" and not r["passage"]                    # a layer lasts three answers
    s.apply(TurnOutput(reply="hooray"))
    assert not s.fulfilled                                                   # celebrated once
    s.turn = 3
    r = s.apply_direction(Direction())
    assert r["passage"] and r["stage"] == "optical" and r["act"] == 0 and s.arrived and not s.ready
    assert "door of light" in s.summary()
    s.apply(TurnOutput(reply="So strange here."))
    assert not s.arrived


def test_the_journey_goes_through_five_acts_to_a_happy_waking():
    from app.schema import Direction, parse_direction
    from app.story import Session
    s = Session(id="arc-1")
    s.met = {"red-fox": {"label": "red fox", "kind": "wolf", "color": "orange"},
             "spiral-shell": {"label": "spiral shell", "kind": "other", "color": "white"},
             "white-owl": {"label": "white owl", "kind": "bird", "color": "white"}}
    s.mentions = {"spiral-shell": 3, "red-fox": 5}

    def go(stage, **kw):
        s.turn += 4
        return s.apply_direction(Direction(stage=stage, **kw))["stage"]

    assert go("cubism", destination="the lighthouse of your childhood", beacon="a far golden light") == "induction"
    assert s.destination == "the lighthouse of your childhood" and s.beacon == "a far golden light"
    assert s.things["beacon"]["kind"] == "orb" and s.things["beacon"]["where"] == "far"
    assert "know nothing" in s.summary() and "The beacon, a far golden light" in s.summary()
    assert go("optical", destination="another idea", beacon="a bird") == "optical"
    assert s.destination == "the lighthouse of your childhood" and s.beacon == "a far golden light"  # once
    assert go("doubles") == "optical"                                        # act one goes in order
    assert go("cubism") == "cubism"
    assert go("tempest") == "cubism"                                         # act two first
    for stage in ("blackout", "labyrinth", "dollhouse"):
        assert go(stage) == stage
    assert go("doubles") == "dollhouse"                                      # three trials make the act
    for stage in ("mirror", "depths"):
        assert go(stage) == stage
    assert go("retrospect") == "depths"
    assert go("inversion") == "inversion"
    assert go("retrospect") == "inversion"                                   # the void comes first
    assert go("whitespace") == "whitespace"
    assert "What it was about all along: the lighthouse" in s.summary()
    assert "was the player's voice guiding you all along" in s.summary()
    assert go("optical") == "whitespace"                                     # no going back
    assert go("retrospect") == "retrospect"
    assert s.keepsake == {"kind": "other", "label": "the spiral shell from the dream", "color": "white"}
    s.turn += 4
    r = s.apply_direction(Direction(stage="gathering"))
    assert r["stage"] == "gathering" and r["passage"] and r["act"] == 4
    assert set(r["added"]) == {"red-fox", "spiral-shell", "white-owl"} and r["scene"]["things"]
    assert "Everyone you met comes back to celebrate: red fox, spiral shell, white owl." in s.summary()
    s.turn += 4
    r = s.apply_direction(Direction(stage="awakening"))
    assert r["stage"] == "awakening" and s.setting == {"kind": "bedroom", "time": "dawn", "weather": "clear"}
    assert list(s.things) == ["keepsake"] and "beacon" in r["removed"]
    assert "set ending to true" in s.summary() and "the spiral shell from the dream" in s.summary()
    assert s.onward() == []
    assert s.visited == ["induction", "optical", "cubism", "blackout", "labyrinth", "dollhouse", "mirror",
                         "depths", "inversion", "whitespace", "retrospect", "gathering", "awakening"]
    d = parse_direction({"stage": "somewhere", "destination": "same", "beacon": "none", "next": []}, set())
    assert d.stage == "" and d.destination == "" and d.beacon == ""


def test_the_dream_state_says_where_the_dream_can_go_on_to():
    from app.story import Session
    s = Session(id="pace-1")
    s.turn = 1
    assert "layer: induction (act 1 of 5, who am I?), for 1 answer now" in s.summary()
    assert "can go on to" not in s.summary()
    s.turn = 4
    assert "The dream can go on to optical once the dreamer knows what it is and where it is." in s.summary()
    s.layer, s.arc_turn, s.visited = "cubism", 4, ["induction", "optical", "cubism"]
    s.turn = 8
    assert ("can go on to doubles or dollhouse or blackout or labyrinth once the way on has been built"
            in s.summary())
    s.turn = 13
    assert "stayed in this layer a long while" in s.summary()
    s.layer, s.visited = "labyrinth", ["induction", "optical", "cubism", "doubles", "labyrinth"]
    s.turn = 8
    assert "can go on to dollhouse or blackout once the dreamer has chosen" in s.summary()
    s.layer, s.visited = "awakening", vocab.ARC[:3] + ["doubles", "dollhouse", "blackout", "tempest", "depths",
                                                       "mirror", "whitespace", "retrospect", "gathering", "awakening"]
    assert "can go on to" not in s.summary()


def test_the_player_leads_and_is_not_asked_again_and_again():
    from app.schema import TurnOutput
    from app.story import Session
    s = Session(id="lead-1")
    s.apply(TurnOutput(reply="Where am I? Will you tell me?"))
    assert s.asked and "end this one on an image, a sound or a feeling" in s.summary()
    assert "end this one" not in s.summary(director=True)
    s.apply(TurnOutput(reply="The sea hums under me."))
    assert not s.asked and "end this one" not in s.summary()
    s.said_at -= vocab.QUIET_AFTER_S + 1                                  # the player has gone quiet
    assert s.tension() == "calm" and "quiet for a while" in s.summary(director=True)
    assert "quiet for a while" not in s.summary()
    system = prompt.system_prompt()
    assert "The player leads" in system and "never in two answers in a row" in system
    assert all(not json.loads(a)["reply"].rstrip().endswith("?") for _, a in prompt.EXAMPLES)


def test_the_world_offers_a_clue_when_the_mystery_stands_still():
    from app.schema import Direction
    from app.story import Session
    s = Session(id="clue-1")
    s.turn = 1
    s.apply_direction(Direction(quest="find where the tower looks whole", progress=0))
    s.turn = 3
    assert "offer a clue" not in s.summary(director=True)
    s.turn = 4
    assert "let the world offer a clue" in s.summary(director=True)
    s.apply_direction(Direction(quest="same", progress=1))
    assert "offer a clue" not in s.summary(director=True)


def test_a_side_character_goes_its_own_way_and_may_come_back():
    from app.schema import Direction, TurnOutput, ThingSpec, parse_direction
    from app.story import Session
    s = Session(id="leave-1")
    fox = {"id": "red-fox", "kind": "wolf", "label": "red fox", "color": "", "size": "small",
           "count": 1, "where": "near", "motion": "walk", "born": 1}
    s.things = {"red-fox": dict(fox)}
    d = parse_direction({"next": [{"who": "red-fox", "does": "leave", "to": ""},
                                  {"who": "self", "does": "leave", "to": ""}]}, set(s.things))
    r = s.apply_direction(d)
    assert r["left"] == ["red-fox"] and "red-fox" not in s.things           # the dreamer stays
    assert "Gone their own way (they may come back): red fox." in s.summary()
    s.apply(TurnOutput(reply="The fox is back!", add=[ThingSpec(id="red-fox", kind="wolf", label="red fox")]))
    assert "red-fox" in s.things and not s.departed


def test_the_director_writes_the_next_quiet_minute(client, monkeypatch):
    plan = {"quest": "help the fox find its den", "shown": "help the fox home", "progress": 1,
            "wants": [{"id": "red-fox", "want": "to find its den"}],
            "next": [{"who": "red-fox", "does": "approach", "to": "white-owl"},
                     {"who": "whale", "does": "melt", "to": ""},            # not in the dream: dropped
                     {"who": "white-owl", "does": "circle", "to": "self"}],
            "hint": "The fox sniffs the snow for a trail."}
    forest = {"reply": "Pines and snow.", "setting": {"kind": "forest", "time": "dawn", "weather": "snow"},
              "keep": ["red-fox", "white-owl"]}
    fake = FakeLLM([OCEAN, forest, plan])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    sid = "director-1"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    client.post("/turn", json={"session_id": sid, "text": "we are at sea with dolphins, a whale, a fox and an owl"})
    client.post("/turn", json={"session_id": sid, "text": "we fly to a snowy forest"})
    r = client.post("/direct", json={"session_id": sid}).json()
    assert r["quest"] == "help the fox find its den" and r["progress"] == 1 and r["steps"] == 3
    assert r["next"] == [{"who": "red-fox", "does": "approach", "to": "white-owl"},
                         {"who": "white-owl", "does": "circle", "to": "self"}]
    # the next turn's prompt knows the quest, the wants and what is quietly happening
    turn_prompt = fake.calls[-1][-1]["content"]
    assert "[DIRECTOR]" in turn_prompt
    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([{"reply": "The fox looks back at me."}]))
    client.post("/turn", json={"session_id": sid, "text": "what is the fox doing?"})
    sess = main.store.get(sid)
    summary = sess.summary()
    assert "help the fox find its den (1 of 3)" in summary and "wants to find its den" in summary
    # the director opens like a turn, so the model's cached prompt is reused
    n = 1 + 2 * len(prompt.EXAMPLES)
    assert prompt.direction_messages("a", [], "en")[:n] == prompt.build_messages("b", [], "y", "en")[:n]


def test_the_player_interrupts_the_director(client, monkeypatch):
    import asyncio
    import threading

    started = threading.Event()

    class Slow:
        def __init__(self):
            self.n = 0

        async def __call__(self, messages, schema, max_tokens=420, temperature=None, model=None):
            self.n += 1
            if "[DIRECTOR]" in messages[-1]["content"]:
                started.set()
                await asyncio.sleep(30)
                yield "{}"
                return
            for i, piece in enumerate([json.dumps({"reply": "Hello again."})]):
                yield piece

    monkeypatch.setattr(main.llm, "chat_stream", FakeLLM([OCEAN]))
    sid = "director-2"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    client.post("/turn", json={"session_id": sid, "text": "we are at sea"})
    monkeypatch.setattr(main.llm, "chat_stream", Slow())
    out = {}

    def ask():
        out["r"] = client.post("/direct", json={"session_id": sid})

    t = threading.Thread(target=ask)
    t.start()
    assert started.wait(5)
    r = client.post("/turn", json={"session_id": sid, "text": "hello"})
    t.join(10)
    assert r.json()["reply"] == "Hello again."
    assert out["r"].status_code == 409


def test_a_long_dream_still_fits_the_models_context(client, monkeypatch):
    """However long the story grows, the prompt leaves the answer room in the model's
    context; when Ollama still finds a prompt too long, the next try is shorter. The quiet
    minute does the same."""
    from app.llm import ContextFull
    monkeypatch.setattr(main.llm, "num_ctx", 4608)
    monkeypatch.setattr(main.llm, "chars_per_token", 3.2)
    fake = FakeLLM([OCEAN] + [{"reply": f"The waves roll on, wave after wave, number {i}."} for i in range(10)])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    sid = "context-1"
    client.post("/session", json={"session_id": sid, "lang": "en"})
    for i in range(11):
        client.post("/turn", json={"session_id": sid, "text": "the sea goes on and on without end " * 12 + str(i)})
    assert len(fake.calls) == 11
    assert all(main.llm.fits(c, main.TURN_TOKENS) for c in fake.calls)
    full = prompt.build_messages(main.store.get(sid).summary(), main.store.get(sid).history, "where am I?", "en")
    assert not main.llm.fits(full, main.TURN_TOKENS)          # the whole story would not have fit

    too_long = ContextFull('{"error":"the prompt is longer than the context length"}')
    fake = FakeLLM([too_long, {"reply": "Still here, in the endless sea."}])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    r = client.post("/turn", json={"session_id": sid, "text": "where am I?"}).json()
    assert r["reply"] == "Still here, in the endless sea." and not r["fallback"]
    size = [sum(len(m["content"]) for m in c) for c in fake.calls]
    assert size[1] < size[0]

    plan = {"stage": "induction", "destination": "the shore of home", "quest": "", "shown": "",
            "progress": 0, "wants": [], "next": [{"who": "self", "does": "wander", "to": ""}], "hint": ""}
    fake = FakeLLM([too_long, plan])
    monkeypatch.setattr(main.llm, "chat_stream", fake)
    monkeypatch.setattr(main.llm, "num_ctx", 5632)      # the director's craft takes more room
    r = client.post("/direct", json={"session_id": sid}).json()
    assert r["next"] == [{"who": "self", "does": "wander", "to": ""}]
    size = [sum(len(m["content"]) for m in c) for c in fake.calls]
    assert size[1] < size[0]
    assert main.store.get(sid).destination == "the shore of home"


def test_ollama_saying_the_prompt_is_too_long_makes_the_estimate_careful():
    import httpx
    from app.llm import ContextFull, Ollama
    o = Ollama("http://x", "m", num_ctx=4096)
    before = o.chars_per_token
    req = httpx.Request("POST", "http://x/api/chat")
    err = o._refused(httpx.Response(400, request=req, json={
        "error": "the prompt is longer than the context length currently available to the model"}))
    assert isinstance(err, ContextFull) and o.chars_per_token < before
    other = o._refused(httpx.Response(500, request=req, text="boom"))
    assert isinstance(other, httpx.HTTPStatusError) and "500" in str(other)


def test_the_director_can_only_name_what_is_there_and_go_where_the_dream_may_go():
    from app.schema import direction_schema
    schema = direction_schema(["red-fox", "white-owl"], ["optical", "doubles", "blackout"])
    plan = {"stage": "doubles", "destination": "home", "beacon": "a far light", "quest": "same", "shown": "",
            "progress": 1,
            "wants": [{"id": "red-fox", "want": "to play"}],
            "next": [{"who": "red-fox", "does": "lead", "to": ""}, {"who": "self", "does": "follow", "to": "red-fox"}],
            "hint": "The fox runs ahead."}
    jsonschema.validate(plan, schema)
    for bad in ({**plan, "stage": "whitespace"},
                {**plan, "next": [{"who": "giant-cat", "does": "rest", "to": ""}]},
                {**plan, "wants": [{"id": "fireflies", "want": "to glow"}]}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, schema)
    last = prompt.direction_messages("s", [], "en", ids=["red-fox", "white-owl"],
                                     stages=["optical", "doubles", "blackout"])[-1]["content"]
    assert 'stage: "doubles" or "blackout" once a trick of size, distance or angle has been seen through; until then "optical".' in last
    assert "who: one of self, red-fox, white-owl;" in last


def test_a_dream_reaches_its_happy_ending_even_with_a_storyteller_that_never_moves_on():
    from app.schema import Direction
    from app.story import Session
    s = Session(id="stuck-1")
    answers = 0
    while s.layer != "awakening" and answers < 400:
        s.turn += 1
        answers += 1
        s.apply_direction(Direction(stage=s.layer))          # keeps the layer, solves nothing
    assert s.layer == "awakening" and s.quests_done == 0
    acts = [[v for v in s.visited if vocab.ACT_OF[v] == i] for i in range(len(vocab.ACTS))]
    assert acts[0] == ["induction", "optical", "cubism"] and len(acts[1]) == 3 and len(acts[2]) == 3
    assert acts[3] == ["whitespace", "retrospect"] and acts[4] == ["gathering", "awakening"]
    assert answers == 12 * vocab.LAYER_MAX                  # thirteen layers, the last just begun


def test_the_quest_on_screen_carries_no_count():
    from app.schema import parse_direction
    for shown in ("Find the lost song (0/6)", "Find the lost song (1 of 6 done)", "Find the lost song"):
        assert parse_direction({"shown": shown}, set()).shown == "Find the lost song"
    assert parse_direction({"shown": "למצוא את השיר (2 מתוך 6)"}, set()).shown == "למצוא את השיר"


def test_induction_ends_once_the_dreamer_knows_what_and_where_it_is():
    from app.schema import Direction
    from app.story import Session
    s = Session(id="ind-1", lang="en")
    s.turn = 1
    s.apply_direction(Direction(quest="becoming someone, somewhere", shown="the snow", progress=0))
    assert s.quest_shown == "becoming someone, somewhere" and not s.ready    # in English, the mystery itself
    s.self_form, s.setting = "wolf", {"kind": "snow", "time": "night", "weather": "snow"}
    s.turn = 2
    r = s.apply_direction(Direction(quest="same", progress=0))
    assert r["fulfilled"] and s.ready and r["stage"] == "induction"
    s.turn = 3
    assert s.apply_direction(Direction())["stage"] == "optical"
    h = Session(id="ind-2", lang="he")
    h.turn = 1
    h.apply_direction(Direction(quest="find the hidden light", shown="the light", progress=0))
    assert h.quest_shown == "find the hidden light"                         # no Hebrew words yet
    h.apply_direction(Direction(quest="same", shown="למצוא את האור הנסתר", progress=1))
    assert h.quest_shown == "למצוא את האור הנסתר"
