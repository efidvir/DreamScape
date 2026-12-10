import json
import re
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main

ROOT = Path(__file__).resolve().parents[2]


STATE = {"director": "ok", "stt_text": "you are a fairy", "turn": None}


def ndjson(final: dict) -> httpx.Response:
    """The director's streamed answer: the words first (unless it failed), then the scene."""
    lines = []
    if STATE.get("heard"):
        lines.append({"type": "heard", "text": STATE["heard"]})
    if STATE.get("first") and not final.get("fallback"):
        lines.append({"type": "first", "text": STATE["first"], "lang": final.get("lang", "en"),
                      "voice": final.get("voice", "neutral"), "listener": final.get("listener", "")})
    if not final.get("fallback"):
        lines.append({"type": "reply", "reply": final["reply"], "lang": final.get("lang", "en"),
                      "voice": final.get("voice", "neutral"), "listener": final.get("listener", "")})
    lines.append({"type": "final", **final})
    return httpx.Response(200, content="".join(json.dumps(x) + "\n" for x in lines).encode(),
                          headers={"content-type": "application/x-ndjson"})


def fake_backend(request: httpx.Request) -> httpx.Response:
    path, host = request.url.path, request.url.host
    if path == "/healthz":
        if host == "director":
            STATE.setdefault("probes", []).append(dict(request.url.params))
        if host == "voice":
            return httpx.Response(200, json={"status": "ok", "stt": {"state": "ready"},
                                             "tts": {"state": "ready"}})
        return httpx.Response(200, json={"status": STATE["director"], "detail": "fake"})
    if path in ("/session", "/reset"):
        return httpx.Response(200, json={"reply": "Where am I?", "lang": "en", "voice": "neutral",
                                         "resumed": False, "scene": {"setting": {"kind": "void"}, "things": []}})
    if path in ("/turn", "/turn/stream"):
        if STATE.get("drop"):                          # the director restarts mid-turn
            STATE["drop"] -= 1
            raise httpx.RemoteProtocolError("peer closed connection", request=request)
        if STATE["director"] != "ok":
            return httpx.Response(503, json={"detail": {"state": "pulling"}})
        final = STATE["turn"] or {"reply": "A fairy... yes.", "lang": "en", "voice": "female",
                                  "scene": {"setting": {"kind": "forest"}, "things": [{"id": "t", "kind": "tree"}]},
                                  "added": ["t"], "changed": [], "removed": [], "effect": "sparkle"}
        if path == "/turn":
            return httpx.Response(200, json=final)
        return ndjson(final)
    if path == "/tts":
        STATE.setdefault("spoken", []).append(json.loads(request.content))
        return httpx.Response(200, content=b"RIFF....WAVE", headers={"content-type": "audio/wav"})
    if path == "/stt":
        return httpx.Response(200, json={"text": STATE["stt_text"]})
    if path == "/direct":
        STATE.setdefault("directed", []).append(json.loads(request.content))
        return httpx.Response(200, json=STATE.get("direction") or {"next": []})
    return httpx.Response(404)


@pytest.fixture
def client(monkeypatch):
    STATE.update(director="ok", stt_text="you are a fairy", turn=None, drop=0, first=None, heard=None)
    monkeypatch.setattr(main, "http", httpx.AsyncClient(transport=httpx.MockTransport(fake_backend)))
    monkeypatch.setattr(main, "HEARTBEAT_S", 0.05)
    with TestClient(main.app) as c:
        import time
        for _ in range(100):           # wait for the first heartbeat
            if main.monitor.ready("director") and main.monitor.ready("stt"):
                break
            time.sleep(0.02)
        yield c


def _collect(ws, last, limit=60):
    """Every message up to and including the first of type `last`."""
    out = []
    for _ in range(limit):
        m = ws.receive_json()
        out.append(m)
        if m["type"] == last:
            return out
    raise AssertionError(f"no {last} in {[m['type'] for m in out]}")


def _until(ws, kind, limit=40):
    seen = []
    for _ in range(limit):
        m = ws.receive_json()
        seen.append(m["type"])
        if m["type"] == kind:
            return m
    raise AssertionError(f"no {kind} in {seen}")


def test_heartbeat_tells_the_storyteller_when_a_dream_is_open(client):
    import time
    STATE["probes"] = []
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()                          # the first status
        for _ in range(100):
            if any(p.get("players") == "1" for p in STATE["probes"]):
                break
            time.sleep(0.02)
        assert any(p.get("players") == "1" for p in STATE["probes"])
        for c in main.clients:                     # left open for an hour with nothing said
            c.last_turn_at -= 3600
        assert main.players() == 0
    STATE["probes"] = []
    for _ in range(100):                           # the page closed: nobody plays
        if any(p.get("players") == "0" for p in STATE["probes"]):
            break
        time.sleep(0.02)
    assert any(p.get("players") == "0" for p in STATE["probes"])


def test_typed_turn_flows_to_scene_reply_and_voice(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef123", "lang": "en"})
        assert _until(ws, "session")["reply"] == "Where am I?"
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
        got = _collect(ws, "timings")
        kinds = [m["type"] for m in got]
        # the words come first and the dreamer starts talking; the scene follows
        assert kinds.index("reply") < kinds.index("scene")
        assert next(m for m in got if m["type"] == "reply")["text"] == "A fairy... yes."
        assert next(m for m in got if m["type"] == "scene")["scene"]["setting"]["kind"] == "forest"
        audio = next(m for m in got if m["type"] == "audio")
        assert client.get(audio["url"]).headers["content-type"] == "audio/wav"


def test_spoken_turn_is_transcribed_first(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef456", "lang": "en"})
        _until(ws, "audio")
        ws.send_json({"type": "audio", "mime": "audio/webm", "lang": "en"})
        ws.send_bytes(b"\x1aE\xdf\xa3fake-webm")
        assert _until(ws, "transcript")["text"] == "you are a fairy"
        _until(ws, "reply")


def test_words_wait_for_a_sleeping_storyteller_and_then_flow(client):
    STATE["director"] = "loading"
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef789", "lang": "en"})
        _until(ws, "session")
        ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
        assert _until(ws, "waiting")["for"] == "director"
        STATE["director"] = "ok"                       # the model finished loading
        assert _until(ws, "reply")["text"] == "A fairy... yes."


def test_silence_and_failures_become_notices(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef999", "lang": "en"})
        _until(ws, "audio")
        STATE["stt_text"] = ""
        ws.send_json({"type": "audio", "mime": "audio/webm", "lang": "en"})
        ws.send_bytes(b"\x1aE\xdf\xa3fake-webm")
        assert _until(ws, "notice")["key"] == "not_heard"
        STATE["turn"] = {"reply": "Your voice dissolves in the mist...", "fallback": True, "error": "bad json"}
        ws.send_json({"type": "text", "text": "fly to the moon", "lang": None})
        n = _until(ws, "notice")
        assert n["key"] == "stumbled" and n["detail"] == "bad json"


def test_page_and_vendored_three_are_served(client):
    assert "importmap" in client.get("/").text
    assert client.get("/vendor/three/three.module.js").status_code == 200


def test_every_director_word_has_a_builder():
    """The director's vocabulary and the 3D renderer must stay in step."""
    vocab = (ROOT / "director" / "app" / "vocab.py").read_text()
    kinds = re.findall(r'^\s+"([a-z]+)": "', vocab.split("THINGS = {")[1].split("}")[0], re.M)
    settings = re.findall(r'^\s+"([a-z]+)",', vocab.split("SETTINGS = [")[1].split("]")[0], re.M)
    js = (ROOT / "web" / "static" / "js" / "dream")
    builders = (js / "things.js").read_text().split("export const BUILDERS = {")[1].split("};")[0]
    places = (js / "settings.js").read_text().split("const BUILD = {")[1]
    assert len(kinds) == 41 and len(settings) == 14
    for k in kinds:
        assert re.search(rf"\b{k}\b", builders), f"no 3D builder for '{k}'"
    for s in settings:
        assert re.search(rf"^  {s}\(r", places, re.M), f"no landscape for '{s}'"


def picture_backend(asked, paint_status=200):
    def backend(request: httpx.Request) -> httpx.Response:
        if request.url.path in ("/paint", "/imagine"):
            asked.append((request.url.path, json.loads(request.read().decode())))
            if request.url.path == "/paint" and paint_status != 200:
                return httpx.Response(paint_status)
            return httpx.Response(200, content=b"\x89PNG fake", headers={"content-type": "image/png"})
        if request.url.path == "/turn/stream":
            return ndjson({
                "reply": "A cheese!", "lang": "en", "voice": "female", "backdrop": "",
                "scene": {"setting": {"kind": "moon", "time": "night", "weather": "clear"},
                          "self": {"form": "fairy", "label": "silver fairy", "color": "silver"},
                          "things": [{"id": "cheese", "kind": "cheese", "label": "glowing cheese", "color": "gold", "count": 1},
                                     {"id": "trees", "kind": "tree", "label": "", "color": "", "count": 20}]},
                "added": ["cheese", "trees"], "changed": [], "removed": [], "effect": "none"})
        return fake_backend(request)
    return backend


def test_new_things_the_dreamer_and_the_place_are_painted(client, monkeypatch):
    monkeypatch.setattr(main, "IMAGERY_URL", "http://imagery")
    main.monitor.status["imagery"] = {"status": "ok"}
    main.pictures.clear()
    asked = []
    monkeypatch.setattr(main, "http", httpx.AsyncClient(transport=httpx.MockTransport(picture_backend(asked))))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef789", "lang": "en"})
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "there is cheese", "lang": None})
        sprites = [_until(ws, "sprite"), _until(ws, "sprite")]
        place = _until(ws, "backdrop")
    main.monitor.status["imagery"] = {"status": "off"}
    assert {m["id"] for m in sprites} == {"cheese", "self"}
    assert all(m["relief"] and m["url"].startswith("/media/") for m in sprites)
    assert place["relief"] and place["place"] == "moon" and "moon" in place["prompt"] and "night" in place["prompt"]
    bodies = {b["prompt"]: b for path, b in asked if path == "/paint"}
    cheese = next(b for p, b in bodies.items() if "cheese" in p)
    assert cheese["kind"] == "thing" and cheese["priority"] == 0           # what the player named, first
    assert bodies["silver fairy"]["priority"] == 1
    assert next(b for p, b in bodies.items() if "moon" in p) ["kind"] == "scene"
    assert not any("tree" in p for p in bodies)                            # groves stay procedural
    assert all(path == "/paint" for path, _ in asked)


def test_an_older_imagery_service_still_gives_plain_pictures(client, monkeypatch):
    monkeypatch.setattr(main, "IMAGERY_URL", "http://imagery")
    main.monitor.status["imagery"] = {"status": "ok"}
    main.pictures.clear()
    asked = []
    monkeypatch.setattr(main, "http", httpx.AsyncClient(
        transport=httpx.MockTransport(picture_backend(asked, paint_status=404))))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef790", "lang": "en"})
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "there is cheese", "lang": None})
        got = {_until(ws, "sprite")["id"], _until(ws, "sprite")["id"]}
    main.monitor.status["imagery"] = {"status": "off"}
    assert got == {"cheese", "self"}
    assert {b["kind"] for path, b in asked if path == "/imagine"} >= {"sprite"}


def test_places_are_described_for_the_painter():
    assert main.place_prompt({"kind": "ocean", "time": "dusk", "weather": "mist"}) == \
        "the open ocean, waves to the horizon, at dusk, misty"
    assert main.place_prompt({"kind": "forest", "time": "day", "weather": "clear"}) == "a deep old forest, in daylight"
    assert main.place_prompt({"kind": "void"}) == ""
    assert main.place_prompt({"kind": "void"}, "a starlit lake") == "a starlit lake"


def test_first_sentence_is_split_off_when_long_enough():
    assert main.split_first_sentence("Snow... it feels so cold on my fur. A fox? But why this place?") == [
        "Snow... it feels so cold on my fur.", "A fox? But why this place?"]
    assert main.split_first_sentence("קול... שמעתי קול בתוך החושך. מי שם? ומי... מי אני?") == [
        "קול... שמעתי קול בתוך החושך.", "מי שם? ומי... מי אני?"]
    assert main.split_first_sentence("Short. Tiny.") == ["Short. Tiny."]
    assert main.split_first_sentence("One long sentence without any ending at all") == [
        "One long sentence without any ending at all"]


def test_long_reply_arrives_as_two_clips(client):
    STATE["turn"] = {"reply": "Snow... it feels so cold on my fur. A fox? But why this place?",
                     "lang": "en", "voice": "female", "scene": None}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef555", "lang": "en"})
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "you are a fox", "lang": None})
        first = _until(ws, "audio")
        second = _until(ws, "audio")
        assert first["text"] == "Snow... it feels so cold on my fur." and second["text"].startswith("A fox?")
        assert _until(ws, "timings")["to_first_sound_s"] >= 0


def test_a_storyteller_restart_mid_turn_only_delays_the_answer(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef321", "lang": "en"})
        _until(ws, "session")
        STATE["drop"] = 1
        ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
        assert _until(ws, "waiting")["for"] == "director"
        assert _until(ws, "reply")["text"] == "A fairy... yes."


def test_first_sentence_is_spoken_before_the_rest_is_written(client):
    STATE["first"] = "A fairy of silver light, yes."
    STATE["turn"] = {"reply": "A fairy of silver light, yes. My wings hum softly in the dark.",
                     "lang": "en", "voice": "female", "scene": {"setting": {"kind": "forest"}, "things": []},
                     "added": [], "changed": [], "removed": [], "effect": "sparkle"}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef654", "lang": "en"})
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
        got = _collect(ws, "timings")
        replies = [m["text"] for m in got if m["type"] == "reply"]
        clips = [m["text"] for m in got if m["type"] == "audio"]
        assert replies == [STATE["first"], STATE["turn"]["reply"]]
        assert clips == ["A fairy of silver light, yes.", "My wings hum softly in the dark."]


def test_a_long_first_sentence_is_cut_at_its_first_comma():
    he = "דרקון כחול נוחת לידי, והכתר שלו משתקף בעיניים שלי. אני מרגישה כוח חדש."
    assert main.split_for_speech(he) == ["דרקון כחול נוחת לידי,", "והכתר שלו משתקף בעיניים שלי.",
                                         "אני מרגישה כוח חדש."]
    short = "A fairy, yes. My wings hum softly in the dark night."
    assert main.split_for_speech(short) == [short]
    too_short_a_clause = "Snow falls, and the long night is quiet and cold and white."
    assert main.split_for_speech(too_short_a_clause) == [too_short_a_clause]


def test_words_said_while_the_dreamer_answers_come_next(client):
    import time
    seen = []
    real = main.Dreamer.director_events

    async def slow(self, text, lang_hint):
        seen.append(text)
        if len(seen) == 1:
            import asyncio
            await asyncio.sleep(0.3)            # the first answer is still being written
        async for ev in real(self, text, lang_hint):
            yield ev

    main.Dreamer.director_events = slow
    try:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "session": "abcdef777", "lang": "en"})
            _until(ws, "audio")
            ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
            time.sleep(0.05)
            ws.send_json({"type": "text", "text": "fly to", "lang": None})
            ws.send_json({"type": "text", "text": "the moon", "lang": None})
            assert _until(ws, "notice")["key"] == "busy"
            _until(ws, "timings")
            _until(ws, "timings")
    finally:
        main.Dreamer.director_events = real
    assert seen == ["you are a fairy", "fly to the moon"]


def test_a_bad_dream_id_gets_a_fresh_one_the_page_can_keep(client):
    sent = []
    real = main.Dreamer.director_events

    async def spy(self, text, lang_hint):
        sent.append(self.session)
        async for ev in real(self, text, lang_hint):
            yield ev

    main.Dreamer.director_events = spy
    try:
        for bad in ("../../etc/passwd", "<script>", "x", "abcdefg\n", 12345678, None):
            with client.websocket_connect("/ws") as ws:
                ws.send_json({"type": "hello", "session": bad, "lang": "en"})
                got = _until(ws, "session")
                assert got["session"] != bad and re.fullmatch(r"[A-Za-z0-9_-]{6,64}", got["session"])
                ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
                assert _until(ws, "reply")["text"] == "A fairy... yes."
                assert sent[-1] == got["session"]
        with client.websocket_connect("/ws") as ws:            # a good id is kept as it is
            ws.send_json({"type": "hello", "session": "good_id-123", "lang": "en"})
            assert _until(ws, "session")["session"] == "good_id-123"
    finally:
        main.Dreamer.director_events = real


def test_words_before_hello_still_reach_the_storyteller(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
        assert _until(ws, "reply")["text"] == "A fairy... yes."


def test_a_flood_of_words_while_busy_stays_one_turn_of_words(client):
    seen = []
    real = main.Dreamer.director_events

    async def slow(self, text, lang_hint):
        seen.append(text)
        if len(seen) == 1:
            import asyncio
            await asyncio.sleep(0.3)
        async for ev in real(self, text, lang_hint):
            yield ev

    main.Dreamer.director_events = slow
    try:
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"type": "hello", "session": "abcdef888", "lang": "en"})
            _until(ws, "audio")
            ws.send_json({"type": "text", "text": "you are a fairy", "lang": None})
            for _ in range(20):
                ws.send_json({"type": "text", "text": "moon " * 400, "lang": None})
            _until(ws, "timings")
            _until(ws, "timings")
    finally:
        main.Dreamer.director_events = real
    assert len(seen) == 2 and len(seen[1]) <= main.MAX_CHARS


def test_words_the_dream_left_out_fade_from_the_players_line(client):
    STATE["heard"] = "you are a … dragon"
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef321", "lang": "en"})
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "you are a f***ing dragon", "lang": None})
        lines = [m["text"] for m in _collect(ws, "timings") if m["type"] == "transcript"]
    assert lines == ["you are a f***ing dragon", "you are a … dragon"]


def test_hebrew_is_read_for_who_speaks_and_who_listens(client):
    STATE["spoken"] = []
    STATE["turn"] = {"reply": "אני מרגישה את הים. מה שלך?", "lang": "he", "voice": "female",
                     "listener": "female", "scene": {"self": {"form": "fairy"}, "things": []},
                     "added": [], "changed": [], "removed": [], "effect": "none"}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef654", "lang": "he"})
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "אני הולכת לים", "lang": "he"})
        _until(ws, "timings")
    spoken = [b for b in STATE["spoken"] if "הים" in b["text"]]
    assert spoken and all(b["speaker"] == 2 and b["listener"] == 2 for b in spoken)


def test_the_quiet_minute_follows_each_turn_and_more_is_asked_for(client, monkeypatch):
    monkeypatch.setattr(main, "DIRECT_AFTER_S", 0)
    monkeypatch.setattr(main, "DIRECT_EVERY_S", 0)
    STATE["directed"] = []
    STATE["direction"] = {"quest": "find the lost song", "shown": "find the lost song", "progress": 2,
                          "steps": 6, "fulfilled": False,
                          "next": [{"who": "t", "does": "glow", "to": ""}]}
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "hello", "session": "abcdef801", "lang": "en"})
        _until(ws, "audio")
        ws.send_json({"type": "text", "text": "you are a fairy in a forest", "lang": None})
        assert _until(ws, "writing")["on"] is True      # every page draws less while it is written
        assert _until(ws, "writing")["on"] is False
        beats = _until(ws, "beats")
        assert beats["next"] == [{"who": "t", "does": "glow", "to": ""}]
        assert beats["quest"] == "find the lost song" and beats["progress"] == 2 and beats["steps"] == 6
        ws.send_json({"type": "more"})                  # the page acted it out: the next minute
        _until(ws, "beats")
    assert [d["session_id"] for d in STATE["directed"]] == ["abcdef801", "abcdef801"]
