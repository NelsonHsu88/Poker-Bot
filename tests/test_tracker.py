from fastapi.testclient import TestClient

from pokerbot import tracker
from pokerbot.advisor import analyze
from pokerbot.web.server import app

client = TestClient(app)


def _hand(actions, winners, showdown=(), names=("You", "Bob", "Cat")):
    return {
        "players": [{"name": n, "stack": 100, "cards": ""} for n in names],
        "hero": 0, "button": 0, "blinds": [0.5, 1], "start_pot": 0, "board": "",
        "actions": actions, "winners": list(winners), "showdown": list(showdown), "pot": 10,
        "net": {"You": -5, "Bob": 5, "Cat": 0},
    }


def a(street, seat, action, facing=0.0):
    return {"street": street, "seat": seat, "action": action, "facing": facing}


def test_save_load_and_clear(tmp_path, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "h.json"))
    assert tracker.load() == {"hands": []}
    first = tracker.save_hand(_hand([a(0, 0, "fold", 1)], [1]))
    second = tracker.save_hand(_hand([a(0, 0, "call", 1)], [2]))
    assert (first["id"], second["id"]) == (1, 2)
    assert [h["id"] for h in tracker.load()["hands"]] == [1, 2]
    tracker.clear()
    assert tracker.load()["hands"] == []


def test_save_rejects_bad_hands(tmp_path, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "h.json"))
    bad = _hand([], [0], names=("A", "A", "B"))
    r = client.post("/api/tracker/hands", json=bad)
    assert r.status_code == 400 and "different name" in r.json()["detail"]
    r = client.post("/api/tracker/hands", json=_hand([a(0, 7, "call")], [0]))
    assert r.status_code == 400


def test_player_stats_counts():
    hands = [
        _hand([a(0, 1, "raise", 1), a(0, 2, "call", 2), a(0, 0, "fold", 3),
               a(1, 2, "check"), a(1, 1, "bet"), a(1, 2, "call", 1),
               a(3, 2, "check"), a(3, 1, "bet"), a(3, 2, "call", 2)], winners=[2], showdown=[1, 2]),
        _hand([a(0, 1, "call", 1), a(0, 2, "fold", 1), a(0, 0, "check"),
               a(1, 0, "bet"), a(1, 1, "fold", 1)], winners=[0]),
    ]
    s = tracker.player_stats(hands)
    bob, cat, you = s["Bob"], s["Cat"], s["You"]
    assert bob["hands"] == 2 and bob["vpip"] == 2 and bob["pfr"] == 1
    assert bob["caught_bluffing"] == 1 and bob["showdowns"] == 1 and bob["won_showdown"] == 0
    assert bob["aggression"] == 2 / 3 and bob["fold_to_bet"] == 1.0
    assert cat["vpip"] == 1 and cat["won_showdown"] == 1 and cat["caught_bluffing"] == 0
    assert cat["fold_to_bet"] == 0.0 and cat["aggression"] == 0.0
    assert you["vpip"] == 0 and you["looseness"] == 0.0
    assert bob["net"] == 10 and you["net"] == -10


def test_reads_start_neutral_and_shrink():
    fold0, aggr0 = tracker.neutral_reads()
    r = tracker.reads(["Nobody"], {})
    assert r["fold_to_bet"] == fold0 and r["aggression"] == aggr0 and r["observed_actions"] == 0
    stats = {"Bob": {"counts": [0, 0, 4, 4, 4, 4]}}
    few = tracker.reads(["Bob"], stats)
    assert fold0 < few["fold_to_bet"] < 1 and aggr0 < few["aggression"] < 1
    many = tracker.reads(["Bob"], {"Bob": {"counts": [0, 0, 400, 400, 400, 400]}})
    assert many["fold_to_bet"] > 0.98 and many["observed_actions"] == 800


def test_reads_change_the_advice():
    seats = [{"name": "You", "cards": "Ah9c"}, {"name": "Bob", "cards": ""}]
    spot = dict(seats=seats, hero=0, button=0, board="Kd8s4h2c7d", pot=10, to_call=2, bets=1, iterations=20_000, seed=1)
    neutral = analyze(**spot, reads=tracker.reads(["Bob"], {}))["advice"]["pro"]
    bluffer = analyze(**spot, reads=tracker.reads(["Bob"], {"Bob": {"counts": [10, 9, 8, 1, 30, 22]}}))["advice"]["pro"]
    assert bluffer["style"] == "reads"
    assert bluffer["call"] > neutral["call"]


def test_showdown_endpoint():
    r = client.post("/api/showdown", json={"board": "2c7d9hJsKd", "holes": {"0": "AhAd", "1": "KhKs"}})
    hands = r.json()["hands"]
    assert hands["1"]["strength"] > hands["0"]["strength"] and hands["1"]["hand"] == "Three of a kind"
    r = client.post("/api/showdown", json={"board": "2c7d9hJsKd", "holes": {"0": "AhKd"}})
    assert r.status_code == 400 and "twice" in r.json()["detail"]
    r = client.post("/api/showdown", json={"board": "2c7d9h", "holes": {"0": "AhAd"}})
    assert r.status_code == 400


def test_tracker_endpoints_and_advice(tmp_path, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "h.json"))
    assert client.get("/api/tracker").json()["total_hands"] == 0
    for _ in range(3):
        hand = _hand([a(0, 1, "raise", 1), a(0, 0, "call", 1), a(1, 1, "bet"), a(1, 0, "call", 1),
                      a(3, 1, "bet"), a(3, 0, "call", 2)], winners=[0], showdown=[0, 1])
        state = client.post("/api/tracker/hands", json=hand).json()
    assert state["total_hands"] == 3 and state["hands"][0]["id"] == 3
    assert state["players"]["Bob"]["caught_bluffing"] == 3 and state["hands"][0]["winners"] == ["You"]
    body = {"seats": [{"name": "You", "cards": "AhKh"}, {"name": "Bob"}, {"name": "Cat", "folded": True}],
            "hero": 0, "button": 0, "board": "Qh7h2c", "pot": 6, "to_call": 1, "iterations": 5_000}
    r = client.post("/api/tracker/advice", json=body).json()
    assert r["reads"]["observed_actions"] == 6 and r["reads"]["aggression"] > r["reads"]["neutral"]["aggression"]
    assert r["advice"]["pro"]["style"] == "reads"
    assert client.delete("/api/tracker").json()["total_hands"] == 0
