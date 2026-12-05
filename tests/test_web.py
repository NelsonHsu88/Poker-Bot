from fastapi.testclient import TestClient

from pokerbot.web.server import app

client = TestClient(app)


def test_index_and_meta():
    assert client.get("/").status_code == 200
    names = {b["name"] for b in client.get("/api/meta").json()["bots"]}
    assert {"pro", "cfr", "evolved", "tag", "jammer"} <= names


def test_analyze_a_flop_spot():
    seats = [{"cards": "AhKh"}, {"cards": "QsQd"}, {"cards": ""}, {"cards": "", "folded": True}]
    body = {"seats": seats, "hero": 0, "button": 3, "board": "Qh7h2c", "pot": 6, "to_call": 1, "iterations": 20_000}
    r = client.post("/api/analyze", json=body)
    assert r.status_code == 200
    data = r.json()
    assert data["hero"]["hand"] == "Ace high, flush draw"
    assert abs(sum(p["equity"] for p in data["players"]) - 1) < 1e-6
    advice = data["advice"]["cfr"]
    assert abs(advice["fold"] + advice["call"] + advice["raise"] - 1) < 1e-6
    assert data["spot"]["opponents"] == 2


def test_analyze_rejects_bad_input():
    seats = [{"cards": "AhKh"}, {"cards": "AhQd"}]
    r = client.post("/api/analyze", json={"seats": seats, "hero": 0, "board": ""})
    assert r.status_code == 400 and "twice" in r.json()["detail"]
    r = client.post("/api/analyze", json={"seats": [{"cards": "AhKh"}, {"cards": ""}], "hero": 0, "board": "2c3d"})
    assert r.status_code == 400


def test_hand_replay_and_simulation():
    events = client.post("/api/hand", json={"bots": ["pro", "tag", "maniac"], "seed": 3}).json()["events"]
    assert events[0]["type"] == "deal" and events[-1]["type"] == "result"
    actions = [e for e in events if e["type"] == "action"]
    assert actions and all("equity" in e["why"] for e in actions)
    assert all("policy" in e["why"] for e in actions if e["seat"] == 0)
    rows = client.post("/api/simulate", json={"bots": ["tag", "station", "random"], "hands": 300, "seed": 1}).json()["rows"]
    assert len(rows) == 3


def test_play_a_hand_against_bots():
    game = client.post("/api/play", json={"bots": ["you", "tag", "station"], "seed": 5}).json()
    state = client.post(f"/api/play/{game['id']}/deal?hint=true").json()
    for _ in range(30):
        if state["done"]:
            break
        assert "decision" in state and "policy" in state["hint"]
        state = client.post(f"/api/play/{game['id']}/act", json={"action": "c", "hint": True}).json()
    assert state["done"] and state["hands"] == 1
    hidden = state["events"][0]["holes"]
    assert hidden[0] is not None and (hidden[1] is None or state["events"][-2]["type"] == "showdown")
