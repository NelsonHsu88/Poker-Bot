"""Browser UI: analyse a spot, simulate bot tables, replay hands, and play against the bots."""

import os
import random
import threading
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..advisor import analyze
from ..bots import BOTS
from ..cards import card_str
from ..engine import BET_CAP, STREETS, hand_steps
from ..evaluator import hand_category
from ..strategy import N_STATS

STATIC = Path(__file__).parent / "static"
HUMAN = "you"
MAX_GAMES = 200

app = FastAPI(title="Poker Bot Lab")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _bot_list():
    hidden = {"evolved-v1", "counter"}
    out = []
    for name, factory in BOTS.items():
        if name in hidden:
            continue
        description = getattr(factory, "description", "") or {
            "evolved": "Genetic-algorithm champion with opponent reads (14 genes).",
        }.get(name, "")
        out.append({"name": name, "description": description})
    return out


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/meta")
def meta():
    return {"bots": _bot_list(), "streets": STREETS}


class Seat(BaseModel):
    name: str = ""
    cards: str = ""
    folded: bool = False


class AnalyzeRequest(BaseModel):
    seats: list[Seat]
    hero: int
    button: int = 0
    board: str = ""
    pot: float = 0.0
    to_call: float = 0.0
    big_blind: float = 1.0
    bets: Optional[int] = None
    initiative: bool = False
    iterations: int = Field(100_000, ge=1_000, le=2_000_000)
    style: str = "balanced"


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest):
    try:
        return analyze(
            [s.model_dump() for s in req.seats], req.hero, req.button, req.board, req.pot, req.to_call,
            req.big_blind, req.bets, req.initiative, req.iterations, style=req.style,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/tracker/advice")
def api_tracker_advice(req: AnalyzeRequest):
    """Advice for your turn in a recorded hand, adjusted by the history of the opponents still in it."""
    from .. import tracker

    stats = tracker.player_stats(tracker.load()["hands"])
    names = [s.name for i, s in enumerate(req.seats) if i != req.hero and not s.folded]
    reads = tracker.reads(names, stats)
    try:
        out = analyze(
            [s.model_dump() for s in req.seats], req.hero, req.button, req.board, req.pot, req.to_call,
            req.big_blind, req.bets, req.initiative, req.iterations, reads=reads,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    out["reads"] = reads
    return out


def _tracker_state():
    from .. import tracker

    hands = tracker.load()["hands"]
    summaries = [
        {
            "id": h["id"], "time": h.get("time"), "hero": h.get("hero"), "board": h.get("board", ""),
            "players": [p["name"] for p in h["players"]], "hero_cards": h["players"][h["hero"]].get("cards", "") if h.get("hero") is not None else "",
            "winners": [h["players"][w]["name"] for w in h.get("winners", [])], "net": h.get("net", {}), "pot": h.get("pot", 0.0),
        }
        for h in hands[-100:][::-1]
    ]
    return {"hands": summaries, "total_hands": len(hands), "players": tracker.player_stats(hands), "path": str(tracker.data_path())}


@app.get("/api/tracker")
def api_tracker():
    return _tracker_state()


@app.post("/api/tracker/hands")
def api_tracker_save(hand: dict):
    from .. import tracker

    try:
        tracker.save_hand(hand)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, f"can't save this hand: {e}")
    return _tracker_state()


@app.delete("/api/tracker")
def api_tracker_clear():
    from .. import tracker

    tracker.clear()
    return _tracker_state()


class ShowdownRequest(BaseModel):
    board: str
    holes: dict[int, str]


@app.post("/api/showdown")
def api_showdown(req: ShowdownRequest):
    from .. import tracker

    try:
        return {"hands": tracker.showdown(req.board, req.holes)}
    except ValueError as e:
        raise HTTPException(400, str(e))


class TableRequest(BaseModel):
    bots: list[str]
    hands: int = Field(10_000, ge=100, le=500_000)
    seed: Optional[int] = None


def _check_bots(names, allow_human=False):
    if not 3 <= len(names) <= 9:
        raise HTTPException(400, "the simulator needs 3 to 9 seats")
    for name in names:
        if name not in BOTS and not (allow_human and name == HUMAN):
            raise HTTPException(400, f"unknown bot {name!r}")


@app.post("/api/simulate")
def api_simulate(req: TableRequest):
    from ..simulate import simulate

    _check_bots(req.bots)
    workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    seed = random.getrandbits(31) if req.seed is None else req.seed
    stats = simulate(req.bots, req.hands, workers if req.hands >= 20_000 else 1, seed, chunk=min(25_000, max(1_000, req.hands // workers)))
    rows = []
    for s in stats:
        row = s.as_row()
        rows.append({"label": s.label, "bb100": s.bb_per_100, "ci95": s.ci95, "vpip": row["VPIP%"], "pfr": row["PFR%"], "wsd": row["WSD%"], "hands": s.hands})
    return {"rows": rows, "hands": req.hands, "seed": seed}


def explain(bot, obs):
    """What a bot sees and, for the CFR bot, the probabilities it mixes over."""
    info = {"equity": obs.equity(), "pot_odds": obs.pot_odds, "opponents": obs.num_opponents}
    probabilities = getattr(bot, "probabilities", None)
    if probabilities is not None:
        p = probabilities(obs)
        info["policy"] = {"fold": float(p[0]), "call": float(p[1]), "raise": float(p[2])}
    return info


def _event_json(event, reveal_seats=None):
    e = dict(event)
    if e["type"] == "deal":
        e["holes"] = [
            [card_str(c) for c in h] if reveal_seats is None or i in reveal_seats else None for i, h in enumerate(e["holes"])
        ]
    if "board" in e:
        e["board"] = [card_str(c) for c in e["board"]]
    if e["type"] == "showdown":
        e["hands"] = {int(i): [card_str(c) for c in h] for i, h in e["hands"].items()}
        e["strengths"] = {int(i): hand_category(s) for i, s in e["strengths"].items()}
        e["winners"] = [int(w) for w in e["winners"]]
    return e


@app.post("/api/hand")
def api_hand(req: TableRequest):
    """Deal one hand between bots and return every event with each bot's reasoning."""
    _check_bots(req.bots)
    seed = random.getrandbits(31) if req.seed is None else req.seed
    rng = random.Random(seed)
    bots = [BOTS[name]() for name in req.bots]
    n = len(bots)
    events = []
    reasons = {}

    def log(event):
        if event["type"] == "action" and event["seat"] in reasons:
            event = {**event, "why": reasons.pop(event["seat"])}
        events.append(event)

    steps = hand_steps(n, rng.randrange(n), rng, np.zeros((n, N_STATS)), log)
    try:
        seat, obs = next(steps)
        while True:
            reasons[seat] = explain(bots[seat], obs)
            seat, obs = steps.send(bots[seat].act(obs))
    except StopIteration:
        pass
    return {"events": [_event_json(e) for e in events], "seed": seed}


class Game:
    """A running table where one seat is a person and the rest are bots."""

    def __init__(self, names, seed):
        self.names = names
        self.hero = names.index(HUMAN)
        self.bots = [None if name == HUMAN else BOTS[name]() for name in names]
        self.n = len(names)
        self.rng = random.Random(seed)
        self.stats = np.zeros((self.n, N_STATS))
        self.button = self.rng.randrange(self.n)
        self.totals = [0.0] * self.n
        self.hands = 0
        self.lock = threading.Lock()
        self.steps = None
        self.events = []
        self.waiting = None
        self.done = True
        self.hint_bot = BOTS["pro"]()

    def deal(self):
        self.events = []
        self.done = False
        self.steps = hand_steps(self.n, self.button, self.rng, self.stats, self.events.append)
        self._run(next(self.steps))

    def act(self, action):
        if self.done or self.waiting is None:
            raise HTTPException(400, "no decision is waiting; deal a new hand")
        self.waiting = None
        try:
            self._run(self.steps.send(action))
        except StopIteration as stop:
            self._finish(stop.value)

    def _run(self, item):
        try:
            while True:
                seat, obs = item
                if seat == self.hero:
                    self.waiting = obs
                    return
                item = self.steps.send(self.bots[seat].act(obs))
        except StopIteration as stop:
            self._finish(stop.value)

    def _finish(self, result):
        self.done = True
        self.waiting = None
        for i, bot in enumerate(self.bots):
            if bot is not None and hasattr(bot, "end_hand"):
                bot.end_hand(result.net[i])
        for i in range(self.n):
            self.totals[i] += result.net[i]
        self.hands += 1
        self.button = (self.button + 1) % self.n

    def edit(self, op, seat=None, bot=None):
        """Change the lineup between hands; players who stay keep their totals."""
        if not self.done:
            raise HTTPException(400, "finish the hand before changing seats")
        names = list(self.names)
        if op == "add":
            names.append(bot)
        elif op in ("remove", "set"):
            if seat is None or not 0 <= seat < self.n:
                raise HTTPException(400, "no such seat")
            if seat == self.hero:
                raise HTTPException(400, "you can't remove or replace your own seat")
            if op == "remove":
                names.pop(seat)
            else:
                names[seat] = bot
        else:
            raise HTTPException(400, "op must be add, remove or set")
        if op != "remove" and (bot == HUMAN or bot not in BOTS):
            raise HTTPException(400, f"unknown bot {bot!r}")
        _check_bots(names, allow_human=True)
        if op == "add":
            self.bots.append(BOTS[bot]())
            self.stats = np.vstack([self.stats, np.zeros((1, N_STATS))])
            self.totals.append(0.0)
        elif op == "remove":
            self.bots.pop(seat)
            self.stats = np.delete(self.stats, seat, axis=0)
            self.totals.pop(seat)
            if self.button > seat:
                self.button -= 1
        else:
            self.bots[seat] = BOTS[bot]()
            self.stats[seat] = 0.0
            self.totals[seat] = 0.0
        self.names = names
        self.n = len(names)
        self.hero = names.index(HUMAN)
        self.button %= self.n
        self.events = []

    def state(self, hint=False):
        reveal = {self.hero}
        out = {
            "seats": self.names,
            "hero": self.hero,
            "totals": self.totals,
            "hands": self.hands,
            "done": self.done,
            "events": [_event_json(e, reveal) for e in self.events],
        }
        obs = self.waiting
        if obs is not None:
            out["decision"] = {
                "to_call": obs.to_call,
                "pot": obs.pot,
                "bet_size": obs.bet_size,
                "can_raise": obs.can_raise,
                "street": STREETS[obs.street],
                "labels": {
                    "call": "Call" if obs.to_call > 0 else "Check",
                    "raise": ("Raise" if obs.num_bets > 0 else "Bet") if obs.num_bets < BET_CAP else None,
                },
            }
            if hint:
                out["hint"] = explain(self.hint_bot, obs) if self.hint_bot else {"equity": obs.equity()}
        return out


GAMES: dict[str, Game] = {}


class NewGame(BaseModel):
    bots: list[str]
    seed: Optional[int] = None


class Act(BaseModel):
    action: str
    hint: bool = False


def _game(game_id):
    game = GAMES.get(game_id)
    if game is None:
        raise HTTPException(404, "game not found; start a new one")
    return game


@app.post("/api/play")
def api_play_new(req: NewGame):
    _check_bots(req.bots, allow_human=True)
    if req.bots.count(HUMAN) != 1:
        raise HTTPException(400, "exactly one seat must be you")
    if len(GAMES) >= MAX_GAMES:
        GAMES.pop(next(iter(GAMES)))
    game_id = uuid.uuid4().hex
    GAMES[game_id] = Game(req.bots, random.getrandbits(31) if req.seed is None else req.seed)
    return {"id": game_id, **GAMES[game_id].state()}


@app.post("/api/play/{game_id}/deal")
def api_play_deal(game_id: str, hint: bool = False):
    game = _game(game_id)
    with game.lock:
        game.deal()
        return game.state(hint)


class SeatEdit(BaseModel):
    op: str
    seat: Optional[int] = None
    bot: Optional[str] = None


@app.post("/api/play/{game_id}/seats")
def api_play_seats(game_id: str, req: SeatEdit):
    game = _game(game_id)
    with game.lock:
        game.edit(req.op, req.seat, req.bot)
        return game.state()


@app.post("/api/play/{game_id}/act")
def api_play_act(game_id: str, req: Act):
    if req.action not in ("f", "c", "r"):
        raise HTTPException(400, "action must be f, c or r")
    game = _game(game_id)
    with game.lock:
        game.act(req.action)
        return game.state(req.hint)


@app.get("/api/play/{game_id}")
def api_play_state(game_id: str, hint: bool = False):
    game = _game(game_id)
    with game.lock:
        return game.state(hint)


def run(host="127.0.0.1", port=8000, open_browser=True):
    import uvicorn

    if open_browser:
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
