"""Hand history for hands you record yourself, and the player reads built from it.

Every recorded hand is appended to a JSON file (POKERBOT_DATA, default ~/.pokerbot/history.json).
From that history each named player gets the same three reads the bots keep at the table
(strategy.py): how loose they are preflop, how often they fold to a bet after the flop,
and how aggressive they are after the flop. Unlike the bots, the reads here are shrunk toward
the values the pro bot treats as normal, so an unknown player leaves the advice unchanged. The pro bot's advice uses the reads of the
opponents still in the hand, so a player who keeps betting and raising gets called down
more, and one who folds too much gets bluffed more.
"""

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from .cards import parse_cards
from .evaluator import evaluate, hand_category
from .strategy import AGGR0, FOLD0, LOOSE0, N_STATS

ACTIONS = ("fold", "check", "call", "bet", "raise")
_LOCK = threading.Lock()
READ_PRIOR = 6.0


def data_path():
    return Path(os.environ.get("POKERBOT_DATA", Path.home() / ".pokerbot" / "history.json"))


def load(path=None):
    path = Path(path or data_path())
    if not path.exists():
        return {"hands": []}
    return json.loads(path.read_text())


def _write(data, path=None):
    path = Path(path or data_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def validate(hand):
    players = hand.get("players")
    if not isinstance(players, list) or not 2 <= len(players) <= 10:
        raise ValueError("a hand needs 2 to 10 players")
    names = [p.get("name", "").strip() for p in players]
    if any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError("every player needs a different name")
    for a in hand.get("actions", []):
        if a.get("action") not in ACTIONS or not 0 <= a.get("seat", -1) < len(players):
            raise ValueError("bad action in hand")
        if a.get("street") not in (0, 1, 2, 3):
            raise ValueError("bad street in hand")


def save_hand(hand, path=None):
    validate(hand)
    with _LOCK:
        data = load(path)
        record = dict(hand)
        record["id"] = (data["hands"][-1]["id"] + 1) if data["hands"] else 1
        record["time"] = time.time()
        data["hands"].append(record)
        _write(data, path)
    return record


def clear(path=None):
    with _LOCK:
        _write({"hands": []}, path)


def player_stats(hands):
    """Per player name: raw read counters (strategy.record layout) and HUD numbers."""
    out = {}

    def entry(name):
        if name not in out:
            out[name] = {
                "counts": [0.0] * N_STATS, "hands": 0, "vpip": 0, "pfr": 0, "saw_flop": 0, "showdowns": 0,
                "won_showdown": 0, "caught_bluffing": 0, "net": 0.0,
            }
        return out[name]

    for hand in hands:
        players = hand["players"]
        names = [p["name"] for p in players]
        for p in players:
            e = entry(p["name"])
            e["hands"] += 1
            e["net"] += float(hand.get("net", {}).get(p["name"], 0.0))
        vpip, pfr, flop = set(), set(), set()
        river_aggr = None
        for a in hand.get("actions", []):
            seat, street, action, facing = a["seat"], a["street"], a["action"], float(a.get("facing", 0.0))
            c = entry(names[seat])["counts"]
            if street == 0:
                if action in ("call", "bet", "raise"):
                    vpip.add(seat)
                if action in ("bet", "raise"):
                    pfr.add(seat)
                if facing > 0:
                    c[0] += 1
                    if action != "fold":
                        c[1] += 1
            else:
                flop.add(seat)
                c[4] += 1
                if action in ("bet", "raise"):
                    c[5] += 1
                if facing > 0:
                    c[2] += 1
                    if action == "fold":
                        c[3] += 1
                if street == 3 and action in ("bet", "raise"):
                    river_aggr = seat
        for seat in vpip:
            entry(names[seat])["vpip"] += 1
        for seat in pfr:
            entry(names[seat])["pfr"] += 1
        for seat in flop:
            entry(names[seat])["saw_flop"] += 1
        shown = hand.get("showdown") or []
        winners = set(hand.get("winners") or [])
        for seat in shown:
            e = entry(names[seat])
            e["showdowns"] += 1
            if seat in winners:
                e["won_showdown"] += 1
            elif seat == river_aggr:
                e["caught_bluffing"] += 1
    for e in out.values():
        c = e["counts"]
        n = max(e["hands"], 1)
        e["vpip_pct"] = e["vpip"] / n
        e["pfr_pct"] = e["pfr"] / n
        e["aggression"] = c[5] / c[4] if c[4] else None
        e["fold_to_bet"] = c[3] / c[2] if c[2] else None
        e["looseness"] = c[1] / c[0] if c[0] else None
        e["net"] = round(e["net"], 2)
    return out


def neutral_reads():
    """Fold-to-bet and aggression at which the pro bot leaves the blueprint alone."""
    from .pro import PRO_PATH, load_pro_params

    if PRO_PATH.exists():
        w = load_pro_params()
        return float(w[5]), float(w[6])
    return FOLD0, AGGR0


def reads(names, stats, prior=READ_PRIOR):
    """(looseness, fold-to-bet, aggression) averaged over the named opponents.

    Each rate is shrunk toward the value the pro bot treats as normal, worth `prior` imaginary
    observations, so a player with no history changes nothing and a few hands only nudge it.
    """
    fold0, aggr0 = neutral_reads()
    loose = fold = aggr = 0.0
    observed = 0
    for name in names:
        c = stats[name]["counts"] if name in stats else [0.0] * N_STATS
        loose += (c[1] + LOOSE0 * prior) / (c[0] + prior)
        fold += (c[3] + fold0 * prior) / (c[2] + prior)
        aggr += (c[5] + aggr0 * prior) / (c[4] + prior)
        observed += int(c[2] + c[4])
    k = max(len(names), 1)
    if not names:
        loose, fold, aggr = LOOSE0, fold0, aggr0
    return {
        "looseness": loose / k, "fold_to_bet": fold / k, "aggression": aggr / k, "observed_actions": observed,
        "neutral": {"fold_to_bet": fold0, "aggression": aggr0},
    }


def showdown(board, holes):
    """Strength and hand name of each seat's best hand; holes maps seat -> "AhKh"."""
    board_cards = parse_cards(board)
    if len(board_cards) != 5:
        raise ValueError("the showdown needs all five board cards")
    out = {}
    seen = set(board_cards)
    for seat, text in holes.items():
        cards = parse_cards(text)
        if len(cards) != 2:
            raise ValueError(f"seat {int(seat) + 1} needs two cards")
        if seen & set(cards) or cards[0] == cards[1]:
            raise ValueError("a card appears twice")
        seen |= set(cards)
        strength = int(evaluate(np.array(cards + board_cards, np.int64)))
        out[int(seat)] = {"strength": strength, "hand": hand_category(strength)}
    return out
