"""Analyse one spot at a real table: equities, pot odds, and what the trained bots would do.

Amounts can be in any unit (chips, dollars, big blinds); `big_blind` converts them to the
big blinds the bots were trained in. The bots play fixed-limit hold'em, where a bet is 1
big blind preflop and on the flop and 2 on the turn and river, so their advice is most
faithful when the bets you enter are about that size.
"""

import numpy as np

from .cards import card_str, parse_cards
from .engine import BET_SIZES, STREETS
from .equity import equity
from .evaluator import evaluate
from .preflop import CLASS_NAMES, class_index, equity_grid

STREET_BY_BOARD = {0: 0, 3: 1, 4: 2, 5: 3}
STYLES = {
    "balanced": None,
    "station": (0.05, 0.05),
    "aggressive": (0.25, 0.75),
    "tight": (0.7, 0.25),
}
POSITION_LABELS = ("UTG", "CO", "BTN", "SB", "BB")


def _cards(text):
    return parse_cards(text) if text else []


def position_label(offset, n):
    if offset == 0:
        return "BTN"
    if offset == 1:
        return "SB"
    if offset == 2:
        return "BB"
    if offset == n - 1:
        return "CO"
    return "UTG" if offset == 3 else f"UTG+{offset - 3}"


RANK_NAMES = ("Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Jack", "Queen", "King", "Ace")
PLURAL = ("Twos", "Threes", "Fours", "Fives", "Sixes", "Sevens", "Eights", "Nines", "Tens", "Jacks", "Queens", "Kings", "Aces")


def describe_hand(hole, board):
    """Plain-English made hand plus any draws, like "Pair of Queens, flush draw"."""
    cards = list(hole) + list(board)
    s = evaluate(np.array(cards, np.int64))
    cat, a, b = s >> 20, (s >> 16) & 15, (s >> 12) & 15
    made = (
        f"{RANK_NAMES[a]} high",
        f"Pair of {PLURAL[a]}",
        f"Two pair, {PLURAL[a]} and {PLURAL[b]}",
        f"Three {PLURAL[a]}",
        f"Straight, {RANK_NAMES[a]} high",
        f"Flush, {RANK_NAMES[(s >> 16) & 15]} high",
        f"Full house, {PLURAL[a]} full of {PLURAL[b]}",
        f"Four {PLURAL[a]}",
        "Royal flush" if a == 12 else f"Straight flush, {RANK_NAMES[a]} high",
    )[cat]
    if cat == 0:
        made = f"{RANK_NAMES[(s >> 16) & 15]} high"
    draws = []
    if len(board) < 5 and cat < 5:
        for suit in range(4):
            if sum(1 for c in cards if c & 3 == suit) == 4 and any(c & 3 == suit for c in hole):
                draws.append("flush draw")
    if len(board) < 5 and cat < 4:
        ranks = {c >> 2 for c in cards}
        outs = 0
        for r in range(13):
            if r in ranks:
                continue
            extra = np.array(cards + [r * 4 + (0 if (r * 4) not in cards else 1)], np.int64)
            if evaluate(extra) >> 20 == 4:
                outs += 1
        if outs >= 2:
            draws.append("open-ended straight draw")
        elif outs == 1:
            draws.append("gutshot straight draw")
    return ", ".join([made] + draws)


def infer_bets(street, to_call_bb, bet_bb):
    """Bets already made this street, guessed from the amount to call; preflop the big blind counts as one."""
    if street == 0:
        return int(min(4, max(1, round(to_call_bb / bet_bb))))
    return int(min(4, max(0, round(to_call_bb / bet_bb))))


def analyze(seats, hero, button, board="", pot=0.0, to_call=0.0, big_blind=1.0, bets=None, initiative=False,
            iterations=100_000, seed=None, style="balanced", reads=None):
    """seats: list of {"name", "cards" (like "AsKd" or ""), "folded"}; hero and button are seat indexes.

    style says how the opponents play (a key of STYLES); the pro bot adjusts for it. reads, when
    given, are measured opponent tendencies ({"fold_to_bet", "aggression"}) and replace the style.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}")
    n = len(seats)
    if not 2 <= n <= 10:
        raise ValueError("a table needs 2 to 10 seats")
    hands = [_cards(s.get("cards", "")) for s in seats]
    board_cards = _cards(board)
    if len(board_cards) not in STREET_BY_BOARD:
        raise ValueError("the board needs 0, 3, 4 or 5 cards")
    if len(hands[hero]) != 2:
        raise ValueError("pick your two hole cards first")
    if seats[hero].get("folded"):
        raise ValueError("you can't analyse a hand you folded")
    for i, h in enumerate(hands):
        if len(h) not in (0, 2):
            raise ValueError(f"{seats[i].get('name', f'seat {i + 1}')} needs two cards or none")
    every = [c for h in hands for c in h] + board_cards
    if len(set(every)) != len(every):
        raise ValueError("the same card is used twice")
    if pot < 0 or to_call < 0 or big_blind <= 0:
        raise ValueError("pot and bet must be positive and the big blind above zero")

    active = [i for i in range(n) if not seats[i].get("folded")]
    if len(active) < 2:
        raise ValueError("at least one opponent must still be in the hand")
    known = [i for i in active if hands[i]]
    unknown = [i for i in active if not hands[i]]
    results = equity([card_str(hands[i][0]) + card_str(hands[i][1]) for i in known], board, len(unknown), iterations, seed)
    by_seat = {i: r for i, r in zip(known, results)}
    rest = max(0.0, 1.0 - sum(r["equity"] for r in results))
    players = []
    for i in active:
        r = by_seat.get(i)
        players.append(
            {
                "seat": i,
                "name": seats[i].get("name", f"Seat {i + 1}"),
                "cards": seats[i].get("cards", ""),
                "equity": r["equity"] if r else rest / len(unknown),
                "win": r["win"] if r else None,
                "tie": r["tie"] if r else None,
                "random_hand": r is None,
            }
        )

    street = STREET_BY_BOARD[len(board_cards)]
    hero_hole = hands[hero]
    hero_eq = by_seat[hero]["equity"]
    n_opp = len(active) - 1
    vs_random = equity([seats[hero]["cards"]], board, n_opp, max(20_000, iterations // 5), seed)[0]["equity"]
    required = to_call / (pot + to_call) if to_call > 0 else 0.0
    ev_call = hero_eq * (pot + to_call) - to_call
    bet_bb = BET_SIZES[street]
    pot_bb, call_bb = pot / big_blind, to_call / big_blind
    num_bets = infer_bets(street, call_bb, bet_bb) if bets is None else int(bets)
    offset = (hero - button) % n
    order = (hero - button - 1) % n
    behind = sum(1 for p in active if p != hero and (p - button - 1) % n > order) if street else 0

    if len(board_cards) >= 3:
        made = describe_hand(hero_hole, board_cards)
    else:
        made = CLASS_NAMES[class_index(*hero_hole)]

    spot = {
        "street": STREETS[street],
        "position": position_label(offset, n),
        "opponents": n_opp,
        "behind": behind,
        "bets_this_street": num_bets,
        "pot_bb": pot_bb,
        "to_call_bb": call_bb,
        "initiative": bool(initiative),
    }
    advice = bot_advice(hero_hole, board_cards, street, offset, n, n_opp, num_bets, call_bb, bet_bb, pot_bb, behind, initiative, vs_random,
                        style, reads)

    if to_call > 0:
        if hero_eq > 2 * required and hero_eq > 1.3 / (n_opp + 1):
            verdict = "Raise: your equity is more than double what the price requires."
        elif hero_eq > required:
            verdict = f"Call: you need {required:.0%} equity and have {hero_eq:.0%}."
        else:
            verdict = f"Fold: you need {required:.0%} equity but have only {hero_eq:.0%}."
        if num_bets >= 2 and unknown:
            verdict += " Equity is against random hands, and players who bet and raise usually hold better, so your real share is lower."
    else:
        verdict = (
            "Bet: you are ahead of a fair share of the pot."
            if hero_eq > 1.2 / (n_opp + 1)
            else "Check: your hand is below a fair share of the pot."
        )

    return {
        "players": players,
        "hero": {
            "seat": hero,
            "hand": made,
            "equity": hero_eq,
            "equity_vs_random": vs_random,
            "fair_share": 1 / (n_opp + 1),
            "required_equity": required,
            "ev_call": ev_call,
            "ev_call_bb": ev_call / big_blind,
            "math_verdict": verdict,
        },
        "spot": spot,
        "advice": advice,
        "iterations": iterations,
    }


def bot_advice(hole, board, street, offset, n, n_opp, num_bets, call_bb, bet_bb, pot_bb, behind, initiative, vs_random,
               style="balanced", reads=None):
    from .cfr import POLICY_PATH, action_probabilities, hand_bucket, load_policy, pro_adjust
    from .pro import PRO_PATH, load_pro_params

    out = {}
    if POLICY_PATH.exists():
        policy = load_policy()
        bucket = hand_bucket(tuple(hole), tuple(board), policy, seed=1)
        probs, visits = action_probabilities(
            policy, street, bucket, offset, n, n_opp, num_bets, call_bb, bet_bb, pot_bb, behind, int(bool(initiative))
        )
        out["cfr"] = {
            "fold": float(probs[0]),
            "call": float(probs[1]),
            "raise": float(probs[2]),
            "visits": visits,
            "bucket": int(bucket),
        }
        if PRO_PATH.exists():
            w = load_pro_params()
            if reads:
                fold, aggr = float(reads["fold_to_bet"]), float(reads["aggression"])
            else:
                fold, aggr = STYLES[style] or (w[5], w[6])
            p = pro_adjust(probs[0], probs[1], probs[2], street, vs_random, n_opp, call_bb, pot_bb, num_bets < 4, fold, aggr, w)
            out["pro"] = {"fold": float(p[0]), "call": float(p[1]), "raise": float(p[2]), "style": "reads" if reads else style}
    if street == 0:
        pre = float(equity_grid(min(max(n_opp, 1), 4))[class_index(*hole)])
        out["preflop_equity_vs_random"] = pre
    out["labels"] = {"fold": "Fold", "call": "Check" if call_bb <= 0 else "Call", "raise": "Bet" if num_bets == 0 else "Raise"}
    return out
