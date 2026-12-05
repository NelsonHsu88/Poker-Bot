"""Fixed-limit Texas hold'em for 3 to 9 bots, measured in big blinds.

Blinds are 0.5/1, bets are 1 preflop and on the flop and 2 on the turn and river,
and each street is capped at 4 bets. Stacks are unlimited, so nobody is ever all-in.

Pass the same `stats` array (shape (players, N_STATS)) to consecutive hands to let
bots read each other: every action is recorded and each Observation carries the
looseness, fold rate and aggression of the opponents still in the hand. Bots with an
`end_hand(net)` method are told their result after every hand.
"""

import random
from dataclasses import dataclass, field

import numpy as np

from .equity import hand_equity
from .evaluator import evaluate
from .preflop import preflop_equity
from .strategy import CALL, FOLD, N_STATS, RAISE, STATS_DECAY, opponent_features, record

SMALL_BLIND = 0.5
BIG_BLIND = 1.0
BET_SIZES = (1.0, 1.0, 2.0, 2.0)
BET_CAP = 4
STREETS = ("preflop", "flop", "turn", "river")
BOARD_SIZES = (0, 3, 4, 5)
POSTFLOP_SAMPLES = 200


@dataclass
class Observation:
    seat: int
    position: int
    num_players: int
    hole: tuple
    board: tuple
    street: int
    pot: float
    to_call: float
    bet_size: float
    can_raise: bool
    num_opponents: int
    num_bets: int
    behind: int
    initiative: int
    rng: random.Random
    opp_loose: float
    opp_fold: float
    opp_aggr: float
    _cache: dict = field(repr=False)

    def equity(self) -> float:
        """Pot share against the remaining opponents holding random hands."""
        key = (self.hole, self.street, self.num_opponents)
        if key not in self._cache:
            if self.street == 0:
                value = preflop_equity(self.hole, self.num_opponents)
            else:
                value = hand_equity(
                    self.hole, self.board, self.num_opponents, POSTFLOP_SAMPLES, self.rng.getrandbits(31)
                )
            self._cache[key] = value
        return self._cache[key]

    @property
    def edge(self) -> float:
        """Equity relative to a fair share: 1.0 is average, 2.0 is twice the fair share."""
        return self.equity() * (self.num_opponents + 1)

    @property
    def pot_odds(self) -> float:
        return self.to_call / (self.pot + self.to_call) if self.to_call > 0 else 0.0


@dataclass
class HandResult:
    net: list
    vpip: list
    pfr: list
    showdown: list
    won_showdown: list
    holes: list = field(default_factory=list)
    board: tuple = ()


ACTION_NAMES = {"f": "fold", "c": "call", "r": "raise"}


def hand_steps(n: int, button: int, rng: random.Random, stats=None, log=None):
    """Deal and run one hand as a generator: yields (seat, Observation) and expects "f", "c" or "r" back.

    Returns the HandResult. `log`, if given, is called with one dict per event (deal, blinds,
    streets, actions, showdown) so a UI can replay the hand.
    """
    if n < 3:
        raise ValueError("the engine needs at least 3 players")
    if stats is None:
        stats = np.zeros((n, N_STATS))
    stats *= STATS_DECAY
    emit = log or (lambda event: None)
    deck = list(range(52))
    rng.shuffle(deck)
    holes = [(deck[2 * i], deck[2 * i + 1]) for i in range(n)]
    runout = tuple(deck[2 * n : 2 * n + 5])

    contrib = [0.0] * n
    active = np.ones(n, np.bool_)
    vpip = [False] * n
    pfr = [False] * n
    sb, bb = (button + 1) % n, (button + 2) % n
    contrib[sb] = SMALL_BLIND
    contrib[bb] = BIG_BLIND
    n_active = n
    cache = {}
    aggressor = -1
    emit({"type": "deal", "button": button, "holes": holes})
    emit({"type": "blind", "seat": sb, "amount": SMALL_BLIND, "pot": SMALL_BLIND})
    emit({"type": "blind", "seat": bb, "amount": BIG_BLIND, "pot": SMALL_BLIND + BIG_BLIND})

    for street in range(4):
        board = runout[: BOARD_SIZES[street]]
        street_bets = [0.0] * n
        if street == 0:
            street_bets[sb], street_bets[bb] = SMALL_BLIND, BIG_BLIND
            current, num_bets, seat = BIG_BLIND, 1, (button + 3) % n
        else:
            current, num_bets, seat = 0.0, 0, (button + 1) % n
            emit({"type": "street", "street": STREETS[street], "board": board, "pot": sum(contrib)})
        bet_size = BET_SIZES[street]
        pending = n_active
        last_raiser = -1
        while pending > 0 and n_active > 1:
            if active[seat]:
                to_call = current - street_bets[seat]
                loose, fold, aggr = opponent_features(stats, active, seat)
                order = (seat - button - 1) % n
                behind = sum(1 for p in range(n) if active[p] and (p - button - 1) % n > order) if street else 0
                obs = Observation(
                    seat=seat,
                    position=(seat - button) % n,
                    num_players=n,
                    hole=holes[seat],
                    board=board,
                    street=street,
                    pot=sum(contrib),
                    to_call=to_call,
                    bet_size=bet_size,
                    can_raise=num_bets < BET_CAP,
                    num_opponents=n_active - 1,
                    num_bets=num_bets,
                    behind=behind,
                    initiative=int(aggressor == seat),
                    rng=rng,
                    opp_loose=loose,
                    opp_fold=fold,
                    opp_aggr=aggr,
                    _cache=cache,
                )
                action = yield seat, obs
                if action == "f" and to_call > 0:
                    record(stats, seat, street, to_call, FOLD)
                    active[seat] = False
                    n_active -= 1
                    pending -= 1
                    name, added = "fold", 0.0
                elif action == "r" and num_bets < BET_CAP:
                    record(stats, seat, street, to_call, RAISE)
                    last_raiser = seat
                    name = "bet" if current == 0 else "raise"
                    current += bet_size
                    added = current - street_bets[seat]
                    contrib[seat] += added
                    street_bets[seat] = current
                    num_bets += 1
                    pending = n_active - 1
                    if street == 0:
                        vpip[seat] = pfr[seat] = True
                else:
                    record(stats, seat, street, to_call, CALL)
                    name, added = ("call" if to_call > 0 else "check"), to_call
                    contrib[seat] += to_call
                    street_bets[seat] = current
                    pending -= 1
                    if street == 0 and to_call > 0:
                        vpip[seat] = True
                emit({"type": "action", "seat": seat, "street": STREETS[street], "action": name, "amount": added, "to": street_bets[seat], "pot": sum(contrib)})
            seat = (seat + 1) % n
        aggressor = last_raiser
        if n_active == 1:
            break

    pot = sum(contrib)
    live = [i for i in range(n) if active[i]]
    won = [0.0] * n
    showdown = [False] * n
    won_showdown = [False] * n
    if len(live) == 1:
        won[live[0]] = pot
    else:
        strengths = {i: evaluate(np.array(holes[i] + runout, np.int64)) for i in live}
        best = max(strengths.values())
        winners = [i for i in live if strengths[i] == best]
        for i in live:
            showdown[i] = True
        for i in winners:
            won[i] = pot / len(winners)
            won_showdown[i] = True
        emit({"type": "showdown", "board": runout, "hands": {i: holes[i] for i in live}, "strengths": strengths, "winners": winners})
    net = [won[i] - contrib[i] for i in range(n)]
    emit({"type": "result", "net": net, "pot": pot, "winners": [i for i in range(n) if won[i] > 0]})
    return HandResult(net, vpip, pfr, showdown, won_showdown, holes, runout)


def play_hand(bots, button: int, rng: random.Random, stats=None, log=None) -> HandResult:
    steps = hand_steps(len(bots), button, rng, stats, log)
    try:
        seat, obs = next(steps)
        while True:
            seat, obs = steps.send(bots[seat].act(obs))
    except StopIteration as done:
        result = done.value
    for i, bot in enumerate(bots):
        end_hand = getattr(bot, "end_hand", None)
        if end_hand is not None:
            end_hand(result.net[i])
    return result
