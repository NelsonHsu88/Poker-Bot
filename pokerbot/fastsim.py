"""Compiled copy of engine.py where every seat plays a genome, for training at scale.

Rules, blinds, bet sizes, equity estimates and opponent reads match engine.py;
tests/test_fastsim.py checks that both engines give a genome the same results. Reads
build up over the hands a table plays, so adaptive genomes adapt within a table.

A seat whose genome starts with cfr.CFR_SEAT plays the CFR blueprint instead, and one
starting with cfr.PRO_SEAT plays the blueprint plus the exploitation layer, with its
parameters in genome[1:8]. Pass the loaded policy to play_tables for those.
"""

import numpy as np
from numba import njit, prange

from .cfr import (
    RIVER_OPPONENTS, ROLLOUT_BOARDS, ROLLOUT_OPPONENTS, bucket_of, hand_features, infoset, legal_probabilities, pro_adjust,
)
from .equity import _equity_core
from .evaluator import evaluate
from .preflop import class_index, equity_grid
from .strategy import CALL, FOLD, N_STATS, RAISE, STATS_DECAY, decide, opponent_features, record

POSTFLOP_SAMPLES = 200


def preflop_table():
    return np.stack([equity_grid(k) for k in range(1, 5)])


@njit(cache=True)
def play_table(genomes, hands, seed, pre_eq, net, policy, strength_edges, potential_edges, river_edges):
    """Play `hands` hands at one table of 3 to 5 genomes, rotating the button, adding each seat's result to net."""
    np.random.seed(seed)
    n = genomes.shape[0]
    deck = np.arange(52)
    contrib = np.zeros(n)
    street_bets = np.zeros(n)
    active = np.zeros(n, np.bool_)
    eq = np.zeros(n)
    eq_opp = np.zeros(n, np.int64)
    hole = np.empty(2, np.int64)
    hand = np.empty(7, np.int64)
    strength = np.zeros(n, np.int64)
    stats = np.zeros((n, N_STATS))
    bucket = np.zeros(n, np.int64)
    bucket_street = np.zeros(n, np.int64)
    runout = np.empty(5, np.int64)
    for h in range(hands):
        stats *= STATS_DECAY
        button = h % n
        for i in range(2 * n + 5):
            j = np.random.randint(i, 52)
            deck[i], deck[j] = deck[j], deck[i]
        contrib[:] = 0.0
        active[:] = True
        sb = (button + 1) % n
        bb = (button + 2) % n
        contrib[sb] = 0.5
        contrib[bb] = 1.0
        n_active = n
        aggressor = -1
        bucket_street[:] = -1
        for b in range(5):
            runout[b] = deck[2 * n + b]
        for street in range(4):
            board = deck[2 * n : 2 * n + (0 if street == 0 else street + 2)]
            eq_opp[:] = -1
            street_bets[:] = 0.0
            if street == 0:
                street_bets[sb] = 0.5
                street_bets[bb] = 1.0
                current = 1.0
                num_bets = 1
                seat = (button + 3) % n
            else:
                current = 0.0
                num_bets = 0
                seat = sb
            bet = 1.0 if street < 2 else 2.0
            pending = n_active
            last_raiser = -1
            while pending > 0 and n_active > 1:
                if active[seat]:
                    to_call = current - street_bets[seat]
                    n_opp = n_active - 1
                    if eq_opp[seat] != n_opp:
                        if street == 0:
                            eq[seat] = pre_eq[n_opp - 1, class_index(deck[2 * seat], deck[2 * seat + 1])]
                        else:
                            hole[0] = deck[2 * seat]
                            hole[1] = deck[2 * seat + 1]
                            eq[seat] = _equity_core(hole, board, n_opp, POSTFLOP_SAMPLES)[0][0]
                        eq_opp[seat] = n_opp
                    late = ((seat - button - 1 + n) % n) / (n - 1)
                    loose, fold, aggr = opponent_features(stats, active, seat)
                    g = genomes[seat]
                    if g[0] < -500:
                        if bucket_street[seat] != street:
                            if street == 0:
                                bucket[seat] = class_index(deck[2 * seat], deck[2 * seat + 1])
                            else:
                                e, pt = hand_features(deck[2 * seat], deck[2 * seat + 1], runout, street + 2,
                                                      ROLLOUT_BOARDS, ROLLOUT_OPPONENTS, RIVER_OPPONENTS)
                                bucket[seat] = bucket_of(street, e, pt, strength_edges, potential_edges, river_edges)
                            bucket_street[seat] = street
                        behind = 0
                        if street > 0:
                            order = (seat - button - 1 + n) % n
                            for p in range(n):
                                if active[p] and (p - button - 1 + n) % n > order:
                                    behind += 1
                        key = infoset(street, bucket[seat], (seat - button + n) % n, n, n_opp, num_bets, to_call, bet,
                                      contrib.sum(), behind, 1 if aggressor == seat else 0)
                        p0, p1, p2 = legal_probabilities(policy, key, to_call, num_bets < 4)
                        if g[0] < -1500:
                            p0, p1, p2 = pro_adjust(p0, p1, p2, street, eq[seat], n_opp, to_call, contrib.sum(),
                                                    num_bets < 4, fold, aggr, g[1:8])
                        u = np.random.random()
                        action = FOLD if u < p0 else CALL if u < p0 + p1 else RAISE
                    else:
                        action = decide(
                            g, street, eq[seat], n_opp, to_call, contrib.sum(),
                            num_bets, num_bets < 4, late, np.random.random(), loose, fold, aggr,
                        )
                    if action == RAISE and num_bets < 4:
                        record(stats, seat, street, to_call, RAISE)
                        last_raiser = seat
                        current += bet
                        contrib[seat] += current - street_bets[seat]
                        street_bets[seat] = current
                        num_bets += 1
                        pending = n_active - 1
                    elif action != FOLD or to_call == 0:
                        record(stats, seat, street, to_call, CALL)
                        contrib[seat] += to_call
                        street_bets[seat] = current
                        pending -= 1
                    else:
                        record(stats, seat, street, to_call, FOLD)
                        active[seat] = False
                        n_active -= 1
                        pending -= 1
                seat = (seat + 1) % n
            aggressor = last_raiser
            if n_active == 1:
                break

        pot = contrib.sum()
        if n_active == 1:
            for p in range(n):
                net[p] -= contrib[p]
                if active[p]:
                    net[p] += pot
            continue
        for b in range(5):
            hand[2 + b] = deck[2 * n + b]
        best = -1
        for p in range(n):
            if active[p]:
                hand[0] = deck[2 * p]
                hand[1] = deck[2 * p + 1]
                strength[p] = evaluate(hand)
                if strength[p] > best:
                    best = strength[p]
        winners = 0
        for p in range(n):
            if active[p] and strength[p] == best:
                winners += 1
        for p in range(n):
            net[p] -= contrib[p]
            if active[p] and strength[p] == best:
                net[p] += pot / winners


@njit(cache=True, parallel=True)
def _play_tables(tables, hands, seed, pre_eq, policy, strength_edges, potential_edges, river_edges):
    net = np.zeros((tables.shape[0], tables.shape[1]))
    for t in prange(tables.shape[0]):
        play_table(tables[t], hands, seed + t, pre_eq, net[t], policy, strength_edges, potential_edges, river_edges)
    return net


_NO_POLICY = (np.zeros((1, 3)), np.zeros((2, 1)), np.zeros((2, 1)), np.zeros(1))


def play_tables(tables, hands, seed, pre_eq, policy=None):
    """tables: (k, seats, genes). Returns each seat's total winnings in big blinds, shape (k, seats).

    Tables run in parallel threads; each seeds its own thread-local generator, so results
    depend only on the seed, not on how tables were spread across threads. `policy` is a
    cfr.load_policy() result, needed when any seat plays the CFR blueprint.
    """
    arrays = _NO_POLICY if policy is None else (policy["policy"], *policy["edges"])
    return _play_tables(tables, hands, seed, pre_eq, *arrays)
