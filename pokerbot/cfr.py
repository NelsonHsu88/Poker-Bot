"""Monte Carlo CFR for 5-player fixed-limit hold'em, the algorithm family behind Libratus and Pluribus.

The full game is far too big to solve, so it is abstracted the same way those bots do:

Card abstraction. Preflop hands keep their 169 classes. After the flop a hand is
summarised by its expected strength against one random hand (E[HS]) and by its nut
potential: how often, over the remaining board cards, it ends up beating several random
hands at once. That keeps a nut flush draw apart from a weak pair with the same E[HS].
Flop and turn hands go into 20 strength x 4 potential buckets and river hands into 80
strength buckets (the same 80 on every street, which the infoset layout relies on).
Bucket edges are quantiles of the feature over random deals, packed tighter at the top
where strong hands need telling apart.

Betting abstraction. Instead of the whole betting history, a decision is keyed by:
street, bucket, opponents still in, bets on this street, bets to call, position (preflop
seat; postflop how many opponents act after you), whether you made the last raise on
the previous street (initiative), and pot size. Every legal action is kept: fold,
check/call, bet/raise.

Training. External-sampling MCCFR: every iteration deals one hand and, for each player
in turn, walks every one of that player's actions while sampling everyone else's from
their current regret-matching strategy. Iterations run in parallel threads that share
the regret tables lock-free, as Pluribus did. Early iterations are discounted linearly
(regrets and averages are scaled by t/(t+1) after batch t) so the random start fades.
The bot plays the average strategy, a mixed strategy over fold, call and raise.
"""

import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from .evaluator import evaluate
from .preflop import class_index

N_PLAYERS = 5
FOLD, CALL, RAISE = 0, 1, 2
STRENGTH_LEVELS = 20
POTENTIAL_LEVELS = 4
RIVER_LEVELS = 80
POST_BUCKETS = STRENGTH_LEVELS * POTENTIAL_LEVELS
ROLLOUT_BOARDS = 40
ROLLOUT_OPPONENTS = 6
RIVER_OPPONENTS = 96
POSITIONS = ("UTG", "CO", "BTN", "SB", "BB")
POTENTIAL_EDGES = np.array([1e-9, 0.1, 0.25])

PRE_SIZE = 169 * 5 * 4 * 4 * 4
POST_STREET_SIZE = POST_BUCKETS * 4 * 5 * 4 * 4 * 2 * 4
N_INFOSETS = PRE_SIZE + 3 * POST_STREET_SIZE
POLICY_PATH = Path(__file__).parent / "data" / "cfr_policy.npz"


@njit(cache=True)
def _random_opponent(avail, m, block0, block1, out):
    """Two distinct random cards from avail[:m] that avoid block0 and block1."""
    while True:
        c0 = avail[np.random.randint(0, m)]
        if c0 != block0 and c0 != block1:
            break
    while True:
        c1 = avail[np.random.randint(0, m)]
        if c1 != c0 and c1 != block0 and c1 != block1:
            break
    out[0] = c0
    out[1] = c1


@njit(cache=True)
def hand_features(h0, h1, board, n_board, boards, opponents, river_opponents):
    """(E[HS], nut potential) of hole cards h0, h1 on board[:n_board].

    E[HS] is the chance of beating one random hand once the board is complete. Nut
    potential is the share of runouts on which the hand beats every one of `opponents`
    random hands, which separates draws to strong hands from weak made hands of the same
    E[HS]. Flop runouts are sampled; on the turn every river card is enumerated.
    """
    used = np.zeros(52, np.bool_)
    used[h0] = True
    used[h1] = True
    for i in range(n_board):
        used[board[i]] = True
    avail = np.empty(52 - 2 - n_board, np.int64)
    k = 0
    for c in range(52):
        if not used[c]:
            avail[k] = c
            k += 1
    m = avail.shape[0]
    hero = np.empty(7, np.int64)
    opp = np.empty(7, np.int64)
    pair = np.empty(2, np.int64)
    hero[0] = h0
    hero[1] = h1
    for i in range(n_board):
        hero[2 + i] = board[i]
        opp[2 + i] = board[i]

    if n_board == 5:
        mine = evaluate(hero)
        score = 0.0
        for _ in range(river_opponents):
            _random_opponent(avail, m, -1, -1, pair)
            opp[0] = pair[0]
            opp[1] = pair[1]
            theirs = evaluate(opp)
            score += 1.0 if mine > theirs else 0.5 if mine == theirs else 0.0
        return score / river_opponents, 0.0

    runs = m if n_board == 4 else boards
    total = 0.0
    nuts = 0.0
    for r in range(runs):
        if n_board == 4:
            t0 = avail[r]
            t1 = -1
            hero[6] = t0
            opp[6] = t0
        else:
            t0 = avail[np.random.randint(0, m)]
            while True:
                t1 = avail[np.random.randint(0, m)]
                if t1 != t0:
                    break
            hero[5] = t0
            hero[6] = t1
            opp[5] = t0
            opp[6] = t1
        mine = evaluate(hero)
        hs = 0.0
        beat_all = True
        for o in range(opponents):
            _random_opponent(avail, m, t0, t1, pair)
            opp[0] = pair[0]
            opp[1] = pair[1]
            theirs = evaluate(opp)
            if mine > theirs:
                hs += 1.0
            elif mine == theirs:
                hs += 0.5
                beat_all = False
            else:
                beat_all = False
        total += hs / opponents
        if beat_all:
            nuts += 1.0
    return total / runs, nuts / runs


@njit(cache=True)
def bucket_of(street, ehs, potential, strength_edges, potential_edges, river_edges):
    if street == 3:
        return np.searchsorted(river_edges, ehs)
    s = np.searchsorted(strength_edges[street - 1], ehs)
    p = np.searchsorted(potential_edges[street - 1], potential)
    return s * POTENTIAL_LEVELS + p


@njit(cache=True)
def position_index(offset, n):
    """Seat offset from the button to UTG, CO, BTN, SB, BB (index 0..4); extra early seats count as UTG."""
    if offset == 0:
        return 2
    if offset == 1:
        return 3
    if offset == 2:
        return 4
    if offset == n - 1:
        return 1
    return 0


@njit(cache=True)
def infoset(street, hand_bucket, offset, n, n_opp, num_bets, to_call, bet, pot, behind, initiative):
    opp_i = min(n_opp, 4) - 1
    c = to_call / bet
    call_i = 0 if c <= 0 else 1 if c <= 1 else 2 if c <= 2 else 3
    if street == 0:
        return (((hand_bucket * 5 + position_index(offset, n)) * 4 + opp_i) * 4 + (num_bets - 1)) * 4 + call_i
    p = pot / bet
    pot_i = 0 if p < 4 else 1 if p < 7 else 2 if p < 11 else 3
    k = hand_bucket
    k = k * 4 + opp_i
    k = k * 5 + num_bets
    k = k * 4 + call_i
    k = k * 4 + min(behind, 3)
    k = k * 2 + initiative
    k = k * 4 + pot_i
    return PRE_SIZE + (street - 1) * POST_STREET_SIZE + k


@njit(cache=True)
def _regret_matching(regret, key, legal_fold, legal_raise):
    r0 = max(regret[key, 0], 0.0) if legal_fold else 0.0
    r1 = max(regret[key, 1], 0.0)
    r2 = max(regret[key, 2], 0.0) if legal_raise else 0.0
    total = r0 + r1 + r2
    if total > 0:
        return r0 / total, r1 / total, r2 / total
    k = 1.0 + legal_fold + legal_raise
    return (1.0 / k if legal_fold else 0.0), 1.0 / k, (1.0 / k if legal_raise else 0.0)


@njit
def _traverse(trav, seat, street, current, num_bets, pending, n_active, last_raiser, aggressor,
              contrib, street_bets, active, button, cls, buckets, ranks, regret, strat_sum, average):
    n = contrib.shape[0]
    if n_active == 1:
        return (contrib.sum() if active[trav] else 0.0) - contrib[trav]
    if pending == 0:
        if street == 3:
            if not active[trav]:
                return -contrib[trav]
            best = -1
            for p in range(n):
                if active[p] and ranks[p] > best:
                    best = ranks[p]
            if ranks[trav] != best:
                return -contrib[trav]
            winners = 0
            for p in range(n):
                if active[p] and ranks[p] == best:
                    winners += 1
            return contrib.sum() / winners - contrib[trav]
        return _traverse(trav, (button + 1) % n, street + 1, 0.0, 0, n_active, n_active, -1, last_raiser,
                         contrib, np.zeros(n), active, button, cls, buckets, ranks, regret, strat_sum, average)
    while not active[seat]:
        seat = (seat + 1) % n

    to_call = current - street_bets[seat]
    bet = 1.0 if street < 2 else 2.0
    legal_fold = to_call > 0
    legal_raise = num_bets < 4
    behind = 0
    if street > 0:
        order = (seat - button - 1 + n) % n
        for p in range(n):
            if active[p] and (p - button - 1 + n) % n > order:
                behind += 1
    hand_bucket = cls[seat] if street == 0 else buckets[seat, street]
    key = infoset(street, hand_bucket, (seat - button + n) % n, n, n_active - 1, num_bets, to_call, bet,
                  contrib.sum(), behind, 1 if aggressor == seat else 0)
    s0, s1, s2 = _regret_matching(regret, key, legal_fold, legal_raise)
    nxt = (seat + 1) % n
    old_bet = street_bets[seat]

    if seat == trav:
        u0 = 0.0
        u2 = 0.0
        if legal_fold:
            active[seat] = False
            u0 = _traverse(trav, nxt, street, current, num_bets, pending - 1, n_active - 1, last_raiser, aggressor,
                           contrib, street_bets, active, button, cls, buckets, ranks, regret, strat_sum, average)
            active[seat] = True
        contrib[seat] += to_call
        street_bets[seat] = current
        u1 = _traverse(trav, nxt, street, current, num_bets, pending - 1, n_active, last_raiser, aggressor,
                       contrib, street_bets, active, button, cls, buckets, ranks, regret, strat_sum, average)
        contrib[seat] -= to_call
        street_bets[seat] = old_bet
        if legal_raise:
            raised = current + bet
            add = raised - old_bet
            contrib[seat] += add
            street_bets[seat] = raised
            u2 = _traverse(trav, nxt, street, raised, num_bets + 1, n_active - 1, n_active, seat, aggressor,
                           contrib, street_bets, active, button, cls, buckets, ranks, regret, strat_sum, average)
            contrib[seat] -= add
            street_bets[seat] = old_bet
        node = s0 * u0 + s1 * u1 + s2 * u2
        if legal_fold:
            regret[key, 0] += u0 - node
        regret[key, 1] += u1 - node
        if legal_raise:
            regret[key, 2] += u2 - node
        return node

    if average:
        strat_sum[key, 0] += s0
        strat_sum[key, 1] += s1
        strat_sum[key, 2] += s2
    u = np.random.random()
    if u < s0:
        active[seat] = False
        value = _traverse(trav, nxt, street, current, num_bets, pending - 1, n_active - 1, last_raiser, aggressor,
                          contrib, street_bets, active, button, cls, buckets, ranks, regret, strat_sum, average)
        active[seat] = True
        return value
    if u < s0 + s1:
        contrib[seat] += to_call
        street_bets[seat] = current
        value = _traverse(trav, nxt, street, current, num_bets, pending - 1, n_active, last_raiser, aggressor,
                          contrib, street_bets, active, button, cls, buckets, ranks, regret, strat_sum, average)
        contrib[seat] -= to_call
        street_bets[seat] = old_bet
        return value
    raised = current + bet
    add = raised - old_bet
    contrib[seat] += add
    street_bets[seat] = raised
    value = _traverse(trav, nxt, street, raised, num_bets + 1, n_active - 1, n_active, seat, aggressor,
                      contrib, street_bets, active, button, cls, buckets, ranks, regret, strat_sum, average)
    contrib[seat] -= add
    street_bets[seat] = old_bet
    return value


@njit(cache=True)
def _deal_features(deck, n, cls, buckets, ranks, strength_edges, potential_edges, river_edges):
    board = deck[2 * n : 2 * n + 5]
    hand = np.empty(7, np.int64)
    for b in range(5):
        hand[2 + b] = board[b]
    for p in range(n):
        h0 = deck[2 * p]
        h1 = deck[2 * p + 1]
        cls[p] = class_index(h0, h1)
        for street in range(1, 4):
            ehs, pot = hand_features(h0, h1, board, street + 2, ROLLOUT_BOARDS, ROLLOUT_OPPONENTS, RIVER_OPPONENTS)
            buckets[p, street] = bucket_of(street, ehs, pot, strength_edges, potential_edges, river_edges)
        hand[0] = h0
        hand[1] = h1
        ranks[p] = evaluate(hand)


@njit(parallel=True)
def _train_batch(iterations, seed, threads, regret, strat_sum, average, strength_edges, potential_edges, river_edges):
    n = N_PLAYERS
    per_thread = iterations // threads
    for t in prange(threads):
        np.random.seed(seed + t)
        deck = np.arange(52)
        cls = np.zeros(n, np.int64)
        buckets = np.zeros((n, 4), np.int64)
        ranks = np.zeros(n, np.int64)
        contrib = np.zeros(n)
        street_bets = np.zeros(n)
        active = np.ones(n, np.bool_)
        for _ in range(per_thread):
            for i in range(2 * n + 5):
                j = np.random.randint(i, 52)
                deck[i], deck[j] = deck[j], deck[i]
            button = np.random.randint(0, n)
            _deal_features(deck, n, cls, buckets, ranks, strength_edges, potential_edges, river_edges)
            sb = (button + 1) % n
            bb = (button + 2) % n
            for trav in range(n):
                contrib[:] = 0.0
                street_bets[:] = 0.0
                active[:] = True
                contrib[sb] = 0.5
                contrib[bb] = 1.0
                street_bets[sb] = 0.5
                street_bets[bb] = 1.0
                _traverse(trav, (button + 3) % n, 0, 1.0, 1, n, n, -1, -1, contrib, street_bets, active, button,
                          cls, buckets, ranks, regret, strat_sum, average)


@njit(cache=True)
def _sample_features(street, samples, seed):
    np.random.seed(seed)
    deck = np.arange(52)
    out = np.empty((samples, 2))
    for s in range(samples):
        for i in range(7):
            j = np.random.randint(i, 52)
            deck[i], deck[j] = deck[j], deck[i]
        e, p = hand_features(deck[0], deck[1], deck[2:7], street + 2, ROLLOUT_BOARDS, ROLLOUT_OPPONENTS, RIVER_OPPONENTS)
        out[s, 0] = e
        out[s, 1] = p
    return out


def bucket_edges(samples=40_000, seed=0):
    """Quantile edges of the postflop features.

    Strength edges are top-heavy (q_k = 1 - (1 - k/K)^1.6). Potential levels are fixed:
    never beats every opponent, up to 10% of runouts (backdoor draws, weak pairs), up to
    25% (top pairs, straight draws), and more (flush and combo draws, sets).
    """

    def top_heavy(values, levels):
        q = 1 - (1 - np.arange(1, levels) / levels) ** 1.6
        return np.quantile(values, q)

    strength = np.zeros((2, STRENGTH_LEVELS - 1))
    potential = np.zeros((2, POTENTIAL_LEVELS - 1))
    for street in (1, 2):
        f = _sample_features(street, samples, seed + street)
        strength[street - 1] = top_heavy(f[:, 0], STRENGTH_LEVELS)
        potential[street - 1] = POTENTIAL_EDGES
    river = top_heavy(_sample_features(3, samples, seed + 3)[:, 0], RIVER_LEVELS)
    return strength, potential, river


def average_policy(strat_sum, regret):
    """Average strategy per infoset; infosets never averaged fall back to regret matching, then to check/call."""
    total = strat_sum.sum(axis=1, keepdims=True)
    policy = np.where(total > 0, strat_sum / np.maximum(total, 1e-12), 0.0)
    pos = np.maximum(regret, 0.0)
    pos_total = pos.sum(axis=1, keepdims=True)
    fallback = np.where(pos_total > 0, pos / np.maximum(pos_total, 1e-12), np.array([0.0, 1.0, 0.0]))
    return np.where(total > 0, policy, fallback)


CFR_SEAT = -1000.0
PRO_SEAT = -2000.0
PRO_PARAMS = ("bluff_gain", "value_bar", "calldown_gain", "raise_bar", "dead_zone", "fold_base", "aggr_base")


@njit(cache=True)
def legal_probabilities(policy, key, to_call, can_raise):
    """Blueprint (fold, call, raise) at an infoset with illegal actions moved to check/call."""
    p0 = policy[key, 0]
    p1 = policy[key, 1]
    p2 = policy[key, 2]
    if to_call <= 0:
        p1 += p0
        p0 = 0.0
    if not can_raise:
        p1 += p2
        p2 = 0.0
    total = p0 + p1 + p2
    if total <= 0:
        return 0.0, 1.0, 0.0
    return p0 / total, p1 / total, p2 / total


@njit(cache=True)
def pro_adjust(p0, p1, p2, street, equity, n_opp, to_call, pot, can_raise, fold, aggr, w):
    """Shift blueprint probabilities toward exploiting what the table has shown.

    fold and aggr are the opponents' fold-to-bet rate and postflop aggression (strategy.py
    reads); w[5] and w[6] are their values when the blueprint plays itself, and w[4] is a
    dead zone, so against balanced opponents the blueprint is left alone. Equity is against
    random hands, which is what loose and hyper-aggressive players hold.
    """
    edge = equity * (n_opp + 1)
    df = fold - w[5]
    da = aggr - w[6]
    if to_call <= 0:
        if street > 0 and can_raise:
            if df > w[4]:
                s = min(1.0, w[0] * (df - w[4]))
                p2 += s * p1
                p1 -= s * p1
            elif df < -w[4]:
                if edge > w[1]:
                    p2 += p1
                    p1 = 0.0
                elif edge < 1.0:
                    p1 += p2
                    p2 = 0.0
        return p0, p1, p2
    odds = to_call / (pot + to_call)
    if da > w[4]:
        s = min(1.0, w[2] * (da - w[4]))
        if (street > 0 and equity > odds) or (street == 0 and edge > 1.0):
            p1 += s * p0
            p0 -= s * p0
        if can_raise and edge > w[3]:
            p2 += s * p1
            p1 -= s * p1
    elif da < -w[4] and street > 0:
        s = min(1.0, w[2] * (-da - w[4]))
        if equity < odds + 0.1:
            p0 += s * p1
            p1 -= s * p1
    return p0, p1, p2


_POLICIES = {}


def load_policy(path=POLICY_PATH):
    path = str(path)
    if path not in _POLICIES:
        data = np.load(path)
        _POLICIES[path] = {
            "policy": data["policy"].astype(np.float64),
            "visits": data["visits"],
            "edges": (data["strength_edges"], data["potential_edges"], data["river_edges"]),
        }
    return _POLICIES[path]


@njit(cache=True)
def _seeded_features(seed, h0, h1, board, n_board, boards, opponents, river_opponents):
    np.random.seed(seed)
    return hand_features(h0, h1, board, n_board, boards, opponents, river_opponents)


def hand_bucket(hole, board, policy, seed=0):
    """Abstraction bucket of hole cards on a board, with twice the training runouts for a steadier read.

    The opponent count stays as in training because nut potential depends on it.
    """
    if not board:
        return class_index(hole[0], hole[1])
    street = len(board) - 2
    ehs, pot = _seeded_features(
        seed, hole[0], hole[1], np.array(board, np.int64), len(board), 2 * ROLLOUT_BOARDS, ROLLOUT_OPPONENTS, 2 * RIVER_OPPONENTS
    )
    return int(bucket_of(street, ehs, pot, *policy["edges"]))


def action_probabilities(policy, street, bucket, offset, n_players, n_opponents, num_bets, to_call, bet, pot, behind, initiative):
    """(fold, call, raise) probabilities of the blueprint in one spot, with illegal actions moved to check/call."""
    key = infoset(street, bucket, offset, n_players, n_opponents, num_bets, to_call, bet, pot, behind, initiative)
    probs = policy["policy"][key].copy()
    if to_call <= 0:
        probs[1] += probs[0]
        probs[0] = 0.0
    if num_bets >= 4:
        probs[1] += probs[2]
        probs[2] = 0.0
    total = probs.sum()
    probs = probs / total if total > 0 else np.array([0.0, 1.0, 0.0])
    return probs, int(policy["visits"][key])


def save_policy(path, policy, visits, edges, meta):
    strength, potential, river = edges
    np.savez_compressed(
        path,
        policy=policy.astype(np.float16),
        visits=np.minimum(visits, 65535).astype(np.uint16),
        strength_edges=strength,
        potential_edges=potential,
        river_edges=river,
        meta=np.array(repr(meta)),
    )


def train(iterations=50_000_000, batches=50, discount_batches=25, warmup_batches=5, threads=16, seed=0,
          out=POLICY_PATH, checkpoint=None, log=print):
    """Train the blueprint strategy and save it; resumes from `checkpoint` (an .npz of raw tables) if it exists."""
    edges = bucket_edges(seed=seed)
    regret = np.zeros((N_INFOSETS, 3))
    strat_sum = np.zeros((N_INFOSETS, 3))
    start_batch = 0
    if checkpoint and Path(checkpoint).exists():
        saved = np.load(checkpoint)
        regret, strat_sum, start_batch = saved["regret"], saved["strat_sum"], int(saved["batch"])
        log(f"resuming at batch {start_batch}")
    per_batch = iterations // batches
    for b in range(start_batch, batches):
        t0 = time.perf_counter()
        _train_batch(per_batch, seed * 1_000_003 + b * 1009, threads, regret, strat_sum, b >= warmup_batches, *edges)
        if b < discount_batches:
            factor = (b + 1) / (b + 2)
            regret *= factor
            strat_sum *= factor
        took = time.perf_counter() - t0
        visited = int((np.abs(regret).sum(axis=1) > 0).sum())
        log(f"batch {b + 1}/{batches}: {per_batch:,} iterations in {took:.0f}s ({per_batch / took:,.0f}/s), {visited:,} infosets visited")
        if checkpoint:
            tmp = f"{checkpoint}.tmp.npz"
            np.savez(tmp, regret=regret, strat_sum=strat_sum, batch=b + 1)
            Path(tmp).replace(checkpoint)
    policy = average_policy(strat_sum, regret)
    visits = (strat_sum.sum(axis=1)).round()
    meta = {"iterations": iterations, "batches": batches, "seed": seed, "infosets": N_INFOSETS}
    save_policy(out, policy, visits, edges, meta)
    return policy
