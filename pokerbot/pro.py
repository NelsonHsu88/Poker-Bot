"""The pro bot: the CFR blueprint plus a small exploitation layer, tuned and stress-tested.

Equilibrium-style play is hard to beat but leaves money on the table against players
who are far from balanced, like calling stations or players who raise every hand.
The pro bot plays the blueprint, and only shifts its probabilities (cfr.pro_adjust) when
the table's reads leave a dead zone around the values seen in blueprint self-play.

This module measures those baseline reads, tunes the layer's parameters with random
search in the compiled engine (every candidate plays the same deals, so differences
are not luck), and measures exploitability: how much a population of bots evolved to
beat a strategy can win from it.
"""

import json
import random
from pathlib import Path

import numpy as np

from .cfr import CFR_SEAT, PRO_PARAMS, PRO_SEAT, load_policy
from .evolve import ARCHETYPES, train_exploiters
from .fastsim import play_tables, preflop_table
from .strategy import N_GENES, N_STATS, load_model, random_genomes

PRO_PATH = Path(__file__).parent / "data" / "pro.json"
SEARCH_LOW = np.array([0.0, 0.8, 0.0, 1.2, 0.02])
SEARCH_HIGH = np.array([8.0, 2.5, 8.0, 3.5, 0.3])


def seat(kind, params=None):
    g = np.zeros(N_GENES)
    g[0] = kind
    if params is not None:
        g[1 : 1 + len(params)] = params
    return g


def baseline_reads(hands=20_000, seed=0):
    """Opponents' fold-to-bet rate and postflop aggression when the blueprint plays itself."""
    from .bots import CFRBot
    from .engine import play_hand

    rng = random.Random(seed)
    bots = [CFRBot() for _ in range(5)]
    stats = np.zeros((5, N_STATS))
    totals = np.zeros(N_STATS)
    for h in range(hands):
        play_hand(bots, h % 5, rng, stats)
        if h % 100 == 99:
            totals += stats.sum(axis=0)
            stats[:] = 0
    return float(totals[3] / totals[2]), float(totals[5] / totals[4])


def opponent_pools(seed=0):
    pools = {name: g for name, g in ARCHETYPES.items()}
    pools["evolved"] = load_model()
    pools["cfr"] = seat(CFR_SEAT)
    return pools


def score(candidates, pools, policy, tables=40, hands=500, seed=0, pre_eq=None):
    """bb/100 of each candidate seat alone against 4 copies of each pool opponent."""
    pre_eq = preflop_table() if pre_eq is None else pre_eq
    k = len(candidates)
    out = {}
    for i, (name, opp) in enumerate(pools.items()):
        block = np.empty((k * tables, 5, N_GENES))
        block[:, 1:] = opp
        block[:, 0] = np.repeat(candidates, tables, axis=0)
        net = play_tables(block, hands, seed + 100_000 * i, pre_eq, policy)[:, 0].reshape(k, tables)
        out[name] = 100 * net.sum(axis=1) / (tables * hands)
    return out


def _fitness(gain):
    """Average gain over the blueprint, minus a penalty for any matchup that gets clearly worse."""
    return gain.mean(axis=0) + 2.0 * np.minimum(gain.min(axis=0) + 10.0, 0.0)


def tune(samples=40, finalists=5, seed=0, log=print):
    policy = load_policy()
    pre_eq = preflop_table()
    fold_base, aggr_base = baseline_reads()
    log(f"blueprint self-play reads: fold-to-bet {fold_base:.3f}, aggression {aggr_base:.3f}")
    rng = np.random.default_rng(seed)
    raw = SEARCH_LOW + rng.random((samples, len(SEARCH_LOW))) * (SEARCH_HIGH - SEARCH_LOW)
    params = np.concatenate([raw, np.tile([fold_base, aggr_base], (samples, 1))], axis=1)
    candidates = np.stack([seat(PRO_SEAT, p) for p in params])
    pools = opponent_pools()
    names = list(pools)
    base = score(seat(CFR_SEAT)[None], pools, policy, 80, 500, seed + 11, pre_eq)
    scores = score(candidates, pools, policy, 40, 500, seed + 12, pre_eq)
    fitness = _fitness(np.stack([scores[n] - base[n][0] for n in names]))
    log("blueprint alone: " + ", ".join(f"{n} {base[n][0]:+.1f}" for n in names))
    top = np.argsort(-fitness)[:finalists]
    final_base = score(seat(CFR_SEAT)[None], pools, policy, 200, 500, seed + 21, pre_eq)
    final = score(candidates[top], pools, policy, 200, 500, seed + 22, pre_eq)
    final_fit = _fitness(np.stack([final[n] - final_base[n][0] for n in names]))
    pick = int(np.argmax(final_fit))
    chosen = params[top[pick]]
    log("blueprint: " + ", ".join(f"{n} {final_base[n][0]:+.1f}" for n in names))
    log("pro:       " + ", ".join(f"{n} {final[n][pick]:+.1f}" for n in names))
    data = {
        "params": {name: round(float(v), 4) for name, v in zip(PRO_PARAMS, chosen)},
        "tuning": {
            "candidates": samples,
            "hands_per_matchup": 200 * 500,
            "blueprint_bb100": {n: round(float(final_base[n][0]), 1) for n in names},
            "pro_bb100": {n: round(float(final[n][pick]), 1) for n in names},
        },
    }
    PRO_PATH.write_text(json.dumps(data, indent=2))
    return chosen


def load_pro_params(path=PRO_PATH):
    params = json.loads(Path(path).read_text())["params"]
    return np.array([params[name] for name in PRO_PARAMS])


def exploitability(kind="cfr", population=2_000, generations=15, seed=0):
    """Win rate of the best of a population evolved to beat 4 copies of the given strategy (and the top 3)."""
    policy = load_policy()
    if kind == "cfr":
        target = seat(CFR_SEAT)
    elif kind == "pro":
        target = seat(PRO_SEAT, load_pro_params())
    else:
        target = load_model(kind)
    found, scores = train_exploiters(target, population, generations, 300, seed, preflop_table(), policy=policy)
    return found, scores
