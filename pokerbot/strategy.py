"""A bot whose whole strategy is 14 numbers, so a population of them can be evolved.

The first 10 genes are fixed thresholds. The last 4 adapt to the table: every seat's
recent behaviour is tracked (record, with exponential decay so old habits fade) and
summarised as how loose, how fold-prone and how aggressive the opponents still in
the hand are (opponent_features). A gene of 0 ignores that read.

`decide`, `record` and `opponent_features` are compiled with Numba and shared by the
fast training engine (fastsim.py) and the regular engine (engine.py, through
EvolvedBot), so a trained genome plays exactly the same way in both.
"""

import json
from pathlib import Path

import numpy as np
from numba import njit

from .bots import Bot

GENES = (
    ("pf_raise", 0.5, 3.5, "preflop: raise when edge is above this"),
    ("pf_reraise_step", 0.0, 1.5, "preflop: extra edge needed for each bet already in"),
    ("pf_call", 0.3, 2.5, "preflop: call one bet when edge is above this"),
    ("pf_call_raised", 0.5, 3.5, "preflop: call a raised pot when edge is above this"),
    ("position", -0.3, 0.6, "edge bonus on the button, scaled down to 0 in the small blind"),
    ("bet", 0.5, 3.5, "postflop: bet when checked to and edge is above this"),
    ("bluff", 0.0, 0.5, "postflop: chance of betting anyway when checked to"),
    ("raise", 0.8, 4.0, "postflop: raise a bet when edge is above this"),
    ("call_margin", -0.3, 0.3, "postflop: call when equity beats the pot odds by this much"),
    ("raised_margin", 0.0, 0.25, "postflop: extra equity needed per extra bet facing you"),
    ("bluff_vs_folders", -1.0, 2.0, "adaptive: extra bluffing per point of opponents' fold-to-bet rate above 40%"),
    ("call_vs_aggro", -1.0, 1.5, "adaptive: looser calls per point of opponents' aggression above 30%"),
    ("value_vs_callers", -2.0, 4.0, "adaptive: thinner value bets per point of opponents' fold rate below 40%"),
    ("raise_vs_loose", -2.0, 2.0, "adaptive: lower preflop raise bar per point of opponents' looseness above 30%"),
)
GENE_NAMES = tuple(g[0] for g in GENES)
LOW = np.array([g[1] for g in GENES])
HIGH = np.array([g[2] for g in GENES])
N_GENES = len(GENES)
FOLD, CALL, RAISE = 0, 1, 2
MODEL_PATH = Path(__file__).parent / "data" / "evolved.json"

N_STATS = 6
STATS_DECAY = 0.99
LOOSE0, FOLD0, AGGR0 = 0.3, 0.4, 0.3
PRIOR = 2.0


@njit(cache=True)
def record(stats, seat, street, to_call, action):
    """Count one action into stats[seat]: preflop faced/continued, postflop faced/folded, postflop acted/aggressive."""
    if street == 0:
        if to_call > 0:
            stats[seat, 0] += 1
            if action != FOLD:
                stats[seat, 1] += 1
        return
    stats[seat, 4] += 1
    if action == RAISE:
        stats[seat, 5] += 1
    if to_call > 0:
        stats[seat, 2] += 1
        if action == FOLD:
            stats[seat, 3] += 1


@njit(cache=True)
def opponent_features(stats, active, seat):
    """Average (looseness, fold-to-bet rate, aggression) of the other active seats, shrunk toward typical values."""
    loose = 0.0
    fold = 0.0
    aggr = 0.0
    k = 0
    for p in range(stats.shape[0]):
        if p != seat and active[p]:
            loose += (stats[p, 1] + LOOSE0 * PRIOR) / (stats[p, 0] + PRIOR)
            fold += (stats[p, 3] + FOLD0 * PRIOR) / (stats[p, 2] + PRIOR)
            aggr += (stats[p, 5] + AGGR0 * PRIOR) / (stats[p, 4] + PRIOR)
            k += 1
    if k == 0:
        return LOOSE0, FOLD0, AGGR0
    return loose / k, fold / k, aggr / k


@njit(cache=True)
def decide(g, street, equity, n_opp, to_call, pot, num_bets, can_raise, late, u, loose, fold, aggr):
    """Return 0 (fold), 1 (check/call) or 2 (bet/raise). late is 1 on the button and 0 in the small blind."""
    edge = equity * (n_opp + 1) + g[4] * late
    if street == 0:
        if can_raise and edge > g[0] - g[13] * (loose - LOOSE0) + g[1] * (num_bets - 1):
            return RAISE
        if to_call == 0 or edge > (g[2] if num_bets <= 1 else g[3]):
            return CALL
        return FOLD
    if to_call == 0:
        if can_raise and (edge > g[5] - g[12] * (FOLD0 - fold) or u < g[6] + g[10] * (fold - FOLD0)):
            return RAISE
        return CALL
    if can_raise and edge > g[7]:
        return RAISE
    if equity > to_call / (pot + to_call) + g[8] + g[9] * (num_bets - 1) - g[11] * (aggr - AGGR0):
        return CALL
    return FOLD


def lateness(position, num_players):
    """0 for the small blind, who acts first after the flop, up to 1 for the button, who acts last."""
    return ((position - 1) % num_players) / (num_players - 1)


def random_genomes(n, rng):
    return LOW + rng.random((n, N_GENES)) * (HIGH - LOW)


def pad(genome):
    """Extend an older 10-gene genome with zeros for the adaptive genes."""
    genome = np.asarray(genome, float)
    return np.concatenate([genome, np.zeros(N_GENES - len(genome))])


def save_model(genome, path=MODEL_PATH, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"genes": {name: round(float(v), 5) for name, v in zip(GENE_NAMES, genome)}, **meta}
    path.write_text(json.dumps(data, indent=2))


def load_model(path=MODEL_PATH):
    genes = json.loads(Path(path).read_text())["genes"]
    return np.array([genes.get(name, 0.0) for name in GENE_NAMES])


class EvolvedBot(Bot):
    name = "evolved"
    description = "Champion of the league training in evolve.py, loaded from data/evolved.json."

    def __init__(self, genome=None):
        self.genome = load_model() if genome is None else pad(genome)

    def act(self, obs):
        action = decide(
            self.genome,
            obs.street,
            obs.equity(),
            obs.num_opponents,
            obs.to_call,
            obs.pot,
            obs.num_bets,
            obs.can_raise,
            lateness(obs.position, obs.num_players),
            obs.rng.random(),
            obs.opp_loose,
            obs.opp_fold,
            obs.opp_aggr,
        )
        return "fcr"[action]
