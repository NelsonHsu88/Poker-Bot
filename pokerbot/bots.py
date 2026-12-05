"""Rule-based and learning bots. Each one turns an Observation into "f" (fold), "c" (check/call) or "r" (bet/raise)."""

from collections import defaultdict

import numpy as np


class Bot:
    name = "bot"
    description = ""

    def act(self, obs) -> str:
        raise NotImplementedError


class RandomBot(Bot):
    name = "random"
    description = "Picks uniformly among the legal actions."

    def act(self, obs):
        choices = ["c"]
        if obs.can_raise:
            choices.append("r")
        if obs.to_call > 0:
            choices.append("f")
        return obs.rng.choice(choices)


class CallingStation(Bot):
    name = "station"
    description = "Calls everything, never raises, never folds."

    def act(self, obs):
        return "c"


class Rock(Bot):
    name = "rock"
    description = "Tight-passive: plays premium hands and mostly calls."

    def act(self, obs):
        edge = obs.edge
        if obs.street == 0:
            if edge > 2.2:
                return "r"
            return "c" if edge > 1.5 else "f"
        if edge > 2.4:
            return "r"
        return "c" if obs.equity() > obs.pot_odds + 0.08 else "f"


class TightAggressive(Bot):
    name = "tag"
    description = "Tight-aggressive: raises good hands, calls with pot odds, folds the rest."

    def act(self, obs):
        edge = obs.edge
        if obs.street == 0:
            if edge > 1.6 or (edge > 1.3 and obs.num_bets == 1):
                return "r"
            if edge > 1.2 and obs.to_call <= obs.bet_size:
                return "c"
            return "f"
        if edge > 1.6:
            return "r"
        return "c" if obs.equity() > obs.pot_odds else "f"


class Maniac(Bot):
    name = "maniac"
    description = "Loose-aggressive: plays most hands, raises often, bluffs a third of the time."

    def act(self, obs):
        edge = obs.edge
        if obs.street == 0:
            if edge > 0.9:
                return "r"
            return "c" if edge > 0.7 else "f"
        if edge > 1.1 or obs.rng.random() < 0.3:
            return "r"
        return "c" if obs.equity() > 0.7 * obs.pot_odds else "f"


class PotOddsBot(Bot):
    name = "math"
    description = "Calls whenever equity beats the pot odds and raises with a clear edge."

    def act(self, obs):
        if obs.edge > 1.4:
            return "r"
        return "c" if obs.equity() > obs.pot_odds else "f"


class Jammer(Bot):
    name = "jammer"
    description = "Bets and raises every time it can: the fixed-limit version of going all-in every hand."

    def act(self, obs):
        return "r" if obs.can_raise else "c"


class Folder(Bot):
    name = "folder"
    description = "Weak-tight: limps or calls a quarter of its hands, then folds to almost any bet."

    def act(self, obs):
        edge = obs.edge
        if obs.street == 0:
            if edge > 2.4:
                return "r"
            return "c" if edge > 1.25 and obs.num_bets <= 1 else "f"
        if obs.to_call == 0:
            return "r" if edge > 2.0 else "c"
        return "c" if edge > 2.2 else "f"


class Reader(Bot):
    name = "reader"
    description = "Tight-aggressive base that reads the table: bluffs players who fold too much and calls down aggressive ones."

    def act(self, obs):
        edge = obs.edge
        if obs.street == 0:
            loose_shift = 1.5 * (obs.opp_loose - 0.3)
            if edge > 1.5 - loose_shift or (edge > 1.3 - loose_shift and obs.num_bets == 1):
                return "r"
            return "c" if edge > 1.2 and obs.to_call <= obs.bet_size else "f"
        if obs.to_call == 0:
            bluff = max(0.0, 1.5 * (obs.opp_fold - 0.4))
            value_bar = 1.4 - 2.0 * max(0.0, 0.4 - obs.opp_fold)
            return "r" if edge > value_bar or obs.rng.random() < bluff else "c"
        if edge > 1.8:
            return "r"
        return "c" if obs.equity() > obs.pot_odds - 0.6 * (obs.opp_aggr - 0.3) else "f"


class Learner(Bot):
    name = "learner"
    description = "Learns from scratch while it plays: an action value per (street, hand strength, facing a bet), updated with every hand's result."

    def __init__(self, epsilon=0.05, horizon=500):
        self.q = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.n = defaultdict(lambda: [0, 0, 0])
        self.visited = []
        self.epsilon = epsilon
        self.horizon = horizon

    def act(self, obs):
        state = (obs.street, min(int(obs.edge * 2), 5), obs.to_call > 0)
        legal = [1] + ([2] if obs.can_raise else []) + ([0] if obs.to_call > 0 else [])
        if obs.rng.random() < self.epsilon:
            action = obs.rng.choice(legal)
        else:
            q = self.q[state]
            action = max(legal, key=lambda a: q[a])
        self.visited.append((state, action))
        return "fcr"[action]

    def end_hand(self, net):
        for state, action in self.visited:
            counts = self.n[state]
            counts[action] += 1
            q = self.q[state]
            q[action] += (net - q[action]) / min(counts[action], self.horizon)
        self.visited.clear()


class CFRBot(Bot):
    name = "cfr"
    description = "Blueprint strategy from Monte Carlo CFR self-play (cfr.py): a mixed fold/call/raise strategy for every abstract spot."

    def __init__(self, path=None):
        from .cfr import POLICY_PATH, load_policy

        self.policy = load_policy(path or POLICY_PATH)

    def probabilities(self, obs):
        from .cfr import action_probabilities, hand_bucket

        key = ("cfr-bucket", obs.hole, obs.street)
        if key not in obs._cache:
            obs._cache[key] = hand_bucket(obs.hole, obs.board, self.policy, obs.rng.getrandbits(31))
        return action_probabilities(
            self.policy, obs.street, obs._cache[key], obs.position, obs.num_players, obs.num_opponents,
            obs.num_bets, obs.to_call, obs.bet_size, obs.pot, obs.behind, obs.initiative,
        )[0]

    def act(self, obs):
        p = self.probabilities(obs)
        u = obs.rng.random()
        return "f" if u < p[0] else "c" if u < p[0] + p[1] else "r"


class ProBot(CFRBot):
    name = "pro"
    description = "The strongest bot: the CFR blueprint plus a tuned exploitation layer that deviates only when opponents clearly play off balance."

    def __init__(self, path=None, params=None):
        super().__init__(path)
        from .pro import load_pro_params

        self.params = np.asarray(params if params is not None else load_pro_params(), float)

    def probabilities(self, obs):
        from .cfr import pro_adjust

        p = super().probabilities(obs)
        return np.array(pro_adjust(
            p[0], p[1], p[2], obs.street, obs.equity(), obs.num_opponents, obs.to_call, obs.pot,
            obs.can_raise, obs.opp_fold, obs.opp_aggr, self.params,
        ))


def _genome_bot(filename):
    def make():
        from pathlib import Path

        from .strategy import EvolvedBot, load_model

        return EvolvedBot(load_model(Path(__file__).parent / "data" / filename))

    return make


BOTS = {
    cls.name: cls
    for cls in (TightAggressive, Rock, Maniac, CallingStation, RandomBot, PotOddsBot, Jammer, Folder, Reader, Learner, CFRBot, ProBot)
}
BOTS["evolved"] = _genome_bot("evolved.json")
BOTS["evolved-v1"] = _genome_bot("evolved_v1.json")
BOTS["counter"] = _genome_bot("counter.json")
