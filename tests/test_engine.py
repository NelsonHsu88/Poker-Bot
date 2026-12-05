import random

from pokerbot.bots import BOTS
from pokerbot.engine import play_hand
from pokerbot.simulate import simulate


def test_hands_are_zero_sum():
    rng = random.Random(0)
    bots = [BOTS[name]() for name in ["tag", "rock", "maniac", "station", "random"]]
    for h in range(500):
        result = play_hand(bots, h % 5, rng)
        assert abs(sum(result.net)) < 1e-9


def test_everyone_folds_to_big_blind():
    class Folder:
        def act(self, obs):
            return "f"

    result = play_hand([Folder() for _ in range(5)], 0, random.Random(1))
    assert result.net == [0.0, -0.5, 0.5, 0.0, 0.0]


def test_reads_and_learning_hooks():
    import numpy as np

    from pokerbot.strategy import N_STATS, opponent_features

    bots = [BOTS["jammer"](), BOTS["station"](), BOTS["station"](), BOTS["learner"](), BOTS["reader"]()]
    reads = np.zeros((5, N_STATS))
    rng = random.Random(4)
    for h in range(300):
        play_hand(bots, h % 5, rng, reads)
    only_jammer = np.array([True, False, False, False, True])
    loose, fold, aggr = opponent_features(reads, only_jammer, 4)
    assert aggr > 0.9 and fold < 0.1
    assert bots[3].q and not bots[3].visited


def test_station_beats_random_and_stats_add_up():
    stats = simulate(["station", "random", "random"], hands=3_000, seed=3)
    assert stats[0].label == "station"
    assert sum(s.net for s in stats) < 1e-6
    assert all(s.hands == 3_000 for s in stats)
