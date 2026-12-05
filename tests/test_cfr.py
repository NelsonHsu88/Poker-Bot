import random

import numpy as np
import pytest

from pokerbot import cfr
from pokerbot.bots import BOTS
from pokerbot.cards import parse_cards
from pokerbot.engine import play_hand


def test_infoset_indexes_fit_the_table():
    assert cfr.RIVER_LEVELS == cfr.POST_BUCKETS
    top = cfr.infoset(3, cfr.POST_BUCKETS - 1, 0, 5, 4, 4, 9.0, 2.0, 99.0, 3, 1)
    assert top == cfr.N_INFOSETS - 1
    assert cfr.infoset(0, 168, 2, 5, 4, 4, 3.0, 1.0, 9.0, 0, 0) == cfr.PRE_SIZE - 1
    assert cfr.infoset(1, 0, 0, 5, 1, 0, 0.0, 1.0, 0.0, 0, 0) == cfr.PRE_SIZE


def test_hand_features_rank_hands_sensibly():
    np.random.seed(0)
    board = np.array(parse_cards("Qh7h2c"), np.int64)
    nuts = cfr.hand_features(*parse_cards("QsQd"), board, 3, 200, cfr.ROLLOUT_OPPONENTS, 96)
    draw = cfr.hand_features(*parse_cards("AhKh"), board, 3, 200, cfr.ROLLOUT_OPPONENTS, 96)
    air = cfr.hand_features(*parse_cards("4s3d"), board, 3, 200, cfr.ROLLOUT_OPPONENTS, 96)
    pair = cfr.hand_features(*parse_cards("9s9d"), board, 3, 200, cfr.ROLLOUT_OPPONENTS, 96)
    assert nuts[0] > draw[0] > air[0]
    assert nuts[1] > draw[1] > pair[1] > air[1]


def test_short_training_produces_a_valid_policy(tmp_path):
    out = tmp_path / "policy.npz"
    policy = cfr.train(iterations=32_000, batches=2, discount_batches=1, warmup_batches=0, threads=4, out=out, log=lambda _: None)
    assert np.allclose(policy.sum(axis=1), 1.0)
    loaded = cfr.load_policy(out)
    probs, _ = cfr.action_probabilities(loaded, 1, 10, 0, 5, 2, 0, 0.0, 1.0, 6.0, 1, 0)
    assert probs[0] == 0.0 and probs.sum() == pytest.approx(1.0)


def test_training_resumes_from_its_checkpoint(tmp_path):
    out, checkpoint = tmp_path / "policy.npz", tmp_path / "checkpoint.npz"
    cfr.train(iterations=32_000, batches=2, discount_batches=1, warmup_batches=0, threads=4, out=out,
              checkpoint=checkpoint, log=lambda _: None)
    assert int(np.load(checkpoint)["batch"]) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint.npz", "policy.npz"]
    lines = []
    cfr.train(iterations=48_000, batches=3, discount_batches=1, warmup_batches=0, threads=4, out=out,
              checkpoint=checkpoint, log=lines.append)
    assert lines[0] == "resuming at batch 2" and len(lines) == 2
    assert int(np.load(checkpoint)["batch"]) == 3


def test_pro_layer_leaves_balanced_tables_alone():
    w = np.array([4.0, 1.5, 4.0, 2.0, 0.1, 0.4, 0.3])
    assert cfr.pro_adjust(0.2, 0.5, 0.3, 1, 0.4, 2, 1.0, 6.0, True, 0.42, 0.28, w) == (0.2, 0.5, 0.3)
    p0, p1, p2 = cfr.pro_adjust(0.6, 0.4, 0.0, 1, 0.4, 2, 1.0, 6.0, True, 0.4, 0.9, w)
    assert p0 < 0.6 and p0 + p1 + p2 == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["cfr", "pro"])
def test_blueprint_bots_play_complete_hands(name):
    rng = random.Random(2)
    bots = [BOTS[name](), BOTS["tag"](), BOTS["station"](), BOTS["maniac"](), BOTS["jammer"]()]
    total = 0.0
    for h in range(200):
        result = play_hand(bots, h % 5, rng)
        assert abs(sum(result.net)) < 1e-9
        total += result.net[0]
    assert np.isfinite(total)
