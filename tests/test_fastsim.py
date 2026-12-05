import json
import random

import numpy as np
import pytest

from pokerbot.engine import play_hand
from pokerbot.evolve import evolve
from pokerbot.fastsim import play_tables, preflop_table
from pokerbot.strategy import N_STATS, EvolvedBot, load_model, pad, random_genomes

TIGHT = pad([1.8, 0.4, 1.4, 1.8, 0.1, 1.5, 0.05, 2.0, 0.0, 0.05])
STATION = pad([99, 0, -99, -99, 0, 99, 0, 99, -99, 0])
READER = pad([1.8, 0.4, 1.4, 1.8, 0.1, 1.5, 0.05, 2.0, 0.0, 0.05, 1.5, 0.5, 3.0, 0.5])


def python_engine_bb100(hero, villain, hands, seed):
    rng = random.Random(seed)
    bots = [EvolvedBot(hero)] + [EvolvedBot(villain) for _ in range(4)]
    reads = np.zeros((5, N_STATS))
    return 100 * sum(play_hand(bots, h % 5, rng, reads).net[0] for h in range(hands)) / hands


@pytest.mark.parametrize("hero", [TIGHT, READER])
def test_both_engines_agree(hero):
    tables = np.stack([np.stack([hero] + [STATION] * 4)] * 40)
    fast = 100 * play_tables(tables, 500, 11, preflop_table())[:, 0].sum() / 20_000
    slow = python_engine_bb100(hero, STATION, 20_000, 12)
    assert fast > 20
    assert fast == pytest.approx(slow, abs=12)


def test_adaptive_genes_shift_decisions():
    from pokerbot.strategy import CALL, FOLD, RAISE, decide

    def postflop(genome, equity, to_call, fold, aggr):
        return decide(genome, 1, equity, 1, to_call, 4.0, 1 if to_call else 0, True, 0.5, 0.99, 0.3, fold, aggr)

    assert postflop(TIGHT, 0.7, 0, 0.05, 0.3) == CALL
    assert postflop(READER, 0.7, 0, 0.05, 0.3) == RAISE
    assert postflop(TIGHT, 0.15, 1, 0.4, 0.9) == FOLD
    assert postflop(READER, 0.15, 1, 0.4, 0.9) == CALL


def test_compiled_tables_are_zero_sum():
    net = play_tables(random_genomes(100, np.random.default_rng(0)).reshape(20, 5, -1), 200, 3, preflop_table())
    assert np.abs(net.sum(axis=1)).max() < 1e-9


def test_training_runs_and_saves_models(tmp_path):
    champion, history, meta = evolve(
        population=100, cycles=2, generations=1, hands=40, exploiter_population=40, exploiter_generations=2,
        out=tmp_path, finalists=5, playoff_tables=4, playoff_hands=50, log=lambda _: None,
    )
    assert len(history["cycles"]) == 2 and len(history["generations"]) == 2
    assert np.allclose(load_model(tmp_path / "evolved.json"), champion, atol=1e-4)
    assert "bb100_vs_champion" in json.loads((tmp_path / "counter.json").read_text())


def test_old_models_load_with_adaptive_genes_off(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"genes": {"pf_raise": 1.0}}))
    genome = load_model(path)
    assert genome[0] == 1.0 and not genome[10:].any()
