"""Train a bot with a league of 10,000 evolving bots plus exploiters that hunt its weaknesses.

Training runs in cycles. Each cycle has two phases:

1. Main league. Every bot in the main population plays three kinds of tables per
   generation: population only; four members plus one league opponent; and one member
   against four copies of one league opponent. The league holds fixed styles
   (ARCHETYPES), every earlier generation's best bot (hall of fame), the exploiters found
   so far, and fresh random bots. The top `elite` share survives; the rest are children
   of tournament-selected parents (uniform crossover plus Gaussian mutation). At the end
   of the cycle the finalists play every opponent pool; the champion must have a worst
   matchup close to the best worst matchup, and among those has the best average.
2. Exploiters. A fresh population evolves with a single goal: win as much as possible at
   a table against four copies of that champion. The best exploiter's win rate is the
   champion's exploitability, and the top exploiters join the league for the next cycle.

The exploiters from the final cycle are never trained against, so the final
exploitability is an honest measure of how much a dedicated counter-strategy can win.
"""

import json
import time
from pathlib import Path

import numpy as np

from .fastsim import play_tables, preflop_table
from .strategy import GENE_NAMES, HIGH, LOW, N_GENES, pad, random_genomes, save_model

SEATS = 5
NEVER = 99.0
ALWAYS = -99.0
ARCHETYPES = {
    name: pad(g)
    for name, g in {
        "station": [NEVER, 0, ALWAYS, ALWAYS, 0, NEVER, 0, NEVER, ALWAYS, 0],
        "maniac": [0.9, 0, 0.7, 0.7, 0, 1.1, 0.3, 1.1, -0.2, 0],
        "rock": [2.2, 0, 1.5, 1.5, 0, 2.4, 0, 2.4, 0.08, 0],
        "tag": [1.3, 0.3, 1.2, 1.6, 0, 1.6, 0, 1.6, 0, 0],
        "math": [1.4, 0, 0.8, 1.0, 0, 1.4, 0, 1.4, 0, 0],
        "jammer": [ALWAYS, 0, ALWAYS, ALWAYS, 0, ALWAYS, 0, ALWAYS, ALWAYS, 0],
        "folder": [2.4, 0, 1.25, NEVER, 0, 2.0, 0, NEVER, 0.6, 0],
    }.items()
}


def _seed(*parts):
    return int(np.random.default_rng(list(parts)).integers(0, 2**31 - 1))


def _against(candidates, opponents, tables_each, hands, seed, pre_eq, rng, copies=False, policy=None):
    """bb/100 of each candidate in seat 0; the other seats are drawn from opponents (all the same one if copies)."""
    k = len(candidates)
    n = k * tables_each
    tables = np.empty((n, SEATS, N_GENES))
    tables[:, 0] = np.repeat(candidates, tables_each, axis=0)
    if copies:
        tables[:, 1:] = opponents[rng.integers(0, len(opponents), n)][:, None]
    else:
        tables[:, 1:] = opponents[rng.integers(0, len(opponents), (n, SEATS - 1))]
    net = play_tables(tables, hands, seed, pre_eq, policy)[:, 0].reshape(k, tables_each)
    return 100 * net.sum(axis=1) / (tables_each * hands)


def _league(hall_of_fame, exploiters, n, rng):
    """n league opponents: 40% archetypes, 25% past champions, 25% exploiters, 10% fresh random bots."""
    archetypes = np.stack(list(ARCHETYPES.values()))
    out = archetypes[rng.integers(0, len(archetypes), n)]
    pick = rng.random(n)
    for pool, lo, hi in ((hall_of_fame, 0.4, 0.65), (exploiters if len(exploiters) else hall_of_fame, 0.65, 0.9)):
        mask = (pick >= lo) & (pick < hi)
        if len(pool):
            out[mask] = pool[rng.integers(0, len(pool), mask.sum())]
    fresh = pick >= 0.9
    out[fresh] = random_genomes(fresh.sum(), rng)
    return out


def _fitness(pop, hall_of_fame, exploiters, hands, seed, step, pre_eq, rng):
    """bb/100 of every member over the three kinds of tables."""
    total = np.zeros(len(pop))
    played = 0

    perm = rng.permutation(len(pop))
    net = play_tables(pop[perm].reshape(-1, SEATS, N_GENES), hands, _seed(seed, step, 0), pre_eq)
    total[perm] += net.reshape(-1)
    played += hands

    perm = rng.permutation(len(pop))
    members = pop[perm].reshape(-1, SEATS - 1, N_GENES)
    tables = np.concatenate([members, _league(hall_of_fame, exploiters, len(members), rng)[:, None]], axis=1)
    net = play_tables(tables, hands, _seed(seed, step, 1), pre_eq)
    total[perm] += net[:, : SEATS - 1].reshape(-1)
    played += hands

    short = max(hands // 2, 1)
    for r in (2, 3):
        tables = np.repeat(_league(hall_of_fame, exploiters, len(pop), rng)[:, None], SEATS, axis=1)
        tables[:, 0] = pop
        total += play_tables(tables, short, _seed(seed, step, r), pre_eq)[:, 0]
        played += short
    return 100 * total / played


def _next_generation(pop, fitness, elite, mutation, rng):
    n = len(pop)
    order = np.argsort(-fitness)
    n_elite = max(1, int(elite * n))
    k = n - n_elite
    picks = rng.integers(0, n, (2, k, 3))
    parents = np.take_along_axis(picks, np.argmax(fitness[picks], axis=2)[..., None], axis=2)[..., 0]
    children = np.where(rng.random((k, N_GENES)) < 0.5, pop[parents[0]], pop[parents[1]])
    mutate = rng.random((k, N_GENES)) < 0.3
    children = children + mutate * rng.normal(0.0, mutation * (HIGH - LOW), (k, N_GENES))
    return np.concatenate([pop[order[:n_elite]], np.clip(children, LOW, HIGH)])


def matchups(candidates, pools, tables_each, hands, seed, pre_eq):
    """bb/100 of each candidate against each named pool; a pool of one genome means a table of 4 copies."""
    rng = np.random.default_rng(seed)
    return {
        name: _against(candidates, pool, tables_each, hands, _seed(seed, i), pre_eq, rng, copies=len(pool) == 1)
        for i, (name, pool) in enumerate(pools.items())
    }


def train_exploiters(target, population=2_000, generations=12, hands=300, seed=0, pre_eq=None, finalists=20, keep=3, policy=None):
    """Evolve bots that win the most at a table against four copies of `target`.

    Returns the `keep` best exploiters and their win rates re-measured on fresh hands,
    best first, so the reported number is not inflated by lucky selection.
    """
    pre_eq = preflop_table() if pre_eq is None else pre_eq
    rng = np.random.default_rng([seed, 7])
    pop = random_genomes(population, rng)
    targets = np.repeat(target[None, None], SEATS, axis=1)
    for gen in range(generations):
        tables = np.repeat(targets, population, axis=0)
        tables[:, 0] = pop
        fitness = 100 * play_tables(tables, hands, _seed(seed, 7, gen), pre_eq, policy)[:, 0] / hands
        if gen < generations - 1:
            pop = _next_generation(pop, fitness, 0.05, 0.08, rng)
    best = pop[np.argsort(-fitness)[:finalists]]
    rescored = _against(best, target[None], 40, 500, _seed(seed, 8), pre_eq, rng, copies=True, policy=policy)
    order = np.argsort(-rescored)[:keep]
    return best[order], rescored[order]


def evolve(
    population=10_000,
    cycles=4,
    generations=12,
    hands=250,
    exploiter_population=2_000,
    exploiter_generations=12,
    elite=0.05,
    mutation=0.08,
    seed=0,
    out="runs/evolve",
    finalists=50,
    playoff_tables=50,
    playoff_hands=400,
    tolerance=10.0,
    log=print,
):
    """hands: hands per kind of table per generation; each bot plays 3 x hands per generation.

    The champion is the finalist with the best average matchup among those whose worst
    matchup is within `tolerance` bb/100 of the best worst matchup. A strict maximin
    would let playoff noise in near-zero matchups decide, and ignore large real
    differences elsewhere.
    """
    if population % (SEATS * (SEATS - 1)):
        raise ValueError(f"population must be a multiple of {SEATS * (SEATS - 1)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pre_eq = preflop_table()
    fresh = random_genomes(5_000, np.random.default_rng(seed + 1))
    yardsticks = {"random bots": fresh, **{name: g[None] for name, g in ARCHETYPES.items()}}
    checkpoint = out / "checkpoint.npz"
    history_path = out / "history.json"
    if checkpoint.exists() and history_path.exists():
        saved = np.load(checkpoint)
        pop, hall_of_fame, exploiters = saved["population"], saved["hall_of_fame"], saved["exploiters"]
        history = json.loads(history_path.read_text())
        log(f"resuming after cycle {len(history['cycles'])}")
    else:
        pop = random_genomes(population, np.random.default_rng(seed))
        hall_of_fame = np.empty((0, N_GENES))
        exploiters = np.empty((0, N_GENES))
        history = {"population": population, "generations": [], "cycles": []}

    for cycle in range(len(history["cycles"]), cycles):
        for gen in range(generations):
            step = cycle * generations + gen
            start = time.perf_counter()
            rng = np.random.default_rng([seed, step])
            fitness = _fitness(pop, hall_of_fame, exploiters, hands, seed, step, pre_eq, rng)
            best = pop[np.argmax(fitness)]
            hall_of_fame = np.concatenate([hall_of_fame, best[None]])
            history["generations"].append(
                {
                    "generation": step,
                    "cycle": cycle,
                    "top10pct_fitness": float(np.sort(fitness)[-len(pop) // 10 :].mean()),
                    "best": dict(zip(GENE_NAMES, map(float, best))),
                    "mean": dict(zip(GENE_NAMES, map(float, pop.mean(axis=0)))),
                }
            )
            if gen < generations - 1:
                pop = _next_generation(pop, fitness, elite, mutation, rng)
            log(
                f"cycle {cycle} gen {step:3d}  top10% {history['generations'][-1]['top10pct_fitness']:6.1f} bb/100  "
                f"({time.perf_counter() - start:.0f}s)"
            )

        start = time.perf_counter()
        candidates = np.concatenate([pop[np.argsort(-fitness)[:finalists]], hall_of_fame[-10:]])
        pools = {"final population": pop, "hall of fame": hall_of_fame, **yardsticks}
        for i, e in enumerate(exploiters):
            pools[f"exploiter {i}"] = e[None]
        scores = matchups(candidates, pools, playoff_tables, playoff_hands, _seed(seed, cycle, 3), pre_eq)
        table = np.stack(list(scores.values()))
        worst = table.min(axis=0)
        robust = worst >= worst.max() - tolerance
        winner = int(np.argmax(np.where(robust, table.mean(axis=0), -np.inf)))
        champion = candidates[winner]
        found, found_scores = train_exploiters(
            champion, exploiter_population, exploiter_generations, 300, _seed(seed, cycle, 4), pre_eq
        )
        summary = {
            "cycle": cycle,
            "champion": dict(zip(GENE_NAMES, map(float, champion))),
            "playoff_bb100": {name: round(float(v[winner]), 1) for name, v in scores.items()},
            "exploitability_bb100": round(float(found_scores[0]), 1),
            "exploiter_scores": [round(float(x), 1) for x in found_scores],
            "best_exploiter": dict(zip(GENE_NAMES, map(float, found[0]))),
        }
        history["cycles"].append(summary)
        worst = min(summary["playoff_bb100"], key=summary["playoff_bb100"].get)
        log(
            f"cycle {cycle} champion: worst playoff matchup {worst} {summary['playoff_bb100'][worst]:+.1f} bb/100; "
            f"best exploiter wins {found_scores[0]:+.1f} bb/100 against it ({time.perf_counter() - start:.0f}s)"
        )
        save_model(champion, out / f"champion_{cycle}.json", cycle=cycle, playoff_bb100=summary["playoff_bb100"])
        save_model(found[0], out / f"exploiter_{cycle}.json", cycle=cycle, bb100_vs_champion=summary["exploitability_bb100"])
        exploiters = np.concatenate([exploiters, found])
        np.savez(checkpoint, population=pop, fitness=fitness, hall_of_fame=hall_of_fame, exploiters=exploiters)
        history_path.write_text(json.dumps(history))

    last = history["cycles"][-1]
    champion = np.array([last["champion"][g] for g in GENE_NAMES])
    meta = {
        "population": population,
        "cycles": cycles,
        "generations": cycles * generations,
        "hands_per_bot_per_generation": 3 * hands,
        "seed": seed,
        "playoff_bb100": last["playoff_bb100"],
        "exploitability_bb100": last["exploitability_bb100"],
    }
    save_model(champion, out / "evolved.json", **meta)
    save_model(
        np.array([last["best_exploiter"][g] for g in GENE_NAMES]),
        out / "counter.json",
        trained_against="the final champion",
        bb100_vs_champion=last["exploitability_bb100"],
    )
    return champion, history, meta
