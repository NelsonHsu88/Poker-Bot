import argparse
import os
import time

from .bots import BOTS
from .cards import RANKS
from .equity import equity
from .preflop import CLASS_NAMES, equity_grid, range_percent


def _print_grid(values, fmt):
    print("     " + "".join(f"{r:>5}" for r in reversed(RANKS)))
    for row in range(13):
        cells = "".join(f"{fmt(values[row * 13 + col]):>5}" for col in range(13))
        print(f"{RANKS[12 - row]:>5}" + cells)


def _table(rows):
    cols = list(rows[0])
    widths = [max(len(str(c)), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).rjust(w) for c, w in zip(cols, widths)))


def cmd_equity(args):
    start = time.perf_counter()
    results = equity(args.hands, args.board, args.opponents, args.iterations, args.seed)
    took = time.perf_counter() - start
    opp = f" + {args.opponents} random" if args.opponents else ""
    print(f"{' vs '.join(args.hands)}{opp}, board [{args.board or '-'}], {args.iterations:,} runouts in {took:.2f}s")
    _table([{k: (f"{v:.2%}" if isinstance(v, float) else v) for k, v in r.items()} for r in results])


def cmd_table(args):
    print(f"Preflop equity vs {args.opponents} random hand(s); rows are the first card, suited above the diagonal")
    _print_grid(equity_grid(args.opponents), lambda v: f"{100 * v:.0f}")


def cmd_simulate(args):
    from .simulate import simulate

    start = time.perf_counter()
    stats = simulate(args.bots, args.hands, args.workers, args.seed)
    took = time.perf_counter() - start
    print(f"{args.hands:,} hands in {took:.1f}s ({args.hands / took:,.0f} hands/s)")
    _table([s.as_row() for s in stats])
    if args.chart:
        from .charts import simulator_chart

        simulator_chart(args.chart, stats)
        print(f"chart written to {args.chart}")


def cmd_solve(args):
    from .pushfold import solve_push_fold

    start = time.perf_counter()
    sol = solve_push_fold(args.players, args.stack, args.ante, args.iterations, args.seed)
    print(f"{args.players}-max push/fold at {args.stack:g}bb, ante {args.ante:g}: {args.iterations:,} CFR+ iterations in {time.perf_counter() - start:.1f}s")
    for pos in sol.positions[:-1]:
        freqs = sol.push_range(pos)
        print(f"\n{pos} open-shoves {range_percent(freqs):.1f}% (percent of the time each hand shoves):")
        _print_grid(freqs, lambda v: "." if v < 0.05 else f"{100 * v:.0f}")
    bb, sb = sol.positions[-1], sol.positions[-2]
    freqs = sol.call_range(bb, sb)
    print(f"\n{bb} calls a {sb} shove {range_percent(freqs):.1f}%:")
    _print_grid(freqs, lambda v: "." if v < 0.05 else f"{100 * v:.0f}")
    if args.chart:
        from .charts import pushfold_chart

        pushfold_chart(args.chart, sol)
        print(f"chart written to {args.chart}")


def cmd_charts(args):
    from .charts import make_all, simulator_chart
    from .simulate import simulate

    stats = simulate(args.bots, args.hands, args.workers, args.seed)
    sweep = make_all(args.out, stats, args.iterations, args.sweep_iterations)
    print(f"charts written to {args.out}")
    _table([s.as_row() for s in stats])
    rows = [{"stack": s, **{k: f"{v:.1f}" for k, v in pcts.items()}} for s, pcts in sweep.items()]
    _table(rows)


def cmd_evolve(args):
    import json
    import shutil
    from pathlib import Path

    from .charts import evolution_chart
    from .evolve import evolve
    from .strategy import MODEL_PATH

    evolve(
        population=args.population,
        cycles=args.cycles,
        generations=args.generations,
        hands=args.hands,
        exploiter_population=args.exploiter_population,
        exploiter_generations=args.exploiter_generations,
        seed=args.seed,
        out=args.out,
    )
    history = json.loads(Path(args.out, "history.json").read_text())
    evolution_chart(Path(args.out) / "evolution.png", history)
    print(f"model, history and chart written to {args.out}")
    if args.install:
        for name in ("evolved.json", "counter.json"):
            shutil.copy(Path(args.out) / name, MODEL_PATH.parent / name)
        print(f"installed as the 'evolved' and 'counter' bots in {MODEL_PATH.parent}")


def cmd_benchmark(args):
    from .simulate import benchmark

    _table(benchmark(args.bot, args.baselines, args.opponents, args.hands, args.workers, args.seed))


def cmd_ui(args):
    from .web.server import run

    print(f"Poker Bot Lab running at http://{args.host}:{args.port} (Ctrl+C to stop)")
    run(args.host, args.port, not args.no_browser)


def cmd_train_cfr(args):
    from .cfr import POLICY_PATH, train

    train(args.iterations, args.batches, args.batches // 2, max(1, args.batches // 10), args.threads, args.seed,
          args.out or POLICY_PATH, args.checkpoint)
    print(f"policy written to {args.out or POLICY_PATH}")


def cmd_tune_pro(args):
    from .pro import PRO_PATH, tune

    tune(args.samples, seed=args.seed)
    print(f"pro parameters written to {PRO_PATH}")


def cmd_exploit(args):
    from .pro import exploitability

    found, scores = exploitability(args.target, args.population, args.generations, args.seed)
    print(f"best exploiters against {args.target} win {', '.join(f'{s:+.1f}' for s in scores)} bb/100")


def main(argv=None):
    p = argparse.ArgumentParser(prog="pokerbot", description="Poker AI playground")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("equity", help="Monte Carlo equity of hands against each other and random opponents")
    e.add_argument("hands", nargs="+", help="hole cards like AsAh KdKc")
    e.add_argument("--board", default="", help="0 to 5 board cards like 2c7d9h")
    e.add_argument("-o", "--opponents", type=int, default=0, help="extra opponents with random hands")
    e.add_argument("-n", "--iterations", type=int, default=200_000)
    e.add_argument("--seed", type=int)
    e.set_defaults(func=cmd_equity)

    t = sub.add_parser("table", help="print the 13x13 preflop equity table")
    t.add_argument("-o", "--opponents", type=int, default=4, choices=[1, 2, 3, 4])
    t.set_defaults(func=cmd_table)

    s = sub.add_parser("simulate", help="5-player limit hold'em bot tournament")
    s.add_argument("--bots", nargs="+", default=["tag", "rock", "maniac", "station", "random"], choices=sorted(BOTS))
    s.add_argument("-n", "--hands", type=int, default=100_000)
    s.add_argument("-w", "--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--chart", help="write a bar chart PNG here")
    s.set_defaults(func=cmd_simulate)

    v = sub.add_parser("solve", help="push/fold equilibrium with CFR+")
    v.add_argument("-p", "--players", type=int, default=5, choices=[2, 3, 4, 5, 6])
    v.add_argument("-s", "--stack", type=float, default=10.0, help="effective stack in big blinds")
    v.add_argument("--ante", type=float, default=0.0, help="ante per player in big blinds")
    v.add_argument("-n", "--iterations", type=int, default=20_000_000)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--chart", help="write a range-grid PNG here")
    v.set_defaults(func=cmd_solve)

    c = sub.add_parser("charts", help="regenerate every chart in docs/img")
    c.add_argument("--out", default="docs/img")
    c.add_argument("--bots", nargs="+", default=["tag", "rock", "maniac", "station", "random"], choices=sorted(BOTS))
    c.add_argument("--hands", type=int, default=200_000)
    c.add_argument("-w", "--workers", type=int, default=4)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--iterations", type=int, default=20_000_000)
    c.add_argument("--sweep-iterations", type=int, default=10_000_000)
    c.set_defaults(func=cmd_charts)

    g = sub.add_parser("evolve", help="train a bot with a genetic algorithm over a large population")
    g.add_argument("--population", type=int, default=10_000)
    g.add_argument("--cycles", type=int, default=5, help="league + exploiter cycles")
    g.add_argument("--generations", type=int, default=10, help="main-league generations per cycle")
    g.add_argument("--hands", type=int, default=250, help="hands per kind of table per generation (each bot plays 3x this)")
    g.add_argument("--exploiter-population", type=int, default=2_000)
    g.add_argument("--exploiter-generations", type=int, default=15)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="runs/evolve", help="checkpoint directory; rerunning resumes from it")
    g.add_argument("--install", action="store_true", help="copy the champion to pokerbot/data/evolved.json")
    g.set_defaults(func=cmd_evolve)

    b = sub.add_parser("benchmark", help="a bot vs held-out opponents, next to baseline bots at the same tables")
    b.add_argument("bot", nargs="?", default="evolved", choices=sorted(BOTS))
    b.add_argument("--baselines", nargs="*", default=["evolved-v1", "tag"], choices=sorted(BOTS))
    b.add_argument(
        "--opponents",
        nargs="+",
        default=["tag", "rock", "maniac", "station", "math", "random", "jammer", "folder", "learner", "reader", "counter"],
        choices=sorted(BOTS),
    )
    b.add_argument("-n", "--hands", type=int, default=100_000)
    b.add_argument("-w", "--workers", type=int, default=4)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=cmd_benchmark)

    u = sub.add_parser("ui", help="open the browser UI: hand analyzer, bot simulator and playable table")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8000)
    u.add_argument("--no-browser", action="store_true")
    u.set_defaults(func=cmd_ui)

    f = sub.add_parser("train-cfr", help="train the CFR blueprint strategy with Monte Carlo CFR self-play")
    f.add_argument("-n", "--iterations", type=int, default=150_000_000)
    f.add_argument("--batches", type=int, default=60)
    f.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", help="where to write the policy (default: pokerbot/data/cfr_policy.npz)")
    f.add_argument("--checkpoint", help="raw tables saved after every batch; rerunning resumes from here")
    f.set_defaults(func=cmd_train_cfr)

    tp = sub.add_parser("tune-pro", help="tune the pro bot's exploitation layer on top of the CFR blueprint")
    tp.add_argument("--samples", type=int, default=40)
    tp.add_argument("--seed", type=int, default=0)
    tp.set_defaults(func=cmd_tune_pro)

    ex = sub.add_parser("exploit", help="evolve bots to beat a strategy and report how much they win")
    ex.add_argument("target", nargs="?", default="pro", help="cfr, pro, or a path to a genome .json")
    ex.add_argument("--population", type=int, default=2_000)
    ex.add_argument("--generations", type=int, default=15)
    ex.add_argument("--seed", type=int, default=0)
    ex.set_defaults(func=cmd_exploit)

    args = p.parse_args(argv)
    args.func(args)
