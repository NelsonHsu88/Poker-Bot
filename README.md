# poker-bot

A poker AI playground in Python: a fast hand evaluator, a Monte Carlo equity calculator, a 5-player bot simulator, and a counterfactual regret minimization (CFR) solver for push-or-fold poker, plus the charts that come out of them. The hot loops are compiled with [Numba](https://numba.pydata.org/), so 200,000 equity runouts take a quarter of a second, the simulator plays about 13,000 hands a second per core, and the solver runs 600,000 CFR iterations a second.

```bash
pip install -e ".[dev]"
pytest -q
```

## 1. Monte Carlo equity calculator

Deal random runouts thousands of times and count how often each hand wins. Known hands, a partial board, and any number of random opponents can be mixed.

```
$ pokerbot equity AsAh -o 4
AsAh + 4 random, board [-], 200,000 runouts in 0.26s
hand  equity     win    tie
AsAh  55.76%  55.54%  0.56%

$ pokerbot equity AhKh QsQc --board Qh7h2c
hand  equity     win    tie
AhKh  25.40%  25.40%  0.00%
QsQc  74.60%  74.60%  0.00%
```

`pokerbot table -o 4` prints the 169-hand preflop table, which ships precomputed in [pokerbot/data/preflop_equity.json](pokerbot/data/preflop_equity.json) (100,000 runouts per hand against 1 to 4 random opponents).

![Preflop equity vs 4 random hands](docs/img/preflop_equity.png)

From Python:

```python
from pokerbot import equity
equity(["AsAh", "KdKc"], board="2c7d9h", opponents=2, iterations=100_000)
```

## 2. Five-player bot simulator

[pokerbot/engine.py](pokerbot/engine.py) deals fixed-limit hold'em (blinds 0.5/1, bets 1/1/2/2, 4-bet cap) between bots defined in [pokerbot/bots.py](pokerbot/bots.py). Each bot sees its cards, the board, the pot, and the price to call, and can ask for its equity against the opponents still in the hand. Seats are reshuffled every 5,000 hands and the button rotates every hand, so position luck washes out.

| bot | style |
| --- | --- |
| `tag` | tight-aggressive: raises good hands, calls when equity beats the pot odds |
| `rock` | tight-passive: premium hands only, mostly calls |
| `maniac` | loose-aggressive: plays most hands, raises often, bluffs 30% of the time |
| `station` | calls everything |
| `random` | uniform among legal actions |
| `math` | pure pot-odds caller that raises with a clear edge |
| `jammer` | bets and raises every time it can (the fixed-limit version of always going all-in) |
| `folder` | weak-tight: plays a quarter of its hands, then folds to almost any bet |
| `reader` | tight-aggressive, and adjusts to each opponent's fold rate, looseness and aggression |
| `learner` | starts knowing nothing and learns action values from every hand's result |
| `evolved`, `evolved-v1`, `counter` | trained models from section 5 |

```
$ pokerbot simulate -n 1000000 -w 4
    bot    hands  bb/100  ±95%  VPIP%  PFR%  WSD%
 maniac  1000000  155.03  2.12   83.6  59.0  48.5
    tag  1000000    81.2  1.55   15.8   9.9  53.3
   rock  1000000   16.78   0.9    5.5   1.1  57.6
station  1000000  -88.31  1.98   95.3   0.0  40.8
 random  1000000  -164.7  1.24   65.6  38.2  42.4
```

![Bot tournament results](docs/img/simulator.png)

Against a table with a calling station and a random bot, relentless aggression pays best: the maniac's raises get called by worse hands and its bluffs are only called by the station. Swap the lineup (`--bots tag rock maniac math math`) and the ordering changes, which is the fun part. To add a bot, subclass `Bot`, implement `act(obs)` returning `"f"`, `"c"`, or `"r"`, and register it in `BOTS`.

## 3. Push/fold equilibrium with CFR

[pokerbot/pushfold.py](pokerbot/pushfold.py) solves the short-stack game where every player either shoves all-in or folds, and anyone facing a shove calls or folds. Information sets are (seat, which earlier seats are already in, hand class), so a 5-max game has 31 decision nodes times 169 hands.

The solver is chance-sampled CFR+: each iteration deals five hands and a board, which fixes the payoff of all 32 in/out combinations, then walks the tree bottom-up and updates every player's regrets at once. Regrets are floored at zero and the average strategy is weighted linearly by iteration. Heads-up at 10bb it lands on the known Nash ranges (SB shoves 57%, BB calls 39%), and two seeds at 60M iterations agree to within 0.2 points.

```
$ pokerbot solve -p 5 -s 10
5-max push/fold at 10bb, ante 0: 20,000,000 CFR+ iterations in 34s
UTG open-shoves 20.5% ...
```

![5-max push/fold ranges at 10bb](docs/img/pushfold_10bb.png)

The grids show how often each hand goes in. Hands that sit near 0% or 100% are clear decisions; the mixed ones in between are close to break-even, and the few-percent floor on trash hands is left over from the early, near-random iterations in the average.

## 4. Analysis: how ranges move with stack size

`pokerbot charts` reruns the solver at every stack depth from 3bb to 25bb and redraws every chart in [docs/img](docs/img).

![Push/fold ranges vs stack size](docs/img/stack_sweep.png)

| stack | UTG | CO | BTN | SB | BB calls SB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3bb | 33.2% | 37.4% | 43.3% | 75.6% | 85.1% |
| 5bb | 30.4% | 33.8% | 40.3% | 68.3% | 58.7% |
| 10bb | 21.3% | 26.5% | 32.5% | 54.5% | 36.9% |
| 15bb | 16.0% | 20.7% | 28.0% | 43.6% | 28.8% |
| 25bb | 11.2% | 14.2% | 19.7% | 34.7% | 20.1% |

## 5. A trained bot: 10,000 bots, adversarial exploiters, and opponent reads

[pokerbot/strategy.py](pokerbot/strategy.py) describes a whole limit hold'em strategy with 14 numbers. Ten of them are fixed thresholds: preflop raise and call levels, how much each extra bet raises them, a position bonus, postflop bet, raise and call levels, and a bluff rate. The other four adapt to the table. Every engine tracks each seat's recent behavior, with older hands fading out, in three reads: how loose the player is preflop, how often they fold to a bet, and how aggressive they are after the flop. The adaptive genes decide how much to change based on those reads, for example how much more to bluff players who fold too often.

[pokerbot/fastsim.py](pokerbot/fastsim.py) is a compiled copy of the game engine in which every seat plays one of these strategies, running at about 75,000 hands a second on 16 cores. [pokerbot/evolve.py](pokerbot/evolve.py) trains in cycles, borrowing the main-agent plus exploiter league design used for game-playing AIs:

1. **Main league.** 10,000 bots start with random settings. In each generation, each bot plays 750 hands at three kinds of tables: population only, four members plus one league opponent, and alone against four copies of one league opponent. The league holds fixed styles (calling station, maniac, rock, TAG, pot-odds, always-raise, weak-tight folder), every earlier generation's best bot, every exploiter found so far, and fresh random bots. The top 5% survive and the rest are replaced by mutated children of strong parents.
2. **Champion.** After 10 generations, the 60 finalists play 20,000 to 40,000 hands against every opponent pool. The champion is the finalist with the best average result among those whose worst result is within 10 bb/100, roughly the noise level, of the best worst result.
3. **Exploiters.** A fresh population of 2,000 bots evolves for 15 generations to win as much as possible against four copies of that champion. The best exploiter's win rate measures how exploitable the champion is, and the top three exploiters join the league for the next cycle.

```bash
pokerbot evolve --population 10000 --cycles 6 --out runs/league --install   # about 3.5 hours on 16 cores
pokerbot benchmark evolved -n 100000 -w 16
```

![Adversarial training](docs/img/evolution.png)

The red bars show how much a dedicated counter-strategy can win against each cycle's champion. That fell from 31.8 bb/100 in cycle 1 to 15.0 in cycle 5. The green line is the champion's worst playoff result, and it falls because every cycle adds harder exploiters to the playoff. The first five cycles picked the champion by worst matchup alone. That made cycle 5's champion hard to exploit, but it won only +54 bb/100 against calling stations, because noise among near-zero matchups decided the pick. Cycle 6 used the rule in step 2, which traded some robustness (24.7 bb/100 exploitable) for a much stronger average, and its champion is the shipped model.

**Held-out test, 100,000 hands per cell.** The test runs in the regular Python engine against hand-written bots, which are separate code from the training league. Three of them never appeared in training in any form: `learner`, which learns action values from every hand's result as it plays; `reader`, which bluffs players who fold too much and calls down aggressive ones; and `counter`, the exploiter evolved to beat this exact champion. `evolved-v1` is the previous model without adaptive genes or exploiter training. Each column plays at the same tables:

| opponents | evolved (v2) | evolved-v1 | tag |
| --- | ---: | ---: | ---: |
| 4 × tag | **+32.5 ± 3.1** | +25.6 ± 2.6 | +1.3 ± 1.6 |
| 4 × rock | **+79.7 ± 1.4** | +53.5 ± 1.1 | +17.1 ± 0.7 |
| 4 × maniac | **+114.9 ± 11.1** | +86.5 ± 9.8 | +43.3 ± 6.1 |
| 4 × station | +96.0 ± 5.0 | **+158.3 ± 6.0** | +112.4 ± 4.0 |
| 4 × math | +44.9 ± 5.1 | +51.2 ± 4.8 | +8.1 ± 3.4 |
| 4 × random | +204.1 ± 5.1 | **+230.4 ± 5.2** | +48.6 ± 2.9 |
| 4 × jammer (always raises) | **+167.5 ± 14.6** | +53.5 ± 11.5 | +78.3 ± 8.2 |
| 4 × folder (folds easily) | **+142.7 ± 0.5** | +87.6 ± 0.6 | +15.2 ± 0.5 |
| 4 × learner | **+64.9 ± 4.1** | +58.1 ± 3.8 | +19.2 ± 2.9 |
| 4 × reader | **+64.4 ± 9.5** | −5.0 ± 3.8 | −0.9 ± 2.2 |
| 4 × counter | −11.9 ± 4.4 | +9.6 ± 3.8 | +8.9 ± 1.6 |
| tag, rock, maniac, station | +124.6 ± 6.7 | **+165.8 ± 6.9** | +74.8 ± 4.7 |
| jammer, folder, learner, reader | **+246.7 ± 10.1** | +205.4 ± 8.4 | +34.1 ± 3.4 |

The v2 model beats every opponent except its own counter-bot, and beats the old model in 8 of 13 lineups. The biggest jumps are against the table-reading bot (from −5 to +64) and the always-raise bot (from +54 to +168). It still trails v1 against pure calling stations and random bots, because it bets less thinly into players who never fold.

The one losing row is the expected one. `counter` was evolved specifically to beat this champion, and it wins 11.9 bb/100 from it, while it loses to v1 and TAG. That's the general lesson of the exploiter loop: any fixed strategy can be countered by an opponent built against it, so the realistic goal is to keep that counter's profit small, not zero.

## Caveats

- The "edge" is measured against bots in this simulator. Real players adapt, read betting patterns, and don't play from fixed thresholds, so these win rates say nothing about a real table. Running a bot on real-money poker sites also breaks their terms of service.

- Bots estimate equity against random hands, not against what their opponents' actions say they hold. That is the obvious next upgrade.
- CFR is only guaranteed to find a Nash equilibrium in two-player zero-sum games. In 5-player push/fold it converges to a stable, sensible strategy, but that is an empirical result, not a theorem.
- Payoffs are chip EV. Tournament pay jumps (ICM) are not modeled, and the solver allows no limping or min-raising.

## Layout

```
pokerbot/
  cards.py        card parsing ("As" -> 48)
  evaluator.py    7-card hand evaluator (Numba)
  equity.py       Monte Carlo equity
  preflop.py      169 hand classes and the precomputed preflop table
  engine.py       fixed-limit hold'em dealer
  bots.py         rule-based bots
  simulate.py     multi-process tournament runner and stats
  pushfold.py     CFR+ push/fold solver
  strategy.py     14-gene strategy, opponent reads, and the EvolvedBot
  fastsim.py      compiled engine for training genomes
  evolve.py       league + exploiter training cycles
  charts.py       matplotlib charts
  cli.py          the `pokerbot` command
tests/            evaluator vs brute force, equity sanity, engine zero-sum, solver ranges
```
