# poker-bot

A poker AI playground in Python: a fast hand evaluator, a Monte Carlo equity calculator, a 5-player bot simulator, a counterfactual regret minimization (CFR) solver for push-or-fold poker, evolved and adversarially trained bots, a Monte Carlo CFR blueprint for full 5-player limit hold'em with an exploitation layer on top, and a browser UI for analyzing hands, simulating bots and playing against them. The hot loops are compiled with [Numba](https://numba.pydata.org/), so 200,000 equity runouts take a quarter of a second, the simulator plays about 13,000 hands a second per core, and the push/fold solver runs 600,000 CFR iterations a second.

```bash
pip install -e ".[dev]"
pytest -q
pokerbot ui        # browser UI at http://127.0.0.1:8000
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
| `cfr`, `pro` | the CFR blueprint, and the blueprint plus an exploitation layer, from section 6 |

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

## 6. A CFR blueprint and the pro bot

The evolved bot from section 5 is a 14-number rule set, so it can only play as well as its rules allow. The stronger approach, used by the poker AIs that beat professionals (Libratus heads-up, Pluribus at 6-max no-limit), is to compute a strategy by self-play with counterfactual regret minimization (CFR) and play that. [pokerbot/cfr.py](pokerbot/cfr.py) does this for the same 5-player fixed-limit game the simulator deals.

**Abstraction.** The game is far too big to solve exactly, so similar spots share a strategy:

- Preflop hands keep their 169 classes. After the flop a hand is described by its expected strength against one random hand and by its *nut potential*, the share of runouts on which it beats six random hands at once. Nut potential separates a nut flush draw from a weak pair that wins just as often against one random hand. Flop and turn hands fall into 20 strength x 4 potential buckets, and river hands into 80 strength buckets.
- A decision is keyed by street, bucket, opponents left, bets this street, bets to call, position, whether you made the last raise on the previous street, and pot size. That gives 668,480 information sets, each with a fold, call and raise probability.

**Training.** External-sampling Monte Carlo CFR: every iteration deals one hand and, for each player in turn, tries all of that player's actions while sampling everyone else's from their current strategy. Sixteen threads share the regret tables without locks, as Pluribus did, and early iterations are discounted so the random start fades. The shipped blueprint ran 1 billion iterations in a little over 9 hours on 16 cores (about 30,000 a second) and visited 101,858 of the information sets (the rest are combinations that never or almost never come up in play).

```bash
pokerbot train-cfr -n 1000000000 --batches 400 --checkpoint runs/cfr_checkpoint.npz   # about 9 hours on 16 cores; rerun to resume
```

**The pro layer.** An equilibrium-style strategy is hard to beat but leaves money on the table against players who are far from balanced. The `pro` bot plays the blueprint and only shifts its probabilities when the table's reads (fold-to-bet rate and postflop aggression, the same reads the evolved bot uses) leave a dead zone around the values seen in blueprint self-play: it bluffs players who fold too much, value-bets and stops bluffing players who never fold, and calls down players who raise too much. [pokerbot/pro.py](pokerbot/pro.py) tunes its seven parameters with random search in the compiled engine, every candidate playing the same deals, with a penalty for any matchup that ends up more than 10 bb/100 worse than the blueprint alone.

```bash
pokerbot tune-pro --samples 60
```

**Results, 100,000 hands per cell** in the regular Python engine, same opponents as section 5:

| opponents | pro | cfr (blueprint alone) | evolved (v2) |
| --- | ---: | ---: | ---: |
| 4 × tag | +23.6 ± 1.9 | +19.3 ± 1.8 | **+32.5 ± 3.1** |
| 4 × rock | +39.7 ± 0.9 | +38.3 ± 0.9 | **+79.7 ± 1.4** |
| 4 × maniac | −1.3 ± 5.9 | −0.2 ± 5.6 | **+114.9 ± 11.1** |
| 4 × station | **+116.1 ± 4.3** | +54.8 ± 3.2 | +96.0 ± 5.0 |
| 4 × math | +36.4 ± 3.5 | +26.2 ± 3.5 | +44.9 ± 5.1 |
| 4 × random | +78.9 ± 3.3 | +76.1 ± 3.2 | **+204.1 ± 5.1** |
| 4 × jammer (always raises) | **+311.0 ± 17.0** | +10.0 ± 6.9 | +167.5 ± 14.6 |
| 4 × folder (folds easily) | +64.1 ± 0.5 | +54.2 ± 0.6 | **+142.7 ± 0.5** |
| 4 × learner | +29.5 ± 3.3 | +40.5 ± 2.8 | **+64.9 ± 4.1** |
| 4 × reader | +14.9 ± 2.0 | +14.5 ± 2.0 | **+64.4 ± 9.5** |
| 4 × counter | **+18.9 ± 2.5** | +14.9 ± 2.5 | −11.9 ± 4.4 |
| tag, rock, maniac, station | +65.5 ± 4.6 | +61.7 ± 4.4 | **+124.6 ± 6.7** |
| jammer, folder, learner, reader | +145.4 ± 7.3 | +34.6 ± 4.2 | **+246.7 ± 10.1** |

Head to head, 100,000 hands each:

| table | result |
| --- | ---: |
| 1 pro vs 4 evolved | pro +14.4 ± 3.4 |
| 1 evolved vs 4 pro | evolved −33.1 ± 3.7 |
| 1 pro vs 4 cfr | pro −1.2 ± 2.6 |
| 1 cfr vs 4 pro | cfr +1.5 ± 2.6 |

The two kinds of bot are good at different things. The evolved bot wins more against most of the hand-written bots, because they were all in its training league and it learned to milk each of them. The pro bot wins the direct matchup: one pro at a table of evolved bots makes +14 bb/100, and one evolved bot at a table of pros loses 33. The pro layer is what turns the blueprint into a big winner against unbalanced players: against calling stations it goes from +55 to +116, and against the always-raise bot from +10 to +311. It costs nothing against balanced play, since pro and the blueprint break even against each other. The one table where it costs is the learner (+29.5 against the blueprint's +40.5), which the tuning never sees because the learner only runs in the regular engine.

**Exploitability.** The same test as section 5: 2,000 rule-based bots evolve for 15 generations to win as much as possible against four copies of a strategy, and the best 3 are then re-measured on fresh hands, in the compiled engine and again in the regular one.

| target | best exploiter, compiled engine | top 3 exploiters, regular engine (100,000 hands) |
| --- | ---: | --- |
| evolved (v2) | +24.1 | +17.4, +10.5, +20.1 |
| cfr | −9.4 | −12.1, −14.0, −12.3 |
| pro | +0.9 | +1.0, −3.7, −2.1 |

The evolved bot can be beaten by a bot built against it; the blueprint could not be, by this search, and the best exploiter of the pro bot only breaks even (+1.0 ± 2.7). That's the point of an equilibrium-style strategy. It isn't proof that they're unexploitable, because the search only explores 14-number rule bots, and a stronger exploiter (a best response computed over the whole game) would do better.

**Known weak spot.** The blueprint folds AhKh on Qh7h2c when it faces a bet and a raise with two opponents in an unraised pot, while weaker draws like Ah5h and KhJh call; facing a single bet it calls 84% and raises 16%. The finer abstraction didn't fix this: AhKh's strength and nut potential put it in the same bucket as marginal made hands, which fold there, so it's an abstraction artifact rather than a strategy. The analyzer warns that raisers hold better than random hands, and the pro bot calls there once the opponents are marked as aggressive.

## 7. Browser UI

```bash
pokerbot ui          # opens http://127.0.0.1:8000
```

![Hand analyzer](docs/img/ui_analyze.png)

[pokerbot/web](pokerbot/web) is a FastAPI server with a single-page front end, four tabs, and the same engine and bots underneath:

- **Analyze a hand.** Add players (2 to 10) or remove any of them with the × on their seat, and click any card slot to set your hole cards, opponents' cards if you know them, and the flop, turn and river. Each player has a chip in front of their seat: click it and type what they've bet this street, including your own bet. The panel works out the pot (earlier streets plus the chips), the biggest bet, what you need to call, and whether you're facing a bet, a raise or a 3-bet. "Post blinds" sets up a preflop spot and "Move bets into pot" starts the next street. It shows your equity and every player's, the pot odds and the EV of calling, a plain-English description of your hand ("Ace high, flush draw"), and the pro bot's fold/call/raise mix. "Opponents play" tells the pro layer whether the table is loose, aggressive or tight.
- **Simulate bots.** Pick a bot for every seat and run thousands of hands, or deal one hand and replay it street by street with each bot's reason for its action and every player's chips on the table.
- **Play vs bots.** Sit at a table against any lineup and play hands to showdown. Chips show each player's bet on the current street, and your turn shows your bet, the biggest bet and what it costs to call, with buttons like "Call 2" and "Raise to 4". Between hands you can add, remove or swap bots, and the players who stay keep their totals. The pro bot's hint is optional.
- **Record a hand.** Play out a hand yourself, real or practice, and the app keeps score. Name the players, set each stack, the blinds and a starting pot (antes or dead money), and move the dealer button. Then enter every action as it happens: fold, check, call, or bet/raise to any amount (Min, ½ pot, Pot and All-in fill the box). The app tracks the pot, stacks, side pots and whose turn it is, opens the card picker for the flop, turn and river when betting on a street ends, and lets you undo any action. On your turn it shows the pro bot's fold/call/raise advice with your equity. At showdown you enter the cards that were shown and the app finds the winner, or you tick who won. Every finished hand is saved, stacks carry over to the next hand and the button moves on.

![Recording a hand](docs/img/ui_record.png)

### How the recorded history changes the advice

Each hand you finish is appended to `~/.pokerbot/history.json` (set `POKERBOT_DATA` to keep it somewhere else; Clear history in the tab empties it). Players are tracked by name, so keep using the same names for the same people. From the history the app builds a line for each player:

- **VPIP / PFR**: how often they put money in preflop, and how often they raised.
- **AGG**: the share of their actions after the flop that were bets or raises.
- **F2B**: how often they folded when facing a bet after the flop.
- **Bluffs**: showdowns they lost after making the last bet or raise on the river.

Players get a tag on their seat once there's enough of a pattern: "bluffs" (very aggressive after the flop, or caught bluffing at least twice and in 30% of their showdowns), "folds a lot", "calls everything" or "loose".

The advice uses the same two reads the pro bot uses at the bot tables (section 6): fold-to-bet and aggression, averaged over the opponents still in the hand. Each read is shrunk toward what the pro treats as normal (22% and 40%) with the weight of six imaginary actions, so a player with no history changes nothing and a few hands only nudge it. Against a player the history says bluffs a lot, the pro calls down lighter: with A9 on a K-8-4-2-7 board facing a river bet, it folds 92% of the time against an unknown player and calls 92% of the time against one recorded betting 22 of 30 times after the flop. Against a player who folds too much it bluffs more: A-T with no pair on the same board, checked to on the river, checks against an unknown player and bets against one who folded to 15 of 20 bets.

The bots were trained on 0.5/1 fixed-limit, so advice fits best when the bets you enter are close to that structure (1 big blind per bet preflop and on the flop, 2 on the turn and river). For no-limit sizes it's approximate.

## Caveats

- The "edge" is measured against bots in this simulator. Real players adapt, read betting patterns, and don't play from fixed thresholds, so these win rates say nothing about a real table. Running a bot on real-money poker sites also breaks their terms of service.

- Bots estimate equity against random hands, not against what their opponents' actions say they hold. That is the obvious next upgrade.
- CFR is only guaranteed to find a Nash equilibrium in two-player zero-sum games. In 5-player push/fold and limit hold'em it converges to a stable, sensible strategy, but that is an empirical result, not a theorem.
- The blueprint plays 5-max 0.5/1 fixed-limit hold'em through a coarse abstraction (668,480 abstract spots, nine hours of training on 16 cores). Top poker AIs like Libratus used millions of core-hours, finer abstractions and real-time solving during each hand, and play no-limit. This is the same family of method at class-project scale, not something on their level.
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
  cfr.py          Monte Carlo CFR blueprint for 5-player limit hold'em and the pro layer
  pro.py          pro layer tuning and exploitability tests
  advisor.py      hand analysis for the UI: equities, pot odds, bot advice
  tracker.py      recorded hand history, player stats and the reads that feed the advice
  web/            FastAPI server and the single-page browser UI
  charts.py       matplotlib charts
  cli.py          the `pokerbot` command
tests/            evaluator vs brute force, equity sanity, engine zero-sum, solver ranges, CFR, web API, hand history
```

Numba caches compiled code next to each module and only checks that module's own file for changes. After editing `cfr.py`, delete `pokerbot/__pycache__` so `fastsim.py`, which compiles `cfr.py` functions into its own code, recompiles too.
