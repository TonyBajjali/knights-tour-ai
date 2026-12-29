# Results

These numbers were measured for this edition with the code in this repository. They replace the
[estimates in the original report](RESEARCH_NOTES.md#1-the-original-research), which could not be
verified.

## Player comparison

Share of free squares visited on a 10x10 board, with a random start and random obstacles. All
players get the same boards. MCTS and both PUCT players run 1,000 simulations per move, as in the
original program.

![Mean coverage of five players on an empty board, with 10 and with 20 obstacles](images/coverage.png)

| Player | Boards | Empty board | 10 obstacles | 20 obstacles | Time per game |
|---|---:|---:|---:|---:|---:|
| Warnsdorff | 200 | 99.8% (99.6–100.0) | **95.7%** (95.0–96.4) | **87.5%** (85.4–89.6) | under 0.01 s |
| MCTS | 12 | 98.1% (97.0–99.1) | 89.7% (86.4–92.9) | 84.4% (81.7–86.8) | 9–26 s |
| PUCT, logic only | 12 | 100.0% (all 12 complete) | 91.6% (88.6–94.4) | 83.4% (79.9–87.0) | 8–16 s |
| PUCT + network | 12 | 78.9% (73.8–84.3) | 62.3% (53.7–70.8) | 51.2% (42.5–61.0) | 46–108 s |
| Decision tree | 200 | 99.8% (99.6–100.0) | 59.6% (55.1–64.2) | 40.1% (36.3–43.9) | about 0.01 s |

In brackets: 95% bootstrap confidence interval of the mean. Times are medians per obstacle level
from one busy computer, so read them as orders of magnitude.

Two more rows in [summary.csv](../results/summary.csv) show original behaviour. The original
Warnsdorff, which stopped one square early, scores about one point less on boards with obstacles.
"Lowest degree", which is how the original decision tree really played, scores 58.9% and 38.7%.

### What this shows

- **No player clearly beat Warnsdorff's rule in these games.** With 10 obstacles, MCTS was 6.1 points behind on
  the same boards (95% CI 3.7–8.5) and logic-only PUCT 4.3 points (2.4–6.3). On empty boards and
  with 20 obstacles, 12 boards are too few to separate those three.
- **This network made the search worse.** Its value estimate is stuck near −1 and gives the search
  nothing to work with.
- **The tree learned Warnsdorff's rule, without the dead-end check.** It took an option with the
  fewest onward moves every time in a check of 6,109 decisions on other boards. That is enough on
  an empty board. With obstacles it steps into dead ends that Warnsdorff's implementation avoids.

![The same board played by Warnsdorff, 86 of 90 squares, and the decision tree, 56 of 90](images/tours.png)

*The 10-obstacle board on which the decision tree had its median score.*

## Q-learning

Ten training runs of 10,000 episodes on an empty 8x8 board, then one tour without exploration:

| Setting | Mean squares visited (of 64) | Range |
|---|---:|---:|
| Original settings | 50.6 | 44–57 |
| Exploration that falls to 3%, and a penalty for the move that got stuck | 44.4 | 28–53 |

The second row repairs two apparent mistakes in the original training loop, but it did not help.
The original settings are therefore still the default. Neither comes close to a full tour.

## Limits of these results

- They cover one board size and three obstacle levels. The network supports no other size.
- The search players have only 12 boards per level. Intervals from so few games are rough.
- Nothing was tuned or retrained. A better network might behave differently.
- 100% is not always possible with obstacles, because some squares may be unreachable.

## Reproduce

```bash
python experiments/compare_players.py    # 13 minutes with five processes; writes to output/
python experiments/q_learning_check.py   # a minute or two
python experiments/make_figures.py
```

The decision tree and PUCT + network rows need the original log and network, which are
[not part of this release](RESEARCH_NOTES.md#4-original-data). Without them the script skips those
players; the other rows can be repeated exactly.

Every game has a fixed seed. Settings and package versions are in
[config.json](../results/config.json), and every game is in [games.csv](../results/games.csv).

The required versions of scikit-learn and PyTorch were raised afterwards for security fixes. With the
new versions, 2,409 of the 2,508 games were repeated (all games of the instant players and one board
per level for the search players), and every score was the same.
