# Knight's Tour AI

**Can a search guided by a neural network teach us a readable rule for the Knight's Tour?**

A knight must visit every square of a chessboard exactly once. This graduation project compares a
200-year-old rule with tree search, reinforcement learning and a neural network, then tries to turn
the search's decisions into rules that a person can read.

In our experiments the answer was no, and the reasons are the interesting part. The decision tree learned
from the search turned out to be the old rule again, without its safety check. This describes one
small network and one kind of board, not neural search in general.

![Mean coverage of five players on an empty board, with 10 and with 20 obstacles](docs/images/coverage.png)

*Share of free squares visited on a 10x10 board. Dots are means, lines are 95% confidence
intervals. 200 boards per level for Warnsdorff and the tree, only 12 for the three search players.
[Full results and limits](docs/RESULTS.md).*

> **Original project:** a joint graduation project by [Tony Bajjali](https://github.com/TonyBajjali)
> and [Andreh Tams](https://github.com/andrehtams), equally credited, submitted in July 2025.
>
> **This repository:** a later portfolio edition with corrections, tests and new measurements,
> prepared under Tony Bajjali's direction with substantial AI assistance.
> See [Contributors](CONTRIBUTORS.md).

## What these experiments showed

- **No search method clearly beat Warnsdorff's rule.** Always moving to the square with the fewest
  onward moves, while avoiding dead ends, takes milliseconds. With 10 obstacles it was ahead of
  every search player. On empty boards and with 20 obstacles, 12 boards are too few to separate it
  from MCTS and logic-only PUCT.
- **This network did not help.** Its value estimate says "lost" for nearly every position, so the
  search mostly follows the network's first guess. The network was not retrained for this edition,
  and a better one might behave differently.
- **Features must exist when the model is used.** The original tree was trained on search statistics
  that are missing during play, so it never made a decision of its own.
- **Averages hide failures.** On an empty board the tree looks perfect. Ten obstacles cut it to 60%.

![The same board played by Warnsdorff, 86 of 90 squares, and the decision tree, 56 of 90](docs/images/tours.png)

## Run it

You need Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
python KnightTourGame/KnightGameStarter.py
```

Modes 7 and 8 also need PyTorch: `pip install -r requirements-neural.txt`.

**Not included:** the original decision logs and network weights are not part of this release.
Mode 8 needs that network. Modes 11 to 13 need a decision log, which you can record yourself: play
some games in mode 9 and answer `y` when asked to save the decisions. Everything else runs as it
is.

For a first look, choose mode 3, board size 8, 0 obstacles and start position 0, 0.

| Mode | What it does |
|---:|---|
| 1 | Play the tour yourself, with undo |
| 2 | Monte Carlo Tree Search (MCTS) |
| 3 | Warnsdorff's rule |
| 4 | MCTS and Warnsdorff on the same board |
| 5 | Train a Q-learning agent, then watch it play |
| 6 | Backtracking (small boards only) |
| 7 | Train a new network on MCTS games (slow) |
| 8 | PUCT search with the original network (10x10 only) |
| 9 | PUCT search with a formula instead of a network |
| 10, 12, 13 | Elo matches between Warnsdorff, logic-only PUCT and the decision tree |
| 11 | Decision tree, with its rules printed |

## How it works

All players share one board, [KnightTourGame.py](KnightTourGame/KnightTourGame.py), and choose one
move at a time.

| Player | Idea | File |
|---|---|---|
| Warnsdorff | Fewest onward moves first, avoiding dead ends | [WarnsdorffAlgo.py](KnightTourGame/WarnsdorffAlgo.py) |
| MCTS | Tree search with rollouts that follow Warnsdorff's rule | [MCTSPlay.py](KnightTourGame/MCTSPlay.py) |
| PUCT + network | Tree search guided by a policy and value network, inspired by AlphaZero | [PUCTPlay.py](KnightTourGame/PUCTPlay.py) |
| PUCT, logic only | The same search with the prior `1 / onward moves` | [RuleBasedPUCTPlayer.py](KnightTourGame/RuleBasedPUCTPlayer.py) |
| Decision tree | Trained on 14,396 logged decisions, plays without search | [DecisionTreePlayer.py](KnightTourGame/DecisionTreePlayer.py) |
| Q-learning | A table over a simplified view of the eight target squares | [QNetwork.py](KnightTourGame/QNetwork.py) |

File names and structure follow the submitted project, so the two can be compared.

## Tests

```bash
python -m pytest
```

The tests cover the board rules, every player, Elo, model loading and eight of the menu's modes.
Without the original log and network, three tests are skipped and 55 should pass. Without PyTorch,
four are skipped and 50 should pass.

**Known advisory:** matplotlib installs Pillow, and Pillow 13.0.0 has an open advisory without a
fixed release ([CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9), checked on
29 December 2026). A crafted image can crash a program that uses Pillow's `ImageMath` for integer
division. This project does not use `ImageMath` and does not open image files.

## Original and new work

| | Original project (2025) | This edition |
|---|---|---|
| Performance numbers | "Example Performance Estimates", without raw data | Measured: 2,508 seeded games, every score in [games.csv](results/games.csv) |
| Where to find them | [Research notes](docs/RESEARCH_NOTES.md#1-the-original-research), marked as estimates | This page and [Results](docs/RESULTS.md) |

The research notes also list the original claims that did not hold up and the corrections made.

## License

No license has been chosen yet, so all rights are reserved by the project's authors for now.
