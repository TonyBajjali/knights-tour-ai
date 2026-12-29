# Research notes

This page separates four things: what the original project set out to do and reported, what
turned out to be wrong or unsupported, what this edition changed, and what was measured again.
The submitted report itself has not been altered. It is not published here because it contains
personal details.

## 1. The original research

**Question.** Can a general learning method discover a rule for the Knight's Tour that people
can read and use without a neural network?

**Method.** Build players of increasing complexity on one shared board, log their decisions and
extract readable rules from the logs:

1. Warnsdorff's rule as the classical baseline, and backtracking for small boards.
2. Monte Carlo Tree Search (MCTS) and tabular Q-learning.
3. PUCT tree search guided by a policy and value network, inspired by AlphaZero.
4. PUCT with a formula in place of the network ("logic only").
5. A decision tree trained on logged decisions.
6. Matches with Elo ratings to compare the players.

**What the report concluded.** Neural search was described as powerful, with strategic foresight
beyond Warnsdorff's rule, and the tree as a readable version of it. Its table of coverage was
titled "Example Performance Estimates":

| Obstacles | Warnsdorff | MCTS | PUCT + network | Logic only | Decision tree |
|---:|---:|---:|---:|---:|---:|
| 0 | ~99% | ~100% | ~95% | ~100% | ~99% |
| 5 | ~95% | ~98% | ~90% | ~98% | ~95% |
| 10 | ~88% | ~95% | ~85% | ~95% | ~90% |
| 15 | ~80% | ~90% | ~80% | ~90% | ~80% |
| 20 | ~70% | ~85% | ~75% | ~85% | ~70% |
| 25 | ~60% | ~80% | ~65% | ~80% | ~60% |

**These are historical estimates, not verified measurements.** No raw data for them was found,
and the board size is not stated. For measured values see [RESULTS.md](RESULTS.md).

## 2. Limitations found in review

### Claims the code or data does not support

| Original claim | What was found |
|---|---|
| The decision tree reproduces the search's choices | It was trained on search statistics that do not exist when it plays. With constants in their place it rejected every move, and a lowest-degree fallback made all the decisions. |
| The tree was trained on neural decisions | Its 38,235 training rows come from the logic-only player. |
| The network's value estimate gives strategic foresight | In all 1,466 logged rows the average value is −1.0 (rounded), so it cannot tell good positions from bad ones. The search followed the network's first choice in 99.8% of the logged decisions that had more than one option. |
| The neural player avoids edges early | In its logs it chose an edge square in 35% of the first 20 steps, when 16% of its options were edge squares. |
| MCTS uses random rollouts | Its rollouts follow Warnsdorff's rule, so it is not independent of the baseline. |
| Self-play trains the network | Plain MCTS played the training games and the network was trained once. This is imitation learning, not AlphaZero's loop. |
| The logic-only player uses rules without tree search | It runs a full PUCT search. Its prior is `1 / onward moves`, which is Warnsdorff's rule written as probabilities. |
| The Knight's Tour is effectively unsolvable for arbitrary board sizes | On empty n×n boards with n ≥ 5 an open tour always exists and can be constructed in linear time ([MathWorld](https://mathworld.wolfram.com/KnightGraph.html), citing Conrad et al., 1994). The general Hamiltonian path problem is NP-complete. |

One reference in the report also names the wrong authors and title. Its link leads to McGrath
et al., [Acquisition of chess knowledge in AlphaZero](https://pmc.ncbi.nlm.nih.gov/articles/PMC9704706),
PNAS 119(47), 2022.

### Limits that remain in this edition

These would need new research, not a repair:

- **The network is weak.** It was not retrained. The training settings were not recorded, and the
  original statement that it saw 10,000 games could not be verified. It only fits 10x10 boards.
- **The decision tree learned nothing beyond Warnsdorff's rule**, and it can walk into dead ends.
- **Q-learning sees very little of the board**: each target square is reduced to "0, 1, or 2 or
  more onward moves". It does not reach the level of Warnsdorff's rule.
- **MCTS mixes two scales.** Rewards are path lengths of up to about 100 while the exploration
  weight is 1.41, so it explores little.
- **Search players only learn from finished tours.** The two PUCT players score any incomplete
  tour −1, whether it covered 20% or 95% of the board.
- **Coverage is a strict measure on boards with obstacles.** Some free squares may be impossible
  to reach, so 100% is not always attainable.

## 3. Corrections in this edition

The research method and the search algorithms are unchanged. On eight seeded boards, the
Warnsdorff, MCTS, logic-only and neural players made the same moves in the original and in this
code, in all 32 games (with fewer simulations per move than usual).

| Problem | Correction |
|---|---|
| Manual and neural modes ended one square early, so they could never finish a tour | They now use the same legal-move rule as the other modes |
| Warnsdorff stopped one square earlier than its opponents when only dead ends were left | It takes the last square; the original behaviour is an option |
| Decision tree never made a decision | Trained on what is visible without a search: onward moves, distance to the lowest option, number of options. The original behaviour is kept as "lowest degree" |
| Q-learning crashed on 5x5 and 7x7 boards | Table size no longer depends on the board |
| Three-player Elo rated each pair twice and depended on the order of the players | Each pair is rated once, from the ratings before the game |
| A missing network file led to play with random weights | Clear error; also for a wrong board size |
| Models were stored as pickles, which can run code when loaded | The network is a plain `.npz` file; the tree is trained from its log at start |
| The program only worked from one folder, not the one in the README | Files are found from any folder |
| Training overwrote the original network, and modes the original logs | New files go to `output/` |
| Copying a board drew random numbers, and impossible boards could loop forever | Copies draw none; invalid input is rejected |

Two Q-learning settings were left as they were, because changing them did not help: see
[RESULTS.md](RESULTS.md#q-learning).

## 4. Original data

These files were used for the measurements but are **not part of this release**:

- `data/original/puct_decisions.csv`: 1,466 options from 9 games of the neural player.
- `data/original/puct_logic_only.csv`: 38,235 options from 200 games of the logic-only player.
- `models/knight_network_10x10.npz`: the submitted network with identical weights.

**How the network was converted.** A PyTorch `.pt` file contains a pickle, and loading a pickle can
run code hidden in it. The file was therefore never loaded. It is also a ZIP archive that stores
each layer as raw 32-bit numbers. Those numbers were read directly and saved as a NumPy `.npz`
file, which holds only arrays and is opened with `allow_pickle=False`. The result gives the same
move probabilities as the original log, to the five decimals recorded there.

The submitted decision tree was a pickle as well. It is not used: the tree is trained from a log
when the program starts.
