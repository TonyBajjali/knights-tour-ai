"""
Compare the players on identical, seeded boards.

    python experiments/compare_players.py

Writes games.csv (one row per game), summary.csv and config.json to output/results. The
published numbers are in results/ and are only replaced with --out results.
The defaults took 13 minutes with five processes. Every game has its own fixed seed,
so the scores do not depend on the number of processes; only the times do.
"""
import argparse
import csv
import json
import multiprocessing
import platform
import random
import statistics
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "KnightTourGame"))

try:
    import torch  # Before scikit-learn: on Windows the other order can fail.
    torch.set_num_threads(1)
except ImportError:
    torch = None

from DecisionTreePlayer import DecisionTreePlayer, LowestDegreePlayer
from KnightGameStarter import play_tour
from KnightTourGame import KnightGame
from MCTSNode import MCTSNode
from MCTSPlay import MCTSPlay
from Paths import LOGIC_LOG, ORIGINAL_NETWORK, training_log
from RuleBasedPUCTPlayer import RuleBasedPUCTPlayer
from WarnsdorffAlgo import WarnsdorffsAlgorithm

FAST = ["warnsdorff", "warnsdorff_original", "lowest_degree", "decision_tree"]
SEARCH = ["mcts", "puct_logic", "puct_network"]
_players = {}


class MCTSPlayer:
    def __init__(self, simulations):
        self.simulations = simulations

    def choose_move(self, game):
        search = MCTSPlay(game.board, game.moves, self.simulations)
        return search.select_best_move(MCTSNode(game.x, game.y))


def network_player(simulations):
    from NeuralNetworkClass import KnightNetwork
    from PUCTPlay import KnightPUCTPlayer
    network = KnightNetwork(10)
    network.load_weights(ORIGINAL_NETWORK)
    return KnightPUCTPlayer(network, simulations=simulations)


def get_player(name, simulations):
    """Create each player once per process."""
    if name not in _players:
        _players[name] = {
            "lowest_degree": lambda: LowestDegreePlayer(),
            "decision_tree": lambda: DecisionTreePlayer(),
            "mcts": lambda: MCTSPlayer(simulations),
            "puct_logic": lambda: RuleBasedPUCTPlayer(simulations=simulations),
            "puct_network": lambda: network_player(simulations),
        }[name]()
    return _players[name]


def make_board(seed, size, obstacles, index):
    rng = random.Random(f"{seed}/{size}/{obstacles}/{index}")
    return KnightGame(size, obstacles, rng.randrange(size), rng.randrange(size), rng=rng)


def play(job):
    name, seed, size, obstacles, index, simulations = job
    game = make_board(seed, size, obstacles, index)
    random.seed(f"{seed}/{name}/{obstacles}/{index}")
    start = time.perf_counter()
    if name.startswith("warnsdorff"):
        WarnsdorffsAlgorithm(game, take_final_step=(name == "warnsdorff")).solve()
    else:
        play_tour(game, get_player(name, simulations))
    return {"player": name, "obstacles": obstacles, "board": index, "visited": game.visited(),
            "free_squares": game.total_free(), "seconds": round(time.perf_counter() - start, 3)}


def interval(values, seed=0, samples=5000):
    """95% bootstrap confidence interval of the mean."""
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def summarise(rows):
    by_board = {(r["player"], r["obstacles"], r["board"]): 100 * r["visited"] / r["free_squares"] for r in rows}
    summary = []
    for obstacles in sorted({r["obstacles"] for r in rows}):
        for name in FAST + SEARCH:
            games = [r for r in rows if r["player"] == name and r["obstacles"] == obstacles]
            if not games:
                continue
            coverage = [by_board[name, obstacles, r["board"]] for r in games]
            # Paired: the same boards for both players, whatever their number.
            difference = [c - by_board["warnsdorff", obstacles, r["board"]] for c, r in zip(coverage, games)]
            low, high = interval(coverage)
            d_low, d_high = interval(difference)
            summary.append({
                "obstacles": obstacles, "player": name, "boards": len(games),
                "mean_coverage": round(statistics.fmean(coverage), 1),
                "ci_low": round(low, 1), "ci_high": round(high, 1),
                "min_coverage": round(min(coverage), 1),
                "full_tours": sum(r["visited"] == r["free_squares"] for r in games),
                "vs_warnsdorff": round(statistics.fmean(difference), 1) + 0.0,  # + 0.0 turns -0.0 into 0.0
                "vs_ci_low": round(d_low, 1) + 0.0, "vs_ci_high": round(d_high, 1) + 0.0,
                "median_seconds": round(statistics.median(r["seconds"] for r in games), 3),
            })
    return summary


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description="Compare the players on identical, seeded boards.")
    parser.add_argument("--obstacles", type=int, nargs="+", default=[0, 10, 20])
    parser.add_argument("--boards", type=int, default=200, help="boards per level for the instant players")
    parser.add_argument("--search-boards", type=int, default=12,
                        help="how many of those boards the search players also play")
    parser.add_argument("--simulations", type=int, default=1000, help="simulations per move")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "results")
    args = parser.parse_args()
    args.search_boards = min(args.search_boards, args.boards)

    size = 10  # the only size the original network supports
    fast, search = list(FAST), list(SEARCH)
    if torch is None or not ORIGINAL_NETWORK.exists():
        print("Skipping puct_network: it needs PyTorch and the original network file.")
        search.remove("puct_network")
    try:
        if training_log() != LOGIC_LOG:
            print("The decision tree learns from your own log, not the original one.")
    except FileNotFoundError as e:
        print(f"Skipping decision_tree: {e}")
        fast.remove("decision_tree")
    # Slowest first, so that no process is left with a long game at the end.
    jobs = [(name, args.seed, size, obstacles, index, args.simulations)
            for names, boards in ((search[::-1], args.search_boards), (fast, args.boards))
            for name in names for obstacles in args.obstacles for index in range(boards)]

    rows, start = [], time.perf_counter()
    with multiprocessing.Pool(args.processes) as pool:
        for row in pool.imap_unordered(play, jobs):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"{len(rows)}/{len(jobs)} games, {time.perf_counter() - start:.0f} s", flush=True)

    order = FAST + SEARCH
    rows.sort(key=lambda r: (r["obstacles"], order.index(r["player"]), r["board"]))
    summary = summarise(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "games.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    config = {k: v for k, v in vars(args).items() if k not in ("out", "processes")}
    config.update(board_size=size, python=platform.python_version(),
                  packages={p: installed(p) for p in ("numpy", "scikit-learn", "torch")})
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", newline="\n")

    print(f"\n{'obst.':>5} {'player':<20} {'boards':>6} {'coverage':>9} {'95% CI':>14} {'full':>5} {'s/game':>8}")
    for r in summary:
        print(f"{r['obstacles']:>5} {r['player']:<20} {r['boards']:>6} {r['mean_coverage']:>8}% "
              f"{r['ci_low']:>6}-{r['ci_high']:<7} {r['full_tours']:>5} {r['median_seconds']:>8}")


if __name__ == "__main__":
    main()
