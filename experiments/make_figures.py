"""
Draw the figures in docs/images from the files in results/.

    python experiments/make_figures.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "KnightTourGame"))
sys.path.insert(0, str(ROOT / "experiments"))

from compare_players import make_board
from DecisionTreePlayer import DecisionTreePlayer
from KnightGameStarter import play_tour
from Paths import LOGIC_LOG
from WarnsdorffAlgo import WarnsdorffsAlgorithm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
NAMES = {
    "warnsdorff": "Warnsdorff",
    "mcts": "MCTS",
    "puct_logic": "PUCT, logic only",
    "puct_network": "PUCT + network",
    "decision_tree": "Decision tree",
}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})


def coverage_figure():
    with open(ROOT / "results" / "summary.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["player"] in NAMES]
    levels = sorted({int(r["obstacles"]) for r in rows})
    fig, axes = plt.subplots(1, len(levels), figsize=(11, 3.4), sharey=True)
    for ax, level in zip(axes, levels):
        for y, name in enumerate(NAMES):
            row = next((r for r in rows if r["player"] == name and int(r["obstacles"]) == level), None)
            if not row:
                continue
            mean = float(row["mean_coverage"])
            ax.plot([float(row["ci_low"]), float(row["ci_high"])], [y, y], color=BLUE, lw=2,
                    solid_capstyle="round", alpha=0.55)
            ax.plot(mean, y, "o", color=BLUE, ms=7.5, mec="white", mew=1)
            ax.annotate(f"{mean:.1f}%", (mean, y), (0, 9), textcoords="offset points", ha="center",
                        fontsize=10)
        ax.set_title("Empty board" if level == 0 else f"{level} obstacles", fontsize=11.5, loc="left")
        ax.set_xlim(30, 108)
        ax.set_ylim(len(NAMES) - 0.5, -0.7)
        ax.set_yticks(range(len(NAMES)), NAMES.values())
        ax.set_xticks([50, 75, 100], ["50%", "75%", "100%"])
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.supxlabel("Free squares visited on a 10x10 board: mean and 95% confidence interval",
                  fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "images" / "coverage.png", dpi=160, facecolor="white")
    plt.close(fig)


def draw_board(ax, game, title):
    n = game.n
    where = {}
    for r in range(n):
        for c in range(n):
            cell = game.board[r][c]
            shade = "#3d3d3d" if cell == 'X' else ("#f4f4f4" if (r + c) % 2 else "#ffffff")
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fc=shade, ec=GRID, lw=.8))
            if cell not in ('X', -1):
                where[cell] = (c, r)
    path = [where[i] for i in range(len(where))]
    ax.plot(*zip(*path), color=BLUE, lw=1.6, alpha=.8, solid_joinstyle="round")
    ax.plot(*zip(*path), "o", color=BLUE, ms=4)
    for (x, y), text, ha in ((path[0], "start", "center"), (path[-1], "end", "center")):
        ax.plot(x, y, "o", color=INK, ms=9, mec="white", mew=1.5)
        ax.annotate(text, (x, y), (0, 8), textcoords="offset points", ha=ha, fontsize=9.5, weight="bold",
                    bbox=dict(fc="white", ec="none", pad=1, alpha=.85))
    ax.set_title(title, fontsize=11.5, loc="left")
    ax.set_xlim(-.55, n - .45)
    ax.set_ylim(n - .45, -.55)
    ax.set_aspect("equal")
    ax.axis("off")


def median_board(player, obstacles):
    """The board on which the player had its median score, so that none is hand-picked."""
    with open(ROOT / "results" / "games.csv", newline="") as f:
        games = [(int(r["visited"]), int(r["board"])) for r in csv.DictReader(f)
                 if r["player"] == player and int(r["obstacles"]) == obstacles]
    return sorted(games)[len(games) // 2][1]


def tour_figure(obstacles=10):
    seed = json.loads((ROOT / "results" / "config.json").read_text())["seed"]
    index = median_board("decision_tree", obstacles)
    warnsdorff, tree = (make_board(seed, 10, obstacles, index) for _ in range(2))
    WarnsdorffsAlgorithm(warnsdorff).solve()
    play_tour(tree, DecisionTreePlayer())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5))
    for ax, game, name in ((axes[0], warnsdorff, "Warnsdorff"), (axes[1], tree, "Decision tree")):
        draw_board(ax, game, f"{name}: {game.visited()} of {game.total_free()} free squares")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "images" / "tours.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    coverage_figure()
    print("Saved docs/images/coverage.png")
    if LOGIC_LOG.exists():
        tour_figure()
        print("Saved docs/images/tours.png")
    else:
        print("Kept docs/images/tours.png: drawing it needs the original log.")
