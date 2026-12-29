"""
Train the Q-learning agent on an empty 8x8 board with ten seeds and test it, with the
original settings and with adjusted ones (exploration that really falls to 0.03, and a
penalty charged to the move that got the knight stuck).

    python experiments/q_learning_check.py

Writes results/q_learning.csv. Takes a minute or two.
"""
import csv
import multiprocessing
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "KnightTourGame"))

from KnightGameStarter import play_tour
from KnightTourGame import KnightGame
from QNetwork import QLearningPlayer, train_q_learning

SIZE, EPISODES, SEEDS = 8, 10000, range(1, 11)
SETTINGS = {
    "original": {},
    "adjusted": {"decay_rate": 0.03 ** (1 / (EPISODES - 1)), "stuck_penalty": 10},
}


def run(job):
    setting, seed = job
    random.seed(seed)
    agent = train_q_learning(SIZE, 0, 0, 0, episodes=EPISODES, **SETTINGS[setting])
    return {"setting": setting, "seed": seed, "board_size": SIZE, "episodes": EPISODES,
            "visited": play_tour(KnightGame(SIZE, 0, 0, 0), QLearningPlayer(agent)),
            "squares": SIZE * SIZE}


if __name__ == "__main__":
    with multiprocessing.Pool(4) as pool:
        rows = pool.map(run, [(setting, seed) for setting in SETTINGS for seed in SEEDS], chunksize=1)
    with open(ROOT / "results" / "q_learning.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for setting in SETTINGS:
        visited = [row["visited"] for row in rows if row["setting"] == setting]
        print(f"{setting}: mean {statistics.fmean(visited):.1f} of {SIZE * SIZE} squares, "
              f"range {min(visited)}-{max(visited)}")
