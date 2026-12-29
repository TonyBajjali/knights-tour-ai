"""
Players that move without any search.

DecisionTreePlayer is the corrected version of the original decision tree player.
The original tree was trained on search statistics (Q, P, N, PUCT) that do not exist
when it plays without a search. They were filled in with constants, the tree answered
"not the best move" for every option, and a lowest-degree rule made every decision.
That behaviour is kept as LowestDegreePlayer so that it can still be measured.
"""
import csv

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

from Paths import training_log

# Only what a player can see on the board without searching.
FEATURES = ["degree", "extra_degree", "options"]


def move_features(degrees):
    """One row per option: its degree, its degree above the lowest option, option count."""
    lowest = min(degrees)
    return [[d, d - lowest, len(degrees)] for d in degrees]


def load_decisions(csv_path):
    """
    Read a decision log. Returns features, labels, and a game number for each row, so
    that whole games can be held out of training.
    """
    decisions, last_key = [], None
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            key = (row["step"], row["current_x"], row["current_y"])
            if key != last_key:
                decisions.append((int(row["step"]), []))
                last_key = key
            decisions[-1][1].append((int(row["degree"]), int(row["is_best"])))

    X, y, games = [], [], []
    game, last_step = 0, 0
    for step, options in decisions:
        if step <= last_step:  # the step counter restarts with every game
            game += 1
        last_step = step
        X += move_features([degree for degree, _ in options])
        y += [best for _, best in options]
        games += [game] * len(options)
    return np.array(X), np.array(y), np.array(games)


class DecisionTreePlayer:
    """Learns from the logged search decisions, then plays by its rules alone."""

    def __init__(self, csv_path=None, max_depth=4):
        # Trained from the log each time (about a second), so no pickled model is loaded.
        X, y, _ = load_decisions(csv_path or training_log())
        self.tree = DecisionTreeClassifier(max_depth=max_depth, random_state=42).fit(X, y)

    def rules(self):
        return export_text(self.tree, feature_names=FEATURES)

    def choose_move(self, game):
        legal = game.legal_moves()
        if not legal:
            return None
        features = move_features([game.degree(move) for move in legal])
        chance_best = self.tree.predict_proba(np.array(features))[:, 1]
        return legal[int(np.argmax(chance_best))]


class LowestDegreePlayer:
    """
    What the original decision tree player did in practice: always take the option with
    the fewest onward moves, even when that number is zero and the tour ends there.
    """

    def choose_move(self, game):
        return min(game.legal_moves(), key=game.degree, default=None)
