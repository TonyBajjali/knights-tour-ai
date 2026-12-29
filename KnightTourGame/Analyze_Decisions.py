"""
Describe a decision log: correlations and a decision tree of the recorded choices.

    python KnightTourGame/Analyze_Decisions.py [log.csv] [--save FOLDER]

This explains the search after the fact. The visit count N decides which move the search
plays, so a tree that may use N mostly rediscovers that definition. It is not evidence of
a new heuristic. DecisionTreePlayer uses only what is visible on the board.
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from Paths import training_log

FEATURES = ["degree", "Q", "P", "N", "PUCT"]


def main():
    parser = argparse.ArgumentParser(description="Describe a decision log.")
    parser.add_argument("log", nargs="?", help="default: the original log or your own from mode 9")
    parser.add_argument("--save", type=Path, help="save the figures here instead of showing them")
    args = parser.parse_args()
    try:
        log = args.log or training_log()
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    if args.save:
        matplotlib.use("Agg")
        args.save.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    df = pd.read_csv(log)
    df.columns = df.columns.str.strip()
    missing = [c for c in FEATURES + ["is_best"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing expected columns: {', '.join(missing)}")
    if df.empty:
        raise SystemExit("The log is empty.")
    print(f"Options logged: {len(df)}")

    def finish(name):
        if args.save:
            plt.savefig(args.save / name, dpi=120, bbox_inches="tight")
            plt.close()
        else:
            plt.show()

    sns.heatmap(df[FEATURES + ["is_best"]].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Matrix")
    finish("correlation.png")

    clf = DecisionTreeClassifier(max_depth=4, random_state=42).fit(df[FEATURES], df["is_best"])
    print("\nDecision tree of the recorded choices:")
    print(export_text(clf, feature_names=FEATURES))
    print("Accuracy on the same data it was trained on:", round(clf.score(df[FEATURES], df["is_best"]), 3))

    plt.figure(figsize=(16, 10))
    plot_tree(clf, feature_names=FEATURES, class_names=["Not Chosen", "Best Move"],
              filled=True, rounded=True, fontsize=10)
    plt.title("Decision Tree Explaining Move Selection")
    finish("decision_tree.png")


if __name__ == "__main__":
    main()
