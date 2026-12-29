"""File locations, independent of the folder the program is started from."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Logs and network from the original project. They are not part of the public release, so they
# may be missing. The program never writes to them.
NEURAL_LOG = ROOT / "data" / "original" / "puct_decisions.csv"
LOGIC_LOG = ROOT / "data" / "original" / "puct_logic_only.csv"

# The network is stored as plain arrays and only fits a 10x10 board.
ORIGINAL_NETWORK = ROOT / "models" / "knight_network_10x10.npz"

# Anything a user generates goes here (ignored by Git).
OUTPUT = ROOT / "output"


def training_log():
    """The original logic-only log or, without it, one that the user recorded in Mode 9."""
    recorded = OUTPUT / "puct_logic_only.csv"
    for path in (LOGIC_LOG, recorded):
        if path.exists():
            return path
    raise FileNotFoundError(
        "The decision tree needs a log of decisions to learn from, and the original log is "
        "not included. Record one by playing some games in mode 9 and answering 'y' to "
        "\"Save AI decisions to CSV file?\".")
