import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "KnightTourGame"))

try:
    import torch  # noqa: F401  On Windows, PyTorch may fail to load after pandas or scikit-learn.
except ImportError:
    pass
