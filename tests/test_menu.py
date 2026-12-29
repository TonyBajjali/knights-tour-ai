"""Runs menu modes the way a user does, from a folder other than the project's."""
import subprocess
import sys

import pytest

from Paths import ROOT, training_log


def run(tmp_path, *answers):
    return subprocess.run([sys.executable, str(ROOT / "KnightTourGame" / "KnightGameStarter.py")],
                          input="\n".join(map(str, answers)) + "\n", cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)


def has_training_log():
    try:
        return training_log().exists()
    except FileNotFoundError:
        return False


@pytest.mark.parametrize("answers, expected", [
    ((3, 8, 0, 0, 0), "Maximum Visits Achieved: 64"),
    ((6, 5, 0, 0, 0), "found a complete tour"),
    ((10, 1, 5, 0, "y", "n"), "Final Ratings"),
])
def test_modes_run_from_any_folder(tmp_path, answers, expected):
    result = run(tmp_path, *answers)
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout


@pytest.mark.parametrize("answers, expected", [
    ((11, 8, 0, 0, 0), "Squares visited: "),
    ((12, 2, 6, 3, "y", "n"), "Final Elo Ratings"),
    ((13, 1, 5, 0, "y", "n"), "Final Elo Ratings"),
])
def test_decision_tree_modes_play_or_explain_what_is_missing(tmp_path, answers, expected):
    result = run(tmp_path, *answers)
    if has_training_log():
        assert result.returncode == 0, result.stderr
        assert expected in result.stdout
    else:
        assert result.returncode != 0
        assert "Record one by playing some games in mode 9" in result.stderr
        assert "Traceback" not in result.stderr


def test_manual_mode_can_finish_a_tour(tmp_path):
    # A 1x1 board is the smallest tour; "A" always takes the first legal move.
    assert "not Achieved: 0" in run(tmp_path, 1, 1, 0, 0, 0).stdout
    result = run(tmp_path, 1, 3, 0, 0, 0, *"A" * 9)
    assert "Max Visits Achieved: 8" in result.stdout  # the centre of a 3x3 board is unreachable


def test_neural_mode_refuses_other_board_sizes(tmp_path):
    pytest.importorskip("torch")
    result = run(tmp_path, 8, 8, 0, 0, 0, "n", "n")
    assert result.returncode == 0 and "Cannot play this mode" in result.stdout


def test_bad_input_gives_a_message_instead_of_a_traceback(tmp_path):
    result = run(tmp_path, 3, 5, 0, 9, 9)
    assert result.returncode != 0
    assert "Invalid input" in result.stderr and "Traceback" not in result.stderr
