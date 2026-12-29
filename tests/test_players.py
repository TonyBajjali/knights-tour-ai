import random

import numpy as np
import pytest

from DecisionTreePlayer import DecisionTreePlayer, FEATURES, LowestDegreePlayer, load_decisions
from KnightGameStarter import play_tour
from KnightTourGame import KnightGame
from MCTSNode import MCTSNode
from MCTSPlay import MCTSPlay
from Paths import LOGIC_LOG
from QNetwork import QLearningAgent, QLearningPlayer, train_q_learning
from RuleBasedPUCTPlayer import RuleBasedPUCTPlayer
from WarnsdorffAlgo import WarnsdorffsAlgorithm
from test_game import assert_valid_path


needs_original_log = pytest.mark.skipif(not LOGIC_LOG.exists(), reason="original log not included")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """The original log if it is there, otherwise a small one recorded for the tests."""
    if LOGIC_LOG.exists():
        return DecisionTreePlayer(LOGIC_LOG)
    recorder = RuleBasedPUCTPlayer(simulations=30, log_to_csv=False)
    recorder.csv_path = tmp_path_factory.mktemp("log") / "log.csv"
    recorder.log_to_csv = True
    recorder._init_csv()
    rng = random.Random(1)
    for _ in range(10):
        play_tour(KnightGame(8, 8, rng.randrange(8), rng.randrange(8), rng=rng), recorder)
    return DecisionTreePlayer(recorder.csv_path)


def test_mcts_picks_a_legal_move_and_leaves_the_board_alone():
    random.seed(0)
    game = KnightGame(6, 4, 0, 0)
    before = [row[:] for row in game.board]
    assert MCTSPlay(game.board, game.moves, 50).select_best_move(MCTSNode(0, 0)) in game.legal_moves()
    assert game.board == before


def test_logic_only_player_is_deterministic_and_valid():
    boards = []
    for _ in range(2):
        game = KnightGame(6, 4, 2, 2, rng=random.Random(3))
        play_tour(game, RuleBasedPUCTPlayer(simulations=50))
        assert_valid_path(game)
        boards.append(game.board)
    assert boards[0] == boards[1]


@needs_original_log
def test_original_log_is_complete():
    X, y, games = load_decisions(LOGIC_LOG)
    assert X.shape == (38235, len(FEATURES))
    assert y.sum() == 14396 and len(set(games)) == 200


def test_tree_makes_its_own_decisions(tree):
    # The original tree gave every option the same answer.
    chances = tree.tree.predict_proba(np.array([[1, 0, 3], [4, 3, 3]]))[:, 1]
    assert chances[0] > chances[1]


@needs_original_log
def test_tree_shares_the_blind_spot_of_the_plain_rule(tree):
    # A known limitation: with three options it walks into a dead end it could avoid.
    game = KnightGame(5, 0, 2, 2)
    game.board = [['X'] * 5 for _ in range(5)]
    game.board[2][2] = 0
    for x, y in [(0, 1), (0, 3), (4, 3), (2, 4)]:
        game.board[x][y] = -1
    assert game.degree((0, 1)) == 0 and game.degree((0, 3)) == game.degree((4, 3)) == 1
    assert LowestDegreePlayer().choose_move(game) == (0, 1)
    assert tree.choose_move(game) == (0, 1)
    WarnsdorffsAlgorithm(game).solve()
    assert game.visited() == 4  # start, one side, (2, 4), other side


def test_players_return_none_when_stuck(tree):
    game = KnightGame(3, 0, 1, 1)
    for player in (tree, LowestDegreePlayer(), QLearningPlayer(QLearningAgent()), RuleBasedPUCTPlayer()):
        assert player.choose_move(game) is None


@pytest.mark.parametrize("n", [5, 6, 8])
def test_q_learning_runs_on_small_boards(n):
    random.seed(0)
    agent = train_q_learning(n, 0, 0, 0, episodes=30)
    game = KnightGame(n, 0, 0, 0)
    play_tour(game, QLearningPlayer(agent))
    assert_valid_path(game)


def test_q_learning_penalises_the_move_that_got_stuck():
    # From (0, 0) on a 3x3 board no tour is possible, so every episode ends stuck.
    random.seed(0)
    assert train_q_learning(3, 0, 0, 0, episodes=50, stuck_penalty=10).q_table.min() < 0
