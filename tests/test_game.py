import random

import pytest

from KnightTourGame import KnightGame
from WarnsdorffAlgo import WarnsdorffsAlgorithm


def assert_valid_path(game):
    """Every step from 0 to the last is on the board once, a knight's move apart."""
    where = {cell: (r, c) for r, row in enumerate(game.board)
             for c, cell in enumerate(row) if cell not in (-1, 'X')}
    assert sorted(where) == list(range(len(where)))
    for step in range(1, len(where)):
        (r1, c1), (r2, c2) = where[step - 1], where[step]
        assert {abs(r1 - r2), abs(c1 - c2)} == {1, 2}


def test_moves_from_corner_and_centre():
    assert sorted(KnightGame(8, 0, 0, 0).legal_moves()) == [(1, 2), (2, 1)]
    assert len(KnightGame(8, 0, 4, 4).legal_moves()) == 8


def test_obstacles_are_placed_and_never_entered():
    game = KnightGame(6, 10, 2, 2, rng=random.Random(1))
    assert sum(row.count('X') for row in game.board) == 10
    assert game.board[2][2] == 0
    assert all(game.board[x][y] == -1 for x, y in game.legal_moves())


def test_same_seed_gives_same_board():
    boards = [KnightGame(8, 12, 0, 0, rng=random.Random(7)).board for _ in range(2)]
    assert boards[0] == boards[1]


def test_clone_is_independent_and_draws_no_random_numbers():
    game = KnightGame(8, 12, 0, 0)
    state = random.getstate()
    copy = game.clone()
    assert random.getstate() == state
    copy.make_move(copy.legal_moves()[0])
    assert game.step == 1 and game.visited() == 1 and copy.visited() == 2


@pytest.mark.parametrize("args", [(0,), (5, 0, 5, 0), (5, 0, 0, -1), (5, 25), (5, -1)])
def test_impossible_boards_are_rejected(args):
    with pytest.raises(ValueError):
        KnightGame(*args)


def test_last_square_of_a_tour_is_a_legal_move():
    game = KnightGame(8, 0, 0, 0)
    WarnsdorffsAlgorithm(game).solve()
    assert game.visited() == 64
    where = {cell: (r, c) for r, row in enumerate(game.board) for c, cell in enumerate(row)}
    x, y = where[63]
    game.board[x][y] = -1
    game.x, game.y = where[62]
    assert game.legal_moves() == [(x, y)]
    assert not game.is_valid_move(x, y)  # why it must not decide when a tour is over


@pytest.mark.parametrize("seed", range(20))
def test_warnsdorff_paths_are_valid_with_obstacles(seed):
    rng = random.Random(seed)
    game = KnightGame(8, 12, rng.randrange(8), rng.randrange(8), rng=rng)
    original = game.clone()
    WarnsdorffsAlgorithm(game).solve()
    WarnsdorffsAlgorithm(original, take_final_step=False).solve()
    assert_valid_path(game)
    assert game.visited() - original.visited() in (0, 1)
