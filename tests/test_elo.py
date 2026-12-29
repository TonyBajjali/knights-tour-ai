import itertools

import pytest

from Elo import expected_score, update_ratings


def test_equal_players_exchange_half_of_k():
    assert update_ratings({"a": 1200, "b": 1200}, {"a": 60, "b": 50}) == {"a": 1216, "b": 1184}


def test_draw_between_equal_players_changes_nothing():
    assert update_ratings({"a": 1200, "b": 1200}, {"a": 60, "b": 60}) == {"a": 1200, "b": 1200}


def test_expected_score():
    assert expected_score(1600, 1200) == pytest.approx(10 / 11)


def test_three_players_order_does_not_matter_and_points_are_conserved():
    ratings, scores = {"a": 1250, "b": 1200, "c": 1150}, {"a": 3, "b": 1, "c": 2}
    results = [update_ratings({p: ratings[p] for p in order}, scores)
               for order in itertools.permutations(ratings)]
    for result in results:
        assert result == pytest.approx(results[0])
        assert sum(result.values()) == pytest.approx(3600)
