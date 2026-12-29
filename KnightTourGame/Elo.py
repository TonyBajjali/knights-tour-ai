"""Elo ratings, shared by the match modes."""


def expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def update_ratings(ratings, scores, k_factor=32):
    """
    Rate one game between two or more players and return the new ratings.

    Each pair counts once, and every pair is rated from the ratings the players had
    before the game, so the order of the players makes no difference. More squares
    visited wins; equal scores are a draw.
    """
    new_ratings = dict(ratings)
    players = list(ratings)
    for i, a in enumerate(players):
        for b in players[i + 1:]:
            if scores[a] == scores[b]:
                actual = 0.5
            else:
                actual = 1.0 if scores[a] > scores[b] else 0.0
            change = k_factor * (actual - expected_score(ratings[a], ratings[b]))
            new_ratings[a] += change
            new_ratings[b] -= change
    return new_ratings
