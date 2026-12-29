import pickle

import pytest

torch = pytest.importorskip("torch")

from KnightTourGame import KnightGame
from NeuralNetworkClass import KnightNetwork
from Paths import ORIGINAL_NETWORK
from PUCTPlay import KnightPUCTPlayer
from SelfPlayAndTraining import run_mcts_selfplay_training


needs_original_network = pytest.mark.skipif(
    not ORIGINAL_NETWORK.exists(), reason="original network not included")


@needs_original_network
def test_original_network_reproduces_a_logged_policy():
    # First decision of a game recorded in data/original/puct_decisions.csv.
    net = KnightNetwork(10)
    net.load_weights(ORIGINAL_NETWORK)
    player = KnightPUCTPlayer(net)
    game = KnightGame(10, 0, 0, 0)
    priors = player._policy_to_dict(game, player._evaluate(game)[0])
    assert priors[(2, 1)] == pytest.approx(0.82002, abs=1e-4)
    assert priors[(1, 2)] == pytest.approx(0.17998, abs=1e-4)


def test_missing_network_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        KnightNetwork(10).load_weights(tmp_path / "missing.npz")


def test_network_for_another_board_size_is_an_error(tmp_path):
    path = tmp_path / "net.npz"
    KnightNetwork(6).save_weights(path)
    with pytest.raises(ValueError, match="does not fit"):
        KnightNetwork(8).load_weights(path)


def test_pickled_file_is_refused_without_running_it(tmp_path):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return open, (str(marker), "w")

    path = tmp_path / "weights.npz"
    path.write_bytes(pickle.dumps(Payload()))
    with pytest.raises(ValueError, match="plain"):
        KnightNetwork(10).load_weights(path)
    assert not marker.exists()


def test_small_training_run_saves_a_loadable_network(tmp_path):
    path = tmp_path / "net.npz"
    run_mcts_selfplay_training(5, 0, False, (0, 0), False, num_games=1, mcts_iterations=5,
                               epochs=1, lr=1e-3, save_path=path)
    KnightNetwork(5).load_weights(path)
