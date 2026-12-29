"""Policy and value network used by the PUCT player (Mode 8)."""
import os
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class KnightNetwork(nn.Module):
    """
    Gives a policy over the 8 knight moves and a scalar value for a position.
    A network only fits the board size it was created for.
    """
    def __init__(self, board_size=8, in_channels=2):
        super(KnightNetwork, self).__init__()
        self.board_size = board_size
        self.in_channels = in_channels

        # A small convolutional trunk
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        self.flat_size = 64 * board_size * board_size

        # Policy head => 8 knight-move logits
        self.policy_head = nn.Sequential(
            nn.Linear(self.flat_size, 128),
            nn.ReLU(),
            nn.Linear(128, 8)  # 8 possible knight moves
        )

        # Value head => scalar in [-1, +1]
        self.value_head = nn.Sequential(
            nn.Linear(self.flat_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh()
        )

    def forward(self, x):
        # x: (batch_size, in_channels, board_size, board_size)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(-1, self.flat_size)

        policy_logits = self.policy_head(x)  # shape (batch, 8)
        value = self.value_head(x)           # shape (batch, 1)
        return policy_logits, value

    def save_weights(self, path):
        """Save as plain arrays (.npz), which can be loaded without running any code."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        arrays = {name: tensor.detach().cpu().numpy() for name, tensor in self.state_dict().items()}
        with open(path, "wb") as f:
            np.savez_compressed(f, **arrays)
        print(f"Saved network weights to {path}")

    def load_weights(self, path):
        """
        Load weights saved by save_weights.

        Fails with a clear message when the file is missing, is not a plain array file or
        was trained for another board size. The original program continued with random
        weights when the file was missing.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"No trained network found at {path}.")
        try:
            with np.load(path, allow_pickle=False) as data:
                state = {name: torch.from_numpy(data[name]) for name in data.files}
        except (ValueError, OSError, AttributeError, zipfile.BadZipFile) as e:
            raise ValueError(f"{path} is not a plain .npz weight file.") from e
        try:
            self.load_state_dict(state)
        except RuntimeError as e:
            raise ValueError(
                f"{path} does not fit a {self.board_size}x{self.board_size} board.") from e
        print(f"Loaded network weights from {path}")
