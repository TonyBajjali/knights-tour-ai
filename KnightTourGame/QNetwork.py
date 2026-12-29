"""Tabular Q-learning for the Knight's Tour."""
import random

import numpy as np

from KnightTourGame import KnightGame


class QLearningAgent:
    # Each of the 8 target squares is described by one of three values, whatever the
    # size of the board.
    STATE_SIZE = 3 ** 8
    ACTION_SIZE = 8

    def __init__(self, alpha=0.1, gamma=0.9):
        """
        :param alpha: learning rate
        :param gamma: discount factor
        """
        self.alpha = alpha
        self.gamma = gamma
        self.q_table = np.zeros((self.STATE_SIZE, self.ACTION_SIZE))

    def get_state(self, game):
        # We want to encode the number of moves from each target square.
        # To have a manageable number of states, we have to discretize aggressively.
        # Blocked or 0 moves --> index 0
        # 1 available move --> index 1
        # 2 or more available moves --> index 2.
        encode_arr = [0] * 8
        for i, (dx, dy) in enumerate(game.moves):
            x, y = game.x + dx, game.y + dy
            if 0 <= x < game.n and 0 <= y < game.n and game.board[x][y] == -1:
                encode_arr[i] = min(game.degree((x, y)), 2)
        ind = 0
        for i in reversed(range(8)):
            ind = ind * 3 + encode_arr[i]
        return ind, encode_arr

    def choose_action(self, state, valid_action_indices, epsilon):
        """Epsilon-greedy choice among the valid actions."""
        if random.random() < epsilon:
            return random.choice(valid_action_indices)
        q_values = [self.q_table[state, a] for a in valid_action_indices]
        return valid_action_indices[int(np.argmax(q_values))]

    def update(self, state, action_index, reward, next_state, next_valid_action_indices):
        """Standard Q-learning update. An empty action list marks the end of the tour."""
        if len(next_valid_action_indices) == 0:
            max_next_q = 0
        else:
            max_next_q = max(self.q_table[next_state, a] for a in next_valid_action_indices)
        self.q_table[state, action_index] += self.alpha * (
            reward + self.gamma * max_next_q - self.q_table[state, action_index])


def valid_actions(game):
    """Indices into game.moves of the moves that are possible now."""
    return [i for i, (dx, dy) in enumerate(game.moves)
            if 0 <= game.x + dx < game.n and 0 <= game.y + dy < game.n
            and game.board[game.x + dx][game.y + dy] == -1]


def apply_action(game, action_index):
    dx, dy = game.moves[action_index]
    game.make_move((game.x + dx, game.y + dy))


def train_q_learning(n, num_obstacles, start_x, start_y, episodes=10000,
                     decay_rate=0.99995, final_epsilon=0.03, stuck_penalty=0,
                     random_opening=5, progress=None):
    """
    Train an agent. As in the original, obstacles are drawn again for every episode and
    the first moves of each episode are random.

    The defaults keep two properties of the original on purpose, because changing them did
    not improve the result (see docs/RESULTS.md):
      - epsilon only falls to about 0.61 in 10,000 episodes, far above final_epsilon;
      - there is no effective penalty for getting stuck. The original gave one, but to a
        position without moves, so it never reached the move that caused it.
        Set stuck_penalty to charge it to that move.
    """
    agent = QLearningAgent()
    for episode in range(episodes):
        epsilon = max(final_epsilon, decay_rate ** episode)
        game = KnightGame(n, num_obstacles, start_x, start_y)
        actions = valid_actions(game)
        state, _ = agent.get_state(game)
        total_reward = 0
        move_number = 0
        while actions:
            action = agent.choose_action(state, actions, 1 if move_number < random_opening else epsilon)
            apply_action(game, action)
            next_actions = valid_actions(game)
            next_state, _ = agent.get_state(game)
            reward = 3
            if not next_actions and game.step < game.total_free():
                reward -= stuck_penalty
            agent.update(state, action, reward, next_state, next_actions)
            total_reward += reward
            state, actions = next_state, next_actions
            move_number += 1
        if progress and (episode + 1) % progress == 0:
            print(f"Episode {episode + 1}/{episodes} | Epsilon={epsilon:.3f}, Total Reward={total_reward}")
    return agent


class QLearningPlayer:
    """Plays the learned policy without exploration."""

    def __init__(self, agent):
        self.agent = agent

    def choose_move(self, game):
        actions = valid_actions(game)
        if not actions:
            return None
        state, _ = self.agent.get_state(game)
        dx, dy = game.moves[self.agent.choose_action(state, actions, 0)]
        return game.x + dx, game.y + dy
