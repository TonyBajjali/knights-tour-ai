import random


class KnightGame:
    """
    An n x n board. Cells hold -1 (free), 'X' (obstacle) or the step at which the
    knight visited them, starting with 0.
    """

    def __init__(self, n, num_obstacles=0, start_x=0, start_y=0, rng=random):
        if n < 1:
            raise ValueError("The board size must be at least 1.")
        if not (0 <= start_x < n and 0 <= start_y < n):
            raise ValueError(f"The start position must be between 0 and {n - 1}.")
        if not 0 <= num_obstacles < n * n:
            raise ValueError(f"The number of obstacles must be between 0 and {n * n - 1}.")

        self.n = n
        self.num_obstacles = num_obstacles
        self.start_x = start_x
        self.start_y = start_y
        self.board = [[-1 for _ in range(n)] for _ in range(n)]
        self.moves = [
            (2, 1), (1, 2), (-1, 2), (-2, 1),
            (-2, -1), (-1, -2), (1, -2), (2, -1)
        ]
        self.x, self.y = start_x, start_y
        self.board[self.x][self.y] = 0
        self.step = 1
        self.place_obstacles(rng)

    def is_valid_move(self, x, y):
        """
        True if (x, y) is free and has at least one free onward square.

        This is a dead-end check, not the rule of the game: it also rejects the last
        square of a tour. Use legal_moves() to find out what the knight may do.
        """
        if 0 <= x < self.n and 0 <= y < self.n and self.board[x][y] == -1:
            remaining_moves = [
                (x + dx, y + dy) for dx, dy in self.moves
                if 0 <= x + dx < self.n and 0 <= y + dy < self.n and self.board[x + dx][y + dy] == -1
            ]
            return len(remaining_moves) > 0
        return False

    def place_obstacles(self, rng=random):
        count = 0
        while count < self.num_obstacles:
            x, y = rng.randint(0, self.n - 1), rng.randint(0, self.n - 1)
            if self.board[x][y] == -1:  # Ensure the spot is not already an obstacle
                self.board[x][y] = 'X'
                count += 1

    def print_board(self):
        for row in self.board:
            print(" ".join(f"{col:2}" if isinstance(col, int) and
                           col >= 0 else (" X" if col == 'X' else " *")
                           for col in row))

    def clone(self):
        # Built without obstacles and then given a copy of the board, so that cloning
        # never draws random numbers.
        new_game = KnightGame(self.n, 0, self.x, self.y)
        new_game.num_obstacles = self.num_obstacles
        new_game.board = [row[:] for row in self.board]
        new_game.step = self.step
        return new_game

    def legal_moves(self):
        moves = []
        for dx, dy in self.moves:
            nx = self.x + dx
            ny = self.y + dy
            if 0 <= nx < self.n and 0 <= ny < self.n and self.board[nx][ny] == -1:
                moves.append((nx, ny))
        return moves

    def make_move(self, move):
        nx, ny = move
        self.x = nx
        self.y = ny
        self.board[nx][ny] = self.step
        self.step += 1

    def degree(self, move):
        """Number of free squares the knight could reach from `move`."""
        return sum(
            0 <= move[0] + dx < self.n and 0 <= move[1] + dy < self.n
            and self.board[move[0] + dx][move[1] + dy] == -1
            for dx, dy in self.moves
        )

    def total_free(self):
        return self.n * self.n - self.num_obstacles

    def visited(self):
        """Number of squares visited so far, including the start."""
        return sum(isinstance(cell, int) and cell >= 0 for row in self.board for cell in row)
