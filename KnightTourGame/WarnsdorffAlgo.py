class WarnsdorffsAlgorithm:
    """
    Warnsdorff's rule with a dead-end check: go to the square with the fewest onward
    moves, and avoid squares from which the knight could not continue.

    The original version stopped as soon as only dead ends were left, one square earlier
    than every other player. By default the knight now takes that last square too. Pass
    take_final_step=False for the original behaviour.
    """

    def __init__(self, game, take_final_step=True):
        self.game = game
        self.take_final_step = take_final_step
        self.is_valid_move = game.is_valid_move
        self.moves = game.moves
        self.board = game.board
        self.x, self.y = game.x, game.y

    def get_degree(self, x, y):
        return sum(
            self.is_valid_move(x + dx, y + dy) for dx, dy in self.moves
        )

    def is_free(self, x, y):
        return 0 <= x < self.game.n and 0 <= y < self.game.n and self.board[x][y] == -1

    def solve(self):
        total_free = self.game.total_free()

        for step in range(1, total_free):
            last_step = (step == total_free - 1)
            min_degree = float('inf')
            next_move = None
            dead_end = None

            for dx, dy in self.moves:
                nx, ny = self.x + dx, self.y + dy
                if not self.is_free(nx, ny):
                    continue

                degree = self.get_degree(nx, ny)

                # A dead end is only a normal choice for the very last square.
                if not last_step and (degree == 0 or not self.is_valid_move(nx, ny)):
                    dead_end = dead_end or (nx, ny)
                    continue

                if degree < min_degree:
                    min_degree = degree
                    next_move = (nx, ny)

            if not next_move:
                if dead_end and self.take_final_step:
                    self.board[dead_end[0]][dead_end[1]] = step
                return self.board

            self.x, self.y = next_move
            self.board[self.x][self.y] = step

        return self.board
