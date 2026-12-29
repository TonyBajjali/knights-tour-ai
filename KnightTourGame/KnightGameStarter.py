from KnightTourGame import KnightGame
from MCTSNode import MCTSNode
from MCTSPlay import MCTSPlay
from WarnsdorffAlgo import WarnsdorffsAlgorithm
from Elo import update_ratings
from Paths import ORIGINAL_NETWORK
import copy
import random


def play_tour(game, player):
    """Let a player move until no legal move is left. Returns the squares visited."""
    while game.legal_moves():
        move = player.choose_move(game)
        if move is None:
            break
        game.make_move(move)
    return game.visited()


def main():
    print("Welcome to Knight's Tour Game!")
    print("Select Game Mode:")
    print("1. Play the Knight's Tour")
    print("2. MCTS Play (Machine-Controlled Tour)")
    print("3. Warnsdorff's Algorithm (Optimized Tour)")
    print("4. MCTS vs Warnsdorff's Algorithm on Same Board")
    print("5. Q-Learning")
    print("6. Brute Force (Backtracking) Mode")
    print("7. Train a Network on MCTS Games")
    print("8. PUCT with the Trained Neural Network (10x10)")
    print("9. PUCT with No Neural Net (Logic-Only Tree Search)")
    print("10. Elo Match: Warnsdorff vs PUCT Logic-Only")
    print("11. Play with Decision Tree (Learned from Logic-Only Decisions)")
    print("12. Elo Match: Decision Tree vs Warnsdorff Only")
    print("13. Elo Arena: Warnsdorff vs PUCT Logic vs Decision Tree")

    mode = input("Enter the mode number: ")

    if mode == '1':
        n = int(input("Enter the board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        start_x = int(input("Enter starting X position: "))
        start_y = int(input("Enter starting Y position: "))

        game = KnightGame(n, num_obstacles, start_x, start_y)

        move_history = [(start_x, start_y)]
        max_visits = 0

        while True:
            moves = []
            labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            temp_board = [row[:] for row in game.board]

            valid_move_count = 0

            for nx, ny in game.legal_moves():
                moves.append((nx, ny))
                temp_board[nx][ny] = labels[valid_move_count]
                valid_move_count += 1

            for row in temp_board:
                print(" ".join(f"{col:2}" if isinstance(col, int) and col >= 0 else (" X" if col == 'X' else (f" {col}" if isinstance(col, str) else " *")) for col in row))
            print()

            max_visits = max(max_visits, game.step)

            if not moves:
                print("No more valid moves! Game over.")
                break

            print("Legal moves:")
            for i, move in enumerate(moves):
                print(f"{labels[i]}. {move}")

            try:
                choice = input("Choose your move (alphabet or 'U' to undo): ").upper()
                if choice == 'U':
                    if len(move_history) > 1:
                        prev_x, prev_y = move_history.pop()
                        game.board[prev_x][prev_y] = -1
                        game.x, game.y = move_history[-1]
                        game.step -= 1
                    else:
                        print("Cannot undo further!")
                elif len(choice) == 1 and choice in labels[:len(moves)]:
                    nx, ny = moves[labels.index(choice)]
                    game.x, game.y = nx, ny
                    game.board[game.x][game.y] = game.step
                    game.step += 1
                    move_history.append((game.x, game.y))
                else:
                    print("Invalid choice! Try again.")
            except ValueError:
                print("Invalid input! Enter an alphabet or 'U' for undo.")

        print(f"Max Visits Achieved: {max_visits}")
        print(f"Remaining blocks not Achieved: {(n*n) - num_obstacles - max_visits}")


    elif mode == '2':
        n = int(input("Enter the board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        start_x = int(input("Enter starting X position: "))
        start_y = int(input("Enter starting Y position: "))

        game = KnightGame(n, num_obstacles, start_x, start_y)
        mcts = MCTSPlay(game.board, game.moves, iterations=1000)

        print("MCTS Play starting...")
        max_visits = 0

        while True:
            valid_moves = mcts.get_valid_moves(game.x, game.y, game.board)
            if not valid_moves:
                print("No more valid moves! Machine stopped.")
                break

            root = MCTSNode(game.x, game.y)
            nx, ny = mcts.select_best_move(root)

            game.x, game.y = nx, ny
            game.board[game.x][game.y] = game.step
            game.step += 1

            game.print_board()
            print()

            max_visits = max(max_visits, game.step)

        print(f"Max Visits Achieved: {max_visits}")
        print(f"Remaining blocks not Achieved: {(n*n) - num_obstacles - max_visits}")


    elif mode == '3':
        n = int(input("Enter the board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        start_x = int(input("Enter starting X position: "))
        start_y = int(input("Enter starting Y position: "))
        game = KnightGame(n, num_obstacles, start_x, start_y)
        algo = WarnsdorffsAlgorithm(game)
        result = algo.solve()
        max_visits = 0
        for row in result:
            max_visits = max(max_visits, max([col for col in row if isinstance(col, int)]))
        game.print_board()
        print(f"Maximum Visits Achieved: {max_visits+1}")
        print(f"Remaining blocks not Achieved: {(n*n) - num_obstacles - max_visits - 1}")


    elif mode == '4':
        n = int(input("Enter the board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        start_x = int(input("Enter starting X position: "))
        start_y = int(input("Enter starting Y position: "))
        game = KnightGame(n, num_obstacles, start_x, start_y)
        game2 = copy.deepcopy(game)

        mcts = MCTSPlay(game.board, game.moves, iterations=1000)

        print("MCTS Play starting...")
        max_visits = 0

        while True:
            valid_moves = mcts.get_valid_moves(game.x, game.y, game.board)
            if not valid_moves:
                print("No more valid moves! Machine stopped.")
                break
            root = MCTSNode(game.x, game.y)
            nx, ny = mcts.select_best_move(root)

            game.x, game.y = nx, ny
            game.board[game.x][game.y] = game.step
            game.step += 1

            game.print_board()
            print()

            max_visits = max(max_visits, game.step)

        print(f"Max Visits Achieved: {max_visits}")
        print(f"Remaining blocks not Achieved: {(n*n) - num_obstacles - max_visits}")

        algo = WarnsdorffsAlgorithm(game2)
        result = algo.solve()
        max_visits = 0
        for row in result:
            max_visits = max(max_visits, max([col for col in row if isinstance(col, int)]))
        game2.print_board()
        print(f"Maximum Visits Achieved: {max_visits+1}")
        print(f"Remaining blocks not Achieved: {(n*n) - num_obstacles - max_visits - 1}")


    elif mode == '5':
        from QNetwork import QLearningPlayer, train_q_learning

        n = int(input("Enter the board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        start_x = int(input("Enter starting X position: "))
        start_y = int(input("Enter starting Y position: "))

        print("=== Q-Learning training starts... ===")
        agent = train_q_learning(n, num_obstacles, start_x, start_y, episodes=10000, progress=500)
        print("=== Q-Learning training finished! ===")

        print("\n=== Final Test Episode (Exploitation Only) ===")
        test_game = KnightGame(n, num_obstacles, start_x, start_y)
        visited = play_tour(test_game, QLearningPlayer(agent))
        test_game.print_board()
        print(f"Squares visited: {visited} / {test_game.total_free()}")

    elif mode == '6':
        # BRUTE FORCE / BACKTRACKING MODE
        import sys
        sys.setrecursionlimit(10**7)  # sometimes needed for deep recursion

        n = int(input("Enter the board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        start_x = int(input("Enter starting X position: "))
        start_y = int(input("Enter starting Y position: "))

        game = KnightGame(n, num_obstacles, start_x, start_y)

        # Overwrite the board with -1 (unvisited) except obstacles
        # Because KnightGame might have set the starting position to 0,
        # let's reset everything to -1 except 'X' for obstacles
        for i in range(n):
            for j in range(n):
                if game.board[i][j] != 'X':
                    game.board[i][j] = -1

        # Place the knight at the starting position
        game.board[start_x][start_y] = 0

        # We'll define the brute force backtracking function inside Mode 6
        def is_valid_move_bf(x, y):
            """
            Check if (x, y) is a valid cell: in bounds, not an obstacle, not visited.
            """
            return (
                0 <= x < n and
                0 <= y < n and
                game.board[x][y] == -1
            )

        def backtrack(step, x, y):
            """
            Backtracking function:
            step: which move number we're on (0-based or 1-based)
            x, y: current knight position
            """
            # If we've made step moves, see if that covers all free squares
            # (step is index in the path, so if step == total_free_squares, we're done)
            # total_free_squares = n*n - num_obstacles
            if step == (n*n - num_obstacles):
                # All free squares visited
                return True

            # Try all knight moves
            for (dx, dy) in game.moves:
                nx, ny = x + dx, y + dy
                if is_valid_move_bf(nx, ny):
                    game.board[nx][ny] = step  # mark visited with current step
                    if backtrack(step+1, nx, ny):
                        return True
                    # Otherwise backtrack
                    game.board[nx][ny] = -1

            return False

        print("Brute Force (Backtracking) starting...")
        total_free = (n*n - num_obstacles)

        # Start from step=1 because we've already placed the knight with step=0
        success = backtrack(1, start_x, start_y)

        if success:
            print("Brute force found a complete tour!")
        else:
            print("No tour found with brute force.")

        # Print final board
        print("Final Board (Brute Force):")
        game.print_board()

    elif mode == '7':
        print("=== Train a Network on MCTS Games ===")
        n = int(input("Enter the board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        ans_start = input("Randomize the knight's starting position each game? (y/n): ").strip().lower()
        random_start_pos = (ans_start == 'y')
        if not random_start_pos:
            sx = int(input("Enter starting X position: "))
            sy = int(input("Enter starting Y position: "))
        else:
            sx, sy = 0, 0

        ans_obstacles = input("Place obstacles randomly EACH training game? (y/n): ").strip().lower()
        random_each_game = (ans_obstacles == 'y')

        num_games = int(input("How many MCTS games to train on? (thousands take days) "))
        mcts_iters = int(input("MCTS iterations per move? ex(1000) "))
        ep = int(input("Training epochs? ex(5) "))
        lr = float(input("Learning rate? (e.g. 1e-3): "))
        print_moves_ans = input("Print the board each move while training? (y/n): ").strip().lower()
        print_moves = (print_moves_ans == 'y')

        from SelfPlayAndTraining import run_mcts_selfplay_training
        run_mcts_selfplay_training(
            board_size = n,
            num_obstacles = num_obstacles,
            random_start = random_start_pos,
            fixed_start = (sx, sy),
            random_each_game = random_each_game,
            num_games = num_games,
            mcts_iterations = mcts_iters,
            epochs = ep,
            lr = lr,
            print_each_move = print_moves
        )
        print("Training complete!")

    elif mode == '8':
            print("\n=== Knight Tour [PUCT with Neural Network] ===")
            # 1) Ask user for board parameters
            n = int(input("Enter board size (n x n): "))
            num_obstacles = int(input("Enter number of obstacles: "))
            start_x = int(input("Enter starting X position: "))
            start_y = int(input("Enter starting Y position: "))
            show_debug_input = input("Show AI transparency (NN/MCTS/Warnsdorff/heatmaps)? (y/n): ").strip().lower()
            show_debug = (show_debug_input == 'y')
            log_csv_input = input("Log AI decisions to CSV file? (y/n): ").strip().lower()
            log_to_csv = (log_csv_input == 'y')

            # 2) Create the KnightGame
            game = KnightGame(n, num_obstacles, start_x, start_y)

            # 3) Load the neural net
            from NeuralNetworkClass import KnightNetwork
            net = KnightNetwork(board_size=n, in_channels=2)
            try:
                net.load_weights(ORIGINAL_NETWORK)
            except (FileNotFoundError, ValueError) as e:
                print(f"Cannot play this mode: {e}")
                print("The original network only fits 10x10 boards, and it is not included in every copy.")
                return

            # 4) Create your PUCT-based AI
            from PUCTPlay import KnightPUCTPlayer
            puct_ai = KnightPUCTPlayer(network=net, c_puct=1.0, simulations=1000, show_debug=show_debug, log_to_csv=log_to_csv)

            print("\nThe AI will move the knight until no valid moves remain.")
            input("Press Enter to begin...")

            while True:
                # 5) Check if there are valid moves
                valid_moves = game.legal_moves()
                if not valid_moves:
                    print("No more valid moves! Knight is stuck or board is filled.")
                    break

                # 6) Use the PUCT AI to pick a move
                move = puct_ai.choose_move(game.clone())
                if move is None:
                    print("PUCT returned None (no moves?). Stopping.")
                    break

                # 7) Apply the move
                if move not in valid_moves:
                    print(f"PUCT picked invalid move {move} - stopping.")
                    break

                game.x, game.y = move
                game.board[game.x][game.y] = game.step
                game.step += 1

                # Print the board so we can see the knight's progress
                print(f"\nKnight just moved to: {move}   (Step={game.step-1})")
                game.print_board()

            # 8) End
            print("\nFinal board:")
            game.print_board()
            print("PUCT-based knight tour ended.")
            print(f"Squares visited: {game.step} / {(n*n)-num_obstacles}")

    elif mode == '9':
        print("\n=== Knight Tour [PUCT with Logic Only] ===")

        num_games = int(input("Enter number of games to play: "))
        n = int(input("Enter board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))

        manual_start = input("Set starting position manually? (y/n): ").strip().lower() == 'y'
        if manual_start:
            start_x = int(input("Enter starting X position: "))
            start_y = int(input("Enter starting Y position: "))

        show_debug_input = input("Show logic details for each step? (y/n): ").strip().lower()
        show_debug = (show_debug_input == 'y')

        from RuleBasedPUCTPlayer import RuleBasedPUCTPlayer

        def ask_csv_logging():
            return input("Save AI decisions to CSV file? (y/n): ").strip().lower() == 'y'

        log_to_csv = ask_csv_logging()
        logic_ai = RuleBasedPUCTPlayer(c_puct=1.0, simulations=1000, show_debug=show_debug, log_to_csv=log_to_csv)

        def get_warnsdorff_next_move(game):
            legal = game.legal_moves()
            best_deg = float('inf')
            best_move = None
            for nx, ny in legal:
                onward = 0
                for dx, dy in game.moves:
                    tx, ty = nx + dx, ny + dy
                    if 0 <= tx < game.n and 0 <= ty < game.n and game.board[tx][ty] == -1:
                        onward += 1
                if onward < best_deg:
                    best_deg = onward
                    best_move = (nx, ny)
            return best_move

        for game_num in range(1, num_games + 1):
            print(f"\n--- Game {game_num} ---")

            if manual_start:
                sx, sy = start_x, start_y
            else:
                sx = random.randint(0, n - 1)
                sy = random.randint(0, n - 1)

            game = KnightGame(n, num_obstacles, sx, sy)

            print("\nThe logic-only AI will now play the Knight's Tour...")
            while True:
                valid_moves = game.legal_moves()
                if not valid_moves:
                    print("No more valid moves. Tour ended.")
                    break

                warnsdorff_game = game.clone()

                move = logic_ai.choose_move(game.clone())
                if move is None:
                    print("AI could not find a move. Tour ended.")
                    break

                game.x, game.y = move
                game.board[game.x][game.y] = game.step
                game.step += 1

                print(f"\n[Step {game.step}] Knight moved to: {move}")

                warn_move = get_warnsdorff_next_move(warnsdorff_game)
                if warn_move:
                    print(f"   -> Warnsdorff would pick: {warn_move}")
                else:
                    print("   -> Warnsdorff has no valid moves.")

                print(f"   -> Logic-PUCT chose:     {move}")
                game.print_board()

            print("\nFinal board:")
            game.print_board()
            print(f"Logic-based PUCT Tour finished with {game.step} squares visited out of {n * n - num_obstacles}.")

    elif mode == '10':
        print("\n=== Mode 10: Warnsdorff vs PUCT Logic-Only (Elo Rating Match) ===")
        n_games = int(input("Enter number of games per agent: "))
        board_size = int(input("Enter board size: "))
        num_obstacles = int(input("Enter number of obstacles: "))
        fairness = input("Should both agents play on the same board with same start? (y/n): ").strip().lower()
        show_boards = input("Show final boards for each game? (y/n): ").strip().lower()
        k_factor = 32

        from RuleBasedPUCTPlayer import RuleBasedPUCTPlayer

        ratings = {"warnsdorff": 1200, "logic": 1200}

        def run_game_on(game, agent_type):
            if agent_type == 'warnsdorff':
                WarnsdorffsAlgorithm(game).solve()
                return game.visited(), game
            return play_tour(game, RuleBasedPUCTPlayer(c_puct=1.0, simulations=1000)), game

        for i in range(n_games):
            print(f"\nGame {i+1}:")

            if fairness == 'y':
                sx = random.randint(0, board_size - 1)
                sy = random.randint(0, board_size - 1)
                base_game = KnightGame(board_size, num_obstacles, sx, sy)
                game_for_warn = copy.deepcopy(base_game)
                game_for_logic = copy.deepcopy(base_game)
            else:
                sx1, sy1 = random.randint(0, board_size - 1), random.randint(0, board_size - 1)
                sx2, sy2 = random.randint(0, board_size - 1), random.randint(0, board_size - 1)
                game_for_warn = KnightGame(board_size, num_obstacles, sx1, sy1)
                game_for_logic = KnightGame(board_size, num_obstacles, sx2, sy2)

            score_warn, final_warn = run_game_on(game_for_warn, 'warnsdorff')
            score_logic, final_logic = run_game_on(game_for_logic, 'logic')

            print(f"  Warnsdorff visited: {score_warn}")
            print(f"  PUCT Logic-only visited: {score_logic}")

            if show_boards == 'y':
                print("\n  Warnsdorff Final Board:")
                final_warn.print_board()
                print("\n  PUCT Logic-only Final Board:")
                final_logic.print_board()

            ratings = update_ratings(ratings, {"warnsdorff": score_warn, "logic": score_logic}, k_factor)
            print(f"  Updated Ratings -> Warnsdorff: {round(ratings['warnsdorff'], 2)}, LogicPUCT: {round(ratings['logic'], 2)}")

        print("\n=== Final Ratings ===")
        print(f"  Warnsdorff: {round(ratings['warnsdorff'], 2)}")
        print(f"  PUCT Logic-Only: {round(ratings['logic'], 2)}")

    elif mode == '11':
        print("\n=== Knight Tour [Decision Tree-Based AI] ===")

        from DecisionTreePlayer import DecisionTreePlayer

        # === STEP 1: Train the decision tree on the logged logic-only decisions ===
        tree_ai = DecisionTreePlayer()
        print("\nDecision Tree Rules:\n")
        print(tree_ai.rules())

        # === STEP 2: Setup game ===
        n = int(input("Enter board size (n x n): "))
        num_obstacles = int(input("Enter number of obstacles: "))
        sx = int(input("Enter starting X position: "))
        sy = int(input("Enter starting Y position: "))

        game = KnightGame(n, num_obstacles, sx, sy)

        # === STEP 3: Play using the decision tree ===
        while True:
            legal = game.legal_moves()
            if not legal:
                print("No valid moves left. Game Over.")
                break

            move = tree_ai.choose_move(game)
            if not move:
                print("Decision Tree returned no move. Stopping.")
                break

            game.x, game.y = move
            game.board[game.x][game.y] = game.step
            game.step += 1
            print(f"\n[Step {game.step-1}] Knight moved to: {move}")
            # game.print_board()

        print("\nFinal board:")
        game.print_board()
        print(f"Squares visited: {game.step} / {(n * n) - num_obstacles}")

    elif mode == '12':
        print("\n=== Mode 12: Decision Tree vs Warnsdorff (Elo Match) ===")
        n_games = int(input("Enter number of games: "))
        board_size = int(input("Enter board size: "))
        num_obstacles = int(input("Enter number of obstacles: "))
        fairness = input("Should both agents play the same board and start? (y/n): ").strip().lower()
        show_boards = input("Show final boards? (y/n): ").strip().lower()
        k_factor = 32

        from DecisionTreePlayer import DecisionTreePlayer

        ratings = {"warnsdorff": 1200, "tree": 1200}
        tree_ai = DecisionTreePlayer()

        for i in range(n_games):
            print(f"\n Game {i+1}/{n_games}")
            if fairness == 'y':
                sx = random.randint(0, board_size - 1)
                sy = random.randint(0, board_size - 1)
                base_game = KnightGame(board_size, num_obstacles, sx, sy)
                game_warn = copy.deepcopy(base_game)
                game_tree = copy.deepcopy(base_game)
            else:
                game_warn = KnightGame(board_size, num_obstacles, random.randint(0, board_size - 1), random.randint(0, board_size - 1))
                game_tree = KnightGame(board_size, num_obstacles, random.randint(0, board_size - 1), random.randint(0, board_size - 1))

            WarnsdorffsAlgorithm(game_warn).solve()
            score_warn = game_warn.visited()
            score_tree = play_tour(game_tree, tree_ai)

            print(f"  Warnsdorff visited: {score_warn}")
            print(f"  Decision Tree AI visited: {score_tree}")

            if show_boards == 'y':
                print("\n  Warnsdorff Final Board:")
                game_warn.print_board()
                print("\n  Decision Tree AI Final Board:")
                game_tree.print_board()

            ratings = update_ratings(ratings, {"warnsdorff": score_warn, "tree": score_tree}, k_factor)

            print(f" Updated Elo -> Warnsdorff: {round(ratings['warnsdorff'], 2)} | Tree AI: {round(ratings['tree'], 2)}")

        print("\n=== Final Elo Ratings ===")
        print(f"Warnsdorff: {round(ratings['warnsdorff'], 2)}")
        print(f"Decision Tree AI: {round(ratings['tree'], 2)}")

    elif mode == '13':
        print("\n=== Mode 13: Elo Match - Warnsdorff vs PUCT Logic-Only vs Decision Tree ===")
        n_games = int(input("Enter number of games per agent: "))
        board_size = int(input("Enter board size: "))
        num_obstacles = int(input("Enter number of obstacles: "))
        fairness = input("Should all agents play on the same board with same start? (y/n): ").strip().lower()
        show_boards = input("Show final boards for each game? (y/n): ").strip().lower()

        from RuleBasedPUCTPlayer import RuleBasedPUCTPlayer
        from DecisionTreePlayer import DecisionTreePlayer

        tree_player = DecisionTreePlayer()

        k_factor = 32
        ratings = {
            "warnsdorff": 1200,
            "logic": 1200,
            "tree": 1200
        }

        def run_game(agent_type, game):
            if agent_type == 'warnsdorff':
                WarnsdorffsAlgorithm(game).solve()
                return game.visited(), game
            player = tree_player if agent_type == 'tree' else RuleBasedPUCTPlayer(c_puct=1.0, simulations=1000)
            return play_tour(game, player), game

        agents = ['warnsdorff', 'logic', 'tree']

        for i in range(n_games):
            print(f"\n Game {i+1} of {n_games}")

            if fairness == 'y':
                sx = random.randint(0, board_size - 1)
                sy = random.randint(0, board_size - 1)
                base_game = KnightGame(board_size, num_obstacles, sx, sy)
                boards = {agent: copy.deepcopy(base_game) for agent in agents}
            else:
                boards = {
                    agent: KnightGame(board_size, num_obstacles,
                                    random.randint(0, board_size - 1),
                                    random.randint(0, board_size - 1))
                    for agent in agents
                }

            scores = {}
            for agent in agents:
                score, board = run_game(agent, boards[agent])
                scores[agent] = score
                if show_boards == 'y':
                    print(f"\n {agent.upper()} Final Board (Visited: {score}):")
                    board.print_board()

            print("\nScores:")
            for a in agents:
                print(f"  {a.capitalize()}: {scores[a]}")

            ratings = update_ratings(ratings, scores, k_factor)

        print("\n Final Elo Ratings:")
        for agent in agents:
            print(f"  {agent.capitalize()}: {round(ratings[agent], 2)}")

    else:
        print("Invalid mode selected. Exiting the game.")


if __name__ == "__main__":
    try:
        main()
    except ValueError as e:
        raise SystemExit(f"Invalid input: {e}")
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\nStopped.")
