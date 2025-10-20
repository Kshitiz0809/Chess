# Optimized Parallel Minimax Chess AI by Kshitiz Sharma
# Depth: Up to 10+ plies with optimization
# Requires: pip install python-chess
import chess
import chess.pgn
import chess.polyglot
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import time

# --- Piece Values ---
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

# Piece-Square Tables for positional evaluation
PST_PAWN = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0
]

PST_KNIGHT = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50
]

# Transposition Table
transposition_table = {}

# --- Enhanced Evaluation Function ---
def evaluate_board(board):
    """Evaluate board with material + positional factors."""
    if board.is_checkmate():
        return -99999 if board.turn else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    
    value = 0
    
    # Material evaluation
    for piece_type in PIECE_VALUES:
        white_pieces = board.pieces(piece_type, chess.WHITE)
        black_pieces = board.pieces(piece_type, chess.BLACK)
        value += len(white_pieces) * PIECE_VALUES[piece_type]
        value -= len(black_pieces) * PIECE_VALUES[piece_type]
        
        # Positional evaluation for pawns and knights
        if piece_type == chess.PAWN:
            for sq in white_pieces:
                value += PST_PAWN[sq]
            for sq in black_pieces:
                value -= PST_PAWN[chess.square_mirror(sq)]
        elif piece_type == chess.KNIGHT:
            for sq in white_pieces:
                value += PST_KNIGHT[sq]
            for sq in black_pieces:
                value -= PST_KNIGHT[chess.square_mirror(sq)]
    
    # Mobility bonus
    board_copy = board.copy()
    value += len(list(board.legal_moves)) * 2 if board.turn == chess.WHITE else -len(list(board.legal_moves)) * 2
    
    return value if board.turn == chess.WHITE else -value

# --- Move Ordering for Better Pruning ---
def order_moves(board, moves):
    """Order moves to improve alpha-beta pruning."""
    def move_score(move):
        score = 0
        # Captures first
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            if victim and attacker:
                score += 10 * PIECE_VALUES[victim.piece_type] - PIECE_VALUES[attacker.piece_type]
        # Promotions
        if move.promotion:
            score += PIECE_VALUES[move.promotion]
        # Checks
        board.push(move)
        if board.is_check():
            score += 50
        board.pop()
        return score
    
    return sorted(moves, key=move_score, reverse=True)

# --- Minimax with Alpha-Beta, Transposition Table ---
def minimax(board, depth, alpha, beta, maximizing):
    # Check transposition table
    board_hash = chess.polyglot.zobrist_hash(board)
    if board_hash in transposition_table:
        stored_depth, stored_eval, stored_move = transposition_table[board_hash]
        if stored_depth >= depth:
            return stored_eval, stored_move
    
    if depth == 0 or board.is_game_over():
        eval_score = evaluate_board(board)
        return eval_score, None
    
    best_move = None
    moves = list(board.legal_moves)
    moves = order_moves(board, moves)
    
    if maximizing:
        max_eval = -math.inf
        for move in moves:
            board.push(move)
            eval_score, _ = minimax(board, depth - 1, alpha, beta, False)
            board.pop()
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        # Store in transposition table
        transposition_table[board_hash] = (depth, max_eval, best_move)
        return max_eval, best_move
    else:
        min_eval = math.inf
        for move in moves:
            board.push(move)
            eval_score, _ = minimax(board, depth - 1, alpha, beta, True)
            board.pop()
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        # Store in transposition table
        transposition_table[board_hash] = (depth, min_eval, best_move)
        return min_eval, best_move

# --- Parallel Root Search ---
def parallel_minimax(board, depth, num_threads=8):
    """Parallel search at root level."""
    moves = list(board.legal_moves)
    moves = order_moves(board, moves)
    
    if len(moves) == 1:
        return evaluate_board(board), moves[0]
    
    best_move = moves[0]
    best_score = -math.inf if board.turn else math.inf
    alpha = -math.inf
    beta = math.inf
    
    def evaluate_move(move):
        """Evaluate a single move."""
        board_copy = board.copy()
        board_copy.push(move)
        score, _ = minimax(board_copy, depth - 1, -math.inf, math.inf, not board.turn)
        return move, score
    
    # Use ThreadPoolExecutor for parallel evaluation
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(evaluate_move, move): move for move in moves}
        
        for future in as_completed(futures):
            move, score = future.result()
            
            if board.turn == chess.WHITE:  # Maximizing
                if score > best_score:
                    best_score = score
                    best_move = move
            else:  # Minimizing
                if score < best_score:
                    best_score = score
                    best_move = move
    
    return best_score, best_move

# --- Load Position from FEN or PGN ---
def load_position():
    choice = input("Enter 'FEN', 'PGN', or 'NEW' for new game: ").strip().upper()
    if choice == "FEN":
        fen = input("Enter FEN string: ").strip()
        board = chess.Board(fen)
    elif choice == "PGN":
        path = input("Enter PGN file path (with .pgn): ").strip()
        with open(path) as f:
            game = chess.pgn.read_game(f)
            while game.variations:
                game = game.variations[0]
            board = game.board()
    else:
        print("Starting new game from standard position.")
        board = chess.Board()
    return board

# --- Get Player Move ---
def get_player_move(board):
    """Get a legal move from the player."""
    while True:
        print("\nYour turn!")
        print("Enter move in UCI format (e.g., e2e4) or 'hint' for AI suggestion or 'quit' to exit:")
        move_input = input("> ").strip().lower()
        
        if move_input == "quit":
            return None
        
        if move_input == "hint":
            print("Calculating best move...")
            start = time.time()
            _, hint_move = parallel_minimax(board, 4, num_threads=4)
            elapsed = time.time() - start
            print(f"Suggested move: {hint_move} (calculated in {elapsed:.2f}s)")
            continue
        
        try:
            move = chess.Move.from_uci(move_input)
            if move in board.legal_moves:
                return move
            else:
                print("Illegal move! Try again.")
                print("Legal moves:", ", ".join([m.uci() for m in list(board.legal_moves)[:10]]), "...")
        except ValueError:
            print("Invalid format! Use UCI notation (e.g., e2e4)")

# --- Main Game Loop ---
def main():
    print("=== Optimized Parallel Chess AI by Kshitiz Sharma ===\n")
    board = load_position()
    
    # Choose side
    side_choice = input("\nPlay as White or Black? (W/B): ").strip().upper()
    player_is_white = side_choice != "B"
    
    depth = int(input("Enter AI search depth (5-10 recommended, 10 for deep analysis): ").strip())
    num_threads = int(input("Enter number of threads (4-16 recommended): ").strip())
    
    print("\n" + "="*50)
    print("Game Starting!")
    print(f"AI Settings: Depth={depth}, Threads={num_threads}")
    print("="*50)
    
    # Game loop
    while not board.is_game_over():
        print("\n" + "="*50)
        print(f"Move {board.fullmove_number} - {'White' if board.turn else 'Black'} to move")
        print(f"Transposition table size: {len(transposition_table)}")
        print("="*50)
        print(board)
        print()
        
        # Check if it's player's turn
        is_player_turn = (board.turn == chess.WHITE and player_is_white) or \
                        (board.turn == chess.BLACK and not player_is_white)
        
        if is_player_turn:
            move = get_player_move(board)
            if move is None:  # Player quit
                print("Game ended by player.")
                break
        else:
            print("AI is thinking...")
            start_time = time.time()
            score, move = parallel_minimax(board, depth, num_threads)
            elapsed = time.time() - start_time
            print(f"AI plays: {move}")
            print(f"Evaluation: {score}")
            print(f"Time taken: {elapsed:.2f} seconds")
            print(f"Nodes per second: ~{len(transposition_table) / max(elapsed, 0.01):.0f}")
        
        board.push(move)
    
    # Game over
    print("\n" + "="*50)
    print("GAME OVER")
    print("="*50)
    print(board)
    print()
    
    if board.is_checkmate():
        winner = "Black" if board.turn else "White"
        print(f"Checkmate! {winner} wins!")
    elif board.is_stalemate():
        print("Stalemate! Draw.")
    elif board.is_insufficient_material():
        print("Draw by insufficient material.")
    elif board.is_fifty_moves():
        print("Draw by fifty-move rule.")
    elif board.is_repetition():
        print("Draw by repetition.")
    else:
        print("Game ended.")
    
    print(f"\nFinal position FEN: {board.fen()}")
    print(f"Total positions analyzed: {len(transposition_table)}")

if __name__ == "__main__":
    main()