# Ultra-Optimized Chess AI by Kshitiz Sharma
# Aggressive optimizations for speed
# Requires: pip install python-chess
import chess
import chess.pgn
import chess.polyglot
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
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

# Transposition Table with depth tracking
transposition_table = {}
MAX_TABLE_SIZE = 500000  # Limit memory usage

# --- Fast Evaluation ---
def evaluate_board(board):
    """Quick material evaluation."""
   
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    
    value = 0
    for piece_type in PIECE_VALUES:
        value += len(board.pieces(piece_type, chess.WHITE)) * PIECE_VALUES[piece_type]
        value -= len(board.pieces(piece_type, chess.BLACK)) * PIECE_VALUES[piece_type]
    
    # Small mobility bonus
    value += len(list(board.legal_moves)) if board.turn == chess.WHITE else -len(list(board.legal_moves))
    
    return value if board.turn == chess.WHITE else -value

# --- Quiescence Search (reduce horizon effect) ---
def quiescence_search(board, alpha, beta):
    """Search only captures to avoid horizon effect."""
    stand_pat = evaluate_board(board)
    
    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat
    
    # Only search captures
    for move in board.legal_moves:
        if board.is_capture(move):
            board.push(move)
            score = -quiescence_search(board, -beta, -alpha)
            board.pop()
            
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
    
    return alpha

# --- Aggressive Move Ordering ---
def order_moves(board, moves, tt_move=None):
    """Order moves for maximum pruning."""
    scored_moves = []
    
    for move in moves:
        score = 0
        
        # Prioritize TT move
        if tt_move and move == tt_move:
            score += 10000
        
        # Captures with MVV-LVA
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            attacker = board.piece_at(move.from_square)
            if victim and attacker:
                score += 1000 + 10 * PIECE_VALUES[victim.piece_type] - PIECE_VALUES[attacker.piece_type]
        
        # Promotions
        if move.promotion:
            score += 900
        
        # Checks (quick check)
        board.push(move)
        if board.is_check():
            score += 100
        board.pop()
        
        scored_moves.append((score, move))
    
    scored_moves.sort(reverse=True, key=lambda x: x[0])
    return [move for _, move in scored_moves]

# --- Optimized Minimax with All Enhancements ---
def minimax(board, depth, alpha, beta, maximizing, ply_from_root=0):
    """Minimax with alpha-beta, TT, quiescence."""
    
    # Check transposition table
    board_hash = chess.polyglot.zobrist_hash(board)
    tt_move = None
    
    if board_hash in transposition_table:
        stored_depth, stored_eval, stored_move, stored_flag = transposition_table[board_hash]
        if stored_depth >= depth:
            # Use stored value if depth is sufficient
            if stored_flag == "EXACT":
                return stored_eval, stored_move
            elif stored_flag == "LOWERBOUND":
                alpha = max(alpha, stored_eval)
            elif stored_flag == "UPPERBOUND":
                beta = min(beta, stored_eval)
            
            if alpha >= beta:
                return stored_eval, stored_move
        
        tt_move = stored_move
    
    # Terminal conditions
    if depth == 0:
        return quiescence_search(board, alpha, beta), None
    
    if board.is_game_over():
        return evaluate_board(board), None
    
    # Move generation and ordering
    moves = list(board.legal_moves)
    moves = order_moves(board, moves, tt_move)
    
    best_move = moves[0] if moves else None
    flag = "UPPERBOUND"
    
    if maximizing:
        max_eval = -math.inf
        for move in moves:
            board.push(move)
            eval_score, _ = minimax(board, depth - 1, alpha, beta, False, ply_from_root + 1)
            board.pop()
            
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                flag = "LOWERBOUND"
                break
        
        if max_eval > alpha:
            flag = "EXACT"
        
        # Store in TT with size limit
        if len(transposition_table) < MAX_TABLE_SIZE:
            transposition_table[board_hash] = (depth, max_eval, best_move, flag)
        
        return max_eval, best_move
    else:
        min_eval = math.inf
        for move in moves:
            board.push(move)
            eval_score, _ = minimax(board, depth - 1, alpha, beta, True, ply_from_root + 1)
            board.pop()
            
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            
            beta = min(beta, eval_score)
            if beta <= alpha:
                flag = "LOWERBOUND"
                break
        
        if min_eval < beta:
            flag = "EXACT"
        
        # Store in TT with size limit
        if len(transposition_table) < MAX_TABLE_SIZE:
            transposition_table[board_hash] = (depth, min_eval, best_move, flag)
        
        return min_eval, best_move

# --- Iterative Deepening with Parallel Root ---
def iterative_deepening_search(board, max_depth, num_threads=8, time_limit=30):
    """Iterative deepening with time control."""
    start_time = time.time()
    best_move = None
    best_score = 0
    
    for depth in range(1, max_depth + 1):
        if time.time() - start_time > time_limit:
            print(f"Time limit reached at depth {depth-1}")
            break
        
        print(f"Searching depth {depth}...", end=" ")
        depth_start = time.time()
        
        if depth <= 3:
            # Shallow depths without parallelization
            score, move = minimax(board, depth, -math.inf, math.inf, board.turn)
        else:
            # Parallel search at root for deeper levels
            score, move = parallel_minimax(board, depth, num_threads)
        
        depth_time = time.time() - depth_start
        print(f"Done in {depth_time:.2f}s (eval: {score})")
        
        best_move = move
        best_score = score
        
        # If we found a forced mate, stop searching
        if abs(score) > 90000:
            print(f"Mate found at depth {depth}!")
            break
    
    return best_score, best_move

# --- Parallel Root Search ---
def parallel_minimax(board, depth, num_threads=8):
    """Parallel search at root level."""
    moves = list(board.legal_moves)
    moves = order_moves(board, moves)
    
    if len(moves) == 1:
        return evaluate_board(board), moves[0]
    
    best_move = moves[0]
    best_score = -math.inf if board.turn else math.inf
    
    def evaluate_move(move):
        """Evaluate a single move."""
        board_copy = board.copy()
        board_copy.push(move)
        score, _ = minimax(board_copy, depth - 1, -math.inf, math.inf, not board.turn)
        return move, score
    
    # Parallel evaluation
    with ThreadPoolExecutor(max_workers=min(num_threads, len(moves))) as executor:
        futures = {executor.submit(evaluate_move, move): move for move in moves}
        
        for future in as_completed(futures):
            move, score = future.result()
            
            if board.turn == chess.WHITE:
                if score > best_score:
                    best_score = score
                    best_move = move
            else:
                if score < best_score:
                    best_score = score
                    best_move = move
    
    return best_score, best_move

# --- Load Position ---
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
def get_player_move(board, depth, num_threads):
    """Get a legal move from the player."""
    while True:
        print("\nYour turn!")
        print("Enter move in UCI format (e.g., e2e4) or 'hint' or 'quit':")
        move_input = input("> ").strip().lower()
        
        if move_input == "quit":
            return None
        
        if move_input == "hint":
            print("Calculating hint (depth 5)...")
            start = time.time()
            _, hint_move = iterative_deepening_search(board, 5, num_threads, time_limit=10)
            elapsed = time.time() - start
            print(f"Suggested move: {hint_move} ({elapsed:.2f}s)")
            continue
        
        try:
            move = chess.Move.from_uci(move_input)
            if move in board.legal_moves:
                return move
            else:
                print("Illegal move! Try again.")
        except ValueError:
            print("Invalid format! Use UCI notation (e.g., e2e4)")

# --- Main Game ---
def main():
    print("=== Ultra-Optimized Chess AI by Kshitiz Sharma ===\n")
    board = load_position()
    
    side_choice = input("\nPlay as White or Black? (W/B): ").strip().upper()
    player_is_white = side_choice != "B"
    
    max_depth = int(input("Enter max search depth (6-10 recommended): ").strip())
    num_threads = int(input("Enter number of threads (6-10 recommended): ").strip())
    time_limit = int(input("Enter time limit per move in seconds (10-30 recommended): ").strip())
    
    print("\n" + "="*60)
    print("Game Starting!")
    print(f"Settings: Max Depth={max_depth}, Threads={num_threads}, Time={time_limit}s")
    print("="*60)
    
    move_times = []
    
    while not board.is_game_over():
        print("\n" + "="*60)
        print(f"Move {board.fullmove_number} - {'White' if board.turn else 'Black'} to move")
        print("="*60)
        print(board)
        print()
        
        is_player_turn = (board.turn == chess.WHITE and player_is_white) or \
                        (board.turn == chess.BLACK and not player_is_white)
        
        if is_player_turn:
            move = get_player_move(board, max_depth, num_threads)
            if move is None:
                print("Game ended by player.")
                break
        else:
            print("AI is thinking...")
            start_time = time.time()
            score, move = iterative_deepening_search(board, max_depth, num_threads, time_limit)
            elapsed = time.time() - start_time
            move_times.append(elapsed)
            
            print(f"\n✓ AI plays: {move}")
            print(f"✓ Evaluation: {score}")
            print(f"✓ Time: {elapsed:.2f}s")
            print(f"✓ Avg time: {sum(move_times)/len(move_times):.2f}s")
        
        board.push(move)
    
    # Game over
    print("\n" + "="*60)
    print("GAME OVER")
    print("="*60)
    print(board)
    print()
    
    if board.is_checkmate():
        winner = "Black" if board.turn else "White"
        print(f"Checkmate! {winner} wins!")
    elif board.is_stalemate():
        print("Stalemate! Draw.")
    elif board.is_insufficient_material():
        print("Draw by insufficient material.")
    else:
        print("Draw.")
    
    print(f"\nFinal FEN: {board.fen()}")

if __name__ == "__main__":
    main()