"""
Move detection module for Chess Vision

Detects when a move is made by comparing board states.
"""

import cv2
import numpy as np
from typing import Optional, List, Set, Dict
import chess
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.piece_detector import PieceDetector
from src.utils import split_board_into_squares, square_to_algebraic, algebraic_to_square


class MoveDetector:
    """Detects chess moves by comparing board states."""
    
    def __init__(self, piece_detector: PieceDetector):
        """
        Initialize move detector.
        
        Args:
            piece_detector: Calibrated piece detector instance
        """
        self.piece_detector = piece_detector
        self.previous_occupancy: Optional[np.ndarray] = None
        self.previous_board_image: Optional[np.ndarray] = None
        self.baseline_board_image: Optional[np.ndarray] = None  # Smoothed baseline
        self.chess_board = chess.Board()  # Tracks game state for validation
        self.white_on_bottom = True
        self.last_frame: Optional[np.ndarray] = None  # For motion detection
        
        # Missing variables required by methods
        self.frames_since_move = 0
        self.baseline_alpha = 0.05
        self.motion_cooldown = 0
        self.stability_counter = 0  # Kept for compatibility with reset()
        self.move_accept_cooldown = 0  # Cooldown after a move is accepted
        
        # Per-square stability tracking
        self.square_stability: Dict[str, int] = {}  # Map square -> frames stable
        self.stability_threshold = 2  # Frames required to confirm a square changed
        
    def set_orientation(self, white_on_bottom: bool) -> None:
        """Set board orientation."""
        self.white_on_bottom = white_on_bottom
    
    def reset(self) -> None:
        """Reset the move detector for a new game."""
        self.previous_occupancy = None
        self.previous_board_image = None
        self.baseline_board_image = None
        self.chess_board = chess.Board()
        self.stability_counter = 0
        self.last_detected_change = None
        self.frames_since_move = 0
        self.motion_cooldown = 0
        self.last_frame = None
    
    def set_position(self, fen: str) -> None:
        """
        Set the current position (for resuming games).
        
        Args:
            fen: FEN string of the position
        """
        self.chess_board = chess.Board(fen)
    
    def update_baseline(self, board_image: np.ndarray, force: bool = False) -> None:
        """
        Update the baseline board state using exponential moving average.
        
        Args:
            board_image: Current warped board image
            force: If True, reset baseline completely instead of blending
        """
        if self.baseline_board_image is None or force:
            self.baseline_board_image = board_image.astype(np.float32)
        else:
            # Exponential moving average to smooth out camera noise
            cv2.accumulateWeighted(board_image, self.baseline_board_image, self.baseline_alpha)
        
        self.previous_board_image = board_image.copy()
        self.frames_since_move = 0
        
        if force:
            self.move_accept_cooldown = config.POST_MOVE_COOLDOWN
            print(f"[DEBUG] Baseline updated (forced), setting cooldown: {self.move_accept_cooldown}")
    
    def detect_changed_squares(self, board_image: np.ndarray) -> Set[str]:
        """
        Detect which squares have changed using frame differencing.
        
        Args:
            board_image: Current warped board image
            
        Returns:
            Set of square names that changed (e.g., {'e2', 'e4'})
        """
        # First check for motion (hand over board)
        if self.last_frame is not None:
            motion = cv2.absdiff(board_image, self.last_frame)
            motion_gray = cv2.cvtColor(motion, cv2.COLOR_BGR2GRAY)
            motion_amount = float(np.mean(motion_gray))
            
            if motion_amount > 8:  # Significant motion detected (hand moving)
                print(f"[DEBUG] Hand motion detected: {motion_amount:.1f} (waiting for hand to clear)")
                self.motion_cooldown = 5  # Wait 5 frames after motion stops (faster)
                self.last_frame = board_image.copy()
                return set()  # Don't process while hand is moving
        
        self.last_frame = board_image.copy()
        
        if self.motion_cooldown > 0:
            self.motion_cooldown -= 1
            print(f"[DEBUG] Motion cooldown: {self.motion_cooldown} frames remaining")
            print(f"[DEBUG] Motion cooldown: {self.motion_cooldown} frames remaining")
            return set()  # Still cooling down after motion
        
        if self.move_accept_cooldown > 0:
            self.move_accept_cooldown -= 1
            if self.move_accept_cooldown % 5 == 0:
                 print(f"[DEBUG] Move accept cooldown: {self.move_accept_cooldown}")
            return set()  # Ignore changes right after a move
        
        if self.baseline_board_image is None:
            self.update_baseline(board_image, force=True)
            return set()
        
        # Convert baseline to uint8 for comparison
        baseline_uint8 = self.baseline_board_image.astype(np.uint8)
        
        # Calculate pixel-wise difference between current and smoothed baseline
        diff = cv2.absdiff(board_image, baseline_uint8)
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        
        # Threshold the difference
        _, thresh_diff = cv2.threshold(gray_diff, config.FRAME_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
        
        # Vectorized change detection (much faster)
        # Assuming board is 400x400, reshaping to (8, 50, 8, 50) allows instant block processing
        # Note: If board size is dynamic, we need to ensure it's divisible by 8 or resize
        H, W = thresh_diff.shape
        if H % 8 != 0 or W % 8 != 0:
            # Should be 400x400 from board_detector, but safety check
            thresh_diff = cv2.resize(thresh_diff, (400, 400))
        
        # Reshape to (8 rows, 50px height, 8 cols, 50px width)
        # Then transpose to (8, 8, 50, 50) to group squares
        grid = thresh_diff.reshape(8, 50, 8, 50).transpose(0, 2, 1, 3)
        
        # Calculate mean > 0 (pixel is changed) for each square instantly
        # Result is 8x8 matrix of change ratios
        change_ratios = np.mean(grid > 0, axis=(2, 3))
        
        # Find indices where change ratio > threshold
        changed_indices = np.argwhere(change_ratios > config.SQUARE_CHANGE_PERCENT)
        
        changed: Set[str] = set()
        for row, col in changed_indices:
             square_name = square_to_algebraic(row, col, self.white_on_bottom)
             changed.add(square_name)

        
        # If no significant change, continuously update baseline to adapt to lighting/camera noise
        if len(changed) <= 1:  # Allow for 1 random noisy square
            self.frames_since_move += 1
            # Update baseline slowly when stable
            if self.frames_since_move > 10:  # Wait a few frames after potential activity
                cv2.accumulateWeighted(board_image, self.baseline_board_image, self.baseline_alpha)
        
        # Only report meaningful changes (at least 2 squares for a move)
        if len(changed) >= 2:
            print(f"[DEBUG] Changed squares detected: {changed}")
        
        return changed
    
    def detect_move(self, board_image: np.ndarray) -> Optional[chess.Move]:
        """
        Detect a chess move from the current board state.
        
        Args:
            board_image: Current warped board image
            
        Returns:
            chess.Move object if a valid move is detected, None otherwise
        """
        changed_squares = self.detect_changed_squares(board_image)
        
        if not changed_squares:
            self.stability_counter = 0
            return None
        
        # Update stability counters for all squares
        confirmed_changes: Set[str] = set()
        
        # Decay unseen squares
        for sq in list(self.square_stability.keys()):
            if sq not in changed_squares:
                self.square_stability[sq] = max(0, self.square_stability[sq] - 1)
                if self.square_stability[sq] == 0:
                    del self.square_stability[sq]
        
        # Increment seen squares
        for sq in changed_squares:
            self.square_stability[sq] = self.square_stability.get(sq, 0) + 1
            
        # Collect confirmed changes
        for sq, count in self.square_stability.items():
            if count >= self.stability_threshold:
                confirmed_changes.add(sq)
        
        if not confirmed_changes:
            return None
            
        # Debug logging (rate limited or only on change)
        if len(confirmed_changes) >= 2:
             print(f"[DEBUG] Confirmed changes (stable): {confirmed_changes}")

        # Try to determine the move from CONFIRMED changed squares
        move = self._infer_move(confirmed_changes, board_image)
        
        if move is not None:
            # Validate move is legal
            if move in self.chess_board.legal_moves:
                # Apply move to internal board
                self.chess_board.push(move)
                # Update baseline (force reset after move)
                self.update_baseline(board_image, force=True)
                # Update baseline (force reset after move)
                self.update_baseline(board_image, force=True)
                self.square_stability.clear()  # Reset counters
                return move
            else:
                # Move detected but not legal for current player
                # Check if this is opponent's piece being moved physically
                piece = self.chess_board.piece_at(move.from_square)
                if piece is not None:
                    piece_is_white = piece.color == chess.WHITE
                    its_white_turn = self.chess_board.turn == chess.WHITE
                    
                    # If it's White's turn but a Black piece moved (or vice versa),
                    # this is you physically making the opponent's move
                    if piece_is_white != its_white_turn:
                        print(f"[DEBUG] Opponent piece physically moved ({move.uci()}), updating baseline")
                        self.update_baseline(board_image, force=True)
                        self.stability_counter = 0
                        self.last_detected_change = None
                        return None  # Not your move, just baseline update
                
                print(f"Detected move {move} is not legal")
        
        # If no valid move found, check if there's a mix of opponent pieces and player moves
        # Filter out opponent piece squares and try to find player's move
        if len(changed_squares) >= 2:
            player_squares = self._filter_out_opponent_squares(changed_squares)
            
            if len(player_squares) >= 2 and len(player_squares) < len(changed_squares):
                # We filtered out some opponent squares, try to find move in remaining
                print(f"[DEBUG] Filtered to player squares: {player_squares}")
                move = self._infer_move(player_squares, board_image)
                if move is not None and move in self.chess_board.legal_moves:
                    self.chess_board.push(move)
                    self.update_baseline(board_image, force=True)
                    self.stability_counter = 0
                    self.last_detected_change = None
                    return move
            
            # Still no move found - check if it's pure opponent movement
            if self._is_opponent_piece_movement(changed_squares):
                print(f"[DEBUG] Detected opponent piece movement on {changed_squares}, updating baseline")
                self.update_baseline(board_image, force=True)
                self.stability_counter = 0
                self.last_detected_change = None
                return None
        
        return None
    
    def _infer_move(self, changed_squares: Set[str], 
                    board_image: np.ndarray) -> Optional[chess.Move]:
        """
        Infer the move from the squares that changed.
        
        Args:
            changed_squares: Set of squares that changed
            board_image: Current board image
            
        Returns:
            chess.Move or None
        """
        squares_list = list(changed_squares)
        
        if len(squares_list) == 2:
            # Normal move: one square emptied, one square filled
            return self._infer_normal_move(squares_list, board_image)
        
        elif len(squares_list) == 3:
            # Could be en passant OR a normal move with one noisy square
            # Try en passant first
            ep_move = self._infer_en_passant(squares_list, board_image)
            if ep_move is not None:
                return ep_move
            
            # Try all pairs of squares to find a valid move (handle noise)
            for i in range(3):
                for j in range(i + 1, 3):
                    pair = [squares_list[i], squares_list[j]]
                    move = self._infer_normal_move(pair, board_image)
                    if move is not None and move in self.chess_board.legal_moves:
                        return move
            return None
        
        elif len(squares_list) == 4:
            # Castling: king and rook both move
            return self._infer_castling_move(squares_list)
        
        return None
    
    def _is_opponent_piece_movement(self, changed_squares: Set[str]) -> bool:
        """
        Check if the changed squares represent opponent's piece being moved.
        
        This is called when we physically move the opponent's piece on the board
        (the engine's move). We need to detect this and update the baseline.
        
        Args:
            changed_squares: Set of squares that changed
            
        Returns:
            True if this appears to be opponent's piece movement
        """
        its_white_turn = self.chess_board.turn == chess.WHITE
        
        for sq_name in changed_squares:
            sq = chess.parse_square(sq_name)
            piece = self.chess_board.piece_at(sq)
            if piece is not None:
                # Found a piece on one of the changed squares
                piece_is_white = piece.color == chess.WHITE
                # If it's White's turn but a Black piece is on a changed square (or vice versa),
                # this is opponent's piece being moved
                if piece_is_white != its_white_turn:
                    return True
        
        return False
    
    def _filter_out_opponent_squares(self, changed_squares: Set[str]) -> Set[str]:
        """
        Filter out squares that have opponent's pieces on them.
        
        This is used when both opponent piece movement and player move are detected
        together (e.g., player moves opponent's pawn and their own piece simultaneously).
        
        Args:
            changed_squares: Set of squares that changed
            
        Returns:
            Set of squares without opponent pieces
        """
        its_white_turn = self.chess_board.turn == chess.WHITE
        player_squares: Set[str] = set()
        
        for sq_name in changed_squares:
            sq = chess.parse_square(sq_name)
            piece = self.chess_board.piece_at(sq)
            if piece is None:
                # Empty square - could be destination of player's move
                player_squares.add(sq_name)
            else:
                piece_is_white = piece.color == chess.WHITE
                # Keep squares with player's pieces
                if piece_is_white == its_white_turn:
                    player_squares.add(sq_name)
                # Skip squares with opponent's pieces
        
        return player_squares
    
    def _infer_normal_move(self, squares: List[str], 
                          board_image: np.ndarray) -> Optional[chess.Move]:
        """
        Infer a normal move (including captures).
        
        Args:
            squares: List of two changed squares
            board_image: Current board image
            
        Returns:
            chess.Move or None
        """
        sq1, sq2 = squares
        
        # Determine which square is now empty and which is now occupied
        row1, col1 = algebraic_to_square(sq1, self.white_on_bottom)
        row2, col2 = algebraic_to_square(sq2, self.white_on_bottom)
        
        current_squares = split_board_into_squares(board_image)
        is_light_sq1 = (row1 + col1) % 2 == 0
        is_light_sq2 = (row2 + col2) % 2 == 0
        
        sq1_occupied = self.piece_detector.is_square_occupied(
            current_squares[row1][col1], is_light_sq1)
        sq2_occupied = self.piece_detector.is_square_occupied(
            current_squares[row2][col2], is_light_sq2)
        
        # Get raw ratios for tie-breaking
        ratio1 = self.piece_detector.get_occupancy_ratio(
            current_squares[row1][col1], is_light_sq1)
        ratio2 = self.piece_detector.get_occupancy_ratio(
            current_squares[row2][col2], is_light_sq2)
            
        print(f"[DEBUG] Ambiguity check: {sq1}={sq1_occupied}({ratio1:.2f}), {sq2}={sq2_occupied}({ratio2:.2f})")
        
        if sq1_occupied and not sq2_occupied:
            # sq2 -> sq1 (piece moved from sq2 to sq1)
            print(f"[DEBUG] Resolved: {sq2} -> {sq1} (based on occupancy)")
            from_sq = chess.parse_square(sq2)
            to_sq = chess.parse_square(sq1)
        elif sq2_occupied and not sq1_occupied:
            # sq1 -> sq2 (piece moved from sq1 to sq2)
            print(f"[DEBUG] Resolved: {sq1} -> {sq2} (based on occupancy)")
            from_sq = chess.parse_square(sq1)
            to_sq = chess.parse_square(sq2)
        else:
            # Ambiguous - both occupied or both empty
            print(f"[DEBUG] Ambiguous occupancy! Trying both directions for legality...")
            
            # If both are highly occupied, it's likely a false positive (neither is empty)
            high_thresh = 0.6
            if ratio1 > high_thresh and ratio2 > high_thresh:
                print(f"[DEBUG] REJECTED: Both squares highly occupied (>{high_thresh}). Neither looks empty.")
                return None

            valid_moves = []
            # Try both directions
            for from_s, to_s, r_from, r_to in [(sq1, sq2, ratio1, ratio2), (sq2, sq1, ratio2, ratio1)]:
                move = chess.Move(chess.parse_square(from_s), chess.parse_square(to_s))
                if move in self.chess_board.legal_moves:
                    # Check visual consistency: Source should be LESS occupied than Dest
                    # (Source becomes empty, Dest becomes occupied)
                    if r_from < r_to:
                        valid_moves.append(move)
                    else:
                        print(f"[DEBUG] Rejected legal move {move}: Source occupancy ({r_from:.2f}) > Dest ({r_to:.2f})")
            
            if len(valid_moves) == 1:
                move = valid_moves[0]
                print(f"[DEBUG] Only one visually consistent legal move found: {move}")
                return move
            elif len(valid_moves) > 1:
                 # If both valid, pick the one with bigger ratio difference?
                 # Or just first (rare case)
                 print(f"[DEBUG] Multiple valid moves found: {valid_moves}. Defaulting to first.")
                 return valid_moves[0]
            else:
                 print(f"[DEBUG] No visually consistent legal moves found")
                 return None
        
        move = chess.Move(from_sq, to_sq)
        
        # Check for pawn promotion
        piece = self.chess_board.piece_at(from_sq)
        if piece and piece.piece_type == chess.PAWN:
            to_rank = chess.square_rank(to_sq)
            if to_rank == 7 or to_rank == 0:
                # Promotion - default to queen
                # TODO: Could detect actual promotion piece
                move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
        
        return move
    
    def _infer_castling_move(self, squares: List[str]) -> Optional[chess.Move]:
        """
        Infer a castling move from 4 changed squares.
        
        Args:
            squares: List of four changed squares
            
        Returns:
            chess.Move for the king's castling move, or None
        """
        # Castling squares
        castling_patterns = {
            # White kingside: e1, f1, g1, h1 -> king e1-g1
            frozenset(['e1', 'f1', 'g1', 'h1']): chess.Move.from_uci('e1g1'),
            # White queenside: a1, b1, c1, d1, e1 -> king e1-c1
            frozenset(['a1', 'c1', 'd1', 'e1']): chess.Move.from_uci('e1c1'),
            # Black kingside
            frozenset(['e8', 'f8', 'g8', 'h8']): chess.Move.from_uci('e8g8'),
            # Black queenside
            frozenset(['a8', 'c8', 'd8', 'e8']): chess.Move.from_uci('e8c8'),
        }
        
        squares_set = frozenset(squares)
        
        # Check for exact match or subset
        for pattern, move in castling_patterns.items():
            if squares_set == pattern or pattern.issubset(squares_set):
                if move in self.chess_board.legal_moves:
                    return move
        
        return None
    
    def _infer_en_passant(self, squares: List[str], 
                          board_image: np.ndarray) -> Optional[chess.Move]:
        """
        Infer an en passant capture from 3 changed squares.
        
        Args:
            squares: List of three changed squares
            board_image: Current board image
            
        Returns:
            chess.Move or None
        """
        # En passant: attacking pawn moves diagonally, captured pawn square empties
        # The 3 squares are: from square, to square, captured pawn square
        
        # Get current occupancy
        current_squares = split_board_into_squares(board_image)
        
        occupied: List[str] = []
        empty: List[str] = []
        
        for sq in squares:
            row, col = algebraic_to_square(sq, self.white_on_bottom)
            is_light = (row + col) % 2 == 0
            if self.piece_detector.is_square_occupied(current_squares[row][col], is_light):
                occupied.append(sq)
            else:
                empty.append(sq)
        
        # After en passant: 1 square occupied (destination), 2 squares empty
        if len(occupied) == 1 and len(empty) == 2:
            to_sq = occupied[0]
            
            # Try to find valid en passant move to this square
            for move in self.chess_board.legal_moves:
                if self.chess_board.is_en_passant(move):
                    if chess.square_name(move.to_square) == to_sq:
                        return move
        
        return None
    
    def apply_opponent_move(self, move: chess.Move) -> None:
        """
        Apply an opponent's move (received from engine/chess.com).
        Also flags that the baseline needs to be updated after physical move.
        
        Args:
            move: The opponent's move
        """
        if move in self.chess_board.legal_moves:
            self.chess_board.push(move)
            # Reset baseline so next frame becomes new baseline
            # This accounts for the physical move that player must make
            self.baseline_board_image = None
            self.stability_counter = 0
            self.last_detected_change = None
            self.frames_since_move = 0
            print(f"[DEBUG] Opponent move applied, baseline reset")
        else:
            print(f"Warning: Opponent move {move} is not legal")
    
    def get_board_fen(self) -> str:
        """Get the current FEN position."""
        return self.chess_board.fen()
    
    def is_game_over(self) -> bool:
        """Check if the game is over."""
        return self.chess_board.is_game_over()
    
    def get_game_result(self) -> str:
        """Get the game result if game is over."""
        if self.chess_board.is_checkmate():
            return "Checkmate!"
        elif self.chess_board.is_stalemate():
            return "Stalemate"
        elif self.chess_board.is_insufficient_material():
            return "Draw - Insufficient material"
        elif self.chess_board.is_fifty_moves():
            return "Draw - Fifty move rule"
        elif self.chess_board.is_repetition():
            return "Draw - Repetition"
        return "Game in progress"
    
    def is_white_turn(self) -> bool:
        """Check if it's white's turn."""
        return self.chess_board.turn == chess.WHITE


def move_to_speech_text(move: chess.Move, board_before_move: chess.Board) -> str:
    """
    Convert a move to human-readable speech text.
    
    Args:
        move: The chess move
        board_before_move: Board state before the move was made
        
    Returns:
        Speech-friendly description of the move
    """
    piece = board_before_move.piece_at(move.from_square)
    is_capture = board_before_move.is_capture(move)
    
    piece_names = {
        chess.PAWN: "pawn",
        chess.KNIGHT: "knight",
        chess.BISHOP: "bishop",
        chess.ROOK: "rook",
        chess.QUEEN: "queen",
        chess.KING: "king"
    }
    
    piece_name = piece_names.get(piece.piece_type, "piece") if piece else "piece"
    _from_sq = chess.square_name(move.from_square)
    to_sq = chess.square_name(move.to_square)
    
    # Check for castling
    if board_before_move.is_castling(move):
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            return "Castles kingside"
        else:
            return "Castles queenside"
    
    # Build speech text
    if is_capture:
        text = f"{piece_name} takes on {to_sq}"
    else:
        text = f"{piece_name} to {to_sq}"
    
    # Add promotion
    if move.promotion:
        promo_names = {
            chess.QUEEN: "queen",
            chess.ROOK: "rook",
            chess.BISHOP: "bishop",
            chess.KNIGHT: "knight"
        }
        text += f", promotes to {promo_names.get(move.promotion, 'queen')}"
    
    # Add check/checkmate
    board_after = board_before_move.copy()
    board_after.push(move)
    if board_after.is_checkmate():
        text += ", checkmate!"
    elif board_after.is_check():
        text += ", check"
    
    return text


def test_move_detection():
    """Test move detection with live camera feed."""
    from src.camera import Camera
    from src.board_detector import BoardDetector
    
    print("Move Detection Test")
    print("=" * 40)
    print("Press 'c' to calibrate with starting position")
    print("Press 'r' to reset game")
    print("Press 'f' to flip board")
    print("Press 'q' to quit")
    
    board_detector = BoardDetector()
    piece_detector = PieceDetector()
    move_detector = MoveDetector(piece_detector)
    
    with Camera() as cam:
        if not cam.is_opened():
            print("Failed to open camera")
            return
        
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                break
            
            corners = board_detector.find_board_corners(frame)
            
            if corners is not None:
                warped = board_detector.extract_board(frame, corners)
                
                if warped is not None and piece_detector.is_calibrated:
                    # Detect move
                    move = move_detector.detect_move(warped)
                    
                    if move is not None:
                        print(f"\nDetected move: {move.uci()}")
                        print(f"Position: {move_detector.get_board_fen()}")
                    
                    # Visualize
                    viz = piece_detector.visualize_detection(warped, move_detector.white_on_bottom)
                    cv2.imshow("Board", viz)
            
            display = board_detector.draw_detected_board(frame, corners)
            
            # Show status
            status = f"Turn: {'White' if move_detector.is_white_turn() else 'Black'}"
            cv2.putText(display, status, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if not piece_detector.is_calibrated:
                cv2.putText(display, "Press 'c' to calibrate", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow("Camera", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                if corners is not None:
                    warped = board_detector.extract_board(frame, corners)
                    if warped is not None:
                        piece_detector.calibrate_from_starting_position(warped, move_detector.white_on_bottom)
                        move_detector.update_baseline(warped)
                        print("Calibrated!")
            elif key == ord('r'):
                move_detector.reset()
                print("Game reset")
            elif key == ord('f'):
                move_detector.white_on_bottom = not move_detector.white_on_bottom
                print(f"Board flipped: white_on_bottom = {move_detector.white_on_bottom}")
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_move_detection()
