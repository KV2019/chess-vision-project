"""
Move detection module for Chess Vision

Detects when a move is made by comparing board states.
"""

import cv2
import numpy as np
from typing import Optional, List, Set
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
        self.chess_board = chess.Board()  # Tracks game state for validation
        self.white_on_bottom = True
        self.stability_counter = 0
        self.last_detected_change: Optional[Set[str]] = None
        
    def set_orientation(self, white_on_bottom: bool) -> None:
        """Set board orientation."""
        self.white_on_bottom = white_on_bottom
    
    def reset(self) -> None:
        """Reset the move detector for a new game."""
        self.previous_occupancy = None
        self.previous_board_image = None
        self.chess_board = chess.Board()
        self.stability_counter = 0
        self.last_detected_change = None
    
    def set_position(self, fen: str) -> None:
        """
        Set the current position (for resuming games).
        
        Args:
            fen: FEN string of the position
        """
        self.chess_board = chess.Board(fen)
    
    def update_baseline(self, board_image: np.ndarray) -> None:
        """
        Update the baseline board state.
        
        Args:
            board_image: Current warped board image
        """
        self.previous_occupancy = self.piece_detector.get_occupancy_grid(board_image)
        self.previous_board_image = board_image.copy()
    
    def detect_changed_squares(self, board_image: np.ndarray) -> Set[str]:
        """
        Detect which squares have changed from the previous state.
        
        Args:
            board_image: Current warped board image
            
        Returns:
            Set of square names that changed (e.g., {'e2', 'e4'})
        """
        if self.previous_occupancy is None:
            self.update_baseline(board_image)
            return set()
        
        current_occupancy = self.piece_detector.get_occupancy_grid(board_image)
        
        changed: Set[str] = set()
        for row in range(8):
            for col in range(8):
                if current_occupancy[row, col] != self.previous_occupancy[row, col]:
                    square_name = square_to_algebraic(row, col, self.white_on_bottom)
                    changed.add(square_name)
        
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
        
        # Check stability (same change for multiple frames)
        if changed_squares == self.last_detected_change:
            self.stability_counter += 1
        else:
            self.stability_counter = 1
            self.last_detected_change = changed_squares
        
        # Wait for stable detection
        if self.stability_counter < config.MOVE_STABILITY_FRAMES:
            return None
        
        # Try to determine the move from changed squares
        move = self._infer_move(changed_squares, board_image)
        
        if move is not None:
            # Validate move is legal
            if move in self.chess_board.legal_moves:
                # Apply move to internal board
                self.chess_board.push(move)
                # Update baseline
                self.update_baseline(board_image)
                self.stability_counter = 0
                self.last_detected_change = None
                return move
            else:
                print(f"Detected move {move} is not legal")
        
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
        
        elif len(squares_list) == 4:
            # Castling: king and rook both move
            return self._infer_castling_move(squares_list)
        
        elif len(squares_list) == 3:
            # En passant: pawn moves diagonally, captured pawn disappears
            return self._infer_en_passant(squares_list, board_image)
        
        return None
    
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
        
        if sq1_occupied and not sq2_occupied:
            # sq2 -> sq1 (piece moved from sq2 to sq1)
            from_sq = chess.parse_square(sq2)
            to_sq = chess.parse_square(sq1)
        elif sq2_occupied and not sq1_occupied:
            # sq1 -> sq2 (piece moved from sq1 to sq2)
            from_sq = chess.parse_square(sq1)
            to_sq = chess.parse_square(sq2)
        else:
            # Ambiguous - both occupied or both empty
            # This can happen with captures - try both
            for from_s, to_s in [(sq1, sq2), (sq2, sq1)]:
                move = chess.Move(chess.parse_square(from_s), chess.parse_square(to_s))
                if move in self.chess_board.legal_moves:
                    return move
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
        
        Args:
            move: The opponent's move
        """
        if move in self.chess_board.legal_moves:
            self.chess_board.push(move)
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
