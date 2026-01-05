"""
Piece detection module for Chess Vision

Identifies pieces on each square of the chessboard.
"""

import cv2
import numpy as np
import chess
from typing import Optional, Tuple, Dict
from enum import Enum
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import split_board_into_squares, square_to_algebraic


class PieceColor(Enum):
    """Chess piece colors."""
    NONE = 0
    WHITE = 1
    BLACK = 2


class PieceType(Enum):
    """Chess piece types."""
    NONE = 0
    PAWN = 1
    KNIGHT = 2
    BISHOP = 3
    ROOK = 4
    QUEEN = 5
    KING = 6


# FEN notation mapping
PIECE_TO_FEN = {
    (PieceColor.WHITE, PieceType.PAWN): 'P',
    (PieceColor.WHITE, PieceType.KNIGHT): 'N',
    (PieceColor.WHITE, PieceType.BISHOP): 'B',
    (PieceColor.WHITE, PieceType.ROOK): 'R',
    (PieceColor.WHITE, PieceType.QUEEN): 'Q',
    (PieceColor.WHITE, PieceType.KING): 'K',
    (PieceColor.BLACK, PieceType.PAWN): 'p',
    (PieceColor.BLACK, PieceType.KNIGHT): 'n',
    (PieceColor.BLACK, PieceType.BISHOP): 'b',
    (PieceColor.BLACK, PieceType.ROOK): 'r',
    (PieceColor.BLACK, PieceType.QUEEN): 'q',
    (PieceColor.BLACK, PieceType.KING): 'k',
}


class PieceDetector:
    """Detects and identifies chess pieces on the board."""
    
    def __init__(self):
        """Initialize piece detector."""
        # Reference images for empty squares (calibrated during setup)
        self.empty_light_square: Optional[np.ndarray] = None
        self.empty_dark_square: Optional[np.ndarray] = None
        
        # Thresholds
        self.occupancy_threshold = config.OCCUPANCY_THRESHOLD
        
        # Calibration data
        self.is_calibrated = False
        self.light_piece_threshold = 128  # Will be calibrated
        self.dark_piece_threshold = 80    # Will be calibrated
        
    def calibrate_empty_board(self, board_image: np.ndarray) -> None:
        """
        Calibrate detector using an image of the empty board.
        
        Args:
            board_image: Warped image of empty chessboard
        """
        squares = split_board_into_squares(board_image)
        
        # Sample empty squares (known to be empty on a fresh board)
        # Light square: e.g., a2 (row 6, col 0)
        # Dark square: e.g., a1 (row 7, col 0)
        light_samples: list[np.ndarray] = []
        dark_samples: list[np.ndarray] = []
        
        for row in range(8):
            for col in range(8):
                square = squares[row][col]
                is_light_square = (row + col) % 2 == 0
                
                if is_light_square:
                    light_samples.append(square)
                else:
                    dark_samples.append(square)
        
        # Average the empty square appearances
        self.empty_light_square = np.mean(light_samples, axis=0).astype(np.uint8)
        self.empty_dark_square = np.mean(dark_samples, axis=0).astype(np.uint8)
        
        self.is_calibrated = True
        print("Empty board calibration complete")
    
    def calibrate_from_starting_position(self, board_image: np.ndarray, 
                                          white_on_bottom: bool = True) -> None:
        """
        Calibrate using the standard starting position.
        This calibrates both empty squares and piece color thresholds.
        
        Args:
            board_image: Warped image of board in starting position
            white_on_bottom: Board orientation
        """
        squares = split_board_into_squares(board_image)
        
        # In starting position, rows 2-5 (indices 2-5 if white on bottom) are empty
        # Rows 0-1 have black pieces, rows 6-7 have white pieces
        if white_on_bottom:
            empty_rows = [2, 3, 4, 5]
            white_piece_rows = [6, 7]
            black_piece_rows = [0, 1]
        else:
            empty_rows = [2, 3, 4, 5]
            white_piece_rows = [0, 1]
            black_piece_rows = [6, 7]
        
        # Collect empty square samples
        light_samples: list[np.ndarray] = []
        dark_samples: list[np.ndarray] = []
        
        for row in empty_rows:
            for col in range(8):
                square = squares[row][col]
                is_light_square = (row + col) % 2 == 0
                
                if is_light_square:
                    light_samples.append(square)
                else:
                    dark_samples.append(square)
        
        self.empty_light_square = np.mean(light_samples, axis=0).astype(np.uint8)
        self.empty_dark_square = np.mean(dark_samples, axis=0).astype(np.uint8)
        
        # Collect piece brightness samples for color detection
        white_piece_brightness: list[float] = []
        black_piece_brightness: list[float] = []
        
        for row in white_piece_rows:
            for col in range(8):
                square = squares[row][col]
                center = self._get_center_region(square)
                brightness = float(np.mean(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)))
                white_piece_brightness.append(brightness)
        
        for row in black_piece_rows:
            for col in range(8):
                square = squares[row][col]
                center = self._get_center_region(square)
                brightness = float(np.mean(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)))
                black_piece_brightness.append(brightness)
        
        # Set thresholds based on observed values
        avg_white = np.mean(white_piece_brightness)
        avg_black = np.mean(black_piece_brightness)
        
        # Threshold is midpoint between white and black piece brightness
        self.light_piece_threshold = (avg_white + avg_black) / 2
        
        self.is_calibrated = True
        print(f"Calibration complete: white avg={avg_white:.1f}, black avg={avg_black:.1f}, threshold={self.light_piece_threshold:.1f}")

    def calibrate_from_game_state(self, board_image: np.ndarray, chess_board: chess.Board, is_white_bottom: bool) -> None:
        """
        Recalibrate empty squares using the current valid game state.
        Useful if lighting conditions change mid-game.
        """
        from src.utils import split_board_into_squares
        squares = split_board_into_squares(board_image)
        
        empty_light_samples = []
        empty_dark_samples = []
        
        print(f"[DEBUG] Dynamic calibration starting... (White bottom: {is_white_bottom})")
        
        for row in range(8):
            for col in range(8):
                # Map visual row/col to chess square
                if is_white_bottom:
                    chess_row = 7 - row
                    chess_col = col
                else:
                    chess_row = row
                    chess_col = 7 - col
                
                square_idx = chess.square(chess_col, chess_row)
                piece = chess_board.piece_at(square_idx)
                
                if piece is None:
                    # This square is known to be empty
                    sq_img = squares[row][col]
                    is_light = ((row + col) % 2 == 0)
                    
                    if is_light:
                        empty_light_samples.append(sq_img)
                    else:
                        empty_dark_samples.append(sq_img)
        
        # Update averages
        if empty_light_samples:
            self.empty_light_square = np.mean(empty_light_samples, axis=0).astype(np.uint8)
            print(f"[DEBUG] Updated empty light reference from {len(empty_light_samples)} samples")
            
        if empty_dark_samples:
            self.empty_dark_square = np.mean(empty_dark_samples, axis=0).astype(np.uint8)
            print(f"[DEBUG] Updated empty dark reference from {len(empty_dark_samples)} samples")
            
        self.is_calibrated = True
    
    def _get_center_region(self, square: np.ndarray, margin: float = 0.25) -> np.ndarray:
        """
        Get the center region of a square (avoiding edges).
        
        Args:
            square: Square image
            margin: Fraction of width/height to exclude from edges
            
        Returns:
            Center region of the square
        """
        h, w = square.shape[:2]
        m = int(min(h, w) * margin)
        return square[m:h-m, m:w-m]
    
    def get_occupancy_ratio(self, square: np.ndarray, is_light_square: bool) -> float:
        """
        Get the occupancy ratio (0.0 to 1.0) for a square.
        
        Args:
            square: Image of the square
            is_light_square: Whether this is a light-colored board square
            
        Returns:
            Ratio of pixels that differ significantly from empty square
        """
        if not self.is_calibrated:
            # Fallback: use variance-based score normalized roughly to 0-1
            gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
            center = self._get_center_region(gray)
            variance = np.var(center)
            return min(1.0, variance / 2000.0)
        
        # Compare to calibrated empty square
        reference = self.empty_light_square if is_light_square else self.empty_dark_square
        
        if reference is None:
            return 0.0
        
        # Calculate difference from empty square
        diff = cv2.absdiff(square, reference)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        
        # Focus on center region
        center_diff = self._get_center_region(diff_gray)
        
        # Calculate percentage of pixels that differ significantly
        _, thresh = cv2.threshold(center_diff, 30, 255, cv2.THRESH_BINARY)
        diff_ratio = np.sum(thresh > 0) / thresh.size
        
        return diff_ratio

    def is_square_occupied(self, square: np.ndarray, is_light_square: bool) -> bool:
        """
        Determine if a square has a piece on it.
        
        Args:
            square: Image of the square
            is_light_square: Whether this is a light-colored board square
            
        Returns:
            True if square is occupied
        """
        ratio = self.get_occupancy_ratio(square, is_light_square)
        return bool(ratio > self.occupancy_threshold)
    
    def detect_piece_color(self, square: np.ndarray) -> PieceColor:
        """
        Detect if a piece is white or black.
        
        Args:
            square: Image of an occupied square
            
        Returns:
            PieceColor (WHITE or BLACK)
        """
        center = self._get_center_region(square)
        gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        
        # Find the piece pixels (different from board square)
        # Use adaptive threshold to find piece
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Get average brightness of the center region
        avg_brightness = np.mean(blur)
        
        if avg_brightness > self.light_piece_threshold:
            return PieceColor.WHITE
        else:
            return PieceColor.BLACK
    
    def detect_piece_type(self, square: np.ndarray, color: PieceColor) -> PieceType:
        """
        Detect the type of piece (simplified version).
        
        For accurate piece type detection, we'd need either:
        1. A trained ML model
        2. Template matching with piece images
        
        This simplified version uses size/shape heuristics.
        
        Args:
            square: Image of the square
            color: Known piece color
            
        Returns:
            PieceType (best guess)
        """
        center = self._get_center_region(square)
        _gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
        
        # For now, return PAWN as default
        # TODO: Implement proper piece type detection
        return PieceType.PAWN
    
    def analyze_board(self, board_image: np.ndarray, 
                      white_on_bottom: bool = True) -> Dict[str, Tuple[PieceColor, PieceType]]:
        """
        Analyze the entire board and return piece positions.
        
        Args:
            board_image: Warped board image
            white_on_bottom: Board orientation
            
        Returns:
            Dictionary mapping square names to (color, type) tuples
        """
        squares = split_board_into_squares(board_image)
        pieces: Dict[str, Tuple[PieceColor, PieceType]] = {}
        
        for row in range(8):
            for col in range(8):
                square = squares[row][col]
                is_light_square = (row + col) % 2 == 0
                square_name = square_to_algebraic(row, col, white_on_bottom)
                
                if self.is_square_occupied(square, is_light_square):
                    color = self.detect_piece_color(square)
                    piece_type = self.detect_piece_type(square, color)
                    pieces[square_name] = (color, piece_type)
        
        return pieces
    
    def board_to_fen(self, board_image: np.ndarray, 
                     white_on_bottom: bool = True) -> str:
        """
        Convert board image to FEN position string.
        
        Args:
            board_image: Warped board image
            white_on_bottom: Board orientation
            
        Returns:
            FEN position string (just the piece placement part)
        """
        squares = split_board_into_squares(board_image)
        fen_rows: list[str] = []
        
        for row in range(8):
            fen_row = ""
            empty_count = 0
            
            for col in range(8):
                square = squares[row][col]
                is_light_square = (row + col) % 2 == 0
                
                if self.is_square_occupied(square, is_light_square):
                    # Add empty square count if any
                    if empty_count > 0:
                        fen_row += str(empty_count)
                        empty_count = 0
                    
                    color = self.detect_piece_color(square)
                    piece_type = self.detect_piece_type(square, color)
                    
                    fen_char = PIECE_TO_FEN.get((color, piece_type), '?')
                    fen_row += fen_char
                else:
                    empty_count += 1
            
            # Add remaining empty squares
            if empty_count > 0:
                fen_row += str(empty_count)
            
            fen_rows.append(fen_row)
        
        # FEN is from rank 8 to rank 1
        if white_on_bottom:
            return '/'.join(fen_rows)
        else:
            return '/'.join(reversed(fen_rows))
    
    def get_occupancy_grid(self, board_image: np.ndarray) -> np.ndarray:
        """
        Get a simple 8x8 grid showing which squares are occupied.
        
        Args:
            board_image: Warped board image
            
        Returns:
            8x8 numpy array (1 = occupied, 0 = empty)
        """
        squares = split_board_into_squares(board_image)
        grid = np.zeros((8, 8), dtype=np.uint8)
        
        for row in range(8):
            for col in range(8):
                square = squares[row][col]
                is_light_square = (row + col) % 2 == 0
                
                if self.is_square_occupied(square, is_light_square):
                    grid[row, col] = 1
        
        return grid
    
    def visualize_detection(self, board_image: np.ndarray, 
                           white_on_bottom: bool = True) -> np.ndarray:
        """
        Create a visualization of detected pieces.
        
        Args:
            board_image: Warped board image
            white_on_bottom: Board orientation
            
        Returns:
            Annotated board image
        """
        result = board_image.copy()
        squares = split_board_into_squares(board_image)
        h, w = board_image.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        
        for row in range(8):
            for col in range(8):
                square = squares[row][col]
                is_light_square = (row + col) % 2 == 0
                _square_name = square_to_algebraic(row, col, white_on_bottom)
                
                # Calculate center of square
                cx = col * sq_w + sq_w // 2
                cy = row * sq_h + sq_h // 2
                
                if self.is_square_occupied(square, is_light_square):
                    color = self.detect_piece_color(square)
                    
                    # Draw indicator
                    if color == PieceColor.WHITE:
                        cv2.circle(result, (cx, cy), 15, (255, 255, 255), -1)
                        cv2.circle(result, (cx, cy), 15, (0, 0, 0), 2)
                    else:
                        cv2.circle(result, (cx, cy), 15, (0, 0, 0), -1)
                        cv2.circle(result, (cx, cy), 15, (255, 255, 255), 2)
        
        return result
    
    def visualize_game_state(self, board_image: np.ndarray, 
                             chess_board: chess.Board,
                             white_on_bottom: bool = True) -> np.ndarray:
        """
        Visualize the board based on game state (not visual detection).
        
        This shows what the chess library KNOWS, not what the camera sees.
        Much more reliable than visual detection.
        
        Args:
            board_image: Warped board image
            chess_board: python-chess Board object with current game state
            white_on_bottom: Board orientation
            
        Returns:
            Annotated board image showing actual game state
        """
        result = board_image.copy()
        h, w = board_image.shape[:2]
        sq_h, sq_w = h // 8, w // 8
        
        for row in range(8):
            for col in range(8):
                # Convert visual row/col to chess square
                if white_on_bottom:
                    chess_row = 7 - row
                    chess_col = col
                else:
                    chess_row = row
                    chess_col = 7 - col
                
                square = chess.square(chess_col, chess_row)
                piece = chess_board.piece_at(square)
                
                if piece is not None:
                    # Calculate center of square
                    cx = col * sq_w + sq_w // 2
                    cy = row * sq_h + sq_h // 2
                    
                    # Draw piece indicator
                    if piece.color == chess.WHITE:
                        cv2.circle(result, (cx, cy), 15, (255, 255, 255), -1)
                        cv2.circle(result, (cx, cy), 15, (0, 0, 0), 2)
                    else:
                        cv2.circle(result, (cx, cy), 15, (0, 0, 0), -1)
                        cv2.circle(result, (cx, cy), 15, (255, 255, 255), 2)
                    
                    # Add piece letter
                    piece_char = piece.symbol().upper()
                    text_color = (0, 0, 0) if piece.color == chess.WHITE else (255, 255, 255)
                    cv2.putText(result, piece_char, (cx - 6, cy + 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1)
        
        return result


def test_piece_detection():
    """Test piece detection with live camera feed."""
    from src.camera import Camera
    from src.board_detector import BoardDetector
    
    print("Piece Detection Test")
    print("=" * 40)
    print("Press 'c' to calibrate with starting position")
    print("Press 'e' to calibrate with empty board")
    print("Press 'q' to quit")
    
    board_detector = BoardDetector()
    piece_detector = PieceDetector()
    
    with Camera() as cam:
        if not cam.is_opened():
            print("Failed to open camera")
            return
        
        white_on_bottom = True
        
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                break
            
            # Detect board
            corners = board_detector.find_board_corners(frame)
            
            if corners is not None:
                warped = board_detector.extract_board(frame, corners)
                
                if warped is not None:
                    # Visualize piece detection
                    viz = piece_detector.visualize_detection(warped, white_on_bottom)
                    cv2.imshow("Piece Detection", viz)
                    
                    # Show FEN if calibrated
                    if piece_detector.is_calibrated:
                        fen = piece_detector.board_to_fen(warped, white_on_bottom)
                        print(f"\rFEN: {fen[:50]}...", end="")
            
            # Show camera feed with board outline
            display = board_detector.draw_detected_board(frame, corners)
            status = "Calibrated" if piece_detector.is_calibrated else "Not calibrated (press 'c')"
            cv2.putText(display, status, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Camera Feed", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Calibrate with starting position
                if corners is not None:
                    warped = board_detector.extract_board(frame, corners)
                    if warped is not None:
                        piece_detector.calibrate_from_starting_position(warped, white_on_bottom)
            elif key == ord('e'):
                # Calibrate with empty board
                if corners is not None:
                    warped = board_detector.extract_board(frame, corners)
                    if warped is not None:
                        piece_detector.calibrate_empty_board(warped)
            elif key == ord('f'):
                # Flip board orientation
                white_on_bottom = not white_on_bottom
                print(f"\nBoard flipped: white_on_bottom = {white_on_bottom}")
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_piece_detection()
