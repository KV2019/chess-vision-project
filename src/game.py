"""
Main game loop for Chess Vision

Ties all components together for the complete chess playing experience.
"""

import cv2
import numpy as np
import chess
from enum import Enum
from typing import Tuple
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.camera import Camera
from src.board_detector import BoardDetector, ManualBoardSelector
from src.piece_detector import PieceDetector
from src.move_detector import MoveDetector
from src.engine import ChessEngine
from src.speech import SpeechEngine


class GameState(Enum):
    """Game state machine states."""
    SETUP = 1           # Initial setup, finding board
    CALIBRATION = 2     # Calibrating piece detection
    WAITING_PLAYER = 3  # Waiting for player's move
    WAITING_ENGINE = 4  # Waiting for engine's move
    GAME_OVER = 5       # Game has ended


class ChessVisionGame:
    """Main game controller for Chess Vision."""
    
    def __init__(self):
        """Initialize game components."""
        self.camera = Camera()
        self.board_detector = BoardDetector()
        self.piece_detector = PieceDetector()
        self.move_detector = MoveDetector(self.piece_detector)
        self.engine = ChessEngine()
        self.speech = SpeechEngine()
        
        self.state = GameState.SETUP
        self.player_color = chess.WHITE  # Player's color
        self.white_on_bottom = True      # Board orientation
        self.manual_corners = None       # For manual board selection
        
        # Engine settings
        self.engine_elo = 1500  # Default engine strength
        
    def start(self) -> bool:
        """
        Start all game components.
        
        Returns:
            True if all components started successfully
        """
        print("=" * 50)
        print("  CHESS VISION - Starting...")
        print("=" * 50)
        
        # Start camera
        if not self.camera.open():
            print("ERROR: Failed to open camera")
            return False
        
        # Start engine
        if not self.engine.start():
            print("WARNING: Failed to start engine")
            # Continue anyway - might be downloadeding
        else:
            self.engine.set_elo(self.engine_elo)
        
        # Start speech
        if not self.speech.start():
            print("WARNING: Speech engine failed, will print instead")
        
        print("\nAll systems ready!")
        return True
    
    def stop(self) -> None:
        """Stop all game components."""
        self.camera.release()
        self.engine.stop()
        self.speech.stop()
        cv2.destroyAllWindows()
        print("\nChess Vision stopped")
    
    def run(self) -> None:
        """Main game loop."""
        if not self.start():
            return
        
        try:
            self._print_controls()
            
            while True:
                ret, frame = self.camera.read()
                if not ret or frame is None:
                    print("Camera error")
                    break
                
                # Process frame based on current state
                display_frame = self._process_frame(frame)
                
                # Show camera feed
                cv2.imshow("Chess Vision", display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(key, frame):
                    break
                    
        finally:
            self.stop()
    
    def _print_controls(self) -> None:
        """Print control instructions."""
        print("\n" + "=" * 50)
        print("  CONTROLS")
        print("=" * 50)
        print("  q     - Quit")
        print("  c     - Calibrate (set up starting position first!)")
        print("  m     - Manual board selection")
        print("  r     - Reset game")
        print("  f     - Flip board orientation")
        print("  w     - Play as White")
        print("  b     - Play as Black")
        print("  +/-   - Adjust engine strength")
        print("=" * 50 + "\n")
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a camera frame based on current state."""
        display = frame.copy()
        
        # Try to detect board
        if self.manual_corners is not None:
            corners = self.manual_corners
        else:
            corners = self.board_detector.find_board_corners(frame)
        
        # Draw board detection
        if corners is not None:
            display = self.board_detector.draw_detected_board(display, corners)
            warped = self.board_detector.extract_board(frame, corners)
            
            if warped is not None:
                self._process_game_state(warped, display)
        else:
            self._draw_status(display, "Board not found - Press 'm' for manual", (0, 0, 255))
        
        # Draw state and info
        self._draw_info(display)
        
        return display
    
    def _process_game_state(self, board_image: np.ndarray, display: np.ndarray) -> None:
        """Process game logic based on current state."""
        
        if self.state == GameState.SETUP:
            self._draw_status(display, "Press 'c' to calibrate with starting position", (0, 255, 255))
            
        elif self.state == GameState.CALIBRATION:
            self._draw_status(display, "Calibrating...", (0, 255, 255))
            
        elif self.state == GameState.WAITING_PLAYER:
            # Detect player's move
            move = self.move_detector.detect_move(board_image)
            
            if move is not None:
                print(f"\nYour move: {move.uci()}")
                
                # Check for game over
                if self.move_detector.is_game_over():
                    self._handle_game_over()
                else:
                    # Get engine's response
                    self.state = GameState.WAITING_ENGINE
                    self._get_engine_move()
            
            # Visualize detection
            viz = self.piece_detector.visualize_detection(board_image, self.white_on_bottom)
            cv2.imshow("Board", viz)
            self._draw_status(display, "Your turn - make a move", (0, 255, 0))
            
        elif self.state == GameState.WAITING_ENGINE:
            self._draw_status(display, "Engine thinking...", (0, 255, 255))
            
        elif self.state == GameState.GAME_OVER:
            result = self.move_detector.get_game_result()
            self._draw_status(display, f"Game Over: {result}", (0, 0, 255))
    
    def _get_engine_move(self) -> None:
        """Get and announce the engine's move."""
        board = self.move_detector.chess_board.copy()
        
        print("Engine thinking...")
        move = self.engine.get_best_move(board)
        
        if move is not None:
            # Announce the move
            self.speech.speak_move(move, board)
            
            # Apply to internal board
            self.move_detector.apply_opponent_move(move)
            
            print(f"Engine plays: {move.uci()}")
            print(f"Position: {self.move_detector.get_board_fen()}")
            
            # Check for game over
            if self.move_detector.is_game_over():
                self._handle_game_over()
            else:
                self.state = GameState.WAITING_PLAYER
        else:
            print("Engine failed to find a move")
            self.state = GameState.WAITING_PLAYER
    
    def _handle_game_over(self) -> None:
        """Handle end of game."""
        result = self.move_detector.get_game_result()
        print(f"\n{'=' * 40}")
        print(f"  GAME OVER: {result}")
        print(f"{'=' * 40}\n")
        
        self.speech.announce_game_over(result)
        self.state = GameState.GAME_OVER
    
    def _draw_status(self, frame: np.ndarray, text: str, color: Tuple[int, int, int]) -> None:
        """Draw status text on frame."""
        cv2.putText(frame, text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    def _draw_info(self, frame: np.ndarray) -> None:
        """Draw game info on frame."""
        h = frame.shape[0]
        
        # Turn indicator
        if self.piece_detector.is_calibrated:
            turn = "White" if self.move_detector.is_white_turn() else "Black"
            player = "You" if self.move_detector.is_white_turn() == (self.player_color == chess.WHITE) else "Engine"
            cv2.putText(frame, f"Turn: {turn} ({player})", (10, h - 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Engine strength
        cv2.putText(frame, f"Engine: {self.engine_elo} Elo", (10, h - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Board orientation
        orientation = "White" if self.white_on_bottom else "Black"
        cv2.putText(frame, f"Bottom: {orientation}", (10, h - 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def _handle_key(self, key: int, frame: np.ndarray) -> bool:
        """
        Handle keyboard input.
        
        Returns:
            False if should quit, True otherwise
        """
        if key == ord('q'):
            return False
        
        elif key == ord('c'):
            # Calibrate
            self._calibrate(frame)
        
        elif key == ord('m'):
            # Manual board selection
            self._manual_select(frame)
        
        elif key == ord('r'):
            # Reset game
            self._reset_game()
        
        elif key == ord('f'):
            # Flip board
            self.white_on_bottom = not self.white_on_bottom
            self.move_detector.set_orientation(self.white_on_bottom)
            print(f"Board flipped: {'White' if self.white_on_bottom else 'Black'} on bottom")
        
        elif key == ord('w'):
            # Play as white
            self.player_color = chess.WHITE
            print("You are playing White")
            self.speech.speak("You are playing white")
        
        elif key == ord('b'):
            # Play as black
            self.player_color = chess.BLACK
            print("You are playing Black")
            self.speech.speak("You are playing black")
            # If game is active, get engine move
            if self.state == GameState.WAITING_PLAYER and self.move_detector.is_white_turn():
                self.state = GameState.WAITING_ENGINE
                self._get_engine_move()
        
        elif key == ord('+') or key == ord('='):
            # Increase engine strength
            self.engine_elo = min(3000, self.engine_elo + 100)
            self.engine.set_elo(self.engine_elo)
            print(f"Engine strength: {self.engine_elo} Elo")
        
        elif key == ord('-'):
            # Decrease engine strength
            self.engine_elo = max(800, self.engine_elo - 100)
            self.engine.set_elo(self.engine_elo)
            print(f"Engine strength: {self.engine_elo} Elo")
        
        return True
    
    def _calibrate(self, frame: np.ndarray) -> None:
        """Calibrate piece detection."""
        print("\nCalibrating...")
        
        if self.manual_corners is not None:
            corners = self.manual_corners
        else:
            corners = self.board_detector.find_board_corners(frame)
        
        if corners is None:
            print("ERROR: No board detected. Please use manual selection (press 'm')")
            self.speech.speak("Board not detected")
            return
        
        warped = self.board_detector.extract_board(frame, corners)
        
        if warped is not None:
            self.piece_detector.calibrate_from_starting_position(warped, self.white_on_bottom)
            self.move_detector.update_baseline(warped)
            
            self.state = GameState.WAITING_PLAYER
            
            color_name = "white" if self.player_color == chess.WHITE else "black"
            self.speech.announce_game_start(color_name)
            
            print("\nCalibration complete! Game started.")
            print(f"You are playing: {color_name}")
            
            # If playing black, get engine's first move
            if self.player_color == chess.BLACK:
                self.state = GameState.WAITING_ENGINE
                self._get_engine_move()
    
    def _manual_select(self, frame: np.ndarray) -> None:
        """Manually select board corners."""
        selector = ManualBoardSelector()
        self.manual_corners = selector.select_corners(frame)
        
        if self.manual_corners is not None:
            print("Manual corners set")
    
    def _reset_game(self) -> None:
        """Reset the game."""
        self.move_detector.reset()
        self.state = GameState.SETUP
        self.piece_detector.is_calibrated = False
        print("\nGame reset. Press 'c' to calibrate with starting position.")
        self.speech.speak("Game reset")


def main():
    """Entry point for Chess Vision."""
    print("\n")
    print("╔═══════════════════════════════════════════════════╗")
    print("║           CHESS VISION v0.1.0                     ║")
    print("║   Play chess on a physical board vs computer      ║")
    print("╚═══════════════════════════════════════════════════╝")
    print("\n")
    
    game = ChessVisionGame()
    game.run()


if __name__ == "__main__":
    main()
