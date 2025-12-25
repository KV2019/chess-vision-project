"""
Text-to-speech module for Chess Vision

Announces moves and game events out loud.
"""

# pyttsx3 has no type stubs, so we need type: ignore for its imports
import pyttsx3  # type: ignore[import-untyped]
import threading
import queue
from typing import Optional, Any
from types import TracebackType
import chess
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class SpeechEngine:
    """Text-to-speech engine for announcing moves."""
    
    def __init__(self, rate: int = config.TTS_RATE, volume: float = config.TTS_VOLUME):
        """
        Initialize speech engine.
        
        Args:
            rate: Speech rate (words per minute)
            volume: Volume (0.0 to 1.0)
        """
        self.rate = rate
        self.volume = volume
        self._engine: Any = None  # pyttsx3.Engine - untyped library
        self.speech_queue: queue.Queue[Optional[str]] = queue.Queue()
        self.speech_thread: Optional[threading.Thread] = None
        self.running = False
        
    def start(self) -> bool:
        """
        Start the speech engine.
        
        Returns:
            True if started successfully
        """
        try:
            self._engine = pyttsx3.init()  # type: ignore[no-untyped-call]
            self._engine.setProperty('rate', self.rate)  # type: ignore[union-attr]
            self._engine.setProperty('volume', self.volume)  # type: ignore[union-attr]
            
            # List available voices
            voices: Any = self._engine.getProperty('voices')  # type: ignore[union-attr]
            if voices is not None:
                try:
                    voice_count = len(voices)  # type: ignore[arg-type]
                    print(f"Available voices: {voice_count}")
                except TypeError:
                    print("Voices available")
            
            # Start background thread for non-blocking speech
            self.running = True
            self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
            self.speech_thread.start()
            
            # Test speech
            self.speak("Chess Vision ready")
            
            print("Speech engine started")
            return True
            
        except Exception as e:
            print(f"Failed to start speech engine: {e}")
            return False
    
    def stop(self) -> None:
        """Stop the speech engine."""
        self.running = False
        if self.speech_thread is not None:
            self.speech_queue.put(None)  # Signal to stop
            self.speech_thread.join(timeout=2)
        
        if self._engine is not None:
            self._engine.stop()  # type: ignore[union-attr]
            self._engine = None
        
        print("Speech engine stopped")
    
    def _speech_worker(self) -> None:
        """Background worker thread for speech."""
        while self.running:
            try:
                text = self.speech_queue.get(timeout=0.5)
                if text is None:  # Stop signal
                    break
                if self._engine is not None:
                    print(f"[SPEECH] Saying: {text}")
                    self._engine.say(text)  # type: ignore[union-attr]
                    self._engine.runAndWait()  # type: ignore[union-attr]
                    print(f"[SPEECH] Done")
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Speech error: {e}")
    
    def _speak_in_thread(self, text: str) -> None:
        """Actually speak in a separate thread using subprocess for reliability."""
        try:
            import subprocess
            # Use PowerShell to speak - more reliable with OpenCV running
            ps_cmd = f'Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate = 2; $s.Speak("{text}")'
            subprocess.run(
                ["powershell", "-Command", ps_cmd],
                capture_output=True,
                timeout=10
            )
            print(f"[SPEECH] Done: {text}")
        except Exception as e:
            print(f"Speech error: {e}")
    
    def speak(self, text: str, blocking: bool = False) -> None:
        """
        Speak the given text.
        
        Args:
            text: Text to speak
            blocking: If True, wait for speech to complete
        """
        print(f"[SPEECH] Saying: {text}")
        # Run speech in background thread to avoid blocking OpenCV
        thread = threading.Thread(target=self._speak_in_thread, args=(text,), daemon=True)
        thread.start()
        if blocking:
            thread.join()
    
    def speak_move(self, move: chess.Move, board_before_move: chess.Board) -> None:
        """
        Announce a chess move.
        
        Args:
            move: The move to announce
            board_before_move: Board state before the move
        """
        text = self.move_to_speech(move, board_before_move)
        self.speak(text)
    
    def move_to_speech(self, move: chess.Move, board: chess.Board) -> str:
        """
        Convert a move to speech-friendly text.
        
        Args:
            move: The chess move
            board: Board state before the move
            
        Returns:
            Speech-friendly description
        """
        piece = board.piece_at(move.from_square)
        is_capture = board.is_capture(move)
        
        piece_names = {
            chess.PAWN: "pawn",
            chess.KNIGHT: "knight",
            chess.BISHOP: "bishop",
            chess.ROOK: "rook",
            chess.QUEEN: "queen",
            chess.KING: "king"
        }
        
        piece_name = piece_names.get(piece.piece_type, "piece") if piece else "piece"
        
        # Convert square names to speech-friendly format
        to_sq = self._square_to_speech(chess.square_name(move.to_square))
        
        # Check for castling
        if board.is_castling(move):
            if chess.square_file(move.to_square) > chess.square_file(move.from_square):
                return "Castles kingside"
            else:
                return "Castles queenside"
        
        # Build speech text
        if piece is not None and piece.piece_type == chess.PAWN:
            if is_capture:
                from_file = chess.FILE_NAMES[chess.square_file(move.from_square)]
                text = f"{from_file} takes {to_sq}"
            else:
                text = to_sq
        else:
            if is_capture:
                text = f"{piece_name} takes {to_sq}"
            else:
                text = f"{piece_name} {to_sq}"
        
        # Add promotion
        if move.promotion:
            promo_names = {
                chess.QUEEN: "queen",
                chess.ROOK: "rook",
                chess.BISHOP: "bishop",
                chess.KNIGHT: "knight"
            }
            text += f" promotes to {promo_names.get(move.promotion, 'queen')}"
        
        # Check for check/checkmate
        board_after = board.copy()
        board_after.push(move)
        
        if board_after.is_checkmate():
            text += ". Checkmate!"
        elif board_after.is_check():
            text += ". Check"
        
        return text
    
    def _square_to_speech(self, square: str) -> str:
        """
        Convert algebraic notation to speech-friendly format.
        
        Args:
            square: Square in algebraic notation (e.g., 'e4')
            
        Returns:
            Speech-friendly version (e.g., 'e 4')
        """
        # Spell out the file letter, then the rank
        file_letter = square[0]
        rank = square[1]
        return f"{file_letter} {rank}"
    
    def announce_game_start(self, player_color: str) -> None:
        """Announce game start."""
        self.speak(f"Game started. You are playing {player_color}")
    
    def announce_game_over(self, result: str) -> None:
        """Announce game over."""
        self.speak(f"Game over. {result}")
    
    def announce_your_turn(self) -> None:
        """Announce it's the player's turn."""
        self.speak("Your turn")
    
    def announce_waiting(self) -> None:
        """Announce waiting for opponent."""
        self.speak("Waiting for opponent's move")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type: Optional[type[BaseException]], 
                 exc_val: Optional[BaseException], 
                 exc_tb: Optional[TracebackType]) -> None:
        """Context manager exit."""
        self.stop()


def test_speech():
    """Test text-to-speech functionality."""
    print("Text-to-Speech Test")
    print("=" * 40)
    
    with SpeechEngine() as speech:
        # Test basic speech
        print("\nTesting basic speech...")
        speech.speak("Hello! Chess Vision is ready.", blocking=True)
        
        # Test move announcements
        print("\nTesting move announcements...")
        board = chess.Board()
        
        # e4
        move1 = chess.Move.from_uci("e2e4")
        speech.speak_move(move1, board)
        board.push(move1)
        
        import time
        time.sleep(2)
        
        # e5
        move2 = chess.Move.from_uci("e7e5")
        speech.speak_move(move2, board)
        board.push(move2)
        
        time.sleep(2)
        
        # Nf3
        move3 = chess.Move.from_uci("g1f3")
        speech.speak_move(move3, board)
        board.push(move3)
        
        time.sleep(2)
        
        # Test castling announcement
        print("\nTesting castling...")
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        castle_move = chess.Move.from_uci("e1g1")
        speech.speak_move(castle_move, board)
        
        time.sleep(3)
        
        print("\nSpeech test complete!")


if __name__ == "__main__":
    test_speech()
