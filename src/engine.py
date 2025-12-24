"""
Chess engine module for Chess Vision

Handles communication with Stockfish or other UCI-compatible engines.
"""

import chess
import chess.engine
from typing import Optional, Tuple
from types import TracebackType
import os
import sys
import urllib.request
import zipfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class ChessEngine:
    """Wrapper for UCI chess engine communication."""
    
    STOCKFISH_DOWNLOAD_URL = "https://github.com/official-stockfish/Stockfish/releases/download/sf_17/stockfish-windows-x86-64-avx2.zip"
    
    def __init__(self, engine_path: str = config.STOCKFISH_PATH):
        """
        Initialize chess engine.
        
        Args:
            engine_path: Path to the engine executable
        """
        self.engine_path = engine_path
        self.engine: Optional[chess.engine.SimpleEngine] = None
        self.depth = config.ENGINE_DEPTH
        self.time_limit = config.ENGINE_TIME_LIMIT
        
    def is_available(self) -> bool:
        """Check if the engine executable exists."""
        return os.path.isfile(self.engine_path)
    
    def download_stockfish(self) -> bool:
        """
        Download Stockfish if not present.
        
        Returns:
            True if successful, False otherwise
        """
        if self.is_available():
            print("Stockfish already downloaded")
            return True
        
        print("Downloading Stockfish...")
        
        try:
            # Create stockfish directory
            stockfish_dir = os.path.dirname(self.engine_path)
            if stockfish_dir and not os.path.exists(stockfish_dir):
                os.makedirs(stockfish_dir)
            
            # Download zip file
            zip_path = "stockfish_temp.zip"
            urllib.request.urlretrieve(self.STOCKFISH_DOWNLOAD_URL, zip_path)
            
            print("Extracting...")
            
            # Extract zip
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall("stockfish_temp")
            
            # Find the executable
            for root, _dirs, files in os.walk("stockfish_temp"):
                for file in files:
                    if file.endswith(".exe") and "stockfish" in file.lower():
                        src = os.path.join(root, file)
                        shutil.copy(src, self.engine_path)
                        print(f"Stockfish installed at: {self.engine_path}")
                        break
            
            # Cleanup
            os.remove(zip_path)
            shutil.rmtree("stockfish_temp")
            
            return self.is_available()
            
        except Exception as e:
            print(f"Failed to download Stockfish: {e}")
            print("\nPlease download manually from: https://stockfishchess.org/download/")
            print(f"And place the executable at: {self.engine_path}")
            return False
    
    def start(self) -> bool:
        """
        Start the chess engine.
        
        Returns:
            True if engine started successfully
        """
        if not self.is_available():
            if not self.download_stockfish():
                return False
        
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
            print(f"Engine started: {self.engine.id.get('name', 'Unknown')}")
            return True
        except Exception as e:
            print(f"Failed to start engine: {e}")
            return False
    
    def stop(self) -> None:
        """Stop the chess engine."""
        if self.engine is not None:
            self.engine.quit()
            self.engine = None
            print("Engine stopped")
    
    def get_best_move(self, board: chess.Board, 
                      time_limit: Optional[float] = None,
                      depth: Optional[int] = None) -> Optional[chess.Move]:
        """
        Get the best move for the current position.
        
        Args:
            board: Current board position
            time_limit: Time limit in seconds (overrides default)
            depth: Search depth (overrides default)
            
        Returns:
            Best move, or None if error
        """
        if self.engine is None:
            print("Engine not started")
            return None
        
        try:
            limit = chess.engine.Limit(
                time=time_limit or self.time_limit,
                depth=depth or self.depth
            )
            result = self.engine.play(board, limit)
            return result.move
        except Exception as e:
            print(f"Error getting best move: {e}")
            return None
    
    def analyze(self, board: chess.Board, 
                time_limit: Optional[float] = None) -> Optional[chess.engine.InfoDict]:
        """
        Analyze the current position.
        
        Args:
            board: Current board position
            time_limit: Time limit in seconds
            
        Returns:
            Analysis info dict with score, pv, etc.
        """
        if self.engine is None:
            return None
        
        try:
            limit = chess.engine.Limit(time=time_limit or self.time_limit)
            info = self.engine.analyse(board, limit)
            return info
        except Exception as e:
            print(f"Error analyzing position: {e}")
            return None
    
    def get_evaluation(self, board: chess.Board) -> Tuple[Optional[float], str]:
        """
        Get position evaluation.
        
        Args:
            board: Current board position
            
        Returns:
            Tuple of (score_in_pawns, description)
        """
        info = self.analyze(board, time_limit=0.5)
        
        if info is None:
            return None, "Unable to evaluate"
        
        score = info.get("score")
        if score is None:
            return None, "No score"
        
        # Get score from white's perspective
        pov_score = score.white()
        
        if pov_score.is_mate():
            mate_in = pov_score.mate()
            if mate_in is not None and mate_in > 0:
                return None, f"White mates in {mate_in}"
            elif mate_in is not None:
                return None, f"Black mates in {-mate_in}"
            else:
                return None, "Mate detected"
        else:
            cp = pov_score.score()
            pawns = cp / 100.0 if cp is not None else 0
            
            if abs(pawns) < 0.3:
                desc = "Equal position"
            elif pawns > 0:
                desc = f"White is better (+{pawns:.1f})"
            else:
                desc = f"Black is better ({pawns:.1f})"
            
            return pawns, desc
    
    def set_skill_level(self, level: int) -> None:
        """
        Set engine skill level (0-20, 20 being strongest).
        
        Args:
            level: Skill level (0-20)
        """
        if self.engine is None:
            return
        
        level = max(0, min(20, level))
        
        try:
            self.engine.configure({"Skill Level": level})
            print(f"Engine skill level set to {level}")
        except Exception as e:
            print(f"Failed to set skill level: {e}")
    
    def set_elo(self, elo: int) -> None:
        """
        Limit engine to a specific Elo rating.
        
        Args:
            elo: Target Elo rating (1320-3190)
        """
        if self.engine is None:
            return
        
        elo = max(1320, min(3190, elo))
        
        try:
            self.engine.configure({
                "UCI_LimitStrength": True,
                "UCI_Elo": elo
            })
            print(f"Engine limited to {elo} Elo")
        except Exception as e:
            print(f"Failed to set Elo: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type: Optional[type[BaseException]], 
                 exc_val: Optional[BaseException], 
                 exc_tb: Optional[TracebackType]) -> None:
        """Context manager exit."""
        self.stop()


def test_engine():
    """Test chess engine functionality."""
    print("Chess Engine Test")
    print("=" * 40)
    
    engine = ChessEngine()
    
    if not engine.start():
        print("Failed to start engine")
        return
    
    try:
        board = chess.Board()
        
        print(f"\nStarting position:\n{board}")
        print(f"FEN: {board.fen()}")
        
        # Get best move
        print("\nCalculating best move...")
        move = engine.get_best_move(board)
        print(f"Best move: {move}")
        
        # Get evaluation
        _pawns, desc = engine.get_evaluation(board)
        print(f"Evaluation: {desc}")
        
        # Play a few moves
        print("\n--- Playing a sample game ---")
        for i in range(6):
            move = engine.get_best_move(board, time_limit=0.5)
            if move:
                print(f"Move {i+1}: {move}")
                board.push(move)
            else:
                break
        
        print(f"\nPosition after moves:\n{board}")
        
        # Test skill levels
        print("\n--- Testing skill levels ---")
        engine.set_skill_level(5)
        engine.set_elo(1500)
        
    finally:
        engine.stop()
    
    print("\nEngine test complete!")


if __name__ == "__main__":
    test_engine()
