# Chess Vision 🎥♟️

Real-time chessboard recognition system that lets you play online chess using a physical board.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8+-green.svg)

## Features

- 🎥 **Live Camera Detection** - Automatically detects your chessboard from webcam feed
- ♟️ **Piece Recognition** - Identifies pieces and tracks board state in real-time
- 🔊 **Voice Announcements** - Announces opponent's moves out loud
- 🤖 **Engine Integration** - Play against Stockfish with adjustable difficulty
- ⚡ **Optimized for Blitz** - Fast enough for 3|2, 5 min, and 10 min games

## Demo

*Coming soon - add your demo GIF/video here*

## How It Works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Camera    │────▶│ Board Detect │────▶│ Piece Detect│
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Speech    │◀────│ Move Detect  │◀────│ Game Logic  │
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
                                         ┌─────────────┐
                                         │  Stockfish  │
                                         └─────────────┘
```

1. **Camera Capture** - Reads frames from your webcam
2. **Board Detection** - Finds the chessboard and applies perspective transform
3. **Piece Detection** - Identifies which squares are occupied and piece colors
4. **Move Detection** - Compares frames to detect when you make a move
5. **Engine Response** - Stockfish calculates and plays its move
6. **Voice Announcement** - Speaks the engine's move out loud

## Requirements

- Python 3.8+
- Webcam (overhead mount recommended)
- Physical chessboard with distinct piece colors
- Windows 10/11 (for Stockfish auto-download)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/chess-vision.git
   cd chess-vision
   ```

2. **Create virtual environment (recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Stockfish** will be downloaded automatically on first run, or you can:
   - Download from [stockfishchess.org](https://stockfishchess.org/download/)
   - Place in `stockfish/stockfish-windows-x86-64-avx2.exe`

## Usage

### Quick Start

```bash
python main.py
```

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `c` | Calibrate (with pieces in starting position) |
| `m` | Manual board corner selection |
| `r` | Reset game |
| `f` | Flip board orientation |
| `w` | Play as White |
| `b` | Play as Black |
| `+` | Increase engine strength |
| `-` | Decrease engine strength |

### Setup Steps

1. **Position your camera** overhead, looking down at the board
2. **Set up pieces** in the starting position
3. **Run the program** - `python main.py`
4. **Wait for board detection** (green outline appears)
5. **Press 'c'** to calibrate
6. **Start playing!** Make your move on the physical board

### Tips for Best Results

- Use good, consistent lighting
- Mount camera directly overhead if possible
- Use a board with good contrast between light/dark squares
- Ensure pieces have distinct colors (light vs dark)
- Avoid shadows falling on the board

## Configuration

Edit `config.py` to customize:

```python
# Camera settings
CAMERA_INDEX = 0          # Try 1, 2 if wrong camera selected
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# Engine settings
ENGINE_DEPTH = 10         # Search depth
ENGINE_TIME_LIMIT = 1.0   # Seconds per move

# Detection settings
OCCUPANCY_THRESHOLD = 0.15  # Sensitivity for piece detection
MOVE_STABILITY_FRAMES = 3   # Frames before accepting a move
```

## Project Structure

```
chess-vision/
├── src/
│   ├── camera.py          # Webcam capture
│   ├── board_detector.py  # Chessboard detection
│   ├── piece_detector.py  # Piece identification
│   ├── move_detector.py   # Move tracking
│   ├── engine.py          # Stockfish integration
│   ├── speech.py          # Text-to-speech
│   ├── game.py            # Main game loop
│   └── utils.py           # Helper functions
├── config.py              # Configuration
├── main.py                # Entry point
├── requirements.txt
└── README.md
```

## Testing Individual Components

```bash
# Test camera
python -m src.camera

# Test board detection
python -m src.board_detector

# Test piece detection
python -m src.piece_detector

# Test move detection
python -m src.move_detector

# Test engine
python -m src.engine

# Test speech
python -m src.speech
```

## Troubleshooting

### Board not detected
- Ensure good lighting
- Try manual selection with 'm' key
- Adjust `CANNY_LOW` and `CANNY_HIGH` in config.py

### Wrong camera selected
- Change `CAMERA_INDEX` in config.py (try 0, 1, 2)
- Run `python -m src.camera` to list available cameras

### Pieces not recognized correctly
- Re-calibrate with 'c' key
- Ensure pieces are in exact starting position during calibration
- Adjust `OCCUPANCY_THRESHOLD` in config.py

### Engine not working
- Stockfish will auto-download on first run
- If it fails, download manually from stockfishchess.org
- Check `STOCKFISH_PATH` in config.py

### Speech not working
- pyttsx3 uses system TTS - ensure it's enabled in Windows settings
- Try running speech test: `python -m src.speech`

## Roadmap

- [ ] Chess.com integration (browser automation)
- [ ] Lichess API support
- [ ] Improved piece type detection (ML-based)
- [ ] Support for chess clocks
- [ ] Game recording/PGN export
- [ ] Mobile app companion

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Stockfish](https://stockfishchess.org/) - The chess engine
- [python-chess](https://python-chess.readthedocs.io/) - Chess library
- [OpenCV](https://opencv.org/) - Computer vision
- [pyttsx3](https://pyttsx3.readthedocs.io/) - Text-to-speech
