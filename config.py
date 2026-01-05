"""
Chess Vision Configuration
"""

# =============================================================================
# CAMERA SETTINGS
# =============================================================================
CAMERA_INDEX = 0  # Change if CAM 313 is not the default camera (try 1, 2, etc.)
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# =============================================================================
# BOARD DETECTION SETTINGS
# =============================================================================
# Adaptive threshold parameters for board detection
ADAPTIVE_THRESH_BLOCK_SIZE = 11
ADAPTIVE_THRESH_C = 2

# Canny edge detection parameters
CANNY_LOW = 50
CANNY_HIGH = 150

# Minimum area for chessboard contour (as fraction of image area)
MIN_BOARD_AREA_RATIO = 0.1

# =============================================================================
# PIECE DETECTION SETTINGS
# =============================================================================
# Color thresholds for your wooden pieces (HSV format)
# Light pieces (lighter brown wood)
LIGHT_PIECE_HSV_LOW = (10, 30, 120)
LIGHT_PIECE_HSV_HIGH = (30, 150, 255)

# Dark pieces (darker brown wood)
DARK_PIECE_HSV_LOW = (5, 50, 30)
DARK_PIECE_HSV_HIGH = (20, 200, 120)

# Square occupancy threshold (how much of square must be different to count as occupied)
OCCUPANCY_THRESHOLD = 0.25

# =============================================================================
# MOTION-BASED DETECTION SETTINGS (v2)
# =============================================================================
# Frame difference threshold - how much pixel change counts as "different"
FRAME_DIFF_THRESHOLD = 25  # 0-255, higher = less sensitive

# Square change threshold - what % of pixels in a square must change
SQUARE_CHANGE_PERCENT = 0.15  # 15% of pixels must differ (increased for robustness)

# =============================================================================
# CHESS ENGINE SETTINGS
# =============================================================================
STOCKFISH_PATH = "stockfish/stockfish-windows-x86-64-avx2.exe"
ENGINE_DEPTH = 10  # Search depth (higher = stronger but slower)
ENGINE_TIME_LIMIT = 1.0  # Seconds per move

# =============================================================================
# TEXT-TO-SPEECH SETTINGS
# =============================================================================
TTS_RATE = 175  # Words per minute
TTS_VOLUME = 1.0  # 0.0 to 1.0

# =============================================================================
# GAME SETTINGS
# =============================================================================
# Delay between frame captures (seconds)
FRAME_DELAY = 0.05

# Number of consecutive frames a move must be stable before accepting
MOVE_STABILITY_FRAMES = 3  # Frames a move must be stable for (increased from 2)
POST_MOVE_COOLDOWN = 15    # Frames to wait after a move (approx 0.5s)

# =============================================================================
# DEBUG SETTINGS
# =============================================================================
DEBUG_MODE = True  # Show debug windows with detected board/pieces
SAVE_DEBUG_IMAGES = False  # Save images for troubleshooting
DEBUG_IMAGE_PATH = "debug/"
