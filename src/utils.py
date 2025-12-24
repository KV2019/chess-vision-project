"""
Utility functions for Chess Vision
"""

import cv2
import numpy as np
from typing import List, Tuple
import os


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order points in clockwise order: top-left, top-right, bottom-right, bottom-left.
    
    Args:
        pts: Array of 4 points
        
    Returns:
        Ordered points array
    """
    rect = np.zeros((4, 2), dtype=np.float32)
    
    # Sum of coordinates: top-left has smallest sum, bottom-right has largest
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[2] = pts[np.argmax(s)]  # Bottom-right
    
    # Difference of coordinates: top-right has smallest diff, bottom-left has largest
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = pts[np.argmax(diff)]  # Bottom-left
    
    return rect


def perspective_transform(image: np.ndarray, pts: np.ndarray, size: int = 400) -> np.ndarray:
    """
    Apply perspective transform to get a top-down view of the board.
    
    Args:
        image: Input image
        pts: Four corner points of the board
        size: Output square size
        
    Returns:
        Warped square image
    """
    rect = order_points(pts)
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype=np.float32)
    
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (size, size))
    
    return warped


def split_board_into_squares(board_image: np.ndarray) -> List[List[np.ndarray]]:
    """
    Split a board image into 64 individual square images.
    
    Args:
        board_image: Square image of the chessboard (warped)
        
    Returns:
        8x8 list of square images, [row][col] where row 0 is top of image
    """
    squares: List[List[np.ndarray]] = []
    h, w = board_image.shape[:2]
    sq_h, sq_w = h // 8, w // 8
    
    for row in range(8):
        row_squares: List[np.ndarray] = []
        for col in range(8):
            y1, y2 = row * sq_h, (row + 1) * sq_h
            x1, x2 = col * sq_w, (col + 1) * sq_w
            square = board_image[y1:y2, x1:x2]
            row_squares.append(square)
        squares.append(row_squares)
    
    return squares


def square_to_algebraic(row: int, col: int, white_on_bottom: bool = True) -> str:
    """
    Convert row/col indices to algebraic notation.
    
    Args:
        row: Row index (0 = top of image)
        col: Column index (0 = left of image)
        white_on_bottom: If True, a1 is bottom-left; if False, a1 is top-right
        
    Returns:
        Algebraic notation string (e.g., 'e4')
    """
    if white_on_bottom:
        file = chr(ord('a') + col)
        rank = str(8 - row)
    else:
        file = chr(ord('h') - col)
        rank = str(row + 1)
    
    return file + rank


def algebraic_to_square(notation: str, white_on_bottom: bool = True) -> Tuple[int, int]:
    """
    Convert algebraic notation to row/col indices.
    
    Args:
        notation: Algebraic notation string (e.g., 'e4')
        white_on_bottom: If True, a1 is bottom-left; if False, a1 is top-right
        
    Returns:
        Tuple of (row, col) indices
    """
    file, rank = notation[0], notation[1]
    
    if white_on_bottom:
        col = ord(file) - ord('a')
        row = 8 - int(rank)
    else:
        col = ord('h') - ord(file)
        row = int(rank) - 1
    
    return row, col


def draw_board_grid(image: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0), 
                    thickness: int = 1) -> np.ndarray:
    """
    Draw an 8x8 grid overlay on a board image.
    
    Args:
        image: Board image (should be square)
        color: Grid line color (BGR)
        thickness: Line thickness
        
    Returns:
        Image with grid overlay
    """
    result = image.copy()
    h, w = image.shape[:2]
    sq_h, sq_w = h // 8, w // 8
    
    # Draw vertical lines
    for i in range(9):
        x = i * sq_w
        cv2.line(result, (x, 0), (x, h), color, thickness)
    
    # Draw horizontal lines
    for i in range(9):
        y = i * sq_h
        cv2.line(result, (0, y), (w, y), color, thickness)
    
    return result


def annotate_squares(image: np.ndarray, white_on_bottom: bool = True,
                     color: Tuple[int, int, int] = (255, 255, 255),
                     font_scale: float = 0.3) -> np.ndarray:
    """
    Annotate each square with its algebraic notation.
    
    Args:
        image: Board image
        white_on_bottom: Board orientation
        color: Text color (BGR)
        font_scale: Font size
        
    Returns:
        Annotated image
    """
    result = image.copy()
    h, w = image.shape[:2]
    sq_h, sq_w = h // 8, w // 8
    
    for row in range(8):
        for col in range(8):
            notation = square_to_algebraic(row, col, white_on_bottom)
            x = col * sq_w + 5
            y = row * sq_h + 15
            cv2.putText(result, notation, (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 1)
    
    return result


def ensure_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    if path and not os.path.exists(path):
        os.makedirs(path)


def resize_with_aspect(image: np.ndarray, max_size: int = 800) -> np.ndarray:
    """
    Resize image maintaining aspect ratio.
    
    Args:
        image: Input image
        max_size: Maximum dimension
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image
    
    if h > w:
        new_h = max_size
        new_w = int(w * max_size / h)
    else:
        new_w = max_size
        new_h = int(h * max_size / w)
    
    return cv2.resize(image, (new_w, new_h))
