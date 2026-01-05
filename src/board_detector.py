"""
Board detection module for Chess Vision

Detects and extracts the chessboard from camera frames.
Supports Manual and Automatic (Scan & Lock) modes.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Any
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import order_points, perspective_transform, draw_board_grid

class BoardDetector:
    """Detects and extracts chessboard from images with stabilization."""
    
    CONFIG_FILE = "board_config.json"
    CORNERS_FILE = "board_corners.json"
    
    def __init__(self) -> None:
        """Initialize board detector."""
        self.board_size = 400  # Output warped board size
        self.locked_corners: Optional[np.ndarray] = self._load_corners()
        
        # Settings
        self.margin_percentage = 0.0 # 0.0 to 0.2 (0% to 20% shrink)
        self._load_config()
        
        # Stabilization variables
        self.detection_buffer: List[np.ndarray] = []
        self.buffer_size = 30  # Number of frames to accumulate
        self.is_scanning = False
        
    def _load_config(self) -> None:
        """Load persistent settings."""
        try:
            if Path(self.CONFIG_FILE).exists():
                with open(self.CONFIG_FILE, 'r') as f:
                    data = json.load(f)
                    self.margin_percentage = data.get('margin_percentage', 0.0)
                    print(f"Loaded config: Margin={self.margin_percentage:.1%}")
        except Exception as e:
            print(f"Error loading config: {e}")

    def save_config(self) -> None:
        """Save persistent settings."""
        try:
            data = {'margin_percentage': self.margin_percentage}
            with open(self.CONFIG_FILE, 'w') as f:
                json.dump(data, f)
            print(f"Saved config: Margin={self.margin_percentage:.1%}")
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def set_margin(self, change: float) -> None:
        """Adjust margin and save. Does NOT unlock corners."""
        self.margin_percentage = max(0.0, min(0.3, self.margin_percentage + change))
        # Don't clear locked_corners - just save the new margin
        self.save_config()

    def _load_corners(self) -> Optional[np.ndarray]:
        """Load saved corners from file."""
        try:
            if Path(self.CORNERS_FILE).exists():
                with open(self.CORNERS_FILE, 'r') as f:
                    data = json.load(f)
                    corners = np.array(data['corners'], dtype=np.float32)
                    print(f"Loaded saved board corners from {self.CORNERS_FILE}")
                    return corners
        except Exception as e:
            print(f"Could not load corners: {e}")
        return None
    
    def save_corners(self, corners: np.ndarray) -> bool:
        """Save corners to file for next time."""
        try:
            data = {'corners': corners.tolist()}
            with open(self.CORNERS_FILE, 'w') as f:
                json.dump(data, f)
            print(f"Saved board corners to {self.CORNERS_FILE}")
            return True
        except Exception as e:
            print(f"Could not save corners: {e}")
            return False
            
    def start_scan(self):
        """Start the scanning process (only if not using saved corners)."""
        if self.locked_corners is not None:
            print("Board already locked from saved corners. Press 'r' to reset if needed.")
            return
        self.is_scanning = True
        self.detection_buffer = []
        print("Starting board scan...")

    def get_locked_corners(self) -> Optional[np.ndarray]:
        """Get the currently locked corners."""
        return self.locked_corners

    def process_frame(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], str]:
        """
        Process a frame for board detection.
        
        Returns:
            Tuple (corners, status_message)
        """
        # If already locked, just return those
        if self.locked_corners is not None:
            return self.locked_corners, "Locked"

        if not self.is_scanning:
            return None, "Idle"

        # Detect in current frame
        corners = self._find_playing_area(frame)
        
        if corners is not None:
            self.detection_buffer.append(corners)
            
        progress = len(self.detection_buffer)
        
        if progress >= self.buffer_size:
            # We have enough samples, try to lock
            self._lock_corners()
            self.is_scanning = False
            if self.locked_corners is not None:
                return self.locked_corners, "Locked!"
            else:
                return None, "Scan Failed - Retry?"
        
        return corners, f"Scanning {progress}/{self.buffer_size}"

    def _lock_corners(self):
        """Calculate median corners from buffer to lock position."""
        if not self.detection_buffer:
            print("Scan failed: No boards detected")
            return

        # Convert list to array: [N, 4, 2]
        all_corners = np.array(self.detection_buffer)
        
        # Calculate median of each corner point to reject outliers
        median_corners = np.median(all_corners, axis=0).astype(np.float32)
        
        # Basic sanity check
        if self._is_valid_board_shape(median_corners):
            self.locked_corners = median_corners
            self.save_corners(self.locked_corners)
            print("Board position LOCKED.")
        else:
            print("Scan failed: Inconsistent detection")

    def force_rescan(self):
        """Force a rescan by clearing locked corners."""
        self.locked_corners = None
        self.is_scanning = True
        self.detection_buffer = []
        print("Forcing board rescan...")
        
    def detect_now(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """One-shot detection (bypassing lock/scan logic)."""
        return self._find_playing_area(frame)

    def _find_playing_area(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Find the exact 8x8 playing area.
        Prioritizes internal checkerboard corners, falls back to contour.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Method 1: Pattern Detection (Most Accurate for Playing Area)
        # Look for 7x7 internal corners
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
        ret, corners = cv2.findChessboardCorners(gray, (7, 7), flags=flags)
        
        if ret and corners is not None:
            return self._extract_outer_corners_from_pattern(corners)
            
        # Method 2: Contour Detection (Fallback)
        # Blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Try Canny
        edges = cv2.Canny(blurred, config.CANNY_LOW, config.CANNY_HIGH)
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)
        
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort by area
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        
        image_area = frame.shape[0] * frame.shape[1]
        
        for contour in contours:
            if cv2.contourArea(contour) < (image_area * config.MIN_BOARD_AREA_RATIO):
                continue
                
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            
            if len(approx) == 4:
                # We found a quad. This is likely the outer board.
                corners = approx.reshape(4, 2).astype(np.float32)
                
                # Apply margin shrinking (USER REQUESTED FEATURE)
                if self.margin_percentage > 0:
                    corners = self._apply_margin(corners, self.margin_percentage)
                
                return corners

        return None

    def _apply_margin(self, corners: np.ndarray, margin: float) -> np.ndarray:
        """
        Shrink the board header towards the center by a percentage.
        
        Args:
           corners: 4 points (TL, TR, BR, BL order not guaranteed yet)
           margin: percentage to shrink (e.g. 0.05 for 5%)
        """
        # Finds center
        center = np.mean(corners, axis=0)
        
        # Vectors from center to corners
        vectors = corners - center
        
        # Shrink vectors (1.0 - margin)
        # If margin is 0.1 (10%), we want 90% of distance
        shrunk_vectors = vectors * (1.0 - margin)
        
        return center + shrunk_vectors

    def _extract_outer_corners_from_pattern(self, pattern_corners: np.ndarray) -> np.ndarray:
        """
        Extrapolate the 4 outer corners of the board from the 7x7 internal grid.
        """
        corners_reshaped = pattern_corners.reshape(-1, 2)
        
        # Requires identifying top-left (0), top-right (6), bottom-left (42), bottom-right (48)
        # of the 7x7 grid
        tl_inner = corners_reshaped[0]
        tr_inner = corners_reshaped[6]
        bl_inner = corners_reshaped[42]
        br_inner = corners_reshaped[48]
        
        # Calculate average square width/height based on the grid
        # 6 squares distance between the outer internal corners
        width = np.linalg.norm(tr_inner - tl_inner)
        height = np.linalg.norm(bl_inner - tl_inner)
        
        sq_w = width / 6.0
        sq_h = height / 6.0
        
        # Extrapolate 1 square outward diagonally
        # We use vectors to be robust against rotation
        
        # Top-Left
        v_right = (tr_inner - tl_inner) / 6.0
        v_down = (bl_inner - tl_inner) / 6.0
        
        tl_outer = tl_inner - v_right - v_down
        tr_outer = tr_inner + v_right - v_down
        bl_outer = bl_inner - v_right + v_down
        br_outer = br_inner + v_right + v_down
        
        return np.array([tl_outer, tr_outer, br_outer, bl_outer], dtype=np.float32)

    def _is_valid_board_shape(self, corners: np.ndarray) -> bool:
        """Check if shape is roughly square."""
        ordered = order_points(corners)
        sides = []
        for i in range(4):
            length = np.linalg.norm(ordered[i] - ordered[(i+1)%4])
            sides.append(length)
        
        min_s, max_s = min(sides), max(sides)
        if min_s == 0: return False
        return (max_s / min_s) < 1.5

    def extract_board(self, frame: np.ndarray, 
                      corners: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Extract and warp the board."""
        if corners is None:
            corners = self.locked_corners
            
        if corners is None:
            return None
            
        return perspective_transform(frame, corners, self.board_size)
    
    def draw_detected_board(self, frame: np.ndarray, 
                            corners: Optional[np.ndarray] = None) -> np.ndarray:
        """Draw board outline."""
        result = frame.copy()
        target = corners if corners is not None else self.locked_corners
        
        if target is None:
            return result
            
        pts = target.reshape((-1, 1, 2)).astype(np.int32)
        color = (0, 255, 0) if self.locked_corners is not None else (0, 255, 255) # Green if locked, Yellow if scanning
        
        cv2.polylines(result, [pts], True, color, 2)
        for i, c in enumerate(target):
            cv2.circle(result, (int(c[0]), int(c[1])), 5, (0,0,255), -1)
            
        return result

class ManualBoardSelector:
    """Allows user to manual select board corners."""
    
    def __init__(self) -> None:
        self.corners: List[Tuple[int, int]] = []
        
    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(self.corners) < 4:
            self.corners.append((x, y))

    def select_corners(self, frame: np.ndarray) -> Optional[np.ndarray]:
        self.corners = []
        name = "Select 4 Corners (TL->TR->BR->BL)"
        cv2.namedWindow(name)
        cv2.setMouseCallback(name, self._mouse_callback)
        
        print("Manual Selection: Click 4 corners.")
        
        while True:
            disp = frame.copy()
            for c in self.corners:
                cv2.circle(disp, c, 5, (0,0,255), -1)
            
            if len(self.corners) == 4:
                cv2.polylines(disp, [np.array(self.corners)], True, (0,255,0), 2)
                cv2.putText(disp, "Press SPACE to Confirm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            
            cv2.imshow(name, disp)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '): # Space
                if len(self.corners) == 4:
                    cv2.destroyWindow(name)
                    return np.array(self.corners, dtype=np.float32)
            elif key == ord('q'):
                cv2.destroyWindow(name)
                return None
            elif key == ord('r'):
                self.corners = []
