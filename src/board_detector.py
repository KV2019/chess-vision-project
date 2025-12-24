"""
Board detection module for Chess Vision

Detects and extracts the chessboard from camera frames.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Any
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.utils import order_points, perspective_transform, draw_board_grid


class BoardDetector:
    """Detects and extracts chessboard from images."""
    
    def __init__(self) -> None:
        """Initialize board detector."""
        self.last_corners: Optional[np.ndarray] = None
        self.board_size = 400  # Output warped board size
        
    def find_board_corners(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Find the four corners of the chessboard in the frame.
        
        Args:
            frame: Input BGR image
            
        Returns:
            Array of 4 corner points, or None if board not found
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Try multiple detection methods
        corners = self._detect_by_edges(blurred, frame)
        
        if corners is None:
            corners = self._detect_by_chessboard_pattern(gray)
        
        if corners is not None:
            self.last_corners = corners
            
        return corners
    
    def _detect_by_edges(self, gray: np.ndarray, original: np.ndarray) -> Optional[np.ndarray]:
        """
        Detect board by finding the largest square-like contour.
        
        Args:
            gray: Grayscale image
            original: Original BGR image for area calculation
            
        Returns:
            Four corner points or None
        """
        # Edge detection
        edges = cv2.Canny(gray, config.CANNY_LOW, config.CANNY_HIGH)
        
        # Dilate edges to close gaps
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Filter by area
        image_area = original.shape[0] * original.shape[1]
        min_area = image_area * config.MIN_BOARD_AREA_RATIO
        
        # Sort contours by area (largest first)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        for contour in contours[:5]:  # Check top 5 largest
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            
            # Approximate contour to polygon
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            
            # Check if it's a quadrilateral
            if len(approx) == 4:
                # Check if it's roughly square (aspect ratio)
                corners = approx.reshape(4, 2).astype(np.float32)
                if self._is_valid_board_shape(corners):
                    return corners
        
        return None
    
    def _detect_by_chessboard_pattern(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """
        Try to detect using OpenCV's chess corner detection.
        This looks for the internal corners of the chessboard pattern.
        
        Args:
            gray: Grayscale image
            
        Returns:
            Four outer corner points or None
        """
        # Look for internal corners (7x7 for an 8x8 board)
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        ret, corners = cv2.findChessboardCorners(gray, (7, 7), flags=flags)
        
        if ret:
            # Extract the four outer corners from the internal corners
            corners_reshaped = corners.reshape(-1, 2)
            
            # The corners are ordered, so we can get the outer corners
            top_left = corners_reshaped[0]
            top_right = corners_reshaped[6]
            bottom_left = corners_reshaped[42]
            bottom_right = corners_reshaped[48]
            
            # Extrapolate to actual board edges (add one square width)
            sq_width_x = (top_right[0] - top_left[0]) / 6
            sq_width_y = (bottom_left[1] - top_left[1]) / 6
            
            outer_corners = np.array([
                [top_left[0] - sq_width_x, top_left[1] - sq_width_y],
                [top_right[0] + sq_width_x, top_right[1] - sq_width_y],
                [bottom_right[0] + sq_width_x, bottom_right[1] + sq_width_y],
                [bottom_left[0] - sq_width_x, bottom_left[1] + sq_width_y]
            ], dtype=np.float32)
            
            return outer_corners
        
        return None
    
    def _is_valid_board_shape(self, corners: np.ndarray) -> bool:
        """
        Check if the detected quadrilateral is roughly square.
        
        Args:
            corners: Four corner points
            
        Returns:
            True if shape is valid for a chessboard
        """
        # Order points
        ordered = order_points(corners)
        
        # Calculate side lengths
        sides: List[float] = []
        for i in range(4):
            p1 = ordered[i]
            p2 = ordered[(i + 1) % 4]
            length = float(np.linalg.norm(p2 - p1))
            sides.append(length)
        
        # Check aspect ratio (should be close to 1 for a square)
        min_side = min(sides)
        max_side = max(sides)
        
        if min_side == 0:
            return False
        
        aspect_ratio = max_side / min_side
        
        # Allow some tolerance for perspective distortion
        return aspect_ratio < 1.5
    
    def extract_board(self, frame: np.ndarray, 
                      corners: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Extract and warp the chessboard to a square image.
        
        Args:
            frame: Input BGR image
            corners: Board corners (if None, will detect)
            
        Returns:
            Warped square board image, or None if not found
        """
        if corners is None:
            corners = self.find_board_corners(frame)
        
        if corners is None:
            return None
        
        warped = perspective_transform(frame, corners, self.board_size)
        return warped
    
    def draw_detected_board(self, frame: np.ndarray, 
                            corners: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Draw the detected board outline on the frame.
        
        Args:
            frame: Input image
            corners: Board corners (uses last detected if None)
            
        Returns:
            Image with board outline drawn
        """
        result = frame.copy()
        
        if corners is None:
            corners = self.last_corners
        
        if corners is None:
            return result
        
        # Draw the quadrilateral
        pts = corners.reshape((-1, 1, 2)).astype(np.int32)
        cv2.polylines(result, [pts], True, (0, 255, 0), 2)
        
        # Draw corner points
        for i, corner in enumerate(corners):
            x, y = int(corner[0]), int(corner[1])
            cv2.circle(result, (x, y), 8, (0, 0, 255), -1)
            cv2.putText(result, str(i), (x + 10, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return result


class ManualBoardSelector:
    """
    Allows user to manually select board corners if auto-detection fails.
    """
    
    def __init__(self) -> None:
        self.corners: List[Tuple[int, int]] = []
        self.current_frame: Optional[np.ndarray] = None
        
    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        """Handle mouse clicks for corner selection."""
        if event == cv2.EVENT_LBUTTONDOWN and len(self.corners) < 4:
            self.corners.append((x, y))
            print(f"Corner {len(self.corners)}: ({x}, {y})")
    
    def select_corners(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Let user manually select the four board corners.
        
        Args:
            frame: Input image
            
        Returns:
            Array of 4 corner points, or None if cancelled
        """
        self.corners = []
        self.current_frame = frame.copy()
        
        window_name = "Select 4 corners (clockwise from top-left) - Press 'r' to reset, 'q' to quit"
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self._mouse_callback)
        
        print("\nManual board selection:")
        print("Click the 4 corners of the board in order: top-left, top-right, bottom-right, bottom-left")
        print("Press 'r' to reset, 'q' to cancel, Enter to confirm")
        
        while True:
            display = self.current_frame.copy()
            
            # Draw selected corners
            for i, corner in enumerate(self.corners):
                cv2.circle(display, corner, 8, (0, 0, 255), -1)
                cv2.putText(display, str(i + 1), (corner[0] + 10, corner[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw lines between corners
            if len(self.corners) > 1:
                for i in range(len(self.corners)):
                    p1 = self.corners[i]
                    p2 = self.corners[(i + 1) % len(self.corners)] if i < len(self.corners) - 1 or len(self.corners) == 4 else None
                    if p2:
                        cv2.line(display, p1, p2, (0, 255, 0), 2)
            
            # Show instructions
            remaining = 4 - len(self.corners)
            if remaining > 0:
                text = f"Click {remaining} more corner(s)"
            else:
                text = "Press Enter to confirm or 'r' to reset"
            cv2.putText(display, text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow(window_name, display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cv2.destroyWindow(window_name)
                return None
            elif key == ord('r'):
                self.corners = []
            elif key == 13 and len(self.corners) == 4:  # Enter key
                cv2.destroyWindow(window_name)
                return np.array(self.corners, dtype=np.float32)
        
        return None


def test_board_detection() -> None:
    """Test board detection with live camera feed."""
    from src.camera import Camera
    
    print("Board Detection Test")
    print("=" * 40)
    print("Press 'q' to quit")
    print("Press 'm' for manual corner selection")
    print("Press 's' to save current frame")
    
    detector = BoardDetector()
    manual_selector = ManualBoardSelector()
    
    with Camera() as cam:
        if not cam.is_opened():
            print("Failed to open camera")
            return
        
        use_manual_corners = False
        manual_corners: Optional[np.ndarray] = None
        
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                break
            
            # Detect or use manual corners
            if use_manual_corners and manual_corners is not None:
                corners = manual_corners
            else:
                corners = detector.find_board_corners(frame)
            
            # Draw detection on original frame
            display = detector.draw_detected_board(frame, corners)
            
            # Extract and show warped board if found
            if corners is not None:
                warped = detector.extract_board(frame, corners)
                if warped is not None:
                    # Draw grid on warped board
                    warped_grid = draw_board_grid(warped)
                    cv2.imshow("Detected Board", warped_grid)
                
                cv2.putText(display, "Board FOUND", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(display, "Board NOT found - Press 'm' for manual", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow("Camera Feed", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                # Capture current frame for manual selection
                ret, static_frame = cam.read()
                if ret and static_frame is not None:
                    manual_corners = manual_selector.select_corners(static_frame)
                    if manual_corners is not None:
                        use_manual_corners = True
                        print("Using manual corners")
            elif key == ord('a'):
                # Switch back to auto detection
                use_manual_corners = False
                print("Switched to auto detection")
            elif key == ord('s'):
                cv2.imwrite("board_frame.jpg", frame)
                print("Saved board_frame.jpg")
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_board_detection()
