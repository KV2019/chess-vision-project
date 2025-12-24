"""
Camera capture module for Chess Vision

Handles webcam initialization, frame capture, and basic preprocessing.
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List
from types import TracebackType
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class Camera:
    """Handles webcam capture and frame processing."""
    
    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        fps: int = config.CAMERA_FPS
    ):
        """
        Initialize camera capture.
        
        Args:
            camera_index: Index of the camera device (0 = default)
            width: Desired frame width
            height: Desired frame height
            fps: Desired frames per second
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.cap: Optional[cv2.VideoCapture] = None
        
    def open(self) -> bool:
        """
        Open the camera device.
        
        Returns:
            True if camera opened successfully, False otherwise
        """
        # Use DirectShow backend on Windows for better compatibility
        self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            # Try without DirectShow
            self.cap = cv2.VideoCapture(self.camera_index)
            
        if not self.cap.isOpened():
            print(f"Error: Could not open camera at index {self.camera_index}")
            return False
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        # Verify actual settings
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        
        print(f"Camera opened: {actual_width}x{actual_height} @ {actual_fps}fps")
        
        return True
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame from the camera.
        
        Returns:
            Tuple of (success, frame). Frame is None if read failed.
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None
        
        ret, frame = self.cap.read()
        return ret, frame
    
    def read_stable(self, warmup_frames: int = 5) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a frame after discarding warmup frames (for auto-exposure adjustment).
        
        Args:
            warmup_frames: Number of frames to discard
            
        Returns:
            Tuple of (success, frame)
        """
        if self.cap is None:
            return False, None
        for _ in range(warmup_frames):
            self.cap.read()
        return self.read()
    
    def release(self) -> None:
        """Release the camera device."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("Camera released")
    
    def is_opened(self) -> bool:
        """Check if camera is currently open."""
        return self.cap is not None and self.cap.isOpened()
    
    def __enter__(self) -> "Camera":
        """Context manager entry."""
        self.open()
        return self
    
    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType]
    ) -> None:
        """Context manager exit."""
        self.release()


def list_available_cameras(max_index: int = 10) -> List[int]:
    """
    List all available camera indices.
    
    Args:
        max_index: Maximum camera index to check
        
    Returns:
        List of available camera indices
    """
    available: List[int] = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available


def test_camera() -> None:
    """Test camera capture with live preview."""
    print("Searching for available cameras...")
    cameras = list_available_cameras()
    print(f"Found cameras at indices: {cameras}")
    
    if not cameras:
        print("No cameras found!")
        return
    
    print(f"\nTesting camera at index {config.CAMERA_INDEX}...")
    print("Press 'q' to quit, 's' to save a snapshot")
    
    with Camera() as cam:
        if not cam.is_opened():
            print("Failed to open camera. Try changing CAMERA_INDEX in config.py")
            return
        
        frame_count = 0
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                print("Failed to read frame")
                break
            
            # Add info overlay
            info_text = f"Frame: {frame_count} | Press 'q' to quit, 's' to save"
            cv2.putText(frame, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow("Camera Test - Chess Vision", frame)
            frame_count += 1
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"snapshot_{frame_count}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Saved {filename}")
    
    cv2.destroyAllWindows()
    print("Camera test complete")


if __name__ == "__main__":
    test_camera()
