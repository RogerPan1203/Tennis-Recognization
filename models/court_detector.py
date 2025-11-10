# models/court_detector.py
import cv2
import numpy as np
import sys
import os

# Add project root directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


class CourtDetector:
    """Tennis court line detector"""
    
    def __init__(self):
        self.canny_low = CANNY_LOW_THRESHOLD
        self.canny_high = CANNY_HIGH_THRESHOLD
        
    def detect_lines(self, frame):
        """
        Detect lines (court boundaries) in image
        
        Args:
            frame: Input image frame
            
        Returns:
            lines: List of detected lines
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Gaussian blur for noise reduction
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny edge detection
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        
        # Hough line transform to detect lines
        # Note: OpenCV's HoughLinesP uses positional parameters
        lines = cv2.HoughLinesP(
            edges,
            HOUGH_RHO,
            HOUGH_THETA,
            HOUGH_THRESHOLD,
            minLineLength=MIN_LINE_LENGTH,
            maxLineGap=MAX_LINE_GAP  # Note: lowercase 'g'
        )
        
        return lines if lines is not None else []
    
    def filter_court_lines(self, lines, frame_shape):
        """
        Filter lines that are likely court boundaries
        
        Args:
            lines: All detected lines
            frame_shape: Image dimensions (height, width)
            
        Returns:
            filtered_lines: Filtered court lines
        """
        if len(lines) == 0:
            return []
        
        height, width = frame_shape[:2]
        filtered_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line length and angle
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            
            # Filter conditions:
            # 1. Length is long enough
            # 2. Angle is close to horizontal (0-30 degrees) or vertical (60-90 degrees)
            if length > min(width, height) * 0.1:
                if (angle < 30 or angle > 60):
                    filtered_lines.append(line)
        
        return filtered_lines

