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
        
        # Define corner exclusion regions
        corner_margin_x = int(width * CORNER_EXCLUDE_FOR_LINES)
        corner_margin_y = int(height * CORNER_EXCLUDE_FOR_LINES)
        
        min_line_length = min(width, height) * MIN_COURT_LINE_LENGTH_RATIO
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line length and angle
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            
            # Calculate line center
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            # Check if line is in corner regions (where scoreboards are)
            in_left_corner = center_x < corner_margin_x
            in_right_corner = center_x > (width - corner_margin_x)
            in_bottom_corner = center_y > (height - corner_margin_y)
            in_top_corner = center_y < corner_margin_y
            
            # Exclude lines in corners (especially bottom-left where scoreboard is)
            if (in_left_corner or in_right_corner) and (in_bottom_corner or in_top_corner):
                # If line is short and in corner, likely part of scoreboard
                if length < min_line_length * 1.5:
                    continue  # Skip short lines in corners
            
            # Filter conditions:
            # 1. Length is long enough (court lines are long)
            if length < min_line_length:
                continue
            
            # 2. Angle is close to horizontal (0-30 degrees) or vertical (60-90 degrees)
            if not (angle < 30 or angle > 60):
                continue
            
            # 3. Exclude very short lines in bottom corners (scoreboard frames)
            if in_bottom_corner and length < min_line_length * 2:
                # Check if it's a small rectangle (scoreboard)
                if (in_left_corner or in_right_corner) and length < width * 0.1:
                    continue
            
            filtered_lines.append(line)
        
        return filtered_lines
    
    def estimate_court_area(self, lines, frame_shape):
        """
        Estimate court area based on detected lines
        
        Args:
            lines: Filtered court lines
            frame_shape: Image dimensions (height, width)
            
        Returns:
            court_mask: Binary mask of court area (1 = court, 0 = non-court)
            court_bbox: Bounding box of court area [x1, y1, x2, y2]
        """
        height, width = frame_shape[:2]
        
        if len(lines) == 0:
            # If no lines detected, use default court area (center 80% of image)
            margin = int(min(width, height) * COURT_AREA_MARGIN)
            court_bbox = [margin, margin, width - margin, height - margin]
            court_mask = np.ones((height, width), dtype=np.uint8)
            court_mask[:margin, :] = 0
            court_mask[height-margin:, :] = 0
            court_mask[:, :margin] = 0
            court_mask[:, width-margin:] = 0
            return court_mask, court_bbox
        
        # Find bounding box of all lines
        all_x = []
        all_y = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            all_x.extend([x1, x2])
            all_y.extend([y1, y2])
        
        if len(all_x) == 0:
            # Fallback to default
            margin = int(min(width, height) * COURT_AREA_MARGIN)
            court_bbox = [margin, margin, width - margin, height - margin]
            court_mask = np.ones((height, width), dtype=np.uint8)
            court_mask[:margin, :] = 0
            court_mask[height-margin:, :] = 0
            court_mask[:, :margin] = 0
            court_mask[:, width-margin:] = 0
            return court_mask, court_bbox
        
        # Calculate court bounding box with margin
        min_x = max(0, min(all_x) - int(width * COURT_AREA_MARGIN))
        max_x = min(width, max(all_x) + int(width * COURT_AREA_MARGIN))
        min_y = max(0, min(all_y) - int(height * COURT_AREA_MARGIN))
        max_y = min(height, max(all_y) + int(height * COURT_AREA_MARGIN))
        
        court_bbox = [min_x, min_y, max_x, max_y]
        
        # Create mask
        court_mask = np.zeros((height, width), dtype=np.uint8)
        court_mask[min_y:max_y, min_x:max_x] = 1
        
        return court_mask, court_bbox

