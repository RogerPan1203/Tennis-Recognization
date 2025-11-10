# models/ball_detector.py
from ultralytics import YOLO
import cv2
import numpy as np
import torch
import sys
import os

# Add project root directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


class BallDetector:
    """Tennis ball detector using YOLO + post-processing for small object detection"""
    
    def __init__(self, model_path=None):
        """
        Initialize detector
        
        Args:
            model_path: YOLO model path
        """
        if model_path is None:
            model_path = YOLO_MODEL
        
        try:
            # YOLO will automatically download model weights if not present locally
            if model_path.endswith('.pt'):
                model_name = model_path[:-3]  # Remove .pt extension
            else:
                model_name = model_path
            
            print(f"Loading model: {model_name}...")
            self.model = YOLO(model_name)  # Ultralytics will auto-download
            print(f"Successfully loaded YOLO model: {model_name}")
        except Exception as e:
            print(f"ERROR: Cannot load model {model_path}: {e}")
            print("TIP: Please check network connection, model needs to be downloaded from internet")
            raise
        
        # Use lower threshold for ball detection (because ball is small)
        self.confidence_threshold = BALL_MIN_CONFIDENCE
        self.iou_threshold = IOU_THRESHOLD
        
    def detect(self, frame):
        """
        Detect tennis balls in image
        
        Args:
            frame: Input image frame
            
        Returns:
            balls: List of detected tennis balls
        """
        # Auto-select device (GPU or CPU)
        # Priority: CUDA (NVIDIA) > MPS (Apple Silicon) > CPU
        if USE_GPU:
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'  # Apple Silicon GPU
            else:
                device = 'cpu'
        else:
            device = 'cpu'
        
        # Use YOLO detection
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[CLASS_SPORTS_BALL],
            verbose=False,
            device=device
        )
        
        height, width = frame.shape[:2]
        image_area = width * height
        
        balls = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                box = boxes[i]
                if box.cls == CLASS_SPORTS_BALL:
                    bbox = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    # Filter by size (tennis ball should be small)
                    x1, y1, x2, y2 = bbox.astype(int)
                    bbox_area = (x2 - x1) * (y2 - y1)
                    size_ratio = bbox_area / image_area
                    
                    # Tennis ball should be very small (less than 0.5% of image)
                    if size_ratio > 0.005:
                        continue  # Skip if too large
                    
                    # Calculate ball center and radius
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    radius = int(max(x2 - x1, y2 - y1) / 2)
                    
                    balls.append({
                        'bbox': bbox.astype(int),
                        'center': (center_x, center_y),
                        'radius': radius,
                        'confidence': confidence
                    })
        
        # If YOLO didn't detect, try color-based detection as supplement
        if len(balls) == 0:
            balls = self._detect_by_color(frame)
        
        # Only keep the ball with highest confidence (tennis court has only one ball)
        if len(balls) > MAX_BALLS:
            # Sort by confidence and keep only the best one
            balls.sort(key=lambda x: x['confidence'], reverse=True)
            balls = balls[:MAX_BALLS]
        
        return balls
    
    def _detect_by_color(self, frame):
        """
        Detect tennis ball by color (yellow/green)
        Used as supplement to YOLO detection
        """
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define tennis ball color range (yellow/green)
        # Yellow range
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([30, 255, 255])
        
        # Green range (some tennis balls may be green)
        lower_green = np.array([40, 50, 50])
        upper_green = np.array([80, 255, 255])
        
        # Create mask
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        mask = cv2.bitwise_or(mask_yellow, mask_green)
        
        # Morphological operations to remove noise
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        height, width = frame.shape[:2]
        image_area = width * height
        
        balls = []
        for contour in contours:
            area = cv2.contourArea(contour)
            # Filter out too small areas
            if 10 < area < 500:  # Tennis ball size range
                (x, y), radius = cv2.minEnclosingCircle(contour)
                center = (int(x), int(y))
                radius = int(radius)
                
                # Filter by size ratio
                bbox_area = np.pi * radius * radius
                size_ratio = bbox_area / image_area
                if size_ratio > 0.005:
                    continue  # Skip if too large
                
                # Calculate bounding box
                bbox = [
                    int(x - radius),
                    int(y - radius),
                    int(x + radius),
                    int(y + radius)
                ]
                
                balls.append({
                    'bbox': bbox,
                    'center': center,
                    'radius': radius,
                    'confidence': 0.5  # Lower confidence for color detection
                })
        
        # Only keep the best one
        if len(balls) > MAX_BALLS:
            balls.sort(key=lambda x: x['confidence'], reverse=True)
            balls = balls[:MAX_BALLS]
        
        return balls

