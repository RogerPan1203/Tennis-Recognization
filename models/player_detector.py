# models/player_detector.py
from ultralytics import YOLO
import torch
import sys
import os
import numpy as np

# Add project root directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


class PlayerDetector:
    """Player detector using YOLO"""
    
    def __init__(self, model_path=None):
        """
        Initialize detector
        
        Args:
            model_path: YOLO model path, if None then use default model
        """
        if model_path is None:
            model_path = YOLO_MODEL
        
        try:
            # YOLO will automatically download model weights if not present locally
            # Use model name (without .pt) for Ultralytics to handle automatically
            if model_path.endswith('.pt'):
                model_name = model_path[:-3]  # Remove .pt extension
            else:
                model_name = model_path
            
            print(f"Loading model: {model_name}...")
            print("   (First run will automatically download model, please wait...)")
            self.model = YOLO(model_name)  # Ultralytics will auto-download
            print(f"Successfully loaded YOLO model: {model_name}")
        except Exception as e:
            print(f"ERROR: Cannot load model {model_path}: {e}")
            print("TIP: Please check network connection, model needs to be downloaded from internet")
            raise
        
        # Use higher confidence threshold for players
        self.confidence_threshold = PLAYER_MIN_CONFIDENCE
        self.iou_threshold = IOU_THRESHOLD
        
    def detect(self, frame, court_mask=None, court_bbox=None):
        """
        Detect players in image
        
        Args:
            frame: Input image frame
            court_mask: Binary mask of court area (optional, for filtering)
            court_bbox: Bounding box of court area [x1, y1, x2, y2] (optional, for filtering)
            
        Returns:
            players: List of detected players, each element contains (bbox, confidence)
                     bbox format: [x1, y1, x2, y2]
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
        
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[CLASS_PERSON],  # Only detect persons
            verbose=False,
            device=device
        )
        
        height, width = frame.shape[:2]
        image_area = width * height
        
        players = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                box = boxes[i]
                if box.cls == CLASS_PERSON:  # Ensure it's person class
                    bbox = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    x1, y1, x2, y2 = bbox.astype(int)
                    
                    # Filter by size (players should be reasonably sized, not too small or too large)
                    bbox_area = (x2 - x1) * (y2 - y1)
                    size_ratio = bbox_area / image_area
                    
                    if size_ratio < MIN_PLAYER_SIZE_RATIO or size_ratio > MAX_PLAYER_SIZE_RATIO:
                        continue  # Skip if too small (likely distant/background) or too large (likely error)
                    
                    # Filter by aspect ratio (players are taller than wide, scoreboards are wider)
                    bbox_width = x2 - x1
                    bbox_height = y2 - y1
                    aspect_ratio = bbox_height / bbox_width if bbox_width > 0 else 0
                    
                    if aspect_ratio < MIN_ASPECT_RATIO or aspect_ratio > MAX_ASPECT_RATIO:
                        continue  # Skip if aspect ratio doesn't match human shape
                    
                    # Calculate center point of bounding box
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    
                    # Filter out corner regions (where scoreboards typically are)
                    corner_margin_x = int(width * CORNER_EXCLUDE_MARGIN)
                    corner_margin_y = int(height * CORNER_EXCLUDE_MARGIN)
                    
                    # Check if bbox is in corner regions (left-bottom, right-bottom, left-top, right-top)
                    in_left_corner = center_x < corner_margin_x
                    in_right_corner = center_x > (width - corner_margin_x)
                    in_bottom_corner = center_y > (height - corner_margin_y)
                    in_top_corner = center_y < corner_margin_y
                    
                    # Exclude if in any corner AND has suspicious aspect ratio (likely scoreboard)
                    if (in_left_corner or in_right_corner) and (in_bottom_corner or in_top_corner):
                        # If it's in corner and has low aspect ratio (wider than tall), likely scoreboard
                        if aspect_ratio < 0.8:
                            continue  # Skip scoreboards in corners
                    
                    # Filter by court area if available
                    if court_mask is not None:
                        # Check if center of bbox is in court area
                        if center_y >= court_mask.shape[0] or center_x >= court_mask.shape[1]:
                            continue
                        
                        if court_mask[center_y, center_x] == 0:
                            continue  # Skip if not in court area
                    
                    # Filter by court bounding box if available
                    if court_bbox is not None:
                        cx1, cy1, cx2, cy2 = court_bbox
                        # Check if bbox center is within court bbox
                        if center_x < cx1 or center_x > cx2 or center_y < cy1 or center_y > cy2:
                            continue
                    
                    # Filter out edge regions (where referees typically stand)
                    edge_margin_x = int(width * EDGE_EXCLUDE_MARGIN)
                    edge_margin_y = int(height * EDGE_EXCLUDE_MARGIN)
                    
                    # Check if bbox is too close to edges (likely referee)
                    too_close_to_left_edge = x1 < edge_margin_x
                    too_close_to_right_edge = x2 > (width - edge_margin_x)
                    too_close_to_top_edge = y1 < edge_margin_y
                    too_close_to_bottom_edge = y2 > (height - edge_margin_y)
                    
                    # If bbox is close to side edges (left/right), likely a referee
                    if (too_close_to_left_edge or too_close_to_right_edge) and not (too_close_to_top_edge or too_close_to_bottom_edge):
                        # Check if it's really on the edge (not just partially)
                        if too_close_to_left_edge and center_x < edge_margin_x * 0.7:
                            continue  # Skip referee on left sideline
                        if too_close_to_right_edge and center_x > (width - edge_margin_x * 0.7):
                            continue  # Skip referee on right sideline
                    
                    players.append({
                        'bbox': bbox.astype(int),
                        'confidence': confidence
                    })
        
        # Sort by confidence and keep only top MAX_PLAYERS (tennis has max 4 players)
        if len(players) > MAX_PLAYERS:
            players.sort(key=lambda x: x['confidence'], reverse=True)
            players = players[:MAX_PLAYERS]
        
        return players

