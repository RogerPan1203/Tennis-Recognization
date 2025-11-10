# models/player_detector.py
from ultralytics import YOLO
import torch
import sys
import os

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
        
        self.confidence_threshold = CONFIDENCE_THRESHOLD
        self.iou_threshold = IOU_THRESHOLD
        
    def detect(self, frame):
        """
        Detect players in image
        
        Args:
            frame: Input image frame
            
        Returns:
            players: List of detected players, each element contains (bbox, confidence)
                     bbox format: [x1, y1, x2, y2]
        """
        # Auto-select device (GPU or CPU)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[CLASS_PERSON],  # Only detect persons
            verbose=False,
            device=device
        )
        
        players = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                box = boxes[i]
                if box.cls == CLASS_PERSON:  # Ensure it's person class
                    bbox = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                    confidence = float(box.conf[0].cpu().numpy())
                    players.append({
                        'bbox': bbox.astype(int),
                        'confidence': confidence
                    })
        
        return players

