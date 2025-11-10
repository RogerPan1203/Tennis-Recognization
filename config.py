# config.py
import os
import numpy as np

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(BASE_DIR, "data", "videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")

# YOLO模型配置
# 可选: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x (稳定版本)
# 或者: yolov10n, yolov10s, yolov10m, yolov10l, yolov10b
# 注意: 不需要.pt扩展名，Ultralytics会自动处理并下载
YOLO_MODEL = "yolov8n"  # nano版本，最快，适合实时处理
CONFIDENCE_THRESHOLD = 0.25  # 检测置信度阈值
IOU_THRESHOLD = 0.45  # NMS IoU阈值

# Player filtering configuration
PLAYER_MIN_CONFIDENCE = 0.4  # Higher confidence threshold for players (increased to filter out referees)
COURT_AREA_MARGIN = 0.15  # Margin around court area (15% of image, increased for better coverage)
MIN_PLAYER_SIZE_RATIO = 0.02  # Minimum player size relative to image (2%, increased to filter small objects)
MAX_PLAYER_SIZE_RATIO = 0.3  # Maximum player size relative to image (30%)
MIN_ASPECT_RATIO = 0.5  # Minimum height/width ratio (players are taller than wide, increased)
MAX_ASPECT_RATIO = 2.5  # Maximum height/width ratio (decreased)
CORNER_EXCLUDE_MARGIN = 0.15  # Exclude corners (15% of image width/height) to filter scoreboards
MAX_PLAYERS = 4  # Maximum number of players on court (tennis has 2-4 players)
EDGE_EXCLUDE_MARGIN = 0.1  # Exclude edge regions (10% of image) to filter referees on sidelines

# Ball filtering configuration
MAX_BALLS = 1  # Maximum number of balls (tennis court has only one ball)
BALL_MIN_CONFIDENCE = 0.3  # Minimum confidence for ball detection

# Performance optimization configuration
USE_GPU = True  # Enable GPU acceleration (MPS for Apple Silicon, CUDA for NVIDIA)
FRAME_SKIP = 1  # Process every Nth frame (1 = all frames, 2 = every other frame, etc.)
RESIZE_FOR_DETECTION = False  # Resize frame for detection (faster but less accurate)
DETECTION_WIDTH = 1280  # Width for detection if resize enabled
DETECTION_HEIGHT = 720  # Height for detection if resize enabled

# 检测类别 (COCO数据集)
CLASS_PERSON = 0  # 人员类别ID
CLASS_SPORTS_BALL = 32  # 运动球类别ID

# 边线检测配置
CANNY_LOW_THRESHOLD = 50
CANNY_HIGH_THRESHOLD = 150
HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 100
MIN_LINE_LENGTH = 50
MAX_LINE_GAP = 10
CORNER_EXCLUDE_FOR_LINES = 0.2  # Exclude corner regions (20% of image) for line detection
MIN_COURT_LINE_LENGTH_RATIO = 0.15  # Minimum court line length (15% of image dimension)

# 可视化配置
LINE_COLOR = (0, 255, 0)  # 绿色边线
PLAYER_COLOR = (255, 0, 0)  # 蓝色球员框
BALL_COLOR = (0, 0, 255)  # 红色网球框
TEXT_COLOR = (255, 255, 255)  # 白色文字

