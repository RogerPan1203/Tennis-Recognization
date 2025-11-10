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

# 可视化配置
LINE_COLOR = (0, 255, 0)  # 绿色边线
PLAYER_COLOR = (255, 0, 0)  # 蓝色球员框
BALL_COLOR = (0, 0, 255)  # 红色网球框
TEXT_COLOR = (255, 255, 255)  # 白色文字

