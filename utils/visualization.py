# utils/visualization.py
import cv2
import numpy as np
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def draw_detections(frame, players=None, balls=None, lines=None):
    """
    在图像上绘制检测结果
    
    Args:
        frame: 输入图像帧
        players: 球员检测结果列表
        balls: 网球检测结果列表
        lines: 边线检测结果列表
        
    Returns:
        annotated_frame: 标注后的图像
    """
    annotated_frame = frame.copy()
    
    # 绘制边线
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(annotated_frame, (x1, y1), (x2, y2), LINE_COLOR, 2)
    
    # 绘制球员
    if players is not None:
        for player in players:
            bbox = player['bbox']
            confidence = player['confidence']
            x1, y1, x2, y2 = bbox
            
            # 绘制边界框
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), PLAYER_COLOR, 2)
            
            # 绘制标签
            label = f"Player: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            label_y = max(y1, label_size[1] + 10)
            
            # 绘制标签背景
            cv2.rectangle(
                annotated_frame,
                (x1, label_y - label_size[1] - 10),
                (x1 + label_size[0], label_y),
                PLAYER_COLOR,
                -1
            )
            # 绘制标签文字
            cv2.putText(
                annotated_frame,
                label,
                (x1, label_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                TEXT_COLOR,
                2
            )
    
    # 绘制网球
    if balls is not None:
        for ball in balls:
            center = ball['center']
            radius = ball['radius']
            confidence = ball['confidence']
            
            # 绘制圆形
            cv2.circle(annotated_frame, center, radius, BALL_COLOR, 2)
            cv2.circle(annotated_frame, center, 2, BALL_COLOR, -1)
            
            # 绘制标签
            label = f"Ball: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # 绘制标签背景
            label_x = center[0] + radius + 5
            label_y = center[1]
            cv2.rectangle(
                annotated_frame,
                (label_x, label_y - label_size[1] - 5),
                (label_x + label_size[0], label_y + 5),
                BALL_COLOR,
                -1
            )
            # 绘制标签文字
            cv2.putText(
                annotated_frame,
                label,
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                TEXT_COLOR,
                2
            )
    
    return annotated_frame

