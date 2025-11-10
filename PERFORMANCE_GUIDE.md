# Performance Optimization Guide

## GPU Acceleration

### Current Status
Your system is using **MPS (Apple Silicon GPU)** for acceleration! This provides significant speedup compared to CPU-only processing.

### How It Works
- **CUDA**: NVIDIA GPUs (if available)
- **MPS**: Apple Silicon GPUs (M1/M2/M3 chips) - Currently Active
- **CPU**: Fallback if GPU not available

The code automatically selects the best available device.

## Performance Optimization Options

### 1. Frame Skipping (Fastest Speedup)

In `config.py`, modify `FRAME_SKIP`:

```python
FRAME_SKIP = 1   # Process all frames (slowest, most accurate)
FRAME_SKIP = 2   # Process every 2nd frame (2x faster)
FRAME_SKIP = 3   # Process every 3rd frame (3x faster)
FRAME_SKIP = 5   # Process every 5th frame (5x faster)
```

**Trade-off**: Faster processing but skipped frames won't have detection annotations.

### 2. Detection Resolution Reduction

In `config.py`, enable resize:

```python
RESIZE_FOR_DETECTION = True   # Enable resize
DETECTION_WIDTH = 1280        # Detection width
DETECTION_HEIGHT = 720        # Detection height
```

**Trade-off**: Faster detection but slightly less accurate for small objects.

### 3. Use Smaller YOLO Model

In `config.py`, change model:

```python
YOLO_MODEL = "yolov8n"  # Nano (fastest, least accurate)
YOLO_MODEL = "yolov8s"  # Small (faster, good balance)
YOLO_MODEL = "yolov8m"  # Medium (slower, more accurate)
YOLO_MODEL = "yolov8l"  # Large (slow, very accurate)
YOLO_MODEL = "yolov8x"  # XLarge (slowest, most accurate)
```

### 4. Disable GPU (if needed)

```python
USE_GPU = False  # Force CPU mode
```

## Recommended Settings

### Maximum Speed (Good for testing)
```python
USE_GPU = True
FRAME_SKIP = 2
RESIZE_FOR_DETECTION = True
DETECTION_WIDTH = 1280
DETECTION_HEIGHT = 720
YOLO_MODEL = "yolov8n"
```

### Balanced (Recommended)
```python
USE_GPU = True
FRAME_SKIP = 1
RESIZE_FOR_DETECTION = False
YOLO_MODEL = "yolov8n"
```

### Maximum Accuracy
```python
USE_GPU = True
FRAME_SKIP = 1
RESIZE_FOR_DETECTION = False
YOLO_MODEL = "yolov8m"  # or yolov8l
```

## Performance Tips

1. **GPU is already enabled** - Your Apple Silicon GPU is being used automatically
2. **Close other applications** - Free up GPU/CPU resources
3. **Lower video resolution** - Process lower resolution videos for faster results
4. **Use frame skipping** - For quick previews, skip frames

## Expected Performance

With MPS (Apple Silicon GPU):
- **Current**: ~2-5 FPS (processing speed)
- **With frame skip 2**: ~4-10 FPS
- **With resize + frame skip**: ~8-15 FPS

Processing time depends on:
- Video resolution
- Video length
- Model size
- GPU performance



