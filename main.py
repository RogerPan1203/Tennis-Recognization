# main.py
import cv2
import os
import sys

# Set unbuffered output to ensure progress information is displayed in real-time
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

from models.court_detector import CourtDetector
from models.player_detector import PlayerDetector
from models.ball_detector import BallDetector
from utils.visualization import draw_detections
from config import VIDEO_DIR, OUTPUT_DIR, USE_GPU, FRAME_SKIP, RESIZE_FOR_DETECTION, DETECTION_WIDTH, DETECTION_HEIGHT
import torch


def process_video(video_path, output_path=None):
    """
    Process video file, perform detection and visualization
    
    Args:
        video_path: Input video path
        output_path: Output video path, if None then auto-generated
    """
    print("=" * 60, flush=True)
    print("Initializing detectors...", flush=True)
    
    # Check GPU availability
    if USE_GPU:
        if torch.cuda.is_available():
            device_name = f"CUDA ({torch.cuda.get_device_name(0)})"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device_name = "MPS (Apple Silicon GPU)"
        else:
            device_name = "CPU (GPU not available)"
    else:
        device_name = "CPU (GPU disabled)"
    
    print(f"Using device: {device_name}", flush=True)
    if FRAME_SKIP > 1:
        print(f"Frame skip: Processing every {FRAME_SKIP} frames (faster processing)", flush=True)
    if RESIZE_FOR_DETECTION:
        print(f"Detection resize: {DETECTION_WIDTH}x{DETECTION_HEIGHT} (faster but less accurate)", flush=True)
    
    # Initialize detectors
    court_detector = CourtDetector()
    player_detector = PlayerDetector()
    ball_detector = BallDetector()
    
    print("=" * 60, flush=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"ERROR: Cannot open video file {video_path}", flush=True)
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video Information:", flush=True)
    print(f"   Resolution: {width}x{height}", flush=True)
    print(f"   FPS: {fps}", flush=True)
    print(f"   Total frames: {total_frames}", flush=True)
    print("=" * 60, flush=True)
    
    # Set output path - automatically save to output folder
    if output_path is None:
        video_name = os.path.basename(video_path)
        name_without_ext = os.path.splitext(video_name)[0]
        output_path = os.path.join(OUTPUT_DIR, f"detected_{name_without_ext}.mp4")
    else:
        # If user specified output path but it's not absolute, put it in output folder
        if not os.path.isabs(output_path):
            # Take only filename, put in output folder
            output_filename = os.path.basename(output_path)
            # Ensure .mp4 extension
            if not output_filename.endswith('.mp4'):
                output_filename += '.mp4'
            output_path = os.path.join(OUTPUT_DIR, output_filename)
        # If absolute path, use user-specified path but ensure directory exists
        else:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    
    print("Starting video processing...", flush=True)
    print("=" * 60, flush=True)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Skip frames for faster processing
            if frame_count % FRAME_SKIP != 0:
                # Write original frame without detection
                out.write(frame)
                continue
            
            # Resize frame for detection if enabled (faster processing)
            detection_frame = frame
            scale_x, scale_y = 1.0, 1.0
            if RESIZE_FOR_DETECTION:
                original_height, original_width = frame.shape[:2]
                detection_frame = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
                scale_x = original_width / DETECTION_WIDTH
                scale_y = original_height / DETECTION_HEIGHT
            
            # Detection
            lines = court_detector.detect_lines(detection_frame)
            filtered_lines = court_detector.filter_court_lines(lines, detection_frame.shape)
            
            # Estimate court area for player filtering
            court_mask, court_bbox = court_detector.estimate_court_area(filtered_lines, detection_frame.shape)
            
            # Detect players with court filtering (only players on court)
            players = player_detector.detect(detection_frame, court_mask=court_mask, court_bbox=court_bbox)
            balls = ball_detector.detect(detection_frame)
            
            # Scale back bboxes if frame was resized
            if RESIZE_FOR_DETECTION:
                for player in players:
                    player['bbox'] = [
                        int(player['bbox'][0] * scale_x),
                        int(player['bbox'][1] * scale_y),
                        int(player['bbox'][2] * scale_x),
                        int(player['bbox'][3] * scale_y)
                    ]
                for ball in balls:
                    ball['bbox'] = [
                        int(ball['bbox'][0] * scale_x),
                        int(ball['bbox'][1] * scale_y),
                        int(ball['bbox'][2] * scale_x),
                        int(ball['bbox'][3] * scale_y)
                    ]
                    ball['center'] = (
                        int(ball['center'][0] * scale_x),
                        int(ball['center'][1] * scale_y)
                    )
                    ball['radius'] = int(ball['radius'] * max(scale_x, scale_y))
            
            # Visualization
            annotated_frame = draw_detections(
                frame,
                players=players,
                balls=balls,
                lines=filtered_lines
            )
            
            # Add statistics
            info_text = f"Frame: {frame_count}/{total_frames} | Players: {len(players)} | Balls: {len(balls)} | Lines: {len(filtered_lines)}"
            cv2.putText(
                annotated_frame,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            # Write to output video
            out.write(annotated_frame)
            
            # Display progress (every 10 frames)
            if frame_count % 10 == 0:
                progress = (frame_count / total_frames) * 100
                elapsed_info = f"Detected {len(players)} players, {len(balls)} balls, {len(filtered_lines)} lines"
                print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames}) | {elapsed_info}", flush=True)
    
    except KeyboardInterrupt:
        print("\nUser interrupted processing", flush=True)
    except Exception as e:
        import traceback
        print(f"\nERROR during processing: {e}", flush=True)
        traceback.print_exc()
    finally:
        # Release resources
        cap.release()
        out.release()
        
        # Check if file was successfully created
        file_exists = os.path.exists(output_path)
        file_size = os.path.getsize(output_path) if file_exists else 0
        
        print("=" * 60, flush=True)
        print(f"Processing completed!", flush=True)
        print(f"   Processed frames: {frame_count}/{total_frames}", flush=True)
        print(f"   Output file: {output_path}", flush=True)
        if file_exists:
            print(f"   File size: {file_size / (1024*1024):.2f} MB", flush=True)
            print(f"   File location: {os.path.abspath(output_path)}", flush=True)
            # Auto-open file on macOS
            if sys.platform == 'darwin':
                print(f"   Opening video file...", flush=True)
                os.system(f'open "{output_path}"')
        else:
            print(f"   WARNING: Output file was not created!", flush=True)
        print("=" * 60, flush=True)


def process_image(image_path, output_path=None):
    """
    Process single image
    
    Args:
        image_path: Input image path
        output_path: Output image path
    """
    print("=" * 60, flush=True)
    print("Initializing detectors...", flush=True)
    
    # Initialize detectors
    court_detector = CourtDetector()
    player_detector = PlayerDetector()
    ball_detector = BallDetector()
    
    print("=" * 60, flush=True)
    
    # Read image
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Cannot read image {image_path}", flush=True)
        return
    
    print(f"Image Information:", flush=True)
    print(f"   Resolution: {frame.shape[1]}x{frame.shape[0]}", flush=True)
    print("=" * 60, flush=True)
    print("Starting detection...", flush=True)
    
    # Detection
    lines = court_detector.detect_lines(frame)
    filtered_lines = court_detector.filter_court_lines(lines, frame.shape)
    
    # Estimate court area for player filtering
    court_mask, court_bbox = court_detector.estimate_court_area(filtered_lines, frame.shape)
    
    # Detect players with court filtering (only players on court)
    players = player_detector.detect(frame, court_mask=court_mask, court_bbox=court_bbox)
    balls = ball_detector.detect(frame)
    
    print("=" * 60, flush=True)
    print("Detection Results:", flush=True)
    print(f"   Players: {len(players)}", flush=True)
    print(f"   Balls: {len(balls)}", flush=True)
    print(f"   Lines: {len(filtered_lines)}", flush=True)
    print("=" * 60, flush=True)
    
    # Visualization
    annotated_frame = draw_detections(
        frame,
        players=players,
        balls=balls,
        lines=filtered_lines
    )
    
    # Save results - automatically save to output folder
    if output_path is None:
        image_name = os.path.basename(image_path)
        name_without_ext = os.path.splitext(image_name)[0]
        ext = os.path.splitext(image_name)[1]
        output_path = os.path.join(OUTPUT_DIR, f"detected_{name_without_ext}{ext}")
    else:
        # If user specified output path but it's not absolute, put it in output folder
        if not os.path.isabs(output_path):
            # Take only filename, put in output folder
            output_filename = os.path.basename(output_path)
            # If no extension, use original image extension
            if '.' not in output_filename:
                ext = os.path.splitext(image_path)[1]
                output_filename += ext
            output_path = os.path.join(OUTPUT_DIR, output_filename)
        # If absolute path, use user-specified path but ensure directory exists
        else:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cv2.imwrite(output_path, annotated_frame)
    
    # Check if file was successfully created
    file_exists = os.path.exists(output_path)
    file_size = os.path.getsize(output_path) if file_exists else 0
    
    print(f"Detection completed!", flush=True)
    print(f"   Output file: {output_path}", flush=True)
    if file_exists:
        print(f"   File size: {file_size / 1024:.2f} KB", flush=True)
        print(f"   File location: {os.path.abspath(output_path)}", flush=True)
        # Auto-open file on macOS
        if sys.platform == 'darwin':
            print(f"   Opening image file...", flush=True)
            os.system(f'open "{output_path}"')
    else:
        print(f"   WARNING: Output file was not created!", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Try to find default test file
        default_video = os.path.join(VIDEO_DIR, "new.mp4")
        default_image = None
        
        # Check for common image extensions
        for ext in ['.jpg', '.jpeg', '.png']:
            test_img = os.path.join(VIDEO_DIR, f"test{ext}")
            if os.path.exists(test_img):
                default_image = test_img
                break
        
        if os.path.exists(default_video):
            print("=" * 60)
            print("No arguments provided, using default test video")
            print(f"Using: {default_video}")
            print("=" * 60)
            input_path = default_video
            output_path = None
        elif default_image and os.path.exists(default_image):
            print("=" * 60)
            print("No arguments provided, using default test image")
            print(f"Using: {default_image}")
            print("=" * 60)
            input_path = default_image
            output_path = None
        else:
            print("=" * 60)
            print("Tennis Match Visual Recognition System")
            print("=" * 60)
            print("\nUsage:")
            print("  python main.py <video/image_path> [output_path]")
            print("\nExamples:")
            print("  python main.py data/videos/tennis_match.mp4")
            print("  python main.py data/videos/tennis_frame.jpg")
            print("  python main.py data/videos/tennis_match.mp4 output.mp4")
            print("\nFeatures:")
            print("  - Detect tennis court lines")
            print("  - Detect player positions")
            print("  - Detect tennis ball positions")
            print("\nNote: Place test files in data/videos/ directory to run without arguments")
            print("=" * 60)
            sys.exit(1)
    else:
        input_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Check if file exists
    if not os.path.exists(input_path):
        print(f"ERROR: File does not exist {input_path}")
        sys.exit(1)
    
    # Determine if video or image
    file_ext = os.path.splitext(input_path)[1].lower()
    
    if file_ext in ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']:
        process_video(input_path, output_path)
    elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
        process_image(input_path, output_path)
    else:
        print(f"ERROR: Unsupported file format {file_ext}")
        print("Supported video formats: .mp4, .avi, .mov, .mkv, .flv, .wmv")
        print("Supported image formats: .jpg, .jpeg, .png, .bmp, .tiff")
        sys.exit(1)

