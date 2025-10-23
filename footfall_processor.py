"""
footfall_processor.py
Footfall Counter for API integration — handles detection, tracking, counting, and optional output video.
"""

from src.detector import PersonDetector
from src.tracker import CentroidTracker
from src.counter import FootfallCounter
import cv2
import numpy as np
from pathlib import Path


def process_video(video_path, output_path="output/result.mp4", resize=(640, 480), show=False):
    """
    Process a video for footfall counting and return in/out counts.
    
    Args:
        video_path (str): Path to input video
        output_path (str): Optional path to save output video
        resize (tuple): Frame size (width, height)
        show (bool): Whether to display the live video
    Returns:
        (int, int): counts_in, counts_out
    """
    FRAME_WIDTH, FRAME_HEIGHT = resize
    LINE_POSITION = int(FRAME_HEIGHT / 2)
   
    CONFIDENCE_THRESHOLD = 0.4

    LINE_POSITION = 300
    MAX_DISAPPEARED = 40
    MAX_DISTANCE = 50
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS = 20   

    # Initialize modules
    detector = PersonDetector(conf=CONFIDENCE_THRESHOLD)
    tracker = CentroidTracker(max_disappeared=MAX_DISAPPEARED, max_distance=MAX_DISTANCE)
    counter = FootfallCounter(line_position=LINE_POSITION)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f" Cannot open video: {video_path}")
        raise ValueError(f"Cannot open video: {video_path}")
    else:
        print(f"✅ Processing video: {video_path}")

    # Ensure output folder exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # Step 1: Detect persons
        boxes, scores = detector.detect(frame)

        # Step 2: Track persons
        objects = tracker.update(boxes)

        # Step 3: Update counts
        counter.update_counts(objects)

        # Step 4: Draw line, IDs, counts, etc.
        frame = counter.draw_info(frame, objects)

        # Step 5: Write frame to output
        out.write(frame)

        # Step 6: Optionally show video
        if show:
            cv2.imshow("Footfall Counter", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    if show:
        cv2.destroyAllWindows()

    print(f" Output video saved as: {output_path}")
    print(f"Total In: {counter.counts_in}, Total Out: {counter.counts_out}")

    return counter.counts_in, counter.counts_out
