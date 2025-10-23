"""
detector.py
Module for detecting people using YOLOv8 (CPU-friendly)
"""

from ultralytics import YOLO
import cv2
import numpy as np

class PersonDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.35, imgsz=640):
        """
        Initialize YOLOv8 model for person detection.

        Args:
            model_path (str): Path to YOLOv8 model (yolov8n.pt recommended for CPU)
            conf (float): Confidence threshold (0-1)
            imgsz (int): Image size for model inference
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.person_class_id = 0  # COCO class 0 = person

    def detect(self, frame):
        """
        Detect persons in a single frame.

        Args:
            frame (np.array): BGR image

        Returns:
            boxes (list): List of bounding boxes [x1, y1, x2, y2]
            scores (list): Confidence scores for each box
        """
        results = self.model(frame, conf=self.conf, imgsz=self.imgsz, classes=[self.person_class_id])

        boxes = []
        scores = []

        if len(results) > 0:
            r = results[0]
            # Extract bounding boxes and confidence scores
            b = getattr(r.boxes, "xyxy", None)  # shape (N,4)
            c = getattr(r.boxes, "conf", None)  # shape (N,)
            if b is not None:
                try:
                    b = b.cpu().numpy()  # convert to numpy
                    c = c.cpu().numpy()
                except:
                    b = np.array(b)
                    c = np.array(c)
                for i, box in enumerate(b):
                    x1, y1, x2, y2 = box.astype(int)
                    boxes.append([x1, y1, x2, y2])
                    scores.append(float(c[i]))
        return boxes, scores

    def visualize(self, frame, boxes, scores):
        """
        Draw bounding boxes and confidence on the frame.

        Args:
            frame (np.array): BGR image
            boxes (list): List of boxes [x1, y1, x2, y2]
            scores (list): Confidence scores

        Returns:
            frame (np.array): Annotated image
        """
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            conf = scores[i]
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame


# -----------------------------
# Quick test (optional)
# -----------------------------
if __name__ == "__main__":
    detector = PersonDetector(conf=0.4)
    # Use webcam (0) or sample video
    cap = cv2.VideoCapture(0)  # change to 'data/sample.mp4' if needed

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes, scores = detector.detect(frame)
        frame = detector.visualize(frame, boxes, scores)

        cv2.imshow("Person Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
