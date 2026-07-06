"""
detector.py
-----------
YOLOv8-based person detector.
Automatically uses GPU if available, falls back to CPU.
"""

import torch
from ultralytics import YOLO


class PersonDetector:
    """
    Wraps YOLOv8 for person-only detection.
    Use yolov8n.pt (fast) or yolov8s.pt (accurate).
    """

    def __init__(self, model_path="yolov8n.pt", confidence=0.5):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Detector] Using device: {self.device}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.confidence = confidence

    def detect(self, frame):
        """
        Detect people in a frame.
        Returns list of [x1, y1, x2, y2, confidence]
        """
        results = self.model(
            frame,
            conf=self.confidence,
            iou=0.45,
            classes=[0],        # class 0 = person only
            verbose=False
        )

        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = box.conf[0]
                detections.append([
                    float(x1), float(y1),
                    float(x2), float(y2),
                    float(conf)
                ])

        return detections
