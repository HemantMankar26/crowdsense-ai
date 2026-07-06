from ultralytics import YOLO
import torch

class PersonDetector:
    def __init__(self, model_path="yolov8n.pt", confidence=0.25):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Detector] Using device: {self.device}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        self.confidence = confidence

    def detect(self, frame):
        results = self.model(
            frame,
            conf=0.25,        # very low — catches everything
            iou=0.45,
            classes=[0],      # person only
            verbose=False,
            imgsz=320         # smaller = faster = more detections
        )
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = float(box.conf[0])
                detections.append([
                    float(x1), float(y1),
                    float(x2), float(y2),
                    conf
                ])
        return detections