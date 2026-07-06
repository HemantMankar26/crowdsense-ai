"""
test_camera.py
--------------
Quick sanity check: opens camera and runs YOLOv8 detection.
Press ESC to quit.
"""
import cv2
from detector import PersonDetector

det = PersonDetector()
cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not working."); break

    dets = det.detect(frame)
    for x1, y1, x2, y2, conf in dets:
        cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), (0,230,80), 2)
        cv2.putText(frame, f"{conf:.2f}", (int(x1), int(y1)-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,230,80), 1)

    cv2.putText(frame, f"Detections: {len(dets)}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,230,255), 2)
    cv2.imshow("Camera + YOLO Test  (ESC to quit)", frame)
    if cv2.waitKey(1) == 27: break

cap.release()
cv2.destroyAllWindows()
