"""
server.py  —  CrowdSense AI Backend
====================================
Endpoints:
  GET /video_feed          MJPEG stream
  GET /count               live stats JSON
  GET /history?n=60        last N data points
  GET /stats               aggregate session stats
  GET /heatmap             8×8 density grid
  GET /health              camera + model status
  POST /config             update threshold / context at runtime

Run:
  cd backend
  python server.py
"""

import os, sys, time, queue, threading, math
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from detector            import PersonDetector
from tracker             import PersonTracker
from suspicious_activity import SuspiciousActivityAnalyser
from alert               import send_alert
from data_logger         import save_data, get_history, get_stats

# ════════════════════════════════════════════════════════════════
#  CONFIG  (can also be changed at runtime via POST /config)
# ════════════════════════════════════════════════════════════════
CFG = {
    "camera":        int(os.getenv("CAMERA_INDEX", 0)),
    "frame_w":       640,
    "frame_h":       480,
    "fps":           20,
    "threshold":     int(os.getenv("CROWD_THRESHOLD", 5)),
    "frame_skip":    1,
    "jpeg_quality":  65,
    "context":       os.getenv("CROWD_CONTEXT", "normal"),
    # context: "normal" | "festival" | "night"
    # On festival/mandir days set to "festival" to reduce false alarms
}

ALERT_CHANNELS = os.getenv("ALERT_CHANNELS", "telegram,ntfy").split(",")

# ════════════════════════════════════════════════════════════════
#  FLASK
# ════════════════════════════════════════════════════════════════
app = Flask(__name__)
CORS(app)

# ════════════════════════════════════════════════════════════════
#  MODELS
# ════════════════════════════════════════════════════════════════
print("[Server] Loading YOLO + DeepSORT …")
detector = PersonDetector(model_path="yolov8n.pt", confidence=0.5)
tracker  = PersonTracker(max_age=60, n_init=1)
analyser = SuspiciousActivityAnalyser()
print("[Server] Models loaded ✓")

# ════════════════════════════════════════════════════════════════
#  CAMERA  — dedicated capture thread (eliminates lag)
# ════════════════════════════════════════════════════════════════
cap = cv2.VideoCapture(CFG["camera"])
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG["frame_w"])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG["frame_h"])
cap.set(cv2.CAP_PROP_FPS,          CFG["fps"])
cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

_frame_q: queue.Queue = queue.Queue(maxsize=2)

def _capture_loop():
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01); continue
        if _frame_q.full():
            try: _frame_q.get_nowait()
            except queue.Empty: pass
        _frame_q.put(frame)

threading.Thread(target=_capture_loop, daemon=True, name="capture").start()

# ════════════════════════════════════════════════════════════════
#  HEATMAP  — 8×8 grid, exponential moving average
# ════════════════════════════════════════════════════════════════
HEATMAP_GRID = 8
_heatmap = np.zeros((HEATMAP_GRID, HEATMAP_GRID), dtype=float)
_heatmap_lock = threading.Lock()

def _update_heatmap(tracks, frame_w, frame_h, alpha=0.1):
    global _heatmap
    cw = frame_w // HEATMAP_GRID
    ch = frame_h // HEATMAP_GRID
    frame_grid = np.zeros((HEATMAP_GRID, HEATMAP_GRID), dtype=float)

    for track in tracks:
        if not track.is_confirmed(): continue
        x1, y1, x2, y2 = map(int, track.to_ltrb())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        gx = min(cx // cw, HEATMAP_GRID - 1)
        gy = min(cy // ch, HEATMAP_GRID - 1)
        frame_grid[gy][gx] += 1

    with _heatmap_lock:
        _heatmap = (1 - alpha) * _heatmap + alpha * frame_grid

# ════════════════════════════════════════════════════════════════
#  SHARED STATE
# ════════════════════════════════════════════════════════════════
_state_lock = threading.Lock()
_state = {
    "crowd_count": 0, "alert": False, "fps": 0.0,
    "alert_count": 0, "max_people": 0,
    "running_count": 0, "hotspot": False,
    "surge": False, "scatter": False,
    "direction_conflict": False,
    "loitering_count": 0,
    "level": "NORMAL", "summary": "Normal",
    "context": CFG["context"],
    "threshold": CFG["threshold"],
}
_alert_sent = False

# ════════════════════════════════════════════════════════════════
#  DRAWING
# ════════════════════════════════════════════════════════════════
def _draw(frame, tracks, analysis, crowd_count, fps):
    running_set = set(analysis["running_ids"])
    loiter_set  = analysis["loitering_ids"]

    for track in tracks:
        if not track.is_confirmed(): continue
        tid = track.track_id
        x1, y1, x2, y2 = map(int, track.to_ltrb())

        if tid in running_set:
            color, lbl = (0, 165, 255), f"RUN #{tid}"
        elif tid in loiter_set:
            color, lbl = (0, 0, 255), f"LOITER #{tid}"
        else:
            color, lbl = (0, 255, 80), f"#{tid}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, lbl, (x1, y1 - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # hotspot box
    if analysis["hotspot"] and analysis["hotspot_rect"]:
        hx1, hy1, hx2, hy2 = analysis["hotspot_rect"]
        overlay = frame.copy()
        cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 0, 255), 3)
        cv2.putText(frame, "HOTSPOT", (hx1 + 4, hy1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # HUD
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 95), (0, 0, 0), -1)
    cv2.putText(frame, f"People: {crowd_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 80), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (190, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 230, 0), 2)
    cv2.putText(frame, f"CTX: {CFG['context'].upper()}", (340, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 255), 2)

    level  = analysis["level"]
    lcolor = (0, 0, 255) if level == "CRITICAL" else \
             (0, 165, 255) if level == "WARNING" else (0, 255, 80)
    cv2.putText(frame, f"{level}: {analysis['summary'][:55]}",
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, lcolor, 2)

    if crowd_count > CFG["threshold"]:
        cv2.putText(frame, f"!! THRESHOLD EXCEEDED ({crowd_count}/{CFG['threshold']}) !!",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)


# ════════════════════════════════════════════════════════════════
#  FRAME GENERATOR
# ════════════════════════════════════════════════════════════════
def generate_frames():
    global _alert_sent

    proc_count = 0
    fps_timer  = time.time()
    fps_val    = 0.0
    skip_count = 0

    enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), CFG["jpeg_quality"]]

    while True:
        try:
            frame = _frame_q.get(timeout=1.0)
        except queue.Empty:
            continue

        skip_count += 1

        # FPS tracking
        proc_count += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            fps_val    = proc_count / elapsed
            proc_count = 0
            fps_timer  = time.time()

        # skip frames for speed — but still stream them
        if skip_count % CFG["frame_skip"] != 0:
            _, buf = cv2.imencode(".jpg", frame, enc_params)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
            continue

        # ── DETECT + TRACK ───────────────────────────────────
        detections      = detector.detect(frame)
        ids, tracks     = tracker.update(detections, frame)
        crowd_count     = len(ids)

        # ── SUSPICIOUS ANALYSIS ──────────────────────────────
        h, w = frame.shape[:2]
        analysis = analyser.analyse(
            tracks, crowd_count, w, h, context=CFG["context"]
        )

        # ── HEATMAP ──────────────────────────────────────────
        _update_heatmap(tracks, w, h)

        # ── ALERT LOGIC ──────────────────────────────────────
        crowd_alert = crowd_count > CFG["threshold"]
        any_alert   = crowd_alert or analysis["level"] in ("WARNING", "CRITICAL")

        with _state_lock:
            s = _state
            s["crowd_count"]        = crowd_count
            s["alert"]              = any_alert
            s["fps"]                = round(fps_val, 1)
            s["running_count"]      = analysis["running_count"]
            s["hotspot"]            = analysis["hotspot"]
            s["surge"]              = analysis["surge"]
            s["scatter"]            = analysis["scatter"]
            s["direction_conflict"] = analysis["direction_conflict"]
            s["loitering_count"]    = len(analysis["loitering_ids"])
            s["level"]              = analysis["level"]
            s["summary"]            = analysis["summary"]
            if crowd_count > s["max_people"]:
                s["max_people"] = crowd_count
            '''if any_alert:
                s["alert_count"] += 1'''

        save_data(crowd_count, any_alert, fps_val,
                  analysis["level"], analysis["summary"])

        if any_alert and not _alert_sent:
            msg = (
                f"CrowdSense Alert [{analysis['level']}]\n"
                f"People: {crowd_count} | Threshold: {CFG['threshold']}\n"
                f"Status: {analysis['summary']}\n"
                f"Context: {CFG['context']}"
            )
            if any_alert and not _alert_sent:
                threading.Thread(
                    target=send_alert,
                    args=(msg,),
                    kwargs={"level": analysis["level"], "channels": ALERT_CHANNELS},
                    daemon=True
                ).start()
                _alert_sent = True
                with _state_lock:
                    _state["alert_count"] += 1
        elif not any_alert:
            _alert_sent = False

        # ── DRAW ─────────────────────────────────────────────
        _draw(frame, tracks, analysis, crowd_count, fps_val)

        # ── ENCODE ───────────────────────────────────────────
        _, buf = cv2.imencode(".jpg", frame, enc_params)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")


# ════════════════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════════════════
@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/count")
def get_count():
    with _state_lock:
        return jsonify(dict(_state))


@app.route("/history")
def history():
    n = int(request.args.get("n", 60))
    return jsonify(get_history(n))


@app.route("/stats")
def stats():
    base = get_stats()
    with _state_lock:
        base["max_people"] = _state["max_people"]
        base["fps"]        = _state["fps"]
        base["context"]    = _state["context"]
        base["threshold"]  = _state["threshold"]
    return jsonify(base)


@app.route("/heatmap")
def heatmap():
    with _heatmap_lock:
        grid = _heatmap.tolist()
    return jsonify({"grid": grid, "size": HEATMAP_GRID})


@app.route("/config", methods=["POST"])
def update_config():
    """Update threshold or context at runtime without restart."""
    data = request.get_json(force=True)
    if "threshold" in data:
        CFG["threshold"] = int(data["threshold"])
        _state["threshold"] = CFG["threshold"]
    if "context" in data and data["context"] in ("normal", "festival", "night"):
        CFG["context"] = data["context"]
        _state["context"] = CFG["context"]
    return jsonify({"ok": True, "config": CFG})


@app.route("/health")
def health():
    return jsonify({
        "status":    "ok",
        "camera":    cap.isOpened(),
        "context":   CFG["context"],
        "threshold": CFG["threshold"],
    })


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"[Server] Context : {CFG['context']}")
    print(f"[Server] Threshold: {CFG['threshold']}")
    print(f"[Server] Alerts   : {ALERT_CHANNELS}")
    print("[Server] Running at http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)
