"""
server.py — CrowdSense AI Backend
===================================
Endpoints:
  GET /video_feed              MJPEG live stream with annotations
  GET /count                   Live stats JSON
  GET /history?n=60            Last N data points
  GET /stats                   Session aggregate stats
  GET /heatmap                 Crowd density heatmap image
  POST /festival_mode          Toggle festival mode  {"enabled": true/false}
  GET /health                  Health check

Run:
    python server.py

Then open frontend/index.html in your browser.
"""

import os, time, math, queue, threading, io
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file
from flask_cors import CORS

from detector           import PersonDetector
from tracker            import PersonTracker
from alert              import send_alert
from data_logger        import save_data, get_history, get_stats
from suspicious_activity import SuspiciousActivityAnalyser

# ════════════════════════════════════════════════════
#  CONFIG — edit these or set in .env
# ════════════════════════════════════════════════════
CAMERA_INDEX     = 0       # 0 = default webcam, 1 = external
FRAME_W          = 640
FRAME_H          = 480
CAMERA_FPS       = 20
CROWD_THRESHOLD  = 5       # people count to trigger crowd alert
FRAME_SKIP       = 3       # process 1 of every N captured frames
JPEG_QUALITY     = 65      # 0–100 (lower = faster streaming)
ALERT_CHANNELS   = ["telegram"]   # add "whatsapp" if configured
SAVE_EVERY       = 10      # log to CSV every N processed frames

# ════════════════════════════════════════════════════
#  FLASK
# ════════════════════════════════════════════════════
app = Flask(__name__)
CORS(app)

# ════════════════════════════════════════════════════
#  MODELS
# ════════════════════════════════════════════════════
print("[Server] Loading models …")
detector = PersonDetector(model_path="yolov8n.pt", confidence=0.5)
tracker  = PersonTracker(max_age=30, n_init=3)
analyser = SuspiciousActivityAnalyser()
print("[Server] Models ready.")

# ════════════════════════════════════════════════════
#  CAMERA — dedicated capture thread eliminates lag
# ════════════════════════════════════════════════════
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

_frame_q: queue.Queue = queue.Queue(maxsize=2)

def _capture_loop():
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        if _frame_q.full():
            try: _frame_q.get_nowait()
            except queue.Empty: pass
        _frame_q.put(frame)

threading.Thread(target=_capture_loop, daemon=True, name="capture").start()

# ════════════════════════════════════════════════════
#  HEATMAP ACCUMULATOR
# ════════════════════════════════════════════════════
_heatmap_acc  = np.zeros((FRAME_H, FRAME_W), dtype=np.float32)
_heatmap_lock = threading.Lock()

def _update_heatmap(tracks):
    with _heatmap_lock:
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx = min(max((x1 + x2) // 2, 0), FRAME_W - 1)
            cy = min(max((y1 + y2) // 2, 0), FRAME_H - 1)
            cv2.circle(_heatmap_acc, (cx, cy), 40, 1, -1)
        # slow decay so old positions fade
        _heatmap_acc *= 0.98

# ════════════════════════════════════════════════════
#  SHARED STATE
# ════════════════════════════════════════════════════
_lock  = threading.Lock()
_state = {
    "crowd_count":     0,
    "alert":           False,
    "suspicious":      False,
    "suspicious_msg":  "Normal",
    "severity":        0,
    "fps":             0.0,
    "alert_count":     0,
    "max_people":      0,
    "running_count":   0,
    "hotspot":         False,
    "surge":           False,
    "loitering_count": 0,
    "directional_panic": False,
    "festival_mode":   False,
}
_alert_sent = False

# ════════════════════════════════════════════════════
#  DRAWING
# ════════════════════════════════════════════════════
SEV_COLORS = [(50,50,50), (0,165,255), (0,100,255), (0,0,255)]

def _draw_tracks(frame, tracks, analysis):
    running  = set(analysis["running_ids"])
    loitering = analysis["loitering_ids"]

    for t in tracks:
        if not t.is_confirmed():
            continue
        tid = t.track_id
        x1, y1, x2, y2 = map(int, t.to_ltrb())

        if tid in running:
            color, label = (0, 165, 255), f"RUN #{tid}"
        elif tid in loitering:
            color, label = (0, 0, 255),   f"LOITER #{tid}"
        else:
            color, label = (0, 220, 100), f"#{tid}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # hotspot zone
    if analysis["hotspot"] and analysis["hotspot_rect"]:
        hx1, hy1, hx2, hy2 = analysis["hotspot_rect"]
        ov = frame.copy()
        cv2.rectangle(ov, (hx1, hy1), (hx2, hy2), (0, 0, 255), -1)
        cv2.addWeighted(ov, 0.2, frame, 0.8, 0, frame)
        cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 0, 255), 2)
        cv2.putText(frame, "HOTSPOT", (hx1 + 4, hy1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def _draw_hud(frame, count, fps, analysis):
    sev   = analysis["severity"]
    color = SEV_COLORS[sev]
    h, w  = frame.shape[:2]

    # top bar
    cv2.rectangle(frame, (0, 0), (w, 110), (10, 10, 15), -1)
    cv2.line(frame, (0, 110), (w, 110), (50, 50, 60), 1)

    cv2.putText(frame, f"PEOPLE: {count}",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 230, 80), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (220, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 230, 0), 2)

    mode_tag = "[FESTIVAL MODE]" if analysis["festival_mode"] else ""
    cv2.putText(frame, f"STATUS: {analysis['summary']}  {mode_tag}",
                (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    if count > CROWD_THRESHOLD:
        cv2.putText(frame, ">>> CROWD ALERT <<<",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    # severity badge (top-right)
    sev_labels = ["NORMAL", "WARNING", "ALERT", "CRITICAL"]
    badge_col  = [(30,160,30), (0,165,255), (0,80,255), (0,0,200)]
    bx = w - 130
    cv2.rectangle(frame, (bx, 5), (w - 5, 40), badge_col[sev], -1)
    cv2.putText(frame, sev_labels[sev], (bx + 6, 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

# ════════════════════════════════════════════════════
#  FRAME GENERATOR (MJPEG)
# ════════════════════════════════════════════════════
_enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

def generate_frames():
    global _alert_sent
    proc_n    = 0
    fps_timer = time.time()
    fps_val   = 0.0
    log_n     = 0

    while True:
        try:
            frame = _frame_q.get(timeout=1.0)
        except queue.Empty:
            continue

        proc_n += 1

        # FPS
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            fps_val   = proc_n / elapsed
            proc_n    = 0
            fps_timer = time.time()

        # skip frames for speed but still stream
        if proc_n % FRAME_SKIP != 0:
            _, buf = cv2.imencode(".jpg", frame, _enc_params)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + buf.tobytes() + b"\r\n")
            continue

        # ── detect + track ──────────────────────────────
        detections      = detector.detect(frame)
        ids, tracks     = tracker.update(detections, frame)
        crowd_count     = len(ids)
        h, w            = frame.shape[:2]
        analysis        = analyser.analyse(tracks, crowd_count, w, h)

        _update_heatmap(tracks)

        crowd_alert = crowd_count > CROWD_THRESHOLD
        any_alert   = crowd_alert or analysis["any_suspicious"]

        # ── state ───────────────────────────────────────
        with _lock:
            s = _state
            s["crowd_count"]       = crowd_count
            s["alert"]             = any_alert
            s["suspicious"]        = analysis["any_suspicious"]
            s["suspicious_msg"]    = analysis["summary"]
            s["severity"]          = analysis["severity"]
            s["fps"]               = round(fps_val, 1)
            s["running_count"]     = analysis["running_count"]
            s["hotspot"]           = analysis["hotspot"]
            s["surge"]             = analysis["surge"]
            s["loitering_count"]   = len(analysis["loitering_ids"])
            s["directional_panic"] = analysis["directional_panic"]
            s["festival_mode"]     = analysis["festival_mode"]
            if crowd_count > s["max_people"]:
                s["max_people"] = crowd_count
            if any_alert:
                s["alert_count"] += 1

        # ── log ─────────────────────────────────────────
        log_n += 1
        if log_n % SAVE_EVERY == 0:
            save_data(crowd_count, any_alert, analysis["any_suspicious"], fps_val)

        # ── alert ────────────────────────────────────────
        if any_alert and not _alert_sent:
            msg = (
                f"\u26a0\ufe0f CROWDSENSE ALERT\n"
                f"People: {crowd_count}\n"
                f"Status: {analysis['summary']}\n"
                f"Severity: {analysis['severity']}/3"
            )
            threading.Thread(target=send_alert, args=(msg, ALERT_CHANNELS),
                             daemon=True).start()
            _alert_sent = True
        elif not any_alert:
            _alert_sent = False

        # ── draw ─────────────────────────────────────────
        _draw_tracks(frame, tracks, analysis)
        _draw_hud(frame, crowd_count, fps_val, analysis)

        # ── encode ───────────────────────────────────────
        _, buf = cv2.imencode(".jpg", frame, _enc_params)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + buf.tobytes() + b"\r\n")


# ════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/count")
def get_count():
    with _lock:
        return jsonify(dict(_state))


@app.route("/history")
def history():
    n = int(request.args.get("n", 60))
    return jsonify(get_history(n))


@app.route("/stats")
def stats():
    base = get_stats()
    with _lock:
        base["max_people"]   = _state["max_people"]
        base["fps"]          = _state["fps"]
        base["festival_mode"]= _state["festival_mode"]
    return jsonify(base)


@app.route("/heatmap")
def heatmap():
    """Returns a live crowd density heatmap as JPEG."""
    with _heatmap_lock:
        acc = _heatmap_acc.copy()

    norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    _, buf = cv2.imencode(".jpg", colored,
                          [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.route("/festival_mode", methods=["POST"])
def festival_mode():
    data    = request.get_json(force=True)
    enabled = bool(data.get("enabled", False))
    analyser.set_festival_mode(enabled)
    with _lock:
        _state["festival_mode"] = enabled
    return jsonify({"festival_mode": enabled})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "camera": cap.isOpened()})


# ════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════
if __name__ == "__main__":
    print("[Server] CrowdSense AI started  →  http://0.0.0.0:5000")
    print("[Server] Open  frontend/index.html  in your browser")
    app.run(host="0.0.0.0", port=5000, threaded=True)
