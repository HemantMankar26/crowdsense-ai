"""
data_logger.py
--------------
Logs per-frame crowd data to CSV and keeps an in-memory buffer
for the /history API endpoint.

CSV columns: frame, timestamp, count, alert, suspicious, fps
"""

import csv
import os
from datetime import datetime
from collections import deque

CSV_PATH = os.path.join(os.getcwd(), "crowd_data.csv")

_frame_no    = 0
_buffer: deque = deque(maxlen=500)   # last 500 frames in memory
_csv_header_written = False


def save_data(count: int, alert: bool = False,
              suspicious: bool = False, fps: float = 0.0):
    global _frame_no, _csv_header_written

    _frame_no += 1
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── CSV ──────────────────────────────────────────────
    write_header = not os.path.exists(CSV_PATH) or not _csv_header_written
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["frame", "timestamp", "count", "alert", "suspicious", "fps"])
            _csv_header_written = True
        w.writerow([_frame_no, ts, count, int(alert), int(suspicious), round(fps, 1)])

    # ── Memory buffer ─────────────────────────────────────
    _buffer.append({
        "frame":      _frame_no,
        "time":       datetime.now().strftime("%H:%M:%S"),
        "count":      count,
        "alert":      alert,
        "suspicious": suspicious,
        "fps":        round(fps, 1),
    })


def get_history(n: int = 60) -> list:
    """Return last N records."""
    return list(_buffer)[-n:]


def get_stats() -> dict:
    """Return aggregate statistics over recorded frames."""
    if not _buffer:
        return {}
    counts = [r["count"] for r in _buffer]
    alerts = sum(r["alert"] for r in _buffer)
    return {
        "total_frames": _frame_no,
        "avg_count":    round(sum(counts) / len(counts), 2),
        "max_count":    max(counts),
        "min_count":    min(counts),
        "alert_frames": alerts,
        "alert_rate":   round(alerts / max(_frame_no, 1) * 100, 1),
    }
