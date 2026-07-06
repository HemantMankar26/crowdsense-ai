"""
data_logger.py
--------------
Logs crowd data to CSV and keeps an in-memory ring buffer for the API.
"""

import csv
import os
from datetime import datetime

CSV_PATH = os.path.join(os.getcwd(), "crowd_data.csv")

_frame_no  = 0
_buffer    = []          # in-memory ring buffer (last 500 records)
_MAX_BUF   = 500


def save_data(count: int, alert: bool = False, fps: float = 0.0,
              level: str = "NORMAL", summary: str = "Normal"):
    global _frame_no

    write_header = not os.path.exists(CSV_PATH) or _frame_no == 0
    _frame_no += 1

    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["frame", "timestamp", "count", "alert", "fps",
                              "level", "summary"])
        writer.writerow([
            _frame_no,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            count, int(alert), round(fps, 1), level, summary
        ])

    record = {
        "frame": _frame_no,
        "time":  datetime.now().strftime("%H:%M:%S"),
        "count": count,
        "alert": alert,
        "fps":   round(fps, 1),
        "level": level,
    }
    _buffer.append(record)
    if len(_buffer) > _MAX_BUF:
        _buffer.pop(0)


def get_history(n: int = 60) -> list:
    return _buffer[-n:]


def get_stats() -> dict:
    if not _buffer:
        return {"total_frames": 0, "avg_count": 0, "max_count": 0,
                "min_count": 0, "alert_count": 0}
    counts = [r["count"] for r in _buffer]
    return {
        "total_frames": _frame_no,
        "avg_count":    round(sum(counts) / len(counts), 2),
        "max_count":    max(counts),
        "min_count":    min(counts),
        "alert_count":  sum(1 for r in _buffer if r["alert"]),
    }


def get_heatmap_data(frame_w: int = 640, frame_h: int = 480,
                     grid: int = 8) -> list[list[int]]:
    """Returns a grid×grid matrix of zero (placeholder for frontend heatmap)."""
    return [[0] * grid for _ in range(grid)]
