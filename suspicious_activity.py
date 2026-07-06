"""
suspicious_activity.py
-----------------------
AI-based suspicious behaviour detection using only tracking data
(no extra model required beyond YOLOv8 + DeepSORT).

Detects 5 behaviour types:
  1. RUNNING / PANIC    – person moves faster than speed threshold
  2. CROWD SURGE        – rapid count increase over N frames
  3. DENSITY HOTSPOT    – too many people in one grid zone
  4. LOITERING          – person barely moves for too long
  5. DIRECTIONAL PANIC  – majority suddenly moving same direction (stampede signal)

SMART CONTEXT MODE:
  Festival / event mode raises all thresholds automatically so
  normal crowd growth does NOT trigger false alerts.
  Toggle via: analyser.set_festival_mode(True/False)
"""

import math
import time
from collections import deque


# ──────────────────────────────────────────────────────────────────────────────
#  1. Running / Panic Detector
# ──────────────────────────────────────────────────────────────────────────────
class RunningDetector:
    """
    Flags individuals whose centroid moves faster than SPEED_THRESHOLD px/frame.
    In festival mode threshold is raised (more movement is normal).
    """
    SPEED_NORMAL   = 20   # px/frame
    SPEED_FESTIVAL = 35   # px/frame – higher tolerance

    def __init__(self):
        self._prev: dict[int, tuple] = {}
        self.festival = False

    @property
    def threshold(self):
        return self.SPEED_FESTIVAL if self.festival else self.SPEED_NORMAL

    def update(self, tracks):
        """Returns (running_ids, count)"""
        running_ids = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if tid in self._prev:
                px, py = self._prev[tid]
                speed = math.hypot(cx - px, cy - py)
                if speed > self.threshold:
                    running_ids.append(tid)

            self._prev[tid] = (cx, cy)

        # remove IDs that left frame
        active = {t.track_id for t in tracks if t.is_confirmed()}
        self._prev = {k: v for k, v in self._prev.items() if k in active}

        return running_ids, len(running_ids)


# ──────────────────────────────────────────────────────────────────────────────
#  2. Crowd Surge Detector
# ──────────────────────────────────────────────────────────────────────────────
class SurgeDetector:
    """
    Triggers when count increases by SURGE_DELTA within WINDOW frames.
    Festival mode doubles the delta (gradual rise is expected).
    """
    WINDOW         = 30
    SURGE_NORMAL   = 5
    SURGE_FESTIVAL = 15   # festival crowds grow fast legitimately

    def __init__(self):
        self._history: deque = deque(maxlen=self.WINDOW)
        self.festival = False

    @property
    def delta(self):
        return self.SURGE_FESTIVAL if self.festival else self.SURGE_NORMAL

    def update(self, count: int) -> bool:
        self._history.append(count)
        if len(self._history) < self.WINDOW:
            return False
        return (self._history[-1] - self._history[0]) >= self.delta


# ──────────────────────────────────────────────────────────────────────────────
#  3. Density Hotspot Detector
# ──────────────────────────────────────────────────────────────────────────────
class DensityDetector:
    """
    Divides frame into GRID×GRID cells.
    Flags cells with >= MAX_PER_CELL people.
    Festival mode allows more per cell before flagging.
    """
    GRID              = 4
    MAX_NORMAL        = 3
    MAX_FESTIVAL      = 7

    def __init__(self):
        self.festival = False

    @property
    def max_per_cell(self):
        return self.MAX_FESTIVAL if self.festival else self.MAX_NORMAL

    def update(self, tracks, fw: int, fh: int):
        """Returns (hotspot_detected, hotspot_rect, density_grid)"""
        cw = max(fw // self.GRID, 1)
        ch = max(fh // self.GRID, 1)
        grid = [[0] * self.GRID for _ in range(self.GRID)]

        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx = min((x1 + x2) // 2, fw - 1)
            cy = min((y1 + y2) // 2, fh - 1)
            gx = min(cx // cw, self.GRID - 1)
            gy = min(cy // ch, self.GRID - 1)
            grid[gy][gx] += 1

        # find densest cell
        max_val, hotspot_cell = 0, None
        for gy in range(self.GRID):
            for gx in range(self.GRID):
                if grid[gy][gx] > max_val:
                    max_val = grid[gy][gx]
                    hotspot_cell = (gx, gy)

        if max_val >= self.max_per_cell and hotspot_cell:
            gx, gy = hotspot_cell
            rect = (gx * cw, gy * ch, (gx + 1) * cw, (gy + 1) * ch)
            return True, rect, grid

        return False, None, grid


# ──────────────────────────────────────────────────────────────────────────────
#  4. Loitering Detector
# ──────────────────────────────────────────────────────────────────────────────
class LoiteringDetector:
    """
    Flags a person who barely moves for LOITER_SECONDS.
    Useful for detecting unattended individuals or suspicious waiting.
    Festival mode extends time before flagging (people stand and watch).
    """
    LOITER_NORMAL   = 30   # seconds
    LOITER_FESTIVAL = 90   # seconds – standing in a queue is normal
    MOVE_THRESHOLD  = 15   # pixels – below = "not moving"
    SAMPLE_INTERVAL = 2.0  # seconds between samples

    def __init__(self):
        self._entry:       dict[int, float]  = {}
        self._anchors:     dict[int, tuple]  = {}
        self._last_sample: dict[int, float]  = {}
        self._loitering:   set               = set()
        self.festival = False

    @property
    def loiter_secs(self):
        return self.LOITER_FESTIVAL if self.festival else self.LOITER_NORMAL

    def update(self, tracks):
        """Returns (loitering_ids, info_list)
        info_list = [(track_id, bbox, dwell_seconds), ...]
        """
        now = time.time()
        active_ids = set()
        info = []

        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            active_ids.add(tid)
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if tid not in self._entry:
                self._entry[tid]       = now
                self._anchors[tid]     = (cx, cy)
                self._last_sample[tid] = now
                continue

            if now - self._last_sample[tid] >= self.SAMPLE_INTERVAL:
                ax, ay = self._anchors[tid]
                if math.hypot(cx - ax, cy - ay) >= self.MOVE_THRESHOLD:
                    self._entry[tid]   = now   # moved – reset clock
                    self._anchors[tid] = (cx, cy)
                self._last_sample[tid] = now

            dwell = now - self._entry[tid]
            if dwell >= self.loiter_secs:
                self._loitering.add(tid)
                info.append((tid, (x1, y1, x2, y2), int(dwell)))
            else:
                self._loitering.discard(tid)

        # cleanup
        for tid in set(self._entry) - active_ids:
            self._entry.pop(tid, None)
            self._anchors.pop(tid, None)
            self._last_sample.pop(tid, None)
            self._loitering.discard(tid)

        return self._loitering, info


# ──────────────────────────────────────────────────────────────────────────────
#  5. Directional Panic Detector (Stampede Signal)
# ──────────────────────────────────────────────────────────────────────────────
class DirectionalPanicDetector:
    """
    Detects when the majority of people suddenly move in the SAME direction
    — a key early warning sign of a stampede.
    Ignores this in festival mode unless speed is extreme.
    """
    WINDOW           = 10   # frames
    CONSENSUS_RATIO  = 0.70  # 70% moving same direction = panic
    MIN_SPEED        = 15   # px/frame to count as "moving"
    PANIC_SPEED      = 40   # px/frame to flag in festival mode

    def __init__(self):
        self._prev:    dict[int, tuple] = {}
        self._history: deque            = deque(maxlen=self.WINDOW)
        self.festival = False

    def _angle_bucket(self, dx, dy):
        """8-directional bucket (N, NE, E, SE, S, SW, W, NW)"""
        angle = math.degrees(math.atan2(dy, dx)) % 360
        return int((angle + 22.5) / 45) % 8

    def update(self, tracks):
        """Returns (panic_detected, dominant_direction_str)"""
        speed_threshold = self.PANIC_SPEED if self.festival else self.MIN_SPEED
        directions = []

        for t in tracks:
            if not t.is_confirmed():
                continue
            tid = t.track_id
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if tid in self._prev:
                px, py = self._prev[tid]
                dx, dy = cx - px, cy - py
                speed = math.hypot(dx, dy)
                if speed >= speed_threshold:
                    directions.append(self._angle_bucket(dx, dy))

            self._prev[tid] = (cx, cy)

        # cleanup
        active = {t.track_id for t in tracks if t.is_confirmed()}
        self._prev = {k: v for k, v in self._prev.items() if k in active}

        if len(directions) < 3:
            return False, ""

        from collections import Counter
        most_common, count = Counter(directions).most_common(1)[0]
        ratio = count / len(directions)

        dir_names = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
        dominant  = dir_names[most_common]

        if ratio >= self.CONSENSUS_RATIO:
            return True, dominant

        return False, ""


# ──────────────────────────────────────────────────────────────────────────────
#  Unified Analyser
# ──────────────────────────────────────────────────────────────────────────────
class SuspiciousActivityAnalyser:
    """
    Combines all 5 detectors.
    Call analyse() every frame.

    Festival / Event mode:
      analyser.set_festival_mode(True)   → raises all thresholds
      analyser.set_festival_mode(False)  → normal thresholds
    """

    RUNNING_GROUP_THRESHOLD = 3   # ≥ N running people = panic

    def __init__(self):
        self.running    = RunningDetector()
        self.surge      = SurgeDetector()
        self.density    = DensityDetector()
        self.loitering  = LoiteringDetector()
        self.direction  = DirectionalPanicDetector()
        self._festival  = False

    def set_festival_mode(self, enabled: bool):
        """Toggle festival/event mode (higher thresholds, fewer false alarms)."""
        self._festival = enabled
        for det in [self.running, self.surge, self.density,
                    self.loitering, self.direction]:
            det.festival = enabled
        print(f"[Analyser] Festival mode: {'ON' if enabled else 'OFF'}")

    @property
    def festival_mode(self):
        return self._festival

    def analyse(self, tracks, crowd_count: int,
                frame_w: int = 640, frame_h: int = 480) -> dict:
        """
        Returns result dict:
        {
          running_ids, running_count, panic,
          surge,
          hotspot, hotspot_rect, density_grid,
          loitering_ids, loitering_info,
          directional_panic, panic_direction,
          any_suspicious, severity, summary,
          festival_mode
        }
        Severity: 0=normal, 1=warning, 2=alert, 3=critical
        """
        running_ids, running_count = self.running.update(tracks)
        panic       = running_count >= self.RUNNING_GROUP_THRESHOLD
        surge       = self.surge.update(crowd_count)
        hotspot, hotspot_rect, density_grid = self.density.update(tracks, frame_w, frame_h)
        loiter_ids, loiter_info             = self.loitering.update(tracks)
        dir_panic, dir_name                 = self.direction.update(tracks)

        # severity scoring
        score = 0
        if running_count > 0:   score += 1
        if panic:               score += 2
        if surge:               score += 1
        if hotspot:             score += 1
        if loiter_ids:          score += 1
        if dir_panic:           score += 3   # strongest signal

        severity = min(score // 2, 3)

        any_suspicious = bool(panic or surge or hotspot or loiter_ids or dir_panic)

        parts = []
        if dir_panic:   parts.append(f"DIRECTIONAL PANIC ({dir_name})")
        if panic:       parts.append(f"PANIC RUNNING ({running_count})")
        if surge:       parts.append("CROWD SURGE")
        if hotspot:     parts.append("DENSITY HOTSPOT")
        if loiter_ids:  parts.append(f"LOITERING ({len(loiter_ids)})")
        summary = " | ".join(parts) if parts else "Normal"

        return {
            "running_ids":       running_ids,
            "running_count":     running_count,
            "panic":             panic,
            "surge":             surge,
            "hotspot":           hotspot,
            "hotspot_rect":      hotspot_rect,
            "density_grid":      density_grid,
            "loitering_ids":     loiter_ids,
            "loitering_info":    loiter_info,
            "directional_panic": dir_panic,
            "panic_direction":   dir_name,
            "any_suspicious":    any_suspicious,
            "severity":          severity,
            "summary":           summary,
            "festival_mode":     self._festival,
        }
