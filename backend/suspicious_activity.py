"""
suspicious_activity.py
----------------------
AI-powered suspicious activity detection using ONLY tracking data.
No extra model required. Works on top of YOLOv8 + DeepSORT.

DETECTORS:
  1. PANIC / RUNNING       - multiple people moving fast simultaneously
  2. CROWD SURGE           - rapid count increase in short window
  3. DENSITY HOTSPOT       - too many people in one zone
  4. LOITERING             - person stationary too long (suspicious individual)
  5. CROWD SCATTER         - sudden rapid decrease (panic dispersal)
  6. DIRECTION CONFLICT    - people moving in opposite directions (pushing)

CONTEXT-AWARE:
  The analyser accepts a 'context' param ('festival', 'normal', 'night')
  so at a mandir on a festival day, running thresholds are relaxed and
  surge thresholds are increased — so normal busy crowds don't false-alarm.
"""

import math
import time
from collections import deque


# ═══════════════════════════════════════════════════════════════
#  RUNNING / PANIC DETECTOR
# ═══════════════════════════════════════════════════════════════
class RunningDetector:
    SPEED_THRESHOLDS = {
        "normal":  18,
        "festival": 30,   # relaxed — movement is expected
        "night":   14,
    }
    GROUP_THRESHOLD = 3   # N or more people running = panic

    def __init__(self):
        self._prev: dict[int, tuple[int, int]] = {}
        self._speeds: dict[int, float] = {}

    def update(self, tracks, context="normal"):
        speed_thresh = self.SPEED_THRESHOLDS.get(context, 18)
        running_ids = []
        speed_map = {}

        for track in tracks:
            if not track.is_confirmed():
                continue
            tid = track.track_id
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if tid in self._prev:
                px, py = self._prev[tid]
                speed = math.hypot(cx - px, cy - py)
                speed_map[tid] = speed
                if speed > speed_thresh:
                    running_ids.append(tid)
            self._prev[tid] = (cx, cy)

        # clean stale IDs
        active = {t.track_id for t in tracks if t.is_confirmed()}
        self._prev = {k: v for k, v in self._prev.items() if k in active}
        self._speeds = speed_map

        panic = len(running_ids) >= self.GROUP_THRESHOLD
        return running_ids, len(running_ids), panic, speed_map


# ═══════════════════════════════════════════════════════════════
#  CROWD SURGE DETECTOR
# ═══════════════════════════════════════════════════════════════
class SurgeDetector:
    WINDOW = 30   # frames

    SURGE_THRESHOLDS = {
        "normal":   4,
        "festival": 10,   # higher tolerance on busy days
        "night":    3,
    }
    SCATTER_THRESHOLD = 4   # sudden drop = panic scatter

    def __init__(self):
        self._history: deque[int] = deque(maxlen=self.WINDOW)

    def update(self, crowd_count, context="normal"):
        self._history.append(crowd_count)
        if len(self._history) < self.WINDOW:
            return False, False

        surge_thresh   = self.SURGE_THRESHOLDS.get(context, 4)
        delta          = self._history[-1] - self._history[0]
        surge          = delta >= surge_thresh
        scatter        = delta <= -self.SCATTER_THRESHOLD   # sudden drop

        return surge, scatter


# ═══════════════════════════════════════════════════════════════
#  DENSITY HOTSPOT DETECTOR
# ═══════════════════════════════════════════════════════════════
class DensityDetector:
    GRID = 4   # 4×4 grid of zones

    DENSITY_THRESHOLDS = {
        "normal":   3,
        "festival": 6,
        "night":    2,
    }

    def update(self, tracks, frame_w, frame_h, context="normal"):
        thresh = self.DENSITY_THRESHOLDS.get(context, 3)
        cw, ch = frame_w // self.GRID, frame_h // self.GRID
        grid = [[0] * self.GRID for _ in range(self.GRID)]

        for track in tracks:
            if not track.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            gx = min(cx // cw, self.GRID - 1)
            gy = min(cy // ch, self.GRID - 1)
            grid[gy][gx] += 1

        max_val, hotspot_cell = 0, None
        for gy in range(self.GRID):
            for gx in range(self.GRID):
                if grid[gy][gx] > max_val:
                    max_val = grid[gy][gx]
                    hotspot_cell = (gx, gy)

        if max_val >= thresh and hotspot_cell:
            gx, gy = hotspot_cell
            rect = (gx * cw, gy * ch, (gx + 1) * cw, (gy + 1) * ch)
            return True, rect, max_val

        return False, None, max_val


# ═══════════════════════════════════════════════════════════════
#  LOITERING DETECTOR
# ═══════════════════════════════════════════════════════════════
class LoiteringDetector:
    LOITER_SECONDS  = 45
    MOVE_THRESHOLD  = 20
    SAMPLE_INTERVAL = 2.0

    def __init__(self):
        self._entry:        dict[int, float]           = {}
        self._anchors:      dict[int, tuple[int, int]] = {}
        self._last_sample:  dict[int, float]           = {}
        self._loitering:    set[int]                   = set()

    def update(self, tracks):
        now = time.time()
        active_ids = set()
        info = []

        for track in tracks:
            if not track.is_confirmed():
                continue
            tid = track.track_id
            active_ids.add(tid)
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if tid not in self._entry:
                self._entry[tid]      = now
                self._anchors[tid]    = (cx, cy)
                self._last_sample[tid]= now
                continue

            if now - self._last_sample[tid] >= self.SAMPLE_INTERVAL:
                ax, ay = self._anchors[tid]
                if math.hypot(cx - ax, cy - ay) >= self.MOVE_THRESHOLD:
                    self._entry[tid]   = now
                    self._anchors[tid] = (cx, cy)
                self._last_sample[tid] = now

            dwell = now - self._entry[tid]
            if dwell >= self.LOITER_SECONDS:
                self._loitering.add(tid)
                info.append((tid, (x1, y1, x2, y2), int(dwell)))
            else:
                self._loitering.discard(tid)

        gone = set(self._entry) - active_ids
        for tid in gone:
            for d in (self._entry, self._anchors, self._last_sample):
                d.pop(tid, None)
            self._loitering.discard(tid)

        return self._loitering, info


# ═══════════════════════════════════════════════════════════════
#  DIRECTION CONFLICT DETECTOR  (pushing / opposing flows)
# ═══════════════════════════════════════════════════════════════
class DirectionConflictDetector:
    MIN_SPEED   = 8    # ignore slow-moving people
    MIN_PEOPLE  = 4    # need at least this many moving to detect conflict

    def __init__(self):
        self._prev: dict[int, tuple[int, int]] = {}

    def update(self, tracks):
        vectors = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            tid = track.track_id
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if tid in self._prev:
                px, py = self._prev[tid]
                dx, dy = cx - px, cy - py
                speed = math.hypot(dx, dy)
                if speed >= self.MIN_SPEED:
                    vectors.append((dx / speed, dy / speed))
            self._prev[tid] = (cx, cy)

        if len(vectors) < self.MIN_PEOPLE:
            return False

        # check if significant portion move in opposite directions
        # compare each vector dot product with first; if many are < -0.5 = conflict
        ref = vectors[0]
        opposites = sum(1 for v in vectors[1:] if ref[0]*v[0] + ref[1]*v[1] < -0.5)
        conflict = opposites >= max(2, len(vectors) // 3)

        active = {t.track_id for t in tracks if t.is_confirmed()}
        self._prev = {k: v for k, v in self._prev.items() if k in active}

        return conflict


# ═══════════════════════════════════════════════════════════════
#  UNIFIED ANALYSER
# ═══════════════════════════════════════════════════════════════
class SuspiciousActivityAnalyser:
    """
    Main interface. Call analyse() every frame.

    context:
      "normal"   - default settings
      "festival" - relaxed thresholds (mandir, mela, events)
      "night"    - tighter thresholds
    """

    def __init__(self):
        self.running   = RunningDetector()
        self.surge     = SurgeDetector()
        self.density   = DensityDetector()
        self.loitering = LoiteringDetector()
        self.direction = DirectionConflictDetector()

    def analyse(self, tracks, crowd_count, frame_w=640, frame_h=480,
                context="normal") -> dict:
        running_ids, running_count, panic, speed_map = \
            self.running.update(tracks, context)

        surge, scatter = self.surge.update(crowd_count, context)

        hotspot, hotspot_rect, hotspot_density = \
            self.density.update(tracks, frame_w, frame_h, context)

        loiter_ids, loiter_info = self.loitering.update(tracks)

        direction_conflict = self.direction.update(tracks)

        # severity scoring
        severity = 0
        if panic:             severity += 3
        if direction_conflict:severity += 3
        if surge:             severity += 2
        if scatter:           severity += 2
        if hotspot:           severity += 1
        if loiter_ids:        severity += 1

        level = "CRITICAL" if severity >= 5 else \
                "WARNING"  if severity >= 2 else \
                "NORMAL"

        # human summary
        parts = []
        if panic:              parts.append(f"PANIC ({running_count} running)")
        if direction_conflict: parts.append("DIRECTION CONFLICT (pushing)")
        if surge:              parts.append("CROWD SURGE")
        if scatter:            parts.append("SUDDEN SCATTER")
        if hotspot:            parts.append(f"DENSITY HOTSPOT ({hotspot_density} people/zone)")
        if loiter_ids:         parts.append(f"LOITERING ({len(loiter_ids)} person(s))")
        summary = " | ".join(parts) if parts else "Normal"

        any_suspicious = bool(parts)

        return {
            "running_ids":       running_ids,
            "running_count":     running_count,
            "panic":             panic,
            "surge":             surge,
            "scatter":           scatter,
            "hotspot":           hotspot,
            "hotspot_rect":      hotspot_rect,
            "hotspot_density":   hotspot_density,
            "loitering_ids":     loiter_ids,
            "loitering_info":    loiter_info,
            "direction_conflict":direction_conflict,
            "any_suspicious":    any_suspicious,
            "severity":          severity,
            "level":             level,
            "summary":           summary,
            "context":           context,
        }
