"""
tracker.py
----------
DeepSORT-based multi-person tracker.
Assigns stable unique IDs to each detected person across frames.
"""

from deep_sort_realtime.deepsort_tracker import DeepSort


class PersonTracker:
    """
    Wraps DeepSORT tracker.
    max_age   : frames to keep a track alive with no detection
    n_init    : frames needed before a track is confirmed
    """

    def __init__(self, max_age=30, n_init=3):
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=0.7,
            nn_budget=100
        )

    def update(self, detections, frame):
        """
        Update tracks with new detections.
        Returns (active_ids, tracks)
          active_ids : list of confirmed track IDs
          tracks     : raw DeepSORT track objects (for bbox access)
        """
        formatted = []
        for det in detections:
            x1, y1, x2, y2, conf = det
            w = x2 - x1
            h = y2 - y1
            formatted.append(([x1, y1, w, h], conf, "person"))

        tracks = self.tracker.update_tracks(formatted, frame=frame)

        active_ids = [
            t.track_id for t in tracks if t.is_confirmed()
        ]
        return active_ids, tracks
