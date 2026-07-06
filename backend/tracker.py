from deep_sort_realtime.deepsort_tracker import DeepSort

class PersonTracker:
    def __init__(self, max_age=60, n_init=1):
        self.tracker = DeepSort(
            max_age=60,
            n_init=1,
            max_iou_distance=0.9,
            nn_budget=100
        )

    def update(self, detections, frame):
        formatted = []
        for det in detections:
            x1, y1, x2, y2, conf = det
            w, h = x2 - x1, y2 - y1
            formatted.append(([x1, y1, w, h], conf, "person"))

        tracks = self.tracker.update_tracks(formatted, frame=frame)

        active_ids = [t.track_id for t in tracks if t.is_confirmed()]
        
        # DEBUG - remove after fixing
        print(f"[TRACKER] Raw tracks: {len(tracks)} | Confirmed: {len(active_ids)}")
        
        return active_ids, tracks