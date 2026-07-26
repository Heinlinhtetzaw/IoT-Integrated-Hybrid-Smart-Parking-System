"""Calibration workflows for detector-specific runtime settings."""

import numpy as np


class TraditionalCalibration:
    """Collect labelled pixel-count samples and recommend safe slot thresholds."""

    def __init__(self, frames_per_capture=30):
        self.frames_per_capture = max(1, int(frames_per_capture))
        self.samples = {"empty": {}, "occupied": {}}
        self.capture_label = None
        self.capture_slot_ids = set()
        self.remaining_frames = 0

    @property
    def capturing(self):
        return self.capture_label is not None

    def start_capture(self, label, slot_ids):
        if label not in self.samples:
            raise ValueError("label must be 'empty' or 'occupied'")
        self.capture_label = label
        self.capture_slot_ids = {str(current_id) for current_id in slot_ids}
        self.remaining_frames = self.frames_per_capture

    def ingest(self, results):
        """Record one detector result set and report when a capture completes."""
        if not self.capturing:
            return False

        scores = {result["slot_id"]: int(result["score"]) for result in results}
        for current_id in self.capture_slot_ids:
            if current_id in scores:
                self.samples[self.capture_label].setdefault(current_id, []).append(scores[current_id])

        self.remaining_frames -= 1
        if self.remaining_frames > 0:
            return False

        self.capture_label = None
        self.capture_slot_ids = set()
        self.remaining_frames = 0
        return True

    def suggestion_for(self, slot_id):
        empty_scores = self.samples["empty"].get(str(slot_id), [])
        occupied_scores = self.samples["occupied"].get(str(slot_id), [])
        if not empty_scores or not occupied_scores:
            return None

        empty_upper = int(round(np.percentile(empty_scores, 95)))
        occupied_lower = int(round(np.percentile(occupied_scores, 5)))
        if occupied_lower <= empty_upper:
            return {"ready": False, "threshold": None}
        return {
            "ready": True,
            "threshold": int(round((empty_upper + occupied_lower) / 2)),
        }

    def suggestions(self, slots):
        return {
            str(slot.get("id", f"P{index + 1}")): self.suggestion_for(slot.get("id", f"P{index + 1}"))
            for index, slot in enumerate(slots)
        }

    def global_suggestion(self, slots):
        """Return the median of valid slot recommendations, if any."""
        ready_thresholds = [
            suggestion["threshold"]
            for suggestion in self.suggestions(slots).values()
            if suggestion and suggestion["ready"]
        ]
        if not ready_thresholds:
            return None
        return int(round(np.median(ready_thresholds)))

    def apply(self, slots):
        """Persist valid recommendations on their individual slot records."""
        changed = []
        for index, slot in enumerate(slots):
            current_id = str(slot.get("id", f"P{index + 1}"))
            suggestion = self.suggestion_for(current_id)
            if suggestion and suggestion["ready"]:
                slot["traditional_threshold"] = suggestion["threshold"]
                changed.append(current_id)
        return changed
