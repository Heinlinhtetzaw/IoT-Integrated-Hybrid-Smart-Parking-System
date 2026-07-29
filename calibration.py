"""Calibration workflows and persistence for Traditional detection settings."""

import json
from pathlib import Path

import numpy as np


class TraditionalCalibration:
    """Collect global labelled density samples and recommend one safe threshold."""

    def __init__(self, frames_per_capture=30):
        self.frames_per_capture = max(1, int(frames_per_capture))
        self.samples = {"empty": [], "occupied": []}
        self.sampled_slot_ids = {"empty": set(), "occupied": set()}
        self.capture_label = None
        self.capture_slot_ids = set()
        self.remaining_frames = 0

    @property
    def capturing(self):
        return self.capture_label is not None

    def reset(self):
        """Discard prior evidence before starting a new calibration session."""
        self.samples = {"empty": [], "occupied": []}
        self.sampled_slot_ids = {"empty": set(), "occupied": set()}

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

        scores = {
            result["slot_id"]: int(result.get("normalized_score", result["score"]))
            for result in results
        }
        for current_id in self.capture_slot_ids:
            if current_id in scores:
                self.samples[self.capture_label].append(scores[current_id])
                self.sampled_slot_ids[self.capture_label].add(current_id)

        self.remaining_frames -= 1
        if self.remaining_frames > 0:
            return False

        self.capture_label = None
        self.capture_slot_ids = set()
        self.remaining_frames = 0
        return True

    def recommendation(self):
        """Return the safe global threshold derived from labelled density pools."""
        empty_scores = self.samples["empty"]
        occupied_scores = self.samples["occupied"]
        if not empty_scores or not occupied_scores:
            return None

        empty_upper = int(round(np.percentile(empty_scores, 95)))
        occupied_lower = int(round(np.percentile(occupied_scores, 5)))
        if occupied_lower <= empty_upper:
            return {
                "ready": False,
                "threshold": None,
                "empty_upper": empty_upper,
                "occupied_lower": occupied_lower,
                "empty_range": (min(empty_scores), max(empty_scores)),
                "occupied_range": (min(occupied_scores), max(occupied_scores)),
            }
        return {
            "ready": True,
            "threshold": int(round((empty_upper + occupied_lower) / 2)),
            "empty_upper": empty_upper,
            "occupied_lower": occupied_lower,
        }

    def global_suggestion(self):
        recommendation = self.recommendation()
        return recommendation["threshold"] if recommendation and recommendation["ready"] else None

    def sample_summary(self):
        """Return display-ready counts without exposing the raw sample arrays."""
        return {
            label: {
                "slots": len(self.sampled_slot_ids[label]),
                "frames": len(self.samples[label]),
            }
            for label in self.samples
        }


def load_global_threshold(path):
    """Load the last applied global density threshold, if it is valid."""
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle).get("global_density_threshold")
        return max(0, int(value)) if value is not None else None
    except (OSError, ValueError, json.JSONDecodeError, AttributeError):
        return None


def save_global_threshold(path, threshold):
    """Persist the administrator-applied global density threshold."""
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump({"global_density_threshold": max(0, int(threshold))}, handle, indent=2)
        handle.write("\n")
