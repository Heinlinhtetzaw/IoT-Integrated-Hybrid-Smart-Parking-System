import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration import TraditionalCalibration, load_global_threshold, save_global_threshold
from detection import (
    BASE_MODEL_PATH,
    CAMERA_MODEL_PATH,
    VIDEO_MODEL_PATH,
    TraditionalDetectionEngine,
    YOLODetectionEngine,
    default_model_path_for_source,
    normalize_slots,
)


class _ArrayLike:
    def __init__(self, values):
        self.values = np.array(values, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Box:
    def __init__(self, xyxy, class_id=2, confidence=0.82):
        self.xyxy = [_ArrayLike(xyxy)]
        self.cls = [class_id]
        self.conf = [confidence]


class _Detections:
    names = {2: "car"}

    def __init__(self, boxes):
        self.boxes = boxes


class _Model:
    def __init__(self, detections):
        self.detections = detections
        self.calls = []

    def __call__(self, source, **kwargs):
        self.calls.append((source, kwargs))
        return [self.detections]


class FourPointRoiTests(unittest.TestCase):
    def test_source_specific_default_model_paths(self):
        self.assertEqual(default_model_path_for_source(1), CAMERA_MODEL_PATH)
        self.assertEqual(default_model_path_for_source(2), CAMERA_MODEL_PATH)
        self.assertEqual(default_model_path_for_source("data/parking-demo.mp4"), VIDEO_MODEL_PATH)

    def test_default_model_falls_back_to_base_model_when_preferred_model_is_absent(self):
        missing_camera_model = Path("missing-camera-model-for-test.pt")
        missing_video_model = Path("missing-video-model-for-test.pt")
        with patch("detection.CAMERA_MODEL_PATH", missing_camera_model), patch(
            "detection.VIDEO_MODEL_PATH", missing_video_model
        ):
            self.assertEqual(default_model_path_for_source(1), BASE_MODEL_PATH)
            self.assertEqual(default_model_path_for_source("parking-demo.mp4"), BASE_MODEL_PATH)

    def test_yolo_switch_model_clears_previous_state_when_file_is_missing(self):
        engine = YOLODetectionEngine.__new__(YOLODetectionEngine)
        engine.model = object()
        engine.vehicle_boxes = [(1, 2, 3, 4, "car", 0.8)]

        loaded = engine.switch_model("missing-model-for-test.pt")

        self.assertFalse(loaded)
        self.assertIsNone(engine.model)
        self.assertEqual(engine.vehicle_boxes, [])
        self.assertIn("Model not found", engine.error)

    def test_normalize_preserves_four_points_and_derives_bounds(self):
        slots = normalize_slots([{
            "id": "A1",
            "points": [[10, 20], [40, 25], [35, 60], [5, 55]],
        }])

        self.assertEqual(slots, [{
            "id": "A1",
            "points": [[10, 20], [40, 25], [35, 60], [5, 55]],
            "x": 5,
            "y": 20,
            "w": 35,
            "h": 40,
        }])

    def test_traditional_detection_counts_only_pixels_inside_roi(self):
        slot = {
            "id": "P1",
            "x": 2,
            "y": 2,
            "w": 10,
            "h": 10,
            "points": [[2, 2], [12, 2], [8, 12], [2, 12]],
        }
        threshold = np.zeros((20, 20), dtype=np.uint8)
        threshold[10, 10] = 255  # Inside bounds but outside the trapezoidal ROI.
        threshold[3, 3] = 255

        with patch("detection.cv2.adaptiveThreshold", return_value=threshold):
            result = TraditionalDetectionEngine(threshold_pixel=0).detect(
                np.zeros((20, 20, 3), dtype=np.uint8), [slot]
            )[0]

        self.assertEqual(result["score"], 1)
        self.assertTrue(result["occupied"])

    def test_traditional_detection_uses_production_adaptive_parameters(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        threshold = np.zeros((20, 20), dtype=np.uint8)

        with patch("detection.cv2.adaptiveThreshold", return_value=threshold) as adaptive:
            TraditionalDetectionEngine().detect(frame, [])

        self.assertEqual(adaptive.call_args.args[-2:], (25, 8))

    def test_traditional_calibration_accepts_different_empty_and_occupied_slots(self):
        calibration = TraditionalCalibration(frames_per_capture=2)
        calibration.start_capture("empty", ["P1"])
        calibration.ingest([{"slot_id": "P1", "normalized_score": 100, "score": 100}])
        calibration.ingest([{"slot_id": "P1", "normalized_score": 120, "score": 120}])
        calibration.start_capture("occupied", ["P2"])
        calibration.ingest([{"slot_id": "P2", "normalized_score": 300, "score": 300}])
        calibration.ingest([{"slot_id": "P2", "normalized_score": 320, "score": 320}])

        self.assertEqual(calibration.global_suggestion(), 210)
        self.assertEqual(calibration.sample_summary(), {
            "empty": {"slots": 1, "frames": 2},
            "occupied": {"slots": 1, "frames": 2},
        })

    def test_traditional_calibration_reports_overlapping_ranges(self):
        calibration = TraditionalCalibration(frames_per_capture=2)
        calibration.start_capture("empty", ["P1"])
        calibration.ingest([{"slot_id": "P1", "normalized_score": 200, "score": 200}])
        calibration.ingest([{"slot_id": "P1", "normalized_score": 550, "score": 550}])
        calibration.start_capture("occupied", ["P2"])
        calibration.ingest([{"slot_id": "P2", "normalized_score": 500, "score": 500}])
        calibration.ingest([{"slot_id": "P2", "normalized_score": 900, "score": 900}])

        recommendation = calibration.recommendation()

        self.assertFalse(recommendation["ready"])
        self.assertEqual(recommendation["empty_range"], (200, 550))
        self.assertEqual(recommendation["occupied_range"], (500, 900))

    def test_traditional_detection_uses_roi_normalized_density(self):
        threshold = np.zeros((40, 40), dtype=np.uint8)
        threshold[2:12, 2:12] = 255
        slots = [
            {"id": "small", "x": 2, "y": 2, "w": 10, "h": 10},
            {"id": "large", "x": 2, "y": 2, "w": 20, "h": 20},
        ]

        with patch("detection.cv2.adaptiveThreshold", return_value=threshold):
            results = TraditionalDetectionEngine(threshold_pixel=9000).detect(
                np.zeros((40, 40, 3), dtype=np.uint8), slots
            )

        self.assertEqual(results[0]["normalized_score"], 10000)
        self.assertEqual(results[1]["normalized_score"], 2500)
        self.assertTrue(results[0]["occupied"])
        self.assertFalse(results[1]["occupied"])

    def test_global_threshold_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traditional_calibration.json"
            self.assertIsNone(load_global_threshold(path))
            save_global_threshold(path, 275)
            self.assertEqual(load_global_threshold(path), 275)

    def test_new_global_calibration_session_discards_previous_evidence(self):
        calibration = TraditionalCalibration(frames_per_capture=1)
        calibration.start_capture("empty", ["P1"])
        calibration.ingest([{"slot_id": "P1", "normalized_score": 100, "score": 100}])
        calibration.reset()

        self.assertEqual(calibration.sample_summary(), {
            "empty": {"slots": 0, "frames": 0},
            "occupied": {"slots": 0, "frames": 0},
        })

    def test_yolo_runs_once_on_the_full_frame_and_assigns_boxes_to_slots(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        slot = {
            "id": "P1",
            "x": 0,
            "y": 70,
            "w": 100,
            "h": 30,
            "points": [[0, 70], [100, 70], [100, 100], [0, 100]],
        }
        model = _Model(_Detections([_Box([20, 10, 80, 80])]))
        engine = YOLODetectionEngine.__new__(YOLODetectionEngine)
        engine.model = model
        engine.vehicle_boxes = []

        result = engine.detect(frame, [slot])[0]

        self.assertIs(model.calls[0][0], frame)
        self.assertFalse(isinstance(model.calls[0][0], list))
        self.assertTrue(result["occupied"])
        self.assertEqual(result["label"], "car 0.82")
        self.assertEqual(engine.vehicle_boxes, [(20, 10, 80, 80, "car", 0.82)])


if __name__ == "__main__":
    unittest.main()
