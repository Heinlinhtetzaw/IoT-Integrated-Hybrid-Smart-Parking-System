import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detection import TraditionalDetectionEngine, normalize_slots


class FourPointRoiTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
