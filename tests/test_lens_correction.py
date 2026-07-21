import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detection import load_slots, save_slots
from lens_correction import LensCorrection


class LensCorrectionTests(unittest.TestCase):
    def test_disabled_correction_preserves_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            correction = LensCorrection(1, Path(directory) / "missing.json", enabled=False)
            frame = np.zeros((20, 30, 3), dtype=np.uint8)
            self.assertIs(correction.apply(frame), frame)
            self.assertEqual(correction.status_label, "LENS OFF")

    def test_missing_profile_uses_120_degree_preset_when_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            correction = LensCorrection(2, Path(directory) / "missing.json", enabled=True)
            corrected = correction.apply(np.zeros((20, 30, 3), dtype=np.uint8))
            self.assertEqual(correction.status_label, "LENS 120 PRESET")
            self.assertEqual(corrected.shape, (20, 30, 3))


    def test_profile_is_selected_by_camera_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lens.json"
            path.write_text(json.dumps({"profiles": {"camera:1": {"model": "fisheye", "image_size": [30, 20], "camera_matrix": [[20, 0, 15], [0, 20, 10], [0, 0, 1]], "distortion_coefficients": [[0], [0], [0], [0]]}}}), encoding="utf-8")
            correction = LensCorrection(1, path, enabled=True)
            corrected = correction.apply(np.zeros((20, 30, 3), dtype=np.uint8))
            self.assertEqual(correction.status_label, "LENS ON")
            self.assertEqual(corrected.shape, (20, 30, 3))

    def test_equidistant_profile_corrects_without_coefficients(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lens.json"
            path.write_text(json.dumps({"profiles": {"camera:2": {"model": "equidistant", "image_size": [30, 20], "camera_matrix": [[20, 0, 15], [0, 20, 10], [0, 0, 1]], "output_focal_length": 20}}}), encoding="utf-8")
            correction = LensCorrection(2, path, enabled=True)
            corrected = correction.apply(np.zeros((20, 30, 3), dtype=np.uint8))
            self.assertEqual(correction.status_label, "LENS ON")
            self.assertEqual(corrected.shape, (20, 30, 3))


class SlotStorageTests(unittest.TestCase):
    def test_save_slots_normalizes_and_loads_slot_rectangles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slots.json"
            slots = [[1, 2, 3, 4], {"id": "A", "x": 5, "y": 6, "w": 7, "h": 8}]
            saved = save_slots(path, slots)

            self.assertEqual(saved[0], {"id": "P1", "x": 1, "y": 2, "w": 3, "h": 4})
            self.assertEqual(load_slots(path), saved)

    def test_load_slots_ignores_a_non_list_json_document(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slots.json"
            path.write_text(json.dumps({"slots": []}), encoding="utf-8")

            self.assertEqual(load_slots(path), [])

if __name__ == "__main__":
    unittest.main()
