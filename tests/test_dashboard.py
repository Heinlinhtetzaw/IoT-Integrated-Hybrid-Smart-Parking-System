import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard import (
    ACTION_EDITOR_BACK,
    ACTION_EDITOR_CAMERA,
    ACTION_EDITOR_ENTRY,
    ACTION_EDITOR_SAVE,
    ACTION_DRIVER_ALIGNMENT,
    ACTION_MODEL,
    ACTION_THRESHOLD,
    ACTION_THRESHOLD_DOWN,
    ACTION_THRESHOLD_UP,
    DashboardRenderer,
)


class _AnalyticsStub:
    events = []
    usage_counts = {}

    def duration_label(self, _slot_id):
        return "00:00"

    def heat_ratio(self, _slot_id):
        return 0.0


class DashboardControlTests(unittest.TestCase):
    def test_driver_layout_switch_is_not_in_admin_controls(self):
        renderer = DashboardRenderer()
        renderer.render(
            frame=None,
            results=[],
            slots=[],
            analytics=_AnalyticsStub(),
            active_mode="Traditional",
            threshold=650,
            fps=0,
            source_label="Camera 1",
            camera_running=False,
        )

        self.assertNotIn("switch_driver_layout", renderer.buttons)
        self.assertIn(ACTION_DRIVER_ALIGNMENT, renderer.buttons)

    def test_ai_mode_hides_traditional_threshold_controls(self):
        renderer = DashboardRenderer()
        renderer.render(
            frame=None,
            results=[],
            slots=[],
            analytics=_AnalyticsStub(),
            active_mode="AI-Powered",
            threshold=650,
            fps=0,
            source_label="Camera 1",
            camera_running=False,
            yolo_available=True,
            ai_model_label="best.pt",
        )

        self.assertIn(ACTION_MODEL, renderer.buttons)
        self.assertNotIn(ACTION_THRESHOLD, renderer.buttons)
        self.assertNotIn(ACTION_THRESHOLD_DOWN, renderer.buttons)
        self.assertNotIn(ACTION_THRESHOLD_UP, renderer.buttons)

    def test_guidance_editor_does_not_render_road_mode(self):
        renderer = DashboardRenderer()
        renderer.render_guidance_editor(
            frame=None,
            slots=[],
            entries=[],
            entry_mode=False,
        )

        self.assertEqual(
            set(renderer.buttons),
            {
                ACTION_EDITOR_CAMERA,
                ACTION_EDITOR_ENTRY,
                ACTION_EDITOR_SAVE,
                ACTION_EDITOR_BACK,
            },
        )
        self.assertNotIn("editor_road", renderer.buttons)
        self.assertNotIn("editor_custom", renderer.buttons)

    def test_guidance_editor_controls_fit_custom_canvas(self):
        renderer = DashboardRenderer(width=1280, height=720)
        custom_canvas = np.zeros((600, 900, 3), dtype=np.uint8)

        output = renderer.render_guidance_editor(
            frame=None,
            slots=[],
            entries=[],
            entry_mode=False,
            editor_mode="custom",
            custom_canvas=custom_canvas,
        )

        self.assertEqual(output.shape[:2], (600, 900))
        for bounds in renderer.buttons.values():
            x1, y1, x2, y2 = bounds
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, 900)
            self.assertLessEqual(y2, 600)


if __name__ == "__main__":
    unittest.main()
