import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard import (
    ACTION_EDITOR_BACK,
    ACTION_EDITOR_CAMERA,
    ACTION_EDITOR_CUSTOM,
    ACTION_EDITOR_ENTRY,
    ACTION_EDITOR_SAVE,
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
                ACTION_EDITOR_CUSTOM,
                ACTION_EDITOR_ENTRY,
                ACTION_EDITOR_SAVE,
                ACTION_EDITOR_BACK,
            },
        )
        self.assertNotIn("editor_road", renderer.buttons)


if __name__ == "__main__":
    unittest.main()
