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
    ACTION_GUIDANCE_EDITOR,
    ACTION_MODEL,
    ACTION_APPLY_CALIBRATION,
    ACTION_CALIBRATE_EMPTY,
    ACTION_CALIBRATE_OCCUPIED,
    ACTION_CANCEL_CALIBRATION,
    ACTION_CONFIRM_CALIBRATION,
    ACTION_THRESHOLD,
    ACTION_THRESHOLD_DOWN,
    ACTION_THRESHOLD_UP,
    DashboardRenderer,
)


class _AnalyticsStub:
    events = []

    def duration_label(self, _slot_id):
        return "00:00"


class DashboardControlTests(unittest.TestCase):
    def test_slot_status_map_includes_all_40_configured_slots(self):
        renderer = DashboardRenderer(width=1100, height=700)
        slots = [{"id": f"P{index}", "x": 0, "y": 0, "w": 10, "h": 10} for index in range(1, 41)]
        results = [{"slot_id": slot["id"], "occupied": False} for slot in slots]

        renderer.render(
            frame=None,
            results=results,
            slots=slots,
            analytics=_AnalyticsStub(),
            active_mode="Traditional",
            threshold=650,
            fps=0,
            source_label="Camera 1",
            camera_running=False,
        )

        self.assertEqual(renderer.slot_status_map_ids, [slot["id"] for slot in slots])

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
        self.assertIn("input_driver_alignment", renderer.buttons)
        self.assertNotIn("toggle_driver_entry_marker", renderer.buttons)
        self.assertNotIn(ACTION_GUIDANCE_EDITOR, renderer.buttons)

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
            ai_model_label="besttc.pt",
            ai_default_model_label="besttc.pt",
        )

        self.assertIn(ACTION_MODEL, renderer.buttons)
        self.assertNotIn(ACTION_THRESHOLD, renderer.buttons)
        self.assertNotIn(ACTION_THRESHOLD_DOWN, renderer.buttons)
        self.assertNotIn(ACTION_THRESHOLD_UP, renderer.buttons)
        self.assertNotIn(ACTION_CALIBRATE_EMPTY, renderer.buttons)
        self.assertNotIn(ACTION_CALIBRATE_OCCUPIED, renderer.buttons)
        self.assertNotIn(ACTION_APPLY_CALIBRATION, renderer.buttons)

    def test_calibration_recommendation_is_visible_on_the_apply_control(self):
        renderer = DashboardRenderer(width=900, height=620)
        renderer.render(
            None, [], [], _AnalyticsStub(), "Traditional", 210, 0, "Camera 1", False,
            calibration_recommendation=210,
        )

        canvas = renderer.render(
            None, [], [], _AnalyticsStub(), "Traditional", 210, 0, "Camera 1", False,
            calibration_recommendation=210,
        )
        self.assertEqual(canvas.shape[:2], (620, 900))
        self.assertIn(ACTION_APPLY_CALIBRATION, renderer.buttons)

    def test_recent_events_always_show_three_rows_and_scroll(self):
        renderer = DashboardRenderer(width=900, height=620)
        analytics = _AnalyticsStub()
        analytics.events = [f"Event {index}" for index in range(4)]

        renderer.render(None, [], [], analytics, "Traditional", 650, 0, "Camera 1", False)

        self.assertEqual(renderer.visible_event_rows, 3)
        self.assertEqual(renderer.visible_events, ["Event 3", "Event 2", "Event 1"])
        self.assertIsNotNone(renderer.event_scrollbar_rect)
        renderer.scroll_events(1)
        self.assertEqual(renderer.event_scroll_offset, 1)

    def test_traditional_mode_shows_calibration_row_inside_controls(self):
        renderer = DashboardRenderer(width=900, height=620)
        renderer.render(None, [], [], _AnalyticsStub(), "Traditional", 650, 0, "Camera 1", False)

        for action in (ACTION_CALIBRATE_EMPTY, ACTION_CALIBRATE_OCCUPIED, ACTION_APPLY_CALIBRATION):
            x1, y1, x2, y2 = renderer.buttons[action]
            self.assertLess(x1, x2)
            self.assertLess(y1, y2)
            self.assertLessEqual(y2, int(renderer.height * 0.88))

    def test_calibration_selection_replaces_capture_buttons_with_confirm_controls(self):
        renderer = DashboardRenderer(width=900, height=620)
        renderer.render(
            None, [], [], _AnalyticsStub(), "Traditional", 650, 0, "Camera 1", False,
            calibration_selection_label="empty",
            calibration_selected_slot_ids={"P1", "P2"},
        )

        self.assertIn(ACTION_CANCEL_CALIBRATION, renderer.buttons)
        self.assertIn(ACTION_CONFIRM_CALIBRATION, renderer.buttons)
        self.assertNotIn(ACTION_CALIBRATE_EMPTY, renderer.buttons)
        self.assertNotIn(ACTION_CALIBRATE_OCCUPIED, renderer.buttons)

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
