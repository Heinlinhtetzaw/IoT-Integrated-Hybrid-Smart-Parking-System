import unittest

import cv2
import numpy as np

from slots_selection_section import (
    EDITOR_HEIGHT,
    EDITOR_WIDTH,
    STYLE_ONE_SIDE,
    STYLE_TWO_SIDES,
    SlotSelector,
    depth_limits_for_shape,
    generate_line_slots,
    is_delete_key,
    scale_slot,
    translate_slot,
)


class SlotLineGenerationTests(unittest.TestCase):
    def test_editor_canvas_and_sidebar_are_fixed_for_different_sources(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.slots = []
        selector.entries = []
        selector.points = []
        selector.line_points = []
        selector.selected_slot_index = None
        selector.mode = "manual"
        selector.parking_style = STYLE_ONE_SIDE
        selector.horizontal_line_depth = 90
        selector.vertical_line_depth = 90
        selector.id_scale_percent = 100
        selector.line_preview_endpoint = None
        selector.pending_line_layout = None
        selector.pending_line_layout = None

        for source_shape in ((720, 1280, 3), (2160, 3840, 3)):
            selector.base_image = np.zeros(source_shape, dtype=np.uint8)
            selector.redraw()
            self.assertEqual(selector.image.shape, (EDITOR_HEIGHT, EDITOR_WIDTH, 3))

    def test_one_side_line_generates_adjacent_slot_polygons(self):
        ids = iter(["P1", "P2"])

        slots = generate_line_slots((10, 20), (110, 20), 2, STYLE_ONE_SIDE, 40, lambda: next(ids))

        self.assertEqual([slot["id"] for slot in slots], ["P1", "P2"])
        self.assertEqual(slots[0]["points"], [[10, 20], [60, 20], [60, 60], [10, 60]])
        self.assertEqual(slots[1]["points"], [[60, 20], [110, 20], [110, 60], [60, 60]])

    def test_two_sides_line_generates_slots_on_both_sides(self):
        counter = {"value": 0}

        def next_id():
            counter["value"] += 1
            return f"P{counter['value']}"

        slots = generate_line_slots((0, 100), (100, 100), 2, STYLE_TWO_SIDES, 30, next_id)

        self.assertEqual(len(slots), 4)
        self.assertEqual(slots[0]["points"], [[0, 100], [50, 100], [50, 130], [0, 130]])
        self.assertEqual(slots[2]["points"], [[0, 100], [50, 100], [50, 70], [0, 70]])
        self.assertEqual(len({slot["id"] for slot in slots}), 4)

    def test_line_too_short_generates_no_slots(self):
        slots = generate_line_slots((0, 0), (0, 0), 3, STYLE_ONE_SIDE, 40, lambda: "P1")

        self.assertEqual(slots, [])

    def test_scale_slot_stretches_and_narrows_existing_slot(self):
        slot = {
            "id": "P1",
            "x": 10,
            "y": 20,
            "w": 50,
            "h": 40,
            "points": [[10, 20], [60, 20], [60, 60], [10, 60]],
        }

        stretched = scale_slot(slot, along_scale=1.2)
        narrowed = scale_slot(slot, along_scale=0.8)
        deeper = scale_slot(slot, depth_scale=1.25)

        self.assertGreater(stretched["w"], slot["w"])
        self.assertLess(narrowed["w"], slot["w"])
        self.assertGreater(deeper["h"], slot["h"])

    def test_depth_limits_scale_with_the_perpendicular_camera_dimension(self):
        horizontal = depth_limits_for_shape((720, 1280, 3), "horizontal")
        vertical = depth_limits_for_shape((720, 1280, 3), "vertical")

        self.assertEqual(horizontal, (22, 90, 432))
        self.assertEqual(vertical, (38, 160, 768))

    def test_slot_label_layout_grows_with_slot_geometry(self):
        from detection import slot_label_layout

        small = {"x": 0, "y": 0, "w": 40, "h": 24}
        large = {"x": 0, "y": 0, "w": 240, "h": 140}

        _, small_scale = slot_label_layout(small, "P12")
        _, large_scale = slot_label_layout(large, "P12")

        self.assertLess(small_scale, large_scale)

    def test_slot_label_layout_applies_a_live_size_multiplier(self):
        from detection import slot_label_layout

        slot = {"x": 0, "y": 0, "w": 160, "h": 100}
        _, normal_scale = slot_label_layout(slot, "P12")
        _, large_scale = slot_label_layout(slot, "P12", scale_multiplier=1.5)

        self.assertAlmostEqual(large_scale, normal_scale * 1.5)

    def test_line_preview_uses_live_depth_control_value(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.horizontal_line_depth = 80
        selector.vertical_line_depth = 160

        self.assertEqual(selector.depth_for_line((100, 100), (300, 100)), 80)
        self.assertEqual(selector.depth_for_line((100, 100), (100, 300)), 160)

    def test_pending_row_is_not_saved_until_committed(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.slots = []
        selector.parking_style = STYLE_ONE_SIDE
        selector.horizontal_line_depth = 80
        selector.vertical_line_depth = 120
        selector.pending_line_layout = ((10, 20), (210, 20), 2)
        selector.line_preview_endpoint = None
        selector._remember = lambda: None
        selector.redraw = lambda: None

        selector.commit_pending_line_layout()

        self.assertEqual(len(selector.slots), 2)
        self.assertIsNone(selector.pending_line_layout)

    def test_pending_row_can_be_cancelled_without_changing_slots(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.slots = []
        selector.pending_line_layout = ((10, 20), (210, 20), 2)
        selector.line_points = [(10, 20), (210, 20)]
        selector.line_preview_endpoint = (210, 20)
        selector.redraw = lambda: None

        self.assertTrue(selector.cancel_pending_line_layout())
        self.assertEqual(selector.slots, [])
        self.assertIsNone(selector.pending_line_layout)

    def test_pending_row_is_not_saved_until_committed(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.slots = []
        selector.parking_style = STYLE_ONE_SIDE
        selector.horizontal_line_depth = 80
        selector.vertical_line_depth = 120
        selector.pending_line_layout = ((10, 20), (210, 20), 2)
        selector.line_preview_endpoint = None
        selector._remember = lambda: None
        selector.redraw = lambda: None

        selector.commit_pending_line_layout()

        self.assertEqual(len(selector.slots), 2)
        self.assertIsNone(selector.pending_line_layout)

    def test_pending_row_can_be_cancelled_without_changing_slots(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.slots = []
        selector.pending_line_layout = ((10, 20), (210, 20), 2)
        selector.line_points = [(10, 20), (210, 20)]
        selector.line_preview_endpoint = (210, 20)
        selector.redraw = lambda: None

        self.assertTrue(selector.cancel_pending_line_layout())
        self.assertEqual(selector.slots, [])
        self.assertIsNone(selector.pending_line_layout)

    def test_delete_key_supports_windows_extended_code_and_d_shortcut(self):
        self.assertTrue(is_delete_key(3014656, 0))
        self.assertTrue(is_delete_key(65535, 255))
        self.assertTrue(is_delete_key(ord("d"), ord("d")))

    def test_translate_slot_moves_every_corner_and_updates_bounds(self):
        slot = {
            "id": "P1",
            "x": 10,
            "y": 20,
            "w": 50,
            "h": 40,
            "points": [[10, 20], [60, 20], [60, 60], [10, 60]],
        }

        moved = translate_slot(slot, 7, -5)

        self.assertEqual(moved["points"], [[17, 15], [67, 15], [67, 55], [17, 55]])
        self.assertEqual((moved["x"], moved["y"], moved["w"], moved["h"]), (17, 15, 50, 40))

    def test_entry_mode_places_and_drags_the_primary_entry_point(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.entries = []
        selector.entry_drag_active = False
        selector.redraw = lambda: None

        selector.handle_entry_mouse(cv2.EVENT_LBUTTONDOWN, 120, 85, 0)
        selector.handle_entry_mouse(cv2.EVENT_MOUSEMOVE, 145, 110, cv2.EVENT_FLAG_LBUTTON)
        selector.handle_entry_mouse(cv2.EVENT_LBUTTONUP, 145, 110, 0)

        self.assertEqual(selector.entries, [{"id": "E1", "point": [145, 110]}])
        self.assertFalse(selector.entry_drag_active)

    def test_entry_mode_can_remove_the_primary_entry_point(self):
        selector = SlotSelector.__new__(SlotSelector)
        selector.entries = [
            {"id": "E1", "point": [120, 85]},
            {"id": "legacy-entry", "point": [200, 140]},
        ]
        selector.entry_drag_active = True
        selector.redraw = lambda: None

        selector.delete_entry_point()

        self.assertEqual(selector.entries, [{"id": "legacy-entry", "point": [200, 140]}])
        self.assertFalse(selector.entry_drag_active)

if __name__ == "__main__":
    unittest.main()
