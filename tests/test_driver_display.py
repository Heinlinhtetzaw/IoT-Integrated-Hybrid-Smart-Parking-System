import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from driver_display import CAMERA_MAP_PADDING, CUSTOM_GRID_COLUMNS, CUSTOM_GRID_ROWS, GRID, DriverDisplayRenderer


class DriverDisplayGridTests(unittest.TestCase):
    def test_guidance_map_uses_the_extended_viewport(self):
        renderer = DriverDisplayRenderer(width=900, height=600)

        self.assertEqual(renderer.map_bounds, (42, 108, 858, 532))

    def test_grid_layout_uses_unique_positions_and_uniform_slot_rectangles(self):
        slots = [
            {"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110},
            {"id": "P2", "x": 20, "y": 20, "w": 45, "h": 65},
            {"id": "P3", "x": 200, "y": 100, "w": 90, "h": 120},
        ]
        renderer = DriverDisplayRenderer(snap_to_grid=True, grid_size=72, layout_mode="custom")

        renderer._build_layout(slots)

        self.assertEqual(len(set(renderer.slot_centers.values())), len(slots))
        sizes = {
            (rect[2] - rect[0], rect[3] - rect[1])
            for rect in renderer.slot_rects.values()
        }
        self.assertEqual(len(sizes), 1)
        slot_width, slot_height = sizes.pop()
        self.assertEqual(slot_width, (slot_height * 5) // 2)
        self.assertEqual(slots[1]["w"], 45)
        self.assertEqual(slots[1]["h"], 65)

    def test_custom_layout_uses_fixed_large_grid_world(self):
        slots = [{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}]
        renderer = DriverDisplayRenderer(width=900, height=600, grid_size=40, layout_mode="custom", auto_focus_guidance=False)

        renderer._build_layout(slots)

        left, top, right, bottom = renderer.active_map_bounds
        self.assertEqual(right - left, CUSTOM_GRID_COLUMNS * renderer.grid_size)
        self.assertEqual(bottom - top, CUSTOM_GRID_ROWS * renderer.grid_size)
        viewport_left, viewport_top, viewport_right, viewport_bottom = renderer.map_bounds
        self.assertLess(viewport_right - viewport_left, right - left)
        self.assertLess(viewport_bottom - viewport_top, bottom - top)

    def test_custom_layout_pans_by_grid_block(self):
        slots = [{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}]
        renderer = DriverDisplayRenderer(grid_size=40, layout_mode="custom", auto_focus_guidance=False)
        renderer._build_layout(slots)
        original_bounds = renderer.active_map_bounds

        renderer.pan_custom_viewport(columns=1, rows=1)
        renderer._build_layout(slots)

        self.assertEqual(renderer.custom_view_offset, (40, 40))
        self.assertEqual(renderer.active_map_bounds[0], original_bounds[0] - 40)
        self.assertEqual(renderer.active_map_bounds[1], original_bounds[1] - 40)

    def test_custom_layout_zoom_keeps_cursor_world_point_stable(self):
        renderer = DriverDisplayRenderer(width=900, height=600, grid_size=40, layout_mode="custom", auto_focus_guidance=False)
        x, y = 300, 260
        world_before = (
            renderer.custom_view_offset[0] + x - renderer.map_bounds[0],
            renderer.custom_view_offset[1] + y - renderer.map_bounds[1],
        )

        self.assertTrue(renderer.zoom_custom_viewport(x, y, 1))

        scale = renderer.grid_size / 40
        world_after = (
            renderer.custom_view_offset[0] + x - renderer.map_bounds[0],
            renderer.custom_view_offset[1] + y - renderer.map_bounds[1],
        )
        self.assertAlmostEqual(world_after[0], world_before[0] * scale, delta=1)
        self.assertAlmostEqual(world_after[1], world_before[1] * scale, delta=1)

    def test_toggle_slot_shape_switches_orientation(self):
        slots = [{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}]
        renderer = DriverDisplayRenderer(layout_mode="custom", auto_focus_guidance=False)
        renderer._build_layout(slots)

        self.assertTrue(renderer.toggle_slot_shape("P1"))

        self.assertEqual(renderer.slot_shape_overrides["P1"], "vertical")

    def test_custom_layout_grid_is_clipped_to_map_box(self):
        slots = [
            {"id": "P1", "x": 0, "y": 0, "w": 30, "h": 30},
            {"id": "P2", "x": 100, "y": 600, "w": 30, "h": 30},
        ]
        results = [
            {"slot_id": "P1", "occupied": True},
            {"slot_id": "P2", "occupied": False},
        ]
        renderer = DriverDisplayRenderer(width=900, height=600, grid_size=40, layout_mode="custom")

        canvas = renderer.render(slots, results, camera_running=True)

        map_top = renderer.map_bounds[1]
        header_region = canvas[:map_top, :, :]
        self.assertFalse(np.any(np.all(header_region == GRID, axis=2)))

    def test_reposition_keeps_the_detection_slot_unchanged(self):
        slots = [{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}]
        renderer = DriverDisplayRenderer(layout_mode="custom")
        renderer._build_layout(slots)

        renderer.reposition_slot("P1", 400, 250)
        renderer._build_layout(slots)

        self.assertNotEqual(renderer.slot_centers["P1"], (76, 132))
        self.assertEqual(slots[0], {"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110})

    def test_repositioned_positions_can_be_saved_and_loaded(self):
        renderer = DriverDisplayRenderer(layout_mode="custom")
        renderer.position_overrides = {"P1": (0.4, 0.6)}

        with TemporaryDirectory() as temporary_directory:
            layout_path = Path(temporary_directory) / "driver_layout.json"
            renderer.save_positions(layout_path)
            restored_renderer = DriverDisplayRenderer(layout_mode="custom")
            restored_renderer.load_positions(layout_path)

        self.assertEqual(restored_renderer.position_overrides, {"P1": (0.4, 0.6)})

    def test_manual_entry_point_is_saved_and_restored(self):
        renderer = DriverDisplayRenderer(layout_mode="custom")
        renderer._build_layout([{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}])
        self.assertTrue(renderer.set_entry_point(120, 160))

        with TemporaryDirectory() as temporary_directory:
            layout_path = Path(temporary_directory) / "driver_layout.json"
            renderer.save_positions(layout_path)
            restored_renderer = DriverDisplayRenderer(layout_mode="custom")
            restored_renderer.load_positions(layout_path)

        self.assertEqual(restored_renderer.entry_point_override, renderer.entry_point_override)

    def test_manual_entry_uses_nearest_edge_for_guidance_axis(self):
        renderer = DriverDisplayRenderer(layout_mode="custom")
        renderer.slot_centers = {"P1": (300, 180)}
        renderer.entry_point_override = (0.0, 0.25)

        self.assertEqual(renderer._entry_side(), "left")
        self.assertEqual(
            renderer._guidance_path("P1"),
            [renderer._entry_point(), (300, renderer._entry_point()[1]), (300, 180)],
        )

    def test_custom_layout_shape_and_size_can_be_changed_and_persisted(self):
        slots = [{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}]
        renderer = DriverDisplayRenderer(layout_mode="custom")
        renderer._build_layout(slots)
        original_rect = renderer.slot_rects["P1"]

        self.assertTrue(renderer.set_slot_shape("P1", "vertical"))
        renderer._build_layout(slots)
        vertical_rect = renderer.slot_rects["P1"]
        self.assertLess(vertical_rect[2] - vertical_rect[0], vertical_rect[3] - vertical_rect[1])
        self.assertTrue(renderer.resize_slot("P1", 1.2))
        renderer._build_layout(slots)
        resized_rect = renderer.slot_rects["P1"]
        self.assertGreater(resized_rect[3] - resized_rect[1], vertical_rect[3] - vertical_rect[1])
        self.assertEqual(
            original_rect[2] - original_rect[0],
            ((original_rect[3] - original_rect[1]) * 5) // 2,
        )

        with TemporaryDirectory() as temporary_directory:
            layout_path = Path(temporary_directory) / "driver_layout.json"
            renderer.save_positions(layout_path)
            restored_renderer = DriverDisplayRenderer(layout_mode="custom")
            restored_renderer.load_positions(layout_path)

        self.assertEqual(restored_renderer.slot_shape_overrides, renderer.slot_shape_overrides)
        self.assertEqual(restored_renderer.slot_size_overrides, renderer.slot_size_overrides)

    def test_driver_display_defaults_to_camera_proportional_layout(self):
        renderer = DriverDisplayRenderer()

        self.assertEqual(renderer.layout_mode, "camera")

    def test_repositioning_a_display_slot_does_not_change_the_recommendation(self):
        slots = [
            {"id": "P1", "x": 10, "y": 10, "w": 30, "h": 30},
            {"id": "P2", "x": 10, "y": 200, "w": 30, "h": 30},
        ]
        results = [
            {"slot_id": "P1", "occupied": False},
            {"slot_id": "P2", "occupied": False},
        ]
        renderer = DriverDisplayRenderer(entry_side="bottom", layout_mode="custom")
        renderer._build_layout(slots)
        recommended_slot = renderer._choose_recommended_slot(slots, results, True)

        renderer.reposition_slot("P1", 400, 500)
        renderer._build_layout(slots)

        self.assertEqual(renderer._choose_recommended_slot(slots, results, True), recommended_slot)

    def test_render_highlights_nearest_slot_without_a_route(self):
        slots = [
            {"id": "P1", "x": 0, "y": 0, "w": 50, "h": 50},
            {"id": "P2", "x": 100, "y": 100, "w": 50, "h": 50},
        ]
        results = [
            {"slot_id": "P1", "occupied": True},
            {"slot_id": "P2", "occupied": False},
        ]
        renderer = DriverDisplayRenderer(entry_side="bottom")

        renderer.render(slots, results, camera_running=True)

        self.assertEqual(renderer.recommended_slot_id, "P2")
        self.assertFalse(hasattr(renderer, "route_points"))

    def test_render_draws_one_turn_guidance_path_from_the_entry_point(self):
        slots = [
            {"id": "P1", "x": 0, "y": 0, "w": 50, "h": 50},
            {"id": "P2", "x": 100, "y": 100, "w": 50, "h": 50},
        ]
        results = [
            {"slot_id": "P1", "occupied": True},
            {"slot_id": "P2", "occupied": False},
        ]
        renderer = DriverDisplayRenderer(entry_side="bottom")
        renderer.render(slots, results, camera_running=True)

        self.assertEqual(renderer.guidance_path[0], renderer._entry_point())
        self.assertEqual(renderer.guidance_path[-1], renderer.slot_centers["P2"])
        self.assertEqual(
            renderer.guidance_path,
            [
                renderer._entry_point(),
                (renderer._entry_point()[0], renderer.slot_centers["P2"][1]),
                renderer.slot_centers["P2"],
            ],
        )

    def test_direct_distance_recommendation_uses_the_active_entry(self):
        slots = [
            {"id": "P1", "x": 0, "y": 0, "w": 20, "h": 20},
            {"id": "P2", "x": 100, "y": 0, "w": 20, "h": 20},
        ]
        results = [{"slot_id": "P1", "occupied": False}, {"slot_id": "P2", "occupied": False}]
        renderer = DriverDisplayRenderer()
        renderer.set_entries([{"id": "E1", "point": [0, 100]}])

        renderer.render(slots, results, camera_running=True)

        self.assertEqual(renderer.recommended_slot_id, "P1")
        self.assertEqual(renderer.guidance_source_path, [])

    def test_legacy_roads_do_not_affect_entry_guidance(self):
        slots = [{"id": "P1", "x": 100, "y": 100, "w": 20, "h": 20}]
        results = [{"slot_id": "P1", "occupied": False}]
        renderer = DriverDisplayRenderer()
        renderer.set_routes(
            [[[0, 0], [20, 0]], [[100, 100], [120, 100]]],
            [{"id": "E1", "point": [0, 0]}],
        )

        renderer.render(slots, results, camera_running=True)

        self.assertEqual(renderer.recommended_slot_id, "P1")
        self.assertEqual(renderer.guidance_warning, "")

    def test_guidance_path_uses_horizontal_aisle_for_side_entries(self):
        renderer = DriverDisplayRenderer(entry_side="left")
        renderer.slot_centers = {"P1": (300, 180)}

        self.assertEqual(
            renderer._guidance_path("P1"),
            [
                renderer._entry_point(),
                (300, renderer._entry_point()[1]),
                (300, 180),
            ],
        )

    def test_entry_approach_line_follows_the_entry_direction(self):
        renderer = DriverDisplayRenderer(entry_side="top")

        start, end = renderer._entry_approach_line()

        self.assertEqual(start[0], end[0])
        self.assertLess(start[1], end[1])

        renderer = DriverDisplayRenderer(entry_side="left")
        start, end = renderer._entry_approach_line()

        self.assertEqual(start[1], end[1])
        self.assertLess(start[0], end[0])

    def test_authored_entry_point_sets_the_approach_direction(self):
        renderer = DriverDisplayRenderer(entry_side="bottom")
        renderer.set_entries([{"id": "E1", "point": [450, 0]}])
        renderer._build_layout([{"id": "P1", "x": 0, "y": 0, "w": 900, "h": 600}])

        start, end = renderer._entry_approach_line()

        self.assertEqual(renderer._entry_side(), "top")
        self.assertEqual(start[0], end[0])
        self.assertLess(start[1], end[1])

    def test_entry_label_is_offset_from_the_marker_and_kept_inside_the_map(self):
        renderer = DriverDisplayRenderer(entry_side="top")

        label_left, label_top, label_right, label_bottom, _ = renderer._entry_label_bounds()
        entry_x, entry_y = renderer._entry_point()
        map_left, map_top, map_right, map_bottom = renderer.active_map_bounds

        self.assertGreater(label_left, entry_x + 10)
        self.assertLessEqual(map_left, label_left)
        self.assertGreaterEqual(label_top, map_top)
        self.assertLessEqual(label_right, map_right)
        self.assertLessEqual(label_bottom, map_bottom)

    def test_guidance_corner_is_rounded_without_changing_endpoints(self):
        renderer = DriverDisplayRenderer()
        renderer.guidance_path = [(450, 500), (450, 200), (200, 200)]

        rounded_points = renderer._rounded_guidance_points()

        self.assertEqual(rounded_points[0], renderer.guidance_path[0])
        self.assertEqual(rounded_points[-1], renderer.guidance_path[-1])
        self.assertNotIn(renderer.guidance_path[1], rounded_points)

    def test_camera_layout_rectifies_slot_polygon_and_disables_dragging(self):
        slots = [{
            "id": "P1",
            "x": 100,
            "y": 50,
            "w": 120,
            "h": 100,
            "points": [[100, 50], [220, 60], [205, 150], [95, 135]],
        }]
        frame = np.zeros((400, 800, 3), dtype=np.uint8)
        renderer = DriverDisplayRenderer(width=900, height=600, layout_mode="camera")

        renderer.render(slots, [{"slot_id": "P1", "occupied": False}], True, frame)

        polygon = renderer.slot_polygons["P1"]
        self.assertEqual(renderer.active_map_bounds[2] - renderer.active_map_bounds[0], 816)
        self.assertEqual(polygon[0][1], polygon[1][1])
        self.assertEqual(polygon[1][0], polygon[2][0])
        self.assertEqual(polygon[2][1], polygon[3][1])
        self.assertEqual(polygon[3][0], polygon[0][0])
        self.assertFalse(renderer.reposition_slot("P1", 500, 300))

        nearby_slots = [
            {"id": "P3", "x": 100, "y": 50, "w": 100, "h": 90},
            {"id": "P4", "x": 202, "y": 57, "w": 100, "h": 90},
        ]
        renderer.render(nearby_slots, [], True, frame)
        third = renderer.slot_polygons["P3"]
        fourth = renderer.slot_polygons["P4"]
        self.assertEqual(third[0][1], fourth[0][1])
        self.assertEqual(third[1][0], fourth[0][0])

    def test_camera_layout_rectifies_slot_polygon_and_disables_dragging(self):
        slots = [
            {
                "id": "P1",
                "x": 100,
                "y": 50,
                "w": 120,
                "h": 100,
                "points": [[100, 50], [220, 60], [205, 150], [95, 135]],
            },
            {
                "id": "P2",
                "x": 370,
                "y": 170,
                "w": 105,
                "h": 95,
                "points": [[370, 170], [475, 182], [462, 265], [360, 250]],
            },
        ]
        frame = np.zeros((400, 800, 3), dtype=np.uint8)
        renderer = DriverDisplayRenderer(width=900, height=600, layout_mode="camera")

        renderer.render(slots, [{"slot_id": "P1", "occupied": False}, {"slot_id": "P2", "occupied": False}], True, frame)

        first = renderer.slot_polygons["P1"]
        second = renderer.slot_polygons["P2"]
        expected_scale = renderer.camera_transform[2]
        self.assertTrue(np.allclose(first[1] - first[0], second[1] - second[0], atol=1))
        self.assertTrue(np.allclose(first[2] - first[1], second[2] - second[1], atol=1))
        self.assertAlmostEqual(expected_scale, 0.995, places=3)

    def test_camera_layout_fits_slots_that_extend_past_the_camera_frame(self):
        slots = [
            {"id": "P1", "x": 20, "y": 90, "w": 34, "h": 70},
            {"id": "P40", "x": 743, "y": 244, "w": 36, "h": 69},
        ]
        frame = np.zeros((400, 768, 3), dtype=np.uint8)
        renderer = DriverDisplayRenderer(width=1920, height=1000, layout_mode="camera")

        renderer.render(slots, [], True, frame)

        left, top, right, bottom = renderer.active_map_bounds
        for polygon in renderer.slot_polygons.values():
            self.assertGreaterEqual(polygon[:, 0].min(), left + CAMERA_MAP_PADDING)
            self.assertGreaterEqual(polygon[:, 1].min(), top + CAMERA_MAP_PADDING)
            self.assertLessEqual(polygon[:, 0].max(), right - CAMERA_MAP_PADDING)
            self.assertLessEqual(polygon[:, 1].max(), bottom - CAMERA_MAP_PADDING)

    def test_camera_layout_excludes_video_and_vehicle_overlays(self):
        frame = np.full((400, 800, 3), (17, 89, 203), dtype=np.uint8)
        renderer = DriverDisplayRenderer(width=900, height=600, layout_mode="camera")

        canvas = renderer.render([], [], True, frame, vehicle_boxes=[(20, 30, 100, 120, "car", 0.88)])

        self.assertFalse(np.any(np.all(canvas == (17, 89, 203), axis=2)))
        self.assertFalse(hasattr(renderer, "vehicle_boxes"))

    def test_camera_layout_does_not_draw_legacy_road_area(self):
        slots = [{"id": "P1", "x": 100, "y": 100, "w": 40, "h": 80}]
        frame = np.zeros((400, 800, 3), dtype=np.uint8)
        renderer = DriverDisplayRenderer(width=900, height=600, layout_mode="camera")
        renderer.set_routes([], [], [[[100, 50], [180, 50], [180, 220], [100, 220]]])

        renderer.render(slots, [{"slot_id": "P1", "occupied": False}], True, frame)

        self.assertEqual(renderer.map_road_areas, [])

if __name__ == "__main__":
    unittest.main()
