import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from driver_display import DriverDisplayRenderer


class DriverDisplayGridTests(unittest.TestCase):
    def test_grid_layout_uses_unique_positions_and_uniform_slot_rectangles(self):
        slots = [
            {"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110},
            {"id": "P2", "x": 20, "y": 20, "w": 45, "h": 65},
            {"id": "P3", "x": 200, "y": 100, "w": 90, "h": 120},
        ]
        renderer = DriverDisplayRenderer(snap_to_grid=True, grid_size=72)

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

    def test_reposition_keeps_the_detection_slot_unchanged(self):
        slots = [{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}]
        renderer = DriverDisplayRenderer()
        renderer._build_layout(slots)

        renderer.reposition_slot("P1", 400, 250)
        renderer._build_layout(slots)

        self.assertNotEqual(renderer.slot_centers["P1"], (76, 132))
        self.assertEqual(slots[0], {"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110})

    def test_repositioned_positions_can_be_saved_and_loaded(self):
        renderer = DriverDisplayRenderer()
        renderer.position_overrides = {"P1": (0.4, 0.6)}

        with TemporaryDirectory() as temporary_directory:
            layout_path = Path(temporary_directory) / "driver_layout.json"
            renderer.save_positions(layout_path)
            restored_renderer = DriverDisplayRenderer()
            restored_renderer.load_positions(layout_path)

        self.assertEqual(restored_renderer.position_overrides, {"P1": (0.4, 0.6)})

    def test_manual_entry_point_is_saved_and_restored(self):
        renderer = DriverDisplayRenderer()
        renderer._build_layout([{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}])
        self.assertTrue(renderer.set_entry_point(120, 160))

        with TemporaryDirectory() as temporary_directory:
            layout_path = Path(temporary_directory) / "driver_layout.json"
            renderer.save_positions(layout_path)
            restored_renderer = DriverDisplayRenderer()
            restored_renderer.load_positions(layout_path)

        self.assertEqual(restored_renderer.entry_point_override, renderer.entry_point_override)

    def test_manual_entry_uses_nearest_edge_for_guidance_axis(self):
        renderer = DriverDisplayRenderer()
        renderer.slot_centers = {"P1": (300, 180)}
        renderer.entry_point_override = (0.0, 0.25)

        self.assertEqual(renderer._entry_side(), "left")
        self.assertEqual(
            renderer._guidance_path("P1"),
            [renderer._entry_point(), (300, renderer._entry_point()[1]), (300, 180)],
        )

    def test_custom_layout_shape_and_size_can_be_changed_and_persisted(self):
        slots = [{"id": "P1", "x": 10, "y": 10, "w": 70, "h": 110}]
        renderer = DriverDisplayRenderer()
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
            restored_renderer = DriverDisplayRenderer()
            restored_renderer.load_positions(layout_path)

        self.assertEqual(restored_renderer.slot_shape_overrides, renderer.slot_shape_overrides)
        self.assertEqual(restored_renderer.slot_size_overrides, renderer.slot_size_overrides)

    def test_repositioning_a_display_slot_does_not_change_the_recommendation(self):
        slots = [
            {"id": "P1", "x": 10, "y": 10, "w": 30, "h": 30},
            {"id": "P2", "x": 10, "y": 200, "w": 30, "h": 30},
        ]
        results = [
            {"slot_id": "P1", "occupied": False},
            {"slot_id": "P2", "occupied": False},
        ]
        renderer = DriverDisplayRenderer(entry_side="bottom")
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

    def test_render_draws_one_turn_guidance_path_over_the_authored_road_network(self):
        slots = [
            {"id": "P1", "x": 0, "y": 0, "w": 50, "h": 50},
            {"id": "P2", "x": 100, "y": 100, "w": 50, "h": 50},
        ]
        results = [
            {"slot_id": "P1", "occupied": True},
            {"slot_id": "P2", "occupied": False},
        ]
        renderer = DriverDisplayRenderer(entry_side="bottom")
        renderer.set_routes([[[50, 150], [50, 100], [125, 100]]])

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

    def test_road_distance_recommendation_uses_the_active_entry(self):
        slots = [
            {"id": "P1", "x": 0, "y": 0, "w": 20, "h": 20},
            {"id": "P2", "x": 100, "y": 0, "w": 20, "h": 20},
        ]
        results = [{"slot_id": "P1", "occupied": False}, {"slot_id": "P2", "occupied": False}]
        renderer = DriverDisplayRenderer()
        renderer.set_routes(
            [[[0, 100], [0, 0], [100, 0], [100, 100]]],
            [{"id": "E1", "point": [0, 100]}],
        )

        renderer.render(slots, results, camera_running=True)

        self.assertEqual(renderer.recommended_slot_id, "P1")
        self.assertGreaterEqual(len(renderer.guidance_source_path), 2)

    def test_disconnected_road_network_renders_warning(self):
        slots = [{"id": "P1", "x": 100, "y": 100, "w": 20, "h": 20}]
        results = [{"slot_id": "P1", "occupied": False}]
        renderer = DriverDisplayRenderer()
        renderer.set_routes(
            [[[0, 0], [20, 0]], [[100, 100], [120, 100]]],
            [{"id": "E1", "point": [0, 0]}],
        )

        renderer.render(slots, results, camera_running=True)

        self.assertEqual(renderer.recommended_slot_id, "P1")
        self.assertIn("DISCONNECTED", renderer.guidance_warning)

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

    def test_guidance_corner_is_rounded_without_changing_endpoints(self):
        renderer = DriverDisplayRenderer()
        renderer.guidance_path = [(450, 500), (450, 200), (200, 200)]

        rounded_points = renderer._rounded_guidance_points()

        self.assertEqual(rounded_points[0], renderer.guidance_path[0])
        self.assertEqual(rounded_points[-1], renderer.guidance_path[-1])
        self.assertNotIn(renderer.guidance_path[1], rounded_points)

    def test_camera_layout_preserves_slot_polygon_geometry_and_disables_dragging(self):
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
        self.assertEqual(renderer.active_map_bounds[2] - renderer.active_map_bounds[0], 796)
        self.assertEqual(tuple(polygon[1] - polygon[0]), (119, 10))
        self.assertFalse(renderer.reposition_slot("P1", 500, 300))

if __name__ == "__main__":
    unittest.main()
