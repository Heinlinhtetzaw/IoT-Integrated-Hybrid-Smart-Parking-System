import tempfile
import unittest
from pathlib import Path

from routes import load_entries, load_road_areas, load_routes, save_routes, shortest_road_path, slot_access_point, snap_to_route_endpoint


class RouteStorageTests(unittest.TestCase):
    def test_save_and_load_connected_road_points(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parking_routes.json"
            routes = [[[10, 20], [30, 20], [30, 50]]]

            self.assertEqual(save_routes(path, routes), routes)
            self.assertEqual(load_routes(path), routes)

    def test_snap_to_route_endpoint_joins_nearby_roads(self):
        routes = [[[10, 20], [30, 20]], [[80, 60], [100, 60]]]

        self.assertEqual(snap_to_route_endpoint((34, 23), routes, radius=8), (30, 20))
        self.assertEqual(snap_to_route_endpoint((50, 20), routes, radius=8), (50, 20))

    def test_entries_are_saved_with_routes(self):
        routes = [[[10, 20], [30, 20]]]
        entries = [{"id": "E1", "point": [10, 20]}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parking_routes.json"
            save_routes(path, routes, entries)
            self.assertEqual(load_entries(path), entries)

    def test_road_areas_are_saved_with_routes(self):
        routes = [[[10, 20], [30, 20]]]
        road_areas = [[[0, 0], [10, 0], [10, 40], [0, 40]]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parking_routes.json"
            save_routes(path, routes, road_areas=road_areas)

            self.assertEqual(load_road_areas(path), road_areas)

    def test_shortest_road_path_uses_connected_polyline_distance(self):
        routes = [[[0, 0], [0, 100], [100, 100]], [[100, 100], [200, 100]]]

        path, distance = shortest_road_path(routes, (0, 0), (200, 100))

        self.assertEqual(path, [(0, 0), (0, 100), (100, 100), (200, 100)])
        self.assertEqual(distance, 300.0)

    def test_crossing_roads_connect_without_shared_endpoints(self):
        routes = [[[0, 50], [100, 50]], [[50, 0], [50, 100]]]

        path, distance = shortest_road_path(routes, (0, 50), (50, 100))

        self.assertEqual(path, [(0, 50), (50, 50), (50, 100)])
        self.assertEqual(distance, 100.0)

    def test_slot_access_point_faces_the_nearest_road(self):
        slot = {"x": 100, "y": 100, "w": 40, "h": 80}

        self.assertEqual(slot_access_point(slot, [[[0, 140], [90, 140]]]), (100, 140))


if __name__ == "__main__":
    unittest.main()
