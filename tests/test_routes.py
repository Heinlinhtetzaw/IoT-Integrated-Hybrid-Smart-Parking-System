import tempfile
import unittest
from pathlib import Path

from routes import load_routes, save_routes, snap_to_route_endpoint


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


if __name__ == "__main__":
    unittest.main()
