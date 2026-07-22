import tempfile
import unittest
from pathlib import Path

from routes import load_routes, save_routes


class RouteStorageTests(unittest.TestCase):
    def test_save_and_load_connected_road_points(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parking_routes.json"
            routes = [[[10, 20], [30, 20], [30, 50]]]

            self.assertEqual(save_routes(path, routes), routes)
            self.assertEqual(load_routes(path), routes)


if __name__ == "__main__":
    unittest.main()
