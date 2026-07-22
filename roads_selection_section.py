import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from .camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from .detection import load_slots, slot_points
    from .lens_correction import LensCorrection
    from .routes import load_routes, save_routes
except ImportError:
    from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from detection import load_slots, slot_points
    from lens_correction import LensCorrection
    from routes import load_routes, save_routes


BASE_DIR = Path(__file__).resolve().parent
ROUTES_PATH = BASE_DIR / "parking_routes.json"
SLOTS_PATH = BASE_DIR / "parking_slots.json"
WINDOW_NAME = "Define Parking Roads"
ROAD_COLOR = (255, 180, 40)


class RoadSelector:
    def __init__(self, source, lens_calibration, undistort=False):
        self.camera = CameraSource(source, loop_video=False)
        self.lens_correction = LensCorrection(self.camera.source, lens_calibration, undistort)
        self.base_image = None
        self.image = None
        self.slots = load_slots(SLOTS_PATH)
        self.routes = load_routes(ROUTES_PATH)
        self.current_route = []

    def open(self):
        if not self.camera.open():
            print(self.camera.last_error)
            return False
        ok, frame = self.camera.read()
        if not ok or frame is None:
            print(self.camera.last_error)
            return False
        self.base_image = self.lens_correction.apply(frame).copy()
        self.redraw()
        return True

    def redraw(self):
        self.image = self.base_image.copy()
        for slot in self.slots:
            cv2.polylines(self.image, [np.array(slot_points(slot), dtype=np.int32)], True, (70, 220, 110), 1)
        for route in self.routes:
            cv2.polylines(self.image, [np.array(route, dtype=np.int32)], False, ROAD_COLOR, 3, cv2.LINE_AA)
        if self.current_route:
            cv2.polylines(self.image, [np.array(self.current_route, dtype=np.int32)], False, ROAD_COLOR, 3, cv2.LINE_AA)
            for point in self.current_route:
                cv2.circle(self.image, point, 5, ROAD_COLOR, -1, cv2.LINE_AA)

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_route.append((x, y))
            self.redraw()

    def finish_route(self):
        if len(self.current_route) < 2:
            print("Add at least two points to define a road.")
            return
        self.routes.append([[x, y] for x, y in self.current_route])
        self.current_route = []
        self.redraw()
        print("Road route added. Start another route or press S to save.")

    def undo(self):
        if self.current_route:
            self.current_route.pop()
        elif self.routes:
            self.routes.pop()
        else:
            print("Nothing to undo.")
        self.redraw()

    def save(self):
        self.finish_route() if len(self.current_route) >= 2 else None
        self.routes = save_routes(ROUTES_PATH, self.routes)
        self.redraw()
        print(f"Saved {len(self.routes)} road routes to {ROUTES_PATH}")

    def run(self):
        if not self.open():
            self.camera.release()
            return 1
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)
        print("Click ordered points along each drivable road. N: next road | S: save | U/Backspace: undo | R: reset | Q/Esc: quit")
        try:
            while True:
                cv2.imshow(WINDOW_NAME, self.image)
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("n"):
                    self.finish_route()
                elif key == ord("s"):
                    self.save()
                elif key in (ord("u"), 8):
                    self.undo()
                elif key == ord("r"):
                    self.routes = []
                    self.current_route = []
                    self.redraw()
                    print("All roads cleared. Press S to save the change.")
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.camera.release()
            cv2.destroyAllWindows()
        return 0


def main():
    parser = argparse.ArgumentParser(description="Define parking road routes")
    parser.add_argument("source", nargs="?", default=str(DEFAULT_USB_CAMERA_INDEX))
    parser.add_argument("--undistort", action="store_true")
    parser.add_argument("--lens-calibration", default=str(BASE_DIR / "lens_calibration.json"))
    args = parser.parse_args()
    raise SystemExit(RoadSelector(args.source, args.lens_calibration, args.undistort).run())


if __name__ == "__main__":
    main()
