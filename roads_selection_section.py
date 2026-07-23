import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from .camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from .detection import load_slots, slot_points
    from .lens_correction import LensCorrection
    from .routes import load_entries, load_routes, save_routes, snap_to_route_endpoint
except ImportError:
    from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from detection import load_slots, slot_points
    from lens_correction import LensCorrection
    from routes import load_entries, load_routes, save_routes, snap_to_route_endpoint


BASE_DIR = Path(__file__).resolve().parent
ROUTES_PATH = BASE_DIR / "parking_routes.json"
SLOTS_PATH = BASE_DIR / "parking_slots.json"
WINDOW_NAME = "Define Parking Roads"
ROAD_COLOR = (255, 180, 40)
ROAD_NODE_COLOR = (85, 240, 255)
SNAP_RADIUS = 18


class RoadSelector:
    def __init__(self, source, lens_calibration, undistort=False):
        self.camera = CameraSource(source, loop_video=False)
        self.lens_correction = LensCorrection(self.camera.source, lens_calibration, undistort)
        self.base_image = None
        self.image = None
        self.slots = load_slots(SLOTS_PATH)
        self.routes = load_routes(ROUTES_PATH)
        self.entries = load_entries(ROUTES_PATH)
        self.current_route = []
        self.hover_point = None
        self.hover_snapped = False
        self.entry_mode = False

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
            for point in (tuple(route[0]), tuple(route[-1])):
                cv2.circle(self.image, point, 5, ROAD_NODE_COLOR, -1, cv2.LINE_AA)
        for entry in self.entries:
            point = tuple(entry["point"])
            cv2.circle(self.image, point, 9, (238, 210, 68), -1, cv2.LINE_AA)
            cv2.putText(self.image, entry["id"], (point[0] + 12, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (238, 210, 68), 1, cv2.LINE_AA)
        if self.current_route:
            cv2.polylines(self.image, [np.array(self.current_route, dtype=np.int32)], False, ROAD_COLOR, 3, cv2.LINE_AA)
            for point in self.current_route:
                cv2.circle(self.image, point, 5, ROAD_COLOR, -1, cv2.LINE_AA)
        if self.hover_point is not None:
            color = ROAD_NODE_COLOR if self.hover_snapped else ROAD_COLOR
            cv2.circle(self.image, self.hover_point, 8, color, 2, cv2.LINE_AA)
        self._draw_help()

    def _draw_help(self):
        height, width = self.image.shape[:2]
        panel_bottom = min(height - 12, 94)
        overlay = self.image.copy()
        cv2.rectangle(overlay, (12, 12), (min(width - 12, 770), panel_bottom), (14, 22, 18), -1)
        cv2.addWeighted(overlay, 0.84, self.image, 0.16, 0, self.image)
        cv2.putText(self.image, "DEFINE PARKING ROADS", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 245, 238), 2, cv2.LINE_AA)
        instruction = "ENTRY MODE: click the driveway location" if self.entry_mode else "Click road points  |  Cyan ring = endpoint snap"
        cv2.putText(self.image, instruction, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 205, 190), 1, cv2.LINE_AA)
        cv2.putText(self.image, "E add entry  N finish road  S save  U undo  R reset  Q cancel", (24, 83), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 205, 190), 1, cv2.LINE_AA)

    def _snapped_point(self, x, y):
        point = snap_to_route_endpoint((x, y), self.routes, SNAP_RADIUS)
        return point, point != (x, y)

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.entry_mode:
                self.entries.append({"id": f"E{len(self.entries) + 1}", "point": [x, y]})
                self.entry_mode = False
                self.redraw()
                print("Entry added. Add roads, another entry, or press S to save.")
                return
            point, snapped = self._snapped_point(x, y)
            if self.current_route and point == self.current_route[-1]:
                return
            self.current_route.append(point)
            self.hover_point = point
            self.hover_snapped = snapped
            self.redraw()
        elif event == cv2.EVENT_MOUSEMOVE:
            self.hover_point, self.hover_snapped = self._snapped_point(x, y)
            self.redraw()

    def finish_route(self):
        if len(self.current_route) < 2:
            print("Add at least two points to define a road.")
            return
        self.routes.append([[x, y] for x, y in self.current_route])
        self.current_route = []
        self.redraw()
        print("Road route added. Endpoints snap automatically within 18 pixels; start another route or press S to save.")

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
        self.routes = save_routes(ROUTES_PATH, self.routes, self.entries)
        self.redraw()
        print(f"Saved {len(self.routes)} road routes and {len(self.entries)} entries to {ROUTES_PATH}")

    def run(self):
        if not self.open():
            self.camera.release()
            return 1
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)
        print("Click ordered points along each drivable road. E then click adds an entry. Nearby cyan endpoints snap automatically. N: next road | S: save | U/Backspace: undo | R: reset | Q/Esc: quit")
        try:
            while True:
                cv2.imshow(WINDOW_NAME, self.image)
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("n"):
                    self.finish_route()
                elif key == ord("e"):
                    self.entry_mode = not self.entry_mode
                    self.redraw()
                elif key == ord("s"):
                    self.save()
                elif key in (ord("u"), 8):
                    self.undo()
                elif key == ord("r"):
                    self.routes = []
                    self.entries = []
                    self.current_route = []
                    self.redraw()
                    print("All roads and entries cleared. Press S to save the change.")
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
