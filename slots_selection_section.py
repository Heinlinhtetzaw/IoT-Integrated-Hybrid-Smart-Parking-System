import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from .camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from .detection import load_slots, save_slots
    from .lens_correction import LensCorrection
except ImportError:
    from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from detection import load_slots, save_slots
    from lens_correction import LensCorrection


BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "parking_slots.json"
WINDOW_NAME = "Select Parking Slots"


class SlotSelector:
    def __init__(self, source, lens_calibration, undistort=False):
        self.camera = CameraSource(source, loop_video=False)
        self.lens_correction = LensCorrection(self.camera.source, lens_calibration, undistort)
        self.base_image = None
        self.image = None
        self.slots = load_slots(JSON_PATH)
        self.points = []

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
            points = [tuple(point) for point in slot.get("points", [])]
            if points:
                cv2.polylines(self.image, [np.array(points, dtype=np.int32)], True, (70, 220, 110), 2)
            else:
                x, y, w, h = slot["x"], slot["y"], slot["w"], slot["h"]
                cv2.rectangle(self.image, (x, y), (x + w, y + h), (70, 220, 110), 2)
            x, y = slot["x"], slot["y"]
            cv2.putText(
                self.image,
                slot["id"],
                (x + 4, y + 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (70, 220, 110),
                2,
                cv2.LINE_AA,
            )
        for point in self.points:
            cv2.circle(self.image, point, 5, (0, 190, 255), -1, cv2.LINE_AA)

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        self.points.append((x, y))
        if len(self.points) == 4:
            self.add_slot(self.points)
            self.points = []
        self.redraw()

    def add_slot(self, points):
        if abs(cv2.contourArea(np.array(points, dtype=np.int32))) < 16:
            print("Slot ignored: ROI is too small.")
            return

        xs, ys = zip(*points)
        x, y = min(xs), min(ys)
        width, height = max(xs) - x, max(ys) - y

        new_slot = {
            "id": self.next_slot_id(),
            "x": x,
            "y": y,
            "w": width,
            "h": height,
            "points": [[point_x, point_y] for point_x, point_y in points],
        }
        self.slots.append(new_slot)
        print(f"Slot added: {new_slot['id']} with four ROI points")

    def next_slot_id(self):
        existing = {slot["id"] for slot in self.slots}
        number = 1
        while f"P{number}" in existing:
            number += 1
        return f"P{number}"

    def undo(self):
        if self.points:
            self.points.pop()
            print("Last point removed.")
        elif self.slots:
            removed = self.slots.pop()
            print(f"Slot removed: {removed['id']}")
        else:
            print("Nothing to undo.")
        self.redraw()

    def reset(self):
        self.slots = []
        self.points = []
        self.redraw()
        print("All slots cleared. Press S to save the change.")

    def save(self):
        self.slots = save_slots(JSON_PATH, self.slots)
        print(f"Saved {len(self.slots)} slots to {JSON_PATH}")

    def run(self):
        if not self.open():
            self.camera.release()
            return 1

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)
        print(f"Click four corners in order to create a parking-slot ROI ({self.lens_correction.status_label}).")
        print("S: save | U/Backspace: undo | R: reset | Q/Esc: quit")

        try:
            while True:
                cv2.imshow(WINDOW_NAME, self.image)
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    self.save()
                elif key in (ord("u"), 8):
                    self.undo()
                elif key == ord("r"):
                    self.reset()
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.camera.release()
            cv2.destroyAllWindows()
        return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Select four-point parking-slot ROIs")
    parser.add_argument(
        "source",
        nargs="?",
        default=str(DEFAULT_USB_CAMERA_INDEX),
        help="USB webcam index or video file used as the reference frame (default: 1)",
    )
    parser.add_argument("--undistort", action="store_true", help="Correct the reference frame using its calibration profile")
    parser.add_argument("--lens-calibration", default=str(BASE_DIR / "lens_calibration.json"))
    return parser


def main():
    args = build_parser().parse_args()
    raise SystemExit(SlotSelector(args.source, args.lens_calibration, args.undistort).run())


if __name__ == "__main__":
    main()
