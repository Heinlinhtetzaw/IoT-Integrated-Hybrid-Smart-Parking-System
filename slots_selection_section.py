import argparse
import math
from pathlib import Path
from tkinter import Tk, simpledialog

import cv2
import numpy as np

try:
    from .camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from .detection import load_slots, save_slots, slot_points
    from .lens_correction import LensCorrection
except ImportError:
    from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from detection import load_slots, save_slots, slot_points
    from lens_correction import LensCorrection


BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "parking_slots.json"
WINDOW_NAME = "Select Parking Slots"
STYLE_ONE_SIDE = "one-side"
STYLE_TWO_SIDES = "two-sides"
MODE_MANUAL = "manual"
MODE_LINE = "line"
MODE_EDIT = "edit"
CORNER_COLOR = (40, 40, 255)
ENTRY_COLOR = (238, 210, 68)
PENDING_COLOR = (0, 190, 255)
SLOT_COLOR = (70, 220, 110)
MIN_SLOT_DEPTH = 20
MAX_SLOT_DEPTH = 260
DEFAULT_SLOT_DEPTH = 90
EDIT_SCALE_STEP = 1.08
DELETE_KEYS = (127, 65535, 3014656)


def is_delete_key(raw_key, key):
    """Accept Delete from OpenCV's platform-specific key code formats."""
    return raw_key in DELETE_KEYS or key in (ord("d"), ord("D"))


def generate_line_slots(start, end, count, style, slot_depth, next_id):
    """Generate rectangular slot polygons on one or both sides of a baseline."""
    count = max(1, int(count))
    slot_depth = max(MIN_SLOT_DEPTH, int(slot_depth))
    start_x, start_y = map(float, start)
    end_x, end_y = map(float, end)
    dx, dy = end_x - start_x, end_y - start_y
    length = math.hypot(dx, dy)
    if length < count:
        return []

    along_x, along_y = dx / length, dy / length
    normal_x, normal_y = -along_y, along_x
    slot_width = length / count
    sides = (1, -1) if style == STYLE_TWO_SIDES else (1,)
    slots = []

    for side in sides:
        for index in range(count):
            first = index * slot_width
            second = (index + 1) * slot_width
            inner_first = (start_x + along_x * first, start_y + along_y * first)
            inner_second = (start_x + along_x * second, start_y + along_y * second)
            outer_second = (
                inner_second[0] + normal_x * slot_depth * side,
                inner_second[1] + normal_y * slot_depth * side,
            )
            outer_first = (
                inner_first[0] + normal_x * slot_depth * side,
                inner_first[1] + normal_y * slot_depth * side,
            )
            points = [
                [int(round(point[0])), int(round(point[1]))]
                for point in (inner_first, inner_second, outer_second, outer_first)
            ]
            xs, ys = zip(*points)
            width, height = max(xs) - min(xs), max(ys) - min(ys)
            if width <= 0 or height <= 0:
                continue
            slots.append({
                "id": next_id(),
                "x": min(xs),
                "y": min(ys),
                "w": width,
                "h": height,
                "points": points,
            })
    return slots


def scale_slot(slot, along_scale=1.0, depth_scale=1.0):
    """Scale a four-point slot along its row axis and depth axis."""
    points = np.array(slot_points(slot), dtype=np.float32)
    center = np.mean(points, axis=0)
    along = points[1] - points[0]
    depth = points[3] - points[0]

    along_length = np.linalg.norm(along)
    depth_length = np.linalg.norm(depth)
    if along_length < 1 or depth_length < 1:
        return slot

    along_unit = along / along_length
    depth_unit = depth / depth_length
    scaled_points = []
    for point in points:
        relative = point - center
        along_component = np.dot(relative, along_unit)
        depth_component = np.dot(relative, depth_unit)
        scaled = center + along_unit * along_component * along_scale + depth_unit * depth_component * depth_scale
        scaled_points.append([int(round(scaled[0])), int(round(scaled[1]))])

    xs, ys = zip(*scaled_points)
    updated = dict(slot)
    updated.update({
        "x": min(xs),
        "y": min(ys),
        "w": max(xs) - min(xs),
        "h": max(ys) - min(ys),
        "points": scaled_points,
    })
    return updated if updated["w"] > 0 and updated["h"] > 0 else slot


def translate_slot(slot, delta_x, delta_y):
    """Move a slot polygon without changing its shape or dimensions."""
    delta_x, delta_y = int(delta_x), int(delta_y)
    points = [
        [int(point[0]) + delta_x, int(point[1]) + delta_y]
        for point in slot_points(slot)
    ]
    xs, ys = zip(*points)
    updated = dict(slot)
    updated.update({
        "x": min(xs),
        "y": min(ys),
        "w": max(xs) - min(xs),
        "h": max(ys) - min(ys),
        "points": points,
    })
    return updated


class SlotSelector:
    def __init__(self, source, lens_calibration, undistort=False):
        self.camera = CameraSource(source, loop_video=False)
        self.lens_correction = LensCorrection(self.camera.source, lens_calibration, undistort)
        self.base_image = None
        self.image = None
        self.slots = load_slots(JSON_PATH)
        self.points = []
        self.line_points = []
        self.mode = MODE_MANUAL
        self.parking_style = STYLE_ONE_SIDE
        self.horizontal_line_depth = DEFAULT_SLOT_DEPTH
        self.vertical_line_depth = DEFAULT_SLOT_DEPTH
        self.selected_slot_index = None
        self.dragged_corner = None
        self.corner_drag_started = False
        self.dragged_slot_index = None
        self.slot_drag_origin = None
        self.slot_drag_started = False
        self.slot_drag_source = None
        self.history = []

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
        for index, slot in enumerate(self.slots):
            points = [tuple(point) for point in slot.get("points", [])]
            color = ENTRY_COLOR if index == self.selected_slot_index else SLOT_COLOR
            thickness = 3 if index == self.selected_slot_index else 2
            if points:
                cv2.polylines(self.image, [np.array(points, dtype=np.int32)], True, color, thickness)
                if index == self.selected_slot_index:
                    for corner in points:
                        cv2.circle(self.image, corner, 6, CORNER_COLOR, -1, cv2.LINE_AA)
            else:
                x, y, w, h = slot["x"], slot["y"], slot["w"], slot["h"]
                cv2.rectangle(self.image, (x, y), (x + w, y + h), color, thickness)
            x, y = slot["x"], slot["y"]
            cv2.putText(
                self.image,
                slot["id"],
                (x + 4, y + 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        for point in self.points:
            cv2.circle(self.image, point, 5, PENDING_COLOR, -1, cv2.LINE_AA)
        for point in self.line_points:
            cv2.circle(self.image, point, 6, ENTRY_COLOR, -1, cv2.LINE_AA)
        if len(self.line_points) == 2:
            cv2.line(self.image, self.line_points[0], self.line_points[1], ENTRY_COLOR, 3, cv2.LINE_AA)
        self._draw_help()

    def _draw_help(self):
        height, width = self.image.shape[:2]
        overlay = self.image.copy()
        panel_right = min(width - 12, 780)
        cv2.rectangle(overlay, (12, 12), (panel_right, 74), (14, 22, 18), -1)
        cv2.addWeighted(overlay, 0.72, self.image, 0.28, 0, self.image)
        style_label = "ONE SIDE" if self.parking_style == STYLE_ONE_SIDE else "TWO SIDES"
        mode_label = {MODE_MANUAL: "MANUAL", MODE_LINE: "SLOT ROW", MODE_EDIT: "EDIT"}[self.mode]
        mode_color = ENTRY_COLOR if self.mode == MODE_EDIT else PENDING_COLOR if self.mode == MODE_MANUAL else ENTRY_COLOR
        cv2.rectangle(self.image, (24, 24), (132, 54), mode_color, 2, cv2.LINE_AA)
        cv2.putText(self.image, mode_label, (39, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.58, mode_color, 2, cv2.LINE_AA)
        depths = f"H {self.horizontal_line_depth}px  V {self.vertical_line_depth}px"
        cv2.putText(self.image, f"{style_label}  |  {depths}", (150, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 245, 238), 1, cv2.LINE_AA)
        cv2.putText(self.image, "M manual  L slot row  X edit  1/2 style  U undo  D/Del delete  drag slot or corners", (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 205, 190), 1, cv2.LINE_AA)

    def on_mouse(self, event, x, y, flags, param):
        if self.mode == MODE_EDIT:
            self.handle_edit_mouse(event, x, y, flags)
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.mode == MODE_LINE:
            self.line_points.append((x, y))
            if len(self.line_points) == 2:
                self.add_line_layout()
                self.line_points = []
            self.redraw()
            return
        self.points.append((x, y))
        if len(self.points) == 4:
            self.add_slot(self.points)
            self.points = []
        self.redraw()

    def add_line_layout(self):
        count = self.ask_slot_count()
        if count is None:
            print("Parking line cancelled.")
            return
        start, end = self.line_points
        slot_depth = self.depth_for_line(start, end)
        used_ids = {slot["id"] for slot in self.slots}

        def reserve_slot_id():
            number = 1
            while f"P{number}" in used_ids:
                number += 1
            used_ids.add(f"P{number}")
            return f"P{number}"

        generated = generate_line_slots(start, end, count, self.parking_style, slot_depth, reserve_slot_id)
        if not generated:
            print("Parking line ignored: line is too short for the requested slots.")
            return
        self._remember()
        self.slots.extend(generated)
        print(f"Added {len(generated)} parking slots.")

    def depth_for_line(self, start, end):
        dx = abs(end[0] - start[0])
        dy = abs(end[1] - start[1])
        return self.horizontal_line_depth if dx >= dy else self.vertical_line_depth

    def ask_slot_count(self):
        root = Tk()
        root.withdraw()
        try:
            return simpledialog.askinteger(
                "Parking Slots",
                "How many parking slots should be generated on each selected side?",
                initialvalue=6,
                minvalue=1,
                maxvalue=200,
                parent=root,
            )
        finally:
            root.destroy()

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
        self._remember()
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
        elif self.line_points:
            self.line_points.pop()
            print("Last slot-row point removed.")
        elif self.history:
            self.slots = self.history.pop()
            self.selected_slot_index = None
            print("Last change reverted.")
        else:
            print("Nothing to undo.")
        self.redraw()

    def reset(self):
        self._remember()
        self.slots = []
        self.points = []
        self.line_points = []
        self.selected_slot_index = None
        self.redraw()
        print("All parking slots cleared. Entry points are managed separately in Guidance.")

    def save(self):
        self.slots = save_slots(JSON_PATH, self.slots)
        print(f"Saved {len(self.slots)} slots to {JSON_PATH}")

    def set_mode(self, mode):
        self.mode = mode
        self.points = []
        self.line_points = []
        if mode != MODE_EDIT:
            self.selected_slot_index = None
            self.dragged_corner = None
            self.corner_drag_started = False
            self.dragged_slot_index = None
            self.slot_drag_origin = None
            self.slot_drag_started = False
            self.slot_drag_source = None
        self.redraw()
        print(f"Selector mode: {mode}")

    def set_horizontal_line_depth(self, value):
        self.horizontal_line_depth = max(MIN_SLOT_DEPTH, min(MAX_SLOT_DEPTH, int(value)))
        self.redraw()

    def set_vertical_line_depth(self, value):
        self.vertical_line_depth = max(MIN_SLOT_DEPTH, min(MAX_SLOT_DEPTH, int(value)))
        self.redraw()

    def _remember(self):
        self.history.append([dict(slot, points=[list(point) for point in slot.get("points", [])]) for slot in self.slots])
        self.history = self.history[-30:]

    def slot_at(self, x, y):
        for index in range(len(self.slots) - 1, -1, -1):
            points = np.array(self.slots[index].get("points", []), dtype=np.int32)
            if len(points) >= 3 and cv2.pointPolygonTest(points, (x, y), False) >= 0:
                return index
        return None

    def nearest_slot_corner(self, x, y, radius=14):
        best = None
        best_distance = radius * radius
        for slot_index, slot in enumerate(self.slots):
            for corner_index, point in enumerate(slot_points(slot)):
                distance = (point[0] - x) ** 2 + (point[1] - y) ** 2
                if distance <= best_distance:
                    best = (slot_index, corner_index)
                    best_distance = distance
        return best

    def handle_edit_mouse(self, event, x, y, flags):
        if event == cv2.EVENT_LBUTTONDOWN:
            corner = self.nearest_slot_corner(x, y)
            if corner is not None:
                self.selected_slot_index, corner_index = corner
                self.dragged_corner = corner_index
                self.corner_drag_started = False
                print(f"Drag corner {corner_index + 1} of {self.slots[self.selected_slot_index]['id']}")
            else:
                self.selected_slot_index = self.slot_at(x, y)
                self.dragged_corner = None
                self.dragged_slot_index = self.selected_slot_index
                self.slot_drag_origin = (x, y)
                self.slot_drag_started = False
                self.slot_drag_source = (
                    dict(self.slots[self.selected_slot_index], points=[list(point) for point in slot_points(self.slots[self.selected_slot_index])])
                    if self.selected_slot_index is not None else None
                )
                if self.selected_slot_index is None:
                    print("No slot selected. Click inside a slot or drag one of its corners.")
                else:
                    print(f"Selected slot: {self.slots[self.selected_slot_index]['id']}. Drag inside it to move the whole slot.")
            self.redraw()
            return
        if event == cv2.EVENT_MOUSEMOVE and self.dragged_corner is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            if not self.corner_drag_started:
                self._remember()
                self.corner_drag_started = True
            self.move_selected_corner(x, y)
            return
        if event == cv2.EVENT_MOUSEMOVE and self.dragged_slot_index is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            if not self.slot_drag_started:
                self._remember()
                self.slot_drag_started = True
            self.move_selected_slot(x, y)
            return
        if event == cv2.EVENT_LBUTTONUP:
            self.dragged_corner = None
            self.corner_drag_started = False
            self.dragged_slot_index = None
            self.slot_drag_origin = None
            self.slot_drag_started = False
            self.slot_drag_source = None
            return

    def move_selected_corner(self, x, y):
        if self.selected_slot_index is None or self.dragged_corner is None:
            return
        slot = self.slots[self.selected_slot_index]
        points = [list(point) for point in slot_points(slot)]
        points[self.dragged_corner] = [int(x), int(y)]
        if abs(cv2.contourArea(np.array(points, dtype=np.int32))) < 16:
            return
        xs, ys = zip(*points)
        updated = dict(slot)
        updated.update({
            "x": min(xs),
            "y": min(ys),
            "w": max(xs) - min(xs),
            "h": max(ys) - min(ys),
            "points": points,
        })
        self.slots[self.selected_slot_index] = updated
        self.redraw()

    def move_selected_slot(self, x, y):
        if self.dragged_slot_index is None or self.slot_drag_origin is None or self.slot_drag_source is None:
            return
        start_x, start_y = self.slot_drag_origin
        self.slots[self.dragged_slot_index] = translate_slot(
            self.slot_drag_source,
            x - start_x,
            y - start_y,
        )
        self.redraw()

    def edit_selected_slot(self, along_scale=1.0, depth_scale=1.0):
        if self.selected_slot_index is None:
            print("Select a slot first in Edit mode.")
            return
        self._remember()
        self.slots[self.selected_slot_index] = scale_slot(
            self.slots[self.selected_slot_index],
            along_scale,
            depth_scale,
        )
        self.redraw()

    def delete_selected_slot(self):
        if self.selected_slot_index is None:
            print("Select a slot first in Edit mode.")
            return
        self._remember()
        removed = self.slots.pop(self.selected_slot_index)
        self.selected_slot_index = None
        self.redraw()
        print(f"Slot deleted: {removed['id']}")

    def run(self):
        if not self.open():
            self.camera.release()
            return 1

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.createTrackbar("Horizontal line distance", WINDOW_NAME, self.horizontal_line_depth, MAX_SLOT_DEPTH, self.set_horizontal_line_depth)
        cv2.createTrackbar("Vertical line distance", WINDOW_NAME, self.vertical_line_depth, MAX_SLOT_DEPTH, self.set_vertical_line_depth)
        if hasattr(cv2, "setTrackbarMin"):
            cv2.setTrackbarMin("Horizontal line distance", WINDOW_NAME, MIN_SLOT_DEPTH)
            cv2.setTrackbarMin("Vertical line distance", WINDOW_NAME, MIN_SLOT_DEPTH)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)
        print(f"Click four corners in manual mode or press L for slot-row generation ({self.lens_correction.status_label}).")
        print("M manual | L slot row | X edit | 1 one-side | 2 two-sides | S save | U undo | D/Del delete | Q/Esc quit")

        try:
            while True:
                cv2.imshow(WINDOW_NAME, self.image)
                raw_key = cv2.waitKeyEx(20)
                key = raw_key & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    self.save()
                elif key == ord("m"):
                    self.set_mode(MODE_MANUAL)
                elif key == ord("l"):
                    self.set_mode(MODE_LINE)
                elif key == ord("x"):
                    self.set_mode(MODE_EDIT)
                elif key == ord("1"):
                    self.parking_style = STYLE_ONE_SIDE
                    self.redraw()
                    print("Parking style: one side")
                elif key == ord("2"):
                    self.parking_style = STYLE_TWO_SIDES
                    self.redraw()
                    print("Parking style: two sides")
                elif key in (ord("u"), 8):
                    self.undo()
                elif is_delete_key(raw_key, key):
                    self.delete_selected_slot()
                elif key in (ord("+"), ord("=")):
                    self.edit_selected_slot(along_scale=EDIT_SCALE_STEP)
                elif key in (ord("-"), ord("_")):
                    self.edit_selected_slot(along_scale=1 / EDIT_SCALE_STEP)
                elif key == ord("]"):
                    self.edit_selected_slot(depth_scale=EDIT_SCALE_STEP)
                elif key == ord("["):
                    self.edit_selected_slot(depth_scale=1 / EDIT_SCALE_STEP)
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
