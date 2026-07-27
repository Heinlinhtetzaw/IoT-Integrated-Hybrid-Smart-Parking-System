import argparse
import math
from pathlib import Path
from tkinter import Tk, simpledialog

import cv2
import numpy as np

try:
    from .camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from .detection import load_slots, save_slots, slot_label_layout, slot_points
    from .lens_correction import LensCorrection
    from .routes import load_entries, load_road_areas, load_routes, save_routes
except ImportError:
    from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from detection import load_slots, save_slots, slot_label_layout, slot_points
    from lens_correction import LensCorrection
    from routes import load_entries, load_road_areas, load_routes, save_routes


BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "parking_slots.json"
ROUTES_PATH = BASE_DIR / "parking_routes.json"
WINDOW_NAME = "Select Parking Slots"
STYLE_ONE_SIDE = "one-side"
STYLE_TWO_SIDES = "two-sides"
MODE_MANUAL = "manual"
MODE_LINE = "line"
MODE_EDIT = "edit"
MODE_ENTRY = "entry"
CORNER_COLOR = (40, 40, 255)
ENTRY_COLOR = (238, 210, 68)
ENTRY_MARKER_COLOR = (0, 210, 255)
PENDING_COLOR = (0, 190, 255)
SLOT_COLOR = (70, 220, 110)
UI_BACKGROUND = (20, 29, 25)
UI_TEXT = (232, 241, 235)
UI_MUTED_TEXT = (173, 193, 180)
UI_ACCENT = (84, 206, 138)
# Keep the control panel independent of the source resolution.  The editor
# renders a fixed canvas and fits the camera/video preview into the remaining
# area, so switching between a USB camera and a video never rescales the UI.
EDITOR_WIDTH = 1920
EDITOR_HEIGHT = 1080
SIDEBAR_WIDTH = 430
SIDEBAR_PADDING = 32
MIN_SLOT_DEPTH = 20
MAX_SLOT_DEPTH = 260
DEFAULT_SLOT_DEPTH = 90
MIN_DEPTH_RATIO = 0.03
DEFAULT_DEPTH_RATIO = 0.125
MAX_DEPTH_RATIO = 0.60
SIDEBAR_DEPTH_CONTROLS = (
    ("horizontal", "H", "horizontal depth", 384),
    ("vertical", "V", "vertical depth", 460),
)
SIDEBAR_ID_SCALE_Y = 536
SIDEBAR_ACTION_Y = 652
MIN_ID_SCALE_PERCENT = 50
DEFAULT_ID_SCALE_PERCENT = 100
MAX_ID_SCALE_PERCENT = 200
EDIT_SCALE_STEP = 1.08
DELETE_KEYS = (127, 65535, 3014656)


def is_delete_key(raw_key, key):
    """Accept Delete from OpenCV's platform-specific key code formats."""
    return raw_key in DELETE_KEYS or key in (ord("d"), ord("D"))


def depth_limits_for_shape(image_shape, orientation):
    """Return a resolution-aware depth slider range for a row orientation."""
    height, width = image_shape[:2]
    perpendicular_size = height if orientation == "horizontal" else width
    minimum = max(MIN_SLOT_DEPTH, int(round(perpendicular_size * MIN_DEPTH_RATIO)))
    default = max(minimum, int(round(perpendicular_size * DEFAULT_DEPTH_RATIO)))
    maximum = max(default + 1, int(round(perpendicular_size * MAX_DEPTH_RATIO)))
    return minimum, default, maximum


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
        self.preview_scale = 1.0
        self.preview_offset = (SIDEBAR_WIDTH, 0)
        self.preview_size = (0, 0)
        self.slots = load_slots(JSON_PATH)
        self.entries = load_entries(ROUTES_PATH)
        self.points = []
        self.line_points = []
        self.mode = MODE_MANUAL
        self.parking_style = STYLE_ONE_SIDE
        self.horizontal_line_depth = DEFAULT_SLOT_DEPTH
        self.vertical_line_depth = DEFAULT_SLOT_DEPTH
        self.id_scale_percent = DEFAULT_ID_SCALE_PERCENT
        self.line_preview_endpoint = None
        self.pending_line_layout = None
        self.selected_slot_index = None
        self.dragged_corner = None
        self.corner_drag_started = False
        self.dragged_slot_index = None
        self.slot_drag_origin = None
        self.slot_drag_started = False
        self.slot_drag_source = None
        self.active_depth_control = None
        self.entry_drag_active = False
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
        _, self.horizontal_line_depth, _ = self.depth_limits("horizontal")
        _, self.vertical_line_depth, _ = self.depth_limits("vertical")
        self.redraw()
        return True

    def redraw(self):
        self.image = self.base_image.copy()
        slot_overlay = self.image.copy()
        for index, slot in enumerate(self.slots):
            points = [tuple(point) for point in slot.get("points", [])]
            color = ENTRY_COLOR if index == self.selected_slot_index else SLOT_COLOR
            thickness = 3 if index == self.selected_slot_index else 2
            if points:
                cv2.polylines(slot_overlay, [np.array(points, dtype=np.int32)], True, color, thickness, cv2.LINE_AA)
                if index == self.selected_slot_index:
                    for corner in points:
                        cv2.circle(slot_overlay, corner, 9, CORNER_COLOR, -1, cv2.LINE_AA)
            else:
                x, y, w, h = slot["x"], slot["y"], slot["w"], slot["h"]
                cv2.rectangle(slot_overlay, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
        cv2.addWeighted(slot_overlay, 0.62, self.image, 0.38, 0, self.image)
        for index, slot in enumerate(self.slots):
            color = ENTRY_COLOR if index == self.selected_slot_index else SLOT_COLOR
            label = str(slot["id"])
            label_position, label_scale = slot_label_layout(
                slot, label, max_scale=1.25, thickness=2,
                scale_multiplier=self.id_scale_percent / 100,
            )
            cv2.putText(
                self.image,
                label,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                color,
                2,
                cv2.LINE_AA,
            )
        self._draw_entry_point()
        for point in self.points:
            cv2.circle(self.image, point, 5, PENDING_COLOR, -1, cv2.LINE_AA)
        for point in self.line_points:
            cv2.circle(self.image, point, 6, ENTRY_COLOR, -1, cv2.LINE_AA)
        if len(self.line_points) == 2:
            cv2.line(self.image, self.line_points[0], self.line_points[1], ENTRY_COLOR, 3, cv2.LINE_AA)
        self._draw_pending_line_layout()
        self._draw_help()

    def _draw_pending_line_layout(self):
        """Draw the uncommitted row using the current live depth control."""
        if self.mode != MODE_LINE or self.pending_line_layout is None:
            return
        start, end, count = self.pending_line_layout
        preview_slots = generate_line_slots(
            start, end, count, self.parking_style, self.depth_for_line(start, end), lambda: "preview",
        )
        overlay = self.image.copy()
        cv2.line(overlay, start, end, PENDING_COLOR, 2, cv2.LINE_AA)
        for slot in preview_slots:
            cv2.polylines(overlay, [np.array(slot["points"], dtype=np.int32)], True, PENDING_COLOR, 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, self.image, 0.65, 0, self.image)

    def _draw_entry_point(self):
        """Render the primary driver entry point as a labeled yellow point."""
        if not self.entries:
            return
        point = tuple(self.entries[0]["point"])
        cv2.circle(self.image, point, 10, ENTRY_MARKER_COLOR, -1, cv2.LINE_AA)
        cv2.putText(
            self.image,
            "E1",
            (point[0] + 16, point[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            ENTRY_MARKER_COLOR,
            2,
            cv2.LINE_AA,
        )

    def _draw_help(self):
        """Place fixed editor guidance beside an aspect-ratio-preserved preview."""
        camera_image = self.image
        source_height, source_width = camera_image.shape[:2]
        preview_width = EDITOR_WIDTH - SIDEBAR_WIDTH
        self.preview_scale = min(preview_width / source_width, EDITOR_HEIGHT / source_height)
        scaled_width = max(1, int(round(source_width * self.preview_scale)))
        scaled_height = max(1, int(round(source_height * self.preview_scale)))
        interpolation = cv2.INTER_AREA if self.preview_scale < 1 else cv2.INTER_LINEAR
        preview = cv2.resize(camera_image, (scaled_width, scaled_height), interpolation=interpolation)
        preview_x = SIDEBAR_WIDTH + (preview_width - scaled_width) // 2
        preview_y = (EDITOR_HEIGHT - scaled_height) // 2
        self.preview_offset = (preview_x, preview_y)
        self.preview_size = (scaled_width, scaled_height)

        self.image = np.full((EDITOR_HEIGHT, EDITOR_WIDTH, 3), UI_BACKGROUND, dtype=np.uint8)
        self.image[preview_y:preview_y + scaled_height, preview_x:preview_x + scaled_width] = preview
        cv2.line(self.image, (SIDEBAR_WIDTH - 1, 0), (SIDEBAR_WIDTH - 1, EDITOR_HEIGHT), (56, 75, 63), 1)

        style_label = "ONE SIDE" if self.parking_style == STYLE_ONE_SIDE else "TWO SIDES"
        mode_label = {MODE_MANUAL: "MANUAL", MODE_LINE: "SLOT ROW", MODE_EDIT: "EDIT", MODE_ENTRY: "ENTRY POINT"}[self.mode]
        mode_color = ENTRY_COLOR if self.mode in (MODE_EDIT, MODE_ENTRY) else PENDING_COLOR if self.mode == MODE_MANUAL else UI_ACCENT
        cv2.putText(self.image, "SLOT EDITOR", (SIDEBAR_PADDING, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.96, UI_MUTED_TEXT, 2, cv2.LINE_AA)
        cv2.rectangle(self.image, (SIDEBAR_PADDING, 104), (SIDEBAR_WIDTH - SIDEBAR_PADDING, 168), mode_color, -1, cv2.LINE_AA)
        cv2.putText(self.image, mode_label, (SIDEBAR_PADDING + 24, 148), cv2.FONT_HERSHEY_SIMPLEX, 1.04, UI_BACKGROUND, 2, cv2.LINE_AA)
        cv2.putText(self.image, f"{len(self.slots)} slots", (SIDEBAR_PADDING, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.98, UI_TEXT, 2, cv2.LINE_AA)
        cv2.putText(self.image, style_label, (SIDEBAR_PADDING, 284), cv2.FONT_HERSHEY_SIMPLEX, 0.80, UI_ACCENT, 2, cv2.LINE_AA)
        cv2.line(self.image, (SIDEBAR_PADDING, 322), (SIDEBAR_WIDTH - SIDEBAR_PADDING, 322), (56, 75, 63), 2)
        for control, key, label, control_y in SIDEBAR_DEPTH_CONTROLS:
            value = self.horizontal_line_depth if control == "horizontal" else self.vertical_line_depth
            self._draw_depth_control(key, label, value, SIDEBAR_PADDING, control_y)
        self._draw_id_scale_control(SIDEBAR_PADDING, SIDEBAR_ID_SCALE_Y)
        hint_lines = {
            MODE_MANUAL: ("Click four corners", "around one parking slot"),
            MODE_LINE: (
                ("Adjust H/V, then C or Enter", "to commit the ghost row")
                if self.pending_line_layout else ("Click the first and last", "point of a parking row")
            ),
            MODE_EDIT: ("Click a slot to select it", "then drag it or a corner"),
            MODE_ENTRY: ("Click to place or replace E1", "Drag the point to move it", "D/Del removes E1"),
        }[self.mode]
        # Keep a generous gap after the depth controls.  A separator line here
        # can coincide with the vertical slider on shorter camera frames.
        action_y = SIDEBAR_ACTION_Y
        cv2.putText(self.image, "CURRENT ACTION", (SIDEBAR_PADDING, action_y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, UI_MUTED_TEXT, 2, cv2.LINE_AA)
        for index, line in enumerate(hint_lines):
            cv2.putText(self.image, line, (SIDEBAR_PADDING, action_y + 56 + index * 44), cv2.FONT_HERSHEY_SIMPLEX, 0.90, UI_TEXT, 2, cv2.LINE_AA)
        cv2.putText(self.image, "M manual  L row  X edit  E entry", (SIDEBAR_PADDING, EDITOR_HEIGHT - 140), cv2.FONT_HERSHEY_SIMPLEX, 0.62, UI_MUTED_TEXT, 1, cv2.LINE_AA)
        cv2.putText(self.image, "1/2 sides  S save  U undo", (SIDEBAR_PADDING, EDITOR_HEIGHT - 92), cv2.FONT_HERSHEY_SIMPLEX, 0.70, UI_MUTED_TEXT, 1, cv2.LINE_AA)
        delete_label = "D/Del remove entry" if self.mode == MODE_ENTRY else "D/Del delete selected"
        cv2.putText(self.image, delete_label, (SIDEBAR_PADDING, EDITOR_HEIGHT - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.70, UI_MUTED_TEXT, 1, cv2.LINE_AA)

    def _draw_legacy_help(self):
        height, width = self.image.shape[:2]
        overlay = self.image.copy()
        panel_right = min(width - 14, 870)
        cv2.rectangle(overlay, (14, 14), (panel_right, 86), UI_BACKGROUND, -1)
        cv2.addWeighted(overlay, 0.82, self.image, 0.18, 0, self.image)
        style_label = "ONE SIDE" if self.parking_style == STYLE_ONE_SIDE else "TWO SIDES"
        mode_label = {MODE_MANUAL: "MANUAL", MODE_LINE: "SLOT ROW", MODE_EDIT: "EDIT"}[self.mode]
        mode_color = ENTRY_COLOR if self.mode == MODE_EDIT else PENDING_COLOR if self.mode == MODE_MANUAL else UI_ACCENT
        cv2.rectangle(self.image, (26, 27), (128, 53), mode_color, -1, cv2.LINE_AA)
        cv2.putText(self.image, mode_label, (35, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, UI_BACKGROUND, 1, cv2.LINE_AA)
        cv2.putText(self.image, f"{len(self.slots)} slots  ·  {style_label}", (146, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, UI_TEXT, 1, cv2.LINE_AA)
        self._draw_depth_control("H", "line depth", self.horizontal_line_depth, 26, 66)
        self._draw_depth_control("V", "line depth", self.vertical_line_depth, 302, 66)
        hint = {
            MODE_MANUAL: "Click four corners to create a slot",
            MODE_LINE: "Click two endpoints to generate a row",
            MODE_EDIT: "Drag a slot or its corner to adjust it",
        }[self.mode]
        cv2.putText(self.image, hint, (575, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.37, UI_MUTED_TEXT, 1, cv2.LINE_AA)

    def _draw_depth_control(self, key, label, value, x, y):
        """Draw a compact in-canvas replacement for the native trackbars."""
        track_start, track_end = x, SIDEBAR_WIDTH - SIDEBAR_PADDING
        control = "horizontal" if key == "H" else "vertical"
        minimum, _, maximum = self.depth_limits(control)
        ratio = (value - minimum) / max(1, maximum - minimum)
        handle_x = int(track_start + ratio * (track_end - track_start))
        cv2.putText(self.image, f"{key}  {label}", (x, y - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, UI_MUTED_TEXT, 1, cv2.LINE_AA)
        cv2.putText(self.image, f"{value}px", (track_end - 84, y - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, UI_TEXT, 1, cv2.LINE_AA)
        cv2.line(self.image, (track_start, y), (track_end, y), (87, 108, 94), 2, cv2.LINE_AA)
        cv2.line(self.image, (track_start, y), (handle_x, y), UI_ACCENT, 4, cv2.LINE_AA)
        cv2.circle(self.image, (handle_x, y), 10, UI_ACCENT, -1, cv2.LINE_AA)

    def _draw_id_scale_control(self, x, y):
        """Draw the live Parking ID font-size control."""
        track_end = SIDEBAR_WIDTH - SIDEBAR_PADDING
        ratio = (self.id_scale_percent - MIN_ID_SCALE_PERCENT) / (MAX_ID_SCALE_PERCENT - MIN_ID_SCALE_PERCENT)
        handle_x = int(x + ratio * (track_end - x))
        cv2.putText(self.image, "PARKING ID SIZE", (x, y - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, UI_MUTED_TEXT, 1, cv2.LINE_AA)
        cv2.putText(self.image, f"{self.id_scale_percent}%", (track_end - 84, y - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, UI_TEXT, 1, cv2.LINE_AA)
        cv2.line(self.image, (x, y), (track_end, y), (87, 108, 94), 2, cv2.LINE_AA)
        cv2.line(self.image, (x, y), (handle_x, y), ENTRY_COLOR, 4, cv2.LINE_AA)
        cv2.circle(self.image, (handle_x, y), 10, ENTRY_COLOR, -1, cv2.LINE_AA)

    def _depth_control_at(self, x, y):
        for control, _, _, control_y in SIDEBAR_DEPTH_CONTROLS:
            if SIDEBAR_PADDING - 16 <= x <= SIDEBAR_WIDTH - SIDEBAR_PADDING + 16 and control_y - 24 <= y <= control_y + 24:
                return control
        return None

    def _id_scale_control_at(self, x, y):
        return (
            SIDEBAR_PADDING - 16 <= x <= SIDEBAR_WIDTH - SIDEBAR_PADDING + 16
            and SIDEBAR_ID_SCALE_Y - 24 <= y <= SIDEBAR_ID_SCALE_Y + 24
        )

    def _set_depth_from_position(self, control, x):
        ratio = min(1.0, max(0.0, (x - SIDEBAR_PADDING) / (SIDEBAR_WIDTH - 2 * SIDEBAR_PADDING)))
        minimum, _, maximum = self.depth_limits(control)
        value = round(minimum + ratio * (maximum - minimum))
        if control == "horizontal":
            self.set_horizontal_line_depth(value)
        else:
            self.set_vertical_line_depth(value)

    def _set_id_scale_from_position(self, x):
        ratio = min(1.0, max(0.0, (x - SIDEBAR_PADDING) / (SIDEBAR_WIDTH - 2 * SIDEBAR_PADDING)))
        self.id_scale_percent = round(MIN_ID_SCALE_PERCENT + ratio * (MAX_ID_SCALE_PERCENT - MIN_ID_SCALE_PERCENT))
        self.redraw()

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.active_depth_control = self._depth_control_at(x, y)
            if self.active_depth_control:
                self._set_depth_from_position(self.active_depth_control, x)
                return
            if self._id_scale_control_at(x, y):
                self.active_depth_control = "id-scale"
                self._set_id_scale_from_position(x)
                return
        if event == cv2.EVENT_MOUSEMOVE and self.active_depth_control and flags & cv2.EVENT_FLAG_LBUTTON:
            if self.active_depth_control == "id-scale":
                self._set_id_scale_from_position(x)
            else:
                self._set_depth_from_position(self.active_depth_control, x)
            return
        if event == cv2.EVENT_LBUTTONUP and self.active_depth_control:
            self.active_depth_control = None
            return
        if x < SIDEBAR_WIDTH:
            return
        preview_x, preview_y = self.preview_offset
        preview_width, preview_height = self.preview_size
        if not (preview_x <= x < preview_x + preview_width and preview_y <= y < preview_y + preview_height):
            return
        source_height, source_width = self.base_image.shape[:2]
        x = min(source_width - 1, int((x - preview_x) / self.preview_scale))
        y = min(source_height - 1, int((y - preview_y) / self.preview_scale))
        if self.mode == MODE_ENTRY:
            self.handle_entry_mouse(event, x, y, flags)
            return
        if self.mode == MODE_EDIT:
            self.handle_edit_mouse(event, x, y, flags)
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.mode == MODE_LINE:
            if self.pending_line_layout is not None:
                print("Adjust the ghost row with H/V, then press C or Enter to commit it.")
                return
            self.line_points.append((x, y))
            if len(self.line_points) == 2:
                self.prepare_line_layout()
                self.line_points = []
            self.redraw()
            return
        self.points.append((x, y))
        if len(self.points) == 4:
            self.add_slot(self.points)
            self.points = []
        self.redraw()

    def prepare_line_layout(self):
        """Collect a count and keep the generated row as a live ghost preview."""
        count = self.ask_slot_count()
        if count is None:
            print("Parking line cancelled.")
            return
        start, end = self.line_points
        if not generate_line_slots(start, end, count, self.parking_style, self.depth_for_line(start, end), lambda: "preview"):
            print("Parking line ignored: line is too short for the requested slots.")
            return
        self.pending_line_layout = (start, end, count)
        print("Ghost row ready. Adjust H/V depth, then press C or Enter to commit it.")

    def commit_pending_line_layout(self):
        """Persist the current ghost row using its live depth value."""
        if self.pending_line_layout is None:
            print("No ghost row is ready to commit.")
            return
        start, end, count = self.pending_line_layout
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
        self.pending_line_layout = None
        self.line_preview_endpoint = None
        self.redraw()
        print(f"Added {len(generated)} parking slots.")

    def cancel_pending_line_layout(self):
        if self.pending_line_layout is None:
            return False
        self.pending_line_layout = None
        self.line_points = []
        self.line_preview_endpoint = None
        self.redraw()
        print("Ghost row cancelled.")
        return True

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
        self.line_preview_endpoint = None
        self.pending_line_layout = None
        self.selected_slot_index = None
        self.redraw()
        print("All parking slots cleared. The entry point is preserved.")

    def save(self):
        self.slots = save_slots(JSON_PATH, self.slots)
        save_routes(
            ROUTES_PATH,
            load_routes(ROUTES_PATH),
            self.entries,
            load_road_areas(ROUTES_PATH),
        )
        print(f"Saved {len(self.slots)} slots and {len(self.entries)} entry point(s).")

    def set_mode(self, mode):
        self.mode = mode
        self.points = []
        self.line_points = []
        self.line_preview_endpoint = None
        self.pending_line_layout = None
        self.entry_drag_active = False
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
        minimum, _, maximum = self.depth_limits("horizontal")
        self.horizontal_line_depth = max(minimum, min(maximum, int(value)))
        self.redraw()

    def set_vertical_line_depth(self, value):
        minimum, _, maximum = self.depth_limits("vertical")
        self.vertical_line_depth = max(minimum, min(maximum, int(value)))
        self.redraw()

    def depth_limits(self, orientation):
        """Use the camera dimension perpendicular to the prospective row."""
        if self.base_image is None:
            return MIN_SLOT_DEPTH, DEFAULT_SLOT_DEPTH, MAX_SLOT_DEPTH
        return depth_limits_for_shape(self.base_image.shape, orientation)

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

    def handle_entry_mouse(self, event, x, y, flags):
        """Place or move the primary driver entry point in camera coordinates."""
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.entries:
                self.entries[0]["point"] = [x, y]
            else:
                self.entries.append({"id": "E1", "point": [x, y]})
            self.entry_drag_active = True
            self.redraw()
            print("Entry point E1 placed. Drag the point to move it, or press D/Del to remove it.")
            return
        if event == cv2.EVENT_MOUSEMOVE and self.entry_drag_active and flags & cv2.EVENT_FLAG_LBUTTON:
            self.entries[0]["point"] = [x, y]
            self.redraw()
            return
        if event == cv2.EVENT_LBUTTONUP:
            self.entry_drag_active = False

    def delete_entry_point(self):
        """Remove the primary entry point while preserving any legacy entries."""
        if not self.entries:
            print("No entry point is defined.")
            return
        removed = self.entries.pop(0)
        self.entry_drag_active = False
        self.redraw()
        print(f"Entry point deleted: {removed.get('id', 'E1')}")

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
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)
        print(f"Click four corners in manual mode, press L for slot-row generation, or E to define the entry point ({self.lens_correction.status_label}).")
        print("M manual | L slot row | C/Enter commit ghost row | U cancel/undo | X edit | E entry point | S save | Q/Esc quit")

        try:
            while True:
                cv2.imshow(WINDOW_NAME, self.image)
                raw_key = cv2.waitKeyEx(20)
                key = raw_key & 0xFF
                if key == ord("q") or (key == 27 and self.pending_line_layout is None):
                    break
                if key == ord("s"):
                    self.save()
                elif key == ord("m"):
                    self.set_mode(MODE_MANUAL)
                elif key == ord("l"):
                    self.set_mode(MODE_LINE)
                elif key == ord("x"):
                    self.set_mode(MODE_EDIT)
                elif key == ord("e"):
                    self.set_mode(MODE_ENTRY)
                elif key == ord("1"):
                    self.parking_style = STYLE_ONE_SIDE
                    self.redraw()
                    print("Parking style: one side")
                elif key == ord("2"):
                    self.parking_style = STYLE_TWO_SIDES
                    self.redraw()
                    print("Parking style: two sides")
                elif key in (ord("u"), 8, 27):
                    if not self.cancel_pending_line_layout():
                        self.undo()
                elif key in (ord("c"), ord("C"), 13):
                    self.commit_pending_line_layout()
                elif is_delete_key(raw_key, key):
                    if self.mode == MODE_ENTRY:
                        self.delete_entry_point()
                    else:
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
