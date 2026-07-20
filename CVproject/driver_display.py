import math

import cv2
import numpy as np

try:
    from .detection import slot_id
except ImportError:
    from detection import slot_id


WINDOW_NAME = "Driver Parking Guidance Display"
ENTRY_SIDES = ("bottom", "top", "left", "right")

BACKGROUND = (3, 5, 4)
PANEL = (8, 12, 10)
MAP_LINE = (48, 63, 54)
TEXT = (228, 241, 232)
MUTED = (105, 119, 110)
AVAILABLE = (55, 245, 112)
AVAILABLE_FILL = (15, 55, 29)
OCCUPIED = (62, 70, 255)
OCCUPIED_FILL = (25, 22, 76)
CHECKING = (38, 205, 255)
CHECKING_FILL = (30, 50, 65)
UNKNOWN = (115, 125, 120)
UNKNOWN_FILL = (27, 31, 29)
GUIDE = (238, 210, 68)


def _put_text(image, text, position, scale, color, thickness=1):
    cv2.putText(
        image,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _centered_text(image, text, center, max_width, scale, color, thickness=2):
    scale = max(0.35, scale)
    while scale > 0.35:
        size = cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
        if size[0] <= max_width:
            break
        scale -= 0.05
    size = cv2.getTextSize(str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x = int(center[0] - size[0] / 2)
    y = int(center[1] + size[1] / 2)
    _put_text(image, text, (x, y), scale, color, thickness)


class DriverDisplayRenderer:
    def __init__(self, width=900, height=600, entry_side="bottom"):
        self.width = max(640, int(width))
        self.height = max(420, int(height))
        self.entry_side = entry_side if entry_side in ENTRY_SIDES else "bottom"
        self.slot_rects = {}
        self.slot_centers = {}
        self.recommended_slot_id = None
        self.route_points = []
        self.map_bounds = (52, 108, self.width - 52, self.height - 82)

    def render(self, slots, results, camera_running):
        canvas = np.full((self.height, self.width, 3), BACKGROUND, dtype=np.uint8)
        cv2.rectangle(canvas, (18, 18), (self.width - 19, self.height - 19), PANEL, -1)
        self._build_layout(slots)
        self.recommended_slot_id = self._choose_recommended_slot(slots, results, camera_running)
        self._draw_header(canvas, results, camera_running)
        self._draw_map(canvas, slots, results, camera_running)
        self._draw_legend(canvas)
        return canvas

    def _draw_header(self, canvas, results, camera_running):
        title_scale = min(0.98, self.width / 940)
        _put_text(canvas, "PARKING GUIDANCE", (42, 67), title_scale, TEXT, 2)

        if not camera_running:
            summary = "SYSTEM STANDBY"
            summary_color = UNKNOWN
        elif self.recommended_slot_id is None:
            summary = "PARKING FULL"
            summary_color = OCCUPIED
        else:
            available = sum(
                1
                for result in results
                if not result["occupied"] and not result.get("stabilizing")
            )
            summary = f"GO TO {self.recommended_slot_id}   AVAILABLE {available}/{len(results)}"
            summary_color = AVAILABLE

        summary_scale = min(0.64, self.width / 1400)
        size = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, summary_scale, 2)[0]
        _put_text(canvas, summary, (self.width - 42 - size[0], 64), summary_scale, summary_color, 2)
        cv2.line(canvas, (42, 88), (self.width - 42, 88), MAP_LINE, 2, cv2.LINE_AA)

    def _build_layout(self, slots):
        self.slot_rects = {}
        self.slot_centers = {}
        left, top, right, bottom = self.map_bounds
        if not slots:
            return

        source_left = min(float(slot["x"]) for slot in slots)
        source_top = min(float(slot["y"]) for slot in slots)
        source_right = max(float(slot["x"] + slot["w"]) for slot in slots)
        source_bottom = max(float(slot["y"] + slot["h"]) for slot in slots)
        source_width = max(1.0, source_right - source_left)
        source_height = max(1.0, source_bottom - source_top)
        map_width = right - left
        map_height = bottom - top

        for index, slot in enumerate(slots):
            source_x = float(slot["x"] + slot["w"] / 2)
            source_y = float(slot["y"] + slot["h"] / 2)
            normalized_x = (source_x - source_left) / source_width
            normalized_y = (source_y - source_top) / source_height
            center_x = int(left + 24 + normalized_x * max(1, map_width - 48))
            center_y = int(top + 24 + normalized_y * max(1, map_height - 48))
            self.slot_centers[slot_id(slot, index)] = (center_x, center_y)

        side = self._standard_slot_side()
        half = side // 2
        for current_id, (center_x, center_y) in self.slot_centers.items():
            self.slot_rects[current_id] = (
                center_x - half,
                center_y - half,
                center_x + half,
                center_y + half,
            )

    def _standard_slot_side(self):
        left, top, right, bottom = self.map_bounds
        count = max(1, len(self.slot_centers))
        base_side = min(92, int(min(right - left, bottom - top) / (math.sqrt(count) + 1.8)))
        centers = list(self.slot_centers.values())
        distances = [
            math.dist(first, second)
            for index, first in enumerate(centers)
            for second in centers[index + 1:]
            if first != second
        ]
        if distances:
            base_side = min(base_side, int(min(distances) * 0.56))
        return max(30, base_side)

    def _choose_recommended_slot(self, slots, results, camera_running):
        if not camera_running:
            return None
        result_by_id = {result["slot_id"]: result for result in results}
        available_ids = [
            slot_id(slot, index)
            for index, slot in enumerate(slots)
            if slot_id(slot, index) in result_by_id
            and not result_by_id[slot_id(slot, index)]["occupied"]
            and not result_by_id[slot_id(slot, index)].get("stabilizing")
        ]
        if not available_ids:
            return None

        entry = self._entry_point()
        return min(
            available_ids,
            key=lambda current_id: (
                math.dist(entry, self.slot_centers[current_id]),
                current_id,
            ),
        )

    def _draw_map(self, canvas, slots, results, camera_running):
        left, top, right, bottom = self.map_bounds
        cv2.rectangle(canvas, (left, top), (right, bottom), MAP_LINE, 1, cv2.LINE_AA)
        self._draw_aisle(canvas)

        if not slots:
            _centered_text(
                canvas,
                "NO PARKING SLOTS CONFIGURED",
                (self.width // 2, self.height // 2),
                self.width - 100,
                0.85,
                MUTED,
                2,
            )
            return

        if self.recommended_slot_id is not None:
            self._draw_route(canvas, self.slot_centers[self.recommended_slot_id])
        else:
            self.route_points = []
        self._draw_entry(canvas)

        result_by_id = {result["slot_id"]: result for result in results}
        for index, slot in enumerate(slots):
            current_id = slot_id(slot, index)
            rect = self.slot_rects[current_id]
            border, fill = self._status_colors(result_by_id.get(current_id), camera_running)
            cv2.rectangle(canvas, (rect[0], rect[1]), (rect[2], rect[3]), fill, -1)
            border_width = max(2, min(5, (rect[2] - rect[0]) // 22))
            cv2.rectangle(
                canvas,
                (rect[0], rect[1]),
                (rect[2], rect[3]),
                border,
                border_width,
                cv2.LINE_AA,
            )

            if current_id == self.recommended_slot_id:
                cv2.rectangle(
                    canvas,
                    (rect[0] - 7, rect[1] - 7),
                    (rect[2] + 7, rect[3] + 7),
                    GUIDE,
                    3,
                    cv2.LINE_AA,
                )
            center = self.slot_centers[current_id]
            _centered_text(
                canvas,
                current_id,
                center,
                rect[2] - rect[0] - 12,
                min(1.2, (rect[2] - rect[0]) / 72),
                border,
                max(1, border_width // 2),
            )

    def _entry_point(self):
        left, top, right, bottom = self.map_bounds
        if self.entry_side == "top":
            return ((left + right) // 2, top)
        if self.entry_side == "left":
            return (left, (top + bottom) // 2)
        if self.entry_side == "right":
            return (right, (top + bottom) // 2)
        return ((left + right) // 2, bottom)

    def _draw_aisle(self, canvas):
        left, top, right, bottom = self.map_bounds
        if self.entry_side in ("bottom", "top"):
            start = ((left + right) // 2, top + 10)
            end = ((left + right) // 2, bottom - 10)
        else:
            start = (left + 10, (top + bottom) // 2)
            end = (right - 10, (top + bottom) // 2)
        self._dashed_line(canvas, start, end, MAP_LINE)

    @staticmethod
    def _dashed_line(canvas, start, end, color):
        length = int(math.dist(start, end))
        if length == 0:
            return
        for distance in range(0, length, 22):
            end_distance = min(length, distance + 10)
            ratio1 = distance / length
            ratio2 = end_distance / length
            point1 = (
                int(start[0] + (end[0] - start[0]) * ratio1),
                int(start[1] + (end[1] - start[1]) * ratio1),
            )
            point2 = (
                int(start[0] + (end[0] - start[0]) * ratio2),
                int(start[1] + (end[1] - start[1]) * ratio2),
            )
            cv2.line(canvas, point1, point2, color, 1, cv2.LINE_AA)

    def _draw_route(self, canvas, target):
        entry = self._entry_point()
        if self.entry_side in ("bottom", "top"):
            turn = (entry[0], target[1])
        else:
            turn = (target[0], entry[1])
        points = [entry]
        if turn != entry and turn != target:
            points.append(turn)
        if target != points[-1]:
            points.append(target)
        self.route_points = points

        segments = [
            (points[index], points[index + 1])
            for index in range(len(points) - 1)
            if points[index] != points[index + 1]
        ]
        for start, end in segments[:-1]:
            cv2.line(canvas, start, end, (20, 25, 22), 8, cv2.LINE_AA)
            cv2.line(canvas, start, end, GUIDE, 4, cv2.LINE_AA)
        if segments:
            start, end = segments[-1]
            cv2.line(canvas, start, end, (20, 25, 22), 8, cv2.LINE_AA)
            cv2.arrowedLine(canvas, start, end, GUIDE, 4, cv2.LINE_AA, tipLength=0.16)

    def _draw_entry(self, canvas):
        entry_x, entry_y = self._entry_point()
        cv2.circle(canvas, (entry_x, entry_y), 10, GUIDE, -1, cv2.LINE_AA)
        label_position = {
            "top": (entry_x - 23, entry_y + 27),
            "left": (entry_x + 14, entry_y + 5),
            "right": (entry_x - 66, entry_y + 5),
            "bottom": (entry_x - 23, entry_y - 16),
        }[self.entry_side]
        _put_text(canvas, "ENTRY", label_position, 0.4, GUIDE, 1)

    @staticmethod
    def _status_colors(result, camera_running):
        if not camera_running or result is None:
            return UNKNOWN, UNKNOWN_FILL
        if result.get("stabilizing"):
            return CHECKING, CHECKING_FILL
        if result["occupied"]:
            return OCCUPIED, OCCUPIED_FILL
        return AVAILABLE, AVAILABLE_FILL

    def _draw_legend(self, canvas):
        y = self.height - 48
        legend = (
            (AVAILABLE, "AVAILABLE"),
            (OCCUPIED, "OCCUPIED"),
            (CHECKING, "CHECKING"),
            (GUIDE, "ROUTE"),
        )
        item_width = (self.width - 84) / len(legend)
        for index, (color, label) in enumerate(legend):
            x = int(42 + index * item_width)
            cv2.rectangle(canvas, (x, y - 9), (x + 14, y + 5), color, -1)
            _put_text(canvas, label, (x + 24, y + 4), 0.4, color, 1)
