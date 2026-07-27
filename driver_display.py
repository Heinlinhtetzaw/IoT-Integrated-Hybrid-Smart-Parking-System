import json
import math
from pathlib import Path

import cv2
import numpy as np

try:
    from .detection import slot_id, slot_points
except ImportError:
    from detection import slot_id, slot_points


WINDOW_NAME = "Driver Parking Guidance Display"
ENTRY_SIDES = ("bottom", "top", "left", "right")
LAYOUT_MODES = ("custom", "camera")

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
AMBER = (84, 196, 241)
UNKNOWN = (115, 125, 120)
UNKNOWN_FILL = (27, 31, 29)
GUIDE = (238, 210, 68)
GRID = (32, 43, 36)
DEFAULT_GRID_SIZE = 40
MIN_GRID_SIZE = 20
MAX_GRID_SIZE = 96
CUSTOM_GRID_COLUMNS = 100
CUSTOM_GRID_ROWS = 100
DEFAULT_DISPLAY_ALIGNMENT_THRESHOLD = 10.0
MAX_DISPLAY_ALIGNMENT_THRESHOLD = 80
CAMERA_MAP_PADDING = 10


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
    def __init__(
        self,
        width=900,
        height=600,
        entry_side="bottom",
        snap_to_grid=False,
        grid_size=DEFAULT_GRID_SIZE,
        layout_mode="camera",
        auto_focus_guidance=True,
        alignment_threshold=DEFAULT_DISPLAY_ALIGNMENT_THRESHOLD,
    ):
        self.width = max(640, int(width))
        self.height = max(420, int(height))
        self.entry_side = entry_side if entry_side in ENTRY_SIDES else "bottom"
        self.snap_to_grid = snap_to_grid
        self.grid_size = min(MAX_GRID_SIZE, max(MIN_GRID_SIZE, int(grid_size)))
        self.layout_mode = layout_mode if layout_mode in LAYOUT_MODES else "camera"
        self.auto_focus_guidance = auto_focus_guidance
        self.alignment_threshold = self._clamp_alignment_threshold(alignment_threshold)
        self.slot_rects = {}
        self.slot_polygons = {}
        self.slot_centers = {}
        self.distance_centers = {}
        self.recommended_slot_id = None
        self.routes = []
        self.entries = []
        self.road_areas = []
        self.active_entry_index = 0
        self.map_routes = []
        self.map_road_areas = []
        self.guidance_path = []
        self.guidance_source_path = []
        self.guidance_warning = ""
        # Keep the header clear while giving the parking layout a little more room.
        self.map_bounds = (42, 108, self.width - 42, self.height - 68)
        self.grid_origin = None
        self.grid_step = self.grid_size
        self.position_overrides = {}
        self.slot_shape_overrides = {}
        self.slot_size_overrides = {}
        self.selected_slot_id = None
        self.entry_point_override = None
        self.camera_frame = None
        self.active_map_bounds = self.map_bounds
        self.custom_view_offset = (0, 0)
        self.custom_world_size = (
            CUSTOM_GRID_COLUMNS * self.grid_size,
            CUSTOM_GRID_ROWS * self.grid_size,
        )
        self.source_bounds = (0.0, 0.0, 1.0, 1.0)
        self.camera_transform = None
        self.camera_source_origin = (0.0, 0.0)

    @staticmethod
    def _clamp_alignment_threshold(value):
        return max(0.0, min(float(MAX_DISPLAY_ALIGNMENT_THRESHOLD), float(value)))

    def set_alignment_threshold(self, value):
        """Set the administrator-configured source-edge alignment tolerance."""
        self.alignment_threshold = self._clamp_alignment_threshold(value)

    def set_entries(self, entries):
        """Set independently authored camera-space vehicle entry points."""
        self.routes = []
        self.road_areas = []
        self.entries = [
            {"id": str(entry["id"]), "point": tuple(entry["point"])}
            for entry in (entries or [])
            if isinstance(entry, dict) and "id" in entry and isinstance(entry.get("point"), (list, tuple)) and len(entry["point"]) == 2
        ]
        self.active_entry_index = min(self.active_entry_index, max(0, len(self.entries) - 1))

    def set_routes(self, routes, entries=None, road_areas=None):
        """Compatibility wrapper for legacy callers; road data is not displayed or used."""
        self.set_entries(entries or [])

    def cycle_entry(self):
        if not self.entries:
            return None
        self.active_entry_index = (self.active_entry_index + 1) % len(self.entries)
        return self.entries[self.active_entry_index]["id"]

    def render(self, slots, results, camera_running, camera_frame=None, vehicle_boxes=()):
        """Render a camera-proportional miniature parking layout.

        ``camera_frame`` provides the source dimensions only. Video pixels and
        detector boxes are deliberately excluded from the driver display.
        """
        self.camera_frame = camera_frame if self.layout_mode == "camera" else None
        canvas = np.full((self.height, self.width, 3), BACKGROUND, dtype=np.uint8)
        cv2.rectangle(canvas, (18, 18), (self.width - 19, self.height - 19), PANEL, -1)
        self._build_layout(slots)
        self.recommended_slot_id = self._choose_recommended_slot(slots, results, camera_running)
        if self.layout_mode == "custom" and self.auto_focus_guidance:
            self._focus_custom_viewport()
            self._build_layout(slots)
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
            summary = f"FOLLOW ENTRY GUIDE TO {self.recommended_slot_id}   AVAILABLE {available}/{len(results)}"
            summary_color = AVAILABLE

        summary_scale = min(0.64, self.width / 1400)
        size = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, summary_scale, 2)[0]
        _put_text(canvas, summary, (self.width - 42 - size[0], 64), summary_scale, summary_color, 2)
        cv2.line(canvas, (42, 88), (self.width - 42, 88), MAP_LINE, 1, cv2.LINE_AA)
        if self.layout_mode == "camera":
            _put_text(canvas, "MINIATURE PARKING LAYOUT", (42, 102), 0.38, MUTED, 1)
        elif self.snap_to_grid:
            _put_text(canvas, f"CUSTOM GRID {self.grid_size}px", (42, 102), 0.38, MUTED, 1)
        else:
            _put_text(canvas, "CUSTOM LAYOUT", (42, 102), 0.38, MUTED, 1)

    def _build_layout(self, slots):
        self.slot_rects = {}
        self.slot_polygons = {}
        self.slot_centers = {}
        self.distance_centers = {}
        self.map_routes = []
        self.map_road_areas = []
        self.guidance_path = []
        self.grid_origin = None
        self.grid_step = self.grid_size
        self.active_map_bounds = self.map_bounds
        self.custom_world_size = (
            CUSTOM_GRID_COLUMNS * self.grid_size,
            CUSTOM_GRID_ROWS * self.grid_size,
        )
        if not slots:
            return

        if self.layout_mode == "camera":
            self._build_camera_miniature_layout(slots)
            return

        self._clamp_custom_view_offset()
        viewport_left, viewport_top, viewport_right, viewport_bottom = self.map_bounds
        view_x, view_y = self.custom_view_offset
        world_width, world_height = self.custom_world_size
        self.active_map_bounds = (
            viewport_left - view_x,
            viewport_top - view_y,
            viewport_left - view_x + world_width,
            viewport_top - view_y + world_height,
        )
        left, top, right, bottom = self.active_map_bounds

        source_left = min(float(slot["x"]) for slot in slots)
        source_top = min(float(slot["y"]) for slot in slots)
        source_right = max(float(slot["x"] + slot["w"]) for slot in slots)
        source_bottom = max(float(slot["y"] + slot["h"]) for slot in slots)
        source_width = max(1.0, source_right - source_left)
        source_height = max(1.0, source_bottom - source_top)
        self.source_bounds = (source_left, source_top, source_width, source_height)
        self.camera_transform = None
        self.camera_source_origin = (0.0, 0.0)
        map_width = world_width
        map_height = world_height

        for index, slot in enumerate(slots):
            source_x = float(slot["x"] + slot["w"] / 2)
            source_y = float(slot["y"] + slot["h"] / 2)
            normalized_x = (source_x - source_left) / source_width
            normalized_y = (source_y - source_top) / source_height
            center_x = int(left + self.grid_size + normalized_x * max(1, map_width - self.grid_size * 2))
            center_y = int(top + self.grid_size + normalized_y * max(1, map_height - self.grid_size * 2))
            current_id = slot_id(slot, index)
            self.slot_centers[current_id] = (center_x, center_y)
            self.distance_centers[current_id] = (center_x, center_y)

        for current_id, (normalized_x, normalized_y) in self.position_overrides.items():
            if current_id in self.slot_centers:
                self.slot_centers[current_id] = (
                    int(left + normalized_x * map_width),
                    int(top + normalized_y * map_height),
                )

        default_slot_size = self._standard_slot_size()
        self._clamp_centers_to_map(default_slot_size)
        if self.snap_to_grid:
            self._snap_layout_to_grid(default_slot_size)
        for current_id, (center_x, center_y) in self.slot_centers.items():
            slot_width, slot_height = self._slot_size(current_id, default_slot_size)
            half_width = slot_width // 2
            half_height = slot_height // 2
            center_x = max(left + half_width, min(right - half_width, center_x))
            center_y = max(top + half_height, min(bottom - half_height, center_y))
            self.slot_centers[current_id] = (center_x, center_y)
            self.slot_rects[current_id] = (
                center_x - half_width,
                center_y - half_height,
                center_x + half_width,
                center_y + half_height,
            )
            self.slot_polygons[current_id] = np.array(
                [
                    (center_x - half_width, center_y - half_height),
                    (center_x + half_width, center_y - half_height),
                    (center_x + half_width, center_y + half_height),
                    (center_x - half_width, center_y + half_height),
                ],
                dtype=np.int32,
            )

        self.map_routes = [[self._source_to_map(point) for point in route] for route in self.routes]
        self.map_road_areas = [[self._source_to_map(point) for point in area] for area in self.road_areas]

    def _clamp_custom_view_offset(self):
        viewport_left, viewport_top, viewport_right, viewport_bottom = self.map_bounds
        viewport_width = viewport_right - viewport_left
        viewport_height = viewport_bottom - viewport_top
        world_width, world_height = self.custom_world_size
        maximum_x = max(0, world_width - viewport_width)
        maximum_y = max(0, world_height - viewport_height)
        view_x, view_y = self.custom_view_offset
        self.custom_view_offset = (
            max(0, min(maximum_x, int(view_x))),
            max(0, min(maximum_y, int(view_y))),
        )

    def _focus_custom_viewport(self):
        viewport_left, viewport_top, viewport_right, viewport_bottom = self.map_bounds
        viewport_width = viewport_right - viewport_left
        viewport_height = viewport_bottom - viewport_top
        if self.recommended_slot_id in self.slot_centers:
            target_x, target_y = self.slot_centers[self.recommended_slot_id]
        else:
            target_x, target_y = self._entry_point()
        target_world_x = target_x - self.active_map_bounds[0]
        target_world_y = target_y - self.active_map_bounds[1]
        self.custom_view_offset = (
            int(round(target_world_x - viewport_width * 0.5)),
            int(round(target_world_y - viewport_height * 0.5)),
        )
        self._clamp_custom_view_offset()

    def pan_custom_viewport(self, columns=0, rows=0):
        if self.layout_mode != "custom":
            return
        view_x, view_y = self.custom_view_offset
        self.custom_view_offset = (
            view_x + int(columns) * self.grid_size,
            view_y + int(rows) * self.grid_size,
        )
        self._clamp_custom_view_offset()

    def pan_custom_viewport_pixels(self, dx, dy):
        if self.layout_mode != "custom":
            return
        view_x, view_y = self.custom_view_offset
        self.custom_view_offset = (view_x + int(dx), view_y + int(dy))
        self._clamp_custom_view_offset()

    def zoom_custom_viewport(self, x, y, steps):
        if self.layout_mode != "custom" or steps == 0:
            return False
        old_grid_size = self.grid_size
        factor = 1.12 ** int(steps)
        new_grid_size = min(MAX_GRID_SIZE, max(MIN_GRID_SIZE, int(round(old_grid_size * factor))))
        if new_grid_size == old_grid_size:
            return False

        viewport_left, viewport_top, _, _ = self.map_bounds
        view_x, view_y = self.custom_view_offset
        world_x = view_x + max(0, int(x) - viewport_left)
        world_y = view_y + max(0, int(y) - viewport_top)
        scale = new_grid_size / old_grid_size

        self.grid_size = new_grid_size
        self.grid_step = new_grid_size
        self.custom_world_size = (
            CUSTOM_GRID_COLUMNS * self.grid_size,
            CUSTOM_GRID_ROWS * self.grid_size,
        )
        self.custom_view_offset = (
            int(round(world_x * scale - max(0, int(x) - viewport_left))),
            int(round(world_y * scale - max(0, int(y) - viewport_top))),
        )
        self._clamp_custom_view_offset()
        return True

    def toggle_slot_shape(self, current_id):
        current_shape = self.slot_shape_overrides.get(current_id)
        if current_shape is None:
            rect = self.slot_rects.get(current_id)
            if rect is None:
                return False
            current_shape = "horizontal" if rect[2] - rect[0] >= rect[3] - rect[1] else "vertical"
        return self.set_slot_shape(
            current_id,
            "vertical" if current_shape == "horizontal" else "horizontal",
        )

    def _driver_display_bounds(self, slots):
        """Render consistently sized rectangles without changing detection ROIs."""
        bounds_by_id = {}
        for index, slot in enumerate(slots):
            points = np.asarray(slot_points(slot), dtype=np.float32)
            left, top = np.min(points, axis=0)
            right, bottom = np.max(points, axis=0)
            current_id = slot_id(slot, index)
            bounds_by_id[current_id] = (float(left), float(top), float(right), float(bottom))

        # Parking bays with the same orientation represent one physical size.
        # Use their median source dimensions to remove per-slot edit drift from
        # the driver-only miniature while preserving every bay's center.
        dimensions = {"horizontal": [], "vertical": []}
        for left, top, right, bottom in bounds_by_id.values():
            orientation = "horizontal" if right - left >= bottom - top else "vertical"
            dimensions[orientation].append((right - left, bottom - top))

        normalized_bounds = {}
        for current_id, (left, top, right, bottom) in bounds_by_id.items():
            orientation = "horizontal" if right - left >= bottom - top else "vertical"
            widths, heights = zip(*dimensions[orientation])
            width = float(np.median(widths))
            height = float(np.median(heights))
            center_x = (left + right) / 2
            center_y = (top + bottom) / 2
            normalized_bounds[current_id] = (
                center_x - width / 2,
                center_y - height / 2,
                center_x + width / 2,
                center_y + height / 2,
            )

        x_edges = [edge for left, _, right, _ in normalized_bounds.values() for edge in (left, right)]
        y_edges = [edge for _, top, _, bottom in normalized_bounds.values() for edge in (top, bottom)]
        snapped_x = self._snap_nearby_edges(x_edges, self.alignment_threshold)
        snapped_y = self._snap_nearby_edges(y_edges, self.alignment_threshold)
        return {
            current_id: (snapped_x[left], snapped_y[top], snapped_x[right], snapped_y[bottom])
            for current_id, (left, top, right, bottom) in normalized_bounds.items()
        }

    @staticmethod
    def _snap_nearby_edges(values, threshold):
        """Return shared display edges for source coordinates within tolerance."""
        groups = []
        for value in sorted(float(value) for value in values):
            if groups and abs(value - (sum(groups[-1]) / len(groups[-1]))) <= threshold:
                groups[-1].append(value)
            else:
                groups.append([value])

        snapped = {}
        for group in groups:
            aligned_value = sum(group) / len(group)
            for value in group:
                snapped[value] = aligned_value
        return snapped

    def _build_camera_miniature_layout(self, slots):
        """Render an aligned rectangle-only miniature of the source parking layout."""
        map_left, map_top, map_right, map_bottom = self.map_bounds
        display_bounds = self._driver_display_bounds(slots)
        if self.camera_frame is not None and getattr(self.camera_frame, "ndim", 0) >= 2:
            source_height, source_width = self.camera_frame.shape[:2]
        else:
            source_width = max(bounds[2] for bounds in display_bounds.values())
            source_height = max(bounds[3] for bounds in display_bounds.values())

        # Authored slot regions can reach slightly outside a camera frame (for
        # example P40 in a 768px-wide source).  Fit the union instead of
        # clipping the final bay at the miniature map edge.
        source_origin_x = min(0.0, *(bounds[0] for bounds in display_bounds.values()))
        source_origin_y = min(0.0, *(bounds[1] for bounds in display_bounds.values()))
        source_right = max(float(source_width), *(bounds[2] for bounds in display_bounds.values()))
        source_bottom = max(float(source_height), *(bounds[3] for bounds in display_bounds.values()))
        source_width = max(1.0, source_right - source_origin_x)
        source_height = max(1.0, source_bottom - source_origin_y)
        available_width = max(1, map_right - map_left - CAMERA_MAP_PADDING * 2)
        available_height = max(1, map_bottom - map_top - CAMERA_MAP_PADDING * 2)

        scale = min(
            available_width / source_width,
            available_height / source_height,
        )
        viewport_width = int(round(source_width * scale))
        viewport_height = int(round(source_height * scale))
        left = map_left + CAMERA_MAP_PADDING + (available_width - viewport_width) // 2
        top = map_top + CAMERA_MAP_PADDING + (available_height - viewport_height) // 2
        # The map border remains the full viewport; the camera-proportional
        # layout is centered inside it with a safe visual margin.
        self.active_map_bounds = self.map_bounds
        self.camera_transform = (left, top, scale)
        self.camera_source_origin = (source_origin_x, source_origin_y)
        self.grid_origin = (left, top)

        def transform(point):
            return (
                int(round(left + (point[0] - source_origin_x) * scale)),
                int(round(top + (point[1] - source_origin_y) * scale)),
            )

        for index, slot in enumerate(slots):
            current_id = slot_id(slot, index)
            slot_left, slot_top, slot_right, slot_bottom = display_bounds[current_id]
            polygon = np.array(
                [
                    transform((slot_left, slot_top)),
                    transform((slot_right, slot_top)),
                    transform((slot_right, slot_bottom)),
                    transform((slot_left, slot_bottom)),
                ],
                dtype=np.int32,
            )
            self.slot_polygons[current_id] = polygon
            x, y, width, height = cv2.boundingRect(polygon)
            self.slot_rects[current_id] = (x, y, x + width, y + height)
            center = tuple(np.mean(polygon, axis=0).astype(int))
            self.slot_centers[current_id] = center
            self.distance_centers[current_id] = center

        self.map_routes = [[transform(point) for point in route] for route in self.routes]
        self.map_road_areas = [[transform(point) for point in area] for area in self.road_areas]

    def _source_to_map(self, point):
        if self.camera_transform is not None:
            left, top, scale = self.camera_transform
            source_left, source_top = self.camera_source_origin
            return (
                int(round(left + (point[0] - source_left) * scale)),
                int(round(top + (point[1] - source_top) * scale)),
            )
        left, top, right, bottom = self.active_map_bounds
        source_left, source_top, source_width, source_height = self.source_bounds
        margin = self.grid_size if self.layout_mode == "custom" else 24
        return (
            int(left + margin + (float(point[0]) - source_left) / source_width * max(1, right - left - margin * 2)),
            int(top + margin + (float(point[1]) - source_top) / source_height * max(1, bottom - top - margin * 2)),
        )

    def _clamp_centers_to_map(self, slot_size):
        left, top, right, bottom = self.active_map_bounds
        half_width = slot_size[0] // 2
        half_height = slot_size[1] // 2
        for current_id, (center_x, center_y) in self.slot_centers.items():
            self.slot_centers[current_id] = (
                max(left + half_width, min(right - half_width, center_x)),
                max(top + half_height, min(bottom - half_height, center_y)),
            )

    def _snap_layout_to_grid(self, slot_size):
        """Snap display positions to nearby unoccupied grid cells.

        This affects only the driver map. Camera-space slot coordinates remain
        unchanged so occupancy detection continues to use the selected regions.
        """
        cells = self._grid_cells(slot_size)
        if not cells:
            return

        occupied = set()
        for current_id, center in self.slot_centers.items():
            available_cells = [cell for cell in cells if cell not in occupied]
            if not available_cells:
                break
            snapped = min(available_cells, key=lambda cell: math.dist(center, cell))
            self.slot_centers[current_id] = snapped
            occupied.add(snapped)

    def _grid_cells(self, slot_size):
        left, top, right, bottom = self.active_map_bounds
        slot_width, slot_height = slot_size
        margin_x = slot_width // 2 + 6
        margin_y = slot_height // 2 + 6
        self.grid_origin = left, top
        self.grid_step = self.grid_size
        snap_step = max(
            self.grid_size,
            math.ceil((max(slot_width, slot_height) + 12) / self.grid_size) * self.grid_size,
        )
        start_x = left + math.ceil(margin_x / self.grid_size) * self.grid_size
        start_y = top + math.ceil(margin_y / self.grid_size) * self.grid_size
        return [
            (x, y)
            for y in range(start_y, bottom - margin_y + 1, snap_step)
            for x in range(start_x, right - margin_x + 1, snap_step)
        ]

    def slot_at(self, x, y):
        if self.layout_mode == "camera":
            return None
        for current_id, rect in reversed(list(self.slot_rects.items())):
            if rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]:
                return current_id
        return None

    def set_entry_point(self, x, y):
        """Save a manually selected entry point in map-relative coordinates."""
        left, top, right, bottom = self.active_map_bounds
        if not left <= x <= right or not top <= y <= bottom:
            return False
        self.entry_point_override = (
            (int(x) - left) / max(1, right - left),
            (int(y) - top) / max(1, bottom - top),
        )
        return True

    def reposition_slot(self, current_id, x, y):
        """Move one driver-map square without altering its detection region."""
        if self.layout_mode == "camera":
            return False
        rect = self.slot_rects.get(current_id)
        if rect is None:
            return False

        left, top, right, bottom = self.active_map_bounds
        slot_size = rect[2] - rect[0], rect[3] - rect[1]
        half_width = slot_size[0] // 2
        half_height = slot_size[1] // 2
        center = (
            max(left + half_width, min(right - half_width, int(x))),
            max(top + half_height, min(bottom - half_height, int(y))),
        )
        if self.snap_to_grid:
            occupied = {
                slot_center
                for slot_id, slot_center in self.slot_centers.items()
                if slot_id != current_id
            }
            available = [cell for cell in self._grid_cells(slot_size) if cell not in occupied]
            if available:
                center = min(available, key=lambda cell: math.dist(center, cell))

        self.position_overrides[current_id] = (
            (center[0] - left) / max(1, right - left),
            (center[1] - top) / max(1, bottom - top),
        )
        return True

    def set_slot_shape(self, current_id, shape):
        """Choose a horizontal or vertical rectangle for one custom-layout bay."""
        if self.layout_mode == "camera" or current_id not in self.slot_rects:
            return False
        if shape not in ("horizontal", "vertical"):
            return False
        self.slot_shape_overrides[current_id] = shape
        self.slot_size_overrides.pop(current_id, None)
        return True

    def resize_slot(self, current_id, scale):
        """Resize a selected custom-layout rectangle while preserving its orientation."""
        if self.layout_mode == "camera" or current_id not in self.slot_rects:
            return False
        rect = self.slot_rects[current_id]
        left, top, right, bottom = self.active_map_bounds
        width = max(40, min(right - left, int(round((rect[2] - rect[0]) * scale))))
        height = max(24, min(bottom - top, int(round((rect[3] - rect[1]) * scale))))
        self.slot_size_overrides[current_id] = [
            width / max(1, right - left),
            height / max(1, bottom - top),
        ]
        return True

    def _slot_size(self, current_id, default_size):
        left, top, right, bottom = self.active_map_bounds
        size = self.slot_size_overrides.get(current_id)
        if size is not None:
            return (
                max(40, int(round(size[0] * (right - left)))),
                max(24, int(round(size[1] * (bottom - top)))),
            )
        if self.slot_shape_overrides.get(current_id) == "vertical":
            return default_size[1], default_size[0]
        return default_size

    def load_positions(self, path):
        path = Path(path)
        if not path.exists():
            return
        try:
            saved_layout = json.loads(path.read_text(encoding="utf-8"))
            positions = saved_layout.get("positions", {})
            self.position_overrides = {
                str(slot_id): (float(position[0]), float(position[1]))
                for slot_id, position in positions.items()
                if isinstance(position, list)
                and len(position) == 2
                and 0.0 <= float(position[0]) <= 1.0
                and 0.0 <= float(position[1]) <= 1.0
            }
            shapes = saved_layout.get("shapes", {})
            self.slot_shape_overrides = {
                str(slot_id): shape
                for slot_id, shape in shapes.items()
                if shape in ("horizontal", "vertical")
            }
            sizes = saved_layout.get("sizes", {})
            self.slot_size_overrides = {
                str(slot_id): [float(size[0]), float(size[1])]
                for slot_id, size in sizes.items()
                if isinstance(size, list)
                and len(size) == 2
                and 0.0 < float(size[0]) <= 1.0
                and 0.0 < float(size[1]) <= 1.0
            }
            entry_point = saved_layout.get("entry_point")
            if (
                isinstance(entry_point, list)
                and len(entry_point) == 2
                and 0.0 <= float(entry_point[0]) <= 1.0
                and 0.0 <= float(entry_point[1]) <= 1.0
            ):
                self.entry_point_override = (float(entry_point[0]), float(entry_point[1]))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            print(f"Driver display layout could not be loaded from {path}.")

    def save_positions(self, path):
        path = Path(path)
        saved_layout = {
            "positions": {
                slot_id: [normalized_x, normalized_y]
                for slot_id, (normalized_x, normalized_y) in self.position_overrides.items()
            }
        }
        if self.slot_shape_overrides:
            saved_layout["shapes"] = self.slot_shape_overrides
        if self.slot_size_overrides:
            saved_layout["sizes"] = self.slot_size_overrides
        if self.entry_point_override is not None:
            saved_layout["entry_point"] = list(self.entry_point_override)
        path.write_text(json.dumps(saved_layout, indent=2) + "\n", encoding="utf-8")

    def reset_positions(self):
        self.position_overrides = {}
        self.slot_shape_overrides = {}
        self.slot_size_overrides = {}

    def _standard_slot_size(self):
        left, top, right, bottom = self.active_map_bounds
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
        slot_height = max(24, base_side // 2)
        return slot_height * 5, slot_height * 2

    def _choose_recommended_slot(self, slots, results, camera_running):
        self.guidance_source_path = []
        self.guidance_warning = ""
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

        active_entry = self._active_entry()
        if active_entry is not None:
            available_slots = {
                slot_id(slot, index): slot
                for index, slot in enumerate(slots)
                if slot_id(slot, index) in available_ids
            }
            return min(
                available_ids,
                key=lambda current_id: (
                    math.dist(
                        active_entry["point"],
                        self._source_slot_center(available_slots[current_id]),
                    ),
                    current_id,
                ),
            )

        entry = self._entry_point()
        return min(
            available_ids,
            key=lambda current_id: (
                math.dist(entry, self.distance_centers[current_id]),
                current_id,
            ),
        )

    def _draw_map(self, canvas, slots, results, camera_running):
        if self.layout_mode == "custom":
            map_layer = canvas.copy()
            self._draw_map_contents(map_layer, slots, results, camera_running)
            left, top, right, bottom = self.map_bounds
            canvas[top:bottom, left:right] = map_layer[top:bottom, left:right]
            cv2.rectangle(canvas, (left, top), (right, bottom), MAP_LINE, 1, cv2.LINE_AA)
            return

        self._draw_map_contents(canvas, slots, results, camera_running)

    def _draw_map_contents(self, canvas, slots, results, camera_running):
        left, top, right, bottom = self.active_map_bounds
        border_bounds = self.map_bounds
        cv2.rectangle(canvas, border_bounds[:2], border_bounds[2:], MAP_LINE, 1, cv2.LINE_AA)
        if self.layout_mode == "custom":
            self._draw_grid(canvas)
        self._draw_entry_approach_line(canvas)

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

        result_by_id = {result["slot_id"]: result for result in results}
        self.guidance_path = self._guidance_path(self.recommended_slot_id)
        self._draw_guidance_path(canvas)
        for index, slot in enumerate(slots):
            current_id = slot_id(slot, index)
            rect = self.slot_rects[current_id]
            polygon = self.slot_polygons[current_id]
            border, fill = self._status_colors(result_by_id.get(current_id), camera_running)
            cv2.fillPoly(canvas, [polygon], fill)
            border_width = max(1, min(2, (rect[2] - rect[0]) // 80))
            cv2.polylines(canvas, [polygon], True, border, border_width, cv2.LINE_AA)

            if current_id == self.recommended_slot_id:
                cv2.polylines(canvas, [polygon], True, GUIDE, 2, cv2.LINE_AA)
            if current_id == self.selected_slot_id and current_id != self.recommended_slot_id:
                cv2.polylines(canvas, [polygon], True, GUIDE, 1, cv2.LINE_AA)
            center = self.slot_centers[current_id]
            _centered_text(
                canvas,
                current_id,
                center,
                rect[2] - rect[0] - 12,
                min(0.55, (rect[2] - rect[0]) / 180),
                border,
                max(1, border_width // 2),
            )

        self._draw_entry(canvas)

    def _draw_grid(self, canvas):
        left, top, right, bottom = self.active_map_bounds
        origin_x, origin_y = self.grid_origin or (left, top)
        for x in range(origin_x, right + 1, self.grid_step):
            cv2.line(canvas, (x, top), (x, bottom), GRID, 1)
        for y in range(origin_y, bottom + 1, self.grid_step):
            cv2.line(canvas, (left, y), (right, y), GRID, 1)

    def _entry_point(self):
        active_entry = self._active_entry()
        if active_entry is not None:
            return self._source_to_map(active_entry["point"])
        left, top, right, bottom = self.active_map_bounds
        if self.entry_point_override is not None:
            normalized_x, normalized_y = self.entry_point_override
            return (
                int(round(left + normalized_x * (right - left))),
                int(round(top + normalized_y * (bottom - top))),
            )
        if self.entry_side == "top":
            return ((left + right) // 2, top)
        if self.entry_side == "left":
            return (left, (top + bottom) // 2)
        if self.entry_side == "right":
            return (right, (top + bottom) // 2)
        return ((left + right) // 2, bottom)

    def _active_entry(self):
        if not self.entries:
            return None
        return self.entries[self.active_entry_index]

    def _entry_side(self):
        """Use a saved entry point's nearest map edge as its approach direction."""
        if self.entry_point_override is None and self._active_entry() is None:
            return self.entry_side
        entry_x, entry_y = self._entry_point()
        left, top, right, bottom = self.active_map_bounds
        distances = {
            "left": abs(entry_x - left),
            "right": abs(right - entry_x),
            "top": abs(entry_y - top),
            "bottom": abs(bottom - entry_y),
        }
        return min(distances, key=distances.get)

    def _entry_approach_line(self):
        """Return the dotted straight-ahead line that extends into the lot."""
        left, top, right, bottom = self.active_map_bounds
        entry_x, entry_y = self._entry_point()
        entry_side = self._entry_side()
        if entry_side == "top":
            return (entry_x, min(bottom - 10, entry_y + 10)), (entry_x, bottom - 10)
        if entry_side == "bottom":
            return (entry_x, max(top + 10, entry_y - 10)), (entry_x, top + 10)
        if entry_side == "left":
            return (min(right - 10, entry_x + 10), entry_y), (right - 10, entry_y)
        return (max(left + 10, entry_x - 10), entry_y), (left + 10, entry_y)

    def _draw_entry_approach_line(self, canvas):
        """Draw a subtle dotted centre line in the configured entry direction."""
        start, end = self._entry_approach_line()
        self._dashed_line(canvas, start, end, MAP_LINE)

    def _draw_road_network(self, canvas):
        for route in self.map_routes:
            if len(route) >= 2:
                cv2.polylines(canvas, [np.array(route, dtype=np.int32)], False, (53, 69, 59), 3, cv2.LINE_AA)

    def _draw_road_areas(self, canvas):
        for area in self.map_road_areas:
            if len(area) != 4:
                continue
            polygon = np.array(area, dtype=np.int32)
            cv2.fillPoly(canvas, [polygon], (238, 238, 238))
            cv2.polylines(canvas, [polygon], True, (45, 55, 240), 3, cv2.LINE_AA)

    @staticmethod
    def _source_slot_center(slot):
        points = np.array(slot_points(slot), dtype=np.float32)
        return tuple(np.mean(points, axis=0))

    def _guidance_path(self, target_id):
        """Build a direct aisle-then-bay route for the recommended slot.

        The first leg stays on the central aisle that begins at the entry. The
        second leg is perpendicular to that aisle, so every route has at most
        one turn instead of following arbitrary road polyline segments.
        """
        if target_id is None or target_id not in self.slot_centers:
            return []
        entry = self._entry_point()
        target = self.slot_centers[target_id]
        if self._entry_side() in ("bottom", "top"):
            turn = (entry[0], target[1])
        else:
            turn = (target[0], entry[1])

        return [entry, target] if turn == entry or turn == target else [entry, turn, target]

    def _draw_guidance_path(self, canvas):
        if len(self.guidance_path) < 2:
            return
        path = np.array(self._rounded_guidance_points(), dtype=np.int32)
        cv2.polylines(canvas, [path], False, (20, 25, 22), 8, cv2.LINE_AA)
        cv2.polylines(canvas, [path], False, GUIDE, 4, cv2.LINE_AA)

    def _rounded_guidance_points(self, maximum_radius=28, curve_steps=6):
        """Return display points with each guidance corner replaced by an arc."""
        if len(self.guidance_path) < 3:
            return self.guidance_path

        rounded_points = [self.guidance_path[0]]
        for previous, corner, following in zip(
            self.guidance_path,
            self.guidance_path[1:],
            self.guidance_path[2:],
        ):
            incoming_length = math.dist(previous, corner)
            outgoing_length = math.dist(corner, following)
            radius = min(maximum_radius, incoming_length * 0.35, outgoing_length * 0.35)
            if radius < 1:
                rounded_points.append(corner)
                continue

            start = (
                corner[0] + (previous[0] - corner[0]) * radius / incoming_length,
                corner[1] + (previous[1] - corner[1]) * radius / incoming_length,
            )
            end = (
                corner[0] + (following[0] - corner[0]) * radius / outgoing_length,
                corner[1] + (following[1] - corner[1]) * radius / outgoing_length,
            )
            rounded_points.append(tuple(map(int, map(round, start))))
            for step in range(1, curve_steps):
                ratio = step / curve_steps
                inverse_ratio = 1 - ratio
                point = (
                    inverse_ratio ** 2 * start[0]
                    + 2 * inverse_ratio * ratio * corner[0]
                    + ratio ** 2 * end[0],
                    inverse_ratio ** 2 * start[1]
                    + 2 * inverse_ratio * ratio * corner[1]
                    + ratio ** 2 * end[1],
                )
                rounded_points.append(tuple(map(int, map(round, point))))
            rounded_points.append(tuple(map(int, map(round, end))))
        rounded_points.append(self.guidance_path[-1])
        return rounded_points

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

    def _draw_entry(self, canvas):
        entry_x, entry_y = self._entry_point()
        entry_side = self._entry_side()
        direction = {
            "top": (0, 1),
            "left": (1, 0),
            "right": (-1, 0),
            "bottom": (0, -1),
        }[entry_side]
        arrow_start = (entry_x - direction[0] * 28, entry_y - direction[1] * 28)
        arrow_end = (entry_x + direction[0] * 18, entry_y + direction[1] * 18)
        cv2.arrowedLine(canvas, arrow_start, arrow_end, GUIDE, 2, cv2.LINE_AA, tipLength=0.28)
        cv2.circle(canvas, (entry_x, entry_y), 10, (20, 25, 22), -1, cv2.LINE_AA)
        cv2.circle(canvas, (entry_x, entry_y), 7, GUIDE, -1, cv2.LINE_AA)
        label_left, label_top, label_right, label_bottom, label_position = self._entry_label_bounds()
        cv2.rectangle(canvas, (label_left, label_top), (label_right, label_bottom), PANEL, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (label_left, label_top), (label_right, label_bottom), GUIDE, 1, cv2.LINE_AA)
        _put_text(canvas, "ENTRY", label_position, 0.48, GUIDE, 1)

    def _entry_label_bounds(self):
        """Place the entry label beside its marker without covering the approach line."""
        entry_x, entry_y = self._entry_point()
        left, top, right, bottom = self.active_map_bounds
        text_width, text_height = cv2.getTextSize("ENTRY", cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        padding = 5
        gap = 18
        if self._entry_side() in ("top", "bottom"):
            text_x = entry_x + gap
            if text_x + text_width + padding > right:
                text_x = entry_x - gap - text_width
            text_y = max(top + padding + text_height, min(bottom - padding, entry_y + text_height // 2))
        else:
            text_x = max(left + padding, min(right - padding - text_width, entry_x - text_width // 2))
            text_y = entry_y - gap
            if text_y - text_height - padding < top:
                text_y = entry_y + gap + text_height

        text_x = max(left + padding, min(right - padding - text_width, text_x))
        text_y = max(top + padding + text_height, min(bottom - padding, text_y))
        return (
            text_x - padding,
            text_y - text_height - padding,
            text_x + text_width + padding,
            text_y + padding,
            (text_x, text_y),
        )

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
            (GUIDE, "GUIDANCE"),
        )
        item_width = (self.width - 84) / len(legend)
        for index, (color, label) in enumerate(legend):
            x = int(42 + index * item_width)
            cv2.rectangle(canvas, (x, y - 9), (x + 14, y + 5), color, -1)
            _put_text(canvas, label, (x + 24, y + 4), 0.4, color, 1)
