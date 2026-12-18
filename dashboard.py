import math

import cv2
import numpy as np

try:
    from .detection import clipped_slot_polygon, clipped_slot_rect, slot_id, slot_label_layout, summarize_results
except ImportError:
    from detection import clipped_slot_polygon, clipped_slot_rect, slot_id, slot_label_layout, summarize_results


ACTION_START = "start_camera"
ACTION_SELECT = "select_slots"
ACTION_MODE = "switch_mode"
ACTION_MODEL = "switch_ai_model"
ACTION_THRESHOLD = "input_threshold"
ACTION_THRESHOLD_DOWN = "threshold_down"
ACTION_THRESHOLD_UP = "threshold_up"
ACTION_CALIBRATE_EMPTY = "calibrate_empty"
ACTION_CALIBRATE_OCCUPIED = "calibrate_occupied"
ACTION_APPLY_CALIBRATION = "apply_calibration"
ACTION_CONFIRM_CALIBRATION = "confirm_calibration"
ACTION_CANCEL_CALIBRATION = "cancel_calibration"
ACTION_DRIVER_ALIGNMENT = "input_driver_alignment"
ACTION_SOURCE_MENU = "source_menu"
ACTION_LOAD_VIDEO = "load_video"
ACTION_CAMERA_1 = "camera_1"
ACTION_CAMERA_2 = "camera_2"
ACTION_LENS_CORRECTION = "lens_correction"
ACTION_GUIDANCE_EDITOR = "guidance_editor"
ACTION_EDITOR_ENTRY = "editor_entry"
ACTION_EDITOR_SAVE = "editor_save"
ACTION_EDITOR_BACK = "editor_back"
ACTION_EDITOR_CAMERA = "editor_camera"
ACTION_EDITOR_CUSTOM = "editor_custom"

BG = (12, 13, 14)
SURFACE = (29, 30, 31)
LINE = (205, 210, 214)
TEXT = (242, 242, 242)
MUTED = (160, 166, 170)
GREEN = (86, 218, 146)
RED = (82, 87, 235)
AMBER = (84, 196, 241)
CYAN = (218, 205, 82)


def _rounded_rect(image, top_left, bottom_right, color, radius=18):
    x1, y1 = top_left
    x2, y2 = bottom_right
    radius = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for center in (
        (x1 + radius, y1 + radius),
        (x2 - radius, y1 + radius),
        (x1 + radius, y2 - radius),
        (x2 - radius, y2 - radius),
    ):
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)


def _put_text(image, text, position, scale=0.46, color=TEXT, thickness=1):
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


def _truncate(text, limit):
    text = str(text)
    return text if len(text) <= limit else text[:max(0, limit - 3)] + "..."


def annotate_frame(frame, results, analytics, vehicle_boxes=(), selected_slot_ids=()):
    annotated = frame.copy()
    selected_slot_ids = {str(current_id) for current_id in selected_slot_ids}
    for result in results:
        clipped = clipped_slot_rect(result["slot"], annotated.shape)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        polygon = clipped_slot_polygon(result["slot"], annotated.shape)
        color = CYAN if result["slot_id"] in selected_slot_ids else (RED if result["occupied"] else GREEN)
        if result.get("stabilizing"):
            color = AMBER
        if polygon is not None:
            cv2.polylines(annotated, [polygon], True, color, 2, cv2.LINE_AA)
        label_position, label_scale = slot_label_layout(result["slot"], result["slot_id"])
        _put_text(annotated, result["slot_id"], label_position, label_scale, color, 1)
        _put_text(
            annotated,
            analytics.duration_label(result["slot_id"]),
            (x1 + 4, max(y1 + 32, y2 - 7)),
            0.46,
            TEXT,
            1,
        )

    for x1, y1, x2, y2, label, confidence in vehicle_boxes:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), CYAN, 2)
        _put_text(annotated, f"{label} {confidence:.2f}", (x1, max(18, y1 - 7)), 0.45, CYAN)
    return annotated


class DashboardRenderer:
    def __init__(self, width=1100, height=700):
        self.width = max(900, int(width))
        self.height = max(620, int(height))
        self.buttons = {}
        self.event_scroll_offset = 0
        self.event_scrollbar_rect = None
        self.event_scrollbar_thumb = None
        self.event_count = 0
        self.visible_event_rows = 3
        self.visible_events = []
        self.slot_status_map_ids = []
        self._last_event_token = None
        self.preview_transform = None

    def render(
        self,
        frame,
        results,
        slots,
        analytics,
        active_mode,
        threshold,
        fps,
        source_label,
        camera_running,
        source_menu_open=False,
        lens_correction_label="LENS OFF",
        camera_error="",
        yolo_available=False,
        ai_model_label="besttc.pt",
        ai_default_model_label="besttc.pt",
        traditional_summary=(0, 0, 0),
        driver_alignment_threshold=10,
        vehicle_boxes=(),
        calibration_selection_label=None,
        calibration_selected_slot_ids=(),
        calibration_capturing=False,
        calibration_remaining_frames=0,
        calibration_recommendation=None,
    ):
        canvas = np.full((self.height, self.width, 3), BG, dtype=np.uint8)
        margin = 16
        _rounded_rect(canvas, (margin, margin), (self.width - margin, self.height - margin), SURFACE, 24)

        header_bottom = 76
        # Keep space for the Traditional controls and a three-row event log at
        # the minimum dashboard height.
        preview_bottom = int(self.height * 0.51)
        # Traditional calibration adds one compact control row; reserve enough
        # vertical space for it even at the minimum dashboard height.
        details_bottom = self.height - 118
        stats_right = int(self.width * 0.25)
        controls_right = int(self.width * 0.53)
        content_left = margin + 18
        content_right = self.width - margin - 18

        self.buttons = {}
        self._draw_header(canvas, active_mode, source_label, camera_running, content_left, content_right)
        cv2.line(canvas, (content_left, header_bottom), (content_right, header_bottom), LINE, 1)
        self._draw_preview(
            canvas,
            frame,
            results,
            analytics,
            vehicle_boxes,
            (content_left, header_bottom + 1, content_right, preview_bottom),
            camera_error,
            calibration_selection_label,
            calibration_selected_slot_ids,
        )
        cv2.line(canvas, (content_left, preview_bottom), (content_right, preview_bottom), LINE, 1)
        cv2.line(canvas, (stats_right, preview_bottom), (stats_right, details_bottom), LINE, 1)
        cv2.line(canvas, (controls_right, preview_bottom), (controls_right, details_bottom), LINE, 1)

        self._draw_statistics(canvas, results, content_left, preview_bottom, stats_right)
        self._draw_controls(
            canvas,
            active_mode,
            threshold,
            driver_alignment_threshold,
            yolo_available,
            ai_model_label,
            ai_default_model_label,
            traditional_summary,
            stats_right,
            controls_right,
            preview_bottom,
            details_bottom,
            calibration_selection_label,
            len(calibration_selected_slot_ids),
            calibration_capturing,
            calibration_remaining_frames,
            calibration_recommendation,
        )
        self._draw_slot_status_map(
            canvas,
            slots,
            results,
            analytics,
            controls_right,
            content_right,
            preview_bottom,
            details_bottom,
        )

        cv2.line(canvas, (content_left, details_bottom), (content_right, details_bottom), LINE, 1)
        self._draw_footer(canvas, analytics.events, fps, content_left, content_right, details_bottom)
        self._draw_source_menu(canvas, source_menu_open, content_right, lens_correction_label)
        return canvas

    def hit_test(self, x, y):
        for action, (x1, y1, x2, y2) in self.buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                return action
        return None

    def render_guidance_editor(self, frame, slots, entries, entry_mode, editor_mode="camera", custom_canvas=None):
        """Render the admin-only entry and driver-layout editing screen."""
        canvas = custom_canvas.copy() if editor_mode == "custom" and custom_canvas is not None else np.full((self.height, self.width, 3), BG, dtype=np.uint8)
        canvas_height, canvas_width = canvas.shape[:2]
        self.buttons = {}
        title = "CAMERA OVERLAY EDITOR"
        subtitle = "Define physical entry points on the camera image."
        cv2.rectangle(canvas, (24, 22), (canvas_width - 24, 86), SURFACE, -1)
        _put_text(canvas, title, (42, 52), 0.75, TEXT, 2)
        _put_text(canvas, subtitle, (42, 76), 0.42, MUTED, 1)
        self._button(canvas, ACTION_EDITOR_CAMERA, "CAMERA", (canvas_width - 168, 36, canvas_width - 42, 68), CYAN)
        if editor_mode == "custom":
            self.editor_image_rect = None
            self._button(canvas, ACTION_EDITOR_SAVE, "SAVE", (canvas_width - 250, canvas_height - 88, canvas_width - 150, canvas_height - 52), GREEN)
            self._button(canvas, ACTION_EDITOR_BACK, "BACK", (canvas_width - 138, canvas_height - 88, canvas_width - 42, canvas_height - 52), LINE)
            return canvas
        image_rect = (42, 100, canvas_width - 42, canvas_height - 104)
        x1, y1, x2, y2 = image_rect
        if frame is None:
            _put_text(canvas, "START THE CAMERA TO EDIT GUIDANCE", (x1 + 30, y1 + 60), 0.6, AMBER, 1)
            self.editor_image_rect = None
        else:
            source_height, source_width = frame.shape[:2]
            scale = min((x2 - x1) / source_width, (y2 - y1) / source_height)
            view_width = int(round(source_width * scale))
            view_height = int(round(source_height * scale))
            view_left = x1 + ((x2 - x1) - view_width) // 2
            view_top = y1 + ((y2 - y1) - view_height) // 2
            view = cv2.resize(frame, (view_width, view_height), interpolation=cv2.INTER_AREA)
            canvas[view_top:view_top + view_height, view_left:view_left + view_width] = view
            self.editor_image_rect = (view_left, view_top, view_left + view_width, view_top + view_height, source_width, source_height)

            def point_to_view(point):
                return (
                    int(view_left + point[0] / max(1, source_width) * view_width),
                    int(view_top + point[1] / max(1, source_height) * view_height),
                )

            for slot in slots:
                points = np.array([point_to_view(point) for point in slot.get("points", [])], dtype=np.int32)
                if len(points) >= 3:
                    cv2.polylines(canvas, [points], True, GREEN, 1, cv2.LINE_AA)
            for entry in entries:
                point = point_to_view(entry["point"])
                cv2.circle(canvas, point, 8, AMBER, -1, cv2.LINE_AA)
                _put_text(canvas, entry["id"], (point[0] + 10, point[1] - 8), 0.45, AMBER, 1)
            if entry_mode:
                _put_text(canvas, "ENTRY MODE: click the physical driveway", (view_left + 16, view_top + 28), 0.5, AMBER, 2)
            else:
                _put_text(canvas, "Click entry: M move, F rename, Del delete", (view_left + 16, view_top + 28), 0.42, TEXT, 1)

        self._button(canvas, ACTION_EDITOR_ENTRY, "ENTRY MODE", (42, canvas_height - 88, 190, canvas_height - 52), AMBER)
        self._button(canvas, ACTION_EDITOR_SAVE, "SAVE", (canvas_width - 250, canvas_height - 88, canvas_width - 150, canvas_height - 52), GREEN)
        self._button(canvas, ACTION_EDITOR_BACK, "BACK", (canvas_width - 138, canvas_height - 88, canvas_width - 42, canvas_height - 52), LINE)
        return canvas

    def editor_to_source(self, x, y):
        if not getattr(self, "editor_image_rect", None):
            return None
        x1, y1, x2, y2, source_width, source_height = self.editor_image_rect
        if not x1 <= x <= x2 or not y1 <= y <= y2:
            return None
        return (
            int((x - x1) / max(1, x2 - x1) * source_width),
            int((y - y1) / max(1, y2 - y1) * source_height),
        )

    def scroll_events(self, steps):
        maximum = max(0, self.event_count - self.visible_event_rows)
        self.event_scroll_offset = min(maximum, max(0, self.event_scroll_offset + int(steps)))

    def click_event_scrollbar(self, x, y):
        if self.event_scrollbar_rect is None:
            return False
        x1, y1, x2, y2 = self.event_scrollbar_rect
        if not (x1 <= x <= x2 and y1 <= y <= y2):
            return False

        maximum = max(0, self.event_count - self.visible_event_rows)
        if maximum == 0:
            self.event_scroll_offset = 0
            return True
        ratio = (y - y1) / max(1, y2 - y1)
        self.event_scroll_offset = min(maximum, max(0, round(ratio * maximum)))
        return True

    def _draw_header(self, canvas, active_mode, source_label, camera_running, left, right):
        _put_text(canvas, "Smart Parking Management System", (left + 10, 49), 0.58, TEXT, 1)
        status_color = GREEN if camera_running else MUTED
        cv2.circle(canvas, (right - 303, 44), 5, status_color, -1, cv2.LINE_AA)
        source_rect = (right - 293, 28, right - 166, 61)
        self._button(canvas, ACTION_SOURCE_MENU, f"{_truncate(source_label, 12)} v", source_rect, MUTED)
        _put_text(canvas, f"ENGINE: {active_mode.upper()}", (right - 155, 49), 0.45, AMBER, 1)

    def _draw_source_menu(self, canvas, source_menu_open, right, lens_correction_label):
        if not source_menu_open:
            return

        x1, y1, x2 = right - 293, 64, right - 166
        options = (
            (ACTION_LOAD_VIDEO, "LOAD VIDEO"),
            (ACTION_CAMERA_1, "CAMERA 1 (LOCAL)"),
            (ACTION_CAMERA_2, "CAMERA 2 (USB)"),
            (ACTION_LENS_CORRECTION, lens_correction_label),
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y1 + len(options) * 31), SURFACE, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y1 + len(options) * 31), LINE, 1, cv2.LINE_AA)
        for index, (action, label) in enumerate(options):
            top = y1 + index * 31
            self._button(canvas, action, label, (x1, top, x2, top + 31), TEXT)

    def _draw_preview(
        self, canvas, frame, results, analytics, vehicle_boxes, area, camera_error,
        calibration_selection_label=None, calibration_selected_slot_ids=(),
    ):
        x1, y1, x2, y2 = area
        if frame is None:
            message = camera_error or "CAMERA STOPPED"
            size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)[0]
            _put_text(
                canvas,
                _truncate(message, 70),
                ((x1 + x2 - size[0]) // 2, (y1 + y2) // 2),
                0.62,
                MUTED,
                1,
            )
            return

        annotated = annotate_frame(frame, results, analytics, vehicle_boxes, calibration_selected_slot_ids)
        preview_x1 = x1 + 1
        preview_y1 = y1 + 1
        available_width = x2 - preview_x1
        available_height = y2 - preview_y1
        scale = min(available_width / annotated.shape[1], available_height / annotated.shape[0])
        target_width = min(available_width, max(1, round(annotated.shape[1] * scale)))
        target_height = min(available_height, max(1, round(annotated.shape[0] * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(annotated, (target_width, target_height), interpolation=interpolation)
        target_x = preview_x1 + (available_width - target_width) // 2
        target_y = preview_y1 + (available_height - target_height) // 2
        canvas[target_y:target_y + target_height, target_x:target_x + target_width] = resized
        self.preview_transform = (target_x, target_y, target_width, target_height, annotated.shape[1], annotated.shape[0])
        if calibration_selection_label:
            _put_text(
                canvas,
                f"SELECT KNOWN {calibration_selection_label.upper()} SLOTS, THEN START",
                (target_x + 12, target_y + 28),
                0.48,
                CYAN,
                2,
            )

    def preview_to_source(self, x, y):
        if self.preview_transform is None:
            return None
        target_x, target_y, target_width, target_height, source_width, source_height = self.preview_transform
        if not (target_x <= x < target_x + target_width and target_y <= y < target_y + target_height):
            return None
        return (
            int((x - target_x) * source_width / target_width),
            int((y - target_y) * source_height / target_height),
        )

    def _draw_statistics(self, canvas, results, left, top, right):
        available, occupied, percent = summarize_results(results)
        _put_text(canvas, "STATISTICS", (left + 12, top + 27), 0.47, TEXT, 1)
        rows = (
            ("Total", len(results), TEXT),
            ("Available", available, GREEN),
            ("Occupied", occupied, RED),
            ("Occupancy", f"{percent}%", AMBER),
        )
        for index, (label, value, color) in enumerate(rows):
            y = top + 61 + index * 29
            _put_text(canvas, label, (left + 12, y), 0.45, MUTED, 1)
            value_text = str(value)
            value_width = cv2.getTextSize(value_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
            _put_text(canvas, value_text, (right - 14 - value_width, y), 0.5, color, 1)

    def _draw_controls(
        self,
        canvas,
        active_mode,
        threshold,
        driver_alignment_threshold,
        yolo_available,
        ai_model_label,
        ai_default_model_label,
        traditional_summary,
        left,
        right,
        top,
        bottom,
        calibration_selection_label=None,
        calibration_selected_count=0,
        calibration_capturing=False,
        calibration_remaining_frames=0,
        calibration_recommendation=None,
    ):
        _put_text(canvas, "CONTROLS", (left + 12, top + 27), 0.47, TEXT, 1)
        gap = 6
        button_top = top + 41
        button_left = left + 12
        button_right = right - 12
        half = (button_right - button_left - gap) // 2
        self._button(canvas, ACTION_START, "START", (button_left, button_top, button_left + half, button_top + 30))
        self._button(
            canvas,
            ACTION_SELECT,
            "SLOTS",
            (button_left + half + gap, button_top, button_right, button_top + 30),
        )
        control_width = button_right - button_left
        mode_right = button_left + int(control_width * 0.65)
        self._button(
            canvas,
            ACTION_MODE,
            f"SWITCH TO {'AI' if active_mode == 'Traditional' else 'TRADITIONAL'}",
            (left + 12, button_top + 38, mode_right, button_top + 68),
            AMBER,
        )
        self._button(
            canvas,
            ACTION_DRIVER_ALIGNMENT,
            f"ALIGN {int(round(driver_alignment_threshold))}PX",
            (mode_right + gap, button_top + 38, right - 12, button_top + 68),
            CYAN,
        )

        yolo_text = "YOLO READY" if yolo_available else "YOLO OFFLINE"
        yolo_color = GREEN if yolo_available else RED
        if active_mode == "Traditional":
            threshold_top = button_top + 78
            recommendation_ready = (
                calibration_recommendation is not None
                and not isinstance(calibration_recommendation, dict)
            ) or (
                isinstance(calibration_recommendation, dict)
                and calibration_recommendation.get("ready", False)
            )
            if isinstance(calibration_recommendation, dict) and not recommendation_ready:
                empty_low, empty_high = calibration_recommendation["empty_range"]
                occupied_low, occupied_high = calibration_recommendation["occupied_range"]
                _put_text(canvas, "REC. cannot calculate: ranges overlap.", (left + 12, threshold_top + 11), 0.31, AMBER, 1)
                _put_text(
                    canvas,
                    f"EMPTY: {empty_low}-{empty_high}; OCC: {occupied_low}-{occupied_high}",
                    (left + 12, threshold_top + 26),
                    0.31,
                    AMBER,
                    1,
                )
            else:
                threshold_label = "REC. THRESHOLD" if recommendation_ready else "Threshold"
                _put_text(canvas, threshold_label, (left + 12, threshold_top + 20), 0.42, MUTED, 1)
            self._button(canvas, ACTION_THRESHOLD_DOWN, "-", (right - 137, threshold_top, right - 104, threshold_top + 29))
            self._button(canvas, ACTION_THRESHOLD, str(threshold), (right - 98, threshold_top, right - 51, threshold_top + 29), CYAN)
            self._button(canvas, ACTION_THRESHOLD_UP, "+", (right - 45, threshold_top, right - 12, threshold_top + 29))

            calibration_top = threshold_top + 35
            calibration_width = (button_right - button_left - 2 * gap) // 3
            if calibration_selection_label:
                self._button(
                    canvas,
                    ACTION_CANCEL_CALIBRATION,
                    "CANCEL",
                    (button_left, calibration_top, button_left + calibration_width, calibration_top + 27),
                    AMBER,
                )
                self._button(
                    canvas,
                    ACTION_CONFIRM_CALIBRATION,
                    f"START {calibration_selection_label.upper()} ({calibration_selected_count})",
                    (button_left + calibration_width + gap, calibration_top, button_right, calibration_top + 27),
                    GREEN if calibration_selection_label == "empty" else RED,
                )
                return
            if calibration_capturing:
                _put_text(canvas, f"CAPTURING: {calibration_remaining_frames} FRAMES", (button_left, calibration_top + 20), 0.4, AMBER, 1)
                return
            self._button(
                canvas,
                ACTION_CALIBRATE_EMPTY,
                "CAP EMPTY",
                (button_left, calibration_top, button_left + calibration_width, calibration_top + 27),
                GREEN,
            )
            self._button(
                canvas,
                ACTION_CALIBRATE_OCCUPIED,
                "CAP OCC",
                (button_left + calibration_width + gap, calibration_top,
                 button_left + 2 * calibration_width + gap, calibration_top + 27),
                RED,
            )
            self._button(
                canvas,
                ACTION_APPLY_CALIBRATION,
                f"APPLY REC {calibration_recommendation['threshold'] if isinstance(calibration_recommendation, dict) else calibration_recommendation}"
                if recommendation_ready else "APPLY",
                (button_left + 2 * (calibration_width + gap), calibration_top, button_right, calibration_top + 27),
                CYAN,
            )
            return
        default_model_name = str(ai_default_model_label).upper()
        next_model = (
            "USE YOLOV8N.PT"
            if str(ai_model_label).lower() == str(ai_default_model_label).lower()
            else f"USE {default_model_name}"
        )
        self._button(
            canvas,
            ACTION_MODEL,
            next_model,
            (left + 12, button_top + 75, right - 12, button_top + 104),
            CYAN,
        )
        yolo_y = min(bottom - 8, button_top + 124)
        _put_text(canvas, f"MODEL: {_truncate(ai_model_label, 12).upper()}", (left + 12, yolo_y), 0.34, MUTED, 1)

        yolo_width = cv2.getTextSize(yolo_text, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)[0][0]
        _put_text(canvas, yolo_text, (right - 12 - yolo_width, yolo_y), 0.39, yolo_color, 1)

    def _button(self, canvas, action, label, rect, color=LINE):
        x1, y1, x2, y2 = rect
        self.buttons[action] = rect
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        scale = 0.37 if len(label) > 13 else 0.4
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
        available_width = max(1, x2 - x1 - 8)
        if text_size[0] > available_width:
            scale *= available_width / text_size[0]
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
        text_x = x1 + max(4, (x2 - x1 - text_size[0]) // 2)
        text_y = y1 + (y2 - y1 + text_size[1]) // 2
        _put_text(canvas, label, (text_x, text_y), scale, color, 1)

    def _draw_slot_status_map(self, canvas, slots, results, analytics, left, right, top, bottom):
        _put_text(canvas, "LIVE SLOT STATUS", (left + 12, top + 27), 0.47, TEXT, 1)
        self.slot_status_map_ids = []
        if not slots:
            _put_text(canvas, "No parking slots selected", (left + 12, top + 62), 0.44, MUTED, 1)
            return

        result_by_id = {result["slot_id"]: result for result in results}
        max_rows = max(1, min(5, (bottom - top - 52) // 24))
        columns = max(1, math.ceil(len(slots) / max_rows))
        content_width = max(1, right - left - 28)
        cell_width = content_width / columns
        compact = cell_width < 55
        marker_radius = 5 if compact else 6
        label_scale = 0.34 if compact else 0.4

        for index, slot in enumerate(slots):
            column = index // max_rows
            row = index % max_rows
            current_id = slot_id(slot, index)
            x = int(left + 16 + column * cell_width)
            y = top + 59 + row * 24
            result = result_by_id.get(current_id, {})
            color = RED if result.get("occupied", False) else GREEN
            if result.get("stabilizing", False):
                color = AMBER
            cv2.circle(canvas, (x, y - 4), marker_radius, color, -1, cv2.LINE_AA)
            _put_text(canvas, _truncate(current_id, 7), (x + marker_radius + 6, y), label_scale, TEXT, 1)
            self.slot_status_map_ids.append(current_id)

        legend_y = bottom - 13
        _put_text(canvas, "AVAILABLE", (left + 13, legend_y), 0.32, GREEN, 1)
        _put_text(canvas, "CHECKING", (left + 88, legend_y), 0.32, AMBER, 1)
        _put_text(canvas, "OCCUPIED", (left + 157, legend_y), 0.32, RED, 1)

    def _draw_footer(self, canvas, events, fps, left, right, top):
        _put_text(canvas, "RECENT EVENTS", (left + 12, top + 25), 0.44, TEXT, 1)
        _put_text(canvas, f"FPS {fps:4.1f}", (right - 74, top + 25), 0.42, CYAN, 1)
        self.visible_event_rows = 3
        self.event_count = len(events)
        latest_event = events[-1] if events else None
        if latest_event != self._last_event_token:
            self.event_scroll_offset = 0
            self._last_event_token = latest_event
        maximum = max(0, self.event_count - self.visible_event_rows)
        self.event_scroll_offset = min(self.event_scroll_offset, maximum)
        newest_first = list(reversed(events))
        visible = newest_first[
            self.event_scroll_offset:self.event_scroll_offset + self.visible_event_rows
        ]
        self.visible_events = visible

        if not events:
            _put_text(canvas, "No status changes yet", (left + 12, top + 54), 0.4, MUTED, 1)
        for index, event in enumerate(visible):
            _put_text(canvas, _truncate(event, 72), (left + 12, top + 53 + index * 22), 0.39, MUTED, 1)

        track_x1 = right - 10
        track_y1 = top + 36
        track_x2 = right - 4
        track_y2 = self.height - 30
        self.event_scrollbar_rect = (track_x1 - 5, track_y1, track_x2 + 5, track_y2)
        cv2.rectangle(canvas, (track_x1, track_y1), (track_x2, track_y2), (65, 69, 72), -1)

        track_height = max(1, track_y2 - track_y1)
        if self.event_count <= self.visible_event_rows:
            thumb_height = track_height
            thumb_y = track_y1
        else:
            thumb_height = max(14, int(track_height * self.visible_event_rows / self.event_count))
            thumb_travel = max(1, track_height - thumb_height)
            thumb_y = track_y1 + int(thumb_travel * self.event_scroll_offset / maximum)
        self.event_scrollbar_thumb = (track_x1, thumb_y, track_x2, thumb_y + thumb_height)
        cv2.rectangle(canvas, (track_x1, thumb_y), (track_x2, thumb_y + thumb_height), LINE, -1)
