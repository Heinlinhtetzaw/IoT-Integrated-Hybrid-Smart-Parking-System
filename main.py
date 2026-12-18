import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from tkinter import Tk, filedialog, simpledialog

import cv2

try:
    from .analytics import ParkingAnalytics
    from .calibration import TraditionalCalibration, load_global_threshold, save_global_threshold
    from .camera import CameraSource, DEFAULT_USB_CAMERA_INDEX, LOCAL_WEBCAM_INDEX
    from .lens_correction import LensCorrection
    from .dashboard import (
        ACTION_MODE,
        ACTION_MODEL,
        ACTION_CAMERA_1,
        ACTION_CAMERA_2,
        ACTION_LOAD_VIDEO, ACTION_LENS_CORRECTION,
        ACTION_EDITOR_BACK,
        ACTION_EDITOR_CAMERA,
        ACTION_EDITOR_CUSTOM,
        ACTION_EDITOR_ENTRY,
        ACTION_EDITOR_SAVE,
        ACTION_GUIDANCE_EDITOR,
        ACTION_SELECT,
        ACTION_SOURCE_MENU,
        ACTION_START,
        ACTION_THRESHOLD,
        ACTION_THRESHOLD_DOWN,
        ACTION_THRESHOLD_UP,
        ACTION_CALIBRATE_EMPTY,
        ACTION_CALIBRATE_OCCUPIED,
        ACTION_APPLY_CALIBRATION,
        ACTION_CONFIRM_CALIBRATION,
        ACTION_CANCEL_CALIBRATION,
        ACTION_DRIVER_ALIGNMENT,
        DashboardRenderer,
    )
    from .detection import (
        MODE_AI,
        MODE_TRADITIONAL,
        BASE_MODEL_PATH,
        default_model_path_for_source,
        TraditionalDetectionEngine,
        clipped_slot_polygon,
        YOLODetectionEngine,
        load_slots,
        save_slots,
        traditional_stats,
    )
    from .driver_display import (
        ENTRY_SIDES,
        LAYOUT_MODES,
        DriverDisplayRenderer,
        WINDOW_NAME as DRIVER_WINDOW_NAME,
    )
    from .routes import load_entries, save_routes
except ImportError:
    from analytics import ParkingAnalytics
    from calibration import TraditionalCalibration, load_global_threshold, save_global_threshold
    from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX, LOCAL_WEBCAM_INDEX
    from lens_correction import LensCorrection
    from dashboard import (
        ACTION_MODE,
        ACTION_MODEL,
        ACTION_CAMERA_1,
        ACTION_CAMERA_2,
        ACTION_LOAD_VIDEO, ACTION_LENS_CORRECTION,
        ACTION_EDITOR_BACK,
        ACTION_EDITOR_CAMERA,
        ACTION_EDITOR_CUSTOM,
        ACTION_EDITOR_ENTRY,
        ACTION_EDITOR_SAVE,
        ACTION_GUIDANCE_EDITOR,
        ACTION_SELECT,
        ACTION_SOURCE_MENU,
        ACTION_START,
        ACTION_THRESHOLD,
        ACTION_THRESHOLD_DOWN,
        ACTION_THRESHOLD_UP,
        ACTION_CALIBRATE_EMPTY,
        ACTION_CALIBRATE_OCCUPIED,
        ACTION_APPLY_CALIBRATION,
        ACTION_CONFIRM_CALIBRATION,
        ACTION_CANCEL_CALIBRATION,
        ACTION_DRIVER_ALIGNMENT,
        DashboardRenderer,
    )
    from detection import (
        MODE_AI,
        MODE_TRADITIONAL,
        BASE_MODEL_PATH,
        default_model_path_for_source,
        TraditionalDetectionEngine,
        clipped_slot_polygon,
        YOLODetectionEngine,
        load_slots,
        save_slots,
        traditional_stats,
    )
    from driver_display import ENTRY_SIDES, LAYOUT_MODES, DriverDisplayRenderer, WINDOW_NAME as DRIVER_WINDOW_NAME
    from routes import load_entries, save_routes


BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "parking_slots.json"
TRADITIONAL_CALIBRATION_PATH = BASE_DIR / "traditional_calibration.json"
DRIVER_LAYOUT_PATH = BASE_DIR / "driver_layout.json"
ROUTES_PATH = BASE_DIR / "parking_routes.json"
DEFAULT_LENS_CALIBRATION_PATH = BASE_DIR / "lens_calibration.json"
WINDOW_NAME = "Smart Parking Management System Admin Dashboard"
DEFAULT_THRESHOLD = 650
THRESHOLD_STEP = 25


class SmartParkingApp:
    def __init__(
        self,
        source,
        threshold,
        smoothing_frames,
        width,
        height,
        driver_width=900,
        driver_height=600,
        driver_entry="bottom",
        driver_snap_to_grid=False,
        driver_grid_size=40,
        driver_layout="camera",
        lens_correction=False,
        lens_calibration_path=DEFAULT_LENS_CALIBRATION_PATH,
        model_path=None,
    ):
        self.camera = CameraSource(source)
        self.lens_calibration_path = Path(lens_calibration_path)
        self.lens_correction = LensCorrection(self.camera.source, self.lens_calibration_path, lens_correction)
        self.threshold = load_global_threshold(TRADITIONAL_CALIBRATION_PATH)
        if self.threshold is None:
            self.threshold = max(0, int(threshold))
        self.active_mode = MODE_TRADITIONAL
        self.slots = load_slots(JSON_PATH)
        self.analytics = ParkingAnalytics(smoothing_frames=smoothing_frames)
        self.analytics.reset_slots(self.slots)
        self.traditional_engine = TraditionalDetectionEngine(self.threshold)
        self.traditional_calibration = TraditionalCalibration()
        self.calibration_selection_label = None
        self.calibration_selected_slot_ids = set()
        initial_model_path = model_path or default_model_path_for_source(self.camera.source)
        self.ai_engine = YOLODetectionEngine(model_path=initial_model_path)
        self.dashboard = DashboardRenderer(width, height)
        self.driver_display = DriverDisplayRenderer(
            driver_width,
            driver_height,
            driver_entry,
            driver_snap_to_grid,
            driver_grid_size,
            driver_layout,
            auto_focus_guidance=False,
        )
        self.driver_display.load_positions(DRIVER_LAYOUT_PATH)
        self.driver_display.set_entries(load_entries(ROUTES_PATH))
        self.results = self.analytics.snapshot(self.slots)
        self.traditional_results = []
        self.current_frame = None
        self.fps = 0.0
        self._last_frame_time = None
        self.running = True
        self.driver_window_visible = False
        self.driver_fullscreen = False
        self.driver_drag_slot_id = None
        self.driver_selected_slot_id = None
        self.driver_entry_selection_active = False
        self.source_menu_open = False
        self.guidance_editor_active = False
        self.editor_routes = []
        self.editor_entries = []
        self.editor_entry_mode = False
        self.editor_selected_entry_id = None
        self.editor_move_entry_mode = False
        self.guidance_editor_mode = "camera"
        self.editor_drag_slot_id = None
        self.editor_pan_active = False
        self.editor_last_mouse = None
        self.custom_editor_display = DriverDisplayRenderer(
            driver_width,
            driver_height,
            driver_entry,
            driver_snap_to_grid,
            driver_grid_size,
            layout_mode="custom",
            auto_focus_guidance=False,
        )
        self.custom_editor_display.load_positions(DRIVER_LAYOUT_PATH)
        self.custom_editor_display.set_entries(load_entries(ROUTES_PATH))

    def start_camera(self):
        if self.camera.open():
            self.analytics.add_event(datetime.now(), f"Started {self.camera.label}")
            print(f"Source opened: {self.camera.label} ({self.camera.backend_name})")
            self.current_frame = None
            self._last_frame_time = None
            return

        self.analytics.add_event(datetime.now(), self.camera.last_error)
        print(self.camera.last_error)

    def set_source(self, source):
        self.camera.release()
        self.camera = CameraSource(source)
        self.lens_correction = LensCorrection(
            self.camera.source, self.lens_calibration_path, self.lens_correction.enabled
        )
        self.use_ai_model(default_model_path_for_source(self.camera.source))
        self._reset_detection_state()
        self.start_camera()

    def _reset_detection_state(self):
        self.current_frame = None
        self._last_frame_time = None
        self.fps = 0.0
        self.results = self.analytics.snapshot(self.slots)
        self.traditional_results = []

    def load_video(self):
        root = Tk()
        root.withdraw()
        try:
            filename = filedialog.askopenfilename(
                title="Load parking video",
                initialdir=BASE_DIR / "data",
                filetypes=[
                    ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                    ("All files", "*.*"),
                ],
                parent=root,
            )
        finally:
            root.destroy()
        if filename:
            self.set_source(filename)

    def use_ai_model(self, model_path):
        loaded = self.ai_engine.switch_model(model_path)
        message = f"AI model: {Path(model_path).name}"
        if not loaded:
            message = f"{message} ({self.ai_engine.error})"
        self.analytics.add_event(datetime.now(), message)
        print(message)

    def select_slots(self):
        self.camera.release()
        self.current_frame = None
        selector_path = BASE_DIR / "slots_selection_section.py"
        selector_completed = False
        try:
            command = [sys.executable, str(selector_path), str(self.camera.source), "--lens-calibration", str(self.lens_calibration_path)]
            if self.lens_correction.enabled:
                command.append("--undistort")
            subprocess.run(command, check=True)
            selector_completed = True
        except subprocess.CalledProcessError as exc:
            self.analytics.add_event(datetime.now(), f"Slot selector failed ({exc.returncode})")
        finally:
            self.slots = load_slots(JSON_PATH)
            self.traditional_calibration = TraditionalCalibration()
            entries = load_entries(ROUTES_PATH)
            self.driver_display.set_entries(entries)
            self.custom_editor_display.set_entries(entries)
            self.analytics.reset_slots(self.slots)
            self.results = self.analytics.snapshot(self.slots)
            if selector_completed:
                self.start_camera()

    def open_guidance_editor(self):
        self.guidance_editor_active = True
        self.editor_routes = []
        self.editor_entries = load_entries(ROUTES_PATH)
        self.editor_entry_mode = False
        self.editor_selected_entry_id = None
        self.editor_move_entry_mode = False
        self.guidance_editor_mode = "camera"
        self.custom_editor_display.load_positions(DRIVER_LAYOUT_PATH)

    def save_guidance_editor(self):
        save_routes(ROUTES_PATH, [], self.editor_entries)
        self.driver_display.set_entries(self.editor_entries)
        self.custom_editor_display.set_entries(self.editor_entries)
        self.custom_editor_display.save_positions(DRIVER_LAYOUT_PATH)
        self.driver_display.load_positions(DRIVER_LAYOUT_PATH)
        self.analytics.add_event(datetime.now(), "Saved guidance")

    def handle_guidance_editor_action(self, action):
        if action == ACTION_EDITOR_CAMERA:
            self.guidance_editor_mode = "camera"
        elif action == ACTION_EDITOR_ENTRY:
            self.editor_entry_mode = True
        elif action == ACTION_EDITOR_SAVE:
            self.save_guidance_editor()
        elif action == ACTION_EDITOR_BACK:
            self.guidance_editor_active = False

    def switch_mode(self):
        self.active_mode = MODE_AI if self.active_mode == MODE_TRADITIONAL else MODE_TRADITIONAL
        self.analytics.add_event(datetime.now(), f"Engine: {self.active_mode}")
        print(f"Active detection engine: {self.active_mode}")

    def switch_ai_model(self):
        current_model = self.ai_engine.model_path.resolve()
        default_model_path = default_model_path_for_source(self.camera.source)
        next_model = BASE_MODEL_PATH if current_model == default_model_path.resolve() else default_model_path
        self.use_ai_model(next_model)

    def toggle_driver_layout(self):
        current_index = LAYOUT_MODES.index(self.driver_display.layout_mode)
        self.driver_display.layout_mode = LAYOUT_MODES[(current_index + 1) % len(LAYOUT_MODES)]
        label = self.driver_display.layout_mode.upper()
        self.analytics.add_event(datetime.now(), f"Driver layout: {label}")
        print(f"Driver layout: {label}")

    def toggle_lens_correction(self):
        self.lens_correction.set_enabled(not self.lens_correction.enabled)
        message = self.lens_correction.status_label
        self.analytics.add_event(datetime.now(), message)
        print(f"Lens correction: {message}. Re-select slots after changing this setting.")

    def input_threshold(self):
        root = Tk()
        root.withdraw()
        try:
            value = simpledialog.askinteger(
                "Traditional Detection Threshold",
                "Enter the white-pixel threshold:",
                initialvalue=self.threshold,
                minvalue=0,
                parent=root,
            )
        finally:
            root.destroy()
        if value is not None:
            self.set_threshold(value)

    def set_threshold(self, value):
        self.threshold = max(0, int(value))
        self.traditional_engine.threshold_pixel = self.threshold
        print(f"Threshold set to: {self.threshold}")

    def start_traditional_capture(self, label):
        if not self.camera.is_opened or not self.slots:
            print("Start the camera and configure slots before calibration.")
            return
        if label == "empty":
            self.traditional_calibration.reset()
        self.calibration_selection_label = label
        self.calibration_selected_slot_ids = set()
        print(f"Select the known {label} slots in the preview, then click START {label.upper()}.")

    def confirm_traditional_capture(self):
        if not self.calibration_selection_label:
            return
        if not self.calibration_selected_slot_ids:
            print("Select at least one slot in the preview before starting capture.")
            return
        label = self.calibration_selection_label
        selected_ids = self.calibration_selected_slot_ids.copy()
        self.traditional_calibration.start_capture(label, selected_ids)
        self.calibration_selection_label = None
        self.calibration_selected_slot_ids = set()
        self.analytics.add_event(datetime.now(), f"Capturing {label}: {', '.join(sorted(selected_ids))}")
        print(f"Capturing {label} samples for {len(selected_ids)} slot(s), 30 frames.")

    def cancel_traditional_capture_selection(self):
        self.calibration_selection_label = None
        self.calibration_selected_slot_ids = set()

    def toggle_calibration_slot_at(self, x, y):
        if not self.calibration_selection_label or self.current_frame is None:
            return False
        point = self.dashboard.preview_to_source(x, y)
        if point is None:
            return False
        for index, slot in reversed(list(enumerate(self.slots))):
            polygon = clipped_slot_polygon(slot, self.current_frame.shape)
            if polygon is None or cv2.pointPolygonTest(polygon, point, False) < 0:
                continue
            current_id = str(slot.get("id", f"P{index + 1}"))
            if current_id in self.calibration_selected_slot_ids:
                self.calibration_selected_slot_ids.remove(current_id)
            else:
                self.calibration_selected_slot_ids.add(current_id)
            return True
        return False

    def apply_traditional_calibration(self):
        recommended = self.traditional_calibration.global_suggestion()
        if recommended is None:
            print("No safe global recommendation is ready. Capture EMPTY and OCCUPIED slots with separated density ranges.")
            return
        save_global_threshold(TRADITIONAL_CALIBRATION_PATH, self.threshold)
        self.analytics.add_event(datetime.now(), f"Applied global Traditional threshold: {self.threshold}")
        print(f"Applied global Traditional threshold: {self.threshold}")

    def update_calibrated_global_threshold(self):
        recommended = self.traditional_calibration.global_suggestion()
        if recommended is None:
            return
        self.set_threshold(recommended)
        print(f"Calibration updated the live global threshold to: {recommended}")

    def input_driver_alignment_threshold(self):
        root = Tk()
        root.withdraw()
        try:
            value = simpledialog.askinteger(
                "Driver Display Alignment",
                "Align nearby slot edges within this many source pixels:",
                initialvalue=int(round(self.driver_display.alignment_threshold)),
                minvalue=0,
                maxvalue=80,
                parent=root,
            )
        finally:
            root.destroy()
        if value is not None:
            self.driver_display.set_alignment_threshold(value)
            print(f"Driver display alignment set to: {value}px")

    def handle_action(self, action):
        if action == ACTION_SOURCE_MENU:
            self.source_menu_open = not self.source_menu_open
        elif action == ACTION_LOAD_VIDEO:
            self.source_menu_open = False
            self.load_video()
        elif action == ACTION_CAMERA_1:
            self.source_menu_open = False
            self.set_source(LOCAL_WEBCAM_INDEX)
        elif action == ACTION_CAMERA_2:
            self.source_menu_open = False
            self.set_source(DEFAULT_USB_CAMERA_INDEX)
        elif action == ACTION_LENS_CORRECTION:
            self.toggle_lens_correction()
        elif action == ACTION_START:
            self.start_camera()
        elif action == ACTION_SELECT:
            self.select_slots()
        elif action == ACTION_GUIDANCE_EDITOR:
            self.open_guidance_editor()
        elif action == ACTION_MODE:
            self.switch_mode()
        elif action == ACTION_MODEL:
            self.switch_ai_model()
        elif action == ACTION_THRESHOLD:
            self.input_threshold()
        elif action == ACTION_THRESHOLD_DOWN:
            self.set_threshold(self.threshold - THRESHOLD_STEP)
        elif action == ACTION_THRESHOLD_UP:
            self.set_threshold(self.threshold + THRESHOLD_STEP)
        elif action == ACTION_CALIBRATE_EMPTY:
            self.start_traditional_capture("empty")
        elif action == ACTION_CALIBRATE_OCCUPIED:
            self.start_traditional_capture("occupied")
        elif action == ACTION_APPLY_CALIBRATION:
            self.apply_traditional_calibration()
        elif action == ACTION_CONFIRM_CALIBRATION:
            self.confirm_traditional_capture()
        elif action == ACTION_CANCEL_CALIBRATION:
            self.cancel_traditional_capture_selection()
        elif action == ACTION_DRIVER_ALIGNMENT:
            self.input_driver_alignment_threshold()

    def on_mouse(self, event, x, y, flags, param):
        if self.guidance_editor_active:
            if self.guidance_editor_mode == "custom":
                if event == cv2.EVENT_MOUSEWHEEL:
                    delta = (flags >> 16) & 0xFFFF
                    if delta >= 0x8000:
                        delta -= 0x10000
                    if self.custom_editor_display.zoom_custom_viewport(x, y, 1 if delta > 0 else -1):
                        self._sync_driver_custom_view()
                    return
                if event == cv2.EVENT_LBUTTONDOWN:
                    action = self.dashboard.hit_test(x, y)
                    if action:
                        self.handle_guidance_editor_action(action)
                        return
                    self.editor_drag_slot_id = self.custom_editor_display.slot_at(x, y)
                    self.custom_editor_display.selected_slot_id = self.editor_drag_slot_id
                    self.editor_pan_active = self.editor_drag_slot_id is None
                    self.editor_last_mouse = (x, y)
                elif event == cv2.EVENT_RBUTTONDOWN:
                    selected_slot_id = self.custom_editor_display.slot_at(x, y)
                    if selected_slot_id:
                        self.custom_editor_display.selected_slot_id = selected_slot_id
                        self.custom_editor_display.toggle_slot_shape(selected_slot_id)
                        self._sync_driver_custom_view()
                elif event == cv2.EVENT_MOUSEMOVE and self.editor_drag_slot_id and flags & cv2.EVENT_FLAG_LBUTTON:
                    self.custom_editor_display.reposition_slot(self.editor_drag_slot_id, x, y)
                    self._sync_driver_custom_view()
                elif event == cv2.EVENT_MOUSEMOVE and self.editor_pan_active and flags & cv2.EVENT_FLAG_LBUTTON:
                    if self.editor_last_mouse is not None:
                        last_x, last_y = self.editor_last_mouse
                        self.custom_editor_display.pan_custom_viewport_pixels(last_x - x, last_y - y)
                        self._sync_driver_custom_view()
                    self.editor_last_mouse = (x, y)
                elif event == cv2.EVENT_LBUTTONUP and self.editor_drag_slot_id:
                    self.custom_editor_display.reposition_slot(self.editor_drag_slot_id, x, y)
                    self._sync_driver_custom_view()
                    self.editor_drag_slot_id = None
                    self.editor_last_mouse = None
                elif event == cv2.EVENT_LBUTTONUP:
                    self.editor_pan_active = False
                    self.editor_last_mouse = None
                return
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            action = self.dashboard.hit_test(x, y)
            if action:
                self.handle_guidance_editor_action(action)
                return
            point = self.dashboard.editor_to_source(x, y)
            if point is None:
                return
            selected_entry = min(
                self.editor_entries,
                key=lambda entry: (entry["point"][0] - point[0]) ** 2 + (entry["point"][1] - point[1]) ** 2,
                default=None,
            )
            if self.editor_move_entry_mode and self.editor_selected_entry_id:
                for entry in self.editor_entries:
                    if entry["id"] == self.editor_selected_entry_id:
                        entry["point"] = list(point)
                        break
                self.editor_move_entry_mode = False
                return
            if (
                not self.editor_entry_mode
                and selected_entry is not None
                and (selected_entry["point"][0] - point[0]) ** 2 + (selected_entry["point"][1] - point[1]) ** 2 <= 24 ** 2
            ):
                self.editor_selected_entry_id = selected_entry["id"]
                return
            if self.editor_entry_mode:
                self.editor_entries.append({"id": f"E{len(self.editor_entries) + 1}", "point": list(point)})
                self.editor_entry_mode = False
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            delta = (flags >> 16) & 0xFFFF
            if delta >= 0x8000:
                delta -= 0x10000
            self.dashboard.scroll_events(1 if delta > 0 else -1)
        elif event == cv2.EVENT_LBUTTONDOWN:
            action = self.dashboard.hit_test(x, y)
            if action:
                self.handle_action(action)
            else:
                if not self.toggle_calibration_slot_at(x, y):
                    self.dashboard.click_event_scrollbar(x, y)

    def update_detection(self):
        if not self.camera.is_opened:
            self._reset_detection_state()
            return

        ok, frame = self.camera.read()
        if not ok or frame is None:
            print(self.camera.last_error)
            self.camera.release()
            self._reset_detection_state()
            return

        frame = self.lens_correction.apply(frame)
        self.current_frame = frame
        self.traditional_results = self.traditional_engine.detect(frame, self.slots)
        if self.traditional_calibration.ingest(self.traditional_results):
            self.update_calibrated_global_threshold()
            self.analytics.add_event(datetime.now(), "Traditional calibration capture complete")
            print("Traditional calibration capture complete.")
        if self.active_mode == MODE_AI:
            raw_results = self.ai_engine.detect(frame, self.slots)
        else:
            raw_results = self.traditional_results
            self.ai_engine.vehicle_boxes = []
        self.results = self.analytics.process(raw_results)
        self._update_fps()

    def _update_fps(self):
        now = time.perf_counter()
        if self._last_frame_time is not None:
            elapsed = max(now - self._last_frame_time, 0.0001)
            current_fps = 1.0 / elapsed
            self.fps = current_fps if self.fps == 0 else self.fps * 0.85 + current_fps * 0.15
        self._last_frame_time = now

    def render(self):
        if self.guidance_editor_active:
            custom_canvas = None
            if self.guidance_editor_mode == "custom":
                custom_canvas = self.custom_editor_display.render(
                    self.slots, self.results, self.camera.is_opened, self.current_frame
                )
            return self.dashboard.render_guidance_editor(
                self.current_frame,
                self.slots,
                self.editor_entries,
                self.editor_entry_mode,
                self.guidance_editor_mode,
                custom_canvas,
            )
        error = self.camera.last_error if not self.camera.is_opened else ""
        vehicle_boxes = self.ai_engine.vehicle_boxes if self.active_mode == MODE_AI else ()
        return self.dashboard.render(
            frame=self.current_frame,
            results=self.results,
            slots=self.slots,
            analytics=self.analytics,
            active_mode=self.active_mode,
            threshold=self.threshold,
            fps=self.fps,
            source_label=self.camera.label,
            camera_running=self.camera.is_opened,
            source_menu_open=self.source_menu_open,
            lens_correction_label=self.lens_correction.status_label,
            camera_error=error,
            yolo_available=self.ai_engine.available,
            ai_model_label=self.ai_engine.model_path.name,
            ai_default_model_label=default_model_path_for_source(self.camera.source).name,
            traditional_summary=traditional_stats(self.traditional_results),
            driver_alignment_threshold=self.driver_display.alignment_threshold,
            vehicle_boxes=vehicle_boxes,
            calibration_selection_label=self.calibration_selection_label,
            calibration_selected_slot_ids=self.calibration_selected_slot_ids,
            calibration_capturing=self.traditional_calibration.capturing,
            calibration_remaining_frames=self.traditional_calibration.remaining_frames,
            calibration_recommendation=self.traditional_calibration.recommendation(),
        )

    def render_driver_display(self):
        self._sync_driver_custom_view()
        return self.driver_display.render(
            slots=self.slots,
            results=self.results,
            camera_running=self.camera.is_opened,
            camera_frame=self.current_frame,
            vehicle_boxes=self.ai_engine.vehicle_boxes if self.active_mode == MODE_AI else (),
        )

    def _sync_driver_custom_view(self):
        if self.driver_display.layout_mode != "custom":
            return
        self.driver_display.grid_size = self.custom_editor_display.grid_size
        self.driver_display.grid_step = self.custom_editor_display.grid_step
        self.driver_display.custom_view_offset = self.custom_editor_display.custom_view_offset
        self.driver_display.snap_to_grid = self.custom_editor_display.snap_to_grid

    def open_driver_window(self):
        cv2.namedWindow(DRIVER_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(DRIVER_WINDOW_NAME, self.on_driver_mouse)
        if self.driver_fullscreen:
            cv2.setWindowProperty(
                DRIVER_WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN,
            )
        else:
            cv2.resizeWindow(
                DRIVER_WINDOW_NAME,
                self.driver_display.width,
                self.driver_display.height,
            )
        self.driver_window_visible = True

    def on_driver_mouse(self, event, x, y, flags, param):
        if self.driver_entry_selection_active and event == cv2.EVENT_LBUTTONDOWN:
            self.driver_entry_selection_active = False
            print("Driver display is view-only. Use Guidance editor to change entry points.")

    def close_driver_window(self):
        try:
            cv2.destroyWindow(DRIVER_WINDOW_NAME)
        except cv2.error:
            pass
        self.driver_window_visible = False

    @staticmethod
    def window_is_visible(window_name):
        try:
            return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def run(self, autostart=False, show_driver_display=True, driver_fullscreen=False):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, self.dashboard.width, self.dashboard.height)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)
        self.driver_fullscreen = driver_fullscreen
        if show_driver_display:
            self.open_driver_window()

        if autostart:
            self.start_camera()

        try:
            while self.running:
                self.update_detection()
                cv2.imshow(WINDOW_NAME, self.render())
                if self.driver_window_visible:
                    if self.window_is_visible(DRIVER_WINDOW_NAME):
                        cv2.imshow(DRIVER_WINDOW_NAME, self.render_driver_display())
                    else:
                        self.driver_window_visible = False
                key = cv2.waitKey(20) & 0xFF
                self._handle_key(key)

                if not self.window_is_visible(WINDOW_NAME):
                    break
        finally:
            self.camera.release()
            cv2.destroyAllWindows()

    def _handle_key(self, key):
        if self.guidance_editor_active:
            if self.guidance_editor_mode == "custom" and key in (81, 82, 83, 84):
                pan_by_key = {
                    81: (-1, 0),
                    82: (0, -1),
                    83: (1, 0),
                    84: (0, 1),
                }
                columns, rows = pan_by_key[key]
                self.custom_editor_display.pan_custom_viewport(columns, rows)
                self._sync_driver_custom_view()
                return
            if self.guidance_editor_mode == "custom" and self.custom_editor_display.selected_slot_id:
                selected = self.custom_editor_display.selected_slot_id
                if key in (ord("h"), ord("t")):
                    self.custom_editor_display.set_slot_shape(
                        selected, "horizontal" if key == ord("h") else "vertical"
                    )
                    return
                if key in (ord("+"), ord("=")):
                    self.custom_editor_display.resize_slot(selected, 1.12)
                    return
                if key in (ord("-"), ord("_")):
                    self.custom_editor_display.resize_slot(selected, 0.89)
                    return
            if key in (ord("q"), 27):
                self.guidance_editor_active = False
            elif key == ord("e"):
                self.editor_entry_mode = True
            elif key == ord("m") and self.editor_selected_entry_id:
                self.editor_move_entry_mode = True
            elif key == ord("f") and self.editor_selected_entry_id:
                selected = next((entry for entry in self.editor_entries if entry["id"] == self.editor_selected_entry_id), None)
                if selected is not None:
                    root = Tk()
                    root.withdraw()
                    try:
                        name = simpledialog.askstring("Rename Entry", "Entry name:", initialvalue=selected["id"], parent=root)
                    finally:
                        root.destroy()
                    if name:
                        selected["id"] = name.strip()
                        self.editor_selected_entry_id = selected["id"]
            elif key in (127, 8) and self.editor_selected_entry_id:
                self.editor_entries = [entry for entry in self.editor_entries if entry["id"] != self.editor_selected_entry_id]
                self.editor_selected_entry_id = None
            elif key == ord("r"):
                self.editor_entries = []
            elif key == ord("s"):
                self.save_guidance_editor()
            return
        if key == ord("q") or key == 27:
            self.running = False
        elif key == ord("m"):
            self.switch_mode()
        elif key == ord("s"):
            self.select_slots()
        elif key == ord("v"):
            self.open_guidance_editor()
        elif key == ord("d"):
            if self.driver_window_visible:
                self.close_driver_window()
            else:
                self.open_driver_window()
        elif key == ord("e"):
            self.driver_entry_selection_active = True
            if not self.driver_window_visible:
                self.open_driver_window()
            self.analytics.add_event(datetime.now(), "Click driver map to set entry")
            print("Click the driver guidance map to save the entry point.")
        elif key == ord("g"):
            self.driver_display.snap_to_grid = not self.driver_display.snap_to_grid
            self.custom_editor_display.snap_to_grid = self.driver_display.snap_to_grid
            state = "enabled" if self.driver_display.snap_to_grid else "disabled"
            print(f"Driver display grid alignment {state}.")
        elif key == ord("i"):
            entry_id = self.driver_display.cycle_entry()
            if entry_id is not None:
                self.analytics.add_event(datetime.now(), f"Active entry: {entry_id}")
                print(f"Active driver entry: {entry_id}")
            else:
                print("No configured driver entries to cycle.")
        elif key == ord("o"):
            print("Driver display uses the camera-scaled overlay.")
        elif key in (ord("+"), ord("=")):
            self.set_threshold(self.threshold + THRESHOLD_STEP)
        elif key in (ord("-"), ord("_")):
            self.set_threshold(self.threshold - THRESHOLD_STEP)
        elif key == ord("r"):
            self.driver_display.reset_positions()
            self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
            print("Driver display positions reset.")
        elif key == ord("l"):
            self.toggle_lens_correction()


def build_parser():
    parser = argparse.ArgumentParser(description="Smart Parking Management System admin dashboard")
    parser.add_argument(
        "--source",
        default=str(DEFAULT_USB_CAMERA_INDEX),
        help="USB webcam index or a video file path (default: 1)",
    )
    parser.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    parser.add_argument("--smoothing-frames", type=int, default=3)
    parser.add_argument("--width", type=int, default=1100)
    parser.add_argument("--height", type=int, default=700)
    parser.add_argument("--driver-width", type=int, default=900)
    parser.add_argument("--driver-height", type=int, default=600)
    parser.add_argument(
        "--driver-snap-to-grid",
        action="store_true",
        help="Start with driver-map slots aligned to the display grid",
    )
    parser.add_argument(
        "--driver-grid-size",
        type=int,
        default=40,
        help="Driver-map grid spacing in pixels (default: 40)",
    )
    parser.add_argument(
        "--driver-layout",
        choices=LAYOUT_MODES,
        default="camera",
        help="Driver layout: camera-matched slot overlay by default",
    )
    parser.add_argument(
        "--driver-entry",
        choices=ENTRY_SIDES,
        default="bottom",
        help="Parking entrance position relative to the selected-slot camera view",
    )
    parser.add_argument(
        "--no-driver-display",
        action="store_true",
        help="Start without the separate driver availability window",
    )
    parser.add_argument(
        "--driver-fullscreen",
        action="store_true",
        help="Open the driver availability window in fullscreen mode",
    )
    parser.add_argument("--autostart", action="store_true", help="Open the camera source at startup")
    parser.add_argument(
        "--undistort",
        action="store_true",
        help="Enable lens correction when a calibration profile matches the source (off by default)",
    )
    parser.add_argument(
        "--lens-calibration",
        default=str(DEFAULT_LENS_CALIBRATION_PATH),
        help="Path to the lens calibration JSON file",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="YOLO model path for AI mode; defaults to besttc.pt for cameras and bestvd.pt for videos, with yolov8n.pt fallback",
    )
    return parser


def main():
    args = build_parser().parse_args()
    app = SmartParkingApp(
        source=args.source,
        threshold=args.threshold,
        smoothing_frames=args.smoothing_frames,
        width=args.width,
        height=args.height,
        driver_width=args.driver_width,
        driver_height=args.driver_height,
        driver_entry=args.driver_entry,
        driver_snap_to_grid=args.driver_snap_to_grid,
        driver_grid_size=args.driver_grid_size,
        driver_layout=args.driver_layout,
        lens_correction=args.undistort,
        lens_calibration_path=args.lens_calibration,
        model_path=args.model,
    )
    app.run(
        autostart=args.autostart,
        show_driver_display=not args.no_driver_display,
        driver_fullscreen=args.driver_fullscreen,
    )


if __name__ == "__main__":
    main()
