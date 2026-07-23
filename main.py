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
    from .camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from .lens_correction import LensCorrection
    from .dashboard import (
        ACTION_MODE,
        ACTION_CAMERA_1,
        ACTION_CAMERA_2,
        ACTION_LOAD_VIDEO, ACTION_LENS_CORRECTION,
        ACTION_SELECT,
        ACTION_SELECT_ROADS,
        ACTION_SOURCE_MENU,
        ACTION_START,
        ACTION_THRESHOLD,
        ACTION_THRESHOLD_DOWN,
        ACTION_THRESHOLD_UP,
        DashboardRenderer,
    )
    from .detection import (
        MODE_AI,
        MODE_TRADITIONAL,
        TraditionalDetectionEngine,
        YOLODetectionEngine,
        load_slots,
        traditional_stats,
    )
    from .driver_display import (
        ENTRY_SIDES,
        LAYOUT_MODES,
        DriverDisplayRenderer,
        WINDOW_NAME as DRIVER_WINDOW_NAME,
    )
    from .routes import load_routes
except ImportError:
    from analytics import ParkingAnalytics
    from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
    from lens_correction import LensCorrection
    from dashboard import (
        ACTION_MODE,
        ACTION_CAMERA_1,
        ACTION_CAMERA_2,
        ACTION_LOAD_VIDEO, ACTION_LENS_CORRECTION,
        ACTION_SELECT,
        ACTION_SELECT_ROADS,
        ACTION_SOURCE_MENU,
        ACTION_START,
        ACTION_THRESHOLD,
        ACTION_THRESHOLD_DOWN,
        ACTION_THRESHOLD_UP,
        DashboardRenderer,
    )
    from detection import (
        MODE_AI,
        MODE_TRADITIONAL,
        TraditionalDetectionEngine,
        YOLODetectionEngine,
        load_slots,
        traditional_stats,
    )
    from driver_display import ENTRY_SIDES, LAYOUT_MODES, DriverDisplayRenderer, WINDOW_NAME as DRIVER_WINDOW_NAME
    from routes import load_routes


BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "parking_slots.json"
DRIVER_LAYOUT_PATH = BASE_DIR / "driver_layout.json"
ROUTES_PATH = BASE_DIR / "parking_routes.json"
DEFAULT_LENS_CALIBRATION_PATH = BASE_DIR / "lens_calibration.json"
WINDOW_NAME = "Smart Parking Admin Dashboard"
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
        driver_layout="custom",
        lens_correction=False,
        lens_calibration_path=DEFAULT_LENS_CALIBRATION_PATH,
    ):
        self.camera = CameraSource(source)
        self.lens_calibration_path = Path(lens_calibration_path)
        self.lens_correction = LensCorrection(self.camera.source, self.lens_calibration_path, lens_correction)
        self.threshold = max(0, int(threshold))
        self.active_mode = MODE_TRADITIONAL
        self.slots = load_slots(JSON_PATH)
        self.analytics = ParkingAnalytics(smoothing_frames=smoothing_frames)
        self.analytics.reset_slots(self.slots)
        self.traditional_engine = TraditionalDetectionEngine(self.threshold)
        self.ai_engine = YOLODetectionEngine()
        self.dashboard = DashboardRenderer(width, height)
        self.driver_display = DriverDisplayRenderer(
            driver_width,
            driver_height,
            driver_entry,
            driver_snap_to_grid,
            driver_grid_size,
            driver_layout,
        )
        self.driver_display.load_positions(DRIVER_LAYOUT_PATH)
        self.driver_display.set_routes(load_routes(ROUTES_PATH))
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
            self.analytics.reset_slots(self.slots)
            self.results = self.analytics.snapshot(self.slots)
            if selector_completed:
                self.start_camera()

    def select_roads(self):
        self.camera.release()
        self.current_frame = None
        selector_path = BASE_DIR / "roads_selection_section.py"
        selector_completed = False
        try:
            command = [
                sys.executable,
                str(selector_path),
                str(self.camera.source),
                "--lens-calibration",
                str(self.lens_calibration_path),
            ]
            if self.lens_correction.enabled:
                command.append("--undistort")
            subprocess.run(command, check=True)
            selector_completed = True
        except subprocess.CalledProcessError as exc:
            self.analytics.add_event(datetime.now(), f"Road selector failed ({exc.returncode})")
        finally:
            self.driver_display.set_routes(load_routes(ROUTES_PATH))
            if selector_completed:
                self.start_camera()

    def switch_mode(self):
        self.active_mode = MODE_AI if self.active_mode == MODE_TRADITIONAL else MODE_TRADITIONAL
        self.analytics.add_event(datetime.now(), f"Engine: {self.active_mode}")
        print(f"Active detection engine: {self.active_mode}")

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

    def handle_action(self, action):
        if action == ACTION_SOURCE_MENU:
            self.source_menu_open = not self.source_menu_open
        elif action == ACTION_LOAD_VIDEO:
            self.source_menu_open = False
            self.load_video()
        elif action == ACTION_CAMERA_1:
            self.source_menu_open = False
            self.set_source(1)
        elif action == ACTION_CAMERA_2:
            self.source_menu_open = False
            self.set_source(2)
        elif action == ACTION_LENS_CORRECTION:
            self.toggle_lens_correction()
        elif action == ACTION_START:
            self.start_camera()
        elif action == ACTION_SELECT:
            self.select_slots()
        elif action == ACTION_SELECT_ROADS:
            self.select_roads()
        elif action == ACTION_MODE:
            self.switch_mode()
        elif action == ACTION_THRESHOLD:
            self.input_threshold()
        elif action == ACTION_THRESHOLD_DOWN:
            self.set_threshold(self.threshold - THRESHOLD_STEP)
        elif action == ACTION_THRESHOLD_UP:
            self.set_threshold(self.threshold + THRESHOLD_STEP)

    def on_mouse(self, event, x, y, flags, param):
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
            traditional_summary=traditional_stats(self.traditional_results),
            vehicle_boxes=vehicle_boxes,
        )

    def render_driver_display(self):
        return self.driver_display.render(
            slots=self.slots,
            results=self.results,
            camera_running=self.camera.is_opened,
            camera_frame=self.current_frame,
        )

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
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.driver_entry_selection_active:
                if self.driver_display.set_entry_point(x, y):
                    self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
                    print("Driver entry point updated.")
                else:
                    print("Click inside the driver map to set the entry point.")
                self.driver_entry_selection_active = False
                return
            self.driver_drag_slot_id = self.driver_display.slot_at(x, y)
            self.driver_selected_slot_id = self.driver_drag_slot_id
            self.driver_display.selected_slot_id = self.driver_selected_slot_id
        elif event == cv2.EVENT_MOUSEMOVE and self.driver_drag_slot_id and flags & cv2.EVENT_FLAG_LBUTTON:
            self.driver_display.reposition_slot(self.driver_drag_slot_id, x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.driver_drag_slot_id:
            moved_slot_id = self.driver_drag_slot_id
            self.driver_display.reposition_slot(moved_slot_id, x, y)
            self.driver_drag_slot_id = None
            self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
            print(f"Driver map position updated for {moved_slot_id}.")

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
        if key == ord("q") or key == 27:
            self.running = False
        elif key == ord("m"):
            self.switch_mode()
        elif key == ord("s"):
            self.select_slots()
        elif key == ord("v"):
            if self.driver_selected_slot_id and self.driver_display.set_slot_shape(
                self.driver_selected_slot_id, "vertical"
            ):
                self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
                print(f"Driver map shape for {self.driver_selected_slot_id}: vertical.")
            else:
                self.select_roads()
        elif key == ord("d"):
            if self.driver_window_visible:
                self.close_driver_window()
            else:
                self.open_driver_window()
        elif key == ord("g"):
            self.driver_display.snap_to_grid = not self.driver_display.snap_to_grid
            state = "enabled" if self.driver_display.snap_to_grid else "disabled"
            print(f"Driver display grid alignment {state}.")
        elif key == ord("o"):
            self.toggle_driver_layout()
        elif key == ord("e"):
            self.driver_entry_selection_active = True
            print("Entry selection enabled: click the entry location in the driver map.")
        elif key == ord("h") and self.driver_selected_slot_id:
            shape = "horizontal"
            if self.driver_display.set_slot_shape(self.driver_selected_slot_id, shape):
                self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
                print(f"Driver map shape for {self.driver_selected_slot_id}: {shape}.")
        elif key in (ord("+"), ord("=")) and self.driver_selected_slot_id:
            if self.driver_display.resize_slot(self.driver_selected_slot_id, 1.12):
                self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
                print(f"Driver map size increased for {self.driver_selected_slot_id}.")
            else:
                self.set_threshold(self.threshold + THRESHOLD_STEP)
        elif key in (ord("-"), ord("_")) and self.driver_selected_slot_id:
            if self.driver_display.resize_slot(self.driver_selected_slot_id, 0.89):
                self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
                print(f"Driver map size reduced for {self.driver_selected_slot_id}.")
            else:
                self.set_threshold(self.threshold - THRESHOLD_STEP)
        elif key == ord("r"):
            self.driver_display.reset_positions()
            self.driver_display.save_positions(DRIVER_LAYOUT_PATH)
            print("Driver display positions reset.")
        elif key == ord("l"):
            self.toggle_lens_correction()


def build_parser():
    parser = argparse.ArgumentParser(description="Hybrid smart parking admin dashboard")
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
        default="custom",
        help="Driver layout: custom draggable bays or camera-matched slot overlay",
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
    )
    app.run(
        autostart=args.autostart,
        show_driver_display=not args.no_driver_display,
        driver_fullscreen=args.driver_fullscreen,
    )


if __name__ == "__main__":
    main()
