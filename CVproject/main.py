import cv2
import json
import os
import numpy as np
import sys
import subprocess
from datetime import datetime
from tkinter import Tk, simpledialog


DEFAULT_THRESHOLD = 650
THRESHOLD_PIXEL = DEFAULT_THRESHOLD
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "parking_slots.json")
CAMERA_INDEX = 1
CAMERA_BACKENDS = [
    ("DirectShow", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("Default", cv2.CAP_ANY),
]

MODE_TRADITIONAL = "Traditional"
MODE_AI = "AI-Powered"
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "vehicle"}
MIN_YOLO_CONFIDENCE = 0.25

cap = None
parking_slots = []
active_mode = MODE_TRADITIONAL


def load_slots():
    global parking_slots

    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r") as f:
            slots = json.load(f)

        parking_slots.clear()

        for index, slot in enumerate(slots):
            if isinstance(slot, dict):
                normalized_slot = slot.copy()
            elif isinstance(slot, (list, tuple)):
                x, y, w, h = slot
                normalized_slot = {"x": x, "y": y, "w": w, "h": h}
            else:
                continue

            normalized_slot.setdefault("id", f"P{index + 1}")
            parking_slots.append(normalized_slot)
    else:
        parking_slots.clear()


def open_camera():
    for backend_name, backend in CAMERA_BACKENDS:
        camera = cv2.VideoCapture(CAMERA_INDEX, backend)

        if not camera.isOpened():
            camera.release()
            continue

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        for _ in range(10):
            ret, frame = camera.read()
            if ret and frame is not None:
                print(f"Webcam started on index {CAMERA_INDEX} using {backend_name}.")
                return camera

        camera.release()

    print(f"Cannot open webcam index {CAMERA_INDEX}. Try CAMERA_INDEX = 0, 1, or 2.")
    return None


def start_camera():
    global cap

    if cap is not None:
        cap.release()

    cap = open_camera()


def open_slot_selector():
    global cap

    script_path = os.path.join(os.path.dirname(__file__), "slots_selection_section.py")

    if cap is not None:
        cap.release()
        cap = None

    try:
        subprocess.run([sys.executable, script_path, str(CAMERA_INDEX)], check=True)
    except subprocess.CalledProcessError as e:
        print("Error running slot selector:", e)

    load_slots()
    analytics.reset_slots(parking_slots)
    start_camera()


def input_threshold():
    global THRESHOLD_PIXEL

    Tk().withdraw()
    value = simpledialog.askinteger(
        "Input Threshold",
        "Enter exact threshold value:",
        initialvalue=THRESHOLD_PIXEL,
        minvalue=0
    )

    if value is not None:
        THRESHOLD_PIXEL = value
        traditional_engine.threshold_pixel = value
        print("Threshold set to:", THRESHOLD_PIXEL)


def slot_id(slot, index):
    return slot.get("id", f"P{index + 1}")


def clipped_slot_rect(slot, frame_shape):
    frame_height, frame_width = frame_shape[:2]
    x1 = max(0, int(slot["x"]))
    y1 = max(0, int(slot["y"]))
    x2 = min(frame_width, int(slot["x"] + slot["w"]))
    y2 = min(frame_height, int(slot["y"] + slot["h"]))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


class TraditionalDetectionEngine:
    def __init__(self, threshold_pixel):
        self.threshold_pixel = threshold_pixel

    def detect(self, frame, slots):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1)

        thresh = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            25,
            16
        )

        results = []

        for index, slot in enumerate(slots):
            x, y, w, h = slot["x"], slot["y"], slot["w"], slot["h"]
            slot_crop = thresh[y:y + h, x:x + w]
            white_pixels = cv2.countNonZero(slot_crop)
            occupied = white_pixels > self.threshold_pixel

            results.append({
                "slot_id": slot_id(slot, index),
                "slot": slot,
                "occupied": occupied,
                "score": white_pixels,
                "label": str(white_pixels),
            })

        return results


class YOLODetectionEngine:
    def __init__(self):
        self.model = None
        self.error = None
        self.vehicle_boxes = []
        self._load_model()

    @property
    def available(self):
        return self.model is not None

    def _load_model(self):
        try:
            from ultralytics import YOLO

            self.model = YOLO("yolov8n.pt")
            print("YOLO AI engine loaded with yolov8n.pt.")
        except Exception as e:
            self.error = str(e)
            self.model = None
            print("YOLO AI engine unavailable:", self.error)

    def detect(self, frame, slots):
        self.vehicle_boxes = []

        if self.model is None:
            return [{
                "slot_id": slot_id(slot, index),
                "slot": slot,
                "occupied": False,
                "score": 0,
                "label": "AI offline",
            } for index, slot in enumerate(slots)]

        results = [None] * len(slots)
        slot_crops = []
        crop_metadata = []

        for index, slot in enumerate(slots):
            clipped_rect = clipped_slot_rect(slot, frame.shape)

            if clipped_rect is None:
                results[index] = {
                    "slot_id": slot_id(slot, index),
                    "slot": slot,
                    "occupied": False,
                    "score": 0,
                    "label": "invalid slot",
                }
                continue

            x1, y1, x2, y2 = clipped_rect
            slot_crops.append(frame[y1:y2, x1:x2])
            crop_metadata.append((index, slot, x1, y1))

        if slot_crops:
            detections_by_crop = self.model(slot_crops, verbose=False, conf=MIN_YOLO_CONFIDENCE)
        else:
            detections_by_crop = []

        for detections, (index, slot, crop_x, crop_y) in zip(detections_by_crop, crop_metadata):
            names = detections.names
            best_confidence = 0
            best_label = "empty"

            for box in detections.boxes:
                class_id = int(box.cls[0])
                label = names[class_id].lower()

                if label not in VEHICLE_LABELS:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                frame_x1 = int(crop_x + x1)
                frame_y1 = int(crop_y + y1)
                frame_x2 = int(crop_x + x2)
                frame_y2 = int(crop_y + y2)
                self.vehicle_boxes.append((frame_x1, frame_y1, frame_x2, frame_y2, label, confidence))

                if confidence > best_confidence:
                    best_confidence = confidence
                    best_label = f"{label} {confidence:.2f}"

            occupied = best_confidence >= MIN_YOLO_CONFIDENCE
            results[index] = {
                "slot_id": slot_id(slot, index),
                "slot": slot,
                "occupied": occupied,
                "score": best_confidence,
                "label": best_label if occupied else "empty",
            }

        return results


class ParkingAnalytics:
    def __init__(self):
        self.slot_status = {}
        self.occupied_since = {}
        self.usage_counts = {}
        self.events = []

    def reset_slots(self, slots):
        valid_ids = {slot_id(slot, index) for index, slot in enumerate(slots)}
        self.slot_status = {key: value for key, value in self.slot_status.items() if key in valid_ids}
        self.occupied_since = {key: value for key, value in self.occupied_since.items() if key in valid_ids}
        self.usage_counts = {key: self.usage_counts.get(key, 0) for key in valid_ids}

    def update(self, results):
        now = datetime.now()

        for result in results:
            current_status = result["occupied"]
            current_id = result["slot_id"]
            previous_status = self.slot_status.get(current_id)

            if previous_status is None:
                self.slot_status[current_id] = current_status
                if current_status:
                    self.occupied_since[current_id] = now
                    self.usage_counts[current_id] = self.usage_counts.get(current_id, 0) + 1
                    self.add_event(now, f"Vehicle Entered {current_id}")
                continue

            if previous_status == current_status:
                continue

            self.slot_status[current_id] = current_status

            if current_status:
                self.occupied_since[current_id] = now
                self.usage_counts[current_id] = self.usage_counts.get(current_id, 0) + 1
                self.add_event(now, f"Vehicle Entered {current_id}")
            else:
                self.occupied_since.pop(current_id, None)
                self.add_event(now, f"Vehicle Left {current_id}")

    def add_event(self, timestamp, message):
        self.events.append(f"{timestamp.strftime('%H:%M:%S')} {message}")
        self.events = self.events[-8:]
        print(self.events[-1])

    def duration_label(self, slot_key):
        start_time = self.occupied_since.get(slot_key)

        if start_time is None:
            return "00:00"

        elapsed = datetime.now() - start_time
        total_seconds = int(elapsed.total_seconds())
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        return f"{minutes:02d}:{seconds:02d}"


def active_engine():
    if active_mode == MODE_AI:
        return ai_engine
    return traditional_engine


def draw_results(frame, results):
    for result in results:
        slot = result["slot"]
        x, y, w, h = slot["x"], slot["y"], slot["w"], slot["h"]
        color = (0, 0, 255) if result["occupied"] else (0, 255, 0)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            result["label"],
            (x, y - 5 if y - 5 > 10 else y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )
        cv2.putText(
            frame,
            analytics.duration_label(result["slot_id"]),
            (x, y + h + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    if active_mode == MODE_AI:
        for x1, y1, x2, y2, label, confidence in ai_engine.vehicle_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x1, y1 - 8 if y1 > 20 else y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 180, 0),
                1
            )


def heat_color(slot_key):
    max_count = max(analytics.usage_counts.values(), default=1)
    usage = analytics.usage_counts.get(slot_key, 0)
    ratio = usage / max(1, max_count)
    green = int(255 * (1 - ratio))
    red = int(255 * ratio)
    return (0, green, red)


def draw_heat_map(slots):
    heat_map = np.zeros((360, 600, 3), dtype=np.uint8)
    cv2.putText(heat_map, "Usage Heat Map", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(heat_map, "Green low usage   Red high usage", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    if not slots:
        cv2.putText(heat_map, "No slots configured", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        return heat_map

    max_x = max(slot["x"] + slot["w"] for slot in slots)
    max_y = max(slot["y"] + slot["h"] for slot in slots)
    scale = min(520 / max(1, max_x), 250 / max(1, max_y))
    offset_x = 40
    offset_y = 90

    for index, slot in enumerate(slots):
        current_id = slot_id(slot, index)
        x = int(slot["x"] * scale) + offset_x
        y = int(slot["y"] * scale) + offset_y
        w = max(12, int(slot["w"] * scale))
        h = max(12, int(slot["h"] * scale))
        color = heat_color(current_id)

        cv2.rectangle(heat_map, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(heat_map, (x, y), (x + w, y + h), (255, 255, 255), 1)
        cv2.putText(heat_map, current_id, (x, y - 5 if y > 110 else y + h + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return heat_map


def summarize_results(results):
    available_count = sum(1 for result in results if not result["occupied"])
    occupied_count = sum(1 for result in results if result["occupied"])
    occupancy_percent = int((occupied_count / len(results)) * 100) if results else 0
    return available_count, occupied_count, occupancy_percent


def traditional_stats(results):
    available_pixels = [result["score"] for result in results if not result["occupied"]]
    occupied_pixels = [result["score"] for result in results if result["occupied"]]
    available_max = int(np.max(available_pixels)) if available_pixels else 0
    occupied_min = int(np.min(occupied_pixels)) if occupied_pixels else 0
    suggested_average = int((available_max + occupied_min) / 2) if available_max > 0 and occupied_min > 0 else 0
    return available_max, occupied_min, suggested_average


def draw_dashboard(results):
    available_count, occupied_count, occupancy_percent = summarize_results(results)
    dashboard = np.zeros((230, 700, 3), dtype=np.uint8)

    cv2.putText(dashboard, f"ENGINE: {active_mode}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.putText(dashboard, f"TOTAL SLOTS: {len(parking_slots)}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(dashboard, f"AVAILABLE: {available_count}", (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(dashboard, f"OCCUPIED: {occupied_count}", (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(dashboard, f"OCCUPANCY: {occupancy_percent}%", (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.putText(dashboard, "Recent Events", (360, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    for index, event in enumerate(analytics.events[-5:]):
        cv2.putText(dashboard, event, (360, 70 + index * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    return dashboard


def draw_control_panel(traditional_results):
    control_ui = np.zeros((460, 700, 3), dtype=np.uint8)
    available_max, occupied_min, suggested_average = traditional_stats(traditional_results)

    cv2.rectangle(control_ui, (20, 20), (180, 60), (255, 255, 255), 2)
    cv2.putText(control_ui, "Start Camera", (40, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.rectangle(control_ui, (200, 20), (360, 60), (255, 255, 255), 2)
    cv2.putText(control_ui, "Select Slots", (225, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.rectangle(control_ui, (380, 20), (540, 60), (255, 255, 255), 2)
    cv2.putText(control_ui, "Threshold", (415, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    mode_color = (0, 255, 255) if active_mode == MODE_AI else (0, 255, 0)
    cv2.rectangle(control_ui, (560, 20), (680, 60), mode_color, 2)
    cv2.putText(control_ui, "Mode", (595, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_color, 2)

    cv2.putText(control_ui, f"Active Engine: {active_mode}", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, mode_color, 2)
    cv2.putText(control_ui, f"YOLO Ready: {'Yes' if ai_engine.available else 'No'}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if ai_engine.available else (0, 0, 255), 2)
    cv2.putText(control_ui, f"Threshold Value: {THRESHOLD_PIXEL}", (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(control_ui, f"Available Max White: {available_max}", (20, 225),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.putText(control_ui, f"Occupied Min White: {occupied_min}", (20, 265),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.putText(control_ui, f"Suggested Threshold: {suggested_average}", (20, 305),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    cv2.putText(control_ui, "Traditional: pixel density inside JSON ROI", (20, 360),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(control_ui, "AI-Powered: YOLO inside each JSON ROI crop", (20, 395),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv2.putText(control_ui, "Click Mode or press M to compare engines", (20, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    return control_ui


def control_mouse(event, x, y, flags, param):
    global active_mode

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if 20 < x < 180 and 20 < y < 60:
        start_camera()
    elif 200 < x < 360 and 20 < y < 60:
        open_slot_selector()
    elif 380 < x < 540 and 20 < y < 60:
        input_threshold()
    elif 560 < x < 680 and 20 < y < 60:
        active_mode = MODE_AI if active_mode == MODE_TRADITIONAL else MODE_TRADITIONAL
        print("Active detection engine:", active_mode)


traditional_engine = TraditionalDetectionEngine(THRESHOLD_PIXEL)
ai_engine = YOLODetectionEngine()
analytics = ParkingAnalytics()

cv2.namedWindow("Result Panel", cv2.WINDOW_NORMAL)
cv2.namedWindow("Dashboard", cv2.WINDOW_NORMAL)
cv2.namedWindow("Control Panel", cv2.WINDOW_NORMAL)
cv2.namedWindow("Heat Map", cv2.WINDOW_NORMAL)

cv2.resizeWindow("Control Panel", 700, 460)
cv2.resizeWindow("Dashboard", 700, 230)
cv2.resizeWindow("Heat Map", 600, 360)
cv2.setMouseCallback("Control Panel", control_mouse)

load_slots()
analytics.reset_slots(parking_slots)

while True:
    active_results = []
    traditional_results = []

    if cap is not None and cap.isOpened():
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Cannot read webcam frame.")
            cap.release()
            cap = None
            continue

        traditional_results = traditional_engine.detect(frame, parking_slots)
        active_results = active_engine().detect(frame, parking_slots)
        analytics.update(active_results)

        display_frame = frame.copy()
        draw_results(display_frame, active_results)
        cv2.imshow("Result Panel", display_frame)
    else:
        blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(blank_frame, "Camera stopped", (190, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        cv2.imshow("Result Panel", blank_frame)
        active_results = [{
            "slot_id": slot_id(slot, index),
            "slot": slot,
            "occupied": analytics.slot_status.get(slot_id(slot, index), False),
            "score": 0,
            "label": "no frame",
        } for index, slot in enumerate(parking_slots)]

    cv2.imshow("Dashboard", draw_dashboard(active_results))
    cv2.imshow("Control Panel", draw_control_panel(traditional_results))
    cv2.imshow("Heat Map", draw_heat_map(parking_slots))

    key = cv2.waitKey(20) & 0xFF

    if key == ord('q'):
        break
    if key == ord('m'):
        active_mode = MODE_AI if active_mode == MODE_TRADITIONAL else MODE_TRADITIONAL
        print("Active detection engine:", active_mode)

cv2.destroyAllWindows()

if cap is not None:
    cap.release()
