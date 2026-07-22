import json
from pathlib import Path

import cv2
import numpy as np


MODE_TRADITIONAL = "Traditional"
MODE_AI = "AI-Powered"
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "vehicle"}
MIN_YOLO_CONFIDENCE = 0.25
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"


def slot_id(slot, index):
    return str(slot.get("id", f"P{index + 1}"))


def slot_points(slot):
    """Return a slot's four-point ROI, deriving one for legacy rectangles."""
    points = slot.get("points")
    if isinstance(points, (list, tuple)) and len(points) == 4:
        try:
            return [(int(point[0]), int(point[1])) for point in points]
        except (IndexError, TypeError, ValueError):
            pass

    x, y, width, height = slot["x"], slot["y"], slot["w"], slot["h"]
    return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


def normalize_slots(raw_slots):
    slots = []
    for index, slot in enumerate(raw_slots):
        if isinstance(slot, dict):
            normalized = dict(slot)
        elif isinstance(slot, (list, tuple)) and len(slot) == 4:
            x, y, w, h = slot
            normalized = {"x": x, "y": y, "w": w, "h": h}
        else:
            continue

        try:
            points = slot_points(normalized)
            if len(points) != 4:
                continue
            if "points" in normalized and abs(cv2.contourArea(np.array(points, dtype=np.int32))) < 16:
                continue
            xs, ys = zip(*points)
            normalized.update({
                "id": str(normalized.get("id", f"P{index + 1}")),
                "x": min(xs),
                "y": min(ys),
                "w": max(xs) - min(xs),
                "h": max(ys) - min(ys),
            })
            if "points" in normalized:
                normalized["points"] = [[x, y] for x, y in points]
        except (KeyError, TypeError, ValueError):
            continue

        if normalized["w"] > 0 and normalized["h"] > 0:
            slots.append(normalized)
    return slots


def load_slots(path):
    path = Path(path)
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_slots = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return []
    return normalize_slots(raw_slots) if isinstance(raw_slots, list) else []


def save_slots(path, slots):
    """Persist valid slot rectangles using the shared on-disk format."""
    path = Path(path)
    normalized_slots = normalize_slots(slots)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(normalized_slots, handle, indent=2)
        handle.write("\n")
    return normalized_slots


def clipped_slot_rect(slot, frame_shape):
    frame_height, frame_width = frame_shape[:2]
    x1 = max(0, int(slot["x"]))
    y1 = max(0, int(slot["y"]))
    x2 = min(frame_width, int(slot["x"] + slot["w"]))
    y2 = min(frame_height, int(slot["y"] + slot["h"]))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def clipped_slot_polygon(slot, frame_shape):
    """Return ROI points constrained to the visible frame, or None if unusable."""
    clipped = clipped_slot_rect(slot, frame_shape)
    if clipped is None:
        return None
    frame_height, frame_width = frame_shape[:2]
    points = np.array(slot_points(slot), dtype=np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, frame_width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, frame_height - 1)
    return points if abs(cv2.contourArea(points)) >= 1 else None


class TraditionalDetectionEngine:
    def __init__(self, threshold_pixel=650):
        self.threshold_pixel = threshold_pixel

    def detect(self, frame, slots):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1)
        threshold = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            25,
            16,
        )

        results = []
        for index, slot in enumerate(slots):
            clipped = clipped_slot_rect(slot, frame.shape)
            white_pixels = 0
            if clipped is not None:
                x1, y1, x2, y2 = clipped
                polygon = clipped_slot_polygon(slot, frame.shape)
                if polygon is not None:
                    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                    local_polygon = polygon - np.array([x1, y1])
                    cv2.fillPoly(mask, [local_polygon], 255)
                    masked_threshold = cv2.bitwise_and(threshold[y1:y2, x1:x2], mask)
                    white_pixels = cv2.countNonZero(masked_threshold)

            results.append({
                "slot_id": slot_id(slot, index),
                "slot": slot,
                "occupied": white_pixels > self.threshold_pixel,
                "score": white_pixels,
                "label": str(white_pixels) if clipped is not None else "invalid slot",
            })
        return results


class YOLODetectionEngine:
    def __init__(self, model_path=DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path).resolve()
        self.model = None
        self.error = "Not loaded"
        self.vehicle_boxes = []
        self.load()

    @property
    def available(self):
        return self.model is not None

    def load(self):
        if self.model is not None:
            return True
        if not self.model_path.exists():
            self.error = f"Model not found: {self.model_path}"
            return False

        try:
            from ultralytics import YOLO

            self.model = YOLO(str(self.model_path))
            self.error = ""
            return True
        except Exception as exc:
            self.model = None
            self.error = str(exc)
            return False

    def detect(self, frame, slots):
        self.vehicle_boxes = []
        if self.model is None:
            return [self._offline_result(slot, index) for index, slot in enumerate(slots)]

        results = [None] * len(slots)
        crops = []
        metadata = []

        for index, slot in enumerate(slots):
            clipped = clipped_slot_rect(slot, frame.shape)
            if clipped is None:
                results[index] = self._offline_result(slot, index, "invalid slot")
                continue
            x1, y1, x2, y2 = clipped
            crops.append(frame[y1:y2, x1:x2])
            metadata.append((index, slot, x1, y1))

        detections_by_crop = self.model(crops, verbose=False, conf=MIN_YOLO_CONFIDENCE) if crops else []
        for detections, (index, slot, crop_x, crop_y) in zip(detections_by_crop, metadata):
            best_confidence = 0.0
            best_label = "empty"
            names = detections.names

            for box in detections.boxes:
                class_id = int(box.cls[0])
                label = str(names[class_id]).lower()
                if label not in VEHICLE_LABELS:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                polygon = np.array(slot_points(slot), dtype=np.int32)
                center = (crop_x + (x1 + x2) / 2, crop_y + (y1 + y2) / 2)
                if cv2.pointPolygonTest(polygon, center, False) < 0:
                    continue
                confidence = float(box.conf[0])
                self.vehicle_boxes.append((
                    int(crop_x + x1),
                    int(crop_y + y1),
                    int(crop_x + x2),
                    int(crop_y + y2),
                    label,
                    confidence,
                ))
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

    @staticmethod
    def _offline_result(slot, index, label="AI offline"):
        return {
            "slot_id": slot_id(slot, index),
            "slot": slot,
            "occupied": False,
            "score": 0,
            "label": label,
        }


def summarize_results(results):
    occupied = sum(1 for result in results if result["occupied"])
    available = len(results) - occupied
    percent = int(round((occupied / len(results)) * 100)) if results else 0
    return available, occupied, percent


def traditional_stats(results):
    available_pixels = [result["score"] for result in results if not result["occupied"]]
    occupied_pixels = [result["score"] for result in results if result["occupied"]]
    available_max = int(np.max(available_pixels)) if available_pixels else 0
    occupied_min = int(np.min(occupied_pixels)) if occupied_pixels else 0
    suggested = int((available_max + occupied_min) / 2) if available_max and occupied_min else 0
    return available_max, occupied_min, suggested
