import json
from pathlib import Path

import cv2
import numpy as np


MODE_TRADITIONAL = "Traditional"
MODE_AI = "AI-Powered"
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "vehicle"}
MIN_YOLO_CONFIDENCE = 0.35
MIN_SLOT_INTERSECTION_RATIO = 0.20
MIN_BOX_INTERSECTION_RATIO = 0.30
ADAPTIVE_BLOCK_SIZE = 25
ADAPTIVE_C = 8
PROJECT_ROOT = Path(__file__).resolve().parent
CAMERA_MODEL_PATH = PROJECT_ROOT / "besttc.pt"
VIDEO_MODEL_PATH = PROJECT_ROOT / "bestvd.pt"
BASE_MODEL_PATH = PROJECT_ROOT / "yolov8n.pt"
DEFAULT_MODEL_PATH = CAMERA_MODEL_PATH


def default_model_path_for_source(source):
    """Return available source-specific YOLO weights, falling back to YOLOv8n."""
    preferred_path = CAMERA_MODEL_PATH if isinstance(source, int) else VIDEO_MODEL_PATH
    return preferred_path if preferred_path.exists() else BASE_MODEL_PATH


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


def slot_label_layout(slot, label, max_scale=1.2, min_scale=0.28, thickness=1, scale_multiplier=1.0):
    """Return a centered, slot-fitting OpenCV text position and scale.

    The available width follows the two across-row edges while the available
    height follows the two depth edges.  This keeps IDs readable on large bays
    without letting them spill into narrow or distant bays.
    """
    points = np.array(slot_points(slot), dtype=np.float32)
    across = min(
        np.linalg.norm(points[1] - points[0]),
        np.linalg.norm(points[2] - points[3]),
    )
    depth = min(
        np.linalg.norm(points[3] - points[0]),
        np.linalg.norm(points[2] - points[1]),
    )
    text_size = cv2.getTextSize(str(label), cv2.FONT_HERSHEY_SIMPLEX, 1.0, thickness)[0]
    width_scale = (across * 0.80) / max(1, text_size[0])
    height_scale = (depth * 0.48) / max(1, text_size[1])
    scale = max(min_scale, min(max_scale, width_scale, height_scale))
    scale *= max(0.1, float(scale_multiplier))
    rendered_size = cv2.getTextSize(str(label), cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    center = np.mean(points, axis=0)
    return (
        (int(round(center[0] - rendered_size[0] / 2)), int(round(center[1] + rendered_size[1] / 2))),
        scale,
    )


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
            ADAPTIVE_BLOCK_SIZE,
            ADAPTIVE_C,
        )

        results = []
        for index, slot in enumerate(slots):
            clipped = clipped_slot_rect(slot, frame.shape)
            white_pixels = 0
            roi_pixels = 0
            if clipped is not None:
                x1, y1, x2, y2 = clipped
                polygon = clipped_slot_polygon(slot, frame.shape)
                if polygon is not None:
                    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                    local_polygon = polygon - np.array([x1, y1])
                    cv2.fillPoly(mask, [local_polygon], 255)
                    masked_threshold = cv2.bitwise_and(threshold[y1:y2, x1:x2], mask)
                    white_pixels = cv2.countNonZero(masked_threshold)
                    roi_pixels = cv2.countNonZero(mask)

            normalized_score = int(round((white_pixels * 10000) / roi_pixels)) if roi_pixels else 0

            results.append({
                "slot_id": slot_id(slot, index),
                "slot": slot,
                "occupied": normalized_score > self.threshold_pixel,
                "score": white_pixels,
                "normalized_score": normalized_score,
                "roi_pixels": roi_pixels,
                "threshold": self.threshold_pixel,
                "label": str(normalized_score) if clipped is not None else "invalid slot",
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

    def switch_model(self, model_path):
        """Unload the active model and load a different YOLO weight file."""
        self.model_path = Path(model_path).resolve()
        self.model = None
        self.vehicle_boxes = []
        self.error = "Not loaded"
        return self.load()

    def detect(self, frame, slots):
        self.vehicle_boxes = []
        if self.model is None:
            return [self._offline_result(slot, index) for index, slot in enumerate(slots)]

        detections = self.model(frame, verbose=False, conf=MIN_YOLO_CONFIDENCE)
        detections = detections[0] if detections else None
        vehicle_detections = self._vehicle_detections(detections)
        results = []

        for index, slot in enumerate(slots):
            polygon = clipped_slot_polygon(slot, frame.shape)
            if polygon is None:
                results.append(self._offline_result(slot, index, "invalid slot"))
                continue

            best_confidence = 0.0
            best_label = "empty"

            for detection in vehicle_detections:
                match = vehicle_overlaps_slot(detection["box"], polygon)
                if not match:
                    continue

                confidence = detection["confidence"]
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_label = f"{detection['label']} {confidence:.2f}"

            occupied = best_confidence >= MIN_YOLO_CONFIDENCE
            results.append({
                "slot_id": slot_id(slot, index),
                "slot": slot,
                "occupied": occupied,
                "score": best_confidence,
                "label": best_label if occupied else "empty",
            })
        return results

    def _vehicle_detections(self, detections):
        if detections is None:
            return []

        vehicles = []
        names = detections.names
        for box in detections.boxes:
            class_id = int(box.cls[0])
            label = str(names[class_id]).lower()
            if label not in VEHICLE_LABELS:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0])
            vehicle_box = (float(x1), float(y1), float(x2), float(y2))
            vehicles.append({
                "box": vehicle_box,
                "label": label,
                "confidence": confidence,
            })
            self.vehicle_boxes.append((
                int(x1),
                int(y1),
                int(x2),
                int(y2),
                label,
                confidence,
            ))
        return vehicles

    @staticmethod
    def _offline_result(slot, index, label="AI offline"):
        return {
            "slot_id": slot_id(slot, index),
            "slot": slot,
            "occupied": False,
            "score": 0,
            "label": label,
        }


def vehicle_overlaps_slot(box, slot_polygon):
    """Return True when a full-frame vehicle box plausibly occupies a slot."""
    x1, y1, x2, y2 = box
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    bottom_center = ((x1 + x2) / 2, y2)
    if (
        cv2.pointPolygonTest(slot_polygon, center, False) >= 0
        or cv2.pointPolygonTest(slot_polygon, bottom_center, False) >= 0
    ):
        return True

    box_polygon = np.array(
        [(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        dtype=np.float32,
    )
    slot_polygon = np.array(slot_polygon, dtype=np.float32)
    intersection_area, _ = cv2.intersectConvexConvex(slot_polygon, box_polygon)
    if intersection_area <= 0:
        return False

    slot_area = max(1.0, abs(cv2.contourArea(slot_polygon)))
    box_area = max(1.0, abs(cv2.contourArea(box_polygon)))
    return (
        intersection_area / slot_area >= MIN_SLOT_INTERSECTION_RATIO
        and intersection_area / box_area >= MIN_BOX_INTERSECTION_RATIO
    )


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
