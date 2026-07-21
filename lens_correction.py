"""Camera-specific optional lens distortion correction."""

import json
import math
from pathlib import Path

import cv2
import numpy as np


class LensCorrection:
    """Apply an OpenCV calibration profile without changing capture behavior."""

    def __init__(self, source, config_path, enabled=False):
        self.source = source
        self.config_path = Path(config_path)
        self.enabled = bool(enabled)
        self.profile = None
        self._generic_120 = False
        self.error = ""
        self._map_shape = None
        self._map_x = None
        self._map_y = None
        self._load_profile()

    @property
    def source_key(self):
        return f"camera:{self.source}" if isinstance(self.source, int) else str(self.source)

    @property
    def active(self):
        return self.enabled and (self.profile is not None or self._generic_120)

    @property
    def status_label(self):
        if self.active:
            return "LENS 120 PRESET" if self._generic_120 else "LENS ON"
        if self.enabled:
            return "LENS NO PROFILE"
        return "LENS OFF"

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def _load_profile(self):
        self.profile = None
        self._generic_120 = False
        self.error = ""
        if not self.config_path.exists():
            self._generic_120 = True
            return
        try:
            with self.config_path.open(encoding="utf-8") as handle:
                config = json.load(handle)
            profile = config.get("profiles", {}).get(self.source_key)
            if profile is None:
                self._generic_120 = True
                return
            model = profile.get("model", "fisheye")
            matrix = np.asarray(profile["camera_matrix"], dtype=np.float64)
            coefficients = np.asarray(profile.get("distortion_coefficients", []), dtype=np.float64)
            size = tuple(int(value) for value in profile["image_size"])
            if model not in ("fisheye", "pinhole", "equidistant") or matrix.shape != (3, 3) or len(size) != 2:
                raise ValueError("invalid model, camera_matrix, or image_size")
            if model != "equidistant" and coefficients.size == 0:
                raise ValueError("missing distortion_coefficients")
            self.profile = {
                "model": model,
                "camera_matrix": matrix,
                "distortion_coefficients": coefficients,
                "image_size": size,
                "balance": float(profile.get("balance", 0.0)),
                "output_focal_length": float(profile.get("output_focal_length", matrix[0, 0])),
            }
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.error = f"Invalid lens calibration: {exc}"

    def apply(self, frame):
        if not self.active:
            return frame
        if self._map_shape != frame.shape[:2]:
            self._build_maps(frame.shape[:2])
        return cv2.remap(frame, self._map_x, self._map_y, cv2.INTER_LINEAR)

    def _build_maps(self, frame_shape):
        height, width = frame_shape
        if self._generic_120:
            # A 120-degree equidistant lens projected into a 100-degree
            # rectilinear image. The slightly narrower output avoids black
            # borders while still visibly straightening barrel distortion.
            source_focal = width / (2 * math.radians(60))
            output_focal = width / (2 * math.tan(math.radians(50)))
            matrix = np.array(
                [[source_focal, 0, width / 2], [0, source_focal, height / 2], [0, 0, 1]],
                dtype=np.float64,
            )
            model = "equidistant"
        else:
            model = self.profile["model"]
            calibration_width, calibration_height = self.profile["image_size"]
            scale_x = width / calibration_width
            scale_y = height / calibration_height
            matrix = self.profile["camera_matrix"].copy()
            matrix[0, 0] *= scale_x
            matrix[0, 2] *= scale_x
            matrix[1, 1] *= scale_y
            matrix[1, 2] *= scale_y
            output_focal = self.profile["output_focal_length"] * scale_x
        size = (width, height)
        if model == "equidistant":
            source_focal = matrix[0, 0]
            grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
            output_x = (grid_x - width / 2) / output_focal
            output_y = (grid_y - height / 2) / output_focal
            radius = np.sqrt(output_x ** 2 + output_y ** 2)
            angle = np.arctan(radius)
            scale = np.divide(source_focal * angle, radius, out=np.full_like(radius, source_focal), where=radius > 1e-9)
            self._map_x = (matrix[0, 2] + output_x * scale).astype(np.float32)
            self._map_y = (matrix[1, 2] + output_y * scale).astype(np.float32)
        elif model == "fisheye":
            new_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                matrix,
                self.profile["distortion_coefficients"],
                size,
                np.eye(3),
                balance=self.profile["balance"],
            )
            self._map_x, self._map_y = cv2.fisheye.initUndistortRectifyMap(
                matrix, self.profile["distortion_coefficients"], np.eye(3), new_matrix, size, cv2.CV_32FC1
            )
        else:
            new_matrix, _ = cv2.getOptimalNewCameraMatrix(
                matrix, self.profile["distortion_coefficients"], size, self.profile["balance"], size
            )
            self._map_x, self._map_y = cv2.initUndistortRectifyMap(
                matrix, self.profile["distortion_coefficients"], None, new_matrix, size, cv2.CV_32FC1
            )
        self._map_shape = frame_shape
