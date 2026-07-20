from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_USB_CAMERA_INDEX = 1
CAMERA_BACKENDS = (
    ("DirectShow", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF),
    ("Default", cv2.CAP_ANY),
)
DROIDCAM_BACKENDS = (
    ("MSMF", cv2.CAP_MSMF),
    ("DirectShow", cv2.CAP_DSHOW),
    ("Default", cv2.CAP_ANY),
)


def parse_source(value):
    """Return an integer webcam index or a resolved video path."""
    if isinstance(value, int):
        return value

    text = str(value).strip()
    if text.lstrip("+-").isdigit():
        return int(text)

    path = Path(text).expanduser()
    if path.is_absolute():
        return str(path)

    candidates = (Path.cwd() / path, PROJECT_ROOT / path, DATA_DIR / path)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())

    return str((Path.cwd() / path).resolve())


class CameraSource:
    def __init__(
        self,
        source=DEFAULT_USB_CAMERA_INDEX,
        loop_video=True,
        display_name=None,
        prefer_droidcam_backend=False,
    ):
        self.source = parse_source(source)
        self.loop_video = loop_video
        self.display_name = display_name
        self.prefer_droidcam_backend = prefer_droidcam_backend
        self.capture = None
        self.backend_name = ""
        self.last_error = ""
        self._pending_frame = None
        self._webcam_backends = ()
        self._backend_index = -1

    @property
    def is_webcam(self):
        return isinstance(self.source, int)

    @property
    def is_opened(self):
        return self.capture is not None and self.capture.isOpened()

    @property
    def label(self):
        if self.display_name:
            return self.display_name
        if self.is_webcam:
            return f"Camera {self.source}"
        return Path(self.source).name

    def open(self):
        self.release()
        self.last_error = ""

        if self.is_webcam:
            self._webcam_backends = (
                DROIDCAM_BACKENDS if self.prefer_droidcam_backend else CAMERA_BACKENDS
            )
            if self._open_webcam_backend(0):
                return True

            self.last_error = f"Cannot open webcam index {self.source}."
            return False

        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            self.last_error = f"Cannot open video file: {self.source}"
            return False

        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            self.last_error = f"Cannot read video file: {self.source}"
            return False

        self.capture = capture
        self.backend_name = "Video file"
        self._pending_frame = frame
        return True

    def _open_webcam_backend(self, start_index):
        """Open the first backend that returns a usable initial camera frame."""
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self._pending_frame = None

        for index in range(start_index, len(self._webcam_backends)):
            backend_name, backend = self._webcam_backends[index]
            capture = cv2.VideoCapture(self.source, backend)
            if not capture.isOpened():
                capture.release()
                continue

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            frame = self._read_first_frame(capture)
            if frame is not None:
                self.capture = capture
                self.backend_name = backend_name
                self._backend_index = index
                self._pending_frame = frame
                return True
            capture.release()
        return False

    @staticmethod
    def _read_first_frame(capture):
        for _ in range(10):
            ok, frame = capture.read()
            if ok and CameraSource._is_usable_frame(frame):
                return frame
        return None

    @staticmethod
    def _is_usable_frame(frame):
        """Reject empty or nearly uniform frames produced by an invalid camera decode."""
        if frame is None or frame.ndim != 3 or frame.shape[0] < 2 or frame.shape[1] < 2:
            return False
        spatial_variation = np.std(frame, axis=(0, 1))
        return float(np.max(spatial_variation)) > 1.0

    def read(self):
        if not self.is_opened:
            return False, None

        if self._pending_frame is not None:
            frame = self._pending_frame
            self._pending_frame = None
            return True, frame

        ok, frame = self.capture.read()
        if ok and (not self.is_webcam or self._is_usable_frame(frame)):
            return True, frame

        if self.is_webcam and self._open_webcam_backend(self._backend_index + 1):
            frame = self._pending_frame
            self._pending_frame = None
            return True, frame

        if not self.is_webcam and self.loop_video:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if ok and frame is not None:
                return True, frame

        self.last_error = f"Cannot read from {self.label}."
        return False, None

    def release(self):
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self._pending_frame = None
        self._backend_index = -1
