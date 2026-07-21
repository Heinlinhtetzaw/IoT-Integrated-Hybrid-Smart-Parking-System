"""Visually tune an equidistant fisheye profile for a live wide-angle camera."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX
from lens_correction import LensCorrection


WINDOW_NAME = "Tune Fisheye - adjust until straight lines are straight"


def _nothing(_):
    pass


def main():
    parser = argparse.ArgumentParser(description="Visually tune a wide-angle camera correction")
    parser.add_argument("--source", default=str(DEFAULT_USB_CAMERA_INDEX))
    parser.add_argument("--output", default="lens_calibration.json")
    args = parser.parse_args()
    camera = CameraSource(args.source, loop_video=False)
    if not camera.open():
        raise SystemExit(camera.last_error)
    ok, frame = camera.read()
    if not ok:
        raise SystemExit(camera.last_error)
    height, width = frame.shape[:2]
    default_focal = max(100, int(min(width, height) / 2))
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Source focal", WINDOW_NAME, default_focal, 2000, _nothing)
    cv2.createTrackbar("Output focal", WINDOW_NAME, default_focal, 2000, _nothing)
    cv2.createTrackbar("Center X", WINDOW_NAME, width // 2, width, _nothing)
    cv2.createTrackbar("Center Y", WINDOW_NAME, height // 2, height, _nothing)
    correction = LensCorrection(camera.source, args.output, enabled=True)
    print("Adjust focal lengths and center until known straight lines look straight. S saves; Q/Esc cancels.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            source_focal = max(1, cv2.getTrackbarPos("Source focal", WINDOW_NAME))
            output_focal = max(1, cv2.getTrackbarPos("Output focal", WINDOW_NAME))
            center_x = cv2.getTrackbarPos("Center X", WINDOW_NAME)
            center_y = cv2.getTrackbarPos("Center Y", WINDOW_NAME)
            profile = {"model": "equidistant", "image_size": [width, height], "camera_matrix": [[source_focal, 0, center_x], [0, source_focal, center_y], [0, 0, 1]], "output_focal_length": output_focal}
            correction.profile = {
                "model": "equidistant",
                "image_size": (width, height),
                "camera_matrix": np.asarray(profile["camera_matrix"], dtype=np.float64),
                "distortion_coefficients": np.asarray([], dtype=np.float64),
                "balance": 0.0,
                "output_focal_length": float(output_focal),
            }
            correction._map_shape = None
            corrected = correction.apply(frame)
            preview = cv2.hconcat([frame, corrected])
            cv2.putText(preview, "RAW", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(preview, "CORRECTED", (width + 15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                return
            if key == ord("s"):
                output = Path(args.output)
                config = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {"profiles": {}}
                config.setdefault("profiles", {})[correction.source_key] = profile
                output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
                print(f"Saved {correction.source_key} profile to {output}")
                return
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
