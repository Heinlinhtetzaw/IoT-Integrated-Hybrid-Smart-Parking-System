"""Calibrate a wide-angle camera directly from a live checkerboard feed."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from camera import CameraSource, DEFAULT_USB_CAMERA_INDEX


WINDOW_NAME = "Live Fisheye Calibration"


def main():
    parser = argparse.ArgumentParser(description="Create a fisheye profile from a live checkerboard")
    parser.add_argument("--source", default=str(DEFAULT_USB_CAMERA_INDEX))
    parser.add_argument("--corners", default="9x6", help="Inner checkerboard corners as columnsxrows")
    parser.add_argument("--square-size", type=float, default=1.0)
    parser.add_argument("--samples", type=int, default=15, help="Number of checkerboard positions to collect")
    parser.add_argument("--output", default="lens_calibration.json")
    args = parser.parse_args()
    columns, rows = (int(value) for value in args.corners.lower().split("x"))
    pattern = (columns, rows)
    object_points = np.zeros((1, columns * rows, 3), np.float64)
    object_points[0, :, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * args.square_size
    camera = CameraSource(args.source, loop_video=False)
    if not camera.open():
        raise SystemExit(camera.last_error)
    points_3d, points_2d, image_size = [], [], None
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    print("Show a checkerboard, then press Space to accept a detected view. Move it across the frame and tilt it between captures. Q/Esc cancels.")
    try:
        while len(points_3d) < args.samples:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit(camera.last_error)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, pattern)
            preview = frame.copy()
            if found:
                corners = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
                cv2.drawChessboardCorners(preview, pattern, corners, found)
            status = f"{len(points_3d)}/{args.samples}   {'BOARD FOUND - SPACE TO CAPTURE' if found else 'SHOW CHECKERBOARD'}"
            cv2.putText(preview, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0) if found else (0, 0, 255), 2)
            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                return
            if key == ord(" ") and found:
                points_3d.append(object_points.copy())
                points_2d.append(corners.reshape(1, -1, 2))
                image_size = gray.shape[::-1]
                print(f"Captured sample {len(points_3d)}/{args.samples}")
        matrix = np.zeros((3, 3))
        coefficients = np.zeros((4, 1))
        rms, matrix, coefficients, _, _ = cv2.fisheye.calibrate(
            points_3d, points_2d, image_size, matrix, coefficients, None, None,
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6),
        )
        output = Path(args.output)
        config = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {"profiles": {}}
        source_key = f"camera:{camera.source}" if isinstance(camera.source, int) else str(camera.source)
        config.setdefault("profiles", {})[source_key] = {
            "model": "fisheye",
            "image_size": list(image_size),
            "camera_matrix": matrix.tolist(),
            "distortion_coefficients": coefficients.tolist(),
            "balance": 0.0,
        }
        output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {source_key} to {output} (RMS reprojection error: {rms:.3f}).")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
