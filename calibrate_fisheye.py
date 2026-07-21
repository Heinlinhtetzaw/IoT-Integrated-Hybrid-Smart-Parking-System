"""Create a fisheye calibration profile from checkerboard photographs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Calibrate a wide-angle camera from checkerboard images")
    parser.add_argument("images", help="Folder containing checkerboard images")
    parser.add_argument("--source-key", required=True, help="Profile key, for example camera:1")
    parser.add_argument("--corners", default="9x6", help="Inner checkerboard corners as columnsxrows")
    parser.add_argument("--square-size", type=float, default=1.0, help="Square size in any consistent unit")
    parser.add_argument("--output", default="lens_calibration.json")
    args = parser.parse_args()
    columns, rows = (int(value) for value in args.corners.lower().split("x"))
    pattern = (columns, rows)
    object_points = np.zeros((1, columns * rows, 3), np.float64)
    object_points[0, :, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * args.square_size
    points_3d, points_2d, image_size = [], [], None
    paths = [path for path in Path(args.images).iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        found, corners = cv2.findChessboardCorners(image, pattern)
        if found:
            corners = cv2.cornerSubPix(image, corners, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
            points_3d.append(object_points)
            points_2d.append(corners.reshape(1, -1, 2))
            image_size = image.shape[::-1]
    if len(points_3d) < 8 or image_size is None:
        raise SystemExit("Need at least 8 valid checkerboard images; include the board near all edges and at different angles.")
    matrix = np.zeros((3, 3))
    coefficients = np.zeros((4, 1))
    rms, matrix, coefficients, _, _ = cv2.fisheye.calibrate(points_3d, points_2d, image_size, matrix, coefficients, None, None, cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    output = Path(args.output)
    config = {"profiles": {}}
    if output.exists():
        config = json.loads(output.read_text(encoding="utf-8"))
    config.setdefault("profiles", {})[args.source_key] = {"model": "fisheye", "image_size": list(image_size), "camera_matrix": matrix.tolist(), "distortion_coefficients": coefficients.tolist(), "balance": 0.0}
    output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.source_key} to {output} using {len(points_3d)} images (RMS: {rms:.3f}).")


if __name__ == "__main__":
    main()
