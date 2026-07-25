# Smart Parking Management system

## Overview

This project is a Python/OpenCV desktop application that monitors parking-slot occupancy from a USB camera or local video. It presents an administrator dashboard with live video, slot status, occupancy statistics, recent events, FPS, and detection-engine state. A separate driver display recommends the nearest confirmed available slot.

See the root [README](../README.md) for installation, command-line examples, and user controls.
See [USB Webcam Usage](USB_WEBCAM.md) for the USB-camera setup and runtime details.

## Architecture

The application starts in `main.py`, which parses command-line options and owns the monitoring loop. Each frame follows this path:

1. `camera.py` opens a webcam index or resolves a local video path.
2. When enabled and calibrated for the active source, `lens_correction.py` undistorts the frame before `detection.py` evaluates configured four-point ROIs using either pixel-density detection or full-frame YOLO vehicle detection.
3. `analytics.py` smooths transient results, records enter/leave events, and calculates occupancy, durations, and usage.
4. `dashboard.py` renders the administrator view and Guidance editor for entry points; `driver_display.py` recommends an available space from the active entry on a camera-scaled map.

`slots_selection_section.py` pauses monitoring and lets an operator create four-point parking-slot ROIs manually or from a generated one-side/two-sides parking-row layout. Entry points are authored independently in the dashboard Guidance editor and stored in `parking_routes.json`. The driver display recommends the nearest available slot from the active entry point without rendering or relying on a road network. The resulting slot IDs, ROI points, and compatibility bounding boxes are persisted in `parking_slots.json`. The YOLO model defaults to `besttc.pt` from the repository root when present, otherwise `yolov8n.pt`; `--model` can override the weights file. AI detection runs once per frame before assigning detected vehicles to slot polygons.

## Runtime Configuration

The default source is USB camera index `1`; pass `--source 0` or a video path to override it. `--threshold` controls traditional detection, while `--smoothing-frames` controls the number of consistent frames required before a state change. Driver window size and entrance orientation are configurable with `--driver-width`, `--driver-height`, and `--driver-entry` (`bottom`, `top`, `left`, or `right`). Press `E` then click the driver map to save a precise entrance point; it overrides the side midpoint and is suitable for angled camera views. Use `--no-driver-display` for dashboard-only operation and `--driver-fullscreen` for an entry monitor.

Slot ROI coordinates are tied to the source resolution, camera angle, and whether lens correction is enabled. Re-run the selector after changing any of these. Video files loop automatically during monitoring. Lens correction is disabled by default and uses profiles in `lens_calibration.json`, keyed by source (for example `camera:1`).

The driver display defaults to a camera-proportional miniature layout, so slots and entry points use one uniform source scale without video or detector-box overlays. For a readable driver view, it renders axis-aligned rectangles with median dimensions per orientation and groups nearby source slot edges using the `ALIGN` control in the admin dashboard; the 0-80 pixel setting does not alter the saved detection ROIs. Slot shape corrections are made in `slots_selection_section.py` with Edit mode rather than by moving display-only bays. The dashboard Guidance editor owns physical entry points.

## Development Notes

Keep UI rendering and camera access isolated from detection and analytics so non-UI behavior remains testable. Add durable architectural decisions as numbered records in [`docs/adr/`](adr/), following the guidance in [AGENTS.md](../AGENTS.md). Avoid committing generated caches, credentials, camera footage, or unnecessary model files.
