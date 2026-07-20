# Hybrid Smart Parking Management System

## Overview

This project is a Python/OpenCV desktop application that monitors parking-slot occupancy from a USB camera or local video. It presents an administrator dashboard with live video, slot status, occupancy statistics, recent events, FPS, and detection-engine state. A separate driver display recommends the nearest confirmed available slot.

See the root [README](../README.md) for installation, command-line examples, and user controls.
See [USB Webcam Usage](USB_WEBCAM.md) for the USB-camera setup and runtime details.

## Architecture

The application starts in `main.py`, which parses command-line options and owns the monitoring loop. Each frame follows this path:

1. `camera.py` opens a webcam index or resolves a local video path.
2. `detection.py` evaluates configured rectangles using either pixel-density detection or YOLO vehicle detection.
3. `analytics.py` smooths transient results, records enter/leave events, and calculates occupancy, durations, and usage.
4. `dashboard.py` renders the administrator view; `driver_display.py` renders the availability and route guidance view.

`slots_selection_section.py` pauses monitoring and lets an operator create rectangular slot regions. The resulting IDs and coordinates are persisted in `parking_slots.json`. The YOLO model is loaded from the repository root (`yolov8n.pt`).

## Runtime Configuration

The default source is USB camera index `1`; pass `--source 0` or a video path to override it. `--threshold` controls traditional detection, while `--smoothing-frames` controls the number of consistent frames required before a state change. Driver window size and entrance orientation are configurable with `--driver-width`, `--driver-height`, and `--driver-entry` (`bottom`, `top`, `left`, or `right`). Use `--no-driver-display` for dashboard-only operation and `--driver-fullscreen` for an entry monitor.

Slot rectangles are tied to the source resolution and camera angle. Re-run the selector after changing either. Video files loop automatically during monitoring.

## Development Notes

Keep UI rendering and camera access isolated from detection and analytics so non-UI behavior remains testable. Add durable architectural decisions as numbered records in [`docs/adr/`](adr/), following the guidance in [AGENTS.md](../AGENTS.md). Avoid committing generated caches, credentials, camera footage, or unnecessary model files.
