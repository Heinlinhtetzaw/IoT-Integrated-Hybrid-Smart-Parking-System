# Smart Parking Management System: Project Notes

## Overview

This Python/OpenCV desktop application monitors parking-slot occupancy from a USB camera or local video. The administrator dashboard shows live video, slot state, occupancy statistics, a three-row scrollable recent-events log, FPS, and detector status. An optional driver display recommends a confirmed available slot from the currently selected entry point.

For installation and operator instructions, see the root [README](../README.md). For camera behavior, see [USB Webcam Usage](USB_WEBCAM.md).

## Runtime architecture

`main.py` owns command-line parsing, the OpenCV event loop, and the coordination between components.

1. `camera.py` parses a webcam index or video path and opens the source.
2. `lens_correction.py` optionally corrects each frame before downstream work.
3. `detection.py` evaluates four-point slot ROIs using Traditional thresholding or full-frame YOLO detection.
4. `calibration.py` holds the labelled Traditional threshold capture and recommendation policy.
5. `analytics.py` smooths state changes and records parking events and duration.
6. `dashboard.py` renders the administrator dashboard, including Traditional-mode calibration controls.
7. `driver_display.py` renders the optional driver-facing map and chooses the nearest available slot using direct camera-space distance from the active entry.

`parking_slots.json` is the detection source of truth. New slots include ordered polygon `points` and derived `x`, `y`, `w`, and `h` bounds; rectangle-only legacy entries still load. `traditional_calibration.json` stores the applied global Traditional density threshold. `parking_routes.json` stores named entry points and can hold legacy route data. Saving from the Guidance editor writes the current entries and removes legacy routes. `driver_layout.json` stores driver-display layout state.

## Detection and models

Traditional detection uses adaptive Gaussian inverse thresholding with a 25-pixel block and `C=8`, then compares normalized white-pixel density within the clipped slot polygon. Density is stored as white pixels per 10,000 valid ROI pixels, allowing one environment-adjusted global cutoff to work across different ROI sizes. Optional legacy `traditional_threshold` fields remain in slot records for compatibility but do not override the global workflow. YOLO runs once on the frame and assigns supported vehicle detections to slots by polygon center/overlap tests.

Traditional calibration is administrator-labelled and is isolated in `calibration.py`. The operator selects any known empty slots in the preview and captures 30 frames, then repeats for any known occupied slots; the sets can differ. Starting a new empty capture resets the prior calibration session. The application pools normalized densities, takes the empty 95th percentile and occupied 5th percentile, and recommends their midpoint only when the ranges separate. Completion updates the live global value. `APPLY REC` persists the global value in `traditional_calibration.json`; manual `-` / `+` adjustments are applied before persistence.

AI mode selects weights from the active source: Camera 1 and Camera 2 use root-level `besttc.pt`, while **Load Video** uses `bestvd.pt`. If the source-specific default is absent, it automatically falls back to `yolov8n.pt`. The dashboard model control switches between that source-specific default and `yolov8n.pt`. The `--model` option selects a model at startup. The application reports AI offline only when its explicitly selected weights file is absent or cannot be loaded.

## Sources and calibration

The default source is OpenCV webcam index `2`. Camera indexes are machine-specific. Numeric sources are opened as cameras; other values are resolved as paths from the working directory, project root, and `data/`. Video files loop automatically.

Lens correction is disabled by default. When enabled, a matching source profile from `lens_calibration.json` is used; otherwise the correction component falls back to its 120-degree preset. Slot coordinates must be recreated or adjusted after changing source, resolution, mounting geometry, or correction state.

## Authoring and guidance

`slots_selection_section.py` is the current parking-map authoring workflow. It supports manual polygon entry, baseline row generation with a post-count live depth preview, live Parking ID display resizing, edit, delete, undo, a primary camera-space entry point, and save. A generated row remains a ghost until the administrator commits it. `S` writes slots to `parking_slots.json` and the entry point to `parking_routes.json`. The ID-size setting affects only the editor overlay and is not persisted with ROI geometry.

The slot editor's **Entry Point** mode places and refines the primary driver entry marker without changing slots. The driver map draws a subtle dotted straight-ahead line from that marker, using its nearest map edge as the entry direction. The dashboard no longer exposes a Guidance button; its `V` shortcut and legacy editor remain for compatibility with existing advanced configuration. The normal driver layout is `camera`, which preserves a uniform source-space scale and always displays the physical entry marker. Custom-layout flags and persisted layout state remain supported for compatibility; they do not alter detection geometry.

The route helpers in `routes.py` retain compatibility with existing route data, while the current dashboard guidance workflow uses only entry points and does not render or use road routes for its recommendation.

## Development notes

Keep camera/UI code separate from deterministic detection, geometry, persistence, and analytics logic. Maintain the package/direct-script import fallback in entry modules. Use `pathlib.Path` for repository-relative paths and `unittest` for new testable behavior.

Run the relevant UI flow after changes, then run:

```powershell
python -m unittest discover -s tests -v
```

Read [`AGENTS.md`](../AGENTS.md) before repository changes. Record durable architectural changes as new numbered ADRs in [`docs/adr/`](adr/); do not rewrite an accepted decision.
