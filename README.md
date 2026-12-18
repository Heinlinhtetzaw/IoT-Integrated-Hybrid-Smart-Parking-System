# Smart Parking Management System

A Python/OpenCV desktop application for monitoring parking-slot occupancy from a USB camera or local video. It provides the **Smart Parking Management System** administrator dashboard and an optional driver-facing availability display.

## Features

- USB-camera and local-video sources; video files loop during monitoring.
- Traditional pixel-density and YOLO vehicle detection modes.
- Four-point parking-slot ROIs, including legacy rectangle compatibility.
- State smoothing, parking events, occupied duration, and a live slot-status map.
- One parking-map editor for slot ROIs and the primary physical entry point.
- Optional camera-specific fisheye correction.
- Camera-scaled driver display that recommends the nearest confirmed available slot from the active entry point.

## Requirements

- Python 3.9 or newer
- A webcam or local video file
- `opencv-python`, `numpy`, and `ultralytics` for AI detection
- YOLO weights: cameras use `besttc.pt` by default and local videos use `bestvd.pt`; if either source-specific file is absent, the app automatically falls back to `yolov8n.pt`.

Install dependencies:

```powershell
python -m pip install opencv-python numpy ultralytics
```

`tkinter`, used for file and numeric-input dialogs, is included with standard Windows Python installations.

## Run

The default source is webcam index `2` (the USB webcam):

```powershell
python main.py
python main.py --autostart
```

In the dashboard source menu, **Camera 1 (Local)** uses OpenCV index `1` and **Camera 2 (USB)** uses index `2`. Camera indexes depend on the machine.

Choose a camera, video file, or model explicitly:

```powershell
python main.py --source 0 --autostart
python main.py --source .\data\parking-demo.mp4 --autostart
python main.py --model .\yolov8n.pt --autostart
```

Useful display options:

```powershell
python main.py --autostart --no-driver-display
python main.py --autostart --driver-fullscreen
python main.py --threshold 650 --smoothing-frames 3
```

Run `python main.py --help` for all command-line options. See [USB Webcam Usage](docs/USB_WEBCAM.md) for camera setup and [Project Notes](docs/PROJECT.md) for architecture.

## Configure parking slots

Click **Select Slots** in the dashboard, or launch the selector directly:

```powershell
python slots_selection_section.py
```

The selector loads the chosen source's first frame. It writes slot data to `parking_slots.json` and the primary entry point to `parking_routes.json`. Its left-side control panel has a fixed position and size for USB cameras and loaded videos; only the preview changes to fit the remaining editor area.

- `M`: manual mode; click four slot corners in either winding order.
- `L`: row-generator mode; click a baseline, then choose the number of spaces.
- `1` / `2`: generate spaces on one or both sides of the baseline.
- `X`: edit mode; select a slot and drag a corner.
- `+` / `-`: widen or narrow the selected slot in edit mode.
- `[` / `]`: decrease or increase selected-slot depth.
- `Delete`: remove the selected slot.
- `U` or `Backspace`: undo the pending point or most recent edit.
- `S`: save; `R`: clear all slots; `Q` / `Esc`: close.

Use **Entry Point** mode in the selector to place the primary driveway marker, then drag it to refine its camera-space position. Resetting slots does not remove the entry point.

Parking IDs automatically scale and center inside their individual slot polygons. Use the live **Parking ID Size** slider (50-200%) to enlarge or reduce every ID while authoring; changes redraw immediately and are display-only, so slot JSON is unchanged. In row mode, select both endpoints, set the slot count, then adjust the ghost row with the **H** or **V** depth slider. Press `C` or `Enter` to commit it, or `U`/`Esc` to cancel it. H uses the frame height for horizontal rows and V uses the frame width for vertical rows. Their default is 12.5% of that perpendicular dimension, with a usable 3-60% range.

Slots are tied to the camera's effective resolution, mounting angle, and lens-correction state. Recreate or adjust them after any of those changes.

## Configure driver guidance

Set the primary physical entry point in **Entry Point** mode while authoring slots. The driver window is view-only and recommends the nearest confirmed available slot from that camera-space marker.

The dashboard no longer displays a Guidance button. The `V` shortcut opens the legacy Guidance editor for compatible advanced configurations; use the slot editor for normal setup. The `I` shortcut cycles entries when a legacy configuration contains more than one entry. The driver display always uses the physical driveway position selected in the slot editor.

The driver map includes a subtle dotted straight-ahead line from the configured entry, oriented by the entry's nearest map edge. The default `--driver-layout camera` view uses source-space geometry. `--driver-layout custom`, `--driver-snap-to-grid`, and `--driver-grid-size` remain supported for saved legacy/custom display layouts. The `ALIGN` dashboard control only affects display grouping of nearly aligned slot edges; it never changes detection ROIs.

## Detection modes

**Traditional** applies adaptive Gaussian inverse thresholding with a 25-pixel block and `C=8`, then measures the white-pixel density inside each slot polygon. The density cutoff uses white pixels per 10,000 valid ROI pixels, so it remains comparable across differently sized parking slots. Increase the density cutoff if empty spaces are marked occupied; decrease it if occupied spaces are marked empty. Recalibrate that cutoff when the operating environment changes.

**AI-Powered** runs YOLO once per frame, then matches supported vehicle detections to slot polygons using center and overlap checks. Cameras 1 and 2 use `besttc.pt` by default, while **Load Video** uses `bestvd.pt` by default. The Load Video file picker opens in the project's `data/` folder. If the source-specific default is absent, the app automatically loads `yolov8n.pt` instead. The dashboard model control switches between the active source's default weights and `yolov8n.pt`. Pass `--model` to select a model at startup.

By default, a state change requires three consistent frames. Change this with `--smoothing-frames`.

### Calibrate Traditional detection

In **Traditional** mode, use **CAP EMPTY** and click several slots that are known to be empty in the video preview; then select **START EMPTY** to begin a fresh 30-frame calibration session. Repeat with **CAP OCC** for any currently occupied slots. The two selections do not need to contain the same slot IDs. Cyan outlines show the selected slots.

The application uses the empty 95th-percentile density and occupied 5th-percentile density to create one recommendation when the ranges separate safely. The threshold label changes to **REC. THRESHOLD** and updates live. Use `-` / `+` for a final administrator adjustment, then select **APPLY REC** to persist the one global threshold in `traditional_calibration.json`. If the ranges overlap, a warning states that the recommendation cannot be calculated and displays both observed ranges (for example, `EMPTY: 200-550; OCC: 500-900`); capture more representative examples instead. The Recent Events area always shows three entries and can be scrolled with the mouse wheel or its scrollbar. Existing optional per-slot `traditional_threshold` values are preserved in slot data but are not used by the global workflow.

## Optional fisheye correction

Correction is off by default. Enable it at startup with `--undistort` or from the dashboard's lens control. A source-specific checkerboard profile in `lens_calibration.json` is preferred:

```powershell
python calibrate_live_fisheye.py --source 1 --corners 9x6
python main.py --source 1 --undistort --autostart
```

You can also calibrate from saved checkerboard images:

```powershell
python calibrate_fisheye.py .\checkerboard-camera-1 --source-key camera:1
```

When no matching profile exists, the application uses its 120-degree fisheye preset. Re-author slots after toggling correction or changing the source camera, resolution, or mounting angle.

## Dashboard shortcuts

- `M`: switch detection engine.
- `S`: open slot selection.
- `V`: open the legacy Guidance editor.
- `D`: toggle the driver window.
- `I`: cycle configured entries.
- `G`: toggle custom-layout grid alignment.
- `L`: toggle lens correction.
- `+` / `-`: adjust the traditional threshold.
- `Q` or `Esc`: close the application.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The suite covers detection, slot generation, driver-display behavior, lens correction, routes, and dashboard helpers. For UI changes, also exercise the relevant path with a camera or repeatable video.

## Project structure

```text
main.py                     Application entry point and runtime loop
camera.py                   Webcam and video-source handling
detection.py                Traditional and YOLO detection engines
calibration.py              Traditional threshold calibration workflow
analytics.py                Smoothing, events, and durations
dashboard.py                Administrator dashboard and Guidance editor
driver_display.py           Driver-facing availability renderer
slots_selection_section.py  Parking-slot authoring tool
routes.py                   Entry-point persistence and legacy route-data helpers
lens_correction.py          Source-specific lens correction
calibrate_*.py              Checkerboard calibration helpers
parking_slots.json          Saved parking-slot ROI data
traditional_calibration.json Saved applied global Traditional threshold
parking_routes.json         Saved entry points and legacy route data
driver_layout.json          Saved driver-display layout state
docs/                       Architecture and operational documentation
tests/                      Automated unit tests
```

## Troubleshooting

- Close other applications that may be using the webcam, then retry the source index.
- If AI mode is offline, install `ultralytics` and confirm the selected weights file exists.
- If results flicker, increase `--smoothing-frames`; for Traditional mode, tune the threshold.
- If slots do not align with the image, reselect or edit them using the active source and lens setting.
