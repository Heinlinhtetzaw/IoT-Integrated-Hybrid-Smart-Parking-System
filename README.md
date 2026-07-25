# Smart Parking Management system

A Python and OpenCV desktop application for monitoring parking-slot occupancy from a webcam or video file. The application uses one dark admin dashboard for the live preview, controls, occupancy statistics, usage heat map, recent events, FPS, and detection-engine status.

## Features

- One OpenCV admin dashboard window
- Separate LED-style guidance map positioned from the selected `P1` to `P(n)` camera regions
- Full USB-camera frame shown without cropping or aspect-ratio distortion
- Webcam indexes and local video files as camera sources
- Traditional pixel-density detection with an adjustable threshold
- YOLO vehicle detection using `besttc.pt` when present, with `yolov8n.pt` as the fallback model
- Stable slot state after several consistent detection frames
- Parking events, occupied duration, usage count, and heat map
- Parking-slot IDs saved as `P1`, `P2`, `P3`, and so on
- Slot selection with manual ROIs and generated one-side/two-sides parking-row layouts
- Guidance editor for physical entry points on the camera-scaled driver display
- Optional, camera-specific fisheye lens correction

## Requirements

- Python 3.9 or newer
- A webcam or a local video file
- A YOLO model for AI mode: `besttc.pt` is preferred when present, otherwise `yolov8n.pt` is used

Install the Python packages:

```powershell
python -m pip install opencv-python numpy ultralytics
```

`tkinter` is included with the standard Windows Python installer and is used for exact threshold input.

## Run The Dashboard

The default camera is index `1`, assigned to the Camo virtual camera on this workstation. Laptop webcam index `0` is not used unless it is explicitly requested. Start the dashboard with:

```powershell
python main.py
```

Open the USB webcam immediately:

```powershell
python main.py --autostart
```

Use a specific AI model:

```powershell
python main.py --model .\besttc.pt --autostart
python main.py --model .\yolov8n.pt --autostart
```

The driver availability display opens as a separate window by default. Use fullscreen mode for a parking-entry LED monitor:

```powershell
python main.py --autostart --driver-fullscreen
```

The guidance map defaults to the bottom-center of the view, but does not require a top-down camera. Press `E` while the dashboard is active, then click the actual entrance location in the driver map. The point is saved in `driver_layout.json`, and the nearest map edge determines the approach direction. This works with an angled (for example, 80-degree) camera view. You can still set a side-only default when required:

```powershell
python main.py --autostart --driver-fullscreen --driver-entry left
python main.py --autostart --driver-snap-to-grid --driver-grid-size 40
python main.py --autostart --driver-layout camera
```

Supported entrance positions are `bottom`, `top`, `left`, and `right`. Use **Guidance** in the admin dashboard (or press `V`) to add named physical entry points and save them with `S`. **Select Slots** creates and edits parking slots only; it never creates, moves, or clears entry points. The display recommends the nearest available slot from the active entry, and `I` cycles through configured entries. The default `--driver-layout camera` renders a clean miniature layout with a single uniform source scale. It uses display-only aligned, consistently sized rectangles for each orientation, without video or detector-box overlays. Use the `ALIGN` control beside the detection-mode switch in the admin dashboard to set the 0-80 source-pixel tolerance for grouping nearly matching slot edges; the current value is shown in the driver-display header. The saved parking-slot polygons remain the exact ROIs used by detection. The driver display is view-only; slots are edited in **Select Slots** rather than moved on the driver map.

The Driver Guidance window is view-only.

Start without the driver window when only the admin dashboard is needed:

```powershell
python main.py --autostart --no-driver-display
```

Use a video file:

```powershell
python main.py --source .\parking-demo.mp4
```

Optional settings:

```powershell
python main.py --threshold 650 --smoothing-frames 3
```

## Optional fisheye correction

Lens correction is **off by default**, so normal cameras keep their native image. When enabled without a saved profile, it applies a practical 120-degree fisheye preset and shows `LENS 120 PRESET` in the source menu. This is a useful starting point, not an exact calibration. A saved camera-specific profile overrides it. The recommended refinement is the live checkerboard calibrator. Display or print a checkerboard, use its actual inner-corner count, then capture 15 varied positions with the board near the center, edges, and corners:

```powershell
python calibrate_live_fisheye.py --source 2 --corners 9x6
```

Alternatively, capture 8 or more checkerboard photos (showing the board near the edges and at several angles), then create a profile for the camera index:

```powershell
python calibrate_fisheye.py .\checkerboard-camera-1 --source-key camera:1
python main.py --source 1 --undistort --autostart
```

The calibration command writes `lens_calibration.json`. Its `camera:1` profile is used only for source `1`; create `camera:2` for another camera. For a video file, use its resolved full path as `--source-key`. An example JSON structure is in `lens_calibration.example.json`.

The visual tuner is not recommended for this camera: a single focal-length approximation cannot model its distortion accurately.

While the dashboard is open, use the source dropdown's **LENS OFF / LENS 120 PRESET** item or press `L` to toggle correction. Always reselect and save parking slots after changing the lens setting, camera, camera resolution, or mounting angle: rectangles are pixel coordinates in the displayed (corrected or raw) frame.

Relative video paths are checked from the current directory, project root, and `data/`. Video files loop automatically during dashboard monitoring.

## Dashboard Controls

- **Start Camera**: opens or restarts the configured source
- **Select Slots**: pauses monitoring, opens the slot selection tool, then automatically resumes the active source when it closes
- **Guidance**: opens entry-point editing on the camera image
- **Switch Engine**: changes between Traditional and AI-Powered detection
- **- / +**: changes the traditional threshold by 25
- **Threshold value**: opens exact numeric input
- **Recent Events scrollbar**: use the mouse wheel or click the scrollbar to browse older events
- `M`: switch detection engine
- `S`: open slot selection
- `V`: open Guidance editing
- `D`: close or reopen the separate driver display
- `E`: choose a manual entry point by clicking the driver map
- `I`: cycle through configured entries
- `L`: toggle optional lens correction
- `+` / `-`: adjust threshold
- `Q` or `Esc`: close the application

## Run Tests

```powershell
python -m unittest discover -s tests -v
```

## Select Parking Slots

The selector opens the first frame from the configured source and loads existing slots. Click the four corners of each parking space in order (clockwise or counter-clockwise) to create its four-point ROI. Existing two-corner rectangle entries remain supported. Define entry points independently in **Guidance**.

- `M`: manual four-corner slot mode
- `L`: parking-row generator mode; click a baseline start and end, then enter the number of slots per selected side
- `X`: edit mode; click a slot, drag a corner to change skewness, or use `+` / `-` to stretch or narrow it and `[` / `]` to reduce or increase depth
- `1`: one-side parking along the clicked baseline
- `2`: two-sides parking along the clicked baseline
- **Horizontal line distance** slider: changes generated slot depth for mostly horizontal baselines
- **Vertical line distance** slider: changes generated slot depth for mostly vertical baselines
- `S`: save slots and their IDs to `parking_slots.json`
- `U` or `Backspace`: undo the pending point or most recent saved edit/generation/delete action
- `Delete`: delete the selected slot in edit mode
- `R`: clear all slots; entry points remain unchanged
- `Q` or `Esc`: return to the dashboard

The selector can also run directly:

```powershell
python slots_selection_section.py
```

## Detection Modes

**Traditional** converts each frame to an adaptive binary image and compares the white-pixel count inside each parking ROI with the threshold. Increase the threshold if empty spaces are marked occupied; decrease it if occupied spaces are marked empty.

**AI-Powered** runs YOLO once on the full camera frame, then marks a slot occupied when a supported vehicle detection lands inside or overlaps the configured ROI. By default, the model path resolves to `besttc.pt` in the project root when it exists, otherwise `yolov8n.pt`; pass `--model` to use a specific weights file.

Slot status is smoothed over three consistent frames by default. This prevents a single noisy frame from immediately creating an enter or leave event.

## Project Structure

```text
main.py                     Application entry point and main loop
camera.py                   Webcam and video source handling
detection.py                Traditional and YOLO detection engines
analytics.py                Smoothing, events, durations, and usage
dashboard.py                Single-window dashboard rendering and controls
driver_display.py           LED-style parking availability display for drivers
slots_selection_section.py  Parking-slot authoring tool
roads_selection_section.py  Legacy standalone road-route authoring tool
lens_correction.py          Camera-specific undistortion
calibrate_fisheye.py        Checkerboard calibration helper
parking_slots.json          Saved slot IDs and rectangles
data/                       Local sample videos and reference images (ignored)
docs/
  PROJECT.md                  Architecture and runtime notes
  adr/                        Architecture decision records
besttc.pt                     Custom YOLO model, preferred for AI mode when present
yolov8n.pt                    Base YOLO model fallback
```

## Troubleshooting

- If the USB webcam does not open, close other applications using it and confirm Windows still assigns it index `1`.
- If AI mode shows `YOLO OFFLINE`, install `ultralytics` and confirm `besttc.pt` or `yolov8n.pt` is in the project root, or pass a valid `--model` path.
- If detection is unstable, increase `--smoothing-frames` or tune the traditional threshold.
- Parking rectangles are tied to the source frame resolution. Reselect slots after changing to a source with a different resolution or camera angle.
