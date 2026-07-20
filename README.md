# Hybrid Smart Parking Management System

A Python and OpenCV desktop application for monitoring parking-slot occupancy from a webcam or video file. The application uses one dark admin dashboard for the live preview, controls, occupancy statistics, usage heat map, recent events, FPS, and detection-engine status.

## Features

- One OpenCV admin dashboard window
- Separate LED-style guidance map positioned from the selected `P1` to `P(n)` camera regions
- Full USB-camera frame shown without cropping or aspect-ratio distortion
- Webcam indexes and local video files as camera sources
- Traditional pixel-density detection with an adjustable threshold
- YOLO vehicle detection using the model in `yolov8n.pt`
- Stable slot state after several consistent detection frames
- Parking events, occupied duration, usage count, and heat map
- Parking-slot IDs saved as `P1`, `P2`, `P3`, and so on
- Slot selection with save, undo, and reset controls

## Requirements

- Python 3.9 or newer
- A webcam or a local video file
- The included `yolov8n.pt` model for AI mode

Install the Python packages:

```powershell
python -m pip install opencv-python numpy ultralytics
```

`tkinter` is included with the standard Windows Python installer and is used for exact threshold input.

## Run The Dashboard

The default camera is USB webcam index `1`; laptop webcam index `0` is not used unless it is explicitly requested. Start the dashboard with:

```powershell
python main.py
```

Open the USB webcam immediately:

```powershell
python main.py --autostart
```

The driver availability display opens as a separate window by default. Use fullscreen mode for a parking-entry LED monitor:

```powershell
python main.py --autostart --driver-fullscreen
```

The guidance map assumes the parking entrance is at the bottom-center of the camera view. Change the entrance side when required:

```powershell
python main.py --autostart --driver-fullscreen --driver-entry left
```

Supported entrance positions are `bottom`, `top`, `left`, and `right`. The display recommends the nearest confirmed available slot and draws an aisle route from the configured entrance. Slot positions follow `parking_slots.json`, while all rendered parking squares use a consistent display size.

Start without the driver window when only the admin dashboard is needed:

```powershell
python main.py --autostart --no-driver-display
```

Use a video file:

```powershell
python main.py --source .\parking-demo.mp4
```

Use DroidCam as the live source after starting its phone and desktop clients. The optional index selects DroidCam's virtual-camera index:

```powershell
python main.py --droidcam --autostart
python main.py --droidcam 2 --autostart
```

The dashboard labels this source as `DroidCam <index>`. If the feed is not found, try another index and reselect parking slots after connecting, because the phone camera's resolution and viewing angle may differ.

Optional settings:

```powershell
python main.py --threshold 650 --smoothing-frames 3
```

Relative video paths are checked from the current directory, project root, and `data/`. Video files loop automatically during dashboard monitoring.

## Dashboard Controls

- **Start Camera**: opens or restarts the configured source
- **Select Slots**: pauses monitoring and opens the slot selection tool
- **Switch Engine**: changes between Traditional and AI-Powered detection
- **- / +**: changes the traditional threshold by 25
- **Threshold value**: opens exact numeric input
- **Recent Events scrollbar**: use the mouse wheel or click the scrollbar to browse older events
- `M`: switch detection engine
- `S`: open slot selection
- `D`: close or reopen the separate driver display
- `+` / `-`: adjust threshold
- `Q` or `Esc`: close the application

## Select Parking Slots

The selector opens the first frame from the configured source and loads existing slots. Click two opposite corners to create each rectangle.

- `S`: save slots and their IDs to `parking_slots.json`
- `U` or `Backspace`: undo the pending point or most recently added slot
- `R`: clear all slots; press `S` to save the empty list
- `Q` or `Esc`: return to the dashboard

The selector can also run directly:

```powershell
python slots_selection_section.py
```

## Detection Modes

**Traditional** converts each frame to an adaptive binary image and compares the white-pixel count inside each parking rectangle with the threshold. Increase the threshold if empty spaces are marked occupied; decrease it if occupied spaces are marked empty.

**AI-Powered** runs YOLO on each parking-slot crop and marks the slot occupied when a supported vehicle class is detected with sufficient confidence. The model path is resolved from the project root, so the application can be started from another working directory.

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
parking_slots.json          Saved slot IDs and rectangles
data/                       Local sample videos and reference images (ignored)
docs/
  PROJECT.md                  Architecture and runtime notes
  adr/                        Architecture decision records
yolov8n.pt                    YOLO model
```

## Troubleshooting

- If the USB webcam does not open, close other applications using it and confirm Windows still assigns it index `1`.
- If AI mode shows `YOLO OFFLINE`, install `ultralytics` and confirm `yolov8n.pt` is in the project root.
- If detection is unstable, increase `--smoothing-frames` or tune the traditional threshold.
- Parking rectangles are tied to the source frame resolution. Reselect slots after changing to a source with a different resolution or camera angle.
