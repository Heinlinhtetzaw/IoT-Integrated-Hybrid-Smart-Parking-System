# USB Webcam Usage

## Purpose

The application can use a USB webcam as its live parking-camera source. Webcam support is implemented in `camera.py` by `CameraSource` and is used both by the monitoring dashboard and the parking-slot selector.

## Start the application

The configured default is webcam index `1`, which is normally an external USB webcam when the built-in laptop camera is index `0`:

```powershell
python main.py --autostart
```

To choose a specific camera, pass its Windows/OpenCV camera index:

```powershell
# Built-in camera in a typical two-camera setup
python main.py --source 0 --autostart

# External USB webcam in the project's default setup
python main.py --source 1 --autostart
```

## DroidCam

DroidCam exposes a phone camera as a Windows virtual webcam, so it uses the same capture path as a USB camera. Start the DroidCam phone and desktop clients first, then use the dedicated option:

```powershell
# Use the default camera index (1)
python main.py --droidcam --autostart

# Use DroidCam when Windows/OpenCV assigned it index 2
python main.py --droidcam 2 --autostart
```

`--droidcam` cannot be combined with `--source`. It labels the dashboard and events as `DroidCam <index>`; otherwise, the capture, detection, and slot-selection workflow is identical. Recreate the slots after switching from another camera.

For a physical USB webcam, the application tries DirectShow, then Media Foundation, then OpenCV's default backend. For DroidCam, it tries Media Foundation first because it is typically more compatible with the virtual-camera stream. A backend is accepted only after it returns a non-uniform video frame; if an active webcam later becomes a solid-green frame, the application automatically releases it and tries the next backend.

Without `--autostart`, open the dashboard first and select **Start Camera**. The dashboard displays the active source as `Camera <index>` and records a `Started Camera <index>` event after a successful connection.

## How the source is opened

`CameraSource` treats a numeric `--source` value as a webcam index. On Windows, it attempts these OpenCV backends in order:

1. DirectShow (`cv2.CAP_DSHOW`)
2. Microsoft Media Foundation (`cv2.CAP_MSMF`)
3. OpenCV's default backend (`cv2.CAP_ANY`)

For each backend, the application requests a 1280 x 720 capture size, then reads up to ten initial frames. It considers the webcam ready only after obtaining a valid frame. That first valid frame is retained and becomes the first frame processed by the dashboard, so it is not lost during startup.

The requested resolution is not guaranteed: the camera driver may provide its closest supported size. Parking-slot coordinates are pixel positions in the captured image, so create the slots using the same webcam, orientation, and effective resolution used for monitoring.

## Runtime flow

Once connected, the main loop reads one webcam frame per iteration. The frame is passed to the selected detection engine, then through analytics smoothing before the dashboard and optional driver display are rendered. Webcam streams do not loop. If a read fails, the application releases the camera and shows the error until the operator starts the camera again.

Selecting **Select Slots** temporarily releases the webcam before launching `slots_selection_section.py`. The selector opens the same camera index, captures a reference frame, and lets the operator draw slot rectangles. When the selector closes, the dashboard reloads `parking_slots.json`; press **Start Camera** to resume live monitoring.

## Troubleshooting

- If `Cannot open webcam index <n>.` appears, close Teams, Zoom, Camera, browsers, or any other application that may hold the device, then retry.
- If the external webcam is not index `1`, try `--source 0`, `--source 1`, `--source 2`, and so on until the expected feed appears.
- Recreate slots after changing the USB webcam, its mounting angle, or its output resolution.
- Verify that Windows recognizes the device and that its privacy settings allow desktop applications to access the camera.
- The process releases the webcam when the dashboard closes (`Q` or `Esc`), when a frame read fails, and before slot selection.

## Relevant implementation

- `camera.py`: source parsing, backend fallback, initial-frame validation, frame reads, and release.
- `main.py`: command-line `--source` / `--autostart` options, dashboard startup, and monitoring loop.
- `slots_selection_section.py`: webcam-based reference-frame capture for slot authoring.
