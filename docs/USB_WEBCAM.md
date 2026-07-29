# USB Webcam Usage

## Purpose

The application can use a USB webcam as its live parking-camera source. Webcam support is implemented in `camera.py` by `CameraSource` and is used both by the monitoring dashboard and the parking-slot selector.

## Start the application

The configured default is OpenCV webcam index `1`. It was assigned to the Camo virtual camera on the original workstation; camera indexes are device- and machine-specific. A built-in laptop camera is commonly index `0`:

```powershell
python main.py --autostart
```

To choose a specific camera, pass its Windows/OpenCV camera index:

```powershell
# Built-in camera in a typical two-camera setup
python main.py --source 0 --autostart

# Camera at the project's default index
python main.py --source 1 --autostart
```

Without `--autostart`, open the dashboard first and select **Start Camera**. The dashboard displays the active source as `Camera <index>` and records a `Started Camera <index>` event after a successful connection.

## Switch sources in the dashboard

Click the active source selector in the dashboard header to open its dropdown. Choose **Camera 1** or **Camera 2** to switch directly to that OpenCV camera index, or choose **Load Video** to select a local video file. The file picker opens in the project's `data/` folder by default. The current source is released before the newly selected one opens. Video files loop during monitoring. Cameras use `besttc.pt` for AI mode and loaded videos use `bestvd.pt`; if that source-specific model is absent, the app falls back to `yolov8n.pt`. The model control can switch either source to `yolov8n.pt`.

## How the source is opened

`CameraSource` treats a numeric `--source` value as a webcam index. On Windows, it attempts these OpenCV backends in order:

1. Microsoft Media Foundation (`cv2.CAP_MSMF`)
2. DirectShow (`cv2.CAP_DSHOW`)
3. OpenCV's default backend (`cv2.CAP_ANY`)

For each backend, the application requests a 1280 x 720 capture size, then reads up to ten initial frames. It considers the webcam ready only after obtaining a valid frame. That first valid frame is retained and becomes the first frame processed by the dashboard, so it is not lost during startup.

The requested resolution is not guaranteed: the camera driver may provide its closest supported size. Parking-slot coordinates are pixel positions in the captured image, so create the slots using the same webcam, orientation, and effective resolution used for monitoring.

## Optional wide-angle lens correction

Correction is disabled unless `--undistort` is passed or the dashboard lens toggle is enabled. A separate checkerboard profile is recommended for every camera index; when enabled without a matching profile, the application uses its 120-degree preset. Prefer `calibrate_live_fisheye.py --source 2 --corners 9x6` to collect varied live checkerboard views and save a profile in `lens_calibration.json` under a key such as `camera:2`. The correction is applied both to the live view and the slot selector. Recreate slots after enabling or disabling correction, changing cameras, or changing capture resolution.

## Runtime flow

Once connected, the main loop reads one webcam frame per iteration. The frame is passed to the selected detection engine, then through analytics smoothing before the dashboard and optional driver display are rendered. Webcam streams do not loop. If a read fails, the application releases the camera and shows the error until the operator starts the camera again.

Selecting **Select Slots** temporarily releases the webcam before launching `slots_selection_section.py`. The selector opens the same camera index, captures a reference frame, and lets the operator click four ordered corners for each parking-slot ROI or use the row generator. Its left-side control panel remains fixed when sources change; the camera or video preview is fitted into the remaining editor area. Its **Entry Point** mode also places and refines the primary camera-space driver entry marker. When the selector closes successfully, the dashboard reloads `parking_slots.json` and automatically resumes the same camera or video source.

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
