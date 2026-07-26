# Repository Guidelines

## Project Structure & Module Organization

The repository root contains the application. Start in `main.py`; it wires together the camera source, detection engines, analytics, and OpenCV windows. Keep responsibilities separated by module: `camera.py` handles webcam/video input, `detection.py` owns slot persistence plus Traditional and YOLO logic, `calibration.py` owns Traditional threshold sampling and recommendations, `analytics.py` tracks stable occupancy and events, and `dashboard.py` and `driver_display.py` render UI. `slots_selection_section.py` authors parking-slot ROIs only; `routes.py` and `roads_selection_section.py` retain entry-point and legacy-road support. Store slots in `parking_slots.json`, entries/legacy routes in `parking_routes.json`, driver-display state in `driver_layout.json`, and small local media under `data/`. AI mode prefers root `besttc.pt` when present and otherwise uses `yolov8n.pt`.

## Documentation & Architecture Decisions

When a user-visible workflow changes, update the root `README.md` and the relevant operational guide in `docs/` in the same change. Preserve the optional per-slot `traditional_threshold` field when changing slot serialization.

Read `docs/` before making changes that depend on project conventions or design context. Record significant, durable technical decisions in `docs/adr/` using a numbered, descriptive filename such as `0001-use-yolo-for-vehicle-detection.md`. ADRs should state the context, decision, consequences, and status; do not rewrite an accepted decision—create a superseding ADR instead.

## Build, Test, and Development Commands

Use Python 3.9+ and install the runtime dependencies:

```powershell
python -m pip install opencv-python numpy ultralytics
python main.py
python main.py --source .\parking-demo.mp4 --autostart
python slots_selection_section.py
python -m unittest discover -s tests -v
```

The first command installs dependencies. The second opens the dashboard using the default USB camera index; the third is the preferred repeatable smoke test with a local video; the fourth lets you create or adjust slot regions; the last runs the committed `unittest` suite. Camera index `1` is a project default, not a portable device guarantee.

## Coding Style & Naming Conventions

Follow the existing Python style: four-space indentation, `snake_case` for functions, variables, and modules, `PascalCase` for classes, and `UPPER_CASE` for constants. Keep imports grouped as standard library, third-party packages, then local modules. Prefer focused functions and `pathlib.Path` for repository-relative files. Maintain the package/direct-script import fallback used in `main.py` when adding imports.

## Testing Guidelines

Before submitting changes, run the affected script and exercise the relevant UI path with a camera or repeatable video source. For detection changes, verify both Traditional and AI-Powered modes, plus a few empty and occupied slots. Confirm changes to slot serialization can load existing polygon and legacy-rectangle entries in `parking_slots.json`. Add automated tests under `tests/` as `test_<feature>.py` when introducing testable non-UI logic; use `unittest` unless the project adopts another framework. Avoid tests that require a webcam, GUI interaction, or a model download.

## Commit & Pull Request Guidelines

Existing history uses short, informal summaries (for example, `WebCam setup` and `2rd Prototype`). Use concise imperative messages that describe the change, such as `Add video-source validation`. Pull requests should explain behavior changes, list local verification, link relevant issues, and include screenshots or a short recording for dashboard/display changes. Do not commit camera footage, generated caches, credentials, or replacement model weights unless explicitly required.
