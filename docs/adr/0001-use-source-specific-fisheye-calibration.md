# Use source-specific fisheye calibration

Status: Accepted

## Context

The parking camera can use a 120-degree wide-angle lens. Its radial distortion makes rectangular parking-slot selection difficult, while the application must also support ordinary cameras without adding correction artifacts.

## Decision

Keep lens correction disabled by default. Apply OpenCV fisheye undistortion only when the operator enables it and a calibration profile exists for the active source. Store profiles in `lens_calibration.json`, keyed by source (for example `camera:1`), and apply the same transformation in live monitoring and slot authoring. Support visually tuned equidistant profiles when checkerboard calibration is impractical.

## Consequences

Each camera needs checkerboard calibration images and a distinct profile. Slot coordinates depend on the correction state and must be recreated if that state changes. The remap is cached per frame size to keep the per-frame overhead low.
