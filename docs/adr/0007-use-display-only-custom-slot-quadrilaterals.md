# Use display-only custom slot quadrilaterals

Status: Accepted

## Context

The Custom Layout previously represented every driver-map slot as an identically sized rectangle. This could not communicate perspective, angled bays, or an operator's desired simplified parking layout.

## Decision

Allow each Custom Layout bay to be represented by a persisted, administrator-adjustable four-point polygon. Store normalized driver-map points in `driver_layout.json`; retain the selected camera ROI in `parking_slots.json` as the sole input to occupancy detection.

## Consequences

Operators can move, resize, and skew the driver-facing bay shape without retraining or recalibrating detection. Camera Overlay remains read-only because it intentionally renders the source ROI geometry. Resetting driver positions also resets custom quadrilaterals.
