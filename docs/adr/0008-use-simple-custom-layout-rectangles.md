# Use simple custom-layout rectangles

Status: Accepted

Supersedes: [0007-use-display-only-custom-slot-quadrilaterals.md](0007-use-display-only-custom-slot-quadrilaterals.md)

## Context

Four independently draggable corner handles made driver-display editing unnecessarily complex for operators who only need a clear horizontal or vertical bay representation.

## Decision

Represent each Custom Layout bay as a horizontal or vertical rectangle. An operator selects a bay, chooses its orientation, and resizes it with keyboard controls. Persist display-only orientation and size settings in `driver_layout.json`.

## Consequences

The driver map remains easy to author while still accommodating common bay orientations. Arbitrary skew is intentionally unavailable. Camera Overlay and the detection ROI remain unchanged.
