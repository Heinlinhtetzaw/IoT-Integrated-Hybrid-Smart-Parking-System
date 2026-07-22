# Use four-point parking-slot ROIs

Status: Accepted

## Context

Parking spaces in a camera view are commonly trapezoidal because of perspective. A two-corner rectangular region includes neighboring pavement or vehicles and cannot accurately follow those spaces.

## Decision

Store newly authored spaces as four ordered `points` in `parking_slots.json`, together with derived `x`, `y`, `w`, and `h` bounds for existing consumers. Continue loading legacy rectangle-only entries by treating each as a four-corner rectangle. Traditional detection masks the threshold image to the polygon; AI detection evaluates its bounding crop but accepts a vehicle only when its bounding-box center lies in the polygon.

## Consequences

Administrators click four corners, in either clockwise or counter-clockwise order. Existing saved rectangle definitions continue to work, while new ROI definitions reduce overlap with adjacent spaces. Thresholds may need retuning because polygon masks exclude pixels formerly counted inside the rectangular bounds.
