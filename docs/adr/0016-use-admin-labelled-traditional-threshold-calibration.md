# Use admin-labelled Traditional threshold calibration

Status: Accepted

## Context

The former Traditional dashboard suggestion grouped scores using the currently active threshold, making the suggested value circular and unreliable.

## Decision

Keep the existing adaptive-threshold pixel-count detector. Let an administrator capture 30 frames for selected slots confirmed as empty, then 30 frames for slots confirmed as occupied. Use each slot's empty 95th percentile and occupied 5th percentile; when they separate, save their midpoint as the optional `traditional_threshold` for that slot. Slots without a valid calibration continue using the global threshold.

## Consequences

The dashboard provides a compact Traditional-only row: **CAP EMPTY**, **CAP OCC**, and **APPLY**. A capture requires an explicit physical-state confirmation. Overlapping score ranges are not applied.
