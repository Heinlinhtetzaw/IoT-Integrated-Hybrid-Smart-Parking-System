# Use an admin-selected driver entry point

Status: Accepted

## Context

The previous driver guidance display placed the entry at the midpoint of a selected map edge. This assumption is inaccurate when a camera is mounted at an oblique angle or the physical driveway appears away from the edge midpoint.

## Decision

Allow the administrator to press `E` and click the physical entry location on the driver map. Store the selected point as map-relative coordinates in `driver_layout.json`. At runtime, use that point for parking recommendations and guidance; its nearest map edge selects the one-turn approach axis.

## Consequences

The selected point remains stable across driver-window sizes and does not modify detection ROIs. Administrators should select the point on the same driver-map layout used in operation. The legacy `--driver-entry` option remains the fallback when no manual point has been saved.
