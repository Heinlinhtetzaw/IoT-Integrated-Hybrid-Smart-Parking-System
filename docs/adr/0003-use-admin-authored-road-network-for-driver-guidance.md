# Use an admin-authored road network for driver guidance

Status: Accepted

## Context

The driver display can identify the nearest available parking space, but a direct line does not represent the drivable aisles in a real parking area.

## Decision

Provide a separate road authoring view that stores each road as an ordered camera-space polyline in `parking_routes.json`. At runtime, connect shared route endpoints into a weighted graph. The driver display links its configured entry and the recommended available slot to their nearest road nodes, then uses the shortest graph path for the highlighted guidance route.

## Consequences

Administrators must use the same source, resolution, and lens-correction setting used for slot authoring. Road segments must share an exact endpoint to form an intersection. When no connected route is defined, the display still highlights the nearest available slot and entry but does not draw a guidance path.
