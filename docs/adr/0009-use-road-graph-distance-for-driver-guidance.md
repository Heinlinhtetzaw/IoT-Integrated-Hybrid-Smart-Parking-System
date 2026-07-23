# Use road-graph distance for driver guidance

Status: Accepted

Supersedes: [0005-use-one-turn-driver-guidance-path.md](0005-use-one-turn-driver-guidance-path.md)

## Context

A one-turn route from an edge midpoint cannot represent parking areas with multiple aisles, turns, or entrances. It can recommend a visually close bay that requires a longer drive.

## Decision

Store named, camera-space entry points alongside administrator-authored road polylines. Build a weighted graph from connected polyline points, attach the active entry and each candidate slot to their nearest road nodes, and recommend the available slot with the shortest connected route. Render the resulting source-space route in either driver layout.

## Consequences

Roads must be connected through shared authored points; endpoint snapping helps create those junctions. Multiple entries are supported and the driver display can cycle the active entry. If an entry is not connected to any road, the display falls back to direct camera-space distance.
