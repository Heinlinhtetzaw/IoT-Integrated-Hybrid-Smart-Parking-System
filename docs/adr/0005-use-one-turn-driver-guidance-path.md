# Use a one-turn driver guidance path

Status: Accepted

## Context

The previous driver guidance line traversed the administrator-authored road graph. In a simple parking layout, the resulting path could contain unnecessary bends even though the entry lies on the centre of the main aisle and each parking bay can be reached by one perpendicular turn.

## Decision

Generate the highlighted driver route directly from the configured entry axis. For a top or bottom entry, travel vertically on the centre aisle until the target slot's vertical coordinate, then travel horizontally to the slot. For a left or right entry, use the corresponding horizontal aisle leg followed by a vertical bay leg. The display continues to render authored road polylines as visual map context.

## Consequences

Every automatic route has at most one turn, rendered as a smooth corner without directional arrowheads to keep the instruction easy to read. This assumes a central straight aisle with bays reached perpendicularly; sites with more complex driveable networks may need a future configurable routing strategy.
