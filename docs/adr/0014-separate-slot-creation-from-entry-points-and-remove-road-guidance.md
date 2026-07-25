# Separate slot creation from entry points and remove road guidance

## Status

Accepted

Supersedes ADR 0012 for the slot-authoring workflow.

## Context

Combining parking-row generation with road polygons and automatic entry-point creation made the slot authoring flow hard to predict. The road overlay did not accurately describe the physical parking area, so it could mislead drivers and distort configuration.

## Decision

The slot selector creates, edits, undoes, and saves only parking-slot polygons. Entry points are created and maintained exclusively in the dashboard Guidance editor. The driver display ignores road routes and road areas, then recommends the nearest available slot using direct camera-space distance from the active entry point. Saving Guidance replaces legacy road data with the independently authored entries.

## Consequences

Slot configuration can be repeated or reset without changing incoming-car entry configuration. Driver guidance remains camera-scaled and uses a simple, understandable entry-to-slot route. Existing road data is retained until the next Guidance save, then removed from `parking_routes.json`.
