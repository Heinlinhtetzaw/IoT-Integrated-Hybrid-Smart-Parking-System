# Remove unused standalone road authoring tool

## Status

Accepted

## Context

The active parking setup workflow creates slot ROIs and the primary entry point in `slots_selection_section.py`. The dashboard's driver guidance uses entry points and direct camera-space distance; it does not load or render authored road routes. `roads_selection_section.py` was a standalone legacy editor with no active application entry point.

## Decision

Remove `roads_selection_section.py`. Retain `routes.py` because the active workflow still uses its entry-point persistence helpers and it can safely read existing route data in `parking_routes.json`.

## Consequences

Operators cannot author legacy road polylines with a standalone script. Existing route data remains compatible, while the supported setup path is the slot selector's Entry Point mode.
