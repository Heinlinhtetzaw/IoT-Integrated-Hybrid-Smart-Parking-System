# Use slot selector for road-line layouts

Status: Accepted

## Context

Operators need to define a driveway or road line at the same time they create regular parking rows. The driver display already consumes `parking_routes.json` and entry points, but using a separate road authoring tool makes simple one-aisle parking areas slower to configure.

## Decision

Extend `slots_selection_section.py` with road-based generators. The operator can choose one-side or two-sides parking, either click a simple road-line endpoint pair or click a four-corner road area, enter the number of slots to generate per side, and tune generated slot depth with OpenCV sliders. The selector saves generated slot ROIs to `parking_slots.json` and the clicked road centerline, visible road-area polygon, plus entry points to `parking_routes.json`.

## Consequences

Simple parking layouts can be authored in one pass and immediately drive road-based recommendations. Generated slots remain normal four-point ROIs, including skewed quadrilaterals, so Traditional and AI-Powered detection keep using the same detection code. More complex road networks can still be edited with the existing road selector or dashboard guidance editor.
