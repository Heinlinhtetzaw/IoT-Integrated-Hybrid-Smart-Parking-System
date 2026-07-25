# Use camera-scaled driver display and edit slots at source

Status: Accepted

## Context

The custom driver-map layout allowed slots to be moved independently of the source video, but that made the display harder to understand and introduced a second place to correct layout problems. Generated slot rows can also need small per-slot corrections when some spaces are wider or narrower than the row average.

## Decision

Default the driver display to the camera overlay layout. The display fits the source frame without distortion and draws slots, roads, entries, detected cars, and guidance in the same source-space scale. Slot corrections happen in `slots_selection_section.py` with Edit mode: select a slot, stretch or narrow it, adjust its depth, delete it, and undo accidental changes.

## Consequences

Drivers see the same geometry as the camera feed, and administrators have one source-of-truth place for slot geometry. Display-only slot moving is no longer exposed in the dashboard Guidance editor. Existing custom-layout code remains available for compatibility, but the primary workflow is camera-scaled and source-space.
