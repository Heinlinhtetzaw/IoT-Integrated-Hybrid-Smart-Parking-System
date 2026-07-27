# Use live slot-authoring previews

Status: Accepted

## Context

An operator needs to judge row depth and Parking ID readability against the actual camera image while creating slots. Applying a depth value only after a row is committed, or requiring a fixed label size, makes this unnecessarily iterative.

## Decision

After the administrator selects both row endpoints and enters a slot count, the slot editor renders the generated row as a ghost. Its depth uses the active resolution-aware H or V slider and redraws when that slider changes. `C` or `Enter` commits the row, while `U` or `Esc` cancels it. A live, non-persistent Parking ID Size slider adjusts the ID font multiplier for all visible slots.

## Consequences

Operators can confirm depth and label readability before committing a row. Saved slot polygons and optional `traditional_threshold` fields are unchanged; the ID display preference is deliberately editor-session-only.
