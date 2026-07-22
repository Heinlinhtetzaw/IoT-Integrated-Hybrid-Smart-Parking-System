# Snap road endpoints during authoring

Status: Accepted

## Context

The road network represents intersections by shared endpoint coordinates. Requiring an administrator to click the identical camera pixel for two separately authored roads is error-prone and makes route definition feel brittle.

## Decision

When the administrator clicks within 18 pixels of an existing route endpoint, store that endpoint's exact coordinate instead. Show a cyan hover ring whenever this snap will occur. Preserve the existing route JSON format and exact-coordinate graph construction.

## Consequences

Intersections can be created reliably without post-processing routes or introducing accidental mid-road junctions. Administrators retain precise, unsnapped control when clicking beyond the small endpoint radius.
