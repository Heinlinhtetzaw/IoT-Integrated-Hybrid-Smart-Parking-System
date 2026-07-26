# Author primary entry point in slot editor

## Status

Accepted

Supersedes ADR 0014 for primary entry-point authoring.

## Context

Parking slots and the driver entry point are both located on the same camera image, but administrators previously had to leave the slot editor and open a separate Guidance screen to set the entry point. This split the normal parking-map setup flow and made the Guidance screen necessary for a basic configuration task.

## Decision

Add an **Entry Point** mode to the slot editor. In this mode an administrator clicks the camera image to place the primary entry marker and drags it to refine its position. Saving from the slot editor writes slot ROIs to `parking_slots.json` and entry data to `parking_routes.json` using the existing entry-point persistence format, while retaining legacy route and road-area data.

Remove the Guidance button from the administrator dashboard. Keep the legacy Guidance editor and its storage compatibility in the application for advanced or existing configurations.

## Consequences

The standard setup flow is now slots, entry point, then save, in one source-space editor. Entry-point edits do not change slot ROIs, and resetting slots preserves the entry point. The dashboard has a simpler primary control panel, while legacy advanced guidance configuration remains available for compatibility.
