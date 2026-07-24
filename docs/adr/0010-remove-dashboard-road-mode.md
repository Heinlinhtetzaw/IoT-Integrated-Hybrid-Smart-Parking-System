# Remove dashboard road mode

## Status

Accepted

## Context

The Guidance editor included a Road Mode button that allowed administrators to create road polylines directly from the dashboard. The workflow is no longer needed in the dashboard and made the editor more complex than the remaining entry-point and custom-layout tasks.

## Decision

Remove the Road Mode button and the dashboard click/key handling that authored road points. The Guidance editor now supports physical entry-point editing and custom driver-layout editing.

## Consequences

Dashboard users can no longer add or modify road polylines from Guidance. Existing route data can still be loaded by the driver display, but the primary guidance workflow is entry and layout configuration.
