# Agent Working Guide

The canonical repository instructions are in [AGENTS.md](AGENTS.md). Read that file and the relevant files in `docs/` before changing code or documentation.

Keep camera/UI work separate from testable detection and analytics logic, preserve existing `parking_slots.json` compatibility (including optional per-slot thresholds), run `python -m unittest discover -s tests -v`, and add a numbered ADR for durable architectural decisions.
