# 0017: Use direct slot selection and a live calibration baseline

- Status: Accepted
- Date: 2026-07-26

Supersedes: [0016-use-admin-labelled-traditional-threshold-calibration.md](0016-use-admin-labelled-traditional-threshold-calibration.md)

## Context

Traditional calibration originally asked the administrator to type slot IDs. This is error-prone on a dense camera view and separates the selection from the visual evidence. The global threshold control also did not visibly reflect a valid calibration result.

## Decision

Calibration starts with `CAP EMPTY` or `CAP OCC`, then the administrator clicks the corresponding known slots directly in the camera preview. A cyan outline marks each selected slot. `START EMPTY (n)` or `START OCC (n)` begins capture for the selected set; `CANCEL` exits without collecting samples.

When a completed empty/occupied calibration creates one or more valid per-slot recommendations, the visible global threshold updates immediately to the median of those valid recommendations. The global value remains the fallback for uncalibrated slots and can be adjusted with `-` and `+`. `APPLY` continues to persist each valid per-slot threshold, so a global manual adjustment does not overwrite calibrated slot-specific values.

## Consequences

The control flow is visible and does not require remembering or typing slot IDs. The displayed value gives the administrator immediate feedback from calibration while preserving per-slot thresholds where camera perspective or ROI size makes one shared value unreliable.
