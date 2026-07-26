# 0018: Use global normalized Traditional calibration

- Status: Accepted
- Date: 2026-07-26

Supersedes: [0017-use-direct-slot-selection-and-live-calibration-baseline.md](0017-use-direct-slot-selection-and-live-calibration-baseline.md)

## Context

Requiring the same slot to be sampled while empty and occupied is precise but impractical in a live car park. An administrator usually has different slots available as empty and occupied evidence. Pooling the previous raw white-pixel totals would be equally unreliable because parking-slot ROIs differ in pixel area.

## Decision

Traditional detection converts each ROI's white-pixel count to a density measured per 10,000 valid ROI pixels. Global calibration collects 30 labelled density samples from any selected empty slots and 30 samples from any selected occupied slots. It uses the empty 95th percentile and occupied 5th percentile to recommend their midpoint only when there is a safe separation.

The recommendation updates the live global control immediately. The administrator may adjust it with `-` or `+`, then use `APPLY REC` to persist the chosen threshold in `traditional_calibration.json`. Existing `traditional_threshold` slot fields remain in JSON for backward compatibility but no longer override the global detector threshold.

## Consequences

Calibration reflects the states available during an ordinary operating session and supports slots of different sizes. A recommendation is intentionally withheld when labelled evidence overlaps, so the administrator must collect better examples rather than applying a guessed threshold. The numerical threshold unit changes from a raw count to a normalized density; existing command-line values should be revalidated for the active camera.
