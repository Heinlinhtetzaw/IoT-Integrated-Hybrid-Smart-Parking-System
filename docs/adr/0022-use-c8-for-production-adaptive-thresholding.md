# 0022: Use C=8 for production adaptive thresholding

## Status

Accepted

## Context

The live Traditional detector used a 25-pixel adaptive Gaussian neighbourhood with `C=16`. Evaluation on the project's labelled bright, low-light, and shadow observations showed that `C=8` provides a useful foreground response, particularly for occupied spaces in low light. Changing `C` also changes the normalized white-pixel-density scale, so the downstream occupied-density cutoff cannot be treated as interchangeable between the two settings.

## Decision

Use a 25-pixel adaptive Gaussian neighbourhood with `C=8` in the production Traditional detector. Define these parameters once in `detection.py`. Continue adjusting or recalibrating the occupied-density cutoff for the operating environment.

## Consequences

The threshold image generally contains more white foreground pixels than it did with `C=16`, improving sensitivity while potentially increasing false occupied readings if the density cutoff is not adjusted. Existing saved density cutoffs remain loadable, but operators should recalibrate them for representative lighting.
