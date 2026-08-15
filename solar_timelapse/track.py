"""Final centring trajectory.

The goal is to pin the Sun dead centre, following the position measured on every frame.
This module handles what spoils that: the gaps (rejects, incoherent detections, the sunset
tail where the disc dissolves into haze) and detection noise.

The measured position is used AS IS, without smoothing, and it is worth recording why:
averaging the noise with a step-preserving filter was tried and made the result visibly
worse. That five-to-seven pixel wobble between frames is not detection noise, it is real
mount motion, and the detections were tracking it correctly. Smoothing the correction stops
compensating for it and it comes back as jitter. This applies to any trajectory smoothing.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, percentile_filter

from .detect import Detection

# Maximum deviation from the local trend, as a fraction of the solar radius.
#
# This bar has to be generous. Sudden mount jumps are real and are precisely what we came to
# correct: measured on a real eclipse, 5% of frames sit more than 16 px off the local trend
# and there are hand-verified cases at 75 px that are perfectly detected. A genuinely wrong
# fit, on the other hand, latches onto something else and lands a whole radius away.
MAX_TREND_RESIDUAL_FRACTION = 0.5

# For moderate deviations, what decides is fit quality against the neighbourhood. A real
# mount jump is detected just as well as its neighbours (often better); a fit that drifted
# for no reason arrives with less limb captured. Both conditions are required.
SUSPECT_RESIDUAL_FRACTION = 0.05
SUSPECT_CONFIDENCE = 0.8

# The comparison reference is a HIGH percentile of the neighbourhood, not its median. In
# certain phases the detector becomes bistable and alternates frame to frame between the
# good solution and one a few dozen pixels off. With that pattern the median sits halfway
# and exposes nobody.
CONFIDENCE_REFERENCE_PERCENTILE = 80
CONFIDENCE_WINDOW = 11

DEFAULT_RADIUS = 400.0


def build(dets: list[Detection], rejects: dict[int, str],
          radius: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (centres (n,2), reliable (n,)) with the gaps already filled.

    Gaps are interpolated linearly between good measurements; at the ends the nearest good
    value is held, because the mount keeps tracking and extrapolating a slope there would
    only generate drift.
    """
    n = len(dets)
    centres = np.full((n, 2), np.nan)
    for i, d in enumerate(dets):
        if d.found and i not in rejects:
            centres[i] = (d.cx, d.cy)

    reliable = ~np.isnan(centres[:, 0])
    if reliable.sum() < 5:
        raise RuntimeError(f"Too few reliable detections ({int(reliable.sum())} of {n}).")

    radius = radius or DEFAULT_RADIUS
    strong = reliable & _is_strong_fit(dets, reliable)

    # The trend is estimated from the best fits ONLY. Estimated from all of them, in stretches
    # where the detector alternates between two solutions the median could latch onto the
    # wrong branch, and then the good frames would be the ones looking deviated.
    reference = strong if strong.sum() >= 10 else reliable
    filled = _interpolate(centres, reference)
    trend = np.column_stack([median_filter(filled[:, k], size=9, mode="nearest")
                             for k in (0, 1)])

    measured = _interpolate(centres, reliable)
    residual = np.hypot(*(measured - trend).T)

    reliable &= residual < MAX_TREND_RESIDUAL_FRACTION * radius
    reliable &= ~((residual > SUSPECT_RESIDUAL_FRACTION * radius) & ~strong)

    if reliable.sum() < 5:
        raise RuntimeError("Detected trajectory is incoherent; check the diagnostic video.")

    return _interpolate(centres, reliable), reliable


def _is_strong_fit(dets: list[Detection], reliable: np.ndarray) -> np.ndarray:
    n = len(dets)
    idx = np.arange(n)
    known = idx[reliable]
    if len(known) < 10:
        return np.ones(n, bool)

    confidence = np.array([d.confidence for d in dets])
    smooth = np.interp(idx, known, confidence[known])
    best = percentile_filter(smooth, CONFIDENCE_REFERENCE_PERCENTILE,
                             size=CONFIDENCE_WINDOW, mode="nearest")
    return smooth >= SUSPECT_CONFIDENCE * np.maximum(best, 1e-9)


def _interpolate(centres: np.ndarray, reliable: np.ndarray) -> np.ndarray:
    idx = np.arange(len(centres))
    known = idx[reliable]
    out = np.empty_like(centres)
    for k in (0, 1):
        out[:, k] = np.interp(idx, known, centres[known, k])  # np.interp clamps at the ends
    return out
