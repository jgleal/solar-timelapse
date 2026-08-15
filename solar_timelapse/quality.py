"""Frame screening.

Two things that are easy to conflate:

  - **Defective**: the image is broken (black frame, encoder tear, something in the way).
    Its pixels are useless and must be replaced.
  - **Unreferenced**: the image is fine, but the Sun could not be located. This happens at
    the end, when the Sun sinks into horizon haze. Those pixels are kept; only the centring
    is borrowed from the neighbours.

Confusing them destroys exactly the end of the eclipse, which is the hardest part to catch.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from .detect import BLACK_FLOOR, Detection

BLACK_PEAK = BLACK_FLOOR

# Relative drop of the lit area against the local trend.
AREA_DEVIATION = 0.35

# Multiple of the full solar disc above which the area measurement is meaningless.
AREA_CEILING = 1.3

MIN_CONFIDENCE = 0.04

# How many times the local baseline the novelty must reach to count as an artefact.
# Calibrated on a real eclipse: torn frames scored 21x-91x, while the worst false positive
# (a hard exposure jump, image intact) stayed at 15x.
NOVELTY_RATIO = 18.0
BASELINE_WINDOW = 31


def _rolling_median(values: np.ndarray, size: int) -> np.ndarray:
    return median_filter(values, size=size, mode="nearest")


def screen_detections(dets: list[Detection], radius: float | None = None
                      ) -> tuple[dict[int, str], dict[int, str]]:
    """First pass. Returns (defective, unreferenced), each {index: reason}."""
    defective: dict[int, str] = {}
    unreferenced: dict[int, str] = {}

    peaks = np.array([d.peak for d in dets])
    areas = np.array([d.area for d in dets])
    confs = np.array([d.confidence for d in dets])

    # The lit region can never exceed the full solar disc, because the Moon only subtracts.
    # Going past that means the threshold stopped separating disc from background.
    area_ceiling = AREA_CEILING * np.pi * radius ** 2 if radius else np.inf

    for i, d in enumerate(dets):
        if peaks[i] < BLACK_PEAK:
            defective[i] = "black"
        elif not d.found:
            unreferenced[i] = "no detection"
        elif areas[i] > area_ceiling:
            unreferenced[i] = "disc not separable from background"
        elif confs[i] < MIN_CONFIDENCE:
            unreferenced[i] = f"low confidence ({confs[i]:.3f})"

    # The lit area evolves slowly during an eclipse: a sharp drop means something got in
    # the way. The test is one-sided on purpose, because an occlusion can only *remove* lit
    # surface; a sudden increase is the threshold starting to mistake haze for the disc.
    measurable = np.array([i not in defective and i not in unreferenced
                           for i in range(len(dets))])
    if measurable.sum() > 20:
        trend = _rolling_median(np.where(measurable, areas, np.median(areas[measurable])), 9)
        deviation = (areas - trend) / np.maximum(trend, 1.0)
        for i in np.nonzero(measurable & (deviation < -AREA_DEVIATION))[0]:
            defective[int(i)] = f"occlusion ({deviation[i]:+.0%} area)"

    return defective, unreferenced


def screen_novelty(frames: np.ndarray, skip: dict[int, str]) -> dict[int, str]:
    """Second pass on the already centred and levelled frames (downscaled stack)."""
    n = len(frames)
    good = [i for i in range(n) if i not in skip]
    if len(good) < 10:
        return {}

    # Each frame is normalised by its own mean level, so the metric measures structure only
    # and the camera's exposure jumps stop counting.
    stack = frames.astype(np.float32)
    stack /= np.maximum(stack.mean(axis=(1, 2), keepdims=True), 1e-3)

    novelty = np.full(n, np.nan)

    # The reference is the MEDIAN of two neighbours per side, not their mean: if one of them
    # happens to be the broken frame, the median ignores it and the healthy neighbour is not
    # dragged down with it.
    for pos, i in enumerate(good):
        window = [good[j] for j in range(pos - 2, pos + 3) if 0 <= j < len(good) and j != pos]
        if len(window) < 3:
            continue
        novelty[i] = float(np.abs(stack[i] - np.median(stack[window], axis=0)).mean())

    measured = novelty[~np.isnan(novelty)]
    if len(measured) < 10:
        return {}

    # The real rate of change is not constant: during the thin-crescent phase the shape
    # transforms fast and every frame is "novel". Hence a local baseline, not a global one.
    filled = np.where(np.isnan(novelty), np.median(measured), novelty)
    ratio = filled / np.maximum(_rolling_median(filled, BASELINE_WINDOW), 1e-9)

    return {
        int(i): f"artefact ({ratio[i]:.0f}x local baseline)"
        for i in np.nonzero(ratio > NOVELTY_RATIO)[0]
        if not np.isnan(novelty[i])
    }
