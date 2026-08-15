"""Temporal exposure and colour levelling.

Smart-telescope auto-exposure jumps abruptly between shots, and that contributes to the
flicker as much as the off-centring does. Each frame's disc level is measured per channel
and corrected with a gain that brings it to the rolling median of its neighbours: the jumps
go away, and the slow sunset trend survives because a median filter leaves monotonic ramps
untouched.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter

# Rolling median window, in frames. It must be considerably longer than the auto-exposure
# cycle: with a short window the median chases the sawtooth instead of flattening it.
WINDOW = 91

GAIN_MIN, GAIN_MAX = 0.4, 2.5

DISK_FRACTION = 0.9

# A disc pixel counts as lit above this fraction of the frame peak. The contrast between
# lunar shadow and disc is enormous, so the cut is not delicate.
SHADOW_CUT = 0.25


def measure_levels(rgb: np.ndarray, centre: tuple[float, float], radius: float) -> np.ndarray:
    """Mean level of the lit part of the solar disc, per channel.

    The region is defined GEOMETRICALLY from the detected disc, not by a threshold relative
    to the frame's own brightness. That difference matters: a relative threshold partly
    normalises itself and never sees the full exposure swing. Measured on a real eclipse,
    disc brightness varied 2.6x while the thresholded measurement only registered 1.3x, so
    levelling corrected less than half the jump. The culprit is clipping at 255: once the
    disc saturates it loses limb darkening and stops scaling with exposure.
    """
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    disk = np.hypot(xx - centre[0], yy - centre[1]) < DISK_FRACTION * radius
    if disk.sum() < 200:
        return np.zeros(3)

    luma = rgb[..., 0].astype(np.float32)
    lit = disk & (luma > SHADOW_CUT * np.percentile(luma, 99.5))
    if lit.sum() < 100:
        return np.zeros(3)
    return np.array([float(rgb[..., c][lit].mean()) for c in range(3)])


def compute_gains(levels: np.ndarray, reliable: np.ndarray) -> np.ndarray:
    """Per-frame, per-channel gain from the measured level series."""
    n = len(levels)
    idx = np.arange(n)
    usable = reliable & np.all(levels > 1.0, axis=1)
    if usable.sum() < 5:
        return np.ones((n, 3))

    # Rejected frames must not drag the trend, so they are filled in first.
    filled = np.column_stack([np.interp(idx, idx[usable], levels[usable, c])
                              for c in range(3)])
    target = np.column_stack([median_filter(filled[:, c], size=WINDOW, mode="nearest")
                              for c in range(3)])

    gains = np.divide(target, filled, out=np.ones_like(filled), where=filled > 1.0)
    return np.clip(gains, GAIN_MIN, GAIN_MAX)


def apply_gain(rgb: np.ndarray, gain: np.ndarray) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) * gain.reshape(1, 1, 3), 0, 255).astype(np.uint8)
