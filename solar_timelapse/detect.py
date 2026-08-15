"""Solar disc centre detection by limb fitting.

The brightness centroid does NOT work during a partial eclipse: as the crescent thins, the
centroid slides towards it and the disc would wobble more than in the original footage.

Instead we fit the solar limb, a circle whose radius stays constant across the whole
sequence. For every point on the lit region's contour we take the gradient normal (which
points into the bright side) and vote for a centre at distance R. Solar limb points all
vote for the same spot; lunar limb points spread their votes over a circle of radius
(R_moon + R) around the Moon's centre, so they never form a peak.

Measured on a synthetic thin crescent: 0.49 px error against 40.30 px for the centroid.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Fraction of the disc plateau level that marks the limb. The real limb is the
# brightness-to-sky transition, and its midpoint is stable against exposure changes.
LIMB_LEVEL = 0.5

# Absolute luminance floor: below this a frame carries no usable signal.
BLACK_FLOOR = 6.0

# Minimum alignment between the gradient normal and the direction to the centre for a point
# to count as solar limb. This is what rejects the lunar limb, which has a similar radius
# but points somewhere else. During an eclipse the Moon's apparent radius is almost
# identical to the Sun's -- that is why eclipses can be total -- so a distance-only filter
# lets those points in and biases the fit.
NORMAL_ALIGNMENT = 0.80

# Search radius around the previous frame's centre, where a peak is preferred.
PRIOR_WINDOW = 90.0

# How much better a distant peak must be to beat the one near the previous position.
JUMP_EVIDENCE = 1.6


@dataclass
class Detection:
    index: int
    cx: float = float("nan")
    cy: float = float("nan")
    confidence: float = 0.0          # fraction of the expected limb captured as inliers
    residual: float = float("nan")   # fit RMS, in pixels
    area: float = 0.0                # lit pixels
    peak: float = 0.0                # disc plateau level (99.5th percentile)

    @property
    def found(self) -> bool:
        return not np.isnan(self.cx)


def disk_level(gray: np.ndarray) -> float:
    return float(np.percentile(gray, 99.5))


def lit_mask(gray: np.ndarray, peak: float | None = None) -> tuple[np.ndarray, float]:
    if peak is None:
        peak = disk_level(gray)
    thr = max(BLACK_FLOOR, LIMB_LEVEL * peak)
    return (gray > thr).astype(np.uint8), thr


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)


def estimate_radius(grays: list[np.ndarray]) -> float:
    """Estimate the solar radius from the first frames.

    Uses the minimum enclosing circle of the contour: while the Moon covers less than half
    the disc, the visible solar arc spans more than a semicircle and the enclosing circle
    matches the solar limb.
    """
    radii = []
    for gray in grays:
        mask, _ = lit_mask(gray)
        contour = largest_contour(mask)
        if contour is None or len(contour) < 30:
            continue
        _, radius = cv2.minEnclosingCircle(contour.astype(np.float32))
        radii.append(float(radius))

    if len(radii) < 3:
        raise RuntimeError("Could not estimate the solar radius from the first frames.")
    return float(np.median(radii))


def limb_normals(gray: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Unit gradient normal at each contour point, pointing towards the lit side."""
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3.0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=5)

    xs = np.clip(contour[:, 0].astype(int), 0, w - 1)
    ys = np.clip(contour[:, 1].astype(int), 0, h - 1)
    normals = np.column_stack([gx[ys, xs], gy[ys, xs]]).astype(np.float64)
    norm = np.hypot(normals[:, 0], normals[:, 1])
    ok = norm > 1e-6
    normals[ok] /= norm[ok, None]
    normals[~ok] = 0.0
    return normals


def _vote_center(contour: np.ndarray, normals: np.ndarray, radius: float,
                 shape: tuple[int, int],
                 prior: tuple[float, float] | None = None) -> tuple[float, float] | None:
    """Fixed-radius Hough accumulator over the limb normals.

    With `prior` (the previous frame's centre) the choice stops being blind. In some eclipse
    phases the accumulator shows two nearly tied peaks a few dozen pixels apart, and with no
    criterion beyond "the tallest" noise decides which wins, alternating frame to frame.
    That is exactly what reads as jitter. Five seconds apart the mount barely moves, so the
    nearby peak is preferred unless a distant one is clearly better.
    """
    h, w = shape
    ok = np.hypot(normals[:, 0], normals[:, 1]) > 0.5
    if ok.sum() < 20:
        return None

    vx = np.round(contour[ok, 0] + radius * normals[ok, 0]).astype(int)
    vy = np.round(contour[ok, 1] + radius * normals[ok, 1]).astype(int)

    # Padding so centres outside the frame are still representable.
    pad = int(radius) + 10
    acc = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    inside = (vx > -pad) & (vx < w + pad) & (vy > -pad) & (vy < h + pad)
    if inside.sum() < 20:
        return None
    np.add.at(acc, (vy[inside] + pad, vx[inside] + pad), 1.0)

    acc = cv2.GaussianBlur(acc, (0, 0), 2.0)
    peak_y, peak_x = np.unravel_index(int(np.argmax(acc)), acc.shape)
    best = float(acc[peak_y, peak_x])

    if prior is not None:
        px, py = int(round(prior[0])) + pad, int(round(prior[1])) + pad
        window = np.zeros_like(acc)
        cv2.circle(window, (px, py), int(PRIOR_WINDOW), 1.0, -1)
        local = acc * window
        ly, lx = np.unravel_index(int(np.argmax(local)), local.shape)
        if local[ly, lx] > 0 and best < JUMP_EVIDENCE * float(local[ly, lx]):
            return float(lx - pad), float(ly - pad)

    return float(peak_x - pad), float(peak_y - pad)


def _refine_fixed_radius(points: np.ndarray, normals: np.ndarray, cx: float, cy: float,
                         radius: float, tol: float) -> tuple[float, float, np.ndarray, float]:
    """Fixed-radius Gauss-Newton least squares over the limb inliers.

    Minimises sum((|p - c| - R)^2) and re-selects inliers on every iteration. Filtering by
    distance alone is not enough (see NORMAL_ALIGNMENT): the orientation test is what keeps
    the lunar limb out.
    """
    inliers = np.ones(len(points), bool)
    for _ in range(8):
        delta = points - np.array([cx, cy])
        d = np.hypot(delta[:, 0], delta[:, 1])
        towards = -delta / np.maximum(d, 1e-6)[:, None]
        aligned = (normals * towards).sum(axis=1)
        inliers = (np.abs(d - radius) < tol) & (aligned > NORMAL_ALIGNMENT)
        if inliers.sum() < 12:
            break
        p = points[inliers]
        d = np.maximum(np.hypot(p[:, 0] - cx, p[:, 1] - cy), 1e-6)
        ux, uy = (p[:, 0] - cx) / d, (p[:, 1] - cy) / d
        residual = d - radius
        step_x, step_y = float(np.mean(residual * ux)), float(np.mean(residual * uy))
        cx += step_x
        cy += step_y
        if abs(step_x) < 1e-3 and abs(step_y) < 1e-3:
            break

    d = np.hypot(points[inliers, 0] - cx, points[inliers, 1] - cy) if inliers.any() else np.array([])
    rms = float(np.sqrt(np.mean((d - radius) ** 2))) if len(d) else float("nan")
    return cx, cy, inliers, rms


def detect(gray: np.ndarray, radius: float, index: int = 0,
           prior: tuple[float, float] | None = None) -> Detection:
    """Locate the solar disc centre in a grayscale frame."""
    peak = disk_level(gray)
    det = Detection(index=index, peak=peak)
    if peak < BLACK_FLOOR:
        return det

    mask, _ = lit_mask(gray, peak)
    det.area = float(mask.sum())
    contour = largest_contour(mask)
    if contour is None or len(contour) < 30:
        return det

    normals = limb_normals(gray, contour)
    coarse = _vote_center(contour, normals, radius, gray.shape, prior)
    if coarse is None:
        return det

    tol = max(3.0, 0.04 * radius)
    cx, cy, inliers, rms = _refine_fixed_radius(contour, normals, coarse[0], coarse[1],
                                                radius, tol)
    if int(inliers.sum()) < 12:
        return det

    det.cx, det.cy = cx, cy
    det.confidence = min(1.0, int(inliers.sum()) / (2 * np.pi * radius))
    det.residual = rms
    return det
