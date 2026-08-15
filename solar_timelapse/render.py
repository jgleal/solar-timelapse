"""Recentring, cropping and writing the processed frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

PNG_OPTS = [cv2.IMWRITE_PNG_COMPRESSION, 3]


def recentre(rgb: np.ndarray, cx: float, cy: float, width: int,
             height: int | None = None) -> np.ndarray:
    """Shift the frame so (cx, cy) lands at the centre and crop to width x height.

    Whatever falls outside the original is filled by extending the edge pixel, not with
    black. The source frame is often exactly as wide as the square crop, so as soon as the
    Sun is off-axis a data-less strip appears. While the sky is black it does not matter
    what fills it, but at the end, with the Sun sunk in haze, the background is a reddish
    veil and a black strip reads as a straight cut. Extending the edge continues that veil.
    """
    height = width if height is None else height
    matrix = np.array([[1.0, 0.0, width / 2.0 - cx],
                       [0.0, 1.0, height / 2.0 - cy]], np.float32)
    return cv2.warpAffine(rgb, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def estimate_background(rgb: np.ndarray, cx: float, cy: float, radius: float,
                        sigma: float = 90.0) -> np.ndarray:
    """Estimate the veil and vignetting, which are fixed to the camera and not to the Sun.

    Meant to be subtracted BEFORE recentring. Otherwise, pinning the Sun makes everything
    fixed to the frame slide by five to seven pixels per shot; against a black sky that is
    invisible, but as the Sun drops into haze the background lights up and the whole scene
    appears to sway.

    The disc is filled with the level of the surrounding ring before blurring, so the blur
    does not drag the Sun's brightness outwards and end up subtracting it from itself.
    """
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - cx, yy - cy)
    disk = r < 1.10 * radius
    ring = (r >= 1.10 * radius) & (r < 1.35 * radius)

    filled = rgb.astype(np.float32).copy()
    for c in range(filled.shape[2]):
        level = float(np.median(filled[..., c][ring])) if ring.sum() > 100 else 0.0
        filled[..., c][disk] = level
    return cv2.GaussianBlur(filled, (0, 0), sigma)


def frame_path(directory: Path, index: int) -> Path:
    return directory / f"frame_{index:05d}.png"


def write_frame(directory: Path, index: int, rgb: np.ndarray) -> Path:
    path = frame_path(directory, index)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), PNG_OPTS)
    return path


def read_frame(directory: Path, index: int) -> np.ndarray:
    bgr = cv2.imread(str(frame_path(directory, index)), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(frame_path(directory, index))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fill_rejected(directory: Path, rejected: list[int], total: int) -> dict[int, str]:
    """Replace defective frames by blending their already-processed neighbours."""
    rejected_set = set(rejected)
    notes: dict[int, str] = {}

    for i in sorted(rejected_set):
        before = next((j for j in range(i - 1, -1, -1) if j not in rejected_set), None)
        after = next((j for j in range(i + 1, total) if j not in rejected_set), None)

        if before is None and after is None:
            raise RuntimeError("No good frame left to fill from.")

        if before is None or after is None:
            source = after if before is None else before
            frame = read_frame(directory, source)
            notes[i] = f"copy of {source}"
        else:
            weight = (i - before) / (after - before)
            frame = cv2.addWeighted(
                read_frame(directory, before).astype(np.float32), 1.0 - weight,
                read_frame(directory, after).astype(np.float32), weight, 0.0,
            ).astype(np.uint8)
            notes[i] = f"blend {before}/{after} ({1 - weight:.2f}/{weight:.2f})"

        write_frame(directory, i, frame)

    return notes


def draw_diagnostic(rgb: np.ndarray, cx: float, cy: float, radius: float,
                    label: str, reliable: bool) -> np.ndarray:
    """Overlay the fitted circle and centre, to verify the centring."""
    out = rgb.copy()
    colour = (0, 255, 0) if reliable else (255, 60, 60)
    if np.isfinite(cx) and np.isfinite(cy):
        cv2.circle(out, (int(round(cx)), int(round(cy))), int(round(radius)), colour, 2)
        cv2.drawMarker(out, (int(round(cx)), int(round(cy))), colour, cv2.MARKER_CROSS, 40, 2)
    cv2.putText(out, label, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 2, cv2.LINE_AA)
    return out
