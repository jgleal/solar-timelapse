"""Eclipse phases composed into a single image.

The classic eclipse poster, and here it is nearly free: the processed frames already have
the disc centred and at the same size, so it is just a matter of cropping and spacing them.

Phases are composited by MAXIMUM rather than by addition, so overlaps do not lighten the
sky and the black stays clean.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Level every phase is brought to. Auto-exposure makes some shots much brighter than
# others, and without equalising them the arc flickers.
TARGET_LEVEL = 215.0


def _phase(path: Path, radius: float, size: int) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    half = int(radius * 1.06)
    x0, y0 = w // 2 - half, h // 2 - half
    if x0 < 0 or y0 < 0:
        return None

    disk = img[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(np.float32)
    peak = float(np.percentile(disk, 99.5))
    if peak > 4.0:
        disk = np.clip(disk * (TARGET_LEVEL / peak), 0, 255)
    return cv2.resize(disk, (size, size), interpolation=cv2.INTER_AREA)


def prepare(frames_dir: Path, indices: list[int], width: int, height: int,
            radius: float, disk: int | None = None) -> list[tuple]:
    """Crop each phase and work out where it goes. Done once."""
    n = len(indices)
    disk = disk or int(min(width, height) * 0.163)
    out = []

    for k, i in enumerate(indices):
        phase = _phase(frames_dir / f"frame_{i:05d}.png", radius, disk)
        if phase is None:
            continue

        # Even spacing along a diagonal with a gentle bow. The bow is applied
        # perpendicular to the direction of travel, not on the vertical coordinate: doing
        # it the other way compresses the spacing at the ends and the first phases pile up.
        t = k / max(n - 1, 1)
        x = width * 0.20 + width * 0.60 * t
        y = height * 0.13 + height * 0.74 * t
        bow = np.sin(np.pi * t) * width * 0.055
        cx, cy = int(round(x + bow)), int(round(y - bow * 0.35))

        x0, y0 = cx - disk // 2, cy - disk // 2
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(width, x0 + disk), min(height, y0 + disk)
        if x2 <= x1 or y2 <= y1:
            continue
        out.append((phase[y1 - y0:y2 - y0, x1 - x0:x2 - x0], x1, y1, x2, y2))
    return out


def render(prepared: list[tuple], width: int, height: int,
           alphas: list[float] | None = None) -> np.ndarray:
    canvas = np.zeros((height, width, 3), np.float32)
    for k, (phase, x1, y1, x2, y2) in enumerate(prepared):
        a = 1.0 if alphas is None else alphas[k]
        if a <= 0.0:
            continue
        region = canvas[y1:y2, x1:x2]
        np.maximum(region, phase * a, out=region)
    return cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


def build_alphas(k: int, n_frames: int, n_phases: int,
                 appear: float = 0.62, fade: float = 0.09) -> list[float]:
    """Opacity of each phase at frame k: they come in one after another.

    `appear` is the fraction of the segment by which all of them are out, so the complete
    arc stays on screen for a while before leaving.
    """
    t = k / max(n_frames - 1, 1)
    span = appear / max(n_phases, 1)
    return [float(np.clip((t - i * span) / max(fade, 1e-6), 0.0, 1.0))
            for i in range(n_phases)]


def default_indices(n_frames: int, count: int = 10, start: float = 0.0,
                    end: float = 0.89) -> list[int]:
    """Phases spread across the eclipse, leaving out the contrast-less tail.

    `start` allows beginning with the disc already bitten instead of whole, which in a
    poster gives more: an uneclipsed first phase says nothing and takes the same room.
    """
    return list(np.linspace(int(n_frames * start), int(n_frames * end),
                            count).round().astype(int))
