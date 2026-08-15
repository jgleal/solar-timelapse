"""Cover art for the video.

When shared, the preview is taken from the first frame, which here is black. This module
composes posters from material that already exists -- the phase arc and the photos -- to be
used as cover art.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import mosaic as mosaic_mod
from . import photos as photo_mod
from . import titles


@dataclass
class Text:
    date: str = ""
    headline: str = ""
    magnitude: str = ""
    place: str = ""
    author: str = ""
    gear: str = ""
    detail: str = ""


def _blend(base: np.ndarray, card: np.ndarray) -> np.ndarray:
    """Overlay a card by maximum: the text is light on black and dirties nothing."""
    return np.maximum(base, card)


def _scrim(img: np.ndarray, top: float = 0.30, bottom: float = 0.22,
           strength: float = 0.78) -> np.ndarray:
    """Darken the top and bottom bands where the text goes.

    Not needed on black, but over a photo warm white on a sunset sky reads terribly.
    """
    h = img.shape[0]
    y = np.arange(h)
    upper = np.clip((h * top - y) / (h * top), 0.0, 1.0)
    lower = np.clip((y - h * (1.0 - bottom)) / (h * bottom), 0.0, 1.0)
    veil = 1.0 - strength * np.maximum(upper, lower)
    return np.clip(img.astype(np.float32) * veil[:, None, None], 0, 255).astype(np.uint8)


def _title_card(text: Text, width: int, height: int, y: float, align: str = "center",
                margin: float = 0.10, scale: float = 1.0) -> np.ndarray:
    card = titles.Card(
        lines=[
            titles.Line(text.date, size=int(32 * scale), tracking=0.42, opacity=0.75),
            titles.Line(text.headline, size=int(58 * scale), tracking=0.20,
                        weight=titles.WEIGHT_ULTRALIGHT, space_before=int(34 * scale)),
            titles.Line(text.magnitude, size=int(104 * scale), tracking=0.06,
                        weight=titles.WEIGHT_ULTRALIGHT, space_before=int(30 * scale)),
            titles.Line(text.place, size=int(28 * scale), tracking=0.40, opacity=0.75,
                        space_before=int(28 * scale)),
        ],
        rule_after=2, align=align, margin=margin,
    )
    return titles.render(card, width, height, y)


def _arc(frames: Path, n_frames: int, width: int, height: int, radius: float,
         count: int, disk: int, box: tuple[float, float, float, float],
         start: float = 0.0) -> np.ndarray:
    """Phase arc inside a box (x0, y0, x1, y1) given as fractions of the canvas."""
    prepared = mosaic_mod.prepare(frames, mosaic_mod.default_indices(n_frames, count, start),
                                  width, height, radius, disk)
    canvas = np.zeros((height, width, 3), np.float32)
    n = len(prepared)
    x0, y0, x1, y1 = box
    for k, (phase, *_rest) in enumerate(prepared):
        t = k / max(n - 1, 1)
        cx = width * (x0 + (x1 - x0) * t)
        cy = height * (y0 + (y1 - y0) * t)
        bow = np.sin(np.pi * t) * width * 0.045
        px = int(round(cx + bow)) - disk // 2
        py = int(round(cy - bow * 0.35)) - disk // 2
        ax, ay = max(0, px), max(0, py)
        bx, by = min(width, px + disk), min(height, py + disk)
        if bx <= ax or by <= ay:
            continue
        region = canvas[ay:by, ax:bx]
        np.maximum(region, phase[ay - py:by - py, ax - px:bx - px], out=region)
    return cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


def poster(frames: Path, n_frames: int, width: int, height: int, radius: float,
           text: Text, count: int = 8, disk: float = 0.138, start: float = 0.10,
           title_scale: float = 0.92, title_y: float = 0.125,
           box: tuple = (0.24, 0.315, 0.76, 0.845),
           author_line: bool = True) -> np.ndarray:
    """Phase arc with the title above and, optionally, the author's name below.

    The number of phases and their size are chosen TOGETHER: in this box, nine phases make
    the discs touch and seven leave almost forty pixels of air between them.

    The title point size is NOT reduced when there is less room. Ultra-light faces thin out
    as they shrink and the text breaks up; trimming the arc costs less.

    Full credits are left for the end of the video; repeating them here only steals space
    from the arc, which is what has to read.
    """
    base = _arc(frames, n_frames, width, height, radius, count,
                int(min(width, height) * disk), box, start=start)
    base = _blend(base, _title_card(text, width, height, title_y, scale=title_scale))
    if author_line and text.author:
        signature = titles.Card(lines=[titles.Line(text.author, size=int(26 * title_scale),
                                                   tracking=0.34, opacity=0.6)])
        base = _blend(base, titles.render(signature, width, height, 0.945))
    return base


def over_photo(frames: Path, n_frames: int, width: int, height: int, radius: float,
               text: Text, photo: Path) -> np.ndarray:
    """Phase arc over a darkened photograph."""
    background = cv2.cvtColor(photo_mod.frame_photo(cv2.imread(str(photo), cv2.IMREAD_COLOR),
                                                    width, height), cv2.COLOR_BGR2RGB)
    background = _scrim((background.astype(np.float32) * 0.50).astype(np.uint8))
    arc = _arc(frames, n_frames, width, height, radius, 7,
               int(min(width, height) * 0.098), (0.24, 0.34, 0.76, 0.60), start=0.10)
    base = _blend(background, arc)
    return _blend(base, _title_card(text, width, height, 0.115, scale=0.84))


def single_phase(frames: Path, n_frames: int, width: int, height: int, radius: float,
                 text: Text, at: float = 0.575) -> np.ndarray:
    """One phase, large and alone. The most legible at thumbnail size."""
    idx = int(n_frames * at)
    img = cv2.imread(str(frames / f"frame_{idx:05d}.png"), cv2.IMREAD_COLOR)
    half = int(radius * 1.12)
    disk = img[img.shape[0] // 2 - half:img.shape[0] // 2 + half,
               img.shape[1] // 2 - half:img.shape[1] // 2 + half].astype(np.float32)
    peak = float(np.percentile(disk, 99.5))
    if peak > 4:
        disk = np.clip(disk * (232.0 / peak), 0, 255)

    side = int(width * 0.82)
    disk = cv2.resize(disk, (side, side), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), np.float32)
    x0, y0 = (width - side) // 2, int(height * 0.235)
    canvas[y0:y0 + side, x0:x0 + side] = disk
    base = cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
    return _blend(base, _title_card(text, width, height, 0.115, scale=0.86))
