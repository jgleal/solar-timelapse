"""Opening and closing cards.

Drawn with Pillow instead of ffmpeg's text filter because letter-spacing is what gives a
card its cinematic look and ffmpeg does not offer it. Spacing is achieved by drawing one
character at a time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# First existing font wins. Override with the SOLAR_TIMELAPSE_FONT environment variable.
FONT_CANDIDATES = [
    ("/System/Library/Fonts/HelveticaNeue.ttc", 7),                       # macOS, Light
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),               # Debian/Ubuntu
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf", 0),                        # Fedora/Arch
    ("C:/Windows/Fonts/segoeuil.ttf", 0),                                 # Windows, Light
]

# Warm white rather than pure white: on absolute black, pure white reads harsh, and this
# tones better with the reds and ambers of the solar disc.
INK = (255, 244, 232)


def _font_file() -> tuple[str, int]:
    override = os.environ.get("SOLAR_TIMELAPSE_FONT")
    if override:
        return override, int(os.environ.get("SOLAR_TIMELAPSE_FONT_INDEX", "0"))
    for path, index in FONT_CANDIDATES:
        if Path(path).exists():
            return path, index
    raise RuntimeError("No usable font found. Set SOLAR_TIMELAPSE_FONT to a .ttf/.ttc path.")


FONT_FILE, _BASE_INDEX = _font_file()

# Weight indices inside the font file. Only meaningful for macOS Helvetica Neue collections;
# elsewhere they collapse to the single available face.
_HAS_WEIGHTS = FONT_FILE.endswith(".ttc")
WEIGHT_LIGHT = 7 if _HAS_WEIGHTS else _BASE_INDEX
WEIGHT_ULTRALIGHT = 5 if _HAS_WEIGHTS else _BASE_INDEX
WEIGHT_REGULAR = 0 if _HAS_WEIGHTS else _BASE_INDEX


@dataclass
class Line:
    text: str
    size: int = 40
    tracking: float = 0.18   # letter spacing, as a fraction of the point size
    weight: int = WEIGHT_LIGHT
    opacity: float = 1.0
    space_before: int = 0


@dataclass
class Card:
    lines: list[Line] = field(default_factory=list)
    rule_after: int | None = None   # index of the line to draw a hairline after
    align: str = "center"           # center | left | right
    margin: float = 0.10


def _font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_FILE, size, index=weight)


def _text_width(draw: ImageDraw.ImageDraw, line: Line, font) -> float:
    if not line.text:
        return 0.0
    gap = line.tracking * line.size
    return sum(draw.textlength(ch, font=font) for ch in line.text) + gap * (len(line.text) - 1)


def _draw_tracked(draw, line: Line, font, x: float, y: float, alpha: int) -> None:
    gap = line.tracking * line.size
    for ch in line.text:
        draw.text((x, y), ch, font=font, fill=(*INK, alpha))
        x += draw.textlength(ch, font=font) + gap


def render(card: Card, width: int, height: int | None = None,
           y_anchor: float = 0.5) -> np.ndarray:
    """Draw the card on black and return it as RGB. `y_anchor` centres the text block."""
    height = width if height is None else height
    size = min(width, height)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    draw = ImageDraw.Draw(img)

    fonts = [_font(l.size, l.weight) for l in card.lines]
    heights = [f.getbbox("Hg")[3] - f.getbbox("Hg")[1] for f in fonts]

    block = sum(heights) + sum(l.space_before for l in card.lines)
    if card.rule_after is not None:
        block += 2
    y = height * y_anchor - block / 2

    margin = width * card.margin
    for i, (line, font, line_h) in enumerate(zip(card.lines, fonts, heights)):
        y += line.space_before
        text_w = _text_width(draw, line, font)
        # Tracking also adds a gap after the last character, so half of it is discounted to
        # keep the block optically aligned.
        pad = (line.tracking * line.size) / 2
        if card.align == "left":
            x, rule_x = margin, margin
        elif card.align == "right":
            x, rule_x = width - margin - text_w + pad, width - margin
        else:
            x, rule_x = (width - text_w) / 2 + pad, width / 2
        _draw_tracked(draw, line, font, x, y - font.getbbox("Hg")[1], int(255 * line.opacity))
        y += line_h

        if card.rule_after == i:
            y += 26
            length = min(size * 0.32, text_w * 1.2)
            x1 = rule_x if card.align == "left" else (
                rule_x - length if card.align == "right" else rule_x - length / 2)
            draw.line([(x1, y), (x1 + length, y)], fill=(*INK, 90), width=2)
            y += 28

    return np.array(img.convert("RGB"))


def zoom(frame: np.ndarray, factor: float) -> np.ndarray:
    import cv2

    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, factor)
    return cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def over(background: np.ndarray, card_rgb: np.ndarray, opacity: float,
         shade: float = 0.62) -> np.ndarray:
    """Place a card on top of an image rather than on black.

    The text goes up top, over the sky, which is a clean gradient with nothing in it. It
    does not fit at the bottom: that is where the Sun on the horizon and the silhouettes
    are, and the text gets lost on them. That top band is darkened with a gradient first,
    because warm white over orange reads poorly.
    """
    h = background.shape[0]
    ramp = np.clip((h * 0.36 - np.arange(h)) / (h * 0.30), 0.0, 1.0)
    darkened = background.astype(np.float32) * (1.0 - shade * ramp * opacity)[:, None, None]
    return np.clip(np.maximum(darkened, card_rgb.astype(np.float32) * opacity),
                   0, 255).astype(np.uint8)


def render_clock(text: str, width: int, height: int, size: int) -> np.ndarray:
    """Draw the time on black, to be added onto the frame later.

    Composited additively: the bottom of the image is black sky, so adding does not dirty
    anything and avoids handling masks.
    """
    img = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    draw = ImageDraw.Draw(img)
    line = Line(text, size=size, tracking=0.34, weight=WEIGHT_LIGHT)
    font = _font(size, WEIGHT_LIGHT)
    x = (width - _text_width(draw, line, font)) / 2 + (line.tracking * size) / 2
    _draw_tracked(draw, line, font, x, height - int(size * 2.6), 255)
    return np.array(img.convert("RGB")).astype(np.float32)


def write_sequence(card: Card, width: int, height: int, n_frames: int, directory: Path,
                   start_index: int, zoom_to: float = 1.0,
                   factors: list[float] | None = None,
                   background: np.ndarray | None = None,
                   dims: list[float] | None = None,
                   y_anchor: float = 0.5,
                   blend_frames: int = 0,
                   blend_decay: float = 1.0,
                   image: np.ndarray | None = None) -> None:
    """Write `n_frames` PNGs of the card, with zoom and brightness envelopes.

    Over a background TWO envelopes are needed: `factors` drives the text appearing and
    `dims` the final fade of the whole thing. With a single one, lowering the text would
    bring the photo back at full brightness instead of going to black.

    `blend_decay` makes the dissolve from whatever was already there asymmetric. With a
    linear mix, the previous image is still at 50% just as the text becomes readable, and
    something with visual weight keeps competing. Raising its weight to this power drops it
    much earlier.
    """
    import cv2

    base = render(card, width, height, y_anchor) if image is None else image
    for k in range(n_frames):
        frame = base
        if zoom_to != 1.0:
            frame = zoom(base, 1.0 + (zoom_to - 1.0) * k / max(n_frames - 1, 1))

        factor = factors[k] if factors else 1.0
        if background is not None:
            frame = over(background, frame, factor)
            dim = dims[k] if dims else 1.0
            if dim < 0.999:
                frame = np.clip(frame.astype(np.float32) * dim, 0, 255).astype(np.uint8)
        elif factor < 0.999:
            frame = np.clip(frame.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        target = directory / f"frame_{start_index + k:05d}.png"
        if k < blend_frames and target.exists():
            previous = cv2.imread(str(target), cv2.IMREAD_COLOR)
            mix = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / (blend_frames + 1))
            frame = np.clip(cv2.cvtColor(previous, cv2.COLOR_BGR2RGB).astype(np.float32)
                            * (1.0 - mix) ** blend_decay
                            + frame.astype(np.float32) * mix, 0, 255).astype(np.uint8)
        cv2.imwrite(str(target), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])


def opening(date: str, headline: str, magnitude: str, place: str) -> Card:
    return Card(
        lines=[
            Line(date, size=34, tracking=0.42, weight=WEIGHT_LIGHT, opacity=0.75),
            Line(headline, size=62, tracking=0.20, weight=WEIGHT_ULTRALIGHT, space_before=38),
            Line(magnitude, size=112, tracking=0.06, weight=WEIGHT_ULTRALIGHT, space_before=34),
            Line(place, size=30, tracking=0.40, weight=WEIGHT_LIGHT, opacity=0.75,
                 space_before=30),
        ],
        rule_after=2,
    )


def closing(author: str, gear: str, detail: str) -> Card:
    return Card(
        lines=[
            Line(author, size=58, tracking=0.22, weight=WEIGHT_ULTRALIGHT),
            Line(gear, size=30, tracking=0.40, weight=WEIGHT_LIGHT, opacity=0.75,
                 space_before=34),
            Line(detail, size=26, tracking=0.30, weight=WEIGHT_LIGHT, opacity=0.55,
                 space_before=18),
        ],
        rule_after=0,
    )
