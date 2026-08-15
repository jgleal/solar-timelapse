"""Closing sequence built from still photographs, cross-dissolved.

Stills usually come in landscape while the montage may be vertical, so a 9:16 crop uses the
full height of the original and only the horizontal position has to be decided. It is
centred on the Sun, which is what the eye looks for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Zoom applied to each photo so they are not static stamps. The direction alternates: one
# photo pushes in and the next pulls out, so during a dissolve one image grows while the
# other shrinks. That turns the transition into actual movement rather than a mix of
# opacities.
ZOOM = 1.08


@dataclass
class Timing:
    hold: float = 4.2         # seconds each photo stays on screen
    crossfade: float = 1.6    # overlap between one and the next
    first_extra: float = 2.6  # extra time for the first one, which arrives on a match cut

    def frames(self, n: int, fps: float) -> tuple[list[int], list[int], int, int]:
        """(durations, starts, crossfade, total) already in whole frames.

        This is the only place rounding happens. Computing the total separately elsewhere
        gave a different answer -- rounding does not commute with the product -- and the
        envelopes came out a different length than the sequence.
        """
        cross = int(round(self.crossfade * fps))
        holds = [int(round(self.hold * fps))] * n
        if n:
            holds[0] += int(round(self.first_extra * fps))

        starts, cursor = [], 0
        for h in holds:
            starts.append(cursor)
            cursor += h - cross
        total = starts[-1] + holds[-1] if n else 0
        return holds, starts, cross, total


def find_sun(img: np.ndarray) -> tuple[float, float, float]:
    """Position and radius of the Sun in the original photo, in pixels.

    Only the upper part is searched: the reflection on water is nearly as bright as the
    disc and, looking at the whole photo, it takes the maximum.
    """
    h, w = img.shape[:2]
    top = cv2.cvtColor(img[: int(h * 0.55)], cv2.COLOR_BGR2GRAY)
    mask = (cv2.GaussianBlur(top, (0, 0), 5) > 0.85 * float(top.max())).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return w / 2, h / 4, h / 20
    (x, y), radius = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
    return float(x), float(y), float(radius)


def place(img: np.ndarray, width: int, height: int, scale: float,
          sun: tuple[float, float], target: tuple[float, float]) -> np.ndarray:
    """Scale the photo and put its Sun at `target`. The only way framing is done.

    It always works on the full original, so the natural framing and the enlarged one used
    for the match cut come out of the same transform and can be interpolated seamlessly.
    """
    matrix = np.array([[scale, 0.0, target[0] - scale * sun[0]],
                       [0.0, scale, target[1] - scale * sun[1]]], np.float32)
    return cv2.warpAffine(img, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def natural_framing(img: np.ndarray, width: int, height: int
                    ) -> tuple[float, tuple[float, float], tuple[float, float]]:
    """(scale, sun, target) for the normal framing: crop to format, centred on the Sun."""
    h, w = img.shape[:2]
    ratio = width / height
    sx, sy, _ = find_sun(img)

    if w / h > ratio:
        crop_w = h * ratio
        scale = width / crop_w
        x0 = float(np.clip(sx - crop_w / 2, 0, w - crop_w))
        return scale, (sx, sy), ((sx - x0) * scale, sy * scale)

    crop_h = w / ratio
    scale = width / w
    y0 = (h - crop_h) / 2
    return scale, (sx, sy), (sx * scale, (sy - y0) * scale)


def frame_photo(img: np.ndarray, width: int, height: int) -> np.ndarray:
    return place(img, width, height, *natural_framing(img, width, height))


def zoomed(frame: np.ndarray, factor: float) -> np.ndarray:
    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, factor)
    return cv2.warpAffine(frame, matrix, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def select(paths: list[Path], count: int, names: list[str] | None = None) -> list[Path]:
    """Pick the photos: by name if given, otherwise spread evenly across the series.

    Hand-picking is usually worth it. In a burst most shots are nearly identical, and an
    even spread fills the sequence with repetitions.
    """
    if names:
        chosen = [p for key in names for p in paths if key in p.stem]
        if chosen:
            return chosen
    if count >= len(paths):
        return list(paths)
    idx = np.linspace(0, len(paths) - 1, count).round().astype(int)
    return [paths[i] for i in dict.fromkeys(idx)]


def _ease(t: float) -> float:
    """Starts still and brakes at the end; the initial stretch holds the match cut."""
    u = float(np.clip((t - 0.18) / 0.82, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def render_sequence(paths: list[Path], width: int, height: int, fps: float,
                    timing: Timing, out_dir: Path, start_index: int,
                    factors: list[float] | None = None,
                    reveal_radius: float = 0.0, blend_frames: int = 0) -> int:
    """Write the cross-dissolved sequence and return how many frames it produced.

    With `reveal_radius`, the first photo does not enter in its natural framing but with its
    Sun placed where the telescope's was and at the same size, opening out from there. It is
    the same Sun seen by two instruments, and the match makes that obvious.

    `blend_frames` mixes the first frames with whatever was already written at those
    positions, which is the tail of the timelapse.
    """
    originals = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    framings = [natural_framing(img, width, height) for img in originals]
    framed = [place(img, width, height, *f) for img, f in zip(originals, framings)]
    n = len(framed)

    holds, starts, cross, total = timing.frames(n, fps)

    for k in range(total):
        acc = np.zeros((height, width, 3), np.float32)
        weight_sum = 0.0
        for i in range(n):
            hold = holds[i]
            local = k - starts[i]
            if local < 0 or local >= hold:
                continue

            w = 1.0
            if i > 0 and local < cross:
                w = 0.5 - 0.5 * np.cos(np.pi * (local + 1) / (cross + 1))
            if i < n - 1 and local >= hold - cross:
                out = hold - 1 - local
                w = min(w, 0.5 - 0.5 * np.cos(np.pi * (out + 1) / (cross + 1)))
            if w <= 0.0:
                continue

            t = local / max(hold - 1, 1)
            if i == 0 and reveal_radius > 0.0:
                scale_nat, sun, target_nat = framings[0]
                scale_match = reveal_radius / max(find_sun(originals[0])[2], 1.0)
                e = _ease(t)
                scale = scale_match + (scale_nat - scale_match) * e
                target = (width / 2 + (target_nat[0] - width / 2) * e,
                          height / 2 + (target_nat[1] - height / 2) * e)
                layer = place(originals[0], width, height, scale, sun, target)
            else:
                zoom = 1.0 + (ZOOM - 1.0) * (t if i % 2 == 0 else 1.0 - t)
                layer = zoomed(framed[i], zoom)
            acc += layer.astype(np.float32) * w
            weight_sum += w

        if weight_sum > 0:
            acc /= weight_sum
        if factors:
            acc *= factors[k]

        target_path = out_dir / f"frame_{start_index + k:05d}.png"
        if k < blend_frames and target_path.exists():
            previous = cv2.imread(str(target_path), cv2.IMREAD_COLOR).astype(np.float32)
            mix = 0.5 - 0.5 * np.cos(np.pi * (k + 1) / (blend_frames + 1))
            acc = previous * (1.0 - mix) + acc * mix
        cv2.imwrite(str(target_path), np.clip(acc, 0, 255).astype(np.uint8),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])

    return total
