"""Final montage: opening card, timelapse, still photos, phase mosaic, credits and music.

    python -m solar_timelapse.montage --frames frames/processed --audio track.mp3

The sequence is assembled in a working directory using HARD LINKS to the already processed
PNGs, so barely any image data is duplicated: only frames inside a fade or carrying the
clock need a copy of their own.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import mosaic as mosaic_mod
from . import photos as photo_mod
from . import titles, video_io


@dataclass
class Layout:
    """Segment durations, in seconds."""
    opening: float = 6.0
    closing: float = 6.0
    fade_in: float = 1.2
    card_out: float = 1.0
    timelapse_in: float = 1.2
    timelapse_out: float = 3.0
    photos_in: float = 1.5
    photos_out: float = 1.5
    reveal: float = 3.0            # timelapse -> first photo match cut overlap
    mosaic: float = 11.0
    mosaic_in: float = 1.2
    mosaic_out: float = 0.0        # does not fade on its own: it dissolves into the credits
    credits_in: float = 1.2
    credits_out: float = 1.8
    credits_overlap: float = 2.6
    credits_decay: float = 3.0     # how fast the mosaic gives way when the text arrives


@dataclass
class Clock:
    """Real capture time, overlaid during the timelapse."""
    start: str = "00:00:00"
    seconds_per_frame: float = 5.0
    size_ratio: float = 0.030
    intensity: float = 0.62

    def label(self, k: int) -> str:
        h, m, s = (int(v) for v in self.start.split(":"))
        total = int(h * 3600 + m * 60 + s + self.seconds_per_frame * k)
        return f"{total // 3600 % 24:02d}:{total // 60 % 60:02d}"


def envelope(k: int, n: int, fade_in: int, fade_out: int) -> float:
    """Brightness multiplier inside a segment: in from black, out to black.

    The ramp is cosine rather than linear, so it starts and ends without a corner.
    """
    factor = 1.0
    if fade_in > 0 and k < fade_in:
        factor *= 0.5 - 0.5 * np.cos(np.pi * (k + 1) / (fade_in + 1))
    remaining = n - 1 - k
    if fade_out > 0 and remaining < fade_out:
        factor *= 0.5 - 0.5 * np.cos(np.pi * (remaining + 1) / (fade_out + 1))
    return float(factor)


def clock_alpha(k: int, n: int, fps: float, layout: Layout) -> float:
    """Clock opacity: only while the timelapse is at full brightness."""
    first = int(round((layout.timelapse_in + 0.6) * fps))
    last = n - int(round((layout.timelapse_out + 0.3) * fps))
    if k < first or k > last:
        return 0.0
    ramp_in, ramp_out = int(round(0.7 * fps)), int(round(1.0 * fps))
    return float(np.clip(min((k - first) / max(ramp_in, 1),
                             (last - k) / max(ramp_out, 1)), 0.0, 1.0))


def _envelope_list(n: int, fade_in: float, fade_out: float, fps: float) -> list[float]:
    return [envelope(k, n, int(round(fade_in * fps)), int(round(fade_out * fps)))
            for k in range(n)]


def build_sequence(processed: Path, work: Path, opening_card: titles.Card,
                   closing_card: titles.Card, layout: Layout, fps: float,
                   width: int, height: int, n_frames: int, zoom: float,
                   clock: Clock | None = None,
                   photo_paths: list[Path] | None = None,
                   photo_timing: photo_mod.Timing | None = None,
                   reveal_radius: float = 0.0,
                   mosaic_radius: float = 0.0) -> dict:
    """Assemble the whole sequence and report how many frames each segment takes.

    Fades are applied HERE, on the frames, and not as an ffmpeg filter: filters chain, and a
    `fade=t=out` leaves the entire rest of the stream black, so chaining several in/out
    pairs blacks out the whole montage from the first fade-out onwards.
    """
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    n_open = int(round(layout.opening * fps))
    n_close = int(round(layout.closing * fps))
    in_frames = int(round(layout.timelapse_in * fps))
    out_frames = 0 if reveal_radius > 0 else int(round(layout.timelapse_out * fps))
    overlap = int(round(layout.reveal * fps)) if reveal_radius > 0 else 0

    titles.write_sequence(opening_card, width, height, n_open, work, 0, zoom_to=zoom,
                          factors=_envelope_list(n_open, layout.fade_in, layout.card_out, fps))

    # Clock overlays are cached per label: the time only changes every few frames.
    overlays: dict[str, np.ndarray] = {}

    for k in range(n_frames):
        src = processed / f"frame_{k:05d}.png"
        dst = work / f"frame_{n_open + k:05d}.png"
        factor = envelope(k, n_frames, in_frames, out_frames)
        alpha = clock_alpha(k, n_frames, fps, layout) if clock else 0.0

        if factor > 0.999 and alpha <= 0.0:
            os.link(src, dst)
            continue

        img = cv2.imread(str(src), cv2.IMREAD_COLOR).astype(np.float32) * factor
        if alpha > 0.0:
            label = clock.label(k)
            if label not in overlays:
                overlays[label] = titles.render_clock(
                    label, img.shape[1], img.shape[0],
                    int(min(width, height) * clock.size_ratio))[:, :, ::-1].copy()
            img += overlays[label] * (alpha * clock.intensity * factor)
        cv2.imwrite(str(dst), np.clip(img, 0, 255).astype(np.uint8),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])

    cursor = n_open + n_frames
    n_photos = 0
    if photo_paths:
        timing = photo_timing or photo_mod.Timing()
        *_, expected = timing.frames(len(photo_paths), fps)
        entry = 0.0 if reveal_radius > 0 else layout.photos_in
        start = cursor - overlap
        n_photos = photo_mod.render_sequence(
            photo_paths, width, height, fps, timing, work, start,
            factors=_envelope_list(expected, entry, layout.photos_out, fps),
            reveal_radius=reveal_radius, blend_frames=overlap)
        cursor = start + n_photos

    n_mosaic = 0
    if mosaic_radius > 0:
        n_mosaic = int(round(layout.mosaic * fps))
        phases = mosaic_mod.prepare(processed, mosaic_mod.default_indices(n_frames),
                                    width, height, mosaic_radius)
        factors = _envelope_list(n_mosaic, layout.mosaic_in, layout.mosaic_out, fps)
        for k in range(n_mosaic):
            frame = mosaic_mod.render(phases, width, height,
                                      mosaic_mod.build_alphas(k, n_mosaic, len(phases)))
            frame = titles.zoom(frame, 1.0 + 0.04 * k / max(n_mosaic - 1, 1))
            frame = np.clip(frame.astype(np.float32) * factors[k], 0, 255).astype(np.uint8)
            cv2.imwrite(str(work / f"frame_{cursor + k:05d}.png"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cursor += n_mosaic

    blend = int(round(layout.credits_overlap * fps)) if n_mosaic else 0
    start = cursor - blend
    titles.write_sequence(
        closing_card, width, height, n_close, work, start, zoom_to=zoom,
        factors=_envelope_list(n_close, 0.0 if blend else layout.credits_in,
                               layout.credits_out, fps),
        blend_frames=blend, blend_decay=layout.credits_decay)
    cursor = start + n_close

    return {"opening": n_open, "timelapse": n_frames, "photos": n_photos,
            "credits": n_close, "mosaic": n_mosaic, "total": cursor}


def encode(work: Path, audio: Path | None, audio_end: float, duration: float,
           out_path: Path, fps: float, crf: int,
           audio_fade_in: float, audio_fade_out: float) -> None:
    """Encode the sequence with the music trimmed to fit."""
    cmd = [video_io.FFMPEG, "-v", "error", "-y",
           "-framerate", f"{fps}", "-i", str(work / "frame_%05d.png")]
    if audio:
        start = max(0.0, audio_end - duration)
        cmd += ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(audio),
                "-af", (f"afade=t=in:st=0:d={audio_fade_in:.2f},"
                        f"afade=t=out:st={max(0.0, duration - audio_fade_out):.2f}:"
                        f"d={audio_fade_out:.2f}"),
                "-c:a", "aac", "-b:a", "256k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True)


def _audio_duration(path: Path) -> float | None:
    out = subprocess.run([video_io.FFMPEG, "-hide_banner", "-i", str(path)],
                         capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _clock_str(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Assemble a stabilised timelapse with cards, photos and music.")
    parser.add_argument("--frames", type=Path, default=Path("frames/processed"))
    parser.add_argument("--audio", type=Path, default=None)
    parser.add_argument("--audio-end", type=float, default=None, metavar="SECONDS",
                        help="point in the track where the music should end. Aligning the "
                             "END means the only splice is at the start, hidden by the "
                             "opening fade, and the finish resolves on its own")
    parser.add_argument("--photos", type=Path, default=None, help="folder of still photos")
    parser.add_argument("--photos-list", default="",
                        help="photos chosen by name, comma separated; empty spreads them")
    parser.add_argument("--n-photos", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("out/montage.mp4"))
    parser.add_argument("--size", default="1080x1920")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--crf", type=int, default=17)
    parser.add_argument("--zoom", type=float, default=1.05, help="slow push-in on the cards")
    parser.add_argument("--radius", type=float, default=398.1, help="solar radius in px")
    parser.add_argument("--date", default="")
    parser.add_argument("--headline", default="SOLAR ECLIPSE")
    parser.add_argument("--magnitude", default="")
    parser.add_argument("--place", default="")
    parser.add_argument("--author", default="")
    parser.add_argument("--gear", default="")
    parser.add_argument("--detail", default="")
    parser.add_argument("--clock", action="store_true",
                        help="overlay the real capture time during the timelapse")
    parser.add_argument("--clock-start", default="00:00:00")
    parser.add_argument("--seconds-per-frame", type=float, default=5.0)
    parser.add_argument("--match-cut", action="store_true",
                        help="the first photo enters with its Sun where the telescope's was")
    parser.add_argument("--mosaic", action="store_true",
                        help="close with the phase poster, assembling one phase at a time")
    parser.add_argument("--cover", type=Path, default=None,
                        help="image embedded as MP4 cover art")
    args = parser.parse_args(argv)

    width, height = ((int(v) for v in str(args.size).lower().split("x"))
                     if "x" in str(args.size).lower()
                     else (int(args.size), int(args.size)))

    n_frames = len(sorted(args.frames.glob("frame_*.png")))
    if not n_frames:
        print(f"No processed frames in {args.frames}")
        return 1

    photo_paths: list[Path] = []
    if args.photos and args.photos.exists():
        every = sorted(p for p in args.photos.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"})
        names = [n.strip() for n in args.photos_list.split(",") if n.strip()]
        photo_paths = photo_mod.select(every, args.n_photos, names)

    opening = titles.opening(args.date, args.headline, args.magnitude, args.place)
    closing = titles.closing(args.author, args.gear, args.detail)
    layout = Layout()
    clock = Clock(args.clock_start, args.seconds_per_frame) if args.clock else None

    work = args.out.parent / f".montage-{args.out.stem}"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    marks = build_sequence(args.frames, work, opening, closing, layout, args.fps,
                           width, height, n_frames, args.zoom, clock=clock,
                           photo_paths=photo_paths,
                           reveal_radius=args.radius if args.match_cut else 0.0,
                           mosaic_radius=args.radius if args.mosaic else 0.0)
    duration = marks["total"] / args.fps

    segments = " + ".join(f"{k} {marks[k] / args.fps:.1f}s" for k in
                          ("opening", "timelapse", "photos", "mosaic", "credits") if marks[k])
    print(f"{duration:.1f} s at {args.fps:.0f} fps, {width}x{height}  [{segments}]")

    audio_end = args.audio_end
    if args.audio and audio_end is None:
        audio_end = _audio_duration(args.audio) or duration
    if args.audio:
        print(f"  music: from {_clock_str(max(0.0, audio_end - duration))} "
              f"to {_clock_str(audio_end)} of the track")

    encode(work, args.audio, audio_end or 0.0, duration, args.out, args.fps, args.crf,
           audio_fade_in=2.5, audio_fade_out=0.4)
    shutil.rmtree(work)

    if args.cover and args.cover.exists():
        temp = args.out.with_suffix(".cover.mp4")
        video_io.embed_cover(args.out, args.cover, temp)
        temp.replace(args.out)
        print(f"  cover embedded: {args.cover.name}")

    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
