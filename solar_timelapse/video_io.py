"""Video reading and writing through ffmpeg pipes.

Isolates all ffmpeg dealings so the rest of the package only ever sees numpy arrays. The
binary comes from imageio-ffmpeg, so no system ffmpeg is required.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    n_frames: int


def probe(path: str | Path) -> VideoInfo:
    out = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path), "-map", "0:v:0", "-c", "copy",
         "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr

    m = re.search(r"(\d{2,5})x(\d{2,5})", out)
    if not m:
        raise RuntimeError(f"Could not read dimensions from {path}")
    width, height = int(m.group(1)), int(m.group(2))

    m = re.search(r"([\d.]+) fps", out)
    fps = float(m.group(1)) if m else 30.0

    frames = re.findall(r"frame=\s*(\d+)", out)
    if not frames:
        raise RuntimeError(f"Could not count frames in {path}")

    return VideoInfo(width, height, fps, int(frames[-1]))


def iter_frames(path: str | Path, width: int, height: int, scale: float = 1.0,
                gray: bool = False) -> Iterator[np.ndarray]:
    """Decode the video and yield frames one at a time."""
    w, h = int(round(width * scale)), int(round(height * scale))
    pix_fmt = "gray" if gray else "rgb24"
    depth = 1 if gray else 3

    cmd = [FFMPEG, "-v", "error", "-i", str(path)]
    if scale != 1.0:
        cmd += ["-vf", f"scale={w}:{h}"]
    cmd += ["-pix_fmt", pix_fmt, "-f", "rawvideo", "-"]

    nbytes = w * h * depth
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=nbytes * 8)
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape((h, w) if gray else (h, w, depth))
    finally:
        proc.stdout.close()
        proc.wait()


def encode_from_pngs(pattern: str, out_path: str | Path, fps: float, crf: int = 16,
                     fade_out: int = 0, n_frames: int = 0) -> None:
    """Build a video from a numbered PNG sequence.

    `fade_out` is a fade to black, applied at encode time rather than baked into the PNGs:
    the PNGs are the data and are better left clean for reprocessing.
    """
    cmd = [FFMPEG, "-v", "error", "-y", "-framerate", f"{fps}", "-i", pattern]
    if fade_out > 0 and n_frames > fade_out:
        start = (n_frames - fade_out) / fps
        cmd += ["-vf", f"fade=t=out:st={start:.3f}:d={fade_out / fps:.3f}"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True)


def embed_cover(video: str | Path, image: str | Path, out_path: str | Path) -> None:
    """Embed an image as MP4 cover art, without re-encoding the video.

    It goes in as a second video track flagged `attached_pic`, the convention read by VLC,
    Finder, Telegram or Plex. WhatsApp does NOT use it: it builds its own preview from the
    first frames, and the only fix there is opening the video on a still image, which ruins
    the entrance.
    """
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-i", str(video), "-i", str(image),
         "-map", "0", "-map", "1", "-c", "copy", "-c:v:1", "mjpeg",
         "-disposition:v:1", "attached_pic", "-movflags", "+faststart", str(out_path)],
        check=True,
    )


class FrameWriter:
    """Write RGB frames straight into an H.264 video."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float, crf: int = 18):
        self.proc = subprocess.Popen(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()

    def __enter__(self) -> "FrameWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
