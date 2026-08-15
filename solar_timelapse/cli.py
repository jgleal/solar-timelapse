"""Stabilise a solar timelapse: extract, centre, screen, level and re-encode.

    python -m solar_timelapse.cli VIDEO [options]

Each stage saves its result to disk, so a second run reuses what is already done unless
--force is given.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import detect, grade, quality, render, track, video_io

ANALYSIS_SCALE = 0.25  # reduced scale for the temporal screening
RADIUS_SAMPLE = 60     # first frames used to measure the solar radius


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------- analysis

def analyse(video: Path, info: video_io.VideoInfo, raw_dir: Path, cache: Path, force: bool):
    """Extract the original PNGs and measure centre, area and levels on each frame."""
    if cache.exists() and not force:
        data = np.load(cache, allow_pickle=True)
        log(f"Reusing analysis from {cache.name}")
        return data["dets"].tolist(), data["levels"], data["small"], float(data["radius"])

    log(f"Extracting {info.n_frames} frames and analysing the solar disc...")
    raw_dir.mkdir(parents=True, exist_ok=True)

    sw, sh = int(info.width * ANALYSIS_SCALE), int(info.height * ANALYSIS_SCALE)
    small = np.zeros((info.n_frames, sh, sw), np.uint8)
    levels = np.zeros((info.n_frames, 3))
    dets: list[detect.Detection] = []

    radius = None
    warmup: list[np.ndarray] = []
    warmup_small: list[np.ndarray] = []
    started = time.time()

    def level_of(small_rgb: np.ndarray, det: detect.Detection) -> np.ndarray:
        if not det.found:
            return np.zeros(3)
        centre = (det.cx * ANALYSIS_SCALE, det.cy * ANALYSIS_SCALE)
        return grade.measure_levels(small_rgb, centre, radius * ANALYSIS_SCALE)

    for i, rgb in enumerate(video_io.iter_frames(video, info.width, info.height)):
        if i >= info.n_frames:
            break
        render.write_frame(raw_dir, i, rgb)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        small_rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        small[i] = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)

        if radius is None:
            # Levels are measured on the detected disc, so the first frames wait until the
            # radius is known.
            warmup.append(gray)
            warmup_small.append(small_rgb)
            if len(warmup) >= RADIUS_SAMPLE:
                radius = detect.estimate_radius(warmup)
                log(f"  solar radius: {radius:.1f} px (diameter {2 * radius:.0f} px)")
                dets = []
                for j, g in enumerate(warmup):
                    prior = (dets[-1].cx, dets[-1].cy) if dets and dets[-1].found else None
                    dets.append(detect.detect(g, radius, index=j, prior=prior))
                for j, srgb in enumerate(warmup_small):
                    levels[j] = level_of(srgb, dets[j])
                warmup, warmup_small = [], []
        else:
            prior = next(((d.cx, d.cy) for d in reversed(dets[-5:]) if d.found), None)
            det = detect.detect(gray, radius, index=i, prior=prior)
            dets.append(det)
            levels[i] = level_of(small_rgb, det)

        if (i + 1) % 100 == 0:
            log(f"  {i + 1}/{info.n_frames} frames "
                f"({(i + 1) / (time.time() - started):.0f}/s)")

    if radius is None:
        raise RuntimeError("Video too short to measure the solar radius.")

    n = len(dets)
    small, levels = small[:n], levels[:n]
    np.savez_compressed(cache, dets=np.array(dets, dtype=object),
                        levels=levels, small=small, radius=radius)
    log(f"  analysis finished in {time.time() - started:.0f} s")
    return dets, levels, small, radius


def screen(dets, levels, small, radius):
    """Run both screening passes.

    Returns (defective, unreferenced, centres, gains). Only defective frames get their
    pixels replaced; unreferenced ones keep their image and inherit the centring.
    """
    defective, unreferenced = quality.screen_detections(dets, radius)
    log(f"First pass: {len(defective)} broken images, "
        f"{len(unreferenced)} without a position reference")

    skip = {**defective, **unreferenced}
    centres, reliable = track.build(dets, skip, radius)
    gains = grade.compute_gains(levels, reliable)

    luma_gain = gains.mean(axis=1)
    size = small.shape[1]
    centred = np.zeros((len(small), size, size), np.uint8)
    for i, frame in enumerate(small):
        shifted = render.recentre(frame, centres[i, 0] * ANALYSIS_SCALE,
                                  centres[i, 1] * ANALYSIS_SCALE, size)
        centred[i] = np.clip(shifted.astype(np.float32) * luma_gain[i], 0, 255).astype(np.uint8)

    extra = quality.screen_novelty(centred, skip)
    if extra:
        log(f"Second pass: {len(extra)} more artefacts found by temporal novelty")
    defective.update(extra)

    skip = {**defective, **unreferenced}
    centres, reliable = track.build(dets, skip, radius)
    gains = grade.compute_gains(levels, reliable)
    return defective, unreferenced, centres, gains


# --------------------------------------------------------------------------- rendering

def render_frames(raw_dir: Path, out_dir: Path, centres, gains, defective,
                  width: int, height: int, radius: float = 0.0,
                  subtract_background: float = 0.0) -> dict[int, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(centres)
    started = time.time()

    for i in range(total):
        if i in defective:
            continue
        rgb = render.read_frame(raw_dir, i)
        if subtract_background > 0.0:
            background = render.estimate_background(rgb, centres[i, 0], centres[i, 1], radius)
            rgb = np.clip(rgb.astype(np.float32) - subtract_background * background,
                          0, 255).astype(np.uint8)
        centred = render.recentre(rgb, centres[i, 0], centres[i, 1], width, height)
        render.write_frame(out_dir, i, grade.apply_gain(centred, gains[i]))
        if (i + 1) % 100 == 0:
            log(f"  {i + 1}/{total} processed ({(i + 1) / (time.time() - started):.0f}/s)")

    if defective:
        log(f"Filling {len(defective)} broken images by interpolation...")
    return render.fill_rejected(out_dir, sorted(defective), total)


def write_report(path: Path, dets, centres, gains, defective, unreferenced, notes) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "cx_detected", "cy_detected", "confidence", "residual_px",
                         "area", "peak", "cx_used", "cy_used",
                         "gain_r", "gain_g", "gain_b", "broken", "unreferenced", "replacement"])
        for i, d in enumerate(dets):
            writer.writerow([
                i, f"{d.cx:.2f}", f"{d.cy:.2f}", f"{d.confidence:.4f}", f"{d.residual:.2f}",
                int(d.area), f"{d.peak:.1f}", f"{centres[i, 0]:.2f}", f"{centres[i, 1]:.2f}",
                *[f"{g:.3f}" for g in gains[i]],
                defective.get(i, ""), unreferenced.get(i, ""), notes.get(i, ""),
            ])


def contact_sheet(raw_dir: Path, indices: list[int], path: Path, cols: int = 6) -> None:
    """Contact sheet of the rejected frames, so they can be audited."""
    if not indices:
        return
    tile_w, tile_h = 216, 384
    rows = (len(indices) + cols - 1) // cols
    sheet = np.zeros((rows * tile_h, cols * tile_w, 3), np.uint8)
    for pos, idx in enumerate(indices):
        thumb = cv2.resize(render.read_frame(raw_dir, idx), (tile_w, tile_h),
                           interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, str(idx), (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        r, c = divmod(pos, cols)
        sheet[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = thumb
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def diagnostic_video(raw_dir: Path, dets, centres, defective, unreferenced, radius,
                     path: Path, fps: float, width: int, height: int) -> None:
    scale = 0.5
    w, h = int(width * scale), int(height * scale)
    with video_io.FrameWriter(path, w, h, fps) as writer:
        for i in range(len(dets)):
            rgb = cv2.resize(render.read_frame(raw_dir, i), (w, h),
                             interpolation=cv2.INTER_AREA)
            if i in defective:
                label, ok = f"{i}  BROKEN: {defective[i]}", False
            elif i in unreferenced:
                label, ok = f"{i}  inherited position: {unreferenced[i]}", False
            else:
                label, ok = str(i), True
            writer.write(render.draw_diagnostic(rgb, centres[i, 0] * scale,
                                                centres[i, 1] * scale, radius * scale,
                                                label, ok))


# -------------------------------------------------------------------------------- main

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Stabilise and clean a solar timelapse.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--size", default="1080",
                        help="output crop: '1080' (square) or '1080x1920' (vertical)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--work", type=Path, default=None, help="working directory")
    parser.add_argument("--crf", type=int, default=16, help="H.264 quality, lower is better")
    parser.add_argument("--fade-out", type=int, default=0, metavar="N",
                        help="fade to black over the last N frames")
    parser.add_argument("--subtract-background", type=float, default=0.0, metavar="STRENGTH",
                        help="subtract the camera-fixed veil and vignetting (0 to 1). "
                             "Removes the sliding background, and the sunset glow with it")
    parser.add_argument("--diagnostic", action="store_true",
                        help="render a video with the fitted circle drawn on top")
    parser.add_argument("--force", action="store_true", help="redo the analysis")
    args = parser.parse_args(argv)

    if not args.video.exists():
        log(f"No such video: {args.video}")
        return 1

    if "x" in str(args.size).lower():
        out_w, out_h = (int(v) for v in str(args.size).lower().split("x"))
    else:
        out_w = out_h = int(args.size)

    work = args.work or args.video.parent
    raw_dir, out_dir = work / "frames/raw", work / "out"
    proc_dir = work / ("frames/processed-nobg" if args.subtract_background > 0
                       else "frames/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    final = args.out or out_dir / f"{args.video.stem}-stabilised.mp4"

    info = video_io.probe(args.video)
    log(f"{args.video.name}: {info.width}x{info.height}, {info.n_frames} frames, "
        f"{info.fps:.2f} fps")

    dets, levels, small, radius = analyse(args.video, info, raw_dir,
                                          out_dir / "analysis.npz", args.force)
    defective, unreferenced, centres, gains = screen(dets, levels, small, radius)

    share = len(defective) / len(dets)
    log(f"Replaced images: {len(defective)} of {len(dets)} ({share:.1%}). "
        f"Position inherited on {len(unreferenced)} more, keeping their image.")
    if share > 0.20:
        log("  WARNING: more than 20% replaced. Check out/rejects.png before trusting this.")

    notes = render_frames(raw_dir, proc_dir, centres, gains, defective, out_w, out_h,
                          radius=radius, subtract_background=args.subtract_background)

    log(f"Encoding {final.name}...")
    video_io.encode_from_pngs(str(proc_dir / "frame_%05d.png"), final, info.fps, args.crf,
                              fade_out=args.fade_out, n_frames=len(dets))

    write_report(out_dir / "report.csv", dets, centres, gains, defective, unreferenced, notes)
    contact_sheet(raw_dir, sorted(defective), out_dir / "rejects.png")

    if args.diagnostic:
        log("Rendering diagnostic video...")
        diagnostic_video(raw_dir, dets, centres, defective, unreferenced, radius,
                         out_dir / "diagnostic.mp4", info.fps, info.width, info.height)

    log(f"\nDone. Drift corrected: {np.ptp(centres[:, 0]):.0f} px in X, "
        f"{np.ptp(centres[:, 1]):.0f} px in Y")
    log(f"  final video   {final}")
    log(f"  originals     {raw_dir}/ ({len(dets)} PNG at {info.width}x{info.height})")
    log(f"  processed     {proc_dir}/ ({len(dets)} PNG at {out_w}x{out_h})")
    log(f"  report        {out_dir / 'report.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
