"""Limb detector validated against synthetic images with a known centre."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar_timelapse import detect  # noqa: E402

H, W = 480, 270
R = 100.0


def synth(cx, cy, moon=None, level=200, blur=2.0, size=(H, W)):
    """Solar disc at (cx, cy); if `moon` is (mx, my, mr) the Moon is subtracted."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w), np.float32)
    img[np.hypot(xx - cx, yy - cy) <= R] = level
    if moon is not None:
        mx, my, mr = moon
        img[np.hypot(xx - mx, yy - my) <= mr] = 0.0
    return np.clip(cv2.GaussianBlur(img, (0, 0), blur), 0, 255).astype(np.uint8)


def brightness_centroid(gray):
    mask, _ = detect.lit_mask(gray)
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def check(gray, cx, cy, tol=2.0):
    det = detect.detect(gray, R)
    assert det.found, "disc not detected"
    err = np.hypot(det.cx - cx, det.cy - cy)
    assert err < tol, f"error of {err:.2f} px (tolerance {tol})"
    return det, err


def test_full_disk():
    check(synth(135, 240), 135, 240)


def test_off_centre_disk():
    check(synth(90, 180), 90, 180)


def test_partial_eclipse():
    check(synth(135, 240, moon=(255, 240, 105)), 135, 240)


def test_thin_crescent_beats_centroid():
    """The case that justifies the whole approach."""
    cx, cy = 135.0, 240.0
    gray = synth(cx, cy, moon=(cx + 88, cy, 105))
    det, err = check(gray, cx, cy, tol=3.0)

    ccx, ccy = brightness_centroid(gray)
    centroid_err = np.hypot(ccx - cx, ccy - cy)
    assert centroid_err > 8 * err, (
        f"the centroid should fail far worse: limb {err:.2f} px, centroid {centroid_err:.2f} px")
    print(f"    limb {err:.2f} px  vs  centroid {centroid_err:.2f} px")


def test_equal_radius_moon_across_the_disk():
    """The one that really bites: a Moon with the SAME radius as the Sun.

    In an eclipse the apparent radii are almost equal -- that is why eclipses can be total --
    so the lunar limb is another arc of radius R and part of it always falls at distance ~R
    from the Sun's centre. Filtering inliers by distance alone lets those points in and
    biases the fit. The whole eclipse is walked to check that does not happen.
    """
    cx, cy = 135.0, 240.0
    worst = 0.0
    for dx in range(-190, 191, 20):
        gray = synth(cx, cy, moon=(cx + dx, cy - 0.25 * dx, R))
        det = detect.detect(gray, R)
        assert det.found, f"not detected with the Moon at dx={dx}"
        err = np.hypot(det.cx - cx, det.cy - cy)
        worst = max(worst, err)
        assert err < 2.5, f"error of {err:.2f} px with the Moon at dx={dx}"
    print(f"    worst error across the whole eclipse: {worst:.2f} px")


def test_moon_limb_points_are_rejected():
    """Check explicitly that lunar limb points stay out of the fit."""
    cx, cy = 135.0, 240.0
    gray = synth(cx, cy, moon=(cx + 70, cy, R))
    mask, _ = detect.lit_mask(gray)
    contour = detect.largest_contour(mask)
    normals = detect.limb_normals(gray, contour)
    delta = contour - np.array([cx, cy])
    d = np.hypot(delta[:, 0], delta[:, 1])
    towards = -delta / np.maximum(d, 1e-6)[:, None]
    aligned = (normals * towards).sum(axis=1)

    near_R = np.abs(d - R) < 4.0          # these would pass the distance filter
    solar = near_R & (aligned > detect.NORMAL_ALIGNMENT)
    intruders = near_R & (aligned <= detect.NORMAL_ALIGNMENT)
    assert solar.sum() > 100, "too many solar limb points discarded"
    assert intruders.sum() > 0, "the fixture does not produce lunar limb intruders"
    print(f"    at distance ~R: {solar.sum()} solar kept, {intruders.sum()} lunar rejected")


def test_prior_does_not_hijack_a_solid_detection():
    gray = synth(135.0, 240.0, moon=(195.0, 260.0, R))
    det = detect.detect(gray, R, prior=(135.0, 540.0))
    assert np.hypot(det.cx - 135.0, det.cy - 240.0) < 2.5


def test_prior_does_not_block_a_real_jump():
    det = detect.detect(synth(90.0, 180.0), R, prior=(200.0, 400.0))
    assert np.hypot(det.cx - 90.0, det.cy - 180.0) < 2.5


def test_disk_partly_outside_frame():
    check(synth(-30, 240), -30, 240, tol=3.0)


def test_dim_frame():
    """Sunset tail: same disc with a 20x lower exposure."""
    check(synth(135, 240, level=12, blur=3.0), 135, 240, tol=3.0)


def test_black_frame_not_found():
    assert not detect.detect(np.zeros((H, W), np.uint8), R).found


def test_radius_estimation():
    grays = [synth(135, 240, moon=(255 + i, 240, 105)) for i in range(6)]
    est = detect.estimate_radius(grays)
    assert abs(est - R) < 3.0, f"estimated radius {est:.1f}, expected {R}"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok   {name}")
            except AssertionError as exc:
                failures += 1
                print(f"  FAIL {name}: {exc}")
    print(f"\n{'all good' if not failures else f'{failures} failures'}")
    sys.exit(1 if failures else 0)
