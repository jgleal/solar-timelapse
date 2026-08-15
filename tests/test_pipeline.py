"""Trajectory, screening, levelling, recentring and photo timing."""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar_timelapse import grade, photos, quality, render, track  # noqa: E402
from solar_timelapse.detect import Detection  # noqa: E402


def make_dets(n=60, cx=540.0, cy=960.0, drift=0.2):
    return [
        Detection(index=i, cx=cx + drift * i, cy=cy - drift * i,
                  confidence=0.9, residual=1.0, area=5000.0, peak=120.0)
        for i in range(n)
    ]


# --------------------------------------------------------------------------- trajectory

def test_track_follows_the_measurements():
    dets = make_dets()
    centres, reliable = track.build(dets, {})
    assert reliable.all()
    assert np.allclose(centres[:, 0], [d.cx for d in dets], atol=1e-6)


def test_track_does_not_smooth_the_trajectory():
    """Smoothing looks like a good idea and makes things worse.

    The frame-to-frame wobble is real mount motion, and averaging it stops compensating
    for it.
    """
    dets = make_dets(n=80, drift=0.0)
    for i, d in enumerate(dets):
        d.cx += 6.0 * (-1) ** i
    centres, _ = track.build(dets, {}, radius=400.0)
    assert np.allclose(centres[2:78, 0], [d.cx for d in dets[2:78]], atol=1e-6)


def test_track_interpolates_gaps():
    dets = make_dets()
    centres, reliable = track.build(dets, {20: "black", 21: "black", 22: "black"})
    assert not reliable[20:23].any()
    for i in (20, 21, 22):
        assert abs(centres[i, 0] - (540.0 + 0.2 * i)) < 1e-6


def test_track_holds_at_edges():
    """With no neighbour on one side, no slope is extrapolated."""
    dets = make_dets()
    centres, _ = track.build(dets, {57: "x", 58: "x", 59: "x"})
    assert np.allclose(centres[57:60, 0], centres[56, 0])


def test_track_allows_real_mount_jumps():
    dets = make_dets()
    dets[30].cx += 75.0
    dets[30].confidence = 1.8 * dets[29].confidence
    centres, reliable = track.build(dets, {}, radius=400.0)
    assert reliable[30], "a real mount jump was overridden"
    assert abs(centres[30, 0] - dets[30].cx) < 1e-6


def test_track_rejects_moderate_drift_with_poor_fit():
    dets = make_dets()
    dets[30].cx += 35.0
    dets[30].confidence = 0.6 * dets[29].confidence
    centres, reliable = track.build(dets, {}, radius=400.0)
    assert not reliable[30]
    assert abs(centres[30, 0] - (540.0 + 0.2 * 30)) < 1.0


def test_track_survives_bistable_detector():
    """When the fit alternates between two solutions, the weak ones are dropped."""
    dets = make_dets(n=80)
    for i in range(40, 60, 2):
        dets[i].cx += 50.0
        dets[i].confidence = 0.6 * dets[i - 1].confidence
    centres, reliable = track.build(dets, {}, radius=400.0)
    assert not [i for i in range(40, 60, 2) if reliable[i]]
    for i in range(40, 60, 2):
        assert abs(centres[i, 0] - (540.0 + 0.2 * i)) < 1.0


def test_track_rejects_gross_misfit():
    dets = make_dets()
    dets[30].cx += 600.0
    centres, reliable = track.build(dets, {}, radius=400.0)
    assert not reliable[30]
    assert abs(centres[30, 0] - (540.0 + 0.2 * 30)) < 1.0


def test_track_needs_enough_detections():
    try:
        track.build([Detection(index=i) for i in range(30)], {})
    except RuntimeError:
        return
    raise AssertionError("should have failed with no reliable detections")


# ---------------------------------------------------------------------------- screening

def test_screen_flags_black_frame():
    dets = make_dets()
    dets[10].peak = 1.0
    defective, _ = quality.screen_detections(dets)
    assert defective.get(10) == "black"


def test_screen_flags_area_drop():
    dets = make_dets()
    dets[25].area = 1200.0
    defective, _ = quality.screen_detections(dets)
    assert 25 in defective and "occlusion" in defective[25]


def test_screen_ignores_area_growth():
    """A growing area is not an occlusion: nothing in the way adds light to the disc."""
    dets = make_dets()
    dets[25].area = 9000.0
    defective, _ = quality.screen_detections(dets)
    assert 25 not in defective


def test_screen_keeps_smooth_progression():
    dets = make_dets()
    for i, d in enumerate(dets):
        d.area = 5000.0 - 30.0 * i
    assert quality.screen_detections(dets) == ({}, {})


def test_low_confidence_is_not_a_defect():
    """The sunset tail keeps its image: it only loses the position reference."""
    dets = make_dets()
    for i in range(50, 60):
        dets[i].confidence = 0.005
    defective, unreferenced = quality.screen_detections(dets)
    assert defective == {}
    assert set(unreferenced) == set(range(50, 60))


def test_novelty_catches_odd_frame_only():
    rng = np.random.default_rng(0)
    frames = np.tile(np.linspace(0, 200, 64 * 64).reshape(64, 64), (40, 1, 1))
    frames += rng.normal(0, 1.0, frames.shape)
    frames[17] = rng.normal(120, 60, (64, 64))
    flagged = quality.screen_novelty(np.clip(frames, 0, 255).astype(np.uint8), {})
    assert set(flagged) == {17}, f"expected {{17}}, got {set(flagged)}"


def test_novelty_needs_local_excess():
    """In a fast-changing phase, high novelty across the board is not an artefact."""
    rng = np.random.default_rng(1)
    frames = np.zeros((60, 64, 64), np.float32)
    for i in range(60):
        frames[i, :, : 10 + i] = 200.0
        frames[i] += rng.normal(0, 2.0, (64, 64))
    assert quality.screen_novelty(np.clip(frames, 0, 255).astype(np.uint8), {}) == {}


# ---------------------------------------------------------------------------- levelling

def test_levels_see_full_exposure_swing():
    """The measurement must follow real brightness, not normalise itself away."""
    import cv2  # noqa: F401  (kept for parity with the pipeline's imports)

    R = 60.0
    yy, xx = np.mgrid[0:200, 0:200]
    disc = np.hypot(xx - 100, yy - 100) < R
    measured = []
    for exposure in (1.0, 0.5):
        img = np.zeros((200, 200, 3), np.float32)
        # limb darkening, clipped at 255 the way a camera does
        brightness = 300.0 * exposure * (1.0 - 0.3 * (np.hypot(xx - 100, yy - 100) / R) ** 2)
        for c in range(3):
            img[..., c] = np.where(disc, brightness, 0.0)
        measured.append(grade.measure_levels(np.clip(img, 0, 255).astype(np.uint8),
                                             (100.0, 100.0), R)[0])
    ratio = measured[0] / measured[1]
    assert ratio > 1.6, f"only detected a {ratio:.2f}x change when halving exposure"


def test_levels_ignore_lunar_shadow():
    R = 60.0
    yy, xx = np.mgrid[0:200, 0:200]
    disc = np.hypot(xx - 100, yy - 100) < R
    full = np.zeros((200, 200, 3), np.uint8)
    full[disc] = 200
    bitten = full.copy()
    bitten[np.hypot(xx - 145, yy - 100) < R] = 0
    a = grade.measure_levels(full, (100.0, 100.0), R)[0]
    b = grade.measure_levels(bitten, (100.0, 100.0), R)[0]
    assert abs(a - b) < 5.0, f"the shadow changed the level: {a:.1f} vs {b:.1f}"


def test_gains_flatten_exposure_jumps():
    n = 120
    levels = np.tile(np.array([100.0, 90.0, 80.0]), (n, 1))
    levels[40] *= 1.8
    levels[70] *= 0.5
    corrected = levels * grade.compute_gains(levels, np.ones(n, bool))
    assert abs(corrected[40, 0] - 100.0) < 1.0
    assert abs(corrected[70, 0] - 100.0) < 1.0


def test_gains_respect_slow_trend():
    n = 200
    ramp = np.linspace(150.0, 40.0, n)
    levels = np.column_stack([ramp, ramp * 0.9, ramp * 0.7])
    corrected = (levels * grade.compute_gains(levels, np.ones(n, bool)))[:, 0]
    assert corrected[0] > 2.5 * corrected[-1], "the sunset trend was flattened"


def test_gains_ignore_rejected_frames():
    n = 100
    levels = np.tile(np.array([100.0, 90.0, 80.0]), (n, 1))
    levels[50] = 2.0
    reliable = np.ones(n, bool)
    reliable[50] = False
    assert np.allclose(grade.compute_gains(levels, reliable)[:40], 1.0, atol=0.02)


# --------------------------------------------------------------------------- recentring

def test_recentre_puts_target_at_centre():
    img = np.zeros((400, 300, 3), np.uint8)
    img[120:130, 60:70] = 255
    out = render.recentre(img, 65.0, 125.0, 200)
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert abs(xs.mean() - 100) < 1.0 and abs(ys.mean() - 100) < 1.0


def test_recentre_extends_edge_instead_of_black():
    img = np.full((400, 300, 3), 200, np.uint8)
    out = render.recentre(img, 10.0, 10.0, 200)
    assert out[0, 0].sum() > 0, "the fill should not be black"
    assert abs(int(out[0, 0, 0]) - 200) <= 1


def test_fill_rejected_blends_neighbours():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i in (0, 1, 3, 4):
            render.write_frame(d, i, np.full((32, 32, 3), 0 if i < 2 else 200, np.uint8))
        notes = render.fill_rejected(d, [2], 5)
        value = render.read_frame(d, 2)[0, 0, 0]
        assert 90 < value < 110, f"the blend should land halfway, got {value}"
        assert "1/3" in notes[2]


def test_fill_rejected_copies_at_edge():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i in (1, 2):
            render.write_frame(d, i, np.full((32, 32, 3), 150, np.uint8))
        notes = render.fill_rejected(d, [0], 3)
        assert render.read_frame(d, 0)[0, 0, 0] == 150
        assert "copy" in notes[0]


# ------------------------------------------------------------------------- photo timing

def test_photo_frame_count_is_consistent():
    """Rounding happens in one place only, or envelopes and sequence disagree."""
    timing = photos.Timing()
    for fps in (24.0, 25.0, 29.97, 30.0, 60.0):
        holds, starts, cross, total = timing.frames(7, fps)
        assert total == starts[-1] + holds[-1]
        assert holds[0] > holds[1], "the first photo should last longer"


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
