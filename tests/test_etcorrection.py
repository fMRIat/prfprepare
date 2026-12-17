"""Eyetracker correction and the choice of stimulus file per run.

    python -m unittest discover tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import gaze as gz  # noqa: E402
from link_stimuli import write_events  # noqa: E402
from stim_as_nii import ApertureWriter  # noqa: E402
from stim_loader import resolve_stim_source  # noqa: E402

N, DEG = 201, 10.0  # image pixels and degrees, both across the whole image
PPD = N / DEG
TR, FPS, NTR = 1.0, 8, 20
T = np.arange(0, NTR, 0.002)  # 500 Hz


PLAIN = {"detrend": None, "min_movement": 0}


class Quiet:
    def __init__(self):
        self.warnings = []

    def info(self, *a):
        pass

    debug = error = info

    def warn(self, msg, *a):
        self.warnings.append(msg)


def dot_image(x_deg, y_deg):
    """A 3 pixel dot at (x right, y up) degrees, as shown: row 0 at the top."""
    im = np.full((N, N), 128, np.uint8)
    r, c = round(N // 2 - y_deg * PPD), round(N // 2 + x_deg * PPD)
    im[r - 1 : r + 2, c - 1 : c + 2] = 255
    return im


def centres(nii, flip_ud=False, flip_lr=False):
    """Position of the dot per frame in degrees (x right, y up)."""
    a = np.asarray(nib.load(str(nii)).dataobj)[:, :, 0]
    half = a.shape[0] // 2
    out = []
    for i in range(a.shape[-1]):
        r, c = (v.mean() for v in np.nonzero(a[..., i]))
        y = (r - half) if flip_ud else (half - r)
        x = (half - c) if flip_lr else (c - half)
        out.append((x / PPD, y / PPD))
    return np.array(out)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bids = self.root / "BIDS"
        (self.bids / "sourcedata" / "stimuli").mkdir(parents=True)
        self.et_dir = self.bids / "sourcedata" / "etdata" / "sub-01" / "ses-01"
        self.et_dir.mkdir(parents=True)
        self.log = Quiet()

    def stimulus(self, dot=(1.0, 2.0), name="task-bar_stim.h5", **params):
        with h5py.File(self.bids / "sourcedata" / "stimuli" / name, "w") as f:
            f["stimulus/images"] = np.stack([dot_image(*dot)] * 2, -1)
            f["stimulus/seq"] = np.arange(NTR * FPS) % 2
            f.create_group("params").attrs.update(
                {"tr": TR, "tempFreq": float(FPS), **params}
            )

    def gaze(self, x, y, run="01", ext=".tsv", t=T, **meta):
        p = self.et_dir / f"sub-01_ses-01_task-bar_run-{run}_gaze{ext}"
        meta = {"units": "deg", "y_direction": "up", "stimulus_size": DEG, **meta}
        x, y = np.broadcast_to(x, t.shape), np.broadcast_to(y, t.shape)
        if ext == ".h5":
            with h5py.File(p, "w") as f:
                f["time"], f["x"], f["y"] = t, x, y
                f.attrs.update(meta)
        else:
            sep = "\t" if ext == ".tsv" else ","
            rows = [sep.join(("time", "x", "y"))]
            rows += [
                sep.join("n/a" if np.isnan(v) else f"{v:.6f}" for v in r)
                for r in zip(t, x, y)
            ]
            p.write_text("\n".join(rows) + "\n")
            p.with_suffix(".json").write_text(json.dumps(meta))
        return p

    def writer(self, et=None, out="analysis-01", **kw):
        # the gaze in most tests is a step: no detrending and no limit, unless asked for
        et = None if et is None else {**PLAIN, **et}
        return ApertureWriter(
            self.root / out,
            self.bids,
            et_options=None if et is None else gz.resolve_options(et),
            **{"output_all_frames": True, "log": self.log, **kw},
        )

    def run_(self, w, run="01", sub="01"):
        ctx = {"sub": sub, "ses": "01", "task": "bar"}
        stim = resolve_stim_source(ctx, self.bids, run, None)
        return w.for_run(stim, sub, "01", "bar", run)


# gaze jumps from the reference to (gx, gy) for the last 8 of 20 s, so that the
# median of the run stays at the reference
GX, GY = 1.5, 0.75
JUMP = T >= 12
FRAMES = np.arange(NTR * FPS) / FPS


class Direction(Base):
    """Retinal position = position on the screen - gaze."""

    def check(self, nii, frames=FRAMES, **flips):
        c = centres(nii, **flips)
        still, moved = c[frames < 12], c[frames >= 12]
        np.testing.assert_allclose(still, [[1.0, 2.0]] * len(still), atol=1 / PPD)
        np.testing.assert_allclose(
            moved, [[1.0 - GX, 2.0 - GY]] * len(moved), atol=1.5 / PPD
        )

    def test_degrees_up_all_formats(self):
        self.stimulus()
        for i, ext in enumerate(gz.EXTENSIONS):
            run = f"0{i + 1}"
            self.gaze(GX * JUMP, GY * JUMP, run, ext)
            self.check(self.run_(self.writer({}), run).path)

    def test_pixels_down(self):
        # 1280 x 1024 screen, stimulus 800 pixels wide, so 80 px per degree; the
        # fixation is measured off centre, as with a calibration error
        self.stimulus()
        self.gaze(
            640 + 30 + 80 * GX * JUMP,
            512 - 20 - 80 * GY * JUMP,
            units="px",
            y_direction="down",
            stimulus_size=800,
            screen_size=[1280, 1024],
        )
        self.check(self.run_(self.writer({})).path)

    def test_flips(self):
        self.stimulus()
        self.gaze(GX * JUMP, GY * JUMP)
        for i, (ud, lr) in enumerate([(1, 0), (0, 1), (1, 1)]):
            w = self.writer({}, f"a{i}", flip_ud=bool(ud), flip_lr=bool(lr))
            self.check(self.run_(w).path, flip_ud=ud, flip_lr=lr)

    def test_one_frame_per_tr(self):
        self.stimulus()
        self.gaze(GX * JUMP, GY * JUMP)
        ap = self.run_(self.writer({}, output_all_frames=False))
        self.assertEqual((ap.timepoints, ap.frame_tr), (NTR, TR))
        self.check(ap.path, frames=np.arange(NTR))

    def test_border_keeps_stimulus(self):
        self.stimulus(dot=(-4.0, 2.0))
        self.gaze(GX * JUMP, 0 * T)
        lost = self.run_(self.writer({}))
        self.assertGreater(self.info(lost.path)["StimulusLostAtEdgeFraction"], 0.3)
        kept = self.run_(self.writer({"border": 1, "stimulus_radius": DEG / 2}, "b"))
        c = centres(kept.path)
        np.testing.assert_allclose(c[-1], [-4.0 - GX, 2.0], atol=1.5 / PPD)
        info = self.info(kept.path)
        self.assertEqual(info["StimulusLostAtEdgeFraction"], 0)
        self.assertAlmostEqual(info["VisualFieldRadius"], 6.0, delta=1 / PPD)
        std = self.root / "b" / "stimuli" / "task-bar_apertures.nii.gz"
        self.assertEqual(nib.load(std).shape, nib.load(kept.path).shape)

    @staticmethod
    def info(nii):
        return json.loads(Path(str(nii).replace(".nii.gz", ".json")).read_text())


class Timing(Base):
    def shift_start(self, nii):
        """Time of the first frame that is shifted."""
        return FRAMES[np.argmax(centres(nii)[:, 0] < 0.5)]

    def test_start_time_and_ms(self):
        self.stimulus()
        self.gaze(GX * JUMP, 0 * T, "01", t=(T + 100) * 1000, time_units="ms", start_time=100)
        self.assertEqual(self.shift_start(self.run_(self.writer({})).path), 12)

    def test_start_scan_and_prescan(self):
        # The gaze clock starts with the first acquired volume. start_scan: the
        # stimulus starts 2 s later, so the jump comes 2 s earlier in it.
        self.stimulus(start_scan=2.0)
        t = np.arange(0, NTR + 2, 0.002)
        self.gaze(GX * (t >= 12), 0 * t, t=t)
        self.assertEqual(self.shift_start(self.run_(self.writer({})).path), 10)
        # prescan: shown before the first volume, those frames are dropped
        self.stimulus(prescan=2.0)
        self.gaze(GX * JUMP, 0 * T)
        ap = self.run_(self.writer({}, "b"))
        self.assertEqual(ap.timepoints, (NTR - 2) * FPS)
        self.assertEqual(self.shift_start(ap.path), 12)

    def test_wrong_clock(self):
        self.stimulus()
        self.gaze(0 * T, 0 * T, t=T + 500)
        with self.assertRaisesRegex(gz.GazeFormatError, "start_time"):
            self.run_(self.writer({}))

    def test_saccade_within_tr(self):
        # 8 Hz frames follow a gaze that returns within one TR
        self.stimulus()
        self.gaze(GX * ((T >= 5.25) & (T < 5.75)), 0 * T)
        x = centres(self.run_(self.writer({})).path)[:, 0]
        self.assertEqual(list(np.flatnonzero(x < 0.5)), [42, 43, 44, 45])


class Quality(Base):
    def test_blink_is_interpolated(self):
        self.stimulus()
        x = GX * JUMP
        x = np.where((T > 15) & (T < 15.3), np.nan, x)
        # the lid drags the gaze around a blink
        x = np.where((T > 14.95) & (T <= 15), 40, x)
        self.gaze(x, 0 * T)
        c = centres(self.run_(self.writer({})).path)[:, 0]
        np.testing.assert_allclose(c[FRAMES >= 12], 1.0 - GX, atol=1.5 / PPD)

    def test_long_gap_is_not_shifted(self):
        self.stimulus()
        self.gaze(np.where((T > 14) & (T < 17), np.nan, GX * JUMP), 0 * T)
        ap = self.run_(self.writer({}))
        c = centres(ap.path)[:, 0]
        gap = (FRAMES >= 14.25) & (FRAMES < 16.75)
        np.testing.assert_allclose(c[gap], 1.0, atol=1 / PPD)
        np.testing.assert_allclose(c[FRAMES > 17.25], 1.0 - GX, atol=1.5 / PPD)

    def test_bad_or_missing_gaze_falls_back(self):
        self.stimulus()
        self.gaze(np.where(T < 8, np.nan, 0.0), 0 * T, "01")
        w = self.writer({})
        for run, why in (("01", "lost"), ("02", "no gaze file")):
            ap = self.run_(w, run)
            self.assertEqual(ap.path, w.standard_path("bar"))
            own = w.run_path("01", "01", "bar", run)
            self.assertFalse(own.exists())
            info = json.loads(w._sidecar(own).read_text())
            self.assertFalse(info["EyetrackerCorrection"])
            self.assertIn(why, info["Reason"])
        self.assertEqual(sum("NOT CORRECTED" in m for m in self.log.warnings), 2)

    def test_screen_edge_counts_as_lost(self):
        # what the old _gaze.mat files hold where the tracker lost the eye
        p = self.gaze(
            np.where(T < 1, 0.0, 640), np.where(T < 1, 1024.0, 512),
            units="px", stimulus_size=1024, screen_size=[1280, 1024],
        )
        self.assertAlmostEqual(np.isnan(gz.load_gaze(p).x).mean(), 0.05, places=3)

    def test_undeclared(self):
        self.stimulus()
        for key in ("units", "y_direction", "stimulus_size"):
            p = self.gaze(0 * T, 0 * T)
            meta = json.loads(p.with_suffix(".json").read_text())
            value = meta.pop(key)
            p.with_suffix(".json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(gz.GazeFormatError, key):
                gz.load_gaze(p)
            gz.load_gaze(p, {key: value})  # the config fills it in
        with self.assertRaisesRegex(gz.GazeFormatError, "screen_size"):
            gz.load_gaze(self.gaze(0 * T, 0 * T, units="px"))

    def test_two_files(self):
        self.stimulus()
        self.gaze(0 * T, 0 * T, "01")
        self.gaze(0 * T, 0 * T, "1", ".h5")
        with self.assertRaisesRegex(gz.GazeFormatError, "More than one"):
            self.run_(self.writer({}))

    def test_lost_column(self):
        # plausible values where the tracker had lost the eye
        self.stimulus()
        gone = (T > 15) & (T < 15.3)
        x = np.where(gone, -3.0, GX * JUMP)
        for ext in (".tsv", ".h5"):
            p = self.gaze(x, 0 * T, ext=ext)
            if ext == ".h5":
                with h5py.File(p, "a") as f:
                    f["lost"] = gone.astype(np.uint8)
            else:
                rows = p.read_text().splitlines()
                flags = ["lost"] + [str(int(v)) for v in gone]
                p.write_text("\n".join(f"{r}\t{v}" for r, v in zip(rows, flags)))
            np.testing.assert_array_equal(np.isnan(gz.load_gaze(p).x), gone)
            w = self.writer({}, out=f"analysis{ext}")
            c = centres(self.run_(w).path)[:, 0]
            np.testing.assert_allclose(c[FRAMES >= 12], 1.0 - GX, atol=1.5 / PPD)
            p.unlink()
        p = self.gaze(x, 0 * T, ext=".h5")
        with h5py.File(p, "a") as f:
            f["lost"] = 2 * gone
        with self.assertRaisesRegex(gz.GazeFormatError, "lost must be 0 or 1"):
            gz.load_gaze(p)

    def test_linear_detrend(self):
        # 2 deg drift over the run with a symmetric excursion; lost samples far off
        drift = 2.0 * (T / T[-1] - 0.5)
        move = GX * (np.abs(T - 10) < 2)
        x = np.where((T > 4) & (T < 4.2), np.nan, drift + move)
        g = gz.load_gaze(self.gaze(x, -drift))
        for option in ("linear", None):
            o = gz.resolve_options({**PLAIN, "detrend": option, "blink_margin": 0.1})
            dx, dy, q = gz.frame_shifts(g, FRAMES, 1 / FPS, o)
            want = GX * (np.abs(FRAMES + 0.5 / FPS - 10) < 2)
            self.assertEqual("GazeTrendOverRun" in q, option is not None)
            if option is None:
                self.assertGreater(np.abs(dy).max(), 0.9)  # the drift is still there
            else:
                self.assertLess(np.abs(dx - want).max(), 0.02)
                self.assertLess(np.abs(dy).max(), 0.02)
                np.testing.assert_allclose(q["GazeTrendOverRun"], [2, -2], atol=0.05)
        with self.assertRaisesRegex(ValueError, "detrend"):
            gz.resolve_options({"detrend": "cubic"})

    def test_defaults(self):
        # drift removed and the limit applied without asking for either
        o = gz.resolve_options({"stimulus_radius": DEG / 2})
        self.assertEqual((o["detrend"], o["min_movement"]), ("linear", 1.25))
        self.assertEqual((o["blink_margin"], o["max_loss"]), (0.2, 0.2))
        for size, ok in ((1.5, False), (2.5, True)):  # median distance 0.71 of it
            g = gz.load_gaze(self.gaze(size * np.sin(2 * T) + T / 4, 0 * T))
            if ok:
                _, _, q = gz.frame_shifts(g, FRAMES, 1 / FPS, o)
                self.assertGreater(q["GazeTrendOverRun"][0], 4)
            else:
                with self.assertRaisesRegex(gz.GazeQualityError, "moved too little"):
                    gz.frame_shifts(g, FRAMES, 1 / FPS, o)

    def test_radius_is_needed_for_the_limit(self):
        with self.assertRaisesRegex(ValueError, "stimulus_radius.*min_movement to 0"):
            gz.resolve_options({})
        gz.resolve_options({"min_movement": 0})

    def test_removed_option(self):
        with self.assertRaisesRegex(ValueError, "min_shift"):
            gz.resolve_options({"min_shift": 0.5})

    def test_many_short_losses(self):
        # 10% of the samples are lost, but the margin around each leaves no gaze
        # in half of the run
        self.stimulus()
        lost = (T < 10) & (T % 0.5 < 0.1)
        self.gaze(np.where(lost, np.nan, 2.0 * np.sin(2 * T)), 0 * T)
        w = self.writer({"max_gap": 0.05, "blink_margin": 0.2})
        self.assertEqual(self.run_(w).path, w.standard_path("bar"))
        info = json.loads(w._sidecar(w.run_path("01", "01", "bar", "01")).read_text())
        self.assertIn("frames are without gaze", info["Reason"])

    def test_min_movement(self):
        self.stimulus()
        self.gaze(0.6 * np.sin(2 * T), 0 * T, "01")
        self.gaze(2.0 * np.sin(2 * T), 0 * T, "02")
        w = self.writer({"min_movement": 1.0, "stimulus_radius": DEG / 2})
        self.assertEqual(self.run_(w, "01").path, w.standard_path("bar"))
        own = w.run_path("01", "01", "bar", "01")
        info = json.loads(w._sidecar(own).read_text())
        self.assertIn("moved too little", info["Reason"])
        self.assertNotEqual(self.run_(w, "02").path, w.standard_path("bar"))

    def test_min_movement_ignores_frames_without_gaze(self):
        self.stimulus()
        x = 2.0 * np.sin(2 * T)
        x[: int(0.6 * x.size)] = np.nan
        self.gaze(x, 0 * T, "01")
        o = {"min_movement": 1.0, "stimulus_radius": DEG / 2, "max_loss": 0.7}
        w = self.writer(o)
        self.assertNotEqual(self.run_(w, "01").path, w.standard_path("bar"))

    def test_unknown_option(self):
        with self.assertRaisesRegex(ValueError, "max_los"):
            gz.resolve_options({"max_los": 0.1})


class StandardOrOwn(Base):
    def test_shared_by_subjects(self):
        self.stimulus()
        w = self.writer()
        self.assertEqual(
            {self.run_(w, r, s).path for r in ("01", "02") for s in ("01", "02")},
            {self.root / "analysis-01" / "stimuli" / "task-bar_apertures.nii.gz"},
        )
        self.assertFalse((self.root / "analysis-01" / "sub-01").exists())

    def test_run_with_another_stimulus(self):
        self.stimulus()
        self.stimulus(dot=(-2.0, 0.0), name="sub-01_ses-01_task-bar_run-02_stim.h5")
        w = self.writer()
        self.assertEqual(self.run_(w, "01").path, w.standard_path("bar"))
        own = self.run_(w, "02").path
        self.assertEqual(own, w.run_path("01", "01", "bar", "02"))
        np.testing.assert_allclose(centres(own)[0], [-2, 0], atol=1 / PPD)

    def test_force_never_replaces_the_standard_by_another(self):
        self.stimulus()
        std = self.run_(self.writer(), sub="01").path
        self.stimulus(dot=(-2.0, 0.0), name="sub-02_ses-01_task-bar_run-01_stim.h5")
        own = self.run_(self.writer(force=True), sub="02").path
        self.assertNotEqual(own, std)
        np.testing.assert_allclose(centres(std)[0], [1, 2], atol=1 / PPD)

    def test_gaze_file_added_later(self):
        self.stimulus()

        def stim_file():
            ap = self.run_(self.writer({}))
            ctx = {"sub": "01", "ses": "01", "task": "bar", "run": "01", "func_out": self.root, "log": self.log}
            events = write_events(
                ctx, SimpleNamespace(tr=TR), ap.timepoints, ap.path.name, False, ap.frame_tr
            )
            named = {line.split("\t")[2] for line in events.read_text().splitlines()[1:]}
            self.assertEqual(named, {ap.path.name})
            return named.pop()

        self.assertEqual(stim_file(), "task-bar_apertures.nii.gz")
        self.gaze(GX * JUMP, GY * JUMP)
        self.assertEqual(stim_file(), "sub-01_ses-01_task-bar_run-01_apertures.nii.gz")

    def test_leftover_correction_with_force(self):
        self.stimulus()
        p = self.gaze(GX * JUMP, 0 * T)
        own = self.run_(self.writer({})).path
        self.gaze(np.nan * T, 0 * T)  # the recording turned out to be useless
        self.assertEqual(self.run_(self.writer({})).path, own)
        self.assertIn("changed since", self.log.warnings[-1])
        self.assertEqual(self.run_(self.writer({}, force=True)).path, own)
        np.testing.assert_allclose(centres(own)[-1], [1, 2], atol=1 / PPD)
        self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
