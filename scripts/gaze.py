# gaze.py
"""Eyetracker (gaze) correction of the stimulus.

When the eyes move, the stimulus moves on the retina the opposite way. The
correction shifts every stimulus frame against the measured gaze, so the pRF
model sees what the retina saw (Hummer et al. 2016, NeuroImage 142:211-224,
doi:10.1016/j.neuroimage.2016.07.003).

Gaze files
----------
``sourcedata/etdata/[sub-X/ses-Y/]sub-X_ses-Y_task-T_run-R_gaze.{h5,tsv,csv}``
with the columns (tsv/csv) or datasets (h5) ``time``, ``x`` and ``y``, and
optionally ``lost``: 1 where the tracker had lost the eye (e.g. within EyeLink's
blink events), else 0. Without it, losses are only found where x or y are missing
or at the screen edge; some converted files hold plausible values there.

The file has to say what its numbers mean: in h5 attributes (on the file or on
the group holding the datasets), or for tsv/csv in a JSON file of the same name.
``etcorrection_options.gaze_defaults`` in the config fills in what a file does
not declare.

units               "px" or "deg"
y_direction         "up" or "down": where y increases. "down" is the usual
                    screen convention (raw EyeLink), "up" the one of visual angle
stimulus_size       width of the stimulus image on the screen in ``units``
                    (the full width, not the radius)
screen_size         [width, height] in pixels; needed for units "px", where
                    samples on or beyond the screen edge count as lost
start_time          optional, seconds: time of the first acquired volume on the
                    clock of ``time``. Default 0: time counts from that volume
time_units          optional, "s" (default) or "ms"
missing_value       optional: value that marks a lost sample (NaN always does)

x increases to the right as the participant sees the screen.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EXTENSIONS = (".h5", ".tsv", ".csv")

#: Defaults of config["etcorrection_options"]
DEFAULT_OPTIONS = {
    # a run with a larger fraction of lost samples, or of stimulus frames without
    # gaze (after blink_margin and max_gap), is not corrected
    "max_loss": 0.2,
    # seconds; shorter gaps are interpolated, in longer ones the gaze is taken
    # to be at its reference (no shift)
    "max_gap": 0.5,
    # seconds around each gap that are dropped too: the lid moves over the pupil
    # before and after a blink and drags the measured gaze with it
    "blink_margin": 0.2,
    # "linear": remove the straight line fitted to the gaze over the run (least
    # squares, without lost samples), i.e. a slow drift of the tracker; None: keep it
    "detrend": "linear",
    # degrees; a run whose gaze is in half of its frames closer to its reference
    # than this is not corrected at all; 0: no limit. Needs stimulus_radius
    "min_movement": 1.25,
    # degrees added on every side of the aperture, so that stimulus shifted
    # beyond the image is kept. Needs stimulus_radius
    "border": 0.0,
    # degrees, the radius of the stimulus image; needed for the options in degrees,
    # border and min_movement, so unless both are 0
    "stimulus_radius": None,
    # metadata for gaze files that do not declare it themselves
    "gaze_defaults": {},
}

_IN_DEGREES = ("border", "min_movement")

_META_KEYS = (
    "units",
    "y_direction",
    "stimulus_size",
    "screen_size",
    "start_time",
    "time_units",
    "missing_value",
)


class GazeFormatError(ValueError):
    """The gaze file cannot be interpreted: a mistake to fix, not bad tracking."""


class GazeQualityError(ValueError):
    """The gaze file is readable but too poor to correct the run with."""


@dataclass
class Gaze:
    """Gaze of one run in degrees or pixels, x to the right and y up."""

    path: Path
    time: np.ndarray  # seconds from the first acquired volume
    x: np.ndarray
    y: np.ndarray
    units: str
    stimulus_size: float
    meta: dict = field(default_factory=dict)


def resolve_options(options: dict | None) -> dict:
    """The etcorrection options with defaults filled in; rejects unknown ones."""
    options = dict(options or {})
    unknown = sorted(set(options) - set(DEFAULT_OPTIONS))
    if unknown:
        raise ValueError(
            f"Unknown etcorrection_options {unknown}; known: {sorted(DEFAULT_OPTIONS)}"
        )
    opts = {**DEFAULT_OPTIONS, **options}
    unknown = sorted(set(opts["gaze_defaults"] or {}) - set(_META_KEYS))
    if unknown:
        raise ValueError(f"Unknown gaze_defaults {unknown}; known: {list(_META_KEYS)}")
    opts["gaze_defaults"] = dict(opts["gaze_defaults"] or {})
    if opts["detrend"] not in (None, "linear"):
        raise ValueError(
            f"etcorrection_options.detrend is {opts['detrend']!r}, not null or \"linear\""
        )
    for k in ("max_loss", "max_gap", "blink_margin", *_IN_DEGREES):
        opts[k] = float(opts[k])
        if not opts[k] >= 0:
            raise ValueError(f"etcorrection_options.{k} must not be negative")
    used = [k for k in _IN_DEGREES if opts[k] > 0]
    if used:
        if not opts["stimulus_radius"]:
            raise ValueError(
                f"etcorrection_options.{used[0]} is in degrees and needs "
                "etcorrection_options.stimulus_radius (degrees) as well; set it, or "
                f"{used[0]} to 0"
            )
        opts["stimulus_radius"] = float(opts["stimulus_radius"])
    return opts


def find_gaze_file(bids_root, sub, ses, task, run_labels) -> Path | None:
    """The gaze file of a run, or None. Two different ones are an error."""
    root = Path(bids_root) / "sourcedata" / "etdata"
    found = []
    for r in run_labels:
        stem = f"sub-{sub}_ses-{ses}_task-{task}_run-{r}_gaze"
        for d in (root / f"sub-{sub}" / f"ses-{ses}", root):
            found += [p for e in EXTENSIONS if (p := d / (stem + e)).is_file()]
    if len(found) > 1:
        raise GazeFormatError(
            "More than one gaze file for this run, keep one: "
            + ", ".join(str(p) for p in found)
        )
    return found[0] if found else None


def gaze_digest(gaze_path) -> str:
    """Digest of a gaze file and its JSON, to notice when either changed."""
    h = hashlib.sha1()
    for p in (Path(gaze_path), Path(gaze_path).with_suffix(".json")):
        if p.is_file():
            h.update(p.read_bytes())
        h.update(b"|")
    return h.hexdigest()


# ------------------------------- reading --------------------------------


def _plain(v):
    """h5 attribute -> plain Python value."""
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.ndarray):
        v = v.tolist()
        return v[0] if isinstance(v, list) and len(v) == 1 else v
    return v.item() if isinstance(v, np.generic) else v


def _read_h5(p: Path):
    import h5py

    with h5py.File(str(p), "r") as f:
        # the datasets may sit in the root or together in one group
        groups = [f] + [g for g in f.values() if isinstance(g, h5py.Group)]
        hits = [g for g in groups if all(c in g for c in ("time", "x", "y"))]
        if len(hits) != 1:
            raise GazeFormatError(
                f"{p}: expected the datasets time, x and y in the root or in one "
                f"group, found them in {len(hits)} places"
            )
        g = hits[0]
        cols = [c for c in ("time", "x", "y", "lost") if c in g]
        data = {c: np.asarray(g[c][()], float).ravel() for c in cols}
        meta = {k: _plain(v) for o in (f, g) for k, v in o.attrs.items()}
    return data, meta


def _read_table(p: Path):
    import pandas as pd

    df = pd.read_csv(
        p,
        sep="\t" if p.suffix == ".tsv" else ",",
        na_values=["n/a"],
        skipinitialspace=True,
    )
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in ("time", "x", "y") if c not in df.columns]
    if missing:
        raise GazeFormatError(
            f"{p}: column(s) {missing} not found, the header has {list(df.columns)}"
        )
    try:
        cols = [c for c in ("time", "x", "y", "lost") if c in df.columns]
        data = {c: df[c].to_numpy(float) for c in cols}
    except ValueError as e:
        raise GazeFormatError(f"{p}: {e}") from e
    sidecar = p.with_suffix(".json")
    meta = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    return data, meta


def load_gaze(gaze_path, defaults: dict | None = None) -> Gaze:
    """Read a gaze file; lost samples become NaN, y is turned to point up.

    Raises
    ------
    GazeFormatError
        If the data or a needed declaration is missing or makes no sense.
    """
    p = Path(gaze_path)
    data, declared = _read_h5(p) if p.suffix == ".h5" else _read_table(p)
    meta = {
        **(defaults or {}),
        **{k: v for k, v in declared.items() if k in _META_KEYS and v is not None},
    }
    where = (
        "h5 attribute" if p.suffix == ".h5" else f"entry in {p.with_suffix('.json').name}"
    )

    def need(key, allowed=None):
        v = meta.get(key)
        if isinstance(v, str):
            v = v.strip().lower()
        if v is None or (allowed and v not in allowed):
            hint = f", one of {list(allowed)}" if allowed else ""
            raise GazeFormatError(
                f"{p}: '{key}' is {'not declared' if v is None else repr(v)}; "
                f"set it as {where} or in etcorrection_options.gaze_defaults{hint}"
            )
        return v

    units = need("units", ("px", "deg"))
    y_direction = need("y_direction", ("up", "down"))
    stimulus_size = float(need("stimulus_size"))
    if not stimulus_size > 0:
        raise GazeFormatError(f"{p}: stimulus_size must be positive")

    t, x, y = data["time"], data["x"].copy(), data["y"].copy()
    if not (t.size == x.size == y.size) or t.size < 2:
        raise GazeFormatError(
            f"{p}: time, x and y have {t.size}, {x.size} and {y.size} samples"
        )
    time_units = str(meta.get("time_units") or "s").strip().lower()
    if time_units not in ("s", "ms"):
        raise GazeFormatError(f"{p}: time_units is {time_units!r}, not 's' or 'ms'")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise GazeFormatError(f"{p}: time has gaps or does not increase")
    t = t * (1e-3 if time_units == "ms" else 1.0) - float(meta.get("start_time") or 0.0)

    lost = ~np.isfinite(x) | ~np.isfinite(y)
    if "lost" in data:
        if data["lost"].size != t.size or not np.isin(data["lost"], (0, 1)).all():
            raise GazeFormatError(f"{p}: lost must be 0 or 1 for every sample")
        lost |= data["lost"] == 1
    if meta.get("missing_value") is not None:
        mv = float(meta["missing_value"])
        lost |= (x == mv) | (y == mv)
    if units == "px":
        # trackers clip lost samples to the screen edge or write huge values
        screen = need("screen_size")
        if np.size(screen) != 2:
            raise GazeFormatError(f"{p}: screen_size must be [width, height] in pixels")
        w, h = (float(v) for v in screen)
        with np.errstate(invalid="ignore"):
            lost |= (x <= 0) | (x >= w) | (y <= 0) | (y >= h)
    x[lost] = y[lost] = np.nan
    if y_direction == "down":
        y = -y
    return Gaze(p, t, x, y, units, stimulus_size, meta)


# ------------------------------ correcting ------------------------------


def _runs_of(mask: np.ndarray):
    """(start, stop) of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def frame_shifts(gaze: Gaze, frame_times, frame_tr: float, options: dict):
    """Gaze position per stimulus frame, relative to the median of the run.

    Parameters
    ----------
    gaze : Gaze
    frame_times : array
        Start of each aperture frame in seconds from the first acquired volume.
    frame_tr : float
        Seconds per aperture frame. The gaze of a frame is the median over it, so
        an aperture with one frame per TR gets one position per TR.
    options : dict
        From `resolve_options`.

    Returns
    -------
    (dx, dy, quality)
        Gaze per frame in ``gaze.units`` (x right, y up), and a dict of quality
        measures.

    Raises
    ------
    GazeFormatError
        If the gaze does not cover the stimulus in time: a wrong clock.
    GazeQualityError
        If more than ``max_loss`` of the samples are lost or of the frames are
        without gaze, or if the gaze moved less than ``min_movement``.
    """
    ft = np.asarray(frame_times, float)
    start, stop = ft[0], ft[-1] + frame_tr
    dt = float(np.median(np.diff(gaze.time)))

    covered = min(stop, gaze.time[-1] + dt) - max(start, gaze.time[0])
    if covered < 0.5 * (stop - start):
        raise GazeFormatError(
            f"{gaze.path}: the gaze runs from {gaze.time[0]:.1f} to {gaze.time[-1]:.1f} s, "
            f"the stimulus from {start:.1f} to {stop:.1f} s after the first volume. "
            "Check time, time_units and start_time"
        )

    use = (gaze.time >= start) & (gaze.time < stop)
    t, x, y = gaze.time[use], gaze.x[use], gaze.y[use]
    lost = ~np.isfinite(x)
    # stimulus time the recording does not cover, or skips, counts as lost too
    expected = (stop - start) / dt
    loss = 1.0 - min(1.0, np.count_nonzero(~lost) / expected)
    if loss > options["max_loss"]:
        raise GazeQualityError(
            f"{100 * loss:.0f}% of the gaze samples are lost, the limit is "
            f"{100 * options['max_loss']:.0f}% (etcorrection_options.max_loss)"
        )

    # drop the samples around each gap
    good = ~lost
    for a, b in _runs_of(lost):
        t0, t1 = t[a] - options["blink_margin"], t[b - 1] + options["blink_margin"]
        good[np.searchsorted(t, t0) : np.searchsorted(t, t1, side="right")] = False
    if not good.any():
        raise GazeQualityError("no usable gaze samples next to the gaps")

    trend = [0.0, 0.0]
    if options["detrend"] == "linear":
        mid = (start + stop) / 2
        (sx, sy), _ = np.polyfit(t[good] - mid, np.column_stack([x[good], y[good]]), 1)
        x, y = x - sx * (t - mid), y - sy * (t - mid)
        trend = [float(sx * (stop - start)), float(sy * (stop - start))]

    ref_x, ref_y = float(np.median(x[good])), float(np.median(y[good]))
    tg, xg, yg = t[good], x[good] - ref_x, y[good] - ref_y

    # Interpolate over short gaps. Within long ones the gaze is unknown: no shift.
    # The margin is not part of the gap's length.
    max_step = options["max_gap"] + 2 * options["blink_margin"] + dt
    grid = np.arange(start + dt / 2, stop, dt)
    right = np.clip(np.searchsorted(tg, grid), 0, tg.size - 1)
    left = np.clip(right - 1, 0, tg.size - 1)
    known = np.where(
        (grid < tg[0]) | (grid > tg[-1]),
        np.minimum(abs(grid - tg[0]), abs(grid - tg[-1])) <= max_step / 2,
        tg[right] - tg[left] <= max_step,
    )
    gx = np.where(known, np.interp(grid, tg, xg), 0.0)
    gy = np.where(known, np.interp(grid, tg, yg), 0.0)

    frame = np.clip(np.searchsorted(ft, grid, side="right") - 1, 0, ft.size - 1)
    dx, dy, unknown = (np.zeros(ft.size) for _ in range(3))
    bounds = np.searchsorted(frame, np.arange(ft.size + 1))
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        if b > a:
            dx[i], dy[i] = np.median(gx[a:b]), np.median(gy[a:b])
            unknown[i] = not known[a:b].any()
        else:  # gaze sampled more slowly than the stimulus
            mid = ft[i] + frame_tr / 2
            dx[i], dy[i] = np.interp(mid, grid, gx), np.interp(mid, grid, gy)

    no_gaze = float(unknown.mean())
    if no_gaze > options["max_loss"]:
        raise GazeQualityError(
            f"{100 * no_gaze:.0f}% of the stimulus frames are without gaze once the "
            f"surroundings of the {100 * loss:.0f}% lost samples are dropped, the limit "
            f"is {100 * options['max_loss']:.0f}% (etcorrection_options.max_loss)"
        )

    # the limit in degrees -> gaze units
    unit = 1.0
    if gaze.units == "px" and options["stimulus_radius"]:
        unit = gaze.stimulus_size / (2 * options["stimulus_radius"])
    distance = np.hypot(dx, dy)
    # only frames with gaze: the others have shift 0 and would hide the movement
    seen = distance[unknown == 0]
    movement = float(np.median(seen)) if seen.size else 0.0
    if movement < options["min_movement"] * unit:
        raise GazeQualityError(
            f"the gaze moved too little to correct for: median distance from its "
            f"reference {movement / unit:.2f} deg, the limit is "
            f"{options['min_movement']:g} deg (etcorrection_options.min_movement)"
        )

    quality = {
        "SamplesLostFraction": round(float(loss), 4),
        "FramesWithoutGaze": int(unknown.sum()),
        "GazeReference": [ref_x, ref_y],
        "GazeSD": [float(xg.std()), float(yg.std())],
        "GazeUnits": gaze.units,
        "GazeMedianDistance": movement,
    }
    if options["detrend"]:
        quality["GazeTrendOverRun"] = trend
    return dx, dy, quality


def border_pixels(width: int, options: dict) -> int:
    """Border in image pixels for a stimulus image of this width."""
    if options["border"] <= 0:
        return 0
    return int(round(options["border"] * width / (2 * options["stimulus_radius"])))


def shift_frames(frames: np.ndarray, src, dx, dy, gaze: Gaze, pad: int = 0):
    """The aperture time series ``frames[:, :, src]``, every frame shifted
    against the gaze by whole pixels.

    Whole pixels keep the aperture binary. At 1024 pixels over 12 degrees that
    is a precision of 0.006 degrees, far below that of the tracker.

    Parameters
    ----------
    frames : array (rows, cols, distinct frames)
        As shown on the screen: row 0 at the top, column 0 on the left.
    src : array (T,)
        Which of the distinct frames is shown when.
    dx, dy : array (T,)
        Gaze in ``gaze.units``, x right and y up.
    pad : int
        Border in pixels to add on every side; what is shifted into it is kept.

    Returns
    -------
    (apertures, quality)
        Array (rows + 2 pad, cols + 2 pad, T) in Fortran order, the order of NIfTI.
    """
    rows, cols = frames.shape[:2]
    R, C = rows + 2 * pad, cols + 2 * pad
    scale = cols / gaze.stimulus_size  # image pixels per gaze unit
    # gaze right (+x): the stimulus moves left on the retina, to lower columns.
    # gaze up (+y): it moves down on the retina, to higher rows.
    dc = np.rint(-np.asarray(dx) * scale).astype(int)
    dr = np.rint(np.asarray(dy) * scale).astype(int)

    frames = np.asfortranarray(frames)  # each frame contiguous in memory
    out = np.zeros((R, C, len(src)), frames.dtype, order="F")
    for i, k in enumerate(src):
        # rows r0:r1 of the frame end up inside the image
        r, c = pad + int(dr[i]), pad + int(dc[i])
        r0, r1 = max(-r, 0), min(rows, R - r)
        c0, c1 = max(-c, 0), min(cols, C - c)
        if r0 < r1 and c0 < c1:
            out[r + r0 : r + r1, c + c0 : c + c1, i] = frames[r0:r1, c0:c1, k]

    n_on = np.array([np.count_nonzero(frames[:, :, k]) for k in range(frames.shape[2])])
    before, after = int(n_on[np.asarray(src)].sum()), int(np.count_nonzero(out))
    step = np.hypot(dr, dc)
    quality = {
        "PixelsPerGazeUnit": float(scale),
        "ShiftMedianPixels": float(np.median(step)),
        "ShiftMaxPixels": float(step.max()),
        "StimulusLostAtEdgeFraction": round(1 - after / before, 4) if before else 0.0,
    }
    return out, quality
