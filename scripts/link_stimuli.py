# link_stimuli.py

import json
from pathlib import Path

import numpy as np
import pandas as pd
from prfprepare_logging import get_logger


def write_events(
    ctx,
    stim,
    timepoints: int,
    stim_name: str,
    output_only_average: bool,
    frame_tr: float | None = None,
) -> Path:
    """
    Write BIDS events.tsv file for a given run and task.

    Creates a BIDS-compliant events file containing onset times, durations,
    stimulus file names, and indices for each timepoint in the run.

    Parameters
    ----------
    ctx : dict
        Context dictionary containing:
        - sub : str, subject identifier
        - ses : str, session identifier
        - task : str, task identifier
        - run : str, run identifier
        - func_out : Path, output directory for functional data
        - force : bool, overwrite existing files (optional)
        - log : logger instance (optional)
        - verbose : bool for verbose logging (optional)
    stim : object
        Stimulus object with 'tr' attribute (repetition time in seconds).
    timepoints : int
        Number of timepoints in the run.
    stim_name : str
        Name of the stimulus file for the events: the run's own aperture if it
        has one, else the standard one of the analysis (see stim_as_nii).
    output_only_average : bool
        If True, skip creating events file.
    frame_tr : float, optional
        Seconds per aperture frame. With output_all_frames the aperture is on
        the stimulus' own frame clock (e.g. 0.125 s), not the scan TR; one
        event per frame then gets this onset step and duration. Default:
        stim.tr.

    Returns
    -------
    Path or None
        Path to the created events.tsv file, or None if output_only_average=True.
    """
    sub = ctx.get("sub")
    ses = ctx.get("ses")
    task = ctx.get("task")
    run = ctx.get("run")
    out_dir = ctx.get("func_out")
    force = ctx.get("force", False)

    LOG = ctx.get("log") or get_logger(
        __file__, verbose=bool(ctx.get("verbose", False))
    )

    if output_only_average:
        LOG.debug("Skipping events.tsv creation due to output_only_average=True")
        return

    events_path = out_dir / f"sub-{sub}_ses-{ses}_task-{task}_run-{run}_events.tsv"

    if events_path.exists() and not force:
        # a run can get its own stimulus later, e.g. once its gaze file is there
        with open(events_path) as f:
            named = f.read().split("\n", 2)[1:2]
        if named and f"\t{stim_name}\t" in named[0]:
            LOG.debug(f"Events already exist, skipping: {events_path}")
            return events_path
        LOG.info(f"Events name another stimulus, rewriting: {events_path}")

    tr = float(frame_tr) if frame_tr else float(getattr(stim, "tr"))

    with open(events_path, "w") as f:
        f.write("onset\tduration\tstim_file\tstim_file_index\n")
        for i in range(timepoints):
            f.write(f"{i * tr:.3f}\t{tr:.3f}\t{stim_name}\t{i + 1}\n")
    LOG.debug(f"Wrote events.tsv: {events_path} (T={timepoints}, TR={tr})")
    return events_path

