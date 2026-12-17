# stim_as_nii.py
"""Stimulus apertures as NIfTI.

Layout below the analysis folder::

    stimuli/task-T_apertures.nii.gz                      the standard stimulus
    sub-X/ses-Y/stimuli/sub-X_ses-Y_task-T_run-R_apertures.nii.gz
                                                         only where a run differs

A run uses its own file if there is one and the standard stimulus otherwise. A
run differs if it was shown another stimulus than the standard one, or if its
stimulus was corrected for eye movements (etcorrection). A JSON of the same name
says what an aperture was made from.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from shutil import copy2
from typing import Optional

import gaze as gz
import nibabel as nib
import numpy as np
from prfprepare_logging import get_logger
from stim_loader import _run_labels


def _background_value(images: np.ndarray, src: np.ndarray):
    """Most frequent pixel value of images[:, :, src], ties to the smaller value.

    Same as ``a[np.argmax(c)]`` with ``a, c = np.unique(images[:, :, src],
    return_counts=True)``, without building and sorting that array: src
    repeats a limited set of frames, so each frame is counted once and
    weighted by how often src uses it.
    """
    n_frames = images.shape[2]
    weights = np.bincount(src, minlength=n_frames).astype(np.int64)
    if images.dtype == bool:
        lo, hi = 0, 1
    elif images.dtype == np.uint8:
        lo, hi = 0, 255
    elif np.issubdtype(images.dtype, np.integer):
        # values only in unused frames get weight 0, so the range may be wide
        lo, hi = int(images.min()), int(images.max())
    else:
        lo = hi = None
    if lo is None or (hi - lo + 1) * n_frames > 50_000_000:
        a, a_count = np.unique(images[:, :, src], return_counts=True)
        return a[np.argmax(a_count)]

    # counts[value, frame] in one bincount per block of contiguous rows
    n_vals = hi - lo + 1
    frame = np.arange(n_frames, dtype=np.int64)
    counts = np.zeros(n_vals * n_frames, dtype=np.int64)
    rows = max(1, 8_000_000 // max(1, images.shape[1] * n_frames))
    for r0 in range(0, images.shape[0], rows):
        block = images[r0 : r0 + rows].astype(np.int64)
        counts += np.bincount(
            ((block - lo) * n_frames + frame).ravel(), minlength=counts.size
        )
    counts = counts.reshape(n_vals, n_frames) @ weights
    return images.dtype.type(lo + int(np.argmax(counts)))


def _frame_sequence(stim, use_numImages: bool, output_all_frames: bool, LOG):
    """Which stimulus frame is shown when: one index per aperture frame.

    Returns
    -------
    (src, frame_tr)
        Indices into stim.frames.images, and the seconds per aperture frame: the
        TR, or with output_all_frames the stimulus' own frame time.
    """
    images = stim.frames.images
    seq = np.asarray(stim.seq)
    tr = stim.tr
    # The stimulus runs already during the prescan, but no volumes are acquired
    # (or kept) yet, so its first frames are dropped.
    prescan = getattr(stim, "prescan", 0.0)
    seqTiming = getattr(stim, "seqtiming", None)

    if output_all_frames and seqTiming is not None and seqTiming > 0:
        LOG.debug("Output all frames mode: using native frame timing...")
        src, frame_tr = seq, seqTiming
    else:
        if output_all_frames:
            LOG.warn(
                "output_all_frames=True but seqtiming unavailable; falling back to TR-sampled"
            )
        # number of volumes the stimulus covers
        if use_numImages:
            numImages = getattr(stim, "numImages", None)
            if numImages is None:
                raise ValueError("stim.numImages is not set but use_numImages=True")
        else:
            numImages = len(seq) * seqTiming / tr
        n_with_prescan = int(round(numImages + prescan / tr))
        # the frame shown in the middle of each TR
        shift = tr / 2 / seqTiming if seqTiming is not None else 0
        idx = np.linspace(
            0, len(seq) - 1, n_with_prescan, dtype=int, endpoint=False
        ) + int(shift)
        if idx.size == 0:
            raise ValueError(
                "Computed zero frames to export (idx.size == 0). Check params/seqtiming/tr."
            )
        src, frame_tr = seq[idx], tr

    if prescan > 0:
        n_drop = int(round(prescan / frame_tr))
        if n_drop >= src.shape[-1]:
            raise ValueError(
                f"Prescan removal would drop all frames: prescan={prescan}, frame={frame_tr}, T={src.shape[-1]}."
            )
        src = src[n_drop:]
        LOG.debug(
            f"Prescan={prescan:.3f}s, removing first {n_drop} frames; new shape: {images.shape[:2] + src.shape}"
        )
    return src, float(frame_tr)


def _write_nii(apertures: np.ndarray, frame_tr: float, out_nii: Path) -> None:
    """Write (rows, cols, T) apertures; the file appears only once complete."""
    H, W, T = apertures.shape
    order = "F" if apertures.flags.f_contiguous else "C"
    img = nib.Nifti1Image(
        apertures.reshape(H, W, 1, T, order=order), np.eye(4, dtype=np.float32)
    )
    hdr = img.header
    hdr["pixdim"][1:5] = (1.0, 1.0, 1.0, float(frame_tr))
    hdr["qoffset_x"] = 1.0
    hdr["qoffset_y"] = 1.0
    hdr["qoffset_z"] = 1.0
    hdr["qform_code"] = 0
    hdr["sform_code"] = 0
    hdr["cal_max"] = 1.0
    hdr["xyzt_units"] = 10  # mm and seconds
    _atomic(out_nii, lambda tmp: nib.save(img, str(tmp)))


def _atomic(target: Path, write) -> None:
    """Write through a temporary file: the standard stimulus is shared, and
    another prfprepare working on the same study must not read half of it."""
    tmp = target.with_name(f".tmp{os.getpid()}_{target.name}")
    write(tmp)
    os.replace(tmp, target)


def _digest(*values) -> str:
    """Digest of arrays and plain values."""
    h = hashlib.sha1()
    for v in values:
        if isinstance(v, np.ndarray):
            h.update(repr((v.dtype.str, v.shape)).encode())
            h.update(np.ascontiguousarray(v).data)
        else:
            h.update(repr(v.item() if isinstance(v, np.generic) else v).encode())
        h.update(b"|")
    return h.hexdigest()


@dataclass
class Aperture:
    """The stimulus file a run is analysed with."""

    path: Path
    timepoints: int
    frame_tr: float  # seconds per frame: the TR, or less with output_all_frames


class ApertureWriter:
    """Writes the apertures of an analysis and tells each run which one is its own.

    Parameters
    ----------
    out_base : Path
        The analysis folder.
    bids_root : Path
        Where the gaze files are looked for (sourcedata/etdata).
    et_options : dict or None
        From `gaze.resolve_options`, or None for no eyetracker correction.
    """

    def __init__(
        self,
        out_base,
        bids_root,
        et_options: Optional[dict] = None,
        use_numImages: bool = False,
        output_all_frames: bool = False,
        flip_ud: bool = False,
        flip_lr: bool = False,
        force: bool = False,
        log=None,
    ):
        self.out_base = Path(out_base)
        self.bids_root = Path(bids_root)
        self.et = et_options
        self.use_numImages = use_numImages
        self.output_all_frames = output_all_frames
        self.flip_ud, self.flip_lr = flip_ud, flip_lr
        self.force = force
        self.LOG = log or get_logger(__file__, verbose=False)
        self._written = set()  # standard files (re)written by this process

    # ------------------------------ building ------------------------------

    def _frames(self, stim):
        """(distinct frames, src, frame_tr), binary and as shown on the screen."""
        if getattr(stim, "aperture_nii", None):
            img = nib.load(str(stim.aperture_nii))
            data = np.asarray(img.dataobj)
            data = data.reshape(data.shape[0], data.shape[1], data.shape[-1])
            return data, np.arange(data.shape[-1]), float(stim.tr)
        if getattr(stim, "frames", None) is None:
            raise ValueError(
                "stim.frames is None and no precomputed aperture available."
            )
        images = stim.frames.images
        src, frame_tr = _frame_sequence(
            stim, self.use_numImages, self.output_all_frames, self.LOG
        )
        return (
            (images != _background_value(images, src)).astype(np.uint8),
            src,
            frame_tr,
        )

    def _flip(self, a):
        # From how the image was shown (row 0 at the top) to what the analysis
        # expects. The gaze refers to the image as shown.
        if self.flip_ud:
            a = np.flip(a, axis=0)
        if self.flip_lr:
            a = np.flip(a, axis=1)
        return a

    def _pad(self, cols: int) -> int:
        return gz.border_pixels(cols, self.et) if self.et else 0

    def _geometry(self, cols: int) -> dict:
        """What the visual field radius in the pRF analysis has to be set to."""
        if not self.et or not self.et["stimulus_radius"]:
            return {}
        r = self.et["stimulus_radius"]
        pad = self._pad(cols)
        return {"BorderPixels": pad, "VisualFieldRadius": r * (cols + 2 * pad) / cols}

    def _write_plain(self, stim, out_nii: Path) -> dict:
        """Write the stimulus without gaze correction; returns its geometry."""
        precomp = getattr(stim, "aperture_nii", None)
        if precomp:
            shape = nib.load(str(precomp)).shape
            if not (self.flip_ud or self.flip_lr or self._pad(shape[1])):
                _atomic(out_nii, lambda tmp: copy2(precomp, tmp))
                return self._geometry(shape[1])
        frames, src, frame_tr = self._frames(stim)
        cols = frames.shape[1]
        pad = self._pad(cols)
        if pad:
            frames = np.pad(frames, ((pad, pad), (pad, pad), (0, 0)))
        _write_nii(self._flip(frames)[:, :, src], frame_tr, out_nii)
        return self._geometry(cols)

    def _signature(self, stim) -> str:
        """Digest of everything the uncorrected aperture is built from."""
        if getattr(stim, "frames", None) is not None:
            images = stim.frames.source
            if images.digest is None:
                images.digest = _digest(images.array)
            source = images.digest
        else:
            source = hashlib.sha1(Path(stim.aperture_nii).read_bytes()).hexdigest()
        return _digest(
            source,
            getattr(stim, "seq", None),
            getattr(stim, "tr", None),
            getattr(stim, "seqtiming", None),
            getattr(stim, "prescan", None),
            getattr(stim, "numImages", None) if self.use_numImages else None,
            self.output_all_frames,
            self.flip_ud,
            self.flip_lr,
            [self.et["border"], self.et["stimulus_radius"]] if self.et else None,
        )

    # ------------------------------- files --------------------------------

    @staticmethod
    def _read_json(p: Path) -> dict:
        return json.loads(p.read_text()) if p.is_file() else {}

    @staticmethod
    def _write_json(p: Path, info: dict) -> None:
        _atomic(p, lambda tmp: tmp.write_text(json.dumps(info, indent=4) + "\n"))

    @staticmethod
    def _aperture(p: Path, frame_tr: Optional[float] = None) -> Aperture:
        img = nib.load(str(p))
        zoom = float(img.header.get_zooms()[-1])
        ok = np.isfinite(zoom) and zoom > 0
        return Aperture(p, int(img.shape[-1]), zoom if ok else float(frame_tr))

    def standard_path(self, task) -> Path:
        name = f"task-{task}_" if task is not None and str(task).strip() else "stim_"
        return self.out_base / "stimuli" / f"{name}apertures.nii.gz"

    def run_path(self, sub, ses, task, run) -> Path:
        return (
            self.out_base
            / f"sub-{sub}"
            / f"ses-{ses}"
            / "stimuli"
            / f"sub-{sub}_ses-{ses}_task-{task}_run-{run}_apertures.nii.gz"
        )

    @staticmethod
    def _sidecar(nii: Path) -> Path:
        return nii.with_name(nii.name[: -len(".nii.gz")] + ".json")

    def _standard(self, stim, sig: str) -> Optional[Path]:
        """The standard stimulus of the task, if this stimulus is the standard one.

        The first stimulus found for a task becomes its standard. It is never
        replaced by a different one, not even with force: other subjects' runs
        may rely on it.
        """
        nii = self.standard_path(getattr(stim, "task", None))
        sidecar = self._sidecar(nii)
        nii.parent.mkdir(parents=True, exist_ok=True)
        if not nii.exists() or sidecar.exists():
            info = {"StimulusSignature": sig, "Sources": stim.meta}
            try:
                # Creating the JSON claims the task: of several prfprepare running
                # at once, only one can do it.
                with open(sidecar, "x") as f:
                    json.dump(info, f, indent=4)
            except FileExistsError:
                info = self._read_json(sidecar)
        else:
            raise FileExistsError(
                f"{nii} has no JSON next to it, so it was not written by prfprepare "
                "and cannot be compared with the stimulus of this run. Move it away"
            )
        if info.get("StimulusSignature") != sig:
            return None
        if not nii.exists() or (self.force and nii not in self._written):
            info.update(
                self._write_plain(stim, nii), EyetrackerCorrection=False
            )
            self._write_json(sidecar, info)
            self._written.add(nii)
            self.LOG.info(f"Wrote standard stimulus: {nii}")
        return nii

    def _corrected(self, stim, gaze_path: Path, out_nii: Path) -> dict:
        """Write the gaze corrected aperture of a run; returns the quality."""
        gaze = gz.load_gaze(gaze_path, self.et["gaze_defaults"])
        frames, src, frame_tr = self._frames(stim)
        # Volumes of start_scan are acquired before the stimulus starts and are
        # cut from the BOLD, so the first aperture frame belongs to that time.
        times = float(getattr(stim, "start_scan", 0.0)) + np.arange(len(src)) * frame_tr
        dx, dy, q = gz.frame_shifts(gaze, times, frame_tr, self.et)
        cols = frames.shape[1]
        if gaze.units == "deg" and self.et["stimulus_radius"]:
            r = gaze.stimulus_size / 2
            if not np.isclose(r, self.et["stimulus_radius"], rtol=0.01):
                raise gz.GazeFormatError(
                    f"{gaze_path}: stimulus_size {gaze.stimulus_size} deg does not fit "
                    f"etcorrection_options.stimulus_radius {self.et['stimulus_radius']} deg"
                )
        # Shifting the flipped frames the flipped way is the same as flipping the
        # shifted ones, without a second copy of the whole time series.
        apertures, q2 = gz.shift_frames(
            self._flip(frames),
            src,
            -dx if self.flip_lr else dx,
            -dy if self.flip_ud else dy,
            gaze,
            self._pad(cols),
        )
        _write_nii(apertures, frame_tr, out_nii)
        return {**q, **q2, **self._geometry(cols)}

    def for_run(self, stim, sub, ses, task, run) -> Aperture:
        """Make sure the aperture of a run exists and return it."""
        sig = self._signature(stim)
        std = self._standard(stim, sig)
        own = self.run_path(sub, ses, task, run)
        sidecar = self._sidecar(own)
        label = f"sub-{sub} ses-{ses} task-{task} run-{run}"
        info = {"StimulusSignature": sig, "Sources": stim.meta}

        gaze_path = None
        if self.et is not None:
            info["EyetrackerCorrection"] = False
            gaze_path = gz.find_gaze_file(
                self.bids_root, sub, ses, task, _run_labels(run)
            )
            if gaze_path:
                info["GazeFile"] = str(gaze_path)
                info["GazeSignature"] = _digest(
                    gz.gaze_digest(gaze_path), sorted(self.et.items())
                )

        if own.exists() and not self.force:
            was = self._read_json(sidecar)
            if any(
                was.get(k) != info.get(k)
                for k in ("StimulusSignature", "GazeSignature")
            ):
                self.LOG.warn(
                    f"{label}: the stimulus or gaze changed since {own.name} was "
                    "written. Using the existing file; run with force to rebuild it."
                )
            return self._aperture(own, stim.tr)

        if self.et is None and std and not own.exists():
            return self._aperture(std, stim.tr)

        own.parent.mkdir(parents=True, exist_ok=True)
        if self.et is not None:
            try:
                if gaze_path is None:
                    raise gz.GazeQualityError("no gaze file")
                info.update(self._corrected(stim, gaze_path, own))
                info["EyetrackerCorrection"] = True
                self._write_json(sidecar, info)
                self.LOG.info(
                    f"{label}: stimulus corrected for eye movements, median shift "
                    f"{info['ShiftMedianPixels']:.0f} px, max {info['ShiftMaxPixels']:.0f} px, "
                    f"{100 * info['SamplesLostFraction']:.1f}% of the gaze lost, "
                    f"{100 * info['StimulusLostAtEdgeFraction']:.1f}% of the stimulus "
                    "shifted out of the image"
                )
                return self._aperture(own, stim.tr)
            except gz.GazeQualityError as e:
                info["Reason"] = str(e)
                self.LOG.warn(
                    f"{label}: NOT CORRECTED for eye movements: {e}. "
                    "This run is analysed with the uncorrected stimulus!"
                )

        if std and not own.exists():
            # the JSON alone records why the run was not corrected
            self._write_json(sidecar, info)
            return self._aperture(std, stim.tr)

        # Another stimulus than the standard one; or, with force, a file left from
        # a correction that no longer applies, which would win over the standard.
        info.update(self._write_plain(stim, own))
        self._write_json(sidecar, info)
        self.LOG.info(f"{label}: wrote its own stimulus: {own.name}")
        return self._aperture(own, stim.tr)
