# dlinhardt/prfprepare

This repo is designed for a seamless experience of pRF mapping and is closing the gap between preprocessing (using e.g. fmriprep) and the pRF analysis (using github.com/vistalab/PRFmodel).

#### INSTALL
You can pull the latest docker: `docker pull davidlinhardt/prfprepare:9.0`
Or as singularity image:        `singularity build prfprepare_9.0.sif docker://davidlinhardt/prfprepare:9.0`

#### WORKFLOW
The docker is built up in three stages:

  1) build the stimuli from stimulus image and vistadisp log files (if vistadisp was used for stimulus presentation)

  2) create a mask in fsnative/volume space containing all specified areas (benson, wang atlas) and output corresponding information, apply this mask and convert the preprocessed surface/volume bold files to 2D NIFIT2 files as preparation for prfanalyze

  4) link the correct stimulus appertures to the respective bold files by creating events.tsv

#### BEFORE
For running prfprepare you need to provide the following folder structure:

<BASE_DIR>/BIDS has to contain:
 -) the preprocessed data in fsnative space (for analysis_space=fsnative) or T1w space (for analysis_type=volume) and the corresponding freesurfer segmenataion (fMRIPrep output in BIDS/derivatives/fmriprep/analysis-XX; this can be set when calling the fMRIPrep)

 -) the log file from vistadisp (in BIDS/derivatives/sourcedata/vistadisplog/sub-XX/ses-XX) and the stimulus images (in BIDS/derivatives/sourcedata/stimuli)

 -) unprocessed subject data in BIDS-compatible format (e.g. from HeuDiConv) for the BIDS layout

 <BASE_DIR>/BIDS/
![image](https://user-images.githubusercontent.com/41369769/166925490-30f03cb6-9baf-42c3-bdf1-e9c89c56d3dd.png)

#### RUNNING prfprepare
We provide an example rundocker.sh script with all necessary bindings and an example_config.json file in this repository.
example_config.json, * mandatory
![image](https://user-images.githubusercontent.com/41369769/166941461-d0d49bde-d7b0-40ad-97cb-b8d70809dadf.png)

Subject and sessions can be defined as "all" (all that are found in BIDS folder), "001" for single or "[001,002,003]" for a list. Same works for rois.
Set the analysisSpace either to "volume" for 3D analysis or "fsnative" for surface analysis.

#### STIMULUS FILES
From version 9.0 on the apertures are saved as

```
derivatives/prfprepare/analysis-XX/
  stimuli/task-T_apertures.nii.gz                                              standard stimulus, same for all subjects
  sub-X/ses-Y/stimuli/sub-X_ses-Y_task-T_run-R_apertures.nii.gz                only for runs that differ from it
```

A run gets its own file if it was shown another stimulus or if it was corrected for eye movements. The first stimulus found for a task becomes the standard and is never replaced by a different one, also not with `force`. Every run's `events.tsv` names the file that belongs to it, and the JSON next to each aperture says what it was made from. GEM-pRF (with per-run stimuli, see its changelog) finds the right file on its own. For anything that reads the old location (`sub-X/stimuli/task-T_apertures.nii.gz`, up to 8.2) the path has to be changed.

#### EYETRACKER CORRECTION
With `"etcorrection": true` every frame of the stimulus is shifted against the gaze, so that the aperture shows where the stimulus fell on the retina (Hummer et al. 2016, https://doi.org/10.1016/j.neuroimage.2016.07.003). The gaze is taken relative to its median over the run, averaged over the duration of each frame: 8 times per second for an 8 Hz stimulus (`"output_all_frames": true`), once per TR otherwise.

The gaze of each run goes to `BIDS/sourcedata/etdata/[sub-X/ses-Y/]sub-X_ses-Y_task-T_run-R_gaze.{h5,tsv,csv}` with `time`, `x` and `y` (h5 datasets or columns with a header), and optionally `lost` (1 where the tracker had lost the eye, e.g. within EyeLink's blink events, else 0). Add `lost` if you can: some converted files hold plausible values there. What the numbers mean is declared in the h5 attributes or in a JSON of the same name next to the tsv/csv. Anything required that is missing is an error, nothing is guessed:

| key | |
|---|---|
| `units` | `"px"` or `"deg"` |
| `y_direction` | `"up"` or `"down"`: where y increases. Raw EyeLink data is `"down"` |
| `stimulus_size` | full width of the stimulus image on the screen, in `units` |
| `screen_size` | `[width, height]` in pixels, for `"px"` only. Samples on or beyond the edge count as lost |
| `start_time` | optional, seconds: time of the first acquired volume on the clock of `time`, default 0 |
| `time_units` | optional, `"s"` (default) or `"ms"` |
| `missing_value` | optional, marks lost samples (NaN and n/a always do) |

```
"etcorrection": true,
"etcorrection_options": {
    "max_loss": 0.2,           a run with more lost samples, or frames without gaze, is not corrected
    "max_gap": 0.5,            s, shorter gaps are interpolated; no shift in longer ones
    "blink_margin": 0.2,       s, dropped before and after every gap
    "detrend": "linear",       removes a straight line over the run (tracker drift); null keeps it
    "min_movement": 1.25,      deg, a run whose median gaze distance is smaller is not corrected; 0: no limit
    "border": 0,               deg added on every side, so that stimulus shifted out of the image is kept
    "stimulus_radius": null,   deg, REQUIRED unless min_movement and border are 0
    "gaze_defaults": {}        the keys above, for files that do not declare them
}
```

- **The correction only helps if the eyes moved a lot.** With small movements the error of the tracker is as large as the movement and the fit gets worse. In a test of 11 runs (2 subjects) the R² rose by about 0.05 and 0.13 to 0.17 in the two runs where the fixation dot moved within 2.4 and 3.9 deg, and fell by 0.02 to 0.04 on average where it moved within about 0.8 deg or stood still. The limit `min_movement` of 1.25 deg separated the two there (median gaze distance at most 1.0 against at least 1.6 deg). In a second data set (goggles, ViewPoint, 12 runs of 2 subjects) all runs were below it, and correcting them anyway did not help (R² -0.004 on average). No run between 1.0 and 1.6 deg with fMRI data has been tested. Keep `detrend` on with the limit: a slow drift of the tracker counts as movement otherwise. With the goggles the measured gaze was also correlated with the head motion in 11 of the 12 runs, probably because the head moves in front of the camera. The JSON of each corrected run gives its `GazeMedianDistance`, in the unit of the gaze file.
- A run without a gaze file, with too many lost samples or too little movement **uses the standard stimulus**. That is warned about and written to the JSON of the run (`"EyetrackerCorrection": false` and the reason). Check these before comparing runs.
- A border makes the aperture larger than the stimulus. The visual field radius of the pRF analysis then has to be the `VisualFieldRadius` in the JSON.
- It does not go together with `average_runs`, as every run has its own stimulus. Fit the runs separately or concatenated.
- Corrected and uncorrected analyses get different `analysis-XX` folders.
