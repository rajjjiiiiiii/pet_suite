# pet-suite

> Version: see `pet-suite --version` or `pet_suite.__version__` (derived from git tags). Changes: [CHANGELOG.md](CHANGELOG.md).

A quantitative PET analysis suite, built the same way as
[mri-suite](https://github.com/rajjjiiiiiii/mri_suite): geometry-preserving
NIfTI I/O, a provenance record on every output, parallel voxel-wise fitting
and resumable YAML cohort pipelines over BIDS datasets.

Today it converts PET DICOM to NIfTI with PET-BIDS metadata, handles frame
timing, frame averaging and decay correction, computes SUV (body weight, lean
body mass, body surface area) and SUVR against reference regions, builds
regional tables and z-scores against a normal database, and writes QC figures
and HTML reports.  It corrects inter-frame motion, smooths to a common
resolution, coregisters PET to the subject's MRI and registers to templates,
so FreeSurfer labels and atlases can be brought onto the PET grid, and
corrects partial-volume effects (GTM, Müller-Gärtner, RBV, iterative Yang).
It fits kinetic models to dynamic scans (compartment models, Patlak, Logan,
MA1, SRTM, MRTM; regional tables and parametric maps), and measures lesions
on SUV images (threshold segmentation, SUVmax/peak/mean, MTV, TLG, Dmax) with
PERCIST response and Deauville scores.  Planned work: [PLAN.md](PLAN.md).
Managed with [uv](https://docs.astral.sh/uv/) for reproducible environments.

Documentation: [rajjjiiiiiii.github.io/pet_suite](https://rajjjiiiiiii.github.io/pet_suite/).

<!-- --8<-- [start:research-use] -->
> **Research use only.** pet-suite is research software.  It is not a medical
> device, has not been cleared or approved by any regulator (such as the FDA, or
> under the EU MDR), and must not be used for diagnosis, treatment or other
> clinical decisions.
<!-- --8<-- [end:research-use] -->

---

## Contents

- [Quick start](#quick-start)
- [Module overview](#module-overview)
- [Cohort pipelines and parallel fitting](#cohort-pipelines-and-parallel-fitting)
- [Installation](#installation)
- [Methods](#methods)
- [Versioning, provenance and releases](#versioning-provenance-and-releases)
- [Testing](#testing)
- [Dependencies](#dependencies)
- [Known limitations](#known-limitations)
- [References](#references)
- [License](#license)

---

## Quick start
<!-- --8<-- [start:quickstart] -->

```bash
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Clone the suite
git clone https://github.com/rajjjiiiiiii/pet_suite.git
cd pet_suite

# 3. Create the virtual environment (core dependencies + test tools)
uv sync --extra dev

# 4. Run a quick sanity check
uv run pytest tests/ -q

# 5. Command-line use
uv run pet-suite --help
```

Optional extras:

```bash
uv sync --extra notebook  # JupyterLab
uv sync --extra docs      # documentation site: uv run mkdocs serve
```

Extras are not cumulative across `uv sync` calls: list every extra you want in
one command (`uv sync --extra dev --extra docs`), or a later plain `uv sync`
removes them.
<!-- --8<-- [end:quickstart] -->

---

## Module overview
<!-- --8<-- [start:overview] -->

**Package layout** (import paths):

```
pet_suite/
  core/            io (load/save with geometry + provenance), provenance, parallel,
                   tracers (radionuclides, tracer names), units
  pipeline         YAML cohort pipelines (`pet-suite run`)
  io/              pet_dicom (PET DICOM -> NIfTI + PET-BIDS JSON), blood (input functions)
  preprocessing/   frames (frame timing, averaging), decay (decay correction),
                   motion (inter-frame motion correction), smoothing (common resolution)
  registration/    PET-to-MRI coregistration, template registration, applying transforms
  pvc/             gtm (regional GTM), voxelwise (Müller-Gärtner, RBV, iterative Yang)
  segmentation/    labels (label images on the PET grid, reference regions, label tables)
  quant/
    static/        suv (SUVbw, SUL, SUVbsa), suvr, regional (tables), zscore
    kinetic/       models, compartment (1TC, 2TC), graphical (Patlak, Logan, MA1,
                   MRTM), reference (SRTM, SRTM2), tac (regional TACs), fit (files)
  oncology/        segmentation (lesion thresholds), metrics (SUVpeak, MTV, TLG, Dmax),
                   reference (liver, blood pool), percist, deauville
  qc/              overlay (PNG outlines), report (self-contained HTML)
```

| Module | What it does |
|---|---|
| `core.io` | Load/save NIfTI with spacing, origin and orientation; JSON sidecars with provenance |
| `core.provenance` | Version, git commit, parameters and input SHA-256s behind each output |
| `core.parallel` | `map_voxels`: independent per-voxel fits on all cores, identical to serial |
| `pipeline` | Run steps over every subject/session of a BIDS dataset, resumably |
| `core.tracers` | Radionuclide half-lives; tracer registry with aliases (`"AV45"` → florbetapir) |
| `core.units` | Bq / kBq / MBq / mCi…, Bq/mL / kBq/cc / nCi/mL…, kg / lb |
| `io.pet_dicom` | `pet_dicom_to_nifti`: one PET series → 3-D/4-D NIfTI + PET-BIDS sidecar |
| `io.blood` | `read_blood`: plasma input from PET-BIDS blood TSVs (parent fraction, units); `image_derived_input` |
| `preprocessing.frames` | `FrameTiming` from PET-BIDS sidecars; `average_frames` for static images |
| `preprocessing.decay` | `set_decay_correction`: apply, remove or re-reference decay correction |
| `preprocessing.motion` | `correct_motion`: rigid frame realignment, motion table with framewise displacement |
| `preprocessing.smoothing` | `smooth_to_resolution`: Gaussian smoothing to a common effective FWHM |
| `registration` | `coregister` (PET to T1w), `register_to_template`, `apply_transforms`, `labels_to_pet` |
| `pvc.gtm` | `gtm`: geometric transfer matrix, corrected regional values with recovery and condition number |
| `pvc.voxelwise` | `muller_gartner`, `rbv`, `iterative_yang`: voxel-wise partial-volume correction |
| `quant.static.suv` | `compute_suv`: SUVbw, SUL (Janmahasatian or James LBM), SUVbsa (Du Bois) |
| `segmentation.labels` | Label images on the PET grid (`labels_to_grid`), named FreeSurfer reference regions, erosion in mm, BIDS/FreeSurfer label tables |
| `quant.static.suvr` | `compute_suvr`: SUVR against a named region, label ids or a mask, with a QC overlay |
| `quant.static.regional` | `regional_table`: n, volume, mean, SD, median, min, max per label and merged region (TSV) |
| `quant.static.zscore` | `build_normal_database`, `zscore_map` (voxel-wise), `zscore_table` (regional) |
| `quant.kinetic.tac` | `regional_tacs`: mean of every frame per label (TSV) |
| `quant.kinetic.fit` | `kinetic_table` (one model, every region), `parametric_maps` (voxel-wise) |
| `quant.kinetic.compartment` | `fit_compartment`: 1TC, 2TC, irreversible 2TC with blood volume |
| `quant.kinetic.graphical` | Patlak, Logan, MA1, Logan reference, MRTM, MRTM2 (vectorised) |
| `quant.kinetic.reference` | SRTM (nonlinear, basis functions), SRTM2 |
| `oncology.segmentation` | `segment_lesions`: fixed SUV, % SUVmax in VOIs, PERCIST or liver-based thresholds; connected lesions |
| `oncology.metrics` | `lesion_table`: SUVmax, SUVmean, SUVpeak (1 mL sphere), MTV, TLG per lesion; total MTV/TLG, Dmax |
| `oncology.percist` | `percist`: PERCIST 1.0 response (CMR, PMR, SMD, PMD) with liver and uptake-time checks |
| `oncology.deauville` | `deauville`: semi-quantitative Deauville score per lesion and scan, qPET |
| `qc.overlay`, `qc.report` | Mask outlines over PET slices (PNG); self-contained HTML reports |

Top-level names load lazily: `from pet_suite import average_frames` works, and
`import pet_suite` does not import ANTs until a function needs it.

**Command line:** `pet-suite dicom`, `frames`, `decay`, `suv`, `suvr`,
`regions`, `motion`, `smooth`, `coreg`, `template`, `warp`, `labels2pet`,
`pvc`, `tacs`, `kinetic`, `parametric`, `lesions`, `percist`, `deauville`
and `run`;
`pet-suite <subcommand> --help` for each.  A typical static scan:

```bash
pet-suite dicom /data/dicom/sub01 bids/sub-01/pet/sub-01_trc-FDG_pet.nii.gz
pet-suite suv bids/sub-01/pet/sub-01_trc-FDG_pet.nii.gz --outdir derivatives/suv
```

and an amyloid SUVR: correct motion, average the tracer's window, coregister
to the T1w, bring the FreeSurfer `aseg` onto the PET grid, then measure:

```bash
pet-suite motion sub-01_trc-PiB_pet.nii.gz --start 120 --outdir derivatives/mc
pet-suite frames derivatives/mc/sub-01_trc-PiB_desc-mc_pet.nii.gz --tracer-window \
    --outdir derivatives/static
pet-suite coreg derivatives/static/sub-01_trc-PiB_desc-avg_pet.nii.gz sub-01_T1w.nii.gz \
    --outdir derivatives/reg
pet-suite labels2pet aseg.nii.gz derivatives/static/sub-01_trc-PiB_desc-avg_pet.nii.gz \
    --pet-to-t1 derivatives/reg/sub-01_trc-PiB_from-pet_to-T1w_mode-image_xfm.mat \
    --outdir derivatives/reg
pet-suite suvr derivatives/static/sub-01_trc-PiB_desc-avg_pet.nii.gz \
    --labels derivatives/reg/aseg_desc-petgrid.nii.gz --reference whole_cerebellum \
    --outdir derivatives/suvr
pet-suite regions derivatives/suvr/sub-01_trc-PiB_desc-SUVR_pet.nii.gz \
    derivatives/reg/aseg_desc-petgrid.nii.gz --label-table FreeSurferColorLUT.txt \
    --outdir derivatives/suvr
```
<!-- --8<-- [end:overview] -->

---

## Cohort pipelines and parallel fitting
<!-- --8<-- [start:pipelines] -->

### Running a study: `pet-suite run`

Describe the steps once in a YAML file and run them for every subject and
session of a BIDS dataset ([`examples/pipeline.yaml`](https://github.com/rajjjiiiiiii/pet_suite/blob/master/examples/pipeline.yaml)):

```yaml
name: static-images
root: /data/study                     # BIDS dataset: sub-*/[ses-*/]...
steps:
  - name: amyloid
    function: preprocessing.frames.average_frames
    inputs:  {input_image: "{subject_dir}/pet/{prefix}_trc-PiB_pet.nii.gz"}
    params:  {start: 3000, end: 4200}     # 50–70 min after injection
```

```bash
pet-suite run pipeline.yaml --dry-run            # check functions, arguments and input files
pet-suite run pipeline.yaml --jobs 4             # 4 subjects at a time
pet-suite run pipeline.yaml --participant 01 07  # just these subjects
pet-suite run pipeline.yaml --force              # rerun finished steps too
```

- **Checked before anything runs:** unknown functions, misspelled or missing
  arguments, and unknown `{placeholders}` stop the run with a list of problems.
- **Outputs** go to `<root>/derivatives/pet-suite/<subject>[/<session>]/<step>/`,
  with a BIDS `dataset_description.json`, a copy of the pipeline file, and a
  per-subject `pipeline.log`.
- **Provenance and resume:** each finished step writes `provenance.json`
  (version, git commit, parameters, input SHA-256s).  A rerun skips steps whose
  function, settings and input files are unchanged.
- **Missing scans** mark that step `missing` for that subject; other steps and
  subjects carry on.  A failing step is recorded as `failed` with its error.
- **Summary:** `pipeline_summary.tsv` lists every subject × step with its status,
  run time and output folder.

The same from Python: `Pipeline.from_yaml("pipeline.yaml").run(jobs=4)` returns
the summary as a DataFrame (`from pet_suite.pipeline import Pipeline`).

### Parallel voxel-wise fits

`pet_suite.core.parallel.map_voxels` runs an independent per-voxel function on
all CPU cores with results identical to a serial run.  Kinetic-model fits will
use it.  Control the number of worker processes with an `n_jobs=` argument or
the `PET_SUITE_N_JOBS` environment variable (`1` = serial).
<!-- --8<-- [end:pipelines] -->

---

## Installation
<!-- --8<-- [start:install] -->

**Requirements:** Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/)

```bash
uv sync                         # core
uv sync --extra dev             # + tests, linting, pre-commit
uv sync --extra notebook        # + JupyterLab
uv sync --extra docs            # + documentation site: uv run mkdocs serve
uv sync --all-extras            # everything
```

Or run `./setup.sh` (installs uv if needed, syncs from `uv.lock`, installs the
pre-commit hooks and registers a `pet_suite` Jupyter kernel).
<!-- --8<-- [end:install] -->

---

## Methods
<!-- --8<-- [start:methods] -->

### Frame timing and static images

Dynamic PET frames are described by their PET-BIDS sidecar keys
`FrameTimesStart` and `FrameDuration` (seconds from `TimeZero`, usually the
injection).  `FrameTiming` validates them (equal lengths, positive durations,
increasing, non-overlapping) and gives frame ends and mid-times.

`average_frames` makes a static image from the frames lying **entirely** inside
a time window, weighting each by its duration:

$$
\bar{C} = \frac{\sum_i C_i\,\Delta t_i}{\sum_i \Delta t_i}
$$

For activity-concentration images this is the mean concentration over the
window.  Frames straddling a window edge are left out, so the image never
covers more time than asked for.

```python
from pet_suite.preprocessing.frames import average_frames

res = average_frames("sub-01_trc-PiB_pet.nii.gz", "derivatives/static",
                     start=3000, end=4200)
res["frames"], res["window"], res["path"]
```

The output, `sub-01_trc-PiB_desc-avg_pet.nii.gz`, keeps the input geometry;
its sidecar carries the window as one frame, the frames used, the input's
units and tracer, and provenance.

### PET DICOM to NIfTI and PET-BIDS

`pet_dicom_to_nifti` (`pet-suite dicom`) reads one classic PET series
(searched recursively; other files skipped) and writes NIfTI plus a sidecar:

| Sidecar key | From |
|---|---|
| `TimeZero`, `InjectionStart` = 0 | radiopharmaceutical start (date)time, or `injection_time=` |
| `FrameTimesStart`, `FrameDuration`, `ScanStart` | each frame's acquisition time − injection; `ActualFrameDuration` |
| `ImageDecayCorrected`, `ImageDecayCorrectionTime` | `DecayCorrection` `START` (series start / `DecayCorrectionDateTime`), `ADMIN` (injection), `NONE` |
| `DecayCorrectionFactor` | per-frame `DecayFactor` |
| `Units` | `Units` (`BQML` → `Bq/mL`) |
| `TracerName`, `TracerRadionuclide` | `Radiopharmaceutical` (normalised via the tracer registry), radionuclide code |
| `InjectedRadioactivity` (MBq), `RadionuclideHalfLife` | `RadionuclideTotalDose`, `RadionuclideHalfLife` |
| `BodyWeight` (kg) | `PatientWeight` |

Each slice is scaled by its own `RescaleSlope`/`RescaleIntercept`.  Geometry
(oblique included) comes from `ImageOrientationPatient`,
`ImagePositionPatient` and `PixelSpacing`; dynamic series are split into frames
by `ImageIndex` (or acquisition time).  No patient identifiers are copied.  The
result lists required PET-BIDS keys DICOM cannot supply (e.g.
`ModeOfAdministration`, `InjectedMass`), to fill in with `extra_metadata=`.

### Decay correction

For a frame over `[s, s + Δ]` measured without decay correction, the factor to
a reference time `t_ref` is

$$
f = e^{\lambda (s - t_\mathrm{ref})}\,\frac{\lambda \Delta}{1 - e^{-\lambda \Delta}},
\qquad \lambda = \frac{\ln 2}{T_{1/2}},
$$

decay to the frame start plus the average decay within the frame.
`set_decay_correction` (`pet-suite decay`) reads the current state from the
sidecar and applies, removes, or moves the correction (moving it needs no frame
timing: every frame scales by `exp(λ (t_old − t_new))`).  The half-life comes
from `half_life=`, else the DICOM `RadionuclideHalfLife`, else the radionuclide.

### SUV

$$
\mathrm{SUV} = \frac{C}{D_\mathrm{ref} / N},
\qquad D_\mathrm{ref} = D\, e^{-\lambda (t_\mathrm{ref} - t_\mathrm{inj})}
$$

`C` is the decay-corrected concentration (Bq/mL) and `D_ref` the dose decayed
to the image's decay-correction reference time, so the result does not depend
on whether the scanner corrected to scan start or injection.  `N` is body
weight (SUVbw, g/mL), lean body mass (SUL, g/mL; Janmahasatian by default,
James optional) or body surface area (SUVbsa, cm²/mL; Du Bois).  Dose, weight,
units and timing come from the sidecar unless given; height and sex (for SUL,
SUVbsa) must be given.

```python
from pet_suite.io.pet_dicom import pet_dicom_to_nifti
from pet_suite.quant.static.suv import compute_suv

res = pet_dicom_to_nifti("dicom/sub-01", "bids/sub-01/pet/sub-01_trc-FDG_pet.nii.gz")
suv = compute_suv(res["path"], "derivatives/suv")
sul = compute_suv(res["path"], "derivatives/suv", normalization="lbm",
                  height_cm=175, sex="M")
```

### Motion correction

`correct_motion` (`pet-suite motion`) registers each frame rigidly (6
parameters, Mattes mutual information over every voxel, fixed seed) to a
reference and resamples it.  The default reference is the duration-weighted
mean of the registered frames; `"last"` or a frame index also work.  Early,
short, blood-pool-dominated frames register poorly: frames starting before
`start` seconds are not registered and take the transform of the first
registered frame (`early="nearest"`) or stay as acquired (`early="none"`).
`smooth_fwhm_mm` smooths frames for the registration only.  The motion table
(`…_desc-mc_motion.tsv`) lists per frame the translations (mm) and rotations
(rad) in ANTs' LPS space and the framewise displacement

$$
\mathrm{FD}_i = \sum |\Delta t| + r \sum |\Delta \theta|, \quad r = 50\ \mathrm{mm}
$$

(Power 2012).  Registration corrects motion *between* frames only; it does not
fix attenuation-map mismatch, which needs reconstruction.

### Smoothing to a common resolution

Gaussian blurs add in quadrature, so `smooth_to_resolution`
(`pet-suite smooth`) reaches a target FWHM $t$ from the scanner's $n$ with a
kernel of FWHM $\sqrt{t^2 - n^2}$ per voxel axis (Joshi 2009; ADNI uses
8 mm).  Non-finite voxels are left out of the average and stay non-finite.
An image already coarser than the target is refused, not sharpened.

### Registration

```
PET --coregister (rigid)--> T1w --register_to_template (SyN)--> template
```

`coregister` (`pet-suite coreg`) fits a rigid transform from a static PET
image to the subject's T1w with mutual information and writes
`…_from-pet_to-T1w_mode-image_xfm.mat` plus the PET on the T1w grid
(`space-T1w`) for checking.  `register_to_template` (`pet-suite template`)
writes the forward and inverse composite transforms
(`…_from-T1w_to-MNI152_mode-image_xfm.h5` and `…_from-MNI152_to-T1w…`); each
holds the whole affine + SyN chain.  pet_suite ships no templates.

`apply_transforms` (`pet-suite warp`) takes transforms in the order the image
travels: PET to MNI is `[pet_to_T1w, T1w_to_MNI]`.  A linear transform can be
used backwards, `(path, True)` (`--inverse-transform`); a nonlinear one cannot,
so use the inverse file.  `labels_to_pet` (`pet-suite labels2pet`) does the
common case: FreeSurfer labels in T1w space, or an atlas in template space
(`template_to_t1=` the inverse transform), onto the PET grid with
nearest-label interpolation, reporting labels too small to survive.
Without an MRI, register a static PET image straight to a PET template of the
same tracer (`from_space="pet"`, usually `type_of_transform="Affine"`).

Results repeat exactly when ANTs runs single-threaded
(`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`); with several threads, transforms
can differ slightly between runs.

### Partial-volume correction

The scanner's point-spread function (PSF) mixes activity between nearby
regions: small or thin hot regions (cortex, hippocampus) read low, and cold
ones next to hot ones read high.  `pet_suite.pvc` (`pet-suite pvc`) corrects
this with a label image on the PET grid that covers every region with
activity (label 0, everything unlabelled, is a region too) and a Gaussian PSF
(FWHM in mm; by default `EffectiveResolutionFWHM_mm` from the sidecar, as
written by `smooth_to_resolution`).  The PSF model treats the outside of the
image as zero.

- **GTM** (Rousset 1998): with $B$ the PSF blur, observed regional means are
  $t_i = \sum_j W_{ij} c_j$, $W_{ij}$ = mean over region $i$ of
  $B(\mathrm{mask}_j)$; solving gives corrected regional values $c$.  The
  table (`…_desc-GTM_regions.tsv`) lists observed, corrected and recovery
  (observed / corrected) per label; the sidecar records the condition number
  of $W$ (large: small or similar regions amplify noise).
- **Müller-Gärtner** (1992): grey-matter voxels only,
  $(I - \sum_{j \notin GM} c_j B(\mathrm{mask}_j)) / B(GM)$, with the
  non-grey-matter values $c_j$ from GTM; NaN outside grey matter and where
  $B(GM)$ < `min_gm` (default 0.1).  Grey matter defaults to FreeSurfer cortex
  (3, 42 and aparc 1000–2999).
- **RBV** (Thomas 2011): $I \cdot S / B(S)$ with $S$ the piecewise-constant
  image of GTM values; corrects every region and keeps within-region detail.
- **Iterative Yang** (Erlandsson 2012): RBV with $S$ from the regional means of
  the current estimate, repeated (`iterations`, default 10); no matrix
  inversion, slower to converge for small regions.

On the synthetic phantoms (blurred with the modelled PSF) GTM, RBV and
Müller-Gärtner with uniform grey matter recover the true values to numerical
precision.  On real data the results depend on the PSF value and on the
labels: labels at PET resolution model region boundaries coarsely, and a
wrong FWHM biases small regions (too small under-corrects, too large
over-corrects).  Correction amplifies noise.

### Kinetic modelling

`pet_suite.quant.kinetic` fits models to decay-corrected dynamic images.
Times are in minutes and rate constants in 1/min.  Models are evaluated on a
1-second grid and averaged over each frame, so short early frames and long
late frames are treated consistently; convolutions with exponentials are
exact for inputs that are linear between samples.  Fits are weighted by frame
duration by default.

```bash
pet-suite tacs sub-01_trc-X_pet.nii.gz sub-01_dseg.nii.gz --label-table dseg.tsv --outdir out
pet-suite kinetic out/sub-01_trc-X_tacs.tsv --method 2tc --blood sub-01_recording-*_blood.tsv
pet-suite kinetic out/sub-01_trc-X_tacs.tsv --method srtm --reference cerebellum
pet-suite parametric sub-01_trc-X_pet.nii.gz --method logan --t-star 30 --blood sub-01_blood.tsv
```

- **Input function** (`read_blood`): PET-BIDS `*_blood.tsv` files, several
  recordings combined (e.g. an autosampler and manual samples).  Parent
  plasma = plasma × `metabolite_parent_fraction` (interpolated, 1 at t = 0);
  units from the sidecars, converted to Bq/mL; whole blood for the blood
  volume term (plasma if absent).  `image_derived_input` takes the mean of a
  vessel mask per frame: whole blood, with no partial-volume, metabolite or
  plasma/blood correction.
- **Compartment models** (`1tc`, `2tc`, `2tci`): bounded weighted nonlinear
  least squares from several starts, fitting the blood volume vB unless
  fixed.  Outputs K1…k4, vB, VT (1TC: K1/k2; 2TC: K1/k2 (1 + k3/k4)), Ki for
  2TCi (K1 k3/(k2 + k3)), standard errors and AIC.  A 2TC VT is NaN when the
  fitted k4 is ~0; compare AIC across models.
- **Graphical methods** with plasma input: Patlak (Ki), Logan (VT), MA1 (VT);
  only frames with mid-time ≥ `t_star` are used.  Logan VT is biased low with
  noise, increasingly so at voxel level; MA1 is less affected.
- **Reference tissue**: SRTM (nonlinear for regions, basis functions for maps:
  100 k2a values from 0.006 to 0.6 /min; `at_bound` marks fits at a grid
  limit), SRTM2 and MRTM2 with fixed k2' (from MRTM or SRTM in a high-binding
  region), MRTM, Logan reference (DVR).  BPND assumes the reference region has
  no specific binding.
- **Parametric maps** for the linear and basis-function methods, one NIfTI
  per output (`…_desc-LoganVT_pet.nii.gz`, `…_desc-SRTMBPND_pet.nii.gz`).

Compartment and plasma-input methods need the image and the blood in
activity-concentration units (Bq/mL, kBq/cc …); SUV images cannot be used.
Reference methods need no units.  Images marked not decay corrected are
refused.

### Oncology

`pet_suite.oncology` works on static SUV images (SUL for PERCIST), as written
by `pet-suite suv`.

```bash
pet-suite lesions sub-01_desc-SUL_pet.nii.gz --method fixed --threshold 4 --exclude brain_bladder.nii.gz --outdir out
pet-suite lesions sub-01_desc-SUL_pet.nii.gz --method percent_max --threshold 41 --voi boxes.nii.gz --outdir out
pet-suite percist ses-1_desc-SUL_pet.nii.gz ses-2_desc-SUL_pet.nii.gz --baseline-liver 60,80,45 --followup-liver 61,79,45
pet-suite deauville ses-2_desc-SUVbw_pet.nii.gz --lesions out/..._dseg.nii.gz --mediastinum 70,90,60 --liver 60,80,45
```

- **Segmentation** (`segment_lesions`): voxels above a fixed SUV (2.5, 4.0),
  above a percentage of SUVmax within a volume of interest per lesion
  (41 %, keeping the connected part with the maximum), above the PERCIST
  threshold 1.5 × liver mean + 2 SD, or above a multiple of liver mean.
  Connected voxels (26-connectivity by default) are one lesion; lesions
  below `min_volume_ml` are dropped; an `exclude` mask removes organs with
  physiological uptake (brain, bladder, kidneys …), best with a margin since
  their blurred edges are hot too.  Lesion 1 has the highest SUVmax.  Writes
  a label image (`…_desc-lesions_dseg.nii.gz`), the lesion table and a QC
  overlay.
- **Metrics** (`lesion_table`): per lesion volume (MTV, mL), SUVmax, SUVmean,
  SD, SUVpeak, TLG (SUVmean × MTV), location of the maximum and centroid (scanner
  coordinates, mm); per scan the number of lesions, total MTV, total TLG and
  Dmax (largest centroid distance).  SUVpeak is the highest mean in a 1 mL
  sphere (12.4 mm) centred on a lesion voxel, with partial-voxel weights;
  excluded and NaN voxels do not count.
- **Reference regions**: masks, or spheres from a centre in voxel indices
  (`"i,j,k"`): 30 mm in the right liver lobe (PERCIST), 10 mm in the
  mediastinal blood pool.
- **PERCIST 1.0** (`percist`): SULpeak of the hottest lesion at each scan
  (lesions found at the PERCIST threshold unless given); CMR when the
  follow-up SULpeak is ≤ liver mean, PMR / PMD for a change of ≥ 30 % and
  ≥ 0.8 SUL, SMD otherwise, NE when the baseline is not measurable; new
  lesions (a reader's call) make PMD.  Warns when liver mean differs by more
  than 20 % or 0.3 SUL, uptake times by more than 15 min, or an image is not
  SUL.
- **Deauville** (`deauville`): lesion SUVmax against the mean of the
  mediastinal blood pool and liver: 2 ≤ mediastinum, 3 ≤ liver, 4 ≤ 2 × liver,
  5 above (the factor and the statistics are options); 1 with no lesion.
  qPET (lesion SUVpeak / liver mean) is reported alongside.

Threshold segmentation includes everything above the threshold, and both
response scores simplify visual criteria: check the QC images, and read the
scans.

### Label images and reference regions

Measurements happen on the PET grid.  A label image (FreeSurfer `aseg`, an
atlas) must match the PET image's shape, spacing, origin and orientation;
otherwise pet_suite refuses it rather than guessing.  `labels_to_grid`
resamples labels that are already aligned with the PET (same subject space)
onto its grid with nearest-label interpolation; it does not register (use
`labels_to_pet` for labels from the MRI).

Named reference regions use FreeSurfer `aseg` labels:

| Name | Labels |
|---|---|
| `cerebellar_gray` | 8, 47 |
| `whole_cerebellum` | 7, 8, 46, 47 |
| `brainstem` | 16 (aseg has no separate pons) |
| `cerebral_white` | 2, 41 (usually eroded) |

or give label ids, or a binary mask.  `erode_mm` erodes by physical distance
(Euclidean, voxel size aware; the volume edge counts as outside).

### SUVR

$$
\mathrm{SUVR}(x) = C(x) / \bar{C}_\mathrm{ref}
$$

`compute_suvr` (`pet-suite suvr`) divides a static image by the mean (or
median) of the reference region and records the reference value, units, voxel
count and coefficient of variation in the sidecar, plus a QC PNG of the region
over the PET.  It needs a 3-D image: average the tracer's window first.
`average_frames(..., tracer_window=True)` (`pet-suite frames --tracer-window`)
uses the standard window for the tracer in `TracerName`:

| Tracer | Window (min) | Source |
|---|---|---|
| PiB | 50–70 | Centiloid project (Klunk 2015) |
| florbetapir | 50–60 | Navitsky 2018 |
| florbetaben | 90–110 | Rowe 2017 |
| flutemetamol | 90–110 | Battle 2018 |
| NAV4694 | 50–70 | Rowe 2016 |
| flortaucipir | 80–100 | prescribing information |
| MK-6240 | 90–110 | common practice |

Check these against your study protocol.

### Regional tables

`regional_table` (`pet-suite regions`) gives, per label and per merged region
(`regions={"cortex": [3, 42]}`), the voxel count, volume (mL), mean, SD (n−1),
median, minimum and maximum of the finite values.  Merged regions pool voxels
(a voxel-weighted mean).  Names come from a BIDS `*_dseg.tsv` or a FreeSurfer
colour LUT.  The TSV gets a JSON sidecar with units and provenance.

### Z-scores

`build_normal_database` makes voxel-wise mean and SD (n−1) images from at least
three controls on one grid and in one unit; `zscore_map` gives
`z = (v − μ) / σ` (NaN where σ is not above `min_sd`, optionally masked).
`zscore_table` does the same for regional tables, matching regions by name.
Negative z means lower uptake than the controls.  Controls and subject must
match in tracer, window, reconstruction, reference region and space.

### QC

`plot_overlay` draws a mask outline over three orthogonal PET slices through
the mask's centre (voxel grid, aspect-correct).  `write_report` writes a
self-contained HTML page (figures embedded) from sections of text, figures and
tables.
<!-- --8<-- [end:methods] -->

---

## Versioning, provenance and releases
<!-- --8<-- [start:versioning] -->

**Version numbers** are never edited by hand. They come from git tags via
`hatch-vcs`:

| Checkout state | `pet_suite.__version__` |
|---|---|
| exactly on tag `v0.1.0` | `0.1.0` |
| 3 commits after `v0.1.0` | `0.1.1.dev3+g<hash>` |
| uncommitted changes | `…+g<hash>.d<date>` |

**Provenance.** Every CLI run writes `<outdir>/provenance_<subcommand>.json`
(suite version, git commit, dirty flag, all arguments, SHA-256 of input files,
Python and dependency versions). Images written with `pet_suite.core.save_nifti`
carry the same block in their JSON sidecar.

```python
from pet_suite.core import build_provenance, save_nifti
prov = build_provenance(step="my_study.static", inputs=["sub-01_pet.nii.gz"],
                        parameters={"start": 3000, "end": 4200})
save_nifti(static, "out/sub-01_desc-avg_pet.nii.gz", reference="sub-01_pet.nii.gz",
           sidecar={"Units": "Bq/mL"}, provenance=prov)
```

**Releasing**

1. In a release-notes pull request, move the `[Unreleased]` notes in
   `CHANGELOG.md` under a new `[X.Y.Z] - date` heading and add its compare link.
2. Merge it, then tag the merge commit: `git tag -a vX.Y.Z -m "pet-suite X.Y.Z"`,
   and push the tag.
3. CI builds the wheel, checks its version matches the tag, and publishes the
   documentation site to GitHub Pages.
4. Locally, run `uv sync --extra dev --extra docs --reinstall-package pet-suite`
   so the installed metadata picks up the new version.

**Development hooks:** `uv run pre-commit install` (ruff, notebook output
stripping, and a guard against committing NIfTI, DICOM, ECAT, Analyze and
MINC files).
<!-- --8<-- [end:versioning] -->

---

## Testing
<!-- --8<-- [start:testing] -->

```bash
uv run pytest                 # everything
uv run pytest -m "not slow"   # skip the slower end-to-end runs
uv run ruff check src tests && uv run ruff format --check src tests
uv run mkdocs build --strict  # docs (needs --extra docs)
```

| Test file | Covers |
|---|---|
| `test_core.py` | versioning, lazy exports, provenance, core I/O, CLI wiring |
| `test_parallel.py` | `map_voxels` parallel results equal serial ones |
| `test_frames.py` | frame timing validation, window selection, weighted averaging, outputs |
| `test_tracers_units.py` | radionuclide and tracer spellings, half-life resolution, unit conversion |
| `test_decay.py` | decay factors recover the activity at reference; apply / re-reference / remove round trip |
| `test_suv.py` | SUVbw, SUL, SUVbsa against hand calculations; refusing incomplete inputs |
| `test_static_quant.py` | label phantom: grid checks, erosion in mm, label tables, `labels_to_grid`, SUVR (named, ids, mask, eroded, median), tracer windows, regional tables, normal database and z-scores, CLI |
| `test_qc.py` | overlay PNGs (backend untouched), HTML reports (embedded, escaped) |
| `test_pet_dicom.py` | synthetic oblique 2-frame series: values, per-slice scaling, geometry (vs ANTs and nibabel), timing, decay modes, CLI chain |
| `test_pipeline.py` | subject discovery, validation, resume, summary, CLI |
| `test_docs.py` | every module is in the API reference; README sections exist |
| `test_examples.py` | examples and README samples match the real API; self-contained examples run |

CI runs lint, the tests on Python 3.12/3.13 × Ubuntu/macOS, a strict docs
build, and a package build.
<!-- --8<-- [end:testing] -->

---

## Dependencies
<!-- --8<-- [start:dependencies] -->

| Package | Used for |
|---|---|
| numpy, scipy | numerics |
| antspyx | NIfTI I/O with full geometry; registration |
| nibabel | header inspection |
| pydicom | PET DICOM reading |
| matplotlib | QC figures |
| pandas | pipeline summaries, regional tables |
| joblib | parallel voxel-wise fits |
| pyyaml | pipeline files |

Exact versions are pinned in `uv.lock`.
<!-- --8<-- [end:dependencies] -->

---

## Known limitations
<!-- --8<-- [start:limitations] -->

- Registration is checked on synthetic images only; inspect the
  `space-T1w` PET image (or an overlay) for every subject.
- Motion correction is frame-to-reference only: no correction within frames
  and no attenuation-map realignment.
- Multi-threaded ANTs runs are not bit-for-bit repeatable; set
  `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1` when that matters.
- Smoothing FWHMs are along the voxel axes; for oblique images with
  anisotropic resolution these are not the scanner axes.
- Kinetic modelling: no delay or dispersion fitting of the input function,
  no metabolite model fitting (parent fractions are interpolated), no
  plasma/blood ratio model; the image-derived input is uncorrected whole
  blood.  Compartment models are regional only (no voxel-wise 1TC/2TC maps),
  and there are no spectral analysis or Bayesian methods.
- Partial-volume correction works on the PET grid with a stationary Gaussian
  PSF and 3-D images; no higher-resolution label grid, no spatially varying
  PSF, no Richardson-Lucy deconvolution, no dynamic (4-D) GTM yet.
- Oncology: threshold segmentation only (no gradient-based, region-growing
  or learned segmentation); lesions are not matched between scans; PERCIST
  uses the single hottest lesion (no five-lesion sum or TLG response);
  Deauville "X" and the visual checks (blood pool for CMR) are left to the
  reader.
- No Centiloid or CenTauR conversion.
- QC slices follow the voxel grid; oblique images are not reoriented.
- DICOM: enhanced multi-frame PET objects and unevenly spaced slices are not
  read.  Frame start times come from each frame's acquisition time; check them
  against the scanner's protocol on your first series from a new scanner, as
  vendors differ in what they store there.
- ECAT 7 and other non-DICOM scanner formats are not read yet.
- `average_frames` does not decay-correct: average decay-corrected frames.
- SUV assumes 1 g/mL tissue density (SUVbw and SUL in g/mL).
<!-- --8<-- [end:limitations] -->

---

## References
<!-- --8<-- [start:references] -->

- Norgaard M. et al. *PET-BIDS, an extension to the brain imaging data
  structure for positron emission tomography.* Sci Data 9, 65 (2022).
- Knudsen G.M. et al. *Guidelines for the content and format of PET brain data
  in publications and archives: a consensus paper.* J Cereb Blood Flow Metab
  40(8), 1576–1585 (2020).
- Boellaard R. et al. *FDG PET/CT: EANM procedure guidelines for tumour
  imaging: version 2.0.* Eur J Nucl Med Mol Imaging 42, 328–354 (2015).
- Janmahasatian S. et al. *Quantification of lean bodyweight.* Clin
  Pharmacokinet 44(10), 1051–1065 (2005).
- James W.P.T. *Research on obesity.* HMSO, London (1976).
- Du Bois D., Du Bois E.F. *A formula to estimate the approximate surface area
  if height and weight be known.* Arch Intern Med 17, 863–871 (1916).
- Klunk W.E. et al. *The Centiloid Project: standardizing quantitative amyloid
  plaque estimation by PET.* Alzheimer's & Dementia (2015).
- Fischl B. et al. *Whole brain segmentation: automated labeling of
  neuroanatomical structures in the human brain.* Neuron 33, 341–355 (2002).
- Power J.D. et al. *Spurious but systematic correlations in functional
  connectivity MRI networks arise from subject motion.* NeuroImage 59(3),
  2142–2154 (2012).
- Joshi A., Koeppe R.A., Fessler J.A. *Reducing between scanner differences in
  multi-center PET studies.* NeuroImage (2009).
- Avants B.B. et al. *Symmetric diffeomorphic image registration with
  cross-correlation: evaluating automated labeling of elderly and
  neurodegenerative brain.* Med Image Anal 12(1), 26–41 (2008).
- Rousset O.G., Ma Y., Evans A.C. *Correction for partial volume effects in
  PET: principle and validation.* J Nucl Med 39(5), 904–911 (1998).
- Müller-Gärtner H.W. et al. *Measurement of radiotracer concentration in
  brain gray matter using positron emission tomography: MRI-based correction
  for partial volume effects.* J Cereb Blood Flow Metab 12(4), 571–583 (1992).
- Thomas B.A. et al. *The importance of appropriate partial volume correction
  for PET quantification in Alzheimer's disease.* Eur J Nucl Med Mol Imaging
  38, 1104–1119 (2011).
- Erlandsson K. et al. *A review of partial volume correction techniques for
  emission tomography and their applications in neurology, cardiology and
  oncology.* Phys Med Biol 57(21), R119–R159 (2012).
- Mattes D. et al. *PET-CT image registration in the chest using free-form
  deformations.* IEEE Trans Med Imaging 22(1), 120–128 (2003).
- Feng D., Huang S.-C., Wang X. *Models for computer simulation studies of
  input functions for tracer kinetic modeling with positron emission
  tomography.* Int J Biomed Comput 32(2), 95–110 (1993).
- Patlak C.S., Blasberg R.G., Fenstermacher J.D. *Graphical evaluation of
  blood-to-brain transfer constants from multiple-time uptake data.* J Cereb
  Blood Flow Metab 3(1), 1–7 (1983).
- Logan J. et al. *Graphical analysis of reversible radioligand binding from
  time-activity measurements applied to [N-11C-methyl]-(-)-cocaine PET
  studies in human subjects.* J Cereb Blood Flow Metab 10(5), 740–747 (1990).
- Logan J. et al. *Distribution volume ratios without blood sampling from
  graphical analysis of PET data.* J Cereb Blood Flow Metab 16(5), 834–840
  (1996).
- Ichise M., Toyama H., Innis R.B., Carson R.E. *Strategies to improve
  neuroreceptor parameter estimation by linear regression analysis.* J Cereb
  Blood Flow Metab 22(10), 1271–1281 (2002).
- Ichise M. et al. *Linearized reference tissue parametric imaging methods:
  application to [11C]DASB positron emission tomography studies of the
  serotonin transporter in human brain.* J Cereb Blood Flow Metab 23(9),
  1096–1112 (2003).
- Lammertsma A.A., Hume S.P. *Simplified reference tissue model for PET
  receptor studies.* NeuroImage 4(3), 153–158 (1996).
- Gunn R.N. et al. *Parametric imaging of ligand-receptor binding in PET using
  a simplified reference region model.* NeuroImage 6(4), 279–287 (1997).
- Wu Y., Carson R.E. *Noise reduction in the simplified reference tissue model
  for neuroreceptor functional imaging.* J Cereb Blood Flow Metab 22(12),
  1440–1452 (2002).
- Wahl R.L., Jacene H., Kasamon Y., Lodge M.A. *From RECIST to PERCIST:
  evolving considerations for PET response criteria in solid tumors.* J Nucl
  Med 50(Suppl 1), 122S–150S (2009).
- O J.H., Lodge M.A., Wahl R.L. *Practical PERCIST: a simplified guide to PET
  response criteria in solid tumors 1.0.* Radiology 280(2), 576–584 (2016).
- Barrington S.F. et al. *Role of imaging in the staging and response
  assessment of lymphoma: consensus of the International Conference on
  Malignant Lymphomas Imaging Working Group.* J Clin Oncol 32(27), 3048–3058
  (2014).
- Hasenclever D. et al. *qPET — a quantitative extension of the Deauville
  scale to assess response in interim FDG-PET scans in lymphoma.* Eur J Nucl
  Med Mol Imaging 41, 1301–1308 (2014).
- Barrington S.F. et al. *Automated segmentation of baseline metabolic total
  tumor burden in diffuse large B-cell lymphoma: which method is most
  successful?* J Nucl Med 62(3), 332–337 (2021).
- Cottereau A.-S. et al. *18F-FDG PET dissemination features in diffuse large
  B-cell lymphoma are predictive of outcome.* J Nucl Med 61(1), 40–45 (2020).
- DICOM PS3.3, C.8.9.4 *PET Image Module* (Units, DecayCorrection,
  DecayFactor, ImageIndex, ActualFrameDuration).
<!-- --8<-- [end:references] -->

---

## License

BSD 3-Clause; see [LICENSE](LICENSE).
