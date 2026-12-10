# Changelog

All notable changes to pet-suite are recorded here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the project uses [Semantic Versioning](https://semver.org/):

- **MAJOR** — a public function/class is removed or renamed, or its outputs change meaning.
- **MINOR** — new modules, functions or options; numerical results of existing
  methods unchanged.
- **PATCH** — bug fixes.  If a fix changes numerical outputs, say so explicitly here.

Version numbers come from git tags (`vX.Y.Z`); see "Releasing" in the README.
Before 1.0, minor releases may still change the public API; each such change is
listed here.

## [Unreleased]

## [0.7.0] - 2026-12-09

Oncology.

### Added
- `pet_suite.oncology.segmentation.segment_lesions` (`pet-suite lesions`):
  threshold lesion segmentation on SUV images (fixed SUV, % of SUVmax within
  volumes of interest, PERCIST threshold, multiple of liver mean), connected
  lesions numbered by SUVmax, minimum volume, exclusion mask; label image,
  lesion table and QC overlay.
- `pet_suite.oncology.metrics`: `lesion_table` / `lesion_stats` with
  SUVmax, SUVmean, SUVpeak (1 mL sphere with partial-voxel weights), MTV,
  TLG, location and centroid per lesion, and total MTV, TLG and Dmax.
- `pet_suite.oncology.reference`: liver and blood-pool reference regions
  from masks or spheres.
- `pet_suite.oncology.percist.percist` (`pet-suite percist`): PERCIST 1.0
  response with liver, uptake-time and normalisation checks.
- `pet_suite.oncology.deauville.deauville` (`pet-suite deauville`):
  semi-quantitative Deauville five-point score per lesion and scan, qPET.
- `examples/07_oncology.py`.

## [0.6.0] - 2026-12-09

Kinetic modelling.

### Added
- `pet_suite.io.blood`: `read_blood` reads PET-BIDS `*_blood.tsv` files
  (several recordings combined, units from the sidecars, parent fraction
  applied) into an input function; `image_derived_input` takes the mean of a
  vessel mask per frame.
- `pet_suite.quant.kinetic.tac.regional_tacs` (`pet-suite tacs`): mean of
  every frame per label and merged region, as a TSV with frame timing.
- `pet_suite.quant.kinetic.compartment`: 1TC, 2TC and irreversible 2TC fits
  with a plasma input and blood volume; VT, Ki, standard errors, AIC.
- `pet_suite.quant.kinetic.graphical`: Patlak, Logan, MA1, Logan reference,
  MRTM and MRTM2, vectorised over voxels.
- `pet_suite.quant.kinetic.reference`: SRTM (nonlinear and basis functions)
  and SRTM2.
- `pet_suite.quant.kinetic.fit`: `kinetic_table` (`pet-suite kinetic`) fits
  one method to every region of a TAC table; `parametric_maps`
  (`pet-suite parametric`) writes voxel-wise maps.
- `pet_suite.quant.kinetic.models`: input functions, frame timing in minutes,
  exact convolution with exponentials, frame averaging, Feng input.
- `examples/06_kinetic_modelling.py`.

## [0.5.0] - 2026-12-07

Partial-volume correction.

### Fixes that change existing results (please read first)
- **NaN voxels in saved images were read back as 0.** `ants.image_read`
  turns NaN into 0, so `load_image` / `load_ants` returned zeros where a
  saved map had NaN (for example a z-map outside its mask, or a control image
  with missing voxels).  Regional tables of such maps counted those voxels as
  zeros, and normal databases counted them as values.  NaNs are now restored
  from the file.  Results change only for inputs that contain NaN.

### Added
- `pet_suite.pvc.gtm.gtm` (`pet-suite pvc`): geometric transfer matrix
  correction of regional values, with recovery per region and the condition
  number of the matrix; background (label 0) is a region by default.
- `pet_suite.pvc.voxelwise` (`pet-suite pvc --method mg|rbv|iy`):
  Müller-Gärtner grey-matter correction (non-grey-matter values from GTM),
  region-based voxel-wise correction (RBV) and iterative Yang.
- PSF FWHM defaults to `EffectiveResolutionFWHM_mm` in the sidecar.
- `gaussian_smooth(..., mode=)` for the edge handling.
- `examples/05_partial_volume_correction.py`.

## [0.4.0] - 2026-12-07

MR-based preprocessing and registration.  Results of existing functions are
unchanged from 0.3.0.

### Added
- `pet_suite.preprocessing.motion` (`pet-suite motion`): rigid inter-frame
  motion correction (Mattes MI, every voxel, fixed seed) to the mean of the
  registered frames, the last frame or a frame index; early frames can be
  skipped (`start`) and take the first registered frame's transform or none;
  optional smoothing for the registration only; motion table with six
  parameters and framewise displacement.  `rigid_parameters` and
  `framewise_displacement` are copied from mri_suite.
- `pet_suite.preprocessing.smoothing` (`pet-suite smooth`):
  `smooth_to_resolution` with a quadrature kernel, `kernel_fwhm`,
  NaN-aware `gaussian_smooth`.
- `pet_suite.registration` (`pet-suite coreg`, `template`, `warp`,
  `labels2pet`): rigid PET-to-T1w `coregister`, `register_to_template` with
  composite forward/inverse transforms, `apply_transforms` along a chain in
  image order (linear transforms usable backwards, 4-D images frame by
  frame), and `labels_to_pet` for FreeSurfer labels or template atlases.
  Transform files follow `from-A_to-B_mode-image_xfm`.

### Changed
- PLAN: registration is pet_suite's own ANTs code; the planned optional
  `[mri]` dependency on mri-suite is dropped.

## [0.3.0] - 2026-12-07

Static brain quantification: SUVR, regional tables, z-scores and QC reports.
Results of existing functions are unchanged from 0.2.0.

### Added
- `pet_suite.segmentation.labels`: label images checked against the PET grid
  (`check_same_grid`), `labels_to_grid` (nearest-label resampling of aligned
  images), named FreeSurfer reference regions (`cerebellar_gray`,
  `whole_cerebellum`, `brainstem`, `cerebral_white`), erosion in millimetres,
  and BIDS `dseg.tsv` / FreeSurfer LUT label tables.
- `pet_suite.quant.static.suvr.compute_suvr` (`pet-suite suvr`): SUVR against a
  named region, label ids or a mask, mean or median, optional erosion; the
  sidecar records the reference value, voxels and CV; QC overlay PNG.
- `pet_suite.quant.static.regional` (`pet-suite regions`): per-label and
  merged-region statistics as TSV with a JSON sidecar.
- `pet_suite.quant.static.zscore`: `build_normal_database`, voxel-wise
  `zscore_map` and regional `zscore_table`.
- `pet_suite.qc`: `plot_overlay` (PNG, Agg canvas only) and `write_report`
  (self-contained HTML).
- Standard SUVR windows for amyloid and tau tracers in the tracer registry
  (`Tracer.suvr_window_min`, `SUVR_WINDOW_SOURCES`), and
  `average_frames(..., tracer_window=True)` / `pet-suite frames --tracer-window`.
- `examples/03_suvr_regions_zscores.py`.
- Dependency: `matplotlib>=3.8`.

## [0.2.0] - 2026-12-07

PET I/O and units, decay correction and SUV.  Results of `average_frames`
are unchanged from 0.1.0.

### Added
- `pet_suite.core.tracers`: radionuclide half-lives (C-11, N-13, O-15, F-18,
  Cu-64, Ga-68, Rb-82, Zr-89, I-124) and a tracer registry with aliases;
  lookups accept PET-BIDS, DICOM and free-text spellings (`"^18^Fluorine"`,
  `"[18F]AV-45"`).  `resolve_half_life` prefers the scanner's value.
- `pet_suite.core.units`: activity, activity-concentration and mass units.
- `pet_suite.io.pet_dicom.pet_dicom_to_nifti` (`pet-suite dicom`): PET DICOM
  series to 3-D/4-D NIfTI with a PET-BIDS sidecar — per-slice rescaling,
  oblique geometry, frame splitting, frame timing from injection, decay-
  correction state, tracer, radionuclide, dose and body weight; reports the
  required PET-BIDS keys DICOM cannot supply.  No patient identifiers copied.
- `pet_suite.preprocessing.decay.set_decay_correction` (`pet-suite decay`):
  apply, remove or re-reference decay correction, with per-frame factors.
- `pet_suite.quant.static.suv.compute_suv` (`pet-suite suv`): SUVbw, SUL
  (Janmahasatian or James lean body mass) and SUVbsa (Du Bois), with the dose
  decayed to the image's decay-correction reference time.
- `core.io.derivative_name` for BIDS `desc-` output names.
- `examples/02_decay_and_suv.py`.
- Dependency: `pydicom>=2.3`.

### Changed
- `average_frames` now keeps the whole input sidecar (dose, weight,
  decay-correction time and so on) except per-frame keys, so its output can go
  straight into `compute_suv`.  Numerical output unchanged.

## [0.1.0] - 2026-12-07

First release: the project scaffold and frame handling.

### Added
- **Project scaffold**, modelled on mri-suite 3.5.1: uv + hatch-vcs packaging,
  `setup.sh`, pre-commit hooks (ruff, nbstripout, a guard against committing
  NIfTI/DICOM/ECAT/Analyze/MINC files; ruff pinned to the locked version), CI (lint, tests on Python 3.12/3.13 ×
  Ubuntu/macOS, strict docs build, wheel build with tag/version check, Pages
  deploy), MkDocs site, BSD 3-Clause license.
- `pet_suite.core`: geometry-preserving NIfTI I/O with JSON sidecars,
  provenance records, and `map_voxels` for parallel per-voxel fits
  (`PET_SUITE_N_JOBS`), copied from `mri_suite.core`.
- `pet_suite.pipeline`: YAML cohort pipelines over BIDS datasets
  (`pet-suite run`), with validation before running, per-step provenance and
  resume.
- `pet_suite.preprocessing.frames`: `FrameTiming` (PET-BIDS `FrameTimesStart` /
  `FrameDuration`, validated) and `average_frames`, the duration-weighted mean
  of the frames inside a time window; `pet-suite frames` on the command line.
- `examples/01_frame_averaging.py` and `examples/pipeline.yaml`.

[Unreleased]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/rajjjiiiiiii/pet_suite/releases/tag/v0.1.0
