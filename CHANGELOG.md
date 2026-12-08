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

[Unreleased]: https://github.com/rajjjiiiiiii/pet_suite/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/rajjjiiiiiii/pet_suite/releases/tag/v0.1.0
