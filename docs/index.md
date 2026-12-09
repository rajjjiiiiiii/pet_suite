# pet-suite

A quantitative PET analysis suite, built the same way as mri-suite: geometry-
preserving NIfTI I/O, a provenance record on every output, parallel voxel-wise
fitting and resumable YAML cohort pipelines over BIDS datasets.  It covers
PET DICOM conversion, frame timing and decay correction, SUV and SUVR,
regional tables and z-scores, motion correction and registration,
partial-volume correction, kinetic modelling, and oncology measures (lesion
segmentation, SUVpeak, MTV, TLG, PERCIST, Deauville).

--8<-- "README.md:research-use"

- **Every output is traceable.** Images carry a JSON sidecar with the suite
  version, git commit, parameters and input checksums.
  [Versioning and provenance](guide/versioning.md)
- **Images stay in the input's physical space**, including orientation.
- **Cohort runs from one file.** `pet-suite run pipeline.yaml` processes a whole
  BIDS dataset, in parallel, resumably. [Pipelines](guide/pipelines.md)

--8<-- "README.md:quickstart"

## Where next

| | |
|---|---|
| [Installation](install.md) | uv environment, extras |
| [Package overview](guide/overview.md) | module layout and what each module does |
| [Methods](guide/methods.md) | methods and usage |
| [API reference](api/core.md) | every public function, from the docstrings |
| [Changelog](changelog.md) | what changed in each version |
