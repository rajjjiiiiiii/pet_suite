# pet-suite — plan of action

A quantitative PET analysis suite built the same way as `mri_suite` (3.5.1):
same packaging, tooling, CI, docs, provenance, pipeline runner and release
process, with PET-specific science modules.

**Out of scope for now:** `../CenTauR` and `../EmoryCentiloidCenTauR` are
developed independently for another project. pet_suite does not port, copy or
depend on them; Centiloid/CenTauR are implemented here from the published
GAAIN methods if and when needed, and the two may be reconciled later.

---

## 1. What is copied from mri_suite as is (or near it)

| mri_suite piece | pet_suite counterpart | Change |
|---|---|---|
| `pyproject.toml` (hatchling + hatch-vcs, uv, ruff, mypy, pytest config, extras `dev/notebook/docs/accel`) | same | rename, PET keywords/description, drop `lmfit`-only deps until needed |
| `uv.lock`, `setup.sh` (uv sync --locked, pre-commit, Jupyter kernel) | same | kernel name `pet_suite` |
| `.gitignore`, `.pre-commit-config.yaml` (no NIfTI/DICOM, ruff, nbstripout) | same | add `*.v` (ECAT), `*.hdr/*.img`, `*.mnc` to the data block |
| `.github/workflows/ci.yml` (lint, test matrix 3.12/3.13 × ubuntu/macos, mkdocs --strict, build, tag-version check, Pages deploy) | same | `mri_suite` → `pet_suite` |
| `mkdocs.yml`, `docs/{index,install,changelog}.md`, `docs/guide/*` | same skeleton | PET nav (see §3) |
| `LICENSE` (BSD-3), README "research use only" snippet, CHANGELOG (Keep a Changelog + SemVer rules) | same | start at 0.1.0 |
| `src/<pkg>/_version.py`, lazy `__init__` with `_EXPORTS` (PEP 562) | same | |
| `core/io.py` (geometry-preserving load/save + JSON sidecar), `core/provenance.py`, `core/parallel.py`, `core/fitting.py` | same | provenance `Software: pet-suite`; sidecar adds PET-BIDS fields |
| `pipeline.py` (YAML cohort runner, spec hashing, resume) + `__main__.py` CLI dispatcher | same | PET subcommands |
| `io/bids_output.py`, `io/dicom_bridge.py` | same | PET-BIDS entities (`trc-`, `rec-`), DICOM PET tags (see §2.1) |
| `tests/conftest.py`, `tests/test_docs.py`, `tests/test_examples.py`, `tests/regression/` (phantoms + reference outputs) | same | PET phantoms |

### Decision: copy the core, or depend on mri-suite?

**Decided (phase 3): no mri-suite dependency; own core and own ANTs code.**

- `pet_suite.core` is a copy of `mri_suite.core` (small: ~900 lines), so
  provenance, sidecars and versions name pet-suite and the two can release
  independently.
- Registration (PET → T1w coregistration, T1w → template, applying
  transforms to PET, labels and atlases) is pet_suite's own thin layer on
  ANTs: the PET-specific parts (low-count frames, PET-to-MR mutual
  information, labels onto the PET grid) do not fit mri_suite's API, and a
  git dependency would tie the two release cycles.  Small validated helpers
  (`rigid_parameters`, `framewise_displacement`) are copied, as the core was.
- Anatomical labels come from FreeSurfer or atlases, not from mri_suite.
  PVC (phase 4) uses these labels as its tissue model (no own segmentation).
- Later, if both stabilise, factor the shared core into a third package
  (`neuroimg-core`). Not in scope now.

Earlier plan (dropped): an optional `pet-suite[mri]` extra calling
`mri_suite.registration`.

---

## 2. Package layout (target)

```
pet_suite/
  core/            io, provenance, fitting, parallel, units (Bq/mL, SUV factors),
                   tracers (half-lives, decay, per-tracer constants)
  pipeline         YAML cohort pipelines (`pet-suite run`)
  io/              dicom_bridge (PET DICOM → NIfTI + PET-BIDS JSON), bids_output,
                   ecat (ECAT7 .v via nibabel), blood (blood/plasma TSV)
  preprocessing/   decay (decay correction / re-referencing), frames (sum,
                   frame timing, mid-frame), motion (frame-to-frame realign),
                   coregistration (PET → T1), smoothing (to common resolution)
  pvc/             partial-volume correction: GTM, Müller-Gärtner, RBV,
                   iterative Yang, RL deconvolution
  quant/
    static/        suv (SUV, SUL, SUVbw/lbm/bsa), suvr (reference regions),
                   centiloid, centaur, zscore (vs normal database)
    kinetic/       compartment (1TC, 2TC, irreversible 2TC), graphical
                   (Patlak, Logan, MA1, MRTM/MRTM2, Logan-ref),
                   reference (SRTM, SRTM2), tac (regional TACs), fit
                   (tables, parametric maps); input in io/blood
    tau_amyloid/   staging (Braak ROIs, amyloid/tau positivity, ATN)
  oncology/        lesion segmentation (fixed/% SUVmax threshold), MTV, TLG,
                   PERCIST, Deauville
  registration/    thin wrappers to mri_suite.registration + PET templates
                   (MNI-space PET templates per tracer for MR-less pipelines)
  segmentation/    reference regions (cerebellar GM, pons, whole cerebellum,
                   eroded WM) and GAAIN / CenTauR VOIs
  simulation/      synthetic PET: TACs from compartment models, PSF blur,
                   Poisson noise, digital phantoms (for tests)
  qc/              phantom QC (NEMA IQ, Hoffman), acquisition-window checks,
                   registration overlap QC, HTML/PDF report
  analysis/        group stats, longitudinal SUVR change, uncertainty
  clinical/        study_summary (cohort tables), amyloid/tau reads (research)
```

### 2.1 PET-specific foundations (must exist before any science module)

- **Units and SUV factors**: activity units (Bq/mL, kBq/mL), injected dose,
  weight/height, injection vs scan time, decay correction status — read from
  DICOM (`RadiopharmaceuticalInformationSequence`, `DecayCorrection`,
  `Units`, `FrameReferenceTime`, `ActualFrameDuration`) and PET-BIDS JSON
  (`InjectedRadioactivity`, `FrameTimesStart`, `FrameDuration`,
  `TracerRadionuclide`, `DecayCorrectionFactor`).
- **Tracer registry** (`core/tracers.py`): radionuclide half-lives and
  per-tracer metadata (PiB, florbetapir/AV45, florbetaben, flutemetamol,
  NAV4694, flortaucipir/AV1451, MK-6240, PI-2620, FDG, ...), with acquisition
  windows and Centiloid/CenTauR coefficients. Mirrors `core/species_params.py`.
- **Frame model**: every 4-D PET image carries frame start/duration; all
  kinetic and summing code reads them from the sidecar, never assumes.

---

## 3. Phases (one PR + one release each, like mri_suite)

| Phase | Version | Content | Source to port |
|---|---|---|---|
| **0. Scaffold** | 0.1.0 | Repo, pyproject, uv.lock, setup.sh, CI, pre-commit, mkdocs skeleton, LICENSE, CHANGELOG, `_version`, lazy `__init__`, `core/{io,provenance,parallel,fitting}` copied + tests, CLI with `--version` | mri_suite |
| **1. PET I/O and units** | 0.2.0 | `core/{units,tracers}`, `io/pet_dicom` (PET DICOM → NIfTI + PET-BIDS), decay correction, frame averaging, SUV. ECAT moved to a later phase (needs real ECAT files to validate geometry) | new |
| **2. Static brain quantification** | 0.3.0 | Reference regions, SUVR, regional tables, z-scores, QC overlay + report; Centiloid/CenTauR from published GAAIN methods (optional, later) | new (CenTauR/Emory projects deliberately not used) |
| **3. MR-based preprocessing** | 0.4.0 | PET→T1 coreg, T1→template (own ANTs code), applying transform chains to PET/labels/atlases, inter-frame motion, smoothing to common resolution, MR-less template path | new; motion helpers copied from mri_suite |
| **4. Partial-volume correction** | 0.5.0 | GTM, MG, RBV, iterative Yang; validated on synthetic phantoms | new |
| **5. Kinetic modelling** | 0.6.0 | 1TC/2TC fits (reuse `core.fitting`, `core.parallel`), Patlak, Logan, MA1, SRTM/SRTM2, MRTM2, IDIF, plasma input; parametric maps | new (mirrors `mri_suite.dce` structure) |
| **6. Oncology** | 0.7.0 | Lesion segmentation, SUVmax/peak/mean, MTV, TLG, PERCIST, Deauville | new (mirrors `clinical/`) |
| **7. Cohort, QC, analysis** | 0.8.0 | YAML pipelines for amyloid/tau/FDG cohorts, NEMA/Hoffman phantom QC, group + longitudinal stats, study summary | mri_suite `pipeline`, `analysis`, `qc` |
| **8. Docs + 1.0** | 1.0.0 | Full README (module overview, examples, limitations, references), methods guide, API pages, numbered `examples/`, notebook, regression references frozen | mri_suite docs pattern |

Each phase follows mri_suite's habits: a feature branch, numbered example
script(s) in `examples/` that `tests/test_examples.py` checks, a test file per
module, docs API page, CHANGELOG entry stating whether numerical outputs
changed, then a release-notes PR and a `vX.Y.Z` tag.

---

## 4. Validation data (no imaging data in git)

- **Synthetic** (in repo, generated): compartment-model TACs, PSF-blurred
  digital phantoms for PVC and SUVR, used in fast unit tests and regression
  references (`tests/regression/`, as mri_suite).
- **External** (env var, `slow` marker, skipped in CI): GAAIN Centiloid
  calibration sets, OpenNeuro PET-BIDS datasets for kinetic models.
  Acceptance for Centiloid (if implemented): R² > 0.98 and slope ≈ 1 against
  GAAIN values.

---

## 5. Open decisions

1. **mri-suite dependency** — decided: own copied core and own ANTs registration; no mri-suite dependency (the `[mri]` extra was dropped in phase 3).
2. **GitHub repo** — `rajjjiiiiiii/pet_suite`, public, same CI/Pages setup?
3. **CenTauR / Emory projects** — kept separate for now (see top).

## 6. Status

Phase 0 done (v0.1.0). Phase 1 done (v0.2.0). Phase 2 done (v0.3.0): labels on the PET grid, SUVR, regional tables, z-scores, QC overlays and reports (no Centiloid/CenTauR). Phase 3 done (v0.4.0): motion correction, smoothing to a common resolution, PET-to-T1w coregistration, template registration, labels and atlases onto the PET grid. Phase 4 done (v0.5.0): GTM, Müller-Gärtner, RBV and iterative Yang on label images with a Gaussian PSF; Richardson-Lucy deconvolution and dynamic GTM deferred. Phase 5 done (v0.6.0): PET-BIDS blood input and a basic image-derived input; regional TACs; 1TC/2TC/2TCi fits; Patlak, Logan, MA1, Logan reference, MRTM, MRTM2; SRTM and SRTM2 (basis functions); parametric maps for the linear and basis methods. Deferred: input delay/dispersion fitting, metabolite and plasma/blood models, IDIF partial-volume correction, voxel-wise compartment maps, spectral analysis. Phase 6 done (v0.7.0): threshold lesion segmentation (fixed SUV, % SUVmax in VOIs, PERCIST, liver-based), SUVmax/mean/peak, MTV, TLG, Dmax, PERCIST 1.0 and semi-quantitative Deauville; gradient or learned segmentation, lesion matching across scans and five-lesion PERCIST deferred. Next: phase 7, cohort pipelines, phantom QC and analysis.

Phase 0 was: scaffold the repo by copying mri_suite's tooling and core, renaming,
and getting `uv sync --locked --extra dev && uv run pytest` and
`uv run mkdocs build --strict` green locally before the first commit.
