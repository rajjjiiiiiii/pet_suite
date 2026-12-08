# pet-suite

> Version: see `pet-suite --version` or `pet_suite.__version__` (derived from git tags). Changes: [CHANGELOG.md](CHANGELOG.md).

A quantitative PET analysis suite, built the same way as
[mri-suite](https://github.com/rajjjiiiiiii/mri_suite): geometry-preserving
NIfTI I/O, a provenance record on every output, parallel voxel-wise fitting
and resumable YAML cohort pipelines over BIDS datasets.

Today it converts PET DICOM to NIfTI with PET-BIDS metadata, handles frame
timing, frame averaging and decay correction, and computes SUV (body weight,
lean body mass, body surface area).  SUVR, partial-volume correction, kinetic
modelling, oncology metrics and QC follow; see [PLAN.md](PLAN.md).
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
  io/              pet_dicom (PET DICOM -> NIfTI + PET-BIDS JSON)
  preprocessing/   frames (frame timing, averaging), decay (decay correction)
  quant/
    static/        suv (SUVbw, SUL, SUVbsa)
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
| `preprocessing.frames` | `FrameTiming` from PET-BIDS sidecars; `average_frames` for static images |
| `preprocessing.decay` | `set_decay_correction`: apply, remove or re-reference decay correction |
| `quant.static.suv` | `compute_suv`: SUVbw, SUL (Janmahasatian or James LBM), SUVbsa (Du Bois) |

Top-level names load lazily: `from pet_suite import average_frames` works, and
`import pet_suite` does not import ANTs until a function needs it.

**Command line:** `pet-suite dicom`, `frames`, `decay`, `suv` and `run`;
`pet-suite <subcommand> --help` for each.  A typical static scan:

```bash
pet-suite dicom /data/dicom/sub01 bids/sub-01/pet/sub-01_trc-FDG_pet.nii.gz
pet-suite suv bids/sub-01/pet/sub-01_trc-FDG_pet.nii.gz --outdir derivatives/suv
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
| antspyx | NIfTI I/O with full geometry; registration (later) |
| nibabel | header inspection |
| pydicom | PET DICOM reading |
| pandas | pipeline summaries, regional tables |
| joblib | parallel voxel-wise fits |
| pyyaml | pipeline files |

Exact versions are pinned in `uv.lock`.
<!-- --8<-- [end:dependencies] -->

---

## Known limitations
<!-- --8<-- [start:limitations] -->

- No SUVR, partial-volume correction or kinetic models yet.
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
- DICOM PS3.3, C.8.9.4 *PET Image Module* (Units, DecayCorrection,
  DecayFactor, ImageIndex, ActualFrameDuration).
<!-- --8<-- [end:references] -->

---

## License

BSD 3-Clause; see [LICENSE](LICENSE).
