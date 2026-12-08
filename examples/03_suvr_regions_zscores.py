"""
Example 03 — SUVR, regional tables, z-scores and a QC report.

Builds a small synthetic amyloid study on a FreeSurfer-style label phantom
(labels already on the PET grid), then:

1. SUVR against cerebellar grey matter, with a QC overlay (``compute_suvr``),
2. a regional table with a merged cortical region (``regional_table``),
3. a normal database from five controls and the subject's z-map
   (``build_normal_database``, ``zscore_map``),
4. a self-contained HTML report (``write_report``).

For real data the label image comes from FreeSurfer or an atlas, resampled to
the PET grid with ``labels_to_grid`` once PET and MRI are aligned.

Runs on its own:

    uv run python examples/03_suvr_regions_zscores.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.qc.report import write_report
from pet_suite.quant.static.regional import regional_table
from pet_suite.quant.static.suvr import compute_suvr
from pet_suite.quant.static.zscore import build_normal_database, zscore_map

work = Path(tempfile.mkdtemp())
geom = ImageGeometry((2.0, 2.0, 2.0))
shape = (20, 24, 16)
rng = np.random.default_rng(0)

# FreeSurfer aseg labels: 3/42 cortex, 2/41 white matter, 8/47 cerebellar cortex
labels = np.zeros(shape, dtype=np.int32)
labels[2:8, 2:10, 8:14], labels[12:18, 2:10, 8:14] = 3, 42
labels[2:8, 10:16, 8:14], labels[12:18, 10:16, 8:14] = 2, 41
labels[2:8, 16:22, 1:7], labels[12:18, 16:22, 1:7] = 8, 47
label_path = save_nifti(labels, work / "aseg.nii.gz", geometry=geom, dtype=np.int32)


def scan(name: str, cortex: float) -> Path:
    """A static amyloid image: cortex uptake relative to cerebellum = cortex."""
    pet = np.full(shape, 100.0)
    pet[np.isin(labels, [8, 47])] = 1000.0
    pet[np.isin(labels, [2, 41])] = 1600.0
    pet[np.isin(labels, [3, 42])] = 1000.0 * cortex
    pet *= rng.normal(1.0, 0.03, shape)
    return save_nifti(
        pet, work / f"{name}_trc-PiB_pet.nii.gz", geometry=geom,
        sidecar={"Units": "Bq/mL", "TracerName": "PiB"},
    )  # fmt: skip


cortex_region = {"cortex": [3, 42]}

# 1-2. subject SUVR and regional table
subject = compute_suvr(scan("sub-01", 2.0), work / "suvr", labels=label_path)
table = regional_table(subject["path"], label_path, work / "suvr", regions=cortex_region)
print(f"reference value : {subject['reference']['value']:.1f} Bq/mL")
print(table["table"][["region", "n_voxels", "mean", "sd"]].round(3).to_string(index=False))

# 3. controls -> normal database -> subject z-map
controls = [
    compute_suvr(scan(f"ctl-{i}", 1.2), work / "controls", labels=label_path, qc=False)["path"]
    for i in range(5)
]
db = build_normal_database(controls, work / "db", name="pib_controls")
z = zscore_map(subject["path"], db["mean_path"], db["sd_path"], work / "z")
cortex = np.isin(labels, [3, 42])
print(f"median cortical z: {np.nanmedian(z['image'][cortex]):.1f}")

# 4. report
report = write_report(
    work / "sub-01_report.html",
    "sub-01 PiB SUVR",
    [
        {"heading": "Reference region", "figures": [subject["qc_png"]],
         "table": {"Value (Bq/mL)": subject["reference"]["value"],
                   "Voxels": subject["reference"]["n_voxels"]}},
        {"heading": "Regional SUVR", "table": table["table"]},
    ],
)  # fmt: skip
print(f"report          : {report}")
