"""
Example 05 — partial-volume correction.

Builds a piecewise-constant amyloid phantom on FreeSurfer-style labels (cortex
SUVR 2.0, a small hot region), blurs it with an 8 mm PSF and adds noise, then:

1. regional values before and after GTM correction (``gtm``),
2. a voxel-wise RBV image and its regional means (``rbv``,
   ``regional_table``),
3. Müller-Gärtner grey-matter correction (``muller_gartner``),
4. iterative Yang (``iterative_yang``).

The image carries ``EffectiveResolutionFWHM_mm`` in its sidecar (as written
by ``smooth_to_resolution``), so the PSF need not be given.

Runs on its own:

    uv run python examples/05_partial_volume_correction.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.pvc.gtm import blur, gtm
from pet_suite.pvc.voxelwise import iterative_yang, muller_gartner, rbv
from pet_suite.quant.static.regional import regional_table

work = Path(tempfile.mkdtemp())
geom = ImageGeometry((2.0, 2.0, 2.0))
shape = (48, 56, 40)
rng = np.random.default_rng(0)

# Labels: 3/42 cortex, 2/41 white matter, 8/47 cerebellar cortex, 17 a small region
g = np.indices(shape).astype(float)
c = np.array(shape)[:, None, None, None] / 2
r = (((g - c) * 2.0 / np.array([42, 50, 36])[:, None, None, None]) ** 2).sum(0)
left = g[0] < c[0]
labels = np.zeros(shape, np.int32)
labels[r < 1] = np.where(left, 3, 42)[r < 1]
labels[r < 0.65] = np.where(left, 2, 41)[r < 0.65]
cereb = (r < 1) & (g[1] > c[1] + 10) & (g[2] < c[2] - 3)
labels[cereb] = np.where(left, 8, 47)[cereb]
labels[16:20, 24:28, 18:21] = 17
label_path = save_nifti(labels, work / "sub-01_dseg.nii.gz", geometry=geom, dtype=np.int32)

# True SUVR: background 0.3, white matter 1.6, cortex 2.0, cerebellum 1.0, region 17 2.5
true = {0: 0.3, 2: 1.6, 41: 1.6, 3: 2.0, 42: 2.0, 8: 1.0, 47: 1.0, 17: 2.5}
truth = np.vectorize(true.get)(labels).astype(float)
pet = blur(truth, np.repeat(8.0, 3), geom.spacing) + rng.normal(0, 0.02, shape)
pet_path = save_nifti(
    pet, work / "sub-01_trc-PiB_desc-SUVR_pet.nii.gz", geometry=geom,
    sidecar={"Units": "unitless", "TracerName": "PiB", "EffectiveResolutionFWHM_mm": [8.0] * 3},
)  # fmt: skip

# 1. GTM
table = gtm(pet_path, label_path, work / "pvc")["table"]
table["true"] = table["label"].map(true)
print(table[["label", "n_voxels", "observed", "corrected", "true"]].round(3).to_string(index=False))

# 2. RBV image, measured like any other image
rbv_out = rbv(pet_path, label_path, work / "pvc")
rbv_table = regional_table(rbv_out["path"], label_path)["table"].set_index("labels")
print(f"RBV cortex mean: {rbv_table.loc['3', 'mean']:.3f} (true 2.0)")

# 3. Müller-Gärtner: grey matter only, NaN elsewhere
mg = muller_gartner(pet_path, label_path, work / "pvc")
print(f"MG grey-matter median: {np.nanmedian(mg['image']):.3f} (true 2.0)")

# 4. iterative Yang
iy = iterative_yang(pet_path, label_path, work / "pvc", iterations=20)
print(f"iterative Yang region 17: {iy['region_values'][17]:.3f} (true 2.5), "
      f"last change {iy['change'][-1]:.1e}")  # fmt: skip
