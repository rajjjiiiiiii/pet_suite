"""
Example 07 — oncology: lesions, SUVpeak, MTV, TLG, PERCIST and Deauville.

Builds a synthetic FDG SUL torso (background 0.8, liver 2.0, mediastinal
blood pool 1.6, brain 7 and bladder 15 as physiological uptake) with three
spherical lesions, blurred with a 6 mm PSF and noise, at baseline and after
treatment.  Then:

1. lesion segmentation at SUV 4 with brain and bladder excluded, and at the
   PERCIST threshold (``segment_lesions``), with per-lesion SUVmax, SUVpeak,
   MTV and TLG and the total MTV, TLG and Dmax;
2. 41 % of SUVmax within a box around each lesion;
3. PERCIST response between the scans (``percist``);
4. the follow-up Deauville score of the residual masses (``deauville``).

Runs on its own:

    uv run python examples/07_oncology.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.oncology.deauville import deauville
from pet_suite.oncology.percist import percist
from pet_suite.oncology.segmentation import segment_lesions
from pet_suite.pvc.gtm import blur

work = Path(tempfile.mkdtemp())
geom = ImageGeometry((4.0, 4.0, 4.0))
shape = (64, 48, 72)  # 256 x 192 x 288 mm
rng = np.random.default_rng(0)
g = np.indices(shape).astype(float)


def ellipsoid(centre, radii_mm):
    return (
        (
            (g - np.array(centre)[:, None, None, None])
            * 4.0
            / np.array(radii_mm)[:, None, None, None]
        )
        ** 2
    ).sum(0) <= 1


body = ellipsoid((32, 24, 36), (120, 85, 140))
liver = ellipsoid((20, 22, 30), (50, 40, 45))
blood_pool = ellipsoid((34, 26, 48), (12, 12, 25))
brain = ellipsoid((32, 24, 66), (55, 45, 30)) & body
bladder = ellipsoid((32, 22, 8), (20, 18, 15))
# Lesions: (centre, radius mm, baseline SUL, follow-up SUL)
lesions = [((44, 20, 40), 15, 12.0, 4.0), ((46, 30, 22), 10, 9.0, 3.0), ((24, 14, 48), 6, 7.0, 2.5)]


def scan(timepoint: int) -> np.ndarray:
    img = np.where(body, 0.8, 0.0)
    img[liver], img[blood_pool], img[brain], img[bladder] = 2.0, 1.6, 7.0, 15.0
    for centre, radius, *values in lesions:
        img[ellipsoid(centre, (radius,) * 3)] = values[timepoint]
    img = blur(img, (6.0, 6.0, 6.0), geom.spacing)
    return np.clip(img * (1 + rng.normal(0, 0.08, shape)), 0, None)


side = {"Units": "g/mL", "SUVNormalization": "SUL", "TracerName": "FDG", "InjectionStart": 0}
paths = []
for ses, t in (("baseline", 0), ("followup", 1)):
    p = save_nifti(scan(t), work / f"sub-01_ses-{ses}_trc-FDG_desc-SUL_pet.nii.gz", geometry=geom,
                   sidecar={**side, "ScanStart": 3600 + 300 * t})  # fmt: skip
    paths.append(p)
baseline, followup = paths
# Exclude brain and bladder with an 8 mm margin (their blurred edges are hot too)
margin = binary_dilation(brain | bladder, iterations=2)
exclude = save_nifti(margin.astype(np.uint8), work / "exclude.nii.gz", geometry=geom)
liver_centre = "20,22,30"  # voxel indices of a 3 cm sphere in the liver

# 1. Fixed SUV 4 and PERCIST threshold
for method, kw in (("fixed", {"threshold": 4.0}), ("percist", {"liver": liver_centre})):
    res = segment_lesions(
        baseline, work / method, method=method, exclude=exclude, min_volume_ml=0.5, **kw
    )
    s = res["summary"]
    thr = res["threshold"]
    print(f"{method} (threshold {thr:.2f}): {s['n_lesions']} lesions, total MTV {s['total_volume_ml']:.1f} mL, "
          f"TLG {s['total_TLG']:.0f}, Dmax {s['Dmax_mm']:.0f} mm")  # fmt: skip
    print(res["table"][["lesion", "volume_ml", "max", "mean", "peak", "TLG"]].to_string(index=False,
          float_format="%.2f"))  # fmt: skip
true_ml = [4 / 3 * np.pi * (r / 10) ** 3 for _, r, *_ in lesions]
print("true volumes (mL):", ", ".join(f"{v:.1f}" for v in true_ml), "\n")

# 2. 41 % of SUVmax within a box per lesion
voi = np.zeros(shape, np.int32)
for k, (c, r, *_) in enumerate(lesions, start=1):
    h = int(np.ceil(r / 4)) + 3
    voi[c[0] - h : c[0] + h + 1, c[1] - h : c[1] + h + 1, c[2] - h : c[2] + h + 1] = k
voi_path = save_nifti(voi, work / "voi.nii.gz", geometry=geom, dtype=np.int32)
res = segment_lesions(baseline, work / "pct", method="percent_max", threshold=41, voi=voi_path, qc=False,
                      desc="lesions41")  # fmt: skip
print("41 % SUVmax:")
print(
    res["table"][["lesion", "volume_ml", "max", "peak"]].to_string(
        index=False, float_format="%.2f"
    ),
    "\n",
)

# 3. PERCIST
pc = percist(baseline, followup, work, baseline_liver=liver_centre, followup_liver=liver_centre,
             exclude_baseline=exclude, exclude_followup=exclude, min_volume_ml=0.5)  # fmt: skip
for name in ("baseline", "followup"):
    sc = pc[name]
    print(f"{name:9s} SULpeak {sc['peak']:.2f}  liver {sc['liver_mean']:.2f} ± {sc['liver_sd']:.2f}  "
          f"threshold {sc['threshold']:.2f}  lesions {sc['n_lesions']}")  # fmt: skip
r = pc["response"]
print(f"PERCIST: {r['category']} ({r['percent_change']:+.0f} %, {r['absolute_change']:+.2f} SUL)")
for w in r["warnings"]:
    print("  note:", w)

# 4. Deauville at follow-up, on the residual masses (41 % of SUVmax in each box)
resid = segment_lesions(followup, work / "followup", method="percent_max", threshold=41, voi=voi_path,
                        qc=False)  # fmt: skip
dv = deauville(followup, work, lesions=resid["path"], mediastinum="34,26,48", liver=liver_centre)
print(
    f"\nDeauville (follow-up): mediastinum {dv['mediastinum']['mean']:.2f}, liver {dv['liver']['mean']:.2f}"
)
print(
    dv["table"][["lesion", "max", "peak", "score", "qPET"]].to_string(
        index=False, float_format="%.2f"
    )
)
print(f"scan score: {dv['score']}\n\nOutputs in {work}")
