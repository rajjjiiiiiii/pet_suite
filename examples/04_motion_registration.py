"""
Example 04 — motion correction, coregistration and labels on the PET grid.

Builds a small synthetic subject (a "T1w", its FreeSurfer-style labels, and a
dynamic amyloid scan in which the head drifts between frames and sits
misaligned with the MRI), then:

1. corrects inter-frame motion, skipping the early frames (``correct_motion``),
2. averages the 50–70 min window (``average_frames``),
3. coregisters the static PET to the T1w (``coregister``),
4. brings the labels onto the PET grid (``labels_to_pet``) and computes the
   SUVR against cerebellar grey matter (``compute_suvr``),
5. smooths the SUVR image to 8 mm effective resolution
   (``smooth_to_resolution``).

With a template, ``register_to_template`` and ``apply_transforms`` move PET
into template space, and ``labels_to_pet(..., template_to_t1=...)`` brings an
atlas onto the PET grid; see the Registration section of the README.

Runs on its own:

    uv run python examples/04_motion_registration.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import ants
import numpy as np
from scipy.ndimage import gaussian_filter

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.preprocessing.frames import average_frames
from pet_suite.preprocessing.motion import correct_motion
from pet_suite.preprocessing.smoothing import smooth_to_resolution
from pet_suite.quant.static.suvr import compute_suvr
from pet_suite.registration.registration import coregister, labels_to_pet

work = Path(tempfile.mkdtemp())
geom = ImageGeometry((3.0, 3.0, 3.0), (-60.0, -66.0, -54.0))
shape = (40, 44, 36)
rng = np.random.default_rng(0)

# Labels: 2/41 white matter, 3/42 cortex, 8/47 cerebellar cortex (left/right)
g = np.indices(shape).astype(float)
c = np.array(shape)[:, None, None, None] / 2
r = (((g - c) * 3.0 / np.array([50, 60, 45])[:, None, None, None]) ** 2).sum(0)
left = g[0] < c[0]
labels = np.zeros(shape, np.int32)
labels[r < 1] = np.where(left, 3, 42)[r < 1]
labels[r < 0.55] = np.where(left, 2, 41)[r < 0.55]
cereb = (r < 1) & (g[1] > c[1] + 8) & (g[2] < c[2] - 2)
labels[cereb] = np.where(left, 8, 47)[cereb]

t1 = np.select([np.isin(labels, [2, 41]), np.isin(labels, [3, 42]), np.isin(labels, [8, 47])],
               [900.0, 600.0, 650.0], 0.0)  # fmt: skip
label_path = save_nifti(labels, work / "sub-01_dseg.nii.gz", geometry=geom, dtype=np.int32)
t1_path = save_nifti(gaussian_filter(t1, 0.7), work / "sub-01_T1w.nii.gz", geometry=geom)


def moved(img: np.ndarray, rz: float, t: tuple[float, float, float]) -> np.ndarray:
    """``img`` rotated about z and shifted (mm): a rigid head movement."""
    tx = ants.create_ants_transform(
        transform_type="Euler3DTransform", dimension=3, center=(0.0, 0.0, 0.0)
    )
    tx.set_parameters([0.0, 0.0, rz, *t])
    a = ants.from_numpy(img.astype(np.float32), origin=geom.origin, spacing=geom.spacing)
    return tx.apply_to_image(a, reference=a).numpy()


# Dynamic PiB: cortex SUVR 2.0 against cerebellum; the head drifts each frame
# and starts 5 mm / 3 degrees away from where it was in the MRI.
starts = [0, 60, 300, 1800, 3000, 3600]
durations = [60, 240, 1500, 1200, 600, 600]
frames = []
for i, ramp in enumerate([0.2, 0.6, 1.0, 1.0, 1.0, 1.0]):
    pet = np.select([np.isin(labels, [2, 41]), np.isin(labels, [3, 42]), np.isin(labels, [8, 47])],
                    [1600.0, 2000.0, 1000.0], 80.0) * ramp  # fmt: skip
    pet = gaussian_filter(pet, 1.5) * rng.normal(1.0, 0.03, shape)
    frames.append(moved(pet, 0.05 + 0.01 * i, (5.0 + i, -2.0, 1.0)))
dyn = save_nifti(
    np.stack(frames, -1), work / "sub-01_trc-PiB_pet.nii.gz", geometry=geom,
    sidecar={"Units": "Bq/mL", "TracerName": "PiB",
             "FrameTimesStart": starts, "FrameDuration": durations},
)  # fmt: skip

# 1. motion correction: frames before 300 s are not registered
mc = correct_motion(dyn, work / "mc", start=300, reference="last")
print("framewise displacement (mm):", np.round(mc["fd"], 2))

# 2. static image over the tracer's 50–70 min window
static = average_frames(mc["path"], work / "static", tracer_window=True)

# 3. PET -> T1w
co = coregister(static["path"], t1_path, work / "reg")
p = co["parameters"]
print(f"PET-to-T1w: shift {np.round(p[:3], 1)} mm, rotation {np.round(np.degrees(p[3:]), 1)} deg")

# 4. labels onto the PET grid, then SUVR
lab = labels_to_pet(label_path, static["path"], work / "reg", pet_to_t1=co["transform"])
suvr = compute_suvr(static["path"], work / "suvr", labels=lab["path"], qc=False)
cortex = np.isin(lab["labels"], [3, 42])
print(f"cortical SUVR: {np.mean(suvr['image'][cortex]):.2f} (simulated 2.0, before PVC)")

# 5. smooth to 8 mm (scanner resolution here: 4.5 mm)
smooth = smooth_to_resolution(suvr["path"], work / "suvr", native_fwhm_mm=4.5)
print(f"kernel FWHM: {smooth['kernel_fwhm_mm'][0]:.2f} mm -> {smooth['path'].name}")
