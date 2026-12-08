"""
Example 02 — decay correction and SUV.

Builds a synthetic dynamic FDG scan that is *not* decay corrected (as some
research reconstructions are), then:

1. decay corrects it to the injection time (``set_decay_correction``),
2. averages 30–60 min into a static image (``average_frames``),
3. computes SUVbw and SUL (``compute_suv``).

For real data, start from ``pet_dicom_to_nifti`` (or ``pet-suite dicom``),
which writes the PET-BIDS sidecar these steps read.

Runs on its own:

    uv run python examples/02_decay_and_suv.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.preprocessing.decay import set_decay_correction
from pet_suite.preprocessing.frames import average_frames
from pet_suite.quant.static.suv import compute_suv

work = Path(tempfile.mkdtemp())
half_life = 6586.2  # F-18, s
lam = np.log(2) / half_life

# 6 x 5 min frames from 30 to 60 min after injection
starts = np.arange(1800, 3600, 300, dtype=float)
durations = np.full(starts.size, 300.0)

# a uniform 5 kBq/mL source at injection, measured without decay correction
measured = 5000 * np.exp(-lam * starts) * (1 - np.exp(-lam * durations)) / (lam * durations)
dynamic = np.ones((16, 16, 8, starts.size)) * measured
pet = save_nifti(
    dynamic,
    work / "sub-01_trc-FDG_pet.nii.gz",
    geometry=ImageGeometry((2.0, 2.0, 2.0)),
    sidecar={
        "Units": "Bq/mL",
        "TracerName": "FDG",
        "TracerRadionuclide": "F18",
        "TimeZero": "10:00:00",
        "InjectionStart": 0.0,
        "FrameTimesStart": starts.tolist(),
        "FrameDuration": durations.tolist(),
        "ImageDecayCorrected": False,
        "InjectedRadioactivity": 370.0,
        "InjectedRadioactivityUnits": "MBq",
        "BodyWeight": 70.0,
        "BodyWeightUnits": "kg",
    },
    provenance=False,
)

dc = set_decay_correction(pet, work / "dc", reference_time=0.0)
print(f"decay factors      : {np.round(dc['factors'], 3).tolist()}")

static = average_frames(dc["path"], work / "static", start=1800, end=3600)
print(f"static image (Bq/mL): {float(static['image'].mean()):.1f}   (5000 expected)")

suv = compute_suv(static["path"], work / "suv")
sul = compute_suv(static["path"], work / "suv", normalization="lbm", height_cm=175, sex="M")
print(f"SUVbw              : {float(suv['image'].mean()):.3f}   (5000 * 70000 / 370e6 = 0.946)")
print(f"SUL                : {float(sul['image'].mean()):.3f}")
print(f"outputs in         : {work}")
