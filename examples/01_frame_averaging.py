"""
Example 01 — static image from a dynamic PET scan.

Builds a small synthetic 4-D PET image with PET-BIDS frame timing, then makes
a 50–70 min static image (the usual amyloid SUVR window) with
``average_frames``: the duration-weighted mean of the frames in the window.

Runs on its own (no input data needed):

    uv run python examples/01_frame_averaging.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pet_suite.core.io import ImageGeometry, load_sidecar, save_nifti
from pet_suite.preprocessing.frames import average_frames

# 4 x 5 min frames from 50 to 70 min, preceded by early frames.
frame_start = [0, 600, 1800, 3000, 3300, 3600, 3900]
frame_duration = [600, 1200, 1200, 300, 300, 300, 300]

work = Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)
dynamic = rng.uniform(2e3, 8e3, (16, 16, 8, len(frame_start)))
pet = save_nifti(
    dynamic,
    work / "sub-01_trc-PiB_pet.nii.gz",
    geometry=ImageGeometry((2.0, 2.0, 2.0)),
    sidecar={
        "FrameTimesStart": frame_start,
        "FrameDuration": frame_duration,
        "Units": "Bq/mL",
        "TracerName": "PiB",
    },
    provenance=False,
)

result = average_frames(pet, work / "derivatives", start=50 * 60, end=70 * 60)

print(f"frames used : {result['frames'].tolist()}")
print(f"window (s)  : {result['window']}")
print(f"output      : {result['path']}")
meta = load_sidecar(result["path"])
print(
    f"sidecar     : FrameTimesStart={meta['FrameTimesStart']} FrameDuration={meta['FrameDuration']}"
)
