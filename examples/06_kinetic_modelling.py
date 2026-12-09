"""
Example 06 — kinetic modelling.

Simulates a 90-minute dynamic scan of a reversible tracer from a Feng-type
plasma input: a reference region (no specific binding, VT 2, one tissue
compartment) and two target regions (two compartments, BPND 1 and 2), with
noise.  Writes the input as a PET-BIDS blood
file, then:

1. regional time-activity curves (``regional_tacs``),
2. compartment fits with the arterial input (1TC, 2TC; ``kinetic_table``) — the 2TC fit
   matches the target regions, where 1TC underestimates VT,,
3. Logan VT and the reference-tissue methods SRTM and MRTM (BPND),
4. parametric maps: Logan VT and SRTM BPND (basis functions;
   ``parametric_maps``).

Runs on its own:

    uv run python examples/06_kinetic_modelling.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.io.blood import read_blood
from pet_suite.quant.kinetic.compartment import predict
from pet_suite.quant.kinetic.fit import kinetic_table, parametric_maps
from pet_suite.quant.kinetic.models import FrameTimes, InputFunction, feng_input
from pet_suite.quant.kinetic.tac import regional_tacs

work = Path(tempfile.mkdtemp())
rng = np.random.default_rng(0)

# Frames: 6x10 s, 4x30 s, 4x60 s, 5x120 s, 16x300 s (90 min)
durations = [10] * 6 + [30] * 4 + [60] * 4 + [120] * 5 + [300] * 16
starts = np.cumsum([0, *durations[:-1]]).astype(float)
frames = FrameTimes.from_seconds(starts, durations)

# Arterial plasma (Bq/mL), written as a PET-BIDS blood file in kBq/mL
t_blood = np.r_[np.arange(0, 3, 1 / 12), np.arange(3, 10, 0.5), np.arange(10, 95, 5)]
plasma = feng_input(t_blood, delay=0.3)
blood_tsv = work / "sub-01_trc-X_recording-manual_blood.tsv"
pd.DataFrame({"time": t_blood * 60, "plasma_radioactivity": plasma / 1000,
              "whole_blood_radioactivity": plasma / 1000}).to_csv(blood_tsv, sep="\t", index=False)  # fmt: skip
blood_tsv.with_suffix(".json").write_text(json.dumps({
    "time": {"Units": "s"}, "plasma_radioactivity": {"Units": "kBq/mL"},
    "whole_blood_radioactivity": {"Units": "kBq/mL"},
}))  # fmt: skip
blood = InputFunction(t_blood, plasma, plasma)

# Regions (vB 4 %): reference 1TC, K1 0.3 k2 0.15 (VND = VT = 2);
# targets 2TC with the same K1, k2 and k3/k4 = 1 and 2 (VT 4 and 6, BPND 1 and 2)
truth = {
    1: ("reference", "1tc", (0.30, 0.15)),
    2: ("striatum", "2tc", (0.30, 0.15, 0.06, 0.06)),
    3: ("putamen", "2tc", (0.30, 0.15, 0.10, 0.05)),
}
shape, geom = (16, 16, 12), ImageGeometry((3.0, 3.0, 3.0))
labels = np.zeros(shape, np.int32)
labels[2:14, 2:14, 1:4], labels[3:13, 3:8, 5:11], labels[3:13, 9:14, 5:11] = 1, 2, 3
data = np.zeros((*shape, frames.start.size))
for k, (_, model, params) in truth.items():
    tac = predict(model, params, frames, blood, vB=0.04)
    noise = rng.normal(0, 1, (int((labels == k).sum()), tac.size))
    data[labels == k] = tac * (1 + 0.05 * noise / np.sqrt(frames.duration / 60))
pet = save_nifti(
    data, work / "sub-01_trc-X_pet.nii.gz", geometry=geom,
    sidecar={"Units": "Bq/mL", "ImageDecayCorrected": True, "TracerName": "X",
             "FrameTimesStart": starts.tolist(), "FrameDuration": durations},
)  # fmt: skip
dseg = save_nifti(labels, work / "sub-01_dseg.nii.gz", geometry=geom, dtype=np.int32)
lut = work / "dseg.tsv"
lut.write_text("index\tname\n" + "".join(f"{k}\t{n}\n" for k, (n, *_) in truth.items()))
ref_mask = save_nifti((labels == 1).astype(np.uint8), work / "ref_mask.nii.gz", geometry=geom)

# 1. Regional TACs
tacs = regional_tacs(pet, dseg, work, label_table=lut)
print(f"TACs: {tacs['path'].name}\n{tacs['table'].iloc[[0, 10, -1]].to_string(index=False)}\n")

# 2. Compartment models with the arterial input (read back from the blood file)
inp = read_blood(blood_tsv)["input"]
for model in ("1tc", "2tc"):
    out = kinetic_table(tacs["path"], model, work, blood=inp)
    cols = ["region", "K1", "k2", *(["k3", "k4"] if model == "2tc" else []), "vB", "VT", "aic"]
    print(f"{model.upper()}:\n{out['table'][cols].to_string(index=False, float_format='%.3f')}\n")
print("true VT: reference 2, striatum 4, putamen 6\n")

# 3. Logan VT; reference-tissue BPND (true 1 and 2)
logan = kinetic_table(tacs["path"], "logan", work, blood=inp, t_star=30)
print(f"Logan VT:\n{logan['table'].to_string(index=False, float_format='%.3f')}\n")
for method in ("srtm", "mrtm"):
    out = kinetic_table(tacs["path"], method, work, reference_region="reference")
    print(
        f"{method.upper()} BPND:\n{out['table'][['region', 'BPND']].to_string(index=False, float_format='%.3f')}\n"
    )

# 4. Parametric maps
vt = parametric_maps(pet, "logan", work, blood=inp, t_star=30)["maps"]["VT"]
bp = parametric_maps(pet, "srtm", work, reference_mask=ref_mask)["maps"]["BPND"]
for k, (name, *_) in truth.items():
    m = labels == k
    print(f"{name:10s} voxel-wise Logan VT {np.nanmean(vt[m]):.2f} ± {np.nanstd(vt[m]):.2f}   "
          f"SRTM BPND {np.nanmean(bp[m]):.2f} ± {np.nanstd(bp[m]):.2f}")  # fmt: skip
print(f"\nOutputs in {work}")
