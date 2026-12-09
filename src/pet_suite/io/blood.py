"""
Arterial input functions from PET-BIDS blood files, or from the image.

PET-BIDS stores blood data in ``*_recording-<label>_blood.tsv`` files, each
with a JSON sidecar giving every column's units.  Columns read here:

=============================  ==============================================
``time``                       seconds from ``TimeZero``
``plasma_radioactivity``       total plasma activity concentration
``whole_blood_radioactivity``  whole-blood activity concentration
``metabolite_parent_fraction`` fraction of plasma activity that is parent
=============================  ==============================================

A study usually has several recordings (a continuous autosampler for whole
blood, manual samples for plasma and metabolites): :func:`read_blood` takes
them all.  The parent plasma curve is ``plasma × parent fraction``, with the
parent fraction interpolated linearly between its samples, 1 at t = 0 and
held after the last sample.  Values are converted to Bq/mL; they must be
decay corrected to the same time as the PET image (PET-BIDS blood data
normally are).

:func:`image_derived_input` takes the mean of a vessel mask (e.g. carotid
arteries drawn on an early summed frame) in every frame.  It is whole-blood
activity, affected by partial volume and spill-in, with no metabolite or
plasma/blood correction: adequate for tracers with little metabolism and a
plasma/blood ratio near 1, or as a shape to scale with blood samples.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.units import concentration_factor
from pet_suite.quant.kinetic.models import InputFunction

COLUMNS = (
    "time",
    "plasma_radioactivity",
    "whole_blood_radioactivity",
    "metabolite_parent_fraction",
)


def _units(tsv: Path) -> dict[str, str]:
    side = tsv.with_suffix(".json")
    if not side.exists():
        return {}
    meta = json.loads(side.read_text())
    return {k: v.get("Units") for k, v in meta.items() if isinstance(v, dict) and "Units" in v}


def _samples(frames: list[dict[str, np.ndarray]], column: str) -> tuple[np.ndarray, np.ndarray]:
    t = np.concatenate([f["time"][np.isfinite(f[column])] for f in frames if column in f] or [[]])
    v = np.concatenate([f[column][np.isfinite(f[column])] for f in frames if column in f] or [[]])
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    if t.size and np.any(np.diff(t) == 0):  # duplicate times across recordings: average
        uniq, inv = np.unique(t, return_inverse=True)
        v = np.bincount(inv, weights=v) / np.bincount(inv)
        t = uniq
    return t, v


def read_blood(
    paths: str | Path | Sequence[str | Path],
    *,
    parent_fraction: bool = True,
    plasma_units: str | None = None,
) -> dict[str, Any]:
    """
    Read PET-BIDS blood TSVs into a plasma input function.

    Parameters
    ----------
    paths
        One or more ``*_blood.tsv`` files (each with its JSON sidecar).
    parent_fraction
        Multiply plasma by the interpolated ``metabolite_parent_fraction``
        (default; ignored if no file has that column).
    plasma_units
        Units of the concentrations if the sidecars do not give them.

    Returns
    -------
    dict
        ``input`` (:class:`~pet_suite.quant.kinetic.models.InputFunction`,
        minutes and Bq/mL), ``parent_corrected`` (bool), ``sources``.
    """
    import pandas as pd

    files = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not files:
        raise ValueError("no blood files given")
    tables: list[dict[str, np.ndarray]] = []
    for f in files:
        df = pd.read_csv(f, sep="\t", na_values=["n/a"])
        if "time" not in df.columns:
            raise ValueError(f"{f.name}: no 'time' column")
        units = _units(f)
        table: dict[str, np.ndarray] = {"time": df["time"].to_numpy(float)}
        for col in COLUMNS[1:3]:
            if col in df.columns:
                unit = units.get(col) or plasma_units
                if not unit:
                    raise ValueError(f"{f.name}: units of {col!r} unknown; give plasma_units")
                table[col] = df[col].to_numpy(float) * concentration_factor(unit)
        if "metabolite_parent_fraction" in df.columns:
            table["metabolite_parent_fraction"] = df["metabolite_parent_fraction"].to_numpy(float)
        if units.get("time", "s") not in ("s", "sec", "second", "seconds"):
            raise ValueError(f"{f.name}: time must be in seconds (got {units['time']!r})")
        tables.append(table)

    tp, plasma = _samples(tables, "plasma_radioactivity")
    tw, wb = _samples(tables, "whole_blood_radioactivity")
    if tp.size < 2:
        if tw.size < 2:
            raise ValueError("no plasma or whole-blood samples found")
        raise ValueError(
            "the blood files have whole blood but no plasma samples; a plasma/blood "
            "ratio is needed (not inferred)"
        )
    corrected = False
    tf, frac = _samples(tables, "metabolite_parent_fraction")
    if parent_fraction and tf.size:
        if np.any((frac < 0) | (frac > 1)):
            raise ValueError("metabolite_parent_fraction must lie in [0, 1]")
        tf, frac = (np.r_[0.0, tf], np.r_[1.0, frac]) if tf[0] > 0 else (tf, frac)
        plasma = plasma * np.interp(tp, tf, frac)
        corrected = True

    times = np.union1d(tp, tw) if tw.size >= 2 else tp
    p = np.interp(times, tp, plasma)
    w = np.interp(times, tw, wb) if tw.size >= 2 else None
    return {
        "input": InputFunction(times / 60.0, p, w),
        "parent_corrected": corrected,
        "sources": [str(f) for f in files],
    }


def image_derived_input(
    input_image: str | Path,
    mask: str | Path | np.ndarray,
    *,
    frame_start: Sequence[float] | None = None,
    frame_duration: Sequence[float] | None = None,
) -> dict[str, Any]:
    """
    Image-derived (whole-blood) input: mean of a vessel mask in every frame.

    Returns ``input`` (an InputFunction sampled at frame mid-times, plasma =
    whole blood) and ``n_voxels``.  See the module notes on its limitations.
    """
    from pet_suite.core.io import load_image, load_sidecar
    from pet_suite.preprocessing.frames import frame_timing

    data = load_image(input_image, dtype=np.float64)
    if data.ndim != 4:
        raise ValueError("an image-derived input needs a 4-D dynamic image")
    m = load_image(mask, dtype=np.float32) != 0
    if m.shape != data.shape[:3]:
        raise ValueError(f"mask shape {m.shape} does not match the image {data.shape[:3]}")
    if not m.any():
        raise ValueError("the vessel mask is empty")
    timing = frame_timing(input_image, frame_start=frame_start, frame_duration=frame_duration)
    if load_sidecar(input_image).get("ImageDecayCorrected") is False:
        raise ValueError("the image is not decay corrected; correct it first (pet-suite decay)")
    values = np.nanmean(data[m], axis=0)
    mid = (timing.start + timing.duration / 2.0) / 60.0
    return {"input": InputFunction(mid, values, values), "n_voxels": int(m.sum())}
