"""
Regional time-activity curves (TACs) from a dynamic PET image.

:func:`regional_tacs` averages every frame within each label (and merged
region) of a label image on the PET grid and writes a table with one row per
frame::

    frame_start  frame_duration  <region>  <region>  ...
    (seconds)    (seconds)       (image units)

plus a JSON sidecar with the units and decay-correction state.
:func:`read_tacs` reads it back for :mod:`pet_suite.quant.kinetic.fit`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import load_image, load_sidecar
from pet_suite.core.provenance import build_provenance, write_provenance_json
from pet_suite.preprocessing.frames import frame_timing
from pet_suite.quant.kinetic.models import FrameTimes
from pet_suite.segmentation.labels import (
    check_same_grid,
    load_labels,
    merge_regions,
    read_label_table,
)

_SIDECAR_KEYS = ("Units", "ImageDecayCorrected", "ImageDecayCorrectionTime", "TracerName")


def _tacs_name(source: Path, desc: str | None) -> str:
    name = re.sub(r"_pet$", "", re.sub(r"\.nii(\.gz)?$", "", source.name))
    if desc:
        if not re.fullmatch(r"[A-Za-z0-9]+", desc):
            raise ValueError(f"desc must be alphanumeric (a BIDS label), got {desc!r}")
        name = re.sub(r"_desc-[A-Za-z0-9]+", "", name) + f"_desc-{desc}"
    return f"{name}_tacs.tsv"


def regional_tacs(
    input_image: str | Path,
    labels: str | Path,
    outdir: str | Path | None = None,
    *,
    label_table: str | Path | None = None,
    regions: Mapping[str, Any] | None = None,
    include_labels: bool = True,
    desc: str | None = None,
) -> dict[str, Any]:
    """
    Mean of every frame within each label / merged region.

    Parameters
    ----------
    input_image
        4-D dynamic PET image with PET-BIDS frame timing in its sidecar.
    labels
        Label image on the PET grid (label 0 = background, skipped).
    label_table
        BIDS ``*_dseg.tsv`` or FreeSurfer LUT naming the labels (column names).
    regions
        Merged regions ``{name: label ids or named region}`` (voxels pooled).
    include_labels
        Also one column per label.
    desc
        Optional ``desc-`` label of the table name.

    Returns
    -------
    dict
        ``table`` (DataFrame), ``units``, ``path`` (``<input>_tacs.tsv``).
    """
    import pandas as pd

    input_image = Path(input_image)
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 4:
        raise ValueError(f"TACs need a 4-D dynamic image, got {data.ndim}-D")
    timing = frame_timing(input_image)
    if timing.n_frames != data.shape[3]:
        raise ValueError(f"image has {data.shape[3]} frames but the timing lists {timing.n_frames}")
    lab, lab_geom = load_labels(labels)
    check_same_grid(data.shape, geometry, lab.shape, lab_geom)
    names = read_label_table(label_table) if label_table else {}

    groups: dict[str, np.ndarray] = {}
    if include_labels:
        for i in np.unique(lab):
            if i != 0:
                groups[names.get(int(i), str(int(i)))] = lab == i
    for name, ids in merge_regions(regions or {}).items():
        groups[name] = np.isin(lab, ids)
    if not groups:
        raise ValueError("no regions: the label image is empty and no regions were given")

    columns = {"frame_start": timing.start, "frame_duration": timing.duration}
    for name, mask in groups.items():
        if not mask.any():
            raise ValueError(f"region {name!r} has no voxels")
        columns[name] = np.nanmean(data[mask], axis=0)
    table = pd.DataFrame(columns)
    meta = load_sidecar(input_image)
    units = meta.get("Units")

    path = None
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        path = outdir / _tacs_name(input_image, desc)
        table.to_csv(path, sep="\t", index=False, float_format="%.6g", na_rep="n/a")
        side = {k: meta[k] for k in _SIDECAR_KEYS if k in meta}
        side["Columns"] = {
            "frame_start": "seconds from TimeZero",
            "frame_duration": "seconds",
            "<region>": f"mean in the region ({units or 'image units'})",
        }
        side["Provenance"] = build_provenance(
            step="quant.kinetic.tac.regional_tacs",
            inputs=[input_image, labels] + ([label_table] if label_table else []),
            parameters={"regions": regions, "include_labels": include_labels, "desc": desc},
        )
        write_provenance_json(path.with_suffix(".json"), side)
    return {"table": table, "units": units, "path": path}


def read_tacs(path: str | Path) -> dict[str, Any]:
    """
    Read a TAC table: ``frames`` (FrameTimes, minutes), ``tacs`` (DataFrame of
    regions) and ``meta`` (its JSON sidecar, if any).
    """
    import pandas as pd

    path = Path(path)
    df = pd.read_csv(path, sep="\t", na_values=["n/a"])
    for col in ("frame_start", "frame_duration"):
        if col not in df.columns:
            raise ValueError(f"{path.name}: no {col!r} column")
    side = path.with_suffix(".json")
    meta = json.loads(side.read_text()) if side.exists() else {}
    frames = FrameTimes.from_seconds(df["frame_start"].to_numpy(), df["frame_duration"].to_numpy())
    return {
        "frames": frames,
        "tacs": df.drop(columns=["frame_start", "frame_duration"]),
        "meta": meta,
    }
