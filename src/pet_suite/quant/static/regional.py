"""
Regional statistics: one row per label (or merged region) of a label image.

For every region the table gives the voxel count, volume and the mean, SD,
median, minimum and maximum of the finite image values in it.  Label 0 is
background and is skipped.  Merged regions (e.g. a composite cortical region)
are given as ``{name: [label ids]}`` and pool their voxels (a voxel-weighted
mean, not a mean of region means).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import load_image, load_sidecar
from pet_suite.core.provenance import build_provenance, write_provenance_json
from pet_suite.segmentation.labels import (
    check_same_grid,
    load_labels,
    merge_regions,
    read_label_table,
)

COLUMNS = ["region", "labels", "n_voxels", "volume_mL", "mean", "sd", "median", "min", "max"]


def _stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return dict.fromkeys(("mean", "sd", "median", "min", "max"), np.nan)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else np.nan,
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def regional_stats(
    image: np.ndarray,
    labels: np.ndarray,
    *,
    spacing: Iterable[float] = (1.0, 1.0, 1.0),
    label_names: Mapping[int, str] | None = None,
    regions: Mapping[str, Any] | None = None,
    include_labels: bool = True,
):
    """
    Statistics per label and per merged region, as a pandas DataFrame.

    Parameters
    ----------
    image, labels
        Arrays on the same grid (3-D).
    spacing
        Voxel size in mm, for volumes.
    label_names
        Label id -> name; unnamed labels are called ``label-<id>``.
    regions
        Extra merged regions, ``{name: label ids or named region}``.
    include_labels
        Also give one row per individual label present.
    """
    import pandas as pd

    image = np.asarray(image, dtype=np.float64)
    labels = np.asarray(labels)
    if image.shape != labels.shape:
        raise ValueError(f"image {image.shape} and labels {labels.shape} differ in shape")
    voxel_ml = float(np.prod(list(spacing)[:3])) / 1000.0
    finite = np.isfinite(image)
    names = dict(label_names or {})

    rows = []
    if include_labels:
        for lab in np.unique(labels):
            if lab == 0:
                continue
            inside = labels == lab
            rows.append(
                {
                    "region": names.get(int(lab), f"label-{int(lab)}"),
                    "labels": str(int(lab)),
                    "n_voxels": int(inside.sum()),
                    "volume_mL": float(inside.sum() * voxel_ml),
                    **_stats(image[inside & finite]),
                }
            )
    for name, ids in merge_regions(regions or {}).items():
        inside = np.isin(labels, ids)
        rows.append(
            {
                "region": name,
                "labels": "+".join(str(i) for i in ids),
                "n_voxels": int(inside.sum()),
                "volume_mL": float(inside.sum() * voxel_ml),
                **_stats(image[inside & finite]),
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def _table_name(source: Path, desc: str | None) -> str:
    """``sub-01_trc-PiB_desc-SUVR_pet.nii.gz`` -> ``sub-01_trc-PiB_desc-SUVR_regions.tsv``."""
    name = re.sub(r"_pet$", "", re.sub(r"\.nii(\.gz)?$", "", source.name))
    if desc:
        if not re.fullmatch(r"[A-Za-z0-9]+", desc):
            raise ValueError(f"desc must be alphanumeric (a BIDS label), got {desc!r}")
        name = re.sub(r"_desc-[A-Za-z0-9]+", "", name) + f"_desc-{desc}"
    return f"{name}_regions.tsv"


def regional_table(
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
    Regional statistics of a 3-D image within a label image on its grid.

    Writes ``<input>_regions.tsv`` (and a JSON sidecar with units and
    provenance) to ``outdir`` if given.

    Parameters
    ----------
    input_image
        3-D image (SUV, SUVR, Bq/mL, z-scores...).
    labels
        Label image on the same grid.
    label_table
        BIDS ``*_dseg.tsv`` or FreeSurfer LUT naming the labels.
    regions
        Extra merged regions, ``{name: label ids or named region}``.
    include_labels
        Also give one row per label.
    desc
        Optional ``desc-`` label for the table name.

    Returns
    -------
    dict
        ``table`` (DataFrame), ``units``, ``path``.
    """
    input_image = Path(input_image)
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"regional statistics need a 3-D image, got {data.ndim}-D")
    lab, lab_geom = load_labels(labels)
    check_same_grid(data.shape, geometry, lab.shape, lab_geom)
    names = read_label_table(label_table) if label_table else None
    table = regional_stats(
        data,
        lab,
        spacing=geometry.spacing,
        label_names=names,
        regions=regions,
        include_labels=include_labels,
    )
    units = load_sidecar(input_image).get("Units")

    path = None
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        path = outdir / _table_name(input_image, desc)
        table.to_csv(path, sep="\t", index=False, float_format="%.6g", na_rep="n/a")
        record = build_provenance(
            step="quant.static.regional.regional_table",
            inputs=[input_image, labels] + ([label_table] if label_table else []),
            parameters={"regions": regions, "include_labels": include_labels},
        )
        write_provenance_json(
            path.with_suffix(".json"),
            {
                "Units": units,
                "Columns": {
                    "n_voxels": "voxels in the region",
                    "volume_mL": "region volume",
                    "mean": "mean of finite values",
                    "sd": "standard deviation (n-1)",
                },
                "Provenance": record,
            },
        )
    return {"table": table, "units": units, "path": path}
