"""
Z-scores against a normal database.

A *normal database* is the voxel-wise mean and standard deviation of images
from a reference (healthy control) group, all in the same space and units
(typically SUVR images in a template space):

.. math::

    z(x) = \\frac{v(x) - \\mu(x)}{\\sigma(x)}

so negative z means lower uptake than the controls (e.g. FDG
hypometabolism) and positive z higher (e.g. amyloid).  Voxels where the
database SD is not above ``min_sd`` give NaN, never an infinite z.

:func:`zscore_table` does the same for regional tables (one row per region),
using the controls' regional values.

Z-scores are only as good as the match between subject and controls: same
tracer, acquisition window, reconstruction, reference region and space.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance
from pet_suite.segmentation.labels import check_same_grid

MIN_SUBJECTS = 3


def build_normal_database(
    images: Sequence[str | Path],
    outdir: str | Path | None = None,
    *,
    name: str = "normals",
) -> dict[str, Any]:
    """
    Voxel-wise mean and SD (n−1) of a control group's 3-D images.

    All images must share grid and units.  Writes ``<name>_mean.nii.gz`` and
    ``<name>_sd.nii.gz`` (with the subject count and sources in the sidecar)
    if ``outdir`` is given.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"name must be a plain file-name stem, got {name!r}")
    if len(images) < MIN_SUBJECTS:
        raise ValueError(f"a normal database needs at least {MIN_SUBJECTS} images")
    first, geometry = load_image(images[0], with_geometry=True, dtype=np.float64)
    if first.ndim != 3:
        raise ValueError("normal-database images must be 3-D")
    units = {load_sidecar(p).get("Units") for p in images}
    if len(units) > 1:
        raise ValueError(f"images have different Units: {sorted(map(str, units))}")
    total = np.zeros_like(first)
    total_sq = np.zeros_like(first)
    count = np.zeros(first.shape, dtype=np.int64)
    for p in images:
        data, geom = load_image(p, with_geometry=True, dtype=np.float64)
        check_same_grid(first.shape, geometry, data.shape, geom, what=f"image {p}")
        ok = np.isfinite(data)
        # shift by the first image for a numerically stable variance
        d = np.where(ok, data - np.nan_to_num(first), 0.0)
        total += d
        total_sq += d * d
        count += ok
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_shift = total / count
        var = (total_sq - count * mean_shift**2) / (count - 1)
    mean = np.where(count > 0, mean_shift + np.nan_to_num(first), np.nan)
    sd = np.where(count > 1, np.sqrt(np.clip(var, 0, None)), np.nan)

    paths: dict[str, Path | None] = {"mean": None, "sd": None}
    if outdir is not None:
        unit = units.pop()
        for key, arr in (("mean", mean), ("sd", sd)):
            paths[key] = save_nifti(
                arr,
                Path(outdir) / f"{name}_{key}.nii.gz",
                geometry=geometry,
                sidecar={
                    "Units": unit,
                    "Statistic": "mean" if key == "mean" else "standard deviation (n-1)",
                    "NumberOfSubjects": len(images),
                    "Sources": [str(p) for p in images],
                },
                provenance=build_provenance(
                    step="quant.static.zscore.build_normal_database",
                    inputs=list(images),
                    parameters={"name": name},
                ),
            )
    return {
        "mean": mean,
        "sd": sd,
        "count": count,
        "mean_path": paths["mean"],
        "sd_path": paths["sd"],
    }


def zscore_map(
    input_image: str | Path,
    mean_image: str | Path,
    sd_image: str | Path,
    outdir: str | Path | None = None,
    *,
    mask: str | Path | None = None,
    min_sd: float = 0.0,
    desc: str = "zscore",
) -> dict[str, Any]:
    """
    Voxel-wise z-score of a 3-D image against a normal database.

    Parameters
    ----------
    input_image
        Subject image, same grid and units as the database.
    mean_image, sd_image
        The database (from :func:`build_normal_database`).
    outdir
        Folder for the z map; ``None`` writes nothing.
    mask
        Optional binary mask on the same grid; z is NaN outside it.
    min_sd
        Voxels whose database SD is not above this give NaN.
    desc
        BIDS ``desc-`` label of the output.
    """
    name = derivative_name(input_image, desc)
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    mu, mu_geom = load_image(mean_image, with_geometry=True, dtype=np.float64)
    sd, sd_geom = load_image(sd_image, with_geometry=True, dtype=np.float64)
    check_same_grid(data.shape, geometry, mu.shape, mu_geom, what="database mean")
    check_same_grid(data.shape, geometry, sd.shape, sd_geom, what="database SD")
    u_img, u_db = load_sidecar(input_image).get("Units"), load_sidecar(mean_image).get("Units")
    if u_img and u_db and u_img != u_db:
        raise ValueError(f"image Units {u_img!r} differ from the database's {u_db!r}")

    valid = np.isfinite(sd) & (sd > min_sd) & np.isfinite(data) & np.isfinite(mu)
    if mask is not None:
        m, m_geom = load_image(mask, with_geometry=True)
        check_same_grid(data.shape, geometry, m.shape, m_geom, what="mask")
        valid &= m > 0
    z = np.full(data.shape, np.nan)
    z[valid] = (data[valid] - mu[valid]) / sd[valid]
    z = z.astype(np.float32)

    path = None
    if outdir is not None:
        path = save_nifti(
            z,
            Path(outdir) / name,
            geometry=geometry,
            sidecar={
                "Units": "z",
                "NormalDatabase": {"Mean": str(mean_image), "SD": str(sd_image)},
                "NumberOfSubjects": load_sidecar(mean_image).get("NumberOfSubjects"),
                "Sources": [str(input_image)],
            },
            provenance=build_provenance(
                step="quant.static.zscore.zscore_map",
                inputs=[input_image, mean_image, sd_image] + ([mask] if mask else []),
                parameters={"min_sd": min_sd},
            ),
        )
    return {"image": z, "n_valid": int(valid.sum()), "path": path}


def zscore_table(subject, controls: Sequence, *, value: str = "mean"):
    """
    Regional z-scores: a subject's regional table against control tables.

    ``subject`` and each control are DataFrames from
    :func:`pet_suite.quant.static.regional.regional_stats` (or paths to their
    TSV files).  Regions are matched by name; each row gets the controls'
    mean, SD and count, and ``z``.
    """
    import pandas as pd

    def _read(t):
        return pd.read_csv(t, sep="\t", na_values="n/a") if isinstance(t, (str, Path)) else t

    subject = _read(subject)
    if len(controls) < MIN_SUBJECTS:
        raise ValueError(f"need at least {MIN_SUBJECTS} control tables")
    stacked = pd.concat(
        [_read(c)[["region", value]].assign(_control=i) for i, c in enumerate(controls)]
    )
    ref = stacked.groupby("region")[value].agg(["mean", "std", "count"])
    ref.columns = ["control_mean", "control_sd", "control_n"]
    out = subject.merge(ref, left_on="region", right_index=True, how="left")
    sd = out["control_sd"].where(out["control_sd"] > 0)
    out["z"] = (out[value] - out["control_mean"]) / sd
    return out
