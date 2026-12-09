"""
Lesion metrics: SUVmax, SUVmean, SUVpeak, metabolic tumour volume, TLG.

For each lesion (a label in a lesion image on the PET grid):

=============  ===============================================================
``volume_ml``  metabolic tumour volume (MTV), voxel count × voxel volume
``max``        highest voxel value (SUVmax)
``mean``       mean over the lesion (SUVmean)
``peak``       SUVpeak: highest mean in a 1 mL sphere (diameter 12.4 mm)
               centred on a lesion voxel
``TLG``        total lesion glycolysis, ``mean × volume_ml``
=============  ===============================================================

plus the voxel of the maximum and the centroid (voxel indices and scanner
coordinates in mm).  Per image: number of lesions, total MTV, total TLG, and
``Dmax_mm``, the largest distance between two lesion centroids (Cottereau et
al. 2020).

SUVpeak follows PERCIST 1.0 (Wahl et al. 2009): a 1 cm³ sphere placed to give
the highest mean.  The sphere's voxel weights are the fraction of each voxel
inside it (from 9³ sub-samples), so the volume is close to 1 mL even for
coarse voxels; the sphere centre is restricted to lesion voxels, but its
mean includes whatever it covers.  Voxels outside the image or NaN do not
count (the mean is renormalised over the rest).

The values are in the image's units: SUVbw, SUL or SUVbsa as written by
:func:`pet_suite.quant.static.suv.compute_suv` (the sidecar's
``SUVNormalization`` is recorded with the table).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

PEAK_VOLUME_ML = 1.0


@lru_cache(maxsize=16)
def _peak_kernel(spacing: tuple[float, ...], volume_ml: float, oversample: int) -> np.ndarray:
    radius = (3.0 * volume_ml * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0)  # mm
    half = [int(np.ceil(radius / s + 0.5)) for s in spacing]
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5  # sub-sample offsets in voxels
    axes = []
    for h, s in zip(half, spacing, strict=True):
        centres = np.arange(-h, h + 1)
        axes.append(((centres[:, None] + sub[None, :]) * s).ravel())
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)
    inside = (x**2 + y**2 + z**2) <= radius**2
    shape = [2 * h + 1 for h in half]
    w = inside.reshape(shape[0], oversample, shape[1], oversample, shape[2], oversample)
    return w.mean(axis=(1, 3, 5))


def peak_kernel(
    spacing: Sequence[float], volume_ml: float = PEAK_VOLUME_ML, oversample: int = 9
) -> np.ndarray:
    """Weights of a sphere of ``volume_ml`` on the voxel grid (fraction of each voxel inside)."""
    if volume_ml <= 0:
        raise ValueError("volume_ml must be positive")
    return _peak_kernel(tuple(float(s) for s in spacing[:3]), float(volume_ml), int(oversample))


def local_mean(
    image: np.ndarray, kernel: np.ndarray, valid: np.ndarray | None = None
) -> np.ndarray:
    """
    Mean of ``image`` under ``kernel`` at every voxel.

    NaN voxels, voxels outside the image and voxels where ``valid`` is False
    do not count; where they make up half the kernel or more, the result is NaN.
    """
    from scipy.ndimage import correlate

    finite = np.isfinite(image)
    if valid is not None:
        finite &= np.asarray(valid, bool)
    num = correlate(np.where(finite, image, 0.0), kernel, mode="constant", cval=0.0)
    den = correlate(finite.astype(float), kernel, mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.5 * kernel.sum(), num / den, np.nan)


def suv_peak(
    image: np.ndarray,
    mask: np.ndarray,
    spacing: Sequence[float],
    *,
    volume_ml: float = PEAK_VOLUME_ML,
    exclude: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    SUVpeak of the region ``mask``: highest 1 mL sphere mean centred in it.

    Voxels in ``exclude`` (e.g. organs with physiological uptake) do not
    count towards the sphere mean.  Returns ``peak`` and ``voxel`` (the
    sphere centre).
    """
    mask = np.asarray(mask, bool)
    if not mask.any():
        raise ValueError("the region is empty")
    kernel = peak_kernel(spacing, volume_ml)
    half = np.array(kernel.shape) // 2
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - half, 0)
    hi = np.minimum(idx.max(0) + half + 1, image.shape[:3])
    box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    valid = None if exclude is None else ~np.asarray(exclude, bool)[box]
    means = local_mean(np.asarray(image[box], float), kernel, valid)
    means = np.where(mask[box], means, np.nan)
    if not np.isfinite(means).any():
        return {"peak": float("nan"), "voxel": None}
    best = np.unravel_index(np.nanargmax(means), means.shape)
    return {
        "peak": float(means[best]),
        "voxel": tuple(int(b + a) for a, b in zip(lo, best, strict=True)),
    }


def _world(voxel: np.ndarray, geometry) -> np.ndarray:
    """Scanner coordinates (mm, the image's physical space) of voxel indices."""
    spacing = np.asarray(geometry.spacing[:3], float)
    direction = np.eye(3) if geometry.direction is None else np.asarray(geometry.direction, float)
    return np.asarray(geometry.origin[:3], float) + direction @ (np.asarray(voxel, float) * spacing)


def lesion_stats(
    image: np.ndarray,
    lesions: np.ndarray,
    *,
    geometry=None,
    spacing: Sequence[float] | None = None,
    peak_volume_ml: float = PEAK_VOLUME_ML,
    exclude: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Metrics of every lesion label (> 0) of ``lesions`` in ``image``.

    ``exclude`` voxels do not count towards SUVpeak spheres.

    Returns ``table`` (DataFrame, one row per lesion) and ``summary``
    (``n_lesions``, ``total_volume_ml`` (total MTV), ``total_TLG``,
    ``Dmax_mm``, and the hottest lesion's ``max`` and ``peak``).
    """
    import pandas as pd

    from pet_suite.core.io import ImageGeometry

    image = np.asarray(image, float)
    lesions = np.asarray(lesions)
    if image.ndim != 3 or lesions.shape != image.shape:
        raise ValueError(
            f"need a 3-D image and lesion labels of the same shape, got {image.shape}, {lesions.shape}"
        )
    if geometry is None:
        geometry = ImageGeometry(tuple(spacing) if spacing is not None else (1.0, 1.0, 1.0))
    spacing = geometry.spacing[:3]
    voxel_ml = float(np.prod(spacing)) / 1000.0
    rows = []
    for lab in np.unique(lesions):
        if lab <= 0:
            continue
        m = (lesions == lab) & np.isfinite(image)
        if not m.any():
            continue
        v = image[m]
        idx = np.argwhere(m)
        imax = idx[np.argmax(v)]
        centroid = idx.mean(0)
        pk = suv_peak(image, m, spacing, volume_ml=peak_volume_ml, exclude=exclude)
        volume = m.sum() * voxel_ml
        world = _world(centroid, geometry)
        rows.append({
            "lesion": int(lab),
            "n_voxels": int(m.sum()),
            "volume_ml": volume,
            "max": float(v.max()),
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "peak": pk["peak"],
            "TLG": float(v.mean()) * volume,
            "max_i": int(imax[0]), "max_j": int(imax[1]), "max_k": int(imax[2]),
            "centroid_x_mm": float(world[0]), "centroid_y_mm": float(world[1]),
            "centroid_z_mm": float(world[2]),
        })  # fmt: skip
    table = pd.DataFrame(rows, columns=[
        "lesion", "n_voxels", "volume_ml", "max", "mean", "sd", "peak", "TLG",
        "max_i", "max_j", "max_k", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm",
    ])  # fmt: skip
    dmax = 0.0
    if len(table) > 1:
        c = table[["centroid_x_mm", "centroid_y_mm", "centroid_z_mm"]].to_numpy()
        dmax = float(np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1)).max())
    summary = {
        "n_lesions": len(table),
        "total_volume_ml": float(table["volume_ml"].sum()),
        "total_TLG": float(table["TLG"].sum()),
        "Dmax_mm": dmax if len(table) else float("nan"),
        "max": float(table["max"].max()) if len(table) else float("nan"),
        "peak": float(table["peak"].max()) if len(table) else float("nan"),
    }
    return {"table": table, "summary": summary}


def lesion_table(
    input_image: str | Path,
    lesions: str | Path,
    outdir: str | Path | None = None,
    *,
    peak_volume_ml: float = PEAK_VOLUME_ML,
    exclude: str | Path | np.ndarray | None = None,
    desc: str = "lesions",
) -> dict[str, Any]:
    """
    Lesion metrics of an SUV image and a lesion label image, as a TSV.

    Writes ``<input>_desc-<desc>_lesions.tsv`` (one row per lesion) with a
    JSON sidecar holding the per-image summary, the image units and the
    SUV normalisation.  ``exclude`` (mask) voxels do not count towards
    SUVpeak.  Returns ``table``, ``summary`` and ``path``.
    """
    from pet_suite.core.io import load_image, load_sidecar
    from pet_suite.core.provenance import build_provenance, write_provenance_json
    from pet_suite.segmentation.labels import check_same_grid, load_labels

    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"lesion metrics need a 3-D (static) image, got {data.ndim}-D")
    lab, lab_geom = load_labels(lesions)
    check_same_grid(data.shape, geometry, lab.shape, lab_geom)
    if exclude is not None:
        from pet_suite.oncology.segmentation import _mask

        exclude = _mask(exclude, data.shape, "exclude") != 0
    out = lesion_stats(data, lab, geometry=geometry, peak_volume_ml=peak_volume_ml, exclude=exclude)
    path = None
    if outdir is not None:
        meta = load_sidecar(input_image)
        path = Path(outdir) / _table_name(Path(input_image), desc)
        path.parent.mkdir(parents=True, exist_ok=True)
        out["table"].to_csv(path, sep="\t", index=False, float_format="%.6g", na_rep="n/a")
        write_provenance_json(
            path.with_suffix(".json"),
            {
                "Units": meta.get("Units"),
                "SUVNormalization": meta.get("SUVNormalization"),
                "PeakVolume_mL": peak_volume_ml,
                "CentroidSpace": "scanner (ITK/LPS) coordinates, mm",
                "Summary": out["summary"],
                "Provenance": build_provenance(
                    step="oncology.metrics.lesion_table",
                    inputs=[input_image, lesions],
                    parameters={"peak_volume_ml": peak_volume_ml},
                ),
            },
        )
    return {**out, "path": path}


def _table_name(source: Path, desc: str) -> str:
    from pet_suite.core.io import derivative_name

    return (
        derivative_name(source, desc)
        .replace("_pet.nii.gz", "_lesions.tsv")
        .replace(".nii.gz", "_lesions.tsv")
    )
