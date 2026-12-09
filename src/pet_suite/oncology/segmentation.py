"""
Threshold-based lesion segmentation on SUV images.

Methods (``method``):

``fixed``
    Voxels with SUV ≥ ``threshold`` (e.g. 2.5, or 4.0 for lymphoma;
    Barrington et al. 2021).
``percent_max``
    Within each volume of interest (``voi``, a label image: one VOI per
    lesion, e.g. a box drawn around it), voxels ≥ ``threshold`` % of the
    VOI's SUVmax (commonly 41 %; Boellaard et al. 2015).  By default only the
    connected part containing the maximum is kept.
``percist``
    Voxels ≥ the PERCIST measurability threshold, 1.5 × liver mean + 2 × liver
    SD (Wahl et al. 2009), from a liver reference region
    (:func:`pet_suite.oncology.reference.reference_region`).
``liver``
    Voxels ≥ ``threshold`` × liver mean (no SD term).

Connected voxels (``connectivity`` 6, 18 or 26) form one lesion; lesions
smaller than ``min_volume_ml`` are dropped; voxels in ``exclude`` (brain,
bladder, kidneys, injection site …) are never lesion.  ``within`` restricts
the search for the global methods.  Lesions are numbered from the hottest
(label 1 = highest SUVmax).

Thresholds segment everything above them, physiological uptake included:
inspect the QC images, and exclude organs with normal high uptake.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.oncology.reference import LIVER_DIAMETER_MM, reference_region, reference_stats

METHODS = ("fixed", "percent_max", "percist", "liver")
_STRUCTURES = {6: 1, 18: 2, 26: 3}


def _structure(connectivity: int) -> np.ndarray:
    from scipy.ndimage import generate_binary_structure

    if connectivity not in _STRUCTURES:
        raise ValueError("connectivity must be 6, 18 or 26")
    return generate_binary_structure(3, _STRUCTURES[connectivity])


def percist_threshold(liver_mean: float, liver_sd: float) -> float:
    """PERCIST 1.0 measurability threshold: ``1.5 × mean + 2 × SD`` of liver."""
    return 1.5 * liver_mean + 2.0 * liver_sd


def _relabel_by_max(
    labels: np.ndarray, image: np.ndarray, voxel_ml: float, min_volume_ml: float
) -> np.ndarray:
    out = np.zeros(labels.shape, np.int32)
    ids = [i for i in np.unique(labels) if i > 0]
    keep = []
    for i in ids:
        m = labels == i
        if m.sum() * voxel_ml + 1e-12 >= min_volume_ml:
            keep.append((float(np.nanmax(image[m])), i))
    for new, (_, i) in enumerate(sorted(keep, key=lambda t: -t[0]), start=1):
        out[labels == i] = new
    return out


def threshold_lesions(
    image: np.ndarray,
    *,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    method: str = "fixed",
    threshold: float | None = None,
    voi: np.ndarray | None = None,
    liver: np.ndarray | None = None,
    within: np.ndarray | None = None,
    exclude: np.ndarray | None = None,
    min_volume_ml: float = 0.0,
    connectivity: int = 26,
    largest_only: bool = True,
) -> dict[str, Any]:
    """
    Lesion label image from a 3-D SUV array.

    Parameters
    ----------
    method, threshold
        See the module notes.  ``threshold`` is an SUV (``fixed``), a
        percentage (``percent_max``, default 41) or a factor of liver mean
        (``liver``, default 1.0); ``percist`` takes none.
    voi
        Label image of volumes of interest (``percent_max``: required).
    liver
        Boolean liver reference mask (``percist``, ``liver``).
    within, exclude
        Boolean masks: search region, and voxels that are never lesion.
    min_volume_ml
        Smallest lesion kept.
    largest_only
        ``percent_max``: keep only the connected part containing the VOI
        maximum.

    Returns
    -------
    dict
        ``labels`` (int32, 0 = background, 1 = hottest lesion),
        ``threshold`` (the SUV threshold used; per VOI for ``percent_max``),
        ``liver`` (reference statistics, if used).
    """
    from scipy.ndimage import label as cc_label

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    image = np.asarray(image, float)
    if image.ndim != 3:
        raise ValueError(f"lesion segmentation needs a 3-D image, got {image.ndim}-D")
    for name, m in (("voi", voi), ("liver", liver), ("within", within), ("exclude", exclude)):
        if m is not None and np.shape(m) != image.shape:
            raise ValueError(f"{name} shape {np.shape(m)} does not match the image {image.shape}")
    if min_volume_ml < 0:
        raise ValueError("min_volume_ml must be >= 0")
    structure = _structure(connectivity)
    voxel_ml = float(np.prod(spacing[:3])) / 1000.0
    allowed = np.isfinite(image)
    if exclude is not None:
        allowed &= ~np.asarray(exclude, bool)
    info: dict[str, Any] = {"method": method}

    if method == "percent_max":
        if voi is None:
            raise ValueError("percent_max needs volumes of interest (voi), one per lesion")
        pct = 41.0 if threshold is None else float(threshold)
        if not 0 < pct < 100:
            raise ValueError("percent_max threshold is a percentage between 0 and 100")
        raw = np.zeros(image.shape, np.int32)
        per_voi = {}
        for k in np.unique(voi):
            if k == 0:
                continue
            region = (voi == k) & allowed
            if not region.any():
                continue
            vmax = float(image[region].max())
            thr = pct / 100.0 * vmax
            m = region & (image >= thr)
            if largest_only:
                cc, _ = cc_label(m, structure)
                peak = np.unravel_index(np.argmax(np.where(region, image, -np.inf)), image.shape)
                m = cc == cc[peak]
            raw[m & (raw == 0)] = int(k)
            per_voi[int(k)] = thr
        info["threshold"] = per_voi
        info["percent"] = pct
        labels = raw
    else:
        if method == "fixed":
            if threshold is None:
                raise ValueError("fixed needs a threshold (SUV)")
            thr = float(threshold)
        else:
            if liver is None:
                raise ValueError(f"{method} needs a liver reference region")
            stats = reference_stats(image, np.asarray(liver, bool))
            info["liver"] = stats
            if method == "percist":
                thr = percist_threshold(stats["mean"], stats["sd"])
            else:
                thr = (1.0 if threshold is None else float(threshold)) * stats["mean"]
        info["threshold"] = thr
        m = allowed & (image >= thr)
        if within is not None:
            m &= np.asarray(within, bool)
        labels, _ = cc_label(m, structure)
    info["labels"] = _relabel_by_max(labels, image, voxel_ml, min_volume_ml)
    return info


def _mask(path_or_array, shape, what) -> np.ndarray | None:
    if path_or_array is None:
        return None
    if isinstance(path_or_array, np.ndarray):
        arr = path_or_array
    else:
        from pet_suite.core.io import load_image

        arr = load_image(path_or_array, dtype=np.float32)
    if arr.shape != tuple(shape):
        raise ValueError(f"{what} shape {arr.shape} does not match the image {tuple(shape)}")
    return arr


def segment_lesions(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    method: str = "fixed",
    threshold: float | None = None,
    voi: str | Path | np.ndarray | None = None,
    liver: str | Path | np.ndarray | Sequence[float] | None = None,
    liver_diameter_mm: float = LIVER_DIAMETER_MM,
    within: str | Path | np.ndarray | None = None,
    exclude: str | Path | np.ndarray | None = None,
    min_volume_ml: float = 0.0,
    connectivity: int = 26,
    qc: bool = True,
    desc: str = "lesions",
) -> dict[str, Any]:
    """
    Segment lesions in an SUV image and measure them.

    Writes ``<input>_desc-<desc>_dseg.nii.gz`` (lesion labels, 1 = hottest),
    the lesion table (:func:`pet_suite.oncology.metrics.lesion_table`) and a
    QC overlay.  ``liver`` is a mask or a sphere centre (``"i,j,k"``, voxel
    indices) of ``liver_diameter_mm`` (default 30 mm, as PERCIST).

    Returns ``labels``, ``threshold``, ``table``, ``summary``, ``path``
    (labels), ``table_path``, ``qc_png``.
    """
    from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
    from pet_suite.core.provenance import build_provenance
    from pet_suite.oncology.metrics import lesion_stats, lesion_table

    input_image = Path(input_image)
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"lesion segmentation needs a 3-D (static) SUV image, got {data.ndim}-D")
    meta = load_sidecar(input_image)
    exclude_mask = None if exclude is None else _mask(exclude, data.shape, "exclude") != 0
    liver_mask = None
    if liver is not None:
        liver_mask = reference_region(
            data, liver, spacing=geometry.spacing, diameter_mm=liver_diameter_mm
        )
    res = threshold_lesions(
        data,
        spacing=geometry.spacing,
        method=method,
        threshold=threshold,
        voi=_mask(voi, data.shape, "voi"),
        liver=liver_mask,
        within=None if within is None else _mask(within, data.shape, "within") != 0,
        exclude=exclude_mask,
        min_volume_ml=min_volume_ml,
        connectivity=connectivity,
    )
    labels = res["labels"]
    path = table_path = qc_png = None
    stats = lesion_stats(data, labels, geometry=geometry, exclude=exclude_mask)
    if outdir is not None:
        outdir = Path(outdir)
        name = derivative_name(input_image, desc).replace("_pet.nii.gz", "_dseg.nii.gz")
        side = {
            "Description": f"lesions, {method} threshold; label 1 = highest SUVmax",
            "SegmentationMethod": method,
            "Threshold": res["threshold"],
            "ThresholdUnits": meta.get("Units"),
            "SUVNormalization": meta.get("SUVNormalization"),
            "Sources": [str(input_image)],
        }
        if "liver" in res:
            side["LiverReference"] = res["liver"]
        path = save_nifti(
            labels, outdir / name, geometry=geometry, dtype=np.int32, sidecar=side,
            provenance=build_provenance(
                step="oncology.segmentation.segment_lesions",
                inputs=[input_image] + [p for p in (voi, liver, within, exclude) if isinstance(p, (str, Path))
                                        and Path(p).exists()],
                parameters={"method": method, "threshold": threshold, "liver_diameter_mm": liver_diameter_mm,
                            "min_volume_ml": min_volume_ml, "connectivity": connectivity},
            ),
        )  # fmt: skip
        table = lesion_table(input_image, path, outdir, exclude=exclude_mask, desc=desc)
        table_path, stats = table["path"], table
        if qc:
            from pet_suite.qc.overlay import plot_overlay

            qc_png = plot_overlay(
                data, labels, outdir / "qc" / name.replace(".nii.gz", ".png"), spacing=geometry.spacing,
                title=f"{stats['summary']['n_lesions']} lesion(s), MTV {stats['summary']['total_volume_ml']:.1f} mL",
            )  # fmt: skip
    return {
        "labels": labels,
        "threshold": res["threshold"],
        "liver": res.get("liver"),
        "table": stats["table"],
        "summary": stats["summary"],
        "path": path,
        "table_path": table_path,
        "qc_png": qc_png,
    }
