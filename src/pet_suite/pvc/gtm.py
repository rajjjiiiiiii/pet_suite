"""
Geometric transfer matrix (GTM) partial-volume correction.

A PET image is the true activity blurred by the scanner's point-spread
function (PSF).  If the activity is constant within each region of a label
image, the observed mean in region *i* is a mix of the true values of all
regions (Rousset et al. 1998)::

    t_i = sum_j W_ij c_j,   W_ij = mean over region i of (PSF * mask_j)

``PSF * mask_j`` is region *j*'s *regional spread function*.  Solving
``W c = t`` gives the corrected regional values ``c``.  GTM corrects regional
means only; :mod:`pet_suite.pvc.voxelwise` builds voxel-wise corrections on it.

Assumptions and choices
-----------------------
* Every region with activity must be labelled, including the background
  (label 0: everything unlabelled, such as scalp and skull), which is a GTM
  region by default; leaving activity out biases the neighbouring regions.
* The PSF is a Gaussian, stationary across the field of view, given as FWHM
  in mm along the voxel axes.  ``fwhm_mm=None`` reads
  ``EffectiveResolutionFWHM_mm`` from the sidecar, as written by
  :func:`pet_suite.preprocessing.smoothing.smooth_to_resolution`.
* The labels are on the PET grid (resample them with
  :func:`pet_suite.registration.registration.labels_to_pet`).  Labels at
  PET resolution model region boundaries coarsely; this is the main error
  source on real data.
* Outside the image counts as zero activity (the PSF model conserves mass).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import ImageGeometry, load_image, load_sidecar
from pet_suite.core.provenance import build_provenance, write_provenance_json
from pet_suite.segmentation.labels import check_same_grid, load_labels, read_label_table

FwhmSpec = float | Sequence[float] | None


def psf_fwhm(image: str | Path | None, fwhm_mm: FwhmSpec) -> np.ndarray:
    """PSF FWHM per axis (mm): ``fwhm_mm`` if given, else the image's sidecar."""
    from pet_suite.preprocessing.smoothing import _per_axis

    if fwhm_mm is None:
        meta = load_sidecar(image) if image is not None else {}
        fwhm_mm = meta.get("EffectiveResolutionFWHM_mm")
        if fwhm_mm is None:
            raise ValueError(
                "give fwhm_mm (the scanner's resolution, FWHM in mm); the sidecar has "
                "no EffectiveResolutionFWHM_mm"
            )
    fwhm = _per_axis(fwhm_mm, "fwhm_mm")
    if not np.any(fwhm > 0):
        raise ValueError("fwhm_mm must be positive")
    return fwhm


def blur(arr: np.ndarray, fwhm_mm: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """The PSF model: Gaussian blur, zero outside the image, in float64."""
    from scipy.ndimage import gaussian_filter

    from pet_suite.preprocessing.smoothing import FWHM_TO_SIGMA

    sigma = np.asarray(fwhm_mm, float) * FWHM_TO_SIGMA / np.asarray(spacing[:3], float)
    return gaussian_filter(np.asarray(arr, dtype=np.float64), sigma, mode="constant")


def load_pvc_inputs(
    input_image: str | Path, labels: str | Path | np.ndarray
) -> tuple[np.ndarray, ImageGeometry, np.ndarray]:
    """A finite 3-D PET image and a label image on its grid."""
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"partial-volume correction needs a 3-D image, got {data.ndim}-D")
    if not np.isfinite(data).all():
        raise ValueError("the image has non-finite voxels; PVC needs finite values everywhere")
    lab, lab_geom = load_labels(labels)
    if not isinstance(labels, np.ndarray):
        check_same_grid(data.shape, geometry, lab.shape, lab_geom)
    elif lab.shape != data.shape:
        raise ValueError(f"labels shape {lab.shape} does not match the image {data.shape}")
    return data, geometry, lab


def gtm_matrix(
    labels: np.ndarray,
    fwhm_mm: np.ndarray,
    spacing: Sequence[float],
    *,
    include_background: bool = True,
) -> dict[str, Any]:
    """
    Geometric transfer matrix of a label image.

    Returns
    -------
    dict
        ``ids`` (region labels, background 0 first if included), ``counts``
        (voxels per region), ``matrix`` (W, regions × regions; row i is the
        mean over region i of each region's spread function) and ``index``
        (per voxel, the row of its region, -1 for excluded voxels).
    """
    ids = np.unique(labels)
    if not include_background:
        ids = ids[ids != 0]
    if ids.size == 0:
        raise ValueError("the label image has no regions")
    index = np.searchsorted(ids, labels)
    index = np.where(
        (index < ids.size) & (ids[np.clip(index, 0, ids.size - 1)] == labels), index, -1
    )
    flat = index.ravel()
    inside = flat >= 0
    counts = np.bincount(flat[inside], minlength=ids.size).astype(float)
    W = np.empty((ids.size, ids.size))
    for j, region in enumerate(ids):
        rsf = blur(labels == region, fwhm_mm, spacing).ravel()
        W[:, j] = np.bincount(flat[inside], weights=rsf[inside], minlength=ids.size) / counts
    return {"ids": ids, "counts": counts, "matrix": W, "index": index}


def gtm_values(
    data: np.ndarray,
    labels: np.ndarray,
    fwhm_mm: np.ndarray,
    spacing: Sequence[float],
    *,
    include_background: bool = True,
) -> dict[str, Any]:
    """
    Observed and GTM-corrected regional means (arrays on one grid).

    Returns the :func:`gtm_matrix` keys plus ``observed`` and ``corrected``
    (one value per region) and ``condition`` (condition number of W).
    """
    gtm = gtm_matrix(labels, fwhm_mm, spacing, include_background=include_background)
    flat = gtm["index"].ravel()
    inside = flat >= 0
    observed = (
        np.bincount(flat[inside], weights=data.ravel()[inside], minlength=gtm["ids"].size)
        / gtm["counts"]
    )
    corrected = np.linalg.solve(gtm["matrix"], observed)
    return {
        **gtm,
        "observed": observed,
        "corrected": corrected,
        "condition": float(np.linalg.cond(gtm["matrix"])),
    }


def _table_path(outdir: Path, source: Path, desc: str) -> Path:
    from pet_suite.quant.static.regional import _table_name

    return outdir / _table_name(source, desc)


def gtm(
    input_image: str | Path,
    labels: str | Path,
    outdir: str | Path | None = None,
    *,
    fwhm_mm: FwhmSpec = None,
    label_table: str | Path | None = None,
    include_background: bool = True,
    desc: str = "GTM",
) -> dict[str, Any]:
    """
    GTM-corrected regional values of a 3-D PET image.

    Parameters
    ----------
    input_image
        3-D PET image (Bq/mL, SUV or SUVR: GTM is linear, so units carry over).
    labels
        Label image on the PET grid covering every region with activity.
    outdir
        Folder for ``<input>_desc-GTM_regions.tsv`` and its JSON sidecar.
    fwhm_mm
        PSF FWHM in mm (one value or three); default: the sidecar's
        ``EffectiveResolutionFWHM_mm``.
    label_table
        BIDS ``*_dseg.tsv`` or FreeSurfer LUT naming the labels.
    include_background
        Treat label 0 as a region (default; it usually holds activity).
    desc
        ``desc-`` label of the table name.

    Returns
    -------
    dict
        ``table`` (region, label, n_voxels, observed, corrected,
        recovery = observed / corrected), ``condition`` (of the GTM;
        large values mean small or similar regions amplify noise),
        ``matrix``, ``units`` and ``path``.
    """
    import pandas as pd

    input_image = Path(input_image)
    fwhm = psf_fwhm(input_image, fwhm_mm)
    data, geometry, lab = load_pvc_inputs(input_image, labels)
    res = gtm_values(data, lab, fwhm, geometry.spacing, include_background=include_background)
    names = read_label_table(label_table) if label_table else {}
    with np.errstate(divide="ignore", invalid="ignore"):
        recovery = res["observed"] / res["corrected"]
    table = pd.DataFrame(
        {
            "region": [
                names.get(int(i), "background" if i == 0 else str(int(i))) for i in res["ids"]
            ],
            "label": res["ids"].astype(int),
            "n_voxels": res["counts"].astype(int),
            "observed": res["observed"],
            "corrected": res["corrected"],
            "recovery": recovery,
        }
    )
    units = load_sidecar(input_image).get("Units")

    path = None
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        path = _table_path(outdir, input_image, desc)
        table.to_csv(path, sep="\t", index=False, float_format="%.6g", na_rep="n/a")
        write_provenance_json(
            path.with_suffix(".json"),
            {
                "Units": units,
                "PartialVolumeCorrection": "GTM (Rousset 1998)",
                "PSF_FWHM_mm": fwhm.tolist(),
                "GTMConditionNumber": res["condition"],
                "Columns": {
                    "observed": "mean of the image in the region",
                    "corrected": "GTM-corrected regional value",
                    "recovery": "observed / corrected",
                },
                "Provenance": build_provenance(
                    step="pvc.gtm.gtm",
                    inputs=[input_image, labels] + ([label_table] if label_table else []),
                    parameters={
                        "fwhm_mm": fwhm.tolist(),
                        "include_background": include_background,
                        "desc": desc,
                    },
                ),
            },
        )
    return {
        "table": table,
        "condition": res["condition"],
        "matrix": res["matrix"],
        "units": units,
        "path": path,
    }
