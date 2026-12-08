"""
Voxel-wise partial-volume correction: Müller-Gärtner, RBV and iterative Yang.

All three use the same label image and Gaussian PSF as
:mod:`pet_suite.pvc.gtm` (see there for the assumptions).  With ``B`` the PSF
blur and ``c_j`` regional values:

**Müller-Gärtner** (Müller-Gärtner et al. 1992), for grey matter only::

    MG(x) = (I(x) - sum_{j not GM} c_j B(mask_j)(x)) / B(GM)(x)

for grey-matter voxels where ``B(GM) >= min_gm``.  The values ``c_j`` of the
non-grey-matter regions (white matter, CSF, background, ...) come from GTM,
as in PETSurfer, rather than from an eroded white-matter mean.  Other voxels
are NaN.  Grey-matter regions are not separated from each other: spill
between two cortical regions is not corrected.

**Region-based voxel-wise (RBV)** (Thomas et al. 2011)::

    S(x) = sum_j c_j mask_j(x)       (piecewise-constant image of GTM values)
    RBV(x) = I(x) * S(x) / B(S)(x)

which keeps the within-region detail of ``I`` and corrects every region.

**Iterative Yang** (Erlandsson et al. 2012): RBV with ``c_j`` taken as the
regional means of the current estimate instead of GTM, starting from ``I``
and repeated; it needs no matrix inversion but converges slowly for small
regions.

Voxels where ``B(S)`` is (near) zero are set to zero.  Correction amplifies
noise: smooth or average before, not after.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance
from pet_suite.pvc.gtm import FwhmSpec, blur, gtm_values, load_pvc_inputs, psf_fwhm
from pet_suite.segmentation.labels import FREESURFER_REFERENCE_REGIONS

# FreeSurfer grey matter: aseg cortex (3, 42) and aparc cortical labels
# (1000-1999 left, 2000-2999 right, as in aparc+aseg).
FREESURFER_CORTEX = (3, 42)
_APARC_RANGE = (1000, 2999)

_EPS = 1e-6  # relative to the maximum of B(S): below this the voxel is set to 0


def _ids(spec: str | int | Iterable[int], present: np.ndarray) -> tuple[int, ...]:
    """Label ids of a tissue: 'cortex', a named FreeSurfer region, an id or ids."""
    if isinstance(spec, str):
        if spec == "cortex":
            aparc = present[(present >= _APARC_RANGE[0]) & (present <= _APARC_RANGE[1])]
            return tuple(sorted({*FREESURFER_CORTEX, *aparc.tolist()}))
        if spec in FREESURFER_REFERENCE_REGIONS:
            return FREESURFER_REFERENCE_REGIONS[spec]
        raise ValueError(f"unknown tissue {spec!r}: give 'cortex', a named region or label ids")
    if isinstance(spec, (int, np.integer)):
        return (int(spec),)
    return tuple(int(i) for i in spec)


def _segmented(values: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Image with each voxel set to its region's value (0 where index is -1)."""
    out = np.zeros(index.shape)
    inside = index >= 0
    out[inside] = values[index[inside]]
    return out


def _rbv_step(data, segmented, fwhm, spacing):
    blurred = blur(segmented, fwhm, spacing)
    ok = np.abs(blurred) > _EPS * np.abs(blurred).max()
    out = np.zeros_like(data)
    np.divide(data * segmented, blurred, out=out, where=ok)
    return out


def _write(
    image: np.ndarray,
    input_image: Path,
    labels,
    outdir,
    desc: str,
    geometry,
    method: str,
    fwhm: np.ndarray,
    parameters: dict,
    extra: dict | None = None,
) -> Path:
    sidecar = {k: v for k, v in load_sidecar(input_image).items() if k != "Provenance"}
    sidecar.update(
        {
            "PartialVolumeCorrection": method,
            "PSF_FWHM_mm": fwhm.tolist(),
            "Sources": [str(input_image), str(labels)],
            **(extra or {}),
        }
    )
    return save_nifti(
        image.astype(np.float32),
        Path(outdir) / derivative_name(input_image, desc),
        geometry=geometry,
        sidecar=sidecar,
        provenance=build_provenance(
            step=f"pvc.voxelwise.{parameters.pop('_step')}",
            inputs=[input_image] + ([labels] if isinstance(labels, (str, Path)) else []),
            parameters={"fwhm_mm": fwhm.tolist(), **parameters},
        ),
    )


def muller_gartner(
    input_image: str | Path,
    labels: str | Path,
    outdir: str | Path | None = None,
    *,
    fwhm_mm: FwhmSpec = None,
    gm: str | int | Iterable[int] = "cortex",
    min_gm: float = 0.1,
    desc: str = "MG",
) -> dict[str, Any]:
    """
    Müller-Gärtner grey-matter correction with GTM values for other tissue.

    Parameters
    ----------
    input_image
        3-D PET image.
    labels
        Label image on the PET grid covering every region with activity.
    outdir
        Folder for ``<input>_desc-MG…`` (NaN outside corrected grey matter).
    fwhm_mm
        PSF FWHM in mm; default: the sidecar's ``EffectiveResolutionFWHM_mm``.
    gm
        Grey-matter labels: ``"cortex"`` (FreeSurfer 3, 42 and aparc
        1000–2999 present in the image; default), a named region or ids.
    min_gm
        Smallest ``B(GM)`` (fraction of grey-matter signal) to correct; lower
        values divide by little and amplify noise.

    Returns
    -------
    dict
        ``image``, ``gm_labels``, ``nongm_values`` (GTM value per
        non-grey-matter label) and ``path``.
    """
    input_image = Path(input_image)
    if not 0 < min_gm < 1:
        raise ValueError("min_gm must be between 0 and 1")
    fwhm = psf_fwhm(input_image, fwhm_mm)
    data, geometry, lab = load_pvc_inputs(input_image, labels)
    gm_ids = _ids(gm, np.unique(lab))
    gm_mask = np.isin(lab, gm_ids)
    if not gm_mask.any():
        raise ValueError(f"no grey-matter voxels (labels {gm_ids}) in the label image")

    res = gtm_values(data, lab, fwhm, geometry.spacing)
    nongm = ~np.isin(res["ids"], gm_ids)
    values = np.where(nongm, res["corrected"], 0.0)
    spill = blur(_segmented(values, res["index"]), fwhm, geometry.spacing)
    gm_frac = blur(gm_mask, fwhm, geometry.spacing)
    keep = gm_mask & (gm_frac >= min_gm)
    out = np.full(data.shape, np.nan)
    out[keep] = (data[keep] - spill[keep]) / gm_frac[keep]

    nongm_values = {
        int(i): float(v) for i, v in zip(res["ids"][nongm], res["corrected"][nongm], strict=True)
    }
    path = None
    if outdir is not None:
        path = _write(
            out, input_image, labels, outdir, desc, geometry,
            "Muller-Gartner (non-grey-matter values from GTM)", fwhm,
            {"_step": "muller_gartner", "gm": list(gm_ids), "min_gm": min_gm, "desc": desc},
            {"GreyMatterLabels": list(gm_ids), "MinGreyMatterFraction": min_gm},
        )  # fmt: skip
    return {"image": out, "gm_labels": gm_ids, "nongm_values": nongm_values, "path": path}


def rbv(
    input_image: str | Path,
    labels: str | Path,
    outdir: str | Path | None = None,
    *,
    fwhm_mm: FwhmSpec = None,
    desc: str = "RBV",
) -> dict[str, Any]:
    """
    Region-based voxel-wise correction (GTM values, then voxel-wise ratio).

    Parameters as :func:`muller_gartner`.  Returns ``image``, ``gtm`` (region
    ids and their corrected values) and ``path``.
    """
    input_image = Path(input_image)
    fwhm = psf_fwhm(input_image, fwhm_mm)
    data, geometry, lab = load_pvc_inputs(input_image, labels)
    res = gtm_values(data, lab, fwhm, geometry.spacing)
    out = _rbv_step(data, _segmented(res["corrected"], res["index"]), fwhm, geometry.spacing)
    gtm_vals = dict(zip(res["ids"].astype(int).tolist(), res["corrected"].tolist(), strict=True))
    path = None
    if outdir is not None:
        path = _write(
            out, input_image, labels, outdir, desc, geometry,
            "RBV (Thomas 2011)", fwhm, {"_step": "rbv", "desc": desc},
        )  # fmt: skip
    return {"image": out, "gtm": gtm_vals, "path": path}


def iterative_yang(
    input_image: str | Path,
    labels: str | Path,
    outdir: str | Path | None = None,
    *,
    fwhm_mm: FwhmSpec = None,
    iterations: int = 10,
    desc: str = "IY",
) -> dict[str, Any]:
    """
    Iterative Yang correction: RBV with regional means of the current estimate.

    Parameters as :func:`muller_gartner`, plus ``iterations`` (default 10).
    Returns ``image``, ``region_values`` (regional means used in the last
    iteration), ``change`` (relative change of those means per iteration)
    and ``path``.
    """
    from pet_suite.pvc.gtm import gtm_matrix

    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    input_image = Path(input_image)
    fwhm = psf_fwhm(input_image, fwhm_mm)
    data, geometry, lab = load_pvc_inputs(input_image, labels)
    gtm = gtm_matrix(lab, fwhm, geometry.spacing)
    flat = gtm["index"].ravel()

    def means(img):
        return np.bincount(flat, weights=img.ravel(), minlength=gtm["ids"].size) / gtm["counts"]

    estimate, values, change = data, means(data), []
    for _ in range(iterations):
        estimate = _rbv_step(data, _segmented(values, gtm["index"]), fwhm, geometry.spacing)
        new = means(estimate)
        scale = np.maximum(np.abs(values), _EPS * max(np.abs(values).max(), _EPS))
        change.append(float(np.max(np.abs(new - values) / scale)))
        values = new
    path = None
    if outdir is not None:
        path = _write(
            estimate, input_image, labels, outdir, desc, geometry,
            "iterative Yang (Erlandsson 2012)", fwhm,
            {"_step": "iterative_yang", "iterations": iterations, "desc": desc},
            {"Iterations": iterations, "FinalRelativeChange": change[-1]},
        )  # fmt: skip
    return {
        "image": estimate,
        "region_values": dict(zip(gtm["ids"].astype(int).tolist(), values.tolist(), strict=True)),
        "change": change,
        "path": path,
    }
