"""
Standardized uptake value ratio (SUVR).

.. math::

    \\mathrm{SUVR}(x) = \\frac{C(x)}{\\bar{C}_\\mathrm{ref}}

The image is divided by the mean (or median) of a reference region, which
cancels dose, body size and global scaling.  The reference is given either as
label ids / a named region in a label image on the PET grid
(:data:`pet_suite.segmentation.labels.FREESURFER_REFERENCE_REGIONS`), or as a
ready-made binary mask.

Because the reference statistic is taken from the PET image itself, any
static image in consistent units works: Bq/mL, SUV, or an average of frames.
Use a static image acquired in the tracer's standard window (see
``average_frames(..., tracer_window=True)``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance
from pet_suite.segmentation.labels import (
    DEFAULT_MIN_VOXELS,
    check_same_grid,
    load_labels,
    region_ids,
    region_mask,
)

STATISTICS = ("mean", "median")


def reference_value(
    image: np.ndarray, mask: np.ndarray, statistic: str = "mean"
) -> dict[str, float]:
    """Reference statistic over the finite voxels of ``mask``, with its spread."""
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}")
    values = image[mask & np.isfinite(image)]
    if values.size == 0:
        raise ValueError("reference region has no finite PET voxels")
    value = float(np.mean(values) if statistic == "mean" else np.median(values))
    if not value > 0:
        raise ValueError(f"reference {statistic} is {value:g}; it must be positive")
    sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return {"value": value, "sd": sd, "cv": sd / value, "n_voxels": int(values.size)}


def compute_suvr(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    labels: str | Path | None = None,
    reference: str | int | Iterable[int] = "cerebellar_gray",
    reference_mask: str | Path | None = None,
    erode_mm: float = 0.0,
    statistic: str = "mean",
    min_voxels: int = DEFAULT_MIN_VOXELS,
    qc: bool = True,
    desc: str = "SUVR",
) -> dict[str, Any]:
    """
    SUVR image: a static PET image divided by its reference-region value.

    Parameters
    ----------
    input_image
        Static (3-D) PET image.
    outdir
        Folder for the SUVR image (and a QC overlay in ``qc/``); ``None``
        writes nothing.
    labels
        Label image on the PET grid; the reference is ``reference`` within it.
    reference
        Named region (``"cerebellar_gray"``, ``"whole_cerebellum"``,
        ``"brainstem"``, ``"cerebral_white"``; FreeSurfer aseg labels) or label
        ids.
    reference_mask
        Binary mask on the PET grid, instead of ``labels`` + ``reference``.
    erode_mm
        Erode the reference region by this many millimetres first.
    statistic
        ``"mean"`` (default) or ``"median"`` of the reference voxels.
    min_voxels
        Fewest reference voxels accepted (after erosion).
    qc
        Write a PNG of the reference region over the PET image.
    desc
        BIDS ``desc-`` label of the output.

    Returns
    -------
    dict
        ``image`` (SUVR), ``reference`` (value, sd, cv, n_voxels),
        ``sidecar``, ``path``, ``qc_png``.
    """
    name = derivative_name(input_image, desc)
    if (labels is None) == (reference_mask is None):
        raise ValueError("give labels (with reference) or reference_mask, not both or neither")
    input_image = Path(input_image)
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(
            f"SUVR needs a static 3-D image, got {data.ndim}-D: average the frames of "
            "the SUVR window first (average_frames)"
        )

    if labels is not None:
        lab, lab_geom = load_labels(labels)
        check_same_grid(data.shape, geometry, lab.shape, lab_geom)
        mask = region_mask(
            lab, reference, spacing=geometry.spacing, erode_mm=erode_mm, min_voxels=min_voxels
        )
        ref_desc: dict[str, Any] = {
            "ReferenceRegion": reference if isinstance(reference, str) else None,
            "ReferenceLabels": list(region_ids(reference)),
            "ReferenceLabelImage": str(labels),
        }
        source = labels
    else:
        m, m_geom = load_labels(reference_mask)
        check_same_grid(data.shape, geometry, m.shape, m_geom, what="reference mask")
        mask = region_mask(
            (m > 0).astype(np.int64), 1, spacing=geometry.spacing, erode_mm=erode_mm,
            min_voxels=min_voxels,
        )  # fmt: skip
        ref_desc = {"ReferenceMask": str(reference_mask)}
        source = reference_mask

    ref = reference_value(data, mask, statistic)
    suvr = (data / ref["value"]).astype(np.float32)

    meta = load_sidecar(input_image)
    sidecar = {k: meta[k] for k in ("TracerName", "TracerRadionuclide", "TimeZero") if k in meta}
    if "FrameTimesStart" in meta and "FrameDuration" in meta:
        sidecar["FrameTimesStart"] = meta["FrameTimesStart"]
        sidecar["FrameDuration"] = meta["FrameDuration"]
    sidecar.update({k: v for k, v in ref_desc.items() if v is not None})
    sidecar.update(
        {
            "Units": "unitless",
            "ReferenceErosion_mm": erode_mm,
            "ReferenceStatistic": statistic,
            "ReferenceValue": ref["value"],
            "ReferenceValueUnits": meta.get("Units"),
            "ReferenceVoxels": ref["n_voxels"],
            "ReferenceCV": ref["cv"],
            "Sources": [str(input_image), str(source)],
        }
    )

    path = qc_png = None
    if outdir is not None:
        outdir = Path(outdir)
        path = save_nifti(
            suvr,
            outdir / name,
            geometry=geometry,
            sidecar=sidecar,
            provenance=build_provenance(
                step="quant.static.suvr.compute_suvr",
                inputs=[input_image, source],
                parameters={
                    "reference": reference if labels is not None else None,
                    "erode_mm": erode_mm,
                    "statistic": statistic,
                    "min_voxels": min_voxels,
                },
            ),
        )
        if qc:
            from pet_suite.qc.overlay import plot_overlay

            qc_png = plot_overlay(
                data,
                mask,
                outdir / "qc" / name.replace(".nii.gz", "_reference.png"),
                spacing=geometry.spacing,
                title=f"Reference region ({ref['n_voxels']} voxels, CV {ref['cv']:.1%})",
            )
    return {"image": suvr, "reference": ref, "sidecar": sidecar, "path": path, "qc_png": qc_png}
