"""
Label images, reference regions and label tables.

A *label image* assigns an integer region label to every voxel (0 =
background), e.g. a FreeSurfer ``aseg`` or an atlas warped to the subject.
pet_suite measures PET within labels on the **PET grid**: a label image must
have the PET image's shape and geometry, or be resampled onto it first with
:func:`labels_to_grid` (nearest-label interpolation, physical space; it does
not register images: for labels from the MRI use
:func:`pet_suite.registration.registration.labels_to_pet`).

Reference regions
-----------------
:data:`FREESURFER_REFERENCE_REGIONS` names the reference regions in
FreeSurfer ``aseg`` labels (FreeSurferColorLUT):

======================  ==================================================
name                    labels
======================  ==================================================
``cerebellar_gray``     8, 47  (Left/Right-Cerebellum-Cortex)
``whole_cerebellum``    7, 8, 46, 47  (cerebellar cortex + white matter)
``brainstem``           16  (Brain-Stem; aseg has no separate pons)
``cerebral_white``      2, 41  (Left/Right-Cerebral-White-Matter)
======================  ==================================================

White-matter references are usually eroded (``erode_mm``) to keep them clear
of grey-matter spill-in.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import (
    ImageGeometry,
    derivative_name,
    load_image,
    load_sidecar,
    save_nifti,
)
from pet_suite.core.provenance import build_provenance

FREESURFER_REFERENCE_REGIONS: dict[str, tuple[int, ...]] = {
    "cerebellar_gray": (8, 47),
    "whole_cerebellum": (7, 8, 46, 47),
    "brainstem": (16,),
    "cerebral_white": (2, 41),
}

DEFAULT_MIN_VOXELS = 10


# ── Label images ────────────────────────────────────────────────────────────


def load_labels(labels: str | Path | np.ndarray) -> tuple[np.ndarray, ImageGeometry]:
    """Load a 3-D label image as integers; non-integer values are an error."""
    data, geometry = load_image(labels, dtype=None, with_geometry=True)
    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError(f"a label image must be 3-D, got {data.ndim}-D")
    if not np.issubdtype(data.dtype, np.integer):
        if not np.all(np.isfinite(data)) or not np.allclose(data, np.round(data)):
            raise ValueError(
                "label image has non-integer values: is it a probability map, or was it "
                "resampled with linear interpolation? Use labels_to_grid (nearest label)."
            )
        data = np.round(data)
    return data.astype(np.int64), geometry


def check_same_grid(
    shape_a: Sequence[int],
    geom_a: ImageGeometry,
    shape_b: Sequence[int],
    geom_b: ImageGeometry,
    *,
    what: str = "label image",
    atol_mm: float = 1e-3,
) -> None:
    """Raise if two images do not share voxel grid and physical placement."""
    problems = []
    if tuple(shape_a[:3]) != tuple(shape_b[:3]):
        problems.append(f"shape {tuple(shape_b[:3])} vs {tuple(shape_a[:3])}")
    if not np.allclose(geom_a.spacing, geom_b.spacing, atol=atol_mm):
        problems.append(f"spacing {geom_b.spacing} vs {geom_a.spacing}")
    if not np.allclose(geom_a.origin, geom_b.origin, atol=atol_mm):
        problems.append(f"origin {geom_b.origin} vs {geom_a.origin}")
    da = np.eye(3) if geom_a.direction is None else np.asarray(geom_a.direction)
    db = np.eye(3) if geom_b.direction is None else np.asarray(geom_b.direction)
    if not np.allclose(da, db, atol=1e-4):
        problems.append("orientation differs")
    if problems:
        raise ValueError(
            f"{what} is not on the PET grid ({'; '.join(problems)}); "
            "resample it with pet_suite.segmentation.labels.labels_to_grid"
        )


def labels_to_grid(
    labels: str | Path,
    target: str | Path,
    outdir: str | Path | None = None,
    *,
    desc: str = "petgrid",
) -> dict[str, Any]:
    """
    Resample a label image onto a target image's grid, keeping labels intact.

    Uses ANTs ``genericLabel`` interpolation in physical space with an
    identity transform: both images must already be aligned (same subject
    space).  It does not register them.
    """
    import ants

    name = derivative_name(labels, desc)
    lab = ants.image_read(str(labels))
    tgt = ants.image_read(str(target))
    if tgt.dimension == 4:
        tgt = ants.slice_image(tgt, axis=3, idx=0)
    out = ants.resample_image_to_target(lab, tgt, interp_type="genericLabel")
    data = np.round(out.numpy()).astype(np.int64)
    geometry = ImageGeometry.from_ants(out)
    present = set(np.unique(load_labels(labels)[0])) - {0}
    kept = set(np.unique(data)) - {0}
    path = None
    if outdir is not None:
        sidecar = dict(load_sidecar(labels))
        sidecar.pop("Provenance", None)
        sidecar["Sources"] = [str(labels), str(target)]
        path = save_nifti(
            data,
            Path(outdir) / name,
            geometry=geometry,
            dtype=np.int32,
            sidecar=sidecar,
            provenance=build_provenance(
                step="segmentation.labels.labels_to_grid", inputs=[labels, target]
            ),
        )
    return {
        "labels": data,
        "geometry": geometry,
        "lost_labels": sorted(present - kept),
        "path": path,
    }


# ── Regions ─────────────────────────────────────────────────────────────────


def region_ids(region: str | int | Iterable[int]) -> tuple[int, ...]:
    """Label ids for a reference-region name, one id, or a list of ids."""
    if isinstance(region, str):
        if region not in FREESURFER_REFERENCE_REGIONS:
            raise ValueError(
                f"unknown region {region!r}; named regions: "
                f"{sorted(FREESURFER_REFERENCE_REGIONS)}, or give label ids"
            )
        return FREESURFER_REFERENCE_REGIONS[region]
    if isinstance(region, (int, np.integer)):
        return (int(region),)
    ids = tuple(int(i) for i in region)
    if not ids:
        raise ValueError("empty list of label ids")
    return ids


def erode_mask(mask: np.ndarray, spacing: Sequence[float], mm: float) -> np.ndarray:
    """
    Keep voxels more than ``mm`` millimetres (Euclidean, physical) from the
    mask's edge.  ``mm = 0`` returns the mask unchanged.
    """
    from scipy import ndimage

    mask = np.asarray(mask, dtype=bool)
    if mm <= 0:
        return mask.copy()
    # pad so the volume edge counts as outside the mask
    padded = np.pad(mask, 1)
    dist = ndimage.distance_transform_edt(padded, sampling=[float(s) for s in spacing[:3]])
    return (dist > mm)[1:-1, 1:-1, 1:-1]


def region_mask(
    labels: np.ndarray,
    region: str | int | Iterable[int],
    *,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    erode_mm: float = 0.0,
    min_voxels: int = DEFAULT_MIN_VOXELS,
) -> np.ndarray:
    """Boolean mask of a region's labels, optionally eroded; errors if too small."""
    ids = region_ids(region)
    mask = np.isin(labels, ids)
    if not mask.any():
        raise ValueError(f"no voxel carries labels {list(ids)}")
    mask = erode_mask(mask, spacing, erode_mm)
    if mask.sum() < min_voxels:
        raise ValueError(
            f"region {region!r} has {int(mask.sum())} voxels after {erode_mm:g} mm erosion "
            f"(at least {min_voxels} needed)"
        )
    return mask


# ── Label tables ────────────────────────────────────────────────────────────


def read_label_table(path: str | Path) -> dict[int, str]:
    """
    Label id -> name, from a BIDS ``*_dseg.tsv`` (columns ``index`` and
    ``name``) or a FreeSurfer colour LUT (``id name R G B A`` per line,
    ``#`` comments).
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    header = lines[0].split("\t") if lines else []
    if "index" in header and "name" in header:
        reader = csv.DictReader(lines, delimiter="\t")
        return {int(row["index"]): row["name"] for row in reader}
    table: dict[int, str] = {}
    for line in lines:
        parts = line.split("#", 1)[0].split()
        if len(parts) >= 2 and parts[0].lstrip("-").isdigit():
            table[int(parts[0])] = parts[1]
    if not table:
        raise ValueError(f"{path}: not a BIDS dseg.tsv or FreeSurfer LUT")
    return table


def merge_regions(
    groups: Mapping[str, str | int | Iterable[int]],
) -> dict[str, tuple[int, ...]]:
    """Normalise a ``{name: region}`` mapping to ``{name: (label ids)}``."""
    return {str(name): region_ids(region) for name, region in groups.items()}
