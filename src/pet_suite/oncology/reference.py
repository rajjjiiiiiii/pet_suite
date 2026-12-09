"""
Reference regions for oncology reads: liver and mediastinal blood pool.

PERCIST 1.0 (Wahl et al. 2009) measures normal liver in a 3 cm diameter
sphere in the right lobe; Deauville / Lugano reads compare lesions with the
mediastinal blood pool and the liver.  A reference region here is either a
mask on the PET grid or a sphere given by its centre (voxel indices) and
diameter in mm:

* ``reference_region(image, "liver_mask.nii.gz")`` — a mask image (or array);
* ``reference_region(image, (60, 80, 45), diameter_mm=30)`` — a sphere;
  ``"60,80,45"`` works too (the command line form).

A sphere is intersected with the finite voxels of the image; it may also be
intersected with a mask (``within``) to keep it inside the organ.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

LIVER_DIAMETER_MM = 30.0
BLOOD_POOL_DIAMETER_MM = 10.0


def sphere_mask(
    shape: Sequence[int],
    spacing: Sequence[float],
    centre: Sequence[float],
    diameter_mm: float,
) -> np.ndarray:
    """Voxels whose centres lie within a sphere (centre in voxel indices)."""
    if diameter_mm <= 0:
        raise ValueError("diameter_mm must be positive")
    centre = np.asarray(centre, float)
    if centre.shape != (3,):
        raise ValueError("centre must be three voxel indices (i, j, k)")
    if np.any(centre < 0) or np.any(centre > np.asarray(shape[:3]) - 1):
        raise ValueError(f"centre {tuple(centre)} is outside the image {tuple(shape[:3])}")
    grids = np.ogrid[tuple(slice(0, n) for n in shape[:3])]
    d2 = sum(((g - c) * s) ** 2 for g, c, s in zip(grids, centre, spacing, strict=True))
    return d2 <= (diameter_mm / 2.0) ** 2


def parse_centre(value: str | Sequence[float]) -> tuple[float, float, float]:
    """``"60,80,45"`` or a sequence -> three voxel indices."""
    if isinstance(value, str):
        parts = [p for p in value.replace(" ", ",").split(",") if p]
        try:
            value = [float(p) for p in parts]
        except ValueError as err:
            raise ValueError(
                f"expected a mask path or 'i,j,k' voxel indices, got {value!r}"
            ) from err
    out = tuple(float(v) for v in value)
    if len(out) != 3:
        raise ValueError(f"a sphere centre needs three voxel indices, got {len(out)}")
    return out  # type: ignore[return-value]


def _is_centre(region: Any) -> bool:
    if isinstance(region, str):
        return not Path(region).exists() and "," in region
    if isinstance(region, np.ndarray):
        return region.ndim == 1
    return isinstance(region, (tuple, list))


def reference_region(
    image: np.ndarray,
    region: str | Path | np.ndarray | Sequence[float],
    *,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    diameter_mm: float = LIVER_DIAMETER_MM,
    within: np.ndarray | None = None,
) -> np.ndarray:
    """
    Boolean mask of a reference region on the grid of ``image``.

    ``region`` is a mask (path or array) or a sphere centre (voxel indices,
    a sequence or ``"i,j,k"``) with ``diameter_mm``.  Only finite image
    voxels are kept; ``within`` further restricts the region.
    """
    if _is_centre(region):
        mask = sphere_mask(image.shape, spacing, parse_centre(region), diameter_mm)
    else:
        if isinstance(region, np.ndarray):
            mask = region != 0
        else:
            from pet_suite.core.io import load_image

            mask = load_image(region, dtype=np.float32) != 0
        if mask.shape != image.shape[:3]:
            raise ValueError(
                f"reference mask shape {mask.shape} does not match the image {image.shape[:3]}"
            )
    mask = mask & np.isfinite(image)
    if within is not None:
        mask &= within
    if not mask.any():
        raise ValueError("the reference region has no finite voxels")
    return mask


def reference_stats(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Mean, SD, median, max and voxel count of ``image`` in ``mask``."""
    v = image[mask & np.isfinite(image)]
    if v.size == 0:
        raise ValueError("the reference region has no finite voxels")
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "max": float(v.max()),
        "n_voxels": int(v.size),
    }
