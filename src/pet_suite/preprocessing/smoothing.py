"""
Gaussian smoothing and smoothing to a common resolution.

Scanners differ in spatial resolution, so multi-site studies smooth every
image to the same *effective* resolution (e.g. ADNI's uniform 8 mm FWHM)
before comparing SUVRs or pooling z-scores.  Gaussian blurs add in quadrature,
so an image with native resolution ``n`` (FWHM, mm) reaches a target ``t``
with a Gaussian kernel of FWHM::

    k = sqrt(t**2 - n**2)

per axis (Joshi et al. 2009).  An image already at or coarser than the target
is not sharpened: ``n > t`` is an error and ``n == t`` leaves it unchanged.

FWHMs are given in mm along the image's voxel axes (for an oblique image,
along its rows, columns and slices).  Non-finite voxels are excluded from the
smoothing (normalised convolution) and stay non-finite in the output.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))  # ≈ 0.4247


def _per_axis(value: float | Sequence[float], name: str) -> np.ndarray:
    v = np.asarray(value, dtype=float)
    if v.ndim == 0:
        v = np.repeat(v, 3)
    if v.shape != (3,) or not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError(f"{name} must be one non-negative number or three, got {value!r}")
    return v


def kernel_fwhm(
    target_fwhm_mm: float | Sequence[float], native_fwhm_mm: float | Sequence[float]
) -> np.ndarray:
    """
    FWHM (mm, per axis) of the Gaussian that takes ``native`` to ``target``.

    Raises
    ------
    ValueError
        If the native resolution is coarser than the target on any axis.
    """
    target = _per_axis(target_fwhm_mm, "target_fwhm_mm")
    native = _per_axis(native_fwhm_mm, "native_fwhm_mm")
    if np.any(native > target + 1e-9):
        raise ValueError(
            f"native resolution {native.tolist()} mm is coarser than the target "
            f"{target.tolist()} mm: smoothing cannot sharpen an image"
        )
    return np.sqrt(np.clip(target**2 - native**2, 0.0, None))


def gaussian_smooth(
    data: np.ndarray,
    fwhm_mm: float | Sequence[float],
    spacing: Sequence[float],
    *,
    mode: str = "nearest",
) -> np.ndarray:
    """
    Gaussian smoothing with a kernel given as FWHM in mm along the voxel axes.

    A 4-D array is smoothed frame by frame (no smoothing over time).
    Non-finite voxels are left out of the weighted average and stay non-finite.
    ``mode`` is scipy's edge handling: ``"nearest"`` (default) repeats edge
    voxels; ``"constant"`` treats the outside as zero, which conserves the
    total of a mask (used as the PSF model in partial-volume correction).
    """
    from scipy.ndimage import gaussian_filter

    data = np.asarray(data, dtype=np.float32)
    if data.ndim not in (3, 4):
        raise ValueError(f"expected a 3-D or 4-D image, got {data.ndim}-D")
    fwhm = _per_axis(fwhm_mm, "fwhm_mm")
    sigma = fwhm * FWHM_TO_SIGMA / np.asarray(spacing[:3], dtype=float)
    if not np.any(sigma > 0):
        return data.copy()
    if data.ndim == 4:
        sigma = np.append(sigma, 0.0)

    finite = np.isfinite(data)
    if finite.all():
        return gaussian_filter(data, sigma, mode=mode).astype(np.float32)
    filled = np.where(finite, data, 0.0)
    num = gaussian_filter(filled, sigma, mode=mode)
    den = gaussian_filter(finite.astype(np.float32), sigma, mode=mode)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~finite] = np.nan
    return out.astype(np.float32)


def smooth_to_resolution(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    native_fwhm_mm: float | Sequence[float],
    target_fwhm_mm: float | Sequence[float] = 8.0,
    desc: str = "smooth",
) -> dict[str, Any]:
    """
    Smooth a PET image to a common effective resolution.

    Parameters
    ----------
    input_image
        3-D or 4-D PET NIfTI (a 4-D image is smoothed frame by frame).
    outdir
        Folder for the smoothed image and its sidecar; ``None`` writes nothing.
    native_fwhm_mm
        The scanner's (reconstructed) resolution, FWHM in mm: one value, or
        three for the voxel axes (e.g. in-plane and axial).
    target_fwhm_mm
        Effective resolution to reach (default 8 mm, as ADNI).
    desc
        BIDS ``desc-`` label of the output file.

    Returns
    -------
    dict
        ``image`` (array), ``kernel_fwhm_mm`` (per axis) and ``path``.
    """
    name = derivative_name(input_image, desc)
    kernel = kernel_fwhm(target_fwhm_mm, native_fwhm_mm)
    data, geometry = load_image(input_image, with_geometry=True)
    smoothed = gaussian_smooth(data, kernel, geometry.spacing)

    path = None
    if outdir is not None:
        sidecar = {k: v for k, v in load_sidecar(input_image).items() if k != "Provenance"}
        sidecar.update(
            {
                "SmoothingKernelFWHM_mm": kernel.tolist(),
                "EffectiveResolutionFWHM_mm": _per_axis(target_fwhm_mm, "target").tolist(),
                "Sources": [str(input_image)],
            }
        )
        path = save_nifti(
            smoothed,
            Path(outdir) / name,
            geometry=geometry,
            sidecar=sidecar,
            provenance=build_provenance(
                step="preprocessing.smoothing.smooth_to_resolution",
                inputs=[input_image],
                parameters={
                    "native_fwhm_mm": native_fwhm_mm,
                    "target_fwhm_mm": target_fwhm_mm,
                    "desc": desc,
                },
            ),
        )
    return {"image": smoothed, "kernel_fwhm_mm": kernel, "path": path}
