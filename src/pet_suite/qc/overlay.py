"""
Quality-control figures: a mask or label outline over a PET image.

Three orthogonal slices through the mask's centre of mass (or the volume
centre), with the mask outlined, so a misplaced reference region or a failed
resampling is visible at a glance.  Slices are shown on the voxel grid, scaled
by voxel size; they are not reoriented to anatomical view for oblique images.

Drawn with matplotlib's Agg canvas directly, so it never changes the
interactive backend of the calling program.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _slices(volume: np.ndarray, centre: Sequence[int]) -> list[np.ndarray]:
    i, j, k = centre
    return [volume[i, :, :], volume[:, j, :], volume[:, :, k]]


def plot_overlay(
    image: np.ndarray,
    mask: np.ndarray | None,
    out_png: str | Path,
    *,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    title: str = "",
    vmax_percentile: float = 99.5,
    cmap: str = "magma",
) -> Path:
    """
    Save a 3-panel PNG of ``image`` with ``mask`` (nonzero voxels) outlined.

    Parameters
    ----------
    image
        3-D array.
    mask
        3-D array on the same grid (boolean or labels), or ``None``.
    out_png
        Output path; parent folders are created.
    spacing
        Voxel size, for correct aspect ratios.
    vmax_percentile
        Upper display limit, as a percentile of the finite image values.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    image = np.asarray(image, dtype=float)
    if image.ndim != 3:
        raise ValueError(f"plot_overlay needs a 3-D image, got {image.ndim}-D")
    has_mask = mask is not None and np.any(mask)
    if mask is not None:
        mask = np.asarray(mask) > 0
        if mask.shape != image.shape:
            raise ValueError(f"mask {mask.shape} and image {image.shape} differ in shape")
    if has_mask:
        centre = [int(round(c)) for c in np.argwhere(mask).mean(axis=0)]
    else:
        centre = [s // 2 for s in image.shape]

    finite = image[np.isfinite(image)]
    vmax = float(np.percentile(finite, vmax_percentile)) if finite.size else 1.0
    vmin = min(0.0, float(finite.min())) if finite.size else 0.0
    sx, sy, sz = (float(s) for s in spacing[:3])
    # each panel shows (rows, cols) = (first axis, second axis), transposed for display
    aspects = [sz / sy, sz / sx, sy / sx]
    names = [f"i = {centre[0]}", f"j = {centre[1]}", f"k = {centre[2]}"]

    fig = Figure(figsize=(11, 4), dpi=100)
    FigureCanvasAgg(fig)
    shown = np.nan_to_num(image, nan=vmin)
    for n, (panel, aspect) in enumerate(zip(_slices(shown, centre), aspects)):
        ax = fig.add_subplot(1, 3, n + 1)
        ax.imshow(panel.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect=aspect)
        if has_mask:
            outline = _slices(mask.astype(float), centre)[n]
            if outline.any():
                ax.contour(outline.T, levels=[0.5], colors="cyan", linewidths=0.8)
        ax.set_title(names[n], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    return out_png
