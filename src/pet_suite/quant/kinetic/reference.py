"""
Simplified reference tissue models: SRTM and SRTM2.

SRTM (Lammertsma & Hume 1996) describes a target region by its reference
region, with three parameters::

    C_T = R1 C_R + (k2 - R1 k2a) C_R ⊗ e^{-k2a t},   k2a = k2 / (1 + BPND)

``R1 = K1/K1'``, ``k2`` the target efflux (1/min), ``BPND`` the binding
potential.  Two ways to fit it:

* :func:`srtm` — nonlinear least squares, for regional TACs.
* :func:`srtm_basis` — the basis-function method (Gunn et al. 1997): for a
  grid of ``k2a`` values the model is linear in ``R1`` and
  ``k2 - R1 k2a``; every curve takes the grid value with the least residual.
  Vectorised, for parametric maps.

SRTM2 (Wu & Carson 2002) fixes the reference efflux ``k2' = k2 / R1``
(e.g. at its median from an SRTM or MRTM fit of high-binding voxels), which
leaves one nonlinear parameter and reduces noise in maps
(:func:`srtm2_basis`)::

    C_T = R1 [C_R + (k2' - k2a) C_R ⊗ e^{-k2a t}],   BPND = R1 k2' / k2a - 1

The reference curve is known only as frame averages; it is interpolated
linearly between frame mid-times (from 0 at t = 0) for the convolution.
The model assumes target and reference behave as one-tissue compartments.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pet_suite.quant.kinetic.models import FrameTimes, conv_exp, frame_average, srtm_tissue

DEFAULT_K2A_RANGE = (0.006, 0.6)  # 1/min
DEFAULT_N_BASIS = 100


def _ref_fine(reference: Sequence[float], frames: FrameTimes) -> np.ndarray:
    cr = np.asarray(reference, float)
    if cr.shape != frames.start.shape or not np.all(np.isfinite(cr)):
        raise ValueError("the reference TAC must be finite, one value per frame")
    return np.interp(frames.grid, np.r_[0.0, frames.mid], np.r_[0.0, cr])


def _basis(cr_fine: np.ndarray, frames: FrameTimes, k2a: np.ndarray) -> np.ndarray:
    """Frame-averaged ``C_R ⊗ e^{-k2a t}`` for each grid value: (n_basis, n_frames)."""
    return np.stack([frame_average(conv_exp(cr_fine, a, frames.dt), frames) for a in k2a])


def _k2a_grid(k2a_range: tuple[float, float], n_basis: int) -> np.ndarray:
    lo, hi = k2a_range
    if not 0 < lo < hi or n_basis < 2:
        raise ValueError("k2a_range must be 0 < low < high and n_basis >= 2")
    return np.geomspace(lo, hi, n_basis)


def _weights(frames: FrameTimes, weights) -> np.ndarray:
    if weights is None or weights == "uniform":
        return np.ones(frames.start.size)
    if isinstance(weights, str):
        if weights != "duration":
            raise ValueError("weights must be 'duration', 'uniform' or an array")
        return frames.duration / frames.duration.mean()
    w = np.asarray(weights, float)
    if w.shape != frames.start.shape:
        raise ValueError("weights must have one value per frame")
    return w


def srtm_basis(
    tacs,
    frames: FrameTimes,
    reference: Sequence[float],
    *,
    k2a_range: tuple[float, float] = DEFAULT_K2A_RANGE,
    n_basis: int = DEFAULT_N_BASIS,
    weights="duration",
) -> dict[str, Any]:
    """
    SRTM by basis functions, for every curve (frames on the last axis).

    Returns ``BPND``, ``R1``, ``k2`` and ``k2a`` arrays (NaN where no basis
    function fits, e.g. all-zero curves), and ``at_bound`` (True where the
    best ``k2a`` is the first or last grid value: widen ``k2a_range``).
    """
    c = np.asarray(tacs, float)
    if c.shape[-1] != frames.start.size:
        raise ValueError(f"TACs have {c.shape[-1]} frames but the timing lists {frames.start.size}")
    cr = np.asarray(reference, float)
    grid = _k2a_grid(k2a_range, n_basis)
    B = _basis(_ref_fine(reference, frames), frames, grid)
    sw = np.sqrt(_weights(frames, weights))
    flat = c.reshape(-1, c.shape[-1]) * sw
    best_rss = np.full(flat.shape[0], np.inf)
    best = np.full((flat.shape[0], 2), np.nan)
    best_i = np.full(flat.shape[0], -1)
    # errstate: macOS Accelerate can raise spurious FP flags in matmul.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for i, b in enumerate(B):
            X = np.stack([cr, b], -1) * sw[:, None]
            pinv = np.linalg.pinv(X)
            theta = flat @ pinv.T
            rss = ((flat - theta @ X.T) ** 2).sum(-1)
            better = rss < best_rss
            best_rss[better], best[better], best_i[better] = rss[better], theta[better], i
    k2a = np.where(best_i >= 0, grid[np.clip(best_i, 0, None)], np.nan)
    R1 = best[:, 0]
    k2 = best[:, 1] + R1 * k2a
    with np.errstate(divide="ignore", invalid="ignore"):
        bp = k2 / k2a - 1.0
    shape = c.shape[:-1]
    return {
        "BPND": bp.reshape(shape),
        "R1": R1.reshape(shape),
        "k2": k2.reshape(shape),
        "k2a": k2a.reshape(shape),
        "at_bound": np.isin(best_i, [0, grid.size - 1]).reshape(shape),
    }


def srtm2_basis(
    tacs,
    frames: FrameTimes,
    reference: Sequence[float],
    *,
    k2_ref: float,
    k2a_range: tuple[float, float] = DEFAULT_K2A_RANGE,
    n_basis: int = DEFAULT_N_BASIS,
    weights="duration",
) -> dict[str, Any]:
    """
    SRTM2 by basis functions with the reference efflux ``k2_ref`` (1/min) fixed.

    Returns ``BPND``, ``R1``, ``k2a`` and ``at_bound``.
    """
    if not k2_ref or k2_ref <= 0:
        raise ValueError("SRTM2 needs a positive k2_ref (1/min)")
    c = np.asarray(tacs, float)
    if c.shape[-1] != frames.start.size:
        raise ValueError(f"TACs have {c.shape[-1]} frames but the timing lists {frames.start.size}")
    cr = np.asarray(reference, float)
    grid = _k2a_grid(k2a_range, n_basis)
    B = _basis(_ref_fine(reference, frames), frames, grid)
    sw = np.sqrt(_weights(frames, weights))
    flat = c.reshape(-1, c.shape[-1]) * sw
    best_rss = np.full(flat.shape[0], np.inf)
    best_r1 = np.full(flat.shape[0], np.nan)
    best_i = np.full(flat.shape[0], -1)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # see srtm_basis
        for i, (a, b) in enumerate(zip(grid, B, strict=True)):
            x = (cr + (k2_ref - a) * b) * sw
            r1 = flat @ x / (x @ x)
            rss = ((flat - r1[:, None] * x) ** 2).sum(-1)
            better = rss < best_rss
            best_rss[better], best_r1[better], best_i[better] = rss[better], r1[better], i
    k2a = np.where(best_i >= 0, grid[np.clip(best_i, 0, None)], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        bp = best_r1 * k2_ref / k2a - 1.0
    shape = c.shape[:-1]
    return {
        "BPND": bp.reshape(shape),
        "R1": best_r1.reshape(shape),
        "k2a": k2a.reshape(shape),
        "at_bound": np.isin(best_i, [0, grid.size - 1]).reshape(shape),
    }


def srtm(
    tac: Sequence[float],
    frames: FrameTimes,
    reference: Sequence[float],
    *,
    weights="duration",
) -> dict[str, Any]:
    """
    SRTM by nonlinear least squares for one regional TAC.

    Started from the basis-function solution.  Returns ``params`` (R1, k2,
    BPND), ``se``, ``k2_ref`` (= k2 / R1), ``fitted``, ``rss``, ``success``.
    """
    from scipy.optimize import least_squares

    y = np.asarray(tac, float)
    if y.shape != frames.start.shape or not np.all(np.isfinite(y)):
        raise ValueError("the target TAC must be finite, one value per frame")
    cr_fine = _ref_fine(reference, frames)
    w = np.sqrt(_weights(frames, weights))
    start = srtm_basis(y, frames, reference, weights=weights)
    x0 = [start["R1"], start["k2"], start["BPND"]]
    if not np.all(np.isfinite(x0)):
        x0 = [1.0, 0.1, 1.0]
    lower, upper = [0.0, 1e-4, -0.99], [10.0, 5.0, 50.0]
    x0 = np.clip(np.asarray(x0, float), lower, upper)

    def model(p):
        return frame_average(srtm_tissue(cr_fine, frames.dt, *p), frames)

    res = least_squares(lambda p: w * (model(p) - y), x0, bounds=(lower, upper), method="trf")
    rss = float(2.0 * res.cost)
    dof = max(y.size - 3, 1)
    try:
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(res.jac.T @ res.jac) * rss / dof), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(3, np.nan)
    names = ("R1", "k2", "BPND")
    params = dict(zip(names, res.x.tolist(), strict=True))
    return {
        "params": params,
        "se": dict(zip(names, se.tolist(), strict=True)),
        "k2_ref": params["k2"] / params["R1"] if params["R1"] > 0 else float("nan"),
        "fitted": model(res.x),
        "rss": rss,
        "success": bool(res.success),
    }
