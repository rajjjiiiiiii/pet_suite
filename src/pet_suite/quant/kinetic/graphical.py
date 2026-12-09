"""
Linear (graphical and multilinear) kinetic methods, vectorised over voxels.

All functions take tissue curves ``tacs`` with frames on the **last axis**
(one regional TAC, or a whole image reshaped to ``(..., n_frames)``) and
fit every curve at once.  Integrals run from t = 0 to each frame's mid-time
(trapezoid over frame values, with 0 at t = 0); plasma integrals are exact
for the sampled input.  Only frames with mid-time ``>= t_star`` (minutes)
enter the regression.

Plasma input
------------
* **Patlak** (Patlak et al. 1983), irreversible uptake::

      C_T(t)/C_p(t) = Ki · ∫C_p / C_p(t) + V

* **Logan** (Logan et al. 1990), reversible::

      ∫C_T / C_T(t) = VT · ∫C_p / C_T(t) + b

* **MA1** (Ichise et al. 2002), less noise-induced bias than Logan::

      C_T(t) = γ1 ∫C_p + γ2 ∫C_T,   VT = -γ1/γ2

Reference region (no blood)
---------------------------
* **Logan reference** (Logan et al. 1996)::

      ∫C_T / C_T(t) = DVR · (∫C_R + C_R(t)/k2') / C_T(t) + b

  ``k2'`` (reference efflux, 1/min) may be omitted at late times.
* **MRTM** (Ichise et al. 2003), all frames by default::

      C_T(t) = γ1 ∫C_R + γ2 ∫C_T + γ3 C_R(t),
      BPND = -γ1/γ2 - 1,  k2' = γ1/γ3

* **MRTM2** with ``k2'`` fixed (e.g. from MRTM in a high-binding region)::

      C_T(t) = γ1 (∫C_R + C_R(t)/k2') + γ2 ∫C_T,   BPND = -γ1/γ2 - 1

Results are NaN where a regression cannot be solved (e.g. empty voxels).
Weights default to frame duration.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pet_suite.quant.kinetic.models import (
    FrameTimes,
    InputFunction,
    cumulative_integral,
    frame_average,
)


def _late(frames: FrameTimes, t_star: float, min_frames: int) -> np.ndarray:
    late = frames.mid >= t_star - 1e-9
    if late.sum() < min_frames:
        raise ValueError(
            f"only {int(late.sum())} frame(s) have mid-time >= t_star = {t_star} min; "
            f"need at least {min_frames}"
        )
    return late


def _w(frames: FrameTimes, late: np.ndarray, weights) -> np.ndarray:
    if weights is None or weights == "uniform":
        return np.ones(int(late.sum()))
    if isinstance(weights, str):
        if weights != "duration":
            raise ValueError("weights must be 'duration', 'uniform' or an array")
        return frames.duration[late] / frames.duration[late].mean()
    w = np.asarray(weights, float)
    if w.shape != frames.start.shape:
        raise ValueError("weights must have one value per frame")
    return w[late]


def regress(X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """
    Batched weighted least squares: ``beta`` minimising Σ w (y − X·beta)².

    ``X`` (..., n, p), ``y`` (..., n) with broadcastable leading dims; returns
    (..., p), NaN where the normal equations are singular or inputs non-finite.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if w is not None:
        sw = np.sqrt(np.asarray(w, float))
        X = X * sw[:, None]
        y = y * sw
    shape = np.broadcast_shapes(X.shape[:-2], y.shape[:-1])
    X = np.broadcast_to(X, (*shape, *X.shape[-2:]))
    y = np.broadcast_to(y, (*shape, y.shape[-1]))
    XtX = np.einsum("...np,...nq->...pq", X, X)
    Xty = np.einsum("...np,...n->...p", X, y)
    ok = np.isfinite(XtX).all((-1, -2)) & np.isfinite(Xty).all(-1)
    det = np.where(ok, np.linalg.det(np.where(ok[..., None, None], XtX, np.eye(X.shape[-1]))), 0.0)
    scale = np.einsum("...pp->...", XtX) ** X.shape[-1]
    ok &= np.abs(det) > 1e-12 * np.where(scale > 0, scale, 1.0)
    safe = np.where(ok[..., None, None], XtX, np.eye(X.shape[-1]))
    beta = np.linalg.solve(safe, np.where(ok[..., None], Xty, 0.0)[..., None])[..., 0]
    return np.where(ok[..., None], beta, np.nan)


def _plasma_terms(frames: FrameTimes, blood: InputFunction) -> tuple[np.ndarray, np.ndarray]:
    """Frame-averaged plasma and its exact integral to each frame mid-time."""
    from scipy.integrate import cumulative_trapezoid

    grid = frames.grid
    cp = blood.on_grid(grid, "plasma")
    integral = np.interp(frames.mid, grid, cumulative_trapezoid(cp, grid, initial=0.0))
    return frame_average(cp, frames), integral


def _tacs(tacs, frames: FrameTimes) -> np.ndarray:
    c = np.asarray(tacs, float)
    if c.shape[-1] != frames.start.size:
        raise ValueError(f"TACs have {c.shape[-1]} frames but the timing lists {frames.start.size}")
    return c


def patlak(
    tacs, frames: FrameTimes, blood: InputFunction, *, t_star: float, weights="duration"
) -> dict[str, Any]:
    """Patlak plot: ``Ki`` (mL/cm³/min) and intercept ``V``."""
    c = _tacs(tacs, frames)
    late = _late(frames, t_star, 2)
    cp, icp = _plasma_terms(frames, blood)
    x = icp[late] / cp[late]
    X = np.stack([x, np.ones_like(x)], -1)
    beta = regress(X, c[..., late] / cp[late], _w(frames, late, weights))
    return {"Ki": beta[..., 0], "V": beta[..., 1], "frames_used": np.flatnonzero(late)}


def logan(
    tacs, frames: FrameTimes, blood: InputFunction, *, t_star: float, weights="duration"
) -> dict[str, Any]:
    """Logan plot with plasma input: ``VT`` (mL/cm³)."""
    c = _tacs(tacs, frames)
    late = _late(frames, t_star, 2)
    _, icp = _plasma_terms(frames, blood)
    ict = cumulative_integral(c, frames.mid)
    with np.errstate(divide="ignore", invalid="ignore"):
        ct = np.where(c[..., late] > 0, c[..., late], np.nan)
        x = icp[late] / ct
        y = ict[..., late] / ct
    X = np.stack([x, np.ones_like(x)], -1)
    beta = regress(X, y, _w(frames, late, weights))
    return {"VT": beta[..., 0], "intercept": beta[..., 1], "frames_used": np.flatnonzero(late)}


def ma1(
    tacs, frames: FrameTimes, blood: InputFunction, *, t_star: float, weights="duration"
) -> dict[str, Any]:
    """Ichise MA1 with plasma input: ``VT``."""
    c = _tacs(tacs, frames)
    late = _late(frames, t_star, 3)
    _, icp = _plasma_terms(frames, blood)
    ict = cumulative_integral(c, frames.mid)
    X = np.stack([np.broadcast_to(icp[late], ict[..., late].shape), ict[..., late]], -1)
    beta = regress(X, c[..., late], _w(frames, late, weights))
    with np.errstate(divide="ignore", invalid="ignore"):
        vt = -beta[..., 0] / beta[..., 1]
    return {"VT": vt, "gamma": beta, "frames_used": np.flatnonzero(late)}


def _ref(reference, frames: FrameTimes) -> np.ndarray:
    r = np.asarray(reference, float)
    if r.shape != frames.start.shape or not np.all(np.isfinite(r)):
        raise ValueError("the reference TAC must be finite, one value per frame")
    return r


def logan_reference(
    tacs, frames: FrameTimes, reference: Sequence[float], *, t_star: float,
    k2_ref: float | None = None, weights="duration",
) -> dict[str, Any]:  # fmt: skip
    """Logan reference plot: ``DVR`` and ``BPND = DVR - 1``."""
    c = _tacs(tacs, frames)
    cr = _ref(reference, frames)
    late = _late(frames, t_star, 2)
    icr = cumulative_integral(cr, frames.mid)
    ict = cumulative_integral(c, frames.mid)
    num = icr + (cr / k2_ref if k2_ref else 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ct = np.where(c[..., late] > 0, c[..., late], np.nan)
        x = num[late] / ct
        y = ict[..., late] / ct
    X = np.stack([x, np.ones_like(x)], -1)
    beta = regress(X, y, _w(frames, late, weights))
    return {"DVR": beta[..., 0], "BPND": beta[..., 0] - 1.0, "frames_used": np.flatnonzero(late)}


def mrtm(tacs, frames: FrameTimes, reference: Sequence[float], *, t_star: float = 0.0,
         weights="duration") -> dict[str, Any]:  # fmt: skip
    """Ichise MRTM: ``BPND``, ``k2_ref`` (k2') and ``R1``-like ``gamma3``."""
    c = _tacs(tacs, frames)
    cr = _ref(reference, frames)
    late = _late(frames, t_star, 4)
    icr = cumulative_integral(cr, frames.mid)
    ict = cumulative_integral(c, frames.mid)
    shape = ict[..., late].shape
    X = np.stack(
        [np.broadcast_to(icr[late], shape), ict[..., late], np.broadcast_to(cr[late], shape)], -1
    )
    beta = regress(X, c[..., late], _w(frames, late, weights))
    with np.errstate(divide="ignore", invalid="ignore"):
        bp = -beta[..., 0] / beta[..., 1] - 1.0
        k2r = beta[..., 0] / beta[..., 2]
    return {"BPND": bp, "k2_ref": k2r, "gamma": beta, "frames_used": np.flatnonzero(late)}


def mrtm2(tacs, frames: FrameTimes, reference: Sequence[float], *, k2_ref: float,
          t_star: float = 0.0, weights="duration") -> dict[str, Any]:  # fmt: skip
    """Ichise MRTM2 with fixed ``k2_ref`` (1/min): ``BPND``."""
    if not k2_ref or k2_ref <= 0:
        raise ValueError("MRTM2 needs a positive k2_ref (1/min), e.g. from MRTM")
    c = _tacs(tacs, frames)
    cr = _ref(reference, frames)
    late = _late(frames, t_star, 3)
    icr = cumulative_integral(cr, frames.mid)
    ict = cumulative_integral(c, frames.mid)
    first = (icr + cr / k2_ref)[late]
    X = np.stack([np.broadcast_to(first, ict[..., late].shape), ict[..., late]], -1)
    beta = regress(X, c[..., late], _w(frames, late, weights))
    with np.errstate(divide="ignore", invalid="ignore"):
        bp = -beta[..., 0] / beta[..., 1] - 1.0
    return {"BPND": bp, "gamma": beta, "frames_used": np.flatnonzero(late)}
