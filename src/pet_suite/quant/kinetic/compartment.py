"""
Compartment models with an arterial plasma input: 1TC, 2TC, irreversible 2TC.

The measured concentration in a frame is the frame average of::

    C_PET(t) = (1 - vB) C_T(t) + vB C_WB(t)

with ``C_T`` the tissue model (:mod:`pet_suite.quant.kinetic.models`) driven by
the metabolite-corrected plasma ``Cp`` and ``C_WB`` the whole blood (plasma
if no whole-blood curve is given).  Fits are weighted nonlinear least squares
(``scipy.optimize.least_squares``, trust-region reflective, bounded), started
from a few initial guesses; the best fit is kept.

Derived quantities:

* 1TC: ``VT = K1 / k2``.
* 2TC: ``VT = K1/k2 (1 + k3/k4)``, ``VND = K1/k2``, ``BPND = k3/k4``
  (NaN if the fitted ``k4`` is ~0: compare AIC with 1TC and 2TCi).
* irreversible 2TC (``k4 = 0``): ``Ki = K1 k3 / (k2 + k3)``.

Weights default to frame duration (longer frames have more counts).  The
parameter ``SE`` columns are from the Jacobian at the solution and scale with
the residual variance; they are a guide, not confidence intervals.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pet_suite.quant.kinetic.models import (
    FrameTimes,
    InputFunction,
    frame_average,
    tissue_1tc,
    tissue_2tc,
)

MODELS: dict[str, dict[str, Any]] = {
    "1tc": {
        "params": ("K1", "k2"),
        "init": [(0.1, 0.1), (0.5, 0.2), (0.05, 0.02)],
        "upper": (5.0, 5.0),
    },
    "2tc": {
        "params": ("K1", "k2", "k3", "k4"),
        "init": [(0.1, 0.1, 0.05, 0.05), (0.3, 0.3, 0.1, 0.02), (0.05, 0.05, 0.02, 0.1)],
        "upper": (5.0, 5.0, 2.0, 2.0),
    },
    "2tci": {
        "params": ("K1", "k2", "k3"),
        "init": [(0.1, 0.1, 0.05), (0.3, 0.3, 0.1), (0.05, 0.05, 0.01)],
        "upper": (5.0, 5.0, 2.0),
    },
}
VB_INIT, VB_UPPER = 0.05, 0.3
K4_MIN = 1e-5  # 1/min; below this a 2TC VT is reported as NaN


def _weights(frames: FrameTimes, weights: str | Sequence[float] | None) -> np.ndarray:
    if weights is None or weights == "uniform":
        return np.ones(frames.start.size)
    if isinstance(weights, str):
        if weights != "duration":
            raise ValueError("weights must be 'duration', 'uniform' or an array")
        w = frames.duration / frames.duration.mean()
    else:
        w = np.asarray(weights, float)
        if w.shape != frames.start.shape or np.any(w < 0):
            raise ValueError("weights must be non-negative, one per frame")
    return w


def predict(
    model: str,
    params: Sequence[float],
    frames: FrameTimes,
    blood: InputFunction,
    vB: float = 0.0,
) -> np.ndarray:
    """Frame-averaged PET concentration predicted by a compartment model."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}")
    grid = frames.grid
    cp = blood.on_grid(grid, "plasma")
    p = list(params)
    if model == "1tc":
        ct = tissue_1tc(cp, frames.dt, *p)
    elif model == "2tc":
        ct = tissue_2tc(cp, frames.dt, *p)
    else:
        ct = tissue_2tc(cp, frames.dt, *p, 0.0)
    if vB:
        ct = (1.0 - vB) * ct + vB * blood.on_grid(grid, "whole_blood")
    return frame_average(ct, frames)


def derived(model: str, values: dict[str, float]) -> dict[str, float]:
    """Macro parameters (VT, Ki, ...) from fitted rate constants."""
    K1, k2 = values["K1"], values["k2"]
    out: dict[str, float] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        if model == "1tc":
            out["VT"] = K1 / k2
        elif model == "2tc":
            k3, k4 = values["k3"], values["k4"]
            out["VND"] = K1 / k2
            # k4 ~ 0: no measurable release (irreversible-looking or a 1TC
            # curve); k3/k4 is then undetermined, so BPND and VT are NaN.
            ratio = k3 / k4 if k4 > K4_MIN else np.nan
            out["BPND"] = ratio
            out["VT"] = K1 / k2 * (1.0 + ratio)
        else:
            k3 = values["k3"]
            out["Ki"] = K1 * k3 / (k2 + k3)
    return {k: float(v) for k, v in out.items()}


def fit_compartment(
    tac: Sequence[float],
    frames: FrameTimes,
    blood: InputFunction,
    model: str = "1tc",
    *,
    fit_vb: bool = True,
    vB: float = 0.0,
    weights: str | Sequence[float] | None = "duration",
    init: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """
    Fit a compartment model to one time-activity curve.

    Parameters
    ----------
    tac
        Decay-corrected concentration per frame (same unit as the input).
    frames
        Frame timing (minutes), e.g. ``FrameTimes.from_seconds(...)``.
    blood
        Plasma input (and optionally whole blood) in the same unit.
    model : {"1tc", "2tc", "2tci"}
    fit_vb
        Fit the blood volume fraction (default); else fix it at ``vB``.
    weights
        ``"duration"`` (default), ``"uniform"`` or one weight per frame.
    init
        Initial guesses for the rate constants (default: a few per model).

    Returns
    -------
    dict
        ``params`` (rate constants, and ``vB``), ``se`` (standard errors),
        ``derived`` (VT, Ki, ...), ``fitted`` (frame values), ``rss``
        (weighted), ``aic``, ``success``.
    """
    from scipy.optimize import least_squares

    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}")
    y = np.asarray(tac, float)
    if y.shape != frames.start.shape:
        raise ValueError(f"TAC has {y.size} values but there are {frames.start.size} frames")
    if not np.all(np.isfinite(y)):
        raise ValueError("TAC values must be finite")
    spec = MODELS[model]
    names = list(spec["params"])
    w = np.sqrt(_weights(frames, weights))
    lower = [0.0] * len(names)
    upper = list(spec["upper"])
    starts = [list(s) for s in (init or spec["init"])]
    if fit_vb:
        names.append("vB")
        lower.append(0.0)
        upper.append(VB_UPPER)
        starts = [s + [VB_INIT] for s in starts]

    def residuals(p):
        rates = p[: len(spec["params"])]
        vb = p[-1] if fit_vb else vB
        return w * (predict(model, rates, frames, blood, vb) - y)

    best = None
    for x0 in starts:
        x0 = np.clip(x0, lower, upper)
        res = least_squares(residuals, x0, bounds=(lower, upper), x_scale="jac", method="trf")
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    n, k = y.size, p.size
    rss = float(2.0 * best.cost)
    dof = max(n - k, 1)
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * rss / dof
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    values = dict(zip(names, p.tolist(), strict=True))
    if not fit_vb:
        values["vB"] = float(vB)
    fitted = predict(model, p[: len(spec["params"])], frames, blood, values["vB"])
    return {
        "model": model,
        "params": values,
        "se": dict(zip(names, se.tolist(), strict=True)),
        "derived": derived(model, values),
        "fitted": fitted,
        "rss": rss,
        "aic": float(n * np.log(max(rss, 1e-300) / n) + 2 * k),
        "success": bool(best.success),
    }
