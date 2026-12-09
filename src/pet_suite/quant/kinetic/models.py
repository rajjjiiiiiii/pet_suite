"""
Kinetic model building blocks: input functions, convolution, frame averaging.

Conventions
-----------
* Time in **minutes** from ``TimeZero`` (usually injection); rate constants in
  1/min, K1 in mL/cm³/min.  Frame timing (PET-BIDS, seconds) is converted.
* Activity concentrations in one unit throughout (input and tissue), decay
  corrected to the same reference time.
* Models are evaluated on a fine uniform grid (``dt`` = 1 s by default) and
  averaged over each frame, so they predict what a frame measures rather
  than the value at its mid-time.

Convolution with an exponential
-------------------------------
Compartment models need ``(C ⊗ e^{-a t})(t) = ∫_0^t C(τ) e^{-a (t-τ)} dτ``.
With ``C`` piecewise linear on the grid, the integral over each step is
exact, which gives a two-tap recursive filter (:func:`conv_exp`)::

    y[n] = e^{-a dt} y[n-1] + b0 C[n] + b1 C[n-1]

with ``b0 = I1 / dt``, ``b1 = I0 - I1 / dt``,
``I0 = (1 - e^{-a dt}) / a`` and ``I1 = dt / a - (1 - e^{-a dt}) / a²``
(``I0 = dt``, ``I1 = dt²/2`` for ``a = 0``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_DT_MIN = 1.0 / 60.0  # 1 s


@dataclass(frozen=True)
class InputFunction:
    """
    Arterial input: samples of (metabolite-corrected) plasma and whole blood.

    ``time`` in minutes; ``plasma`` the parent-tracer plasma concentration;
    ``whole_blood`` (optional) for the blood-volume term, else plasma is used.
    Before the first sample the input rises linearly from 0 at t = 0.
    """

    time: np.ndarray
    plasma: np.ndarray
    whole_blood: np.ndarray | None = None

    def __post_init__(self) -> None:
        t = np.asarray(self.time, float)
        p = np.asarray(self.plasma, float)
        if t.ndim != 1 or t.shape != p.shape or t.size < 2:
            raise ValueError("input time and plasma must be 1-D, equal length, >= 2 samples")
        if np.any(np.diff(t) <= 0):
            raise ValueError("input sample times must increase strictly")
        if t[0] < 0:
            raise ValueError("input sample times must be >= 0 (minutes from TimeZero)")
        if not np.all(np.isfinite(p)):
            raise ValueError("plasma values must be finite")
        object.__setattr__(self, "time", t)
        object.__setattr__(self, "plasma", p)
        if self.whole_blood is not None:
            wb = np.asarray(self.whole_blood, float)
            if wb.shape != t.shape or not np.all(np.isfinite(wb)):
                raise ValueError("whole_blood must be finite and match time")
            object.__setattr__(self, "whole_blood", wb)

    def on_grid(self, grid: np.ndarray, which: str = "plasma") -> np.ndarray:
        """Linear interpolation onto ``grid`` (0 at t = 0, last value held after)."""
        values = self.plasma if which == "plasma" or self.whole_blood is None else self.whole_blood
        t, v = self.time, values
        if t[0] > 0:
            t, v = np.r_[0.0, t], np.r_[0.0, v]
        return np.interp(grid, t, v)


@dataclass(frozen=True)
class FrameTimes:
    """Frame start and end in minutes, with the fine grid that covers them."""

    start: np.ndarray
    end: np.ndarray
    dt: float = DEFAULT_DT_MIN

    @classmethod
    def from_seconds(cls, start_s, duration_s, dt: float = DEFAULT_DT_MIN) -> FrameTimes:
        start = np.asarray(start_s, float) / 60.0
        end = start + np.asarray(duration_s, float) / 60.0
        if start.ndim != 1 or start.shape != end.shape or start.size < 2:
            raise ValueError("need at least two frames with matching starts and durations")
        if np.any(end <= start) or np.any(start[1:] < end[:-1] - 1e-9) or start[0] < 0:
            raise ValueError("frames must have positive durations, start >= 0 and not overlap")
        return cls(start, end, dt)

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.start + self.end)

    @property
    def duration(self) -> np.ndarray:
        return self.end - self.start

    @property
    def grid(self) -> np.ndarray:
        n = int(np.ceil(self.end[-1] / self.dt)) + 1
        return np.arange(n) * self.dt


def conv_exp(values: np.ndarray, a: float, dt: float) -> np.ndarray:
    """
    Exact convolution of a piecewise-linear signal with ``e^{-a t}``.

    ``values`` are samples on a uniform grid starting at t = 0 (last axis);
    ``a >= 0`` in the same time unit as ``dt``.
    """
    from scipy.signal import lfilter

    if a < 0:
        raise ValueError("decay rate a must be >= 0")
    x = a * dt
    if x < 1e-8:
        i0, i1 = dt, dt * dt / 2
    else:
        e = -np.expm1(-x)  # 1 - e^{-a dt}, accurate for small x
        i0 = e / a
        i1 = dt / a - e / (a * a)
    b0 = i1 / dt
    b1 = i0 - b0
    decay = np.exp(-x)
    values = np.asarray(values, dtype=float)
    y = lfilter([b0, b1], [1.0, -decay], values, axis=-1)
    # lfilter assumes a zero sample before t = 0, i.e. a ramp over [-dt, 0];
    # remove its contribution so that y(0) = 0 exactly.
    n = values.shape[-1]
    return y - b0 * values[..., :1] * decay ** np.arange(n)


def frame_average(fine: np.ndarray, frames: FrameTimes) -> np.ndarray:
    """Mean of a fine-grid signal (last axis) over each frame (exact for linear pieces)."""
    from scipy.integrate import cumulative_trapezoid

    grid = frames.grid
    cum = cumulative_trapezoid(fine, grid, axis=-1, initial=0.0)
    flat = cum.reshape(-1, grid.size)
    lo = np.stack([np.interp(frames.start, grid, row) for row in flat])
    hi = np.stack([np.interp(frames.end, grid, row) for row in flat])
    out = (hi - lo) / frames.duration
    return out.reshape(*fine.shape[:-1], frames.start.size)


def cumulative_integral(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """∫_0^t of samples at ``times`` (trapezoid, with value 0 at t = 0), last axis."""
    from scipy.integrate import cumulative_trapezoid

    t = np.r_[0.0, times]
    v = np.concatenate([np.zeros((*values.shape[:-1], 1)), values], axis=-1)
    return cumulative_trapezoid(v, t, axis=-1, initial=0.0)[..., 1:]


# ── compartment models (fine grid) ──────────────────────────────────────────


def tissue_1tc(cp: np.ndarray, dt: float, K1: float, k2: float) -> np.ndarray:
    """One-tissue compartment: ``C_T = K1 · (Cp ⊗ e^{-k2 t})``."""
    return K1 * conv_exp(cp, k2, dt)


def tissue_2tc(cp: np.ndarray, dt: float, K1: float, k2: float, k3: float, k4: float) -> np.ndarray:
    """
    Two-tissue compartment, total tissue (free + bound); ``k4 = 0`` is irreversible.

    ``C_T = K1/(α2-α1) [(k3+k4-α1) e^{-α1 t} + (α2-k3-k4) e^{-α2 t}] ⊗ Cp``.
    """
    s = k2 + k3 + k4
    disc = np.sqrt(max(s * s - 4.0 * k2 * k4, 0.0))
    a1, a2 = (s - disc) / 2.0, (s + disc) / 2.0
    if a2 - a1 < 1e-10:  # degenerate (k3 = k4 = 0): 1TC
        return tissue_1tc(cp, dt, K1, k2)
    return (K1 / (a2 - a1)) * (
        (k3 + k4 - a1) * conv_exp(cp, a1, dt) + (a2 - k3 - k4) * conv_exp(cp, a2, dt)
    )


def srtm_tissue(cref: np.ndarray, dt: float, R1: float, k2: float, BPnd: float) -> np.ndarray:
    """
    Simplified reference tissue model (Lammertsma & Hume 1996).

    ``C_T = R1 C_R + (k2 - R1 k2a) C_R ⊗ e^{-k2a t}`` with ``k2a = k2 / (1 + BPnd)``.
    """
    k2a = k2 / (1.0 + BPnd)
    return R1 * cref + (k2 - R1 * k2a) * conv_exp(cref, k2a, dt)


def feng_input(t_min: np.ndarray, delay: float = 0.0) -> np.ndarray:
    """
    Feng et al. (1993) model plasma input (FDG-like), arbitrary units.

    For simulations and examples only.
    """
    A1, A2, A3 = 851.1225, 21.8798, 20.8113
    L1, L2, L3 = -4.133859, -0.1191304, -0.01043449
    t = np.clip(np.asarray(t_min, float) - delay, 0.0, None)
    c = (A1 * t - A2 - A3) * np.exp(L1 * t) + A2 * np.exp(L2 * t) + A3 * np.exp(L3 * t)
    return np.where(np.asarray(t_min) >= delay, c, 0.0)
