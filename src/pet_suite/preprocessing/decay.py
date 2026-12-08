"""
Decay correction: apply, remove or re-reference it.

A PET frame measured over ``[s, s + Δ]`` without decay correction holds the
mean activity concentration over the frame.  Correcting it to a reference time
``t_ref`` multiplies it by

.. math::

    f = e^{\\lambda (s - t_\\mathrm{ref})} \\, \\frac{\\lambda \\Delta}{1 - e^{-\\lambda \\Delta}},
    \\qquad \\lambda = \\ln 2 / T_{1/2}

(decay from ``t_ref`` to the frame start, then the average decay within the
frame), which recovers the concentration at ``t_ref`` for a source that only
decays.  This is the per-frame ``DecayFactor`` DICOM scanners report.

Moving an already-corrected image from reference ``t_old`` to ``t_new`` needs
no frame timing: the factor is ``exp(λ (t_old − t_new))`` for every frame.

State lives in the PET-BIDS sidecar: ``ImageDecayCorrected`` (bool),
``ImageDecayCorrectionTime`` (seconds from ``TimeZero``) and
``DecayCorrectionFactor`` (one per frame).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance
from pet_suite.core.tracers import resolve_half_life
from pet_suite.preprocessing.frames import FrameTiming, frame_timing


def decay_constant(half_life: float) -> float:
    """λ = ln 2 / T½ (per second, for a half-life in seconds)."""
    if not half_life > 0:
        raise ValueError(f"half_life must be positive, got {half_life}")
    return float(np.log(2) / half_life)


def decay_factor(elapsed: float | np.ndarray, half_life: float) -> float | np.ndarray:
    """
    ``exp(λ · elapsed)``: the factor that brings activity measured ``elapsed``
    seconds after a reference time back to that reference time.
    """
    return np.exp(decay_constant(half_life) * np.asarray(elapsed, dtype=float))


def frame_decay_factors(
    timing: FrameTiming, half_life: float, reference_time: float = 0.0
) -> np.ndarray:
    """
    Per-frame decay-correction factors to ``reference_time`` (seconds), for
    frames that are not yet decay corrected (see the module docstring).
    """
    lam = decay_constant(half_life)
    x = lam * timing.duration
    within = x / -np.expm1(-x)  # λΔ / (1 − e^{−λΔ}), accurate for short frames
    return np.exp(lam * (timing.start - reference_time)) * within


def _correction_state(meta: dict[str, Any]) -> tuple[bool, float | None]:
    if "ImageDecayCorrected" not in meta:
        raise ValueError(
            "sidecar has no ImageDecayCorrected: say whether the image is decay "
            "corrected (set it in the JSON, e.g. from the DICOM DecayCorrection tag)"
        )
    corrected = meta["ImageDecayCorrected"]
    if not isinstance(corrected, bool):
        raise ValueError(f"ImageDecayCorrected must be true or false, got {corrected!r}")
    if not corrected:
        return False, None
    if meta.get("ImageDecayCorrectionTime") is None:
        raise ValueError("ImageDecayCorrected is true but ImageDecayCorrectionTime is missing")
    return True, float(meta["ImageDecayCorrectionTime"])


def set_decay_correction(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    corrected: bool = True,
    reference_time: float = 0.0,
    half_life: float | None = None,
    frame_start: Sequence[float] | None = None,
    frame_duration: Sequence[float] | None = None,
    desc: str = "dc",
) -> dict[str, Any]:
    """
    Bring a PET image to a decay-correction state: corrected to
    ``reference_time``, or not corrected at all.

    The current state is read from the sidecar (``ImageDecayCorrected``,
    ``ImageDecayCorrectionTime``).  Frame timing is needed only to apply or
    remove correction, not to move it to another reference time.

    Parameters
    ----------
    input_image
        3-D or 4-D PET NIfTI with a PET-BIDS JSON sidecar.
    outdir
        Folder for the result; ``None`` writes nothing.
    corrected
        ``True``: decay corrected to ``reference_time``.  ``False``: remove
        decay correction (frames hold the activity as measured).
    reference_time
        Seconds from ``TimeZero`` (``0`` = ``TimeZero``, usually the injection).
    half_life
        Seconds; default from the sidecar (``RadionuclideHalfLife``, then
        ``TracerRadionuclide``).
    frame_start, frame_duration
        Frame timing in seconds; default from the sidecar.
    desc
        BIDS ``desc-`` label of the output file.

    Returns
    -------
    dict
        ``image`` (array), ``factors`` (per-frame multipliers applied),
        ``sidecar`` (the output's metadata), ``path`` (or ``None``).
    """
    name = derivative_name(input_image, desc)  # validates desc before any work
    input_image = Path(input_image)
    meta = load_sidecar(input_image)
    was_corrected, old_ref = _correction_state(meta)
    t_half = resolve_half_life(meta, half_life)

    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    n_frames = data.shape[3] if data.ndim == 4 else 1

    timing = None
    if was_corrected and corrected:
        # Re-reference: same factor for every frame, timing not needed.
        factors = np.full(n_frames, float(decay_factor(old_ref - reference_time, t_half)))
    else:
        timing = frame_timing(input_image, frame_start=frame_start, frame_duration=frame_duration)
        if timing.n_frames != n_frames:
            raise ValueError(f"image has {n_frames} frames but the timing lists {timing.n_frames}")
        factors = np.ones(n_frames)
        if was_corrected:
            factors /= frame_decay_factors(timing, t_half, old_ref)
        if corrected:
            factors *= frame_decay_factors(timing, t_half, reference_time)

    out = data * (factors if data.ndim == 4 else factors[0])

    sidecar = {k: v for k, v in meta.items() if k != "Provenance"}
    sidecar["ImageDecayCorrected"] = bool(corrected)
    if corrected:
        sidecar["ImageDecayCorrectionTime"] = float(reference_time)
        if timing is not None:
            sidecar["DecayCorrectionFactor"] = frame_decay_factors(
                timing, t_half, reference_time
            ).tolist()
        elif "DecayCorrectionFactor" in meta:
            sidecar["DecayCorrectionFactor"] = (
                np.asarray(meta["DecayCorrectionFactor"], dtype=float) * factors
            ).tolist()
    else:
        sidecar.pop("ImageDecayCorrectionTime", None)
        sidecar.pop("DecayCorrectionFactor", None)

    path = None
    if outdir is not None:
        path = save_nifti(
            out,
            Path(outdir) / name,
            geometry=geometry,
            sidecar=sidecar,
            provenance=build_provenance(
                step="preprocessing.decay.set_decay_correction",
                inputs=[input_image],
                parameters={
                    "corrected": corrected,
                    "reference_time": reference_time,
                    "half_life": t_half,
                    "frame_start": frame_start,
                    "frame_duration": frame_duration,
                },
            ),
        )
    return {"image": out.astype(np.float32), "factors": factors, "sidecar": sidecar, "path": path}
