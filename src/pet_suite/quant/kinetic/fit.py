"""
Kinetic analysis of files: regional tables and parametric maps.

:func:`kinetic_table` fits one method to every region of a TAC table
(:func:`pet_suite.quant.kinetic.tac.regional_tacs`) and writes one row per
region.  :func:`parametric_maps` applies a linear or basis-function method to
every voxel of a dynamic image and writes one map per parameter.

======================  =========  ======================  ==================
method                  input      outputs                 voxel-wise
======================  =========  ======================  ==================
``1tc``                 plasma     K1, k2, vB, VT          no (regional)
``2tc``                 plasma     K1..k4, vB, VT, BPND    no
``2tci``                plasma     K1, k2, k3, vB, Ki      no
``patlak``              plasma     Ki, V                   yes
``logan``               plasma     VT                      yes
``ma1``                 plasma     VT                      yes
``logan_ref``           reference  DVR, BPND               yes
``mrtm``                reference  BPND, k2_ref            yes
``mrtm2``               reference  BPND (k2_ref fixed)     yes
``srtm``                reference  R1, k2, BPND            yes (basis functions)
``srtm2``               reference  R1, BPND (k2_ref fixed) yes (basis functions)
======================  =========  ======================  ==================

Plasma input methods need the image and the blood in convertible activity
concentration units (both are converted to Bq/mL); reference methods need
no units.  Images must be decay corrected.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance, write_provenance_json
from pet_suite.core.units import concentration_factor
from pet_suite.quant.kinetic import graphical, reference
from pet_suite.quant.kinetic.compartment import fit_compartment
from pet_suite.quant.kinetic.models import FrameTimes, InputFunction

PLASMA_METHODS = ("1tc", "2tc", "2tci", "patlak", "logan", "ma1")
REFERENCE_METHODS = ("logan_ref", "mrtm", "mrtm2", "srtm", "srtm2")
VOXELWISE = ("patlak", "logan", "ma1", "logan_ref", "mrtm", "mrtm2", "srtm", "srtm2")
NEEDS_T_STAR = ("patlak", "logan", "ma1", "logan_ref")
NEEDS_K2_REF = ("mrtm2", "srtm2")

# Outputs written as maps, per method: result key -> desc label.
MAP_OUTPUTS = {
    "patlak": {"Ki": "PatlakKi", "V": "PatlakV"},
    "logan": {"VT": "LoganVT"},
    "ma1": {"VT": "MA1VT"},
    "logan_ref": {"DVR": "LoganDVR", "BPND": "LoganBPND"},
    "mrtm": {"BPND": "MRTMBPND", "k2_ref": "MRTMk2ref"},
    "mrtm2": {"BPND": "MRTM2BPND"},
    "srtm": {"BPND": "SRTMBPND", "R1": "SRTMR1", "k2": "SRTMk2"},
    "srtm2": {"BPND": "SRTM2BPND", "R1": "SRTM2R1"},
}


def _check_method(method: str, *, blood, reference_given: bool, t_star, k2_ref) -> None:
    known = PLASMA_METHODS + REFERENCE_METHODS
    if method not in known:
        raise ValueError(f"method must be one of {known}")
    if method in PLASMA_METHODS and blood is None:
        raise ValueError(f"{method} needs a plasma input (blood)")
    if method in REFERENCE_METHODS and not reference_given:
        raise ValueError(f"{method} needs a reference region")
    if method in NEEDS_T_STAR and t_star is None:
        raise ValueError(f"{method} needs t_star (minutes): the start of the linear phase")
    if method in NEEDS_K2_REF and not k2_ref:
        raise ValueError(f"{method} needs k2_ref (1/min), e.g. from mrtm or srtm")


def _to_bq(units: str | None, what: str) -> float:
    if not units:
        raise ValueError(f"the {what} has no Units; plasma-input methods need Bq/mL-like units")
    try:
        return concentration_factor(units)
    except ValueError as err:
        raise ValueError(
            f"the {what} is in {units!r}, not an activity concentration; plasma-input "
            "methods need e.g. Bq/mL (SUV or SUVR images cannot be used)"
        ) from err


def _check_decay(meta: dict) -> None:
    if meta.get("ImageDecayCorrected") is False:
        raise ValueError("the data are not decay corrected; correct them first (pet-suite decay)")


def _as_input(blood) -> InputFunction | None:
    if blood is None or isinstance(blood, InputFunction):
        return blood
    from pet_suite.io.blood import read_blood

    return read_blood(blood)["input"]


def fit_one(
    tac: np.ndarray,
    frames: FrameTimes,
    method: str,
    *,
    blood: InputFunction | None = None,
    reference_tac: np.ndarray | None = None,
    t_star: float | None = None,
    k2_ref: float | None = None,
    fit_vb: bool = True,
    vB: float = 0.0,
    weights="duration",
) -> dict[str, float]:
    """Fit one method to one TAC; a flat dict of the method's outputs."""
    _check_method(method, blood=blood, reference_given=reference_tac is not None,
                  t_star=t_star, k2_ref=k2_ref)  # fmt: skip
    if method in ("1tc", "2tc", "2tci"):
        r = fit_compartment(tac, frames, blood, method, fit_vb=fit_vb, vB=vB, weights=weights)
        out = {**r["params"], **r["derived"], "aic": r["aic"]}
        out.update({f"{k}_se": v for k, v in r["se"].items()})
        return out
    if method == "srtm":
        r = reference.srtm(tac, frames, reference_tac, weights=weights)
        return {**r["params"], "k2_ref": r["k2_ref"],
                **{f"{k}_se": v for k, v in r["se"].items()}}  # fmt: skip
    r = _linear(method, tac, frames, blood, reference_tac, t_star, k2_ref, weights)
    return {k: float(np.asarray(v)) for k, v in r.items() if k in MAP_OUTPUTS[method]}


def _linear(method, tacs, frames, blood, reference_tac, t_star, k2_ref, weights) -> dict:
    if method == "patlak":
        return graphical.patlak(tacs, frames, blood, t_star=t_star, weights=weights)
    if method == "logan":
        return graphical.logan(tacs, frames, blood, t_star=t_star, weights=weights)
    if method == "ma1":
        return graphical.ma1(tacs, frames, blood, t_star=t_star, weights=weights)
    if method == "logan_ref":
        return graphical.logan_reference(tacs, frames, reference_tac, t_star=t_star,
                                         k2_ref=k2_ref, weights=weights)  # fmt: skip
    if method == "mrtm":
        return graphical.mrtm(tacs, frames, reference_tac, t_star=t_star or 0.0, weights=weights)
    if method == "mrtm2":
        return graphical.mrtm2(tacs, frames, reference_tac, k2_ref=k2_ref,
                               t_star=t_star or 0.0, weights=weights)  # fmt: skip
    if method == "srtm":
        return reference.srtm_basis(tacs, frames, reference_tac, weights=weights)
    if method == "srtm2":
        return reference.srtm2_basis(tacs, frames, reference_tac, k2_ref=k2_ref, weights=weights)
    raise ValueError(f"{method} has no voxel-wise form")


def kinetic_table(
    tacs: str | Path,
    method: str,
    outdir: str | Path | None = None,
    *,
    blood: str | Path | Sequence[str | Path] | InputFunction | None = None,
    reference_region: str | None = None,
    regions: Sequence[str] | None = None,
    t_star: float | None = None,
    k2_ref: float | None = None,
    fit_vb: bool = True,
    vB: float = 0.0,
    weights: str = "duration",
) -> dict[str, Any]:
    """
    Fit a kinetic method to every region of a TAC table.

    Parameters
    ----------
    tacs
        TAC table from :func:`~pet_suite.quant.kinetic.tac.regional_tacs`.
    method
        See the module table.
    outdir
        Folder for ``<tacs>_desc-<method>_kinetics.tsv`` and its JSON sidecar.
    blood
        PET-BIDS blood TSV(s) or an InputFunction (plasma-input methods).
    reference_region
        Column of the reference region (reference methods); it is not fitted.
    regions
        Columns to fit (default: all others).
    t_star
        Start of the linear phase in minutes (Patlak, Logan, MA1, Logan
        reference; optional for MRTM/MRTM2).
    k2_ref
        Reference efflux k2' in 1/min (MRTM2, SRTM2; optional for Logan ref).
    fit_vb
        Fit the blood volume in compartment models (else fix it at ``vB``).
    vB
        Blood volume fraction used when ``fit_vb`` is False.
    weights
        ``"duration"`` (default) or ``"uniform"``.

    Returns
    -------
    dict
        ``table`` (one row per region), ``path``.
    """
    import pandas as pd

    from pet_suite.quant.kinetic.tac import read_tacs

    data = read_tacs(tacs)
    frames, table, meta = data["frames"], data["tacs"], data["meta"]
    _check_decay(meta)
    blood_in = _as_input(blood)
    _check_method(method, blood=blood_in, reference_given=reference_region is not None,
                  t_star=t_star, k2_ref=k2_ref)  # fmt: skip
    scale = _to_bq(meta.get("Units"), "TAC table") if method in PLASMA_METHODS else 1.0
    ref = None
    if method in REFERENCE_METHODS:
        if reference_region not in table.columns:
            raise ValueError(
                f"reference region {reference_region!r} is not a column of the TAC table"
            )
        ref = table[reference_region].to_numpy(float)
    names = list(regions) if regions else [c for c in table.columns if c != reference_region]
    missing = [r for r in names if r not in table.columns]
    if missing:
        raise ValueError(f"regions not in the TAC table: {missing}")

    rows = []
    for name in names:
        out = fit_one(table[name].to_numpy(float) * scale, frames, method, blood=blood_in,
                      reference_tac=ref, t_star=t_star, k2_ref=k2_ref, fit_vb=fit_vb,
                      vB=vB, weights=weights)  # fmt: skip
        rows.append({"region": name, **out})
    result = pd.DataFrame(rows)

    path = None
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        stem = Path(tacs).name.removesuffix("_tacs.tsv").removesuffix(".tsv")
        path = outdir / f"{stem}_desc-{method.replace('_', '')}_kinetics.tsv"
        result.to_csv(path, sep="\t", index=False, float_format="%.6g", na_rep="n/a")
        write_provenance_json(
            path.with_suffix(".json"),
            {
                "Method": method,
                "TimeUnits": "min",
                "RateUnits": "1/min",
                "ReferenceRegion": reference_region,
                "Provenance": build_provenance(
                    step="quant.kinetic.fit.kinetic_table",
                    inputs=[tacs] + ([] if blood is None or isinstance(blood, InputFunction)
                                     else ([blood] if isinstance(blood, (str, Path)) else list(blood))),
                    parameters={"method": method, "reference_region": reference_region,
                                "t_star": t_star, "k2_ref": k2_ref, "fit_vb": fit_vb, "vB": vB,
                                "weights": weights, "regions": names},
                ),
            },
        )  # fmt: skip
    return {"table": result, "path": path}


def parametric_maps(
    input_image: str | Path,
    method: str,
    outdir: str | Path | None = None,
    *,
    blood: str | Path | Sequence[str | Path] | InputFunction | None = None,
    reference_mask: str | Path | np.ndarray | None = None,
    mask: str | Path | np.ndarray | None = None,
    t_star: float | None = None,
    k2_ref: float | None = None,
    weights: str = "duration",
) -> dict[str, Any]:
    """
    Voxel-wise kinetic parameters of a dynamic image.

    Parameters
    ----------
    input_image
        4-D decay-corrected dynamic PET image with frame timing in its sidecar.
    method
        A voxel-wise method (see the module table).
    outdir
        Folder for one map per output (``<input>_desc-<Method><Param>_pet.nii.gz``).
    blood
        Plasma input for Patlak, Logan, MA1.
    reference_mask
        Reference region mask on the PET grid (reference methods); its mean
        TAC is the reference curve.
    mask
        Voxels to fit (default: every voxel with a positive frame sum).
    t_star, k2_ref, weights
        As :func:`kinetic_table`.

    Returns
    -------
    dict
        ``maps`` ({output: 3-D array, NaN outside the mask}), ``paths``.
    """
    from pet_suite.preprocessing.frames import frame_timing

    if method not in VOXELWISE:
        raise ValueError(f"voxel-wise methods: {VOXELWISE} ({method!r} is regional only)")
    input_image = Path(input_image)
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 4:
        raise ValueError(f"parametric maps need a 4-D dynamic image, got {data.ndim}-D")
    meta = load_sidecar(input_image)
    _check_decay(meta)
    timing = frame_timing(input_image)
    if timing.n_frames != data.shape[3]:
        raise ValueError(f"image has {data.shape[3]} frames but the timing lists {timing.n_frames}")
    frames = FrameTimes.from_seconds(timing.start, timing.duration)
    blood_in = _as_input(blood)
    _check_method(method, blood=blood_in, reference_given=reference_mask is not None,
                  t_star=t_star, k2_ref=k2_ref)  # fmt: skip
    if method in PLASMA_METHODS:
        data = data * _to_bq(meta.get("Units"), "image")

    def as_mask(m, what):
        arr = load_image(m, dtype=np.float32) != 0
        if arr.shape != data.shape[:3]:
            raise ValueError(f"{what} shape {arr.shape} does not match the image {data.shape[:3]}")
        return arr

    finite = np.isfinite(data).all(-1)
    fit_mask = as_mask(mask, "mask") if mask is not None else (data.sum(-1) > 0)
    fit_mask &= finite
    ref = None
    if reference_mask is not None:
        rmask = as_mask(reference_mask, "reference mask") & finite
        if not rmask.any():
            raise ValueError("the reference mask has no finite voxels")
        ref = data[rmask].mean(0)

    result = _linear(method, data[fit_mask], frames, blood_in, ref, t_star, k2_ref, weights)
    maps: dict[str, np.ndarray] = {}
    paths: dict[str, Path] = {}
    for key, desc in MAP_OUTPUTS[method].items():
        full = np.full(data.shape[:3], np.nan, np.float32)
        full[fit_mask] = result[key]
        maps[key] = full
        if outdir is not None:
            side = {k: v for k, v in meta.items()
                    if k in ("TracerName", "TimeZero", "ImageDecayCorrected")}  # fmt: skip
            side.update({"KineticMethod": method, "Parameter": key, "TimeUnits": "min",
                         "Sources": [str(input_image)]})  # fmt: skip
            paths[key] = save_nifti(
                full,
                Path(outdir) / derivative_name(input_image, desc),
                geometry=geometry,
                sidecar=side,
                provenance=build_provenance(
                    step="quant.kinetic.fit.parametric_maps",
                    inputs=[input_image] + [p for p in (reference_mask, mask)
                                            if isinstance(p, (str, Path))],
                    parameters={"method": method, "t_star": t_star, "k2_ref": k2_ref,
                                "weights": weights},
                ),
            )  # fmt: skip
    return {"maps": maps, "paths": paths}
