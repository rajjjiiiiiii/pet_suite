"""
Standardized uptake value: SUVbw, SUL (lean body mass) and SUVbsa.

.. math::

    \\mathrm{SUV} = \\frac{C}{D_\\mathrm{ref} / N}

with ``C`` the decay-corrected activity concentration (Bq/mL), ``D_ref`` the
injected dose decay corrected to the image's decay-correction reference time,
and ``N`` the normalization:

=============  ==========================================  ========
normalization  ``N``                                       units
=============  ==========================================  ========
``"bw"``       body weight, g                              g/mL
``"lbm"``      lean body mass, g (SUL)                     g/mL
``"bsa"``      body surface area, cm² (Du Bois)            cm²/mL
=============  ==========================================  ========

The dose is brought to the image's reference time because both must describe
the same instant: an image decay corrected to scan start (DICOM ``START``)
needs the dose decayed from injection to scan start, as

.. math::

    D_\\mathrm{ref} = D \\, e^{-\\lambda (t_\\mathrm{ref} - t_\\mathrm{inj})}.

Lean body mass formulas
-----------------------
* ``"janmahasatian"`` (default; Janmahasatian et al. 2005, which stays
  plausible at high BMI): male ``9270·W / (6680 + 216·BMI)``, female
  ``9270·W / (8780 + 244·BMI)``.
* ``"james"`` (the original PERCIST 1.0 formula): male
  ``1.10·W − 128·(W/H)²``, female ``1.07·W − 148·(W/H)²``; it breaks down at
  high BMI.

``W`` in kg, ``H`` in cm, BMI = W / (H/100)².
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance
from pet_suite.core.tracers import resolve_half_life
from pet_suite.core.units import concentration_factor, is_concentration, mass_to_kg, to_bq
from pet_suite.preprocessing.decay import decay_factor

NORMALIZATIONS = {
    "bw": ("SUVbw", "g/mL"),
    "lbm": ("SUL", "g/mL"),
    "bsa": ("SUVbsa", "cm2/mL"),
}


def _sex(sex: str) -> str:
    s = str(sex).strip().upper()[:1]
    if s not in ("M", "F"):
        raise ValueError(f"sex must be 'M' or 'F' for lean body mass, got {sex!r}")
    return s


def lean_body_mass(
    weight_kg: float, height_cm: float, sex: str, formula: str = "janmahasatian"
) -> float:
    """Lean body mass in kg (see the module docstring for the formulas)."""
    w, h, s = float(weight_kg), float(height_cm), _sex(sex)
    if not (w > 0 and h > 0):
        raise ValueError("weight and height must be positive")
    if formula == "janmahasatian":
        bmi = w / (h / 100) ** 2
        return 9270 * w / ((6680 + 216 * bmi) if s == "M" else (8780 + 244 * bmi))
    if formula == "james":
        return (1.10 * w - 128 * (w / h) ** 2) if s == "M" else (1.07 * w - 148 * (w / h) ** 2)
    raise ValueError(f"unknown lean body mass formula {formula!r}; use 'janmahasatian' or 'james'")


def body_surface_area(weight_kg: float, height_cm: float) -> float:
    """Body surface area in m², Du Bois & Du Bois (1916): 0.007184·W^0.425·H^0.725."""
    w, h = float(weight_kg), float(height_cm)
    if not (w > 0 and h > 0):
        raise ValueError("weight and height must be positive")
    return 0.007184 * w**0.425 * h**0.725


def suv_factor(
    injected_dose_bq: float,
    *,
    normalization: str = "bw",
    weight_kg: float | None = None,
    height_cm: float | None = None,
    sex: str | None = None,
    lbm_formula: str = "janmahasatian",
) -> float:
    """
    Multiplier turning Bq/mL into SUV: ``N / dose`` (dose already decayed to
    the image's reference time).
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {sorted(NORMALIZATIONS)}")
    if not injected_dose_bq > 0:
        raise ValueError(f"injected dose must be positive, got {injected_dose_bq}")
    if weight_kg is None:
        raise ValueError("body weight is required for SUV")
    if normalization == "bw":
        norm = float(weight_kg) * 1000  # g
    else:
        if height_cm is None:
            raise ValueError(f"height is required for normalization={normalization!r}")
        if normalization == "lbm":
            if sex is None:
                raise ValueError("sex is required for lean body mass (SUL)")
            norm = lean_body_mass(weight_kg, height_cm, sex, lbm_formula) * 1000  # g
        else:
            norm = body_surface_area(weight_kg, height_cm) * 1e4  # cm²
    return norm / injected_dose_bq


def compute_suv(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    normalization: str = "bw",
    injected_dose: float | None = None,
    injected_dose_units: str = "MBq",
    body_weight: float | None = None,
    body_weight_units: str = "kg",
    height_cm: float | None = None,
    sex: str | None = None,
    lbm_formula: str = "janmahasatian",
    half_life: float | None = None,
    desc: str | None = None,
) -> dict[str, Any]:
    """
    SUV image from a decay-corrected PET image.

    Missing arguments are read from the PET-BIDS sidecar: ``Units``,
    ``InjectedRadioactivity`` / ``InjectedRadioactivityUnits``,
    ``BodyWeight`` / ``BodyWeightUnits``, ``ImageDecayCorrected``,
    ``ImageDecayCorrectionTime``, ``InjectionStart`` (default 0) and the
    radionuclide.  Height and sex are not PET-BIDS image metadata (they belong
    in ``participants.tsv``), so SUL and SUVbsa need them as arguments.

    Parameters
    ----------
    input_image
        3-D or 4-D PET NIfTI in activity-concentration units, decay corrected.
    outdir
        Folder for the SUV image; ``None`` writes nothing.
    normalization
        ``"bw"`` (body weight), ``"lbm"`` (SUL) or ``"bsa"``.
    injected_dose, injected_dose_units
        Injected activity at injection time, and its unit.
    body_weight, body_weight_units
        Body weight and its unit (``kg``, ``g``, ``lb``).
    height_cm, sex
        Needed for ``"lbm"`` (both) and ``"bsa"`` (height).
    lbm_formula
        ``"janmahasatian"`` or ``"james"``.
    half_life
        Seconds; default from the sidecar.
    desc
        BIDS ``desc-`` label; default ``SUVbw``, ``SUL`` or ``SUVbsa``.

    Returns
    -------
    dict
        ``image`` (SUV array), ``factor`` (SUV per Bq/mL), ``units``,
        ``dose_at_reference_bq``, ``sidecar``, ``path``.
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {sorted(NORMALIZATIONS)}")
    label, units = NORMALIZATIONS[normalization]
    name = derivative_name(input_image, desc or label)
    input_image = Path(input_image)
    meta = load_sidecar(input_image)

    if meta.get("ImageDecayCorrected") is not True:
        raise ValueError(
            "SUV needs a decay-corrected image (ImageDecayCorrected: true in the sidecar); "
            "use pet_suite.preprocessing.decay.set_decay_correction first"
        )
    if meta.get("ImageDecayCorrectionTime") is None:
        raise ValueError("sidecar has no ImageDecayCorrectionTime")
    image_units = meta.get("Units")
    if not image_units:
        raise ValueError("sidecar has no Units: the activity-concentration unit is unknown")
    if not is_concentration(image_units):
        raise ValueError(
            f"image Units {image_units!r} is not an activity concentration (e.g. Bq/mL); "
            "SUV needs one"
        )
    to_bqml = concentration_factor(image_units)

    if injected_dose is None:
        if meta.get("InjectedRadioactivity") is None:
            raise ValueError(
                "injected dose unknown: pass injected_dose or set InjectedRadioactivity"
            )
        injected_dose = meta["InjectedRadioactivity"]
        injected_dose_units = meta.get("InjectedRadioactivityUnits", "MBq")
    if body_weight is None:
        if meta.get("BodyWeight") is None:
            raise ValueError("body weight unknown: pass body_weight or set BodyWeight")
        body_weight = meta["BodyWeight"]
        body_weight_units = meta.get("BodyWeightUnits", "kg")

    t_half = resolve_half_life(meta, half_life)
    elapsed = float(meta["ImageDecayCorrectionTime"]) - float(meta.get("InjectionStart", 0.0))
    dose_ref = to_bq(injected_dose, injected_dose_units) / float(decay_factor(elapsed, t_half))
    weight_kg = mass_to_kg(body_weight, body_weight_units)
    factor = suv_factor(
        dose_ref,
        normalization=normalization,
        weight_kg=weight_kg,
        height_cm=height_cm,
        sex=sex,
        lbm_formula=lbm_formula,
    )

    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    suv = (data * (to_bqml * factor)).astype(np.float32)

    sidecar = {
        k: meta[k]
        for k in (
            "TracerName",
            "TracerRadionuclide",
            "TimeZero",
            "InjectionStart",
            "ScanStart",
            "FrameTimesStart",
            "FrameDuration",
            "ImageDecayCorrected",
            "ImageDecayCorrectionTime",
        )
        if k in meta
    }
    sidecar.update(
        {
            "Units": units,
            "SUVNormalization": label,
            "SUVFactor": to_bqml * factor,
            "InjectedRadioactivityAtDecayReference": dose_ref / 1e6,
            "InjectedRadioactivityAtDecayReferenceUnits": "MBq",
            "Sources": [str(input_image)],
        }
    )
    if normalization == "lbm":
        sidecar["LeanBodyMassFormula"] = lbm_formula

    path = None
    if outdir is not None:
        path = save_nifti(
            suv,
            Path(outdir) / name,
            geometry=geometry,
            sidecar=sidecar,
            provenance=build_provenance(
                step="quant.static.suv.compute_suv",
                inputs=[input_image],
                parameters={
                    "normalization": normalization,
                    "injected_dose": injected_dose,
                    "injected_dose_units": injected_dose_units,
                    "body_weight": body_weight,
                    "body_weight_units": body_weight_units,
                    "height_cm": height_cm,
                    "sex": sex,
                    "lbm_formula": lbm_formula,
                    "half_life": t_half,
                },
            ),
        )
    return {
        "image": suv,
        "factor": to_bqml * factor,
        "units": units,
        "dose_at_reference_bq": dose_ref,
        "sidecar": sidecar,
        "path": path,
    }
