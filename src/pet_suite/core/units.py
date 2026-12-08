"""
Activity and activity-concentration units.

PET images and doses arrive in many units: ``Bq/mL`` (DICOM ``BQML``),
``kBq/mL``, ``kBq/cc``, ``nCi/mL``; doses in ``MBq``, ``mCi``.  Everything in
pet_suite computes in **Bq** and **Bq/mL**; these helpers convert at the edges.

``1 Ci = 3.7e10 Bq`` exactly, so ``1 mCi = 37 MBq``.  ``cc`` and ``mL`` are
the same volume.
"""

from __future__ import annotations

import re

#: Multiplier from each activity unit to becquerel.
ACTIVITY_TO_BQ: dict[str, float] = {
    "bq": 1.0,
    "kbq": 1e3,
    "mbq": 1e6,
    "gbq": 1e9,
    "ci": 3.7e10,
    "mci": 3.7e7,
    "uci": 3.7e4,
    "µci": 3.7e4,
    "nci": 37.0,
}

_VOLUME_TO_ML = {"ml": 1.0, "cc": 1.0, "cm3": 1.0, "l": 1000.0}

#: DICOM Units (0054,1001) values with a PET-BIDS equivalent.
DICOM_UNITS = {"BQML": "Bq/mL", "GML": "g/mL", "CM2ML": "cm2/mL", "CNTS": "counts"}


def _norm(unit: str) -> str:
    return re.sub(r"\s", "", str(unit)).lower().replace("μ", "µ")


def activity_factor(unit: str) -> float:
    """Multiplier converting an activity in ``unit`` (``"MBq"``, ``"mCi"``…) to Bq."""
    key = _norm(unit)
    if key not in ACTIVITY_TO_BQ:
        raise ValueError(
            f"unknown activity unit {unit!r}; known: Bq, kBq, MBq, GBq, Ci, mCi, uCi, nCi"
        )
    return ACTIVITY_TO_BQ[key]


def to_bq(value: float, unit: str) -> float:
    """Convert an activity to becquerel: ``to_bq(10, "mCi") == 3.7e8``."""
    return float(value) * activity_factor(unit)


def concentration_factor(unit: str) -> float:
    """
    Multiplier converting an activity concentration in ``unit`` to Bq/mL.

    Accepts ``"<activity>/<volume>"`` (``"kBq/mL"``, ``"nCi/cc"``,
    ``"MBq/L"``) and DICOM ``"BQML"``.
    """
    if str(unit).strip().upper() == "BQML":
        return 1.0
    key = _norm(unit)
    if "/" not in key:
        raise ValueError(f"{unit!r} is not an activity concentration (expected e.g. 'Bq/mL')")
    act, vol = key.split("/", 1)
    if vol not in _VOLUME_TO_ML:
        raise ValueError(f"unknown volume unit in {unit!r}; known: mL, cc, cm3, L")
    return activity_factor(act) / _VOLUME_TO_ML[vol]


def is_concentration(unit: str | None) -> bool:
    """True if ``unit`` is an activity concentration pet_suite can convert."""
    if not unit:
        return False
    try:
        concentration_factor(unit)
    except ValueError:
        return False
    return True


def mass_to_kg(value: float, unit: str = "kg") -> float:
    """Body weight in kilograms from ``kg``, ``g`` or ``lb``."""
    factors = {"kg": 1.0, "g": 1e-3, "lb": 0.45359237, "lbs": 0.45359237}
    key = _norm(unit)
    if key not in factors:
        raise ValueError(f"unknown mass unit {unit!r}; known: kg, g, lb")
    return float(value) * factors[key]
