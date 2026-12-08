"""
Radionuclides and PET tracers.

One place for the physical constants and names every PET module needs:

* :data:`RADIONUCLIDES` — half-lives of the positron emitters used in PET, in
  seconds (NNDC / NuDat 3 evaluated values; F-18 as most scanners use it).
* :data:`TRACERS` — common tracers with their radionuclide, aliases, target
  and (where established) standard SUVR acquisition window, so ``"AV45"``,
  ``"[18F]florbetapir"`` and ``"Amyvid"`` all resolve to the same entry.

Lookups accept the spellings found in PET-BIDS sidecars and DICOM headers:
``"F18"``, ``"18F"``, ``"F-18"``, ``"^18^Fluorine"`` (DICOM code meaning) and
``"Fluorine-18"`` are all fluorine-18.

When a DICOM header gives ``RadionuclideHalfLife``, the scanner's value is
kept in the sidecar and preferred over this table (see :func:`resolve_half_life`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Radionuclide:
    """A positron-emitting radionuclide."""

    symbol: str  # PET-BIDS spelling, e.g. "F18"
    element: str
    mass_number: int
    half_life_s: float

    @property
    def decay_constant(self) -> float:
        """λ = ln 2 / T½, per second."""
        return math.log(2) / self.half_life_s


_NUCLIDES = [
    Radionuclide("C11", "Carbon", 11, 20.364 * 60),
    Radionuclide("N13", "Nitrogen", 13, 9.965 * 60),
    Radionuclide("O15", "Oxygen", 15, 122.24),
    Radionuclide("F18", "Fluorine", 18, 6586.2),  # 109.77 min
    Radionuclide("Cu64", "Copper", 64, 12.701 * 3600),
    Radionuclide("Ga68", "Gallium", 68, 67.71 * 60),
    Radionuclide("Rb82", "Rubidium", 82, 1.2575 * 60),
    Radionuclide("Zr89", "Zirconium", 89, 78.41 * 3600),
    Radionuclide("I124", "Iodine", 124, 4.1760 * 86400),
]

#: Radionuclides by PET-BIDS symbol (``"F18"``).
RADIONUCLIDES: dict[str, Radionuclide] = {n.symbol: n for n in _NUCLIDES}

_ELEMENT_SYMBOL = {n.element.lower(): re.sub(r"\d", "", n.symbol) for n in _NUCLIDES}


def radionuclide(name: str) -> Radionuclide:
    """
    Look up a radionuclide from any common spelling.

    Accepts ``"F18"``, ``"18F"``, ``"F-18"``, ``"[18F]"``, ``"^18^Fluorine"``,
    ``"Fluorine-18"``, ``"fluorine 18"`` (case-insensitive).
    """
    s = re.sub(r"[\s\-\^\[\]_]", "", str(name)).lower()
    m = re.fullmatch(r"(\d+)([a-z]+)|([a-z]+)(\d+)", s)
    if m:
        mass, elem = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        symbol = _ELEMENT_SYMBOL.get(elem, elem)
        key = f"{symbol[:1].upper()}{symbol[1:].lower()}{mass}"
        if key in RADIONUCLIDES:
            return RADIONUCLIDES[key]
    raise KeyError(f"unknown radionuclide {name!r}; known: {sorted(RADIONUCLIDES)}")


@dataclass(frozen=True)
class Tracer:
    """A PET tracer: canonical name, radionuclide, aliases and target."""

    name: str
    radionuclide: str  # key of RADIONUCLIDES
    target: str
    aliases: tuple[str, ...] = ()
    #: Standard static (SUVR) acquisition window, minutes after injection, if
    #: one is established (see :data:`SUVR_WINDOW_SOURCES`).
    suvr_window_min: tuple[float, float] | None = None

    @property
    def half_life_s(self) -> float:
        return RADIONUCLIDES[self.radionuclide].half_life_s

    @property
    def suvr_window_s(self) -> tuple[float, float] | None:
        """The SUVR window in seconds after injection, or ``None``."""
        if self.suvr_window_min is None:
            return None
        return (self.suvr_window_min[0] * 60.0, self.suvr_window_min[1] * 60.0)


_TRACER_LIST = [
    Tracer("FDG", "F18", "glucose metabolism", ("fludeoxyglucose", "fluorodeoxyglucose")),
    Tracer("PiB", "C11", "amyloid", ("pittsburgh compound b", "pittsburgh compound-b"), (50, 70)),
    Tracer("florbetapir", "F18", "amyloid", ("AV45", "AV-45", "Amyvid"), (50, 60)),
    Tracer("florbetaben", "F18", "amyloid", ("FBB", "Neuraceq", "BAY94-9172"), (90, 110)),
    Tracer("flutemetamol", "F18", "amyloid", ("FMM", "Vizamyl", "GE067"), (90, 110)),
    Tracer("NAV4694", "F18", "amyloid", ("flutafuranol", "AZD4694"), (50, 70)),
    Tracer("flortaucipir", "F18", "tau", ("AV1451", "AV-1451", "T807", "FTP", "Tauvid"), (80, 100)),
    Tracer("MK6240", "F18", "tau", ("MK-6240", "florquinitau"), (90, 110)),
    Tracer("PI2620", "F18", "tau", ("PI-2620",)),
    Tracer("RO948", "F18", "tau", ("RO6958948", "RO-948")),
    Tracer("UCBJ", "C11", "synaptic density (SV2A)", ("UCB-J",)),
    Tracer("raclopride", "C11", "dopamine D2/D3 receptors", ()),
    Tracer("FDOPA", "F18", "dopamine synthesis", ("fluorodopa", "F-DOPA")),
    Tracer("FLT", "F18", "proliferation", ("fluorothymidine",)),
    Tracer("FET", "F18", "amino acid transport", ("fluoroethyltyrosine",)),
    Tracer("PSMA11", "Ga68", "PSMA", ("PSMA-11", "gozetotide", "HBED-CC")),
    Tracer("DOTATATE", "Ga68", "somatostatin receptors", ("dotatate",)),
    Tracer("water", "O15", "blood flow", ("H2O", "H215O")),
    Tracer("ammonia", "N13", "myocardial blood flow", ("NH3",)),
    Tracer("rubidium", "Rb82", "myocardial blood flow", ("RbCl", "rubidium chloride")),
]


#: Where each SUVR window comes from.  Amyloid windows are the GAAIN Centiloid
#: standard acquisitions; check them against your study protocol.
SUVR_WINDOW_SOURCES = {
    "PiB": "Klunk et al. 2015, Alzheimer's & Dementia (Centiloid project; 50-70 min)",
    "florbetapir": "Navitsky et al. 2018, Alzheimer's & Dementia (50-60 min)",
    "florbetaben": "Rowe et al. 2017, Eur J Nucl Med Mol Imaging (90-110 min)",
    "flutemetamol": "Battle et al. 2018, EJNMMI Research (90-110 min)",
    "NAV4694": "Rowe et al. 2016, J Nucl Med (50-70 min)",
    "flortaucipir": "Tauvid prescribing information (scan 80-100 min after injection)",
    "MK6240": "commonly used 90-110 min window; check your protocol",
}


def _tracer_key(name: str) -> str:
    """Lower-case, no punctuation, no isotope label: '[18F]AV-45' -> 'av45'."""
    s = str(name).lower()
    s = re.sub(r"\[\s*\d+\s*[a-z]{1,2}\s*\]|\^\d+\^[a-z]+", "", s)  # [18F], ^18^F
    s = re.sub(r"^(\d{1,3}[a-z]{1,2}|[a-z]{1,2}\d{1,3})[\s\-]+", "", s)  # "18F-", "C11 "
    return re.sub(r"[^a-z0-9]", "", s)


#: Tracers by canonical name.
TRACERS: dict[str, Tracer] = {t.name: t for t in _TRACER_LIST}

_TRACER_INDEX: dict[str, Tracer] = {}
for _t in _TRACER_LIST:
    for _alias in (_t.name, *_t.aliases):
        _TRACER_INDEX[_tracer_key(_alias)] = _t
del _t, _alias


def tracer(name: str) -> Tracer:
    """
    Look up a tracer by name or alias, ignoring case, punctuation and an
    isotope label (``"[18F]AV-45"``, ``"18F-FDG"``, ``"11C-PiB"``).
    """
    key = _tracer_key(name)
    if key in _TRACER_INDEX:
        return _TRACER_INDEX[key]
    raise KeyError(f"unknown tracer {name!r}; known: {sorted(TRACERS)}")


def resolve_half_life(
    meta: Mapping[str, Any] | None = None, half_life: float | None = None
) -> float:
    """
    Half-life in seconds, from (in order): ``half_life``; the sidecar's
    ``RadionuclideHalfLife`` (copied from DICOM); its ``TracerRadionuclide``;
    its ``TracerName``.
    """
    if half_life is not None:
        if not half_life > 0:
            raise ValueError(f"half_life must be positive, got {half_life}")
        return float(half_life)
    meta = meta or {}
    if meta.get("RadionuclideHalfLife"):
        return float(meta["RadionuclideHalfLife"])
    if meta.get("TracerRadionuclide"):
        return radionuclide(meta["TracerRadionuclide"]).half_life_s
    if meta.get("TracerName"):
        try:
            return tracer(meta["TracerName"]).half_life_s
        except KeyError:
            pass
    raise ValueError("half-life unknown: pass half_life, or give TracerRadionuclide in the sidecar")
