"""pet_suite.core.tracers and pet_suite.core.units."""

from __future__ import annotations

import math

import pytest

from pet_suite.core.tracers import (
    RADIONUCLIDES,
    TRACERS,
    radionuclide,
    resolve_half_life,
    tracer,
)
from pet_suite.core.units import (
    activity_factor,
    concentration_factor,
    is_concentration,
    mass_to_kg,
    to_bq,
)


@pytest.mark.parametrize(
    "name", ["F18", "18F", "F-18", "f 18", "[18F]", "^18^Fluorine", "Fluorine-18", "fluorine18"]
)
def test_radionuclide_spellings(name):
    assert radionuclide(name).symbol == "F18"


def test_radionuclide_values():
    assert radionuclide("C-11").half_life_s == pytest.approx(20.364 * 60)
    assert radionuclide("^68^Gallium").symbol == "Ga68"
    assert radionuclide("Cu64").symbol == "Cu64"
    assert RADIONUCLIDES["F18"].half_life_s == pytest.approx(109.77 * 60)
    f18 = RADIONUCLIDES["F18"]
    assert f18.decay_constant == pytest.approx(math.log(2) / f18.half_life_s)
    with pytest.raises(KeyError, match="unknown radionuclide"):
        radionuclide("Xx99")


@pytest.mark.parametrize(
    "name, canonical",
    [
        ("FDG", "FDG"),
        ("18F-FDG", "FDG"),
        ("[18F]FDG", "FDG"),
        ("AV45", "florbetapir"),
        ("[18F]AV-45", "florbetapir"),
        ("Amyvid", "florbetapir"),
        ("11C-PiB", "PiB"),
        ("PIB", "PiB"),
        ("AV-1451", "flortaucipir"),
        ("MK-6240", "MK6240"),
        ("68Ga-PSMA-11", "PSMA11"),
        ("F-DOPA", "FDOPA"),
    ],
)
def test_tracer_aliases(name, canonical):
    assert tracer(name).name == canonical


def test_tracer_registry_is_consistent():
    for t in TRACERS.values():
        assert t.radionuclide in RADIONUCLIDES
        assert tracer(t.name) is t
    assert tracer("PiB").half_life_s == RADIONUCLIDES["C11"].half_life_s
    with pytest.raises(KeyError, match="unknown tracer"):
        tracer("not-a-tracer")


def test_resolve_half_life_order():
    assert resolve_half_life({"TracerRadionuclide": "C11"}, 100.0) == 100.0
    assert (
        resolve_half_life({"RadionuclideHalfLife": 6588.0, "TracerRadionuclide": "C11"}) == 6588.0
    )
    assert resolve_half_life({"TracerRadionuclide": "C11"}) == pytest.approx(1221.84)
    assert resolve_half_life({"TracerName": "FDG"}) == pytest.approx(6586.2)
    with pytest.raises(ValueError, match="half-life unknown"):
        resolve_half_life({"TracerName": "mystery"})
    with pytest.raises(ValueError, match="positive"):
        resolve_half_life({}, 0)


def test_activity_units():
    assert to_bq(10, "mCi") == pytest.approx(3.7e8)
    assert to_bq(370, "MBq") == pytest.approx(3.7e8)
    assert activity_factor("µCi") == activity_factor("uCi") == activity_factor("μCi") == 3.7e4
    with pytest.raises(ValueError, match="unknown activity unit"):
        activity_factor("rem")


def test_concentration_units():
    assert concentration_factor("Bq/mL") == 1.0
    assert concentration_factor("BQML") == 1.0
    assert concentration_factor("kBq/cc") == 1e3
    assert concentration_factor("nCi/mL") == pytest.approx(37.0)
    assert concentration_factor("MBq/L") == pytest.approx(1e3)
    assert (
        is_concentration("kBq/mL") and not is_concentration("g/mL") and not is_concentration(None)
    )
    with pytest.raises(ValueError, match="not an activity concentration"):
        concentration_factor("MBq")


def test_mass_units():
    assert mass_to_kg(70) == 70
    assert mass_to_kg(70000, "g") == pytest.approx(70)
    assert mass_to_kg(154.3236, "lb") == pytest.approx(70, rel=1e-6)
    with pytest.raises(ValueError):
        mass_to_kg(1, "stone")
