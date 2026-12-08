"""pet_suite.quant.static.suv: SUVbw, SUL, SUVbsa."""

from __future__ import annotations

import numpy as np
import pytest

from pet_suite.core.io import ImageGeometry, load_sidecar, save_nifti
from pet_suite.quant.static.suv import (
    body_surface_area,
    compute_suv,
    lean_body_mass,
    suv_factor,
)

T_HALF = 6586.2
LAM = np.log(2) / T_HALF


def _image(tmp_path, *, units="Bq/mL", value=10000.0, **meta):
    sidecar = {
        "Units": units,
        "ImageDecayCorrected": True,
        "ImageDecayCorrectionTime": 1800.0,  # scan start, s after injection
        "InjectionStart": 0.0,
        "InjectedRadioactivity": 370.0,
        "InjectedRadioactivityUnits": "MBq",
        "BodyWeight": 70.0,
        "BodyWeightUnits": "kg",
        "TracerRadionuclide": "F18",
        "TracerName": "FDG",
    }
    sidecar.update(meta)
    sidecar = {k: v for k, v in sidecar.items() if v is not None}
    return save_nifti(
        np.full((4, 4, 3), value),
        tmp_path / "sub-01_trc-FDG_pet.nii.gz",
        geometry=ImageGeometry((2, 2, 2)),
        sidecar=sidecar,
        provenance=False,
    )


def test_body_metrics():
    assert lean_body_mass(70, 175, "M") == pytest.approx(9270 * 70 / (6680 + 216 * 70 / 1.75**2))
    assert lean_body_mass(70, 175, "male", "james") == pytest.approx(56.52)
    assert lean_body_mass(60, 165, "F", "james") == pytest.approx(1.07 * 60 - 148 * (60 / 165) ** 2)
    assert body_surface_area(70, 175) == pytest.approx(1.848, abs=2e-3)
    with pytest.raises(ValueError, match="sex"):
        lean_body_mass(70, 175, "X")
    with pytest.raises(ValueError, match="formula"):
        lean_body_mass(70, 175, "M", "boer")


def test_suv_factor_requirements():
    assert suv_factor(1e8, weight_kg=70) == pytest.approx(70000 / 1e8)
    with pytest.raises(ValueError, match="height"):
        suv_factor(1e8, normalization="bsa", weight_kg=70)
    with pytest.raises(ValueError, match="sex"):
        suv_factor(1e8, normalization="lbm", weight_kg=70, height_cm=175)
    with pytest.raises(ValueError, match="positive"):
        suv_factor(0, weight_kg=70)


def test_suvbw_uses_dose_decayed_to_reference(tmp_path):
    out = compute_suv(_image(tmp_path), tmp_path / "out")
    dose_ref = 370e6 * np.exp(-LAM * 1800)
    expected = 10000.0 * 70000 / dose_ref
    np.testing.assert_allclose(out["image"], expected, rtol=1e-6)
    assert out["dose_at_reference_bq"] == pytest.approx(dose_ref)
    assert out["path"].name == "sub-01_trc-FDG_desc-SUVbw_pet.nii.gz"
    meta = load_sidecar(out["path"])
    assert meta["Units"] == "g/mL" and meta["SUVNormalization"] == "SUVbw"
    assert meta["Provenance"]["Step"] == "quant.static.suv.compute_suv"


def test_image_units_and_arguments_override_sidecar(tmp_path):
    out = compute_suv(
        _image(tmp_path, units="kBq/mL", value=10.0),
        injected_dose=10.0,
        injected_dose_units="mCi",
        body_weight=154.3236,
        body_weight_units="lb",
    )
    expected = 10.0 * 1000 * 70000 / (3.7e8 * np.exp(-LAM * 1800))
    np.testing.assert_allclose(out["image"], expected, rtol=1e-5)


def test_sul_and_bsa(tmp_path):
    img = _image(tmp_path)
    bw = compute_suv(img)["image"]
    sul = compute_suv(img, normalization="lbm", height_cm=175, sex="M")
    np.testing.assert_allclose(sul["image"], bw * lean_body_mass(70, 175, "M") / 70, rtol=1e-5)
    bsa = compute_suv(img, normalization="bsa", height_cm=175)
    np.testing.assert_allclose(
        bsa["image"], bw * body_surface_area(70, 175) * 1e4 / 70000, rtol=1e-5
    )
    assert bsa["units"] == "cm2/mL"


@pytest.mark.parametrize(
    "meta, message",
    [
        ({"ImageDecayCorrected": False}, "decay-corrected"),
        ({"Units": None}, "no Units"),
        ({"Units": "g/mL"}, "not an activity concentration"),
        ({"InjectedRadioactivity": None}, "injected dose unknown"),
        ({"BodyWeight": None}, "body weight unknown"),
    ],
)
def test_refuses_incomplete_inputs(tmp_path, meta, message):
    with pytest.raises(ValueError, match=message):
        compute_suv(_image(tmp_path, **meta))
