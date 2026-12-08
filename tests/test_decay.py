"""pet_suite.preprocessing.decay: apply, remove and re-reference decay correction."""

from __future__ import annotations

import numpy as np
import pytest

from pet_suite.core.io import ImageGeometry, load_image, load_sidecar, save_nifti
from pet_suite.preprocessing.decay import (
    decay_constant,
    decay_factor,
    frame_decay_factors,
    set_decay_correction,
)
from pet_suite.preprocessing.frames import FrameTiming

T_HALF = 6586.2  # F-18, s
STARTS = [0.0, 60.0, 300.0, 1800.0, 3000.0]
DURATIONS = [60.0, 240.0, 1500.0, 1200.0, 600.0]
A0 = 5000.0  # Bq/mL at injection, constant (pure decay, no biology)


def _measured() -> np.ndarray:
    """Mean activity concentration over each frame without decay correction."""
    lam = np.log(2) / T_HALF
    s, d = np.array(STARTS), np.array(DURATIONS)
    return A0 * np.exp(-lam * s) * (1 - np.exp(-lam * d)) / (lam * d)


@pytest.fixture
def uncorrected(tmp_path):
    data = np.ones((3, 3, 2, len(STARTS))) * _measured()
    path = tmp_path / "sub-01_trc-FDG_pet.nii.gz"
    save_nifti(
        data,
        path,
        geometry=ImageGeometry((2, 2, 2)),
        sidecar={
            "FrameTimesStart": STARTS,
            "FrameDuration": DURATIONS,
            "ImageDecayCorrected": False,
            "TracerRadionuclide": "F18",
            "Units": "Bq/mL",
        },
        provenance=False,
    )
    return path


def test_factor_helpers():
    assert decay_constant(T_HALF) == pytest.approx(np.log(2) / T_HALF)
    assert decay_factor(T_HALF, T_HALF) == pytest.approx(2.0)
    t = FrameTiming([0.0], [1e-9])
    assert frame_decay_factors(t, T_HALF)[0] == pytest.approx(1.0)  # instantaneous frame
    with pytest.raises(ValueError, match="positive"):
        decay_constant(-1)


def test_frame_factors_recover_activity_at_reference():
    f = frame_decay_factors(FrameTiming(STARTS, DURATIONS), T_HALF, 0.0)
    np.testing.assert_allclose(_measured() * f, A0, rtol=1e-12)


def test_apply_then_re_reference_then_remove(uncorrected, tmp_path):
    to0 = set_decay_correction(uncorrected, tmp_path / "a", reference_time=0.0)
    np.testing.assert_allclose(to0["image"], A0, rtol=1e-5)
    meta = load_sidecar(to0["path"])
    assert meta["ImageDecayCorrected"] is True and meta["ImageDecayCorrectionTime"] == 0.0
    assert len(meta["DecayCorrectionFactor"]) == len(STARTS)
    assert meta["Units"] == "Bq/mL"
    assert to0["path"].name == "sub-01_trc-FDG_desc-dc_pet.nii.gz"

    # move to scan-start reference: no timing needed, every frame scaled alike
    to1800 = set_decay_correction(to0["path"], reference_time=1800.0, frame_start=None)
    np.testing.assert_allclose(to1800["image"], A0 * np.exp(-np.log(2) / T_HALF * 1800), rtol=1e-5)
    assert np.ptp(to1800["factors"]) == 0

    back = set_decay_correction(to0["path"], corrected=False)
    np.testing.assert_allclose(back["image"], load_image(uncorrected), rtol=1e-5)
    assert back["sidecar"]["ImageDecayCorrected"] is False
    assert "ImageDecayCorrectionTime" not in back["sidecar"]
    assert "DecayCorrectionFactor" not in back["sidecar"]


def test_missing_state_is_an_error(tmp_path):
    path = save_nifti(
        np.ones((2, 2, 2)), tmp_path / "x.nii.gz", sidecar={"TracerRadionuclide": "F18"}
    )
    with pytest.raises(ValueError, match="ImageDecayCorrected"):
        set_decay_correction(path)
    path2 = save_nifti(
        np.ones((2, 2, 2)),
        tmp_path / "y.nii.gz",
        sidecar={"ImageDecayCorrected": True, "TracerRadionuclide": "F18"},
    )
    with pytest.raises(ValueError, match="ImageDecayCorrectionTime"):
        set_decay_correction(path2)


def test_frame_count_must_match(uncorrected):
    with pytest.raises(ValueError, match="5 frames but the timing lists 1"):
        set_decay_correction(uncorrected, frame_start=[0], frame_duration=[60])
