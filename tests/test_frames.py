"""pet_suite.preprocessing.frames: frame timing and duration-weighted averaging."""

from __future__ import annotations

import numpy as np
import pytest

from pet_suite.__main__ import main
from pet_suite.core.io import ImageGeometry, load_image, load_sidecar, save_nifti
from pet_suite.preprocessing.frames import FrameTiming, average_frames, frame_timing

STARTS = [0.0, 60.0, 300.0, 1800.0, 3000.0, 3300.0]
DURATIONS = [60.0, 240.0, 1500.0, 1200.0, 300.0, 300.0]


@pytest.fixture
def dyn(tmp_path):
    """4-D image whose frame k is constant (k + 1) * 100, with a PET-BIDS sidecar."""
    shape = (5, 4, 3)
    data = np.stack([np.full(shape, (k + 1) * 100.0) for k in range(len(STARTS))], axis=-1)
    path = tmp_path / "sub-01_trc-FDG_pet.nii.gz"
    save_nifti(
        data,
        path,
        geometry=ImageGeometry((2.0, 2.0, 3.0), (1.0, 2.0, 3.0)),
        sidecar={
            "FrameTimesStart": STARTS,
            "FrameDuration": DURATIONS,
            "Units": "Bq/mL",
            "TracerName": "FDG",
            "DecayCorrectionFactor": [1.0] * len(STARTS),
        },
        provenance=False,
    )
    return path


class TestFrameTiming:
    def test_derived_times(self):
        t = FrameTiming(STARTS, DURATIONS)
        assert t.n_frames == 6
        np.testing.assert_allclose(t.end, [60, 300, 1800, 3000, 3300, 3600])
        np.testing.assert_allclose(t.mid, [30, 180, 1050, 2400, 3150, 3450])

    @pytest.mark.parametrize(
        "starts, durations, message",
        [
            ([0, 60], [60], "same length"),
            ([0, 60], [60, 0], "positive"),
            ([60, 0], [60, 60], "increasing"),
            ([0, 30], [60, 60], "overlap"),
            ([0, np.nan], [60, 60], "non-finite"),
        ],
    )
    def test_invalid_timing(self, starts, durations, message):
        with pytest.raises(ValueError, match=message):
            FrameTiming(starts, durations)

    def test_select_keeps_only_whole_frames(self):
        t = FrameTiming(STARTS, DURATIONS)
        assert t.select(3000, 3600).tolist() == [4, 5]
        assert t.select(1800, None).tolist() == [3, 4, 5]
        assert t.select(None, 300).tolist() == [0, 1]
        assert t.select(2000, 3600).tolist() == [4, 5]  # frame 3 straddles 2000 s
        assert t.select(2999.9999, 3600.0001).tolist() == [4, 5]  # rounding tolerated
        with pytest.raises(ValueError, match="empty time window"):
            t.select(100, 100)

    def test_from_sidecar(self):
        with pytest.raises(ValueError, match="FrameDuration"):
            FrameTiming.from_sidecar({"FrameTimesStart": [0]})

    def test_explicit_timing_needs_both_parts(self):
        with pytest.raises(ValueError, match="together"):
            frame_timing(frame_start=[0])


class TestAverageFrames:
    def test_duration_weighted_mean(self, dyn):
        out = average_frames(dyn, start=1800, end=3600)
        # frames 3, 4, 5 = 400, 500, 600 with durations 1200, 300, 300
        expected = (400 * 1200 + 500 * 300 + 600 * 300) / 1800
        np.testing.assert_allclose(out["image"], expected, rtol=1e-6)
        assert out["frames"].tolist() == [3, 4, 5]
        assert out["window"] == (1800.0, 3600.0)
        assert out["path"] is None

    def test_whole_scan_by_default(self, dyn):
        out = average_frames(dyn)
        w = np.array(DURATIONS)
        expected = (np.arange(1, 7) * 100 * w).sum() / w.sum()
        np.testing.assert_allclose(out["image"], expected, rtol=1e-6)

    def test_writes_bids_named_output_with_geometry_and_sidecar(self, dyn, tmp_path):
        out = average_frames(dyn, tmp_path / "out", start=3000, end=3600)
        assert out["path"].name == "sub-01_trc-FDG_desc-avg_pet.nii.gz"
        arr, geom = load_image(out["path"], with_geometry=True)
        assert arr.shape == (5, 4, 3)
        assert geom.spacing == pytest.approx((2.0, 2.0, 3.0))
        assert geom.origin == pytest.approx((1.0, 2.0, 3.0))
        meta = load_sidecar(out["path"])
        assert meta["FrameTimesStart"] == [3000.0] and meta["FrameDuration"] == [600.0]
        assert meta["AveragedFrames"] == [4, 5]
        assert meta["Units"] == "Bq/mL" and meta["TracerName"] == "FDG"
        assert "DecayCorrectionFactor" not in meta
        assert meta["Provenance"]["Step"] == "preprocessing.frames.average_frames"
        assert meta["Provenance"]["Inputs"][0]["SHA256"]

    def test_explicit_timing_overrides_sidecar(self, dyn):
        out = average_frames(
            dyn, frame_start=[0, 1, 2, 3, 4, 5], frame_duration=[1] * 6, start=4, end=6
        )
        np.testing.assert_allclose(out["image"], 550.0, rtol=1e-6)

    def test_frame_count_mismatch(self, dyn):
        with pytest.raises(ValueError, match="6 frames but the timing lists 2"):
            average_frames(dyn, frame_start=[0, 60], frame_duration=[60, 60])

    def test_no_frame_in_window(self, dyn):
        with pytest.raises(ValueError, match="no frame lies entirely inside"):
            average_frames(dyn, start=3100, end=3200)

    def test_3d_image_is_one_frame(self, tmp_path):
        path = save_nifti(np.full((3, 3, 3), 7.0), tmp_path / "s.nii.gz", provenance=False)
        out = average_frames(path, frame_start=[0], frame_duration=[600])
        np.testing.assert_allclose(out["image"], 7.0)

    def test_bad_desc(self, dyn):
        with pytest.raises(ValueError, match="alphanumeric"):
            average_frames(dyn, desc="late-window")


def test_cli_frames(dyn, tmp_path, capsys):
    main(["frames", str(dyn), "--start", "3000", "--end", "3600", "--outdir", str(tmp_path / "o")])
    out = capsys.readouterr().out
    assert "averaged 2 frame(s), 3000–3600 s" in out
    assert (tmp_path / "o" / "sub-01_trc-FDG_desc-avg_pet.nii.gz").is_file()
    assert (tmp_path / "o" / "provenance_frames.json").is_file()
