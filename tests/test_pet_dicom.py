"""pet_suite.io.pet_dicom: PET DICOM series -> NIfTI + PET-BIDS sidecar."""

from __future__ import annotations

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, generate_uid  # noqa: E402

from pet_suite.core.io import load_image, load_sidecar  # noqa: E402
from pet_suite.io.pet_dicom import _combine, _parse_dt, pet_dicom_to_nifti  # noqa: E402

ROWS, COLS, N_SLICES = 6, 5, 4
PIXEL_SPACING = (2.5, 2.0)  # (between rows, between columns)
DZ = 3.27
ORIGIN = np.array([-120.5, -98.25, -60.0])


def _rot(deg_z: float, deg_x: float) -> np.ndarray:
    z, x = np.radians(deg_z), np.radians(deg_x)
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    return rz @ rx


ROT = _rot(20, 10)
ROW_COS, COL_COS = np.round(ROT[:, 0], 8), np.round(ROT[:, 1], 8)
NORMAL = np.cross(ROW_COS, COL_COS)


def _stored(frame: int, k: int) -> np.ndarray:
    """Distinct stored values per frame, slice, row and column."""
    r, c = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
    return (1000 * frame + 100 * k + 10 * r + c + 1).astype(np.uint16)


def _slope(frame: int, k: int) -> float:
    return 0.5 + 0.25 * k + 0.125 * frame


def _write_series(folder, *, n_frames=2, decay="START", with_index=True, units="BQML"):
    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    files = []
    for f in range(n_frames):
        for k in range(N_SLICES):
            meta = FileMetaDataset()
            meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.128"
            meta.MediaStorageSOPInstanceUID = generate_uid()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            ds = Dataset()
            ds.file_meta = meta
            ds.SOPClassUID = meta.MediaStorageSOPClassUID
            ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
            ds.Modality = "PT"
            ds.PatientName = "Anon"
            ds.SeriesInstanceUID = series_uid
            ds.Manufacturer = "ACME"
            ds.ManufacturerModelName = "PET-1"
            ds.SeriesDate = ds.AcquisitionDate = "20260101"
            ds.SeriesTime = "103000"
            ds.AcquisitionTime = f"{10 + 0:02d}{30 + 5 * f:02d}00.000000"
            ds.ActualFrameDuration = 300000
            ds.Units = units
            ds.DecayCorrection = decay
            ds.DecayFactor = f"{1.2 + 0.1 * f:.4f}"
            ds.NumberOfTimeSlices = n_frames
            ds.NumberOfSlices = N_SLICES
            if with_index:
                ds.ImageIndex = f * N_SLICES + k + 1
            ds.PatientWeight = "72.5"
            rp = Dataset()
            rp.Radiopharmaceutical = "Fluorodeoxyglucose"
            rp.RadiopharmaceuticalStartTime = "100000.00"
            rp.RadionuclideTotalDose = "370000000"
            rp.RadionuclideHalfLife = "6586.2"
            code = Dataset()
            code.CodeMeaning = "^18^Fluorine"
            rp.RadionuclideCodeSequence = [code]
            ds.RadiopharmaceuticalInformationSequence = [rp]
            ds.ImageOrientationPatient = [f"{v:.8f}" for v in (*ROW_COS, *COL_COS)]
            pos = ORIGIN + k * DZ * NORMAL
            ds.ImagePositionPatient = [f"{v:.6f}" for v in pos]
            ds.PixelSpacing = [str(PIXEL_SPACING[0]), str(PIXEL_SPACING[1])]
            ds.SliceThickness = str(DZ)
            ds.RescaleSlope = f"{_slope(f, k):.5f}"
            ds.RescaleIntercept = "0"
            ds.Rows, ds.Columns = ROWS, COLS
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.BitsAllocated = ds.BitsStored = 16
            ds.HighBit = 15
            ds.PixelRepresentation = 0
            ds.PixelData = _stored(f, k).tobytes()
            files.append(ds)
    # write in scrambled order: the reader must not rely on file names
    order = np.random.default_rng(0).permutation(len(files))
    for n, i in enumerate(order):
        files[i].save_as(folder / f"IM{n:04d}.dcm", enforce_file_format=True)
    (folder / "README.txt").write_text("not dicom")
    return series_uid


def test_datetime_parsing():
    assert _parse_dt("20260101103015.5").isoformat() == "2026-01-01T10:30:15.500000"
    assert _parse_dt("20260101103015+0100").isoformat() == "2026-01-01T10:30:15"
    assert _combine("20260101", "1030").isoformat() == "2026-01-01T10:30:00"
    assert _combine("20260101", "10:30:15").isoformat() == "2026-01-01T10:30:15"


def test_values_frames_and_timing(tmp_path):
    _write_series(tmp_path / "dcm")
    res = pet_dicom_to_nifti(tmp_path / "dcm", tmp_path / "sub-01_trc-FDG_pet.nii.gz")
    data = load_image(res["path"], dtype=np.float64)
    assert data.shape == (COLS, ROWS, N_SLICES, 2)
    for f in range(2):
        for k in range(N_SLICES):
            expected = _stored(f, k).T * float(f"{_slope(f, k):.5f}")
            np.testing.assert_allclose(data[:, :, k, f], expected, rtol=1e-6)

    meta = load_sidecar(res["path"])
    assert meta["FrameTimesStart"] == [1800.0, 2100.0]
    assert meta["FrameDuration"] == [300.0, 300.0]
    assert meta["TimeZero"] == "10:00:00" and meta["InjectionStart"] == 0.0
    assert meta["ScanStart"] == 1800.0
    assert meta["ImageDecayCorrected"] is True and meta["ImageDecayCorrectionTime"] == 1800.0
    assert meta["DecayCorrectionFactor"] == [1.2, 1.3]
    assert meta["Units"] == "Bq/mL"
    assert meta["TracerName"] == "FDG" and meta["TracerRadionuclide"] == "F18"
    assert meta["InjectedRadioactivity"] == 370.0 and meta["InjectedRadioactivityUnits"] == "MBq"
    assert meta["RadionuclideHalfLife"] == 6586.2
    assert meta["BodyWeight"] == 72.5
    assert meta["Manufacturer"] == "ACME" and meta["ManufacturersModelName"] == "PET-1"
    assert "PatientName" not in meta and "Anon" not in str(meta)
    assert "ModeOfAdministration" in res["missing_bids_keys"]


def test_oblique_geometry_matches_dicom_positions(tmp_path):
    import ants
    import nibabel as nib

    _write_series(tmp_path / "dcm", n_frames=1)
    res = pet_dicom_to_nifti(tmp_path / "dcm", tmp_path / "pet.nii.gz")
    assert res["shape"] == (COLS, ROWS, N_SLICES)

    img = ants.image_read(str(res["path"]))
    nii = nib.load(str(res["path"]))
    lps_to_ras = np.diag([-1, -1, 1])
    for i, j, k in [(0, 0, 0), (COLS - 1, 0, 0), (0, ROWS - 1, 2), (3, 4, N_SLICES - 1)]:
        # DICOM: position of pixel (row j, column i) of slice k, in LPS
        lps = (
            ORIGIN
            + k * DZ * NORMAL
            + i * PIXEL_SPACING[1] * ROW_COS
            + j * PIXEL_SPACING[0] * COL_COS
        )
        np.testing.assert_allclose(
            ants.transform_index_to_physical_point(img, (i, j, k)), lps, atol=1e-3
        )
        np.testing.assert_allclose((nii.affine @ [i, j, k, 1])[:3], lps_to_ras @ lps, atol=1e-3)


def test_frames_grouped_by_time_without_image_index(tmp_path):
    _write_series(tmp_path / "dcm", with_index=False)
    res = pet_dicom_to_nifti(tmp_path / "dcm", tmp_path / "pet.nii.gz")
    assert res["sidecar"]["FrameTimesStart"] == [1800.0, 2100.0]
    data = load_image(res["path"], dtype=np.float64)
    np.testing.assert_allclose(data[:, :, 1, 1], _stored(1, 1).T * float(f"{_slope(1, 1):.5f}"))


@pytest.mark.parametrize(
    "decay, corrected, ref",
    [("ADMIN", True, 0.0), ("NONE", False, None)],
)
def test_decay_correction_modes(tmp_path, decay, corrected, ref):
    _write_series(tmp_path / "dcm", n_frames=1, decay=decay)
    meta = pet_dicom_to_nifti(tmp_path / "dcm", tmp_path / "p.nii.gz")["sidecar"]
    assert meta["ImageDecayCorrected"] is corrected
    assert meta.get("ImageDecayCorrectionTime") == ref


def test_injection_time_override_and_extra_metadata(tmp_path):
    _write_series(tmp_path / "dcm", n_frames=1)
    meta = pet_dicom_to_nifti(
        tmp_path / "dcm",
        tmp_path / "p.nii.gz",
        injection_time="20260101101500",
        extra_metadata={"ModeOfAdministration": "bolus"},
    )["sidecar"]
    assert meta["FrameTimesStart"] == [900.0]
    assert meta["ImageDecayCorrectionTime"] == 900.0
    assert meta["ModeOfAdministration"] == "bolus"


def test_series_selection(tmp_path):
    uid_a = _write_series(tmp_path / "dcm" / "a", n_frames=1)
    _write_series(tmp_path / "dcm" / "b", n_frames=1)
    with pytest.raises(ValueError, match="2 PET series found"):
        pet_dicom_to_nifti(tmp_path / "dcm", tmp_path / "p.nii.gz")
    res = pet_dicom_to_nifti(tmp_path / "dcm", tmp_path / "p.nii.gz", series_uid=uid_a)
    assert res["shape"] == (COLS, ROWS, N_SLICES)


def test_no_pet_files(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no PET"):
        pet_dicom_to_nifti(tmp_path / "empty", tmp_path / "p.nii.gz")


def test_dicom_to_suv_end_to_end(tmp_path):
    from pet_suite.quant.static.suv import compute_suv

    _write_series(tmp_path / "dcm", n_frames=1)
    res = pet_dicom_to_nifti(tmp_path / "dcm", tmp_path / "sub-01_trc-FDG_pet.nii.gz")
    suv = compute_suv(res["path"])
    lam = np.log(2) / 6586.2
    factor = 72500 / (370e6 * np.exp(-lam * 1800))
    raw = load_image(res["path"], dtype=np.float64)
    np.testing.assert_allclose(suv["image"], raw * factor, rtol=1e-5)


def test_cli_dicom_decay_suv_chain(tmp_path, capsys):
    from pet_suite.__main__ import main

    _write_series(tmp_path / "dcm", n_frames=1)
    nii = tmp_path / "bids" / "sub-01_trc-FDG_pet.nii.gz"
    main(["dicom", str(tmp_path / "dcm"), str(nii), "--outdir", str(tmp_path / "log")])
    assert "PET-BIDS keys to fill in" in capsys.readouterr().out
    assert (tmp_path / "log" / "provenance_dicom.json").is_file()

    main(["decay", str(nii), "--reference-time", "0", "--outdir", str(tmp_path / "dc")])
    dc = tmp_path / "dc" / "sub-01_trc-FDG_desc-dc_pet.nii.gz"
    assert load_sidecar(dc)["ImageDecayCorrectionTime"] == 0.0

    main(["suv", str(dc), "--outdir", str(tmp_path / "suv")])
    assert "SUV (g/mL)" in capsys.readouterr().out
    # same SUV whichever reference time the image is decay corrected to
    from pet_suite.quant.static.suv import compute_suv

    direct = compute_suv(nii)["image"]
    via_dc = load_image(tmp_path / "suv" / "sub-01_trc-FDG_desc-SUVbw_pet.nii.gz")
    np.testing.assert_allclose(via_dc, direct, rtol=1e-5)
