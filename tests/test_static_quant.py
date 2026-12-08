"""Labels, reference regions, SUVR, regional tables and z-scores on a label phantom."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pet_suite.core.io import ImageGeometry, load_image, load_sidecar, save_nifti
from pet_suite.quant.static.regional import regional_stats, regional_table
from pet_suite.quant.static.suvr import compute_suvr
from pet_suite.quant.static.zscore import build_normal_database, zscore_map, zscore_table
from pet_suite.segmentation.labels import (
    check_same_grid,
    erode_mask,
    labels_to_grid,
    load_labels,
    read_label_table,
    region_ids,
    region_mask,
)

GEOM = ImageGeometry((2.0, 2.0, 2.0), (-20.0, -30.0, -10.0))
SHAPE = (20, 24, 16)
# FreeSurfer aseg label -> uptake (Bq/mL)
UPTAKE = {
    2: 800.0,
    41: 820.0,
    3: 2400.0,
    42: 2600.0,
    7: 900.0,
    46: 900.0,
    8: 1200.0,
    47: 1200.0,
    16: 1000.0,
}
LUT = """# FreeSurferColorLUT excerpt
0   Unknown                         0   0   0   0
2   Left-Cerebral-White-Matter      245 245 245 0
3   Left-Cerebral-Cortex            205 62  78  0
41  Right-Cerebral-White-Matter     245 245 245 0
42  Right-Cerebral-Cortex           205 62  78  0
"""


def _label_volume() -> np.ndarray:
    lab = np.zeros(SHAPE, dtype=np.int32)
    lab[2:8, 2:10, 8:14] = 3  # left cortex
    lab[12:18, 2:10, 8:14] = 42  # right cortex
    lab[2:8, 10:16, 8:14] = 2  # left WM
    lab[12:18, 10:16, 8:14] = 41  # right WM
    lab[2:8, 16:22, 1:7] = 8  # left cerebellar cortex
    lab[12:18, 16:22, 1:7] = 47
    lab[8:10, 16:22, 1:7] = 7  # cerebellar WM
    lab[10:12, 16:22, 1:7] = 46
    lab[8:12, 8:16, 2:8] = 16  # brainstem
    return lab


@pytest.fixture
def phantom(tmp_path):
    lab = _label_volume()
    pet = np.full(SHAPE, 50.0)
    for k, v in UPTAKE.items():
        pet[lab == k] = v
    pet_path = save_nifti(
        pet,
        tmp_path / "sub-01_trc-PiB_desc-avg_pet.nii.gz",
        geometry=GEOM,
        sidecar={"Units": "Bq/mL", "TracerName": "PiB"},
        provenance=False,
    )
    lab_path = save_nifti(
        lab, tmp_path / "sub-01_aseg.nii.gz", geometry=GEOM, dtype=np.int32, provenance=False
    )
    lut = tmp_path / "lut.txt"
    lut.write_text(LUT)
    return {"pet": pet_path, "labels": lab_path, "lut": lut, "lab": lab, "data": pet}


# ── labels ──────────────────────────────────────────────────────────────────


def test_load_labels_rejects_fractional_values(tmp_path, phantom):
    lab, geom = load_labels(phantom["labels"])
    assert lab.dtype == np.int64 and set(np.unique(lab)) == {0, *UPTAKE}
    assert geom.spacing == pytest.approx(GEOM.spacing)
    bad = save_nifti(np.full((3, 3, 3), 0.5), tmp_path / "prob.nii.gz", provenance=False)
    with pytest.raises(ValueError, match="non-integer"):
        load_labels(bad)


def test_check_same_grid():
    check_same_grid(SHAPE, GEOM, SHAPE, GEOM)
    with pytest.raises(ValueError, match="shape"):
        check_same_grid(SHAPE, GEOM, (1, 2, 3), GEOM)
    with pytest.raises(ValueError, match="origin"):
        check_same_grid(SHAPE, GEOM, SHAPE, ImageGeometry((2.0, 2.0, 2.0), (0, 0, 0)))
    flipped = ImageGeometry(GEOM.spacing, GEOM.origin, np.diag([-1.0, 1, 1]))
    with pytest.raises(ValueError, match="orientation"):
        check_same_grid(SHAPE, GEOM, SHAPE, flipped)


def test_region_ids_and_masks():
    assert region_ids("cerebellar_gray") == (8, 47)
    assert region_ids(16) == (16,)
    assert region_ids([7, 46]) == (7, 46)
    with pytest.raises(ValueError, match="unknown region"):
        region_ids("pons")
    lab = _label_volume()
    assert region_mask(lab, "whole_cerebellum").sum() == np.isin(lab, [7, 8, 46, 47]).sum()
    with pytest.raises(ValueError, match="no voxel"):
        region_mask(lab, [99])
    with pytest.raises(ValueError, match="voxels after"):
        region_mask(lab, 16, erode_mm=10)


def test_erode_mask_in_millimetres():
    cube = np.zeros((14, 14, 14), bool)
    cube[2:12, 2:12, 2:12] = True  # 10 voxels a side
    assert erode_mask(cube, (1, 1, 1), 0).sum() == 1000
    assert erode_mask(cube, (1, 1, 1), 2).sum() == 6**3  # voxels >= 3 mm from outside
    assert erode_mask(cube, (1, 1, 2), 2).sum() == 6 * 6 * 8  # 2 mm z-voxels: 1 layer goes
    edge = np.ones((5, 5, 5), bool)  # volume edge counts as outside
    assert erode_mask(edge, (1, 1, 1), 1).sum() == 27


def test_read_label_tables(tmp_path, phantom):
    fs = read_label_table(phantom["lut"])
    assert fs[3] == "Left-Cerebral-Cortex" and fs[0] == "Unknown"
    dseg = tmp_path / "dseg.tsv"
    dseg.write_text("index\tname\n1\tcortex\n2\twhite\n")
    assert read_label_table(dseg) == {1: "cortex", 2: "white"}
    junk = tmp_path / "junk.txt"
    junk.write_text("hello\n")
    with pytest.raises(ValueError, match="not a BIDS"):
        read_label_table(junk)


def test_labels_to_grid_keeps_labels(tmp_path, phantom):
    # PET at 4 mm over the same field of view
    coarse = save_nifti(
        np.zeros((10, 12, 8)),
        tmp_path / "coarse_pet.nii.gz",
        geometry=ImageGeometry((4.0, 4.0, 4.0), (-19.0, -29.0, -9.0)),
        provenance=False,
    )
    res = labels_to_grid(phantom["labels"], coarse, tmp_path / "out")
    assert res["labels"].shape == (10, 12, 8)
    assert set(np.unique(res["labels"])) <= {0, *UPTAKE}
    assert res["lost_labels"] == []
    # a voxel deep inside the left cortex block keeps label 3
    assert res["labels"][2, 2, 5] == 3
    assert res["path"].name == "sub-01_aseg_desc-petgrid.nii.gz"


# ── SUVR ────────────────────────────────────────────────────────────────────


def test_suvr_against_named_reference(tmp_path, phantom):
    res = compute_suvr(phantom["pet"], tmp_path / "out", labels=phantom["labels"])
    lab = phantom["lab"]
    assert res["reference"]["value"] == pytest.approx(1200.0)
    assert res["reference"]["cv"] == pytest.approx(0.0, abs=1e-12)
    suvr = load_image(res["path"])
    np.testing.assert_allclose(suvr[lab == 3], 2.0, rtol=1e-6)
    np.testing.assert_allclose(suvr[lab == 42], 2600 / 1200, rtol=1e-6)
    meta = load_sidecar(res["path"])
    assert meta["Units"] == "unitless" and meta["ReferenceRegion"] == "cerebellar_gray"
    assert meta["ReferenceLabels"] == [8, 47] and meta["ReferenceValueUnits"] == "Bq/mL"
    assert meta["TracerName"] == "PiB"
    assert res["path"].name == "sub-01_trc-PiB_desc-SUVR_pet.nii.gz"
    assert res["qc_png"].is_file() and res["qc_png"].parent.name == "qc"


def test_suvr_reference_options(tmp_path, phantom):
    whole = compute_suvr(phantom["pet"], labels=phantom["labels"], reference="whole_cerebellum")
    lab = phantom["lab"]
    n_gm, n_wm = np.isin(lab, [8, 47]).sum(), np.isin(lab, [7, 46]).sum()
    assert whole["reference"]["value"] == pytest.approx((1200 * n_gm + 900 * n_wm) / (n_gm + n_wm))
    med = compute_suvr(
        phantom["pet"], labels=phantom["labels"], reference="whole_cerebellum", statistic="median"
    )
    assert med["reference"]["value"] == 1200.0
    ids = compute_suvr(phantom["pet"], labels=phantom["labels"], reference=[16])
    assert ids["reference"]["value"] == 1000.0

    mask = save_nifti(
        (lab == 16).astype(np.uint8), tmp_path / "ref.nii.gz", geometry=GEOM, provenance=False
    )
    by_mask = compute_suvr(phantom["pet"], tmp_path / "m", reference_mask=mask, qc=False)
    assert by_mask["reference"]["value"] == 1000.0 and by_mask["qc_png"] is None
    eroded = compute_suvr(phantom["pet"], labels=phantom["labels"], reference=[16], erode_mm=2)
    assert eroded["reference"]["n_voxels"] < ids["reference"]["n_voxels"]


def test_suvr_refuses_bad_inputs(tmp_path, phantom):
    with pytest.raises(ValueError, match="not both or neither"):
        compute_suvr(phantom["pet"])
    dyn = save_nifti(np.ones(SHAPE + (2,)), tmp_path / "dyn.nii.gz", geometry=GEOM)
    with pytest.raises(ValueError, match="static 3-D"):
        compute_suvr(dyn, labels=phantom["labels"])
    shifted = save_nifti(
        phantom["data"], tmp_path / "shift.nii.gz", geometry=ImageGeometry((2, 2, 2), (0, 0, 0))
    )
    with pytest.raises(ValueError, match="not on the PET grid"):
        compute_suvr(shifted, labels=phantom["labels"])
    neg = save_nifti(-phantom["data"], tmp_path / "neg.nii.gz", geometry=GEOM)
    with pytest.raises(ValueError, match="must be positive"):
        compute_suvr(neg, labels=phantom["labels"])


def test_tracer_window_frames(tmp_path):
    from pet_suite.preprocessing.frames import average_frames

    starts = [0, 600, 3000, 3600, 4200]
    durations = [600, 2400, 600, 600, 600]
    data = np.stack([np.full((3, 3, 3), float(i + 1)) for i in range(5)], axis=-1)
    pet = save_nifti(
        data,
        tmp_path / "pib.nii.gz",
        sidecar={"FrameTimesStart": starts, "FrameDuration": durations, "TracerName": "11C-PiB"},
    )
    out = average_frames(pet, tracer_window=True)  # PiB: 50-70 min
    assert out["frames"].tolist() == [2, 3]
    with pytest.raises(ValueError, match="not both"):
        average_frames(pet, tracer_window=True, start=0)
    fdg = save_nifti(
        data, tmp_path / "fdg.nii.gz",
        sidecar={"FrameTimesStart": starts, "FrameDuration": durations, "TracerName": "FDG"},
    )  # fmt: skip
    with pytest.raises(ValueError, match="no standard SUVR window"):
        average_frames(fdg, tracer_window=True)


# ── Regional tables ─────────────────────────────────────────────────────────


def test_regional_stats(phantom):
    data = phantom["data"].copy()
    lab = phantom["lab"]
    data[tuple(np.argwhere(lab == 3)[0])] = np.nan  # one missing voxel in the left cortex
    table = regional_stats(
        data,
        lab,
        spacing=(2, 2, 2),
        label_names={3: "Left-Cerebral-Cortex"},
        regions={"cortex": [3, 42], "cereb": "cerebellar_gray"},
    )
    row = table.set_index("region").loc["Left-Cerebral-Cortex"]
    n = int((lab == 3).sum())
    assert row["n_voxels"] == n and row["volume_mL"] == pytest.approx(n * 0.008)
    assert row["mean"] == pytest.approx(2400.0)  # NaN voxel ignored
    cortex = table.set_index("region").loc["cortex"]
    n3, n42 = (lab == 3).sum() - 1, (lab == 42).sum()
    assert cortex["mean"] == pytest.approx((2400 * n3 + 2600 * n42) / (n3 + n42))
    assert cortex["labels"] == "3+42"
    assert "label-16" in set(table.region)
    only_merged = regional_stats(data, lab, regions={"x": [16]}, include_labels=False)
    assert list(only_merged.region) == ["x"]


def test_regional_table_written(tmp_path, phantom):
    suvr = compute_suvr(phantom["pet"], tmp_path / "s", labels=phantom["labels"], qc=False)
    res = regional_table(
        suvr["path"], phantom["labels"], tmp_path / "t", label_table=phantom["lut"]
    )
    assert res["path"].name == "sub-01_trc-PiB_desc-SUVR_regions.tsv"
    back = pd.read_csv(res["path"], sep="\t", na_values="n/a").set_index("region")
    assert back.loc["Left-Cerebral-Cortex", "mean"] == pytest.approx(2.0)
    assert res["units"] == "unitless"
    import json

    side = json.loads(res["path"].with_suffix(".json").read_text())
    assert side["Units"] == "unitless" and side["Provenance"]["Step"].endswith("regional_table")


def test_regional_table_ignores_saved_nans(tmp_path, phantom):
    """NaN voxels of a saved map stay NaN on reading (ANTs alone reads them as 0)."""
    from pet_suite.core.io import load_image

    data = load_image(phantom["pet"])
    lab = load_image(phantom["labels"])
    cortex = lab == 3
    half = cortex & (np.cumsum(cortex.ravel()).reshape(cortex.shape) % 2 == 0)
    data[half] = np.nan
    path = save_nifti(data, tmp_path / "nan_pet.nii.gz", geometry=GEOM)
    t = regional_table(path, phantom["labels"])["table"].set_index("labels")
    row = t.loc["3"]
    assert row["mean"] == pytest.approx(np.nanmean(data[cortex]))
    assert row["min"] > 0


# ── z-scores ────────────────────────────────────────────────────────────────


def _controls(tmp_path, n=5):
    rng = np.random.default_rng(3)
    paths, stack = [], []
    for i in range(n):
        img = 1.0 + 0.1 * rng.standard_normal((6, 6, 6))
        img[0, 0, 0] = 1.0  # zero variance voxel
        stack.append(img)
        paths.append(
            save_nifti(img, tmp_path / f"c{i}.nii.gz", geometry=GEOM, sidecar={"Units": "unitless"})
        )
    return paths, np.stack(stack)


def test_normal_database_and_zscores(tmp_path):
    paths, stack = _controls(tmp_path)
    db = build_normal_database(paths, tmp_path / "db", name="pib_normals")
    np.testing.assert_allclose(db["mean"], stack.mean(0), rtol=1e-6)
    np.testing.assert_allclose(db["sd"], stack.std(0, ddof=1), rtol=1e-5, atol=1e-9)
    assert load_sidecar(db["mean_path"])["NumberOfSubjects"] == 5

    subj = save_nifti(
        np.full((6, 6, 6), 1.3), tmp_path / "sub-01_desc-SUVR_pet.nii.gz", geometry=GEOM,
        sidecar={"Units": "unitless"},
    )  # fmt: skip
    z = zscore_map(subj, db["mean_path"], db["sd_path"], tmp_path / "z")
    with np.errstate(divide="ignore"):
        expected = (1.3 - stack.mean(0)) / stack.std(0, ddof=1)
    expected[0, 0, 0] = np.nan  # SD 0 -> NaN, not inf
    np.testing.assert_allclose(z["image"], expected, rtol=1e-4, equal_nan=True)
    assert z["path"].name == "sub-01_desc-zscore_pet.nii.gz"
    assert load_sidecar(z["path"])["Units"] == "z"

    mask = np.zeros((6, 6, 6), np.uint8)
    mask[2:4, 2:4, 2:4] = 1
    mpath = save_nifti(mask, tmp_path / "mask.nii.gz", geometry=GEOM)
    zm = zscore_map(subj, db["mean_path"], db["sd_path"], mask=mpath)
    assert zm["n_valid"] == 8 and np.isnan(zm["image"][0, 1, 1])


def test_zscore_refusals(tmp_path):
    paths, _ = _controls(tmp_path)
    with pytest.raises(ValueError, match="at least 3"):
        build_normal_database(paths[:2])
    other = save_nifti(
        np.ones((6, 6, 6)), tmp_path / "o.nii.gz", geometry=GEOM, sidecar={"Units": "Bq/mL"}
    )
    with pytest.raises(ValueError, match="different Units"):
        build_normal_database(paths + [other])
    db = build_normal_database(paths, tmp_path / "db")
    with pytest.raises(ValueError, match="differ from the database"):
        zscore_map(other, db["mean_path"], db["sd_path"])


def test_zscore_table():
    def t(v):
        return pd.DataFrame({"region": ["a", "b"], "mean": v})

    controls = [t([1.0, 2.0]), t([1.2, 2.0]), t([0.8, 2.0])]
    out = zscore_table(t([1.4, 2.5]), controls).set_index("region")
    assert out.loc["a", "control_mean"] == pytest.approx(1.0)
    assert out.loc["a", "z"] == pytest.approx(0.4 / 0.2)
    assert np.isnan(out.loc["b", "z"])  # zero control SD


def test_cli_suvr_and_regions(tmp_path, phantom, capsys):
    from pet_suite.__main__ import main

    out = tmp_path / "cli"
    main(["suvr", str(phantom["pet"]), "--labels", str(phantom["labels"]),
          "--reference", "8", "47", "--outdir", str(out)])  # fmt: skip
    text = capsys.readouterr().out
    assert "reference mean: 1200" in text and "QC:" in text
    suvr = out / "sub-01_trc-PiB_desc-SUVR_pet.nii.gz"
    assert load_sidecar(suvr)["ReferenceLabels"] == [8, 47]
    main(["regions", str(suvr), str(phantom["labels"]), "--label-table", str(phantom["lut"]),
          "--outdir", str(out)])  # fmt: skip
    assert (out / "sub-01_trc-PiB_desc-SUVR_regions.tsv").is_file()
    assert (out / "provenance_regions.json").is_file()
