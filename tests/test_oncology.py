"""
Tests for oncology (phase 6): lesion segmentation, metrics, PERCIST, Deauville.

Phantoms are piecewise-constant SUV images with known lesion volumes and
values, so MTV, SUVmax/mean, TLG and SUVpeak have exact or analytic answers.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.oncology.deauville import deauville, deauville_score
from pet_suite.oncology.metrics import lesion_stats, lesion_table, local_mean, peak_kernel, suv_peak
from pet_suite.oncology.percist import percist, percist_response, percist_scan
from pet_suite.oncology.reference import (
    parse_centre,
    reference_region,
    reference_stats,
    sphere_mask,
)
from pet_suite.oncology.segmentation import (
    percist_threshold,
    segment_lesions,
    threshold_lesions,
)

SPACING = (2.0, 2.0, 2.0)
SHAPE = (48, 48, 40)


def _cube(img, lo, size, value):
    img[lo[0] : lo[0] + size, lo[1] : lo[1] + size, lo[2] : lo[2] + size] = value


def _phantom(rng=None):
    """Background 1, liver block 2, lesion A (10³ voxels, SUV 8), lesion B (8³, SUV 5)."""
    img = np.ones(SHAPE)
    img[30:46, 4:24, 4:20] = 2.0  # liver
    _cube(img, (5, 5, 5), 10, 8.0)  # A: 8 mL at 2 mm voxels
    _cube(img, (5, 30, 25), 8, 5.0)  # B: 4.096 mL
    if rng is not None:
        img = img + rng.normal(0, 0.05, SHAPE)
    return img


# ── reference regions ───────────────────────────────────────────────────────


def test_sphere_and_reference_region(tmp_path):
    m = sphere_mask(SHAPE, SPACING, (24, 24, 20), 30.0)
    vol = m.sum() * 8 / 1000
    assert vol == pytest.approx(4 / 3 * np.pi * 1.5**3, rel=0.05)  # 14.1 mL
    img = _phantom()
    region = reference_region(img, "38,14,12", spacing=SPACING, diameter_mm=20)
    assert reference_stats(img, region)["mean"] == pytest.approx(2.0)
    mask = np.zeros(SHAPE, np.uint8)
    mask[32:44, 6:22, 6:18] = 1
    path = save_nifti(mask, tmp_path / "liver.nii.gz", geometry=ImageGeometry(SPACING))
    assert reference_region(img, path).sum() == mask.sum()
    assert parse_centre("1, 2, 3") == (1.0, 2.0, 3.0)
    with pytest.raises(ValueError, match="outside"):
        sphere_mask(SHAPE, SPACING, (100, 0, 0), 10)
    with pytest.raises(ValueError, match="three"):
        parse_centre("1,2")


# ── metrics ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (4.0, 4.0, 3.0)])
def test_peak_kernel_is_one_millilitre(spacing):
    k = peak_kernel(spacing)
    assert k.sum() * np.prod(spacing) / 1000 == pytest.approx(1.0, rel=0.01)
    assert np.allclose(k, k[::-1, ::-1, ::-1])


def test_suv_peak():
    img = _phantom()
    lesion_a = img == 8.0
    # Sphere fits inside lesion A (20 mm cube): peak equals its value.
    assert suv_peak(img, lesion_a, SPACING)["peak"] == pytest.approx(8.0)
    # A single hot voxel: peak is diluted by the 1 mL sphere.
    one = np.ones(SHAPE)
    one[20, 20, 20] = 101.0
    pk = suv_peak(one, one > 50, SPACING)
    w = peak_kernel(SPACING)
    assert pk["peak"] == pytest.approx(
        1 + 100 * w[w.shape[0] // 2, w.shape[1] // 2, w.shape[2] // 2] / w.sum()
    )
    assert pk["voxel"] == (20, 20, 20)
    # NaN voxels are ignored, not counted as zero.
    nan = img.copy()
    nan[0, :, :] = np.nan
    assert np.nanmax(local_mean(nan, w)) == pytest.approx(8.0)


def test_suv_peak_ignores_excluded_voxels():
    img = np.ones(SHAPE)
    img[20:30, 20:30, 20:30] = 10.0  # "brain"
    rim = np.zeros(SHAPE, bool)
    rim[19, 22:28, 22:28] = True  # lesion touching it
    img[rim] = 3.0
    brain = img == 10.0
    assert suv_peak(img, rim, SPACING)["peak"] > 3.0
    assert suv_peak(img, rim, SPACING, exclude=brain)["peak"] <= 3.0


def test_lesion_stats():
    img = _phantom()
    lab = np.zeros(SHAPE, np.int32)
    lab[img == 8.0], lab[img == 5.0] = 1, 2
    geom = ImageGeometry(SPACING, origin=(-10.0, 0.0, 5.0))
    out = lesion_stats(img, lab, geometry=geom)
    t = out["table"].set_index("lesion")
    assert t.loc[1, "volume_ml"] == pytest.approx(8.0)
    assert t.loc[2, "volume_ml"] == pytest.approx(4.096)
    assert t.loc[1, "TLG"] == pytest.approx(64.0)
    assert t.loc[2, "max"] == 5.0 and t.loc[2, "mean"] == 5.0
    assert t.loc[1, "centroid_x_mm"] == pytest.approx(-10 + 9.5 * 2)
    # Centroids: A (9.5, 9.5, 9.5), B (8.5, 33.5, 28.5) voxels, 2 mm.
    expect = 2 * np.sqrt(1**2 + 24**2 + 19**2)
    assert out["summary"]["Dmax_mm"] == pytest.approx(expect)
    assert out["summary"]["total_TLG"] == pytest.approx(64.0 + 5 * 4.096)
    empty = lesion_stats(img, np.zeros(SHAPE, int), spacing=SPACING)
    assert empty["summary"]["n_lesions"] == 0 and len(empty["table"]) == 0


# ── segmentation ────────────────────────────────────────────────────────────


def test_fixed_threshold_orders_and_filters():
    img = _phantom()
    img[40, 40, 35] = 9.0  # one hot voxel (0.008 mL), hottest of all
    res = threshold_lesions(img, spacing=SPACING, method="fixed", threshold=4.0)
    assert res["labels"].max() == 3
    assert res["labels"][40, 40, 35] == 1  # numbered by SUVmax
    res = threshold_lesions(img, spacing=SPACING, method="fixed", threshold=4.0, min_volume_ml=0.1)
    assert res["labels"].max() == 2 and (res["labels"] == 1).sum() == 1000
    excl = np.zeros(SHAPE, bool)
    excl[:20, :20, :20] = True
    res = threshold_lesions(
        img, spacing=SPACING, method="fixed", threshold=4.0, exclude=excl, min_volume_ml=0.1
    )
    assert res["labels"].max() == 1 and (res["labels"] == 1).sum() == 512


def test_percent_max_within_vois():
    img = _phantom()
    img[10, 10, 10] = 20.0  # SUVmax of lesion A; 41 % = 8.2 > 8: only this voxel
    voi = np.zeros(SHAPE, np.int32)
    voi[2:18, 2:18, 2:18] = 1
    voi[2:16, 27:41, 22:36] = 2
    res = threshold_lesions(img, spacing=SPACING, method="percent_max", threshold=41, voi=voi)
    assert res["threshold"][1] == pytest.approx(8.2) and res["threshold"][2] == pytest.approx(2.05)
    assert (res["labels"] == 1).sum() == 1  # hottest
    assert (res["labels"] == 2).sum() == 512
    res = threshold_lesions(img, spacing=SPACING, method="percent_max", threshold=30, voi=voi)
    assert (res["labels"] == 1).sum() == 1000
    with pytest.raises(ValueError, match="voi"):
        threshold_lesions(img, method="percent_max")


def test_percist_and_liver_thresholds():
    rng = np.random.default_rng(1)
    img = _phantom(rng)
    liver = sphere_mask(SHAPE, SPACING, (38, 14, 12), 24)
    stats = reference_stats(img, liver)
    res = threshold_lesions(img, spacing=SPACING, method="percist", liver=liver, min_volume_ml=0.5)
    assert res["threshold"] == pytest.approx(percist_threshold(stats["mean"], stats["sd"]))
    assert res["threshold"] == pytest.approx(1.5 * 2 + 2 * 0.05, abs=0.03)
    assert res["labels"].max() == 2  # liver itself (2.0) stays below 3.1
    res = threshold_lesions(img, spacing=SPACING, method="liver", threshold=3.0, liver=liver)
    assert res["threshold"] == pytest.approx(3 * stats["mean"])
    with pytest.raises(ValueError, match="liver"):
        threshold_lesions(img, method="percist")


def _save(img, path, **side):
    return save_nifti(img, path, geometry=ImageGeometry(SPACING), sidecar={"Units": "g/mL", **side})


def test_segment_lesions_files(tmp_path):
    pet = _save(_phantom(), tmp_path / "sub-01_trc-FDG_desc-SUL_pet.nii.gz", SUVNormalization="SUL")
    res = segment_lesions(pet, tmp_path / "out", method="fixed", threshold=4.0)
    assert res["path"].name == "sub-01_trc-FDG_desc-lesions_dseg.nii.gz"
    assert res["table_path"].name == "sub-01_trc-FDG_desc-lesions_lesions.tsv"
    assert res["qc_png"].exists()
    side = json.loads(res["table_path"].with_suffix(".json").read_text())
    assert side["SUVNormalization"] == "SUL" and side["Summary"]["n_lesions"] == 2
    t = pd.read_csv(res["table_path"], sep="\t")
    assert t["volume_ml"].tolist() == pytest.approx([8.0, 4.096])
    again = lesion_table(pet, res["path"])
    assert again["summary"]["total_volume_ml"] == pytest.approx(12.096)
    liver = segment_lesions(pet, None, method="percist", liver="38,14,12")
    assert liver["liver"]["mean"] == pytest.approx(2.0) and liver["summary"]["n_lesions"] == 2


# ── PERCIST ─────────────────────────────────────────────────────────────────


def _scan(peak, liver_mean=2.0, liver_sd=0.2):
    thr = percist_threshold(liver_mean, liver_sd)
    return {"peak": peak, "liver_mean": liver_mean, "liver_sd": liver_sd, "threshold": thr,
            "measurable": peak >= thr}  # fmt: skip


@pytest.mark.parametrize(
    "base, follow, kwargs, category",
    [
        (8.0, 1.8, {}, "CMR"),
        (8.0, 5.0, {}, "PMR"),  # -37.5 %, -3.0
        (8.0, 6.0, {}, "SMD"),  # -25 %
        (8.0, 11.0, {}, "PMD"),  # +37.5 %, +3.0
        (3.6, 4.6, {}, "SMD"),  # +28 %: not 30 %
        (2.5, 2.4, {}, "NE"),  # baseline below 3.4
        (8.0, 5.0, {"new_lesions": True}, "PMD"),
    ],
)
def test_percist_categories(base, follow, kwargs, category):
    assert percist_response(_scan(base), _scan(follow), **kwargs)["category"] == category


def test_percist_absolute_change_rule():
    # -35 % but only -0.7 SUL: not PMR.
    b, f = _scan(2.0, liver_mean=1.0, liver_sd=0.1), _scan(1.3, liver_mean=1.0, liver_sd=0.1)
    out = percist_response(b, f)
    assert out["percent_change"] < -30 and out["category"] == "SMD"


def test_percist_liver_check():
    out = percist_response(_scan(8.0), _scan(5.0, liver_mean=2.5))
    assert not out["checks"]["liver_stable"] and out["warnings"]


def test_percist_scan_target_fallback():
    img = np.ones(SHAPE)
    liver = np.zeros(SHAPE, bool)
    liver[30:46, 4:24, 4:20] = True
    img[liver] = 2.0
    scan = percist_scan(img, liver, spacing=SPACING)
    assert scan["n_lesions"] == 0 and np.isnan(scan["peak"]) and not scan["measurable"]
    target = np.zeros(SHAPE, bool)
    target[5:15, 5:15, 5:15] = True
    assert percist_scan(img, liver, spacing=SPACING, target=target)["peak"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="target"):
        percist_response(_scan(8.0), percist_scan(img, liver, spacing=SPACING))


def test_percist_files(tmp_path):
    base = _phantom()
    follow = base.copy()
    follow[follow == 8.0] = 4.0  # lesion A halves: hottest is now B (5.0)
    side = {"SUVNormalization": "SUL", "InjectionStart": 0, "ScanStart": 3600}
    b = _save(base, tmp_path / "sub-01_ses-1_trc-FDG_pet.nii.gz", **side)
    f = _save(follow, tmp_path / "sub-01_ses-2_trc-FDG_pet.nii.gz", **{**side, "ScanStart": 5400})
    res = percist(b, f, tmp_path / "out", baseline_liver="38,14,12", followup_liver="38,14,12")
    r = res["response"]
    assert res["baseline"]["peak"] == pytest.approx(8.0) and res["followup"][
        "peak"
    ] == pytest.approx(5.0)
    assert r["category"] == "PMR" and r["percent_change"] == pytest.approx(-37.5)
    assert r["checks"]["uptake_time_consistent"] is False  # 60 vs 90 min
    saved = json.loads(res["path"].read_text())
    assert res["path"].name == "sub-01_ses-2_trc-FDG_percist.json"
    assert saved["Response"]["category"] == "PMR" and "lesions" not in saved["Baseline"]


# ── Deauville ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "value, score",
    [(None, 1), (1.0, 2), (1.5, 2), (2.0, 3), (2.5, 3), (4.0, 4), (5.0, 4), (5.1, 5)],
)
def test_deauville_score(value, score):
    assert deauville_score(value, mediastinum=1.5, liver=2.5, factor=2.0) == score


def test_deauville_score_options():
    assert deauville_score(0.8, 1.5, 2.5, background=1.0) == 1
    assert deauville_score(0.5, 1.5, 2.5, new_lesions=True) == 5
    with pytest.raises(ValueError):
        deauville_score(1.0, 1.5, 2.5, factor=1.0)


def test_deauville_files(tmp_path):
    img = _phantom()
    img[20:26, 20:26, 30:36] = 1.5  # mediastinum
    pet = _save(img, tmp_path / "sub-01_trc-FDG_desc-SUVbw_pet.nii.gz", SUVNormalization="SUVbw")
    lab = np.zeros(SHAPE, np.int32)
    lab[img == 8.0], lab[img == 5.0] = 1, 2
    lesions = save_nifti(
        lab, tmp_path / "lesions.nii.gz", geometry=ImageGeometry(SPACING), dtype=np.int32
    )
    res = deauville(pet, tmp_path / "out", lesions=lesions, mediastinum="22,22,32", liver="38,14,12",
                    mediastinum_diameter_mm=6)  # fmt: skip
    assert res["mediastinum"]["mean"] == pytest.approx(1.5) and res["liver"][
        "mean"
    ] == pytest.approx(2.0)
    assert res["table"]["score"].tolist() == [5, 5]  # 8 and 5 > 2 x 2.0
    assert res["score"] == 5
    assert res["table"]["qPET"].tolist() == pytest.approx([4.0, 2.5])
    side = json.loads(res["path"].with_suffix(".json").read_text())
    assert side["Score"] == 5 and side["ReferenceStatistic"] == "mean"
    loose = deauville(pet, lesions=lesions, mediastinum="22,22,32", liver="38,14,12",
                      mediastinum_diameter_mm=6, factor=3.0)  # fmt: skip
    assert loose["table"]["score"].tolist() == [5, 4]
    none = deauville(pet, lesions=np.zeros(SHAPE, np.int32), mediastinum="22,22,32", liver="38,14,12",
                     mediastinum_diameter_mm=6)  # fmt: skip
    assert none["score"] == 1


# ── CLI ─────────────────────────────────────────────────────────────────────


def test_cli_oncology(tmp_path, capsys):
    from pet_suite.__main__ import main

    img = _phantom()
    img[20:26, 20:26, 30:36] = 1.5
    pet = _save(img, tmp_path / "sub-01_ses-1_trc-FDG_pet.nii.gz", SUVNormalization="SUL")
    follow = img.copy()
    follow[follow == 8.0] = 4.0
    f = _save(follow, tmp_path / "sub-01_ses-2_trc-FDG_pet.nii.gz", SUVNormalization="SUL")
    out = tmp_path / "cli"
    main(["lesions", str(pet), "--threshold", "4", "--min-volume-ml", "0.5", "--outdir", str(out)])
    dseg = out / "sub-01_ses-1_trc-FDG_desc-lesions_dseg.nii.gz"
    assert dseg.exists()
    main(["percist", str(pet), str(f), "--baseline-liver", "38,14,12", "--followup-liver",
          "38,14,12", "--outdir", str(out)])  # fmt: skip
    assert "PERCIST: PMR" in capsys.readouterr().out
    main(["deauville", str(pet), "--lesions", str(dseg), "--mediastinum", "22,22,32",
          "--mediastinum-diameter-mm", "6", "--liver", "38,14,12", "--outdir", str(out)])  # fmt: skip
    assert "Deauville score 5" in capsys.readouterr().out
