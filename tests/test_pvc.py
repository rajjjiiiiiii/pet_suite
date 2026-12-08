"""
Tests for partial-volume correction (phase 4).

The phantom is piecewise constant on a FreeSurfer-style label image and is
blurred with exactly the PSF the corrections assume, so GTM, RBV and
Müller-Gärtner (with uniform grey matter) must recover the true values to
numerical precision; iterative Yang must converge towards them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.pvc.gtm import blur, gtm, gtm_matrix, psf_fwhm
from pet_suite.pvc.voxelwise import _ids, iterative_yang, muller_gartner, rbv

SHAPE = (40, 44, 32)
GEOM = ImageGeometry((2.0, 2.0, 2.0), (-40.0, -44.0, -32.0))
FWHM = 6.0
TRUE = {0: 2.0, 2: 6.0, 41: 6.0, 3: 10.0, 42: 10.0, 8: 4.0, 47: 4.0, 17: 14.0}


def _labels() -> np.ndarray:
    g = np.indices(SHAPE).astype(float)
    c = np.array(SHAPE)[:, None, None, None] / 2
    r = (((g - c) * 2.0 / np.array([34, 38, 26])[:, None, None, None]) ** 2).sum(0)
    left = g[0] < c[0]
    lab = np.zeros(SHAPE, np.int32)
    lab[r < 1] = np.where(left, 3, 42)[r < 1]  # cortex shell
    lab[r < 0.6] = np.where(left, 2, 41)[r < 0.6]  # white matter
    cereb = (r < 1) & (g[1] > c[1] + 8) & (g[2] < c[2] - 2)
    lab[cereb] = np.where(left, 8, 47)[cereb]
    lab[14:18, 20:24, 14:17] = 17  # small "hippocampus" (48 voxels)
    return lab


LABELS = _labels()
TRUTH = np.vectorize(TRUE.get)(LABELS).astype(float)
IMAGE = blur(TRUTH, np.repeat(FWHM, 3), GEOM.spacing)


@pytest.fixture
def phantom(tmp_path):
    labels = save_nifti(LABELS, tmp_path / "sub-01_dseg.nii.gz", geometry=GEOM, dtype=np.int32)
    pet = save_nifti(
        IMAGE,
        tmp_path / "sub-01_trc-FDG_pet.nii.gz",
        geometry=GEOM,
        sidecar={"Units": "Bq/mL", "TracerName": "FDG"},
    )
    lut = tmp_path / "lut.txt"
    lut.write_text("3 Left-Cerebral-Cortex 0 0 0 0\n17 Left-Hippocampus 0 0 0 0\n")
    return {"labels": labels, "pet": pet, "lut": lut, "dir": tmp_path}


# ── PSF and the matrix ─────────────────────────────────────────────────────


def test_psf_fwhm_from_argument_or_sidecar(tmp_path):
    assert psf_fwhm(None, 5.0).tolist() == [5.0, 5.0, 5.0]
    assert psf_fwhm(None, (4, 4, 6)).tolist() == [4.0, 4.0, 6.0]
    img = save_nifti(IMAGE, tmp_path / "a_pet.nii.gz", geometry=GEOM,
                     sidecar={"EffectiveResolutionFWHM_mm": [8.0, 8.0, 8.0]})  # fmt: skip
    assert psf_fwhm(img, None).tolist() == [8.0, 8.0, 8.0]
    bare = save_nifti(IMAGE, tmp_path / "b_pet.nii.gz", geometry=GEOM)
    with pytest.raises(ValueError, match="fwhm_mm"):
        psf_fwhm(bare, None)
    with pytest.raises(ValueError, match="positive"):
        psf_fwhm(None, 0.0)


def test_gtm_matrix_rows_sum_to_one():
    """Spread functions of a partition sum to 1 inside the image (edges aside)."""
    res = gtm_matrix(LABELS, np.repeat(FWHM, 3), GEOM.spacing)
    assert res["ids"].tolist() == sorted(TRUE)
    rows = res["matrix"].sum(1)
    assert np.allclose(rows[1:], 1.0, atol=1e-3)  # brain regions are (nearly) clear of the edge
    assert 0.8 < rows[0] <= 1.0  # background touches the edge: mass leaves the image
    assert np.all(np.diag(res["matrix"]) < 1)


def test_named_tissues():
    present = np.array([0, 2, 3, 42, 1001, 2035, 3000])
    assert _ids("cortex", present) == (3, 42, 1001, 2035)
    assert _ids("cerebral_white", present) == (2, 41)
    assert _ids(17, present) == (17,)
    with pytest.raises(ValueError, match="unknown tissue"):
        _ids("thalamus", present)


# ── GTM ─────────────────────────────────────────────────────────────────────


def test_gtm_recovers_true_regional_values(phantom):
    out = gtm(phantom["pet"], phantom["labels"], phantom["dir"] / "pvc", fwhm_mm=FWHM,
              label_table=phantom["lut"])  # fmt: skip
    t = out["table"].set_index("label")
    for label, value in TRUE.items():
        assert t.loc[label, "corrected"] == pytest.approx(value, rel=1e-6)
    # Partial-volume loss is real before correction, worst for the small region.
    assert t.loc[17, "recovery"] < 0.8
    assert t.loc[17, "observed"] < TRUE[17]
    assert t.loc[3, "region"] == "Left-Cerebral-Cortex" and t.loc[0, "region"] == "background"
    assert out["condition"] > 1

    assert out["path"].name == "sub-01_trc-FDG_desc-GTM_regions.tsv"
    meta = json.loads(out["path"].with_suffix(".json").read_text())
    assert meta["Units"] == "Bq/mL" and meta["PSF_FWHM_mm"] == [FWHM] * 3
    assert meta["Provenance"]["Step"] == "pvc.gtm.gtm"


def test_gtm_without_background_is_biased(phantom):
    """Unlabelled activity spills into neighbours: leaving it out biases them."""
    t = gtm(phantom["pet"], phantom["labels"], fwhm_mm=FWHM, include_background=False)["table"]
    cortex = t.set_index("label").loc[3, "corrected"]
    assert 0 not in t["label"].tolist()
    assert abs(cortex - TRUE[3]) > 0.1


def test_gtm_wrong_psf_misestimates(phantom):
    small = gtm(phantom["pet"], phantom["labels"], fwhm_mm=4.0)["table"].set_index("label")
    large = gtm(phantom["pet"], phantom["labels"], fwhm_mm=8.0)["table"].set_index("label")
    assert small.loc[17, "corrected"] < TRUE[17] < large.loc[17, "corrected"]


def test_pvc_input_checks(phantom, tmp_path):
    dyn = save_nifti(np.stack([IMAGE, IMAGE], -1), tmp_path / "d_pet.nii.gz", geometry=GEOM)
    with pytest.raises(ValueError, match="3-D"):
        gtm(dyn, phantom["labels"], fwhm_mm=FWHM)
    nan = IMAGE.copy()
    nan[0, 0, 0] = np.nan
    bad = save_nifti(nan, tmp_path / "n_pet.nii.gz", geometry=GEOM)
    with pytest.raises(ValueError, match="non-finite"):
        rbv(bad, phantom["labels"], fwhm_mm=FWHM)
    shifted = save_nifti(IMAGE, tmp_path / "s_pet.nii.gz",
                         geometry=ImageGeometry((2.0,) * 3, (0.0, 0.0, 0.0)))  # fmt: skip
    with pytest.raises(ValueError, match="not on the PET grid"):
        gtm(shifted, phantom["labels"], fwhm_mm=FWHM)


# ── voxel-wise ──────────────────────────────────────────────────────────────


def test_rbv_restores_the_piecewise_constant_image(phantom):
    out = rbv(phantom["pet"], phantom["labels"], phantom["dir"] / "pvc", fwhm_mm=FWHM)
    assert np.allclose(out["image"], TRUTH, rtol=1e-5, atol=1e-6)
    assert out["gtm"][17] == pytest.approx(14.0, rel=1e-6)
    assert out["path"].name == "sub-01_trc-FDG_desc-RBV_pet.nii.gz"
    meta = json.loads(out["path"].with_name("sub-01_trc-FDG_desc-RBV_pet.json").read_text())
    assert meta["TracerName"] == "FDG" and meta["PartialVolumeCorrection"].startswith("RBV")


def test_rbv_keeps_within_region_detail(phantom, tmp_path):
    """A hot spot inside white matter survives RBV (scaled, not flattened)."""
    truth = TRUTH.copy()
    truth[18:21, 20:23, 20:23] = 9.0  # inside WM (label 2), not in the label image
    img = save_nifti(blur(truth, np.repeat(FWHM, 3), GEOM.spacing), tmp_path / "h_pet.nii.gz",
                     geometry=GEOM)  # fmt: skip
    out = rbv(img, phantom["labels"], fwhm_mm=FWHM)["image"]
    wm = LABELS == 2
    assert out[19, 21, 21] > np.median(out[wm]) + 1.0


def test_muller_gartner_uniform_grey_matter(phantom):
    out = muller_gartner(phantom["pet"], phantom["labels"], phantom["dir"] / "pvc", fwhm_mm=FWHM)
    img = out["image"]
    gm = np.isin(LABELS, (3, 42))
    assert out["gm_labels"] == (3, 42)
    assert np.isnan(img[~gm]).all()
    corrected = img[np.isfinite(img)]
    assert corrected.size > 0.8 * gm.sum()
    assert np.allclose(corrected, 10.0, rtol=1e-5)
    assert out["nongm_values"][2] == pytest.approx(6.0, rel=1e-6)
    assert out["path"].name == "sub-01_trc-FDG_desc-MG_pet.nii.gz"
    # A stricter threshold corrects fewer voxels.
    strict = muller_gartner(phantom["pet"], phantom["labels"], fwhm_mm=FWHM, min_gm=0.5)
    assert np.isfinite(strict["image"]).sum() < corrected.size
    with pytest.raises(ValueError, match="min_gm"):
        muller_gartner(phantom["pet"], phantom["labels"], fwhm_mm=FWHM, min_gm=1.5)
    with pytest.raises(ValueError, match="no grey-matter"):
        muller_gartner(phantom["pet"], phantom["labels"], fwhm_mm=FWHM, gm=[99])


def test_iterative_yang_converges(phantom):
    few = iterative_yang(phantom["pet"], phantom["labels"], fwhm_mm=FWHM, iterations=2)
    many = iterative_yang(phantom["pet"], phantom["labels"], phantom["dir"] / "pvc",
                          fwhm_mm=FWHM, iterations=40)  # fmt: skip
    err_few = abs(few["region_values"][17] - TRUE[17])
    err_many = abs(many["region_values"][17] - TRUE[17])
    assert err_many < err_few
    assert many["region_values"][3] == pytest.approx(TRUE[3], rel=0.01)
    assert many["region_values"][17] == pytest.approx(TRUE[17], rel=0.05)
    assert many["change"][-1] < many["change"][0]
    meta = json.loads(many["path"].with_name("sub-01_trc-FDG_desc-IY_pet.json").read_text())
    assert meta["Iterations"] == 40
    with pytest.raises(ValueError, match="iterations"):
        iterative_yang(phantom["pet"], phantom["labels"], fwhm_mm=FWHM, iterations=0)


def test_noise_is_amplified_but_unbiased(phantom, tmp_path):
    rng = np.random.default_rng(1)
    noisy = IMAGE + rng.normal(0, 0.3, SHAPE)
    img = save_nifti(noisy, tmp_path / "noisy_pet.nii.gz", geometry=GEOM)
    t = gtm(img, phantom["labels"], fwhm_mm=FWHM)["table"].set_index("label")
    assert t.loc[3, "corrected"] == pytest.approx(TRUE[3], rel=0.02)
    out = rbv(img, phantom["labels"], fwhm_mm=FWHM)["image"]
    # Where a region is hotter than its surroundings, RBV scales the image (and
    # its noise) up by S / B(S) > 1: noise is amplified there.
    for label in (3, 17):
        region = LABELS == label
        assert (out - TRUTH)[region].std() > (noisy - IMAGE)[region].std()


# ── CLI ─────────────────────────────────────────────────────────────────────


def test_cli_pvc(phantom, capsys):
    from pet_suite.__main__ import main

    out = phantom["dir"] / "cli"
    base = [str(phantom["pet"]), str(phantom["labels"]), "--fwhm", "6", "--outdir", str(out)]
    main(["pvc", *base, "--label-table", str(phantom["lut"])])
    assert (out / "sub-01_trc-FDG_desc-GTM_regions.tsv").exists()
    assert "Left-Hippocampus" in capsys.readouterr().out
    main(["pvc", *base, "--method", "rbv"])
    main(["pvc", *base, "--method", "mg", "--gm", "3", "42", "--min-gm", "0.2"])
    main(["pvc", *base, "--method", "iy", "--iterations", "3"])
    for desc in ("RBV", "MG", "IY"):
        assert (out / f"sub-01_trc-FDG_desc-{desc}_pet.nii.gz").exists()
    assert (out / "provenance_pvc.json").exists()
