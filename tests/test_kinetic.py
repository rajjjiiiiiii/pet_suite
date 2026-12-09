"""
Tests for kinetic modelling (phase 5).

TACs are simulated with the same frame-averaged models the fits use, from a
Feng-type plasma input, so noise-free fits must recover the parameters:
nonlinear fits exactly, linear (graphical) methods within their known
discretisation error (frame-midpoint integrals), basis-function SRTM within
its grid spacing.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.io.blood import image_derived_input, read_blood
from pet_suite.quant.kinetic import graphical as G
from pet_suite.quant.kinetic import reference as R
from pet_suite.quant.kinetic.compartment import fit_compartment, predict
from pet_suite.quant.kinetic.fit import fit_one, kinetic_table, parametric_maps
from pet_suite.quant.kinetic.models import (
    FrameTimes,
    InputFunction,
    conv_exp,
    cumulative_integral,
    feng_input,
    frame_average,
    srtm_tissue,
)
from pet_suite.quant.kinetic.tac import read_tacs, regional_tacs

DUR = [10] * 6 + [30] * 4 + [60] * 4 + [120] * 5 + [300] * 16  # 90 min
STARTS = np.cumsum([0, *DUR[:-1]]).astype(float)
FRAMES = FrameTimes.from_seconds(STARTS, DUR)
T_BLOOD = np.r_[np.arange(0, 3, 1 / 12), np.arange(3, 10, 0.5), np.arange(10, 95, 5)]
BLOOD = InputFunction(T_BLOOD, feng_input(T_BLOOD, 0.3), 1.1 * feng_input(T_BLOOD, 0.3))

REF = (0.3, 0.15)  # 1TC reference: VT 2
TARGETS = {"low": (0.33, 0.33 / 4), "high": (0.3, 0.05)}  # VT 4 and 6: BPND 1 and 2


def _tac(model, params, vB=0.0):
    return predict(model, params, FRAMES, BLOOD, vB)


# ── building blocks ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("a", [0.0, 0.05, 2.0, 30.0])
def test_conv_exp_is_exact_for_piecewise_linear_input(a):
    dt = 0.1
    t = np.arange(0, 50, dt)
    ones = conv_exp(np.ones_like(t), a, dt)
    ramp = conv_exp(t, a, dt)
    expect_ones = t if a == 0 else -np.expm1(-a * t) / a
    expect_ramp = t * t / 2 if a == 0 else t / a + np.expm1(-a * t) / a**2
    assert np.allclose(ones, expect_ones, rtol=1e-10, atol=1e-12)
    assert np.allclose(ramp, expect_ramp, rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError):
        conv_exp(t, -1.0, dt)


def test_frame_average_and_integrals():
    fine = FRAMES.grid * 2.0  # linear signal: frame average = value at mid-time
    assert np.allclose(frame_average(fine, FRAMES), 2.0 * FRAMES.mid)
    assert np.allclose(cumulative_integral(np.ones(3), np.array([1.0, 2.0, 4.0])), [0.5, 1.5, 3.5])


def test_input_and_frame_validation():
    with pytest.raises(ValueError, match="increase"):
        InputFunction([0, 2, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="overlap"):
        FrameTimes.from_seconds([0, 30], [60, 60])
    inp = InputFunction([1.0, 2.0], [10.0, 20.0])
    assert inp.on_grid(np.array([0.0, 0.5, 3.0])).tolist() == [0.0, 5.0, 20.0]


# ── compartment models ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "model, params, key, value",
    [
        ("1tc", (0.3, 0.15), "VT", 2.0),
        ("2tc", (0.25, 0.2, 0.08, 0.04), "VT", 3.75),
        ("2tci", (0.1, 0.15, 0.05), "Ki", 0.025),
    ],
)
def test_compartment_fits_recover_parameters(model, params, key, value):
    fit = fit_compartment(_tac(model, params, 0.05), FRAMES, BLOOD, model)
    assert fit["success"]
    rates = [fit["params"][n] for n in ("K1", "k2", "k3", "k4")[: len(params)]]
    assert np.allclose(rates, params, rtol=1e-4)
    assert fit["params"]["vB"] == pytest.approx(0.05, rel=1e-4)
    assert fit["derived"][key] == pytest.approx(value, rel=1e-4)


def test_2tc_vt_is_nan_when_k4_vanishes():
    from pet_suite.quant.kinetic.compartment import derived

    out = derived("2tc", {"K1": 0.3, "k2": 0.05, "k3": 1e-9, "k4": 1e-9})
    assert out["VND"] == pytest.approx(6.0) and np.isnan(out["VT"]) and np.isnan(out["BPND"])


def test_compartment_fixed_vb_and_noise():
    rng = np.random.default_rng(0)
    y = _tac("1tc", REF) * (1 + rng.normal(0, 0.02, FRAMES.start.size))
    fit = fit_compartment(y, FRAMES, BLOOD, "1tc", fit_vb=False)
    assert fit["params"]["vB"] == 0.0 and "vB" not in fit["se"]
    assert fit["derived"]["VT"] == pytest.approx(2.0, rel=0.03)
    assert fit["se"]["K1"] > 0
    with pytest.raises(ValueError, match="frames"):
        fit_compartment(y[:-1], FRAMES, BLOOD)
    with pytest.raises(ValueError, match="model"):
        fit_compartment(y, FRAMES, BLOOD, "3tc")


# ── graphical methods ───────────────────────────────────────────────────────


def _targets():
    return np.stack([_tac("1tc", p) for p in TARGETS.values()])


def test_patlak_logan_ma1():
    irr = _tac("2tci", (0.1, 0.15, 0.05))
    assert G.patlak(irr, FRAMES, BLOOD, t_star=20)["Ki"] == pytest.approx(0.025, rel=0.01)
    vt = G.logan(_targets(), FRAMES, BLOOD, t_star=30)["VT"]
    assert np.allclose(vt, [4.0, 6.0], rtol=0.01)
    vt = G.ma1(_targets(), FRAMES, BLOOD, t_star=30)["VT"]
    assert np.allclose(vt, [4.0, 6.0], rtol=0.01)
    with pytest.raises(ValueError, match="t_star"):
        G.logan(_targets(), FRAMES, BLOOD, t_star=1000)


def test_reference_linear_methods():
    ref = _tac("1tc", REF)
    tg = _targets()
    assert np.allclose(G.logan_reference(tg, FRAMES, ref, t_star=30, k2_ref=0.15)["BPND"],
                       [1.0, 2.0], rtol=0.01)  # fmt: skip
    m = G.mrtm(tg, FRAMES, ref)
    assert np.allclose(m["BPND"], [1.0, 2.0], rtol=0.01)
    assert np.allclose(m["k2_ref"], 0.15, rtol=0.02)  # k2' = k2 / R1 of the reference
    assert np.allclose(G.mrtm2(tg, FRAMES, ref, k2_ref=0.15)["BPND"], [1.0, 2.0], rtol=0.01)
    with pytest.raises(ValueError, match="k2_ref"):
        G.mrtm2(tg, FRAMES, ref, k2_ref=0)


def test_regress_handles_empty_curves():
    tg = np.vstack([_targets(), np.zeros(FRAMES.start.size)])
    vt = G.logan(tg, FRAMES, BLOOD, t_star=30)["VT"]
    assert np.isfinite(vt[:2]).all() and np.isnan(vt[2])


# ── SRTM ────────────────────────────────────────────────────────────────────


def test_srtm_nonlinear_and_basis():
    ref = _tac("1tc", REF)
    cr_fine = np.interp(FRAMES.grid, np.r_[0, FRAMES.mid], np.r_[0, ref])
    # A target simulated with SRTM itself is recovered exactly.
    y = frame_average(srtm_tissue(cr_fine, FRAMES.dt, 1.2, 0.2, 1.5), FRAMES)
    fit = R.srtm(y, FRAMES, ref)
    assert [fit["params"][k] for k in ("R1", "k2", "BPND")] == pytest.approx(
        [1.2, 0.2, 1.5], rel=1e-4
    )
    assert fit["k2_ref"] == pytest.approx(0.2 / 1.2, rel=1e-4)
    bf = R.srtm_basis(y, FRAMES, ref, n_basis=200)
    assert float(bf["BPND"]) == pytest.approx(1.5, rel=0.02)
    assert not bf["at_bound"]
    # 1TC targets (compartment-simulated) give the true BPND.
    tg = _targets()
    assert np.allclose(R.srtm_basis(tg, FRAMES, ref)["BPND"], [1.0, 2.0], rtol=0.02)
    s2 = R.srtm2_basis(tg, FRAMES, ref, k2_ref=0.15)
    assert np.allclose(s2["BPND"], [1.0, 2.0], rtol=0.02)


def test_srtm_basis_flags_grid_bound():
    ref = _tac("1tc", REF)
    bf = R.srtm_basis(_targets(), FRAMES, ref, k2a_range=(0.1, 0.6))  # true k2a ≈ 0.04, 0.017
    assert bf["at_bound"].all()


# ── files: blood, TACs, tables, maps ────────────────────────────────────────


def _write_blood(tmp_path, plasma_column=True):
    """Autosampler (plasma, whole blood; kBq/mL) plus manual parent-fraction samples."""
    plasma = feng_input(T_BLOOD, 0.3)
    auto = {"time": T_BLOOD * 60, "whole_blood_radioactivity": 1.1 * plasma / 1000}
    if plasma_column:
        auto["plasma_radioactivity"] = plasma / 1000 / 0.9  # total plasma; parent 90 %
    manual = {"time": [60.0, 300.0, 900.0, 1800.0, 3600.0, 5400.0],
              "metabolite_parent_fraction": [0.9] * 6}  # fmt: skip
    paths = []
    for name, cols in [("autosampler", auto), ("manual", manual)]:
        p = tmp_path / f"sub-01_recording-{name}_blood.tsv"
        pd.DataFrame(cols).to_csv(p, sep="\t", index=False)
        side = {c: {"Units": "s" if c == "time" else "kBq/mL"} for c in cols}
        side.pop("metabolite_parent_fraction", None)
        p.with_suffix(".json").write_text(json.dumps(side))
        paths.append(p)
    return paths


def test_read_blood_combines_recordings(tmp_path):
    paths = _write_blood(tmp_path)
    out = read_blood(paths)
    inp = out["input"]
    assert out["parent_corrected"]
    # Plasma: kBq/mL -> Bq/mL, times s -> min, parent fraction applied.
    expect = np.interp(30.0, T_BLOOD, feng_input(T_BLOOD, 0.3))
    assert np.interp(30.0, inp.time, inp.plasma) == pytest.approx(expect, rel=1e-6)
    assert np.allclose(
        inp.whole_blood, 1.1 * np.interp(inp.time, T_BLOOD, feng_input(T_BLOOD, 0.3))
    )
    raw = read_blood(paths, parent_fraction=False)["input"]
    assert np.interp(30.0, raw.time, raw.plasma) == pytest.approx(expect / 0.9, rel=1e-6)
    paths[0].with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="units"):
        read_blood(paths)
    assert read_blood(paths, plasma_units="kBq/mL")["input"].plasma.max() > 0


def test_read_blood_needs_plasma(tmp_path):
    with pytest.raises(ValueError, match="no plasma"):
        read_blood(_write_blood(tmp_path, plasma_column=False))


GEOM = ImageGeometry((4.0, 4.0, 4.0))
SHAPE = (6, 6, 4)


@pytest.fixture
def dynamic(tmp_path):
    """Dynamic image: reference slab (label 1), two targets (2, 3), a vessel (4)."""
    lab = np.zeros(SHAPE, np.int32)
    lab[:, :2], lab[:, 2:4], lab[:, 4:] = 1, 2, 3
    lab[0, 0, 0] = 4
    curves = {1: _tac("1tc", REF), 2: _tac("1tc", TARGETS["low"]), 3: _tac("1tc", TARGETS["high"]),
              4: frame_average(BLOOD.on_grid(FRAMES.grid), FRAMES)}  # fmt: skip
    data = np.zeros((*SHAPE, FRAMES.start.size))
    for k, c in curves.items():
        data[lab == k] = c
    pet = save_nifti(
        data, tmp_path / "sub-01_trc-X_pet.nii.gz", geometry=GEOM,
        sidecar={"Units": "Bq/mL", "ImageDecayCorrected": True, "TracerName": "X",
                 "FrameTimesStart": STARTS.tolist(), "FrameDuration": DUR},
    )  # fmt: skip
    labels = save_nifti(lab, tmp_path / "sub-01_dseg.nii.gz", geometry=GEOM, dtype=np.int32)
    lut = tmp_path / "lut.tsv"
    lut.write_text("index\tname\n1\tref\n2\tlow\n3\thigh\n4\tvessel\n")
    blood = InputFunction(T_BLOOD, feng_input(T_BLOOD, 0.3))
    return {"pet": pet, "labels": labels, "lut": lut, "lab": lab, "blood": blood, "dir": tmp_path}


def test_tacs_table_roundtrip(dynamic):
    out = regional_tacs(dynamic["pet"], dynamic["labels"], dynamic["dir"] / "k",
                        label_table=dynamic["lut"])  # fmt: skip
    assert out["path"].name == "sub-01_trc-X_tacs.tsv"
    assert list(out["table"].columns) == [
        "frame_start",
        "frame_duration",
        "ref",
        "low",
        "high",
        "vessel",
    ]
    back = read_tacs(out["path"])
    assert np.allclose(back["frames"].mid, FRAMES.mid)
    assert np.allclose(back["tacs"]["low"], _tac("1tc", TARGETS["low"]), rtol=1e-5)
    assert back["meta"]["Units"] == "Bq/mL" and back["meta"]["ImageDecayCorrected"] is True


def test_kinetic_table_methods(dynamic):
    tacs = regional_tacs(dynamic["pet"], dynamic["labels"], dynamic["dir"] / "k",
                         label_table=dynamic["lut"])["path"]  # fmt: skip
    one = kinetic_table(tacs, "1tc", dynamic["dir"] / "k", blood=dynamic["blood"],
                        regions=["low", "high"], fit_vb=False)  # fmt: skip
    vt = one["table"].set_index("region")["VT"]
    assert vt["low"] == pytest.approx(4.0, rel=1e-3) and vt["high"] == pytest.approx(6.0, rel=1e-3)
    assert one["path"].name == "sub-01_trc-X_desc-1tc_kinetics.tsv"
    assert json.loads(one["path"].with_suffix(".json").read_text())["TimeUnits"] == "min"
    srtm = kinetic_table(tacs, "srtm", reference_region="ref", regions=["low", "high"])
    bp = srtm["table"].set_index("region")["BPND"]
    assert bp.tolist() == pytest.approx([1.0, 2.0], rel=0.02)
    with pytest.raises(ValueError, match="reference region"):
        kinetic_table(tacs, "srtm", reference_region="nope")
    with pytest.raises(ValueError, match="plasma input"):
        kinetic_table(tacs, "logan", t_star=30)
    with pytest.raises(ValueError, match="t_star"):
        kinetic_table(tacs, "logan", blood=dynamic["blood"])


def test_kinetic_table_refuses_uncorrected_or_suv(dynamic, tmp_path):
    tacs = regional_tacs(dynamic["pet"], dynamic["labels"], tmp_path / "k")["path"]
    meta = json.loads(tacs.with_suffix(".json").read_text())
    meta["Units"] = "g/mL"
    tacs.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="not an activity concentration"):
        kinetic_table(tacs, "1tc", blood=dynamic["blood"])
    assert len(kinetic_table(tacs, "mrtm", reference_region="1")["table"]) == 3  # no units needed
    meta["ImageDecayCorrected"] = False
    tacs.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="decay corrected"):
        kinetic_table(tacs, "mrtm", reference_region="1")


def test_parametric_maps(dynamic):
    lab = dynamic["lab"]
    ref_mask = save_nifti((lab == 1).astype(np.uint8), dynamic["dir"] / "ref.nii.gz", geometry=GEOM)
    out = parametric_maps(
        dynamic["pet"], "logan", dynamic["dir"] / "maps", blood=dynamic["blood"], t_star=30
    )
    vt = out["maps"]["VT"]
    assert np.allclose(vt[lab == 2], 4.0, rtol=0.01) and np.allclose(vt[lab == 3], 6.0, rtol=0.01)
    assert out["paths"]["VT"].name == "sub-01_trc-X_desc-LoganVT_pet.nii.gz"
    srtm = parametric_maps(dynamic["pet"], "srtm", dynamic["dir"] / "maps", reference_mask=ref_mask)
    assert np.allclose(srtm["maps"]["BPND"][lab == 3], 2.0, rtol=0.02)
    assert np.allclose(srtm["maps"]["BPND"][lab == 1], 0.0, atol=0.02)
    assert set(srtm["paths"]) == {"BPND", "R1", "k2"}
    with pytest.raises(ValueError, match="regional only"):
        parametric_maps(dynamic["pet"], "2tc", blood=dynamic["blood"])


def test_image_derived_input(dynamic):
    vessel = save_nifti(
        (dynamic["lab"] == 4).astype(np.uint8), dynamic["dir"] / "v.nii.gz", geometry=GEOM
    )
    idif = image_derived_input(dynamic["pet"], vessel)
    assert idif["n_voxels"] == 1
    assert np.allclose(idif["input"].time, FRAMES.mid)
    # Logan with the image-derived input is close to the plasma-input value.
    vt = G.logan(_targets(), FRAMES, idif["input"], t_star=30)["VT"]
    assert np.allclose(vt, [4.0, 6.0], rtol=0.05)


def test_fit_one_dispatch():
    out = fit_one(_tac("1tc", TARGETS["high"]), FRAMES, "ma1", blood=BLOOD, t_star=30)
    assert set(out) == {"VT"} and out["VT"] == pytest.approx(6.0, rel=0.01)


# ── CLI ─────────────────────────────────────────────────────────────────────


def test_cli_kinetic(dynamic, tmp_path):
    from pet_suite.__main__ import main

    out = tmp_path / "cli"
    main(["tacs", str(dynamic["pet"]), str(dynamic["labels"]), "--label-table",
          str(dynamic["lut"]), "--outdir", str(out)])  # fmt: skip
    tacs = out / "sub-01_trc-X_tacs.tsv"
    main(["kinetic", str(tacs), "--method", "mrtm", "--reference", "ref", "--outdir", str(out)])
    assert (out / "sub-01_trc-X_desc-mrtm_kinetics.tsv").exists()
    blood = _write_blood(tmp_path)
    main(["kinetic", str(tacs), "--method", "logan", "--t-star", "30", "--regions", "low",
          "--blood", *map(str, blood), "--outdir", str(out)])  # fmt: skip
    table = pd.read_csv(out / "sub-01_trc-X_desc-logan_kinetics.tsv", sep="\t")
    assert table["VT"].iloc[0] == pytest.approx(4.0, rel=0.01)
    main(["parametric", str(dynamic["pet"]), "--method", "ma1", "--t-star", "30",
          "--blood", *map(str, blood), "--outdir", str(out)])  # fmt: skip
    assert (out / "sub-01_trc-X_desc-MA1VT_pet.nii.gz").exists()
