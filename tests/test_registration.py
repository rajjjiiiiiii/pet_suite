"""
Tests for registration, motion correction and smoothing (phase 3).

A small synthetic head (nested ellipsoids, 3 mm voxels) has different
contrast in its "T1w" and "PET" versions, so coregistration has to work
through mutual information.  Known rigid transforms move it; the tests check
that registration undoes them and that transform chains go the right way.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from pet_suite.core.io import ImageGeometry, load_image, save_nifti
from pet_suite.preprocessing.motion import (
    correct_motion,
    framewise_displacement,
    rigid_parameters,
)
from pet_suite.preprocessing.smoothing import (
    FWHM_TO_SIGMA,
    gaussian_smooth,
    kernel_fwhm,
    smooth_to_resolution,
)
from pet_suite.registration.registration import (
    _ants_chain,
    apply_transforms,
    coregister,
    labels_to_pet,
    register_to_template,
    space_name,
    transform_name,
)

ants = pytest.importorskip("ants")

SHAPE = (40, 44, 36)
GEOM = ImageGeometry((3.0, 3.0, 3.0), (-60.0, -66.0, -54.0))


def _phantom_labels() -> np.ndarray:
    g = np.indices(SHAPE).astype(float)
    c = np.array(SHAPE)[:, None, None, None] / 2

    def inside(a, b, cc):
        return (((g - c) * 3.0 / np.array([a, b, cc])[:, None, None, None]) ** 2).sum(0) < 1

    lab = np.zeros(SHAPE, np.int32)
    lab[inside(50, 60, 45)] = 2
    lab[inside(40, 50, 35)] = 3
    lab[inside(15, 15, 15)] = 4
    lab[inside(50, 60, 45) & (g[1] > c[1] + 8) & (g[2] < c[2])] = 8
    return lab


LABELS = _phantom_labels()


def _by_label(values: dict[int, float], background: float) -> np.ndarray:
    out = np.full(SHAPE, background, np.float32)
    for k, v in values.items():
        out[LABELS == k] = v
    return out


T1 = gaussian_filter(_by_label({2: 900, 3: 600, 4: 300, 8: 700}, 0), 0.7)
PET = gaussian_filter(_by_label({2: 200, 3: 800, 4: 100, 8: 400}, 10), 1.5)


def _ants(arr):
    return ants.from_numpy(np.asarray(arr, np.float32), origin=GEOM.origin, spacing=GEOM.spacing)


def _euler(params):
    t = ants.create_ants_transform(
        transform_type="Euler3DTransform", dimension=3, center=(0.0, 0.0, 0.0)
    )
    t.set_parameters(list(params))
    return t


def _move(arr, params, interpolation="linear"):
    img = _ants(arr)
    return _euler(params).apply_to_image(img, reference=img, interpolation=interpolation).numpy()


def _dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


MOTION = [0.06, -0.04, 0.08, 4.0, -3.0, 5.0]  # rx, ry, rz (rad), tx, ty, tz (mm)


@pytest.fixture
def subject(tmp_path):
    """T1w + labels in T1w space, and a PET image moved by MOTION."""
    labels = save_nifti(LABELS, tmp_path / "sub-01_dseg.nii.gz", geometry=GEOM, dtype=np.int32)
    t1 = save_nifti(T1, tmp_path / "sub-01_T1w.nii.gz", geometry=GEOM)
    pet = save_nifti(
        _move(PET, MOTION),
        tmp_path / "sub-01_trc-PiB_pet.nii.gz",
        geometry=GEOM,
        sidecar={"Units": "Bq/mL", "TracerName": "PiB"},
    )
    return {"labels": labels, "t1": t1, "pet": pet, "dir": tmp_path}


# ── names ───────────────────────────────────────────────────────────────────


def test_space_and_transform_names():
    assert space_name("a/sub-01_trc-PiB_pet.nii.gz", "T1w") == "sub-01_trc-PiB_space-T1w_pet.nii.gz"
    assert (
        space_name("sub-01_space-T1w_desc-avg_pet.nii.gz", "MNI152")
        == "sub-01_space-MNI152_desc-avg_pet.nii.gz"
    )
    assert space_name("aseg.nii.gz", "pet") == "aseg_space-pet.nii.gz"
    assert (
        transform_name("sub-01_trc-PiB_desc-avg_pet.nii.gz", "pet", "T1w", ".mat")
        == "sub-01_trc-PiB_from-pet_to-T1w_mode-image_xfm.mat"
    )
    with pytest.raises(ValueError, match="alphanumeric"):
        space_name("x_pet.nii.gz", "MNI-152")


def test_chain_is_reversed_and_validated(tmp_path):
    a, b, h5 = tmp_path / "a.mat", tmp_path / "b.mat", tmp_path / "w.h5"
    for p in (a, b):
        ants.write_transform(_euler([0, 0, 0, 1, 0, 0]), str(p))
    h5.write_bytes(b"")
    assert _ants_chain([a, (b, True)]) == ([str(b), str(a)], [True, False])
    assert _ants_chain((a, True)) == ([str(a)], [True])
    with pytest.raises(ValueError, match="only linear"):
        _ants_chain([(h5, True)])
    with pytest.raises(FileNotFoundError):
        _ants_chain([tmp_path / "missing.mat"])


def test_chain_order_matches_composed_points(tmp_path):
    """A chain of non-commuting transforms lands a point where composing them says."""
    rot = _euler([0, 0, np.pi / 2, 0, 0, 0])
    shift = _euler([0, 0, 0, 12.0, 0, 0])
    ants.write_transform(rot, str(tmp_path / "rot.mat"))
    ants.write_transform(shift, str(tmp_path / "shift.mat"))
    img = np.zeros(SHAPE, np.float32)
    src = (10, 22, 18)  # voxel of a single bright point
    img[src] = 1.0
    moving = save_nifti(img, tmp_path / "point.nii.gz", geometry=GEOM)
    out = apply_transforms(
        moving, moving, [tmp_path / "rot.mat", tmp_path / "shift.mat"], interpolation="nearest"
    )
    (hit,) = np.argwhere(out["image"] > 0.5)
    # The image travels rot then shift, so a reference point q samples the
    # moving image at rot(shift(q)).
    q = np.asarray(GEOM.origin) + hit * 3.0
    p = np.asarray(rot.apply_to_point(shift.apply_to_point(tuple(q))))
    assert np.allclose(p, np.asarray(GEOM.origin) + np.array(src) * 3.0, atol=1e-3)


# ── coregistration and labels ───────────────────────────────────────────────


def test_coregister_recovers_motion_and_writes_outputs(subject):
    out = coregister(subject["pet"], subject["t1"], subject["dir"] / "reg")
    xfm = subject["dir"] / "reg" / "sub-01_trc-PiB_from-pet_to-T1w_mode-image_xfm.mat"
    assert out["transform"] == str(xfm) and xfm.exists()
    assert out["path"].name == "sub-01_trc-PiB_space-T1w_pet.nii.gz"
    meta = json.loads(out["path"].with_name("sub-01_trc-PiB_space-T1w_pet.json").read_text())
    assert meta["TracerName"] == "PiB" and meta["Transforms"] == [str(xfm)]
    assert meta["Provenance"]["Step"] == "registration.coregister"
    # Resampled PET matches the unmoved PET on the T1 grid.
    brain = LABELS > 0
    assert np.corrcoef(out["image"][brain], PET[brain])[0, 1] > 0.98
    # The PET was made by sampling through MOTION, so the fitted transform
    # (T1w points -> PET points) is its inverse: MOTION after it is identity.
    motion = _euler(MOTION)
    fitted = ants.read_transform(str(xfm))
    for corner in [(-40.0, -40.0, -30.0), (40.0, 30.0, 20.0), (0.0, 0.0, 0.0)]:
        back = np.asarray(motion.apply_to_point(fitted.apply_to_point(corner)))
        assert np.linalg.norm(back - corner) < 2.0  # mm, two-thirds of a voxel, 50-60 mm out


def test_coregister_rejects_4d(subject):
    dyn = save_nifti(np.stack([PET, PET], -1), subject["dir"] / "dyn_pet.nii.gz", geometry=GEOM)
    with pytest.raises(ValueError, match="average the frames"):
        coregister(dyn, subject["t1"])
    with pytest.raises(ValueError, match="Rigid"):
        coregister(subject["pet"], subject["t1"], type_of_transform="SyN")


def test_labels_to_pet_follows_the_subject(subject):
    co = coregister(subject["pet"], subject["t1"])
    out = labels_to_pet(
        subject["labels"], subject["pet"], subject["dir"] / "lab", pet_to_t1=co["transform"]
    )
    truth = _move(LABELS, MOTION, "nearestneighbor").astype(int)
    for k in (2, 3, 4, 8):
        assert _dice(out["labels"] == k, truth == k) > 0.9, k
    assert out["lost_labels"] == []
    assert out["path"].name == "sub-01_dseg_desc-petgrid.nii.gz"
    saved = load_image(out["path"])
    assert np.array_equal(saved, out["labels"])


def test_template_chain_atlas_to_pet(subject):
    """T1w registered to a shifted 'template'; an atlas there reaches the PET grid."""
    shift = [0.0, 0.0, 0.05, -6.0, 3.0, 0.0]
    tdir = subject["dir"] / "tpl"
    template = save_nifti(_move(T1, shift), tdir / "tpl_T1w.nii.gz", geometry=GEOM)
    atlas = save_nifti(
        _move(LABELS, shift, "nearestneighbor").astype(np.int32),
        tdir / "atlas_dseg.nii.gz",
        geometry=GEOM,
        dtype=np.int32,
    )
    reg = register_to_template(
        subject["t1"], template, subject["dir"] / "norm", type_of_transform="Affine", space="Tpl"
    )
    assert reg["forward"].endswith("sub-01_from-T1w_to-Tpl_mode-image_xfm.h5")
    assert reg["inverse"].endswith("sub-01_from-Tpl_to-T1w_mode-image_xfm.h5")
    assert reg["path"].name == "sub-01_space-Tpl_T1w.nii.gz"
    brain = LABELS > 0
    tpl = load_image(template)
    assert np.corrcoef(reg["image"][brain], tpl[brain])[0, 1] > 0.97

    co = coregister(subject["pet"], subject["t1"])
    out = labels_to_pet(
        atlas, subject["pet"], pet_to_t1=co["transform"], template_to_t1=reg["inverse"]
    )
    truth = _move(LABELS, MOTION, "nearestneighbor").astype(int)
    for k in (2, 3, 8):
        assert _dice(out["labels"] == k, truth == k) > 0.85, k

    # And PET forward into template space: [pet->T1w, T1w->template].
    fwd = apply_transforms(subject["pet"], template, [co["transform"], reg["forward"]], space="Tpl")
    target = _move(PET, shift)
    assert np.corrcoef(fwd["image"][brain], target[brain])[0, 1] > 0.95


def test_apply_transforms_4d_keeps_frames_and_sidecar(subject, tmp_path):
    co = coregister(subject["pet"], subject["t1"])
    frames = np.stack([_move(PET, MOTION) * s for s in (1.0, 2.0, 3.0)], -1)
    dyn = save_nifti(
        frames,
        tmp_path / "sub-01_trc-PiB_rec-x_pet.nii.gz",
        geometry=GEOM,
        sidecar={"FrameTimesStart": [0, 60, 120], "FrameDuration": [60, 60, 60]},
    )
    out = apply_transforms(dyn, subject["t1"], [co["transform"]], tmp_path / "o", space="T1w")
    assert out["image"].shape == (*SHAPE, 3)
    ratio = out["image"][..., 2][LABELS == 3].mean() / out["image"][..., 0][LABELS == 3].mean()
    assert ratio == pytest.approx(3.0, rel=1e-3)
    meta = json.loads(out["path"].with_suffix("").with_suffix(".json").read_text())
    assert meta["FrameDuration"] == [60, 60, 60]
    assert meta["Transforms"] == [{"path": co["transform"], "inverse": False}]
    with pytest.raises(ValueError, match="interpolation"):
        apply_transforms(dyn, subject["t1"], [co["transform"]], interpolation="cubic")


# ── motion ──────────────────────────────────────────────────────────────────


def test_rigid_parameters_and_fd():
    p = rigid_parameters(_euler([0.01, -0.02, 0.03, 1.0, 2.0, 3.0]))
    assert np.allclose(p, [1.0, 2.0, 3.0, 0.01, -0.02, 0.03], atol=1e-9)
    fd = framewise_displacement(np.array([[0, 0, 0, 0, 0, 0], [1, -1, 0, 0.01, 0, 0.0]]), 50)
    assert fd.tolist() == pytest.approx([0.0, 2.5])
    with pytest.raises(ValueError):
        framewise_displacement(np.zeros((3, 5)))


def _dynamic(tmp_path, n=5, timing=True):
    rng = np.random.default_rng(0)
    truth = [[0.0, 0.0, 0.02 * i, 1.0 * i, -0.5 * i, 0.0] for i in range(n)]
    frames = [_move(PET, t) * (1 + rng.normal(0, 0.02, SHAPE)) for t in truth]
    sidecar = {"Units": "Bq/mL", "TracerName": "FDG"}
    if timing:
        starts = [0, 60, 300, 900, 1800][:n]
        sidecar |= {"FrameTimesStart": starts, "FrameDuration": [60, 240, 600, 900, 1200][:n]}
    path = save_nifti(
        np.stack(frames, -1), tmp_path / "sub-02_trc-FDG_pet.nii.gz", geometry=GEOM, sidecar=sidecar
    )
    return path, np.array(truth)


def test_correct_motion_realigns_frames(tmp_path):
    path, truth = _dynamic(tmp_path)
    out = correct_motion(path, tmp_path / "mc", reference=0)
    brain = LABELS > 0
    ref = load_image(path)[..., 0]
    for i in range(1, 5):
        assert np.corrcoef(out["image"][..., i][brain], ref[brain])[0, 1] > 0.98
    # The motion is recovered.  Frame i was made by sampling the reference through
    # T_i, so the fitted transform is T_i's inverse: T_i after it is the identity.
    # Checked as displacement within 50 mm of the centre (the FD radius), not as
    # angles: with 2 % voxel noise on this small, nearly round phantom the angle
    # about z scatters by up to ~0.025 rad between seeds and machines, which is
    # still only ~1 mm here (worst seen 1.04 mm; no correction: 8.2 mm).
    points = [(0.0, 0.0, 0.0)] + [tuple(50.0 * s * e) for e in np.eye(3) for s in (1, -1)]
    for i in range(1, 5):
        fitted, motion = ants.read_transform(out["transforms"][i]), _euler(truth[i])
        for p in points:
            back = np.asarray(motion.apply_to_point(fitted.apply_to_point(p)))
            assert np.linalg.norm(back - p) < 3.0, (i, p)  # mm, one voxel
    assert np.all(np.sign(out["motion_params"][2:, 5]) == -np.sign(truth[2:, 2]))
    assert out["fd"][0] == 0 and np.all(out["fd"][1:] > 1.0)
    assert out["registered"].all() and out["transforms"][0] == ""

    assert out["path"].name == "sub-02_trc-FDG_desc-mc_pet.nii.gz"
    meta = json.loads(out["path"].with_name("sub-02_trc-FDG_desc-mc_pet.json").read_text())
    assert meta["FrameDuration"] == [60, 240, 600, 900, 1200]  # timing kept
    assert meta["MotionReference"] == 0
    table = pd.read_csv(out["motion_path"], sep="\t")
    assert out["motion_path"].name == "sub-02_trc-FDG_desc-mc_motion.tsv"
    assert list(table.columns[:3]) == ["frame", "frame_start", "frame_duration"]
    assert table["framewise_displacement"].to_numpy() == pytest.approx(out["fd"], abs=1e-5)


def test_correct_motion_early_frames(tmp_path):
    path, _ = _dynamic(tmp_path)
    near = correct_motion(path, start=300, reference="mean")
    assert near["registered"].tolist() == [False, False, True, True, True]
    assert near["reference_index"] is None
    assert np.allclose(near["motion_params"][0], near["motion_params"][2])
    assert near["transforms"][0] == near["transforms"][2]
    none = correct_motion(path, start=300, early="none", reference="last")
    assert np.allclose(none["motion_params"][:2], 0)
    assert np.array_equal(none["image"][..., 0], load_image(path)[..., 0])
    with pytest.raises(ValueError, match="starts before"):
        correct_motion(path, start=300, reference=0)
    with pytest.raises(ValueError, match="no frame"):
        correct_motion(path, start=1e6)


def test_correct_motion_without_timing(tmp_path):
    path, _ = _dynamic(tmp_path, n=3, timing=False)
    out = correct_motion(path, smooth_fwhm_mm=4.0, mask=(LABELS > 0).astype(np.uint8))
    assert out["image"].shape == (*SHAPE, 3)
    with pytest.raises(ValueError, match="timing"):
        correct_motion(path, start=60)
    with pytest.raises(ValueError, match="4-D"):
        correct_motion(save_nifti(PET, tmp_path / "s_pet.nii.gz", geometry=GEOM))


# ── smoothing ───────────────────────────────────────────────────────────────


def test_kernel_fwhm_quadrature():
    assert kernel_fwhm(8.0, 6.0) == pytest.approx([np.sqrt(28)] * 3)
    assert kernel_fwhm(8.0, (5.0, 5.0, 8.0)).tolist() == pytest.approx([np.sqrt(39)] * 2 + [0.0])
    with pytest.raises(ValueError, match="sharpen"):
        kernel_fwhm(6.0, 8.0)
    with pytest.raises(ValueError):
        kernel_fwhm(8.0, (1.0, 2.0))


def test_gaussian_smooth_reaches_target_fwhm():
    """A point blurred to native FWHM then smoothed reaches the target FWHM."""
    sp = (1.0, 1.0, 1.0)
    point = np.zeros((65, 65, 65), np.float32)
    point[32, 32, 32] = 1.0
    native = gaussian_smooth(point, 4.0, sp)
    out = gaussian_smooth(native, kernel_fwhm(8.0, 4.0), sp)
    profile = out[:, 32, 32]
    x = np.arange(65) - 32
    sigma = np.sqrt((profile * x**2).sum() / profile.sum())
    assert sigma / FWHM_TO_SIGMA == pytest.approx(8.0, rel=0.01)
    assert out.sum() == pytest.approx(1.0, rel=1e-4)


def test_gaussian_smooth_nan_and_4d():
    data = np.ones((10, 10, 10, 2), np.float32)
    data[5, 5, 5, 0] = np.nan
    out = gaussian_smooth(data, 4.0, (2.0, 2.0, 2.0))
    assert np.isnan(out[5, 5, 5, 0]) and np.isfinite(out[..., 1]).all()
    assert np.nanmax(np.abs(out - 1.0)) < 1e-5  # NaN does not pull neighbours down
    assert np.array_equal(gaussian_smooth(data[..., 1], 0.0, (2, 2, 2)), data[..., 1])


def test_smooth_to_resolution_writes_sidecar(tmp_path):
    src = save_nifti(
        PET, tmp_path / "sub-01_trc-PiB_pet.nii.gz", geometry=GEOM, sidecar={"Units": "SUVR"}
    )
    out = smooth_to_resolution(src, tmp_path / "s", native_fwhm_mm=5.0)
    meta = json.loads(out["path"].with_name("sub-01_trc-PiB_desc-smooth_pet.json").read_text())
    assert meta["Units"] == "SUVR"
    assert meta["EffectiveResolutionFWHM_mm"] == [8.0, 8.0, 8.0]
    assert meta["SmoothingKernelFWHM_mm"] == pytest.approx([np.sqrt(39)] * 3)
    assert out["image"].std() < PET.std()


# ── CLI ─────────────────────────────────────────────────────────────────────


def test_cli_coreg_labels_warp_motion_smooth(subject, tmp_path, capsys):
    from pet_suite.__main__ import main

    out = tmp_path / "cli"
    main(["coreg", str(subject["pet"]), str(subject["t1"]), "--outdir", str(out)])
    xfm = out / "sub-01_trc-PiB_from-pet_to-T1w_mode-image_xfm.mat"
    assert xfm.exists() and (out / "provenance_coreg.json").exists()

    main(["labels2pet", str(subject["labels"]), str(subject["pet"]), "--pet-to-t1", str(xfm),
          "--outdir", str(out)])  # fmt: skip
    assert (out / "sub-01_dseg_desc-petgrid.nii.gz").exists()

    main(["warp", str(subject["labels"]), str(subject["pet"]), "-i", str(xfm),
          "--interpolation", "label", "--space", "pet", "--outdir", str(out)])  # fmt: skip
    warped = load_image(out / "sub-01_space-pet_dseg.nii.gz")
    assert np.array_equal(warped, load_image(out / "sub-01_dseg_desc-petgrid.nii.gz"))

    dyn, _ = _dynamic(tmp_path, n=3)
    main(["motion", str(dyn), "--reference", "0", "--outdir", str(out)])
    assert (out / "sub-02_trc-FDG_desc-mc_motion.tsv").exists()

    main(["smooth", str(subject["pet"]), "--native", "5", "--outdir", str(out)])
    assert "kernel FWHM: 6.24, 6.24, 6.24 mm" in capsys.readouterr().out
