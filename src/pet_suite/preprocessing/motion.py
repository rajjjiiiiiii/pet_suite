"""
Inter-frame motion correction for dynamic PET.

Each frame is registered rigidly (6 degrees of freedom) to a reference and
resampled onto it.  PET frames differ from fMRI volumes in two ways that the
defaults here allow for:

* **The reference.**  Tracer distribution changes over the scan, so no single
  frame looks like every other.  The default reference is the
  duration-weighted mean of the registered frames, which has the most counts;
  ``reference="last"`` or a frame index are alternatives.
* **Early, low-count frames.**  Frames in the first minutes are short and
  dominated by blood-pool activity; registering them is unreliable.  Frames
  starting before ``start`` seconds are not registered: by default they take
  the transform of the first registered frame (``early="nearest"``), or are
  left as acquired (``early="none"``).

Registration uses Mattes mutual information over every voxel with a fixed
random seed (ANTs' default samples 20 % of voxels at random).  Results then
repeat exactly when ANTs runs single-threaded
(``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1``); with several threads, summation
order varies and rotations can differ between runs by about 0.01 rad.  Noisy frames can be smoothed for the registration only
(``smooth_fwhm_mm``); the corrected frames are resampled from the unsmoothed
data.

Motion is reported as six rigid parameters per frame (translations in mm and
rotations in radians, in ANTs' LPS physical space) and framewise displacement
(Power et al. 2012).  :func:`rigid_parameters` and
:func:`framewise_displacement` are copied from ``mri_suite.preprocessing.motion``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti, to_ants
from pet_suite.core.provenance import build_provenance

logger = logging.getLogger(__name__)

PARAM_NAMES = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")

_INTERPOLATORS = {"linear": "linear", "bspline": "bSpline", "sinc": "lanczosWindowedSinc"}


# ── transform parameters ────────────────────────────────────────────────────


def _matrix_offset(transform: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A, t, c) of an ANTs affine/rigid transform (object or .mat path)."""
    import ants

    tx = ants.read_transform(str(transform)) if isinstance(transform, (str, Path)) else transform
    p = np.asarray(tx.parameters, dtype=float)
    c = np.asarray(tx.fixed_parameters, dtype=float)
    if p.size == 12:  # AffineTransform / MatrixOffset: 9 matrix entries + translation
        return p[:9].reshape(3, 3), p[9:12], c[:3]
    if p.size == 6:  # Euler3DTransform: rx, ry, rz, tx, ty, tz
        rx, ry, rz = p[:3]
        return _euler_matrix(rx, ry, rz), p[3:6], c[:3]
    raise ValueError(f"unsupported transform with {p.size} parameters")


def _euler_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rigid_parameters(transform: Any) -> np.ndarray:
    """
    Six rigid-body parameters of an ANTs transform.

    Parameters
    ----------
    transform : ANTs transform, or path to its ``.mat`` file
        e.g. ``ants.registration(...)["fwdtransforms"][0]``.

    Returns
    -------
    array (6,) — trans_x, trans_y, trans_z (mm, LPS), rot_x, rot_y, rot_z (rad).
    For an affine transform the rotation is that of its nearest orthogonal
    matrix (polar decomposition), so scaling or shear do not leak into it.
    """
    A, t, _ = _matrix_offset(transform)
    u, _, vt = np.linalg.svd(A)
    R = u @ vt
    if np.linalg.det(R) < 0:  # reflection: not a motion
        raise ValueError("transform contains a reflection")
    ry = float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0)))
    rx = float(np.arctan2(R[2, 1], R[2, 2]))
    rz = float(np.arctan2(R[1, 0], R[0, 0]))
    return np.array([*t, rx, ry, rz], dtype=float)


def framewise_displacement(params: np.ndarray, radius_mm: float = 50.0) -> np.ndarray:
    """
    Framewise displacement (Power et al. 2012).

    FD_i = Σ |Δ translation| + radius · Σ |Δ rotation| between frame i and
    frame i − 1 (FD_0 = 0).

    Parameters
    ----------
    params : array (n_frames, 6)
        As returned by :func:`correct_motion` (mm and rad).
    radius_mm : float
        Radius of the sphere that converts rotations to displacement.
    """
    p = np.asarray(params, dtype=float)
    if p.ndim != 2 or p.shape[1] != 6:
        raise ValueError("params must have shape (n_frames, 6)")
    d = np.abs(np.diff(p, axis=0, prepend=p[:1]))
    return d[:, :3].sum(1) + radius_mm * d[:, 3:].sum(1)


def rigid_register(fixed: Any, moving: Any, mask: Any = None) -> dict:
    """
    ANTs rigid registration with deterministic settings.

    Mattes mutual information over every voxel with a fixed random seed:
    ANTs' default samples 20 % of voxels at random, which adds run-to-run
    scatter.  (Multi-threaded runs can still differ slightly; see the module
    docstring.)

    Returns the ``ants.registration`` result (``fwdtransforms``,
    ``warpedmovout``, ...).
    """
    import ants

    return ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform="Rigid",
        mask=mask,
        aff_random_sampling_rate=1.0,
        random_seed=1,
        verbose=False,
    )


# ── motion correction ───────────────────────────────────────────────────────


def _frame_starts(
    input_image: Path,
    n: int,
    frame_start: Sequence[float] | None,
    frame_duration: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Frame starts and durations, or ``None`` if the image carries no timing."""
    from pet_suite.preprocessing.frames import frame_timing

    if frame_start is None and frame_duration is None:
        meta = load_sidecar(input_image)
        if "FrameTimesStart" not in meta and "FrameDuration" not in meta:
            return None
    timing = frame_timing(input_image, frame_start=frame_start, frame_duration=frame_duration)
    if timing.n_frames != n:
        raise ValueError(f"image has {n} frames but the timing lists {timing.n_frames}")
    return timing.start, timing.duration


def correct_motion(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    reference: str | int = "mean",
    start: float | None = None,
    early: str = "nearest",
    smooth_fwhm_mm: float | None = None,
    mask: str | Path | np.ndarray | None = None,
    interpolation: str = "linear",
    frame_start: Sequence[float] | None = None,
    frame_duration: Sequence[float] | None = None,
    radius_mm: float = 50.0,
    desc: str = "mc",
) -> dict[str, Any]:
    """
    Rigid inter-frame motion correction of a dynamic PET image.

    Parameters
    ----------
    input_image
        4-D PET NIfTI with its frame timing in the sidecar (or given here).
    outdir
        Folder for ``<name>_desc-mc_pet.nii.gz`` (sidecar kept, with motion
        keys added) and ``<name>_desc-mc_motion.tsv`` (frame, timing, the
        six parameters, framewise displacement, whether it was registered).
        ``None`` writes nothing.
    reference
        ``"mean"`` (default): duration-weighted mean of the registered
        frames; ``"last"``; or a frame index.
    start
        Frames starting before this time (seconds, as the frame times) are
        not registered.  Default: register every frame.
    early
        Transform for the frames before ``start``: ``"nearest"`` (default,
        that of the first registered frame) or ``"none"`` (left as acquired).
    smooth_fwhm_mm
        Gaussian FWHM (mm) applied to the frames and reference for the
        registration only.
    mask
        Region that drives the registration (e.g. the head), as a path or
        array on the PET grid.
    interpolation : {"linear", "bspline", "sinc"}
        Resampling of the corrected frames.
    frame_start, frame_duration
        Frame timing in seconds; default: the image's sidecar.  Needed only
        with ``start`` or ``reference="mean"`` (frames are weighted equally if
        the image has no timing).
    radius_mm
        Head radius for framewise displacement.
    desc
        BIDS ``desc-`` label of the outputs.

    Returns
    -------
    dict
        ``image`` (4-D array), ``motion_params`` (frames × 6), ``fd``,
        ``registered`` (bool per frame), ``reference_index`` (``None`` for the
        mean), ``transforms`` (ANTs transform file per frame, ``""`` where the
        identity was used), ``path`` and ``motion_path``.
    """
    import ants

    from pet_suite.preprocessing.smoothing import gaussian_smooth

    name = derivative_name(input_image, desc)
    if interpolation not in _INTERPOLATORS:
        raise ValueError(f"interpolation must be one of {sorted(_INTERPOLATORS)}")
    if early not in ("nearest", "none"):
        raise ValueError("early must be 'nearest' or 'none'")
    input_image = Path(input_image)
    data, geom = load_image(input_image, with_geometry=True)
    if data.ndim != 4 or data.shape[3] < 2:
        raise ValueError("correct_motion needs a 4-D image with at least two frames")
    n = data.shape[3]
    bad = ~np.isfinite(data)
    if bad.any():
        logger.warning("[Motion] %d non-finite voxels set to 0", int(bad.sum()))
        data = np.where(bad, 0.0, data).astype(np.float32)

    timing = _frame_starts(input_image, n, frame_start, frame_duration)
    if start is not None:
        if timing is None:
            raise ValueError("start needs frame timing (sidecar or frame_start/frame_duration)")
        reg = timing[0] >= start - 1e-3
    else:
        reg = np.ones(n, dtype=bool)
    if reg.sum() < 1:
        raise ValueError(f"no frame starts at or after start={start} s")

    if reference == "mean":
        ref_i = None
        w = timing[1][reg] if timing is not None else np.ones(int(reg.sum()))
        ref_data = np.tensordot(data[..., reg], w / w.sum(), axes=([3], [0]))
    else:
        if reference == "last":
            ref_i = n - 1
        elif isinstance(reference, (int, np.integer)) and -n <= int(reference) < n:
            ref_i = int(reference) % n
        else:
            raise ValueError("reference must be 'mean', 'last' or a frame index")
        if not reg[ref_i]:
            raise ValueError(f"reference frame {ref_i} starts before start={start} s")
        ref_data = data[..., ref_i]

    def prep(vol: np.ndarray):
        if smooth_fwhm_mm:
            vol = gaussian_smooth(vol, smooth_fwhm_mm, geom.spacing)
        return to_ants(np.ascontiguousarray(vol), geom.spacing, geom.placed_origin)

    fixed = prep(ref_data)
    mask_img = None
    if mask is not None:
        m = load_image(mask, dtype=np.float32)
        if m.shape != data.shape[:3]:
            raise ValueError(f"mask shape {m.shape} does not match the frames {data.shape[:3]}")
        mask_img = to_ants((m != 0).astype(np.float32), geom.spacing, geom.placed_origin)

    params = np.zeros((n, 6))
    transforms: list[str] = [""] * n
    for i in np.flatnonzero(reg):
        if i == ref_i:
            continue
        result = rigid_register(fixed, prep(data[..., i]), mask=mask_img)
        transforms[i] = result["fwdtransforms"][0]
        params[i] = rigid_parameters(transforms[i])
    if early == "nearest":
        first = int(np.flatnonzero(reg)[0])
        for i in np.flatnonzero(~reg):
            transforms[i], params[i] = transforms[first], params[first]

    corrected = np.empty_like(data, dtype=np.float32)
    for i in range(n):
        if not transforms[i]:
            corrected[..., i] = data[..., i]
            continue
        frame = to_ants(np.ascontiguousarray(data[..., i]), geom.spacing, geom.placed_origin)
        corrected[..., i] = ants.apply_transforms(
            frame, frame, [transforms[i]], interpolator=_INTERPOLATORS[interpolation]
        ).numpy()
    fd = framewise_displacement(params, radius_mm)
    logger.info(
        "[Motion] %d frames (%d registered), mean FD %.3f mm, max %.3f mm",
        n,
        int(reg.sum()),
        fd.mean(),
        fd.max(),
    )

    out: dict[str, Any] = {
        "image": corrected,
        "motion_params": params,
        "fd": fd,
        "registered": reg,
        "reference_index": ref_i,
        "transforms": transforms,
        "path": None,
        "motion_path": None,
    }
    if outdir is not None:
        outdir = Path(outdir)
        sidecar = {k: v for k, v in load_sidecar(input_image).items() if k != "Provenance"}
        sidecar.update(
            {
                "MotionCorrection": "ANTs rigid, Mattes mutual information",
                "MotionReference": "mean" if ref_i is None else int(ref_i),
                "MotionRegisteredFrames": np.flatnonzero(reg).tolist(),
                "MeanFramewiseDisplacement": float(fd.mean()),
                "MaxFramewiseDisplacement": float(fd.max()),
                "Sources": [str(input_image)],
            }
        )
        out["path"] = save_nifti(
            corrected,
            outdir / name,
            geometry=geom,
            sidecar=sidecar,
            provenance=build_provenance(
                step="preprocessing.motion.correct_motion",
                inputs=[input_image] + ([mask] if isinstance(mask, (str, Path)) else []),
                parameters={
                    "reference": reference,
                    "start": start,
                    "early": early,
                    "smooth_fwhm_mm": smooth_fwhm_mm,
                    "interpolation": interpolation,
                    "frame_start": frame_start,
                    "frame_duration": frame_duration,
                    "radius_mm": radius_mm,
                    "desc": desc,
                },
            ),
        )
        out["motion_path"] = write_motion_table(
            outdir / name.replace("_pet.nii.gz", "_motion.tsv").replace(".nii.gz", "_motion.tsv"),
            params,
            fd,
            reg,
            timing,
        )
    return out


def write_motion_table(
    path: str | Path,
    params: np.ndarray,
    fd: np.ndarray,
    registered: np.ndarray,
    timing: tuple[np.ndarray, np.ndarray] | None = None,
) -> Path:
    """Write motion parameters and FD per frame as a tab-separated table."""
    import pandas as pd

    table = pd.DataFrame(np.asarray(params), columns=list(PARAM_NAMES))
    table.insert(0, "frame", np.arange(len(table)))
    if timing is not None:
        table.insert(1, "frame_start", timing[0])
        table.insert(2, "frame_duration", timing[1])
    table["framewise_displacement"] = fd
    table["registered"] = np.asarray(registered, dtype=bool)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, sep="\t", index=False, float_format="%.6f")
    return path
