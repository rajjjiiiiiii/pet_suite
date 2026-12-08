"""
PET-to-MR coregistration, template registration and applying transforms.

The usual MR-based chain is:

1. :func:`coregister` — the (static, e.g. frame-averaged) PET image to the
   subject's T1w: rigid, Mattes mutual information.  Writes
   ``…_from-pet_to-T1w_mode-image_xfm.mat``.
2. :func:`register_to_template` — the T1w to a template (e.g. MNI152), SyN
   by default.  Writes the forward and inverse transforms as single composite
   files, ``…_from-T1w_to-<space>_mode-image_xfm.h5`` and
   ``…_from-<space>_to-T1w_mode-image_xfm.h5``.
3. :func:`apply_transforms` — move any image along a chain of these
   transforms; :func:`labels_to_pet` brings a FreeSurfer segmentation (T1w
   space) or an atlas (template space) onto the PET grid for
   :mod:`pet_suite.quant.static`.

Without an MRI, register the PET image directly to a PET template with
:func:`register_to_template` (``from_space="pet"``, a tracer-specific template
you supply, usually ``type_of_transform="Affine"``).

Transform files and their direction
-----------------------------------
A file named ``from-A_to-B`` moves an *image* from space A to space B
(fMRIPrep's convention).  :func:`apply_transforms` takes transforms in the
order the image travels, e.g. PET to MNI is
``[pet_to_t1, t1_to_mni]``; a linear (``.mat``) transform can be used
backwards as ``(path, True)``, so MNI labels to PET is
``[mni_to_t1, (pet_to_t1, True)]``.  Nonlinear transforms cannot be inverted
this way: use the inverse file that :func:`register_to_template` writes.

Registrations use every voxel for the linear stages and a fixed random seed,
so a rerun gives the same transform when ANTs runs single-threaded
(``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1``); multi-threaded runs can differ
slightly.  All physical
coordinates are ANTs' (LPS).
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import (
    ImageGeometry,
    derivative_name,
    load_sidecar,
    save_nifti,
)
from pet_suite.core.provenance import build_provenance

logger = logging.getLogger(__name__)

INTERPOLATIONS = {
    "linear": "linear",
    "nearest": "nearestNeighbor",
    "label": "genericLabel",
    "bspline": "bSpline",
    "sinc": "lanczosWindowedSinc",
}

_LINEAR_SUFFIXES = (".mat", ".txt")

TransformSpec = str | Path | tuple[str | Path, bool]


# ── file names ──────────────────────────────────────────────────────────────


def _split_bids(source: str | Path) -> tuple[list[str], str | None]:
    """BIDS entities and suffix of a file name (suffix ``None`` if there is none)."""
    stem = re.sub(r"\.nii(\.gz)?$", "", Path(source).name)
    parts = stem.split("_")
    if len(parts) == 1:
        return parts, None
    return parts[:-1], parts[-1]


def _label(value: str, what: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9]+", value):
        raise ValueError(f"{what} must be alphanumeric (a BIDS label), got {value!r}")
    return value


def space_name(source: str | Path, space: str) -> str:
    """
    BIDS name of ``source`` resampled into ``space``.

    ``sub-01_trc-PiB_pet.nii.gz`` -> ``sub-01_trc-PiB_space-MNI152_pet.nii.gz``
    (an existing ``space-`` entity is replaced; ``desc-`` is kept after it).
    """
    _label(space, "space")
    entities, suffix = _split_bids(source)
    entities = [e for e in entities if not e.startswith("space-")]
    descs = [e for e in entities if e.startswith("desc-")]
    rest = [e for e in entities if not e.startswith("desc-")]
    parts = [*rest, f"space-{space}", *descs]
    return "_".join(parts + ([suffix] if suffix else [])) + ".nii.gz"


def transform_name(source: str | Path, from_space: str, to_space: str, ext: str) -> str:
    """``sub-01_trc-PiB_pet.nii.gz`` -> ``sub-01_trc-PiB_from-A_to-B_mode-image_xfm<ext>``."""
    _label(from_space, "from_space")
    _label(to_space, "to_space")
    entities, suffix = _split_bids(source)
    if suffix is None:  # not a BIDS name: keep it whole
        entities = entities[:1]
    keep = [e for e in entities if not e.startswith(("space-", "desc-"))]
    return "_".join([*keep, f"from-{from_space}", f"to-{to_space}", "mode-image", "xfm"]) + ext


# ── registration ────────────────────────────────────────────────────────────


def _read_3d(image: str | Path, what: str):
    import ants

    img = ants.image_read(str(image))
    if img.dimension != 3:
        raise ValueError(
            f"{what} must be 3-D, got {img.dimension}-D: average the frames first "
            "(pet_suite.preprocessing.frames.average_frames)"
        )
    return img


def _sidecar_without_provenance(image: str | Path) -> dict[str, Any]:
    return {k: v for k, v in load_sidecar(image).items() if k != "Provenance"}


def coregister(
    moving: str | Path,
    fixed: str | Path,
    outdir: str | Path | None = None,
    *,
    fixed_mask: str | Path | None = None,
    type_of_transform: str = "Rigid",
    from_space: str = "pet",
    to_space: str = "T1w",
) -> dict[str, Any]:
    """
    Rigid coregistration of a PET image to the same subject's MRI.

    Parameters
    ----------
    moving
        3-D PET image (frame-average or SUV/SUVR image).
    fixed
        The subject's MRI, usually the T1w (a skull-stripped T1w or
        ``fixed_mask`` helps when the PET field of view is small).
    outdir
        Folder for the transform (``…_from-pet_to-T1w_mode-image_xfm.mat``)
        and the PET image resampled onto the MRI (``…_space-T1w_pet.nii.gz``,
        for checking the fit).  ``None`` writes nothing and the transform
        stays in a temporary file.
    fixed_mask
        Mask on the MRI grid restricting the similarity metric (e.g. brain).
    type_of_transform
        ``"Rigid"`` (default; same subject) or ``"Affine"``.
    from_space, to_space
        Labels for the transform file name.

    Returns
    -------
    dict
        ``transform`` (path), ``parameters`` (six rigid parameters: mm and rad,
        LPS, see :func:`pet_suite.preprocessing.motion.rigid_parameters`),
        ``image`` (PET on the MRI grid, array), ``path`` (that image, or
        ``None``).
    """
    import ants

    from pet_suite.preprocessing.motion import rigid_parameters

    if type_of_transform not in ("Rigid", "Affine"):
        raise ValueError("type_of_transform must be 'Rigid' or 'Affine' for coregistration")
    out_image_name = space_name(moving, to_space)
    xfm_name = transform_name(moving, from_space, to_space, ".mat")
    fixed_img = _read_3d(fixed, "fixed")
    moving_img = _read_3d(moving, "moving")
    kwargs: dict[str, Any] = {}
    if fixed_mask is not None:
        kwargs["mask"] = ants.image_read(str(fixed_mask))
    logger.info(
        "[Registration] %s -> %s (%s)", Path(moving).name, Path(fixed).name, type_of_transform
    )
    result = ants.registration(
        fixed=fixed_img,
        moving=moving_img,
        type_of_transform=type_of_transform,
        aff_random_sampling_rate=1.0,
        random_seed=1,
        verbose=False,
        **kwargs,
    )
    transform = result["fwdtransforms"][0]
    warped = result["warpedmovout"]

    path = None
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        transform = str(shutil.copy(transform, outdir / xfm_name))
        sidecar = _sidecar_without_provenance(moving)
        sidecar.update(
            {
                "SpatialReference": str(fixed),
                "Sources": [str(moving), str(fixed)],
                "Transforms": [transform],
            }
        )
        path = save_nifti(
            warped.numpy(),
            outdir / out_image_name,
            geometry=ImageGeometry.from_ants(warped),
            sidecar=sidecar,
            provenance=build_provenance(
                step="registration.coregister",
                inputs=[moving, fixed] + ([fixed_mask] if fixed_mask else []),
                parameters={
                    "type_of_transform": type_of_transform,
                    "from_space": from_space,
                    "to_space": to_space,
                },
            ),
        )
    return {
        "transform": str(transform),
        "parameters": rigid_parameters(transform),
        "image": warped.numpy(),
        "path": path,
    }


def register_to_template(
    image: str | Path,
    template: str | Path,
    outdir: str | Path,
    *,
    type_of_transform: str = "SyN",
    mask: str | Path | None = None,
    template_mask: str | Path | None = None,
    from_space: str = "T1w",
    space: str = "MNI152",
) -> dict[str, Any]:
    """
    Register a subject image to a template and save both directions.

    Parameters
    ----------
    image
        The subject image: a T1w, or for the MR-less path a static PET image.
    template
        Template image in the target space (e.g. MNI152 T1w, or a PET template
        for the same tracer).  pet_suite ships no templates.
    outdir
        Folder for the transforms and the image in template space.
    type_of_transform
        ANTs transform type: ``"SyN"`` (default; affine then deformable),
        ``"Affine"`` or ``"Rigid"``.
    mask, template_mask
        Optional masks restricting the metric in the subject and template images.
    from_space, space
        Labels of the subject space and the template space, for file names.

    Returns
    -------
    dict
        ``forward`` (subject → template, composite ``.h5``), ``inverse``
        (template → subject), ``image`` (subject image in template space,
        array) and ``path``.
    """
    import ants

    outdir = Path(outdir)
    fwd_name = transform_name(image, from_space, space, ".h5")
    inv_name = transform_name(image, space, from_space, ".h5")
    out_name = space_name(image, space)
    fixed = _read_3d(template, "template")
    moving = _read_3d(image, "image")
    kwargs: dict[str, Any] = {}
    if mask is not None:
        kwargs["moving_mask"] = ants.image_read(str(mask))
    if template_mask is not None:
        kwargs["mask"] = ants.image_read(str(template_mask))

    logger.info("[Registration] %s -> %s (%s)", Path(image).name, space, type_of_transform)
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        result = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform=type_of_transform,
            aff_random_sampling_rate=1.0,
            random_seed=1,
            write_composite_transform=True,
            outprefix=str(Path(tmp) / "reg_"),
            verbose=False,
            **kwargs,
        )
        forward, inverse = _save_composites(result, outdir / fwd_name, outdir / inv_name)

    warped = result["warpedmovout"]
    sidecar = _sidecar_without_provenance(image)
    sidecar.update(
        {
            "SpatialReference": str(template),
            "Sources": [str(image), str(template)],
            "Transforms": [forward],
        }
    )
    path = save_nifti(
        warped.numpy(),
        outdir / out_name,
        geometry=ImageGeometry.from_ants(warped),
        sidecar=sidecar,
        provenance=build_provenance(
            step="registration.register_to_template",
            inputs=[image, template] + [m for m in (mask, template_mask) if m],
            parameters={
                "type_of_transform": type_of_transform,
                "from_space": from_space,
                "space": space,
            },
        ),
    )
    return {"forward": forward, "inverse": inverse, "image": warped.numpy(), "path": path}


def _save_composites(result: dict, fwd_path: Path, inv_path: Path) -> tuple[str, str]:
    """
    Copy the composite transform files of an ``ants.registration`` run.

    The run must use ``write_composite_transform=True``, so the whole chain
    (affine stages and any SyN warp) is one HDF5 file each way.  Copying only
    ``fwdtransforms[0]`` of an ordinary run would keep just the first stage.
    """
    fwd, inv = result["fwdtransforms"], result["invtransforms"]
    fwd = fwd[0] if isinstance(fwd, (list, tuple)) else fwd
    inv = inv[0] if isinstance(inv, (list, tuple)) else inv
    if not str(fwd).endswith(".h5") or not str(inv).endswith(".h5"):
        raise RuntimeError(f"ANTs did not write composite transforms: {fwd!r}, {inv!r}")
    return str(shutil.copy(fwd, fwd_path)), str(shutil.copy(inv, inv_path))


# ── applying transforms ─────────────────────────────────────────────────────


def _ants_chain(transforms: Sequence[TransformSpec]) -> tuple[list[str], list[bool]]:
    """Image-order transforms -> ANTs' list (point order, i.e. reversed) and invert flags."""
    if isinstance(transforms, (str, Path)) or (
        isinstance(transforms, tuple) and len(transforms) == 2 and isinstance(transforms[1], bool)
    ):
        transforms = [transforms]
    paths: list[str] = []
    invert: list[bool] = []
    for spec in transforms:
        path, inv = (spec[0], bool(spec[1])) if isinstance(spec, tuple) else (spec, False)
        path = str(path)
        if not Path(path).exists():
            raise FileNotFoundError(f"transform not found: {path}")
        if inv and not path.endswith(_LINEAR_SUFFIXES):
            raise ValueError(
                f"{Path(path).name}: only linear (.mat) transforms can be inverted; "
                "use the inverse transform file instead"
            )
        paths.append(path)
        invert.append(inv)
    if not paths:
        raise ValueError("no transforms given")
    # ANTs applies its list to *points* of the reference grid first to last, which
    # is the reverse of the order the image moves through the spaces.
    return paths[::-1], invert[::-1]


def apply_transforms(
    moving: str | Path,
    reference: str | Path,
    transforms: Sequence[TransformSpec],
    outdir: str | Path | None = None,
    *,
    interpolation: str = "linear",
    space: str | None = None,
    desc: str = "warped",
) -> dict[str, Any]:
    """
    Resample an image onto a reference grid through a chain of transforms.

    Parameters
    ----------
    moving
        Image to move: 3-D, or 4-D PET (moved frame by frame).
    reference
        Image defining the output grid (the first frame of a 4-D image).
    transforms
        Transform files in the order the image travels, from the moving
        image's space to the reference's.  ``(path, True)`` uses a linear
        transform backwards.  See the module docstring.
    outdir
        Folder for the output image and sidecar; ``None`` writes nothing.
    interpolation : {"linear", "nearest", "label", "bspline", "sinc"}
        ``"label"`` (ANTs genericLabel) for label images: the output is integer.
    space
        Name the output ``…_space-<space>_…``; default: ``…_desc-<desc>_…``.
    desc
        BIDS ``desc-`` label when ``space`` is not given.

    Returns
    -------
    dict
        ``image`` (array), ``geometry`` and ``path``.
    """
    import ants

    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"interpolation must be one of {sorted(INTERPOLATIONS)}")
    name = space_name(moving, space) if space else derivative_name(moving, desc)
    chain, invert = _ants_chain(transforms)
    ref = ants.image_read(str(reference))
    if ref.dimension == 4:
        ref = ants.slice_image(ref, axis=3, idx=0)
    mov = ants.image_read(str(moving))
    if mov.dimension == 4:
        frames = [ants.slice_image(mov, axis=3, idx=i) for i in range(mov.shape[3])]
    elif mov.dimension == 3:
        frames = [mov]
    else:
        raise ValueError(f"expected a 3-D or 4-D image, got {mov.dimension}-D")

    out = [
        ants.apply_transforms(
            ref,
            frame,
            chain,
            interpolator=INTERPOLATIONS[interpolation],
            whichtoinvert=invert,
        ).numpy()
        for frame in frames
    ]
    data = np.stack(out, axis=-1) if mov.dimension == 4 else out[0]
    is_label = interpolation == "label"
    data = np.round(data).astype(np.int64) if is_label else data.astype(np.float32)
    geometry = ImageGeometry.from_ants(ref)

    path = None
    if outdir is not None:
        sidecar = _sidecar_without_provenance(moving)
        sidecar.update(
            {
                "SpatialReference": str(reference),
                "Sources": [str(moving), str(reference)],
                "Transforms": [
                    {"path": p, "inverse": i}
                    for p, i in zip(chain[::-1], invert[::-1], strict=True)
                ],
            }
        )
        path = save_nifti(
            data,
            Path(outdir) / name,
            geometry=geometry,
            dtype=np.int32 if is_label else np.float32,
            sidecar=sidecar,
            provenance=build_provenance(
                step="registration.apply_transforms",
                inputs=[moving, reference, *chain],
                parameters={
                    "transforms": [[p, i] for p, i in zip(chain[::-1], invert[::-1], strict=True)],
                    "interpolation": interpolation,
                    "space": space,
                    "desc": desc,
                },
            ),
        )
    return {"image": data, "geometry": geometry, "path": path}


def labels_to_pet(
    labels: str | Path,
    pet: str | Path,
    outdir: str | Path | None = None,
    *,
    pet_to_t1: str | Path,
    template_to_t1: str | Path | None = None,
    desc: str = "petgrid",
) -> dict[str, Any]:
    """
    Bring a label image from T1w or template space onto the PET grid.

    Parameters
    ----------
    labels
        Label image in the subject's T1w space (e.g. FreeSurfer ``aseg``) or,
        with ``template_to_t1``, in template space (an atlas).
    pet
        PET image whose grid the labels are resampled onto.
    pet_to_t1
        Linear transform from :func:`coregister` (used backwards).
    template_to_t1
        The ``inverse`` transform from :func:`register_to_template`, for
        labels in template space.
    outdir
        Folder for ``<labels>_desc-petgrid…`` and its sidecar.

    Returns
    -------
    dict
        ``labels`` (integer array on the PET grid), ``geometry``,
        ``lost_labels`` (labels present in the input but too small to survive
        resampling) and ``path``.
    """
    from pet_suite.segmentation.labels import load_labels

    chain: list[TransformSpec] = [] if template_to_t1 is None else [template_to_t1]
    chain.append((pet_to_t1, True))
    result = apply_transforms(labels, pet, chain, outdir, interpolation="label", desc=desc)
    present = set(np.unique(load_labels(labels)[0]).tolist()) - {0}
    kept = set(np.unique(result["image"]).tolist()) - {0}
    lost = sorted(present - kept)
    if lost:
        logger.warning("[Registration] labels lost on the PET grid: %s", lost)
    return {
        "labels": result["image"],
        "geometry": result["geometry"],
        "lost_labels": lost,
        "path": result["path"],
    }
