"""
pet_suite — quantitative PET analysis suite.

Subpackages
-----------
pet_suite.core           — shared I/O, provenance, parallel voxel-wise fitting,
                            radionuclides and tracers, units
pet_suite.io             — PET DICOM to NIfTI with a PET-BIDS sidecar; blood input
pet_suite.preprocessing  — frame timing and averaging, decay correction,
                            motion correction, smoothing to a common resolution
pet_suite.registration   — PET-to-MR coregistration, template registration,
                            labels and atlases onto the PET grid
pet_suite.pvc            — partial-volume correction (GTM, Müller-Gärtner, RBV,
                            iterative Yang)
pet_suite.segmentation   — label images on the PET grid, reference regions
pet_suite.quant          — quantification (SUV, SUVR, regional tables, z-scores,
                            kinetic modelling)
pet_suite.oncology       — lesion segmentation, SUVpeak, MTV, TLG, PERCIST, Deauville
pet_suite.qc             — QC overlays and HTML reports

Top-level convenience names
---------------------------
Every public symbol listed in ``__all__`` can be imported from the top level::

    from pet_suite import average_frames                          # works
    from pet_suite.preprocessing.frames import average_frames      # preferred

They are loaded lazily (PEP 562): ``import pet_suite`` is cheap, and a
submodule (and its heavy dependencies such as ANTs) is imported only the first
time one of its names is used.
"""

from __future__ import annotations

import importlib
from typing import Any

from pet_suite._version import __version__, get_git_commit

# Public name -> (module, attribute).  Entries are either "name" (same name in
# the source module) or ("public_name", "source_name") for renamed exports.
_EXPORTS: dict[str, list[str | tuple[str, str]]] = {
    "pet_suite.core.io": [
        "ImageGeometry",
        "load_image",
        "load_sidecar",
        "save_nifti",
    ],
    "pet_suite.core.provenance": [
        "build_provenance",
    ],
    "pet_suite.core.tracers": [
        "radionuclide",
        "tracer",
    ],
    "pet_suite.io.pet_dicom": [
        "pet_dicom_to_nifti",
    ],
    "pet_suite.preprocessing.decay": [
        "set_decay_correction",
    ],
    "pet_suite.quant.static.suv": [
        "body_surface_area",
        "compute_suv",
        "lean_body_mass",
    ],
    "pet_suite.io.blood": [
        "image_derived_input",
        "read_blood",
    ],
    "pet_suite.quant.kinetic.tac": [
        "regional_tacs",
    ],
    "pet_suite.quant.kinetic.fit": [
        "kinetic_table",
        "parametric_maps",
    ],
    "pet_suite.oncology.segmentation": [
        "segment_lesions",
    ],
    "pet_suite.oncology.metrics": [
        "lesion_table",
    ],
    "pet_suite.oncology.percist": [
        "percist",
    ],
    "pet_suite.oncology.deauville": [
        "deauville",
    ],
    "pet_suite.quant.static.suvr": [
        "compute_suvr",
    ],
    "pet_suite.quant.static.regional": [
        "regional_stats",
        "regional_table",
    ],
    "pet_suite.quant.static.zscore": [
        "build_normal_database",
        "zscore_map",
        "zscore_table",
    ],
    "pet_suite.segmentation.labels": [
        "labels_to_grid",
        "read_label_table",
    ],
    "pet_suite.qc.report": [
        "write_report",
    ],
    "pet_suite.preprocessing.frames": [
        "FrameTiming",
        "average_frames",
        "frame_timing",
    ],
    "pet_suite.preprocessing.motion": [
        "correct_motion",
        "framewise_displacement",
    ],
    "pet_suite.preprocessing.smoothing": [
        "smooth_to_resolution",
    ],
    "pet_suite.pvc.gtm": [
        "gtm",
    ],
    "pet_suite.pvc.voxelwise": [
        "iterative_yang",
        "muller_gartner",
        "rbv",
    ],
    "pet_suite.registration.registration": [
        "apply_transforms",
        "coregister",
        "labels_to_pet",
        "register_to_template",
    ],
}

_LAZY: dict[str, tuple[str, str]] = {}
for _mod, _names in _EXPORTS.items():
    for _entry in _names:
        _public, _attr = (_entry, _entry) if isinstance(_entry, str) else _entry
        _LAZY[_public] = (_mod, _attr)
del _mod, _names, _entry, _public, _attr

_SUBPACKAGES = frozenset(
    {
        "core",
        "io",
        "oncology",
        "preprocessing",
        "qc",
        "pvc",
        "quant",
        "registration",
        "segmentation",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        module_name, attr = _LAZY[name]
        value = getattr(importlib.import_module(module_name), attr)
    elif name in _SUBPACKAGES:
        value = importlib.import_module(f"pet_suite.{name}")
    else:
        raise AttributeError(f"module 'pet_suite' has no attribute {name!r}")
    globals()[name] = value  # cache: later lookups bypass __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    "get_git_commit",
    *_LAZY,
]
