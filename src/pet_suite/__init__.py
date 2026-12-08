"""
pet_suite — quantitative PET analysis suite.

Subpackages
-----------
pet_suite.core           — shared I/O, provenance, parallel voxel-wise fitting
pet_suite.preprocessing  — frame handling (averaging over a time window)

More subpackages (PET-BIDS I/O and units, SUV/SUVR, partial-volume correction,
kinetic modelling, oncology, QC) arrive in later releases; see PLAN.md.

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
    "pet_suite.preprocessing.frames": [
        "FrameTiming",
        "average_frames",
        "frame_timing",
    ],
}

_LAZY: dict[str, tuple[str, str]] = {}
for _mod, _names in _EXPORTS.items():
    for _entry in _names:
        _public, _attr = (_entry, _entry) if isinstance(_entry, str) else _entry
        _LAZY[_public] = (_mod, _attr)
del _mod, _names, _entry, _public, _attr

_SUBPACKAGES = frozenset({"core", "preprocessing"})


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
