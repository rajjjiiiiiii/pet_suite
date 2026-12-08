"""
PET DICOM to NIfTI with a PET-BIDS sidecar.

Reads one classic (single-frame-per-file) PET series and writes a 3-D or 4-D
NIfTI plus the PET-BIDS metadata the rest of pet_suite relies on: frame
timing, units, decay-correction state, tracer, radionuclide and dose.

What it handles
---------------
* **Per-slice scaling.** PET slices often carry their own ``RescaleSlope``;
  each slice is scaled on its own (``value = stored · slope + intercept``).
* **Geometry.** Orientation, origin and slice spacing come from
  ``ImageOrientationPatient``, ``ImagePositionPatient`` and ``PixelSpacing``;
  oblique series keep their direction cosines.  Slices must be evenly spaced.
* **Frames.** Dynamic series are split into frames by ``ImageIndex`` and
  ``NumberOfSlices`` (the DICOM PET rule), or else by frame start time; each
  frame's start is its acquisition time and its length ``ActualFrameDuration``.
* **Time.** ``TimeZero`` is the injection (radiopharmaceutical start) time,
  so ``InjectionStart`` is 0 and every frame time counts from injection.
* **Decay correction.** ``DecayCorrection`` ``START`` (to the series start,
  or ``DecayCorrectionDateTime``), ``ADMIN`` (to injection) or ``NONE``.

Not handled: enhanced multi-frame PET objects (one file per series), and
series whose slices are unevenly spaced.  Patient identifiers are never
copied; only body weight (a PET-BIDS field) is.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.core.provenance import build_provenance
from pet_suite.core.tracers import radionuclide, tracer
from pet_suite.core.units import DICOM_UNITS

logger = logging.getLogger(__name__)

ENHANCED_PET_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.130"

#: PET-BIDS keys REQUIRED in a ``*_pet.json`` (BIDS 1.9).  Any the DICOM
#: cannot supply are reported, so they can be filled in by hand.
PET_BIDS_REQUIRED = (
    "Manufacturer",
    "ManufacturersModelName",
    "Units",
    "TracerName",
    "TracerRadionuclide",
    "InjectedRadioactivity",
    "InjectedRadioactivityUnits",
    "InjectedMass",
    "InjectedMassUnits",
    "SpecificRadioactivity",
    "SpecificRadioactivityUnits",
    "ModeOfAdministration",
    "TimeZero",
    "ScanStart",
    "InjectionStart",
    "FrameTimesStart",
    "FrameDuration",
    "AcquisitionMode",
    "ImageDecayCorrected",
    "ImageDecayCorrectionTime",
    "ReconMethodName",
    "ReconMethodParameterLabels",
    "ReconMethodParameterUnits",
    "ReconMethodParameterValues",
    "ReconFilterType",
    "ReconFilterSize",
    "AttenuationCorrection",
)


# ── DICOM date/time parsing ─────────────────────────────────────────────────


def _parse_dt(value: str) -> dt.datetime:
    """DICOM DT (``YYYYMMDDHHMMSS.FFFFFF``, optional ``&ZZXX`` offset) -> naive datetime."""
    s = str(value).strip()
    for sign in "+-":
        cut = s.find(sign, 8)
        if cut != -1:
            s = s[:cut]  # drop the UTC offset: every time in a series shares one clock
    return _combine(s[:8], s[8:] or "000000")


def _combine(date: str, time: str) -> dt.datetime:
    """DICOM DA + TM -> datetime.  TM may be ``HHMMSS.FFFFFF`` or shorter."""
    d = dt.datetime.strptime(str(date).strip()[:8], "%Y%m%d")
    t = str(time).strip().replace(":", "")
    whole, _, frac = t.partition(".")
    whole = whole.ljust(6, "0")
    seconds = int(whole[:2]) * 3600 + int(whole[2:4]) * 60 + int(whole[4:6])
    micro = int((frac + "000000")[:6]) if frac else 0
    return d + dt.timedelta(seconds=seconds, microseconds=micro)


def _datetime(ds, dt_tag: str, date_tag: str, time_tag: str, fallback_date=None):
    if getattr(ds, dt_tag, None):
        return _parse_dt(getattr(ds, dt_tag))
    time = getattr(ds, time_tag, None)
    date = getattr(ds, date_tag, None) or fallback_date
    if time and date:
        return _combine(date, time)
    return None


def _as_datetime(value: dt.datetime | str) -> dt.datetime:
    return value if isinstance(value, dt.datetime) else _parse_dt(value)


# ── Reading ─────────────────────────────────────────────────────────────────


def _read_series(paths: Iterable[Path], series_uid: str | None) -> list:
    import pydicom
    from pydicom.errors import InvalidDicomError

    by_series: dict[str, list] = defaultdict(list)
    for p in paths:
        if not p.is_file():
            continue
        try:
            ds = pydicom.dcmread(p)
        except (InvalidDicomError, OSError):
            continue
        if getattr(ds, "Modality", None) != "PT":
            continue
        if getattr(ds, "SOPClassUID", "") == ENHANCED_PET_SOP_CLASS:
            raise ValueError(f"{p}: enhanced multi-frame PET is not supported")
        by_series[str(ds.SeriesInstanceUID)].append(ds)

    if not by_series:
        raise ValueError("no PET (Modality PT) DICOM files found")
    if series_uid is not None:
        if series_uid not in by_series:
            raise ValueError(f"series {series_uid} not found; found {sorted(by_series)}")
        return by_series[series_uid]
    if len(by_series) > 1:
        raise ValueError(
            f"{len(by_series)} PET series found; choose one with series_uid= {sorted(by_series)}"
        )
    return next(iter(by_series.values()))


def _frame_key_fn(slices: list):
    """How to tell which frame a slice belongs to."""
    first = slices[0]
    n_frames = int(getattr(first, "NumberOfTimeSlices", 1) or 1)
    n_slices = getattr(first, "NumberOfSlices", None)
    if n_frames == 1:
        return lambda ds: 0
    if n_slices and all(getattr(ds, "ImageIndex", None) for ds in slices):
        return lambda ds: (int(ds.ImageIndex) - 1) // int(n_slices)
    return lambda ds: _datetime(ds, "AcquisitionDateTime", "AcquisitionDate", "AcquisitionTime")


def _slice_geometry(ds) -> tuple[np.ndarray, np.ndarray]:
    iop = np.asarray(ds.ImageOrientationPatient, dtype=float)
    row, col = iop[:3], iop[3:]
    return row, col


def _assemble(slices: list) -> tuple[np.ndarray, ImageGeometry, list[list]]:
    """Scaled 4-D array (i, j, k, frame), geometry, and slices grouped by frame."""
    first = slices[0]
    row, col = _slice_geometry(first)
    for ds in slices:
        r, c = _slice_geometry(ds)
        if not (np.allclose(r, row, atol=1e-4) and np.allclose(c, col, atol=1e-4)):
            raise ValueError("slices have different orientations")
    normal = np.cross(row, col)

    key = _frame_key_fn(slices)
    groups: dict[Any, list] = defaultdict(list)
    for ds in slices:
        groups[key(ds)].append(ds)

    frames = []
    for group in groups.values():
        group.sort(key=lambda ds: float(np.dot(np.asarray(ds.ImagePositionPatient, float), normal)))
        frames.append(group)
    frames.sort(key=lambda g: _frame_start_dt(g) or dt.datetime.min)

    positions = [
        [float(np.dot(np.asarray(ds.ImagePositionPatient, float), normal)) for ds in g]
        for g in frames
    ]
    if len({len(p) for p in positions}) != 1:
        raise ValueError(f"frames have different slice counts: {[len(p) for p in positions]}")
    if not np.allclose(positions, positions[0], atol=1e-3):
        raise ValueError("frames do not share the same slice positions")
    pos = np.asarray(positions[0])
    if pos.size > 1:
        gaps = np.diff(pos)
        if np.any(gaps <= 1e-6):
            raise ValueError("two slices share one position (duplicate files?)")
        if not np.allclose(gaps, gaps.mean(), atol=1e-2):
            raise ValueError("slices are unevenly spaced; this reader needs a regular grid")
        dz = float(gaps.mean())
    else:
        dz = float(getattr(first, "SliceThickness", 1.0) or 1.0)

    ps = [float(x) for x in first.PixelSpacing]  # [between rows, between columns]
    rows, cols = int(first.Rows), int(first.Columns)
    data = np.empty((cols, rows, pos.size, len(frames)), dtype=np.float64)
    for f, group in enumerate(frames):
        for k, ds in enumerate(group):
            if (int(ds.Rows), int(ds.Columns)) != (rows, cols):
                raise ValueError("slices have different matrix sizes")
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            # pixel_array is [row, column]; index i runs along a row (column index)
            data[:, :, k, f] = ds.pixel_array.astype(np.float64).T * slope + intercept

    geometry = ImageGeometry(
        spacing=(ps[1], ps[0], dz),
        origin=tuple(float(x) for x in frames[0][0].ImagePositionPatient),
        direction=np.column_stack([row, col, normal]),
    )
    return data, geometry, frames


def _frame_start_dt(group: list) -> dt.datetime | None:
    times = [
        t
        for ds in group
        if (t := _datetime(ds, "AcquisitionDateTime", "AcquisitionDate", "AcquisitionTime"))
    ]
    return min(times) if times else None


# ── Metadata ────────────────────────────────────────────────────────────────


def _injection_dt(ds, override) -> dt.datetime | None:
    if override is not None:
        return _as_datetime(override)
    seq = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if not seq:
        return None
    item = seq[0]
    if getattr(item, "RadiopharmaceuticalStartDateTime", None):
        return _parse_dt(item.RadiopharmaceuticalStartDateTime)
    time = getattr(item, "RadiopharmaceuticalStartTime", None)
    date = getattr(ds, "SeriesDate", None) or getattr(ds, "StudyDate", None)
    return _combine(date, time) if time and date else None


def _radiopharmaceutical(ds, meta: dict[str, Any]) -> None:
    seq = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if not seq:
        return
    item = seq[0]
    name = getattr(item, "Radiopharmaceutical", None)
    if name:
        try:
            meta["TracerName"] = tracer(name).name
        except KeyError:
            meta["TracerName"] = str(name)
    codes = getattr(item, "RadionuclideCodeSequence", None)
    if codes and getattr(codes[0], "CodeMeaning", None):
        try:
            meta["TracerRadionuclide"] = radionuclide(codes[0].CodeMeaning).symbol
        except KeyError:
            meta["TracerRadionuclide"] = str(codes[0].CodeMeaning)
    elif meta.get("TracerName"):
        try:
            meta["TracerRadionuclide"] = tracer(meta["TracerName"]).radionuclide
        except KeyError:
            pass
    if getattr(item, "RadionuclideTotalDose", None):
        meta["InjectedRadioactivity"] = float(item.RadionuclideTotalDose) / 1e6
        meta["InjectedRadioactivityUnits"] = "MBq"
    if getattr(item, "RadionuclideHalfLife", None):
        meta["RadionuclideHalfLife"] = float(item.RadionuclideHalfLife)


def pet_dicom_to_nifti(
    dicom_dir: str | Path,
    output: str | Path,
    *,
    series_uid: str | None = None,
    injection_time: dt.datetime | str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Convert one PET DICOM series to NIfTI plus a PET-BIDS JSON sidecar.

    Parameters
    ----------
    dicom_dir
        Folder searched recursively for DICOM files (non-DICOM files skipped).
    output
        Output NIfTI path, e.g. ``.../sub-01/pet/sub-01_trc-FDG_pet.nii.gz``.
    series_uid
        Which series to convert when the folder holds several PET series.
    injection_time
        Overrides the DICOM radiopharmaceutical start time (``datetime`` or a
        DICOM DT string ``YYYYMMDDHHMMSS``).  Needed if the header lacks it.
    extra_metadata
        Sidecar keys to add or override (e.g. ``ModeOfAdministration``,
        ``InjectedMass``), for PET-BIDS fields DICOM does not carry.

    Returns
    -------
    dict
        ``path``, ``sidecar``, ``shape`` and ``missing_bids_keys`` (required
        PET-BIDS keys still absent).
    """
    dicom_dir = Path(dicom_dir)
    slices = _read_series(sorted(dicom_dir.rglob("*")), series_uid)
    data, geometry, frames = _assemble(slices)
    first = frames[0][0]

    injection = _injection_dt(first, injection_time)
    if injection is None:
        raise ValueError(
            "injection time unknown (no RadiopharmaceuticalStartDateTime/Time); "
            "pass injection_time='YYYYMMDDHHMMSS'"
        )

    starts, durations = [], []
    for group in frames:
        start = _frame_start_dt(group)
        if start is None:
            raise ValueError("a frame has no AcquisitionDateTime/AcquisitionTime")
        duration = getattr(group[0], "ActualFrameDuration", None)
        if duration is None:
            raise ValueError("a frame has no ActualFrameDuration")
        starts.append((start - injection).total_seconds())
        durations.append(float(duration) / 1000.0)

    meta: dict[str, Any] = {"Modality": "PT"}
    for dicom_key, bids_key in (
        ("Manufacturer", "Manufacturer"),
        ("ManufacturerModelName", "ManufacturersModelName"),
        ("SeriesDescription", "SeriesDescription"),
    ):
        if getattr(first, dicom_key, None):
            meta[bids_key] = str(getattr(first, dicom_key))

    units = str(getattr(first, "Units", "") or "")
    if units:
        meta["Units"] = DICOM_UNITS.get(units.upper(), units)
        if units.upper() != "BQML":
            logger.warning("PET units are %r, not BQML: SUV and kinetic models need Bq/mL", units)

    _radiopharmaceutical(first, meta)
    meta.update(
        {
            "TimeZero": injection.strftime("%H:%M:%S"),
            "InjectionStart": 0.0,
            "ScanStart": starts[0],
            "FrameTimesStart": starts,
            "FrameDuration": durations,
        }
    )
    if getattr(first, "PatientWeight", None):
        meta["BodyWeight"] = float(first.PatientWeight)
        meta["BodyWeightUnits"] = "kg"

    decay = str(getattr(first, "DecayCorrection", "") or "").upper()
    if decay == "NONE":
        meta["ImageDecayCorrected"] = False
    elif decay in ("START", "ADMIN"):
        if decay == "ADMIN":
            ref = injection
        elif getattr(first, "DecayCorrectionDateTime", None):
            ref = _parse_dt(first.DecayCorrectionDateTime)
        else:
            ref = _datetime(first, "SeriesDateTime", "SeriesDate", "SeriesTime")
            if ref is None:
                raise ValueError("DecayCorrection is START but the series start time is missing")
        meta["ImageDecayCorrected"] = True
        meta["ImageDecayCorrectionTime"] = (ref - injection).total_seconds()
        factors = [getattr(g[0], "DecayFactor", None) for g in frames]
        if all(f is not None for f in factors):
            meta["DecayCorrectionFactor"] = [float(f) for f in factors]
    elif decay:
        logger.warning("unrecognised DecayCorrection %r; ImageDecayCorrected not set", decay)

    if getattr(first, "ReconstructionMethod", None):
        meta["ReconMethodName"] = str(first.ReconstructionMethod)
    if getattr(first, "AttenuationCorrectionMethod", None):
        meta["AttenuationCorrection"] = str(first.AttenuationCorrectionMethod)
    meta.update(extra_metadata or {})

    out = data if data.shape[3] > 1 else data[..., 0]
    path = save_nifti(
        out,
        output,
        geometry=geometry,
        sidecar=meta,
        provenance=build_provenance(
            step="io.pet_dicom.pet_dicom_to_nifti",
            parameters={
                "dicom_dir": dicom_dir,
                "series_uid": str(first.SeriesInstanceUID),
                "n_files": len(slices),
                "injection_time": injection_time,
            },
            hash_inputs=False,
        ),
    )
    missing = [k for k in PET_BIDS_REQUIRED if k not in meta]
    if missing:
        logger.info("PET-BIDS keys to fill in by hand: %s", ", ".join(missing))
    return {"path": path, "sidecar": meta, "shape": out.shape, "missing_bids_keys": missing}
