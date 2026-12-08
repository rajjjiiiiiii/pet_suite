"""
Frame timing and frame averaging for dynamic PET.

Every 4-D PET image carries its frame timing in the PET-BIDS JSON sidecar:
``FrameTimesStart`` (seconds from ``TimeZero``, usually the injection) and
``FrameDuration`` (seconds), one entry per frame.  Code in pet_suite reads the
timing from there (or from explicit arguments), never assumes it.

:func:`average_frames` makes a static image from a dynamic one: the
duration-weighted mean of the frames inside a time window, e.g. 50–70 min
after injection for an amyloid SUVR image.  For frames ``i`` in the window::

    static = sum_i(frame_i * duration_i) / sum_i(duration_i)

which, for activity-concentration images, is the mean concentration over the
window (the same as one long frame covering it, apart from gaps).

Average decay-corrected frames: averaging uncorrected frames mixes activity
measured at different times.  The output sidecar keeps the input's metadata
(units, tracer, dose, weight, decay-correction state) and describes the window
as a single frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.core.io import derivative_name, load_image, load_sidecar, save_nifti
from pet_suite.core.provenance import build_provenance

# Frame edges closer than this (seconds) to a window edge count as on it, so
# timings rounded in the sidecar (e.g. 2999.9999) still select the right frames.
_EDGE_TOL_S = 1e-3

# Sidecar keys that describe individual frames: not carried to an averaged image.
_PER_FRAME_KEYS = frozenset(
    {"FrameTimesStart", "FrameDuration", "DecayCorrectionFactor", "AveragedFrames", "Provenance"}
)


@dataclass(frozen=True)
class FrameTiming:
    """Start and duration (seconds) of each frame of a dynamic PET image."""

    start: np.ndarray
    duration: np.ndarray

    def __post_init__(self) -> None:
        start = np.atleast_1d(np.asarray(self.start, dtype=float))
        duration = np.atleast_1d(np.asarray(self.duration, dtype=float))
        if start.ndim != 1 or start.shape != duration.shape:
            raise ValueError(
                f"frame starts and durations must be 1-D and the same length "
                f"(got {start.shape} and {duration.shape})"
            )
        if not (np.all(np.isfinite(start)) and np.all(np.isfinite(duration))):
            raise ValueError("frame timing contains non-finite values")
        if np.any(duration <= 0):
            raise ValueError("frame durations must be positive")
        if np.any(np.diff(start) <= 0):
            raise ValueError("frame starts must be strictly increasing")
        if np.any(start[:-1] + duration[:-1] > start[1:] + _EDGE_TOL_S):
            raise ValueError("frames overlap: a frame starts before the previous one ends")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "duration", duration)

    @property
    def n_frames(self) -> int:
        return int(self.start.size)

    @property
    def end(self) -> np.ndarray:
        """End time of each frame (seconds)."""
        return self.start + self.duration

    @property
    def mid(self) -> np.ndarray:
        """Mid-frame time of each frame (seconds)."""
        return self.start + self.duration / 2

    @classmethod
    def from_sidecar(cls, meta: Mapping[str, Any]) -> FrameTiming:
        """Read ``FrameTimesStart`` / ``FrameDuration`` from a PET-BIDS sidecar dict."""
        missing = [k for k in ("FrameTimesStart", "FrameDuration") if k not in meta]
        if missing:
            raise ValueError(f"sidecar has no {' or '.join(missing)}: frame timing is unknown")
        return cls(meta["FrameTimesStart"], meta["FrameDuration"])

    def select(self, start: float | None = None, end: float | None = None) -> np.ndarray:
        """
        Indices of the frames lying entirely inside ``[start, end]`` seconds.

        ``None`` leaves that side of the window open.  Frames that straddle a
        window edge are left out, so the window an image covers is never wider
        than asked for.
        """
        if start is not None and end is not None and float(start) >= float(end):
            raise ValueError(f"empty time window: start={start} end={end}")
        lo = -np.inf if start is None else float(start) - _EDGE_TOL_S
        hi = np.inf if end is None else float(end) + _EDGE_TOL_S
        return np.flatnonzero((self.start >= lo) & (self.end <= hi))


def frame_timing(
    image: str | Path | None = None,
    *,
    frame_start: Sequence[float] | None = None,
    frame_duration: Sequence[float] | None = None,
) -> FrameTiming:
    """
    Frame timing from explicit values, or else from ``image``'s JSON sidecar.

    Explicit ``frame_start`` and ``frame_duration`` (seconds) must be given
    together; they take precedence over the sidecar.
    """
    if (frame_start is None) != (frame_duration is None):
        raise ValueError("give frame_start and frame_duration together")
    if frame_start is not None:
        return FrameTiming(frame_start, frame_duration)
    if image is None:
        raise ValueError("no frame timing: give frame_start/frame_duration or an image path")
    return FrameTiming.from_sidecar(load_sidecar(image))


def _tracer_window(image: Path) -> tuple[float, float]:
    from pet_suite.core.tracers import tracer

    name = load_sidecar(image).get("TracerName")
    if not name:
        raise ValueError("tracer_window=True but the sidecar has no TracerName")
    window = tracer(name).suvr_window_s
    if window is None:
        raise ValueError(f"no standard SUVR window is known for {name!r}; give start and end")
    return window


def average_frames(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    start: float | None = None,
    end: float | None = None,
    frame_start: Sequence[float] | None = None,
    frame_duration: Sequence[float] | None = None,
    desc: str = "avg",
    tracer_window: bool = False,
) -> dict[str, Any]:
    """
    Duration-weighted mean of the frames of a dynamic PET image in a time window.

    Parameters
    ----------
    input_image
        4-D PET NIfTI (frames on the 4th axis).  A 3-D image is one frame.
    outdir
        Folder for the static image and its sidecar; ``None`` writes nothing.
    start, end
        Time window in seconds from ``TimeZero`` (as the frame times).  Only
        frames entirely inside it are used; ``None`` leaves a side open.
    frame_start, frame_duration
        Frame timing in seconds; default: read from the image's JSON sidecar.
    desc
        BIDS ``desc-`` label of the output file.
    tracer_window
        Use the tracer's standard SUVR window (from ``TracerName`` in the
        sidecar; see :data:`pet_suite.core.tracers.SUVR_WINDOW_SOURCES`)
        instead of ``start`` / ``end``.

    Returns
    -------
    dict
        ``image`` (3-D array), ``frames`` (indices used), ``window`` (start
        and end of the frames used, seconds), and ``path`` (output file, or
        ``None``).

    Raises
    ------
    ValueError
        If the timing does not match the image or no frame lies in the window.
    """
    name = derivative_name(input_image, desc)  # validates desc before any work
    input_image = Path(input_image)
    data, geometry = load_image(input_image, with_geometry=True)
    if data.ndim == 3:
        data = data[..., np.newaxis]
    if data.ndim != 4:
        raise ValueError(f"expected a 3-D or 4-D image, got {data.ndim}-D")

    if tracer_window:
        if start is not None or end is not None:
            raise ValueError("give either tracer_window=True or start/end, not both")
        start, end = _tracer_window(input_image)
    timing = frame_timing(input_image, frame_start=frame_start, frame_duration=frame_duration)
    if timing.n_frames != data.shape[3]:
        raise ValueError(f"image has {data.shape[3]} frames but the timing lists {timing.n_frames}")
    frames = timing.select(start, end)
    if frames.size == 0:
        raise ValueError(
            f"no frame lies entirely inside the window start={start} end={end} s "
            f"(frames span {timing.start[0]:g}–{timing.end[-1]:g} s)"
        )

    weights = timing.duration[frames]
    static = np.tensordot(data[..., frames], weights / weights.sum(), axes=([3], [0]))
    static = static.astype(np.float32)
    window = (float(timing.start[frames[0]]), float(timing.end[frames[-1]]))

    path = None
    if outdir is not None:
        source_meta = load_sidecar(input_image)
        # Everything about the scan carries over (units, tracer, dose, weight,
        # decay-correction state); per-frame keys are replaced or dropped.
        sidecar: dict[str, Any] = {k: v for k, v in source_meta.items() if k not in _PER_FRAME_KEYS}
        sidecar.update(
            {
                "FrameTimesStart": [window[0]],
                "FrameDuration": [window[1] - window[0]],
                "AveragedFrames": frames.tolist(),
                "Sources": [str(input_image)],
            }
        )
        path = save_nifti(
            static,
            Path(outdir) / name,
            geometry=geometry,
            sidecar=sidecar,
            provenance=build_provenance(
                step="preprocessing.frames.average_frames",
                inputs=[input_image],
                parameters={
                    "start": start,
                    "end": end,
                    "frame_start": frame_start,
                    "frame_duration": frame_duration,
                    "desc": desc,
                    "tracer_window": tracer_window,
                },
            ),
        )
    return {"image": static, "frames": frames, "window": window, "path": path}
