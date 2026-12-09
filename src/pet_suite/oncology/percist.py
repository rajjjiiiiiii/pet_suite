"""
PERCIST 1.0 response assessment (Wahl et al. 2009; O JH et al. 2016).

Each scan is measured with :func:`percist_scan`:

* liver reference: mean and SD of SUL in a 3 cm sphere in the right lobe (or a
  mask);
* measurability threshold ``1.5 × liver mean + 2 × liver SD``;
* target value: SULpeak of the hottest lesion — at follow-up it may be a
  different lesion from baseline.  Lesions are found with the PERCIST
  threshold unless given; a follow-up without lesions above threshold
  needs ``target`` (e.g. the baseline target region) to measure the residual
  uptake.

:func:`percist_response` compares two scans:

==========  ===================================================================
``CMR``     complete metabolic response: target SULpeak ≤ liver mean at
            follow-up (and no new lesions)
``PMR``     partial: SULpeak down by ≥ 30 % and ≥ 0.8 SUL units
``PMD``     progressive: SULpeak up by ≥ 30 % and ≥ 0.8 SUL units, or new
            lesions
``SMD``     stable: anything else
``NE``      not evaluable: baseline target below the measurability threshold
==========  ===================================================================

Quality checks are reported, not enforced: liver SUL mean should agree
within 20 % and 0.3 SUL units between scans, and the uptake time
(PET-BIDS ``ScanStart`` − ``InjectionStart``, when the sidecars have both)
within 15 minutes.  PERCIST is defined on SUL (lean-body-mass SUV); other
normalisations are flagged.  CMR in PERCIST also requires the target to be
indistinguishable from the blood pool, which a threshold cannot check: confirm
visually.  New lesions are a reader's call and are passed in.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.oncology.reference import LIVER_DIAMETER_MM, reference_region, reference_stats
from pet_suite.oncology.segmentation import percist_threshold, threshold_lesions

RESPONSE_PERCENT = 30.0
RESPONSE_ABSOLUTE = 0.8
LIVER_TOLERANCE_PERCENT = 20.0
LIVER_TOLERANCE_ABSOLUTE = 0.3
UPTAKE_TOLERANCE_MIN = 15.0


def percist_scan(
    image: np.ndarray,
    liver: np.ndarray,
    *,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    lesions: np.ndarray | None = None,
    target: np.ndarray | None = None,
    exclude: np.ndarray | None = None,
    min_volume_ml: float = 0.0,
) -> dict[str, Any]:
    """
    PERCIST measurements of one SUL image.

    Parameters
    ----------
    image
        3-D SUL array.
    liver
        Boolean liver reference mask.
    lesions
        Lesion labels; default: segmented at the PERCIST threshold.
    target
        Boolean region used when no lesion is found (e.g. the baseline target
        lesion on this grid).
    exclude
        Voxels never counted as lesion, nor in SUVpeak spheres.

    Returns
    -------
    dict
        ``liver_mean``, ``liver_sd``, ``threshold``, ``peak`` (target SULpeak),
        ``target_lesion`` (label, or None), ``measurable`` (peak ≥ threshold),
        ``n_lesions``, ``lesion_peaks`` (all lesions, hottest first),
        ``lesions`` (label image).
    """
    from pet_suite.oncology.metrics import suv_peak

    image = np.asarray(image, float)
    liv = reference_stats(image, liver)
    thr = percist_threshold(liv["mean"], liv["sd"])
    if lesions is None:
        lesions = threshold_lesions(
            image, spacing=spacing, method="fixed", threshold=thr, exclude=exclude,
            min_volume_ml=min_volume_ml,
        )["labels"]  # fmt: skip
    lesions = np.asarray(lesions)
    peaks = {
        int(k): suv_peak(image, lesions == k, spacing, exclude=exclude)["peak"]
        for k in np.unique(lesions)
        if k > 0
    }
    ordered = sorted(peaks.items(), key=lambda kv: -kv[1])
    if ordered:
        target_lesion, peak = ordered[0]
    elif target is not None and np.any(target):
        target_lesion, peak = None, suv_peak(image, np.asarray(target, bool), spacing)["peak"]
    else:
        target_lesion, peak = None, float("nan")
    return {
        "liver_mean": liv["mean"],
        "liver_sd": liv["sd"],
        "liver_n_voxels": liv["n_voxels"],
        "threshold": thr,
        "peak": float(peak),
        "target_lesion": target_lesion,
        "measurable": bool(np.isfinite(peak) and peak >= thr),
        "n_lesions": len(ordered),
        "lesion_peaks": [float(p) for _, p in ordered],
        "lesions": lesions,
    }


def percist_response(
    baseline: dict[str, Any],
    followup: dict[str, Any],
    *,
    new_lesions: bool = False,
) -> dict[str, Any]:
    """
    PERCIST category from two :func:`percist_scan` results.

    Returns ``category``, ``percent_change``, ``absolute_change`` (SUL),
    ``checks`` (liver stability, baseline measurability) and ``warnings``.
    """
    b, f = baseline["peak"], followup["peak"]
    warnings: list[str] = []
    dl = followup["liver_mean"] - baseline["liver_mean"]
    liver_ok = (
        abs(dl) <= LIVER_TOLERANCE_PERCENT / 100.0 * baseline["liver_mean"]
        and abs(dl) <= LIVER_TOLERANCE_ABSOLUTE
    )
    if not liver_ok:
        warnings.append(
            f"liver SUL mean changed by {dl:+.2f} ({100 * dl / baseline['liver_mean']:+.0f} %): more than "
            f"{LIVER_TOLERANCE_PERCENT:g} % or {LIVER_TOLERANCE_ABSOLUTE} SUL; check uptake time and calibration"
        )
    checks = {"liver_stable": bool(liver_ok), "baseline_measurable": bool(baseline["measurable"])}
    pct = 100.0 * (f - b) / b if np.isfinite(b) and b > 0 and np.isfinite(f) else float("nan")
    diff = f - b if np.isfinite(b) and np.isfinite(f) else float("nan")
    if new_lesions:
        category = "PMD"
    elif not baseline["measurable"]:
        category = "NE"
        warnings.append(
            "baseline target is below the measurability threshold (1.5 × liver mean + 2 SD)"
        )
    elif not np.isfinite(f):
        raise ValueError(
            "no follow-up lesion was found and no target region was given: pass the baseline "
            "target region (on the follow-up grid) to measure residual uptake"
        )
    elif f <= followup["liver_mean"]:
        category = "CMR"
        warnings.append(
            "CMR also requires the target to be indistinguishable from blood pool: confirm visually"
        )
    elif pct <= -RESPONSE_PERCENT and diff <= -RESPONSE_ABSOLUTE:
        category = "PMR"
    elif pct >= RESPONSE_PERCENT and diff >= RESPONSE_ABSOLUTE:
        category = "PMD"
    else:
        category = "SMD"
    return {
        "category": category,
        "percent_change": float(pct),
        "absolute_change": float(diff),
        "new_lesions": bool(new_lesions),
        "checks": checks,
        "warnings": warnings,
    }


def _scan_from_file(image, liver, liver_diameter_mm, lesions, target, exclude, min_volume_ml):
    from pet_suite.core.io import load_image, load_sidecar
    from pet_suite.oncology.segmentation import _mask

    data, geometry = load_image(image, with_geometry=True, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"PERCIST needs 3-D SUL images, got {data.ndim}-D")
    meta = load_sidecar(image)
    liver_mask = reference_region(
        data, liver, spacing=geometry.spacing, diameter_mm=liver_diameter_mm
    )
    scan = percist_scan(
        data,
        liver_mask,
        spacing=geometry.spacing,
        lesions=None if lesions is None else _mask(lesions, data.shape, "lesions").astype(np.int32),
        target=None if target is None else _mask(target, data.shape, "target") != 0,
        exclude=None if exclude is None else _mask(exclude, data.shape, "exclude") != 0,
        min_volume_ml=min_volume_ml,
    )
    scan["normalization"] = meta.get("SUVNormalization")
    # PET-BIDS: ScanStart and InjectionStart are seconds relative to TimeZero.
    start, inj = meta.get("ScanStart"), meta.get("InjectionStart")
    numeric = all(isinstance(v, (int, float)) for v in (start, inj))
    scan["uptake_time_min"] = (start - inj) / 60.0 if numeric else None
    return scan, geometry


def percist(
    baseline_image: str | Path,
    followup_image: str | Path,
    outdir: str | Path | None = None,
    *,
    baseline_liver: str | Path | Sequence[float],
    followup_liver: str | Path | Sequence[float],
    liver_diameter_mm: float = LIVER_DIAMETER_MM,
    baseline_lesions: str | Path | None = None,
    followup_lesions: str | Path | None = None,
    followup_target: str | Path | None = None,
    exclude_baseline: str | Path | None = None,
    exclude_followup: str | Path | None = None,
    new_lesions: bool = False,
    min_volume_ml: float = 0.0,
) -> dict[str, Any]:
    """
    PERCIST response between a baseline and a follow-up SUL image.

    Livers are masks or sphere centres (``"i,j,k"``) of ``liver_diameter_mm``.
    Lesions default to segmentation at each scan's PERCIST threshold.
    Writes ``<followup>_percist.json`` (both scans, the category and the
    checks).  Returns ``baseline``, ``followup``, ``response``, ``path``.
    """
    from pet_suite.core.provenance import build_provenance, write_provenance_json

    base, _ = _scan_from_file(baseline_image, baseline_liver, liver_diameter_mm, baseline_lesions, None,
                              exclude_baseline, min_volume_ml)  # fmt: skip
    fol, _ = _scan_from_file(followup_image, followup_liver, liver_diameter_mm, followup_lesions,
                             followup_target, exclude_followup, min_volume_ml)  # fmt: skip
    response = percist_response(base, fol, new_lesions=new_lesions)
    ub, uf = base["uptake_time_min"], fol["uptake_time_min"]
    if ub is not None and uf is not None:
        response["checks"]["uptake_time_consistent"] = bool(abs(uf - ub) <= UPTAKE_TOLERANCE_MIN)
        if abs(uf - ub) > UPTAKE_TOLERANCE_MIN:
            response["warnings"].append(
                f"uptake times differ by {uf - ub:+.0f} min (baseline {ub:.0f}, follow-up {uf:.0f}); "
                f"PERCIST asks for agreement within {UPTAKE_TOLERANCE_MIN:g} min"
            )
    for name, scan in (("baseline", base), ("follow-up", fol)):
        if scan["normalization"] not in (None, "SUL"):
            response["warnings"].append(
                f"{name} image is {scan['normalization']}, not SUL: PERCIST is defined on lean-body-mass SUV"
            )

    def public(scan):
        return {k: v for k, v in scan.items() if k != "lesions"}

    path = None
    if outdir is not None:
        name = Path(followup_image).name
        for suffix in (".nii.gz", ".nii"):
            name = name.removesuffix(suffix)
        path = Path(outdir) / f"{name.removesuffix('_pet')}_percist.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_provenance_json(
            path,
            {
                "Criteria": "PERCIST 1.0",
                "Baseline": public(base),
                "FollowUp": public(fol),
                "Response": response,
                "Provenance": build_provenance(
                    step="oncology.percist.percist",
                    inputs=[baseline_image, followup_image],
                    parameters={"liver_diameter_mm": liver_diameter_mm, "new_lesions": new_lesions,
                                "min_volume_ml": min_volume_ml},
                ),
            },
        )  # fmt: skip
    return {"baseline": base, "followup": fol, "response": response, "path": path}
