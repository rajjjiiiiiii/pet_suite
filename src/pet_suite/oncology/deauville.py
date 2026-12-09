"""
Deauville five-point scale (Lugano classification; Barrington et al. 2014).

Lymphoma response is read visually by comparing residual uptake with the
mediastinal blood pool (MBP) and the liver:

===  =============================================================
1    no uptake above background
2    uptake ≤ mediastinum
3    uptake > mediastinum but ≤ liver
4    uptake moderately > liver
5    uptake markedly > liver, and/or new lesions
===  =============================================================

:func:`deauville_score` turns that into thresholds on measured values, as
in semi-quantitative studies: score 5 when the lesion exceeds
``factor`` × liver (default 2; values from 2 to 3 are in use), and score 1
only when there is no lesion or a ``background`` value is given and not
exceeded.  The lesion value defaults to SUVmax and the references to their
mean; both are options, and the choice moves lesions between scores 3 and 4.
qPET (Hasenclever et al. 2014), the lesion SUVpeak over the liver mean, is
reported alongside.

This is an aid to the visual read, not a replacement: "X" (uptake unlikely
to be lymphoma) and the clinical context are the reader's.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from pet_suite.oncology.reference import (
    BLOOD_POOL_DIAMETER_MM,
    LIVER_DIAMETER_MM,
    reference_region,
    reference_stats,
)

STATISTICS = ("max", "mean", "peak")
DEFAULT_FACTOR = 2.0


def deauville_score(
    value: float | None,
    mediastinum: float,
    liver: float,
    *,
    factor: float = DEFAULT_FACTOR,
    background: float | None = None,
    new_lesions: bool = False,
) -> int:
    """Deauville score of one lesion value against the reference values."""
    if factor <= 1:
        raise ValueError("factor (score 5 threshold, × liver) must be > 1")
    if new_lesions:
        return 5
    if value is None or not np.isfinite(value):
        return 1
    if background is not None and value <= background:
        return 1
    if value <= mediastinum:
        return 2
    if value <= liver:
        return 3
    if value <= factor * liver:
        return 4
    return 5


def deauville(
    input_image: str | Path,
    outdir: str | Path | None = None,
    *,
    lesions: str | Path | np.ndarray,
    mediastinum: str | Path | np.ndarray | Sequence[float],
    liver: str | Path | np.ndarray | Sequence[float],
    mediastinum_diameter_mm: float = BLOOD_POOL_DIAMETER_MM,
    liver_diameter_mm: float = LIVER_DIAMETER_MM,
    lesion_statistic: str = "max",
    reference_statistic: str = "mean",
    factor: float = DEFAULT_FACTOR,
    new_lesions: bool = False,
) -> dict[str, Any]:
    """
    Deauville score of every lesion and of the scan (the highest score).

    ``mediastinum`` and ``liver`` are masks or sphere centres (``"i,j,k"``;
    default diameters 10 and 30 mm).  ``lesions`` is a lesion label image
    (e.g. from :func:`pet_suite.oncology.segmentation.segment_lesions` on
    the residual masses); with no lesion the scan scores 1 unless
    ``new_lesions``.

    Writes ``<input>_deauville.tsv`` (one row per lesion) and a JSON
    sidecar with the references and the scan score.  Returns ``table``,
    ``score``, ``mediastinum``, ``liver``, ``warnings``, ``path``.
    """
    import pandas as pd

    from pet_suite.core.io import load_image, load_sidecar
    from pet_suite.core.provenance import build_provenance, write_provenance_json
    from pet_suite.oncology.metrics import lesion_stats, suv_peak
    from pet_suite.oncology.segmentation import _mask

    for name, stat in (
        ("lesion_statistic", lesion_statistic),
        ("reference_statistic", reference_statistic),
    ):
        if stat not in STATISTICS:
            raise ValueError(f"{name} must be one of {STATISTICS}")
    data, geometry = load_image(input_image, with_geometry=True, dtype=np.float64)
    if data.ndim != 3:
        raise ValueError(f"Deauville scoring needs a 3-D image, got {data.ndim}-D")
    lab = _mask(lesions, data.shape, "lesions").astype(np.int32)
    spacing = geometry.spacing

    def ref(region, diameter):
        m = reference_region(data, region, spacing=spacing, diameter_mm=diameter, within=lab == 0)
        stats = reference_stats(data, m)
        stats["peak"] = suv_peak(data, m, spacing)["peak"]
        return stats

    med = ref(mediastinum, mediastinum_diameter_mm)
    liv = ref(liver, liver_diameter_mm)
    m_val, l_val = med[reference_statistic], liv[reference_statistic]
    warnings = []
    if m_val >= l_val:
        warnings.append(
            f"mediastinum ({m_val:.2f}) is not below liver ({l_val:.2f}): score 3 cannot occur; "
            "check the reference regions"
        )
    stats = lesion_stats(data, lab, geometry=geometry)
    table = stats["table"][["lesion", "volume_ml", "max", "mean", "peak"]].copy()
    table["score"] = [
        deauville_score(v, m_val, l_val, factor=factor) for v in table[lesion_statistic]
    ]
    table["qPET"] = table["peak"] / liv["mean"]
    score = int(table["score"].max()) if len(table) else 1
    if new_lesions:
        score = 5
    path = None
    if outdir is not None:
        name = Path(input_image).name
        for suffix in (".nii.gz", ".nii"):
            name = name.removesuffix(suffix)
        path = Path(outdir) / f"{name.removesuffix('_pet')}_deauville.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, sep="\t", index=False, float_format="%.6g", na_rep="n/a")
        meta = load_sidecar(input_image)
        write_provenance_json(
            path.with_suffix(".json"),
            {
                "Scale": "Deauville five-point scale (Lugano 2014), semi-quantitative",
                "Score": score,
                "NewLesions": bool(new_lesions),
                "LesionStatistic": lesion_statistic,
                "ReferenceStatistic": reference_statistic,
                "Score5Factor": factor,
                "Mediastinum": med,
                "Liver": liv,
                "Units": meta.get("Units"),
                "SUVNormalization": meta.get("SUVNormalization"),
                "Warnings": warnings,
                "Provenance": build_provenance(
                    step="oncology.deauville.deauville",
                    inputs=[input_image] + [p for p in (lesions, mediastinum, liver)
                                            if isinstance(p, (str, Path)) and Path(p).exists()],
                    parameters={"lesion_statistic": lesion_statistic,
                                "reference_statistic": reference_statistic, "factor": factor,
                                "mediastinum_diameter_mm": mediastinum_diameter_mm,
                                "liver_diameter_mm": liver_diameter_mm, "new_lesions": new_lesions},
                ),
            },
        )  # fmt: skip
    return {
        "table": pd.DataFrame(table),
        "score": score,
        "mediastinum": med,
        "liver": liv,
        "warnings": warnings,
        "path": path,
    }
