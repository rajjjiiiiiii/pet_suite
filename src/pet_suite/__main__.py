"""
pet_suite — command-line entry point.

Runnable as ``pet-suite <subcommand>`` or ``python -m pet_suite <subcommand>``.

Subcommands
-----------
  dicom    Convert a PET DICOM series to NIfTI + PET-BIDS JSON
  frames   Average the frames of a dynamic PET image over a time window
  decay    Apply, remove or re-reference decay correction
  suv      SUV image (body weight, lean body mass or body surface area)
  suvr     SUVR image against a reference region
  regions  Regional statistics table within a label image
  run      Run a YAML pipeline over a cohort (see ``pet_suite.pipeline``)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pet_suite._version import __version__

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _print_stats(label: str, arr) -> None:
    """Print min/max/mean for the primary output map."""
    import numpy as np

    a = np.asarray(arr, dtype=float)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        print(f"  {label}: (no finite voxels)")
    else:
        print(
            f"  {label}: min={finite.min():.4g}  max={finite.max():.4g}  "
            f"mean={finite.mean():.4g}  ({finite.size} finite voxels)"
        )


def _make_parent_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--outdir",
        default="output",
        metavar="DIR",
        help="Output directory (default: %(default)s).",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")
    return p


# ---------------------------------------------------------------------------
# Sub-parser builders
# ---------------------------------------------------------------------------


def _add_frames(sub, parent):
    p = sub.add_parser(
        "frames",
        parents=[parent],
        help="Average the frames of a dynamic PET image over a time window.",
        description=(
            "Duration-weighted mean of the frames lying entirely inside "
            "[--start, --end] seconds.  Frame timing comes from the PET-BIDS "
            "sidecar (FrameTimesStart, FrameDuration) unless given here."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  pet-suite frames sub-01_trc-PiB_pet.nii.gz --start 3000 --end 4200\n"
            "  pet-suite frames dyn.nii.gz --frame-start 0 300 600 --frame-duration 300 300 300"
        ),
    )
    p.add_argument("input", help="Path to the 4-D PET NIfTI file.")
    p.add_argument("--start", type=float, help="Window start, seconds (default: first frame).")
    p.add_argument("--end", type=float, help="Window end, seconds (default: last frame).")
    p.add_argument(
        "--frame-start", type=float, nargs="+", metavar="S", help="Frame start times (s)."
    )
    p.add_argument(
        "--frame-duration", type=float, nargs="+", metavar="S", help="Frame durations (s)."
    )
    p.add_argument("--desc", default="avg", help="BIDS desc- label (default: %(default)s).")
    p.add_argument(
        "--tracer-window",
        action="store_true",
        help="Use the tracer's standard SUVR window (from TracerName) instead of --start/--end.",
    )
    return p


def _add_dicom(sub, parent):
    p = sub.add_parser(
        "dicom",
        parents=[parent],
        help="Convert a PET DICOM series to NIfTI + PET-BIDS JSON.",
        description=(
            "Read one PET series (searched recursively) and write a 3-D/4-D NIfTI "
            "with a PET-BIDS sidecar: frame timing from injection, units, decay "
            "correction, tracer and dose.  --outdir receives the run's provenance."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example:\n"
            "  pet-suite dicom /data/dicom/sub01 bids/sub-01/pet/sub-01_trc-FDG_pet.nii.gz"
        ),
    )
    p.add_argument("dicom_dir", help="Folder holding the DICOM files.")
    p.add_argument("output", help="Output NIfTI path (.nii.gz).")
    p.add_argument("--series-uid", help="Series to convert if the folder holds several.")
    p.add_argument(
        "--injection-time",
        metavar="YYYYMMDDHHMMSS",
        help="Injection date/time, if the header lacks it or it is wrong.",
    )
    return p


def _add_decay(sub, parent):
    p = sub.add_parser(
        "decay",
        parents=[parent],
        help="Apply, remove or re-reference decay correction.",
        description=(
            "Bring a PET image to a decay-correction state.  The current state is "
            "read from the sidecar (ImageDecayCorrected, ImageDecayCorrectionTime)."
        ),
    )
    p.add_argument("input", help="PET NIfTI with a PET-BIDS sidecar.")
    p.add_argument(
        "--reference-time",
        type=float,
        default=0.0,
        help="Seconds from TimeZero to correct to (default: %(default)s = injection).",
    )
    p.add_argument("--remove", action="store_true", help="Remove decay correction instead.")
    p.add_argument("--half-life", type=float, help="Half-life in seconds (default: sidecar).")
    return p


def _add_suv(sub, parent):
    p = sub.add_parser(
        "suv",
        parents=[parent],
        help="SUV image (body weight, lean body mass or body surface area).",
        description=(
            "SUV from a decay-corrected PET image.  Dose and weight default to the "
            "sidecar (InjectedRadioactivity, BodyWeight); height and sex are needed "
            "for --normalization lbm (SUL) and height for bsa."
        ),
    )
    p.add_argument("input", help="Decay-corrected PET NIfTI with a PET-BIDS sidecar.")
    p.add_argument("--normalization", choices=["bw", "lbm", "bsa"], default="bw")
    p.add_argument("--dose", type=float, help="Injected dose (default: sidecar).")
    p.add_argument("--dose-units", default="MBq", help="Unit of --dose (default: %(default)s).")
    p.add_argument("--weight", type=float, help="Body weight in kg (default: sidecar).")
    p.add_argument("--height", type=float, help="Height in cm.")
    p.add_argument("--sex", choices=["M", "F"], help="Sex, for lean body mass.")
    p.add_argument("--lbm-formula", choices=["janmahasatian", "james"], default="janmahasatian")
    return p


def _add_suvr(sub, parent):
    p = sub.add_parser(
        "suvr",
        parents=[parent],
        help="SUVR image against a reference region.",
        description=(
            "Divide a static PET image by the mean of a reference region, given as a "
            "named region / label ids in a label image on the PET grid (--labels, "
            "--reference) or as a mask (--reference-mask)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  pet-suite suvr pib_avg.nii.gz --labels aseg_petgrid.nii.gz "
            "--reference whole_cerebellum\n"
            "  pet-suite suvr fdg.nii.gz --labels aseg.nii.gz --reference 16\n"
            "  pet-suite suvr pet.nii.gz --reference-mask ref.nii.gz --erode-mm 4"
        ),
    )
    p.add_argument("input", help="Static (3-D) PET NIfTI.")
    p.add_argument("--labels", help="Label image on the PET grid.")
    p.add_argument(
        "--reference",
        nargs="+",
        default=["cerebellar_gray"],
        help="Named region (cerebellar_gray, whole_cerebellum, brainstem, cerebral_white) "
        "or label ids (default: %(default)s).",
    )
    p.add_argument("--reference-mask", help="Binary reference mask on the PET grid.")
    p.add_argument("--erode-mm", type=float, default=0.0, help="Erode the reference (mm).")
    p.add_argument("--statistic", choices=["mean", "median"], default="mean")
    p.add_argument("--no-qc", action="store_true", help="Skip the QC overlay PNG.")
    return p


def _add_regions(sub, parent):
    p = sub.add_parser(
        "regions",
        parents=[parent],
        help="Regional statistics table within a label image.",
        description="Mean, SD, median, min, max, voxels and volume per label (TSV).",
    )
    p.add_argument("input", help="3-D image (SUV, SUVR, Bq/mL...).")
    p.add_argument("labels", help="Label image on the same grid.")
    p.add_argument("--label-table", help="BIDS *_dseg.tsv or FreeSurfer LUT naming the labels.")
    p.add_argument("--desc", help="Optional desc- label for the table name.")
    return p


def _add_run(sub):
    p = sub.add_parser(
        "run",
        help="Run a YAML pipeline over a cohort (BIDS dataset or subject list).",
        description=(
            "Run every step of a pipeline file for every subject/session.\n"
            "Finished steps are skipped on rerun unless their inputs or settings\n"
            "changed.  See `pet_suite.pipeline` for the file format."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("config", metavar="PIPELINE.yaml", help="Pipeline file.")
    p.add_argument(
        "--participant",
        nargs="+",
        metavar="LABEL",
        help="Only these subjects (with or without the 'sub-' prefix).",
    )
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Subjects to process at a time (-1: one per core; default %(default)s).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the pipeline and list what would run, without running it.",
    )
    p.add_argument("--force", action="store_true", help="Rerun finished steps.")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")


def build_parser() -> argparse.ArgumentParser:
    """Build and return the top-level argument parser."""
    parent = _make_parent_parser()
    parser = argparse.ArgumentParser(
        prog="pet-suite",
        description=(
            "pet_suite — quantitative PET processing.\n\n"
            "Run a subcommand with -h / --help for full usage, e.g.:\n"
            "  pet-suite frames --help      (or: python -m pet_suite frames --help)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"pet_suite {__version__}")
    sub = parser.add_subparsers(dest="subcommand", metavar="SUBCOMMAND")
    sub.required = True
    _add_dicom(sub, parent)
    _add_frames(sub, parent)
    _add_decay(sub, parent)
    _add_suv(sub, parent)
    _add_suvr(sub, parent)
    _add_regions(sub, parent)
    _add_run(sub)
    return parser


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def _run_frames(args: argparse.Namespace) -> None:
    import importlib

    frames = importlib.import_module("pet_suite.preprocessing.frames")
    result = frames.average_frames(
        args.input,
        args.outdir,
        start=args.start,
        end=args.end,
        frame_start=args.frame_start,
        frame_duration=args.frame_duration,
        desc=args.desc,
        tracer_window=args.tracer_window,
    )
    lo, hi = result["window"]
    print(f"  averaged {len(result['frames'])} frame(s), {lo:g}–{hi:g} s")
    _print_stats("static", result["image"])
    print(f"  output: {result['path']}")


def _run_dicom(args: argparse.Namespace) -> None:
    import importlib

    pet_dicom = importlib.import_module("pet_suite.io.pet_dicom")
    res = pet_dicom.pet_dicom_to_nifti(
        args.dicom_dir,
        args.output,
        series_uid=args.series_uid,
        injection_time=args.injection_time,
    )
    print(f"  output: {res['path']}  shape={res['shape']}")
    if res["missing_bids_keys"]:
        print(f"  PET-BIDS keys to fill in: {', '.join(res['missing_bids_keys'])}")


def _run_decay(args: argparse.Namespace) -> None:
    import importlib

    decay = importlib.import_module("pet_suite.preprocessing.decay")
    res = decay.set_decay_correction(
        args.input,
        args.outdir,
        corrected=not args.remove,
        reference_time=args.reference_time,
        half_life=args.half_life,
    )
    state = "removed" if args.remove else f"to {args.reference_time:g} s"
    print(
        f"  decay correction {state}; factors {res['factors'].min():.4g}–{res['factors'].max():.4g}"
    )
    print(f"  output: {res['path']}")


def _run_suv(args: argparse.Namespace) -> None:
    import importlib

    suv = importlib.import_module("pet_suite.quant.static.suv")
    res = suv.compute_suv(
        args.input,
        args.outdir,
        normalization=args.normalization,
        injected_dose=args.dose,
        injected_dose_units=args.dose_units,
        body_weight=args.weight,
        height_cm=args.height,
        sex=args.sex,
        lbm_formula=args.lbm_formula,
    )
    _print_stats(f"SUV ({res['units']})", res["image"])
    print(f"  output: {res['path']}")


def _run_suvr(args: argparse.Namespace) -> None:
    import importlib

    suvr = importlib.import_module("pet_suite.quant.static.suvr")
    ref = args.reference
    reference = ref[0] if len(ref) == 1 and not ref[0].isdigit() else [int(r) for r in ref]
    res = suvr.compute_suvr(
        args.input,
        args.outdir,
        labels=args.labels,
        reference=reference,
        reference_mask=args.reference_mask,
        erode_mm=args.erode_mm,
        statistic=args.statistic,
        qc=not args.no_qc,
    )
    r = res["reference"]
    print(
        f"  reference {args.statistic}: {r['value']:.6g} ({r['n_voxels']} voxels, CV {r['cv']:.1%})"
    )
    _print_stats("SUVR", res["image"])
    print(f"  output: {res['path']}")
    if res["qc_png"]:
        print(f"  QC: {res['qc_png']}")


def _run_regions(args: argparse.Namespace) -> None:
    import importlib

    regional = importlib.import_module("pet_suite.quant.static.regional")
    res = regional.regional_table(
        args.input, args.labels, args.outdir, label_table=args.label_table, desc=args.desc
    )
    print(f"  {len(res['table'])} regions -> {res['path']}")


def _run_pipeline(args: argparse.Namespace) -> None:
    import logging

    from pet_suite.pipeline import Pipeline, PipelineError, format_plan

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    pipe = Pipeline.from_yaml(args.config)
    if args.dry_run:
        plans = pipe.plan(args.participant)
        print(format_plan(plans))
        n_missing = sum(p.status == "missing" for p in plans)
        print(
            f"\n{len(plans)} step runs planned, {n_missing} with missing inputs "
            f"-> output: {pipe.output}"
        )
        return
    summary = pipe.run(args.participant, jobs=args.jobs, force=args.force)
    counts = summary["status"].value_counts().to_dict()
    print(f"\n{pipe.name}: " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    print(f"  summary: {pipe.output / 'pipeline_summary.tsv'}")
    if counts.get("failed"):
        raise PipelineError(f"{counts['failed']} step run(s) failed; see the summary")


_HANDLERS = {
    "dicom": _run_dicom,
    "frames": _run_frames,
    "decay": _run_decay,
    "suv": _run_suv,
    "suvr": _run_suvr,
    "regions": _run_regions,
    "run": _run_pipeline,
}


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


def _write_run_provenance(args: argparse.Namespace) -> None:
    """
    Record how this run was produced: ``<outdir>/provenance_<subcommand>.json``.

    Captures the suite version and git commit, every CLI argument, and a
    SHA-256 of each argument that points at an existing file.
    """
    from pet_suite.core.provenance import build_provenance, write_provenance_json

    params = {k: v for k, v in vars(args).items() if k != "verbose"}
    inputs = [v for v in params.values() if isinstance(v, str) and v and Path(v).is_file()]
    record = build_provenance(step=f"cli.{args.subcommand}", inputs=inputs, parameters=params)
    outdir = Path(getattr(args, "outdir", None) or ".")
    path = write_provenance_json(outdir / f"provenance_{args.subcommand}.json", record)
    print(f"  provenance: {path}")


def main(argv: list[str] | None = None) -> None:
    """
    Entry point for ``pet-suite`` / ``python -m pet_suite``.

    Parameters
    ----------
    argv:
        Argument list (defaults to ``sys.argv[1:]``).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    handler = _HANDLERS.get(args.subcommand)
    if handler is None:
        print(f"[pet_suite] ERROR: unknown subcommand {args.subcommand!r}", file=sys.stderr)
        sys.exit(1)

    try:
        handler(args)
        if args.subcommand != "run":  # pipelines write provenance per step
            _write_run_provenance(args)
    except KeyboardInterrupt:
        print("\n[pet_suite] Interrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        print(f"[pet_suite] ERROR in '{args.subcommand}': {exc}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
