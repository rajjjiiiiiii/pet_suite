"""
pet_suite — command-line entry point.

Runnable as ``pet-suite <subcommand>`` or ``python -m pet_suite <subcommand>``.

Subcommands
-----------
  frames   Average the frames of a dynamic PET image over a time window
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
    _add_frames(sub, parent)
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
    )
    lo, hi = result["window"]
    print(f"  averaged {len(result['frames'])} frame(s), {lo:g}–{hi:g} s")
    _print_stats("static", result["image"])
    print(f"  output: {result['path']}")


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
    "frames": _run_frames,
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
