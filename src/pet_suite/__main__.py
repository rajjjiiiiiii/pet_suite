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
  motion   Rigid inter-frame motion correction of dynamic PET
  smooth   Smooth to a common effective resolution (e.g. 8 mm FWHM)
  coreg    Rigid coregistration of a PET image to the subject's MRI
  template Register a T1w (or PET) image to a template
  warp     Apply a chain of transforms to an image
  labels2pet  Bring T1w-space labels or a template atlas onto the PET grid
  pvc      Partial-volume correction (GTM, Muller-Gartner, RBV, iterative Yang)
  tacs     Regional time-activity curves from a dynamic image
  kinetic  Fit a kinetic model to every region of a TAC table
  parametric  Voxel-wise kinetic parameter maps
  lesions  Lesion segmentation and metrics (SUVmax/peak/mean, MTV, TLG)
  percist  PERCIST 1.0 response between two SUL images
  deauville  Deauville score against mediastinum and liver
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


def _add_motion(sub, parent):
    p = sub.add_parser(
        "motion",
        parents=[parent],
        help="Rigid inter-frame motion correction of dynamic PET.",
        description=(
            "Register every frame (rigid, mutual information) to a reference and "
            "resample it.  Writes the corrected image and a motion table "
            "(parameters and framewise displacement per frame)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  pet-suite motion sub-01_trc-PiB_pet.nii.gz --start 120 --smooth 4\n"
            "  pet-suite motion dyn.nii.gz --reference last --early none"
        ),
    )
    p.add_argument("input", help="4-D PET NIfTI.")
    p.add_argument(
        "--reference",
        default="mean",
        help="'mean' (of the registered frames), 'last' or a frame index (default: mean).",
    )
    p.add_argument("--start", type=float, help="Do not register frames starting before (s).")
    p.add_argument("--early", choices=["nearest", "none"], default="nearest")
    p.add_argument("--smooth", type=float, help="FWHM (mm) for registration only.")
    p.add_argument("--mask", help="Mask on the PET grid that drives the registration.")
    p.add_argument("--interpolation", choices=["linear", "bspline", "sinc"], default="linear")
    return p


def _add_smooth(sub, parent):
    p = sub.add_parser(
        "smooth",
        parents=[parent],
        help="Smooth to a common effective resolution (e.g. 8 mm FWHM).",
        description="Gaussian kernel sqrt(target^2 - native^2) per axis.",
    )
    p.add_argument("input", help="3-D or 4-D PET NIfTI.")
    p.add_argument(
        "--native", type=float, nargs="+", required=True, help="Scanner FWHM, mm (1 or 3 values)."
    )
    p.add_argument(
        "--target", type=float, nargs="+", default=[8.0], help="Target FWHM (default: 8 mm)."
    )
    return p


def _add_coreg(sub, parent):
    p = sub.add_parser(
        "coreg",
        parents=[parent],
        help="Rigid coregistration of a PET image to the subject's MRI.",
        description=(
            "Writes <pet>_from-pet_to-T1w_mode-image_xfm.mat and the PET image "
            "on the MRI grid (space-T1w) for checking the fit."
        ),
    )
    p.add_argument("pet", help="3-D PET image (average the frames first).")
    p.add_argument("mri", help="The subject's MRI (usually T1w).")
    p.add_argument("--mri-mask", help="Mask on the MRI grid (e.g. brain).")
    p.add_argument("--affine", action="store_true", help="12 parameters instead of 6.")
    return p


def _add_template(sub, parent):
    p = sub.add_parser(
        "template",
        parents=[parent],
        help="Register a T1w (or PET) image to a template.",
        description=(
            "Writes composite transforms both ways "
            "(…_from-T1w_to-<space>_mode-image_xfm.h5 and the inverse) and the "
            "image in template space."
        ),
    )
    p.add_argument("image", help="Subject image (T1w, or static PET with --from-space pet).")
    p.add_argument("template", help="Template image.")
    p.add_argument("--space", default="MNI152", help="Template space label (default: %(default)s).")
    p.add_argument("--from-space", default="T1w", help="Subject space label (default: T1w).")
    p.add_argument("--type", default="SyN", choices=["SyN", "Affine", "Rigid"], dest="kind")
    p.add_argument("--mask", help="Mask on the subject image.")
    return p


def _transform_arg(inverse: bool):
    return lambda path: (path, inverse)


def _add_warp(sub, parent):
    p = sub.add_parser(
        "warp",
        parents=[parent],
        help="Apply a chain of transforms to an image.",
        description=(
            "Transforms are listed in the order the image travels; "
            "--inverse-transform uses a linear (.mat) transform backwards."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example (PET to MNI):\n"
            "  pet-suite warp pet.nii.gz mni.nii.gz -t pet_to_T1w.mat -t T1w_to_MNI.h5 "
            "--space MNI152"
        ),
    )
    p.add_argument("moving", help="Image to move (3-D or 4-D).")
    p.add_argument("reference", help="Image defining the output grid.")
    p.add_argument(
        "-t", "--transform", dest="transforms", action="append", type=_transform_arg(False)
    )
    p.add_argument(
        "-i", "--inverse-transform", dest="transforms", action="append", type=_transform_arg(True)
    )
    p.add_argument(
        "--interpolation",
        choices=["linear", "nearest", "label", "bspline", "sinc"],
        default="linear",
    )
    p.add_argument("--space", help="Name the output space-<SPACE> (default: desc-warped).")
    return p


def _add_labels2pet(sub, parent):
    p = sub.add_parser(
        "labels2pet",
        parents=[parent],
        help="Bring T1w-space labels or a template atlas onto the PET grid.",
        description="Nearest-label resampling through the PET-to-T1w transform (backwards).",
    )
    p.add_argument("labels", help="Label image in T1w space (or template space).")
    p.add_argument("pet", help="PET image defining the grid.")
    p.add_argument("--pet-to-t1", required=True, help="Transform from `pet-suite coreg`.")
    p.add_argument(
        "--template-to-t1", help="Inverse transform from `pet-suite template` (atlas labels)."
    )
    return p


def _add_pvc(sub, parent):
    p = sub.add_parser(
        "pvc",
        parents=[parent],
        help="Partial-volume correction (GTM, Muller-Gartner, RBV, iterative Yang).",
        description=(
            "Correct a 3-D PET image for partial-volume effects with a label image on "
            "the PET grid (every region with activity labelled; label 0 is the "
            "background region) and a Gaussian PSF.  gtm writes a regional table; "
            "mg, rbv and iy write images."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  pet-suite pvc suvr.nii.gz aparc+aseg_petgrid.nii.gz --fwhm 8 "
            "--label-table FreeSurferColorLUT.txt\n"
            "  pet-suite pvc suvr.nii.gz aseg_petgrid.nii.gz --method rbv --fwhm 5 5 6"
        ),
    )
    p.add_argument("input", help="3-D PET image.")
    p.add_argument("labels", help="Label image on the PET grid.")
    p.add_argument("--method", choices=["gtm", "mg", "rbv", "iy"], default="gtm")
    p.add_argument(
        "--fwhm",
        type=float,
        nargs="+",
        help="PSF FWHM, mm (1 or 3 values; default: EffectiveResolutionFWHM_mm in the sidecar).",
    )
    p.add_argument("--label-table", help="Names for the GTM table (dseg.tsv or FreeSurfer LUT).")
    p.add_argument(
        "--gm", nargs="+", default=["cortex"], help="MG grey matter: 'cortex' or label ids."
    )
    p.add_argument("--min-gm", type=float, default=0.1, help="MG: smallest blurred GM fraction.")
    p.add_argument("--iterations", type=int, default=10, help="Iterative Yang iterations.")
    return p


_KINETIC_METHODS = ["1tc", "2tc", "2tci", "patlak", "logan", "ma1",
                    "logan_ref", "mrtm", "mrtm2", "srtm", "srtm2"]  # fmt: skip


def _add_tacs(sub, parent):
    p = sub.add_parser(
        "tacs",
        parents=[parent],
        help="Regional time-activity curves from a dynamic image.",
        description="Mean of every frame in each label (TSV, one row per frame).",
    )
    p.add_argument("input", help="4-D dynamic PET image with frame timing.")
    p.add_argument("labels", help="Label image on the PET grid.")
    p.add_argument("--label-table", help="dseg.tsv or FreeSurfer LUT naming the labels.")
    p.add_argument("--desc", help="Optional desc- label for the table name.")
    return p


def _kinetic_common(p):
    p.add_argument("--method", choices=_KINETIC_METHODS, required=True)
    p.add_argument("--blood", nargs="+", help="PET-BIDS *_blood.tsv file(s) (plasma methods).")
    p.add_argument("--t-star", type=float, help="Start of the linear phase, minutes.")
    p.add_argument("--k2-ref", type=float, help="Reference efflux k2', 1/min (MRTM2, SRTM2).")
    p.add_argument("--weights", choices=["duration", "uniform"], default="duration")


def _add_kinetic(sub, parent):
    p = sub.add_parser(
        "kinetic",
        parents=[parent],
        help="Fit a kinetic model to every region of a TAC table.",
        description=(
            "Compartment models (1tc, 2tc, 2tci), graphical methods (patlak, logan, ma1) "
            "with a plasma input, or reference-tissue methods (logan_ref, mrtm, mrtm2, "
            "srtm, srtm2) with --reference.  Times in minutes, rates in 1/min."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  pet-suite kinetic sub-01_trc-X_tacs.tsv --method 2tc --blood sub-01_blood.tsv\n"
            "  pet-suite kinetic tacs.tsv --method srtm --reference Left-Cerebellum-Cortex"
        ),
    )
    p.add_argument("tacs", help="TAC table from `pet-suite tacs`.")
    _kinetic_common(p)
    p.add_argument("--reference", help="Reference region column (reference methods).")
    p.add_argument("--regions", nargs="+", help="Columns to fit (default: all).")
    p.add_argument("--fixed-vb", type=float, help="Fix the blood volume instead of fitting it.")
    return p


def _add_parametric(sub, parent):
    p = sub.add_parser(
        "parametric",
        parents=[parent],
        help="Voxel-wise kinetic parameter maps.",
        description="patlak, logan, ma1 (with --blood) or logan_ref, mrtm, mrtm2, srtm, "
        "srtm2 (with --reference-mask); one NIfTI map per parameter.",
    )
    p.add_argument("input", help="4-D decay-corrected dynamic PET image.")
    _kinetic_common(p)
    p.add_argument("--reference-mask", help="Reference region mask on the PET grid.")
    p.add_argument("--mask", help="Voxels to fit (default: positive frame sum).")
    return p


def _add_lesions(sub, parent):
    p = sub.add_parser(
        "lesions",
        parents=[parent],
        help="Lesion segmentation and metrics on an SUV image.",
        description=(
            "Threshold segmentation (fixed SUV, % of SUVmax within VOIs, PERCIST or "
            "liver-based), connected lesions, and per-lesion SUVmax, SUVmean, SUVpeak, "
            "MTV and TLG with total MTV, TLG and Dmax."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  pet-suite lesions suv.nii.gz --method fixed --threshold 4 --exclude brain.nii.gz\n"
            "  pet-suite lesions suv.nii.gz --method percent_max --threshold 41 --voi boxes.nii.gz\n"
            "  pet-suite lesions sul.nii.gz --method percist --liver 60,80,45"
        ),
    )
    p.add_argument("input", help="3-D SUV (or SUL) image.")
    p.add_argument(
        "--method", choices=["fixed", "percent_max", "percist", "liver"], default="fixed"
    )
    p.add_argument("--threshold", type=float, help="SUV, %% of SUVmax, or x liver mean.")
    p.add_argument("--voi", help="Label image of volumes of interest (percent_max).")
    p.add_argument("--liver", help="Liver mask, or sphere centre 'i,j,k' (voxel indices).")
    p.add_argument("--liver-diameter-mm", type=float, default=30.0)
    p.add_argument("--within", help="Search only within this mask.")
    p.add_argument("--exclude", help="Mask of voxels that are never lesion.")
    p.add_argument("--min-volume-ml", type=float, default=0.0)
    p.add_argument("--connectivity", type=int, choices=[6, 18, 26], default=26)
    p.add_argument("--no-qc", action="store_true", help="Skip the QC overlay PNG.")
    return p


def _add_percist(sub, parent):
    p = sub.add_parser(
        "percist",
        parents=[parent],
        help="PERCIST 1.0 response between two SUL images.",
        description=(
            "Liver reference, measurability threshold and hottest-lesion SULpeak at each "
            "scan; CMR, PMR, SMD, PMD or NE.  Livers are masks or sphere centres 'i,j,k'."
        ),
    )
    p.add_argument("baseline", help="Baseline SUL image.")
    p.add_argument("followup", help="Follow-up SUL image.")
    p.add_argument("--baseline-liver", required=True)
    p.add_argument("--followup-liver", required=True)
    p.add_argument("--liver-diameter-mm", type=float, default=30.0)
    p.add_argument("--baseline-lesions", help="Lesion labels (default: PERCIST threshold).")
    p.add_argument("--followup-lesions", help="Lesion labels (default: PERCIST threshold).")
    p.add_argument("--followup-target", help="Region measured if no follow-up lesion is found.")
    p.add_argument("--exclude-baseline", help="Mask of voxels never counted as lesion.")
    p.add_argument("--exclude-followup", help="Mask of voxels never counted as lesion.")
    p.add_argument("--new-lesions", action="store_true", help="New lesions at follow-up (PMD).")
    p.add_argument("--min-volume-ml", type=float, default=0.0)
    return p


def _add_deauville(sub, parent):
    p = sub.add_parser(
        "deauville",
        parents=[parent],
        help="Deauville five-point score against mediastinum and liver.",
        description="Semi-quantitative Deauville score per lesion and for the scan, with qPET.",
    )
    p.add_argument("input", help="3-D SUV image.")
    p.add_argument("--lesions", required=True, help="Lesion label image.")
    p.add_argument("--mediastinum", required=True, help="Blood-pool mask or sphere centre 'i,j,k'.")
    p.add_argument("--liver", required=True, help="Liver mask or sphere centre 'i,j,k'.")
    p.add_argument("--mediastinum-diameter-mm", type=float, default=10.0)
    p.add_argument("--liver-diameter-mm", type=float, default=30.0)
    p.add_argument("--lesion-statistic", choices=["max", "mean", "peak"], default="max")
    p.add_argument("--reference-statistic", choices=["max", "mean", "peak"], default="mean")
    p.add_argument("--factor", type=float, default=2.0, help="Score 5 above factor x liver.")
    p.add_argument("--new-lesions", action="store_true")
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
    _add_motion(sub, parent)
    _add_smooth(sub, parent)
    _add_coreg(sub, parent)
    _add_template(sub, parent)
    _add_warp(sub, parent)
    _add_labels2pet(sub, parent)
    _add_pvc(sub, parent)
    _add_tacs(sub, parent)
    _add_kinetic(sub, parent)
    _add_parametric(sub, parent)
    _add_lesions(sub, parent)
    _add_percist(sub, parent)
    _add_deauville(sub, parent)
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


def _run_motion(args: argparse.Namespace) -> None:
    import importlib

    motion = importlib.import_module("pet_suite.preprocessing.motion")
    ref = args.reference
    reference = int(ref) if ref.lstrip("-").isdigit() else ref
    res = motion.correct_motion(
        args.input,
        args.outdir,
        reference=reference,
        start=args.start,
        early=args.early,
        smooth_fwhm_mm=args.smooth,
        mask=args.mask,
        interpolation=args.interpolation,
    )
    fd = res["fd"]
    print(
        f"  {int(res['registered'].sum())}/{len(fd)} frames registered; "
        f"FD mean {fd.mean():.3f} mm, max {fd.max():.3f} mm"
    )
    print(f"  output: {res['path']}")
    print(f"  motion: {res['motion_path']}")


def _run_smooth(args: argparse.Namespace) -> None:
    import importlib

    smoothing = importlib.import_module("pet_suite.preprocessing.smoothing")

    def one_or_three(v):
        return v[0] if len(v) == 1 else v

    res = smoothing.smooth_to_resolution(
        args.input,
        args.outdir,
        native_fwhm_mm=one_or_three(args.native),
        target_fwhm_mm=one_or_three(args.target),
    )
    kernel = ", ".join(f"{k:.2f}" for k in res["kernel_fwhm_mm"])
    print(f"  kernel FWHM: {kernel} mm")
    print(f"  output: {res['path']}")


def _run_coreg(args: argparse.Namespace) -> None:
    import importlib

    reg = importlib.import_module("pet_suite.registration.registration")
    res = reg.coregister(
        args.pet,
        args.mri,
        args.outdir,
        fixed_mask=args.mri_mask,
        type_of_transform="Affine" if args.affine else "Rigid",
    )
    t, r = res["parameters"][:3], res["parameters"][3:]
    print(
        "  translation (mm): " + " ".join(f"{v:.2f}" for v in t)
        + "   rotation (deg): " + " ".join(f"{v:.2f}" for v in r * 180 / 3.141592653589793)
    )  # fmt: skip
    print(f"  transform: {res['transform']}")
    print(f"  PET on MRI grid: {res['path']}")


def _run_template(args: argparse.Namespace) -> None:
    import importlib

    reg = importlib.import_module("pet_suite.registration.registration")
    res = reg.register_to_template(
        args.image,
        args.template,
        args.outdir,
        type_of_transform=args.kind,
        mask=args.mask,
        from_space=args.from_space,
        space=args.space,
    )
    print(f"  forward: {res['forward']}")
    print(f"  inverse: {res['inverse']}")
    print(f"  output: {res['path']}")


def _run_warp(args: argparse.Namespace) -> None:
    import importlib

    if not args.transforms:
        raise ValueError("give at least one --transform / --inverse-transform")
    reg = importlib.import_module("pet_suite.registration.registration")
    res = reg.apply_transforms(
        args.moving,
        args.reference,
        args.transforms,
        args.outdir,
        interpolation=args.interpolation,
        space=args.space,
    )
    print(f"  output: {res['path']}")


def _run_labels2pet(args: argparse.Namespace) -> None:
    import importlib

    reg = importlib.import_module("pet_suite.registration.registration")
    res = reg.labels_to_pet(
        args.labels,
        args.pet,
        args.outdir,
        pet_to_t1=args.pet_to_t1,
        template_to_t1=args.template_to_t1,
    )
    if res["lost_labels"]:
        print(f"  labels lost on the PET grid: {res['lost_labels']}")
    print(f"  output: {res['path']}")


def _run_pvc(args: argparse.Namespace) -> None:
    import importlib

    fwhm = None if args.fwhm is None else (args.fwhm[0] if len(args.fwhm) == 1 else args.fwhm)
    if args.method == "gtm":
        gtm = importlib.import_module("pet_suite.pvc.gtm")
        res = gtm.gtm(
            args.input, args.labels, args.outdir, fwhm_mm=fwhm, label_table=args.label_table
        )
        cols = ["region", "label", "n_voxels", "observed", "corrected", "recovery"]
        print(res["table"][cols].to_string(index=False, float_format="%.4g"))
        print(f"  GTM condition number: {res['condition']:.3g}")
        print(f"  output: {res['path']}")
        return
    vw = importlib.import_module("pet_suite.pvc.voxelwise")
    if args.method == "mg":
        gm = (
            args.gm[0]
            if len(args.gm) == 1 and not args.gm[0].isdigit()
            else [int(g) for g in args.gm]
        )
        res = vw.muller_gartner(
            args.input, args.labels, args.outdir, fwhm_mm=fwhm, gm=gm, min_gm=args.min_gm
        )
    elif args.method == "rbv":
        res = vw.rbv(args.input, args.labels, args.outdir, fwhm_mm=fwhm)
    else:
        res = vw.iterative_yang(
            args.input, args.labels, args.outdir, fwhm_mm=fwhm, iterations=args.iterations
        )
        print(f"  last relative change of regional means: {res['change'][-1]:.2e}")
    _print_stats(args.method.upper(), res["image"])
    print(f"  output: {res['path']}")


def _run_tacs(args: argparse.Namespace) -> None:
    import importlib

    tac = importlib.import_module("pet_suite.quant.kinetic.tac")
    res = tac.regional_tacs(
        args.input, args.labels, args.outdir, label_table=args.label_table, desc=args.desc
    )
    print(f"  {res['table'].shape[1] - 2} regions x {len(res['table'])} frames -> {res['path']}")


def _run_kinetic(args: argparse.Namespace) -> None:
    import importlib

    fit = importlib.import_module("pet_suite.quant.kinetic.fit")
    res = fit.kinetic_table(
        args.tacs,
        args.method,
        args.outdir,
        blood=args.blood,
        reference_region=args.reference,
        regions=args.regions,
        t_star=args.t_star,
        k2_ref=args.k2_ref,
        fit_vb=args.fixed_vb is None,
        vB=args.fixed_vb or 0.0,
        weights=args.weights,
    )
    cols = [c for c in res["table"].columns if not c.endswith("_se") and c != "aic"]
    print(res["table"][cols].to_string(index=False, float_format="%.4g"))
    print(f"  output: {res['path']}")


def _run_parametric(args: argparse.Namespace) -> None:
    import importlib

    fit = importlib.import_module("pet_suite.quant.kinetic.fit")
    res = fit.parametric_maps(
        args.input,
        args.method,
        args.outdir,
        blood=args.blood,
        reference_mask=args.reference_mask,
        mask=args.mask,
        t_star=args.t_star,
        k2_ref=args.k2_ref,
        weights=args.weights,
    )
    for key, arr in res["maps"].items():
        _print_stats(key, arr)
        print(f"  output: {res['paths'][key]}")


def _run_lesions(args: argparse.Namespace) -> None:
    import importlib

    seg = importlib.import_module("pet_suite.oncology.segmentation")
    res = seg.segment_lesions(
        args.input,
        args.outdir,
        method=args.method,
        threshold=args.threshold,
        voi=args.voi,
        liver=args.liver,
        liver_diameter_mm=args.liver_diameter_mm,
        within=args.within,
        exclude=args.exclude,
        min_volume_ml=args.min_volume_ml,
        connectivity=args.connectivity,
        qc=not args.no_qc,
    )
    s = res["summary"]
    cols = ["lesion", "volume_ml", "max", "mean", "peak", "TLG"]
    print(res["table"][cols].head(20).to_string(index=False, float_format="%.3g"))
    print(
        f"  {s['n_lesions']} lesion(s); total MTV {s['total_volume_ml']:.2f} mL, "
        f"TLG {s['total_TLG']:.2f}, Dmax {s['Dmax_mm']:.1f} mm"
    )
    print(f"  output: {res['path']}\n  table: {res['table_path']}")


def _run_percist(args: argparse.Namespace) -> None:
    import importlib

    pc = importlib.import_module("pet_suite.oncology.percist")
    res = pc.percist(
        args.baseline,
        args.followup,
        args.outdir,
        baseline_liver=args.baseline_liver,
        followup_liver=args.followup_liver,
        liver_diameter_mm=args.liver_diameter_mm,
        baseline_lesions=args.baseline_lesions,
        followup_lesions=args.followup_lesions,
        followup_target=args.followup_target,
        exclude_baseline=args.exclude_baseline,
        exclude_followup=args.exclude_followup,
        new_lesions=args.new_lesions,
        min_volume_ml=args.min_volume_ml,
    )
    r = res["response"]
    for name in ("baseline", "followup"):
        sc = res[name]
        print(
            f"  {name:9s} SULpeak {sc['peak']:.2f}  liver {sc['liver_mean']:.2f} ± "
            f"{sc['liver_sd']:.2f}  threshold {sc['threshold']:.2f}  lesions {sc['n_lesions']}"
        )
    print(
        f"  PERCIST: {r['category']}  ({r['percent_change']:+.1f} %, {r['absolute_change']:+.2f} SUL)"
    )
    for w in r["warnings"]:
        print(f"  warning: {w}")
    print(f"  output: {res['path']}")


def _run_deauville(args: argparse.Namespace) -> None:
    import importlib

    dv = importlib.import_module("pet_suite.oncology.deauville")
    res = dv.deauville(
        args.input,
        args.outdir,
        lesions=args.lesions,
        mediastinum=args.mediastinum,
        liver=args.liver,
        mediastinum_diameter_mm=args.mediastinum_diameter_mm,
        liver_diameter_mm=args.liver_diameter_mm,
        lesion_statistic=args.lesion_statistic,
        reference_statistic=args.reference_statistic,
        factor=args.factor,
        new_lesions=args.new_lesions,
    )
    print(res["table"].to_string(index=False, float_format="%.3g"))
    stat = args.reference_statistic
    print(
        f"  mediastinum {res['mediastinum'][stat]:.2f}, liver {res['liver'][stat]:.2f} ({stat}); "
        f"Deauville score {res['score']}"
    )
    for w in res["warnings"]:
        print(f"  warning: {w}")
    print(f"  output: {res['path']}")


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
    "motion": _run_motion,
    "smooth": _run_smooth,
    "coreg": _run_coreg,
    "template": _run_template,
    "warp": _run_warp,
    "labels2pet": _run_labels2pet,
    "pvc": _run_pvc,
    "tacs": _run_tacs,
    "kinetic": _run_kinetic,
    "parametric": _run_parametric,
    "lesions": _run_lesions,
    "percist": _run_percist,
    "deauville": _run_deauville,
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
