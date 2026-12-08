"""pet_suite.pipeline: YAML pipelines over a BIDS-style cohort."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import yaml

from pet_suite.__main__ import main
from pet_suite.core.io import ImageGeometry, save_nifti
from pet_suite.pipeline import Pipeline, PipelineError, Unit

STARTS = [0, 60, 300, 1800, 3000, 3300]
DURATIONS = [60, 240, 1500, 1200, 300, 300]


def _write_pet(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_nifti(
        arr,
        path,
        geometry=ImageGeometry((2, 2, 3)),
        sidecar={"FrameTimesStart": STARTS, "FrameDuration": DURATIONS, "Units": "Bq/mL"},
        provenance=False,
    )


@pytest.fixture
def bids(tmp_path):
    """sub-01 and sub-02 with FDG + PiB; sub-03 has no PiB; sub-04 has two sessions."""
    rng = np.random.default_rng(0)
    shape = (6, 6, 2, len(STARTS))
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.9.0"}')
    for sub, sessions in [("01", [""]), ("02", [""]), ("03", [""]), ("04", ["ses-a", "ses-b"])]:
        for ses in sessions:
            d = root / f"sub-{sub}" / ses / "pet"
            prefix = f"sub-{sub}" + (f"_{ses}" if ses else "")
            _write_pet(d / f"{prefix}_trc-FDG_pet.nii.gz", rng.uniform(1e3, 5e3, shape))
            if sub != "03":
                _write_pet(d / f"{prefix}_trc-PiB_pet.nii.gz", rng.uniform(1e3, 5e3, shape))
    return root


def _config(root, **extra):
    cfg = {
        "name": "test",
        "root": str(root),
        "steps": [
            {
                "name": "fdg",
                "function": "preprocessing.frames.average_frames",
                "inputs": {"input_image": "{subject_dir}/pet/{prefix}_*FDG_pet.nii.gz"},
                "params": {"start": 3000, "end": 3600},
            },
            {
                "name": "pib",
                "function": "preprocessing.frames.average_frames",
                "inputs": {"input_image": "{subject_dir}/pet/{prefix}_trc-PiB_pet.nii.gz"},
                "params": {"start": 1800, "end": 3600},
            },
        ],
    }
    cfg.update(extra)
    path = root.parent / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_discovers_subjects_and_sessions(bids):
    pipe = Pipeline.from_yaml(_config(bids))
    assert pipe.output == bids / "derivatives" / "pet-suite"
    assert [u.label for u in pipe.units()] == [
        "sub-01",
        "sub-02",
        "sub-03",
        "sub-04/ses-a",
        "sub-04/ses-b",
    ]
    assert [u.label for u in pipe.units(["02", "sub-04"])] == [
        "sub-02",
        "sub-04/ses-a",
        "sub-04/ses-b",
    ]
    with pytest.raises(PipelineError, match="sub-99"):
        pipe.units(["99"])


def test_plan_fills_templates_and_flags_missing(bids):
    plans = Pipeline.from_yaml(_config(bids)).plan(["03", "04"])
    by = {(p.unit.label, p.step.name): p for p in plans}
    fdg = by["sub-04/ses-a", "fdg"]
    assert fdg.kwargs["input_image"].endswith("sub-04/ses-a/pet/sub-04_ses-a_trc-FDG_pet.nii.gz")
    assert fdg.kwargs["outdir"].endswith("derivatives/pet-suite/sub-04/ses-a/fdg")
    assert by["sub-03", "pib"].status == "missing"
    assert by["sub-03", "fdg"].status == "ready"


@pytest.mark.parametrize(
    "step, message",
    [
        ({"function": "preprocessing.nope.calculate"}, "cannot import"),
        (
            {"function": "preprocessing.frames.average_frames", "params": {"bogus": 1}},
            "bogus",
        ),
        ({"function": "preprocessing.frames.average_frames"}, "missing a required"),
    ],
)
def test_invalid_steps_fail_before_running(bids, step, message):
    pipe = Pipeline.from_dict({"root": str(bids), "steps": [step]})
    with pytest.raises(PipelineError, match=message):
        pipe.plan()


def test_bad_config_is_rejected(bids):
    with pytest.raises(PipelineError, match="unknown placeholder"):
        Pipeline.from_dict(
            {"root": str(bids), "steps": [{"function": "x.y", "inputs": {"a": "{subjct}/x"}}]}
        )
    with pytest.raises(PipelineError, match="duplicate step"):
        Pipeline.from_dict({"steps": [{"function": "a.b"}, {"function": "c.b"}]})
    with pytest.raises(PipelineError, match="unknown top-level"):
        Pipeline.from_dict({"stpes": []})


def test_step_outputs_can_feed_later_steps(bids):
    pipe = Pipeline.from_dict(
        {
            "root": str(bids),
            "subjects": ["01"],
            "steps": [
                {
                    "name": "a",
                    "function": "preprocessing.frames.average_frames",
                    "inputs": {"input_image": "{subject_dir}/pet/{prefix}_trc-FDG_pet.nii.gz"},
                },
                {
                    "name": "b",
                    "function": "preprocessing.frames.average_frames",
                    "inputs": {"input_image": "{steps[a]}/*.nii.gz"},
                },
            ],
        }
    )
    ctx = pipe.context(Unit("sub-01"))
    assert ctx["steps"]["a"] == str(pipe.output / "sub-01" / "a")


@pytest.mark.slow
def test_run_resume_and_summary(bids):
    cfg = _config(bids)
    pipe = Pipeline.from_yaml(cfg)
    summary = pipe.run(jobs=2)
    status = {(r.subject, r.session, r.step): r.status for r in summary.itertuples()}
    assert status[("sub-03", "", "pib")] == "missing"
    assert sum(s == "done" for s in status.values()) == 9
    out = pipe.output
    assert (out / "pipeline_summary.tsv").is_file()
    assert (out / "pipeline.yaml").is_file()
    desc = json.loads((out / "dataset_description.json").read_text())
    assert desc["DatasetType"] == "derivative" and desc["GeneratedBy"][0]["Name"] == "pet-suite"

    prov = json.loads((out / "sub-01" / "fdg" / "provenance.json").read_text())
    assert prov["Step"] == "pet_suite.preprocessing.frames.average_frames"
    assert prov["Inputs"][0]["SHA256"]
    assert prov["Parameters"]["start"] == 3000
    assert (out / "sub-01" / "pipeline.log").is_file()
    assert list((out / "sub-04" / "ses-b" / "pib").glob("*_desc-avg_pet.nii.gz"))

    # second run: nothing to do
    again = pipe.run()
    assert set(again.loc[again.status != "missing", "status"]) == {"skipped"}

    # changed input -> only that step reruns
    pib = bids / "sub-02" / "pet" / "sub-02_trc-PiB_pet.nii.gz"
    os.utime(pib, ns=(pib.stat().st_atime_ns, pib.stat().st_mtime_ns + 10**9))
    third = pipe.run(["02"])
    assert dict(zip(third.step, third.status)) == {"fdg": "skipped", "pib": "done"}


@pytest.mark.slow
def test_cli_dry_run_and_run(bids, capsys):
    cfg = _config(bids)
    main(["run", str(cfg), "--dry-run", "--participant", "03"])
    out = capsys.readouterr().out
    assert "sub-03" in out and "missing" in out and "2 step runs planned, 1 with missing" in out
    assert not (bids / "derivatives").exists()

    main(["run", str(cfg), "--participant", "01"])
    assert "2 done" in capsys.readouterr().out


def test_example_pipeline_is_valid():
    from pathlib import Path

    example = Path(__file__).parents[1] / "examples" / "pipeline.yaml"
    assert Pipeline.from_yaml(example).validate() == []
