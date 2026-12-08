"""pet_suite.qc: overlay figures and HTML reports."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pet_suite.qc.overlay import plot_overlay
from pet_suite.qc.report import write_report


def test_overlay_png(tmp_path):
    import matplotlib

    backend = matplotlib.get_backend()
    img = np.random.default_rng(0).random((20, 16, 12))
    mask = np.zeros_like(img, dtype=bool)
    mask[5:10, 4:8, 3:6] = True
    out = plot_overlay(img, mask, tmp_path / "qc" / "a.png", spacing=(2, 2, 3), title="t")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert plot_overlay(img, None, tmp_path / "b.png").is_file()
    assert matplotlib.get_backend() == backend  # never switched the caller's backend
    with pytest.raises(ValueError, match="differ in shape"):
        plot_overlay(img, mask[:-1], tmp_path / "c.png")
    with pytest.raises(ValueError, match="3-D"):
        plot_overlay(img[..., 0], None, tmp_path / "d.png")


def test_report_is_self_contained_and_escaped(tmp_path):
    png = plot_overlay(np.ones((4, 4, 4)), None, tmp_path / "f.png")
    out = write_report(
        tmp_path / "r.html",
        "sub-01 <SUVR>",
        [
            {"heading": "Figure", "figures": [png], "text": "a & b"},
            {"heading": "Values", "table": {"Reference": 1234.5678, "Voxels": 10}},
            {"table": pd.DataFrame({"region": ["x"], "mean": [1.23456789]})},
        ],
    )
    html = out.read_text()
    assert "sub-01 &lt;SUVR&gt;" in html and "a &amp; b" in html
    assert "data:image/png;base64," in html and "f.png" in html
    assert "1235" in html and "1.235" in html
    assert "research use only" in html
    with pytest.raises(ValueError, match="unknown section keys"):
        write_report(tmp_path / "x.html", "t", [{"figure": png}])
