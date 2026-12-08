import json
from pathlib import Path

import pytest

from benchmarks.quality import quality


ARTIFACTS = Path("reports/evidence")


def test_exported_baseline_mesh():
    path = ARTIFACTS / "baseline.glb"
    if not path.exists():
        pytest.skip("Generate and copy the baseline artifact first")
    result = quality(path, path)
    assert result["candidate_watertight"] and result["surface_f_score_at_2pct"] > .99


def test_quality_report_against_threshold():
    path = ARTIFACTS / "quality.json"
    if not path.exists():
        pytest.skip("Run the measured quality benchmark first")
    data = json.loads(path.read_text())
    for variant, result in data.items():
        if any(key in variant for key in ("graph", "triton")):
            assert result["surface_f_score_at_2pct"] > .97
