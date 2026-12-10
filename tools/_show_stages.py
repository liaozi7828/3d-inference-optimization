"""Print the stage split of one or more benchmark runs (dev helper)."""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "reports/evidence/engine-paths"

for name in sys.argv[1:]:
    path = ROOT / name
    if path.is_dir():
        path = path / "result.json"
    data = json.loads(path.read_text())
    sample = data["samples"][0]
    e2e = sample.get("e2e_ms", sample["wall_ms"])
    print(f"== {name}  e2e {e2e:.1f} ms")
    total = 0.0
    for stage, info in sample["stages"].items():
        print(f"   {stage:30s} {info['ms']:8.2f}  {100 * info['ms'] / e2e:5.1f}%")
        total += info["ms"]
    print(f"   {'sum of stages':30s} {total:8.2f}  {100 * total / e2e:5.1f}%")
    print(f"   {'outside stages':30s} {e2e - total:8.2f}  {100 * (e2e - total) / e2e:5.1f}%")
