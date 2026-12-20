"""Generate one controlled dataset and compare a fresh 45-pass CPU run to the reference."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    start = time.monotonic()
    runs = ROOT / "review_runs"
    runs.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="demo-", dir=runs))
    print("New demo directory", output, flush=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")

    def run(*args: str) -> None:
        subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)

    data = str(output / "data")
    run("scripts/prepare_data.py", "--task", "controlled", "--seeds", "7103",
        "--controlled-output-root", data)
    run("-m", "boro.controlled.train", "--data-dir", data, "--output-dir", str(output),
        "--steps", "45", "--seeds", "7103")
    result = output / "boro/seed_7103"
    actual = json.loads((result / "result.json").read_text())
    expected = json.loads((ROOT / "results/controlled/boro/seed_7103/result.json").read_text())
    with (result / "trajectory.csv").open(newline="") as handle:
        steps = [int(row["step"]) for row in csv.DictReader(handle)]
    if (steps != [1, *range(5, 46, 5)] or actual["steps"] != 45
            or not (result / "final_state.pt").stat().st_size):
        raise RuntimeError("Incomplete training run")
    print(json.dumps(actual["final_test_metrics"], indent=2))
    diffs = []
    for stage in ("initial", "final"):
        for split in ("test", "validation"):
            group = f"{stage}_{split}_metrics"
            for name, reference in expected[group].items():
                value = actual[group][name]
                if not math.isclose(value, reference, abs_tol=1e-6, rel_tol=0.0):
                    raise ValueError(f"{group}.{name} = {value}, expected {reference}. Check CPU and package versions.")
                diffs.append(abs(value - reference))
    print(f"Verified {len(diffs)} metrics. Maximum absolute difference {max(diffs):g}.")
    print(f"Elapsed time {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
