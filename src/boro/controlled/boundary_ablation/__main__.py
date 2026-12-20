"""Recompute the controlled boundary ablation and compare it to Fig. 2f."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
METHOD_LABELS = {"boro_q50": "BORO (Q50)", "bce": "BCE", "boro": "BORO"}


def main():
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "4"
    config = json.loads((ROOT / "experiments/controlled/boundary_ablation.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify the selected runs (default).")
    parser.add_argument(
        "--seed", type=int, choices=config["seeds"], help="Run one pre-specified dataset."
    )
    parser.add_argument(
        "--output", type=Path, help="Optional new CSV file for the recomputed values."
    )
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        raise FileExistsError(args.output)

    source = ROOT / "data/source/controlled/test_recall_per_dataset.csv"
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        reference = [r for r in reader if r["cohort"] == "boundary_ablation"]
    expected = {
        (int(r["seed"]), r["method"]): float(r["maximum_recall_percent"]) for r in reference
    }
    keys = {(s, m) for s in config["seeds"] for m in METHOD_LABELS.values()}
    if (
        len(reference) != 60
        or len(keys) != 60
        or set(expected) != keys
        or any(float(r["required_precision_percent"]) != 95 for r in reference)
    ):
        raise ValueError("Incomplete or inconsistent Figure 2f reference table.")

    from .experiment import run_experiment

    seeds = config["seeds"] if args.seed is None else [args.seed]
    rows = run_experiment(config, progress=lambda text: print(text, flush=True), seeds=seeds)
    actual = {(r["seed"], METHOD_LABELS[r["method"]]): float(r["recall_percent"]) for r in rows}
    selected = {(s, m) for s in seeds for m in METHOD_LABELS.values()}
    if len(rows) != len(selected) or set(actual) != selected:
        raise ValueError("Incomplete ablation results.")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for (seed, method), score in actual.items():
                writer.writerow(
                    dict(
                        seed=seed,
                        method=method,
                        required_precision_percent=95,
                        maximum_recall_percent=score,
                        cohort="boundary_ablation",
                    )
                )
    errors = {k: abs(actual[k] - expected[k]) for k in selected}
    for key, error in errors.items():
        if not math.isfinite(error) or error >= 1e-10:
            raise ValueError(f"{key}: measured {actual[key]}, reference {expected[key]}")
    print(
        f"Verified {len(rows)} values. Maximum error {max(errors.values()):.3g} percentage points."
    )


if __name__ == "__main__":
    main()
