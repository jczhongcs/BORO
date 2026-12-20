"""Check new Fig. 8c–e tables against the archived results, independently of row order."""

import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TABLES = {
    "ade": (
        ("ade_ap.csv", None, ("ap",), 20),
        ("ade_curves.csv", "precision_percent", ("recall_percent",), 6420),
    ),
    "prsm": (
        (
            "prsm_counts.csv",
            "dataset",
            ("targets", "decoys", "toppic_targets", "additional_targets"),
            700,
        ),
    ),
}


def rows(path, index, columns):
    result = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["method"], int(row["seed"]))
            if index:
                # Floating point representations of the same 0.01 or 0.05 point
                # precision grid can differ in the last decimal places.
                key += (
                    round(float(row[index]), 10) if index == "precision_percent" else row[index],
                )
            if key in result:
                raise ValueError(f"{path}: duplicate row {key}")
            parse = int if index == "dataset" else float
            result[key] = tuple(parse(row[col]) for col in columns)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TABLES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", help="Verify only a run restricted to this method.")
    parser.add_argument("--seed", type=int, help="Verify only a run restricted to this seed.")
    args = parser.parse_args()
    reference = ROOT / "data/source" / args.task / "boundary_ablation"
    for name, index, columns, count in TABLES[args.task]:
        table = rows(reference / name, index, columns)
        if len(table) != count:
            raise ValueError(f"{name}: expected {count} source rows")
        expected = {
            key: values
            for key, values in table.items()
            if (args.method is None or args.method == key[0])
            and (args.seed is None or args.seed == key[1])
        }
        actual = rows(args.output / name, index, columns)
        if not expected or actual.keys() != expected.keys():
            raise ValueError(
                f"{name}: unexpected selection or incomplete table. "
                f"Missing {len(expected.keys()-actual.keys())}, "
                f"extra {len(actual.keys()-expected.keys())} rows."
            )
        mismatches = []
        for key, target in expected.items():
            for col, value, ref in zip(columns, actual[key], target):
                if not math.isfinite(value) or abs(value - ref) >= 1e-10:
                    mismatches.append(f"{key} {col}: observed {value}, expected {ref}")
        if mismatches:
            raise ValueError(f"{name}: {len(mismatches)} differences. First: {mismatches[0]}")
        print(f"{name}: verified {len(actual)} rows.")


if __name__ == "__main__":
    main()
