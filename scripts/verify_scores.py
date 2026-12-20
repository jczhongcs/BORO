"""Recompute selected test metrics from the extracted score archives."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source"
sys.path.insert(0, str(ROOT / "src"))
from boro.controlled.metrics import operating_point


def read(path):
    # Preserve the exact thresholds and ties in the archived scores.
    return pd.read_csv(path, float_precision="round_trip")


def compare(key, actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9,
                               equal_nan=False, err_msg=str(key))


def controlled(root, data):
    table = read(SOURCE / "controlled/test_recall_per_dataset.csv")
    rows = table[table.cohort == "original"]
    if (rows.duplicated(["seed", "method"]).any() or rows.seed.nunique() != 20
            or rows.method.value_counts().to_dict() != dict.fromkeys(("BORO", "BCE", "Focal", "TFCO"), 20)):
        raise ValueError("Expected four matched methods for each of the 20 original datasets")
    for row in rows.itertuples():
        seed = f"seed_{row.seed}"
        path = root / row.method.lower() / seed / "scores.npz"
        with np.load(data / f"{seed}.npz", allow_pickle=False) as split, np.load(path, allow_pickle=False) as scores:
            y, s = split["test_y"], scores["test_final"]
            if y.size != s.size:
                raise ValueError(f"Different label and score counts in {path}")
            point = operating_point(y, s, row.required_precision_percent / 100)
            compare(path, 100 * point.recall, row.maximum_recall_percent)
    return len(rows)


def ade(root):
    from sklearn.metrics import precision_recall_curve

    folders = {"BCE-NoSel": "bce", "E2SC_US": "e2sc", "ERO-FPOR": "ero",
               "MR-SVM": "mr_svm", "SigmoidF1": "sigmoid_f1", "TFCO-FPOR": "tfco"}
    rows = read(SOURCE / "ade/main_per_seed.csv").merge(
        read(SOURCE / "ade/threshold_transfer.csv"), on=["method", "seed"],
        how="outer", validate="one_to_one", indicator=True)
    if not (rows["_merge"] == "both").all():
        raise ValueError("ADE source tables have different method and seed pairs")
    for row in rows.itertuples():
        method = folders.get(row.method, row.method.lower())
        path = root / method / f"seed_{row.seed}" / "test_predictions.csv"
        frame = read(path)
        y, s = frame.label.to_numpy(), frame.score_logit.to_numpy()
        precision, recall, _ = precision_recall_curve(y, s)
        compare(path, recall[precision >= 0.95].max(initial=0), row.r_at_p95)
        threshold = row.val_threshold_p95 if row.p95_feasible_on_validation else np.inf
        selected = s >= threshold
        compare(path, (selected.sum(), y[selected].sum()),
                (row.test_locked_p95_predicted_positive, row.test_locked_p95_tp))
    return len(rows)


def fdr_counts(labels, ascending_key, limit):
    targets = np.cumsum(labels[np.argsort(ascending_key, kind="stable")])
    decoys = np.arange(1, len(labels) + 1) - targets
    valid = np.flatnonzero((targets > 0) & (decoys <= limit * targets))
    return (targets[valid[-1]], decoys[valid[-1]]) if valid.size else (0, 0)


def prsm(root):
    count = 0
    for table, key, folder in [("fdr_per_file", "method", root),
                               ("ablation_per_file", "variant", root / "ablation")]:
        rows = read(SOURCE / "prsm" / f"{table}.csv")
        for (name, seed), run in rows.groupby([key, "seed"]):
            path = folder / name.lower().replace("-", "_") / f"seed_{seed}" / "scores.csv"
            files = read(path).groupby("file_id")
            if set(files.groups) != set(run.file_id):
                raise ValueError(f"Dataset IDs differ in {path}")
            for file_id, expected in run.groupby("file_id"):
                scores = files.get_group(file_id)
                y = scores.is_target.to_numpy()
                for row in expected.itertuples():
                    targets, decoys = fdr_counts(y, -scores.model_score.to_numpy(), row.fdr)
                    baseline, _ = fdr_counts(y, scores.toppic_e_value.to_numpy(), row.fdr)
                    compare((path, file_id, row.fdr), (targets, decoys, baseline, targets - baseline),
                            (row.targets, row.decoys, row.toppic_targets, row.additional_targets))
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["ade", "controlled", "prsm"])
    parser.add_argument("--scores-root", type=Path, default=ROOT / "review_scores")
    parser.add_argument("--controlled-data", type=Path, default=ROOT / "data/processed/controlled")
    args = parser.parse_args()
    root = args.scores_root / args.task
    if args.task == "controlled":
        count = controlled(root, args.controlled_data)
    elif args.task == "ade":
        count = ade(root)
    else:
        count = prsm(root)
    if not count:
        raise ValueError("No reference rows found")
    print(f"{args.task} matched {count} reference rows")


if __name__ == "__main__":
    main()
