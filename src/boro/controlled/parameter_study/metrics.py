from __future__ import annotations
import math
from typing import Any
import numpy as np

def _inputs(labels: Any, scores: Any) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.size != scores.size:
        raise ValueError("labels and scores must have the same length")
    if not np.all(np.isin(labels, (0, 1))):
        raise ValueError("labels must be binary 0/1 values")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite; numerical failures are not metrics")
    return labels.astype(np.int64), scores


def _target(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("precision target must be finite and in [0, 1]")
    return value


def operating_point(
    labels: Any, scores: Any, target: float = .95, complete_ties: bool = False,
) -> dict[str, Any]:

    labels, scores = _inputs(labels, scores)
    target = _target(target)
    n = int(labels.size)
    positives = int(labels.sum())
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    cumulative_tp = np.cumsum(labels[order])
    counts = np.arange(1, n + 1)
    precision = cumulative_tp / counts
    recall = cumulative_tp / max(positives, 1)
    valid_mask = precision >= target
    if complete_ties and n:
        group_end = np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
        valid_mask &= group_end
    valid = np.flatnonzero(valid_mask)
    point: dict[str, Any] = {
        "target_precision": target, "recall": 0.0, "precision": 0.0,
        "accepted": 0, "tp": 0, "fp": 0, "threshold": float("inf"),
        "feasible": False, "prefix_splits_tie": False,
        "accepted_positives": 0, "frontier_percentile": 0.0,
        "count": n, "positive_count": positives, "negative_count": n - positives,
    }
    if valid.size == 0:
        return point
    best_recall = recall[valid].max()
    best = int(valid[recall[valid] == best_recall][-1])
    tp = int(cumulative_tp[best])
    point.update(
        recall=float(recall[best]), precision=float(precision[best]),
        accepted=best + 1, tp=tp, fp=best + 1 - tp,
        threshold=float(sorted_scores[best]), feasible=True,
        prefix_splits_tie=bool(best + 1 < n and sorted_scores[best + 1] == sorted_scores[best]),
        accepted_positives=tp, frontier_percentile=float(best / max(n - 1, 1)),
    )
    return point


def metric_bundle(labels,scores,target=.95):
    return {"primary_r95":operating_point(labels,scores,target)["recall"]}
