from __future__ import annotations
import copy, json, random, re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import Normalizer
from torch.utils.data import DataLoader, TensorDataset
from .loss import BOROLoss

PRECISION_TARGETS = (0.95,)


@dataclass(frozen=True)
class Config:
    word_max_features: int = 80000
    char_max_features: int = 60000
    svd_components: int = 512
    batch_size: int = 256
    epochs: int = 60
    patience: int = 12
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    selection_precision: float = 0.95
    loss_target_precision: float = 0.99
    boro_history_pair_weight: float = 1.25
    boro_current_pair_weight: float = 0.20
    boro_current_hard_negatives: int = 16
    boro_soft_rank_temperature: float = 0.6
    boro_boundary_negative_weight: float = 0.5
    boro_boundary_gap_weight: float = 0.15
    boro_lower_band: float = 0.35
    boro_min_pos_weight: float = 0.40
    boro_far_below_suppression: float = 0.05


class SingleScoreHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.float()).squeeze(-1)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip()).lower()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)[["text", "label"]].copy()
    df["label"] = df["label"].astype(int)
    df["norm_text"] = df["text"].map(normalize_text)
    return df


def deduplicate_by_text(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    conflicts = df.groupby("norm_text")["label"].nunique()
    conflicts = conflicts[conflicts > 1]
    if not conflicts.empty:
        raise ValueError(
            f"{split_name} has conflicting duplicate normalized texts: {len(conflicts)}"
        )
    return (
        df.sort_values(["norm_text", "text"])
        .drop_duplicates("norm_text", keep="first")
        .reset_index(drop=True)
    )


def build_clean_protocol(data_dir: Path, seed: int, validation_fraction: float = 0.15) -> dict:
    raw_train = read_jsonl(data_dir / "train.jsonl")
    raw_test = read_jsonl(data_dir / "test.jsonl")
    full_train = deduplicate_by_text(raw_train, "raw_train")
    test_unique = deduplicate_by_text(raw_test, "raw_test")
    clean_test = test_unique[
        ~test_unique["norm_text"].isin(set(full_train["norm_text"]))
    ].reset_index(drop=True)
    train_df, val_df = train_test_split(
        full_train,
        test_size=validation_fraction,
        random_state=seed,
        stratify=full_train["label"],
    )
    return {
        "raw_train_size": int(len(raw_train)),
        "raw_test_size": int(len(raw_test)),
        "dedup_train_size": int(len(full_train)),
        "dedup_test_size": int(len(test_unique)),
        "removed_test_overlap": int(len(test_unique) - len(clean_test)),
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": clean_test,
    }


def fit_sparse_encoder(train_texts: list[str], cfg: Config):
    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=cfg.word_max_features,
        sublinear_tf=True,
        norm="l2",
    )
    char_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=cfg.char_max_features,
        sublinear_tf=True,
        norm="l2",
    )
    sparse = hstack(
        [word_vectorizer.fit_transform(train_texts), char_vectorizer.fit_transform(train_texts)],
        format="csr",
    )
    return {"word_vectorizer": word_vectorizer, "char_vectorizer": char_vectorizer}, sparse


def transform_sparse(texts: list[str], encoder: dict):
    return hstack(
        [encoder["word_vectorizer"].transform(texts), encoder["char_vectorizer"].transform(texts)],
        format="csr",
    )


def fit_dense_encoder(train_sparse, cfg: Config, seed: int):
    svd = TruncatedSVD(n_components=cfg.svd_components, random_state=seed, n_iter=7)
    normalizer = Normalizer(copy=False)
    train_dense = normalizer.fit_transform(svd.fit_transform(train_sparse)).astype(np.float32)
    return {"svd": svd, "normalizer": normalizer}, train_dense


def transform_dense(sparse, dense_encoder: dict) -> np.ndarray:
    return (
        dense_encoder["normalizer"]
        .transform(dense_encoder["svd"].transform(sparse))
        .astype(np.float32)
    )


def make_loader(features: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool):
    return DataLoader(
        TensorDataset(
            torch.from_numpy(features.astype(np.float32)),
            torch.from_numpy(labels.astype(np.float32)),
        ),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def predict_scores(model: nn.Module, features: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        zeros = np.zeros(features.shape[0], dtype=np.float32)
        for xb, _ in make_loader(features, zeros, batch_size, False):
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


def constrained_recall(y_true: np.ndarray, scores: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    out = {}
    for target in PRECISION_TARGETS:
        valid = np.flatnonzero(precision[:-1] >= target)
        key = f"r_at_p{int(target * 100)}"
        if valid.size == 0:
            out[key] = 0.0
            out[f"threshold_p{int(target * 100)}"] = np.nan
            continue
        idx = valid[np.argmax(recall[:-1][valid])]
        out[key] = float(recall[idx])
        out[f"threshold_p{int(target * 100)}"] = float(thresholds[idx])
    return out


def selection_score(
    y_true: np.ndarray, scores: np.ndarray, target_precision: float = 0.95
) -> float:
    metrics = all_metrics(y_true, scores)
    return (
        metrics[f"r_at_p{int(target_precision * 100)}"]
        + 0.01 * metrics["auprc"]
        + 0.001 * metrics["auroc"]
    )


def make_boro(cfg: Config) -> BOROLoss:
    return BOROLoss(
        target_precision=cfg.loss_target_precision,
        initial_margin=0.2,
        positive_pair_weight=1.0,
        negative_pair_weight=1.0,
        history_pair_weight=cfg.boro_history_pair_weight,
        current_pair_weight=cfg.boro_current_pair_weight,
        scale_mode="boundary_band",
        upper_temperature=1.0,
        lower_temperature=1.0,
        lower_band=cfg.boro_lower_band,
        min_pos_weight=cfg.boro_min_pos_weight,
        far_below_suppression=cfg.boro_far_below_suppression,
        boundary_start_epoch=3,
        threshold_momentum=0.50,
        max_prev_positives=5000,
        max_prev_negatives=5000,
        use_negative_scale=False,
        current_hard_negatives=cfg.boro_current_hard_negatives,
        soft_rank_temperature=cfg.boro_soft_rank_temperature,
        boundary_negative_weight=cfg.boro_boundary_negative_weight,
        boundary_gap_weight=cfg.boro_boundary_gap_weight,
    )


def train_boro(x_train, y_train, x_val, y_val, cfg: Config, output_dir: Path, method: str):
    model = SingleScoreHead(x_train.shape[1])
    loss_fn = make_boro(cfg)
    loss_fn.initialize_history(torch.from_numpy(y_train), seed=0)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(model.parameters()),
                "lr": cfg.learning_rate,
                "weight_decay": cfg.weight_decay,
            },
            {"params": [loss_fn.margin], "lr": 1e-5, "weight_decay": 0.0},
        ]
    )
    loader = make_loader(x_train, y_train, cfg.batch_size, True)
    best_score = -np.inf
    best_payload = None
    patience = cfg.patience
    rows = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        stage = method
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            loss_fn.clamp_margin_()
            total_loss += float(loss.item()) * xb.shape[0]
            seen += xb.shape[0]

        train_scores = predict_scores(model, x_train, cfg.batch_size)
        loss_fn.update_history(torch.from_numpy(train_scores), torch.from_numpy(y_train))
        val_scores = predict_scores(model, x_val, cfg.batch_size)
        val_metrics = all_metrics(y_val.astype(int), val_scores)
        score = selection_score(y_val.astype(int), val_scores, cfg.selection_precision)
        rows.append(
            {
                "epoch": epoch,
                "stage": stage,
                "train_loss": total_loss / max(seen, 1),
                "selection_score": score,
                **{f"val_{k}": v for k, v in val_metrics.items() if not k.startswith("threshold")},
            }
        )

        if score > best_score:
            best_score = score
            patience = cfg.patience
            best_payload = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "boro_state_dict": copy.deepcopy(loss_fn.state_dict()),
                "input_dim": int(x_train.shape[1]),
                "epoch": int(epoch),
                "selection_score": float(score),
                "loss": method,
            }
        else:
            patience -= 1
            if patience <= 0:
                break

    if best_payload is None:
        raise RuntimeError("No BORO checkpoint selected")
    best_model = SingleScoreHead(best_payload["input_dim"])
    best_model.load_state_dict(best_payload["model_state_dict"])
    pd.DataFrame(rows).to_csv(output_dir / "train_log.csv", index=False)
    return best_model, best_payload


def all_metrics(y_true, scores):
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(average_precision_score(y_true, scores)),
        **constrained_recall(y_true, scores),
    }
