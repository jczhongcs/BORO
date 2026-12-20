import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.svm import SVC
from . import native
from .variants import make_loss
from .mr_svm import margin_rebalanced_scores

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SPEC = json.loads((ROOT / "experiments/boundary_ablation/ade.json").read_text())


def splits(seed, data_dir):
    protocol = native.build_clean_protocol(data_dir, seed)
    sizes = {part: len(protocol[part]) for part in ("train", "val", "test")}
    if sizes != {"train": 13530, "val": 2388, "test": 4977}:
        raise ValueError(f"Unexpected ADE split sizes: {sizes}")
    return protocol


def features(seed, data_dir):
    cfg = native.Config(**SPEC["training"])
    native.set_seed(seed)
    protocol = splits(seed, data_dir)
    sparse, x = native.fit_sparse_encoder(protocol["train"].text.tolist(), cfg)
    dense, train = native.fit_dense_encoder(x, cfg, seed)
    arrays = {"train": train}
    for split in ("val", "test"):
        arrays[split] = native.transform_dense(
            native.transform_sparse(protocol[split].text.tolist(), sparse), dense
        )
    return cfg, arrays, {s: protocol[s].label.to_numpy() for s in arrays}


def schedule(seed, y, n_val, cfg):
    old_python, old_numpy = random.getstate(), np.random.get_state()
    states = []
    batches = []
    with torch.random.fork_rng(devices=[]):
        native.set_seed(seed)
        native.SingleScoreHead(512)
        loss = native.make_boro(cfg)
        loss.initialize_history(torch.from_numpy(y.astype(np.float32)), seed=0)
        ids = np.arange(len(y), dtype=np.float32).reshape(-1, 1)
        loader = native.make_loader(ids, y, cfg.batch_size, True)
        pos = torch.zeros(int((y >= 0.5).sum()))
        neg = torch.zeros(int((y < 0.5).sum()))
        for epoch in range(cfg.epochs):
            states.append(torch.get_rng_state().clone())
            epoch_ids = []
            for xb, _ in loader:
                epoch_ids.append(xb[:, 0].long())
                loss._sample_history(pos, 5000)
                loss._sample_history(neg, 5000)
            batches.append(epoch_ids)
            for _ in native.make_loader(ids, y, cfg.batch_size, False):
                pass
            for _ in native.make_loader(
                np.zeros((n_val, 1), np.float32), np.zeros(n_val, np.float32), cfg.batch_size, False
            ):
                pass
    random.setstate(old_python)
    np.random.set_state(old_numpy)
    return states, batches


def train_ablation(method, seed, cfg, x, y, output):
    states, batches = schedule(seed, y["train"], len(y["val"]), cfg)
    old_loader, old_factory = native.make_loader, native.make_boro
    epoch = [0]

    class Replay:
        def __init__(self, loader):
            self.loader = loader

        def __len__(self):
            return len(self.loader)

        def __iter__(self):
            e = epoch[0]
            epoch[0] += 1
            if method == "A002":
                assert torch.equal(torch.get_rng_state(), states[e])
            else:
                torch.set_rng_state(states[e])
            for i, (xb, yb) in enumerate(self.loader):
                idx = batches[e][i].numpy()
                assert torch.equal(xb, torch.from_numpy(x["train"][idx].astype(np.float32)))
                yield xb, yb

    native.make_loader = lambda a, b, batch_size, shuffle: (
        Replay(old_loader(a, b, batch_size, shuffle))
        if shuffle
        else old_loader(a, b, batch_size, shuffle)
    )
    native.make_boro = lambda c: old_factory(c) if method == "A002" else make_loss(c, method, seed)
    native.set_seed(seed)
    try:
        model, payload = native.train_boro(
            x["train"],
            y["train"].astype(np.float32),
            x["val"],
            y["val"].astype(np.float32),
            cfg,
            output,
            method,
        )
        torch.save(payload, output / "checkpoint.pt")
        return native.predict_scores(model, x["test"], cfg.batch_size)
    finally:
        native.make_loader, native.make_boro = old_loader, old_factory


def displayed_data(method, seed, labels, scores):

    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    y = labels[order]
    tp = y.cumsum()
    p = tp / np.arange(1, len(y) + 1)
    r = tp / y.sum()
    ends = np.r_[s[1:] != s[:-1], True]
    p, r = p[ends], r[ends]
    targets = np.linspace(0.95, 0.99, 81 if method == "MR-SVM" else 401)
    rows = [(method, seed, float(q * 100), float(r[p >= q].max(initial=0) * 100)) for q in targets]
    return rows, (method, seed, float(average_precision_score(labels, scores)))


def main():
    p = argparse.ArgumentParser(
        description="Reproduce only the three ADE ablations and the selected MR-SVM comparator."
    )
    p.add_argument("--method", choices=["all", "A000", "A001", "A002", "MR-SVM"], default="all")
    p.add_argument("--seed", type=int, choices=SPEC["ablation_seeds"])
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/ade")
    p.add_argument("--output", type=Path, default=ROOT / "results/reproduced/boundary_ablation/ade")
    p.add_argument(
        "--check",
        action="store_true",
        help="Validate the scoped configuration and inputs without training",
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    if a.check:
        native.Config(**SPEC["training"])
        split = splits(a.seed if a.seed is not None else SPEC["ablation_seeds"][0], a.data_dir)
        print("ADE split sizes:", {part: len(split[part]) for part in ("train", "val", "test")})
        return
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    methods = ["A002", "A000", "A001", "MR-SVM"] if a.method == "all" else [a.method]
    curve_rows = []
    ap_rows = []
    for method in methods:
        allowed = SPEC["mr_svm_seeds"] if method == "MR-SVM" else SPEC["ablation_seeds"]
        seeds = allowed if a.seed is None else [a.seed]
        assert set(seeds) <= set(allowed)
        for seed in seeds:
            cfg, x, y = features(seed, a.data_dir)
            run = a.output / method / f"seed_{seed}"
            run.mkdir(parents=True)
            if method == "MR-SVM":
                svc = SVC(
                    C=SPEC["mr_svm_C"],
                    kernel="linear",
                    shrinking=True,
                    tol=1e-8,
                    cache_size=1024,
                    random_state=seed,
                )
                svc.fit(x["train"], y["train"])
                scores, _ = margin_rebalanced_scores(svc, x["test"], y["train"], SPEC["mr_svm_tau"])
            else:
                scores = train_ablation(method, seed, cfg, x, y, run)
            rows, ap = displayed_data(method, seed, y["test"], scores)
            curve_rows.extend(rows)
            ap_rows.append(ap)
    pd.DataFrame(
        curve_rows, columns=["method", "seed", "precision_percent", "recall_percent"]
    ).to_csv(a.output / "ade_curves.csv", index=False, float_format="%.17g")
    pd.DataFrame(ap_rows, columns=["method", "seed", "ap"]).to_csv(
        a.output / "ade_ap.csv", index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
