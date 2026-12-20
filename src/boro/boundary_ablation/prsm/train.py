import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import native
from .variants import make_loss

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SPEC = json.loads((ROOT / "experiments/boundary_ablation/prsm.json").read_text())


def load_inputs(data_dir):
    """Reconstruct the ablation inputs in the fixed evaluation-file order."""
    file_table = pd.read_csv(ROOT / "data/processed/prsm/test_files.csv")
    names = file_table["file_id"].to_numpy(dtype=str)
    if (
        len(names) != 35
        or len(set(names)) != 35
        or list(file_table["file_order"]) != list(range(1, 36))
    ):
        raise ValueError("Expected 35 unique PrSM files in the reference order")
    with np.load(data_dir / "train.npz", allow_pickle=False) as z:
        data = {"train_inputs": z["inputs"], "train_labels": z["labels"], "dataset_names": names}
    test = {key: [] for key in ("inputs", "labels", "evalues", "dataset_index")}
    for i, name in enumerate(names):
        with np.load(data_dir / "test" / f"{name}.npz", allow_pickle=False) as z:
            for key in ("inputs", "labels", "evalues"):
                test[key].append(z[key])
        n = len(test["labels"][-1])
        if not n or test["inputs"][-1].shape != (n, 8) or test["evalues"][-1].shape != (n,):
            raise ValueError(f"Inconsistent PrSM candidate dimensions in {name}")
        test["dataset_index"].append(np.full(n, i, dtype=np.int16))
    data.update({f"test_{key}": np.concatenate(values) for key, values in test.items()})
    for part, count in (("train", 40492), ("test", 90188)):
        inputs, labels = data[f"{part}_inputs"], data[f"{part}_labels"]
        if (
            inputs.shape != (count, 8)
            or labels.shape != (count,)
            or not np.isin(labels, (0, 1)).all()
            or not np.isfinite(inputs).all()
        ):
            raise ValueError(f"Unexpected PrSM {part} inputs or labels")
    if not np.isfinite(data["test_evalues"]).all():
        raise ValueError("Non-finite PrSM E-values")
    return data


def initialize(method, seed, data, paired_rng=None):
    native.set_global_seed(seed)
    x, y = data["train_inputs"], data["train_labels"]

    class Cached(torch.utils.data.Dataset):
        def __len__(self):
            return len(y)

        def __getitem__(self, i):
            return x[i], y[i], i

    recorded = []

    class Loader(torch.utils.data.DataLoader):
        def __iter__(self):
            turn = len(recorded)
            if paired_rng is not None:
                state = torch.from_numpy(paired_rng[turn].copy())
                if method == "P001":
                    torch.set_rng_state(state)
                else:
                    assert torch.equal(torch.get_rng_state(), state), "Paired RNG drift"
            recorded.append(torch.get_rng_state().numpy().copy())
            yield from super().__iter__()

    loader = Loader(Cached(), batch_size=SPEC["batch_size"], shuffle=True, drop_last=True)
    all_y = []
    for _, labels, _ in loader:
        all_y.extend(labels.numpy())
    torch.rand(len(all_y)).float().cpu()
    model = native.ResNeXt(8, 64, 1, 9, 8).cpu()
    if method == "BCE":
        adapter = native.BCELossAdapter()
    else:
        adapter = native.BOROLossAdapter(SPEC["loss"])
        adapter.criterion = make_loss(SPEC["loss"], method, seed)
    adapter.initialize_history(all_y)
    return model, adapter, loader, recorded


def prefix(labels, order):
    tp = labels[order].cumsum()
    fp = np.arange(1, len(labels) + 1) - tp
    feasible = np.flatnonzero((tp >= 1) & (100 * fp <= tp))
    k = int(feasible[-1]) + 1 if len(feasible) else 0
    return (int(tp[k - 1]), int(fp[k - 1])) if k else (0, 0)


def evaluate(model, data, method, seed):
    model.eval()
    rows = []
    with torch.no_grad():
        for i, name in enumerate(data["dataset_names"]):
            mask = data["test_dataset_index"] == i
            x, y, e = (
                data["test_inputs"][mask],
                data["test_labels"][mask],
                data["test_evalues"][mask],
            )
            scores = model(torch.from_numpy(x).float()).numpy()
            targets, decoys = prefix(y, np.argsort(-scores, kind="stable"))
            toppic, _ = prefix(y, np.argsort(e, kind="stable"))
            rows.append((method, seed, str(name), targets, decoys, toppic, targets - toppic))
    return rows


def train(method, seed, data, folder, paired_rng=None):
    model, adapter, loader, recorded = initialize(method, seed, data, paired_rng)
    optimizer = torch.optim.Adam(
        [
            {
                "params": [p for p in model.parameters() if p is not model.margin],
                "lr": SPEC["learning_rate"],
            },
            {"params": [model.margin], "lr": SPEC["margin_learning_rate"]},
        ]
    )
    for epoch in range(SPEC["epochs"]):
        model.train()
        predictions = []
        labels = []
        for xb, yb, indices in loader:
            xb, yb = xb.float(), yb.float()
            optimizer.zero_grad()
            scores = model(xb)
            loss = adapter(scores, yb, model, indices)
            if not torch.isfinite(loss):
                raise FloatingPointError((method, seed, epoch))
            loss.backward()
            optimizer.step()
            model.margin.data = torch.clamp(model.margin.data, min=0.0)
            predictions.extend(scores.detach().numpy())
            labels.extend(yb.numpy())
        adapter.end_epoch(torch.tensor(predictions).float(), torch.tensor(labels).float())
        print(method, seed, "epoch", epoch + 1, flush=True)
    torch.save(model.state_dict(), folder / f"checkpoint_epoch_{SPEC['epochs']:03d}.pt")
    np.savez_compressed(folder / "batch_rng.npz", rng=np.stack(recorded), seed=seed, method=method)
    return model, np.stack(recorded)


def main():
    p = argparse.ArgumentParser(
        description="Reproduce only PrSM P000/P001/P002 and BCE at the displayed 1% FDR."
    )
    p.add_argument("--method", choices=["all", "P000", "P001", "P002", "BCE"], default="all")
    p.add_argument("--seed", type=int, choices=SPEC["seeds"])
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/prsm")
    p.add_argument(
        "--output", type=Path, default=ROOT / "results/reproduced/boundary_ablation/prsm"
    )
    p.add_argument(
        "--paired-rng", type=Path, help="P002 batch_rng.npz, required for a standalone control run"
    )
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if a.paired_rng and (a.seed is None or a.method not in ("P000", "P001")):
        p.error("--paired-rng requires P000 or P001 and a single matching --seed")
    if not a.check and a.method in ("P000", "P001") and a.paired_rng is None:
        p.error("For a standalone control, use --seed and --paired-rng from the same P002 run")
    data = load_inputs(a.data_dir)
    if a.check:
        print("PrSM: 40,492 training and 90,188 test candidates across 35 test files.")
        return
    if a.output.exists():
        raise FileExistsError(a.output)
    source_rng = None
    if a.paired_rng:
        with np.load(a.paired_rng, allow_pickle=False) as z:
            if (
                not {"method", "seed", "rng"} <= set(z.files)
                or z["method"].item() != "P002"
                or z["seed"].item() != a.seed
            ):
                raise ValueError("Supply batch_rng.npz from P002 for the requested seed")
            source_rng = z["rng"]
        if (
            source_rng.shape != (SPEC["epochs"] + 1, torch.get_rng_state().numel())
            or source_rng.dtype != np.uint8
        ):
            raise ValueError("Incompatible P002 RNG states")
    a.output.mkdir(parents=True)
    rows = []
    seeds = SPEC["seeds"] if a.seed is None else [a.seed]
    for seed in seeds:
        paired = source_rng
        methods = ["P002", "P000", "P001", "BCE"] if a.method == "all" else [a.method]
        for method in methods:
            if method in ("P000", "P001") and paired is None:
                raise ValueError("Run P002 first, or supply --paired-rng")
            folder = a.output / method / f"seed_{seed}"
            folder.mkdir(parents=True)
            model, rng = train(
                method, seed, data, folder, paired if method in ("P000", "P001") else None
            )
            if method == "P002":
                paired = rng
            rows.extend(evaluate(model, data, method, seed))
    pd.DataFrame(
        rows,
        columns=[
            "method",
            "seed",
            "dataset",
            "targets",
            "decoys",
            "toppic_targets",
            "additional_targets",
        ],
    ).to_csv(a.output / "prsm_counts.csv", index=False)


if __name__ == "__main__":
    main()
