# BORO

This repository accompanies the Nature Communications submission on BORO. It contains BORO code for controlled ranking experiments, adverse drug event (ADE) detection, proteoform–spectrum match (PrSM) rescoring and dense retrieval. The [reproduction guide](docs/reproducibility.md) maps the submitted figures to their data and commands.

## System requirements and installation

Use a 64-bit Linux or macOS machine with Conda and a POSIX shell. The demo and numerical plots run on CPU using the included data and the controlled data generator. The demo was tested on macOS 15.1.1, arm64, with Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.1 and PyTorch 2.8.0. See [envs](envs) for the full dependency lists. PrSM uses a separate Python 3.9 environment. The reference dense retrieval runs used Linux, an NVIDIA RTX 4090 D and CUDA 12.1.

Run from the repository root. Install only the environment for the task you want. Allow roughly 10–30 minutes for the first environment on a broadband connection.

```bash
conda env create -f envs/ade-controlled.yml
conda activate boro-ade-controlled
export PYTHONPATH="$PWD/src"
python scripts/verify_data.py
```

## Quick CPU demo

```bash
python scripts/demo.py
```

The demo generates dataset 7103, fits the training-only reference scorer, trains BORO for 45 passes and checks 20 initial and final validation and test metrics against the archived run. It creates a fresh directory under `review_runs/` each time. Look in its `boro/seed_7103/` subdirectory for `trajectory.csv`, `scores.npz`, `final_state.pt` and `result.json`. One CPU run took 19.5 seconds after installation. The script verifies all 20 metrics within an absolute tolerance of `1e-6`.

| Final test metric | Reference |
| --- | ---: |
| Maximum recall at precision ≥ 0.95 | 0.0801063653 |
| Precision at that point | 0.9506903353 |
| Accepted observations | 507 |
| Average precision | 0.7720046518 |

Recall above is reported as a fraction (8.0106% for seed 7103); Figure 2e reports the mean across all 20 datasets.

## Run on your own data

To train BORO on custom binary-labelled text data, place `train.jsonl` and `test.jsonl` in a directory with one JSON object per line containing `text` (string) and `label` (`0` or `1`), then run:

```bash
python -m boro.ade.train --data-dir /path/to/your_data --output-dir review_runs/custom_ade --seeds 20260417
```

The command deduplicates and splits the training data internally, trains BORO with a linear TF-IDF/SVD scorer, and writes `metrics.json`, `val_predictions.csv`, `test_predictions.csv` and `model.pt` under `review_runs/custom_ade/boro/seed_20260417/`. For custom dense feature matrices, `BOROLoss` in `src/boro/ade/loss.py` can be imported directly into a PyTorch training loop.

## Reproduce the analyses

- [Run the training, evaluation and plotting commands](docs/reproducibility.md). The numerical figures use the included source tables and [Source Data workbook](data/source/NC_Source_Data.xlsx).
- [Download and verify inputs](docs/data_sources.md). The original [ADE split](https://github.com/jczhongcs/BORO/releases/download/v1.0.0/boro-ade-fixed-split.tar.gz) and [PrSM inputs](https://github.com/jczhongcs/BORO/releases/download/v1.0.0/boro-prsm-inputs.tar.gz) stay pinned to v1.0.0.
- [Check archived scores](docs/scores.md) or review the [run identifiers](docs/provenance.md). The companion archives contain ADE, PrSM and controlled predictions plus the frozen BM25 candidate pools. Internal identifiers `arl` and `AdaptiveRankLoss` refer to BORO.
- [Boundary ablations](docs/ablations.md), [training and parameter sensitivity](docs/fig9.md) and [dense retrieval](docs/ir.md) have separate instructions.

Compare new runs against the summaries in `results/`. Use a fresh output directory for training and record the code revision and input archive versions.
