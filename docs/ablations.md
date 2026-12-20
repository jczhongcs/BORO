# Reproducing the boundary ablations

Run from the repository root after installing the environments and obtaining the task inputs as described in [the reproduction guide](reproducibility.md). Set up a new output directory in the same shell for all commands. Each training command requires a new child path, so rerunning a command cannot replace earlier results.

```bash
export PYTHONPATH="$PWD/src"
mkdir -p "$PWD/review_runs"
export RUN_OUTPUT="$(mktemp -d "$PWD/review_runs/ablations.XXXXXXXX")"
```

## Fig. 2f · Controlled datasets

The 20 datasets in `experiments/controlled/boundary_ablation.json` are separate from the main controlled cohort. BORO (Q50) replaces the precision-based boundary with the median of the training-score history. The first command after activation runs all three methods on a single dataset. The second runs all 60 combinations and includes that dataset again.

```bash
conda activate boro-ade-controlled
python -m boro.controlled.boundary_ablation --seed 4231652645 --output "$RUN_OUTPUT/fig2f_one.csv"
python -m boro.controlled.boundary_ablation --verify --output "$RUN_OUTPUT/fig2f.csv"
```

Both commands check test Recall@P95 against the `boundary_ablation` rows of `data/source/controlled/test_recall_per_dataset.csv`. The CSV is saved before comparison so that discrepancies can be investigated.

## Fig. 8c–e · Matched training runs

| Variant | ADE | PrSM |
| --- | --- | --- |
| BORO without boundary mechanisms | A000 | P000 |
| BORO with a local, current-batch boundary | A001 | P001 |
| Full BORO | A002 | P002 |
| Comparator | MR-SVM | BCE |

The two JSON files in `experiments/boundary_ablation/` specify the training settings and five seeds per task. The `--check` commands validate input structure without training. The subsequent training commands run all four methods. To reproduce a subset, pass the same `--seed` and/or `--method` options to training and verification and choose a fresh output path.

### ADE (Fig. 8c,d)

Place the ADE release files in `data/raw/ade/` as `train.jsonl` and `test.jsonl`. The training command constructs the cleaned splits and fits the text encoder on the training split for each run. Use `--data-dir` to specify a different directory containing the two JSONL files.

```bash
conda activate boro-ade-controlled
python -m boro.boundary_ablation.ade.train --check
python -m boro.boundary_ablation.ade.train --output "$RUN_OUTPUT/ade"
python -m boro.boundary_ablation.verify ade "$RUN_OUTPUT/ade"
```

Seeds 20260919 through 20260923 give 20 AP values in `ade_ap.csv` and 6,420 recall values in `ade_curves.csv`. The minimum precision ranges from 95% to 99% in steps of 0.01 percentage points for the BORO variants and 0.05 for MR-SVM.

### PrSM (Fig. 8e)

Prepare the shared PrSM inputs once. Training reads `data/processed/prsm/train.npz` and evaluation uses the 35 files under `test/` in the order recorded in `test_files.csv`. For a separate cache, pass its directory to `--prsm-output-root` during preparation and to `--data-dir` during the input check and training.

```bash
conda activate boro-prsm
python scripts/prepare_data.py --task prsm
python -m boro.boundary_ablation.prsm.train --check
python -m boro.boundary_ablation.prsm.train --output "$RUN_OUTPUT/prsm"
python -m boro.boundary_ablation.verify prsm "$RUN_OUTPUT/prsm"
```

Seeds 1729, 3407, 4969, 7919 and 8256 give 700 rows in `prsm_counts.csv`. Each row reports the target and decoy counts at 1% FDR and the target difference from TopPIC. The figure averages those differences over 35 datasets per seed, then over seeds. Negative differences are retained.

Each seed starts with P002 to record the paired batch schedule. For a standalone P000 or P001 run, supply the P002 schedule for the **same seed**, for example after the full run above.

```bash
python -m boro.boundary_ablation.prsm.train --seed 1729 --method P001 \
  --paired-rng "$RUN_OUTPUT/prsm/P002/seed_1729/batch_rng.npz" \
  --output "$RUN_OUTPUT/prsm_p001"
python -m boro.boundary_ablation.verify prsm "$RUN_OUTPUT/prsm_p001" --seed 1729 --method P001
```

Verification compares against `data/source/ade/boundary_ablation/` and `data/source/prsm/boundary_ablation/`. Counts must match exactly. AP and recall use an absolute tolerance below 1e-10 in the units stored in each table. Different numerical libraries or hardware can change fitted models and rankings. Inspect any mismatch before using a rerun as a replacement for an archived result.
