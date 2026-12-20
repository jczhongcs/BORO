# Reproducing Figure 9

Run the following commands from the repository root on Linux or macOS. Create the environment once.

```bash
conda env create -f envs/ade-controlled.yml
conda activate boro-ade-controlled
export PYTHONPATH="$PWD/src"
export BORO_FIGURE_OUTPUT="$PWD/results/figures"
python -m boro.figures.training_sensitivity
```

This writes `training_sensitivity.pdf`, `training_sensitivity.svg` and `training_sensitivity.png` to `$BORO_FIGURE_OUTPUT`. Use `--output-dir` to override the destination. The script uses the archived CSV files directly and checks their SHA-256 digests before plotting. No training or external downloads are needed after installation.

- **Panels a–b** use 347 epoch records from `data/source/training_loss_epochs.csv` and the schedule in `experiments/loss_convergence.json`. Each ADE epoch weights batch losses by sample count. Each controlled epoch averages 40 updates equally. The 73 plotted means average the seeds available at each epoch, accounting for different ADE stopping epochs.
- **Panels c–i** use the 240 test results specified in `experiments/controlled/parameter_study.json`. The script averages Recall@P95 over five seeds per configuration, converts it to percent and reuses the shared default C000 across panels. Expect 33 sensitivity means, 20 margin means and a Focal reference of 6.573%.

For separate plots, run `python -m boro.figures.loss_convergence` and `python -m boro.figures.parameter_study`. These use an available serif font if Times New Roman is absent.

## Verify the controlled parameter study

The CPU trainer generates its own controlled data. The following command checks the data fingerprints and requires exact agreement with the archived test Recall@P95 for one default run.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m boro.controlled.parameter_study.train \
  --run-id D_2026108101_C000 --verify --output "$PWD/results/controlled/fig9_one.csv"
```

Expect 45 epochs and `test_r95` of `0.1100438153016515`. The default `--runtime strict` requires the reference package versions. If the only differences are PyTorch or torchvision build suffixes such as `+cpu` or `+cu128`, append `--runtime compatible`. It warns about those suffixes and preserves the CPU settings, data checks and exact metric verification.

To retrain all 48 configurations across five seeds, use a separate output file. Each output file rejects duplicate run IDs, so select a fresh filename when repeating a run.

```bash
python -m boro.controlled.parameter_study.train \
  --all --verify --output "$PWD/results/controlled/fig9_all.csv"
```
