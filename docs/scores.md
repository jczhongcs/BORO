# Checking results from frozen predictions

Verify archive checksums before extraction. Extract the packages at the repository root. The three score packages write to `review_scores/`, separate from new training outputs and the reference summaries under `results/`. The retrieval cache goes under `data/processed/ir/`. Use an empty destination for the relevant files. Each package supports a separate check.

## PrSM rescoring

`boro-prsm-scores.tar.gz` contains 39 CSV files in `review_scores/prsm/<method>/seed_<seed>/scores.csv` and `review_scores/prsm/ablation/<variant>/seed_1729/scores.csv`. Each file preserves the original row order and the stored values of five fields. They identify the dataset (`file_id`), candidate within the dataset (`prsm_id`), target (1) or decoy (0) label (`is_target`), rescoring output (`model_score`), and reference score (`toppic_e_value`).

The 35 main runs cover seven objectives and five matched seeds. The four additional runs correspond to Fig. 8b. The separate shared-Adam comparison in Supplementary Fig. 2 has its own count tables. Use those tables for that comparison.

Within each dataset, sort stably by descending model score or ascending TopPIC E-value, retaining input order at ties. At each FDR limit (0.005, 0.01, 0.02), select the longest prefix with at least one target and decoy count at most the FDR limit times the target count. Return zero if no prefix qualifies. Subtract the TopPIC target count from the rescored target count. Compare by method or variant, seed, dataset and FDR against `data/source/prsm/fdr_per_file.csv` and `data/source/prsm/ablation_per_file.csv`.

## Adverse drug event detection

`boro-ade-scores.tar.gz` contains 115 test and 105 validation CSV files in `review_scores/ade/<method>/seed_<seed>/` and `review_scores/ade/ablation/<variant>/seed_<seed>/`. Files contain only split-local zero-based `sample_id`, binary `label`, `score_logit` and, where recorded, `score_probability`. The index refers to the corresponding prepared split. The test split has 4,977 rows and the validation split has 2,388 rows. Match validation rows only within a seed.

The ten main methods have ten test runs each. The three Fig. 8a variants have five each. For ERO-FPOR and TFCO-FPOR, validation predictions are available only for seeds 20260919–20260923 and contain logits only. The ten validation files for seeds 20260417–20260421 across these two methods are unavailable. Their recorded thresholds remain in `data/source/ade/threshold_transfer.csv`, allowing a check of test decisions but no independent re-selection of those thresholds from these files.

For the fixed-threshold check, use the recorded validation threshold on **logits**. Count test rows with `score_logit >= val_threshold_p95` and sum their labels for true positives. Where validation found no feasible threshold, accept no test observations. For the separate test-set frontier in `data/source/ade/main_per_seed.csv`, calculate maximum recall over test thresholds meeting the precision constraint. Keep these two analyses separate.

## Controlled experiments

`boro-controlled-scores.tar.gz` contains 80 numeric score archives, one per method and seed at `review_scores/controlled/<method>/seed_<seed>/scores.npz`. Coverage is BORO, BCE, Focal and TFCO across the 20 original repeats. For TFCO, the six score arrays were extracted unchanged from the original files containing both model state and scores. Fitted weights and optimizer state are excluded. The separate boundary ablation and parameter study use their own repeats.

Load with `numpy.load(path, allow_pickle=False)`. The keys `validation_initial`, `validation_final`, `test_initial` and `test_final` follow the corresponding generated split in row order. `validation_score_steps` indexes the rows of `validation_score_trajectory`. For Fig. 2e use `test_final`, the corresponding seed's `test_y`, and the operating-point rule in `src/boro/controlled/metrics.py`. Compare 100 times the resulting recall to `maximum_recall_percent` for the original cohort in `data/source/controlled/test_recall_per_dataset.csv`.

## Frozen retrieval candidates

`boro-bm25-cache.tar.gz` contains the three original JSON mappings for SciFact, FiQA and NFCorpus. Each maps a query ID to an ordered list of document IDs for negative sampling. These files are training inputs. Preserve list order and verify their SHA-256 values against `data/manifest.json` before training.

## Optional metric checks

From the repository root, activate the environment defined in `envs/ade-controlled.yml`. Run any command below after extracting the corresponding archive. For the controlled check, first generate all 20 splits with `python scripts/prepare_data.py --task controlled` if they are missing.

```bash
python scripts/verify_scores.py prsm
python scripts/verify_scores.py ade
python scripts/verify_scores.py controlled
```

| Task | Reference rows | Metrics checked |
| --- | ---: | --- |
| PrSM | 4,095 | Model targets and decoys, TopPIC targets and additional targets at each FDR limit, including Fig. 8b |
| ADE | 100 | Main runs only. Test recall at precision ≥ 95% and test positive calls and true positives at the recorded validation threshold |
| Controlled | 80 | Test recall at the required precision for the original BORO, BCE, Focal and TFCO runs |

The script reads the extracted scores and reference tables, reports the matched row count and exits with an error on a mismatch. Counts must agree exactly. Recall comparisons allow an absolute difference of `1e-9` in the units of the table. For files extracted elsewhere, pass `--scores-root` pointing to the `review_scores` directory and, if needed, `--controlled-data` pointing to the directory containing `seed_*.npz`.
