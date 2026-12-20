# Dense retrieval for NC Fig. 6

Run the commands from the repository root. The reference runs used Linux, Python 3.8.10, PyTorch 2.4.1 with CUDA 12.1, and an NVIDIA RTX 4090 D. The published runs use the repository's `custom` evaluation backend. Use a fresh output root for each reproduction to keep earlier run directories intact.

## Prepare the environment and inputs

```bash
conda env create -f envs/ir.yml
conda activate boro-ir
export PYTHONPATH="$PWD/src"
export RUN_OUTPUT="$(mktemp -d "$PWD/ir-run.XXXXXXXX")"
python scripts/download_data.py --resource e5
python scripts/download_data.py --resource beir --datasets scifact fiqa nfcorpus
```

The downloader requires network access. For offline execution, copy the prepared dataset directories including corpus, queries and qrels into `data/raw/ir/` and the six E5-small-v2 files into `data/pretrained/e5/` in advance. Missing BEIR directories may trigger a download during training. Obtain the companion archive `boro-bm25-cache.tar.gz` for the three BM25 settings and extract it from the repository root.

```bash
tar -xzf boro-bm25-cache.tar.gz
python -m boro.ir.train --check-inputs --config experiments/ir/in_domain.yaml \
  'datasets.selected=["scifact","fiqa","nfcorpus"]' experiment.mode=grid \
  negative_sampling.name=bm25 negative_sampling.use_bm25=true
```

The check verifies the E5 files and the three precomputed BM25 candidate pools against the byte sizes and SHA-256 digests in `data/manifest.json`. It skips BEIR corpus loading, training and GPU allocation. Each BM25 run samples from the first 50 of 100 frozen candidates per query. Missing or changed pools stop the run. Random-negative runs only need the E5 checks. The encoder loads local files only.

## In-domain runs

This reproduces the six settings with seed 42. Repeat using each seed through 46. The run name includes the dataset and sampling mode.

```bash
SEED=42
for DATASET in scifact fiqa nfcorpus; do
  python -m boro.ir.train --config experiments/ir/in_domain.yaml \
    "datasets.selected=[$DATASET]" "experiment.seed=$SEED" \
    "outputs.output_root=$RUN_OUTPUT/in_domain"
  python -m boro.ir.train --config experiments/ir/in_domain.yaml \
    "datasets.selected=[$DATASET]" "experiment.seed=$SEED" \
    negative_sampling.name=bm25 negative_sampling.use_bm25=true \
    "outputs.output_root=$RUN_OUTPUT/in_domain"
done
```

## Source training and zero-shot evaluation

Prepare the extra BEIR collections before going offline. MS MARCO requires substantial disk and host memory. Evaluation also reads the source collection because this entry point reconstructs the training subset.

```bash
python scripts/download_data.py --resource beir --datasets msmarco arguana dbpedia-entity scidocs
SEED=42
python -m boro.ir.train --config experiments/ir/transfer.yaml \
  "experiment.seed=$SEED" model.hf_name=data/pretrained/e5 \
  "outputs.output_root=$RUN_OUTPUT/source"
SOURCE="$RUN_OUTPUT/source/msmarco_random/seed_$SEED"
for TARGET in arguana dbpedia-entity scidocs; do
  python -m boro.ir.train --config "$SOURCE/config_resolved.yaml" \
    model.hf_name=data/pretrained/e5 "datasets.selected=[$TARGET]" datasets.eval_split=test \
    training.epochs=0 training.train_only=false selector.enabled=false \
    outputs.save_model=false "model.init_from=$SOURCE/last_model" \
    "outputs.output_root=$RUN_OUTPUT/transfer"
done
```

Use the same source checkpoint for all three targets at a given seed. Target evaluation uses the resolved source parameters and zero update steps. For the remaining seeds repeat from source training with `SEED=43` through `46`. The saved files under `experiments/ir/source/boro/` are historical source configurations. The loader resolves their Hub ID to the local E5 directory and supplies missing registry metadata in memory. An optional preflight for one historical configuration is

```bash
python -m boro.ir.train --check-inputs --config experiments/ir/source/boro/seed_42.yaml \
  model.hf_name=data/pretrained/e5
```

## Expected outputs

The source run saves `last_model/` and `config_resolved.yaml`. Source-only metrics are empty by design. Each evaluated run writes `metrics.json`, `rankings.tsv` and its resolved configuration. Compare the metrics for the same seed, dataset and sampler against the BORO rows in `data/source/ir/main_per_seed.csv`. The internal loss name `arl` identifies BORO in the retrieval settings.
