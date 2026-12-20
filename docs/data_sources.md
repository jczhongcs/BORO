# Inputs and checksums

Begin at the repository root. The [reproduction guide](reproducibility.md) lists the environments. Use the controlled environment for the quick demo, the source tables and the optional prediction checks. No external files are needed for numerical plotting.

## Inventory

The snapshot label in [data/manifest.json](../data/manifest.json) is `boro-nc-review-d5067ac`. The inventory covers 75 source files, 52 raw inputs, 10 pretrained files and 147 processed files. The latter groups include externally obtained and derived files. The historical inventory and parent Git revision are identified separately. CSV digests refer to LF line endings. The Source Data workbook preserves the submitted values and sheet layout.

```bash
python scripts/verify_data.py
python scripts/download_data.py --resource all --dry-run
python scripts/prepare_data.py --task all --dry-run
```

The default check verifies 75 source files and the two PrSM file lists. Use the scopes below after acquiring or creating each group. A byte mismatch may reflect differences in package versions, numerical libraries or compression. Investigate it before interpreting numerical results. The `all` scope requires the complete historical inputs and caches, including files outside the review distribution.

| Scope | Files | When to run |
| --- | ---: | --- |
| `ade` | 2 | After extracting the fixed split |
| `prsm` | 51 | After extracting the XML and feature models |
| `controlled` | 40 | After preparing the 20 main datasets |
| `ade-splits` | 30 | After preparing the ten cleaned train, validation and test splits |
| `prsm-cache` | 36 | After reconstructing train and test features |
| `ir` | 9 | After obtaining E5 and the three BM25 pools |

## ADE detection

The study uses a binary sentence-classification version of ADE Corpus V2 (Gurulingappa et al., 2012). The [corpus mirror](https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2) alone does not recreate this split. The original v1.0.0 archive includes `data/raw/ade/train.jsonl` and `test.jsonl`. Run each block in a clean directory tree and verify the archive before extraction. On Linux, `sha256sum -c -` can replace `shasum -a 256 -c -`.

```bash
curl -fL -O https://github.com/jczhongcs/BORO/releases/download/v1.0.0/boro-ade-fixed-split.tar.gz &&
echo '0485ffabf4d9c45e164771aa281204f61e5942fd07e89276c9065b1c26313831  boro-ade-fixed-split.tar.gz' | shasum -a 256 -c - &&
tar -xzf boro-ade-fixed-split.tar.gz &&
python scripts/verify_data.py --scope ade
```

## PrSM rescoring

The v1.0.0 input archive includes 12 training and 35 test TopPIC XMLs under `data/raw/prsm/` and the four trained feature models under `data/pretrained/prsm/`. Reproduction starts at the candidate XML stage. Raw vendor spectra are outside this package. Verify the archive before loading its serialized models.

```bash
curl -fL -O https://github.com/jczhongcs/BORO/releases/download/v1.0.0/boro-prsm-inputs.tar.gz &&
echo '263df4e4871276636a32de24d17aba09bf3932dad14c1c06b0225e22fc01f791  boro-prsm-inputs.tar.gz' | shasum -a 256 -c - &&
tar -xzf boro-prsm-inputs.tar.gz &&
python scripts/verify_data.py --scope prsm
```

The files [train_files.csv](../data/processed/prsm/train_files.csv) and [test_files.csv](../data/processed/prsm/test_files.csv) specify order, original identifiers and digests. Training file numbers 2–5 correspond to [PXD026137](https://www.ebi.ac.uk/pride/archive/projects/PXD026137), and 8–12 to [PXD026141](https://www.ebi.ac.uk/pride/archive/projects/PXD026141). Numbers 1, 6 and 7 are the zebrafish files FB_CB_1, FB_CB_2 and FB_CB_4. The three zebrafish test files have distinct FB_TeO identifiers. The submitted dataset table cites Lubeckyj et al. (2019) for the original zebrafish data and Basharat et al. (2020) for subsequent use. The archive above provides the six exact XML inputs. No PRIDE identifier is assigned here to those files.

| Test dataset | Local identifier | Subsets | Source |
| --- | --- | --- | --- |
| `FB_TeO` | `FB_TeO` | `FB_TeO_1`–`FB_TeO_3` | Frozen XML archive above |
| `Human_L` | `Human_L` | `Human_L1`–`Human_L2` | [PRIDE PXD026178](https://www.ebi.ac.uk/pride/archive/projects/PXD026178) |
| `Human_0` | `Human_0` | `Human_01`–`Human_04` | [PRIDE PXD026128](https://www.ebi.ac.uk/pride/archive/projects/PXD026128) |
| `Human_E` | `Human_E` | `Human_E1`–`Human_E2` | [PRIDE PXD029703](https://www.ebi.ac.uk/pride/archive/projects/PXD029703) |
| `AH` | `AH` | `AH_1`–`AH_6` | [PRIDE PXD042298](https://www.ebi.ac.uk/pride/archive/projects/PXD042298) |
| `TM` | `TM` | `TM_1`–`TM_2` | [PRIDE PXD018772](https://www.ebi.ac.uk/pride/archive/projects/PXD018772) |
| `PS` | `PS` | `PS_1`–`PS_5` | [PRIDE PXD017382](https://www.ebi.ac.uk/pride/archive/projects/PXD017382) |
| `AT` | `AT` | `AT_1`–`AT_5` | [PRIDE PXD034368](https://www.ebi.ac.uk/pride/archive/projects/PXD034368) |
| `Yeast` | `Yeast` | `Yeast_1`–`Yeast_6` | [PRIDE PXD046651](https://www.ebi.ac.uk/pride/archive/projects/PXD046651) |

## Dense retrieval

The [IR instructions](ir.md) cover the [E5-small-v2 encoder](https://huggingface.co/intfloat/e5-small-v2), its tokenizer, the separate BM25 cache, query relevance labels and training commands. BEIR archives are extracted under `data/raw/ir/`. Preserve the original qrels, query identifiers and corpus identifiers. The download utility skips existing files.

| Collection | Local archive | Download |
|---|---|---|
| MS MARCO | `data/raw/ir/msmarco.zip` (on demand) | [`msmarco.zip`](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/msmarco.zip) |
| ArguAna | `data/raw/ir/arguana.zip` (on demand) | [`arguana.zip`](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/arguana.zip) |
| DBPedia-Entity | `data/raw/ir/dbpedia-entity.zip` (on demand) | [`dbpedia-entity.zip`](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/dbpedia-entity.zip) |
| SciDocs | `data/raw/ir/scidocs.zip` (on demand) | [`scidocs.zip`](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scidocs.zip) |
| SciFact | `data/raw/ir/scifact.zip` | [`scifact.zip`](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) |
| FiQA | `data/raw/ir/fiqa.zip` | [`fiqa.zip`](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) |
| NFCorpus | `data/raw/ir/nfcorpus.zip` | [`nfcorpus.zip`](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip) |

## Companion archives

[Release v1.1.0](https://github.com/jczhongcs/BORO/releases/tag/v1.1.0) provides three score archives and the frozen BM25 candidate pools. The ADE fixed split and PrSM inputs remain available under v1.0.0. Run the following commands from the repository root to download the four companion archives.

```bash
BASE=https://github.com/jczhongcs/BORO/releases/download/v1.1.0
(
set -e
for name in boro-ade-scores boro-prsm-scores boro-controlled-scores boro-bm25-cache
do
  curl -fL -O "$BASE/$name.tar.gz"
done
)
```

From the repository root, with all four archives in that directory, verify their [digests](asset-checksums.txt) and extract into empty destinations. To use a single archive, compare its SHA-256 against its line in the checksum file before extraction.

```bash
(
set -e
shasum -a 256 -c docs/asset-checksums.txt
for archive in boro-ade-scores.tar.gz boro-prsm-scores.tar.gz boro-controlled-scores.tar.gz boro-bm25-cache.tar.gz
do
  tar -xzf "$archive"
done
)
```

See [the score guide](scores.md) for coverage, the missing historical validation files and runnable checks. The BM25 package supplies ordered training candidates. Full IR ranking files and large trained model checkpoints are outside this distribution.
