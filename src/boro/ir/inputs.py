"""Offline checks for the E5-small-v2 files and frozen BM25 candidate pools."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "data/manifest.json"
E5_FILES = (
    "config.json", "model.safetensors", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.txt",
)


def _verify(path: Path, entry: Mapping[str, Any], instruction: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. {instruction}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"] or path.stat().st_size != entry["size_bytes"]:
        raise ValueError(f"Size or SHA-256 mismatch for {path}. {instruction}")


def check_inputs(config: Mapping[str, Any], dataset: str) -> None:
    """Validate only the pretrained files and candidate pools used by this run."""
    entries = {entry["path"]: entry for entry in json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]}
    model = config["model"]
    if model.get("init_from"):
        # Transfer evaluation reads the source checkpoint, not the initial encoder.
        checkpoint = Path(model["init_from"])
        if not (checkpoint / "config.json").is_file() or not any(
            (checkpoint / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
        ):
            raise FileNotFoundError(f"Expected a trained source checkpoint in {checkpoint}")
    else:
        directory = Path(model["hf_name"])
        for name in E5_FILES:
            _verify(directory / name, entries[f"data/pretrained/e5/{name}"],
                    "Check the E5-small-v2 download (scripts/download_data.py --resource e5).")

    sampling = config["negative_sampling"]
    if sampling["name"].lower() in {"bm25", "mixed"}:
        bm25 = sampling["bm25"]
        if bm25.get("refresh") or bm25.get("top_k") != 100 or bm25.get("sample_from_top_k") != 50:
            raise ValueError("The published BM25 protocol uses frozen top-100 pools and samples from the first 50.")
        name = f"{config['datasets'].get('train_dataset') or dataset}_train_bm25_top100.json"
        key = f"data/processed/ir/{name}"
        if key not in entries:
            raise ValueError(f"No frozen BM25 pool recorded for {key}")
        _verify(Path(bm25["cache_path"]) / name, entries[key],
                "Extract boro-bm25-cache.tar.gz at the repository root.")
