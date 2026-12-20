"""Small offline regression tests for the retrieval release inputs."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boro.ir import inputs
from boro.ir.train import load_config, selected_runs


@pytest.mark.parametrize("seed", range(42, 47))
def test_source_snapshot_adapts_in_memory(seed):
    path = ROOT / f"experiments/ir/source/boro/seed_{seed}.yaml"
    cfg = load_config(str(path))
    assert cfg["experiment"]["seed"] == seed
    assert cfg["registry"]["primary_metric"] == "NDCG@10"
    assert selected_runs(cfg) == [("msmarco", "arl")]
    assert cfg["model"]["hf_name"] == str(ROOT / "data/pretrained/e5")
    assert cfg["model"]["fallback_hf_name"] is None
    assert cfg["negative_sampling"]["bm25"]["require_frozen"]
    assert not cfg["negative_sampling"]["bm25"]["fallback_to_random"]
    assert cfg["evaluation"]["metric_backend"] == "custom"


def test_frozen_inputs_are_mandatory_only_when_used(tmp_path, monkeypatch):
    e5 = tmp_path / "encoder"
    e5.mkdir()
    entries = []

    def record(name, target):
        target.write_bytes(b"fixture")
        entries.append({"path": name, "size_bytes": 7, "sha256": hashlib.sha256(b"fixture").hexdigest()})

    for name in inputs.E5_FILES:
        record(f"data/pretrained/e5/{name}", e5 / name)
    bm25 = tmp_path / "scifact_train_bm25_top100.json"
    record(f"data/processed/ir/{bm25.name}", bm25)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": entries}), encoding="utf-8")
    monkeypatch.setattr(inputs, "MANIFEST", manifest)
    cfg = load_config(str(ROOT / "experiments/ir/in_domain.yaml"), [
        f"model.hf_name={e5}", f"negative_sampling.bm25.cache_path={tmp_path}",
        "negative_sampling.name=bm25", "negative_sampling.use_bm25=true",
    ])
    inputs.check_inputs(cfg, "scifact")
    bm25.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.check_inputs(cfg, "scifact")
    bm25.unlink()
    with pytest.raises(FileNotFoundError, match="boro-bm25-cache"):
        inputs.check_inputs(cfg, "scifact")
    cfg["negative_sampling"]["name"] = "random"
    inputs.check_inputs(cfg, "scifact")
    (e5 / "config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.check_inputs(cfg, "scifact")
    cfg["model"]["init_from"] = str(tmp_path / "absent_checkpoint")
    with pytest.raises(FileNotFoundError, match="source checkpoint"):
        inputs.check_inputs(cfg, "scifact")
