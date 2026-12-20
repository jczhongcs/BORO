"""Release checks that run without private caches or network access."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data
from verify_data import verify
from boro.controlled.data import MixtureConfig, generate_dataset, initialization_seed_for


def test_source_inventory():
    assert verify("source") == 77


def test_controlled_seed_and_probe():
    assert len(set(prepare_data.CONTROLLED_SEEDS)) == 20
    for seed in prepare_data.CONTROLLED_SEEDS:
        assert initialization_seed_for(seed) == seed + 1_000_000
    cfg = MixtureConfig(n_train=200, n_validation=20, n_test=20, n_features=8)
    data = generate_dataset(7103, cfg, world_seed=2026072907)
    assert data["metadata"]["initialization_seed"] == 1007103
    assert data["audit_weight"].shape == (8,) and data["audit_bias"].shape == ()
    bound = 1 / np.sqrt(8)
    expected = np.random.default_rng(1007103).uniform(-bound, bound, size=8)
    np.testing.assert_array_equal(data["initial_weight"], expected.astype(np.float32))


def test_controlled_skip_rejects_stale_seed(tmp_path):
    params = ROOT / "experiments/controlled/config.json"
    (tmp_path / "seed_7103.npz").touch()
    with pytest.raises(FileExistsError):
        prepare_data.prepare_controlled([7103], params, tmp_path, False)
    (tmp_path / "seed_7103.json").write_text(json.dumps({"metadata": {"initialization_seed": 707104}}))
    with pytest.raises(ValueError, match="Stale"):
        prepare_data.prepare_controlled([7103], params, tmp_path, False)


def test_prsm_cache_is_staged_without_overwriting(monkeypatch, tmp_path):
    with (ROOT / "data/processed/prsm/test_files.csv").open() as handle:
        files = [row["file_id"] + ".npz" for row in csv.DictReader(handle)]
    calls = []

    def build(command, **kwargs):
        stage = Path(command[command.index("--output-dir") + 1])
        assert stage.parent.is_dir() and not stage.exists()
        calls.append(stage)
        (stage / "test").mkdir(parents=True)
        (stage / "train.npz").write_bytes(b"train")
        for name in files:
            (stage / "test" / name).write_bytes(b"test")

    monkeypatch.setattr(prepare_data.subprocess, "run", build)
    dest = tmp_path / "prepared"
    for _ in range(2):
        prepare_data.prepare_prsm(dest, tmp_path, False)
    assert len(calls) == 1 and len(list((dest / "test").glob("*.npz"))) == 35
    (dest / "test" / files[-1]).unlink()
    with pytest.raises(FileExistsError, match="Incomplete"):
        prepare_data.prepare_prsm(dest, tmp_path, False)


def test_ade_entrypoints_reject_existing_metrics_without_force(tmp_path):
    from boro.ade import ablation as ade_ablation
    from boro.ade import train as ade_train

    main_metrics = tmp_path / "boro" / "seed_20260417" / "metrics.json"
    main_metrics.parent.mkdir(parents=True)
    main_metrics.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Metrics already exist"):
        ade_train.run_one(20260417, ade_train.Config(), tmp_path, tmp_path, force=False)

    ablation_metrics = tmp_path / "uniform_weights" / "seed_20260417" / "metrics.json"
    ablation_metrics.parent.mkdir(parents=True)
    ablation_metrics.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Metrics already exist"):
        ade_ablation.run_one_variant(
            20260417, "uniform_weights", ade_train.Config(), tmp_path, tmp_path, force=False
        )


def test_prsm_optimizer_respects_learning_rates():
    from boro.prsm import core as prsm_core

    model = prsm_core.ResNeXt(8, 16, 1, 1, 1)
    default_opt = prsm_core.build_optimizer(model, "boro", None)
    assert [g["lr"] for g in default_opt.param_groups] == pytest.approx([0.001, 1e-5])

    custom_opt = prsm_core.build_optimizer(
        model, "boro", None, learning_rate=0.0025, margin_learning_rate=3e-5
    )
    assert [g["lr"] for g in custom_opt.param_groups] == pytest.approx([0.0025, 3e-5])
