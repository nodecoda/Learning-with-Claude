"""Pytest suite for Practice C (mini trainer).

Run from the repository root:

    .scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_c_tests.py -q
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_c_mini_trainer import (  # noqa: E402
    MiniTrainer,
    SyntheticDataset,
    TrainerConfig,
    collate_batch,
    load_checkpoint,
    make_synthetic_data,
    parameters_equal,
    run_continuous,
    run_split_resume,
)


def small_config(**overrides) -> TrainerConfig:
    base = TrainerConfig(
        n_train=24,
        n_val=8,
        in_features=4,
        hidden=8,
        batch_size=6,
        epochs=2,
        grad_accum_steps=2,
    )
    return replace(base, **overrides)


def test_collate_batch_stacks_samples():
    batch = [
        (torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor(0)),
        (torch.tensor([5.0, 6.0, 7.0, 8.0]), torch.tensor(1)),
    ]
    features, labels = collate_batch(batch)
    assert features.shape == (2, 4)
    assert labels.shape == (2,)
    assert labels.dtype == torch.int64
    assert labels.tolist() == [0, 1]


def test_collate_batch_rejects_empty_batch():
    with pytest.raises(ValueError, match="empty batch"):
        collate_batch([])


def test_dataset_supports_negative_index_and_rejects_out_of_range():
    dataset = SyntheticDataset(torch.arange(8.0).reshape(2, 4), torch.tensor([0, 1]))
    assert torch.equal(dataset[-1][0], dataset[1][0])
    assert int(dataset[-1][1]) == 1
    with pytest.raises(IndexError):
        _ = dataset[2]
    with pytest.raises(IndexError):
        _ = dataset[-3]


@pytest.mark.parametrize(
    "overrides",
    [
        {"batch_size": 0},
        {"batch_size": -2},
        {"grad_accum_steps": 0},
        {"max_grad_norm": 0.0},
        {"lr": 0.0},
        {"epochs": -1},
        {"num_classes": 1},
        {"n_train": -1},
        {"in_features": 0},
        {"scheduler_step_size": 0},
        {"scheduler_gamma": 0.0},
    ],
)
def test_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        small_config(**overrides)


def test_synthetic_data_shapes_and_label_range():
    config = small_config(n_train=10, n_val=4)
    train_ds, val_ds = make_synthetic_data(config)
    assert len(train_ds) == 10 and len(val_ds) == 4
    assert train_ds.features.shape == (10, 4)
    assert val_ds.features.shape == (4, 4)
    assert int(train_ds.labels.min()) >= 0
    assert int(train_ds.labels.max()) < config.num_classes
    assert int(val_ds.labels.max()) < config.num_classes


def test_training_decreases_loss_and_reaches_validation_accuracy():
    trainer, history = run_continuous(TrainerConfig())
    assert len(history) == 8
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[-1]["val_acc"] >= 0.75
    assert history[-1]["optimizer_steps"] == 4
    assert 0.0 <= history[-1]["val_acc"] <= 1.0
    assert math.isfinite(history[-1]["val_loss"])


def test_resume_matches_uninterrupted_run_exactly(tmp_path):
    config = TrainerConfig(epochs=4)
    checkpoint_path = tmp_path / "mini.pt"
    continuous, full_history = run_continuous(config)
    resumed, resumed_history = run_split_resume(config, 2, checkpoint_path)
    assert checkpoint_path.exists()
    assert parameters_equal(continuous.model, resumed.model)
    assert resumed_history == full_history


def test_fixed_seed_reproduces_full_history_and_parameters():
    config = small_config(epochs=2)
    first, first_history = run_continuous(config)
    second, second_history = run_continuous(config)
    assert parameters_equal(first.model, second.model)
    assert first_history == second_history


def test_single_sample_uses_last_partial_accumulation_window():
    config = replace(
        small_config(),
        n_train=1,
        n_val=1,
        batch_size=8,
        grad_accum_steps=4,
        epochs=2,
        drop_last=False,
    )
    trainer, history = run_continuous(config)
    for row in history:
        assert row["samples"] == 1
        assert row["batches"] == 1
        assert row["optimizer_steps"] == 1
        assert row["val_samples"] == 1
    assert all(param.grad is None for param in trainer.model.parameters())
    assert all(torch.isfinite(param).all() for param in trainer.model.parameters())


def test_drop_last_controls_partial_batch():
    config_keep = small_config(n_train=5, n_val=4, batch_size=3, epochs=1, drop_last=False)
    config_drop = replace(config_keep, drop_last=True)
    keep_history = MiniTrainer(config_keep).fit(epochs=1)
    drop_history = MiniTrainer(config_drop).fit(epochs=1)
    assert keep_history[0]["batches"] == 2
    assert keep_history[0]["samples"] == 5
    assert drop_history[0]["batches"] == 1
    assert drop_history[0]["samples"] == 3


def test_odd_number_of_batches_consumes_last_accumulation_window():
    config = small_config(n_train=18, n_val=6, batch_size=6, grad_accum_steps=2, epochs=1)
    trainer, history = run_continuous(config)
    assert history[0]["batches"] == 3
    assert history[0]["optimizer_steps"] == 2
    assert history[0]["samples"] == 18
    assert all(param.grad is None for param in trainer.model.parameters())


def test_empty_training_dataset_raises():
    config = small_config(n_train=0, n_val=4, epochs=1)
    with pytest.raises(ValueError, match="training DataLoader produced no batches"):
        MiniTrainer(config).fit(epochs=1)


def test_empty_validation_dataset_raises():
    config = small_config(n_train=4, n_val=0, epochs=1)
    with pytest.raises(ValueError, match="validation DataLoader produced no batches"):
        MiniTrainer(config).fit(epochs=1)


def test_drop_last_can_remove_all_training_samples():
    config = small_config(n_train=2, n_val=4, batch_size=4, epochs=1, drop_last=True)
    with pytest.raises(ValueError, match="training DataLoader produced no batches"):
        MiniTrainer(config).fit(epochs=1)


def test_checkpoint_roundtrip_and_validation_errors(tmp_path):
    config = small_config(epochs=1)
    trainer, _ = run_continuous(config)
    checkpoint_path = tmp_path / "state.pt"
    trainer.save_checkpoint(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path)

    assert checkpoint["epoch"] == 1
    assert checkpoint["global_step"] == trainer.global_step
    assert list(tmp_path.glob("*.tmp.*")) == []

    restored = MiniTrainer(config)
    restored.load_state_dict(checkpoint)
    assert restored.epoch == trainer.epoch
    assert restored.global_step == trainer.global_step
    assert parameters_equal(restored.model, trainer.model)
    assert torch.equal(torch.get_rng_state(), checkpoint["rng_state"])

    with pytest.raises(ValueError, match="must be a dict"):
        restored.load_state_dict([])

    wrong_config = MiniTrainer(replace(config, n_train=12))
    with pytest.raises(ValueError, match="config does not match"):
        wrong_config.load_state_dict(checkpoint)

    bad_version = dict(checkpoint)
    bad_version["format_version"] = 999
    with pytest.raises(ValueError, match="format_version"):
        restored.load_state_dict(bad_version)

    missing = dict(checkpoint)
    missing.pop("scheduler")
    with pytest.raises(ValueError, match="missing keys"):
        restored.load_state_dict(missing)


def test_fit_rejects_rewinding_to_earlier_epoch():
    trainer = MiniTrainer(small_config(epochs=2))
    trainer.fit(epochs=2)
    with pytest.raises(ValueError, match="target epochs"):
        trainer.fit(epochs=1)


def test_evaluate_uses_inference_mode_and_restores_training_state():
    trainer = MiniTrainer(small_config(n_train=12, n_val=6, epochs=1))
    trainer.model.train()
    metrics = trainer.evaluate()
    assert trainer.model.training is True
    assert all(param.grad is None for param in trainer.model.parameters())
    assert math.isfinite(metrics["val_loss"])
    assert 0.0 <= metrics["val_acc"] <= 1.0
    assert metrics["val_samples"] == 6

    trainer.model.eval()
    trainer.evaluate()
    assert trainer.model.training is False
