"""练习 E 的 pytest 测试：CPU/Gloo DDP 梯度契约、权重同步、rank0 checkpoint 与边界。

从仓库根目录运行：
    .scratch/pytorch-env/bin/python -m pytest ml/pytorch/code/practice_e_tests.py -q
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_e_cpu_ddp import (  # noqa: E402
    CHECKPOINT_FILENAME,
    FORMAT_VERSION,
    DDPConfig,
    RegressionDataset,
    _init_group,
    _spawn,
    load_checkpoint,
    make_model,
    run_ddp_training,
    run_gradient_contract,
    save_checkpoint_atomic,
    single_process_full_batch,
)


class UnusedBranch(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.unused = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def unused_worker(
    rank: int,
    world_size: int,
    config_dict: dict,
    init_file: str,
    out_dir: str,
    find_unused_parameters: bool,
) -> None:
    config = DDPConfig(**config_dict)
    out = Path(out_dir)
    result: dict = {"rank": rank, "find_unused_parameters": find_unused_parameters}
    torch.set_num_threads(1)
    try:
        _init_group(rank, world_size, config, init_file)
        torch.manual_seed(config.seed)
        model = UnusedBranch(config.in_features, config.hidden, config.out_features)
        ddp = DDP(model, find_unused_parameters=find_unused_parameters)
        for step in range(2):
            loss = F.mse_loss(
                ddp(torch.randn(2, config.in_features)), torch.randn(2, 1)
            )
            loss.backward()
            result["steps_done"] = step + 1
        result["grad_present"] = {
            name: param.grad is not None
            for name, param in ddp.module.named_parameters()
        }
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        (out / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")
        if dist.is_initialized():
            dist.destroy_process_group()


def _sampler_indices(n: int, world: int, drop_last: bool, epoch: int = 0) -> list[list[int]]:
    dataset = RegressionDataset(n, 2, seed=0)
    parts: list[list[int]] = []
    for rank in range(world):
        sampler = DistributedSampler(
            dataset,
            num_replicas=world,
            rank=rank,
            shuffle=True,
            seed=2026,
            drop_last=drop_last,
        )
        sampler.set_epoch(epoch)
        parts.append([int(i) for i in sampler])
    return parts


def _valid_checkpoint(config: DDPConfig) -> dict:
    model = make_model(config, seed=config.seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
    return {
        "format_version": FORMAT_VERSION,
        "saved_by_rank": 0,
        "config": config.to_dict(),
        "epoch": config.epochs,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sync": {"init_max_diff": 0.0, "final_max_diff": 0.0},
        "epoch_losses": [1.0, 0.5],
    }


def test_config_defaults_and_valid_boundaries():
    config = DDPConfig()
    assert config.world_size == 2
    assert config.n_samples == 16
    assert config.batch_size == 4
    assert config.world_size * config.batch_size == 8  # global batch
    # drop_last=False 允许每 rank 样本数少于 batch_size（最后一个不完整 batch 保留）
    DDPConfig(world_size=2, n_samples=1, batch_size=4, drop_last=False)
    # drop_last=True 且整除时合法
    DDPConfig(world_size=2, n_samples=4, batch_size=2, drop_last=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"world_size": 0},
        {"epochs": 0},
        {"n_samples": 0},
        {"batch_size": 0},
        {"in_features": 0},
        {"hidden": 0},
        {"out_features": 0},
        {"timeout_seconds": 0},
        {"lr": 0.0},
        {"lr": -0.1},
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"world_size": 1.5},
        {"epochs": True},
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        DDPConfig(**kwargs)


def test_config_rejects_drop_last_without_surviving_batches():
    with pytest.raises(ValueError, match="drop_last=True"):
        DDPConfig(world_size=2, n_samples=1, batch_size=1, drop_last=True)
    with pytest.raises(ValueError, match="drop_last=True"):
        DDPConfig(world_size=2, n_samples=4, batch_size=3, drop_last=True)


def test_dataset_determinism_negative_index_and_bounds():
    with pytest.raises(ValueError):
        RegressionDataset(0, 4, 0)
    with pytest.raises(ValueError):
        RegressionDataset(4, 0, 0)
    first = RegressionDataset(5, 3, seed=7)
    second = RegressionDataset(5, 3, seed=7)
    assert torch.equal(first.x, second.x)
    assert torch.equal(first.y, second.y)
    x_neg, y_neg = first[-1]
    x_last, y_last = first[4]
    assert torch.equal(x_neg, x_last)
    assert torch.equal(y_neg, y_last)
    with pytest.raises(IndexError):
        _ = first[5]
    with pytest.raises(IndexError):
        _ = first[-6]


def test_distributed_sampler_sharding_padding_and_epochs():
    divisible = _sampler_indices(16, 2, drop_last=False)
    assert [len(p) for p in divisible] == [8, 8]
    assert sorted(divisible[0] + divisible[1]) == list(range(16))

    uneven = _sampler_indices(9, 2, drop_last=False)
    assert [len(p) for p in uneven] == [5, 5]
    merged = uneven[0] + uneven[1]
    assert len(merged) == 10
    assert sorted(set(merged)) == list(range(9))
    assert len(merged) - len(set(merged)) == 1  # 补齐会复制一个样本

    dropped = _sampler_indices(9, 2, drop_last=True)
    assert [len(p) for p in dropped] == [4, 4]
    assert len(set(dropped[0] + dropped[1])) == 8  # 丢弃一个样本

    epoch0 = _sampler_indices(16, 2, drop_last=False, epoch=0)
    epoch0_again = _sampler_indices(16, 2, drop_last=False, epoch=0)
    epoch1 = _sampler_indices(16, 2, drop_last=False, epoch=1)
    assert epoch0 == epoch0_again
    assert epoch0 != epoch1


def test_single_process_full_batch_is_deterministic_and_index_sensitive():
    config = DDPConfig(world_size=2, n_samples=6, batch_size=2, epochs=1)
    all_indices = list(range(6))
    first = single_process_full_batch(config, all_indices)
    second = single_process_full_batch(config, all_indices)
    assert first["loss"] == second["loss"]
    assert set(first["grads"]) == {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    for name in first["grads"]:
        assert torch.equal(first["grads"][name], second["grads"][name])
    subset = single_process_full_batch(config, [0, 1, 2])
    assert abs(subset["loss"] - first["loss"]) > 1e-4


def test_gradient_contract_world_size_one():
    config = DDPConfig(world_size=1, epochs=1, n_samples=8, batch_size=8)
    summary = run_gradient_contract(config)
    assert summary["shard_sizes"] == [8]
    assert sorted(summary["reference_indices"]) == list(range(8))
    assert summary["max_abs_diff"] <= 1e-6
    assert summary["loss_mean_diff"] <= 1e-6
    assert summary["weight_sync_max_diff"] == 0.0
    assert summary["grad_sync_max_diff"] == 0.0
    assert dist.is_initialized() is False


def test_gradient_contract_world_size_two_matches_single_full_batch():
    config = DDPConfig()  # world=2, n_samples=16, shard=8 per rank
    summary = run_gradient_contract(config)
    assert summary["world_size"] == 2
    assert summary["shard_sizes"] == [8, 8]
    assert sorted(summary["reference_indices"]) == list(range(16))
    assert summary["max_abs_diff"] <= 1e-5
    assert summary["loss_mean_diff"] <= 1e-5
    assert summary["weight_sync_max_diff"] == 0.0
    assert summary["grad_sync_max_diff"] == 0.0
    # DDP 构造前各 rank 用不同种子初始化，参数和本应不同；构造后广播为 0 差异。
    assert summary["pre_ddp_param_sums"][0] != summary["pre_ddp_param_sums"][1]
    local = summary["local_losses"]
    assert local[0] != pytest.approx(local[1])
    assert sum(local) / len(local) == pytest.approx(summary["full_batch_loss"], abs=1e-5)
    assert dist.is_initialized() is False


def test_gradient_contract_uneven_samples_use_padded_sampler_set():
    config = DDPConfig(world_size=2, epochs=1, n_samples=9, batch_size=5, drop_last=False)
    summary = run_gradient_contract(config)
    assert summary["shard_sizes"] == [5, 5]
    assert len(summary["reference_indices"]) == 10
    assert sorted(set(summary["reference_indices"])) == list(range(9))
    assert summary["max_abs_diff"] <= 1e-5
    padded = single_process_full_batch(config, summary["reference_indices"])
    unique = single_process_full_batch(config, list(range(9)))
    unique_diff = max(
        (padded["grads"][name] - unique["grads"][name]).abs().max().item()
        for name in unique["grads"]
    )
    assert unique_diff > 0.01  # 证明 padding 的重复样本改变了“全量”梯度


@pytest.mark.parametrize(
    "find_unused,expect_error",
    [(True, False), (False, True)],
    ids=["flag_true", "flag_false"],
)
def test_unused_parameter_flag(find_unused, expect_error):
    config = DDPConfig(world_size=2, epochs=1, n_samples=8, batch_size=2)
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn(
            unused_worker,
            config,
            tmp,
            extra_args=(find_unused,),
            allow_errors=True,
        )
    assert len(results) == 2
    if expect_error:
        for result in results:
            assert result["steps_done"] == 1
            assert result["error_type"] == "RuntimeError"
            assert "Expected to have finished reduction" in result["error"]
    else:
        for result in results:
            assert "error" not in result
            assert result["steps_done"] == 2
            assert result["grad_present"]["fc1.weight"] is True
            assert result["grad_present"]["fc2.weight"] is True
            assert result["grad_present"]["unused.weight"] is False
            assert result["grad_present"]["unused.bias"] is False
    assert dist.is_initialized() is False


def test_ddp_training_weight_sync_rank0_checkpoint_and_profile():
    config = DDPConfig()  # 2 epochs × 2 batches/rank = 4 steps
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "init").write_text("stale-init-file", encoding="utf-8")
        summary = run_ddp_training(config, output_dir=out)
        assert sorted(p.name for p in out.glob("rank0_checkpoint*")) == [
            CHECKPOINT_FILENAME
        ]
        assert not (out / "rank1_checkpoint.pt").exists()
        assert not list(out.glob("*.tmp"))
        payload, model = load_checkpoint(out / CHECKPOINT_FILENAME, config)
        assert payload["epoch"] == config.epochs
        assert payload["sync"]["final_max_diff"] <= 1e-7
        assert any(t.numel() > 0 for t in payload["model"].values())
        assert sorted(model.state_dict()) == ["fc1.bias", "fc1.weight", "fc2.bias", "fc2.weight"]
        # 每个 rank 都有结果 JSON，且 rank1 不写 checkpoint
        for rank in range(2):
            assert (out / f"rank{rank}.json").exists()
    assert dist.is_initialized() is False
    assert len(summary["rank_results"]) == 2
    rank0, rank1 = summary["rank_results"]
    assert len(rank0["epoch_losses"]) == len(rank1["epoch_losses"]) == 2
    assert all(math.isfinite(x) for x in rank0["epoch_losses"] + rank1["epoch_losses"])
    assert rank0["epoch_losses"] != rank1["epoch_losses"]
    for result in summary["rank_results"]:
        assert result["total_steps"] == 4
        assert result["epoch_losses"][1] < result["epoch_losses"][0]
        assert result["sync_max_diff"] <= 1e-7
        assert result["init_weight_sync_max_diff"] <= 1e-7
        events = result["profile_events"]
        assert events["c10d::allreduce_"]["count"] == 4
        assert events["DistributedDataParallel.forward"]["count"] == 4
        assert events["c10d::broadcast_"]["count"] >= 1
        assert events["c10d::allreduce_"]["self_cpu_time_total_us"] > 0
    assert summary["sync_max_diff"] <= 1e-7
    assert summary["init_weight_sync_max_diff"] <= 1e-7
    ckpt = summary["checkpoint"]
    assert ckpt["exists"] is True
    assert ckpt["saved_by_rank"] == 0
    assert ckpt["epoch"] == config.epochs
    assert ckpt["model_keys"] == ["fc1.bias", "fc1.weight", "fc2.bias", "fc2.weight"]
    assert all(not key.startswith("module.") for key in ckpt["model_keys"])
    assert ckpt["optimizer_has_state"] is True
    assert ckpt["weights_only_load_ok"] is True
    assert ckpt["probe_max_abs_diff"] <= 1e-7


def test_training_with_different_per_rank_batch_size_stays_synced():
    # 16 个样本 / 2 rank = 每 rank 8 个样本；batch_size=8 时每 epoch 仅 1 步。
    config = DDPConfig(world_size=2, epochs=1, n_samples=16, batch_size=8)
    summary = run_ddp_training(config)
    for result in summary["rank_results"]:
        assert result["total_steps"] == 1
        assert result["sync_max_diff"] <= 1e-7
        events = result["profile_events"]
        assert events["c10d::allreduce_"]["count"] == 1
        assert events["DistributedDataParallel.forward"]["count"] == 1
    assert summary["sync_max_diff"] <= 1e-7
    assert summary["checkpoint"]["epoch"] == 1
    assert summary["checkpoint"]["probe_max_abs_diff"] <= 1e-7
    assert dist.is_initialized() is False


def test_load_checkpoint_valid(tmp_path):
    config = DDPConfig()
    payload = _valid_checkpoint(config)
    path = tmp_path / "valid.pt"
    torch.save(payload, path)
    loaded, model = load_checkpoint(path, config)
    assert loaded["epoch"] == config.epochs
    for name, tensor in payload["model"].items():
        assert torch.equal(model.state_dict()[name], tensor)


def test_load_checkpoint_rejects_malformed_payloads(tmp_path):
    config = DDPConfig()
    base = _valid_checkpoint(config)
    cases = {
        "not_dict": [1, 2, 3],
        "missing_keys": {k: v for k, v in base.items() if k != "optimizer"},
        "bad_version": {**base, "format_version": 999},
        "saved_by_rank1": {**base, "saved_by_rank": 1},
        "config_mismatch": {**base, "config": {**base["config"], "lr": 0.5}},
        "module_prefix": {
            **base,
            "model": {f"module.{k}": v for k, v in base["model"].items()},
        },
        "empty_model": {**base, "model": {}},
    }
    for name, payload in cases.items():
        path = tmp_path / f"{name}.pt"
        torch.save(payload, path)
        with pytest.raises(ValueError):
            load_checkpoint(path, config)
    bad_shape = {
        **base,
        "model": {**base["model"], "fc1.weight": torch.zeros(1, 1)},
    }
    path = tmp_path / "bad_shape.pt"
    torch.save(bad_shape, path)
    with pytest.raises(RuntimeError):
        load_checkpoint(path, config)


def test_save_checkpoint_atomic_replaces_file_and_cleans_tmp(tmp_path):
    config = DDPConfig()
    payload = _valid_checkpoint(config)
    path = tmp_path / CHECKPOINT_FILENAME
    save_checkpoint_atomic(payload, path)
    save_checkpoint_atomic({**payload, "epoch": 7}, path)
    assert path.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded["epoch"] == 7
