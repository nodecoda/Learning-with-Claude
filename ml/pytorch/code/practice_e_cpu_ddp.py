"""练习 E：CPU/Gloo 2 进程 DDP —— 梯度契约、权重同步、rank0 checkpoint 与诊断。

从仓库根目录运行：.scratch/pytorch-env/bin/python ml/pytorch/code/practice_e_cpu_ddp.py
每次运行使用唯一的 file:// rendezvous 文件与显式 timeout，并在 finally 中销毁进程组。
"""
from __future__ import annotations

import dataclasses, datetime as dt, json, math, os, platform, tempfile, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch, torch.distributed as dist, torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

FORMAT_VERSION = 1
CHECKPOINT_FILENAME = "rank0_checkpoint.pt"
REQUIRED_CHECKPOINT_KEYS = {"format_version", "saved_by_rank", "config", "epoch",
                            "model", "optimizer", "sync", "epoch_losses"}

@dataclass(frozen=True)
class DDPConfig:
    world_size: int = 2
    epochs: int = 2
    n_samples: int = 16
    batch_size: int = 4
    in_features: int = 4
    hidden: int = 6
    out_features: int = 1
    lr: float = 0.05
    seed: int = 2026
    sampler_seed: int = 2026
    shuffle: bool = True
    drop_last: bool = False
    timeout_seconds: int = 30

    def __post_init__(self) -> None:
        names = ("world_size", "epochs", "n_samples", "batch_size",
                 "in_features", "hidden", "out_features", "timeout_seconds")
        for name in names:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if (isinstance(self.lr, bool) or not isinstance(self.lr, (int, float))
                or not math.isfinite(self.lr) or self.lr <= 0):
            raise ValueError(f"lr must be a positive finite number, got {self.lr!r}")
        per_rank = (self.n_samples // self.world_size if self.drop_last
                    else math.ceil(self.n_samples / self.world_size))
        if self.drop_last and (per_rank == 0 or self.batch_size > per_rank):
            raise ValueError(f"drop_last=True needs 1 <= batch_size <= per-rank samples; "
                             f"got batch_size={self.batch_size}, per_rank={per_rank}")

    def to_dict(self) -> dict[str, Any]: return dataclasses.asdict(self)

class RegressionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, n_samples: int, in_features: int, seed: int) -> None:
        if n_samples < 1 or in_features < 1:
            raise ValueError("n_samples and in_features must be positive")
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n_samples, in_features, generator=g)
        true_w = torch.randn(in_features, 1, generator=g)
        self.y = self.x @ true_w + torch.randn(1, generator=g) + 0.2 * torch.randn(
            n_samples, 1, generator=g)

    def __len__(self) -> int: return len(self.x)
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]

class TinyMLP(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))

def make_model(config: DDPConfig, seed: int | None = None) -> nn.Module:
    torch.manual_seed(config.seed if seed is None else seed)
    return TinyMLP(config.in_features, config.hidden, config.out_features)

def _gathered_max_diff(tensors: list[torch.Tensor]) -> float:
    """跨 rank all_gather 展平张量，返回所有 rank 两两最大绝对差。"""
    flat = torch.cat([t.detach().reshape(-1) for t in tensors])
    gathered = [torch.empty_like(flat) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, flat)
    return max((a - b).abs().max().item() for a in gathered for b in gathered)

def single_process_full_batch(config: DDPConfig,
                              indices: list[int] | None = None) -> dict[str, Any]:
    """单进程参考：一次 forward/backward 处理整份（或指定索引）数据。"""
    data = RegressionDataset(config.n_samples, config.in_features, config.seed)
    x, y = (data.x, data.y) if indices is None else (data.x[indices], data.y[indices])
    model = make_model(config, seed=config.seed)
    loss = F.mse_loss(model(x), y)
    loss.backward()
    return {"loss": loss.item(), "grads": {
        n: p.grad.detach().clone() for n, p in model.named_parameters()}}

def _init_group(rank: int, world_size: int, config: DDPConfig, init_file: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size,
        timeout=dt.timedelta(seconds=config.timeout_seconds))

def _spawn(worker: Any, config: DDPConfig, out_dir: str | Path,
           extra_args: tuple[Any, ...] = (), *, allow_errors: bool = False) -> list[dict[str, Any]]:
    """清理旧 rendezvous 文件、spawn world_size 个进程并收集各 rank JSON。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    init_file = out / "init"
    if init_file.exists(): init_file.unlink()
    mp.spawn(worker, nprocs=config.world_size, join=True, args=(
        config.world_size, config.to_dict(), str(init_file), str(out), *extra_args))
    results = [json.loads((out / f"rank{r}.json").read_text()) for r in range(config.world_size)]
    errors = [r for r in results if "error" in r]
    if errors and not allow_errors:
        raise RuntimeError("; ".join(f"rank{r['rank']}: {r['error']}" for r in errors))
    return results

def gradient_worker(rank: int, world_size: int, config_dict: dict[str, Any],
                    init_file: str, out_dir: str) -> None:
    """每个 rank 把自己的完整 shard 作为一个 local batch，再对比 DDP 梯度。"""
    config, out, result = DDPConfig(**config_dict), Path(out_dir), {"rank": rank}
    torch.set_num_threads(1)
    try:
        _init_group(rank, world_size, config, init_file)
        dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=config.shuffle,
            seed=config.sampler_seed, drop_last=config.drop_last)
        sampler.set_epoch(0)
        shard_indices = [int(i) for i in sampler]
        loader = DataLoader(dataset, batch_size=len(sampler), sampler=sampler, num_workers=0)
        # 故意用 rank 相关种子初始化；DDP 构造时会把 rank0 参数广播给其他 rank。
        model = make_model(config, seed=config.seed + rank)
        pre_sum = float(sum(p.detach().double().sum() for p in model.parameters()))
        ddp = DDP(model)
        init_diff = _gathered_max_diff(list(model.parameters()))
        xb, yb = next(iter(loader))
        loss = F.mse_loss(ddp(xb), yb)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in ddp.module.named_parameters()}
        result.update({"local_loss": loss.item(), "shard_size": len(shard_indices),
                       "pre_ddp_param_sum": pre_sum, "init_weight_sync_max_diff": init_diff,
                       "grad_sync_max_diff": _gathered_max_diff(list(grads.values()))})
        torch.save({"grads": grads}, out / f"grads_rank{rank}.pt")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        (out / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")
        if dist.is_initialized():
            dist.destroy_process_group()

def run_gradient_contract(config: DDPConfig) -> dict[str, Any]:
    """验证 DDP 梯度等于单进程 full-batch（按 DistributedSampler 实际索引）。"""
    dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
    indices: list[int] = []
    for rank in range(config.world_size):
        sampler = DistributedSampler(
            dataset, num_replicas=config.world_size, rank=rank, shuffle=config.shuffle,
            seed=config.sampler_seed, drop_last=config.drop_last)
        sampler.set_epoch(0)
        indices.extend(int(i) for i in sampler)
    torch.set_num_threads(1)
    reference = single_process_full_batch(config, indices)
    with tempfile.TemporaryDirectory() as tmp:
        results = _spawn(gradient_worker, config, tmp)
        rank_grads = [torch.load(Path(tmp) / f"grads_rank{r}.pt", map_location="cpu",
                                 weights_only=True)["grads"] for r in range(config.world_size)]
        per_param = {name: max((g[name] - ref).abs().max().item() for g in rank_grads)
                     for name, ref in reference["grads"].items()}
    losses = [r["local_loss"] for r in results]
    return {
        "world_size": config.world_size, "n_samples": config.n_samples,
        "shard_sizes": [r["shard_size"] for r in results],
        "local_losses": losses, "full_batch_loss": reference["loss"],
        "loss_mean_diff": abs(sum(losses) / len(losses) - reference["loss"]),
        "per_param_max_diff": per_param, "max_abs_diff": max(per_param.values()),
        "weight_sync_max_diff": max(r["init_weight_sync_max_diff"] for r in results),
        "grad_sync_max_diff": max(r["grad_sync_max_diff"] for r in results),
        "pre_ddp_param_sums": [r["pre_ddp_param_sum"] for r in results],
        "reference_indices": indices}

def train_worker(rank: int, world_size: int, config_dict: dict[str, Any],
                 init_file: str, out_dir: str) -> None:
    config, out, result = DDPConfig(**config_dict), Path(out_dir), {"rank": rank}
    torch.set_num_threads(1)
    start = time.perf_counter()
    try:
        _init_group(rank, world_size, config, init_file)
        dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
        model = make_model(config, seed=config.seed + rank)
        ddp = DDP(model)
        init_diff = _gathered_max_diff(list(model.parameters()))
        optimizer = torch.optim.SGD(ddp.parameters(), lr=config.lr)
        epoch_losses: list[float] = []
        total_steps = 0
        prof = profile(activities=[ProfilerActivity.CPU])
        with prof:
            for epoch in range(config.epochs):
                sampler = DistributedSampler(
                    dataset, num_replicas=world_size, rank=rank, shuffle=config.shuffle,
                    seed=config.sampler_seed, drop_last=config.drop_last)
                sampler.set_epoch(epoch)  # 每个 epoch 换顺序；恢复训练时必须保存 epoch
                loader = DataLoader(dataset, batch_size=config.batch_size, sampler=sampler,
                                    num_workers=0, drop_last=config.drop_last)
                losses: list[float] = []
                for xb, yb in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.mse_loss(ddp(xb), yb)
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.item())
                    total_steps += 1
                if not losses:
                    raise ValueError(f"rank {rank}: DataLoader produced no batches")
                epoch_losses.append(sum(losses) / len(losses))
        sync_diff = _gathered_max_diff(list(model.parameters()))
        with torch.inference_mode():
            probe_output = model(dataset.x[:2]).detach().tolist()
        result.update({
            "epoch_losses": epoch_losses, "total_steps": total_steps,
            "init_weight_sync_max_diff": init_diff, "sync_max_diff": sync_diff,
            "probe_output": probe_output,
            "elapsed_ms_with_profiler": (time.perf_counter() - start) * 1000.0,
            "profile_events": {e.key: {"count": int(e.count), "self_cpu_time_total_us":
                                       round(float(e.self_cpu_time_total), 3)}
                               for e in prof.key_averages()
                               if "c10d" in e.key or "DistributedDataParallel" in e.key}})
        if rank == 0:
            # 只由 rank0 写 checkpoint；保存 model.state_dict()，不是 ddp.state_dict()。
            payload = {
                "format_version": FORMAT_VERSION, "saved_by_rank": 0,
                "config": config.to_dict(), "epoch": config.epochs,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "sync": {"init_max_diff": init_diff, "final_max_diff": sync_diff},
                "epoch_losses": epoch_losses}
            save_checkpoint_atomic(payload, out / CHECKPOINT_FILENAME)
        dist.barrier()
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        (out / f"rank{rank}.json").write_text(json.dumps(result), encoding="utf-8")
        if dist.is_initialized():
            dist.destroy_process_group()

def save_checkpoint_atomic(payload: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()

def load_checkpoint(path: str | Path,
                    config: DDPConfig | None = None) -> tuple[dict[str, Any], TinyMLP]:
    """以 weights_only=True 读取并校验 rank0 checkpoint，返回 payload 与新鲜模型。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must be a dict")
    missing = sorted(REQUIRED_CHECKPOINT_KEYS - set(payload))
    if missing:
        raise ValueError(f"checkpoint missing keys: {missing}")
    if payload["format_version"] != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version: {payload['format_version']!r}")
    if payload["saved_by_rank"] != 0:
        raise ValueError(f"checkpoint must be saved by rank0, got {payload['saved_by_rank']!r}")
    if config is not None and payload["config"] != config.to_dict():
        raise ValueError("checkpoint config does not match the requested config")
    state = payload["model"]
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint model must be a non-empty state_dict")
    if any(key.startswith("module.") for key in state):
        raise ValueError("checkpoint model keys must not start with 'module.'; "
                         "save ddp.module.state_dict()")
    cfg = payload["config"]
    model = TinyMLP(int(cfg["in_features"]), int(cfg["hidden"]), int(cfg["out_features"]))
    model.load_state_dict(state, strict=True)
    return payload, model

def run_ddp_training(config: DDPConfig,
                     output_dir: str | Path | None = None) -> dict[str, Any]:
    if output_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return run_ddp_training(config, tmp)
    out = Path(output_dir)
    results = _spawn(train_worker, config, out)
    payload, loaded_model = load_checkpoint(out / CHECKPOINT_FILENAME, config)
    dataset = RegressionDataset(config.n_samples, config.in_features, config.seed)
    with torch.inference_mode():
        probe_output = loaded_model(dataset.x[:2]).detach().tolist()
    probe_diff = max(abs(a - b) for row_a, row_b in zip(results[0]["probe_output"], probe_output)
                     for a, b in zip(row_a, row_b))
    return {
        "config": config.to_dict(), "rank_results": results,
        "sync_max_diff": max(r["sync_max_diff"] for r in results),
        "init_weight_sync_max_diff": max(r["init_weight_sync_max_diff"] for r in results),
        "checkpoint": {
            "exists": (out / CHECKPOINT_FILENAME).exists(),
            "checkpoint_files": sorted(p.name for p in out.glob("rank0_checkpoint*")),
            "saved_by_rank": payload["saved_by_rank"], "epoch": payload["epoch"],
            "model_keys": sorted(payload["model"]),
            "optimizer_has_state": "state" in payload["optimizer"],
            "probe_max_abs_diff": probe_diff, "weights_only_load_ok": True},
        "profile_events": results[0]["profile_events"]}

def main() -> None:
    torch.set_num_threads(1)
    config = DDPConfig()
    print(f"environment: python={platform.python_version()} torch={torch.__version__} "
          f"cuda={torch.cuda.is_available()} gloo={dist.is_gloo_available()} "
          f"nccl={dist.is_nccl_available()} mpi={dist.is_mpi_available()} "
          f"threads={torch.get_num_threads()} platform={platform.platform()}")
    print(f"config: world={config.world_size} epochs={config.epochs} "
          f"n_samples={config.n_samples} per_rank_batch={config.batch_size} "
          f"global_batch={config.world_size * config.batch_size} seed={config.seed}")
    contract = run_gradient_contract(config)
    print(f"gradient contract: shard_sizes={contract['shard_sizes']} "
          f"local_losses={[round(x, 8) for x in contract['local_losses']]} "
          f"full_batch_loss={contract['full_batch_loss']:.10f} "
          f"loss_mean_diff={contract['loss_mean_diff']:.3e}")
    print("  per_param_max_diff="
          f"{ {k: round(v, 10) for k, v in contract['per_param_max_diff'].items()} }")
    print(f"  max_abs_diff={contract['max_abs_diff']:.3e} "
          f"weight_sync_max_diff={contract['weight_sync_max_diff']:.3e} "
          f"grad_sync_max_diff={contract['grad_sync_max_diff']:.3e}")
    training = run_ddp_training(config)
    for r in training["rank_results"]:
        print(f"rank{r['rank']}: epoch_losses={[round(x, 8) for x in r['epoch_losses']]} "
              f"steps={r['total_steps']} sync_max_diff={r['sync_max_diff']:.3e} "
              f"elapsed_ms_with_profiler={r['elapsed_ms_with_profiler']:.2f}")
    ckpt = training["checkpoint"]
    print(f"weight sync: max_abs_diff={training['sync_max_diff']:.3e} "
          f"init_sync_max_diff={training['init_weight_sync_max_diff']:.3e}")
    print(f"checkpoint: saved_by_rank={ckpt['saved_by_rank']} epoch={ckpt['epoch']} "
          f"files={ckpt['checkpoint_files']} model_keys={ckpt['model_keys']} "
          f"optimizer_has_state={ckpt['optimizer_has_state']} "
          f"weights_only_load_ok={ckpt['weights_only_load_ok']} "
          f"probe_max_abs_diff={ckpt['probe_max_abs_diff']:.3e}")
    for key, event in sorted(training["profile_events"].items()):
        print(f"profile(rank0): {key} count={event['count']} "
              f"self_cpu_us={event['self_cpu_time_total_us']:.2f}")
    print("after_spawn: is_initialized=", dist.is_initialized())

if __name__ == "__main__":
    main()
