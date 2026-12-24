"""Ch 22: Tensor Parallel 切分/集合通信纯 torch 模拟（不启动多卡引擎）。

验证：
- ColumnParallelLinear（按输出切）与 RowParallelLinear（按输入切）
- 两层 MLP：Column -> activation -> Row -> all-reduce 与未分片结果一致
- ring all-reduce / all-gather 通信量估算
- Pipeline bubble 与 DP/EP 放置的简单预算

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/22_tp_sim.py
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

torch.set_printoptions(precision=5, sci_mode=False)


def split_weight_rows(weight: torch.Tensor, tp_size: int) -> list[torch.Tensor]:
    """ColumnParallelLinear：W 形状 [out, in]，沿 out 维切到各 rank。"""
    assert weight.shape[0] % tp_size == 0, f"{weight.shape[0]} not divisible by {tp_size}"
    return list(torch.chunk(weight, tp_size, dim=0))


def split_weight_cols(weight: torch.Tensor, tp_size: int) -> list[torch.Tensor]:
    """RowParallelLinear：W 形状 [out, in]，沿 in 维切到各 rank。"""
    assert weight.shape[1] % tp_size == 0, f"{weight.shape[1]} not divisible by {tp_size}"
    return list(torch.chunk(weight, tp_size, dim=1))


def column_parallel_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tp_size: int,
    *,
    gather_output: bool = False,
) -> list[torch.Tensor] | torch.Tensor:
    """模拟 ColumnParallelLinear.forward。

    rank r 计算 y_r = x @ W_r^T + b_r，W_r 形状 [out/P, in]。
    默认 gather_output=False：输出保持分片，供后继 RowParallelLinear 消费。
    """
    w_parts = split_weight_rows(weight, tp_size)
    b_parts = [None] * tp_size if bias is None else list(torch.chunk(bias, tp_size, dim=0))
    partials = []
    for r, (w_r, b_r) in enumerate(zip(w_parts, b_parts)):
        y_r = x @ w_r.T
        if b_r is not None:
            y_r = y_r + b_r
        partials.append(y_r)
    if gather_output:
        return torch.cat(partials, dim=-1)
    return partials


def row_parallel_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    tp_size: int,
    *,
    input_is_parallel: bool = False,
) -> torch.Tensor:
    """模拟 RowParallelLinear.forward：沿输入维切，末了 all-reduce 求和。

    rank 0 加完整 bias，其余 rank 不加；这样 all-reduce 后 bias 只出现一次。
    """
    if input_is_parallel:
        assert x.shape[-1] % tp_size == 0
        x_parts = list(torch.chunk(x, tp_size, dim=-1))
    else:
        x_parts = [x] * tp_size
    w_parts = split_weight_cols(weight, tp_size)
    assert len(x_parts) == tp_size and len(w_parts) == tp_size

    partials = []
    for r, (x_r, w_r) in enumerate(zip(x_parts, w_parts)):
        y_r = x_r @ w_r.T
        if r == 0 and bias is not None:
            y_r = y_r + bias
        partials.append(y_r)

    # tensor_model_parallel_all_reduce：每 rank 得到相同完整结果。
    return torch.stack(partials, dim=0).sum(dim=0)


def unsharded_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    h = F.gelu(x @ w1.T + b1)
    return h @ w2.T + b2


def tp_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    # W1 按输出切：每 rank 只算自己的一段 hidden，不 all-gather。
    h_parts = column_parallel_linear(x, w1, b1, tp_size, gather_output=False)
    assert isinstance(h_parts, list)
    h_parts = [F.gelu(h) for h in h_parts]

    # 每个 rank 把自己的 h_r 和 W2 的输入 shard 相乘，然后 all-reduce。
    w2_parts = split_weight_cols(w2, tp_size)
    partials = []
    for r, (h_r, w2_r) in enumerate(zip(h_parts, w2_parts)):
        partial = h_r @ w2_r.T
        if r == 0:
            # RowParallelLinear bias 只在 rank 0 加一次，随后 all-reduce 传播。
            partial = partial + b2
        partials.append(partial)
    return torch.stack(partials, dim=0).sum(dim=0)


def ring_allreduce_bytes(message_bytes: int, tp_size: int) -> tuple[int, int]:
    """经典 ring all-reduce 的 B/rank 发送量与全环链路总流量（近似）。"""
    if tp_size == 1:
        return 0, 0
    per_rank = math.ceil(2.0 * (tp_size - 1) / tp_size * message_bytes)
    total_links = 2 * (tp_size - 1) * message_bytes
    return per_rank, total_links


def allgather_bytes(full_tensor_bytes: int, tp_size: int) -> tuple[int, int]:
    if tp_size == 1:
        return 0, 0
    per_rank = math.ceil((tp_size - 1) / tp_size * full_tensor_bytes)
    total_links = (tp_size - 1) * full_tensor_bytes
    return per_rank, total_links


def pipeline_bubble_fraction(pp_size: int, microbatches: int) -> float:
    """朴素 GPipe 调度：总时间槽 m + P - 1，理想 m，空泡比例 (P-1)/(m+P-1)。"""
    return (pp_size - 1) / (microbatches + pp_size - 1)


def demo_correctness() -> None:
    gen = torch.Generator(device="cpu").manual_seed(20261224)
    batch, hidden, ffn = 8, 64, 128
    x = torch.randn(batch, hidden, generator=gen, dtype=torch.float32)
    w1 = torch.randn(ffn, hidden, generator=gen) / math.sqrt(hidden)
    b1 = torch.randn(ffn, generator=gen) * 0.05
    w2 = torch.randn(hidden, ffn, generator=gen) / math.sqrt(ffn)
    b2 = torch.randn(hidden, generator=gen) * 0.05

    print("== TP=1..8: MLP 数值对拍 ==")
    ref = unsharded_mlp(x, w1, b1, w2, b2)
    for tp in (1, 2, 4, 8):
        out = tp_mlp(x, w1, b1, w2, b2, tp)
        max_abs = (out - ref).abs().max().item()
        rel_l2 = ((out - ref).norm() / ref.norm()).item()
        print(
            f"tp={tp:<2} max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} "
            f"allclose(atol=1e-5,rtol=1e-4)={torch.allclose(out, ref, atol=1e-5, rtol=1e-4)}"
        )

    print("\n== ColumnParallelLinear gather_output 对拍 ==")
    full = x @ w1.T + b1
    gathered = column_parallel_linear(x, w1, b1, tp_size=4, gather_output=True)
    assert isinstance(gathered, torch.Tensor)
    print(
        f"shape={tuple(gathered.shape)} max_abs={(gathered - full).abs().max().item():.3e} "
        f"allclose={torch.allclose(gathered, full, atol=1e-6, rtol=1e-5)}"
    )

    print("\n== 常见错误：切分维度不能整除 ==")
    from vllm.distributed.utils import divide

    try:
        divide(130, 4)
    except Exception as exc:  # noqa: BLE001
        print(f"divide(130,4) -> {type(exc).__name__}: {exc}")

    print("\n== 常见错误：把完整输入喂给按输入切分的 W2 ==")
    w2_half = split_weight_cols(w2, 2)[0]  # [hidden, ffn/2]
    h_full = F.gelu(x @ w1.T + b1)  # [batch, ffn]
    try:
        _ = h_full @ w2_half.T
    except Exception as exc:  # noqa: BLE001
        print(f"h{tuple(h_full.shape)} @ W2_half.T{tuple(w2_half.T.shape)} -> {type(exc).__name__}: {exc}")


def demo_communication() -> None:
    batch, hidden, dtype_bytes, layers = 8, 768, 2, 12
    tokens_bytes = batch * hidden * dtype_bytes
    print("== all-reduce 通信量模型（单步 decode batch=8, hidden=768, FP16）==")
    print(f"payload per all-reduce = B*H*2 = {tokens_bytes} bytes")
    print("假设每层 2 次 row-parallel all-reduce（attention o_proj + MLP down_proj），12 层共 24 次")
    for tp in (1, 2, 4, 8):
        per_rank, total_links = ring_allreduce_bytes(tokens_bytes, tp)
        step_per_rank = per_rank * (layers * 2)
        step_total_links = total_links * (layers * 2)
        print(
            f"tp={tp}: per_ar_rank={per_rank} B, per_ar_links={total_links} B; "
            f"step_rank={step_per_rank} B, step_links={step_total_links} B "
            f"({step_total_links / 2**20:.3f} MiB)"
        )

    print("\n== all-gather（如 ColumnParallelLinear gather_output=True）==")
    full_bytes = 8 * 128 * 2
    for tp in (1, 2, 4):
        per_rank, total_links = allgather_bytes(full_bytes, tp)
        print(f"tp={tp}: full={full_bytes} B per_rank={per_rank} B total_links={total_links} B")

    print("\n== PP bubble（m microbatches）==")
    for pp in (1, 2, 4, 8):
        frac = pipeline_bubble_fraction(pp, microbatches=8)
        print(f"PP={pp}, m=8 -> bubble_fraction={frac:.3f}")


def demo_placement() -> None:
    print("== world size / 放置预算（公式示意）==")
    for tp, pp in ((1, 1), (4, 1), (8, 2), (2, 4)):
        print(f"TP={tp} PP={pp} -> engine workers = TP*PP = {tp * pp}")
    model_gb = 2.0  # 1B 参数、FP16 权重
    for tp, dp in ((1, 1), (4, 1), (4, 2), (8, 4)):
        per_gpu = model_gb / tp
        total_gpu = per_gpu * tp * dp
        print(
            f"model={model_gb:.1f} GiB TP={tp} DP={dp}: weight/GPU={per_gpu:.3f} GiB, "
            f"weight 总占用={total_gpu:.3f} GiB（DP 副本各自维护独立 KV cache）"
        )
    for experts, ep in ((64, 4), (256, 8), (256, 16)):
        print(f"experts={experts} EP={ep} -> experts/rank={experts // ep} (整除={experts % ep == 0})")


def main() -> None:
    print(f"torch={torch.__version__} threads={torch.get_num_threads()}")
    demo_correctness()
    demo_communication()
    demo_placement()


if __name__ == "__main__":
    main()
