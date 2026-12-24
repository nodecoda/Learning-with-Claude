"""Ch 23: 量化误差、显存收益与 MoE 路由 toy simulation（纯 torch）。

覆盖：
- per-tensor / per-token / per-channel INT8 量化误差
- FP8 E4M3 cast 的 per-tensor / per-token 对比（CPU cast 模拟，不调用 GPU kernel）
- W4A16 group-wise 量化误差与参数字节估算
- KV cache FP16 vs FP8 容量估算（opt-125m 参数）
- MoE top-k 路由、专家负载与加权输出 toy
- 真实 AutoAWQConfig 参数错误、零行除零导致的 NaN 断言错误

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/23_quant_demo.py
"""

from __future__ import annotations

import math

import torch

torch.set_printoptions(precision=5, sci_mode=False)


def error_stats(original: torch.Tensor, reconstructed: torch.Tensor) -> dict[str, float]:
    diff = original.float() - reconstructed.float()
    rel = diff.norm() / original.float().norm().clamp_min(1e-12)
    return {
        "max_abs": diff.abs().max().item(),
        "mean_abs": diff.abs().mean().item(),
        "rel_l2": rel.item(),
    }


def quantize_int8_per_tensor(x: torch.Tensor) -> torch.Tensor:
    scale = x.abs().amax().clamp_min(1e-12) / 127.0
    q = torch.round(x / scale).clamp(-127, 127)
    return q * scale


def quantize_int8_per_row(x: torch.Tensor) -> torch.Tensor:
    """2D 输入时：激活按 token（每一行）或用权重按输出 channel（每一行）。"""
    scale = (x.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-12)
    q = torch.round(x / scale).clamp(-127, 127)
    return q * scale


def quantize_fp8_per_tensor(x: torch.Tensor) -> torch.Tensor:
    # E4M3FN 最大有限值 448；这里用显式 scale 避免直接 cast 溢出成 NaN。
    scale = x.abs().amax().clamp_min(1e-12) / 448.0
    return (x / scale).to(torch.float8_e4m3fn).float() * scale


def quantize_fp8_per_row(x: torch.Tensor) -> torch.Tensor:
    scale = (x.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1e-12)
    return (x / scale).to(torch.float8_e4m3fn).float() * scale


def quantize_w4_group(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """W4A16 风格的 group-wise 仿射量化（仅在最后一维分组）。"""
    rows, cols = x.shape
    if group_size <= 0 or cols % group_size != 0:
        raise ValueError(f"cols={cols} must be divisible by positive group_size={group_size}")
    groups = cols // group_size
    xg = x.reshape(rows, groups, group_size)
    x_min = xg.amin(dim=-1, keepdim=True)
    x_max = xg.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp_min(1e-12) / 15.0
    q = torch.round((xg - x_min) / scale).clamp(0, 15)
    deq = q * scale + x_min
    return deq.reshape(rows, cols)


def tensor_storage_bytes(rows: int, cols: int) -> dict[str, int]:
    fp16 = rows * cols * 2
    int8 = rows * cols + rows * 4  # 每输出 channel 一个 FP32 scale
    groups128 = cols // 128
    w4_g128 = rows * cols // 2 + rows * groups128 * 4  # 4-bit 权重 + 每组 scale/min 各 FP16
    groups64 = cols // 64
    w4_g64 = rows * cols // 2 + rows * groups64 * 4
    return {
        "fp16": fp16,
        "int8_per_channel": int8,
        "w4_group128": w4_g128,
        "w4_group64": w4_g64,
    }


def demo_activation_quant() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(20261224)
    tokens, hidden = 8, 768
    act = torch.randn(tokens, hidden, generator=gen) * 0.5
    outlier_token, outlier_feat = 2, 17
    act[outlier_token, outlier_feat] = 40.0

    q_tensor = quantize_int8_per_tensor(act)
    q_token = quantize_int8_per_row(act)

    print("== activation INT8: per-tensor vs per-token ==")
    print(f"shape={tuple(act.shape)} outlier=act[{outlier_token},{outlier_feat}]={act[outlier_token, outlier_feat].item():.1f}, amax={act.abs().max().item():.1f}")
    for name, q in (("per-tensor", q_tensor), ("per-token", q_token)):
        st = error_stats(act, q)
        print(f"{name:<10} max_abs={st['max_abs']:.5f} mean_abs={st['mean_abs']:.5f} rel_l2={st['rel_l2']:.5f}")
    non_outlier = torch.ones(tokens, dtype=torch.bool)
    non_outlier[outlier_token] = False
    for name, q in (("per-tensor", q_tensor), ("per-token", q_token)):
        mean_non = (act[non_outlier] - q[non_outlier]).abs().mean().item()
        print(f"{name:<10} non-outlier rows mean_abs={mean_non:.6f}")

    fp8_tensor = quantize_fp8_per_tensor(act)
    fp8_token = quantize_fp8_per_row(act)
    print("\n== activation FP8 E4M3FN cast: per-tensor vs per-token ==")
    for name, q in (("fp8-per-tensor", fp8_tensor), ("fp8-per-token", fp8_token)):
        st = error_stats(act, q)
        print(f"{name:<14} max_abs={st['max_abs']:.5f} mean_abs={st['mean_abs']:.5f} rel_l2={st['rel_l2']:.5f}")
    return act, q_token, fp8_token


def demo_weight_quant(act: torch.Tensor, act_int8: torch.Tensor) -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    out_dim, in_dim = 256, 768
    weight = torch.randn(out_dim, in_dim, generator=gen) / math.sqrt(in_dim)
    # 一个输出 channel 权重特别大，观察 per-tensor 被它拖累、per-channel 隔离它。
    weight[7] *= 20.0

    w_tensor = quantize_int8_per_tensor(weight)
    w_channel = quantize_int8_per_row(weight)
    w4 = quantize_w4_group(weight, group_size=128)

    print("\n== weight quant on [256, 768] ==")
    print(f"outlier_channel_abs_max={weight[7].abs().max().item():.4f}, global_abs_max={weight.abs().max().item():.4f}")
    for name, q in (
        ("int8-per-tensor", w_tensor),
        ("int8-per-channel", w_channel),
        ("w4-group128", w4),
    ):
        st = error_stats(weight, q)
        print(f"{name:<18} max_abs={st['max_abs']:.6f} mean_abs={st['mean_abs']:.6f} rel_l2={st['rel_l2']:.6f}")

    print("\n== GEMM output error (Y = X @ W.T) ==")
    y_ref = act @ weight.T
    y_tensor = quantize_int8_per_tensor(act) @ w_tensor.T
    y_w8a8 = act_int8 @ w_channel.T
    y_w4a16 = act @ w4.T
    for name, y in (
        ("int8-w8a8 (per-tensor)", y_tensor),
        ("int8-w8a8 (per-token/per-channel)", y_w8a8),
        ("w4a16 (act fp16, weight group128)", y_w4a16),
    ):
        st = error_stats(y_ref, y)
        print(f"{name:<36} max_abs={st['max_abs']:.6f} rel_l2={st['rel_l2']:.6f}")

    print("\n== weight storage bytes for [256, 768] ==")
    sizes = tensor_storage_bytes(out_dim, in_dim)
    fp16 = sizes["fp16"]
    for name, nbytes in sizes.items():
        ratio = fp16 / nbytes
        bits_per_weight = nbytes * 8 / (out_dim * in_dim)
        print(
            f"{name:<18} bytes={nbytes:>7} compression={ratio:.2f}x "
            f"effective_bits/weight={bits_per_weight:.3f}"
        )
    print("注：scale/min 视实现可用 FP16/FP32，此处计入 4 bytes/group；只表示存储估算。")


def demo_kv_and_moe() -> None:
    print("\n== KV cache budget: opt-125m style (12 layers, 12 KV heads, head_dim 64) ==")
    layers, kv_heads, head_dim = 12, 12, 64
    fp16_token = 2 * layers * kv_heads * head_dim * 2
    fp8_token = 2 * layers * kv_heads * head_dim * 1
    tokens = 135_552
    print(f"FP16 bytes/token = 2*12*12*64*2 = {fp16_token}")
    print(f"FP8  bytes/token = 2*12*12*64*1 = {fp8_token} (不含 scale/对齐开销)")
    print(
        f"{tokens} tokens: FP16={tokens * fp16_token / 2**30:.3f} GiB, "
        f"FP8≈{tokens * fp8_token / 2**30:.3f} GiB"
    )
    print("结论：理想化纯字节减半；实际可用 token 数还受 per-tensor/per-head scale 与 block 对齐影响。")

    print("\n== MoE top-k router toy: 4 tokens, 8 experts, top_k=2 ==")
    gen = torch.Generator(device="cpu").manual_seed(11)
    router_logits = torch.randn(4, 8, generator=gen)
    probs = torch.softmax(router_logits, dim=-1)
    topk_probs, topk_ids = torch.topk(probs, k=2, dim=-1)
    weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
    loads = torch.bincount(topk_ids.flatten(), minlength=8)
    print(f"topk_ids=\n{topk_ids.tolist()}")
    print(f"renormalized weights=\n{weights.round(decimals=4).tolist()}")
    print(
        f"expert_loads={loads.tolist()} max={loads.max().item()} mean={loads.float().mean().item():.2f} "
        f"idle_experts={(loads == 0).sum().item()}"
    )

    expert_out = torch.randn(8, 4, generator=gen)
    mixed = torch.zeros(4, 4)
    for t in range(4):
        for j in range(2):
            mixed[t] += weights[t, j] * expert_out[topk_ids[t, j]]
    print(f"weighted expert output[0]={mixed[0].round(decimals=4).tolist()} (shape={tuple(mixed.shape)})")


def demo_failures() -> None:
    print("\n== failure: real AutoAWQConfig rejects unsupported bits ==")
    from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig

    try:
        AutoAWQConfig(weight_bits=3, group_size=128, zero_point=True, lm_head_quantized=False)
    except Exception as exc:  # noqa: BLE001
        print(f"weight_bits=3 -> {type(exc).__name__}: {exc}")

    print("\n== failure: forgetting scale floor turns a zero row into NaN ==")
    x = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, -2.0, 0.5, -0.25]])
    scale = x.abs().amax(dim=1, keepdim=True) / 127.0  # 第一行 scale=0（故意漏 clamp_min）
    q = torch.round(x / scale).clamp(-127, 127)
    deq = q * scale
    print(f"zero_row_dequant={deq[0].tolist()} nan_count={torch.isnan(deq).sum().item()}")
    try:
        assert not torch.isnan(deq).any(), "NaN in dequantized zero row (scale floor missing)"
    except AssertionError as exc:
        print(f"assert -> {type(exc).__name__}: {exc}")


def main() -> None:
    print(f"torch={torch.__version__} float8_supported_cast=yes(CPU cast)")
    act, act_int8, _ = demo_activation_quant()
    demo_weight_quant(act, act_int8)
    demo_kv_and_moe()
    demo_failures()


if __name__ == "__main__":
    main()
