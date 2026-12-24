"""Ch 11 KV cache 初始化与容量规划：复现本机 135,552 tokens / 529.50x 的推导。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/11_capacity_plan.py
  .scratch/vllm-env/bin/python ml/vllm/code/11_capacity_plan.py --calc --block-size 64

不启动 vLLM 引擎；读取 opt-125m 的 ModelConfig 与本机 NUMA 内存信息，并调用
vllm 0.35.0 的 get_kv_cache_groups / get_kv_cache_capacity 校验容量公式。
GPU 部分只是公式算术演示（假设输入），本机 GTX 1050 不支持 vLLM，未实测。
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend
from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder
from vllm.v1.core.kv_cache_planning import (
    _check_enough_kv_cache_memory,
    get_kv_cache_groups,
)
from vllm.v1.core.kv_cache_utils import (
    get_kv_cache_capacity,
    get_max_concurrency_for_kv_cache_config,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    ManagerConfig,
)
from vllm.v1.worker.cpu_worker import get_memory_node_info

GIB = 1 << 30
MIB = 1 << 20


def cdiv(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"divisor must be positive, got {b}")
    if a < 0:
        raise ValueError(f"dividend must be non-negative, got {a}")
    return (a + b - 1) // b if a > 0 else 0


def format_gib(num_bytes: int) -> str:
    """与 vllm.utils.mem_utils.format_gib 相同的四舍五入口径。"""
    return f"{round(num_bytes / GIB, 2)}"


def kv_bytes_per_token(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """单 token 的全部层 KV 字节数：2(K/V) * layers * kv_heads * head_dim * bytes。"""
    if min(num_layers, num_kv_heads, head_dim, dtype_bytes) <= 0:
        raise ValueError("all dimensions and dtype_bytes must be positive")
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes


@dataclass(frozen=True)
class CapacityPlan:
    total_bytes: int
    requested_bytes: int
    consumed_bytes: int
    kv_budget_bytes: int
    block_size: int
    bytes_per_token: int
    bytes_per_block: int
    num_blocks: int
    max_model_len: int
    blocks_per_request: int
    max_concurrency: float
    kv_tokens: int
    full_requests: int
    full_request_tokens: int
    leftover_bytes: int
    slot_util_pct: float


def plan_capacity(
    *,
    total_bytes: int = 0,
    utilization: float = 0.4,
    consumed_bytes: int = 0,
    block_size: int = 128,
    bytes_per_token: int = 36_864,
    max_model_len: int = 256,
    explicit_kv_bytes: int | None = None,
    require_one_request: bool = True,
) -> CapacityPlan:
    """给定内存预算/模型几何/block_size，推导块数、并发与 token 容量。"""
    if not (0.0 < utilization <= 1.0):
        raise ValueError(f"utilization must be in (0, 1], got {utilization}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if bytes_per_token <= 0:
        raise ValueError(f"bytes_per_token must be positive, got {bytes_per_token}")
    if max_model_len <= 0:
        raise ValueError(f"max_model_len must be positive, got {max_model_len}")
    if consumed_bytes < 0:
        raise ValueError(f"consumed_bytes must be non-negative, got {consumed_bytes}")
    if explicit_kv_bytes is None:
        if total_bytes <= 0:
            raise ValueError("total_bytes must be positive when explicit_kv_bytes is None")
        requested = math.ceil(total_bytes * utilization)
        budget = requested - consumed_bytes
    else:
        if explicit_kv_bytes <= 0:
            raise ValueError(f"explicit_kv_bytes must be positive, got {explicit_kv_bytes}")
        requested = math.ceil(total_bytes * utilization) if total_bytes > 0 else explicit_kv_bytes + consumed_bytes
        budget = explicit_kv_bytes
    if budget <= 0:
        raise ValueError(
            f"KV cache budget is non-positive: requested={requested} B, "
            f"consumed={consumed_bytes} B"
        )
    bytes_per_block = block_size * bytes_per_token
    num_blocks = budget // bytes_per_block
    blocks_per_request = cdiv(max_model_len, block_size)
    if require_one_request and num_blocks < blocks_per_request:
        raise ValueError(
            f"not enough KV cache for one request at max_model_len={max_model_len}: "
            f"need {blocks_per_request} blocks ({blocks_per_request * bytes_per_block} B), "
            f"but budget {budget} B only fits {num_blocks} blocks "
            f"({num_blocks * bytes_per_block} B)"
        )
    max_concurrency = num_blocks / blocks_per_request if blocks_per_request else 0.0
    kv_tokens = int(max_concurrency * max_model_len)
    full_requests = num_blocks // blocks_per_request
    return CapacityPlan(
        total_bytes=total_bytes,
        requested_bytes=requested,
        consumed_bytes=consumed_bytes,
        kv_budget_bytes=budget,
        block_size=block_size,
        bytes_per_token=bytes_per_token,
        bytes_per_block=bytes_per_block,
        num_blocks=num_blocks,
        max_model_len=max_model_len,
        blocks_per_request=blocks_per_request,
        max_concurrency=max_concurrency,
        kv_tokens=kv_tokens,
        full_requests=full_requests,
        full_request_tokens=full_requests * max_model_len,
        leftover_bytes=budget - num_blocks * bytes_per_block,
        slot_util_pct=100.0 * max_model_len / (blocks_per_request * block_size),
    )


def expect_error(label: str, fn, expected: type[BaseException]) -> None:
    try:
        fn()
    except expected as exc:
        text = " ".join(str(exc).split())
        print(f"{label} -> {type(exc).__name__}: {text[:260]}")
        return
    raise AssertionError(f"{label}: expected {expected.__name__}, no error")


def load_opt_model_config() -> ModelConfig:
    return ModelConfig(
        model="facebook/opt-125m",
        max_model_len=256,
        skip_tokenizer_init=True,
    )


def section_geometry(mc: ModelConfig) -> tuple[int, AttentionSpec]:
    print("== 1. 真实配置默认值与 opt-125m 几何 ==")
    default_cache = CacheConfig()
    print(
        f"CacheConfig().block_size={default_cache.block_size} "
        f"(DEFAULT_BLOCK_SIZE 配置默认) | "
        f"CPU_ATTN kernel block sizes={CPUAttentionBackend.get_supported_kernel_block_sizes()} | "
        f"CPU preferred(128)={CPUAttentionBackend.get_preferred_block_size(128)}"
    )
    print(
        f"CPU fp8 supported={CPUAttentionBackend.supports_kv_cache_dtype('fp8')} | "
        f"amx={torch.cpu._is_amx_tile_supported()} avx512={torch.cpu._is_avx512_supported()}"
    )
    hf = mc.hf_config
    num_layers = int(hf.num_hidden_layers)
    num_heads = int(hf.num_attention_heads)
    hidden = int(hf.hidden_size)
    head_dim = hidden // num_heads
    dtype_bytes = torch.tensor([], dtype=mc.dtype).element_size()
    bytes_per_token = kv_bytes_per_token(num_layers, num_heads, head_dim, dtype_bytes)
    print(
        f"opt-125m: layers={num_layers} heads={num_heads} hidden={hidden} "
        f"head_dim={head_dim} dtype={mc.dtype} dtype_bytes={dtype_bytes}"
    )
    print(f"kv_bytes_per_token = 2 * {num_layers} * {num_heads} * {head_dim} * {dtype_bytes} = {bytes_per_token}")

    spec = AttentionSpec(
        block_size=128,
        num_kv_heads=num_heads,
        head_size=head_dim,
        dtype=mc.dtype,
    )
    print(
        f"AttentionSpec(block_size=128).page_size_bytes={spec.page_size_bytes} B (per layer) | "
        f"12 层合计={spec.page_size_bytes * num_layers} B"
    )
    assert bytes_per_token == 36_864
    assert spec.page_size_bytes * num_layers == bytes_per_token * 128 == 4_718_592
    return bytes_per_token, spec


def section_local_capacity(mc: ModelConfig, bytes_per_token: int, spec: AttentionSpec) -> None:
    print("\n== 2. 本机 CPU 容量推导（复现 135,552 tokens / 529.50x） ==")
    total = get_memory_node_info(0).total_memory
    utilization = 0.4
    # Ch 00 日志只打印了四舍五入后的 1.35 GiB 与 4.66 GiB；这里取同一个区间内的
    # 具体字节数，用于演示“按字节整除 -> 1059 块”的精确推导。
    consumed = 1_452_000_000
    plan = plan_capacity(
        total_bytes=total,
        utilization=utilization,
        consumed_bytes=consumed,
        block_size=128,
        bytes_per_token=bytes_per_token,
        max_model_len=256,
    )
    print(f"total={total} B ({format_gib(total)} GiB)")
    print(
        f"requested=ceil(total*{utilization})={plan.requested_bytes} B "
        f"({format_gib(plan.requested_bytes)} GiB)"
    )
    print(f"consumed={plan.consumed_bytes} B ({format_gib(plan.consumed_bytes)} GiB)")
    print(
        f"kv_budget=requested-consumed={plan.kv_budget_bytes} B "
        f"({format_gib(plan.kv_budget_bytes)} GiB)  # 日志显示 4.66"
    )
    print(f"bytes_per_block={plan.bytes_per_block} B ({plan.bytes_per_block / MIB:.2f} MiB)")
    print(
        f"num_blocks={plan.num_blocks} leftover={plan.leftover_bytes} B "
        f"(< 1 block={plan.bytes_per_block} B -> {plan.leftover_bytes < plan.bytes_per_block})"
    )
    print(
        f"blocks_per_request=ceil(256/128)={plan.blocks_per_request} "
        f"max_concurrency={plan.num_blocks}/{plan.blocks_per_request}={plan.max_concurrency:.2f}x"
    )
    print(
        f"kv_tokens=int(concurrency*max_model_len)={plan.kv_tokens} "
        f"full_requests={plan.full_requests} full_request_tokens={plan.full_request_tokens}"
    )
    assert plan.num_blocks == 1059
    assert plan.max_concurrency == 529.5
    assert plan.kv_tokens == 135_552
    assert format_gib(plan.kv_budget_bytes) == "4.66"
    assert format_gib(plan.requested_bytes) == "6.01"
    assert format_gib(plan.consumed_bytes) == "1.35"

    # 用真实 vLLM 的分组与容量函数复核
    cache_config = CacheConfig(block_size=128, gpu_memory_utilization=0.4)
    cache_config.kv_cache_layout = "LBHNC"  # EngineCore 启动时解析的布局
    vc = VllmConfig(model_config=mc, cache_config=cache_config)
    layer_configs = {
        f"model.decoder.layers.{i}.self_attn": KVCacheLayerConfig(
            manager_config=ManagerConfig(
                FullAttentionManager, FullAttentionManager.Params()
            ),
            spec=spec,
        )
        for i in range(mc.hf_config.num_hidden_layers)
    }
    groups = get_kv_cache_groups(vc, layer_configs)
    kvc = KVCacheConfig(num_blocks=plan.num_blocks, kv_cache_tensors=[], kv_cache_groups=groups)
    real_concurrency = get_max_concurrency_for_kv_cache_config(vc, kvc)
    real_tokens, real_max_conc = get_kv_cache_capacity(vc, kvc)
    print(
        f"vLLM 校验: groups={len(groups)} group_page={groups[0].page_size_bytes} B "
        f"max_concurrency={real_concurrency} -> get_kv_cache_capacity={real_tokens, real_max_conc}"
    )
    assert len(groups) == 1
    assert groups[0].page_size_bytes == plan.bytes_per_block
    assert real_concurrency == 529.5
    assert (real_tokens, real_max_conc) == (135_552, 529.5)


def section_table(bytes_per_token: int) -> None:
    print("\n== 3. 同一字节预算下变化 block_size / max_model_len ==")
    budget = 5_000_053_607  # 第 2 节推出的同一 KV 预算
    print(
        "block | max_len | bytes/blk | blocks | blk/req | concurrency | kv_tokens | "
        "full_req_tokens | slot_util"
    )
    cases = [
        (128, 256),
        (64, 256),
        (128, 200),
        (128, 129),
        (128, 128),
        (128, 512),
    ]
    results = {}
    for block_size, max_len in cases:
        p = plan_capacity(
            explicit_kv_bytes=budget,
            block_size=block_size,
            bytes_per_token=bytes_per_token,
            max_model_len=max_len,
        )
        results[(block_size, max_len)] = p
        print(
            f"{block_size:5d} | {max_len:7d} | {p.bytes_per_block:9d} | {p.num_blocks:6d} | "
            f"{p.blocks_per_request:7d} | {p.max_concurrency:11.2f} | {p.kv_tokens:9d} | "
            f"{p.full_request_tokens:15d} | {p.slot_util_pct:8.2f}%"
        )
    p128 = results[(128, 256)]
    p64 = results[(64, 256)]
    p200 = results[(128, 200)]
    print(
        f"64 块大小精确重算: num_blocks={p64.num_blocks} tokens={p64.kv_tokens} "
        f"concurrency={p64.max_concurrency:.2f}x；与“同 token 容量 135,552/64=2,118”差 "
        f"{p64.num_blocks - 2118} 块，因为 128 推导后的 leftover {p128.leftover_bytes} B "
        f"> 一个 64-block ({64 * bytes_per_token} B)"
    )
    print(
        f"max_len=200: kv_tokens={p200.kv_tokens} = int({p200.max_concurrency:.1f}*200)，"
        f"但整请求槽位只有 {p200.full_requests}*200={p200.full_request_tokens}"
    )
    assert (p128.num_blocks, p128.kv_tokens) == (1059, 135_552)
    assert (p64.num_blocks, p64.kv_tokens) == (2119, 135_616)
    assert p200.kv_tokens == 105_900 and p200.full_request_tokens == 105_800
    assert results[(128, 128)].max_concurrency == 1059.0
    assert results[(128, 512)].max_concurrency == 264.75


def section_real_errors(mc: ModelConfig, spec: AttentionSpec, plan: CapacityPlan) -> None:
    print("\n== 4. 故意改错：真实 vLLM 报错 ==")
    cache_config = CacheConfig(block_size=128, gpu_memory_utilization=0.4)
    cache_config.kv_cache_layout = "LBHNC"
    vc = VllmConfig(model_config=mc, cache_config=cache_config)
    layer_configs = {
        f"model.decoder.layers.{i}.self_attn": KVCacheLayerConfig(
            manager_config=ManagerConfig(
                FullAttentionManager, FullAttentionManager.Params()
            ),
            spec=spec,
        )
        for i in range(mc.hf_config.num_hidden_layers)
    }
    groups = get_kv_cache_groups(vc, layer_configs)
    builder = get_kv_cache_config_builder(vc)
    expect_error(
        "可用 KV 只有 1 块（4,718,592 B）时仍要求 max_model_len=256",
        lambda: _check_enough_kv_cache_memory(
            builder, vc, groups, available_memory=plan.bytes_per_block
        ),
        ValueError,
    )
    expect_error(
        "max_model_len=4096 超过 opt-125m 的 2048",
        lambda: ModelConfig(
            model="facebook/opt-125m",
            max_model_len=4096,
            skip_tokenizer_init=True,
        ),
        ValueError,
    )
    expect_error(
        "block_size=0",
        lambda: CacheConfig(block_size=0),
        ValueError,
    )
    expect_error(
        "计算器拦截：预算 < 一个请求所需块数",
        lambda: plan_capacity(
            explicit_kv_bytes=plan.bytes_per_block,
            block_size=128,
            bytes_per_token=36_864,
            max_model_len=256,
        ),
        ValueError,
    )


def section_kv_dtype() -> None:
    print("\n== 5. kv_cache_dtype：本机 CPU 只支持 2 字节，FP8 为假设演示 ==")
    print(
        f"CPU_ATTN supports: auto={CPUAttentionBackend.supports_kv_cache_dtype('auto')} "
        f"float16={CPUAttentionBackend.supports_kv_cache_dtype('float16')} "
        f"fp8={CPUAttentionBackend.supports_kv_cache_dtype('fp8')}"
    )
    budget = 5_000_053_607
    fp16 = plan_capacity(
        explicit_kv_bytes=budget, block_size=128, bytes_per_token=36_864, max_model_len=256
    )
    fp8 = plan_capacity(
        explicit_kv_bytes=budget, block_size=128, bytes_per_token=18_432, max_model_len=256
    )
    print(
        f"假设 FP8 可用（1 B/elem，未在本机实测）: bytes/token="
        f"{fp8.bytes_per_token} num_blocks={fp8.num_blocks} "
        f"concurrency={fp8.max_concurrency:.2f}x kv_tokens={fp8.kv_tokens}"
    )
    print(
        f"FP16 基线: bytes/token={fp16.bytes_per_token} num_blocks={fp16.num_blocks} "
        f"concurrency={fp16.max_concurrency:.2f}x kv_tokens={fp16.kv_tokens}"
    )
    assert fp16.kv_tokens == 135_552
    assert fp8.num_blocks == 2119


def section_gpu_formula_guided() -> None:
    print("\n== 6. GPU 路径公式演示（guided：假设输入，未在本机 GPU 实测） ==")
    # 以下数字是假设值，仅展示 GPUWorker.determine_available_memory 的算术结构
    total_bytes = 24 * GIB
    free_bytes = 23 * GIB
    utilization = 0.9
    non_kv_bytes = 4 * GIB  # weights + peak activation（假设）
    cudagraph_bytes = 512 * MIB  # 假设
    bytes_per_token_gpu = 36_864  # 沿用 opt-125m 的 KV 账本（假设）
    bytes_per_block = 16 * bytes_per_token_gpu
    requested = math.ceil(total_bytes * utilization)
    available_kv = requested - non_kv_bytes - cudagraph_bytes
    num_blocks = available_kv // bytes_per_block
    concurrency = num_blocks / cdiv(256, 16)
    print(
        f"假设: total=24 GiB free=23 GiB util=0.9 non_kv=4 GiB cudagraph=0.5 GiB block_size=16"
    )
    print(f"requested=ceil(total*util)={format_gib(requested)} GiB (free>=requested: {free_bytes >= requested})")
    print(
        f"available_kv=requested-non_kv-cudagraph={format_gib(available_kv)} GiB -> "
        f"num_blocks={num_blocks} concurrency={concurrency:.2f}x"
    )
    assert requested == math.ceil(24 * GIB * 0.9)
    assert available_kv == requested - non_kv_bytes - cudagraph_bytes


def run_calc(args: argparse.Namespace) -> None:
    total_bytes = int(args.total_gib * GIB) if args.total_gib is not None else get_memory_node_info(0).total_memory
    consumed = int(args.consumed_gib * GIB) if args.consumed_gib is not None else 1_452_000_000
    p = plan_capacity(
        total_bytes=total_bytes,
        utilization=args.util,
        consumed_bytes=consumed,
        block_size=args.block_size,
        bytes_per_token=args.bytes_per_token,
        max_model_len=args.max_model_len,
    )
    print(
        f"total={format_gib(p.total_bytes)} GiB util={args.util} "
        f"requested={format_gib(p.requested_bytes)} GiB consumed={format_gib(p.consumed_bytes)} GiB "
        f"kv_budget={format_gib(p.kv_budget_bytes)} GiB"
    )
    print(
        f"block_size={p.block_size} bytes/token={p.bytes_per_token} bytes/block={p.bytes_per_block} "
        f"num_blocks={p.num_blocks} leftover={p.leftover_bytes} B"
    )
    print(
        f"max_model_len={p.max_model_len} blocks/req={p.blocks_per_request} "
        f"concurrency={p.max_concurrency:.2f}x kv_tokens={p.kv_tokens} "
        f"full_requests={p.full_requests} full_request_tokens={p.full_request_tokens} "
        f"slot_util={p.slot_util_pct:.2f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM 0.35.0 KV cache 容量规划计算器")
    parser.add_argument("--calc", action="store_true", help="只按给定参数输出一次计算")
    parser.add_argument("--total-gib", type=float, default=None)
    parser.add_argument("--util", type=float, default=0.4)
    parser.add_argument("--consumed-gib", type=float, default=None)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--bytes-per-token", type=int, default=36_864)
    args = parser.parse_args()

    if args.calc:
        run_calc(args)
        return

    mc = load_opt_model_config()
    bytes_per_token, spec = section_geometry(mc)
    section_local_capacity(mc, bytes_per_token, spec)
    section_table(bytes_per_token)
    # 用本机字节预算构造 plan 供报错段复用
    plan = plan_capacity(
        total_bytes=get_memory_node_info(0).total_memory,
        utilization=0.4,
        consumed_bytes=1_452_000_000,
        block_size=128,
        bytes_per_token=bytes_per_token,
        max_model_len=256,
    )
    section_real_errors(mc, spec, plan)
    section_kv_dtype()
    section_gpu_formula_guided()
    print("\n全部断言通过。")


if __name__ == "__main__":
    main()
