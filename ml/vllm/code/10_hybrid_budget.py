"""Ch 10 混合 KV cache：full vs sliding-window 的块需求、分组与页大小统一。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/10_hybrid_budget.py

不启动 vLLM 引擎。直接使用 vllm 0.35.0 的 KVCacheSpec/ManagerConfig 与分组函数，
复刻 SlidingWindowManager 的 skipped-token 记账，比较 full/SW 的块需求。
"""

from __future__ import annotations

import math

import torch

from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_groups_uniform_page_size,
    unify_kv_cache_spec_page_size,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    ManagerConfig,
    MambaSpec,
)


def cdiv(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"divisor must be positive, got {b}")
    if a < 0:
        raise ValueError(f"dividend must be non-negative, got {a}")
    return (a + b - 1) // b if a > 0 else 0


def full_blocks(num_tokens: int, block_size: int) -> int:
    """full attention：每个 token 都要槽位，块数 = ceil(num_tokens / block_size)。"""
    return cdiv(num_tokens, block_size)


def sw_skipped_tokens(num_tokens: int, sliding_window: int) -> int:
    """SlidingWindowManager.get_num_skipped_tokens：窗口外、可释放的 token 数。

    num_retained_tokens = sliding_window - 1 + extra_retained_tokens（这里取 0）。
    """
    if sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    return max(0, num_tokens - (sliding_window - 1))


def sw_blocks(num_tokens: int, sliding_window: int, block_size: int) -> int:
    """SW 请求在 num_tokens 个已算 token 后持有的块数（块粒度向下取整跳过）。"""
    skipped_blocks = sw_skipped_tokens(num_tokens, sliding_window) // block_size
    return max(0, cdiv(num_tokens, block_size) - skipped_blocks)


def sw_max_admission_blocks(
    sliding_window: int,
    block_size: int,
    max_in_flight_tokens: int,
    max_model_len: int,
) -> int:
    """复刻 SlidingWindowManager.max_admission_blocks（含 +1 的跨块余量）。"""
    if sliding_window <= 0 or block_size <= 0:
        raise ValueError("sliding_window and block_size must be positive")
    if max_in_flight_tokens < 0 or max_model_len <= 0:
        raise ValueError("max_in_flight_tokens >= 0 and max_model_len > 0 are required")
    num_tokens = min(sliding_window - 1 + max_in_flight_tokens, max_model_len)
    return cdiv(num_tokens, block_size) + 1


def sw_cache_hit_blocks(sliding_window: int, block_size: int) -> int:
    """SW 前缀命中只需最近 sliding_window - 1 个 token 所在的连续块。"""
    if sliding_window <= 0 or block_size <= 0:
        raise ValueError("sliding_window and block_size must be positive")
    return cdiv(sliding_window - 1, block_size)


def make_full_layer(name: str, block_size: int = 4, num_kv_heads: int = 2, head_size: int = 8):
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float16,
    )
    cfg = KVCacheLayerConfig(
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        spec=spec,
    )
    return name, cfg


def make_sw_layer(
    name: str,
    sliding_window: int,
    block_size: int = 4,
    num_kv_heads: int = 2,
    head_size: int = 8,
):
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float16,
    )
    cfg = KVCacheLayerConfig(
        manager_config=ManagerConfig(
            SlidingWindowManager, SlidingWindowManager.Params(sliding_window=sliding_window)
        ),
        spec=spec,
    )
    return name, cfg


def blocks_per_group(
    layer_configs: dict[str, KVCacheLayerConfig],
    num_tokens: int,
    sliding_window: int,
) -> list[tuple[int, str, int, int]]:
    """按 v0.35.0 的分组规则，返回每组 (组号, manager 名, 层数, 需要的块数)。"""
    groups = _get_kv_cache_groups_uniform_page_size(layer_configs)
    out: list[tuple[int, str, int, int]] = []
    for idx, group in enumerate(groups):
        if issubclass(group.manager_cls, SlidingWindowManager):
            blocks = sw_blocks(num_tokens, sliding_window, group.block_size)
        else:
            blocks = full_blocks(num_tokens, group.block_size)
        out.append((idx, group.manager_cls.__name__, len(group.layer_names), blocks))
    return out


def expect_error(label: str, fn, expected: type[BaseException]) -> None:
    try:
        fn()
    except expected as exc:
        msg = str(exc).splitlines()[0]
        print(f"{label} -> {type(exc).__name__}: {msg}")
        return
    raise AssertionError(f"{label}: expected {expected.__name__}, no error")


def section_groups() -> None:
    print("== 1. 3 层 full + 9 层 sliding-window：真实分组结果 ==")
    block_size, window = 4, 6
    layer_configs: dict[str, KVCacheLayerConfig] = {}
    for i in range(3):
        name, cfg = make_full_layer(f"full.{i}", block_size=block_size)
        layer_configs[name] = cfg
    for i in range(9):
        name, cfg = make_sw_layer(f"sw.{i}", sliding_window=window, block_size=block_size)
        layer_configs[name] = cfg
    groups = _get_kv_cache_groups_uniform_page_size(layer_configs)
    for idx, group in enumerate(groups):
        print(
            f"group {idx}: layers={len(group.layer_names)} "
            f"manager={group.manager_cls.__name__} block_size={group.block_size} "
            f"page_size={group.page_size_bytes} B reach={group.sliding_window_reach} "
            f"members={group.layer_names[:2]}..."
        )
    single_layer_page = layer_configs["full.0"].spec.page_size_bytes
    print(
        f"单层 page_size={single_layer_page} B；每 group 3 层 -> "
        f"group page_size={groups[0].page_size_bytes} B；组数={len(groups)}"
    )
    assert len(groups) == 4
    assert groups[0].page_size_bytes == 3 * single_layer_page


def section_budget_table() -> None:
    print("\n== 2. full vs sliding-window 的块需求（block_size=4, window=6） ==")
    block_size, window = 4, 6
    layer_configs: dict[str, KVCacheLayerConfig] = {}
    for i in range(3):
        name, cfg = make_full_layer(f"full.{i}", block_size=block_size)
        layer_configs[name] = cfg
    for i in range(9):
        name, cfg = make_sw_layer(f"sw.{i}", sliding_window=window, block_size=block_size)
        layer_configs[name] = cfg
    groups = _get_kv_cache_groups_uniform_page_size(layer_configs)
    group_page = max(g.page_size_bytes for g in groups)
    per_layer_page = layer_configs["full.0"].spec.page_size_bytes
    all_full_page = 12 * per_layer_page

    print(
        "    L | full_blk | sw_blk/each | hybrid_blk | hybrid_B | all_full_B | saving"
    )
    rows = [4, 8, 12, 16, 24, 32]
    for length in rows:
        fb = full_blocks(length, block_size)
        swb = sw_blocks(length, window, block_size)
        hybrid_blk = fb + 3 * swb
        hybrid_bytes = hybrid_blk * group_page
        all_full_bytes = fb * all_full_page
        saving = 1.0 - hybrid_bytes / all_full_bytes
        print(
            f"{length:5d} | {fb:8d} | {swb:11d} | {hybrid_blk:10d} | "
            f"{hybrid_bytes:8d} | {all_full_bytes:10d} | {saving*100:5.1f}%"
        )
        if length == 16:
            assert hybrid_blk == 10 and hybrid_bytes == 7680 and all_full_bytes == 12288
    print(
        f"per_layer_page={per_layer_page} B, group_page={group_page} B, "
        f"all_full_group_page={all_full_page} B"
    )


def section_sliding_scan() -> None:
    print("\n== 3. 滑动窗口逐 token 扫描：块粒度造成的窗口外保留 ==")
    block_size, window = 4, 6
    print(
        "    L | full_blk | skipped_tok | skipped_blk | sw_blk | sw_slots | 需要保留(W-1) | 块内多留"
    )
    for length in [1, 4, 5, 6, 7, 8, 10, 12, 16]:
        fb = full_blocks(length, block_size)
        skipped_tok = sw_skipped_tokens(length, window)
        skipped_blk = skipped_tok // block_size
        swb = sw_blocks(length, window, block_size)
        sw_slots = swb * block_size
        needed = min(length, window - 1)
        extra = sw_slots - needed
        print(
            f"{length:5d} | {fb:8d} | {skipped_tok:11d} | {skipped_blk:11d} | "
            f"{swb:6d} | {sw_slots:8d} | {needed:13d} | {extra:7d}"
        )
    # 边界形态：L=5 时窗口外 token 少，但 2 块覆盖 [1,5)，首块仍被占用
    assert sw_blocks(5, 6, 4) == 2
    assert sw_blocks(8, 6, 4) == 2
    assert sw_blocks(4, 6, 4) == 1


def section_alloc_and_prefix() -> None:
    print("\n== 4. L=16 的 block id 分配与 SW 前缀缓存边界 ==")
    block_size, window, length = 4, 6, 16
    layer_configs: dict[str, KVCacheLayerConfig] = {}
    for i in range(3):
        name, cfg = make_full_layer(f"full.{i}", block_size=block_size)
        layer_configs[name] = cfg
    for i in range(9):
        name, cfg = make_sw_layer(f"sw.{i}", sliding_window=window, block_size=block_size)
        layer_configs[name] = cfg
    plan = blocks_per_group(layer_configs, length, window)
    next_id = 0
    total_blocks = 0
    for idx, manager_name, n_layers, blocks in plan:
        ids = list(range(next_id, next_id + blocks))
        next_id += blocks
        total_blocks += blocks
        print(f"group {idx} ({manager_name:20s}, {n_layers} layers): blocks={blocks} ids={ids}")
    print(f"总 block id 数 = {total_blocks}（full 4 + SW 3 组 × 2）")
    assert total_blocks == 10

    hit_blocks = sw_cache_hit_blocks(window, block_size)
    print(
        f"SW 前缀命中所需连续块 = cdiv(window-1, block_size) = "
        f"cdiv({window-1}, {block_size}) = {hit_blocks}（只覆盖最近 {window-1} 个 token）"
    )
    print(f"full 前缀命中在 L=16 时需要 {full_blocks(length, block_size)} 个块")
    admission = sw_max_admission_blocks(
        window, block_size, max_in_flight_tokens=4, max_model_len=64
    )
    print(
        f"SW admission 上界（window=6, in_flight=4, max_model_len=64）= {admission} 块；"
        f"稳态持有 = {sw_blocks(length, window, block_size)} 块"
    )
    assert hit_blocks == 2
    assert admission == 4


def section_unify_and_mamba() -> None:
    print("\n== 5. 页大小统一（unify_kv_cache_spec_page_size）与 Mamba ==")
    # (a) 页大小成倍数：倍增较小层的 block_size
    a = KVCacheLayerConfig(
        ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16),
    )
    b = KVCacheLayerConfig(
        ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        AttentionSpec(block_size=4, num_kv_heads=4, head_size=8, dtype=torch.float16),
    )
    unified = unify_kv_cache_spec_page_size({"a": a, "b": b})
    print(
        f"倍数页大小: before a={a.spec.page_size_bytes} B b={b.spec.page_size_bytes} B -> "
        f"after a={unified['a'].spec.page_size_bytes} B (block_size={unified['a'].spec.block_size}) "
        f"b={unified['b'].spec.page_size_bytes} B"
    )
    assert unified["a"].spec.page_size_bytes == unified["b"].spec.page_size_bytes == 512
    assert unified["a"].spec.block_size == 8

    # (b) 非倍数：非 MLA attention 层用 page_size_padded 补齐
    c = KVCacheLayerConfig(
        ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        AttentionSpec(block_size=2, num_kv_heads=3, head_size=8, dtype=torch.float16),
    )
    padded = unify_kv_cache_spec_page_size({"a": a, "c": c})
    print(
        f"非倍数补齐: a={padded['a'].spec.page_size_bytes} B c={padded['c'].spec.page_size_bytes} B "
        f"(c block_size={padded['c'].spec.block_size}, padded={padded['c'].spec.page_size_padded})"
    )
    assert padded["c"].spec.page_size_bytes == padded["a"].spec.page_size_bytes == 256

    # (c) Mamba：状态页固定，不随 block_size 变化，只能把较小页 pad 到最大页
    mamba = MambaSpec(block_size=4, shapes=((16,),), dtypes=(torch.float32,))
    mcfg = KVCacheLayerConfig(
        ManagerConfig(MambaManager, MambaManager.Params()), mamba
    )
    m_padded = unify_kv_cache_spec_page_size({"a": a, "m": mcfg})
    print(
        f"Mamba 页: 原始={mamba.page_size_bytes} B -> 对齐后={m_padded['m'].spec.page_size_bytes} B "
        f"(state={mamba.state_content_size_bytes} B)"
    )
    assert m_padded["m"].spec.page_size_bytes == a.spec.page_size_bytes == 256

    # Mamba 每请求持有块数与序列长度无关
    cfg_no_pc = ManagerConfig(MambaManager, MambaManager.Params(enable_prefix_caching=False))
    cfg_pc = ManagerConfig(MambaManager, MambaManager.Params(enable_prefix_caching=True))
    no_pc = MambaManager.max_allocated_blocks_per_request(cfg_no_pc, 4, False, None)
    with_pc = MambaManager.max_allocated_blocks_per_request(cfg_pc, 4, False, None)
    print(f"Mamba max_allocated_blocks_per_request: 无前缀缓存={no_pc} 有前缀缓存={with_pc}")
    assert (no_pc, with_pc) == (1, 2)


def section_errors() -> None:
    print("\n== 6. 故意改错：真实异常 ==")
    expect_error(
        "sliding_window=0",
        lambda: sw_blocks(10, 0, 4),
        ValueError,
    )
    expect_error(
        "block_size=0",
        lambda: full_blocks(10, 0),
        ValueError,
    )
    expect_error(
        "max_admission block_size=0",
        lambda: sw_max_admission_blocks(6, 0, 4, 64),
        ValueError,
    )
    attn = KVCacheLayerConfig(
        ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        AttentionSpec(block_size=2, num_kv_heads=3, head_size=8, dtype=torch.float16),
    )
    # 真正构造 MLAAttentionSpec，复现 vLLM 的 NotImplementedError 文案
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    mla = KVCacheLayerConfig(
        ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        MLAAttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16),
    )
    expect_error(
        "MLA 128 B vs attention 192 B 页大小不整除",
        lambda: unify_kv_cache_spec_page_size({"attn": attn, "mla": mla}),
        NotImplementedError,
    )


def main() -> None:
    section_groups()
    section_budget_table()
    section_sliding_scan()
    section_alloc_and_prefix()
    section_unify_and_mamba()
    section_errors()
    print("\n全部断言通过。")


if __name__ == "__main__":
    main()
