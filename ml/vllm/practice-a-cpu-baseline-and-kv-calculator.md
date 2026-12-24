# 练习 A — CPU 基线、KV cache 账本计算器与 padding 浪费

> **目标**：实现一个纯 Python/numpy 的 `KVPlan` / `kv_ledger` 计算器，把模型几何、KV dtype、block 粒度与内存预算换算成每 token 字节、每 block 字节、可容纳 block 数、最大并发与 padding 浪费；用 vLLM 0.35.0+cpu 的本机日志 `135,552 tokens / 529.50x / 4.66 GiB` 做精确对拍，并用 pytest 覆盖 GQA、FP8 KV、block 不整除与显存不足。

> **环境**：Python 3.14.4，`vllm 0.35.0+cpu`，`numpy 2.4.6`，`pytest 9.2.0`，Linux x86_64（15.02 GiB RAM）。本练习的计算器不启动 vLLM 引擎；对数使用 [Ch 00](./00-environment-setup.md) 与 [Ch 05](./05-first-generation.md) 的 CPU 实测日志事实。

## 背景与动机

[Ch 02 — KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md) 给出了单 token 的 KV 公式，也提醒了一个容易混淆的点：vLLM 日志里的 `CPU KV cache size`、`Maximum concurrency` 和 `Auto set ... GiB` 不是同一个量。工程里经常要在没有启动引擎的前提下回答下面这些问题：

- 把 `num_kv_heads` 从 12 降到 4（GQA），同样内存能多放多少请求？
- 把 KV dtype 从 FP16 换成 FP8，容量翻倍后是否真的能并发翻倍？
- 每条请求平均 130 个 token，`block_size=128` 会浪费多少 block 槽位？
- 总内存 15.02 GiB、`gpu_memory_utilization=0.4`、worker 已占用 1.35 GiB，最终为什么是 1,059 个 block 而不是 1,060 个？

这类问题不该靠“感觉容量够”来回答。计算器把账本固定成一个可测试的纯函数：

```text
模型几何 + KV dtype + block 粒度 + 内存预算
                 │
                 ├─► bytes_per_token / bytes_per_block
                 ├─► num_blocks / leftover_bytes
                 ├─► blocks_per_request / max_concurrency
                 └─► padding 与 block 内部碎片
```

与 vLLM 源码的对应关系：

- `vllm/config/cache.py:185-186`：`CacheConfig.DEFAULT_BLOCK_SIZE=64`、`DEFAULT_GPU_MEMORY_UTILIZATION=0.92` 是配置类默认值。
- `vllm/platforms/cpu.py:586-589`：CPU 平台在用户未显式指定时把 block size 改成 `128`；因此本机日志与计算器用 `CPU_BLOCK_SIZE=128`。
- `vllm/config/model.py:1902-1907`、`:1951-1952`：`get_head_size()`、`get_total_num_kv_heads()`、`get_total_num_hidden_layers()` 是读取模型几何的入口；opt-125m 为 12 层、12 KV 头、head_dim 64。
- `vllm/v1/core/kv_cache_utils.py:1146-1171`：`get_max_concurrency_for_kv_cache_config()` 用 `num_blocks / blocks_per_request` 计算并发；`:1207-1225` 的 `update_kv_cache_capacity()` 把容量写成 `int(max_concurrency * max_model_len)` 并打印日志。

本练习的 `kv_ledger` 只覆盖标准全注意力（MHA/GQA/MQA）与均匀 block；滑动窗口、混合 KV cache、MLA 和流水线并行留到 Ch 10 及后续章节。

## 任务规格

在 `ml/vllm/code/practice_a_kv_calculator.py` 中实现以下接口（可以加内部辅助函数，但不要改变公开名称与返回字段）：

```python
@dataclass(frozen=True)
class KVPlan:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: str
    dtype_bytes: int
    block_size: int
    budget_bytes: int
    bytes_per_token: int
    bytes_per_block: int
    num_blocks: int
    leftover_bytes: int
    tokens_per_request: int
    blocks_per_request: int
    max_concurrency: float
    allocated_token_slots: int
    useful_token_slots: int
    block_slack_slots: int


def kv_ledger(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: str = "float16",
    block_size: int = 128,
    memory_bytes: int | None = None,
    memory_gib: float | None = None,
    total_memory_gib: float | None = None,
    memory_utilization: float = 1.0,
    consumed_gib: float = 0.0,
    tokens_per_request: int = 256,
) -> KVPlan: ...


def padding_waste(
    lengths: Sequence[int] | np.ndarray,
    *,
    block_size: int = 128,
    bytes_per_token: int = 36_864,
) -> PaddingReport: ...
```

### 公式与字段

```text
bytes_per_token      = 2 × num_layers × num_kv_heads × head_dim × dtype_bytes
bytes_per_block      = block_size × bytes_per_token
num_blocks           = floor(budget_bytes / bytes_per_block)
leftover_bytes       = budget_bytes − num_blocks × bytes_per_block
blocks_per_request   = ceil(tokens_per_request / block_size)
max_concurrency      = num_blocks / blocks_per_request
allocated_token_slots = num_blocks × block_size
useful_token_slots   = floor(num_blocks × tokens_per_request / blocks_per_request)
block_slack_slots    = allocated_token_slots − useful_token_slots
```

预算三选一：

1. `memory_bytes`：直接给出 KV cache 可用的精确字节数；
2. `memory_gib`：直接给出 KV cache 可用 GiB，内部用 `floor(memory_gib × 2^30)`；
3. `total_memory_gib` + `memory_utilization` + `consumed_gib`：模拟 vLLM CPU worker 的 `总内存 × 比例 − 已占用` 流程，计算式为 `ceil(total_memory_gib × memory_utilization × 2^30) − ceil(consumed_gib × 2^30)`。

### 支持的 dtype 与输入约束

| KV dtype | 每元素字节 | 说明 |
|---|---:|---|
| `float16`、`fp16`、`half` | 2 | 本机 opt-125m 默认 |
| `bfloat16`、`bf16` | 2 | 常见训练/推理精度 |
| `float32`、`fp32`、`float` | 4 | 仅用于对照 |
| `fp8`、`fp8_e4m3`、`float8_e4m3fn` | 1 | FP8 KV 的常见别名 |
| `fp8_e5m2`、`float8_e5m2` | 1 | FP8 另一格式 |

输入校验必须明确报错：

- 几何参数（层数、KV 头数、head_dim）、`block_size`、`tokens_per_request` 必须是正整数；布尔值不算合法整数。
- `memory_utilization` 必须在 `(0, 1]`；`consumed_gib` 必须是非负有限数；`memory_bytes` 必须是正整数。
- 三种内存来源必须且只能提供一种；只在提供 `total_memory_gib` 时允许 `consumed_gib > 0`。
- 预算非正，或 `num_blocks < blocks_per_request`（连一条请求都装不下）时抛出 `MemoryBudgetError`（它继承自 `ValueError`），错误消息要包含“预算非正”或“KV cache 空间不足”。
- `padding_waste` 只接受非空一维正整数序列；numpy 数组的 dtype 必须是整数类型。

### 与日志 `4.66 GiB → 135,552 tokens` 的对拍口径

Ch 00 启动日志写的是：

```text
Auto set (4.66/15.02) GiB for KV cache on node 0,
with 6.01 GiB requested memory for the worker.
1.35 GiB memory was consumed by non-kv usages.
CPU KV cache size: 135,552 tokens, Maximum concurrency for 256 tokens per request: 529.50x
```

`4.66 GiB` 是 `format_gib()` 四舍五入后的显示值。直接把它当精确预算，会得到 `floor(4.66 × 2^30 / 4,718,592) = 1,060` 个 block，即 `135,680` 个 token；这与日志的 1,059 个 block 差一个。真正的预算路径是：

```text
总内存 15.02 GiB × 0.4 ≈ 6.008 GiB requested
6.008 GiB − 1.35 GiB consumed ≈ 4.658 GiB 可用
floor(4.658 GiB / 4.5 MiB) = 1,059 blocks
1,059 × 128 = 135,552 tokens
1,059 / ceil(256 / 128) = 529.50x
```

因此计算器同时支持两种对拍方式：

- 用 `total_memory_gib=15.02, memory_utilization=0.4, consumed_gib=1.35` 复现日志预算，得到 1,059 blocks、135,552 tokens、529.50x；
- 用 `memory_bytes=1_059 * 4_718_592` 直接验证精确占用，得到 `leftover_bytes=0`。

测试里还会保留一个“舍入误读”用例：`memory_gib=4.66` 得到 1,060 blocks，明确记录显示值精度与 block 边界的差异。这不是鼓励用 4.66 反推容量，而是防止把舍入误差当成公式错误。

### padding 与 block 内部碎片

`padding_waste(lengths, block_size=128, bytes_per_token=36_864)` 返回 `PaddingReport`，同时计算两类浪费：

```text
静态 batch padding:
  static_padded_slots = len(lengths) × max(lengths)
  static_useful_slots = sum(lengths)
  static_wasted_slots = static_padded_slots − static_useful_slots

block 内部碎片:
  block_padded_slots = Σ ceil(length / block_size) × block_size
  block_wasted_slots = block_padded_slots − sum(lengths)
```

示例：`[16, 48, 112, 256]` 在静态 batch 下需 `4 × 256 = 1,024` 个 slot，只有 432 个有用，浪费 57.8%；按 block 分配则需 `128 + 128 + 128 + 256 = 640` 个 slot，浪费 208 个（32.5%）。单条长度 130 的序列会把两类浪费分开：静态 batch 不浪费，但 block 内部占用 256、浪费 126（49.2%）。

## 期望输出范例

运行参考脚本：

```bash
cd /data/Learning-with-Claude
.scratch/vllm-env/bin/python ml/vllm/code/practice_a_kv_calculator.py
```

真实输出（本机实测）：

```text
-- baseline (match Ch 00) --
bytes_per_token=36864
bytes_per_block=4718592
budget_bytes=5001489416
num_blocks=1059
leftover_bytes=4500488
blocks_per_request=2
max_concurrency=529.5
allocated_token_slots=135552
useful_token_slots=135552
block_slack_slots=0
log_tokens=135552 log_concurrency=529.50x
-- GQA / FP8 / non-divisible 130 --
gqa: 12288 3179 1589.50x
fp8: 18432 2119 1059.50x
non_div: 2 529.50x 135552 68835 66717
-- padding --
static: 1024 432 592 57.8% 640 208 32.5%
frag[130]: 256 126 49.2%
-- expected error --
MemoryBudgetError: KV cache 空间不足：一条请求需要 2 blocks (9,437,184 B)，当前预算 5,368,709 B 只能容纳 1 blocks
```

对照 pytest：

```text
$ .scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_a_tests.py -q
.............................                                            [100%]
29 passed in 0.10s
```

## 如果你卡住了

- 先不要写代码：在纸上把 opt-125m 的 12 层、12 个 KV 头、head_dim 64、FP16 代进公式，写出 bytes/token 与 bytes/block，再除以 1,059 个 block 的占用，检查是否能回到 4.65 GiB 附近。
- 如果 `num_blocks` 总是差 1：检查预算到底来自“直接给 GiB 的显示值”还是“总内存 × 比例 − 已占用”；把每个中间量用字节打印出来，不要在中途四舍五入成 GiB。
- 如果 GQA 或 FP8 的结果不对：先只改变一个变量，分别检查 `bytes_per_token` 是否按比例变化；注意 GQA 改的是 `num_kv_heads`，不是 `head_dim` 或层数。
- 如果非整数倍长度对不上：把“向上取整”和“向下取整”分别写在纸上，确认 `blocks_per_request`、`num_blocks`、`useful_token_slots` 各用哪一种。
- 如果 pytest 报错位置在 `MemoryBudgetError`：先确认测试期望的是“预算非正”还是“一条请求都装不下”，两类错误消息不同；再确认 `MemoryBudgetError` 继承自 `ValueError`。

## 实作步骤建议

Step 1：先实现常量、`cdiv` 与 dtype 表；用 `bytes_per_token = 2 * L * H_kv * d * elem` 写出纯函数 `bytes_per_token()`，并手算 opt-125m 的 `36,864`。
Step 2：实现预算解析 `_resolve_budget_bytes()` 与 `KVPlan` / `kv_ledger()`；先只支持 `memory_bytes`，验证 `1_059 * 4_718_592` 能得到 1,059 blocks，再加入三种内存来源。
Step 3：加入 `blocks_per_request`、`max_concurrency`、`allocated_token_slots`、`useful_token_slots` 与 `MemoryBudgetError`；用 130-token 请求验证向上取整与 block slack。
Step 4：实现 `PaddingReport` 与 `padding_waste()`；分别验证 `[16, 48, 112, 256]` 的静态 padding 与 `[130]` 的 block 内部碎片，并支持 numpy 输入。
Step 5：写 `practice_a_tests.py`，覆盖正常、边界和非法输入；最后把 `total_memory_gib=15.02, memory_utilization=0.4, consumed_gib=1.35` 代入，对拍 135,552 tokens 与 529.50x。

## 完整参考解答
<details>
<summary>点开参考实作</summary>

下面是 `ml/vllm/code/practice_a_kv_calculator.py` 的完整可运行版本；配套测试在 `ml/vllm/code/practice_a_tests.py`。

```python
"""练习 A 参考实现：KVPlan / kv_ledger 与 padding 浪费计算（仅 Python + numpy）。

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/practice_a_kv_calculator.py
  .scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_a_tests.py -q
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

GIB = 1 << 30
MIB = 1 << 20

KV_DTYPE_BYTES: dict[str, int] = {
    "float16": 2, "fp16": 2, "half": 2,
    "bfloat16": 2, "bf16": 2,
    "float32": 4, "fp32": 4, "float": 4,
    "fp8": 1, "fp8_e4m3": 1, "float8_e4m3fn": 1,
    "fp8_e5m2": 1, "float8_e5m2": 1,
}

# Ch 00 基线日志事实（vLLM 0.35.0+cpu, opt-125m, max_model_len=256）
VLLM_LOG_TOKENS = 135_552
VLLM_LOG_CONCURRENCY = 529.50
CPU_BLOCK_SIZE = 128
OPT_125M_MHA_BYTES_PER_TOKEN = 36_864


class MemoryBudgetError(ValueError):
    """KV cache 预算无法容纳至少一条请求。"""


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须是正整数，收到 {value!r}")
    return value


def cdiv(a: int, b: int) -> int:
    if b <= 0 or a < 0:
        raise ValueError(f"非法除法：a={a}, b={b}")
    return (a + b - 1) // b if a else 0


def normalize_kv_dtype(kv_dtype: str) -> tuple[str, int]:
    if not isinstance(kv_dtype, str):
        raise ValueError(f"kv_dtype 必须是字符串，收到 {kv_dtype!r}")
    key = kv_dtype.strip().lower()
    if key not in KV_DTYPE_BYTES:
        raise ValueError(f"不支持的 KV dtype {kv_dtype!r}；可选：{sorted(KV_DTYPE_BYTES)}")
    return key, KV_DTYPE_BYTES[key]


@dataclass(frozen=True)
class KVPlan:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    kv_dtype: str
    dtype_bytes: int
    block_size: int
    budget_bytes: int
    bytes_per_token: int
    bytes_per_block: int
    num_blocks: int
    leftover_bytes: int
    tokens_per_request: int
    blocks_per_request: int
    max_concurrency: float
    allocated_token_slots: int
    useful_token_slots: int
    block_slack_slots: int


@dataclass(frozen=True)
class PaddingReport:
    lengths: tuple[int, ...]
    block_size: int
    bytes_per_token: int
    static_padded_slots: int
    static_useful_slots: int
    static_wasted_slots: int
    static_waste_ratio: float
    static_padded_bytes: int
    block_padded_slots: int
    block_wasted_slots: int
    block_waste_ratio: float
    block_padded_bytes: int


def _resolve_budget_bytes(
    *,
    memory_bytes: int | None,
    memory_gib: float | None,
    total_memory_gib: float | None,
    memory_utilization: float,
    consumed_gib: float,
) -> int:
    if sum(x is not None for x in (memory_bytes, memory_gib, total_memory_gib)) != 1:
        raise ValueError("必须且只能提供 memory_bytes、memory_gib、total_memory_gib 三者之一")
    if not math.isfinite(memory_utilization) or not (0 < memory_utilization <= 1):
        raise ValueError(f"memory_utilization 必须在 (0, 1]，收到 {memory_utilization!r}")
    if not math.isfinite(consumed_gib) or consumed_gib < 0:
        raise ValueError(f"consumed_gib 必须是非负有限数，收到 {consumed_gib!r}")
    if total_memory_gib is None and consumed_gib:
        raise ValueError("consumed_gib 只在提供 total_memory_gib 时有效")

    if memory_bytes is not None:
        budget = _positive_int("memory_bytes", memory_bytes)
    elif memory_gib is not None:
        if not math.isfinite(memory_gib) or memory_gib <= 0:
            raise ValueError(f"memory_gib 必须是正有限数，收到 {memory_gib!r}")
        budget = math.floor(memory_gib * GIB)
    else:
        assert total_memory_gib is not None
        if not math.isfinite(total_memory_gib) or total_memory_gib <= 0:
            raise ValueError(f"total_memory_gib 必须是正有限数，收到 {total_memory_gib!r}")
        budget = (
            math.ceil(total_memory_gib * memory_utilization * GIB)
            - math.ceil(consumed_gib * GIB)
        )
    if budget <= 0:
        raise MemoryBudgetError(f"KV cache 预算非正：{budget} B")
    return budget


def kv_ledger(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: str = "float16",
    block_size: int = CPU_BLOCK_SIZE,
    memory_bytes: int | None = None,
    memory_gib: float | None = None,
    total_memory_gib: float | None = None,
    memory_utilization: float = 1.0,
    consumed_gib: float = 0.0,
    tokens_per_request: int = 256,
) -> KVPlan:
    """计算 KV cache 账本；内存预算在 memory_bytes / memory_gib /
    total_memory_gib 三者中选一提供。tokens_per_request 为平均
    prompt + output 长度，按 block 向上取整分配。
    """
    layers = _positive_int("num_layers", num_layers)
    kv_heads = _positive_int("num_kv_heads", num_kv_heads)
    head = _positive_int("head_dim", head_dim)
    block = _positive_int("block_size", block_size)
    avg_tokens = _positive_int("tokens_per_request", tokens_per_request)
    dtype_name, dtype_bytes = normalize_kv_dtype(kv_dtype)
    budget_bytes = _resolve_budget_bytes(
        memory_bytes=memory_bytes,
        memory_gib=memory_gib,
        total_memory_gib=total_memory_gib,
        memory_utilization=memory_utilization,
        consumed_gib=consumed_gib,
    )

    bytes_per_token = 2 * layers * kv_heads * head * dtype_bytes
    bytes_per_block = block * bytes_per_token
    num_blocks = budget_bytes // bytes_per_block
    leftover_bytes = budget_bytes - num_blocks * bytes_per_block
    blocks_per_request = cdiv(avg_tokens, block)
    if num_blocks < blocks_per_request:
        needed = blocks_per_request * bytes_per_block
        raise MemoryBudgetError(
            f"KV cache 空间不足：一条请求需要 {blocks_per_request} blocks "
            f"({needed:,} B)，当前预算 {budget_bytes:,} B 只能容纳 {num_blocks} blocks"
        )

    max_concurrency = num_blocks / blocks_per_request
    allocated = num_blocks * block
    useful = (num_blocks * avg_tokens) // blocks_per_request
    return KVPlan(
        num_layers=layers,
        num_kv_heads=kv_heads,
        head_dim=head,
        kv_dtype=dtype_name,
        dtype_bytes=dtype_bytes,
        block_size=block,
        budget_bytes=budget_bytes,
        bytes_per_token=bytes_per_token,
        bytes_per_block=bytes_per_block,
        num_blocks=num_blocks,
        leftover_bytes=leftover_bytes,
        tokens_per_request=avg_tokens,
        blocks_per_request=blocks_per_request,
        max_concurrency=max_concurrency,
        allocated_token_slots=allocated,
        useful_token_slots=useful,
        block_slack_slots=allocated - useful,
    )


def padding_waste(
    lengths: Sequence[int] | np.ndarray,
    *,
    block_size: int = CPU_BLOCK_SIZE,
    bytes_per_token: int = OPT_125M_MHA_BYTES_PER_TOKEN,
) -> PaddingReport:
    """比较静态 batch padding（补齐到最长）与 block 内部碎片。"""
    block = _positive_int("block_size", block_size)
    token_bytes = _positive_int("bytes_per_token", bytes_per_token)
    arr = np.asarray(lengths)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("lengths 必须是非空一维序列")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"lengths 必须是整数序列，收到 dtype={arr.dtype}")
    vals = tuple(int(x) for x in arr.tolist())
    if any(x <= 0 for x in vals):
        raise ValueError(f"lengths 中每个长度都必须为正整数，收到 {vals}")

    static_padded = len(vals) * max(vals)
    useful = sum(vals)
    block_padded = sum(cdiv(x, block) * block for x in vals)
    return PaddingReport(
        lengths=vals,
        block_size=block,
        bytes_per_token=token_bytes,
        static_padded_slots=static_padded,
        static_useful_slots=useful,
        static_wasted_slots=static_padded - useful,
        static_waste_ratio=(static_padded - useful) / static_padded,
        static_padded_bytes=static_padded * token_bytes,
        block_padded_slots=block_padded,
        block_wasted_slots=block_padded - useful,
        block_waste_ratio=(block_padded - useful) / block_padded,
        block_padded_bytes=block_padded * token_bytes,
    )


def main() -> None:
    base = dict(
        num_layers=12, head_dim=64, kv_dtype="float16", block_size=128,
        total_memory_gib=15.02, memory_utilization=0.4, consumed_gib=1.35,
        tokens_per_request=256,
    )
    baseline = kv_ledger(num_kv_heads=12, **base)
    print("-- baseline (match Ch 00) --")
    for key in (
        "bytes_per_token", "bytes_per_block", "budget_bytes", "num_blocks",
        "leftover_bytes", "blocks_per_request", "max_concurrency",
        "allocated_token_slots", "useful_token_slots", "block_slack_slots",
    ):
        print(f"{key}={getattr(baseline, key)}")
    print(f"log_tokens={VLLM_LOG_TOKENS} log_concurrency={VLLM_LOG_CONCURRENCY:.2f}x")

    gqa = kv_ledger(num_kv_heads=4, **base)
    fp8 = kv_ledger(num_kv_heads=12, **{**base, "kv_dtype": "fp8"})
    non_div = kv_ledger(num_kv_heads=12, **{**base, "tokens_per_request": 130})
    print("-- GQA / FP8 / non-divisible 130 --")
    print("gqa:", gqa.bytes_per_token, gqa.num_blocks, f"{gqa.max_concurrency:.2f}x")
    print("fp8:", fp8.bytes_per_token, fp8.num_blocks, f"{fp8.max_concurrency:.2f}x")
    print(
        "non_div:", non_div.blocks_per_request, f"{non_div.max_concurrency:.2f}x",
        non_div.allocated_token_slots, non_div.useful_token_slots, non_div.block_slack_slots,
    )

    static = padding_waste([16, 48, 112, 256])
    frag = padding_waste([130])
    print("-- padding --")
    print(
        "static:", static.static_padded_slots, static.static_useful_slots,
        static.static_wasted_slots, f"{static.static_waste_ratio:.1%}",
        static.block_padded_slots, static.block_wasted_slots,
        f"{static.block_waste_ratio:.1%}",
    )
    print("frag[130]:", frag.block_padded_slots, frag.block_wasted_slots,
          f"{frag.block_waste_ratio:.1%}")

    print("-- expected error --")
    try:
        kv_ledger(
            num_layers=12, num_kv_heads=12, head_dim=64,
            memory_gib=0.005, tokens_per_request=256,
        )
    except MemoryBudgetError as exc:
        print(f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
```

测试命令：

```bash
.scratch/vllm-env/bin/python -m py_compile ml/vllm/code/practice_a_kv_calculator.py ml/vllm/code/practice_a_tests.py
.scratch/vllm-env/bin/python ml/vllm/code/practice_a_kv_calculator.py
.scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_a_tests.py -q
```

</details>

## 测试用例

| 编号 | 类别 | 输入 / 调用 | 期望 | 覆盖点 |
|---|---|---|---|---|
| T1 | 正常 | 12 层、12 KV 头、head_dim 64、FP16、block 128 | `bytes_per_token=36,864`、`bytes_per_block=4,718,592` | MHA 公式与单位 |
| T2 | 正常 | 日志预算 `15.02 × 0.4 − 1.35`、`tokens_per_request=256` | `num_blocks=1059`、`allocated_token_slots=135,552`、`max_concurrency=529.50` | 本机日志对拍 |
| T3 | 正常 | `memory_bytes=1_059 * 4_718_592` | `num_blocks=1059`、`leftover_bytes=0` | 精确占用与余数 |
| T4 | 正常 | 12 层、4 KV 头、其余同 T1 | `bytes_per_token=12,288`、`num_blocks=3179`、`1589.50x` | GQA 降 KV 头 |
| T5 | 正常 | 4 KV 头 + FP8 | `bytes_per_token=6,144`、`num_blocks=6359` | GQA 与 FP8 叠加 |
| T6 | 正常 | `kv_dtype="fp8"` 及各 FP8 别名 | `dtype_bytes=1`、`bytes_per_token=18,432`、`num_blocks=2119` | FP8 KV 与别名归一化 |
| T7 | 边界 | `tokens_per_request=130`、block 128 | `blocks_per_request=2`、`useful=68,835`、`slack=66,717` | block 不能整除、向上取整 |
| T8 | 边界 | 预算为 3.5 个 block | `num_blocks=3`、`leftover_bytes=0.5 × block_bytes` | 预算余数、向下取整 |
| T9 | 边界 | `padding_waste([16, 48, 112, 256])` | 静态 592/1024（57.8%），block 208/640（32.5%） | padding 与 block 碎片 |
| T10 | 边界 | `padding_waste([130])` | `block_padded_slots=256`、`wasted=126`（49.2%），静态浪费 0 | 非整除 block |
| T11 | 边界 | `padding_waste(np.array([64, 129, 129], dtype=np.int64))` | `block_wasted_slots=318` | numpy 整数输入 |
| T12 | 边界 | `memory_gib=4.66` | `num_blocks=1060`，比日志多 1 个 | 舍入显示值不能反推精确块数 |
| T13 | 非法 | `memory_gib=0.005`、256 token/请求 | 抛 `MemoryBudgetError`，消息含“KV cache 空间不足” | 显存不足 |
| T14 | 非法 | 预算非正（总内存利用后减去已占用） | 抛 `MemoryBudgetError`，消息含“预算非正” | 非法预算边界 |
| T15 | 非法 | `kv_dtype="int8"` | 抛 `ValueError`，消息含“不支持的 KV dtype” | dtype 校验 |
| T16 | 非法 | `block_size=0`、层数 0、负 KV 头、布尔 head_dim、0 tokens | 抛 `ValueError`，消息含“正整数” | 几何/长度校验 |
| T17 | 非法 | 同时提供 `memory_gib` 与 `memory_bytes`，或不提供任何来源 | 抛 `ValueError`，消息含“三者之一” | 内存来源互斥 |
| T18 | 非法 | `memory_utilization=1.5`、`consumed_gib=-0.1` | 抛 `ValueError` | 比例与占用校验 |
| T19 | 非法 | `padding_waste([])`、`[0, 8]`、浮点数组 `[1.5, 2.0]` | 分别抛 `ValueError` | 长度序列校验 |

## 延伸挑战（加分）

1. **对接真实 `vllm` 配置**：在不启动引擎的前提下构造 `ModelConfig` 与 `CacheConfig`，从 `model_config.get_total_num_hidden_layers()`、`get_total_num_kv_heads()`、`get_head_size()` 与 `cache_config.block_size` 读取参数，再喂给 `kv_ledger`；比较 `memory_gib` 与 `kv_cache_memory_bytes` 两条路径。
2. **滑动窗口与混合 KV**：给 `KVPlan` 增加 `sliding_window` 参数，计算“超过窗口的 token 不保留 KV”时的有效容量；思考为什么 vLLM 的 `KVCacheManager` 需要多个 group 与对齐的 block size（见 Ch 10）。
3. **FP8 元数据开销**：FP8 每个元素 1 字节，但真实 kernel 可能需要 scale/zero-point 元数据。按每多少元素一个 FP32 scale 估计额外开销，给出 128×128 量化块下的修正公式。
4. **前缀缓存收益估算**：给定共享前缀长度 `H` 与总 prompt 长度 `P`，计算 APC 命中后需要新分配的 block 数、剩余容量与理论线性层节省比例；再与 Ch 08 的模拟结果对照。

## 自我检核

- [ ] 能独立写出 `bytes_per_token`、`bytes_per_block` 与 `num_blocks` 的公式，并解释 `2` 与 `block_size` 分别来自哪里。
- [ ] 知道 `CacheConfig.DEFAULT_BLOCK_SIZE=64` 与 CPU 实际 `block_size=128` 的关系，能指出 `vllm/platforms/cpu.py:586-589` 的作用。
- [ ] 能用 `15.02 × 0.4 − 1.35` 复算 1,059 blocks，并解释为什么直接把 `4.66 GiB` 代入会得到 1,060 blocks。
- [ ] 能说明 GQA 是降低 `num_kv_heads` 而不是降低 `head_dim`，并算出 4 个 KV 头时每 token 的 12,288 B。
- [ ] 能解释 FP8 KV 为什么让 `bytes_per_token` 减半，以及别名归一化如何避免拼写差异污染结果。
- [ ] 能区分静态 batch padding 与 block 内部碎片，并用 `[16, 48, 112, 256]` 和 `[130]` 各举一个数值例子。
- [ ] 能说出 `MemoryBudgetError` 与普通 `ValueError` 的关系，以及三种内存来源为什么必须互斥。
- [ ] 如果线上报“显存不足”但总内存看起来够，你会先检查哪三个量：`consumed non-KV`、`block_size/bytes_per_block` 与 `tokens_per_request`？

## 延伸阅读

- **[vLLM v0.35.0 — Conserving Memory](https://docs.vllm.ai/en/v0.35.0/configuration/conserving_memory.html)**
  - **读哪里**：KV cache 内存相关参数、`gpu_memory_utilization` 与显式 KV cache 大小选项，以及它们对可用并发的影响。
  - **能学到什么 / 关联**：理解本练习为什么要区分“总内存预算”和“KV cache 预算”；也能把 `4.66 GiB` 的来源与 CPU worker 的 `consumed` 逻辑对应起来。
  - **前提**：读完 Ch 02 的字节公式与 Ch 05 的 `Auto set` 日志段落。
- **[vLLM v0.35.0 — Paged Attention design note](https://docs.vllm.ai/en/v0.35.0/design/paged_attention.html)**
  - **读哪里**：开头关于历史实现的说明、block 粒度与逻辑/物理 block 的概念；注意它主要描述历史 kernel，不把其中的 CUDA 细节当成 0.35.0 当前实现。
  - **能学到什么 / 关联**：理解为什么容量必须以 block 为单位向下取整，以及“每 token 公式”怎样落到页式分配器。
  - **前提**：知道 `block_size` 与序列长度不是整除关系时的内部碎片。
- **[vLLM v0.35.0 — kv_cache_utils.py（源码）](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/core/kv_cache_utils.py)**
  - **读哪里**：`get_max_concurrency_for_kv_cache_config()` 与 `update_kv_cache_capacity()` 两段（本地源码 `vllm/v1/core/kv_cache_utils.py:1146-1171`、`:1207-1225`）。
  - **能学到什么 / 关联**：把本练习的 `max_concurrency = num_blocks / blocks_per_request` 与 vLLM 真实的日志和 `cache_config.kv_cache_size_tokens` 赋值逐行对上。
  - **前提**：能读 Python dataclass/函数，并知道 vLLM 的 `VllmConfig` 大致包含哪些配置对象。
- **[vLLM v0.35.0 — cpu.py（源码）](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/platforms/cpu.py)**
  - **读哪里**：`update_block_size_for_backend()` 附近（本地 `vllm/platforms/cpu.py:586-589`），以及 CPU 平台环境变量与后端选择逻辑。
  - **能学到什么 / 关联**：解释为什么本练习把 `CPU_BLOCK_SIZE` 固定为 128，而不是 `CacheConfig.DEFAULT_BLOCK_SIZE=64`；理解 block size 是平台/后端协商结果。
  - **前提**：知道 `_preferred_block_size_for_backends` 的作用；没读过可先看 Ch 06/11。
- **[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（arXiv:2305.13245）](https://arxiv.org/abs/2305.13245)**
  - **读哪里**：摘要与 §2 的 GQA 分组定义，以及从 MHA checkpoint 转换/uptrain 到 GQA 的方法。
  - **能学到什么 / 关联**：理解 `num_kv_heads` 下降为什么线性减少 KV 字节数，以及为什么推理配置不能把 MHA 权重直接“声明成 GQA”获得同样质量。
  - **前提**：知道 Q/K/V 的多头形状与 `hidden_size / num_attention_heads` 的关系。

→ [Ch 06 — 分页内存模型：从 token 序列到物理块](./06-paged-memory-model.md)
