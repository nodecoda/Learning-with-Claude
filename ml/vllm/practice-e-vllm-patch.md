# 练习 E — 给 vLLM 0.35.0 写一个自定义 logits processor

> **目标**：在真实 vLLM 0.35.0（V1 引擎）里写一个可加载的自定义 logits processor（logits 处理器），实现「按请求禁选 token」与「强制输出前缀」，用 `facebook/opt-125m` CPU 引擎实测生效，并用 pytest 覆盖规则解析、掩码边界、槽位复用、批内多行映射与非法输入。

> **环境**：vLLM 0.35.0（V1，源码 commit `4cc0dd4`，路径相对 `.scratch/vllm-src-v0.35.0/`）；Python 3.14.4、`vllm 0.35.0+cpu`、`torch 2.14.0+cpu`、`pytest 9.2.0`；i7-7700（AVX2）、15.02 GiB RAM。本练习在 CPU 上真跑了纯函数演示、pytest 与一次真实 `opt-125m` 引擎对照。CUDA GPU kernel 与路线 2/3 的扩展实验未在本机实测，标 `guided`。

## 背景与动机

[Ch 17 — 结构化输出与 logits processor](./17-structured-output-and-logits.md) 已经区分了两类机制：

- 声明式约束（`StructuredOutputsParams`：JSON Schema、regex、choice、grammar）由引擎编译成 grammar 状态机，在采样前生成 bitmask（位掩码）。
- 自定义 logits processor 是用户代码，在采样前直接改写整批 logits，可以表达业务规则、动态禁选或外部信号。

本章把后者落到一个可提交、可测试的最小扩展上。读源码后要先修正一个常见预期：

> **vLLM 0.35.0 的 `SamplingParams` 没有 `logits_processors` 字段。** 自定义 processor 类在引擎初始化时通过 `LLM(logits_processors=[...])`、`AsyncEngineArgs(logits_processors=...)` 或 `vllm serve --logits-processors <FQCN>` 加载（`vllm/config/model.py:434`、`vllm/entrypoints/llm.py:229,352`、`vllm/engine/arg_utils.py:838-839,1070`）；每个请求的参数通过 `SamplingParams.extra_args` 传入。

用命令核对：

```text
$ grep -n "logits_processors" .scratch/vllm-src-v0.35.0/vllm/sampling_params.py
# 返回码 1，无匹配
$ grep -n "logits_processors" .scratch/vllm-src-v0.35.0/vllm/config/model.py
434:    logits_processors: list[str | type[LogitsProcessor]] | None = None
```

`SamplingParams` 里与处理器相关的字段是 `structured_outputs`、`logit_bias`、`allowed_token_ids`、`extra_args`、`bad_words`（`vllm/sampling_params.py:411-428`）。其中 `extra_args: dict[str, Any] | None` 不承载语义校验：`_verify_extra_args()` 只检查整数是否落在 MessagePack 的 64 位范围内，再递归遍历 dict/list/tuple（`vllm/sampling_params.py:671-672,784-802`）。真正的规则校验放在自定义类的 `validate_params()`，请求准入时由 `vllm/v1/engine/input_processor.py:71-75,120-133,158,410` 调用。

### 三个同名概念不要混

vLLM 里出现了三个名字相近的 `LogitsProcessor`/`logits_processors`，职责完全不同：

| 文件 | 角色 | 是否是用户插件接口 | 本练习用途 |
|---|---|---|---|
| `vllm/v1/worker/gpu/sample/logits_processor/interface.py:92` | ModelRunner V2 的自定义 processor 抽象基类 | 是；加载时检查子类关系（`loader.py:127-131`） | 本练习继承它 |
| `vllm/v1/worker/cpu/logits_processors.py:64` | CPU standalone sampler 的内置 processor 抽象与实现（bias、penalty、bad words） | 不是 0.35.0 的自定义插件入口；`CPUSampler` 构造函数没有 `custom_logits_processors` 参数（`cpu/sampler.py:543-574`） | 仅用于对照接口差异 |
| `vllm/model_executor/layers/logits_processor.py:58` | 模型内部层：把 hidden states 经 `lm_head` 投影成词表 logits，处理 soft cap 与 TP gather | 不是用户插件接口 | 说明 logits 从哪来 |

为什么本机 x86 CPU 引擎仍能加载 `gpu` 路径的接口？源码链路是：

```text
CPUWorker
  └─ 本机 x86 + HAS_TRITON：CPUModelRunner (vllm/v1/worker/cpu_worker.py:149-158)
       └─ CPUModelRunner 继承 GPUModelRunner (vllm/v1/worker/cpu/model_runner.py:10)
            ├─ build_custom_logits_processors(...) (gpu/model_runner.py:506-509)
            ├─ Sampler(..., custom_logits_processors=...) (gpu/model_runner.py:526-540)
            └─ Sampler.add_request / apply_staged_writes / apply
```

非 x86 且无 Triton 时，`CpuPlatform.uses_standalone_cpu_model_runner()` 返回真（`vllm/platforms/cpu.py:678-682`），才改用 `StandaloneCPUModelRunner` + `CPUSampler`（`cpu_worker.py:149-156`）；该路径的 `sampler_kwargs` 未传 `custom_logits_processors`（`standalone_model_runner.py:271-284`），而自定义加载代码在 `GPUModelRunner.load_model()`（`gpu/model_runner.py:506-509`）。本机 x86 + Triton 走前者，所以自定义 processor 生效。不能只看到 `cpu/logits_processors.py` 就断定自定义 processor 在 CPU 不可用。

调用链再往下看：

1. `GPUModelRunner.add_requests()` 对每个新请求调用 `sampler.add_request(req_index, sampling_params)`（`vllm/v1/worker/gpu/model_runner.py:1362-1364`）。
2. 新请求写入后，runner 先 flush 请求状态，再调用 `sampler.apply_staged_writes()`（`vllm/v1/worker/gpu/model_runner.py:1370-1374`）。
3. `Sampler.logits_processors` 的顺序固定为 `logit_bias -> penalties -> bad_words -> custom`（`vllm/v1/worker/gpu/sample/sampler.py:69-76`）。

`vllm/v1/worker/gpu/sample/sampler.py:69-76`（源码摘录，8 行）：

```python
        # List order is pipeline order: bias adds, penalties scale, so the
        # two do not commute.
        self.logits_processors: list[LogitsProcessor] = [
            logit_bias_state,
            self.penalties_state,
            bad_words_state,
            *custom_logits_processors,
        ]
```

4. `Sampler.add_request()` 遍历所有 processor 并累积 `may_mask`（`sampler.py:99-106`）；`apply()` 时先复制为 FP32，再遍历 processor 应用，之后才做 temperature、min_p、top-k/top-p（`sampler.py:238-268`）。
5. 自定义 `apply()` 的约定见接口源码：

`vllm/v1/worker/gpu/sample/logits_processor/interface.py:118-142`（源码摘录，25 行）：

```python
    @classmethod  # noqa: B027
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        """Raise `ValueError` for invalid per-request arguments.

        Runs at request admission, so invalid arguments fail the request
        with an error instead of reaching the sampler.
        """

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        """Initialize per-slot state for a request entering the batch.

        The slot may hold a previous occupant's state; overwrite or
        neutralize all of it here.

        Returns whether this processor modifies logits for the request.
        """
        return True

    def apply_staged_writes(self) -> None:  # noqa: B027
        """Flush any host-side writes staged by `add_request()` to the device.

        Called before the forward pass of every step that admits new requests,
        after the model runner has flushed `req_states`, so a processor that
        stages writes here can read the request's tokens back on device.
        """
```

`apply()` 本身在 `interface.py:144-157` 定义为抽象方法，输入 `logits: [num_logits_rows, vocab_size]`，并要求用 `ctx.expanded_idx_mapping` 把 logits 行映射回请求槽位：投机解码（speculative decoding）下一个请求可能对应多行，一行 logits 不等于一个请求。另一个重要边界是：`apply()` 在 grammar 掩码之后运行，**不能把已被 grammar 置为 `-inf` 的 token 重新“救活”**。

### 三条路线怎么选

| 路线 | 做什么 | 收益 | 代价 | 本练习状态 |
|---|---|---|---|---|
| 1（推荐） | 继承真实 `LogitsProcessor`，传给 `LLM(logits_processors=[...])`，每请求规则走 `extra_args` | 不修改安装包；能验证真实加载、准入校验、CPU 引擎调用链 | 需要理解引擎级加载与 slot 生命周期 | 完整实现并实测 |
| 2 | 写插件或自定义 `Scheduler` 策略原型，用 monkeypatch 复刻调度行为 | 适合研究调度策略，不需要改安装包 | 只能证明模拟行为，不能证明自定义 processor 真实生效；需要自己锁住调度状态机 | 仅作取舍说明，标 `guided` |
| 3 | 修改 vLLM 源码加调度开关，跑 `tests/v1/core/test_scheduler.py` | 最接近上游 PR | 需要可编辑安装/源码构建、测试依赖与独立 worktree；容易污染环境 | 仅作 guided 流程，不执行 |

路线 2 的合理边界是：在 `Scheduler.schedule()` 附近注入策略或 monkeypatch 一个纯函数，再用假请求与固定 KV budget 断言调度顺序；它不能替代本练习的引擎级验收。路线 3 的合理边界是：在独立 worktree 修改 `.scratch/vllm-src-v0.35.0/`，运行 `tests/v1/core/test_scheduler.py`，并给出 `git diff --check`；本机未执行，标 `guided`。

## 任务规格

在 `ml/vllm/code/practice_e_logits_processor.py` 中实现以下公开接口：

```python
@dataclass(frozen=True)
class TokenRule:
    banned_token_ids: tuple[int, ...] = ()
    required_prefix: tuple[int, ...] = ()

    @property
    def active(self) -> bool: ...


def rule_from_extra_args(
    extra_args: dict[str, Any] | None,
    *,
    vocab_size: int | None = None,
) -> TokenRule: ...


def required_token_at(prefix: Sequence[int], output_pos: int) -> int | None: ...


def mask_logits_row(
    logits_row: torch.Tensor,
    *,
    banned_token_ids: Sequence[int] = (),
    required_token: int | None = None,
) -> torch.Tensor: ...


class TokenRuleLogitsProcessor(LogitsProcessor):
    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None: ...

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool: ...

    def apply_staged_writes(self) -> None: ...

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor: ...
```

### 规则与边界

- 每请求参数在 `SamplingParams.extra_args` 中：
  - `banned_token_ids`：整数列表，最多 8 个，重复项去重，命中后把对应 token 的 logit 置为 `-inf`。
  - `required_prefix`：整数列表，最多 8 个，保持顺序，允许重复 token；输出第 `j` 个 token 时只允许 `required_prefix[j]`。
- 两个列表都不能包含 bool、浮点数、字符串或负数；给定 `vocab_size` 时必须在 `[0, vocab_size)` 内。
- `banned_token_ids` 与 `required_prefix` 不能有交集；否则某个强制位置会同时被禁，整行必为 `-inf`。
- `extra_args` 为 `None` 或没有本 processor 的键时，规则为空，`add_request()` 返回 `False`，不改 logits；未知键忽略，便于多个 processor 共用字典。
- 强制前缀时保留目标 token 原来的 logit 值，再屏蔽其他 token。若目标 token 原本已是 `-inf`（例如被 grammar 屏蔽），保持 `-inf` 并抛 `ValueError`，不做“救活”。
- 任意被处理器触及的行如果最终全为 `-inf`，抛 `ValueError("all tokens in a row are masked; leave at least one unmasked")`，把 NaN 风险挡在 softmax 之前。
- `add_request()` 必须完整重置槽位状态，包括清零 ban mask、ban id、prefix id 与 `prefix_len`；因为槽位会被复用。
- `apply()` 必须通过 `ctx.expanded_idx_mapping` 映射请求槽位，并用 `ctx.pos - prompt_len + 1` 计算当前输出位置：prefill 未完成时该值可能为负，此时不能强加前缀。
- `validate_params()` 只拿到 `SamplingParams`，拿不到 `model_config`。本练习固定 `facebook/opt-125m`（词表 50,272），因此在准入阶段用该上界；若跨模型复用，应只做结构校验，把词表上界留到 `add_request()` 用运行时 `req_states.vocab_size` 检查。

### 交付物与验收标准

1. `ml/vllm/code/practice_e_logits_processor.py`：完整 processor、纯函数、真实引擎 smoke，并有 `if __name__ == "__main__":`。
2. `ml/vllm/code/practice_e_tests.py`：pytest 覆盖规则解析、纯函数掩码、批内多行映射、槽位复用、chunked prefill 负位置、全屏蔽守卫与非法输入；可选真引擎 smoke 用环境变量 `RUN_VLLM_ENGINE_SMOKE=1` 打开。
3. 真实引擎一次启动内完成三组对照：
   - 基线贪心首 token 为 344；
   - 禁选 344 后输出不再以 344 开头，且输出中不含 344；
   - 强制前缀 `[133, 38]` 后，输出前两个 token 必须是 `[133, 38]`。
4. `pytest ml/vllm/code/practice_e_tests.py -q` 全部通过（默认真引擎 smoke 记为 skipped）；脚本跑完无残留 `EngineCore`/`Worker` 进程。

## 期望输出范例

纯函数演示（`--no-engine`）的真实输出：

```text
$ .scratch/vllm-env/bin/python ml/vllm/code/practice_e_logits_processor.py --no-engine
==============================================================================
A. 纯函数：规则解析与单行 logits 掩码
baseline argmax: 0
banned {0, 2} -> argmax: 1
banned probs: [0.0, 0.0]
forced token 4 -> argmax: 4
forced row logits: [-inf, -inf, -inf, -inf, -0.5, -inf]
ValueError: banned_token_ids 与 required_prefix 冲突，无法同时禁选并强制这些 token：[344]
ValueError: banned_token_ids[0]=50272 超出词表范围 [0, 50272)

done
```

真实 CPU 引擎对照（一次加载、三个请求；共享机器，耗时只作单次运行记录）：

```text
$ cd /data/Learning-with-Claude && LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
  TRITON_DEFAULT_BACKEND=cpu .scratch/vllm-env/bin/python ml/vllm/code/practice_e_logits_processor.py
...
load_seconds=47.74 (共享机器，仅作单次运行记录)
baseline       ids: [344, 4, 347, 4, 8, 38, 524, 10] text: ' J.C. and I am a'
ban 344        ids: [229, 5236, 7436, 8, 38, 524, 10, 1294] text: ' Kaitlyn and I am a student'
forced [133,38] ids: [133, 38, 524, 10, 2038, 9463, 8, 38] text: 'The I am a professional photographer and I'
checks: baseline_first_is_344=True, ban_removed_344=True, prefix_forced=True
total_seconds=48.15
```

读法：

- 基线输出与 Ch 00/05/17 的 `facebook/opt-125m` 贪心结果一致：token 344 解码为 `' J'`，整段文本 `' J.C. and I am a'`。
- 禁选 344 后，greedy 改选 229（`' K'`），后续继续贪心，得到 `' Kaitlyn and I am a student'`；这同时证明处理器不是只在 `logits` 上“降低分数”，而是把非法 token 严格排除。
- 强制前缀 `[133, 38]` 后，前两个输出 token 从基线的 `[344, 4]` 变为 `[133, 38]`，文本为 `'The I am a professional photographer and I'`，证明逐位置前缀约束生效。
- `ignore_eos=True` 保证三组都生成 8 个 token，避免 EOS 提前结束影响对照。

pytest 真实输出：

```text
$ .scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_e_tests.py -q
......................s                                                  [100%]
22 passed, 1 skipped in 3.27s
```

## 如果你卡住了

- 先确认要传参数的位置：`SamplingParams` 没有 `logits_processors`；processor 类列表属于 `ModelConfig.logits_processors`，每请求参数属于 `SamplingParams.extra_args`。
- 如果 processor 没有生效，先检查 `LLM(logits_processors=[TokenRuleLogitsProcessor])` 是否真的传入，以及 `add_request()` 是否返回 `True`；返回 `False` 且没有其他处理器需要处理时，采样器会跳过处理链。
- 如果强制前缀位置错一位，把 `ctx.pos`、`prompt_len` 与 `output_pos = pos - prompt_len + 1` 打出来：prefill 末 token 的 `pos` 是 `prompt_len - 1`，第一个输出位置应为 0。
- 如果出现 `NaN` 或 `probability tensor contains ...`，检查是否整行被置为 `-inf`；强制前缀时先保存目标 logit 再整行填充，不要直接覆盖目标值。
- 如果引擎启动卡住或报 spawn 错误，检查命令里的 `LD_PRELOAD`、`TRITON_DEFAULT_BACKEND=cpu`、`if __name__ == "__main__":`，并用 `ps` 确认没有第二个引擎实例。

## 实作步骤建议

Step 1：读 `vllm/v1/worker/gpu/sample/logits_processor/interface.py`、`loader.py` 与 `gpu/sample/sampler.py`，写下四个方法的职责与执行顺序；用 `grep -n` 确认 `SamplingParams` 没有 `logits_processors`。

Step 2：实现 `TokenRule`、`rule_from_extra_args()`、`required_token_at()`、`mask_logits_row()`；先用纯 torch 小词表验证禁选后概率为 0、强制前缀只保留目标 logit、全屏蔽抛错。

Step 3：实现 `TokenRuleLogitsProcessor` 的 host/device 状态、`validate_params()`、`add_request()`、`apply_staged_writes()` 与 `apply()`；重点检查槽位复用清零、`expanded_idx_mapping` 多行映射、chunked prefill 负 `output_pos`。

Step 4：写 `practice_e_tests.py`，覆盖正常、边界与非法输入；用假 `req_states` 与 `LogitsContext` 做纯 CPU 单测，再把真引擎 smoke 放进 `RUN_VLLM_ENGINE_SMOKE=1` 条件的测试。

Step 5：运行一次真实引擎脚本，完成基线、禁选、强制前缀三组对照；跑完 `pytest`、`py_compile` 与 QA 脚本，并用 `ps` 确认没有残留进程。

## 完整参考解答

<details>
<summary>点开参考实作</summary>

下面是 `ml/vllm/code/practice_e_logits_processor.py` 的紧凑完整可运行版本（仓库文件保留更完整的注释与纯函数演示；核心逻辑一致）：

```python
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from vllm import LLM, SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

MODEL = "facebook/opt-125m"
PROMPT = "Hello, my name is"
VOCAB = 50_272
BAN = 344                    # ' J'
PREFIX = (133, 38)           # 'The' + ' I'
MAX_BAN = 8
MAX_PREFIX = 8


@dataclass(frozen=True)
class TokenRule:
    banned_token_ids: tuple[int, ...] = ()
    required_prefix: tuple[int, ...] = ()

    @property
    def active(self) -> bool:
        return bool(self.banned_token_ids or self.required_prefix)


def _coerce_ids(
    name: str,
    value: Any,
    limit: int,
    vocab_size: int | None,
) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} 必须是整数列表，收到 {type(value).__name__}")
    if len(value) > limit:
        raise ValueError(f"{name} 最多 {limit} 个 token")
    out: list[int] = []
    for i, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{name}[{i}] 必须是整数，收到 {item!r}")
        if item < 0 or (vocab_size is not None and item >= vocab_size):
            raise ValueError(f"{name}[{i}]={item} 超出词表范围")
        out.append(item)
    return tuple(out)


def parse_rule(
    extra_args: dict[str, Any] | None,
    *,
    vocab_size: int | None = None,
) -> TokenRule:
    if extra_args is None:
        return TokenRule()
    if not isinstance(extra_args, dict):
        raise ValueError("extra_args 必须是 dict 或 None")
    banned = tuple(
        dict.fromkeys(
            _coerce_ids(
                "banned_token_ids",
                extra_args.get("banned_token_ids"),
                MAX_BAN,
                vocab_size,
            )
        )
    )
    prefix = _coerce_ids(
        "required_prefix",
        extra_args.get("required_prefix"),
        MAX_PREFIX,
        vocab_size,
    )
    overlap = sorted(set(banned) & set(prefix))
    if overlap:
        raise ValueError(f"banned_token_ids 与 required_prefix 冲突：{overlap}")
    return TokenRule(banned_token_ids=banned, required_prefix=prefix)


def mask_logits_row(
    row: torch.Tensor,
    *,
    banned_token_ids: Sequence[int] = (),
    required_token: int | None = None,
) -> torch.Tensor:
    if row.ndim != 1:
        raise ValueError("logits_row 必须是一维")
    vocab = row.numel()
    out = row.clone()
    for token_id in banned_token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError("banned token id 必须是整数")
        if not 0 <= token_id < vocab:
            raise ValueError(f"banned token id {token_id} 超出词表 [0, {vocab})")
        out[token_id] = float("-inf")
    if required_token is not None:
        if (
            isinstance(required_token, bool)
            or not isinstance(required_token, int)
            or not 0 <= required_token < vocab
        ):
            raise ValueError("required_token 必须是词表内的整数")
        # 先保存再整行置 -inf：若目标已被 grammar 屏蔽，它仍保持 -inf。
        allowed = out[required_token].clone()
        out.fill_(float("-inf"))
        out[required_token] = allowed
    if torch.isneginf(out).all():
        raise ValueError("all tokens in a row are masked; leave at least one unmasked")
    return out


class TokenRuleLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config: Any, req_states: LogitsProcRequestState):
        self.req_states = req_states
        self.vocab_size = int(req_states.vocab_size)
        n = int(req_states.max_num_reqs)
        d = req_states.device

        self.ban_ids_host = torch.zeros((n, MAX_BAN), dtype=torch.long)
        self.ban_mask_host = torch.zeros((n, MAX_BAN), dtype=torch.bool)
        self.prefix_host = torch.zeros((n, MAX_PREFIX), dtype=torch.long)
        self.prefix_len_host = torch.zeros((n,), dtype=torch.long)

        self.ban_ids = torch.zeros_like(self.ban_ids_host, device=d)
        self.ban_mask = torch.zeros_like(self.ban_mask_host, device=d)
        self.prefix = torch.zeros_like(self.prefix_host, device=d)
        self.prefix_len = torch.zeros_like(self.prefix_len_host, device=d)

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        # 本练习固定 opt-125m；通用插件应把词表上界留到 add_request()。
        parse_rule(sampling_params.extra_args, vocab_size=VOCAB)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        # 槽位会复用：无论新规则是否为空，都先完整清零。
        self.ban_ids_host[req_idx].zero_()
        self.ban_mask_host[req_idx].zero_()
        self.prefix_host[req_idx].zero_()
        self.prefix_len_host[req_idx] = 0

        rule = parse_rule(sampling_params.extra_args, vocab_size=self.vocab_size)
        b = len(rule.banned_token_ids)
        p = len(rule.required_prefix)
        if b:
            self.ban_ids_host[req_idx, :b] = torch.tensor(rule.banned_token_ids)
            self.ban_mask_host[req_idx, :b] = True
        if p:
            self.prefix_host[req_idx, :p] = torch.tensor(rule.required_prefix)
            self.prefix_len_host[req_idx] = p
        return rule.active

    def apply_staged_writes(self) -> None:
        self.ban_ids.copy_(self.ban_ids_host, non_blocking=True)
        self.ban_mask.copy_(self.ban_mask_host, non_blocking=True)
        self.prefix.copy_(self.prefix_host, non_blocking=True)
        self.prefix_len.copy_(self.prefix_len_host, non_blocking=True)

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if logits.numel() == 0:
            return logits

        req_idx = ctx.expanded_idx_mapping.to(dtype=torch.long)
        # UvaBackedTensor.gpu 每次 flush 后更新，不能缓存成固定张量。
        prompt_len = self.req_states.prompt_len.gpu[req_idx].to(dtype=torch.long)
        output_pos = ctx.pos.to(dtype=torch.long) - prompt_len + 1

        prefix_len = self.prefix_len[req_idx]
        force = (prefix_len > 0) & (output_pos >= 0) & (output_pos < prefix_len)

        ban_mask = self.ban_mask[req_idx]
        ban_ids = self.ban_ids[req_idx]
        has_ban = ban_mask.any(dim=1)
        touched = force | has_ban
        if not bool(touched.any().item()):
            return logits

        if bool(force.any().item()):
            rows = torch.nonzero(force, as_tuple=False).squeeze(1)
            req = req_idx.index_select(0, rows)
            pos = output_pos.index_select(0, rows)
            targets = self.prefix[req, pos]
            allowed = logits[rows, targets].clone()
            logits[rows] = float("-inf")
            logits[rows, targets] = allowed

        if bool(has_ban.any().item()):
            row_ids = (
                torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
                .unsqueeze(1)
                .expand_as(ban_mask)
            )
            logits[row_ids[ban_mask], ban_ids[ban_mask]] = float("-inf")

        if bool(torch.isneginf(logits[touched].max(dim=-1).values).any().item()):
            raise ValueError(
                "all tokens in a row are masked; leave at least one unmasked"
            )
        return logits


def run_engine_smoke() -> None:
    t0 = time.time()
    llm = LLM(
        model=MODEL,
        logits_processors=[TokenRuleLogitsProcessor],
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
    )
    load_seconds = time.time() - t0

    common = dict(temperature=0.0, max_tokens=8, ignore_eos=True)
    params = [
        SamplingParams(**common),
        SamplingParams(**common, extra_args={"banned_token_ids": [BAN]}),
        SamplingParams(
            **common,
            extra_args={
                "banned_token_ids": [BAN],
                "required_prefix": list(PREFIX),
            },
        ),
    ]
    outputs = llm.generate([PROMPT, PROMPT, PROMPT], params)
    rows = [
        (tuple(int(x) for x in out.outputs[0].token_ids), out.outputs[0].text)
        for out in outputs
    ]
    base_ids, base_text = rows[0]
    ban_ids, ban_text = rows[1]
    prefix_ids, prefix_text = rows[2]

    assert base_ids[0] == BAN
    assert BAN not in ban_ids
    assert prefix_ids[: len(PREFIX)] == PREFIX

    print(f"load_seconds={load_seconds:.2f}")
    print("baseline       ids:", list(base_ids), "text:", repr(base_text))
    print("ban 344        ids:", list(ban_ids), "text:", repr(ban_text))
    print(f"forced {list(PREFIX)} ids:", list(prefix_ids), "text:", repr(prefix_text))
    print(f"total_seconds={time.time() - t0:.2f}")


if __name__ == "__main__":
    run_engine_smoke()
```

配套测试位于 `ml/vllm/code/practice_e_tests.py`，包括纯函数测试与假 `req_states`/`LogitsContext` 的批处理测试；真实引擎 smoke 默认跳过，设置 `RUN_VLLM_ENGINE_SMOKE=1` 后启用。

</details>

## 测试用例

| 类别 | 输入 / 场景 | 预期 |
|---|---|---|
| 正常 | `SamplingParams(extra_args={"banned_token_ids": [344]})` | `validate_params` 通过；`add_request` 返回 `True` |
| 正常 | 批内 `expanded_idx_mapping=[0, 0, 1]`，slot 0 前缀 2 个 token，slot 1 只禁选 | row 0/1 按 slot 0 的两个输出位置分别强制；row 2 只禁选 |
| 正常 | 同一请求连续两个输出位置，`prompt_len=6`，`pos=[5,6]` | `output_pos=[0,1]`，分别强制 `prefix[0]`、`prefix[1]` |
| 边界 | 输出位置超过前缀长度 | 不再强制，仅应用禁选 |
| 边界 | chunked prefill 未完成，`pos=1`、`prompt_len=10` | `output_pos=-8`，该行保持原 logits，不强加前缀 |
| 边界 | slot 0 先带规则，随后复用给无规则请求 | `add_request` 清零旧状态，`apply` 不改该行 |
| 边界 | 禁选列表含重复项；前缀列表含重复项 | 禁选去重；前缀保持顺序与重复项 |
| 边界 | `extra_args={"other_processor": [1,2]}` | 忽略未知键，规则为空，`add_request` 返回 `False` |
| 边界 | 目标 token 的原 logit 已是 `-inf`（grammar 已屏蔽） | 不重新激活；整行全屏蔽时抛 `ValueError` |
| 非法 | `banned_token_ids=[True]`、`[1.5]`、`"344"`、`[-1]` | `ValueError`，说明类型/符号错误 |
| 非法 | `banned_token_ids` 超过 8 个，或 `required_prefix` 超过 8 个 | `ValueError`，提示数量上限 |
| 非法 | `banned_token_ids` 与 `required_prefix` 有交集 | `ValueError`，提示冲突 |
| 非法 | `banned_token_ids=[50272]` | `validate_params` 以 `ValueError` 拒绝（超出 opt-125m 词表） |
| 非法 | 词表 4 个 token 全部禁选 | `apply` 抛 `ValueError`，不把 NaN 带进 softmax |
| 非法 | 词表外 token 或非一维 `logits_row` | 纯函数抛 `ValueError` |

pytest 运行结果：

```text
$ .scratch/vllm-env/bin/python -m pytest ml/vllm/code/practice_e_tests.py -q
......................s                                                  [100%]
22 passed, 1 skipped in 3.27s
```

## 延伸挑战（加分）

1. **多规则批处理与调度场景**：在同一 batch 中提交 4 个不同规则请求（禁不同 token、不同长度前缀、无规则），再打开 prefix caching 与 chunked prefill，验证输出位置与槽位复用；记录 `expanded_idx_mapping` 与 `output_pos` 的对应关系。
2. **与内置字段对拍**：用 `SamplingParams(allowed_token_ids=[...])`、`logit_bias={344: -100}` 与自定义 processor 对比，解释为什么 `-100` 只是软偏置而 `-inf` 才是严格禁选；注意 `allowed_token_ids` 在 CPU 内置实现有 1024 上限（`vllm/v1/worker/cpu/logits_processors.py:21`）。
3. **注册为外部插件**：把 `TokenRuleLogitsProcessor` 放进独立包，声明 `vllm.logits_processors` entry point（`loader.py:31`），再用 `vllm serve --logits-processors module:TokenRuleLogitsProcessor` 验证加载；本机无服务端 GPU 时标 `guided`。
4. **路线 3 guided**：在独立 worktree 给 `.scratch/vllm-src-v0.35.0/` 加一个调度开关（例如改变某个 scheduler 选择条件），运行 `tests/v1/core/test_scheduler.py -q` 与 `git diff --check`；注意不要修改当前安装包或共享目录。

## 自我检核

- [ ] 能不看代码说出 `SamplingParams` 为什么没有 `logits_processors`，以及自定义 processor 到底从哪三个入口加载。
- [ ] 能解释 `logits_processors` 的 `list[str | type[LogitsProcessor]]` 类型在 `ModelConfig`、`LLM`、`--logits-processors` 三处如何流转。
- [ ] 能画出 `CPUWorker -> CPUModelRunner -> GPUModelRunner -> Sampler -> LogitsProcessor` 的调用链，并说明非 x86 standalone CPU 的分叉。
- [ ] 能解释 `validate_params`、`add_request`、`apply_staged_writes`、`apply` 各自的时机与输入。
- [ ] 能说明为什么 `apply()` 要用 `expanded_idx_mapping`，以及投机解码下一行 logits 为什么不等于一个请求。
- [ ] 能解释 `output_pos = ctx.pos - prompt_len + 1` 的推导，并说明 chunked prefill 为什么会出现负值。
- [ ] 能说明为什么强制前缀要“先保存目标 logit 再整行填 `-inf`”，以及为什么不能重新激活 grammar 屏蔽的 token。
- [ ] 能复现全屏蔽时的 `ValueError`，并说明放任其进入 softmax 会得到什么。
- [ ] 能解释为什么 `-inf` 严格优于 `logit_bias=-100`，以及 `allowed_token_ids` 的适用范围。
- [ ] 能独立完成一次真实引擎对照，并确认跑完没有残留 `EngineCore`/`Worker` 进程。

## 延伸阅读

- **[vLLM v0.35.0 — Custom Logits Processors](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/custom_logitsprocs.md)**
  - 读哪里：V2 接口的完整契约、FQCN/entry point/类对象三种加载方式、批粒度 `apply()`、槽位复用与 `SamplingParams.extra_args`。
  - 能学到什么：把本章的接口摘要还原成上游正式文档，理解为什么 0.35.0 把自定义 processor 改成引擎级加载。
  - 前提：读过本章「三个同名概念不要混」与 `interface.py` 摘录；文档注明接口仍在演进，以 0.35.0 源码为准。

- **[vLLM v0.35.0 — Extra Arguments for Custom Sampling](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/custom_arguments.md)**
  - 读哪里：`SamplingParams.extra_args` 的传递路径、在线接口中的参数命名、校验责任边界。
  - 能学到什么：为什么 `_verify_extra_args()` 只做传输层检查，语义校验必须放进 `validate_params()`。
  - 前提：了解 `SamplingParams` 与 `LLM.generate()` 的基本用法（Ch 05）。

- **[vLLM v0.35.0 — `LogitsProcessor` 接口源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/sample/logits_processor/interface.py)**
  - 读哪里：`LogitsProcRequestState`、`LogitsContext`、`LogitsProcessor` 的字段与方法注释，特别是 `apply()` 与 grammar/temperature 的顺序。
  - 能学到什么：对照本章源码摘录，检查自己是否误用了 `apply_staged_writes`、是否把行当成了请求。
  - 前提：会读 Python dataclass 与 torch 张量索引；需要理解 V1 ModelRunner 的大致职责（Ch 18）。

- **[vLLM v0.35.0 — `SamplingParams` 与采样参数](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/sampling_params.py)**
  - 读哪里：`SamplingParams` 字段（约 271-428 行）、`_verify_extra_args()`（约 784-802 行）、`verify()`（约 953-967 行）。
  - 能学到什么：确认 0.35.0 没有 `logits_processors` 字段，理解 `logit_bias`、`allowed_token_ids`、`bad_words` 与 `extra_args` 的边界。
  - 前提：读过 [Ch 21 — 采样与输出处理](./21-sampling-and-output.md) 的 `SamplingParams` 校验小节。

→ [Ch 31 — 源码阅读路线](./31-source-reading-map.md)
