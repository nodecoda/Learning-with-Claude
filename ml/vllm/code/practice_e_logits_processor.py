"""练习 E 参考实现：自定义 LogitsProcessor（禁选 token + 强制输出前缀）。

真实接口（vLLM 0.35.0，V1）：
- `SamplingParams` 没有 `logits_processors` 字段；
- 自定义 processor 在引擎初始化时通过
  `LLM(logits_processors=[TokenRuleLogitsProcessor])` 加载；
- 每个请求的规则通过 `SamplingParams(extra_args={...})` 传入；
- 类必须继承
  `vllm.v1.worker.gpu.sample.logits_processor.interface.LogitsProcessor`。

运行纯演示 + 一次真实 CPU 引擎对照实验（默认会加载 opt-125m）：
  cd /data/Learning-with-Claude
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/practice_e_logits_processor.py

只运行不加载模型的演示：
  .scratch/vllm-env/bin/python ml/vllm/code/practice_e_logits_processor.py --no-engine
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

MODEL_ID = "facebook/opt-125m"
OPT125M_VOCAB_SIZE = 50_272

PROMPT = "Hello, my name is"
PROMPT_TOKEN_IDS = (2, 31414, 6, 127, 766, 16)

# Ch 00/05/17 已核实的贪心基线
BASELINE_TOKEN_IDS = (344, 4, 347, 4, 8, 38, 524, 10)
BASELINE_TEXT = " J.C. and I am a"
BAN_TOKEN_ID = 344  # ' J'
FORCED_PREFIX = (133, 38)  # 'The' + ' I' 的 token id；仅用于验证前缀强制

MAX_BANNED_TOKENS = 8
MAX_PREFIX_TOKENS = 8


@dataclass(frozen=True)
class TokenRule:
    """单个请求的规则：禁选集合 + 必须出现的前缀。"""

    banned_token_ids: tuple[int, ...] = ()
    required_prefix: tuple[int, ...] = ()

    @property
    def active(self) -> bool:
        return bool(self.banned_token_ids or self.required_prefix)


def _coerce_token_ids(
    name: str,
    value: Any,
    *,
    max_len: int,
    vocab_size: int | None,
    dedupe: bool,
) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{name} 必须是整数列表或元组，收到 {type(value).__name__}"
        )
    if len(value) > max_len:
        raise ValueError(f"{name} 最多 {max_len} 个 token，收到 {len(value)} 个")

    out: list[int] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{name}[{index}] 必须是整数，收到 {item!r}")
        if item < 0:
            raise ValueError(f"{name}[{index}] 不能为负数，收到 {item}")
        if vocab_size is not None and item >= vocab_size:
            raise ValueError(
                f"{name}[{index}]={item} 超出词表范围 [0, {vocab_size})"
            )
        out.append(item)

    if dedupe:
        out = list(dict.fromkeys(out))
    return tuple(out)


def rule_from_extra_args(
    extra_args: dict[str, Any] | None,
    *,
    vocab_size: int | None = None,
) -> TokenRule:
    """把 `SamplingParams.extra_args` 解析并校验成 `TokenRule`。

    `extra_args=None` 或没有任何本 processor 的键时返回空规则。未知键忽略，
    这样多个自定义 processor 可以共享同一个 `extra_args` 字典。
    """

    if extra_args is None:
        return TokenRule()
    if not isinstance(extra_args, dict):
        raise ValueError(
            f"extra_args 必须是 dict 或 None，收到 {type(extra_args).__name__}"
        )

    banned = _coerce_token_ids(
        "banned_token_ids",
        extra_args.get("banned_token_ids"),
        max_len=MAX_BANNED_TOKENS,
        vocab_size=vocab_size,
        dedupe=True,
    )
    prefix = _coerce_token_ids(
        "required_prefix",
        extra_args.get("required_prefix"),
        max_len=MAX_PREFIX_TOKENS,
        vocab_size=vocab_size,
        dedupe=False,
    )

    overlap = sorted(set(banned) & set(prefix))
    if overlap:
        raise ValueError(
            "banned_token_ids 与 required_prefix 冲突，无法同时禁选并强制这些 token："
            f"{overlap}"
        )
    return TokenRule(banned_token_ids=banned, required_prefix=prefix)


def required_token_at(prefix: Sequence[int], output_pos: int) -> int | None:
    """返回输出位置 `output_pos` 被强制要求的 token；超出前缀后返回 None。"""

    if output_pos < 0 or output_pos >= len(prefix):
        return None
    return int(prefix[output_pos])


def mask_logits_row(
    logits_row: torch.Tensor,
    *,
    banned_token_ids: Sequence[int] = (),
    required_token: int | None = None,
) -> torch.Tensor:
    """对单行 logits 施加禁选与「只允许一个 token」的纯函数版本。

    关键语义：
    - 被禁 token 置为 `-inf`；
    - 强制 token 时，其余全部置为 `-inf`，但**保留该 token 原来的 logit**，
      因此不会把已经由 grammar 置为 `-inf` 的 token 重新“救活”；
    - 如果整行都变成 `-inf`，抛 `ValueError`，避免把 NaN 带进 softmax。
    """

    if logits_row.ndim != 1:
        raise ValueError(f"logits_row 必须是一维，收到 shape={tuple(logits_row.shape)}")
    vocab_size = logits_row.numel()
    if vocab_size == 0:
        raise ValueError("logits_row 不能为空")

    for token_id in banned_token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(f"banned token id 必须是整数，收到 {token_id!r}")
        if not 0 <= token_id < vocab_size:
            raise ValueError(f"banned token id {token_id} 超出词表 [0, {vocab_size})")

    out = logits_row.clone()
    for token_id in banned_token_ids:
        out[token_id] = float("-inf")

    if required_token is not None:
        if isinstance(required_token, bool) or not isinstance(required_token, int):
            raise ValueError(f"required_token 必须是整数，收到 {required_token!r}")
        if not 0 <= required_token < vocab_size:
            raise ValueError(
                f"required_token={required_token} 超出词表 [0, {vocab_size})"
            )
        # 先取原值再整行填充，避免重新激活 grammar 已屏蔽的 token。
        allowed_logit = out[required_token].clone()
        out.fill_(float("-inf"))
        out[required_token] = allowed_logit

    if torch.isneginf(out).all():
        raise ValueError(
            "all tokens in a row are masked; leave at least one unmasked"
        )
    return out


class TokenRuleLogitsProcessor(LogitsProcessor):
    """vLLM 0.35.0 V2 自定义 processor：每请求禁选 token 与强制前缀。

    接口要点：
    - `validate_params` 在请求准入时运行，只拿到 `SamplingParams`；
    - `add_request` 为请求槽位初始化状态，槽位会复用，所以必须完整重置；
    - `apply_staged_writes` 把 host 侧状态复制到 device；
    - `apply` 一次处理整个 batch 的 logits 行，必须用
      `ctx.expanded_idx_mapping` 把“行”映射回请求槽位。
    """

    def __init__(
        self, vllm_config: Any, req_states: LogitsProcRequestState
    ) -> None:
        self.req_states = req_states
        self.vocab_size = int(req_states.vocab_size)
        max_num_reqs = int(req_states.max_num_reqs)
        device = req_states.device

        self.banned_ids_host = torch.zeros(
            (max_num_reqs, MAX_BANNED_TOKENS), dtype=torch.long
        )
        self.banned_mask_host = torch.zeros(
            (max_num_reqs, MAX_BANNED_TOKENS), dtype=torch.bool
        )
        self.prefix_ids_host = torch.zeros(
            (max_num_reqs, MAX_PREFIX_TOKENS), dtype=torch.long
        )
        self.prefix_len_host = torch.zeros((max_num_reqs,), dtype=torch.long)

        self.banned_ids_dev = torch.zeros(
            (max_num_reqs, MAX_BANNED_TOKENS), dtype=torch.long, device=device
        )
        self.banned_mask_dev = torch.zeros(
            (max_num_reqs, MAX_BANNED_TOKENS), dtype=torch.bool, device=device
        )
        self.prefix_ids_dev = torch.zeros(
            (max_num_reqs, MAX_PREFIX_TOKENS), dtype=torch.long, device=device
        )
        self.prefix_len_dev = torch.zeros((max_num_reqs,), dtype=torch.long, device=device)

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        """在请求准入阶段校验参数。

        注意：0.35.0 的 `validate_params` 只接收 `SamplingParams`，拿不到
        `model_config`。本练习固定 `facebook/opt-125m`，所以用其词表大小
        50,272 做上界校验；若要跨模型复用，应只做结构校验，并把词表上界
        留到 `add_request()` 里用运行时 `vocab_size` 检查。
        """

        rule_from_extra_args(
            sampling_params.extra_args, vocab_size=OPT125M_VOCAB_SIZE
        )

    def _clear_slot(self, req_idx: int) -> None:
        self.banned_ids_host[req_idx].zero_()
        self.banned_mask_host[req_idx].zero_()
        self.prefix_ids_host[req_idx].zero_()
        self.prefix_len_host[req_idx] = 0

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self._clear_slot(req_idx)
        rule = rule_from_extra_args(
            sampling_params.extra_args, vocab_size=self.vocab_size
        )

        if rule.banned_token_ids:
            count = len(rule.banned_token_ids)
            self.banned_ids_host[req_idx, :count] = torch.tensor(
                rule.banned_token_ids, dtype=torch.long
            )
            self.banned_mask_host[req_idx, :count] = True

        if rule.required_prefix:
            count = len(rule.required_prefix)
            self.prefix_ids_host[req_idx, :count] = torch.tensor(
                rule.required_prefix, dtype=torch.long
            )
            self.prefix_len_host[req_idx] = count

        return rule.active

    def apply_staged_writes(self) -> None:
        # 槽位状态每次请求接入时都会被完整改写，直接同步即可。
        self.banned_ids_dev.copy_(self.banned_ids_host, non_blocking=True)
        self.banned_mask_dev.copy_(self.banned_mask_host, non_blocking=True)
        self.prefix_ids_dev.copy_(self.prefix_ids_host, non_blocking=True)
        self.prefix_len_dev.copy_(self.prefix_len_host, non_blocking=True)

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if logits.numel() == 0:
            return logits

        req_idx = ctx.expanded_idx_mapping.to(dtype=torch.long)
        # UvaBackedTensor.gpu 会随 apply_staged_writes 更新，因此每次读取。
        prompt_len = self.req_states.prompt_len.gpu[req_idx].to(dtype=torch.long)
        output_pos = ctx.pos.to(dtype=torch.long) - prompt_len + 1

        prefix_len = self.prefix_len_dev[req_idx]
        force = (prefix_len > 0) & (output_pos >= 0) & (output_pos < prefix_len)

        banned_mask = self.banned_mask_dev[req_idx]
        banned_ids = self.banned_ids_dev[req_idx]
        has_banned = banned_mask.any(dim=1)
        touched = force | has_banned

        if not bool(touched.any().item()):
            return logits

        if bool(force.any().item()):
            force_rows = torch.nonzero(force, as_tuple=False).squeeze(1)
            force_req = req_idx.index_select(0, force_rows)
            force_pos = output_pos.index_select(0, force_rows)
            targets = self.prefix_ids_dev[force_req, force_pos]

            # 保留目标 token 原来的 logit；若 grammar 已将其置为 -inf，
            # 这里保持 -inf，而不是“救活”它。
            allowed_logits = logits[force_rows, targets].clone()
            logits[force_rows] = float("-inf")
            logits[force_rows, targets] = allowed_logits

        if bool(has_banned.any().item()):
            row_ids = (
                torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
                .unsqueeze(1)
                .expand_as(banned_mask)
            )
            rows_to_mask = row_ids[banned_mask]
            cols_to_mask = banned_ids[banned_mask]
            logits[rows_to_mask, cols_to_mask] = float("-inf")

        touched_rows = logits[touched]
        if bool(torch.isneginf(touched_rows.max(dim=-1).values).any().item()):
            raise ValueError(
                "all tokens in a row are masked; leave at least one unmasked"
            )
        return logits


def _demo_pure_functions() -> None:
    print("=" * 78)
    print("A. 纯函数：规则解析与单行 logits 掩码")
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -0.5, -1.0], dtype=torch.float32)

    masked_ban = mask_logits_row(logits, banned_token_ids=(0, 2))
    probs_ban = torch.softmax(masked_ban, dim=-1)
    print("baseline argmax:", int(logits.argmax()))
    print("banned {0, 2} -> argmax:", int(masked_ban.argmax()))
    print("banned probs:", [float(probs_ban[i]) for i in (0, 2)])

    masked_prefix = mask_logits_row(logits, required_token=4)
    print("forced token 4 -> argmax:", int(masked_prefix.argmax()))
    print("forced row logits:", masked_prefix.tolist())

    for extra_args in (
        {"banned_token_ids": [344], "required_prefix": [344]},
        {"banned_token_ids": [OPT125M_VOCAB_SIZE]},
    ):
        try:
            rule_from_extra_args(extra_args, vocab_size=OPT125M_VOCAB_SIZE)
        except ValueError as exc:
            print(f"ValueError: {exc}")
    print()


@dataclass(frozen=True)
class EngineSmokeResult:
    baseline_ids: tuple[int, ...]
    banned_ids: tuple[int, ...]
    prefix_ids: tuple[int, ...]
    baseline_text: str
    banned_text: str
    prefix_text: str
    baseline_finish_reason: str | None
    banned_finish_reason: str | None
    prefix_finish_reason: str | None


def run_engine_smoke() -> EngineSmokeResult:
    """在一次引擎启动内跑完基线、禁选、强制前缀三组对照。"""

    from vllm import LLM

    print("=" * 78)
    print("B. 真实 vLLM 0.35.0 CPU 引擎：一次加载，三组贪心对照")

    t0 = time.time()
    llm = LLM(
        model=MODEL_ID,
        logits_processors=[TokenRuleLogitsProcessor],
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
    )
    load_seconds = time.time() - t0

    common = dict(temperature=0.0, max_tokens=8, ignore_eos=True)
    sampling_params = [
        SamplingParams(**common),
        SamplingParams(**common, extra_args={"banned_token_ids": [BAN_TOKEN_ID]}),
        SamplingParams(
            **common,
            extra_args={
                "banned_token_ids": [BAN_TOKEN_ID],
                "required_prefix": list(FORCED_PREFIX),
            },
        ),
    ]

    outputs = llm.generate([PROMPT, PROMPT, PROMPT], sampling_params)
    results: list[tuple[tuple[int, ...], str, str | None]] = []
    for output in outputs:
        completion = output.outputs[0]
        results.append(
            (
                tuple(int(x) for x in completion.token_ids),
                completion.text,
                completion.finish_reason,
            )
        )

    baseline_ids, baseline_text, baseline_finish = results[0]
    banned_ids, banned_text, banned_finish = results[1]
    prefix_ids, prefix_text, prefix_finish = results[2]

    baseline_ok = baseline_ids and baseline_ids[0] == BAN_TOKEN_ID
    banned_ok = BAN_TOKEN_ID not in banned_ids
    prefix_ok = prefix_ids[: len(FORCED_PREFIX)] == FORCED_PREFIX

    print(f"load_seconds={load_seconds:.2f} (共享机器，仅作单次运行记录)")
    print("baseline       ids:", list(baseline_ids), "text:", repr(baseline_text))
    print("ban 344        ids:", list(banned_ids), "text:", repr(banned_text))
    print("forced [133,38] ids:", list(prefix_ids), "text:", repr(prefix_text))
    print(
        "checks:",
        f"baseline_first_is_344={bool(baseline_ok)},",
        f"ban_removed_344={banned_ok},",
        f"prefix_forced={prefix_ok}",
    )
    print(f"total_seconds={time.time() - t0:.2f}")
    print()

    if not (baseline_ok and banned_ok and prefix_ok):
        raise AssertionError(
            f"engine smoke checks failed: baseline_ok={baseline_ok}, "
            f"banned_ok={banned_ok}, prefix_ok={prefix_ok}"
        )

    return EngineSmokeResult(
        baseline_ids=baseline_ids,
        banned_ids=banned_ids,
        prefix_ids=prefix_ids,
        baseline_text=baseline_text,
        banned_text=banned_text,
        prefix_text=prefix_text,
        baseline_finish_reason=baseline_finish,
        banned_finish_reason=banned_finish,
        prefix_finish_reason=prefix_finish,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-engine",
        action="store_true",
        help="只运行纯函数演示，不加载 opt-125m CPU 引擎",
    )
    args = parser.parse_args()

    _demo_pure_functions()
    if not args.no_engine:
        run_engine_smoke()
    print("done")


if __name__ == "__main__":
    main()
