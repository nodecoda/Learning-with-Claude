"""Ch 17 演示：词表禁选（logits processor / grammar bitmask）与边界。

默认只跑纯 torch 部分，不加载模型、不启动 EngineCore：
  .scratch/vllm-env/bin/python ml/vllm/code/17_logits_processor_demo.py

额外加 --engine 时，会用真实 vLLM 引擎（facebook/opt-125m, CPU）验证
0.35.0 的 custom logits processor 接口（单实例、一次生成、跑完即退）：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/17_logits_processor_demo.py --engine

重要（vLLM 0.35.0 实测事实）：
- `SamplingParams` 没有 `logits_processors` 字段；0.35.0 的自定义 processor
  通过 `LLM(logits_processors=[...])` / `--logits-processors` 在引擎级注册，
  每请求参数经 `SamplingParams.extra_args` 传入。
- 内置的 `logit_bias` / `allowed_token_ids` / `bad_words` 在 CPU 与 GPU 都可用，
  通过 `SamplingParams` 字段配置。
"""

from __future__ import annotations

import argparse

import torch

# 仅用于 --engine 模式；纯 torch 部分不依赖 vLLM 初始化。
try:
    from vllm.v1.worker.gpu.sample.logits_processor import (
        LogitsContext,
        LogitsProcessor,
        LogitsProcRequestState,
    )
except Exception:  # pragma: no cover - 环境缺 vllm 时纯 torch 部分仍可跑
    LogitsContext = object  # type: ignore[assignment,misc]
    LogitsProcRequestState = object  # type: ignore[assignment,misc]
    LogitsProcessor = object  # type: ignore[assignment,misc]


VOCAB = 8


# ---------------------------------------------------------------- 自定义 processor
class BanTokenLogitsProcessor(LogitsProcessor):
    """每请求禁选一个 token；参数来自 `SamplingParams.extra_args["ban_token"]`。

    接口与 `vllm/v1/worker/gpu/sample/logits_processor/interface.py:92-170` 一致：
    - `add_request(req_idx, sampling_params) -> bool`：为进入批的请求初始化槽位状态；
    - `apply_staged_writes()`：把 host 侧暂存的槽位状态刷到 device；
    - `apply(logits, ctx)`：按行的 request slot 映射修改 logits；
    - `validate_params(sampling_params)`：在请求准入时校验自定义参数。
    """

    def __init__(self, vllm_config, req_states: LogitsProcRequestState) -> None:
        max_reqs = req_states.max_num_reqs
        self.ban_host = torch.full((max_reqs,), -1, dtype=torch.int64)
        self.ban_dev = torch.full(
            (max_reqs,), -1, dtype=torch.int64, device=req_states.device
        )

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        ban = (sampling_params.extra_args or {}).get("ban_token")
        if ban is not None and not (0 <= int(ban) < 50272):
            raise ValueError(f"ban_token out of range: {ban}")

    def add_request(self, req_idx: int, sampling_params) -> bool:
        ban = (sampling_params.extra_args or {}).get("ban_token")
        self.ban_host[req_idx] = int(ban) if ban is not None else -1
        # 槽位会被复用，所以禁用时必须写回 -1，返回是否启用本 processor。
        return ban is not None

    def apply_staged_writes(self) -> None:
        self.ban_dev.copy_(self.ban_host, non_blocking=True)

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        # 一行 logits 不一定对应一个请求：投机解码时同一请求有多行。
        cols = self.ban_dev[ctx.expanded_idx_mapping.long()]
        rows = torch.nonzero(cols >= 0).squeeze(1)
        if rows.numel() == 0:
            return logits
        logits[rows, cols[rows]] = float("-inf")
        return logits


# ---------------------------------------------------------------- 纯 torch 工具
def ban_logits(logits: torch.Tensor, ban_by_row: dict[int, list[int]]) -> torch.Tensor:
    out = logits.clone()
    for row, ids in ban_by_row.items():
        out[row, torch.tensor(ids, dtype=torch.long)] = float("-inf")
    return out


def safe_ban_logits(
    logits: torch.Tensor, ban_by_row: dict[int, list[int]]
) -> torch.Tensor:
    """带守卫的禁选：任一行被全部置 -inf 时直接拒绝，避免 softmax 产出 NaN。"""
    out = ban_logits(logits, ban_by_row)
    if torch.isneginf(out).all(dim=-1).any():
        raise ValueError("all tokens in a row are masked; leave at least one unmasked")
    return out


def pack_allowed(allowed: list[bool]) -> torch.Tensor:
    """把每行允许的 token 位打包成 int32 bitmask（每 32 个 token 一个 word）。"""
    vocab = len(allowed)
    num_words = (vocab + 31) // 32
    words = [0] * num_words
    for token_id, ok in enumerate(allowed):
        if ok:
            words[token_id // 32] |= 1 << (token_id % 32)
    # 用 int64 承载无符号位模式，再截断成 int32（保留低 32 位）。
    return torch.tensor([words], dtype=torch.int64).to(torch.int32)


def unpack_bitmask(bitmask: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """与 vllm/v1/worker/cpu/structured_outputs.py:42-58 相同的位解包逻辑。"""
    token_ids = torch.arange(vocab_size, dtype=torch.int64)
    words = bitmask[:, token_ids // 32]
    return ((words >> (token_ids % 32)) & 1).bool()


def apply_grammar_bitmask(
    logits: torch.Tensor, bitmask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    allowed = unpack_bitmask(bitmask, logits.shape[-1])
    out = logits.clone()
    out.masked_fill_(~allowed, float("-inf"))
    return out, allowed


def base_logits() -> torch.Tensor:
    return torch.tensor(
        [
            [2.00, 1.50, 3.00, -0.50, 0.25, 2.50, -1.00, 0.00],
            [0.10, 2.00, 1.20, 3.00, -0.30, 0.50, 1.00, 2.20],
        ],
        dtype=torch.float32,
    )


# ---------------------------------------------------------------- 演示段落
def demo_ban_list() -> None:
    print("=" * 78)
    print("A. 自定义 logits processor：按 ban 列表把指定 token 置为 -inf")
    logits = base_logits()
    ban_by_row = {0: [2, 5, 7], 1: [1, 3, 4, 6]}
    masked = ban_logits(logits, ban_by_row)
    probs_before = torch.softmax(logits, dim=-1)
    probs_after = torch.softmax(masked, dim=-1)

    torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)
    print("raw logits:\n", logits)
    print("masked logits:\n", masked)
    print("argmax before:", logits.argmax(dim=-1).tolist())
    print("argmax after :", masked.argmax(dim=-1).tolist())
    print("probs before row0:", probs_before[0].tolist())
    print("probs after  row0:", probs_after[0].tolist())
    print("banned probs are exactly 0:",
          [probs_after[r, ids].tolist() for r, ids in ban_by_row.items()])
    print()


def demo_grammar_bitmask() -> None:
    print("=" * 78)
    print("B. grammar bitmask：32 位打包词表 -> 解包 -> -inf（对应 CPUStructuredOutputsWorker）")
    logits = base_logits()
    allowed_rows = [
        [True, True, False, True, True, False, True, False],   # 允许 {0,1,3,4,6}
        [True, False, True, False, False, True, False, True],  # 允许 {0,2,5,7}
    ]
    bitmask = torch.cat([pack_allowed(row) for row in allowed_rows], dim=0)
    print("packed int32 bitmask (hex):",
          [[f"0x{int(w) & 0xFFFFFFFF:08X}" for w in row] for row in bitmask.tolist()])
    unpacked = unpack_bitmask(bitmask, VOCAB)
    print("unpacked allowed:\n", unpacked.int())
    masked, _ = apply_grammar_bitmask(logits, bitmask)
    ban_equiv = {0: [2, 5, 7], 1: [1, 3, 4, 6]}
    expected = ban_logits(logits, ban_equiv)
    print("bitmask-masked logits:\n", masked)
    print("bitmask 与 ban 列表等价:", torch.equal(masked, expected))
    print()


def demo_sampling() -> None:
    print("=" * 78)
    print("C. 采样验证：被禁 token 永远不会被抽到")
    logits = base_logits()
    masked = ban_logits(logits, {0: [2, 5, 7], 1: [1, 3, 4, 6]})
    probs = torch.softmax(masked, dim=-1)
    torch.manual_seed(0)
    samples = torch.multinomial(probs[0], num_samples=4000, replacement=True)
    counts = torch.bincount(samples, minlength=VOCAB).tolist()
    print("row0 4000 次采样计数:", dict(enumerate(counts)))
    print("banned {2,5,7} 的计数:", {i: counts[i] for i in (2, 5, 7)})
    print()


def demo_all_banned_error() -> None:
    print("=" * 78)
    print("D. 边界/失败：把整行 token 全禁掉，softmax 与 multinomial 的真实报错")
    all_banned = torch.full((1, VOCAB), float("-inf"))
    probs = torch.softmax(all_banned, dim=-1)
    print("softmax(all -inf):", probs)
    try:
        torch.multinomial(probs, num_samples=1)
    except RuntimeError as exc:
        print(f"RuntimeError: {exc}")

    # vLLM 的自保留逻辑只覆盖内置 stop-token 掩码（CPU logits_processors.py:
    # 117-120, 190-207 的 restore_when_all_masked）；自定义 processor 必须自己保证
    # 至少留一个可选 token，否则会走到上面的 NaN。
    try:
        safe_ban_logits(logits=base_logits(), ban_by_row={0: list(range(VOCAB))})
    except ValueError as exc:
        print(f"ValueError: {exc}")
    print()


def demo_structured_params_errors() -> None:
    print("=" * 78)
    print("E. StructuredOutputsParams 的互斥校验（真实 VLLMValidationError）")
    from vllm.sampling_params import StructuredOutputsParams

    for kwargs in ({}, {"choice": ["yes", "no"], "regex": "y.*"}):
        try:
            StructuredOutputsParams(**kwargs)
        except Exception as exc:
            msg = str(exc)
            if len(msg) > 120:
                msg = msg[:117] + "..."
            print(f"{type(exc).__name__}: {msg}")
    print()


def run_engine_demo() -> None:
    print("=" * 78)
    print("F. 真实 vLLM 引擎：LLM(logits_processors=[BanTokenLogitsProcessor])")
    import time

    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,  # CPU 后端：保留 40% host RAM 给 worker
        logits_processors=[BanTokenLogitsProcessor],
    )
    load_s = time.time() - t0

    # 只做一次生成：禁掉 greedy 首选 token 344（" J"，Ch 00 输出 ' J.C. and I am a'）。
    params = SamplingParams(
        temperature=0.0,
        max_tokens=8,
        extra_args={"ban_token": 344},
    )
    outputs = llm.generate(["Hello, my name is"], params)
    out = outputs[0]
    print(f"load_seconds={load_s:.2f}")
    print("ban_token=344")
    print("output_token_ids:", out.outputs[0].token_ids)
    print("text:", repr(out.outputs[0].text))
    print(f"total_seconds={time.time() - t0:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", action="store_true",
                        help="额外加载 opt-125m 引擎验证 custom logits processor")
    args = parser.parse_args()

    demo_ban_list()
    demo_grammar_bitmask()
    demo_sampling()
    demo_all_banned_error()
    demo_structured_params_errors()
    if args.engine:
        run_engine_demo()
    print("=" * 78)
    print("done")


if __name__ == "__main__":
    main()
