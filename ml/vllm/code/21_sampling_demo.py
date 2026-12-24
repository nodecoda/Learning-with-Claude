"""Ch 21: 纯 torch 采样器对比 demo（不启动 vLLM 引擎）。

覆盖：
- greedy / temperature / min_p / top_k / top_p
- per-request seed、独立于 batch 顺序的采样
- Gumbel-max 与 multinomial 分布对拍
- 增量 UTF-8 解码与 stop string 缓冲直觉
- 真实参数校验错误与全零概率错误

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/21_sampling_demo.py
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass

import torch

torch.set_printoptions(precision=4, sci_mode=False)

TOKENS = ["A", "B", "C", "D", "E", "F"]
SAMPLE_LOGITS = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -1.0], dtype=torch.float32)


@dataclass(frozen=True)
class Params:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0


def softmax(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


def apply_min_p(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    """与 vLLM GPU min_p kernel 同语义：max_logit + log(min_p) 以下置 -inf。"""
    if min_p == 0.0:
        return logits
    threshold = logits.max() + torch.log(torch.tensor(min_p, dtype=logits.dtype))
    return logits.masked_fill(logits < threshold, float("-inf"))


def apply_top_k_top_p(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """近似 vLLM apply_top_k_top_p_pytorch 的排序/阈值逻辑（一维 logits）。"""
    out = logits.clone()
    vocab_size = out.numel()
    k = vocab_size if top_k <= 0 or top_k >= vocab_size else top_k

    if k < vocab_size:
        values, indices = out.sort(descending=False)
        threshold = values[vocab_size - k]
        values = values.masked_fill(values < threshold, float("-inf"))
        out = torch.empty_like(values).scatter_(0, indices, values)

    if top_p < 1.0:
        values, indices = out.sort(descending=False)
        probs = softmax(values)
        cumulative = probs.cumsum(dim=0)
        # 保留累计概率首次超过 1-p 的 token 及其右侧；最后一项强制保留。
        mask = cumulative <= (1.0 - top_p)
        mask[-1] = False
        values = values.masked_fill(mask, float("-inf"))
        out = torch.empty_like(values).scatter_(0, indices, values)

    return out


def process_logits(logits: torch.Tensor, params: Params) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (是否能采样用的 processed logits, probs)；greedy 时 probs 为 one-hot。

    顺序对齐 Sampler.apply_sampling_params：
    processor/penalty（本 demo 略）→ temperature → min_p → top_k/top_p。
    """
    if params.temperature < 1e-5:
        token = int(torch.argmax(logits))
        one_hot = torch.zeros_like(logits)
        one_hot[token] = 1.0
        return logits, one_hot

    processed = logits / params.temperature
    processed = apply_min_p(processed, params.min_p)
    processed = apply_top_k_top_p(processed, params.top_k, params.top_p)
    return processed, softmax(processed)


def format_probs(probs: torch.Tensor) -> str:
    return " ".join(f"{tok}:{p:.4f}" for tok, p in zip(TOKENS, probs.tolist()))


def categorical_counts(probs: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    draws = torch.multinomial(probs, num_samples=n, replacement=True, generator=gen)
    return torch.bincount(draws, minlength=probs.numel())


def gumbel_counts(logits: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # 与 gumbel_noised_argmax 同一数学技巧：u~Uniform(0,1)，G=-log(-log(u))，
    # argmax_i(logit_i + G_i) 精确服从 softmax(logits)。
    u = torch.rand((n, logits.numel()), generator=gen).clamp_min(1e-7).clamp_max(1 - 1e-7)
    gumbel = -torch.log(-torch.log(u))
    draws = torch.argmax(logits.unsqueeze(0) + gumbel, dim=-1)
    return torch.bincount(draws, minlength=logits.numel())


def sample_one(logits: torch.Tensor, params: Params, seed: int, pos: int) -> int:
    """按请求 seed + token position 建独立 generator，模拟 batch 无关的随机流。"""
    _, probs = process_logits(logits, params)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1_000_003 * pos)
    return int(torch.multinomial(probs, num_samples=1, generator=gen))


def sample_batch_independent(
    batch: list[torch.Tensor], params: Params, seeds: list[int], pos: int
) -> list[int]:
    return [sample_one(row, params, seed, pos) for row, seed in zip(batch, seeds)]


@dataclass
class StopStream:
    stop: str

    def __post_init__(self) -> None:
        self.buffer = ""
        self.emitted = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped:
            return ""
        self.buffer += text
        hit = self.buffer.find(self.stop)
        if hit != -1:
            delta = self.buffer[:hit]
            self.emitted += delta
            self.buffer = ""
            self.stopped = True
            return delta

        holdback = len(self.stop) - 1
        if len(self.buffer) > holdback:
            cut = len(self.buffer) - holdback
            delta = self.buffer[:cut]
            self.buffer = self.buffer[cut:]
            self.emitted += delta
            return delta
        return ""


def demo_distributions() -> None:
    print("== base probabilities ==")
    base_probs = softmax(SAMPLE_LOGITS)
    print(f"logits={SAMPLE_LOGITS.tolist()}")
    print(f"temp=1.0: {format_probs(base_probs)}")

    print("\n== temperature ==")
    for temp in (0.0, 0.5, 1.0, 2.0):
        _, probs = process_logits(SAMPLE_LOGITS, Params(temperature=temp))
        print(f"temp={temp:<3}: {format_probs(probs)}")

    print("\n== filters (temperature=1.0) ==")
    cases = {
        "top_k=2": Params(top_k=2),
        "top_p=0.75": Params(top_p=0.75),
        "min_p=0.20": Params(min_p=0.20),
        "top_k=3+top_p=0.8+min_p=0.05": Params(top_k=3, top_p=0.8, min_p=0.05),
        "temp=2.0+top_p=0.75": Params(temperature=2.0, top_p=0.75),
    }
    for name, params in cases.items():
        processed, probs = process_logits(SAMPLE_LOGITS, params)
        kept = [TOKENS[i] for i, v in enumerate(processed) if torch.isfinite(v)]
        print(f"{name:<34} kept={kept} probs={format_probs(probs)}")


def demo_sampling_and_seed() -> None:
    print("\n== seeded sampling, n=20000 ==")
    params = Params(temperature=1.0)
    _, probs = process_logits(SAMPLE_LOGITS, params)
    base_probs = softmax(SAMPLE_LOGITS)
    counts_a = categorical_counts(probs, 20_000, seed=7)
    counts_b = categorical_counts(probs, 20_000, seed=7)
    counts_other = categorical_counts(probs, 20_000, seed=8)
    print(f"seed=7 counts      = {counts_a.tolist()}")
    print(f"seed=7 repeat equal= {torch.equal(counts_a, counts_b)}")
    print(f"seed=8 counts      = {counts_other.tolist()}")
    print(f"expected approx    = {(probs * 20_000).round().long().tolist()}")

    print("\n== greedy determinism ==")
    _, greedy_probs = process_logits(SAMPLE_LOGITS, Params(temperature=0.0, top_p=0.2, top_k=1))
    print(
        f"greedy token={TOKENS[int(torch.argmax(greedy_probs))]} "
        f"probs={format_probs(greedy_probs)} "
        "（temperature=0 时 top_p/top_k/min_p 不改变结果）"
    )

    print("\n== per-request seed is batch-order invariant (simulation) ==")
    batch = [SAMPLE_LOGITS, SAMPLE_LOGITS * 0.5, torch.tensor([0.1, 0.2, 3.0, -1.0, 0.0, 1.0])]
    seeds = [11, 22, 33]
    params = Params(temperature=1.0, top_k=4)
    forward = sample_batch_independent(batch, params, seeds, pos=5)
    reversed_out = sample_batch_independent(list(reversed(batch)), params, list(reversed(seeds)), pos=5)
    print(f"forward tokens={forward} reversed-back tokens={list(reversed(reversed_out))} equal={forward == list(reversed(reversed_out))}")

    print("\n== Gumbel-max vs multinomial (temp=1.0) ==")
    g_counts = gumbel_counts(SAMPLE_LOGITS, 20_000, seed=123)
    m_counts = categorical_counts(base_probs, 20_000, seed=123)
    max_diff = (g_counts - m_counts).abs().max().item()
    print(f"gumbel counts     = {g_counts.tolist()}")
    print(f"multinomial counts= {m_counts.tolist()}")
    print(f"max_abs_count_diff= {max_diff} (finite-sample Monte Carlo noise, not exact bit equality)")


def demo_output_boundaries() -> None:
    print("\n== incremental UTF-8 boundary ==")
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    raw = "中".encode("utf-8")
    outputs = [decoder.decode(bytes([b]), final=False) for b in raw]
    tail = decoder.decode(b"", final=True)
    print(f"bytes={list(raw)} incremental_outputs={outputs} final={tail!r}")

    print("\n== stop-string holdback ==")
    stream = StopStream(stop="STOP")
    chunks = ["hello wor", "ldSTOPtail"]
    emitted = [stream.feed("hello wor"), stream.feed("ldSTOPtail")]
    print(f"chunks={chunks} emitted={emitted} stopped={stream.stopped} full={stream.emitted!r}")


def demo_failures() -> None:
    print("\n== failure: vLLM SamplingParams validation ==")
    from vllm.sampling_params import SamplingParams

    for kwargs in (
        {"temperature": 2.5},
        {"top_p": 0.0},
        {"top_k": -2},
        {"max_tokens": 0},
        {"min_tokens": 5, "max_tokens": 2},
    ):
        try:
            SamplingParams(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 真实异常类型有意打印
            print(f"{kwargs} -> {type(exc).__name__}: {exc}")

    print("\n== failure: all-zero categorical distribution ==")
    try:
        torch.multinomial(torch.zeros(3), num_samples=1)
    except Exception as exc:  # noqa: BLE001
        print(f"all-zero probs -> {type(exc).__name__}: {exc}")


def main() -> None:
    print(f"torch={torch.__version__} python={__import__('sys').version.split()[0]}")
    demo_distributions()
    demo_sampling_and_seed()
    demo_output_boundaries()
    demo_failures()


if __name__ == "__main__":
    main()
