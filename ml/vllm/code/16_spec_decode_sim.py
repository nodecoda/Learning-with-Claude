"""Ch 16 投机解码模拟：接受长度、加速比、拒绝采样与回退边界。

纯 Python / numpy-free，不加载模型、不启动 EngineCore。

模型假设（教学用，不是 GPU 实测）：
- 每个验证步最多提 K 个 draft token，被目标模型一次前向验证。
- 目标模型验证 K+1 行（K 个 draft + 1 个 bonus 位）的代价：
      target_cost(K) = 1 + alpha * K        (alpha 为每多一行的边际成本)
- 草稿模型顺序生成 K 个 token 的代价：
      draft_cost(K)  = beta * K
- 每个 draft token 被接受的概率为 p（独立同分布简化）。
  期望每步产出 token 数 E(K, p) = sum_{i=0..K} p^i（含 1 个 bonus token）。
- 期望加速比 = E(K, p) / (1 + (alpha + beta) * K)

对应源码：
- 调度侧：`scheduled_spec_decode_tokens`（vllm/v1/core/sched/output.py:264）、
  draft slot 预算 `max_num_new_slots_for_drafting`（vllm/config/speculative.py:2081）。
- 验证侧：`RejectionSampler._verify`（vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:263）、
  `rejection_sample`（rejection_sampler_utils.py:1128）。
- 记账侧：`num_accepted / num_rejected` 与 `num_computed_tokens` 回退
  （vllm/v1/core/sched/scheduler.py:2521-2533）。

运行：
  .scratch/vllm-env/bin/python ml/vllm/code/16_spec_decode_sim.py
"""

from __future__ import annotations

import random


# ---------------------------------------------------------------- 解析模型
def expected_tokens_per_step(k: int, p: float) -> float:
    """E[一次验证步产出的 token 数] = 1 + p + p^2 + ... + p^k。"""
    return sum(p**i for i in range(k + 1))


def expected_speedup(k: int, p: float, alpha: float = 0.08, beta: float = 0.10) -> float:
    """K=0 时 E=1、代价=1，加速比恒为 1.0。"""
    return expected_tokens_per_step(k, p) / (1.0 + (alpha + beta) * k)


def expected_accept_prob(target: list[float], draft: list[float]) -> float:
    """从分布 q 采样、按 min(1, p/q) 接受时的总体接受率。

    sum_x q(x) * min(1, p(x)/q(x)) = sum_x min(p(x), q(x)) = 1 - TV(p, q)。
    """
    return sum(min(pi, qi) for pi, qi in zip(target, draft))


def print_speedup_table() -> None:
    print("=" * 78)
    print("A. 解析加速比：speedup(K, p) = E[accepted+bonus] / (1 + (alpha+beta)*K)")
    print("   alpha=0.08（验证每多 1 行 +8% 时间）, beta=0.10（草稿每 token 10% 时间）")
    header = " p\\K |" + "".join(f"{k:>6}" for k in range(9)) + " | best K / speedup"
    print(header)
    print("-" * len(header))
    for p in (0.2, 0.3, 0.5, 0.7, 0.9):
        vals = [expected_speedup(k, p) for k in range(9)]
        best_k = max(range(9), key=lambda k: vals[k])
        row = f"{p:>4.1f} |" + "".join(f"{v:>6.2f}" for v in vals)
        row += f" | K={best_k}, {vals[best_k]:.2f}x"
        print(row)
    print("  注意 p=0.3 时 K=3 已跌破 1.0；低接受率下多提 draft 只会变慢。")
    print()


def print_cost_regimes() -> None:
    print("=" * 78)
    print("B. 收益边界：接受率 p 与草稿成本 beta 共同决定是否值得投机")
    regimes = [
        # (说明, alpha, beta, p)
        ("低并发、小 draft 模型、高接受", 0.08, 0.10, 0.8),
        ("低并发、小 draft 模型、中接受", 0.08, 0.10, 0.5),
        ("高并发（目标前向变 compute-bound）、高接受", 0.50, 0.10, 0.8),
        ("高并发、中接受", 0.50, 0.10, 0.5),
        ("draft 模型较大（beta=0.5）、高接受", 0.08, 0.50, 0.8),
        ("draft 模型较大、中接受", 0.08, 0.50, 0.5),
    ]
    for name, alpha, beta, p in regimes:
        vals = [expected_speedup(k, p, alpha, beta) for k in range(9)]
        best_k = max(range(9), key=lambda k: vals[k])
        gain = vals[best_k]
        verdict = "有收益" if gain > 1.0 else "无收益（<=1.0x）"
        print(f"- {name}: best K={best_k}, speedup={gain:.2f}x -> {verdict}")
        print("    " + " ".join(f"K={k}:{v:.2f}" for k, v in enumerate(vals[:7])))
    print()


# ---------------------------------------------------------------- 拒绝采样
def draw(probs: list[float], rng: random.Random) -> int:
    x = rng.random()
    c = 0.0
    for i, p in enumerate(probs):
        c += p
        if x < c:
            return i
    return len(probs) - 1


def acceptance_prob(target: list[float], draft: list[float], token: int) -> float:
    """min(1, p(token) / q(token))；q(token)==0 时这是未处理的边界（见 E 节）。"""
    ratio = target[token] / draft[token]
    return min(1.0, ratio)


def residual_distribution(target: list[float], draft: list[float]) -> list[float]:
    """拒绝后从 norm(max(0, p - q)) 重采样。"""
    residual = [max(0.0, pi - qi) for pi, qi in zip(target, draft)]
    total = sum(residual)
    if total <= 0.0:
        raise ValueError("residual distribution has zero mass; p and q are identical")
    return [r / total for r in residual]


def draft_verify_step(
    target: list[float],
    draft: list[float],
    k: int,
    rng: random.Random,
    wrong_fallback: bool = False,
) -> tuple[list[int], int, int]:
    """执行一次 draft + verify；返回 (产出 token 列表, 接受数, 实际提议数)。

    wrong_fallback=True 用于演示常见错误：拒绝后直接从 target p 采样，
    而不是从残差分布 norm(max(0, p - q)) 采样。
    """
    fallback = target if wrong_fallback else residual_distribution(target, draft)
    emitted: list[int] = []
    accepted = 0
    proposed = 0
    for _ in range(k):
        proposed += 1
        d = draw(draft, rng)
        q_d = draft[d]
        p_d = target[d]
        # 理论上 q_d > 0（d 来自 q 的采样）；q_d == 0 只在分布损坏时出现。
        accept = rng.random() < min(1.0, p_d / q_d) if q_d > 0 else True
        if accept:
            emitted.append(d)
            accepted += 1
        else:
            emitted.append(draw(fallback, rng))
            return emitted, accepted, proposed
    # 全部 draft 都接受：目标模型再采样一个 bonus token
    emitted.append(draw(target, rng))
    return emitted, accepted, proposed


def tv_distance(empirical: list[float], target: list[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(empirical, target))


def simulate_mc(
    target: list[float],
    draft: list[float],
    k: int,
    steps: int = 80_000,
    seed: int = 0,
    wrong_fallback: bool = False,
) -> tuple[list[float], float, float, float]:
    rng = random.Random(seed)
    counts = [0] * len(target)
    total = 0
    draft_accepted = 0
    draft_proposed = 0
    for _ in range(steps):
        emitted, accepted, proposed = draft_verify_step(
            target, draft, k, rng, wrong_fallback=wrong_fallback
        )
        for tok in emitted:
            counts[tok] += 1
        total += len(emitted)
        draft_accepted += accepted
        draft_proposed += proposed
    empirical = [c / total for c in counts]
    tv = tv_distance(empirical, target)
    accept_rate = draft_accepted / draft_proposed if draft_proposed else 0.0
    mean_len = total / steps
    return empirical, tv, accept_rate, mean_len


def print_rejection_sampling() -> None:
    print("=" * 78)
    print("C. 拒绝采样：输出分布必须等于目标分布（假设检验式模拟）")
    target = [0.50, 0.25, 0.15, 0.07, 0.03]
    draft = [0.20, 0.40, 0.20, 0.10, 0.10]
    k = 3
    print("target p =", target)
    print("draft  q =", draft)
    print(f"理论接受率 sum(min(p,q)) = {expected_accept_prob(target, draft):.4f}"
          f"  (TV(p,q) = {1 - expected_accept_prob(target, draft):.4f})")
    print("残差分布 norm(max(0, p - q)) =", [round(x, 4) for x in residual_distribution(target, draft)])
    print()

    emp_ok, tv_ok, acc_ok, len_ok = simulate_mc(target, draft, k, wrong_fallback=False)
    emp_bad, tv_bad, acc_bad, len_bad = simulate_mc(target, draft, k, wrong_fallback=True)
    print(f"正确回退 norm(max(0,p-q)): 经验分布={[round(x, 4) for x in emp_ok]}")
    print(f"    TV 距离={tv_ok:.4f}, 每次提议接受率={acc_ok:.4f}, 每步平均产出={len_ok:.3f} tokens")
    print(f"错误回退 直接从 p 采样:    经验分布={[round(x, 4) for x in emp_bad]}")
    print(f"    TV 距离={tv_bad:.4f}, 每次提议接受率={acc_bad:.4f}, 每步平均产出={len_bad:.3f} tokens")
    print("    结论：错误回退把分布推向 p 的高概率区，TV 明显变大。")
    print()


# ---------------------------------------------------------------- 回退记账
def print_rollback_accounting() -> None:
    print("=" * 78)
    print("D. 拒绝回退的记账边界：num_accepted / num_rejected / num_computed 回退")
    k = 3
    print(f"K={k}，目标模型每步采样 1 个 token（num_sampled=1），bonus 位总是产出 1 个 token")
    scenarios = [
        ("全部接受", 3, [10, 11, 12, 13]),
        ("接受 2 个后拒绝", 2, [10, 11, 99]),
        ("接受 1 个后拒绝", 1, [10, 88]),
        ("第一个就拒绝", 0, [77]),
    ]
    print(f"{'情形':<14}{'accepted':>9}{'rejected':>9}{'本步产出':>9}{'computed 回退':>14}")
    for name, accepted, emitted in scenarios:
        # scheduler.py:2521-2523:
        # num_accepted = max(len(generated_token_ids) - num_sampled, 0)
        # num_rejected = len(scheduled_spec_decode_tokens) - num_accepted
        num_accepted = max(len(emitted) - 1, 0)
        num_rejected = k - num_accepted
        print(f"{name:<14}{num_accepted:>9}{num_rejected:>9}{len(emitted):>9}{num_rejected:>14}")
    print("  产出模型：accepted 个 draft + 1 个修正/bonus token；")
    print("  rejected 个位置从未进入 KV 账本，scheduler 从 num_computed_tokens 减掉。")
    print()


# ---------------------------------------------------------------- 故意改错
def print_deliberate_error() -> None:
    print("=" * 78)
    print("E. 故意改错：draft / target 词表不对齐或 q(token)=0 的真实报错")
    target = [0.4, 0.3, 0.3]   # vocab=3
    draft = [0.5, 0.5, 0.0]    # 词表大小相同，但 token 2 的概率为 0
    try:
        # 如果草稿模型损坏或词表映射错误，提出了 q=0 的 token，除法会炸。
        acceptance_prob(target, draft, token=2)
    except ZeroDivisionError as exc:
        print(f"  ZeroDivisionError: {exc}")

    # 词表大小不一致时，按目标概率切片会越界
    short_draft = [0.5, 0.5]
    try:
        draft_token = 2
        _ = target[draft_token]
        _ = short_draft[draft_token]
    except IndexError as exc:
        print(f"  IndexError: {exc}")
    print("  修复：q(x)==0 时按数学定义接受概率取 1.0（该 token 不可能来自 q 的采样）；")
    print("        并在加载时校验 target/draft 词表一致"
          "（vllm/config/speculative.py:2063）。")
    print()


def main() -> None:
    print_speedup_table()
    print_cost_regimes()
    print_rejection_sampling()
    print_rollback_accounting()
    print_deliberate_error()
    print("=" * 78)
    print("done")


if __name__ == "__main__":
    main()
