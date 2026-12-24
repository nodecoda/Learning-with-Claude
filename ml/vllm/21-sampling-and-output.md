# Ch 21 — 采样与输出处理：从 logits 到可流式返回的文本

> **目标**：把模型前向输出的 logits 到用户看到的文本这一段完整串起来：`SamplingParams` 如何校验参数、温度/top-k/top-p/min-p/penalty 如何按固定顺序加工 logits、V1 为什么用 Gumbel-max 采样、`seed` 与 batch 顺序的关系、增量 detokenizer 如何处理 UTF-8/汉字边界与 stop 字符串、`FinishReason`/`RequestState`/`OutputProcessor` 如何把 token 流变成 `RequestOutput`，以及 V1 的 `logprobs_mode` 语义。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64 CPU 后端（`vllm 0.35.0+cpu`、`torch 2.14.0+cpu`，Python 3.14.4）。本章实测来自 `ml/vllm/code/21_sampling_demo.py`，纯 torch 运行，没有启动 vLLM 引擎。GPU 上的 fused sampler、Triton `gumbel_sample`、speculative decoding 路径标 `guided`，依据源码与官方文档说明，不伪造 GPU 输出。

> 如果对自回归推理的「前向 → logits → 采样 → 追加 token」循环不熟，先回看 [Ch 01 — 从 Transformer 到自回归推理](./01-inference-basics.md)；对 `SamplingParams` 在最小生成脚本中的用法不熟，回看 [Ch 05 — 跑通第一条生成链路](./05-first-generation.md) 的 `LLM.generate` 小节；对调度器如何把采样结果写回请求不熟，回看 [Ch 13 — V1 Scheduler 源码精读](./13-v1-scheduler-source.md) 与 [Ch 18 — ModelRunner 与输入张量](./18-model-runner-inputs.md)。

## 为什么需要这个？

模型前向只做一件事：给定当前 token 序列，输出词表大小的 logits。用户拿到的却不止是一个 argmax token，而是一段带状态、可中断、可流式返回的文本。中间隔着一整条流水线：

- 同一个模型，用 greedy 采样输出确定、可复现的结果；用 temperature/top-p 采样输出多样化的结果。
- 同一批里的不同请求，可以各自有温度、stop 字符串、seed 和最大长度；A 请求命中 stop 时，B 请求还要继续生成。
- 一个汉字由 3 个 UTF-8 字节组成，BPE tokenizer 可能把它的字节拆成多个 token；如果每来一个 token 就独立解码，流式输出会冒出替换字符或乱码。
- stop 字符串可能跨 token 边界，例如 `"STOP"` 的前两个字符在上一块文本末尾，后两个字符在下一块开头。系统既不能提前吐掉可能与 stop 匹配的前缀，也不能在命中后把 stop 字符串后面的内容吐给用户。
- `logprobs` 是给 OpenAI 兼容接口、评估和调试用的字段；它到底是采样前还是采样后的概率，是 V1 明确改过的语义。

这条链路还承担一个工程职责：**错误尽早暴露**。`temperature=2.5`、`top_p=0.0`、`max_tokens=0`、`min_tokens > max_tokens` 这类输入如果混进 batch，等到 kernel 里再处理会放大成 NaN、除零或者难以解释的空输出。vLLM 把这些约束放在 `SamplingParams` 构造阶段，以带字段名的 `VLLMValidationError` 直接拒绝。

本章的边界要先说清：它 **不关心** logits 怎么从 attention 与 MLP 算出来（见 [Ch 18](./18-model-runner-inputs.md)、[Ch 19](./19-model-adaptation.md)）；**不负责** 解释分页 KV cache 或调度优先级（见 [Ch 06–14](./06-paged-memory-model.md)）；**不深入** Triton kernel 每一行的寄存器与访存优化（见 [Ch 24](./24-compile-and-cudagraph.md) 与 `compilers/triton_source_deep_dive`）。它聚焦的是 logits 之后的策略、随机数、文本解码与输出对象。

版本上有一个容易踩错的地方：V1 引擎下 `logprobs` 默认返回的是模型原始输出上的 logprob，而不是经过 temperature、top-k、top-p 调整后的采样分布。官方 `docs/usage/v1_guide.md:49-57` 把这一点作为 V1 的语义变化明确写出，并提供 `--logprobs-mode` 切换。读旧教程或 V0 时代的文章时，这一条经常对不上。

## 先建立直觉

把一次采样与输出处理想成一条有固定工位的流水线：

```text
logits [num_tokens, vocab]
    │
    ▼
[logits processors]  logit_bias → penalties → bad_words → custom
    │                 （顺序固定，先加 bias 再乘 penalty，二者不交换）
    ▼
[temperature]         logits / temp；temp < 1e-5 时进入 greedy 分支
    │                 并在 SamplingParams 构造时把 top_p/top_k/min_p 重置
    ▼
[min_p]               threshold = max_logit + log(min_p)，低于阈值的置 -inf
    │
    ▼
[top_k / top_p]       排序 + 掩码；top_p 保留累计概率达到 p 的最小集合
    │
    ▼
[draw]                greedy：argmax；随机：Gumbel-max 或 multinomial
    │
    ▼
token id 序列
    │
    ▼
[incremental detokenizer]  处理 UTF-8 多字节、stop 字符串回退
    │
    ▼
[OutputProcessor / RequestState]  finish reason、stop reason、统计、拼装输出
    │
    ▼
RequestOutput（非流式一次性，或 delta 流式分块）
```

各工位分别由谁负责，可以先用一张表钉住：

| 工位 | 主要对象 / 文件 | 每个请求是否独立状态 | 关键事实 |
|---|---|---|---|
| 参数定义与校验 | `SamplingParams`（`vllm/sampling_params.py:271`） | 是 | `temperature` 默认 1.0，`top_p` 默认 1.0，`top_k` 默认 0，`min_p` 默认 0.0，`seed` 默认 None |
| 每请求采样状态 | `SamplingStates`（`vllm/v1/worker/gpu/sample/states.py:17`） | 是 | 温度、top-k、top-p、min-p、seed、位置等张量状态 |
| logits 处理器顺序 | `Sampler.logits_processors`（`vllm/v1/worker/gpu/sample/sampler.py:69-74`） | 是 | `[logit_bias, penalties, bad_words, *custom]` |
| 过滤与采样 | `Sampler` / `CPUSampler` | 是 | GPU 走 fused Triton 路径，CPU 走 `ops.gumbel_sample_cpu` |
| 文本增量解码 | `IncrementalDetokenizer` 家族（`vllm/v1/engine/detokenizer.py`） | 是 | fast 用 `tokenizers.DecodeStream`，slow 走 Python 重解码 |
| 输出生命周期 | `OutputProcessor`、`RequestState`（`vllm/v1/engine/output_processor.py`） | 是 | 合并 token、检测 stop、记录统计、生成 `RequestOutput` |
| 终止原因 | `FinishReason`（`vllm/v1/engine/__init__.py:77`） | 随请求 | `STOP=0`、`LENGTH=1`、`ABORT=2`、`ERROR=3` |

一个关键的心智模型：**采样策略是 per-request 数据，不是模型参数**。`Sampler` 里有一组按请求索引的张量，每个槽位对应一个正在运行的请求（`SamplingStates` 的 `add_request` 把该请求的 `temperature/top_k/top_p/min_p/seed` 写进去）。因此同一个 batch 中可以同时存在 greedy 请求和高温随机请求，也可以一个请求被 stop 字符串截断而其他请求继续。

第二个心智模型：**随机数流属于请求，不属于 batch 槽位**。V1 的 GPU Gumbel 采样把 `(seed, pos, key)` 哈希成噪声（`vllm/v1/worker/gpu/sample/gumbel.py:172` 的 `gumbel_noised_argmax`），而不是从 batch 级 RNG 顺序取数。这样同一请求在 batch 中换位置、被抢占后重算、或有 draft token 参与时，仍能保持一致的随机流。显式设置 `seed` 的行为细节后面展开。

## 采样参数与入口校验

`SamplingParams` 定义在 `vllm/sampling_params.py:271`。先记住常用字段的默认值与合法范围（源码 `:308-350`、`:669-740`）：

| 字段 | 默认 | 合法范围 / 语义 |
|---|---|---|
| `temperature` | `1.0` | `[0, 2]`；小于 `_SAMPLING_EPS` 视为 greedy |
| `top_p` | `1.0` | `(0, 1]`；1.0 表示不过滤 |
| `top_k` | `0` | `0` 表示关闭；`-1` 也兼容为关闭；小于 1 的负值非法 |
| `min_p` | `0.0` | `[0, 1]`；0 表示关闭 |
| `seed` | `None` | `-1` 在 `__post_init__` 中归一化为 `None` |
| `max_tokens` | `16` | 至少 1 |
| `min_tokens` | `0` | 不能大于 `max_tokens` |
| `stop` | `None` | 字符串或字符串列表；内部归一化为列表并去重 |
| `stop_token_ids` | `None` | 整数列表；归一化并去重 |
| `logprobs` | `None` | 请求返回多少 top logprobs（`True` 视为 1） |
| `prompt_logprobs` | `None` | 请求 prompt 侧 logprobs；前缀缓存会因此被跳过 |

`temperature < _SAMPLING_EPS` 的分支是本章第一个必须记住的行为：它不只让模型做 argmax，还直接改写其他过滤参数（`vllm/sampling_params.py:649-655`）：

```python
# 源码节选：vllm/sampling_params.py:649-655（__post_init__）
if self.temperature < _SAMPLING_EPS:
    # Zero temperature means greedy sampling.
    self.top_p = 1.0
    self.top_k = 0
    self.min_p = 0.0
    self._verify_greedy_sampling()
```

这段代码解释了为什么 `SamplingParams(temperature=0.0, top_p=0.2, top_k=1)` 仍然只会得到 argmax：参数在构造时就被重置为「不过滤」，随后 `_verify_greedy_sampling()` 还检查 greedy 与 `n`、`best_of` 等组合是否合法。如果下游以为「用户设了 top_k=1 所以会先做 top_k」，那就读错了阶段：greedy 分支根本不做概率过滤，直接取最大值。

参数校验在 `_verify_args`（`vllm/sampling_params.py:669`）。本章 `21_sampling_demo.py` 用真实的 `SamplingParams` 触发了几类错误，输出如下（原生运行结果）：

```text
== failure: vLLM SamplingParams validation ==
{'temperature': 2.5} -> VLLMValidationError: temperature must be in [0, 2], got 2.5. (parameter=temperature, value=2.5)
{'top_p': 0.0} -> VLLMValidationError: top_p must be in (0, 1], got 0.0. (parameter=top_p, value=0.0)
{'top_k': -2} -> VLLMValidationError: top_k must be 0 (disable), or at least 1, got -2.
{'max_tokens': 0} -> VLLMValidationError: max_tokens must be at least 1, got 0. (parameter=max_tokens, value=0)
{'min_tokens': 5, 'max_tokens': 2} -> VLLMValidationError: min_tokens must be less than or equal to max_tokens=2, got 5.
```

这些错误全部发生在构造对象时，不需要 GPU、不需要加载模型。值得注意的细节：

- 异常类型是 `VLLMValidationError`，消息里尽量带 `parameter=` 与 `value=`，方便 API 层把 400 错误映射回请求字段。
- `top_p=0.0` 非法不是「把概率截成 0」，而是配置错误；要关闭 top-p 应保持默认 `1.0` 或不传。
- `top_k=0` 是关闭，`top_k=-1` 被文档容忍为关闭，`top_k=-2` 明确拒绝（源码 `:714-719`）。
- `min_tokens > max_tokens` 在入口被拒绝，避免生成循环陷入「既不能提前停、又必须提前停」的矛盾。

故意改错一次来观察报错形态，是本章第一个动手点。把 `temperature` 改成 `2.5` 时，错误消息里的 `parameter=temperature` 与 `value=2.5` 都来自校验器，而不是模型；这说明问题在请求参数层，不需要往 kernel 或显存方向排查。

## 温度、min-p、top-k 与 top-p：顺序决定结果

纯 torch 脚本 `21_sampling_demo.py` 用 6 个 logits `[2.0, 1.5, 1.0, 0.5, 0.0, -1.0]` 复刻了采样流水线的数学语义。先看未加过滤的 softmax 分布（真实输出）：

```text
torch=2.14.0+cpu python=3.14.4
== base probabilities ==
logits=[2.0, 1.5, 1.0, 0.5, 0.0, -1.0]
temp=1.0: A:0.4197 B:0.2546 C:0.1544 D:0.0936 E:0.0568 F:0.0209
```

### 温度缩放

温度直接除在 logits 上：`logits / temperature`。温度越低，分布越尖；温度为 0 时退化为 argmax。真实对比：

```text
== temperature ==
temp=0.0: A:1.0000 B:0.0000 C:0.0000 D:0.0000 E:0.0000 F:0.0000
temp=0.5: A:0.6354 B:0.2338 C:0.0860 D:0.0316 E:0.0116 F:0.0016
temp=1.0: A:0.4197 B:0.2546 C:0.1544 D:0.0936 E:0.0568 F:0.0209
temp=2.0: A:0.2900 B:0.2258 C:0.1759 D:0.1370 E:0.1067 F:0.0647
```

`temp=2.0` 把 logits 差值减半，原本 A 约 42% 的概率被摊薄到 29%；A 与 B 的差距从接近 4 倍缩到约 1.3 倍。`temp=0.5` 则把差距拉大。注意温度只改变分布形状，不改变排序；如果后续有 top-k，排序依据与温度无关。

### min-p：相对最大概率的阈值

`min_p` 的语义不是「保留累计概率达到 min_p 的最小集合」，而是「保留概率至少为最大概率乘以 min_p 的那些 token」。GPU kernel 在 log 空间实现（`vllm/v1/worker/gpu/sample/min_p.py:35`）：

```text
threshold = max_val + tl.log(min_p)
```

把 logits 减去 max 后（log-softmax 的分子），log 概率低于 `log(min_p)` 的 token 即被掩码。纯 torch demo 用完全相同的数学：

```python
# 节选：ml/vllm/code/21_sampling_demo.py 的 apply_min_p
threshold = logits.max() + torch.log(torch.tensor(min_p, dtype=logits.dtype))
return logits.masked_fill(logits < threshold, float("-inf"))
```

`min_p=0.20` 时，阈值是 `max_prob × 0.20 = 0.4197 × 0.20 ≈ 0.0839`，因此保留 A（0.42）、B（0.25）、C（0.15）、D（0.094），E（0.057）与 F（0.021）被排除。真实输出：

```text
min_p=0.20                        kept=['A', 'B', 'C', 'D'] probs=A:0.4551 B:0.2760 C:0.1674 D:0.1015 E:0.0000 F:0.0000
```

被掩码后的 logits 为 `-inf`，重新 softmax 时只在保留集合内归一化，所以 A 从 0.4197 上升到 0.4551。这里要区分「阈值按原分布计算」与「最终概率按保留集合重归一化」：前者决定保留谁，后者决定采样概率。

min-p 的一个实用特点是它随分布尖锐度自适应：当模型非常确定（最大概率接近 1）时，阈值接近 min_p，保留集合窄；当模型不确定（最大概率接近 0.2）时，阈值只剩 0.04，会保留更多候选。相比之下 top-k 无论分布形状都固定保留 k 个。

### top-k 与 top-p

`top_k=2` 只保留排序前 2 的 logits，其余置 `-inf`，重新归一化后 A/B 为 0.6225/0.3775。`top_p=0.75` 按累计概率从高到低截断：A 0.4197、A+B 0.6743、A+B+C 0.8287，累计首次跨过 0.75 的是 C，因此保留 A、B、C，重新归一化后为 0.5065/0.3072/0.1863。真实输出：

```text
== filters (temperature=1.0) ==
top_k=2                            kept=['A', 'B'] probs=A:0.6225 B:0.3775 C:0.0000 D:0.0000 E:0.0000 F:0.0000
top_p=0.75                         kept=['A', 'B', 'C'] probs=A:0.5065 B:0.3072 C:0.1863 D:0.0000 E:0.0000 F:0.0000
min_p=0.20                         kept=['A', 'B', 'C', 'D'] probs=A:0.4551 B:0.2760 C:0.1674 D:0.1015 E:0.0000 F:0.0000
top_k=3+top_p=0.8+min_p=0.05       kept=['A', 'B'] probs=A:0.6225 B:0.3775 C:0.0000 D:0.0000 E:0.0000 F:0.0000
temp=2.0+top_p=0.75                kept=['A', 'B', 'C', 'D'] probs=A:0.3499 B:0.2725 C:0.2122 D:0.1653 E:0.0000 F:0.0000
```

vLLM 的 `apply_top_k_top_p_pytorch`（`vllm/v1/sample/ops/topk_topp_sampler.py:228`）对二维 logits 同时处理 top-k 与 top-p，顺序是先 k 后 p，并且使用升序排序、从左侧掩码。源码核心如下（`vllm/v1/sample/ops/topk_topp_sampler.py:249-269`，节选）：

```text
logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
if k is not None:
    top_k_mask = logits_sort.size(1) - k.to(torch.long)
    top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
    top_k_mask = logits_sort < top_k_mask
    logits_sort.masked_fill_(top_k_mask, -float("inf"))
if p is not None:
    probs_sort = logits_sort.softmax(dim=-1)
    probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
    top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
    top_p_mask[:, -1] = False
    logits_sort.masked_fill_(top_p_mask, -float("inf"))
return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)
```

这里有两个容易忽略的实现细节：

1. **累计概率是在 top-k 掩码之后重算的**。当同时设置 top-k 与 top-p 时，top-p 的 `p` 作用于 top-k 已经留下的候选集，而不是原始全集。源码中先 `masked_fill_` 再做 `softmax` 正是这个含义。例子里 `top_k=3` 先留下 A/B/C，再在该集合上按 `top_p=0.8` 截断，最后只剩 A/B。
2. **至少保留一个 token**。`top_p_mask[:, -1] = False` 防止 `p` 很小时把所有位置都掩成 `-inf`。这是数值安全约束，不是策略选择。

组合顺序的最终效果可以用真实输出验证：

```text
top_k=3+top_p=0.8+min_p=0.05       kept=['A', 'B'] probs=A:0.6225 B:0.3775 C:0.0000 D:0.0000 E:0.0000 F:0.0000
temp=2.0+top_p=0.75                kept=['A', 'B', 'C', 'D'] probs=A:0.3499 B:0.2725 C:0.2122 D:0.1653 E:0.0000 F:0.0000
```

对比第一行与第二行：`min_p=0.05` 在 temperature=1.0 时阈值约为 0.021，只排掉 F；但 `top_p=0.8` 叠加 top-k=3 后剩 A/B/C（累计 1.0 于 A+B+C 之后仍不是 A/B？重新计算：top_k=3 后 A/B/C 归一化约 0.4885/0.2963/0.1797，累计 A 0.4885、A+B 0.7848、A+B+C 0.9645；`p=0.8` 需要跨过 0.8 的 token，因此 C 被截断，只保留 A/B）。这说明任一过滤器都可能成为最紧的约束，参数组合应按真实分布验证，而不是凭直觉叠加。

另外，`temp=2.0 + top_p=0.75` 保留了 A/B/C/D，而 `temp=1.0 + top_p=0.75` 只保留 A/B/C。原因很直观：温度升高把分布摊平，需要更多 token 才能凑够 0.75 的累计质量。这也说明参数不是独立的：改 temperature 会改变 top-p 的保留集合。调参时如果只盯着 top-p，往往会忽略温度对截断边界的影响。

### 一个尚未覆盖的点：penalty 与 logits processor

本章 demo 不模拟 `presence_penalty`、`frequency_penalty`、`repetition_penalty`、`logit_bias`、`bad_words` 与自定义 `LogitsProcessor`，但它们在 GPU `Sampler` 中位于温度之前，且顺序固定（`vllm/v1/worker/gpu/sample/sampler.py:69-74`）：

```text
# 源码节选：vllm/v1/worker/gpu/sample/sampler.py:69-74
# List order is pipeline order: bias adds, penalties scale, so the
# two do not commute.
self.logits_processors: list[LogitsProcessor] = [
    logit_bias_state,
    self.penalties_state,
    bad_words_state,
    *custom_logits_processors,
]
```

为什么 bias 在 penalty 之前？因为两者对 logits 的作用分别是加法与缩放，顺序不可交换。例如 logit 为 1.0、bias 加 2.0 后，再施加 0.5 的重复惩罚得到 1.5；如果先惩罚再 bias，则得到 2.5。V1 固定为先加 bias 再乘 penalty，文档注释直接写出「two do not commute」。自定义 `LogitsProcessor` 追加在这个列表末尾，这意味着自定义处理器看到的是 bias、penalty、bad words 都已经处理过的 logits。

与 [Ch 17 — 结构化输出与 logits processor](./17-structured-output-and-logits.md) 对照：结构化输出（grammar/JSON schema）通常也以 logits processor 或 bitmask 的形式接入，在温度与过滤之前限制候选 token。因此 grammar 的「合法 token 掩码」与 top-k/top-p 的关系是「先掩码，后截断」——被 grammar 禁止的 token 如果被掩成 `-inf`，top-p 重新归一化时不会计入累计质量。

## 随机性、seed 与 Gumbel-max

有温度之后的采样就是从一个类别分布中抽一个索引。`torch.multinomial` 能做这件事，但 vLLM V1 在 GPU 上使用的是 Gumbel-max 技巧：给每个 logit 加上独立的 Gumbel 噪声，然后取 argmax。

数学上，若 `g_i = -log(-log(u_i))`，`u_i ~ Uniform(0,1)` 独立，则

```text
argmax_i (logit_i + g_i)  ~  Categorical(softmax(logits))
```

这个等价性使得采样可以写成「加噪 + argmax」：不需要按概率做前缀和、不需要排序后查找，最后只需一次归约。对 GPU kernel 来说，argmax 比多项式采样更容易融合进已有的 logits 遍历，还方便按 `(seed, pos, key)` 生成确定性噪声。

### 可复现实验：种子与分布

`21_sampling_demo.py` 做两组实验。第一组固定 `seed=7` 连抽 20,000 次，再换 `seed=8`：

```text
== seeded sampling, n=20000 ==
seed=7 counts      = [8298, 5225, 3069, 1864, 1164, 380]
seed=7 repeat equal= True
seed=8 counts      = [8365, 5052, 3115, 1882, 1159, 427]
expected approx    = [8394, 5091, 3088, 1873, 1136, 418]
```

三个观察：

- 同一 seed 重复运行，计数完全相同（`repeat equal= True`）。这是可复现性的最低承诺。
- 换 seed，计数变化，但都围绕期望计数 `[8394, 5091, 3088, 1873, 1136, 418]` 波动。20,000 次抽样的标准差大约在几十到一百之间，样本量放大后比例收敛。
- 逐样本的 token 序列不是「先算概率再四舍五入」得到的；它是随机抽样，所以不会与期望计数逐项相等。

第二组把 Gumbel-max 与 `torch.multinomial` 放在同一分布、同一 seed 下对比：

```text
== Gumbel-max vs multinomial (temp=1.0) ==
gumbel counts     = [8317, 5076, 3030, 1940, 1217, 420]
multinomial counts= [8354, 5128, 3032, 1859, 1205, 422]
max_abs_count_diff= 81 (finite-sample Monte Carlo noise, not exact bit equality)
```

不要把 `max_abs_count_diff=81` 当成 bug。Gumbel-max 与 multinomial 在数学上服从同一个类别分布，但随机数消耗方式不同（前者为每个 token 生成 Gumbel 噪声后 argmax，后者按累计概率走逆变换），所以即便 seed 相同，样本序列也不应逐位相等。工程上验证的是分布统计（计数比例、均值、方差、卡方），而不是两种算法的逐样本 bit 相等。

### Gumbel_max 在 V1 的真实实现

GPU kernel 位于 `vllm/v1/worker/gpu/sample/gumbel.py:172` 的 `gumbel_noised_argmax`。它的 docstring 直接说明了关键设计：

```text
# 源码节选：vllm/v1/worker/gpu/sample/gumbel.py:182-186
"""Argmax of logits under Gumbel-max sampling, or plain argmax at temp 0.

`keys` indexes the noise, so the same token draws the same noise wherever it
appears; `pos` and `seed` place the draw in the request's stream, which is
what lets a draft and its verification agree.
"""
```

它用 `murmur3_uniform32(seed, pos, keys)` 或 64 位版本生成均匀随机数 `u`，再转成 Gumbel 噪声（`:205-214`）。`keys` 是词表索引，意思是同一个 token 在噪声表里取同一个哈希位置；`pos` 是 token 位置；`seed` 是请求种子。三者一起把「请求的随机流」定义成一个与 batch 顺序无关的函数。

对 speculative decoding（投机解码，见 [Ch 16](./16-speculative-decoding.md)），draft token 与 target 验证必须在相同位置、相同 seed、相同词表下给出一致的噪声。源码在 `IS_DRAFTING` 时把 `pos` 加上 `_DRAFT_NOISE_SALT = 1 << 30`（`:19`、`:200`），让 draft 的噪声流与 target 的噪声流区分开，同时保留可复现性。采样器在 `vllm/v1/worker/cpu/sampler.py:750` 的 `CPUSampler.sample` 也走 `gumbel_sample`，最终调用 `ops.gumbel_sample_cpu`（`vllm/v1/worker/cpu/gumbel.py:9-31`），因此 CPU 与 GPU 在算法语义上同源。

### seed 与 batch 顺序

demo 用一个小模拟验证「每请求 seed + 位置定义随机流」的效果：

```text
== per-request seed is batch-order invariant (simulation) ==
forward tokens=[2, 1, 2] reversed-back tokens=[2, 1, 2] equal=True
```

这条模拟不是 vLLM 引擎实测，而是按照「每个请求用自己的 seed 和 pos 建立 generator」的语义构造的。真实 V1 GPU 采样器通过 `SamplingStates` 的 `seeds` 与 `positions` 张量实现同样的隔离：`SamplingStates.add_request`（`vllm/v1/worker/gpu/sample/states.py:41`）记录请求参数，`any_explicit_seed`（`:150`）判断当前 batch 是否有请求使用显式 seed，采样路径据此选择可复现分支。

需要给 `seed` 的承诺划边界：

- 在同一 vLLM 版本、同一模型、同一采样参数、同一 batch 组成下，显式 seed 使该请求的输出可复现。
- 改变 batch 组成、并发顺序、抢占历史或硬件后端，不保证逐 bit 相同；跨硬件、跨版本的 bit-exact 更不是承诺。`vllm/sampling_params.py:639-647` 在启用 `VLLM_BATCH_INVARIANT`、温度大于等于 `_SAMPLING_EPS` 且未设 seed 时会打印警告，提醒随机采样可能不满足 batch invariant。
- `seed=-1` 在 `__post_init__` 被归一化为 `None`（`vllm/sampling_params.py:578-579`），表示每次请求走新的随机流，而不是固定 seed -1。

## 增量 detokenizer 与 stop 字符串

采样只得到 token id。token id → 文本这一步看似简单，实际有两个坑：UTF-8 多字节被 token 边界切开，以及 stop 字符串跨 token 边界。

### UTF-8 与汉字边界

demo 用 Python 的增量 UTF-8 解码器模拟「一次来一个字节」：

```text
== incremental UTF-8 boundary ==
bytes=[228, 184, 173] incremental_outputs=['', '', '中'] final=''
```

汉字「中」的 UTF-8 编码是 3 个字节 `[228, 184, 173]`。如果按 token 或按字节逐段解码，前两个字节都不足以构成一个完整字符，必须返回空串并把未完成字节留在解码器内部；第三个字节到达后才解码出「中」。`codecs.getincrementaldecoder("utf-8")` 正是负责这件事。

真实 tokenizer 的 BPE 词表里，一个汉字可能对应 1 个、2 个或 3 个 byte-level token，视训练语料而定。vLLM 的 `IncrementalDetokenizer` 因此维护跨步状态：

- `BaseIncrementalDetokenizer`（`vllm/v1/engine/detokenizer.py:115`）负责公共的状态机：`update`（`:142`）接收新 token、更新 `tokens`、计算本次新增文本；`get_next_output_text`（`:207`）根据 `finished` 与 `delta` 返回最终文本或增量。
- `FastIncrementalDetokenizer`（`:225`）用于 Hugging Face `tokenizers` 后端（`uses_fast_detokenizer` 在 `:71-73` 检查 `isinstance(tokenizer, TokenizersBackend)`）。它用 `tokenizers.decoders.DecodeStream` 增量解码，避免每步从整段 token 重新解码。
- `SlowIncrementalDetokenizer`（`:310`）用于非 fast tokenizer 后端：保存 token 列表并重解码，从旧文本长度向后切片。它更慢，但兼容性好。

选择逻辑在 `IncrementalDetokenizer.from_new_request`（`:96-112`）：没有 tokenizer 时返回空实现（跳过 detokenize）；fast tokenizer 走 `FastIncrementalDetokenizer`；其余走 `SlowIncrementalDetokenizer`。这三条路径都保留同一个不变量：**已经发出的增量文本 + 尚未确定的缓冲区 = 当前完整前缀文本**。

### stop 字符串：宁可晚一点，也不能多吐字符

stop 字符串的难点在于「匹配前不能提前输出可能属于 stop 的前缀」。`SamplingParams.__post_init__` 里有一个很直接的公式（`vllm/sampling_params.py:632-635`）：

```text
# 源码节选：vllm/sampling_params.py:632-635
# Number of characters to hold back for stop string evaluation
# until sequence is finished.
if self.stop and not self.include_stop_str_in_output:
    self.output_text_buffer_length = max(len(s) for s in self.stop) - 1
```

如果 stop 是 `"STOP"`（长度 4），最多回退 `4 - 1 = 3` 个字符；因为长度为 3 的后缀加上新字符最坏情况下才可能开始形成完整 stop。demo 的 `StopStream` 按这个规则实现：

```python
# 节选：ml/vllm/code/21_sampling_demo.py 的 StopStream.feed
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
```

真实输出：

```text
== stop-string holdback ==
chunks=['hello wor', 'ldSTOPtail'] emitted=['hello ', 'world'] stopped=True full='hello world'
```

拆开看这两块输入：

1. 第一块 `"hello wor"` 到达，此时缓冲区末尾的 `"wor"` 可能是未来 `"STOP"` 的前缀吗？严格说 `"wor"` 不是 `"STOP"` 的前缀，但通用实现不预测未来，只保留 `len(stop)-1 = 3` 个字符，输出 `"hello "`，把 `"wor"` 留在缓冲区。
2. 第二块 `"ldSTOPtail"` 拼上后缓冲区为 `"worldSTOPtail"`，在索引 5 找到 `"STOP"`，于是输出 `"world"`，丢弃 `"STOPtail"`，标记 `stopped=True`。最终 `emitted` 是 `"hello world"`，没有 `"STOP"`，也没有 `"tail"`。

真实引擎的 stop 检查更复杂：`check_stop_strings`（`vllm/v1/engine/detokenizer.py:371`）支持多个 stop 字符串，优先选择「在文本中最早完成」的那个；如果同一位置完成，按 stop 列表顺序打破平局（源码 `:379-420`）。speculative decoding 一次可能新增多个 token，docstring 明确说明要选择最早完成的 stop，才能与逐 token 追加的语义一致。

stop 还有另一种形式：`stop_token_ids`。它在 token 层匹配，命中后不需要等待文本解码；`SamplingParams` 会把 `eos_token_id` 也并入 `_all_stop_token_ids`（`vllm/sampling_params.py:657-658`，构造阶段由引擎补充 EOS）。两种 stop 的区别如下：

| 维度 | `stop` 字符串 | `stop_token_ids` |
|---|---|---|
| 匹配层级 | 解码后的文本 | token id |
| 是否需要 tokenizer | 是 | 否 |
| 跨 token 匹配 | 需要回退缓冲 | 不需要 |
| 是否可能留下部分前缀 | 会暂存 `len(stop)-1` 个字符 | 不会 |
| 典型用法 | `"USER:"`、`"\n\n"` 等对话格式 | 特殊 token、EOS、特定控制符 |

`OutputProcessor.update_from_output` 中，停止字符串命中会把 `finish_reason` 改写为 `FinishReason.STOP` 并设置 `stop_reason`，同时裁剪超出的 token（`vllm/v1/engine/output_processor.py:851-858`）。这段逻辑在输出层做最终裁决，而不是在采样器里做，因为只有当文本拼出来之后才知道 stop 字符串是否成立。

## 底层机制：输出处理器与请求状态

### `FinishReason`：一次生成为什么结束

`vllm/v1/engine/__init__.py:77-94` 定义了四种结束原因：

| 枚举 | 值 | 含义 |
|---|---|---|
| `FinishReason.STOP` | 0 | 命中了 stop 字符串、stop token id 或 EOS |
| `FinishReason.LENGTH` | 1 | 达到 `max_tokens` 或 `max_model_len` |
| `FinishReason.ABORT` | 2 | 请求被客户端取消或被调度器中止 |
| `FinishReason.ERROR` | 3 | 生成过程中发生错误（如多模态缓存未命中） |

这个枚举只回答「为什么结束」，不回答「结束在哪」。停止位置与原因由 `OutputProcessor` 一起写入 `RequestOutput`，并带上 `stop_reason`（命中哪个 stop 字符串）等字段。对比 OpenAI 兼容接口的 `finish_reason` 字符串（`stop`/`length`/`abort`/`error`），映射发生在 API 层（见 [Ch 25 — 服务栈与 OpenAI 兼容 API](./25-serving-stack.md)）。

### `RequestState` 与 `OutputProcessor`

`RequestState`（`vllm/v1/engine/output_processor.py:185`）是输出侧每个请求的运行状态。它持有：

- `detokenizer`：增量解码器，负责 token → 文本与 stop 字符串检查。
- `logprobs_processor`：负责按请求计算/整理 logprobs。
- `prompt_token_ids`、`max_tokens_param`、`stream_interval`、`n`、`top_p`、`temperature` 等请求参数。
- `is_prefilling`、`num_cached_tokens`、`num_cache_creation_tokens` 等执行进度信息。
- `queue`：`RequestOutputCollector`，向调用方或异步流投递 `RequestOutput`。

`OutputProcessor`（`:587`）负责把 `EngineCoreOutput`（引擎核心每步产出的 token 与新请求/结束信息）转换成 `RequestOutput`。它做三件事：

1. **维护请求状态表**：新请求到达时创建 `RequestState` 与 detokenizer（`RequestState.from_new_request` 附近，`:198-361`）。无 tokenizer 时 `detokenizer` 为 `None`，跳过文本解码。
2. **合并输出并解码**：`_process_engine_core_outputs` / `update_from_output` 把 `EngineCoreOutputs` 里的 `new_token_ids` 写到对应请求，调用 `detokenizer.update` 得到本次文本；然后做 stop 字符串检查与裁剪（`:851-858`）。
3. **生成 `RequestOutput`**：根据 `output_kind`（final-only、delta、cumulative）与 `stream_interval` 决定何时构造输出、是否只返回增量、是否包含 logprobs。请求完成时附加 `finish_reason`、`stop_reason`、prompt token 数、usage 等字段。

为什么要把 detokenize 放在 `EngineCore` 之外？V1 的 `EngineCore` 负责调度与前向，输出处理可以由 API server 进程做，这样多请求的 tokenizer 解码与 HTTP/SSE 序列化不阻塞 GPU 前向循环。CPU 与 GPU 在这个分层上一致：采样器只交 token id，文本在输出侧生成。如果关闭 `detokenize`（`SamplingParams.detokenize=False`），`RequestState` 的 detokenizer 为空，输出只含 token id，适合需要自己处理 tokenizer 的调用方。

### `logprobs` 与 V1 的 `logprobs_mode`

`SamplingParams.logprobs` 控制每个请求返回多少 top logprobs（`True` 等价于 1，`None` 表示不返回）；`prompt_logprobs` 控制 prompt 侧的 logprobs。V1 在 `ModelConfig.logprobs_mode` 上提供四个模式（`vllm/config/model.py:113-118`、`:313-316`）：

| 模式 | 取哪些值 | 对应阶段 |
|---|---|---|
| `raw_logprobs`（默认） | log-softmax(logits) | 模型原始 logits，经过所有 logits processor 之前 |
| `processed_logprobs` | log-softmax(processed logits) | 温度、top-k/top-p、penalty 等处理之后 |
| `raw_logits` | 原始 logits | 不做 log-softmax，直接给模型输出 |
| `processed_logits` | 处理后的 logits | 温度/过滤之后，不做 log-softmax |

官方 V1 指南（`docs/usage/v1_guide.md:49-57`）写明：默认情况下，logprobs 在模型原始输出上立即计算，**不反映 temperature scaling 或 penalty 调整**。如果业务需要「采样分布上的 logprob」，应显式设置 `--logprobs-mode processed_logprobs`；如果下游要自己复算概率，可能要 `raw_logits` 或 `processed_logits`。

还要注意一个与 [Ch 08 — 前缀缓存](./08-prefix-caching.md) 交互的细节：`prompt_logprobs` 需要每个 prompt token 的 logprob，而前缀缓存命中会跳过被缓存部分的 prefill，拿不到那些位置的 logits。因此 `SamplingParams.__post_init__` 在 `prompt_logprobs` 或 `prompt_logprob_token_ids` 非空时把 `skip_reading_prefix_cache` 置为 `True`（`vllm/sampling_params.py:660-665`），官方文档 `docs/usage/v1_guide.md:61-62` 也说明会忽略前缀缓存并重算完整 prefill。这会直接牺牲缓存带来的 TTFT 收益，属于一个「正确性优先于性能」的取舍。

## 对比与取舍

| 主题 | 方案 A | 方案 B | 取舍 |
|---|---|---|---|
| 确定性 | `temperature=0`（greedy） | 显式 `seed` + 温度 | greedy 完全确定且不依赖 RNG；带 seed 的可复现依赖版本/后端/batch，greedy 更适合回归测试与 baseline |
| 候选截断 | `top_k` 固定个数 | `top_p` 自适应累计质量 | top-k 简单、行为稳定但不会随分布尖锐度变化；top-p 自适应但温度与分布会影响保留集合 |
| 候选截断 | `top_p` 累计质量 | `min_p` 相对最大概率 | top-p 保留固定质量，容易在平坦分布上留下长尾；min-p 按相对峰值过滤，更适合抑制低概率噪声，但阈值依赖最大概率的稳定性 |
| 采样算法 | `multinomial`/逆变换 | Gumbel-max | 数学同分布；Gumbel-max 易融合进 GPU kernel、易按 `(seed,pos,key)` 隔离，代价是需要生成噪声且 fp32 精度要处理尾部 |
| 解码路径 | `FastIncrementalDetokenizer` | `SlowIncrementalDetokenizer` | fast 依赖 `tokenizers.DecodeStream`，增量快；slow 兼容任意 tokenizer 但每步重解码，长输出下更耗 CPU |
| stop 方式 | `stop` 字符串 | `stop_token_ids` | 字符串适配自然语言格式但需回退缓冲与解码；token id 精确、零回退，但需要知道具体 token id 且不匹配文本变体 |
| logprobs | `raw_logprobs`（默认） | `processed_logprobs` | raw 反映模型原始分布，适合评估与蒸馏；processed 反映实际采样分布，适合需要解释温度/过滤效果的场景；二者不可混用 |

公平地说，没有哪组参数是「通用最优」。生成任务看的是目标：代码补全通常需要低温度或 greedy 保正确性；创意写作需要较高温度与 top-p/min-p 控制长尾；评估基准更关心确定性，往往固定 seed 与 greedy；在线对话服务则要在多样性、重复率、延迟与成本之间调。vLLM 把这些策略做成请求级参数，让不同请求可以在同一个 batch 里共存，而不是在引擎级锁死一种策略。

## 踩雷集锦

1. **错误直觉**：设置 `temperature=0` 且 `top_p=0.2`，会先按 top-p 过滤再取最大概率 token。**正确认识**：`temperature < _SAMPLING_EPS` 时，`SamplingParams.__post_init__` 会把 `top_p` 重置为 1.0、`top_k` 重置为 0、`min_p` 重置为 0.0（`vllm/sampling_params.py:649-655`），随后直接 argmax。greedy 模式下其他过滤参数不起作用。

2. **错误直觉**：`top_p=0.0` 表示关闭 top-p 过滤。**正确认识**：`top_p` 的合法范围是 `(0, 1]`，0.0 会触发 `VLLMValidationError`。关闭 top-p 应使用默认值 1.0（或省略）。同理 `top_k=0` 才是关闭 top-k，不要把两个参数的「关闭值」混为一谈。

3. **错误直觉**：同一 seed 下，Gumbel-max 与 `torch.multinomial` 应该抽出完全相同的 token 序列。**正确认识**：两者是同一分布的不同采样算法，随机数消耗方式不同；同一 seed 只保证各算法自身可复现，不保证跨算法逐样本一致。demo 实测 `max_abs_count_diff=81` 是有限样本的蒙特卡洛噪声，验证分布应看统计量，不应要求 bit 相等。

4. **错误直觉**：给每个请求设了 `seed`，就一定能跨 batch 顺序、抢占重算与硬件后端得到逐 bit 相同的输出。**正确认识**：显式 seed 在相同版本、参数与执行路径下提供可复现性；batch 组成、抢占、并行度、编译路径与硬件都可能改变数值顺序。V1 在 `VLLM_BATCH_INVARIANT` 开启且无 seed 时会警告随机采样可能不满足 batch 不变性（`vllm/sampling_params.py:639-647`），这正说明该性质需要额外条件。

5. **错误直觉**：流式输出时，收到一个 token 就单独调 `tokenizer.decode([token_id])` 发给客户端即可。**正确认识**：UTF-8 多字节与 byte-level BPE 会把一个字符拆到多个 token；逐 token 独立 decode 会悬空或产生替换字符。应使用增量 detokenizer 保留状态，并在有 `stop` 字符串时回退 `len(stop)-1` 个字符（`vllm/sampling_params.py:632-635`），命中后裁剪掉 stop 及其后文本。

6. **错误直觉**：V1 返回的 `logprobs` 就是采样时实际使用的概率（已经过 temperature 与 top-p 调整）。**正确认识**：V1 默认 `logprobs_mode="raw_logprobs"`，返回的是原始模型输出上的 logprob，未应用温度与过滤（`docs/usage/v1_guide.md:49-57`）。需要采样后的分布应显式切换到 `processed_logprobs`，并注意开启 `prompt_logprobs` 会跳过前缀缓存。

## 进阶：再往深一层

### 精度、温度与数值边界

`temperature` 很小时直接做除法会放大 logits 的数值误差。vLLM 在 `SamplingParams.__post_init__` 里做了下限保护：当 `0 < temperature < _MAX_TEMP`（`_MAX_TEMP = 1e-2`，`vllm/sampling_params.py:33`）时记录 warning 并把温度抬到 `1e-2`（`vllm/sampling_params.py:568-576`），避免 `1/temperature` 把 logits 放大到 nan/inf；注意 `temperature=0` 不进入这个分支，而是在后面按 `_SAMPLING_EPS` 走 greedy。在 `gumbel_noised_argmax` 里还有两条精度路径：

- 默认 fp32：用 `murmur3_uniform32` 生成 `u`，再通过 `_log1p_neg_stable` 计算 `-log(-log(u))`。当 `u` 接近 1 时，`-log(u)` 的尾部直接决定赢家，源码对 `1-u` 的精度做了专门处理（`vllm/v1/worker/gpu/sample/gumbel.py:205-214`）。
- 可选 fp64：`USE_FP64` 打开时用 `murmur3_uniform64` 与 `tl.float64` 计算。源码注释说明 fp64 在 H100/Ada/Blackwell 上吞吐约为 fp32 的 1/32 到 1/64，而实验中「empirically indistinguishable for Gumbel-max」，因此默认 fp32，把 fp64 作为需要时的开关。

这也解释了一个常被问到的问题：为什么不同硬件或不同 kernel 版本下，同一个 seed 可能生成不同文本？数值精度、归约顺序、fp32/fp64 路径、Gumbel 尾部近似的实现差异都会影响 argmax 的平局或接近平局的情况。对严格复现实验，应固定环境、关闭不必要的数值变化，并优先使用 greedy。

### 采样与 speculative decoding 的耦合

在投机解码中，draft 模型先产生若干候选 token，target 模型验证后按接受概率决定保留多少。这里有个必须一致的细节：draft 采样和 target 验证如果在同一个位置用不同的噪声，那么「按概率接受」的分布就会偏。vLLM 的做法是让 `gumbel_noised_argmax` 的噪声键由 `(seed, pos, key)` 决定，并在 draft 时对 `pos` 加上 `_DRAFT_NOISE_SALT`（`vllm/v1/worker/gpu/sample/gumbel.py:19`、`:200`），把 draft 流与 target 流分开。`SamplingStates` 同时保存每个请求的 `seeds` 与位置，供 draft、verify 与普通采样共享。

这也说明 `seed` 不只是「让输出可复现」的开关，还参与正确性：如果 draft 与 verify 的随机流不一致，拒绝采样（rejection sampling）的无偏性会被破坏。对 [Ch 16 — 投机解码](./16-speculative-decoding.md) 的读者，这是一个把采样层与调度/验证层连接起来的具体锚点。

### batch 不变性与 `any_explicit_seed`

`SamplingStates.any_explicit_seed`（`vllm/v1/worker/gpu/sample/states.py:150`）让采样器知道当前 batch 里是否存在显式 seed 请求。为什么需要它？不同请求的随机数来源可能不同：没有 seed 的请求可以走更快的共享 RNG 路径，有 seed 的请求必须走按 `(seed, pos, key)` 哈希的路径。GPU 采样器需要把两类请求分流，或者统一走一条可复现路径并接受额外开销。这是一个性能与可复现性的接口设计，不应假定所有请求都走同一条 kernel。

### 输出处理与指标的连接

`RequestState` 里记录的 `arrival_time`、首 token 时间、输出 token 数、缓存 token 数，最终汇入 [Ch 27 — 指标与可观测性](./27-metrics-and-observability.md) 的 TTFT、TPOT、ITL 与吞吐统计。采样层看似与指标无关，但 `OutputProcessor` 是这两者的交汇点：何时发出第一个 token 决定了 TTFT，何时结束决定了请求完成事件与 `request_success_total`。排查「TTFT 高但生成慢」时，要区分是排队、prefill 还是采样/解码/输出序列化；只看采样参数无法回答，必须把 `EngineCore`、`OutputProcessor` 与 API 层的计时对齐。

## 动手练习

1. **改参数观察 greedy 覆盖行为**：运行 `ml/vllm/code/21_sampling_demo.py`，把 `greedy` 那一组改成 `Params(temperature=0.0, top_p=0.2, top_k=1, min_p=0.9)`，确认输出仍是 `token=A` 且 probs 为 one-hot。再手算 softmax 验证 A 的原始概率 0.4197。
2. **故意制造配置错误并读消息**：用 `.scratch/vllm-env/bin/python -c` 分别构造 `SamplingParams(temperature=2.5)`、`SamplingParams(top_p=0.0)`、`SamplingParams(top_k=-2)`、`SamplingParams(max_tokens=0)`、`SamplingParams(min_tokens=5, max_tokens=2)`，记录 `VLLMValidationError` 的字段与消息；再构造全零 logits 调 `torch.multinomial`，观察 `RuntimeError: invalid multinomial distribution`。
3. **验证 seed 与 batch 顺序模拟**：把 demo 中 `batch` 的三个 logits 顺序打乱两次，观察 `per-request seed is batch-order invariant` 的输出是否仍为 `equal=True`；然后去掉 `seed` 部分，改成共享同一个 `torch.Generator` 顺序抽取，观察顺序变化对结果的影响，解释 `SamplingStates` 为什么要按请求保存 seed。
4. **扩展 stop 流处理**：修改 `StopStream` 支持多个 stop 字符串，并构造三组输入：stop 正好跨两块、两个 stop 在不同位置同时完成、stop 字符串前后有重叠字符（例如 `stop=["AB", "ABC"]`）。与 `check_stop_strings` 的「最早完成、同位置按列表顺序」规则对齐。
5. **思考题：`logprobs_mode` 的选择**：假设你要做离线评估，需要比较「模型原始分布」与「温度 0.7 + top_p 0.9 下的采样分布」的 KL 散度，应该分别用哪两个 `logprobs_mode`？如果同时需要 prompt 侧 logprobs，前缀缓存会发生什么？

## 本章重点整理

- 采样流水线的顺序是：logits processors（logit_bias → penalties → bad_words → custom）→ temperature → min_p → top_k/top_p → draw；顺序不可随意交换，bias 与 penalty 明确不交换。
- `temperature` 小于 `_SAMPLING_EPS` 时，`SamplingParams` 在构造阶段把 `top_p=1.0`、`top_k=0`、`min_p=0.0`，并走 greedy；其他过滤参数对 greedy 无效。
- `min_p` 的阈值是 `max_logit + log(min_p)`（概率上为 `max_prob × min_p`）；top-p 保留累计概率首次达到 p 的最小集合，且至少保留一个 token。
- V1 GPU 采样使用 Gumbel-max（`argmax(logit + Gumbel)`），其等价于按 softmax 类别分布采样；噪声由 `(seed, pos, key)` 哈希生成，draft 路径使用 `_DRAFT_NOISE_SALT` 与 target 区分。
- `seed=-1` 归一化为 `None`；显式 seed 提供有限范围内的可复现性，不等于跨 batch/硬件/版本的 bit-exact 保证。
- 增量 detokenizer 维护跨 token 的文本状态，处理 UTF-8 多字节（如「中」的 3 个字节）与 byte-level BPE 拆分；`FastIncrementalDetokenizer` 使用 `tokenizers.DecodeStream`，`SlowIncrementalDetokenizer` 重解码。
- `stop` 字符串需要回退 `len(stop)-1` 个字符；命中后丢弃 stop 与其后文本，`OutputProcessor` 把 `finish_reason` 置为 `STOP` 并记录 `stop_reason`；`stop_token_ids` 在 token 层匹配，无需回退。
- `FinishReason` 四值：`STOP=0`、`LENGTH=1`、`ABORT=2`、`ERROR=3`；`RequestState` 持有 detokenizer、logprobs processor 与统计信息，`OutputProcessor` 负责合并与组装 `RequestOutput`。
- V1 默认 `logprobs_mode="raw_logprobs"`，返回原始 logits 上的 logprob，不反映温度/过滤；`processed_logprobs` 才反映采样分布；`prompt_logprobs` 会跳过前缀缓存。
- `SamplingParams` 在入口拒绝 `temperature` 越界、`top_p` 越界、`top_k < -1`、`max_tokens < 1`、`min_tokens > max_tokens` 等配置，错误类型为 `VLLMValidationError`。

## 自我检核

- [ ] 不看源码，能否说出 V1 采样流水线里 logits processors、temperature、min_p、top_k/top_p 的先后顺序？为什么 logit_bias 与 penalties 不能交换？
- [ ] `SamplingParams(temperature=0.0, top_p=0.2, top_k=2)` 构造之后，`top_p` 与 `top_k` 的值是什么？哪个函数完成了重置？
- [ ] 给定 logits `[2.0, 1.5, 1.0, 0.5, 0.0, -1.0]`，手算 `top_p=0.75` 为什么保留 A/B/C，而不是 A/B 或 A/B/C/D？
- [ ] min-p 与 top-p 的阈值分别按什么定义？当分布变得很尖锐或很平坦时，两者的保留集合分别如何变化？
- [ ] Gumbel-max 为什么在数学上等价于按 softmax 采样？`gumbel_noised_argmax` 为什么把 `seed`、`pos`、`keys` 一起用于噪声？
- [ ] 同 seed 下 `torch.multinomial` 与 Gumbel-max 的计数不一致，能否据此判断其中一个是错的？你会用什么指标验证分布正确性？
- [ ] 流式输出中，什么情况下一个汉字会被拆到多个 token？Fast 与 Slow 增量 detokenizer 分别怎样避免乱码？
- [ ] `stop="STOP"` 时，`output_text_buffer_length` 为什么是 3？如果一次新增多个 token（speculative decoding）并在文本中出现两个不同 stop，`check_stop_strings` 如何选择？
- [ ] `RequestState`、`OutputProcessor`、`FinishReason` 三者各自负责什么？`finish_reason=STOP` 与 `finish_reason=LENGTH` 在输出对象的哪个字段体现？
- [ ] V1 默认 `logprobs_mode` 是什么？如果要返回经过温度与 top-p 处理的 logprob，应改哪个配置？开启 `prompt_logprobs` 为什么会让前缀缓存失效？
- [ ] 面试题：线上反馈同一个 `seed` 在单请求时输出稳定，放进大 batch 后偶尔变化。请按本章机制列出至少三个可能原因，并说明如何验证与规避。

## 延伸阅读

- **[vLLM v0.35.0 — V1 User Guide](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/usage/v1_guide.md)**
  - **读哪里**：`CUDA Graphs`、`Semantic Changes to Logprobs`（约 41-62 行）。重点看 `raw_logprobs` 默认值与 `prompt_logprobs` 跳过前缀缓存的说明。
  - **能学到什么 / 关联**：V1 相对 V0 在 logprobs 语义上的明确变化，正是本章 `logprobs_mode` 小节的官方依据；读完能解释为什么旧教程里的 logprobs 行为在 0.35.0 不同。
  - **前提**：已读本章「logprobs 与 V1 的 logprobs_mode」；知道 softmax 与 logprob 的关系；了解前缀缓存的基本概念（Ch 08）。

- **[vLLM v0.35.0 — `vllm/sampling_params.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/sampling_params.py)**
  - **读哪里**：`SamplingParams` 字段（约 271-410 行）、`__post_init__`（567 行起，重点 632-665 行）、`_verify_args`（669 行起）、`_verify_greedy_sampling`（804 行）。
  - **能学到什么 / 关联**：所有参数默认值、greedy 重置、stop 回退长度、`seed=-1` 归一化、校验范围与错误消息；对照本章每一类 `VLLMValidationError`。
  - **前提**：会读 Python dataclass/msgspec 风格字段；跑过 `21_sampling_demo.py` 的失败小节。

- **[vLLM v0.35.0 — `vllm/v1/sample/ops/topk_topp_sampler.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/sample/ops/topk_topp_sampler.py)**
  - **读哪里**：`apply_top_k_top_p_pytorch`（约 228-270 行）、`apply_top_k_only`（272 行）、`apply_top_k_top_p_cpu`（294 行）。
  - **能学到什么 / 关联**：top-k 与 top-p 的实际掩码顺序、至少保留一个 token 的边界处理、CPU 路径与 PyTorch 参考实现的差别；验证本章中「先 k 后 p」的结论。
  - **前提**：知道 `torch.sort`/`cumsum`/`masked_fill`；读过本章过滤流水线小节。

- **[vLLM v0.35.0 — `vllm/v1/engine/detokenizer.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/v1/engine/detokenizer.py)**
  - **读哪里**：`uses_fast_detokenizer`（71 行）、`IncrementalDetokenizer.from_new_request`（96 行）、`FastIncrementalDetokenizer`（225 行）、`SlowIncrementalDetokenizer`（310 行）、`check_stop_strings`（371 行）。
  - **能学到什么 / 关联**：fast/slow 两条增量解码路径的触发条件、UTF-8/byte-level BPE 的跨 token 状态、多 stop 字符串的「最早完成 + 列表顺序」规则。
  - **前提**：知道 UTF-8 变长编码与 Hugging Face `tokenizers` 的基本用法；读过本章 detokenizer 小节。

- **[vLLM 官方博客 — vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)**
  - **读哪里**：V1 架构升级总览与 V0 弃用背景；与采样/输出相关的改动可对照 `docs/usage/v1_guide.md`。
  - **能学到什么 / 关联**：为什么 2025-01 之后 V1 成为唯一主线、为什么输出处理与核心引擎解耦；帮助建立「采样与输出是引擎外围协作层」的整体视角。
  - **前提**：了解 vLLM 的基本使用与 V1 概念；知道课程版本钉在 0.35.0，历史博客只作背景。

→ [Ch 22 — 并行化：TP / PP / DP / EP](./22-parallelism.md)
