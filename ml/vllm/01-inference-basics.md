# Ch 01 — 从 Transformer 到自回归推理

> **目标**：补齐读懂 vLLM 前所需的最小推理模型：一个 token 如何经 embedding、因果注意力（causal attention）、logits、采样，再被追加回输入序列；分清预填充（prefill）与解码（decode）；解释推理为什么关闭梯度；用 2 层玩具模型在 CPU 上跑出 greedy 生成，并证明 KV cache 与完整重算结果一致。
>
> **环境**：Python 3.14.4、`torch 2.14.0+cpu`、`numpy 2.4.6`、Linux x86_64（i7-7700，AVX2）。本章脚本不启动 vLLM 引擎，因此不需要 `LD_PRELOAD` 或 `TRITON_DEFAULT_BACKEND`；如果还没建好环境，先回看 [Ch 00 环境与基线](./00-environment-setup.md)。

## 为什么需要这个？

vLLM 的源码里到处都是张量：`input_ids`、`positions`、`slot_mapping`、`block_table`、`logits`、`sampled_token_ids`。如果脑子里没有「一次推理前向到底在算什么」，这些字段会变成一堆孤立的字典键，读调度器和 ModelRunner 时只能背流程。

更需要先钉死的是两个事实：

- **自回归生成不是一次前向吐出整段文本**，而是「喂入已生成的 token，取出下一个 token 的概率分布，选一个 token 追加，再重复」。模型一次只承诺下一个 token。
- **推理只做前向，不做反向传播**，因此不需要保存激活值的计算图。训练里为了算梯度保存的东西，在推理里全是额外内存与时间；vLLM 的模型执行入口直接包在 `torch.inference_mode()` 里。

这一章不重讲 Transformer 数学推导。需要补注意力机制的来龙去脉，可以看 [`ml/local_llm`](../local_llm/README.md)；想补 PyTorch 自动求导和 `nn.Module`，可以看 [`ml/pytorch`](../pytorch/README.md)。这里只保留推理工程师必须能画出来的一条链路。

## 先建立直觉

把模型想成一个接龙机器：它不保存「整篇文章」的答案，只反复回答一个问题——**在当前前缀之后，下一个 token 最可能是什么？**

```text
输入 token ids: [1, 4, 7, 2, 9, 3, 5, 8]
                    │
                    ▼
        embedding + position
                    │
                    ▼
      ┌── layer 0: LayerNorm → Q/K/V attention → MLP ──┐
      │     （causal mask：位置 i 只能看 0..i）        │
      └────────────────────────────────────────────────┘
                    │  重复 n_layers 次
                    ▼
        final LayerNorm → lm_head → logits [T, vocab]
                    │
                    ▼
        采样：取最后一个位置 logits[-1] 的 argmax
                    │
                    ▼
        新 token = 31 → 追加到输入，进入下一轮
```

最关键的分界是**两阶段**：

```text
阶段 1：prefill（预填充）
  一次吃进 T 个 prompt token，并行算出 T 个位置的 logits 和 KV；
  只取最后一个位置的 logits 采样第 1 个输出 token。
  形状：[T] → [T, d_model] → ... → logits [T, vocab]

阶段 2：decode（解码）
  每次只喂 1 个新 token，但需要读取之前所有 token 的 K/V；
  形状：[1] → [1, d_model] → ... → logits [1, vocab]
  每步产出 1 个 token，直到 EOS 或 max_tokens。
```

有了 KV cache 后，decode 不再重算历史 token 的 K/V；但**仍需读取历史 K/V 做注意力**。这就是下一章要算的显存账本来源。先记住：prefill 是「一次处理很多 token」，decode 是「很多次各处理一个 token」，两者在引擎里的瓶颈和调度方式不同。

## 从 token 到 logits：一次前向的五个动作

我们用 PyTorch 写一个 2 层、4 头、`d_model=16` 的玩具因果语言模型（causal language model）。完整脚本在 [`ml/vllm/code/01_inference_basics.py`](./code/01_inference_basics.py)。配置刻意选小：`vocab_size=32`、`d_model=16`、`n_heads=4`、`head_dim=4`、`n_layers=2`、`d_ff=32`、`max_len=64`、`seed=3`。这些数字不是任何真实模型的超参，只是让每个张量形状都能在终端里直接看懂；整个模型只有 6,400 个参数。

### 1. token id → embedding

真实模型先用分词器（tokenizer）把文本切成 token id，再由 `nn.Embedding` 查表得到向量。比如 `facebook/opt-125m` 的词表大小是 50,272（Ch 02 会读它的真实 config），而玩具模型只用 32 个 id。每个位置还会加一个位置嵌入（positional embedding），否则注意力只看内容集合、分不清先后顺序。

### 2. Q/K/V 与多头注意力

对每个位置，线性层把隐藏向量投影成三组向量：

| 投影 | 直觉 | 在注意力里的角色 |
|---|---|---|
| Query（Q） | 这个位置「想找什么」 | 与所有 Key 点积得到相关性分数 |
| Key（K） | 每个位置「能提供什么标签」 | 被 Query 查询 |
| Value（V） | 每个位置「实际携带的内容」 | 按注意力权重加权求和 |

多头注意力（multi-head attention）把 `d_model` 切成 `n_heads` 份，每头在自己的 `head_dim` 空间里做一次缩放点积注意力，再拼回 `d_model`。在玩具模型里 `16 / 4 = 4`，所以每头只有 4 维；真实 `opt-125m` 是 `768 / 12 = 64`。

下面是 [`01_inference_basics.py`](./code/01_inference_basics.py) 中 `TinyBlock.forward` 的核心片段（节选，完整类定义见脚本）：

```python
q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
q, k, v = (self._split_heads(z) for z in (q, k, v))

if kv_layer is not None:
    if "k" in kv_layer:
        k = torch.cat([kv_layer["k"], k], dim=1)
        v = torch.cat([kv_layer["v"], v], dim=1)
    kv_layer["k"] = k
    kv_layer["v"] = v

total_len = k.shape[1]
scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
if use_causal:
    key_pos = torch.arange(total_len, device=x.device)
    # [T_new, total_len]：只允许 query 看见 key_pos <= query_pos
    mask = key_pos.unsqueeze(0) > positions.unsqueeze(1)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
weights = torch.softmax(scores, dim=-1)
attn_out = torch.matmul(weights, v)
```

这里有三个容易含糊的点：

- **为什么要除以 `sqrt(head_dim)`**：点积的方差随维度增大；缩放防止 softmax 进入饱和区、梯度消失。推理时它不影响「只做前向」的可行性，但决定权重分布是否合理。
- **因果掩码（causal mask）到底遮什么**：位置 `i` 的 Query 只能看见 `key_pos <= i` 的 Key；未来位置的分数被填成 `-inf`，softmax 后权重为 0。这样位置 `i` 的输出只依赖 `0..i`，训练时才能并行算整段，推理时才能复用历史 K/V。
- **softmax 之后是加权求和**：`weights @ v` 得到的仍是每个位置、每个头的 `head_dim` 向量，拼回去再经过输出投影 `proj`、残差连接（residual connection）、LayerNorm 和前馈网络（MLP）。

用一个 3×3 的分数矩阵可以直接看到掩码效果（`torch.triu(..., diagonal=1)` 把严格上三角置为 True）：

```python
import torch

scores = torch.tensor([[0.2, 0.1, 0.3], [0.4, -0.2, 0.5], [0.1, 0.3, -0.1]])
mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
weights = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
print(weights)
print("row_sums:", weights.sum(dim=-1).tolist())
print("upper_triangle:", weights.masked_select(mask).tolist())
```

真实输出（本机 `torch 2.14.0+cpu`）：

```text
tensor([[1.0000, 0.0000, 0.0000],
        [0.6457, 0.3543, 0.0000],
        [0.3289, 0.4018, 0.2693]])
row_sums: [1.0, 1.0, 0.9999999403953552]
upper_triangle: [0.0, 0.0, 0.0]
```

位置 0 只能看见自己，所以第一行是 `[1, 0, 0]`；位置 1 能看见 0 和 1；位置 2 能看见全部三个位置。行和出现 `0.9999999403953552` 而不是精确 `1.0`，是 float32 舍入的正常结果，不是掩码错误。

### 3. 残差与 MLP

每个 block 做两件事：先 `x = x + proj(attention(ln(x)))`，再 `x = x + fc2(relu(fc1(ln(x))))`。残差让深层网络好优化，LayerNorm 稳定数值尺度，MLP 做逐位置的非线性变换。玩具模型里 `d_ff=32` 是 `d_model=16` 的 2 倍；真实模型通常是 4 倍左右，`opt-125m` 是 3072 对 768（4 倍）。

### 4. 最后一层 → logits

所有层结束后，`norm` 把隐藏状态归一化，`lm_head` 把每个位置的 `d_model` 维向量映射到 `vocab_size` 维的 logits。logits 是未归一化的分数；对它做 softmax 才得到概率。**greedy 解码直接取 `argmax(logits)` 即可**，因为 softmax 是单调变换，不改变最大项的位置；只有需要温度、top-k、top-p 或概率值时，才必须显式做归一化。采样细节留给 Ch 21。

### 5. 采样并追加

取序列最后一个位置的 logits（`logits[-1]`），选出下一个 token id，再把 id 拼到输入序列末尾。新的输入序列就是下一轮的前缀。生成循环一般检查两个停止条件：模型吐出结束符（EOS，end-of-sequence），或者达到 `max_tokens` 限制。真实引擎还会处理 `max_model_len` 上限（prompt 长度加输出长度不能超过上下文上限）以及用户传入的 `stop` 字符串。

### 把形状钉在纸面上

玩具模型（单序列、无 batch 维）在 prefill 与 decode 路径上的主要张量形状如下，`d=16`、`H=4`、`d_h=4`、`V=32`：

| 阶段 | 张量 | 形状 | 说明 |
|---|---|---|---|
| prefill | `input_ids` | `[T]` | 8 个 prompt token |
| prefill | embedding + position | `[T, 16]` | 每位置 16 维 |
| prefill | Q/K/V（每层） | `[4, T, 4]` | `[H, T, d_h]` |
| prefill | `scores` | `[4, T, T]` | 每头 Query×Key 点积 |
| prefill | `logits` | `[T, 32]` | 每位置一个词表分布 |
| decode | `input_ids` | `[1]` | 只喂新 token |
| decode | Q | `[4, 1, 4]` | 只有当前 Query |
| decode | K/V（缓存拼接后） | `[4, L+1, 4]` | 读历史，追加当前位置 |
| decode | `scores` | `[4, 1, L+1]` | 当前 Query 对全部历史 Key |
| decode | `logits` | `[1, 32]` | 只取这一行采样 |

换成真实的 `facebook/opt-125m`（config 从本机 Hugging Face 缓存读取：`hidden_size=768`、`num_hidden_layers=12`、`num_attention_heads=12`、`ffn_dim=3072`、`vocab_size=50272`、`max_position_embeddings=2048`、`torch_dtype=float16`），对应形状变成：

| 项目 | 玩具模型 | opt-125m |
|---|---|---|
| `d_model` | 16 | 768 |
| 层数 | 2 | 12 |
| 注意力头数 | 4 | 12 |
| `head_dim` | 4 | `768 / 12 = 64` |
| FFN 宽度 | 32 | 3072 |
| 词表大小 | 32 | 50,272 |
| 单序列单 token 的 K/V 元素数（每层） | `2×4×4 = 32` | `2×12×64 = 1536` |
| 全层单 token 的 K/V 元素数 | `2×32 = 64` | `12×1536 = 18,432` |

最后一行的 `18,432` 个元素在 FP16（每元素 2 字节）下是 `36,864 B`，正是 Ch 02 账本的起点。这里先看到「头数、层数、`head_dim`、dtype」四个乘数，后面只是把它们乘起来。

## 跑起来：玩具模型的 greedy 生成

在仓库根目录执行：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/01_inference_basics.py
```

真实输出（2026-12-24，本机 CPU，`torch 2.14.0+cpu`）：

```text
cfg: TinyConfig(vocab_size=32, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_len=64, seed=3)
parameters: 6400
head_dim: 4
prompt_ids: [1, 4, 7, 2, 9, 3, 5, 8]
prefill_logits_shape: (8, 32)
decode_logits_shape: (1, 32)
layer0_cached_k_shape: (4, 9, 4)
no_cache_ids: [1, 4, 7, 2, 9, 3, 5, 8, 31, 28, 22, 2, 2, 12]
with_cache_ids: [1, 4, 7, 2, 9, 3, 5, 8, 31, 28, 22, 2, 2, 12]
ids_equal: True
last_logits_max_abs_diff: 1.341104507446289e-07
computed_token_positions: no_cache= 63 with_cache= 13
recompute_ratio: 4.846
future_token_mutation_logit_diff: causal= 0.0 no_mask= 0.044175
grad_enabled logits.requires_grad: True
inference_mode logits.requires_grad: False
inference_mode backward RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
wrong_mask_shape RuntimeError: The size of tensor a (2) must match the size of tensor b (6) at non-singleton dimension 2
```

这组输出里每个数字都能对应到上面的机制：

- `prompt_ids` 长度 8，`n_new=6`，所以生成后总长度是 14；新增的 6 个 id 是 `[31, 28, 22, 2, 2, 12]`。权重来自固定种子的随机初始化，因此**不保证任何语义**；重点是与无缓存路径的结果一致。
- `prefill_logits_shape: (8, 32)`：一次处理 8 个 prompt 位置，每个位置给出 32 维词表 logits。
- `decode_logits_shape: (1, 32)`：decode 只喂 1 个新 token，输出 1 行 logits。
- `layer0_cached_k_shape: (4, 9, 4)`：4 个头、当前已覆盖 9 个位置（8 个 prompt + 1 个 decode token）、每头 4 维。缓存的是 K/V 张量，不是 logits，也不是隐藏状态。
- `ids_equal: True`、`last_logits_max_abs_diff: 1.341104507446289e-07`：两条路径选出相同 token，logits 只有浮点误差级别的差异；CPU 上线性层按不同批形状执行时，BLAS 归约顺序可能带来微小差异，因此用 `allclose` 或 token id 相等判断，而不是要求 bitwise 相等。
- `computed_token_positions: no_cache= 63 with_cache= 13`：无缓存路径每步重算整个前缀，6 次前向分别处理长度 `8+9+10+11+12+13=63` 个 token 位置；有缓存路径是 1 次 prefill（8 个位置）加 5 次单 token decode（5 个位置），一共 13 个位置。比值 `63/13 ≈ 4.846`。

## Prefill 与 decode：同一个前向，两种形状

玩具模型把 batch 维度省掉了，只保留单个序列；vLLM 在一次迭代里会把多条请求的 token 拼成扁平张量。但形状规律完全一致：

| 维度 | prefill | decode（带 KV cache） |
|---|---|---|
| 输入 token 数 | `T_prompt`（如 8） | 1 |
| 注意力 Query 数 | `T_prompt` | 1 |
| 读取的 Key/Value 数 | `T_prompt` | 历史长度 `L` + 当前新 token |
| 写入 KV | 写 `T_prompt` 个位置的 K/V | 只写当前 1 个位置 |
| logits 形状 | `[T_prompt, vocab]` | `[1, vocab]` |
| 主要压力 | 大量矩阵乘与注意力，常偏计算受限 | 每步反复读权重与历史 KV，常偏内存带宽受限 |

带缓存解码的循环在脚本里是这样（节选自 `greedy_with_cache`）：

```python
for step in range(1, n_new):
    pos = prompt.shape[0] + step - 1
    logits = model(
        torch.tensor([next_id]),
        kv_cache=cache,
        positions=torch.tensor([pos]),
        use_causal=use_causal,
    )
    token_positions += 1
    last_logits = logits[-1]
    next_id = int(logits[-1].argmax())
    ids = torch.cat([ids, torch.tensor([next_id])])
```

注意 `positions` 传入的是绝对位置 `pos`，而不是 `0`；因为缓存里的 K/V 已经覆盖了前面的位置，新 token 的位置编码和因果掩码都要对齐到全局位置。如果位置传错，模型看到的顺序信息就会错位。

把一次带缓存的 decode step 拆成时间线，可以看清哪些量在变、哪些量不变：

1. 调度器/调用方传入新的 token id（长度为 1）和它的绝对位置 `pos`；
2. 当前 token 做 token embedding，并与位置 `pos` 的位置嵌入相加；
3. 每层把当前 hidden 投影成 Q、K、V；
4. 当前 K/V 追加到该层缓存末尾，缓存长度从 `pos` 变成 `pos+1`；
5. 当前 Q 与缓存中的全部 K 做点积、掩码（decode 时无需屏蔽任何历史位置）、softmax，再对全部 V 加权；
6. 经过其余层和 `lm_head`，得到 `[1, vocab]` logits，采样下一个 token；旧 token 的 K/V 不再重算。

在真实 vLLM 中，这两件事被拆成两个入口：`vllm/v1/worker/cpu/standalone_model_runner.py:995-996` 的 `execute_model` 负责跑模型前向，`vllm/v1/worker/cpu/standalone_model_runner.py:1172-1173` 的 `sample_tokens` 负责从隐藏状态算 logits 并采样，两个方法都带 `@torch.inference_mode()`；采样器调用在 `vllm/v1/worker/cpu/standalone_model_runner.py:950-952`。把「前向」和「采样」分开，是为了让调度器、抢占、结构化输出等逻辑插入两者之间，Ch 04 和 Ch 18 会展开。

源码里的入口形状如下（摘录，省略函数体；行号对应 v0.35.0）：

```python
    # vllm/v1/worker/cpu/standalone_model_runner.py:995-1000
    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,

    # vllm/v1/worker/cpu/standalone_model_runner.py:1172-1175
    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | None:
```

把本章玩具脚本的组件与 V1 真实位置对一下：

| 本章玩具脚本 | vLLM V1 对应位置 | 主要差异 |
|---|---|---|
| `model(ids, kv_cache=...)` | `ModelRunner.execute_model` | 真实 runner 一次处理多条请求的扁平 token，并接收 positions、块表等元数据 |
| `logits[-1].argmax()` | `Sampler`（由 `sample_tokens` 调用） | 真实采样支持 temperature、top-k、top-p、惩罚项、结构化输出 |
| `cache = [{} for ...]` | `KVCacheManager` + `BlockPool` | 真实 KV 按固定大小 block 分页，不按 Python list 连续存放 |
| `for step in range(n_new)` | `EngineCore.step()` + `Scheduler.schedule()` | 引擎每步动态选请求、分配 token 预算，单请求不会独占循环 |

这几个对应关系会在 Ch 04 的全景图里合起来；这里先建立「玩具的每个部件在真实引擎里都有位置」的映射，避免读源码时把调度、KV 管理、模型前向混成一团。

## 为什么推理不要梯度

训练时，前向会构建一张自动求导图（autograd graph），保存每层输入或中间结果，供反向传播（backward pass）计算参数梯度。推理不需要：

- 没有损失函数（loss），没有反向传播；
- 不需要更新模型参数，也不需要优化器状态；
- 只关心前向结果和最终采样出的 token。

因此 vLLM 在模型执行入口用 `torch.inference_mode()`，跳过计算图的构建和保存。对比脚本输出：

```text
grad_enabled logits.requires_grad: True
inference_mode logits.requires_grad: False
inference_mode backward RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

在默认梯度开启状态下，即使权重是推理用途，输出张量仍带 `requires_grad=True`；放进 `inference_mode()` 后，输出不再要求梯度。如果误在推理张量上调用 `.backward()`，PyTorch 会直接报上面的 `RuntimeError`。这正好是「故意写错看报错」的边界示例：推理模式不是「省一点开销的开关」，它会改变张量的跟踪语义。

`torch.no_grad()` 也关闭梯度记录，但 `torch.inference_mode()` 还会把新建张量标记为推理张量，额外省去版本计数和视图跟踪开销，并禁止这些张量后续被用于反向传播。不同 PyTorch 版本的具体实现细节可能变化，以你环境的文档和实测为准；vLLM 0.35.0 的 CPU 模型执行路径用的是 `inference_mode()`。

## 底层机制：KV cache 为什么能省掉 O(n²) 重算

因果模型有一个关键性质：位置 `i` 的隐藏状态只依赖 `0..i`，所以**已经算出的历史 K/V 不会因为后续追加 token 而改变**。既然不变，就可以把它们存起来，下一步只算新增 token 的 Q/K/V，再让新 Q 去 attend 历史 K/V。

假设 prompt 长度 `L`，还要生成 `G` 个新 token：

- **无缓存**：每一步都要把当前完整序列送进模型。前向次数为 `G`，处理的 token 位置总数为
  `L + (L+1) + ... + (L+G-1) = G·L + G(G-1)/2`，量级 `O((L+G)²)`。
- **有缓存**：prefill 处理 `L` 个位置，之后 `G-1` 步各处理 1 个位置（第 1 个新 token 由 prefill 采样得到），总位置数为 `L + G - 1`，量级 `O(L+G)`。

代入 `L=8, G=6`：无缓存 `8+9+10+11+12+13=63`，有缓存 `8+5=13`，正好是脚本打印的 `63` 与 `13`。这个例子比例还不算悬殊；当上下文到几千 token、生成几百 token 时，差距会随 `(L+G)` 增长。

为什么缓存的是 K/V 而不是完整隐藏状态？因为下一层或下一步做注意力时需要的是每个历史位置的 Key 和 Value；Query 只在当前新 token 上计算。对每一层、每个 KV 头，每个历史位置要存两个 `head_dim` 维向量。Ch 02 会把这个账本精确算成字节数。

## 对比与取舍

| 选择 | 得到什么 | 付出什么 | 适用边界 |
|---|---|---|---|
| 无缓存重算 | 实现最直接，不需要管理缓存生命周期 | 每步 `O(n²)` 重算，长序列不可接受 | 教学玩具、单次超短序列对比 |
| KV cache | 每步只算新 token，历史 K/V 复用 | 显存随序列长度和并发线性增长；需要分配、分页、释放 | 几乎所有现代 LLM 推理引擎 |
| greedy 解码 | 确定性、便宜，不需要归一化概率 | 生成单一结果，可能重复或缺少多样性 | `temperature=0`、回归测试、确定性对照 |
| 采样（temperature/top-k/top-p） | 可控随机性，改善多样性 | 需要 softmax、随机数、可复现实验更复杂 | 开放生成；细节见 Ch 21 |
| 梯度开启 | 可训练、可做反向传播 | 保存激活与计算图，显存和时间都增加 | 训练、微调，不是推理 |
| `torch.inference_mode()` | 关闭梯度并省去推理不需要的跟踪 | 张量不能直接参与后续 autograd；需注意语义 | vLLM 模型执行与采样入口 |

玩具模型还缺真实推理的三件事：批处理与 padding 掩码、KV 缓存的分页管理、高性能注意力后端。第一件是 Ch 03 和 Ch 12 的起点；第二件从 Ch 06 开始；第三件在 Ch 20 展开。

## 踩雷集锦

1. **错误直觉：因果掩码只是在训练时防泄漏，推理 decode 时无所谓。**
   **正确认识**：因果掩码定义了「前缀决定下一个 token」。去掉掩码后，位置 0 的 logits 会随最后一个未来的 token 改变——脚本实测 `future_token_mutation_logit_diff: causal= 0.0 no_mask= 0.044175`。训练和推理必须使用同一套掩码约定，否则结果不一致。

2. **错误直觉：带 KV cache 解码时，输入仍然应该是整段序列，只是缓存帮忙省事。**
   **正确认识**：带缓存的 decode 只喂新 token（形状 `[1]`），并传入正确的绝对位置；若再喂整段序列，会把历史 K/V 重复追加进缓存，导致位置错位、内存膨胀和注意力读到重复 token。

3. **错误直觉：KV cache 存的是每层的 hidden states 或最终 logits。**
   **正确认识**：每层需要缓存的是该层的 Key 和 Value 张量（每个 KV 头、每个位置各一份），Query 不缓存；logits 在每个位置算出后只用于采样，不进入后续层。

4. **错误直觉：greedy 解码一定要先做 softmax，否则答案不对。**
   **正确认识**：softmax 是单调递增变换，`argmax(softmax(logits)) == argmax(logits)`；不做 softmax 的 greedy 结果相同，还省一次归一化。但温度缩放、top-k、top-p 和概率阈值依赖归一化分布，不能省。

5. **错误直觉：`torch.no_grad()` 与 `torch.inference_mode()` 行为完全一样。**
   **正确认识**：两者都关闭梯度记录，但 `inference_mode()` 创建的是推理张量，限制后续 autograd 使用（实测在推理张量上 `.backward()` 会报 `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`）。库代码里混用训练与推理张量时要特别小心。

6. **错误直觉：注意力 mask 的 shape 只要能和分数矩阵乘/加就行。**
   **正确认识**：带缓存 decode 时，`T_new` 与总 key 长度 `T_total` 不同。拿 `[T_new, T_new]` 的掩码去配 `[H, T_new, T_total]`，PyTorch 会报维度不匹配——脚本故意写错后得到 `RuntimeError: The size of tensor a (2) must match the size of tensor b (6) at non-singleton dimension 2`。

## 进阶：再往深一层

- **把 batch 维加回来**：真实引擎一次处理多条请求，输入会被拼成 `[total_tokens]` 的扁平张量，再通过 `query_start_loc` 等元数据切分每条请求；注意力掩码也从二维变成按请求和位置构造。Ch 18 会讲 ModelRunner 的输入张量。
- **为什么 decode 阶段越来越像内存题**：每生成一个 token，都要把权重和所有历史 K/V 读一遍；batch 增大能摊薄权重读取，但 KV 读取随序列长度线性增长。Ch 02 和 Ch 03 会把这条 roofline 直觉量化。
- **KV cache 的管理问题**：真实请求的长短、到达时间都不同，连续预分配会浪费大量显存；把 KV 切成固定大小的 block 并用块表映射，是 PagedAttention 的核心。Ch 03 先讲动机，Ch 06 开始实现细节。
- **更复杂的解码**：投机解码（speculative decoding）一次验证多个候选 token；分块预填充（chunked prefill）把长 prompt 拆成多步；这些机制都建立在「prefill/decode 统一调度」之上，分别见 Ch 12、Ch 16。
- **性能后端**：本章用手写 PyTorch 注意力演示语义；真实 vLLM 会根据硬件选择 FlashAttention、FlashInfer、Triton 或 CPU attention backend，细节见 Ch 20。

## 动手练习

1. 跑一遍 `01_inference_basics.py`，把 `seed` 依次改成 `0..4`，记录每次生成的新 token id。哪个 seed 会让贪心序列里出现重复 token？解释「模型随机初始化」和「greedy 确定性」为什么不矛盾。
2. 把 `prompt` 长度改成 4（例如 `[2, 5, 1, 7]`），`n_new` 保持 6，重新运行。用公式 `G·L + G(G-1)/2` 和 `L + G - 1` 预测 `computed_token_positions`，再和脚本输出核对。
3. 把 `greedy_no_cache` 与 `greedy_with_cache` 的 `use_causal` 都设为 `False`，重新运行并对比 `no_cache_ids` 与 `with_cache_ids`。观察两条路径是否还一致，并从「缓存是否保存了未来信息」的角度解释差异。
4. 给 `TinyBlock` 的注意力权重打印 `weights[0]`（第一个头）。验证每行和为 1，且预填充时位置 0 对位置 1..T-1 的权重都是 0。这个检查能帮你发现掩码写反或漏加。
5. 在 `inference_mode_demo` 中分别尝试 `logits.clone().requires_grad_(True)` 后做 `.backward()`，以及 `with torch.no_grad()` 时做同样操作，比较行为差异。遇到报错就记录完整异常消息，而不是把异常吞掉。

## 本章重点整理

- 自回归推理是「前缀 → 下一个 token 分布 → 采样 → 追加」的循环；模型一次前向只给每个位置一个词表分布，取最后一个位置采样。
- 一次前向的关键路径：token id → embedding + position → 多层（LayerNorm、Q/K/V 多头注意力、因果掩码、残差、MLP）→ LayerNorm → `lm_head` → logits。
- 因果掩码保证位置 `i` 只依赖 `0..i`；这是能缓存历史 K/V、并行 prefill、以及训练并行化的共同前提。
- prefill 一次处理 `T_prompt` 个 token；decode 每次处理 1 个新 token，但读取全部历史 K/V；两者形状、计算密度和瓶颈不同。
- 推理关闭梯度：vLLM 的 `execute_model` 与 `sample_tokens` 都使用 `@torch.inference_mode()`；推理张量不能直接参与反向传播。
- KV cache 存的是每层、每个 KV 头的 K/V；无缓存总 token 位置数为 `G·L + G(G-1)/2`，有缓存为 `L + G - 1`；玩具模型实测 `63` vs `13`，token id 一致。
- 本章玩具模型没有 batch、分页和真实 tokenizer，输出没有语义价值；它的作用是让张量形状和缓存语义可验证。

## 自我检核

- [ ] 不看笔记，能画出一个 token 从 `input_ids` 到 `logits[-1]` 的完整路径，并说出每一步的张量形状（至少说到 `[T, d_model]`、`[H, T, head_dim]`、`[T, vocab]`）。
- [ ] 能用「前缀决定下一个 token」解释因果掩码为什么必要，并预测去掉掩码后修改未来 token 会影响哪些位置的输出。
- [ ] 能说清 prefill 与 decode 在输入长度、KV 写入/读取、logits 形状和硬件瓶颈上的差异。
- [ ] 能推导无缓存与有缓存的总 token 位置数公式，并解释为什么有缓存时第 1 个新 token 不需要额外 decode 前向。
- [ ] 能说明推理为什么关闭梯度，以及 `torch.inference_mode()` 与 `torch.no_grad()` 的一个行为差别。
- [ ] 如果面试官问「KV cache 里到底存了什么、为什么能省计算」，你能用本层的 K/V、因果性和 `O(n²)` 到 `O(n)` 的变化回答。

## 延伸阅读

- **[Attention Is All You Need（arXiv:1706.03762）](https://arxiv.org/abs/1706.03762)**
  - **读哪里**：§3.2 Scaled Dot-Product Attention 与 Multi-Head Attention，§3.5 Positional Encoding。
  - **能学到什么**：本章 Q/K/V、缩放因子 `sqrt(d_k)`、多头切分和位置编码的原始定义；补上公式推导。
  - **前提**：知道矩阵乘法、softmax 和向量内积；不要求读过 Transformer 教材。
- **[Dive into Deep Learning — Attention Mechanisms and Transformers](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html)**
  - **读哪里**：注意力评分函数、Bahdanau/多头注意力、Transformer 章节中关于 mask 与位置编码的小节。
  - **能学到什么**：用可运行代码把注意力权重、mask 和输出形状连起来；适合 PyTorch 一般的读者补直觉。
  - **前提**：会写基本 PyTorch 张量运算；知道 softmax 是什么。
- **[PyTorch Docs — Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)**
  - **读哪里**：关于 requires_grad、前向图构建与反向传播的基础说明，以及局部关闭梯度计算的段落。
  - **能学到什么**：理解「推理不建图」省掉了什么，以及为什么推理代码会使用 `no_grad` / `inference_mode`。
  - **前提**：见过 PyTorch 的 `Tensor` 和 `.backward()`；不要求读过 autograd 源码。
- **[vLLM v0.35.0 — CPU standalone_model_runner.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/cpu/standalone_model_runner.py)**
  - **读哪里**：`execute_model`（约 996 行起）与 `sample_tokens`（约 1173 行起），以及 `sample` 里调用 sampler 的位置（约 950 行）。
  - **能学到什么**：看到本章的「前向 → 采样」两段在真实引擎里如何分开、如何用 `@torch.inference_mode()` 包住，以及输入准备的大致结构。
  - **前提**：读完本章并理解 `logits` 与采样；不要求先懂调度器。
- **补充内部读物**：[`ml/local_llm`](../local_llm/README.md) 的 LLM 基础与训练章节、[`ml/pytorch`](../pytorch/README.md) 的自动求导与模块机制。

→ [Ch 02 KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md)
