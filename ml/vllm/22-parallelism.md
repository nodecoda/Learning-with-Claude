# Ch 22 — 并行化：TP / PP / DP / EP 的切法与通信账本

> **目标**：把 vLLM 0.35.0 的四种并行手段放到同一张图上：张量并行（Tensor Parallel，TP）如何把每层权重按列/按行切开并在合适位置 all-reduce、流水线并行（Pipeline Parallel，PP）如何按层切分并用 micro-batch 摊薄 bubble、数据并行（Data Parallel，DP）如何复制模型并各自维护独立 KV cache、专家并行（Expert Parallel，EP）如何把 MoE 专家分散到不同 rank。能读懂 `ColumnParallelLinear`/`RowParallelLinear`、`GroupCoordinator`、`ParallelConfig.world_size`、`PPHandler`、`DPCoordinator`、`FusedMoEParallelConfig` 等关键入口，并能计算 TP 通信量与 PP bubble。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64 CPU 后端（`vllm 0.35.0+cpu`、`torch 2.14.0+cpu`）。本章实测来自 `ml/vllm/code/22_tp_sim.py`，纯 torch 数值模拟与纯 Python 账本计算，没有启动多卡引擎。真实多 GPU 上的 NCCL/DeepEP/EPLB/CUDA graph 协同与 GPU 显存数字标 `guided`，依据源码与官方文档给出预期，不伪造多卡输出。

> 如果你对 V1 的进程与 `Worker`/`ModelRunner` 结构不熟，先回看 [Ch 04 — vLLM V1 全景架构](./04-v1-architecture-map.md)；对 `block_table`、KV cache 与注意力后端不熟，回看 [Ch 06 — 分页内存模型](./06-paged-memory-model.md)、[Ch 18 — ModelRunner 与输入张量](./18-model-runner-inputs.md) 与 [Ch 20 — Attention Backend 体系](./20-attention-backends.md)。本章最后会用到 [Ch 21 — 采样与输出处理](./21-sampling-and-output.md) 的 per-request 状态概念。

## 为什么需要这个？

一个 LLM 的推理资源账本由两块组成：**权重**与 **KV cache**。模型的参数量随层数与 hidden size 增长，KV cache 随并发请求数与序列长度增长。单张 GPU 往往两样都装不下，或者装得下但并行度不足、利用率上不去。把模型与请求摊到多张卡上，有四种本质不同的切法：

- **TP（张量并行）**：把每一层的权重矩阵切开，让多个 rank 合作完成同一次矩阵乘。每一层的输出需要在 rank 间求和或拼接，因此通信频繁但切得细，单层延迟低。
- **PP（流水线并行）**：把模型按层切成若干 stage，每个 stage 放在一组 GPU 上。不同请求（或同一批的 micro-batch）像工厂流水线一样依次经过各 stage；它不需要每层做 all-reduce，但产生 pipeline bubble。
- **DP（数据并行）**：每个副本持有一份完整模型，各自处理不同请求、各自维护 KV cache。它不切层也不切权重，靠复制换吞吐；代价是显存成倍、需要负载均衡，MoE 模型还要处理跨 rank 的 dummy forward 与集体通信。
- **EP（专家并行）**：专门针对 MoE（Mixture of Experts，混合专家）模型，把不同的专家 FFN 放到不同 rank。每个 token 经 router 选出 top-k 专家后，通过 all-to-all 或 dispatch/combine 送到专家所在 rank 计算再合并。它切的是「专家」而不是「每一层的所有矩阵」。

四种切法的区别常被简化为「TP 切层内、PP 切层间、DP 切请求、EP 切专家」，但这只是起点。真正决定性能的是三个问题：

1. **通信发生在哪里、频率多高**。TP 每层都有 all-reduce，通信量与 `batch_tokens × hidden_size × dtype_bytes` 成正比；PP 只传 stage 之间的激活（hidden states），但有空泡；DP 对 dense 模型几乎不通信，但对 MoE 有同步；EP 有 token dispatch/combine 的 all-to-all。
2. **互联带宽是什么**。TP 的每层 all-reduce 对时延非常敏感，官方明确建议放进高带宽域内（NVLink），跨节点时若只走 raw TCP socket 会非常低效（`docs/serving/parallelism_scaling.md:161-163`、`:219`）。同一文档也指出，如果节点内 GPU 没有 NVLink，或不均匀切分更合适，应优先 PP（`docs/serving/parallelism_scaling.md:23`）。
3. **KV cache 是否共享**。TP 把 KV head 切开（GQA 下还需要复制 head），同一 model replica 内的 rank 共同持有一份分布式 KV cache；DP 的每个副本有独立的 KV cache（`docs/serving/data_parallel_deployment.md:17`），因此前缀缓存、请求路由与容量规划都要按副本分别考虑。

本章的边界：它 **不关心**「一条 HTTP 请求如何路由到 API server」（见 [Ch 25 — 服务栈与 OpenAI 兼容 API](./25-serving-stack.md)），**不展开**多机 Ray/启动脚本与端口细节（Ch 30 的分布式部署部分，`guided`），**不深入** NCCL/DeepEP 的 kernel 实现（可转 `parallel/gpu_cuda` 与 `compilers/triton_source_deep_dive`）。它聚焦于切分规则、通信原语的语义、显存与通信账本，以及这些规则在 vLLM 源码里的落点。

## 先建立直觉

先看一个两层 Transformer block 在 TP=2 下如何工作。假设 hidden 维为 H，FFN 中间维为 F：

```text
输入 x [B, H]（每个 rank 都有同一份）

Layer 1: ColumnParallelLinear
  rank 0: W1_0 [F/2, H]  ->  h0 = gelu(x @ W1_0^T) [B, F/2]
  rank 1: W1_1 [F/2, H]  ->  h1 = gelu(x @ W1_1^T) [B, F/2]
  （不 all-gather，各自保留一段 F/2 的激活）

Layer 1: RowParallelLinear
  rank 0: W2_0 [H, F/2] + b2  ->  y0 = h0 @ W2_0^T + b2
  rank 1: W2_1 [H, F/2]       ->  y1 = h1 @ W2_1^T
  all-reduce(y0, y1)  ->  y = y0 + y1 [B, H]  （每个 rank 拿到相同完整结果）
```

再看四种并行放在一起的空间关系：

```text
              ┌─ TP 组（layer 内切权重，组内每层 all-reduce）
一次推理的  ──┤
一个副本     ├─ PP stage 0 ──► stage 1 ──► ... ──► stage P-1
              │   按层切分，stage 之间只传激活（P2P），micro-batch 填流水线
              │
              └─ EP（仅 MoE）：router 选专家 → dispatch 到专家所在 rank → combine
                   EP 组通常与 DP、TP 组合；EPLB 动态调负载

多次推理的副本：
  DP 组：副本 0（独立 KV）、副本 1（独立 KV）、...；前端按队列/load 路由
```

一张表先钉住四种并行的角色与源码入口：

| 维度 | 切什么 | 主要通信原语 | KV cache 形态 | 典型场景 | 源码入口 |
|---|---|---|---|---|---|
| TP | 每层线性层权重、attention head、vocab | 每层 all-reduce / all-gather | 同一副本内按 KV head 分片；GQA 可能复制 | 单节点 NVLink，模型放不下单卡 | `vllm/model_executor/layers/linear.py:447`、`:1722` |
| PP | Transformer 层（stage） | stage 间 P2P send/recv 激活 | 每个 stage 只缓存自己那几层的 KV | 跨节点、无 NVLink、切分不均匀 | `ParallelConfig.pipeline_parallel_size`（`vllm/config/parallel.py:252`）、`vllm/v1/worker/gpu/pp_utils.py:57` |
| DP | 模型副本 + 请求 | dense 模型各副本独立；MoE 需同步/dummy forward | 每个副本独立 KV | 单副本装得下，追求吞吐 | `ParallelConfig.data_parallel_size`（`vllm/config/parallel.py:259`）、`vllm/v1/engine/coordinator.py:23` |
| EP | MoE 的 routed experts | all-to-all / dispatch + combine | 专家权重分散；KV 仍按 attention 组切 | MoE 模型、专家数多、需要负载均衡 | `FusedMoEParallelConfig`（`vllm/model_executor/layers/fused_moe/config.py:1067`）、`vllm/distributed/eplb/eplb_state.py:357` |

`ParallelConfig` 的字段与拓扑公式要先记清。`world_size` 在 `vllm/config/parallel.py:542-543` 被定义为 TP×PP，并注明「it affects the number of workers we create」：

```text
# 源码节选：vllm/config/parallel.py:542-543
world_size: int = Field(init=False)
"""world_size is TPxPP, it affects the number of workers we create."""
```

计算处见 `vllm/config/parallel.py:1195-1203`：`world_size = pipeline_parallel_size × tensor_parallel_size × prefill_context_parallel_size`（PCP 默认 1）；当 `distributed_executor_backend == "external_launcher"` 时还会乘以 `data_parallel_size`（`:1201-1203`）。而跨 DP 的总 worker 规模在 `world_size_across_dp`（`:831-833`）中返回 `self.world_size * self.data_parallel_size`，属性 docstring 写的是 `across TP, PCP, PP, and DP`。在普通多卡 serving 场景，记住：**一个 engine core 的 worker 数通常由 TP×PP 决定，DP 是多个 engine core 副本**；具体进程数公式在 Ch 04 与 Ch 25 已展开。

`22_tp_sim.py` 的放置预算输出把这件事变成具体数字（真实运行结果，纯账本模拟）：

```text
== world size / 放置预算（公式示意）==
TP=1 PP=1 -> engine workers = TP*PP = 1
TP=4 PP=1 -> engine workers = TP*PP = 4
TP=8 PP=2 -> engine workers = TP*PP = 16
TP=2 PP=4 -> engine workers = TP*PP = 8
model=2.0 GiB TP=1 DP=1: weight/GPU=2.000 GiB, weight 总占用=2.000 GiB（DP 副本各自维护独立 KV cache）
model=2.0 GiB TP=4 DP=1: weight/GPU=0.500 GiB, weight 总占用=2.000 GiB（DP 副本各自维护独立 KV cache）
model=2.0 GiB TP=4 DP=2: weight/GPU=0.500 GiB, weight 总占用=4.000 GiB（DP 副本各自维护独立 KV cache）
model=2.0 GiB TP=8 DP=4: weight/GPU=0.250 GiB, weight 总占用=8.000 GiB（DP 副本各自维护独立 KV cache）
experts=64 EP=4 -> experts/rank=16 (整除=True)
experts=256 EP=8 -> experts/rank=32 (整除=True)
experts=256 EP=16 -> experts/rank=16 (整除=True)
```

读完这段输出应有两个直觉：

- **TP 降低单卡权重占用，不降低总权重占用**。TP=4 时每卡 0.5 GiB，但 4 张卡合计仍是 2 GiB；同时每卡能分到更多 KV cache 空间，因为权重占的显存少了。
- **DP 提高总权重占用与总 KV 容量**。DP=2 且 TP=4 时，8 张卡上放了两份各 2 GiB 的模型，总权重 4 GiB；换来的两个互不干扰的推理副本，各自拥有独立 KV cache。

## TP：线性层的两种切法与 all-reduce 时机

TP 的数学基础来自 Megatron-LM 的张量并行方法（Shoeybi 等，arXiv:1909.08053）。核心是把矩阵乘 `Y = X W^T` 拆成两种互补切法，使一个 MLP 的两层矩阵乘中间不需要通信。

### ColumnParallelLinear：按输出维切

`ColumnParallelLinear`（`vllm/model_executor/layers/linear.py:447`）把权重 `W [out, in]` 沿第 0 维（输出维）切成 `TP` 份，每个 rank 持有 `[out/TP, in]`。构造时 `output_size_per_partition = divide(output_size, tp_size)`（`:508`），因此要求 `out` 能被 `tp_size` 整除。

前向时，每个 rank 用同一份输入 `X [B, in]` 乘以自己的权重分片，得到 `[B, out/TP]`：

```text
# 源码节选：vllm/model_executor/layers/linear.py:630-645（ColumnParallelLinear.forward）
output_parallel = apply_flattened(apply, input_)
if self.gather_output and self.tp_size > 1:
    # All-gather across the partitions.
    output = tensor_model_parallel_all_gather(output_parallel)
else:
    output = output_parallel
```

默认 `gather_output=False`，这意味着输出保持分片。为什么默认不 gather？因为在 Transformer 的 MLP 中，`ColumnParallelLinear` 的输出紧接着是逐元素激活（如 GELU/SwiGLU），每个 rank 可以独立对自己的 `F/TP` 段做激活，然后直接送入下一层 `RowParallelLinear`。如果在这里先 all-gather 出完整 `F` 维激活，再从下一层按输入切，通信量会多一倍且没有收益。

`MergedColumnParallelLinear`（`linear.py:754`）把多个并列的输出矩阵（如 gate/up 两个投影）合并成一次 GEMM；`QKVParallelLinear`（`:1093`）进一步按注意力头切 Q/K/V。QKV 的切分要处理 GQA（grouped-query attention）：源码 `:1149-1154` 的逻辑是：

```text
# 源码节选：vllm/model_executor/layers/linear.py:1149-1154
self.num_heads = divide(self.total_num_heads, tp_size)
if tp_size >= self.total_num_kv_heads:
    self.num_kv_heads = 1
    self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
else:
    self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
    self.num_kv_head_replicas = 1
```

这段代码有两个约束：

- Q 头数 `total_num_heads` 必须能被 `tp_size` 整除，否则 `divide` 抛断言。
- 当 TP 比 KV 头数还大时（例如 8 个 KV head 配 TP=16），KV 头无法再切，只能每个 rank 持有 1 个 KV head 并让多个 rank 复制同一个 KV head（`num_kv_head_replicas = tp_size / total_num_kv_heads`）。这直接增加 KV cache 的复制量，也是 GQA 模型在大 TP 下的容量代价。

`VocabParallelEmbedding`（`vllm/model_executor/layers/vocab_parallel_embedding.py:213`）与 `ParallelLMHead`（`:601`）同理：词表维按 TP 切，embedding 查表后需要 all-reduce 或按 token 分片处理，LM head 输出 logits 时按 vocab 分片，最终采样前再聚合。

### RowParallelLinear：按输入维切

`RowParallelLinear`（`vllm/model_executor/layers/linear.py:1722`）把权重 `W [out, in]` 沿第 1 维（输入维）切成 `TP` 份，每个 rank 持有 `[out, in/TP]`，`input_size_per_partition = divide(input_size, tp_size)`（`:1777`）。前向时，每个 rank 取自己对应的输入分片（如果上游已经是分片，`input_is_parallel=True` 直接使用；否则用 `split_tensor_along_last_dim` 重新切分），算出 `[B, out]` 的部分和，然后做 `tensor_model_parallel_all_reduce`（`:1888`）：

```text
# 源码节选：vllm/model_executor/layers/linear.py:1868-1892（RowParallelLinear.forward，节选）
if self.input_is_parallel:
    input_parallel = input_
else:
    split_input = split_tensor_along_last_dim(input_, num_partitions=self.tp_size)
    input_parallel = split_input[self.tp_rank].contiguous()

bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
apply = partial(self.quant_method.apply, self, bias=bias_)
output_parallel = apply_flattened(apply, input_parallel)
if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(output_parallel)
```

这里有一个容易被忽略的正确性细节：**bias 只在 rank 0 加**（`self.tp_rank > 0` 时 `bias_ = None`）。若每个 rank 都加完整 bias，all-reduce 会把 bias 求和 `TP` 次；只在 rank 0 加，all-reduce 后每个 rank 得到 `sum(partial) + bias`，恰好一次。源码注释在 `:1885-1886` 明确写出这个原因。

另一个细节是 `reduce_results` 开关：某些场景（例如最后输出需要 gather 时）可能关闭归约，由调用方另行处理。默认开启，因此 RowParallelLinear 的末端就是 TP 的通信点。

### 两层 MLP 的组合与模拟验证

把 Column 与 Row 串起来就是标准 TP MLP：

```text
x [B, H]
  │  W1 按输出切（Column）
  ├─ rank r: x @ W1_r^T + b1_r → h_r [B, F/TP]
  │  激活：h_r = gelu(h_r)  （逐元素，无需通信）
  │  W2 按输入切（Row）
  ├─ rank r: h_r @ W2_r^T (+ b2 only r=0) → partial_r [B, H]
  └─ all_reduce(partial_r) → y [B, H]
```

`22_tp_sim.py` 用纯 torch 实现了 `unsharded_mlp`（参考实现）与 `tp_mlp`（按上述规则切分），在 batch=8、hidden=64、ffn=128 的随机张量上对拍 TP=1/2/4/8。真实输出：

```text
== TP=1..8: MLP 数值对拍 ==
tp=1  max_abs=0.000e+00 rel_l2=0.000e+00 allclose(atol=1e-5,rtol=1e-4)=True
tp=2  max_abs=7.153e-07 rel_l2=1.960e-07 allclose(atol=1e-5,rtol=1e-4)=True
tp=4  max_abs=5.960e-07 rel_l2=1.811e-07 allclose(atol=1e-5,rtol=1e-4)=True
tp=8  max_abs=7.153e-07 rel_l2=1.950e-07 allclose(atol=1e-5,rtol=1e-4)=True

== ColumnParallelLinear gather_output 对拍 ==
shape=(8, 128) max_abs=0.000e+00 allclose=True
```

为什么 TP=1 时 `max_abs=0.000e+00`，而 TP>1 时有约 `1e-7` 的误差？因为切分后各 rank 分别做矩阵乘，再做求和；浮点加法不满足结合律，求和顺序与未分片的一次完整 GEMM 不同。误差量级在 fp32 的机器精度附近，所以 `allclose` 通过，但**不能要求逐 bit 相等**。对需要 bit-exact 的场景（例如训练-推理对齐、严格回归），TP 切分会带来数值顺序变化，这是并行计算的固有属性。

同样要理解 `gather_output=True` 的对拍结果：把 4 个 rank 的 `[B, F/4]` 沿最后一维拼接，得到 `[B, F]`，与未分片 `B×F` 完全一致（max_abs=0）。`ColumnParallelLinear` 在需要完整输出（例如某些 logits 计算或非 TP 下游）时用 all-gather 完成拼接；否则保持分片。

### 真实失败例：不可整除与形状错配

vLLM 的切分假设维度可整除，且调用方必须把正确形状的输入送到 `RowParallelLinear`。demo 真实触发了两类错误：

```text
== 常见错误：切分维度不能整除 ==
divide(130,4) -> AssertionError: 130 is not divisible by 4

== 常见错误：把完整输入喂给按输入切分的 W2 ==
h(8, 128) @ W2_half.T(64, 64) -> RuntimeError: mat1 and mat2 shapes cannot be multiplied (8x128 and 64x64)
```

第一个错误来自 `vllm/distributed/utils.py:52` 的 `ensure_divisibility`：`assert numerator % denominator == 0, f"{numerator} is not divisible by {denominator}"`；`divide`（`:143`）返回整除结果。它提示你在选 TP 大小时，layer 的输出维度、attention head 数、vocab size、MoE intermediate size 等都要满足整除（或模型层做了 padding）。

第二个错误是手工调用时把完整 `h [8,128]` 直接乘了 `W2` 的一半 `[64,64]`。在真实 `RowParallelLinear` 中，如果 `input_is_parallel=False`，它会先按最后一维把输入切成两半，再把本 rank 的 `[8,64]` 送给自己的 `W2_half`；只有你绕过它手工调用、忘记切输入时，才会得到形状不匹配。这个失败例提醒：**TP 切分是成对契约**——上游 Column 输出分片，下游 Row 必须按输入分片消费；中间如果多做了一次 all-gather 或漏了切分，形状或数值就会出问题。

### 失败边界：attention head 与 GQA 的整除

`QKVParallelLinear` 的 `divide(self.total_num_heads, tp_size)` 意味着 Q 头数要能被 TP 整除。对于 12 头模型，TP=8 不整除，会在构造期失败；对于 32 头模型，TP=8 得到每 rank 4 个 Q 头。KV 头数少于 TP 时走复制分支（`num_kv_head_replicas > 1`），不会因 KV 头不整除而报错，但会增加 KV 的复制量。这是选 TP 大小时需要一起核对的：`total_num_heads % tp == 0`；如果 KV 头数小于 TP，应评估复制带来的 KV cache 容量损失。

## TP 通信量：一次 all-reduce 到底搬了多少字节

TP 的收益是显存与计算并行，代价是通信。通信账本从最基础的 all-reduce 开始。

设一次 all-reduce 的张量形状为 `[B, H]`、元素字节数为 `dtype_bytes`，则单次 all-reduce 的消息量（payload）是：

```text
payload = B × H × dtype_bytes
```

`22_tp_sim.py` 用 decode 版 batch=8、hidden=768、FP16（2 字节）计算：

```text
payload per all-reduce = B*H*2 = 12288 bytes
```

注意 8×768×2 = 12,288 B = 12 KiB，这里是字节数不是 token 数。一个 12 层、每层 2 次 row-parallel all-reduce（例如 attention 的 `o_proj` 与 MLP 的 `down_proj`）的模型，一个 decode step 共有 24 次 all-reduce。经典 ring all-reduce 的流量可以用两个量描述：

- **每个 rank 发送/接收的字节数**：`2 × (P-1)/P × payload`
- **所有链路加总的总流量**：`2 × (P-1) × payload`

Python 模拟输出（`ring_allreduce_bytes` / `allgather_bytes` 的实现即上述公式取整；真实 NCCL 可能因算法、拓扑与分块有差异，数值为估算）：

```text
== all-reduce 通信量模型（单步 decode batch=8, hidden=768, FP16）==
payload per all-reduce = B*H*2 = 12288 bytes
假设每层 2 次 row-parallel all-reduce（attention o_proj + MLP down_proj），12 层共 24 次
tp=1: per_ar_rank=0 B, per_ar_links=0 B; step_rank=0 B, step_links=0 B (0.000 MiB)
tp=2: per_ar_rank=12288 B, per_ar_links=24576 B; step_rank=294912 B, step_links=589824 B (0.562 MiB)
tp=4: per_ar_rank=18432 B, per_ar_links=73728 B; step_rank=442368 B, step_links=1769472 B (1.688 MiB)
tp=8: per_ar_rank=21504 B, per_ar_links=172032 B; step_rank=516096 B, step_links=4128768 B (3.938 MiB)

== all-gather（如 ColumnParallelLinear gather_output=True）==
tp=1: full=2048 B per_rank=0 B total_links=0 B
tp=2: full=2048 B per_rank=1024 B total_links=2048 B
tp=4: full=2048 B per_rank=1536 B total_links=6144 B
```

读这张账本时要注意四件事：

1. **TP=2 时每 rank 的字节数等于一次 payload**（公式 `2×(2-1)/2 = 1`），链路总流量是 `2×payload`；TP=4 时每 rank `1.5×payload`（18,432 B），总链路 `6×payload`（73,728 B）。随着 P 增大，每 rank 的通信量趋于 `2×payload`，但总链路流量线性增长。
2. **单步通信量是 `24 ×` 每层值**。TP=8 时一个 decode step 的总链路流量约 3.94 MiB（按上述 24 次 all-reduce 的假设，不含 all-gather、PP P2P、MoE all-to-all 与激活传输）。
3. **payload 随 token 数线性增长**。decode 的 B 通常是一个 step 的 token 数（每请求 1 token 或 spec decode 的少量 token）；prefill 的 B 可能是几千 token。假设 B=1024、hidden=768、FP16，则单次 all-reduce payload 约 1.5 MiB，乘 24 次就是 36 MiB 量级。这就是为什么 TP 的通信成本在长 prefill 或大 batch 时急剧上升，需要与计算重叠或减少跨节点 TP。
4. **all-gather 的公式不同**：每个 rank 需要接收 `full×(P-1)/P`，总链路 `full×(P-1)`。demo 中 `full=2048 B` 是 8×128×2（一小段 vocab/feature），TP=4 时每 rank 接收 1,536 B，总链路 6,144 B。gather_output=True 的列并行层会支付这笔额外通信；这也是默认不 gather 的原因。

在真实 vLLM 中，`GroupCoordinator.all_reduce`（`vllm/distributed/parallel_state.py:730`）会在 `world_size == 1` 时直接返回输入（`:745-746`），避免单卡时走通信路径。`_all_reduce_out_place`（`:753`）针对 TP 组还接入了 all-reduce-overlap：把通信切到通信 stream，与 microbatch 计算重叠（源码注释 `:754-763`），具体 DBO 行为依赖运行时，标 `guided`。这属于「用调度/流掩盖通信」，不是减少字节数。

## PP：按层切、micro-batch 与 bubble

### 基本模型

PP 把模型按层分成 `P` 个 stage，每个 stage 运行在一组 GPU 上（通常是 TP 的若干 worker）。stage 0 负责 embedding 与最前面若干层，stage 1 接续，以此类推，最后一个 stage 负责最后若干层与 LM head/采样。每个 stage 持有自己那几层的完整权重（在该 stage 的 TP 组内可能进一步切分）。

只有 PP=1 时没有流水线；PP>1 时，为了不让大部分 stage 空闲，调度器会把一个 batch 切成 `m` 个 micro-batch，依次送入 stage 0。经典的 GPipe 调度下，每个 micro-batch 沿 stage 前进，总时间槽为 `m + P - 1` 个 stage 时隙，其中 `m` 个时隙在干活，`P - 1` 个时隙是填充/排空的空泡。bubble 比例近似为：

```text
bubble_fraction = (P - 1) / (m + P - 1)
```

`22_tp_sim.py` 的 `pipeline_bubble_fraction` 输出（真实计算结果，纯公式）：

```text
== PP bubble（m microbatches）==
PP=1, m=8 -> bubble_fraction=0.000
PP=2, m=8 -> bubble_fraction=0.111
PP=4, m=8 -> bubble_fraction=0.273
PP=8, m=8 -> bubble_fraction=0.467
```

解读：

- `PP=2, m=8` 时 bubble 约 11%；`PP=4, m=8` 时约 27%；`PP=8, m=8` 时接近 47%。固定 m 时，stage 越多空泡越大。
- 增大 m 可以摊薄 bubble，例如 `PP=4, m=32` 时 `(3)/(35) ≈ 8.6%`。代价是同时处于流水线中的 micro-batch 更多，每个 micro-batch 的激活与 KV 活跃集合更大，峰值显存上升。这是 PP 的核心取舍：**用显存和调度复杂度换 bubble 的下降**。
- 另一个维度是 stage 间负载是否均衡。若每层计算量相同而 stage 层数分得均匀，各 stage 均衡；若模型有异构层（例如 MoE 层或不同 hidden 的 encoder/decoder），不均匀切分可能更合适，但也会带来等待。

### vLLM V1 里的 PP 不是「按层硬切」这么简单

在 vLLM V1，PP 通过 `pipeline_parallel_size` 配置，每个 stage 是一个 executor/worker 组。除了前向的 stage 间激活 P2P，V1 还有三项机制：

1. **micro-batch 切分**：`PPMicrobatchCap`（`vllm/v1/core/sched/pp_utils.py:14`）记录每个调度步骤允许的 micro-batch 上限；调度器在 `schedule()` 中按此限制把 token 预算拆成若干 microbatch，让流水线各 stage 都有活干。它把 Ch 13 的 token budget 与 PP 的流水线填充耦合在一起。
2. **采样 token 的广播/接收**：只有最后一个 stage 能算 logits 并采样，但前面的 stage 在后续 step 也需要知道采样结果（用于下一轮输入与 KV 更新）。`PPHandler`（`vllm/v1/worker/gpu/pp_utils.py:57`）为此维护 side stream 与 FIFO：源码 docstring 说明「Step T's recv is consumed at step T+pp_size via `get_prev_sampled_outputs`」，并用独立的 NCCL communicator 做 sampled-token broadcast，避免与 stage 间 hidden-state P2P 串行（`:57-66`）。`PendingRecv`（`:22`）保存待接收的 `sampled_tokens`/`num_sampled`。这条链路保证各 stage 在正确 step 拿到采样结果。
3. **激活与 KV 的局部性**：每个 stage 只保存自己那几层的 KV cache。因此 PP 的 KV 容量不是「所有卡共享的池」，而是每个 stage 上按本 stage 层数计算的局部预算。做总容量规划时，要把各 stage 的 KV 容量加起来；如果 stage 层数不均，容量与服务能力也会不均。

PP 的通信量账本与 TP 完全不同：stage 之间每次传递的是 hidden states `[num_tokens, hidden]`（加上少量元数据），走 P2P send/recv，不经过每层的 all-reduce。对于 8 层、hidden=768 的模型，如果 hidden 在 PP=2 间传一次，payload 约 `tokens × 768 × 2` 字节；相比 TP 每层 all-reduce，通信频次少很多。但当 TP 与 PP 组合时，每个 stage 内部仍然有自己的 TP all-reduce，因此「TP×PP」是两种通信的叠加。

### 跨节点与互联选择

官方 `docs/serving/parallelism_scaling.md` 给出的经验规则非常直接：

- 单机多卡、模型单卡装不下但节点内放得下：用 TP（`tensor_parallel_size=4` 等）（`:8`）。
- 多机多卡：TP 设为每节点 GPU 数，PP 设为节点数（`:9`）。例如 2 节点、每节点 8 卡，用 TP=8、PP=2。
- 节点内 GPU 没有 NVLink（例如 L40S），或 GPU 数不能均匀切分模型：优先 PP（`:23`）。PP 的 stage 间通信沿节点边界也可接受，不需要每层 all-reduce 都跨越慢速链路。
- 如果日志里看到 `[send] via NET/Socket`，说明 NCCL 退回到了 TCP socket，跨节点 TP 的效率会差（`:219`），排查时应检查 NCCL 拓扑与网络配置。

一句话总结：**TP 喜欢高带宽、低时延的域内互联；PP 喜欢把通信放到 layer 边界之外，用流水线掩盖延迟；两者组合决定 world size = TP×PP。**

## DP：请求副本、独立 KV 与协调开销

### dense 模型：复制换吞吐

数据并行（DP）为每个副本运行一份完整模型，副本之间不切权重、不做每层 all-reduce。每个 DP rank 是一个独立的「core engine」进程，与前端通过 ZMQ 通信；一个 DP engine 内部可以再有 TP 个 GPU worker（`docs/serving/data_parallel_deployment.md:13`）。

DP 的收益与代价都很直观：

- **收益**：总吞吐近似随副本数线性增长；请求之间互不干扰；每个副本有独立的调度器与 KV cache；前缀缓存命中分布好的负载（相似 prompt）可以被定向路由到同一副本，提高缓存收益（`docs/serving/data_parallel_deployment.md:17`）。
- **代价**：权重与 KV 容量都复制 `DP` 份。demo 中 model=2 GiB、TP=4、DP=2 时，每 GPU 权重 0.5 GiB，但总权重 4 GiB；KV cache 也是每副本一份，不能跨副本共享。
- **部署形态**：可以是内部负载均衡（一个 HTTP 入口、`--data-parallel-size=4`，由 API server 路由）或外部负载均衡（每个 rank 单独 `vllm serve`，外部 LB 分发）。两者都依赖 `--max-num-seqs` 等参数的理解：`--max-num-seqs` 是按 DP rank 生效，而 admission control 的 `--max-num-queued-reqs`/`--max-num-queued-tokens` 是整台服务器范围（`docs/serving/data_parallel_deployment.md:34-36`）。配置容量时不要把这两个口径混在一起。

### MoE 模型：DP 不是完全独立

当模型是 MoE 时，DP 副本之间并不完全独立。专家层权重会被切到 `DP × TP` 的 expert 组（默认走 TP，或设置 `--enable-expert-parallel` 走 EP），因此专家计算需要跨 rank 通信。官方文档明确写道：当一个 rank 有请求在跑时，其他没有请求的 rank 也要执行 **dummy forward**，以保证所有 rank 的专家层集体通信同步；这由独立的 DP Coordinator 进程协调，每 N 步做一次 collective 判断是否可以一起暂停（`docs/serving/data_parallel_deployment.md:15`）。

vLLM 0.35.0 的代码对应点：

- `DPCoordinator`（`vllm/v1/engine/coordinator.py:23`）与 `DPCoordinatorProc`（`:160`）：维护 DP 请求波次（request wave）、running/paused 状态，并在引擎之间广播 `START_DP_WAVE`，让空闲引擎在收到新请求或唤醒消息时进入同步运行态。启动时前端最多等待 120 秒（默认 `--data-parallel-coordinator-startup-timeout-seconds`）获取 coordinator 的 ZMQ 地址。
- `sync_cudagraph_and_dp_padding`（`vllm/v1/worker/gpu/dp_utils.py:49`）：在每步前同步各 DP rank 的 batch descriptor、padding 与 CUDA graph 模式。它构造一个 `torch.zeros(7, dp_size, dtype=torch.int32, device="cpu")`，把本 rank 的 `num_tokens`、`cg_mode`、`uniform_token_count`、`max_query_len`、`num_reqs` 等写入对应列，再调用 `get_dp_group().cpu_all_reduce_(tensor)`（`:80`）做 host 侧归约，让所有 rank 对齐到一个一致的执行计划。如果各 rank 独立选择不同 CUDA graph 形状，复现/调度会不一致，因此需要这一步。该路径主要在 GPU/CUDA graph 场景下有意义，标 `guided`。
- 当 `DP` 与 `TP` 组合时，专家集体通信组的大小是 `DP × TP`（或启用 EP 后的 EP 组），这就是文档中的 `EP_SIZE = TP_SIZE × DP_SIZE`（`docs/serving/expert_parallel_deployment.md:76`）。

### DP 的选择与容量账本

DP 适合「模型单个 replica 装得下，瓶颈是吞吐或并发」的场景，尤其适合 dense 模型；对 MoE，DP 可与 EP 组合，但必须接受协调、dummy forward、负载不均与跨副本显存开销。一个简单判断：如果要降低单请求延迟/单卡权重压力，先看 TP/PP；如果要提高总吞吐且单副本有余量，看 DP；如果是 MoE 专家权重太大或希望把专家集中到少数卡，看 EP。

## EP：MoE 专家并行与 EPLB

### Router、top-k 与专家放置

MoE 层把一个 token 的 FFN 替换成多个「专家」FFN，由 router 给每个专家打分，选 top-k 个专家计算，再按路由权重加权求和。纯 torch toy 在 `23_quant_demo.py` 里有类似模拟（本章只引用其拓扑直觉）：4 个 token、8 个专家、top_k=2 时，各 token 选中的专家集合可能高度重叠，导致某些专家过载、某些闲置。

EP 的切分对象是这些专家。启用方式：

- CLI/`LLM` 配置 `--enable-expert-parallel` / `ParallelConfig.enable_expert_parallel`（`vllm/config/parallel.py:308`）。
- 配置解析在 `FusedMoEParallelConfig`（`vllm/model_executor/layers/fused_moe/config.py:1067`）。`make`（`:1188`）中，`use_ep = dp_size_ * pcp_size_ * tp_size_ > 1 and vllm_parallel_config.enable_expert_parallel`（约 `:1269-1274`）；启用 EP 后，`ep_size = tp_size`（`:1302`），并把 `tp_size=1`、`ep_rank=tp_rank`（`:1303-1314`），含义是：在 EP 模式下，每张卡持有完整的若干专家（而不是每个专家的权重再按 TP 切），专家并行度等于原本的 TP/DP 组合规模。
- 官方文档公式 `EP_SIZE = TP_SIZE × DP_SIZE`（`docs/serving/expert_parallel_deployment.md:76`）。例如 `--data-parallel-size 4 --tensor-parallel-size 2 --enable-expert-parallel` 的专家并行度为 8。

demo 的专家数整除模拟输出：

```text
experts=64 EP=4 -> experts/rank=16 (整除=True)
experts=256 EP=8 -> experts/rank=32 (整除=True)
experts=256 EP=16 -> experts/rank=16 (整除=True)
```

EP 的执行流程（`guided`，多卡）：

```text
tokens [T, H]
  │ router logits -> top_k expert ids + weights
  ▼
dispatch / all-to-all：按 expert 归属把 token 发到持有该 expert 的 rank
  ▼
各 rank 对自己本地的 expert 做 grouped GEMM（只算被路由到的 token）
  ▼
combine / all-to-all：把各 expert 输出送回原 token 所在 rank，按 top_k 权重加权求和
```

通信后端由 `--all2all-backend` 选择，`docs/serving/expert_parallel_deployment.md` 的 Backend Selection Guide 列出 `allgather_reducescatter`、`deepep_high_throughput`、`deepep_low_latency`、`mooncake_ep`、`flashinfer_nvlink_one_sided` 等；这些依赖 DeepEP、NCCL、Mooncake 等外部库与网络，本机无法实测，全部 `guided`。对 prefill 主导与 decode 主导的工作负载，低延迟与高吞吐后端的选择不同。

### EPLB：逻辑专家与物理专家

MoE 的路由分布通常不均匀：热门专家会被更多 token 选中，冷门专家可能长期空闲。EP 均匀切分只能保证「容量均匀」，不能保证「负载均匀」。EPLB（Expert Parallel Load Balancing）在专家数之外引入冗余专家（redundant experts），在运行时根据负载把逻辑专家重新映射到物理专家/rank，必要时复制热门专家、迁移冷门专家。

vLLM 0.35.0 的入口：

- `EplbState`（`vllm/distributed/eplb/eplb_state.py:357`）：保存每个专家层的逻辑/物理映射与负载统计；`rearrange`（`:968`）根据负载重排专家放置，并触发权重迁移。
- 配置 `--enable-eplb` 对应 `ParallelConfig.enable_eplb`。`ParallelConfig` 校验要求 `enable_expert_parallel=True` 且平台支持 EPLB，否则抛 `ValueError`（`vllm/config/parallel.py:731-742`）。源码注释指出 EP 组跨 TP×PCP×DP，EPLB 需要 TP/PCP/DP 至少一个大于 1。
- 专家放置策略在 `ExpertMapManager`（`vllm/model_executor/layers/fused_moe/expert_map_manager.py:152`）中处理，支持 `linear` 与 `round_robin` 等策略；`RoutedExperts.local_num_experts`（`vllm/model_executor/layers/fused_moe/routed_experts.py:141`）与实际权重参数对应。`FusedMoEFactory` 在构造阶段创建 `ExpertMapManager` 与 `RoutedExperts`（`vllm/model_executor/layers/fused_moe/layer.py:95`、`:152` 返回 `MoERunner`；0.35.0 中不再有单独的 `FusedMoE` 类，权重在 `RoutedExperts`、执行编排在 `MoERunner`）。
- 共享专家（shared experts）在 `SharedExperts`（`vllm/model_executor/layers/fused_moe/runner/shared_experts.py`）中单独处理；`determine_expert_counts`（`layer.py:74` 附近）把 fused shared experts 与 routed experts 分开计数，因此 EP 的专家分摊针对 routed experts，shared experts 不按同样方式分散。

EPLB 的取舍是：用额外显存（冗余专家副本）和重排开销（迁移权重、暂停/同步）换专家负载均衡与尾延迟下降。是否开启取决于路由偏斜程度与可用显存；`guided`，需在多卡 MoE 环境观察 `EplbState` 的负载统计与迁移行为。

## 底层机制：`GroupCoordinator` 与进程拓扑

vLLM 把所有并行通信收敛到 `GroupCoordinator`（`vllm/distributed/parallel_state.py:427`）。它封装 PyTorch `ProcessGroup`，提供 `all_reduce`（`:730`）、`all_gather`（`:773`）、send/recv 等接口，并保存组内 rank、world size、unique name 与 communicator。配套的全局查询函数有：

| 函数 | 位置 | 返回的组 |
|---|---|---|
| `get_tp_group()` | `vllm/distributed/parallel_state.py:1613` | 张量并行组 |
| `get_pp_group()` | `:1665` | 流水线并行组 |
| `get_dp_group()` | `:1702` | 数据并行组 |
| `get_ep_group()` | `:1710` | 专家并行组 |

初始化在 `initialize_model_parallel`（`:2131`），由一个分布式环境中的全局 rank 网格切分出各子组。关键实现细节：

- `all_reduce` 在 `self.world_size == 1` 时直接返回输入，不调用通信（`:745-746`）。因此单卡或 TP=1 时不需要额外的设备通信。
- 它区分 `torch.ops.vllm.all_reduce` 自定义算子路径与 `_all_reduce_out_place` 路径（`:748-753`），后者在 TP 组上可参与 DBO（dual-batch overlap）通信/计算重叠。对 compile 后的图，自定义 op 让通信也能被图捕获（Ch 24 展开）。
- `all_gather` 同样在 `world_size == 1` 时跳过（`:775-776`），并检查 `dim` 合法性；实际调用 `_all_gather_out_place`。这解释了为什么 `ColumnParallelLinear` 在 TP=1 时不会触发通信，以及为什么优化中会尽量把 all-gather 推迟到真正需要完整张量的边界。

把 `GroupCoordinator` 与 `ParallelConfig` 连起来看：

```text
ParallelConfig:
  tensor_parallel_size = TP
  pipeline_parallel_size = PP
  data_parallel_size = DP
  enable_expert_parallel = bool

world_size = TP × PP        （一个 engine core 内的 worker 数）
world_size_across_dp = world_size × DP   （跨所有 DP 副本的总 worker 数）

组：
  TP group：同一 stage、同一 DP 副本内的 TP 个 rank，做每层 all-reduce / all-gather
  PP group：跨 stage 的 PP 个 stage，做激活 send/recv 与 sampled-token 广播
  DP group：跨副本的 DP 个 core engine，做 load stats/同步（MoE 需 dummy forward）
  EP group：MoE 的 expert 组，通常横跨 DP×TP，做 all-to-all dispatch/combine
```

注意一个容易混淆的点：`ParallelConfig.world_size` 的注释是「TPxPP」，而 `world_size_across_dp` 才乘上 DP（`parallel.py:831-833`）。如果你在源码里看到 `world_size` 被用于创建 worker，它是每个 engine core 的本地 worker 数；DP 的多个 core engine 由上层（`EngineCoreClient`/API server/DPCoordinator）管理。跨 DP 的专家通信则通过更高层的组（EP 组横跨 DP 与 TP）实现，这就是文档中「当 TP 与 DP 组合时，专家层形成大小为 `DP × TP` 的组」（`docs/serving/data_parallel_deployment.md:15`）与 `FusedMoEParallelConfig` 中 `ep_size = tp_size`（flatten 后）的对应关系。

## 对比与取舍

| 维度 | TP | PP | DP | EP |
|---|---|---|---|---|
| 切分对象 | 层内权重/头/vocab | 模型层（stage） | 模型副本 | MoE routed experts |
| 权重单卡占用 | `1/TP`（加上复制/对齐） | 按 stage 层数 | 完整模型 | 每个专家不再 TP 切；专家按 EP 分 |
| KV cache | 同副本按 KV head 分片，GQA 可能复制 | 每个 stage 只存本 stage 层 | 每个副本独立一份 | attention 侧仍按 TP/DP；专家权重分散 |
| 主要通信 | 每层 all-reduce/all-gather | stage 间 P2P 激活 | dense 几乎无；MoE 需 dummy/同步 | all-to-all dispatch/combine |
| 通信频次 | 高（每层） | 低（每 stage 一次） | 低（同步/负载信息） | 中高（每 MoE 层 token 分发） |
| 对互联要求 | NVLink/高带宽域内最优 | 跨节点也可 | 无强要求（同步除外） | NVLink/RDMA/DeepEP 视后端 |
| 主要收益 | 单层切分、降单卡权重与延迟 | 跨节点装大模型、拓扑灵活 | 吞吐线性扩展 | MoE 专家显存分散、专家并行 |
| 主要代价 | 通信量、GQA KV 复制、维度整除 | bubble、激活显存、stage 不均衡 | 权重/KV 复制、负载均衡、MoE 同步 | all-to-all、热点专家、EPLB 迁移 |
| 典型组合 | 单节点 8 卡 TP=8 | 多节点 TP=8 PP=2 | DP=4 TP=2 | EP=8 + DP/TP |

选型时按顺序问四个问题：

1. **模型能不能放进单个 replica？** 不能：先 TP（节点内）再 PP（跨节点）；能：优先考虑 DP 扩吞吐。
2. **节点内有没有 NVLink/高带宽？** 有：TP 可行；没有：更多依赖 PP 或把 TP 限制在节点内。
3. **模型是不是 MoE，专家数是否远大于可放下的副本数？** 是：EP + EPLB 可显著降专家显存与负载不均；同时要接受 all-to-all 与后端依赖。
4. **瓶颈是首 token 延迟、单请求速度，还是总吞吐？** 延迟/内存受限更偏 TP/PP；吞吐受限更偏 DP；MoE 吞吐与长尾更偏 EP/EPLB。

## 踩雷集锦

1. **错误直觉**：任意 hidden size、head 数、FFN 中间维都能用任意 TP 大小切分，vLLM 会自动补 padding。**正确认识**：`ColumnParallelLinear`/`RowParallelLinear`/`QKVParallelLinear` 通过 `divide()` 要求相关维度可整除（`vllm/distributed/utils.py:143`），demo 中 `divide(130,4)` 真实抛出 `AssertionError: 130 is not divisible by 4`。部分模型/MoE 对 intermediate size 有 padding 配置，但那是模型特定处理，不是「任意 TP 都行」。

2. **错误直觉**：`ColumnParallelLinear` 每次都应该 `gather_output=True`，这样下一层拿到的就是完整激活。**正确认识**：默认 `gather_output=False`，让输出保持 `F/TP` 分片，直接进入逐元素激活和 `RowParallelLinear` 的输入分片；在这一步 all-gather 会额外增加通信，且破坏「Column → Row 不通信」的 TP 设计。只有需要完整输出（如某些 logits/特征拼接）时才 gather。

3. **错误直觉**：TP 切分后 all-reduce 的结果应该和未分片结果逐 bit 相等。**正确认识**：浮点加法顺序变化会带来约 1e-7 量级的差异（demo 中 TP=2/4/8 的 `max_abs` 约 `7e-7`，`allclose` 通过）。TP 是数值近似一致，不是 bit-exact；对严格回归要用 `atol/rtol` 判断，不能直接比较张量相等。

4. **错误直觉**：PP 的 stage 越少越好，或者 PP 可以像 TP 一样每层并行。**正确认识**：PP 按层切、stage 间传激活，固定 micro-batch 数时 stage 越多 bubble 越大（demo：PP=8、m=8 时 bubble≈46.7%）；而增大 m 降低 bubble 会抬高激活峰值显存。PP 也需要 `PPMicrobatchCap` 与 `PPHandler` 协调采样广播，不是简单的 `model_layers // PP` 静态切分。

5. **错误直觉**：DP 就是「复制几份模型，互相完全独立」，MoE 时也一样。**正确认识**：dense 模型下 DP 副本基本独立，但 KV cache 与权重都按副本复制；MoE 模型下各 rank 的专家层需要全局同步，空闲 rank 也要执行 dummy forward，由 `DPCoordinator` 协调 request wave，`sync_cudagraph_and_dp_padding` 用 `cpu_all_reduce_` 对齐各 rank 的 batch/cudagraph 选择（`vllm/v1/worker/gpu/dp_utils.py:49`、`:80`）。忽略这些同步会在多卡 MoE 上出现挂起或形状不一致。

6. **错误直觉**：EP 把专家平均分给每张卡就完成了负载均衡。**正确认识**：router 的专家选择通常有热点，`top_k` 会让热门专家收到远多于平均的 token；EP 只提供容量切分，负载均衡要靠 EPLB（冗余专家、`EplbState.rearrange`、`--enable-eplb`，且要求 `--enable-expert-parallel`）。此外 all-to-all 的通信后端与网络拓扑会显著影响 EP 的实际收益。

7. **错误直觉**：TP 的 all-reduce 通信量只与模型层数/hidden 有关，和 batch 无关。**正确认识**：每次 all-reduce payload = `num_tokens × hidden × dtype_bytes`，随每步 token 数线性增长；单步总通信还要乘上每层 all-reduce 次数。prefill 的大 token 数会让 TP 通信量远高于 decode，这也是长上下文/大 batch 需要关注跨节点 TP 的原因。

## 进阶：再往深一层

### Ring all-reduce 的推导与延迟模型

为什么经典 ring all-reduce 每 rank 的通信量是 `2(P-1)/P × payload`？把 tensor 切成 `P` 块，先做 reduce-scatter：每一轮 rank 把自己的块发给下一个 rank、接收上一个 rank 的块并累加，经过 `P-1` 轮后每个 rank 拥有一个完整归约块；再做 all-gather：`P-1` 轮把各自块传遍全环。两个阶段每 rank 发送 `(P-1)/P × payload`，合计 `2(P-1)/P × payload`；全环链路每轮有 `P` 条边、每条边传输一个块的量，两个阶段总链路流量为 `2(P-1) × payload`。

如果考虑延迟项，粗略模型为：

```text
T_allreduce ≈ 2(P-1)·α + [2(P-1)/P] · payload / BW
```

其中 `α` 是每步通信的固定延迟，`BW` 是链路带宽。这两项解释了为什么不能一味增大 P：`α` 项随 P 线性增长，`payload/BW` 项在 P 大时趋于 `2·payload/BW`，但总链路带宽竞争与拓扑拥塞会让实际成本更高。TP 的 all-reduce 每层都要发生，延迟项被层数放大；因此跨节点 TP 的 `α` 往往无法被计算掩盖。PP 的 P2P 只在 stage 边界发生，虽然有 bubble，但通信次数与频率低得多。

### GQA、KV head 复制与 TP 的容量反直觉

在 `QKVParallelLinear` 中，如果 `tp_size > total_num_kv_heads`，KV head 会被复制（`num_kv_head_replicas`）。例如 8 个 KV head、TP=16 时，每 2 个 rank 复制同一个 KV head：

```text
每 rank 的 KV head 数 = 1
复制因子 = 16 / 8 = 2
总 KV head 存储 = 16 份，而模型原始只有 8 个 KV head
```

这意味着在大 TP 下，KV cache 的总存储可能不降反升（相对于理想的按 head 切分）。选 TP 时要把 `total_num_kv_heads` 与 `tp_size` 一起看：TP 应尽量不超过 KV head 数，或接受复制带来的 KV 容量损失。这一细节在 MQA（1 个 KV head）或 GQA（少量 KV head）模型上尤其重要，也是「TP 越大显存越省」直觉的边界。

### EP 路由、逻辑专家与物理专家的再思考

MoE 的 EP 有三层映射：

1. **逻辑专家**：checkpoint 中定义的专家编号，按模型语义用于 router 的 top-k。
2. **物理专家**：实际存放在某张卡上的权重副本；一个逻辑专家可以对应多个物理副本（redundant experts），也可以在不同步时被迁移。
3. **rank 归属**：EP 组中的某张卡持有哪些物理专家，由 `ExpertMapManager` 的放置策略（linear/round_robin）与 EPLB 的重排决定。

`FusedMoEFactory`/`MoERunner`/`RoutedExperts` 的分工（vLLM 0.35.0）是：`RoutedExperts` 持有专家权重参数与量化方法（`routed_experts.py:81`），`MoERunner` 编排 router、dispatch、shared experts 与 combine（`vllm/model_executor/layers/fused_moe/runner/moe_runner.py:240`），`ExpertMapManager` 计算全局到本地的 expert 映射。注意 `vllm/model_executor/layers/fused_moe/layer.py:95` 的 `FusedMoEFactory` 返回 `MoERunner`，0.35.0 已把旧教程中单一的 `FusedMoE` 类拆成这套组合结构；读旧版源码笔记时不要按旧类名查找。

EPLB 的重排不是免费的：它需要在运行时收集负载（`EplbState` 中的统计与 all-reduce）、计算新映射、迁移权重、同步各 rank，并可能触发 CUDA graph/compile 形状变化。它适合路由偏斜明显、运行时间长的服务型工作负载；对短请求或专家负载本身均匀的任务，额外复杂度可能不划算。

### 与 CUDA graph / compile 的交互

多卡路径与编译强相关：

- `GroupCoordinator` 的 `all_reduce` 支持 `torch.ops.vllm.all_reduce` 自定义 op（`parallel_state.py:748-750`），这样在 `torch.compile` 捕获的图中通信也是一个节点，能参与图切分与 CUDA graph 捕获（Ch 24）。
- `sync_cudagraph_and_dp_padding`（`dp_utils.py:49`）在 DP 场景中同步 `cg_mode` 与 padding 后的 `num_tokens`；如果各 rank 选不同大小的 cudagraph，相同 batch 的执行路径会分叉，导致集体通信死锁或结果错误。这一点在 GPU 上标 `guided`，但它解释了为什么 DP 不仅是「复制请求」，还要有 host 侧 collective 协调。
- PP 的 sampled-token broadcast 使用 side stream 与独立 NCCL communicator（`pp_utils.py:57-66`），也是为了避免通信与计算/其他 P2P 串行化。

### 进程数、端口与部署的链接

普通单节点 `vllm serve` 的 worker 数由 `TP×PP` 决定（`parallel.py:542-543`）；DP 则是多个 core engine 进程，若再叠加 API server 进程，总进程数还要加上 EngineCore/前端进程（Ch 04 的进程模型与 Ch 30 的分布式部署展开）。`world_size_across_dp = world_size × DP`（`parallel.py:831-833`）是跨 DP 的总 worker 数。做资源规划时，把「GPU 数 = TP×PP×DP」先算清楚，再检查每个 engine 的 KV cache 容量与并发，避免出现「卡够但队列打满」或「DP 很多但 admission control 把总请求卡死」的配置问题。

## 动手练习

1. **切分维度与报错实验**：修改 `ml/vllm/code/22_tp_sim.py`，把 `hidden=64` 改成 `hidden=65` 并尝试 `tp=2`，或把 `ffn=128` 改成 `130` 再 `tp=4`，观察 `ColumnParallelLinear`/`RowParallelLinear` 的 `AssertionError`；再把 `ffn` 改成 132，验证 TP=4 可以正确对拍。写出哪些维度需要被 TP 整除。
2. **prefill 与 decode 的 TP 通信量对比**：基于本章公式，分别计算 `B=8`（decode 一步）与 `B=1024`（prefill 一步）、hidden=768、FP16、12 层×2 次 all-reduce 时，TP=2/4/8 的 `step_links` 与 MiB 数。修改 `22_tp_sim.py` 中的 `batch` 参数运行验证，并解释为什么长 prefill 下跨节点 TP 更昂贵。
3. **PP bubble 与 micro-batch**：计算 PP=4 时使 bubble < 10% 所需的最小 `m`；再用 `pipeline_bubble_fraction` 验证。思考：如果把 m 从 8 提到 32，激活显存与 KV 峰值会如何变化？为什么不能无限增大 m？
4. **DP 与 EP 放置账本**：假设模型 2.8 GiB FP16、32 个专家、集群 8 张 GPU，分别计算 `TP=4,DP=1`、`TP=2,DP=2`、`TP=4,DP=2`（需 8 卡）下的权重/GPU 与总权重，以及 `EP=8` 时每个 rank 分到多少专家。比较哪种组合的 KV 容量最大、哪种的专家显存最少。
5. **模拟 RowParallelLinear 的 bias 语义**：在 `row_parallel_linear` 中故意让每个 rank 都加 bias，比较与参考实现的差异；证明为什么 bias 只能在 rank 0 加。再试 `input_is_parallel=False` 与 `True` 两种调用，确认数值一致。

## 本章重点整理

- 四种并行：TP 切层内权重（每层 all-reduce/all-gather）；PP 切层（stage 间 P2P + micro-batch）；DP 复制副本（独立 KV；MoE 需同步）；EP 切 MoE routed experts（all-to-all/EPLB）。
- `ParallelConfig.world_size = TP × PP`（`vllm/config/parallel.py:542-543`，计算见 `:1195-1203`）；`world_size_across_dp = world_size × DP`（`:831-833`）；一个 engine core 的 worker 数由 TP×PP 决定，DP 是多个 core engine。
- `ColumnParallelLinear` 按输出维切，默认不 gather；`RowParallelLinear` 按输入维切，末端 `tensor_model_parallel_all_reduce`，bias 只在 rank 0 加；QKVParallelLinear 按 head 切并处理 GQA 的 KV head 复制（`linear.py:1149-1154`）。
- 切分要求维度可整除（`divide()`/`ensure_divisibility`，`vllm/distributed/utils.py:52`、`:143`）；不可整除会真实抛 `AssertionError`；输入/权分片不匹配会抛 GEMM 形状 `RuntimeError`。
- TP 数值一致是近似（finite precision + 求和顺序），demo 中 TP=2/4/8 的 `max_abs≈7e-7`，不是 bit-exact。
- 单次 all-reduce payload = `num_tokens × hidden × dtype_bytes`；ring all-reduce 每 rank `2(P-1)/P × payload`、链路总流量 `2(P-1) × payload`；all-gather 每 rank `(P-1)/P × full`、总链路 `(P-1) × full`。
- PP 的 GPipe bubble 公式 `(P-1)/(m+P-1)`；V1 用 `PPMicrobatchCap` 与 `PPHandler` 处理 micro-batch 与 sampled-token 广播；跨节点/无 NVLink 优先 PP。
- DP 每副本一份模型与独立 KV；MoE 需要 dummy forward 与 `DPCoordinator`（`vllm/v1/engine/coordinator.py:23`）、`sync_cudagraph_and_dp_padding`（`vllm/v1/worker/gpu/dp_utils.py:49`）；`--max-num-seqs` 按 DP rank 生效，admission limit 按整机算。
- EP 的 `FusedMoEParallelConfig`（`fused_moe/config.py:1067`）在启用 EP 时设置 `ep_size = tp_size`（`:1302`）、`use_ep=True`；官方公式 `EP_SIZE = TP_SIZE × DP_SIZE`；EPLB 用逻辑/物理专家与冗余副本均衡热点，要求 `--enable-expert-parallel`（`parallel.py:731-742`）。
- 0.35.0 的 MoE 组合：`FusedMoEFactory` 返回 `MoERunner`，`RoutedExperts` 持权重，`ExpertMapManager` 管映射，`SharedExperts` 单独处理。

## 自我检核

- [ ] 不看源码，能否画出 ColumnParallelLinear → 激活 → RowParallelLinear 的数据流，并指出 all-reduce 发生在哪一步？为什么中间不需要 all-gather？
- [ ] `RowParallelLinear` 的 bias 为什么只在 rank 0 加？如果在每个 rank 都加，all-reduce 后结果会多出什么？
- [ ] 给定 12 个 Q head、4 个 KV head、TP=8，`QKVParallelLinear` 会如何切 Q 与 KV？`num_kv_head_replicas` 是多少？如果 TP=16，为什么 Q 头数会导致构造失败？
- [ ] `divide(130, 4)` 的真实错误是什么？请再举出两个在 TP 选型中可能触发整除失败的位置。
- [ ] 计算一次 `B=64, hidden=768, FP16` 的 all-reduce payload；TP=4 时每 rank 与总链路的字节数分别是多少？如果有 24 次/step，总量是多少 MiB？
- [ ] 为什么 TP 切分后需要 `allclose` 而不是 `torch.equal`？误差来源是什么？
- [ ] 推导 PP 的 bubble 公式；PP=4、m=8 与 PP=4、m=32 的 bubble 分别是多少？增大 m 的代价是什么？
- [ ] `ParallelConfig.world_size` 与 `world_size_across_dp` 的区别是什么？在 `TP=8, PP=2, DP=4` 时，它们各等于多少？
- [ ] DP 下的 MoE 为什么需要 dummy forward？`DPCoordinator` 与 `sync_cudagraph_and_dp_padding` 分别解决什么问题？
- [ ] EP 的 `EP_SIZE` 如何计算？启用 `--enable-expert-parallel` 后 `FusedMoEParallelConfig.make` 把 `tp_size` 与 `ep_size` 设成什么？
- [ ] EPLB 解决的是「专家容量不均」还是「专家负载不均」？它为什么要求 EP 已开启，并带来哪些额外开销？
- [ ] 面试题：一个 70B dense 模型，单节点 8×80GB GPU（NVLink）放不下，集群有 2 个节点、节点间 IB。请给出 TP/PP 组合、理由以及单步通信与 bubble 的粗略账本。

## 延伸阅读

- **[vLLM v0.35.0 — Parallelism and Scaling](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/serving/parallelism_scaling.md)**
  - **读哪里**：开头四种部署策略、单机/多机 TP/PP 配置、`Edge case: uneven GPU splits`（约 23 行）、`Optimizing network communication for tensor parallelism`（约 161-219 行）。
  - **能学到什么 / 关联**：官方对 TP 与 PP 的选型建议、NVLink 与 TCP socket 的诊断线索、节点内/节点间拓扑；与本章「对比与取舍」表一一对应。
  - **前提**：理解 TP/PP 的基本切分；知道多卡进程与 NCCL 的基本概念；能读 `curl` 得到的 Markdown 原文。

- **[vLLM v0.35.0 — Data Parallel Deployment](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/serving/data_parallel_deployment.md)**
  - **读哪里**：开头 DP 定义与 MoE dummy forward（约 1-17 行）、internal/external load balancing、Coordinator startup timeout、`max-num-seqs` 与 admission control 的容量口径（约 34-36 行）。
  - **能学到什么 / 关联**：DP 副本为何有独立 KV、何时需要 DP Coordinator、MoE 下 DP 的同步要求，以及 `--data-parallel-size` 与 `--max-num-seqs` 的组合计算。
  - **前提**：读过本章 DP 小节；了解 MoE 的 router/top-k 概念（Ch 23 会展开）。

- **[vLLM v0.35.0 — Expert Parallel Deployment](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/serving/expert_parallel_deployment.md)**
  - **读哪里**：`Prerequisites`、`Backend Selection Guide`、`Single Node Deployment` 的 `EP_SIZE = TP_SIZE × DP_SIZE`（约 76 行）与 `--all2all-backend` 列表。
  - **能学到什么 / 关联**：EP 的部署前置（DeepEP/NCCL/Mooncake）、不同 all-to-all 后端的适用负载、EP 与 DP/TP 的乘积关系；本章 EP 小节的官方依据。
  - **前提**：了解 MoE 专家与 all-to-all 通信；能接受多卡/DeepEP 部分为 `guided`。

- **[vLLM v0.35.0 — `vllm/model_executor/layers/linear.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/model_executor/layers/linear.py)**
  - **读哪里**：`ColumnParallelLinear`（447 行起，重点 508、627-644）、`MergedColumnParallelLinear`（754 行）、`QKVParallelLinear`（1093 行起，1149-1154 行）、`RowParallelLinear`（1722 行起，1777、1868-1892 行）。
  - **能学到什么 / 关联**：TP 切分的真实实现、`gather_output`/`input_is_parallel` 语义、bias 只在 rank 0、GQA 的 KV 复制分支；与本章纯 torch 模拟逐条对应。
  - **前提**：能读 PyTorch `nn.Module` 与 `Parameter` 加载；知道线性层 `Y=XW^T` 的矩阵形状。

- **[Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)** — Shoeybi et al., 2019
  - **读哪里**：第 3 节「Model Parallelism」中 MLP 的 column/row 并行与 attention head 并行；第 4 节实验。
  - **能学到什么 / 关联**：TP 两种切法的原始动机与「Column→Row 只在最后 all-reduce」的推导来源；vLLM 的实现是这套方法在推理引擎中的工程化。
  - **前提**：懂矩阵乘法与 Transformer block；知道前向中停止梯度的推理场景。

- **[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)** — DeepSeek-AI, 2024
  - **读哪里**：MoE 架构与专家并行/负载均衡相关章节（DeepSeekMoE、auxiliary-loss-free load balancing 与部署部分）。
  - **能学到什么 / 关联**：大规模 MoE 为什么需要 EP、负载不均如何影响训练/推理、专家并行与其他并行维度的组合；帮助理解 vLLM EP/EPLB 的场景背景。
  - **前提**：知道 MoE 路由与 top-k；了解基本分布式训练/推理概念。

→ [Ch 23 — MoE、量化与低精度](./23-moe-and-quantization.md)
