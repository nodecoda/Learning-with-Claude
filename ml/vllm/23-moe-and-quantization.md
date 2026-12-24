# Ch 23 — MoE、量化与低精度：专家路由、W8A8/W4A16/FP8 与 KV cache 账本

> **目标**：理解 MoE（Mixture of Experts，混合专家）在 vLLM 0.35.0 中如何被拆成 router、`RoutedExperts`、`SharedExperts`、`MoERunner` 与 `ExpertMapManager`，以及量化如何从 `--quantization` / `--quantization-config` 进入 `Fp8Config`、`AutoAWQConfig`、`AutoGPTQConfig` 与 KV cache 量化路径。能用纯 torch 量化实验比较 per-tensor、per-token、per-channel、group-wise 的误差与显存收益，理解 `W8A8`、`W4A16`、`FP8`、KV FP8 的取舍、硬件前提与 activation fallback 行为。

> **环境**：vLLM 0.35.0（V1 引擎，V0 已弃用），Linux x86_64 CPU 后端（`vllm 0.35.0+cpu`、`torch 2.14.0+cpu`，Python 3.14.4；机器为 i7-7700 AVX2、15 GiB RAM，可见 GTX 1050 但 compute capability 6.1 < vLLM 要求的 7.5）。本章实测来自 `ml/vllm/code/23_quant_demo.py`，纯 torch CPU 数值模拟与配置构造，不调用 GPU 量化 kernel，也不启动 vLLM 引擎。`torch.float8_e4m3fn` 的 CPU cast 可运行，仅用于误差模拟；FP8/AWQ/GPTQ/MoE grouped GEMM 的真实 GPU kernel、per-token/per-block scale 内核与吞吐标 `guided`，依据源码与官方文档说明，不伪造 GPU 输出。

> 如果对 KV cache 每 token 字节数公式不熟，先回看 [Ch 02 — KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md)；对 KV cache 容量与 block 规划不熟，回看 [Ch 11 — KV cache 容量规划](./11-kv-capacity-planning.md)；对 Attention backend 支持的 KV dtype 不熟，回看 [Ch 20 — Attention Backend 体系](./20-attention-backends.md)；对 TP/DP/EP 的切分与通信不熟，回看 [Ch 22 — 并行化](./22-parallelism.md)。

## 为什么需要这个？

模型越大，推理系统面对两个不断增长的账本：

- **权重显存与权重带宽**。一个 70B 模型在 FP16 下约 140 GB，单卡装不下；即使多个副本分摊，decode 阶段每生成一个 token 都要把涉及到的权重从 HBM 读一遍，权重字节数直接决定每 token 的访存时间。
- **KV cache 显存与带宽**。KV cache 随并发请求数、序列长度与层数线性增长。用 [Ch 02](./02-kv-cache-and-metrics.md) 的公式，opt-125m（12 层、12 个 KV head、head_dim 64、FP16）每 token KV 是 `2 × 12 × 12 × 64 × 2 = 36,864` 字节；135,552 个 token 的 KV 池约 4.65 GiB。把 KV 从 FP16 降到 FP8，理想情况下每 token 减半到 18,432 字节，同样显存可容纳约两倍 token。

MoE 是另一条扩容路径：模型总参数（尤其专家参数）可以很大，但每个 token 只激活 top-k 个专家（常见 top-2），因此每个 token 的计算量远小于同等总参数的 dense 模型。代价是：

- 路由（router）与 top-k 选择成为模型前向的一部分，带来负载不均、token 重排与 grouped GEMM。
- 专家权重分散在多张卡上时，需要专家并行（EP）与 all-to-all dispatch/combine（[Ch 22](./22-parallelism.md) 的 EP 小节）。
- 共享专家与路由专家的处理方式不同；quantization 需要同时覆盖 routed experts 与共享部分。

量化是第三条路径：把权重、激活或 KV cache 从 FP16/BF16 降到 INT8、INT4、FP8，甚至 MXFP8/MXFP4/NVFP4 等块缩放格式。收益有三层：

1. **显存**：权重/ KV cache 占用减少，模型能放进更少卡或缓存更多请求/更长上下文。
2. **带宽**：decode 是 memory-bound 阶段，读取的字节数减少，理论上每 token 延迟下降。
3. **算力**：在硬件支持低精度矩阵乘时（如 FP8 Tensor Core、INT8 Tensor Core），prefill 与 GEMM 的计算吞吐可提升；但若硬件不支持，vLLM 会走 fallback 或模拟路径，收益可能没有。

量化的代价也真实存在：离群值（outlier）会让 per-tensor 缩放损失精度；低精度 kernel 对硬件代际、shapes 和后端有约束；权重-only 与权重-激活同时量化（`W4A16` vs `W8A8`）的误差和速度不同；KV cache 量化对 attention 精度敏感，且并非所有 backend/CPU 都支持。本章把这些取舍拆开，并给出可复现的数值实验。

本章的边界：它 **不关心** 如何训练 MoE 或如何校准一个量化 checkpint（那是 llm-compressor/训练侧工具）；**不深入** CUDA/Triton 的 grouped GEMM 与 FP8 kernel 实现（见 `compilers/triton_source_deep_dive`、`parallel/gpu_cuda`）；**不负责** 量化模型在服务层的部署参数（见 [Ch 25](./25-serving-stack.md)、[Ch 28](./28-benchmarking-and-tuning.md)）。它聚焦于「vLLM 0.35.0 的入口与配置语义」「误差从哪来」「存储收益怎么算」「哪些前提必须满足」。

版本上需要先钉住两个事实：

- 在 vLLM 0.35.0，`vllm/model_executor/layers/fused_moe/layer.py:95` 的 `FusedMoEFactory` 返回的是 `MoERunner`，不再存在旧教程里单个 `FusedMoE` 类；专家权重由 `RoutedExperts` 持有，路由由 router 与 `MoERunner` 编排。读旧版源码笔记时不要按旧类名搜索。
- 量化配置区分「预量化 checkpoint 的 `quant_method`」与「在线指定 `--quantization` / `--quantization-config`」（`docs/features/quantization/formats.md:36-41` 与 `docs/features/quantization/online.md`）；0.35.0 还新增了 `QuantSpec`/`QuantKey` 形式按层指定 weight/activation scheme。本章会给出源码入口，但具体可用 kernel 仍以设备和后端为准。

## 先建立直觉

### MoE 一层的数据流

```text
输入 x [T, H]（T 个 token）
   │
   ▼
Router / Gate（一个线性层 + softmax/sigmoid + top-k，可能带 group top-k）
   │  topk_ids [T, K], topk_weights [T, K]（可选 renorm / scaling）
   ▼
Dispatch：把每个 token 发到其选中专家所在的 rank（EP）或本地专家（TP/DP 本地）
   │
   ▼
各专家 FFN（通常 SwiGLU：w13 / w1+w3 → 激活 → w2），grouped GEMM
   │
   ▼
Combine：按 topk_weights 加权求和；若启用 EP，all-to-all 回到 token 原 rank
   │
   ▼
+ SharedExperts 输出（若有）→ y [T, H]
```

这里有三类对象，读 vLLM 源码时要分开看：

| 对象 | 职责 | 0.35.0 代表位置 |
|---|---|---|
| Router / Gate | 对每个 token 产生专家打分、选 top-k、确定权重 | `FusedMoERouter`（`vllm/model_executor/layers/fused_moe/router/fused_moe_router.py`）、`GateLinear` |
| `RoutedExperts` | 持有 routed experts 的权重参数与量化方法，执行专家计算 | `vllm/model_executor/layers/fused_moe/routed_experts.py:81` |
| `ExpertMapManager` | 全局专家 id ↔ 本地专家 id 的映射，决定哪个 rank 持有哪些专家 | `vllm/model_executor/layers/fused_moe/expert_map_manager.py:152` |
| `SharedExperts` | 共享专家（所有 token 都走），不按 routed expert 的 EP 方式分摊 | `vllm/model_executor/layers/fused_moe/runner/shared_experts.py` |
| `MoERunner` | 把 router、routed experts、shared experts、dispatch/combine 编排成一次前向 | `vllm/model_executor/layers/fused_moe/runner/moe_runner.py:240` |
| `FusedMoEFactory` | 构造配置、`ExpertMapManager`、`RoutedExperts` 并返回 `MoERunner` | `vllm/model_executor/layers/fused_moe/layer.py:95`、`:152` |

### 量化格式的三个轴

不要被「`W8A8`」「`FP8`」「`AWQ`」这些名字绕晕。量化格式至少有三个独立轴：

1. **权重精度与量化方式**：FP16/BF16（不量化）、INT8、INT4、FP8 E4M3/E5M2、块缩放格式（MXFP8/MXFP4/NVFP4）。这是权重每元素占多少位、scale 怎么共享。
2. **激活精度**：FP16/BF16（weight-only）、INT8、FP8、块缩放。`W4A16` 表示权重 4 位、激活 16 位；`W8A8` 表示权重 8 位、激活 8 位。官方 `docs/features/quantization/formats.md:32` 明确写出：`W<n>A<m>` 的 n 是权重位宽、m 是激活位宽；weight-only 保存显存，但矩阵乘仍以 16 位执行，除非激活也被量化。
3. **缩放粒度（scale granularity）**：per-tensor（整个张量一个 scale）、per-token（激活每一行一个 scale）、per-channel（权重每个输出 channel 一个 scale）、group-wise（每 `group_size` 个元素共享 scale/min），以及 block-scaled（如 128×128 block、32 元素 group 的 MX 格式）。

2D 张量上的对应关系可以画成：

```text
激活 X [T, H]：
  per-tensor： X 全局一个 scale
  per-token ： 每一行（一个 token）一个 scale
  per-block ： 按 [block_t, block_h] 的块共享 scale

权重 W [out, in]：
  per-tensor ： 全局一个 scale
  per-channel： 每个输出 channel（每一行）一个 scale
  per-group  ： 每一行按输入维每 group_size 个元素共享 scale/min
```

不同粒度解决同一类问题：**全局离群值污染缩放因子**。当某个 token 的某个激活特征特别大（40.0，而其他元素约 ±2）时，per-tensor scale 会被迫放大，导致其余 token 的量化步长变粗；per-token 让这个离群值只影响它所在的那一行；per-channel 让权重里的离群通道只影响自己那一行；group-wise 进一步把每个通道内的离群值限制在小组内。

### 量化能量账本

先给几个直觉公式，后面用真实输出验证：

```text
权重存储字节 ≈ 权重元素数 × 权重位宽 / 8 + 额外开销（scale/min/bias）
激活存储字节 ≈ 激活元素数 × 激活位宽 / 8 + 额外开销
KV cache 字节/token = 2（K 和 V）× 层数 × KV head 数 × head_dim × KV dtype 字节数
```

例如 `[256, 768]` 的权重：

- FP16：256×768×2 = 393,216 B。
- INT8 per-channel：256×768×1 = 196,608 B，加每输出 channel 一个 FP32 scale（256×4 = 1,024 B），合计 197,632 B，压缩约 1.99×，有效位数约 8.042 bit/weight。
- W4 group=128：权重 4 bit → 256×768/2 = 98,304 B；每组 4 字节（scale+min 各 FP16，按 demo 估算）→ 256 × (768/128) × 4 = 6,144 B；合计 104,448 B，压缩约 3.76×，有效 4.25 bit/weight。
- W4 group=64：组数翻倍，元数据 256 × (768/64) × 4 = 12,288 B，合计 110,592 B，压缩约 3.56×，有效 4.5 bit/weight。

group 越小，离群值影响越局部、精度通常越好，但元数据越多、有效压缩比越低、GEMM 的 scale 加载也更复杂。这是一个典型的「精度 ↔ 压缩 ↔ kernel 复杂度」三角。

## MoE 路由与 vLLM 0.35.0 的组件

### 路由的 toy 模型与负载不均

`23_quant_demo.py` 用 4 个 token、8 个专家、top_k=2 的 toy router 展示路由与加权输出。它用随机 `router_logits [4, 8]`，对每行做 softmax，取 top-2，并在选中的 2 个专家上重新归一化权重，再对专家输出加权求和。真实输出：

```text
== MoE top-k router toy: 4 tokens, 8 experts, top_k=2 ==
topk_ids=
[[1, 6], [2, 4], [1, 6], [4, 7]]
renormalized weights=
[[0.7081000208854675, 0.29190000891685486], [0.8292999863624573, 0.17069999873638153], [0.5512999892234802, 0.4487000107765198], [0.7091000080108643, 0.29089999198913574]]
expert_loads=[0, 2, 1, 0, 2, 0, 2, 1] max=2 mean=1.00 idle_experts=3
weighted expert output[0]=[0.7386000156402588, -0.4602999985218048, -0.866599977016449, 0.1251000016927719] (shape=(4, 4))
```

读这组数字：

- 4 个 token、每个选 2 个专家，总选择次数是 8，所以平均负载 `mean=1.00`。但实际负载 `[0,2,1,0,2,0,2,1]` 中，专家 1、4、6 各被选 2 次，专家 0、3、5 一次都没被选中（`idle_experts=3`）。
- 在真实 MoE 中，路由不是独立均匀随机，热门专家可能负载远高于平均。即使每个 rank 分到的专家数量相同（例如 64 个专家、EP=4 每 rank 16 个），若某 rank 上恰好热门专家多，就会出现计算长尾与等待；这就是 EPLB（Expert Parallel Load Balancing）存在的理由（见 [Ch 22](./22-parallelism.md) 的 EP/EPLB 小节）。
- 路由权重会被重新归一化到和约 1，再参与加权求和。某些模型使用 sigmoid + scaling factor、group top-k 或 aux-loss-free balancing；`RoutedExperts` 的构造参数里有 `scoring_func="softmax"`、`renormalize=True`、`use_grouped_topk`、`num_expert_group`、`topk_group`、`routed_scaling_factor` 等（`routed_experts.py:109-114`），说明不同模型的 router 变体都通过配置汇入同一套执行框架。

### `FusedMoEFactory` 与 `RoutedExperts`

在 vLLM 0.35.0，模型层创建 MoE 时调用 `FusedMoEFactory`（`vllm/model_executor/layers/fused_moe/layer.py:95`）。它的签名与返回类型：

```text
# 源码节选：vllm/model_executor/layers/fused_moe/layer.py:145-159（节选）
    routed_experts_cls: type[RoutedExperts] | None = None,
    moe_config_cls: type[FusedMoEConfig] | None = None,
    routed_experts_args: dict[str, Any] | None = None,
    skip_padding: bool = False,
    intermediate_size_unpadded: int | None = None,
) -> MoERunner:
    """Factory function for creating MoE execution pipeline.

    Creates and configures a complete MoE execution pipeline including:
    - Router (for token-to-expert assignment)
    - RoutedExperts (containing expert weight parameters)
    - MoERunner (orchestrates the complete forward pass)
```

`RoutedExperts`（`vllm/model_executor/layers/fused_moe/routed_experts.py:81`）是权重容器与专家计算的入口。它构造时记录：

```text
# 源码节选：vllm/model_executor/layers/fused_moe/routed_experts.py:138-142
self.expert_map_manager = expert_map_manager
self.hidden_size = moe_config.hidden_dim
self.global_num_experts = moe_config.num_experts
self.local_num_experts = moe_config.num_local_experts
self.params_dtype = params_dtype
```

`global_num_experts` 是模型 checkpoint 中的专家总数；`local_num_experts` 是本 rank 实际持有的专家数（EP=1 时等于全局专家数，EP>1 时按放置策略摊分）。`RoutedExperts.forward_modular`（`:1435`）把预计算的 `topk_weights`/`topk_ids` 交给量化方法：

```text
# 源码节选：vllm/model_executor/layers/fused_moe/routed_experts.py:1460-1470
assert not self.quant_method.is_monolithic

# Modular kernels use pre-computed routing
return self.quant_method.apply(
    layer=self,
    x=x,
    topk_weights=topk_weights,
    topk_ids=topk_ids,
    shared_experts=shared_experts,
    shared_experts_input=shared_experts_input,
)
```

`quant_method.apply` 是量化的实际接入点：未量化时是 `UnquantizedFusedMoEMethod`，量化时由 `Fp8MoEMethod` 等实现（`vllm/model_executor/layers/quantization/fp8.py:480` 为 `Fp8MoEMethod`，其 `apply` 在 `:875` 附近）。这也解释了为什么 MoE 的量化配置不止「linear 用什么」：它还要单独决定 `moe` 层的量化方法与后端。

`ExpertMapManager` 决定本地专家集合。它对全局专家数做尽量均匀的除法（`vllm/model_executor/layers/fused_moe/expert_map_manager.py:66-69`）：

```text
# 源码节选：vllm/model_executor/layers/fused_moe/expert_map_manager.py:66-72
# Distribute experts as evenly as possible to each rank.
base_experts = global_num_experts // ep_size
remainder = global_num_experts % ep_size
local_num_experts = base_experts + 1 if ep_rank < remainder else base_experts

# Create a tensor of size num_experts filled with -1
expert_map = torch.full((global_num_experts,), -1, dtype=torch.int32)
```

余数按 rank 顺序多分 1 个专家；`expert_map[global_id]` 返回本地 id，`-1` 表示该专家不在本 rank。放置策略支持 `linear`（连续区间，`:75-79`）与 `round_robin`（跨步分配，`:80-87`）；后者可让相邻 rank 的专家分布更交错，影响路由热点与负载。`expert_map` 的一个重要作用是：在 EP 下，router 仍可对全局专家做 top-k，但只有本 rank 的专家会执行，其余 expert 通过 `expert_map` 的 `-1` 映射处理（发给本 rank 的 token 过滤，必要时通过 all-to-all 发送到目标 rank）。

共享专家通过 `MoERunner` 里的 `SharedExperts` 分支执行（`moe_runner.py:270`、`:297-304`）。它与 routed experts 的计算方式不同：共享专家不参与 router 的 top-k 竞争，所有 token 都经过它；因此它在 EP 中通常不被按 routed experts 的方式切开（`determine_expert_counts` 把 `num_fused_shared_experts` 单独返回，见 `layer.py:74-90` 附近）。具体模型是否启用共享专家、是否融合到 expert GEMM，取决于模型架构与配置。

### 真实 MoE kernel 的 guided 边界

本机没有满足 vLLM 0.35.0 要求（CC ≥ 7.5）的 GPU，且装的是 CPU wheel，因此以下均未实测、标 `guided`：GPU grouped GEMM / fused MoE kernel 的执行与吞吐；EP all-to-all（`deepep_high_throughput`、`deepep_low_latency`、`mooncake_ep`，见 `docs/serving/expert_parallel_deployment.md`）；EPLB 负载采集与权重迁移（`EplbState.rearrange`，`vllm/distributed/eplb/eplb_state.py:968`）；以及 CUDA graph 下动态 top-k 与 MoE 形状的处理（[Ch 24](./24-compile-and-cudagraph.md)）。

可以确定的是：在模块边界上，0.35.0 用 `FusedMoEFactory` → `MoERunner`/`RoutedExperts` 组合；`FusedMoEParallelConfig.make`（`fused_moe/config.py:1188`）决定 `use_ep`、`ep_size`、`tp_size` 等并行参数；量化方法通过 `quant_method.apply` 注入 `RoutedExperts`。读源码时沿这三条线定位，比记忆旧版 `FusedMoE` 类名更可靠。

## 量化配置入口：`--quantization`、`--quantization-config` 与 `QuantKey`

### 方法名、注册表与配置字段

`--quantization` 的合法方法名定义在 `QuantizationMethods`（`vllm/model_executor/layers/quantization/__init__.py:15`），如 `awq`、`auto_awq`、`fp8`、`w4afp8`、`fbgemm_fp8`、`modelopt`、`modelopt_fp4`、`modelopt_mxfp8`、`modelopt_int8`、`modelopt_mixed`、`auto_gptq`、`gptq`、`gptq_marlin`、`awq_marlin`、`humming`、`compressed-tensors`、`experts_int8`、`quark`、`moe_wna16`、`torchao`、`mxfp4`、`gpt_oss_mxfp4`、`deepseek_v4_fp8` 等。方法名到 `QuantizationConfig` 子类的映射在 `:164-178`：

```text
# 源码节选：vllm/model_executor/layers/quantization/__init__.py:164-178（节选）
"awq": AutoAWQConfig,
"awq_marlin": AutoAWQConfig,
"auto_awq": AutoAWQConfig,
"fp8": Fp8Config,
...
"auto_gptq": AutoGPTQConfig,
"gptq": AutoGPTQConfig,
"gptq_marlin": AutoGPTQConfig,
"compressed-tensors": CompressedTensorsConfig,
```

`Fp8Config`（`vllm/model_executor/layers/quantization/fp8.py:92`）支持静态/动态 activation scheme（`ACTIVATION_SCHEMES = ["static", "dynamic"]`，`:89` 附近）、weight block size 等参数；它的 `get_min_capability` 返回 75（`:146-147`）。`Fp8LinearMethod`（`:245`）与 `Fp8MoEMethod`（`:480`）分别接入线性层与 MoE 层。

`AutoAWQConfig`（`auto_awq.py:176`）用于 AWQ 4-bit 权重；`TYPE_MAP` 只包含 `{4: uint4}`（`:184-186`），因此构造时若 `weight_bits` 不是 4，直接抛 `ValueError`（`:206-213`）。它的 `get_min_capability` 返回 75（`:235-236`）。`AutoGPTQConfig`（`auto_gptq.py:104`）的 `get_min_capability` 返回 60（`:191-192`），其 `TYPE_MAP` 只列出 `(4, True)` 与 `(8, True)`（`auto_gptq.py:108-111`），其他 bits/非对称组合在构造配置时会抛 `ValueError`（`:163`）；具体 kernel 支持仍受硬件与后端限制。注意 `get_min_capability` 只是 vLLM 侧的准入声明，实际某个 kernel 是否可用还取决于平台、CUDA 版本、后端与 shape，不能把「最低 capability」当成「所有量化 kernel 的性能承诺」。

除了方法名，0.35.0 支持更细粒度的 online 量化配置：`QuantizationConfigArgs`（`vllm/config/quantization.py:180`）有 `linear`、`moe`、`ignore`、`targets` 字段；每个字段接受 `QuantSpec`（`:111`），由 `weight` 与 `activation` 两个 `QuantKey` 组成。可用的键名在 `QUANT_KEY_NAMES`（`:44-67`）中，例如：

| 键名 | 含义（按源码命名） |
|---|---|
| `fp8_per_tensor_static` / `fp8_per_tensor_dynamic` | FP8、per-tensor、静态或动态 scale |
| `fp8_per_token` | FP8、激活 per-token（动态） |
| `fp8_per_channel_static` | FP8、权重 per-channel、静态 |
| `fp8_per_block_static` / `fp8_per_block_dynamic` | FP8、128 元素 block 缩放 |
| `mxfp8` / `mxfp4` / `nvfp4_per_token` | MXFP8、MXFP4、NVFP4 块缩放格式 |
| `int8_per_channel_static` | INT8 per-channel 静态权重 |

这些键名让用户可以在 `--quantization-config` 里按 linear/MoE 或具体层指定「权重用什么、激活用什么」，而不只依赖一个顶层方法名。源码 `vllm/config/quantization.py:343` 附近的注释说明它负责把 `--quantization` shorthand 与 `--quantization-config` 解析/组合成内部量化配置。在线量化的完整规则与示例在 `docs/features/quantization/online.md`，不在本章逐条展开。

### 预量化 checkpoint 与在线量化

两条使用路径要在脑子里分开：

1. **加载预量化 checkpoint**：模型权重文件里已经存了量化后的权重与 scale，checkpoint 的 `config.json` 带 `quant_method`（如 `awq`、`fp8`、`gptq`、`compressed-tensors`）。加载时 vLLM 读取 `quant_method` 并选择对应的 `QuantizationConfig` 与 kernel，通常不需要再传 `--quantization`。
2. **在线量化 / 重新量化（online quantization）**：checkpoint 是原始 FP16/BF16，或用 `--quantization`/`--quantization-config` 在执行侧把权重按指定 scheme 量化。`docs/features/quantization/online.md` 说明在线量化在加载/初始化时进行，需要检查 kernel 与后端的支持；它不是训练侧的校准流程，不能凭空提升精度。

无论哪种路径，最终都会落到每层的 `quant_method`（线性层或 `FusedMoE` 的量化方法）。`RoutedExperts.forward_modular` 里的 `self.quant_method.apply(...)` 与 `Fp8MoEMethod.apply` 就是这条链路的交会点。

### 真实配置失败：`AutoAWQConfig(weight_bits=3)`

`23_quant_demo.py` 直接构造了 `AutoAWQConfig(weight_bits=3, group_size=128, zero_point=True, lm_head_quantized=False)`，真实输出：

```text
== failure: real AutoAWQConfig rejects unsupported bits ==
weight_bits=3 -> ValueError: Unsupported num_bits = 3. Supported: 4. For 8-bit AWQ, use Marlin backend by setting backend='awq:marlin' or backend='marlin'.
```

这条消息包含三层信息：

- AWQ 在这个 `AutoAWQConfig` 实现里只支持 4-bit（`TYPE_MAP` 只有 `{4: uint4}`）；3-bit 的 AWQ 不在支持范围。
- 8-bit AWQ 也不走这个 `AutoAWQConfig` 的默认路径，错误消息建议使用 Marlin 后端（`backend='awq:marlin'` 或 `backend='marlin'`）。这说明「格式名」与「kernel 后端」不是同一层：同一个 AWQ 权重，根据位宽与平台可能由不同 kernel 实现。
- 这是配置校验错误，发生在构造 `AutoAWQConfig` 时，不需要 GPU；但它也提醒你，看到 `--quantization awq` 启动失败时，先看 checkpoint 的 `quant_method`/bits 与目标平台支持，而不是直接怀疑模型权重坏了。

另一个容易混淆的点是：`AutoAWQConfig` 的 `get_min_capability() == 75` 与 `Fp8Config` 相同，并不意味着所有 CC ≥ 75 的 GPU 上 AWQ kernel 的行为与 FP8 一样；capability 只是低门槛校验，具体 kernel 由后端/平台选择。

## 量化误差实验：离群值如何伤害不同粒度

### 激活 INT8：per-tensor vs per-token

`23_quant_demo.py` 构造 `act [8, 768]`，将 `act[2, 17]` 人为设为 `40.0`（其余元素约 ±2），先做对称 INT8 量化：`scale = absmax / 127`，`q = round(x / scale).clamp(-127, 127)`，再反量化 `q * scale`。真实输出：

```text
== activation INT8: per-tensor vs per-token ==
shape=(8, 768) outlier=act[2,17]=40.0, amax=40.0
per-tensor max_abs=0.15745 mean_abs=0.07895 rel_l2=0.12766
per-token  max_abs=0.15716 mean_abs=0.01258 rel_l2=0.04466
per-tensor non-outlier rows mean_abs=0.079192
per-token  non-outlier rows mean_abs=0.003340
```

这些数字非常直观：

- **per-tensor 的 `mean_abs=0.07895`**：全局 `amax=40.0`，scale = 40/127 ≈ 0.315。其余 token 的激活大多在 ±2 以内，量化步长 0.315 对它们太粗，反量化误差普遍较大；在非离群行上 `mean_abs=0.079192`。
- **per-token 的 `mean_abs=0.01258`**：每行有自己的 scale。离群行（第 2 行）的 scale ≈ 0.315，误差大，但只影响它自己；其他行的 scale 约 `2/127 ≈ 0.016`，误差大幅下降，非离群行 `mean_abs=0.003340`（约为 per-tensor 的 1/24）。
- **`max_abs` 几乎一样（0.15745 vs 0.15716）**：最大值误差主要来自离群点本身（40.0 附近的量化），两种粒度对离群行的影响接近；差别体现在「其他行」的误差上。这也说明只看 `max_abs` 会掩盖粒度选择的效果，应同时看 `mean_abs`、`rel_l2` 和分区域误差。
- **`rel_l2` 从 0.12766 降到 0.04466**：相对整体 L2 误差约降到 1/3。对于 LLM 激活，离群特征（outlier features）是常见现象；per-token 动态量化正是为此成为 W8A8/FP8 常用默认策略之一。

注意这个实验用的是对称 INT8（`clamp(-127, 127)`）与直接 `q*scale` 反量化；真实 vLLM INT8/FP8 kernel 可能使用不同的缩放策略、零点、block 划分和累加精度（通常 FP32 累加），所以绝对误差数值不能直接搬到真实模型，但「per-tensor 被全局离群值拖累、per-token 隔离」的结论是稳健的。

### 激活 FP8 E4M3FN：粒度差异变小？

脚本还对同一个 `act [8, 768]` 做了 FP8 E4M3FN 的 cast 模拟（先除以 `absmax/448`，cast 到 `torch.float8_e4m3fn`，再乘回 scale）。真实输出：

```text
== activation FP8 E4M3FN cast: per-tensor vs per-token ==
fp8-per-tensor max_abs=0.08827 mean_abs=0.00901 rel_l2=0.01871
fp8-per-token  max_abs=0.07724 mean_abs=0.00879 rel_l2=0.01818
```

这里 per-tensor 与 per-token 的误差差距远小于 INT8（`rel_l2` 0.0187 vs 0.0182）。为什么？FP8 E4M3FN 有 3 位尾数、4 位指数，动态范围远大于 INT8；它用指数表示大值，`40.0` 的离群值不会像 INT8 那样把整个量程的线性步长撑大，因此 per-tensor 的损失相对较小。对这个简单随机激活，FP8 per-tensor 的 `rel_l2` 已经接近 1.8%，低于 INT8 per-token 的 4.5% 左右（但两者不是同一量化位宽，不能直接等同于模型精度）。

需要强调：

- 这是 **cast 模拟**，使用的是 `scale = absmax / 448`（E4M3FN 的最大有限值 448，见脚本 `quantize_fp8_per_tensor` 的注释），没有模拟真实 GPU FP8 kernel 的 per-block scaling、accumulation 或硬件舍入模式。
- 对真实模型，FP8 的精度影响还取决于权重/激活的 block scale、是否存在需要高精度的层（如 attention 的某些投影、KV cache）、以及训练/校准方式。不能因为 toy 实验里 per-tensor 看起来不错就断定所有 FP8 模型都可以省掉校准。
- 在 vLLM 0.35.0，`Fp8Config` 支持 `activation_scheme="static"` / `"dynamic"` 等配置；具体选择哪个 scheme 要看 checkpoint 与 kernel 支持，源码入口在 `fp8.py:92`，`Fp8LinearMethod`/`Fp8MoEMethod` 的 `apply` 才是实际执行路径（`guided`）。

### 权重 INT8 与 W4 group-wise：离群 channel 的影响

权重实验构造 `weight [256, 768]`，把第 7 个输出 channel 乘以 20 倍作为离群通道。真实输出：

```text
== weight quant on [256, 768] ==
outlier_channel_abs_max=2.3626, global_abs_max=2.3626
int8-per-tensor    max_abs=0.009301 mean_abs=0.004640 rel_l2=0.094070
int8-per-channel   max_abs=0.009293 mean_abs=0.000256 rel_l2=0.007656
w4-group128        max_abs=0.140740 mean_abs=0.003282 rel_l2=0.096977
```

读法：

- `int8-per-tensor` 的 `mean_abs=0.004640`，`rel_l2=0.094070`；离群 channel 把全局 scale 抬高，其他 channel 的量化误差变大。
- `int8-per-channel` 的 `mean_abs=0.000256`，`rel_l2=0.007656`，约为 per-tensor 的 1/18；每个输出 channel 独立 scale，离群 channel 只影响自己那一行（且离群值本身对 `max_abs` 的贡献相近：0.009293 vs 0.009301）。
- `w4-group128` 的 `max_abs=0.140740`、`mean_abs=0.003282`、`rel_l2=0.096977`。4-bit 每元素只有 16 个量化级，误差自然比 8-bit 大；group=128 的 scale/min 让误差局限在小组内，但最大误差仍体现在量化级最粗糙的地方。注意 `w4-group128` 的 `max_abs` 大于 `int8` 是预期行为（4-bit vs 8-bit），不能直接与 INT8 的 `max_abs` 比「谁更好」，应结合任务精度与显存收益看。

在 GEMM 输出 `Y = X @ W.T` 上，误差还会被激活与权重量化的组合放大：

```text
== GEMM output error (Y = X @ W.T) ==
int8-w8a8 (per-tensor)               max_abs=3.453726 rel_l2=0.179777
int8-w8a8 (per-token/per-channel)    max_abs=0.809772 rel_l2=0.036237
w4a16 (act fp16, weight group128)    max_abs=2.159489 rel_l2=0.098344
```

这里三个配置对应真实世界中的三条路线：

| 配置 | 权重 | 激活 | GEMM 输出 `rel_l2` | 观察 |
|---|---|---|---|---|
| `int8-w8a8 (per-tensor)` | INT8 per-tensor | INT8 per-tensor | 0.1798 | 两个离群值叠加，误差最大 |
| `int8-w8a8 (per-token/per-channel)` | INT8 per-channel | INT8 per-token | 0.0362 | 粒度细化后误差约为前者的 1/5 |
| `w4a16 (act fp16, weight group128)` | INT4 group128 | FP16 | 0.0983 | 仅权重量化，激活保持高精度，误差介于两者之间 |

结论不是「某个配置一定最好」，而是：

- **`W8A8` + 细粒度缩放**通常用于同时降低权重/激活字节并利用 INT8 计算；前提是 kernel 支持 per-token/per-channel 或其他缩放粒度，否则离群值可能让精度明显受损。
- **`W4A16`（如 AWQ/GPTQ）** 只量化权重，激活保持 FP16/BF16，显存收益约 4×（加 scale 开销后略低），计算仍以高精度激活执行；对激活离群值敏感、又希望省显存的场景，它通常更稳，但要接受 4-bit 权重本身的量化误差。
- **`FP8`** 在支持的硬件上用 E4M3/E5M2 做权重/激活或 block 缩放，兼具较高动态范围和低精度计算收益；精度与速度取决于硬件与 kernel，不能仅凭 toy cast 判断。

## 显存收益：从权重存储到 KV cache 容量

### 权重存储账本

`tensor_storage_bytes(256, 768)` 的真实输出：

```text
== weight storage bytes for [256, 768] ==
fp16               bytes= 393216 compression=1.00x effective_bits/weight=16.000
int8_per_channel   bytes= 197632 compression=1.99x effective_bits/weight=8.042
w4_group128        bytes= 104448 compression=3.76x effective_bits/weight=4.250
w4_group64         bytes= 110592 compression=3.56x effective_bits/weight=4.500
注：scale/min 视实现可用 FP16/FP32，此处计入 4 bytes/group；只表示存储估算。
```

这组账本的用途是估算「量化后模型能不能放进 N 张卡」。假设 70B 参数模型：

- FP16：约 140 GB；4×80GB 卡放不下（还可能要留 KV/激活空间）。
- INT8（per-channel，忽略其他开销）：约 70 GB；理论上 1 张 80GB 卡可能装下权重（实际还要 KV 与运行时开销），或 2 张卡较宽裕。
- W4 group128（有效约 4.25 bit/weight）：约 37 GB；1 张 80GB 卡可留出大量 KV 空间，或 2 张卡做 TP/EP 更轻松。

实际模型还有 embedding、LM head、LayerNorm、bias、量化 scale、MoE 路由与共享专家等非 GEMM 参数；它们未必按同样比例压缩，MoE 专家也可能只部分量化（`QuantizationConfigArgs.moe` 与 `linear` 可分开设置，`--quantization-config.ignore`/`targets` 可跳过某些层）。所以账本要按层类型分别估算，不要用一个总参数量直接乘位宽。

### KV cache：FP16 → FP8 的容量估算

`23_quant_demo.py` 用 opt-125m 的参数计算：

```text
== KV cache budget: opt-125m style (12 layers, 12 KV heads, head_dim 64) ==
FP16 bytes/token = 2*12*12*64*2 = 36864
FP8  bytes/token = 2*12*12*64*1 = 18432 (不含 scale/对齐开销)
135552 tokens: FP16=4.654 GiB, FP8≈2.327 GiB
结论：理想化纯字节减半；实际可用 token 数还受 per-tensor/per-head scale 与 block 对齐影响。
```

这里 135,552 是 [Ch 00](./00-environment-setup.md) 与 [Ch 05](./05-first-generation.md) 在本机 CPU 上实测的 KV cache 容量（opt-125m，FP16 KV，block_size=128）。FP16 每 token 36,864 B 的公式来自 [Ch 02](./02-kv-cache-and-metrics.md)：2（K/V）× 12 层 × 12 KV head × 64 head_dim × 2 字节。若 KV dtype 改为 FP8（1 字节），理想每 token 18,432 B，同样显存可存约两倍 token；135,552 token 的 KV 从 4.654 GiB 降到约 2.327 GiB，或者保持 4.654 GiB 预算时可容纳约 271,104 token（扣除 scale/对齐后略少）。

但「理想减半」到「实际可用」之间还有几个约束：

- **KV 量化格式与 backend 支持**：`CacheDType` 的合法值在 `vllm/config/cache.py:44` 起，含 `auto`、`float16`、`bfloat16`、`fp8`、`fp8_e4m3`、`fp8_e5m2`、`fp8_inc`、`fp8_ds_mla` 以及更新的 turboquant/octave 等变体；但具体平台/attention backend 只支持其中一部分。`AttentionBackend.supported_kv_cache_dtypes` 与 `validate_configuration()`（[Ch 20](./20-attention-backends.md)）会检查这些约束。在本机 CPU 上，FP8 KV 不被当前平台的 ISA/后端支持（Ch 20 的实测结论），因此 CPU 上只能用 FP16/自动 dtype；本机 `enforce_eager` / CPU 路径不要尝试用 `--kv-cache-dtype fp8` 跑真引擎。
- **缩放因子（scale）与对齐**：FP8 KV 需要 per-tensor 或 per-head 的 scale（`docs/features/quantization/quantized_kvcache.md:7-25`），默认 `kv_cache_dtype="fp8"` 时 scale 初始为 1.0；更准的 scale 需要校准（如 llm-compressor）或 checkpoint 提供。vLLM 0.35.0 的 `BaseKVCacheMethod`（`vllm/model_executor/layers/quantization/kv_cache.py:45`）主要支持 **per-tensor** FP8 KV scaling（`:135-138` 明确报错 `Only support per-tensor scaling factor for fp8 KV cache`）；per-attention-head 的 KV 量化目前主要走 FlashAttention + 校准路径（`docs/features/quantization/quantized_kvcache.md`）。这些 scale 与 tensor 对齐有额外字节开销，实际可用 token 数会比理想值少一些。
- **block 对齐**：CPU 平台的 block_size 被设为 128（`vllm/platforms/cpu.py:586-589` 的 `_preferred_block_size_for_backends`），GPU 默认配置的 `CacheConfig.DEFAULT_BLOCK_SIZE = 64`（`vllm/config/cache.py:185`）。KV 量化不改变 block_size，但由于每 block 的字节数变了，可用 block 数会按字节预算取整。
- **精度与敏感层**：KV 是 attention 的输入，量化误差会影响长上下文与生成质量；某些层（如 sliding-window attention）对 KV 量化更敏感，vLLM 提供 `--kv-cache-dtype-skip-layers`（`docs/features/quantization/quantized_kvcache.md`）在混合精度 KV cache 中跳过指定层，保持其原生 dtype。

### KV cache 量化与其他量化的关系

KV cache 量化与权重量化是**两条独立轴**：

- 权重可以 FP16 不量化，KV dtype 用 FP8（`--kv-cache-dtype fp8`），节省 KV 容量与 decode 带宽。
- 权重可以 FP8/AWQ/GPTQ 量化，KV dtype 保持 auto/FP16（避免 KV 量化精度损失）。
- 两者都开（权重 FP8 + KV FP8）可同时降低权重与 KV 字节，但精度/硬件兼容性要一起验证。

vLLM 的配置入口把两者分开：`ModelConfig.quantization` / `QuantizationConfigArgs` 管权重与激活方法；`CacheConfig.cache_dtype` 管 KV cache dtype（`vllm/config/cache.py:249`，字段名 `cache_dtype`，命令行对应 `--kv-cache-dtype`）。排查「模型加载了但显存还是不够」时，要分别看权重占用与 KV 容量，不能只调其中一个。

## 底层机制：量化方法注册、`QuantKey` 与 `QuantizationMethod.apply`

### 注册表如何找到配置

加载模型时，vLLM 需要根据 checkpoint 或用户参数选择 `QuantizationConfig` 子类。路径大致是：

```text
--quantization <name> / checkpoint config.json quant_method / --quantization-config
    │
    ▼
get_quantization_config(...)  （vllm/model_executor/layers/quantization/__init__.py）
    │  查 string → class 映射（:164-178）
    ▼
QuantizationConfig 子类实例（Fp8Config / AutoAWQConfig / AutoGPTQConfig / ...）
    │  get_quant_method(layer, prefix) 决定每层用哪种 LinearMethod / FusedMoEMethod / KVCacheMethod
    ▼
LinearMethodBase / FusedMoEMethodBase / QuantizeMethodBase.apply(...)
```

在这条链路中，几个文件分工如下：

| 文件 | 角色 | 本章相关阅读点 |
|---|---|---|
| `vllm/model_executor/layers/quantization/__init__.py` | 方法名 Literal、注册表、`get_quantization_config` | `:15` 的方法清单、`:164-178` 的名字到类映射 |
| `vllm/config/quantization.py` | `QuantizationConfigArgs`、`QuantSpec`、`QUANT_KEY_NAMES`、解析逻辑 | `:44-67` 键名、`:111` `QuantSpec`、`:180` 配置字段、`:343` 解析入口 |
| `vllm/model_executor/layers/quantization/fp8.py` | FP8 权重/激活/ MoE 方法 | `:92` `Fp8Config`、`:146-147` min capability、`:245` `Fp8LinearMethod`、`:480` `Fp8MoEMethod` |
| `vllm/model_executor/layers/quantization/auto_awq.py` | AWQ 4-bit 配置 | `:176` 类、`:184-186` `TYPE_MAP`、`:206-213` 报错 |
| `vllm/model_executor/layers/quantization/auto_gptq.py` | GPTQ 配置 | `:104` 类、`:191-192` min capability |
| `vllm/model_executor/layers/quantization/kv_cache.py` | KV cache 量化 scale 处理 | `:45` `BaseKVCacheMethod`、`:137` per-tensor 限制 |

读源码时不要把「配置」与「kernel」混为一层：`Fp8Config` 只解析参数、提供 `get_quant_method` 与 `get_min_capability`；真正执行的是 `Fp8LinearMethod.apply` / `Fp8MoEMethod.apply`，它们内部再根据平台和 shape 选 kernel。`guided`：GPU 侧 kernel 选择与回退逻辑需要在有对应 GPU 的环境中观察，本章不在 CPU 上伪造其输出。

### `QuantKey` 与在线 scheme

`QuantKey` 是 0.35.0 量化配置里的核心概念：它描述「一个张量用哪种量化格式 + 什么缩放粒度」，而不是一个简单的位宽数字。`QUANT_KEY_NAMES` 的键（如 `fp8_per_token`、`fp8_per_channel_static`、`nvfp4_per_token`）每个都对应一个 `QuantKey` 常量（定义在 `vllm/model_executor/layers/quantization/utils/quant_utils.py`）。`QuantSpec`（`config/quantization.py:111`）把 weight 与 activation 两个键包在一起：

```text
# 概念示意（非源码逐行）：QuantSpec 的语义
QuantSpec(weight="fp8_per_channel_static", activation="fp8_per_token")
    = 权重 FP8 per-channel 静态缩放 + 激活 FP8 per-token 动态缩放
```

这让同一个模型可以按层或按 MLP/MoE 大块指定不同的 scheme：例如 `--quantization-config '{"moe":{"weight":"mxfp4","activation":"mxfp8"}}'`（`docs/features/quantization/online.md:131`）或 `--quantization-config.targets` 指定 `*mlp*` 等模式。它比单一 `--quantization fp8` 更灵活，也意味着排查配置错误时要区分「顶层方法名」与「每层/每模块的 scheme」。

不过，能配置不等于目标设备能执行：docs `README.md` 的 activation fallback 小节（`:53-61`）说明，如果设备/部署不支持所请求的激活量化 kernel，vLLM 默认会回退到 weight-only kernel（如 Marlin、Humming、CPU W8A16），即 `W8A8` 实际以 `W8A16` 运行、`W4A4` 以 `W4A16` 运行；会记录一次 warning。设置 `VLLM_STRICT_QUANT_SCHEME=1` 可以禁止这种回退，让 kernel 选择跳过不支持的组合，若没有可用 kernel 或显式指定的 `--moe-backend`/`--linear-backend` 不支持，则启动失败并给出原因。注意文档同时指出，严格模式只覆盖「kernel 选择时丢弃/改变激活量化」的回退，不覆盖 kernel 内部按 shape/批次做的 fallback，也不覆盖给 weight-only 请求额外增加激活量化的后端。

### KV cache 量化方法与 `BaseKVCacheMethod`

KV cache 的量化 scale 不是在 `Fp8LinearMethod` 里管理的，而是通过 attention 层上的 `BaseKVCacheMethod`（`vllm/model_executor/layers/quantization/kv_cache.py:45`）注入。它在 `create_weights` 中为 layer 创建 `q_scale`、`k_scale`、`v_scale`、`prob_scale` 等参数（初始值 -1.0，表示无效，等待 checkpoint 覆盖或默认值），在 `apply` 中检查并加载 scale。源码 `:135-138` 对 FP8 KV 只接受 per-tensor scaling factor：

```text
# 源码节选：vllm/model_executor/layers/quantization/kv_cache.py:133-139（节选）
if not isinstance(k_scale, float) or not isinstance(v_scale, float):
    raise ValueError(
        "Only support per-tensor scaling factor for fp8 KV cache"
    )
```

它还会对 `q_scale`/`prob_scale` 做类似的检查（`:185` 附近），并警告若 checkpoint 没提供 q scaling factor，则用 k_scale 代替，这只影响 FP8 attention backend（flash-attn 或 flashinfer）的 Q 量化。这里的「只支持 per-tensor」是理解 `quantized_kvcache.md` 的关键：文档里写的「per-attention-head」路径需要 FlashAttention + llm-compressor 校准，并不是所有 backend 通用；在 CPU/非支持后端上，FP8 KV 甚至不会通过后端校验（见 [Ch 20](./20-attention-backends.md)）。

### `AutoGPTQConfig` 与 `AutoAWQConfig` 的边界

最后把两个常见 4-bit 方法放在一起对比（只做配置层了解，GPU kernel 仍 `guided`）：

| 维度 | AWQ（`AutoAWQConfig`） | GPTQ（`AutoGPTQConfig`） |
|---|---|---|
| 典型位宽 | 4-bit 权重 | `TYPE_MAP` 为 4/8-bit 对称配置（`auto_gptq.py:108-111`） |
| 配置入口 | `auto_awq` / `awq` / `awq_marlin`（`__init__.py:164-166`） | `auto_gptq` / `gptq` / `gptq_marlin`（`:175-177`） |
| 当前 `TYPE_MAP` | 只有 `{4: uint4}`（`auto_awq.py:184-186`） | `{(4, True): uint4b8, (8, True): uint8b128}`（`auto_gptq.py:108-111`） |
| `get_min_capability` | 75（`auto_awq.py:235-236`） | 60（`auto_gptq.py:191-192`） |
| 激活精度 | 以 16-bit 激活为主（W4A16），除非走其他后端 | 以 16-bit 激活为主（W4A16） |
| 典型误差/精度取舍 | 依赖校准与 group_size；4-bit 权重误差 vs 显存收益 | 4/8-bit 可选；4-bit 压缩与误差更激进，8-bit 更保守 |
| 读源码时注意 | 8-bit AWQ 需 Marlin 后端，非默认 `AutoAWQConfig` 路径 | 不同 bits/group 的 kernel 支持受平台限制 |

两者的共同点是：都属于 weight-only / 低比特量化路线，核心收益在权重显存与 decode 带宽，而不是让激活也变成低精度。选择 AWQ/GPTQ 还是 FP8/INT8，要看模型 checkpoint、目标硬件支持、精度要求与是否需要 prefill 计算加速。

## 对比与取舍

| 路线 | 权重 | 激活 | 显存收益 | 计算 / 带宽收益 | 主要风险 / 前提 |
|---|---|---|---|---|---|
| FP16/BF16 基线 | 16-bit | 16-bit | 1× | 无低精度加速 | 显存/带宽最大，但精度与兼容性最好 |
| W8A16（weight-only INT8） | INT8 | FP16 | 约 2×（减 scale） | decode 带宽约减半；计算仍 16-bit | 精度较好，但需 weight-only kernel（如 Marlin/Humming/CPU W8A16） |
| W4A16（AWQ/GPTQ） | INT4 group | FP16 | 约 3.5–4× | decode 带宽大幅下降；计算 16-bit | 4-bit 权重误差；部分 bits/后端不支持；需校准/合适 group |
| W8A8 INT8 | INT8 per-channel/per-group | INT8 per-token/per-tensor | 约 2×（权重+激活） | 可利用 INT8 Tensor Core（硬件支持时） | 激活离群值敏感；per-token/per-channel kernel 必要；设备支持 |
| FP8 W8A8 | FP8 E4M3/E5M2 | FP8 | 约 2× | 支持硬件上 Tensor Core 吞吐高；动态范围较好 | 硬件代际、kernel/后端、缩放策略；CPU 不执行真实 kernel |
| 块缩放（MXFP8/MXFP4/NVFP4） | 低位宽 + block scale | 可选低精度 | 更高压缩 | 需要新硬件/特定 kernel | 硬件与后端限制最强，0.35.0 中大量入口属新特性，需查发射版支持 |
| KV FP8 | — | — | KV 字节理想减半 | KV 带宽减半、可容纳更多 token | 后端/ISA 支持、scale（默认 1.0 或校准）、精度敏感层 |
| 权重 + KV 都量化 | 低位宽 | 低位宽 | 权重与 KV 双降 | 双重带宽收益 | 精度风险叠加；部署前需分别验证 |

如果只能给一个实践顺序：

1. 先用 **KV cache 量化（FP8 KV）** 在支持的 GPU 上验证精度与容量（尤其长上下文场景），因为它不影响 kernel 选择的复杂度（但要检查 attention backend 能力）。
2. 显存仍不够或 decode 带宽是瓶颈时，考虑 **W4A16（AWQ/GPTQ）** 或 **W8A8/FP8** 权重/激活量化；优先检查目标硬件是否有对应 kernel、是否需要校准、是否出现 activation fallback。
3. MoE 模型把 `linear` 与 `moe` 的量化 scheme 分开评估：专家权重占大头，linear 层可能更敏感；`--quantization-config` 的 `ignore`/`targets` 可以跳过敏感层。
4. 任何时候都不要假设「量化一定会更快」：在没有低精度 Tensor Core 或 kernel 不支持的情况下，fallback 到 16-bit 激活会保留显存收益但丢掉计算加速；在 batch 很小、memory-bound 的 decode，权重带宽收益更明显；在 compute-bound 的 prefill，低精度算力的可用性才是关键。

## 踩雷集锦

1. **错误直觉**：`W8A8` 表示权重和激活都量化到 8-bit，所以只要把 `--quantization fp8` 或 INT8 打开，所有层都会按 8-bit 激活执行。**正确认识**：vLLM 0.35.0 的默认行为是：若设备/部署缺乏所请求激活量化的 kernel，会回退到 weight-only kernel（如 W8A8 实际按 W8A16 跑，W4A4 按 W4A16 跑），并记录一次 warning（`docs/features/quantization/README.md:53-58`）。只有设置 `VLLM_STRICT_QUANT_SCHEME=1` 才禁止该回退，此时若没有可用 kernel 会启动失败。排查时应看日志与 `--linear-backend`/`--moe-backend`，不能只看 `--quantization` 名字。

2. **错误直觉**：per-tensor 量化与 per-token/per-channel 量化只是实现细节，误差差不多。**正确认识**：只要激活或权重中有离群值，per-tensor 的全局 scale 就会被离群点拉大，从而拖累所有正常元素。demo 中 `act[2,17]=40.0` 时，INT8 激活 per-tensor 的非离群行 `mean_abs=0.079192`，per-token 仅 `0.003340`；权重 per-tensor `rel_l2=0.094070`，per-channel 降到 `0.007656`。粒度选择直接决定量化是否可用。

3. **错误直觉**：4-bit 权重量化（W4A16）和 FP8（W8A8）都是「低精度」，所以可以互相替代。**正确认识**：它们的压缩率、激活精度、硬件要求与误差形态不同。W4A16 压缩权重约 3.5–4×，激活保持 16-bit，适合显存/带宽受限但激活离群值敏感的模型；FP8 权重+激活可减少激活带宽并利用支持硬件的低精度算力，但对硬件/后端和缩放策略更敏感。demo 中 W4A16 的 GEMM `rel_l2=0.098344`，W8A8 per-token/per-channel 为 `0.036237`，不能脱离场景比较。

4. **错误直觉**：`AutoAWQConfig` 支持任意位宽，`weight_bits=3` 或 8 都能走同一个 AWQ kernel。**正确认识**：0.35.0 的 `AutoAWQConfig.TYPE_MAP` 只有 `{4: uint4}`，`weight_bits=3` 直接抛 `ValueError: Unsupported num_bits = 3. Supported: 4...`；8-bit AWQ 的错误消息提示要走 Marlin 后端。格式与后端/位宽绑定，配置前要核对 checkpoint 与平台支持。

5. **错误直觉**：量化时直接 `scale = amax / 127`，遇到全零行/列也没问题，反正 `0/scale=0`。**正确认识**：当一行全零时 `scale=0`，`x/scale` 是 `0/0`，PyTorch 得到 NaN；demo 中漏掉 `clamp_min` 后 `zero_row_dequant=[nan, nan, nan, nan]` 并触发 `AssertionError`。所有缩放路径都应对 `scale` 设下限或单独处理零行；真实 kernel 也会做类似保护，但在自写量化/仿真代码里这是常见 bug。

6. **错误直觉**：KV cache 从 FP16 换成 FP8，只需在命令行加 `--kv-cache-dtype fp8`，所有平台/模型都能直接获得两倍容量。**正确认识**：FP8 KV 需要 attention backend 与硬件支持（Ch 20 中本机 CPU 就不支持）；`BaseKVCacheMethod` 当前只支持 per-tensor scaling（`kv_cache.py:135-138`），per-head 量化依赖 FlashAttention 与校准；KV 量化还有 scale 开销与敏感层，必要时用 `--kv-cache-dtype-skip-layers` 跳过。容量账本里的「理想减半」不是无条件承诺。

7. **错误直觉**：MoE 的专家数能被 EP 整除，就代表每个 rank 的负载均等。**正确认识**：整除只保证容量均分（如 64 专家 EP=4 → 每 rank 16 个），router 的 hot experts 会让某些 rank 收到更多 token，出现长尾与闲置；EPLB（`EplbState`、`--enable-eplb`）才处理负载不均，并带来冗余专家显存与迁移开销。demo 中 4 token 选 8 次就有 3 个专家闲置、部分专家负载为 2，说明容量均匀与负载均匀是两件事。

## 进阶：再往深一层

### 量化 scale 的数值细节：`clamp_min`、零行与累加精度

手写量化时，`scale = absmax / qmax` 至少有三处容易出错：

1. **零张量/零行**：`absmax=0` 导致 `scale=0`，除法产生 NaN。demo 的 `quantize_int8_per_row` 用 `.clamp_min(1e-12)` 规避；`zero_row` 失败例故意漏掉上限，触发 `nan_count=4`。真实 kernel 通常用 epsilon 或对 scale 做特殊编码。
2. **非对称量化与零点**：INT8 可以用对称（`[-127, 127]`）或非对称（`[0, 255]` + zero point）；W4 group-wise 常用仿射量化 `q = round((x - min)/scale)`，`deq = q*scale + min`（demo 的 `quantize_w4_group` 即如此）。非对称能更好覆盖偏斜分布，但多存一个 min/zero point，且 kernel 实现更复杂。
3. **累加精度**：低精度 GEMM 的乘加通常在更高精度（FP32）累加，再将结果转换回激活精度。若累加也用低精度，误差会随 `K` 维长度增长。demo 的 GEMM 用 torch float32 张量乘加，不模拟真实 kernel 的 Tensor Core 累加路径；因此 demo 误差是「量化表示误差」，真实 GPU kernel 还要叠加累加与舍入差异。

此外，FP8 E4M3FN 的 `448` 最大有限值与 `e4m3` 的指数偏置有关；直接把很大的数 cast 到 FP8 可能产生 `inf` 或 `nan`，所以 vLLM 的 FP8 实现会按 block/channel 选 scale，或使用动态 per-token scale，并避免在敏感层过度压缩。`Fp8Config` 的 `activation_scheme`（static/dynamic）、`weight_block_size` 与 `ignore` 列表（见 `fp8.py:92` 起）正是这些控制的入口。具体默认值与可用组合取决于模型 checkpoint 和 vLLM 版本，读 `Fp8Config` 时以你环境中的 `vllm 0.35.0` 源码为准。

### MoE 的 grouped GEMM、padding 与 CUDA graph

MoE 的计算模式与 dense 不同：每个专家只处理被路由到它的那些 token，token 数量随路由动态变化。常见实现有两条路：

- **Modular / 分离式**：先 dispatch 重排 token，再按专家分组做 grouped GEMM（每个专家的 `M` 是该专家收到的 token 数），再 combine。`RoutedExperts.forward_modular` 注明「Modular kernels use pre-computed routing」，量化方法负责后续 apply（`routed_experts.py:1462-1470`）。
- **Monolithic / 聚合式**：kernel 在一次调用内完成路由后计算，减少中间张量，但对形状、量化和硬件后端有额外约束。`RoutedExperts` 还有 `forward_monolithic`/`forward_monolithic_routed`（`routed_experts.py:1472`、`:1515`），由 `quant_method.is_monolithic` 等条件选择。

为什么 `FusedMoEConfig` 里有 `intermediate_pad`、`skip_padding` 等字段（`fused_moe/config.py:1347` 起）？因为 grouped GEMM 往往要求每组 token 数对齐到某个 tile 大小（如 16/32/64/128），不足时补零 padding；padding 会浪费计算，但能提升 kernel 效率与稳定性。CUDA graph 模式下（[Ch 24](./24-compile-and-cudagraph.md)），动态 token 数还需要按捕获尺寸 padding，`max_capture_size` 等配置与 `FusedMoEConfig` 互相影响。这些属于 GPU/多卡路径，标 `guided`；但读配置时看到 `intermediate_pad`/`skip_padding`/`max_capture_size` 时，应联想到「MoE 与编译/图捕获的耦合」，而不是把它们当成无关参数。

### EPLB 的负载反馈循环

EPLB 不是一次性的静态排布，而是一个运行时反馈循环：

```text
每步/周期性收集专家负载 → 汇总（all-reduce）→ 计算新的专家放置
  → 迁移权重/更新 expert_map → 继续服务
```

`EplbState`（`vllm/distributed/eplb/eplb_state.py:357`）与 `rearrange`（`:968`）承担状态与重排逻辑；在[Ch 22](./22-parallelism.md) 的 EP 小节我们看到 `--enable-eplb` 要求 `--enable-expert-parallel`，并且平台需支持 EPLB。实际部署中，负载统计窗口、迁移频率、冗余专家数量都会影响收益：过于频繁的重排会引入同步/迁移开销，过少则热点专家仍然是瓶颈。这里涉及多卡通信与运行时状态，标 `guided`；理解原理后，排查 MoE 尾延迟时应同时看 router 的专家分布、EPLB 是否开启、以及各 rank 的负载是否均衡。

### 配置分离：linear 与 moe 的量化策略

0.35.0 的 `QuantizationConfigArgs` 把 `linear` 与 `moe` 分开（`vllm/config/quantization.py:180-190`），这不是冗余，而是因为两类层的特性不同：

- **Linear 层**（attention 投影、MLP、LM head）：数量多、形状固定、部分层对精度敏感（如第一层/最后一层、attention 输出投影）；量化策略可以按层 `ignore` 或 `targets` 指定。
- **MoE 层**：专家权重占模型参数的大头，单个专家的 token 数动态变化；量化收益在专家权重上更明显，但 grouped GEMM 的 kernel 支持与线性层不同，可能选择不同的位宽/缩放 scheme。
- **共享专家**：虽与 routed experts 同在 MoE 模块中，但计算路径由 `SharedExperts` 走，默认会跟随 `moe` 的 quantization 配置或模型特定逻辑；若发现精度下降集中在共享专家，可能需要单独调整（具体取决于模型实现与 0.35.0 的 quant 方法）。

阅读 `QuantizationConfigArgs` 与 `QUANT_KEY_NAMES` 时，可按「轴」来思考：weight/activation 键分别指定哪一侧；`linear`/`moe`/`targets` 指定作用对象；`ignore` 排除特定层。这个模型比死记每个 `--quantization-config` 示例更通用。

### 与其他章节的连接

- **与 Ch 11（KV 容量规划）**：FP8 KV 使每 token 字节数减半，最大并发与最大序列长度预算随之变化；计算容量时不要把「理想 2×」当成实际，block 对齐与 scale 开销都要算进去。
- **与 Ch 20（Attention Backend）**：KV dtype 的能力矩阵由后端决定；本机 CPU 的 `CPU_ATTN` 对 FP8 KV 的限制就是「格式存在 ≠ 平台可用」的例子。量化权重的 attention 层还需要检查 `q_scale` 等 scale 是否符合 backend 要求。
- **与 Ch 24（编译与图捕获）**：量化 kernel、MoE 路由与动态形状都会影响 `torch.compile` 的图捕获与 CUDA graph；某些量化方法提供自定义 op/编译支持，某些会引入图断点或回退到 eager。排查「量化后编译失败/性能反而下降」时，要同时看 quant backend 与 compile 配置。
- **与 Ch 25/28（服务与调优）**：`--quantization`、`--quantization-config`、`--kv-cache-dtype`、`--enable-expert-parallel`、`--enable-eplb` 这些开关最终在服务层启动参数生效；性能调优要用真实 GPU 基准（Ch 28），本机只能做账本和数值模拟。

## 动手练习

1. **复现离群值对 per-tensor 与 per-token 的影响**：运行 `ml/vllm/code/23_quant_demo.py`，然后把 `act[2,17] = 40.0` 改成 `4.0`（或删掉离群值），观察 `per-tensor` 与 `per-token` 的 `mean_abs`/`rel_l2` 差距如何缩小。解释为什么离群值越大，粒度差异越明显。
2. **故意制造零缩放错误**：把 `quantize_int8_per_row` 中的 `.clamp_min(1e-12)` 删掉，对一个含全零行的 `[2, 4]` 张量做量化再反量化，打印 NaN 数量并用 `assert not torch.isnan(...)` 复现 demo 的 `AssertionError`；再恢复 `clamp_min`，说明真实 kernel 也必须处理零行。
3. **量化误差与 GEMM 输出的传递**：修改 `23_quant_demo.py`，分别只量化权重（W8A16）、只量化激活（A8W16）、两者都量化（W8A8），比较 `Y = X @ W.T` 的 `rel_l2`。思考为什么「只量化一侧」有时比「两侧都量化」更稳，以及这与 AWQ/GPTQ 的选择有什么关系。
4. **W4 group size 的精度-压缩权衡**：把 `quantize_w4_group` 的 `group_size` 分别设为 32、64、128、256，记录 `rel_l2` 与 `tensor_storage_bytes` 的估算大小，画出/列出折中表。注意 `cols=768` 是否能被每个 group size 整除。
5. **KV capacity 估算**：给定 opt-125m 的 12 层/12 KV head/head_dim 64/FP16，分别计算 KV dtype 为 FP16、FP8 时的每 token 字节数与 4 GiB 预算的最大 token 数；再考虑 `block_size=128`，计算整块数量并说明余数浪费。对照本机实测的 135,552 tokens，解释差异来自哪里（block 对齐、实际可用显存、scale/运行时开销等）。
6. **AutoAWQ/GPTQ 配置边界**：用 `AutoAWQConfig` 分别传 `weight_bits=4` 与 `weight_bits=3`、`group_size=128`、`zero_point=True`、`lm_head_quantized=False`，记录成功/失败结果；再读 `auto_gptq.py` 的 `from_config`，说明 GPTQ checkpoint 的 `bits` 是如何被读取的。不要尝试在没有支持 GPU 的机器上启动量化推理。

## 本章重点整理

- MoE 前向 = router（线性 + top-k，可选 group top-k/renorm）→ dispatch → 各专家 SwiGLU/FFN（grouped GEMM）→ combine（按 top-k 权重加权）→ shared experts（若有）→ 输出。
- vLLM 0.35.0 的 MoE 实现由 `FusedMoEFactory`（`vllm/model_executor/layers/fused_moe/layer.py:95`）创建 `MoERunner`，`RoutedExperts`（`routed_experts.py:81`）持专家权重，`ExpertMapManager` 做全局→本地专家映射（`expert_map_manager.py:66-93`），`SharedExperts` 单独处理共享专家；没有旧式单一 `FusedMoE` 类。
- 专家容量均匀 ≠ 负载均匀：demo 中 4 token×top2 使 8 个专家负载 `[0,2,1,0,2,0,2,1]`，有 3 个闲置；EPLB（`EplbState`、`--enable-eplb`）通过冗余专家与重排缓解热点。
- 量化配置入口：`--quantization`（方法名）/ checkpoint `quant_method` / `--quantization-config`（`QuantizationConfigArgs`，`linear`/`moe`/`ignore`/`targets` + `QuantSpec` 的 weight/activation `QuantKey`）；`QUANT_KEY_NAMES` 列出 FP8 per-tensor/per-token/per-channel/per-block、MXFP8/MXFP4、NVFP4、INT8 per-channel 等键。
- 方法实现：`Fp8Config`（`fp8.py:92`，min cap 75，`Fp8LinearMethod`/`Fp8MoEMethod`）、`AutoAWQConfig`（`auto_awq.py:176`，只支持 4-bit `uint4`，min cap 75）、`AutoGPTQConfig`（`auto_gptq.py:104`，min cap 60）；注册表在 `quantization/__init__.py:164-178`。
- 量化粒度决定离群值影响：per-tensor 会被全局离群值拖累；per-token（激活）与 per-channel（权重）隔离离群值；group-wise 用更多 scale/min 元数据换取局部精度。demo 中 INT8 激活 per-tensor 非离群行 `mean_abs=0.079192` vs per-token `0.003340`；权重 per-tensor `rel_l2=0.094070` vs per-channel `0.007656`；GEMM 输出 INT8 W8A8 per-tensor `rel_l2=0.179777`，细粒度降到 `0.037` 左右，W4A16 group128 `rel_l2=0.098344`（toy 模拟，不代表真实模型精度）。
- 存储账本：`[256,768]` FP16 393,216 B；INT8 per-channel 197,632 B（1.99×，8.042 bit/weight）；W4 group128 104,448 B（3.76×，4.25 bit/weight）；W4 group64 110,592 B（3.56×，4.5 bit/weight）。
- KV cache：FP16 opt-125m 每 token 36,864 B，FP8 理想 18,432 B；135,552 token 的 KV 从 4.654 GiB 降到理想 2.327 GiB。实际受 backend/ISA 支持、per-tensor/per-head scale（`BaseKVCacheMethod` 只支持 per-tensor）、block 对齐与敏感层影响；本机 CPU 不支持 FP8 KV（Ch 20）。
- Activation fallback：请求的激活量化 kernel 不可用时，默认回退到 weight-only（W8A8→W8A16，W4A4→W4A16）并 warning；`VLLM_STRICT_QUANT_SCHEME=1` 禁止 fallback，可能启动失败（`docs/features/quantization/README.md:53-61`）。配置错误真实例：`AutoAWQConfig(weight_bits=3)` → `ValueError: Unsupported num_bits = 3. Supported: 4...`；零行漏 `clamp_min` → `zero_row_dequant=[nan, nan, nan, nan]` 并触发 `AssertionError`。

## 自我检核

- [ ] 不看源码，能否说出 vLLM 0.35.0 中 MoE 的 router、`RoutedExperts`、`ExpertMapManager`、`SharedExperts`、`MoERunner` 与 `FusedMoEFactory` 各自负责什么？为什么没有单一的 `FusedMoE` 类？
- [ ] 给定 64 个专家、EP=4，每个 rank 有多少专家？若 `global_num_experts % ep_size != 0`，`expert_map_manager.py:66-69` 如何分配余数？
- [ ] 为什么 4 个 token、top-2 的 toy 路由会有 3 个专家闲置？专家容量均匀与负载均匀的区别是什么？EPLB 解决哪一个？
- [ ] `QuantizationConfigArgs` 的 `linear`、`moe`、`ignore`、`targets` 分别是什么语义？`QuantSpec` 的 `weight` 与 `activation` 如何组合成 `W8A8`、`W4A16`？
- [ ] `Fp8Config`、`AutoAWQConfig`、`AutoGPTQConfig` 的 `get_min_capability` 分别是多少？为什么「达到 min capability」不等于「所有量化 kernel 都可用/更快」？
- [ ] 为什么 per-token 激活量化能显著降低非离群行的误差？在 FP8 E4M3FN 下这种差距为什么变小？
- [ ] 手算 `[256, 768]` 权重在 INT8 per-channel 与 W4 group128 下的存储字节数、压缩比与有效 bits/weight，并解释与 FP16 的差异来自哪里。
- [ ] 计算 opt-125m（12 层、12 KV head、head_dim 64）在 FP16 与 FP8 KV 下的每 token 字节数与 135,552 token 的容量；为什么实际容量可能小于理想的两倍？
- [ ] `BaseKVCacheMethod` 对 FP8 KV 的 scaling 有什么限制（`kv_cache.py:135-138`）？per-attention-head 量化需要哪些前提？
- [ ] 默认 activation fallback 的触发条件是什么？`VLLM_STRICT_QUANT_SCHEME=1` 改变了什么？它不覆盖哪些回退？
- [ ] `AutoAWQConfig(weight_bits=3)` 的真实错误消息是什么？8-bit AWQ 应该怎样走 Marlin 后端？
- [ ] 量化代码里漏掉 `clamp_min` 为什么会得到 NaN？你会如何写测试防止零行/零列量化错误？
- [ ] 面试题：给定一块 80GB GPU 和一个 FP16 40GB 的 MoE 模型（32 个专家、top-2），你如何在「FP8 W8A8」「AWQ W4A16」「KV FP8」「EP/EPLB」之间做组合决策？请列出你会先验证的指标与可能的风险。

## 延伸阅读

- **[vLLM v0.35.0 — Quantization README](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/features/quantization/README.md)**
  - **读哪里**：开头支持格式概览、`Activation Quantization Fallbacks`（约 53-63 行，含 `VLLM_STRICT_QUANT_SCHEME`）、硬件支持矩阵（约 90-96 行）与 `Supported Hardware` 小节。
  - **能学到什么 / 关联**：W8A8/W4A4 回退到 W8A16/W4A16 的规则与日志、严格模式的行为、不同 GPU/后端对量化格式的支持表；与本章 fallback 与量化取舍两节直接对应。
  - **前提**：知道权重/激活量化与 `W<n>A<m>` 的含义；了解本机 GPU CC 条件（GTX 1050 CC 6.1 < 7.5），能区分文档表格与实测输出。

- **[vLLM v0.35.0 — Quantization Formats](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/features/quantization/formats.md)**
  - **读哪里**：`Scheme` 与 `Kernel` 的区分、`W<n>A<m>` 定义（约 32 行）、`Methods` 与 `Online shorthands` 的说明（约 36-60 行）。
  - **能学到什么 / 关联**：为什么「方法名」「量化 scheme」「kernel 后端」是不同层；预量化 checkpoint 与在线量化的入口差异；与本章 `--quantization`/`--quantization-config` 小节互补。
  - **前提**：已读本章配置入口；知道 `config.json` 中 `quant_method` 的作用。

- **[vLLM v0.35.0 — Quantized KV Cache](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/docs/features/quantization/quantized_kvcache.md)**
  - **读哪里**：`FP8 KV Cache Overview`、`Supported FP8 KV-Cache Quantization Schemes`（per-tensor vs per-attention-head）、`Scale Calibration Approaches`、`Additional kv_cache_dtype Options` 与 `Skipping Specific Layers`。
  - **能学到什么 / 关联**：FP8 KV 的两种 scaling 方案及其 backend 前提、默认 scale=1.0 与校准路径、`--kv-cache-dtype` 取值、混合精度 KV 的跳过层策略；与本章 KV 容量与 `BaseKVCacheMethod` 小节对应。
  - **前提**：读过 [Ch 20](./20-attention-backends.md) 的 KV dtype 能力与 [Ch 11](./11-kv-capacity-planning.md) 的容量公式；知道本机 CPU 不支持 FP8 KV。

- **[vLLM v0.35.0 — `vllm/config/quantization.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/config/quantization.py)**
  - **读哪里**：`QUANT_KEY_NAMES`（44 行起）、`QuantSpec`（111 行起）、`QuantizationConfigArgs`（180 行起）、解析逻辑（约 343 行）。
  - **能学到什么 / 关联**：0.35.0 online quantization 的 `weight`/`activation` 键名与按 `linear`/`moe`/`targets` 分配 scheme 的规则；理解 `QuantKey` 如何取代单一方法名。
  - **前提**：已读本章配置入口；会读 Python `Literal`/dataclass/pydantic 风格配置；知道 `QuantKey` 与缩放粒度的关系。

- **[vLLM v0.35.0 — `vllm/model_executor/layers/fused_moe/layer.py`](https://raw.githubusercontent.com/vllm-project/vllm/v0.35.0/vllm/model_executor/layers/fused_moe/layer.py)**
  - **读哪里**：`determine_expert_counts`（约 74-90 行）、`FusedMoEFactory`（95 行起，返回 `MoERunner`，约 148-160 行）、与 `ExpertMapManager`/`RoutedExperts`/quant method 的连接。
  - **能学到什么 / 关联**：0.35.0 MoE 的构造与组合方式；为什么旧版单一 `FusedMoE` 类已不适用；共享专家与 routed experts 的计数分工。
  - **前提**：读过本章 MoE 组件表与 [Ch 22](./22-parallelism.md) 的 EP 小节；了解 Python 工厂函数与模块组合。

- **[AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)** — Lin et al., 2023
  - **读哪里**：方法部分（activation-aware scaling、保护显著权重）、4-bit 权重与 per-group 设置、实验部分。
  - **能学到什么 / 关联**：为什么 W4A16 需要按激活分布保护显著权重通道、group_size 如何影响精度与存储；理解 `AutoAWQConfig` 的 4-bit pack 与 kernel 需求背后的动机。
  - **前提**：知道 LLM 推理的 decode 带宽瓶颈；了解对称/非对称量化与 group-wise scale。

- **[GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)** — Frantar et al., 2022
  - **读哪里**：逐层量化与二阶误差补偿、4-bit/3-bit 结果、对校准集与 group size 的敏感性。
  - **能学到什么 / 关联**：GPTQ 与 AWQ 同为 weight-only 后训练量化路线的差异；为什么 `AutoGPTQConfig` 支持多种 bits，但硬件 kernel 支持决定实际可用性。
  - **前提**：了解矩阵乘与最小二乘误差的基本概念；已读本章 W4A16 与 GPTQ 配置小节。

- **[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)** — Fedus et al., 2021
  - **读哪里**：MoE 层结构与 top-k 路由、负载均衡辅助损失、专家并行训练/推理的背景。
  - **能学到什么 / 关联**：MoE 为什么需要路由器与 top-k、专家负载不均为何是核心问题；为 vLLM 的 EP/EPLB 与 router 组件提供原始背景。
  - **前提**：知道 Transformer FFN；了解 top-k 与 softmax 的基础；注意本文偏训练，vLLM 是推理实现。

→ [Ch 24 — 编译与图捕获](./24-compile-and-cudagraph.md)
