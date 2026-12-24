# Ch 30 — 分布式部署与扩展

> **目标**：理解 vLLM V1 的多卡与多副本扩展轴——张量并行（TP，Tensor Parallel）、流水线并行（PP，Pipeline Parallel）、数据并行（DP，Data Parallel）、专家并行（EP，Expert Parallel）、预填充/解码上下文并行（PCP/DCP，Context Parallel）——以及 V1 进程数公式、CPU 核数预算、KV connector 与 offload、sleep mode 和预填充-解码分离（PD 分离）；能用纯 Python 拓扑模拟器验证进程数与并行约束，并判断该选哪条扩展轴。

> **环境**：vLLM `0.35.0+cpu`、Python `3.14.4`、i7-7700、15.02 GiB RAM、无满足 CC ≥ 7.5 的可用 GPU。本章本机实测包括 `ml/vllm/code/30_topology_sim.py` 的纯 Python 进程/拓扑计算与 `KVTransferConfig` 配置校验；多卡 TP/PP/DP/EP、PCP/DCP、NCCL/Ray、KV connector 传输、offload、PD 分离与 sleep mode 均标 `guided`，依据 v0.35.0 源码与官方文档，不伪造 GPU 输出。

## 为什么需要这个？

单个 GPU 或单个引擎装不下、扛不住时，扩展并不是「加卡」一个动作，而是回答四个不同问题：

1. **模型装不下**：权重装不进一张卡 → TP（层内切权重）或 PP（按层切阶段）。
2. **单卡吞吐不够、请求很多**：模型放得下但并发不足 → DP（复制模型、每副本独立调度）或增加引擎。
3. **上下文太长**：prefill 太慢或 decode 时 KV 副本太多 → PCP（切 prefill 序列）或 DCP（切 decode KV 的 token 维）。
4. **TTFT 与 ITL 互相干扰**：想分别调 TTFT/ITL、控制 tail ITL → PD 分离（实验特性，**不提高吞吐**）。

把这些轴混在一起，就会得到错误结论：

- 以为加 TP 一定线性提高吞吐，忽略每层 all-reduce 同步和通信开销。
- 以为 DP 切了模型权重，实际 DP 是**复制**整个模型，用更多 GPU 换更多并发。
- 以为 DCP 增加了 GPU 或增加了 KV 总量，实际 DCP 不增加 GPU 数，只沿着 token 维切 KV、减少 TP 造成的 KV 重复。
- 以为 PD 分离是吞吐优化，官方文档明确写 `Disaggregated prefill DOES NOT improve throughput`（`docs/features/disagg_prefill.md:16`），它解决的是延迟结构与 tail ITL。

先选轴，再算进程数与 CPU，最后才是调参。顺序错了，故障会从「显存不够」变成「CPU 饥饿」「NCCL 卡住」或「KV 重复浪费」。

## 先建立直觉

把 vLLM 的扩展想成两种完全不同的动作：**切一个模型** 与 **复制多个引擎**。

```text
切一个模型（单副本变大）
  TP   同一层权重切开，每张卡算一部分 → 层内 all-reduce
  PP   按层切成阶段，阶段之间传激活 → 流水线气泡
  EP   只对 MoE：专家分散到不同 GPU → all-to-all 通信
  PCP  把长 prefill 的 token 切成块 → 需要 PCP 倍 GPU
  DCP  把 decode 的 KV 沿 token 维切 → 不加 GPU，只减 KV 重复

复制多个引擎（多副本变多）
  DP   每个副本一份完整模型 + 自己的 EngineCore/调度器/KV
  PD   把 prefill 与 decode 拆到不同实例，用 KV connector 传 KV
```

进程视角同样重要。V1 引擎不是「一张卡一个进程」那么简单：

```text
客户端 HTTP
   ↓
API Server 进程（A 个，默认 = DP）       tokenize / 路由 / 流式返回
   ↓ ZMQ
EngineCore 进程（每个 DP rank 1 个）     调度、KV 管理、分发执行
   ↓
GPU Worker 进程（DP × PP × TP × PCP）    每 GPU 一个，执行前向与内存管理
   ↓
DP Coordinator（仅 DP > 1 时 1 个）      DP 间负载协调 / MoE 同步
```

先记住这三个直觉：**DP 复制、TP/PP/EP 切模型、PCP/DCP 切长上下文**；**进程数不是 GPU 数**；**通信与同步决定扩展效率**。

## 并行轴全景：TP / PP / DP / EP / PCP / DCP

| 轴 | 切什么 | GPU 数变化 | 主要目标 | 代价/约束 |
| --- | --- | --- | --- | --- |
| TP | 同层权重与计算 | × TP | 单卡放不下，单节点分摊 | 每层集合通信；优先单节点高带宽互联 |
| PP | 按层切阶段 | × PP | 跨节点放模型、支持不均分 | 阶段间传激活；有流水线气泡 |
| DP | 复制模型与引擎 | × DP | 多请求并发与吞吐 | 每副本完整权重；需要足够请求量 |
| EP | MoE 专家分布 | 与 TP/PCP/DP 组合 | MoE 专家本地化与效率 | all-to-all 后端与依赖复杂，GPU 专属 |
| PCP | prefill 序列 token | × PCP | 长上下文 prefill 的 TTFT | 需 PCP 倍 GPU；功能约束多、实验性 |
| DCP | decode KV 的 token 维 | 不变 | 减少 TP 下的 KV 重复 | 通信增加；受 `tp/H` 上限约束 |

几条源码级事实先钉住：

- `ParallelConfig.world_size` 的实际赋值是 `PP × TP × PCP`（`vllm/config/parallel.py:1195-1201`），`world_size_across_dp = world_size × DP`（`:831-833`）。
- 字段说明 `prefill_context_parallel_size` 写明：PCP 扩大进程 world size，但不增加 KV shard 数（`parallel.py:256-261`）。
- `parallel.py:542-543` 的字段注释仍写 `world_size is TPxPP`，而下方赋值已包含 PCP；以赋值逻辑为准。
- `docs/design/arch_overview.md:111` 的进程表默认 `PCP=1`，写成 `N (= DP x PP x TP)`；有 PCP 时按 `DP × PP × TP × PCP` 计 worker 数。

## 单副本选型：先装得下，再谈快

官方在 `docs/serving/parallelism_scaling.md:3-10` 给出单副本的三步默认策略：

- 单 GPU 放得下：不做分布式推理。
- 单 GPU 放不下、单节点多卡放得下：用 TP，`tensor_parallel_size` 取该节点 GPU 数。
- 单节点放不下：TP + PP；通常 `TP` 取每节点 GPU 数、`PP` 取节点数。

两个容易忽略的例外来自 `:22-23`：GPU 数不能整除模型或切分不均时，用 `tensor_parallel_size=1` + `pipeline_parallel_size=GPU 数` 做不均分；节点内没有 NVLink（如 L40S）时，PP 的通信开销比 TP 更低，优先考虑 PP。

模型能装下后，看启动日志里的容量行（示例来自 `parallelism_scaling.md:15-20`）：

```text
GPU KV cache size: 643,232 tokens
Maximum concurrency for 40,960 tokens per request: 15.70x
```

`GPU KV cache size` 是当前实例所有 rank 可存 KV 的总 token 容量；`Maximum concurrency` 用 `ModelConfig.max_model_len` 作为每请求 token 数做估算（这里 40,960 就是该配置的 `max_model_len`），它是估算值而非保证。若容量低于目标，加 GPU/节点、提高可用显存，或用更低精度的 KV cache；若并发需求本身可降，缩小 `max_model_len` 与 `max_num_seqs`。容量推导见 [Ch 02 — KV cache 与指标](./02-kv-cache-and-metrics.md) 与 [Ch 11 — KV cache 初始化与容量规划](./11-kv-capacity-planning.md)。单节点默认用原生 `multiprocessing`，多节点默认用 Ray，可用 `distributed_executor_backend` / `--distributed-executor-backend` 覆盖为 `mp` 或 `ray`（`parallelism_scaling.md:29-35`）。多节点要求每个节点的模型路径、Python 包与容器镜像一致；Ray 只是执行运行时，不改变 TP/PP 的切分语义（`parallelism_scaling.md:59-77`）。

## V1 进程模型与 CPU 预算

`docs/design/arch_overview.md:69-125` 定义四个角色：API Server（`A` 个，默认等于 DP）、EngineCore（每 DP rank 1 个）、GPU Worker（每 GPU 1 个）、DP Coordinator（DP > 1 时 1 个）。官方给出的最小物理核数公式在 `docs/configuration/optimization.md:537-543`：

```text
Minimum physical cores = A + DP + N + (1 if DP > 1 else 0)
```

其中 `A` 默认是 `DP`，`N` 是 GPU 总数。超线程开启时，vCPU 至少是物理核的两倍：`2 × (2 + N)`（单 API/单引擎的默认情形，`optimization.md:528-533`）。`vllm serve` 的 API server 默认数量由 `vllm/entrypoints/cli/serve.py:108-152` 决定：internal LB 用 `data_parallel_size`，hybrid LB 用 `data_parallel_size_local`，multi-port / external LB / Rust frontend 为 1。

两个官方算例：

- 4 GPU、TP=4：`1 API + 1 EngineCore + 4 Worker = 6` 个进程（`docs/design/arch_overview.md:113-117`）。
- 8 GPU、DP=4、TP=2：`4 API + 4 EngineCore + 8 Worker + 1 Coordinator = 17` 个进程（`optimization.md:541-543`），需要至少 17 个物理核，HT 下 34 vCPU。

为什么不能按 GPU 数配 CPU：EngineCore 是忙循环调度器，Worker 负责模型执行，API Server 负责 tokenization/图像加载/模板渲染；核数不足会造成 CPU 争抢，延迟和吞吐一起变差（`optimization.md:514-535, 545-560`）。本机 `30_topology_sim.py` 的 `min_HT_vCPU` 列就是把总进程数乘 2。

> 如果你对 V1 引擎进程与调度器还不熟，先回看 [Ch 04 — vLLM 架构总览](./04-v1-architecture-map.md) 与 [Ch 25 — 服务栈](./25-serving-stack.md) 的请求入口章节。

### DP 的容量账与准入控制

DP 的每个 rank 是独立 EngineCore，拥有独立 KV cache 与调度器；`--max-num-seqs` 按 DP rank 各自生效，而 `--max-num-queued-reqs` 与 `--max-num-queued-tokens` 是**整个服务**层面的准入限制（`docs/serving/data_parallel_deployment.md:32-38`）。文档例子：`--data-parallel-size=4 --max-num-seqs=256 --max-num-queued-reqs=256` 时，总在途请求达到 256 就拒绝新请求，即使 4 个 rank 理论上可同时跑 1024 条；排队上限应按 `data_parallel_size × max_num_seqs` 加期望队列深度来设。

MoE 的 DP 还有额外约束：attention 层可以按 DP 复制，expert 层默认按 `DP × TP` 组成 TP 组；每次前向所有 rank 必须对齐并同步，没有请求的 rank 也要做 dummy 前向，这正是 DP Coordinator 存在的原因（`data_parallel_deployment.md:7-17`）。Coordinator 启动时前端最多等 120 秒上报 ZMQ 地址（`--data-parallel-coordinator-startup-timeout-seconds`）；多节点 + multiprocessing 下远端 rank 等待 rank 0 的上限约 5 分钟（`:23-28`）。

## 纯 Python 拓扑模拟器：`30_topology_sim.py`

脚本不 import vLLM、不启动引擎，只用数据类复刻上述公式与 `ParallelConfig` 的约束：检查 `GPUs = TP×PP×PCP×DP`，计算 `API + EngineCore + Workers + Coordinator`，给出最小物理核与 2-way HT 的 vCPU，并输出 EP size 与 DCP 的 KV 重复倍数。默认全表（本机真实输出）：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/30_topology_sim.py
```

```text
scenario           | GPUs | TP/PP/DP/PCP/DCP | API | Core | Work | Coord | Total | min_HT_vCPU
------------------------------------------------------------------------------------------------
single-gpu         |    1 | 1/1/1/1/1      |   1 |   1 |    1 |     0 |     3 |     6
tp4                |    4 | 4/1/1/1/1      |   1 |   1 |    4 |     0 |     6 |    12
tp4-pp2            |    8 | 4/2/1/1/1      |   1 |   1 |    8 |     0 |    10 |    20
dp4-tp2            |    8 | 2/1/4/1/1      |   4 |   4 |    8 |     1 |    17 |    34
tp2-pp2-dp2        |    8 | 2/2/2/1/1      |   2 |   2 |    8 |     1 |    13 |    26
tp4-dcp4           |    4 | 4/1/1/1/4      |   1 |   1 |    4 |     0 |     6 |    12
tp2-pcp2           |    4 | 2/1/1/2/1      |   1 |   1 |    4 |     0 |     6 |    12
api2-dp2-tp2       |    4 | 2/1/2/1/1      |   2 |   2 |    4 |     1 |     9 |    18
```

看单场景明细（`--scenario dp4-tp2`，本机真实输出）：

```text
[dp4-tp2]
invariant: GPUs = TP*PP*PCP*DP = 2*1*1*4 = 8
processes: API + EngineCore + GPU_workers + DP_coordinator = 4 + 4 + 8 + 1 = 17
cpu_sizing: min physical cores=17, min vCPUs with 2-way HT=34
ep_size=8 (TP*PCP*DP)
```

故意给出不一致的拓扑（`--scenario invalid`，`gpus=8, tp=2, pp=2, dp=1`，本机真实输出）：

```text
deliberate_invalid_topology: gpus=8 tp=2 pp=2 dp=1 pcp=1 dcp=1
exception_type=ValueError
GPU invariant violated: gpus=8 != TP*PP*PCP*DP=2*2*1*1=4
```

### 用模拟器推演一个混合拓扑

把 TP=4、DP=2、H=2 个 KV head、DCP=2 放进 8 GPU（本机真实输出）：

```bash
.scratch/vllm-env/bin/python ml/vllm/code/30_topology_sim.py \
  --gpus 8 --tp 4 --pp 1 --dp 2 --pcp 1 --dcp 2 --kv-heads 2
```

```text
[custom]
invariant: GPUs = TP*PP*PCP*DP = 4*1*1*2 = 8
processes: API + EngineCore + GPU_workers + DP_coordinator = 2 + 2 + 8 + 1 = 13
cpu_sizing: min physical cores=13, min vCPUs with 2-way HT=26
ep_size=8 (TP*PCP*DP)
kv_heads=2 dcp=2 kv_duplication_without_dcp=2 with_dcp=1
```

这组输出把三本账放在一起：API server 默认取 `DP=2`；8 个 GPU worker 加 2 个引擎、1 个 coordinator 得到 13 进程；TP=4、KV head=2 时 KV 重复为 2×，开 DCP=2 后降到 1×（`max(1, TP/(H×DCP))`），而 GPU 数仍是 8。DCP=2 能通过校验，是因为 `PCP=1` 且 `TP % DCP == 0`，并满足 `DCP ≤ TP/H`；把 `--dcp` 改成 3 时脚本会抛 `ValueError: tp_size=4 must be divisible by dcp_size=3`（本机真实运行，退出码 1）。

模拟器只做**算式与约束检查**，不代表真实硬件性能；它把 `docs/design/arch_overview.md`、`docs/configuration/optimization.md:537` 与 `vllm/config/parallel.py:1195-1201` 的公式落到可执行的校验里。真实多卡部署还会受到互联带宽、NCCL、Ray、显存与模型结构影响，均为 `guided`。

## 上下文并行：PCP 与 DCP

**PCP（Prefill Context Parallel）** 解决长上下文 prefill 的 TTFT：把 prefill 请求的 `T` 个新 token 切成 `N` 块，每 GPU 算一块；KV 拷贝策略分为 partial query/full KV 与 partial query/partial KV（ring-attention）两条路线（`docs/serving/context_parallel_deployment.md:8-24`）。ROCm 上 DeepSeek-V4.1-Flash 的示例配置是 `--tensor-parallel-size 2 --prefill-context-parallel-size 2`，文档明确写 **TP 与 PCP 相乘，因此 TP=2 + PCP=2 需要 4 张 GPU**（`:25-35`）；该模式要求 `PP=DP=DCP=1`，且不支持 microbatching、投机解码、KV transfer、prefix caching、MegaMoE 与 ROCm monokernel（`:27-34`）。

**DCP（Decode Context Parallel）** 解决 decode 阶段的 KV 重复：若模型有 `H` 个 KV head，TP 把 KV 沿 `H` 维切分；当 `TP > H` 时，每卡上的 KV 会被复制 `TP / H` 份（`context_parallel_deployment.md:48-56`）。DCP 沿 token 维 `T` 再切，把重复降到 `max(1, TP / (H × DCP))`；它**不增加 GPU 数**，只减少重复，代价是通信增加（`:54-60`）。文档案例（`:62-68`）：

| 模型 | KV heads | 部署 | 不加 DCP 的重复 | 加 DCP 后 |
| --- | --- | --- | --- | --- |
| DeepSeek-R1（MLA） | 1 | TP=8 | 8× | DCP=8 → 1× |
| Kimi-K2 | 1 | TP=16 | 16× | DCP=8 → 2×；DCP=16 → 1× |
| Qwen3-235B-A22B | 4 | TP=8 | 2× | DCP=2 → 1× |

源码约束在 `vllm/config/parallel.py:765-777`：`PCP=1` 时要求 `TP % DCP == 0`；`PCP>1` 时 `DCP ∈ {1, PCP, TP × PCP}`。模拟器也检查这些条件；运行 `--scenario tp4-dcp4`（本机真实输出）：

```text
[tp4-dcp4]
invariant: GPUs = TP*PP*PCP*DP = 4*1*1*1 = 4
processes: API + EngineCore + GPU_workers + DP_coordinator = 1 + 1 + 4 + 0 = 6
cpu_sizing: min physical cores=6, min vCPUs with 2-way HT=12
ep_size=4 (TP*PCP*DP)
kv_heads=1 dcp=4 kv_duplication_without_dcp=4 with_dcp=1
```

注意 `tp4-dcp4` 仍是 4 GPU、6 进程；DCP 没有把 GPU 数乘 4。DCP 的适用顺序是先加大 TP 到满意，再加 DCP 压 KV 重复（`context_parallel_deployment.md:68`）；本机无法运行任何多卡 DCP 部署，以上均为 `guided`。

## DP、负载均衡与 EP（`guided`）

**DP** 启动多个独立引擎副本，每个副本有完整模型、自己的 EngineCore/调度器/KV cache，不同请求发给不同副本。`docs/serving/data_parallel_deployment.md` 的三个小节给出部署与负载均衡方式（Internal 30–38 行、Hybrid 92–103 行、External 104–130 行）：

- **Internal LB**：默认 `--data-parallel-size`，由 API Server 在内部按各引擎 running/waiting 队列路由；可用 `--api-server-count` 扩展 API Server 进程，但共享一个 HTTP 端口。
- **Hybrid LB**：`--data-parallel-hybrid-lb`，每个节点有自己的 API Server，只路由到本节点 local DP ranks，再由上游负载均衡分发；需要 `--data-parallel-size-local` 与 `--data-parallel-start-rank`，不能与 `--headless` 同用。
- **External LB**：把每个 DP rank 当独立部署，由外部路由器按遥测分发；MoE 的 DP+EP 也支持这种拓扑。

DP 适合「模型能装下、并发请求多」的场景；单请求延迟与 TP/PP 更相关。DP 下每个引擎有独立的 KV cache 与调度器，因此进程数、CPU 核数都按副本增长；8 GPU、DP=4、TP=2 的 17 进程算例就是 DP+TP 组合。

**EP** 用于 MoE 模型：专家分散到不同 GPU，通常与 DP 联用（`docs/serving/expert_parallel_deployment.md:3-5`）。v0.35.0 中 EP group 跨 `TP × PCP × DP` 个 rank（`vllm/config/parallel.py:797-803`；另一处 `:1527-1533` 同样把 `tensor_parallel_size × data_parallel_size × prefill_context_parallel_size` 作为 EP size）；默认 PCP=1 时即 `TP × DP`。模拟器输出中的 `ep_size=8 (TP*PCP*DP)` 对 `dp4-tp2` 就是 2×1×4=8。EP 的 all-to-all 后端包括 `auto`、`allgather_reducescatter`、`deepep_high_throughput`（多节点 prefill）、`deepep_low_latency`（多节点 decode）、`mooncake_ep`、`flashinfer_nvlink_one_sided` 等，需要 DeepEP 等额外依赖和特定 GPU/互联（`expert_parallel_deployment.md:34-46`）。这些在本机均不可运行，标 `guided`。

## 预填充-解码分离与 KV connector（`guided`）

**PD 分离**把 prefill 与 decode 放进不同的 vLLM 实例，用 KV connector 传 KV。官方文档给出两个理由（`docs/features/disagg_prefill.md:8-16`）：分别调 TTFT 与 ITL（可给 prefill 和 decode 配不同 TP/PP），以及控制 tail ITL；同时明确 **不会提高吞吐**，且整个特性仍是 experimental。文档支持的 connector 有 `ExampleConnector`（仅测试/调试）、`NixlConnector`、`MooncakeConnector`、`LMCacheConnectorV1`、`OffloadingConnector`、`MultiConnector`、`FlexKVConnectorV1`、`MoRIIOConnector`（ROCm）等。

| connector | v0.35.0 文档中的定位 |
| --- | --- |
| `NixlConnector` | 官方建议的生产选项之一；默认 pull（D 读 P），可切 push |
| `NixlPushConnector` | 等价于 `NixlConnector` + `transfer_mode="push"`：P 主动写 D 的预分配内存 |
| `MooncakeConnector` | 官方建议的另一生产选项，含多模态/encoder cache 等扩展 |
| `LMCacheConnectorV1` / `LMCacheMPConnector` | LMCache 作为传输/共享层；MP 模式有独立 `lmcache server` |
| `OffloadingConnector` | 把 KV offload 到 CPU/文件层（见下一节） |
| `MultiConnector` | 按顺序组合多个 connector，由其子 connector 决定角色 |
| `ExampleConnector` | 仅供测试/调试，磁盘后端 |
| `FlexKVConnectorV1` | 分布式 KV store 与多级缓存管理 |
| `MoRIIOConnector` | 仅 ROCm |

配置通过 `--kv-transfer-config` 传入 `KVTransferConfig` 字段（`vllm/config/kv_transfer.py:85-121`）：`kv_connector`、`engine_id`、`kv_buffer_device`、`kv_role`（`kv_producer` / `kv_consumer` / `kv_both`）、`kv_port`（默认 14579）、`kv_connector_extra_config`、`kv_connector_module_path`、`kv_load_failure_policy`（默认 `fail`，可改 `recompute`）。校验逻辑在 `:131-145`：`kv_connector` 非空而 `kv_role` 缺失时直接抛 `ValueError`，非法 role 也会被拒绝。例如 NIXL 典型配置使用 `{"kv_connector":"NixlConnector","kv_role":"kv_both"}`（完整示例见 `disagg_prefill.md:30-36`）。

NIXL 默认是 **pull**：D 侧从 P 侧读取 KV；`NixlPushConnector` 或 `transfer_mode="push"` 改为 P 主动写入 D 的预分配内存（`docs/design/nixl_kv_push_connector.md:3-18`）。为避免 P 在 D 崩溃或排队时长期占用 KV，NIXL 使用租约与心跳（`docs/design/nixl_kv_cache_lease.md:3-61`）：初始租约默认 30s，D 在请求进入 scheduler 后即开始心跳，间隔约 `lease_duration // 6`（约 5s），每次把租约延长约 `lease_duration * 2/3`（约 20s）；如果 D 停止心跳，P 很快回收 block；请求尚未进入 D 调度器时，通过 `remote_blocks_expiry_time` 与 `remote_lease_extension` 避免读到已回收的 KV（stale read）。这些协议细节本机未运行，全部为 `guided`。

### 配置校验：`KVTransferConfig` 的正常与失败路径

不用 GPU 也能验证 KV connector 配置是否自洽。本机真实运行：

```bash
.scratch/vllm-env/bin/python - <<'PY'
from vllm.config import KVTransferConfig

cfg = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_both")
print("valid_transfer:", cfg.kv_connector, cfg.kv_role, cfg.kv_port, cfg.kv_load_failure_policy)
try:
    KVTransferConfig(kv_connector="NixlConnector")
except ValueError as exc:
    print("exception_type=", type(exc).__name__)
    text = str(exc).splitlines()
    for line in text[:4]:
        print(line)
PY
```

```text
valid_transfer: NixlConnector kv_both 14579 fail
exception_type= ValidationError
1 validation error for KVTransferConfig
  Value error, Please specify kv_role when kv_connector is set, supported roles are ('kv_producer', 'kv_both', 'kv_consumer') [type=value_error, input_value=ArgsKwargs((), {'kv_connector': 'NixlConnector'}), input_type=ArgsKwargs]
    For further information visit https://errors.pydantic.dev/2.14/v/value_error
```

正常路径确认默认 `kv_port=14579`、`kv_load_failure_policy='fail'`；失败路径说明 connector 必须配 `kv_role`，Pydantic 会把 `KVTransferConfig.__post_init__` 的 `ValueError` 包成 `ValidationError`。这是纯配置验证，不能替代 P/D 实例间真实 KV 传输，运行部分仍为 `guided`。

## KV offload 与 sleep mode（`guided`）

**OffloadingConnector** 把完成的 KV block 异步 offload 到 CPU 主存或二级存储，扩展 prefix cache：`CPUOffloadingSpec`（默认，单 CPU 层）、`TieringOffloadingSpec`（CPU 主层 + 二级层，二级必须经 CPU 中转）、`FSOffloadingSpec`（直接 GPU↔文件，依赖 `gds`/cuFile）（`docs/features/kv_offloading_usage.md:1-95`）。它目前只支持 CUDA、ROCm、XPU；CPU 平台的 host 内存缓存已在课程中作为 KV 预算讨论，不走这个 Connector。`max_load_tokens` 可按请求限制从 offload 存储加载的 token 数（实验特性，`:30-60`）。

**Sleep mode** 用于在推理间隙释放 GPU 资源：仅支持 CUDA、ROCm、XPU（`docs/features/sleep_mode.md:1-20`）。两个级别：

- **Level 1**：把模型权重 offload 到 CPU 内存并丢弃 KV cache；需要足够 host RAM 存放权重，适合同模型重新唤醒。
- **Level 2**：丢弃参数与 KV，保留加载时分配的其他状态（如 RoPE scaling 等）在 GPU 上；适合 RLHF 权重更新，因为旧参数无需备份，唤醒后用 `collective_rpc("reload_weights")` 重新加载权重（`sleep_mode.md:26-44, 96-117`）。

Python API 是 `enable_sleep_mode=True`、`llm.sleep(level=1|2)`、`llm.wake_up()` 与 `wake_up(tags=["weights"]|["kv_cache"])`（`sleep_mode.md:62-95`）。在线服务需设置 `VLLM_SERVER_DEV_MODE=1` 并传 `--enable-sleep-mode`，然后调用 `/sleep?level=...` 与 `/wake_up`；官方明确开发端点不应暴露给用户（`sleep_mode.md:242-268`）。在 CPU 平台上启用会直接报 `ValueError: Sleep mode is not supported on current platform.`（`vllm/config/model.py:704-718`），因此本机无法实测。

## 底层机制：一个请求在分布式引擎里的路径

```text
POST /v1/completions
  → API Server：tokenize、chat template、构造请求
  → DP 路由：internal LB 按 running/waiting 选一个 EngineCore
  → EngineCore：scheduler 分配 token budget → KV cache manager 分配 block
  → Executor：把模型前向分发到 GPU workers
       TP：层内 all-reduce；PP：阶段间传激活；
       EP：MoE 层 all-to-all；PCP：prefill 序列分块；DCP：decode KV 分片
  → Sampler：采样（可跨 TP rank 分片）
  → EngineCore 返回 token → API Server 流式输出
```

公式速查：

```text
单引擎 world size   = PP × TP × PCP
GPU workers         = DP × PP × TP × PCP
总进程数            = A + DP + workers + (1 if DP > 1 else 0)
最小物理核          = 总进程数；2-way HT 时 vCPU ≈ 2 × 总进程数
EP size             = TP × PCP × DP
KV 重复（TP > H）   = max(1, TP / (H × DCP))
```

把常见瓶颈映射到轴：

| 现象 | 先检查 | 可能扩展轴 |
| --- | --- | --- |
| 模型权重单卡 OOM | 权重/层数/量化 | TP（单节点）或 PP（多节点/不均分） |
| 单请求延迟高 | prefill/decode、通信 | TP/PP 扩大，或 DCP 减 KV 重复 |
| 并发请求排队 | `num_requests_waiting`、KV block | DP 增加副本，或加 KV 容量 |
| 长上下文 TTFT 高 | prompt 长度、prefill 时间 | PCP（实验性）或 TP |
| Decode 期每卡 KV 副本大 | `TP / H` | DCP（不增加 GPU） |
| TTFT 与 ITL 互相干扰 | tail ITL、调度形状 | PD 分离（不提高吞吐，实验性） |
| GPU 空闲但 CPU 满载 | 音视频/分词/调度线程 | 增加物理核与 API server 数；检查 `A + DP + N + (1 if DP > 1 else 0)` |

## 对比与取舍

选型时按下面顺序排除，避免一步跳到复杂方案：

1. **单 GPU 是否装得下**：装得下且并发不高，不引入分布式。
2. **单节点装不下**：先 TP；GPU 数不均分或没有高速互联时改 PP（常用 TP=1）。
3. **跨节点装不下**：TP + PP，默认 Ray；保证节点环境与模型路径一致。
4. **模型装得下但并发不足**：DP；先确认准入上限与 KV 容量足够，再调 API server 数。
5. **长上下文或 KV 重复**：评估 PCP（需额外 GPU）或 DCP（不加 GPU、减重复），注意实验性与功能约束。
6. **延迟结构问题**：只在前五步都不解决时评估 PD 分离，并记住它不提高吞吐且仍是实验特性。

| 选择 | 好处 | 代价 | 什么时候值得 |
| --- | --- | --- | --- |
| TP | 单卡放不下时把权重与计算摊到同节点多卡 | 每层 all-reduce，强依赖互联带宽 | 模型能放进单节点且 GPU 有 NVLink/高速互联 |
| PP | 跨节点放模型、支持不均分层切分 | 阶段间激活传输、流水线气泡 | 单节点 GPU 不够，或 GPU 数不能整除模型 |
| DP | 线性增加并发引擎，每副本独立 KV | 权重副本多、CPU/进程翻倍 | 请求并发高、模型副本放得下 |
| EP | MoE 专家本地化，配合 DP 提高效率 | 依赖 DeepEP/all2all 后端与拓扑 | MoE 模型且 GPU/互联满足要求 |
| PCP | 降低长 prefill 的 TTFT | PCP 倍 GPU，功能约束多，实验性 | 长上下文 prefill 是主要瓶颈 |
| DCP | 消除 TP > H 时的 KV 重复 | 增加 decode 通信，受 `TP/H` 上限 | 需要更多 KV 容量或 batch，且已用较大 TP |
| PD 分离 | 分别调 TTFT/ITL、控制 tail ITL | 架构复杂、KV 传输、实验性；不提高吞吐 | 延迟结构比吞吐更重要、tail ITL 难控 |
| Chunked prefill | 已有能力，控制 tail ITL | 需要选合适的 chunk 大小 | 不想引入 PD 复杂度时优先尝试 |

Sleep mode 的两级取舍也可并列：Level 1 保留权重在 host RAM、唤醒快，但需要足够 CPU 内存；Level 2 不备份参数、释放更多 host RAM，适合权重会更新或 host 内存紧张，但唤醒后必须重新加载权重（`sleep_mode.md:26-44`）。Offload 单层与多层同理：CPU tier 实现简单；二级 tier 扩大容量，但所有二级访问都要经 CPU 中转，延迟更高。

## 踩雷集锦

1. **错误直觉：加 GPU 就线性增加吞吐。→ 正确认识：TP/PP/PCP 增加通信与同步，DP 需要足够请求才能填满副本；PD 分离官方明确不提高吞吐。先判断瓶颈在容量、并发、长上下文还是延迟结构。
2. **错误直觉：DP 会和 TP 一样切模型权重。→ 正确认识：DP 复制完整模型与引擎，每个 DP rank 有自己的 EngineCore 与 KV cache；它换的是并发与吞吐，不是单卡显存。
3. **错误直觉：DCP 会占更多 GPU 或增加 KV 总量。→ 正确认识：DCP 不改变 GPU 数，只在 TP 大于 KV head 数时减少 KV 副本；文档范围是 `[1, tp_size/H]`，通信开销随 DCP 增大。
4. **错误直觉：PD 分离是吞吐优化，可以直接替代 chunked prefill。→ 正确认识：PD 分离解决 TTFT/ITL 解耦与 tail ITL 控制，不提高吞吐且仍是实验特性；chunked prefill 是低复杂度替代方案。
5. **错误直觉：按 GPU 数配 CPU 核就够了。→ 正确认识：进程数是 `A + DP + N + (1 if DP>1 else 0)`，DP、API server、Coordinator 都要额外核；EngineCore 忙循环对 CPU 饥饿敏感，HT 下需要 2 倍 vCPU。
6. **错误直觉：任何平台都能 sleep mode，或可以把 dev 端点暴露给用户。→ 正确认识：仅 CUDA/ROCm/XPU；在线需要 `VLLM_SERVER_DEV_MODE=1` 与 `--enable-sleep-mode`，官方明确开发端点不应暴露；CPU 平台启用直接抛 `ValueError`。
7. **错误直觉：所有 KV connector 都是生产可用，配置里只写 connector 名即可。→ 正确认识：`ExampleConnector` 仅测试；`kv_connector` 非空时必须同时给 `kv_role`，否则启动校验报错（`kv_transfer.py:131-145`）。
8. **错误直觉：设了 `--data-parallel-size 4`，总并发就是 4 × `max_num_seqs`。→ 正确认识：`--max-num-seqs` 按 rank 生效，但 `--max-num-queued-reqs`/`--max-num-queued-tokens` 是全服务准入限制；按文档例子，256 条在途就拒绝新请求，即使 4 个 rank 可跑 1024 条。

## 进阶：再往深一层

### 为什么 PCP 与 DCP 的 KV 影响不同

PCP 作用于 prefill 阶段：把长序列的 query/key/value 计算分摊到多个 rank，扩大 world size；文档明确它不增加 KV shard 数（`parallel.py:256-261`）。DCP 作用于 decode 阶段：沿 KV 的 token 维 `T` 做交错分片，不增加 world size，也不改变 GPU 数，只把 `TP/H` 的 KV 重复按 `DCP` 压下去（`context_parallel_deployment.md:48-60`）。因此 `TP × PCP` 决定进程 world size，而 `DCP` 只影响 decode 的 KV 布局与通信。源码校验还规定：`PCP=1` 时 `TP % DCP == 0`，`PCP>1` 时 `DCP` 只能是 `1`、`PCP` 或 `TP×PCP`，不能任意填。

### 租约与 stale read 为什么重要

PD 分离中，P 完成 prefill 后必须保留 KV，等 D 来读；如果 D 崩溃，P 需要及时回收，否则后续请求的可用 KV 被“死块”占住。固定 timeout 太短会让排队中的 D 还没读到就被回收（不必要重算）；太长会让 P 持有数 GB 死块。NIXL 的解法是短初始租约（30s）+ D 的周期性心跳延长（约 20s）+ D 调度器在请求进入时就开始跟踪（`nixl_kv_cache_lease.md:14-61`）。同时，请求在路由/代理排队而未进入 D 调度器时不会心跳，P 会按租约回收 block；若此时 D 仍发起读，就会读到别的请求的 KV。`remote_blocks_expiry_time` 与 `remote_lease_extension` 让 D 在读之前检查 lease 是否仍在安全边界内，避免这种 stale read。

### `guided` 边界说明

本章可实测的范围只有 `30_topology_sim.py`：拓扑不变量、进程数、CPU 预算、EP size、DCP 重复倍数与非法拓扑的 `ValueError`。以下均为 v0.35.0 源码/文档结论、本机未实测：TP/PP/DP/EP/PCP/DCP 的真实多卡运行与性能、NCCL/Ray、DP 内外部负载均衡、EP all2all 后端、PD 分离与 NIXL lease/push、OffloadingConnector、sleep mode，以及所有 GPU 显存/吞吐数字。

## 动手练习

1. 运行 `30_topology_sim.py` 默认全表，手算 `single-gpu`、`tp4`、`dp4-tp2` 三行的 `Total` 是否与公式 `A + DP + N + (1 if DP>1 else 0)` 一致；说明为什么 `dp4-tp2` 是 17 而不是 12。
2. 对照 `--scenario tp4-pp2` 与 `--scenario dp4-tp2`：两者都是 8 GPU，为什么进程数分别是 10 和 17？在什么请求模式（单请求慢 vs 多请求并发）下分别选它们？
3. 运行 `--scenario tp4-dcp4` 与 `--scenario invalid`：解释 `dcp=4` 为什么没有增加 GPU 数，以及 `ValueError` 中的不变量是什么；再改一个参数使非法拓扑变成合法。
4. 设计一个 8 GPU 单节点部署：模型需要 4 卡才能放下，线上并发请求很多且 KV 压力大。用模拟器（`--gpus 8 --tp 4 --dp 2`）估算进程数与最小物理核/HT vCPU，并说明 TP 与 DP 各解决什么问题。
5. 阅读 `docs/features/disagg_prefill.md:8-16` 与 `docs/features/sleep_mode.md:26-44`，各用三句话总结 PD 分离和 sleep level 1/2 的目标、代价与适用场景，并说明为什么本机不能实测它们。
6. 运行 `KVTransferConfig` 的正常/缺 `kv_role` 小实验，并对照 `vllm/config/kv_transfer.py:131-145` 解释为什么这个错误发生在配置校验期，而不是等 P/D 实例连接后才暴露。

## 本章重点整理

- 扩展先分轴：DP 复制引擎；TP/PP/EP 切模型；PCP/DCP 切长上下文；PD 分离拆 prefill/decode。
- V1 进程角色：API Server（默认 DP）、EngineCore（每 DP rank 1 个）、GPU Worker（每 GPU 1 个）、DP Coordinator（DP>1 时 1 个）。
- 最小物理核公式：`A + DP + N + (1 if DP > 1 else 0)`；HT 下需约 2 倍 vCPU；`vllm serve` 的 A 由负载均衡模式决定。
- `ParallelConfig.world_size` 在 0.35.0 中是 `PP × TP × PCP`，跨 DP 再乘 `DP`；归档文档的进程表默认 PCP=1。
- EP size 为 `TP × PCP × DP`；DP+EP 是 MoE 的常见组合，EP all2all 后端与依赖为 `guided`。
- PCP 需要额外 GPU（TP=2、PCP=2 需 4 GPU），DCP 不增加 GPU，只减少 `TP/H` 的 KV 重复，范围与分支约束以 `parallel.py:765-777` 为准。
- PD 分离是实验特性，用于分别调 TTFT/ITL 与控制 tail ITL，**不提高吞吐**；NIXL 默认 pull，可选 push；租约 30s、心跳约 5s、续约约 20s。
- OffloadingConnector 与 sleep mode 都仅支持 CUDA/ROCm/XPU；sleep level 1 备份权重到 CPU，level 2 丢弃参数与 KV 并需 `reload_weights`；在线 dev 端点不可暴露。
- DP 的 `--max-num-seqs` 按 rank 生效，`--max-num-queued-reqs`/`--max-num-queued-tokens` 是全服务准入上限；MoE 的 DP 还要对齐前向并由 Coordinator 协调。
- 本章本机实测包括 `30_topology_sim.py` 的纯 Python 计算与 `KVTransferConfig` 配置校验；所有多卡、GPU、NCCL、PD、offload、sleep 内容均标 `guided`。

## 自我检核

- [ ] 我能用「装不下 / 并发不够 / 上下文太长 / TTFT 与 ITL 耦合」四个问题选择扩展轴。
- [ ] 我能说出 API Server、EngineCore、GPU Worker、DP Coordinator 各有多少个。
- [ ] 我能由 `N`、`DP`、`A` 手算最小物理核与 HT 下的 vCPU。
- [ ] 我能解释为什么 `vllm serve` 的 API Server 数随内部/混合/外部负载均衡模式变化。
- [ ] 我能说明 EP size 的公式以及它为什么默认等于 `TP × DP`。
- [ ] 我能解释 `PCP` 为什么增加 GPU、`DCP` 为什么不增加 GPU，以及各自的约束。
- [ ] 我能对 DeepSeek-R1、Kimi-K2、Qwen3-235B 算出不加/加 DCP 的 KV 重复倍数。
- [ ] 我能解释 PD 分离的两个动机，以及为什么它不提高吞吐。
- [ ] 我能区分 sleep level 1 与 level 2，并说出在线使用时的开发端点风险。
- [ ] 我能解释 DP 下 `--max-num-seqs`、`--max-num-queued-reqs` 与队列上限应如何配套。
- [ ] 我能说明 `KVRole` 缺失为什么在配置校验阶段失败，以及常见 connector 的定位。
- [ ] 我能说明本章哪些结论来自实测、哪些是 `guided`。

## 延伸阅读

- **[vLLM v0.35.0 V1 进程架构](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md)** — 读哪里：`V1 Process Architecture`（69–125 行）与进程数汇总表；能学到什么：四类进程职责与 `A + DP + N` 计数方式，以及 TP=4、DP=4 的实际算例；前提：已读 Ch 04 的引擎架构与 Ch 25 的在线服务。
- **[vLLM v0.35.0 Parallelism and Scaling](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/parallelism_scaling.md)** — 读哪里：单节点/多节点策略（1–60 行）、`GPU KV cache size`/`Maximum concurrency` 日志解释（14–23 行）、Ray 说明（63–115 行）；能学到什么：TP/PP 的典型选型、不均分与无 NVLink 场景、Ray 多节点默认运行时；前提：了解 TP/PP 基本概念。
- **[vLLM v0.35.0 Data Parallel Deployment](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/data_parallel_deployment.md)** — 读哪里：三种负载均衡模式与 `--api-server-count`、`--headless`、`--data-parallel-size-local` 用法；能学到什么：DP 的 internal/hybrid/external LB 差异、何时需要 API Server scale-out、MoE DP+EP 拓扑；前提：已理解 V1 进程模型与 DP 副本语义。
- **[vLLM v0.35.0 Context Parallel Deployment](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/context_parallel_deployment.md)** — 读哪里：`Prefill Context Parallel`（8–35 行）、`Decode Context Parallel`（37–68 行）；能学到什么：PCP 的 TP×PCP 乘法与约束，DCP 的 KV duplication 公式和 DeepSeek-R1/Kimi-K2/Qwen3-235B 案例；前提：已读 Ch 02/11 的 KV cache 与 TP 切分。
- **[vLLM v0.35.0 Disaggregated Prefilling](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/disagg_prefill.md)** — 读哪里：`Why disaggregated prefilling?`（8–16 行）与 connector 列表（18–55 行）；能学到什么：PD 分离为何不提高吞吐、适合调 TTFT/ITL 与 tail ITL，以及 Nixl/Mooncake/LMCache/Offloading/MultiConnector 的定位；前提：已读 Ch 27 的延迟指标与 Ch 28 的基准口径。
- **[vLLM v0.35.0 Sleep Mode](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/sleep_mode.md)** — 读哪里：`Sleep levels`（26–44 行）、Python API（62–117 行）、在线服务 dev 模式（242–268 行）；能学到什么：level 1/2 的状态差异、`wake_up(tags=...)` 与 `reload_weights` 的配合、开发端点的安全边界；前提：了解 GPU 内存与模型权重加载。
- **[vLLM v0.35.0 KV Offloading Usage Guide](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/features/kv_offloading_usage.md)** — 读哪里：Overview 与三种 spec（1–95 行）、`max_load_tokens`（30–60 行）、配置参考表（`kv_connector_extra_config`）；能学到什么：CPU tier、二级 tier 与直接存储的差异，`cpu_bytes_to_use`、`block_size`、`eviction_policy` 等字段；前提：已读 Ch 11 的 KV cache 容量与 Ch 08 的前缀缓存。

→ [练习 E：给真实 vLLM 做一个小改动](./practice-e-vllm-patch.md)
