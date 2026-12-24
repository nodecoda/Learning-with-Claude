# vLLM 推理引擎学习笔记：从 PagedAttention 到 V1 引擎内核

> 给 Python 熟、PyTorch 一般、想真正读懂并动手改 vLLM 的工程师。

这门课围绕一个真实问题展开：**一个请求从进 vLLM 到吐出 token，中间到底经过了什么？** 我们沿着 V1 引擎的主线走：LLM 推理基础与 KV cache 账本 → 分页 KV 管理与 PagedAttention → 连续批处理与 V1 调度器 → ModelRunner / Attention backend / 采样 → 并行、量化与编译 → 服务栈、指标、调优与故障诊断 → 源码阅读与改动实战。目标不是会调 `LLM()`，而是能回答：为什么这个请求被抢占了、为什么 KV cache 只够 529 个并发、前缀缓存的 hash 怎么算、chunked prefill 的 token budget 花在哪、一个 attention backend 需要哪些 metadata、一次 `vllm serve` 起了几个进程。

全课 **34 章 + 5 个练习 + 1 个 Final Project + 本 README，共 41 篇**；各章可运行脚本放在 [`code/`](./code/)。

> **证据约定**：`实测` = 在本机 venv（Python 3.14.4、`vllm 0.35.0+cpu`、`torch 2.14.0+cpu`、`transformers 5.25.1`，Linux x86_64，i7-7700 AVX2，15 GiB RAM）真实运行得到的输出；`源码依据` = 对照 vLLM v0.35.0（commit `4cc0dd4`）源码，标 `vllm/...:line`；`guided` = 需要 CUDA GPU（≥ compute capability 7.5）、多卡或额外工具链，本课只给步骤与预期，不伪造输出。本机虽可见一块 GTX 1050，但它是 Pascal（CC 6.1），低于 vLLM 0.35.0 要求的 CC 7.5，因此 GPU 路径全部标 `guided`。

## 为什么学这个？

- **LLM 推理是今天最值钱的系统问题之一**：同样的模型和 GPU，引擎选得好、参数调得对，吞吐能差数倍；而收益来自 PagedAttention、连续批处理、前缀缓存、chunked prefill、投机解码这些机制的组合，不是某个 API 开关。
- **会部署和能定位问题是两回事**：OOM、KV cache 不足、preemption 飙升、首 token 延迟高、吞吐上不去、启动 hang——排查这些问题需要知道调度器、KV 管理器、ModelRunner 与 Attention backend 之间怎么分工。
- **vLLM 的 V1 引擎是一座很好的系统工程标本**：分页内存管理、请求调度、批处理、进程/进程间通信、可观测性、量化、编译、分布式，都在一个可读的 Python 代码库里，而且 2025-01 起 V0 已弃用，只剩 V1 一条主线，读起来比双引擎时代清爽得多。
- **和已有课程互补**：[`ml/local_llm`](../local_llm/README.md) 给 LLM 基础与地端部署；[`ml/pytorch`](../pytorch/README.md) 给 PyTorch 运行时机制；[`compilers/triton_source_deep_dive`](../../compilers/triton_source_deep_dive/README.md) 给 Triton 编译器；[`parallel/gpu_cuda`](../../parallel/gpu_cuda/README.md) 给 CUDA。本课补中间这一层：**推理服务引擎**。

## 先修知识

| 领域 | 需要到什么程度 | 不要求 |
|---|---|---|
| Python | 类、装饰器、上下文管理器、生成器、多进程基础、dataclass | 元类、异步框架源码 |
| PyTorch | 会写一个 `nn.Module` 前向、知道张量 shape/dtype | 读过 Dispatcher 或 autograd 源码（想补可看 `ml/pytorch`） |
| Transformer | 知道 attention、Q/K/V、自回归生成 | 手推公式、训练经验 |
| 系统编程（可选） | 知道进程、socket、内存分页、缓存直觉 | 写过分页内核或 ZMQ 应用 |
| GPU / CUDA（可选） | 知道 kernel、显存、stream 的基本概念 | 本机没有支持的 GPU 也能学完全课，GPU 段标 `guided` |

## 课程地图

### Part 0 — 推理基础、环境与 vLLM 全景（Ch 00–05）

- [Ch 00 环境搭建与证据基线](./00-environment-setup.md)：venv、vLLM 0.35.0 CPU wheel、`LD_PRELOAD` / `TRITON_DEFAULT_BACKEND` / `gpu_memory_utilization` 三个本机坑、证据标注约定
- [Ch 01 从 Transformer 到自回归推理](./01-inference-basics.md)：token → 前向 → logits → 采样 → 追加的 loop，prefill 与 decode 两阶段
- [Ch 02 KV cache 显存账本与推理指标](./02-kv-cache-and-metrics.md)：KV 字节公式、GQA、padding 浪费、TTFT/TPOT/吞吐
- [Ch 03 从 HF generate 到 vLLM：问题与解法](./03-why-vllm.md)：静态 batching 的浪费、continuous batching 与 PagedAttention 的思想来源
- [Ch 04 vLLM V1 全景架构](./04-v1-architecture-map.md)：入口 → EngineCore → Scheduler/KV → Executor/Worker → ModelRunner，进程模型与目录导览
- [Ch 05 跑通第一条生成链路](./05-first-generation.md)：CPU 上加载 opt-125m、读启动日志、离线 `LLM.generate`
- [练习 A：CPU 基线 + KV 账本计算器](./practice-a-cpu-baseline-and-kv-calculator.md)

### Part 1 — PagedAttention 与 KV cache 管理（Ch 06–11）

- [Ch 06 分页内存模型](./06-paged-memory-model.md)：logical block → block table → physical block → slot_mapping
- [Ch 07 BlockPool 与引用计数](./07-block-pool-and-refcount.md)：free queue、ref_cnt、allocate/free 生命周期、缓存块 eviction
- [Ch 08 自动前缀缓存（APC）](./08-prefix-caching.md)：block hash 链、命中查询、hash 算法与多租户安全
- [Ch 09 PagedAttention 计算与后端接口](./09-paged-attention.md)：block table 如何喂给 attention kernel，`AttentionBackend`/`AttentionMetadata`
- [Ch 10 混合 KV cache 管理](./10-hybrid-kv-cache.md)：sliding window、full + SWA/Mamba、encoder cache
- [Ch 11 KV cache 初始化与容量规划](./11-kv-capacity-planning.md)：`gpu_memory_utilization`、profile 测可用块数、max_model_len 检查
- [练习 B：mini-vLLM I — BlockManager + 前缀缓存 + 分页 attention](./practice-b-mini-vllm-block-manager.md)

### Part 2 — 调度器与连续批处理（Ch 12–17）

- [Ch 12 连续批处理与 iteration 级调度](./12-continuous-batching.md)：一个 step 里发生什么、waiting/running 队列、token budget
- [Ch 13 V1 Scheduler 源码精读](./13-v1-scheduler-source.md)：`schedule()`、chunked prefill、`SchedulerOutput`、`update_from_output`
- [Ch 14 抢占与恢复](./14-preemption-and-recovery.md)：recompute 式抢占、`PREEMPTED` 状态、代价与缓解
- [Ch 15 请求生命周期与队列策略](./15-request-lifecycle-and-queues.md)：priority/FCFS、abort、admission control、streaming 取消
- [Ch 16 投机解码](./16-speculative-decoding.md)：draft token 的调度、验证与拒绝采样、收益条件
- [Ch 17 结构化输出与 logits processor](./17-structured-output-and-logits.md)：grammar bitmask、`logits_processors`、等待 grammar 的状态
- [练习 C：mini-vLLM II — 连续批处理调度器](./practice-c-mini-vllm-scheduler.md)

### Part 3 — 模型执行、Attention 后端与并行（Ch 18–24）

- [Ch 18 ModelRunner 与输入张量](./18-model-runner-inputs.md)：`prepare_inputs`、`positions`/`seq_lens`/`block_tables`/`slot_mapping`
- [Ch 19 模型适配层](./19-model-adaptation.md)：ModelRegistry、Llama/Qwen 架构类、`load_weights`、forward 约定
- [Ch 20 Attention Backend 体系](./20-attention-backends.md)：selector、CPU_ATTN/FlashAttention/FlashInfer/Triton/MLA、能力校验
- [Ch 21 采样与输出处理](./21-sampling-and-output.md)：sampler、top-k/top-p、penalties、增量 detokenizer、streaming 输出
- [Ch 22 并行化的四种切法](./22-parallelism.md)：TP / PP / DP / EP 与通信时机（GPU guided）
- [Ch 23 MoE、量化与低精度](./23-moe-and-quantization.md)：FusedMoE、FP8/AWQ/GPTQ 接入点、KV cache 量化
- [Ch 24 编译与图捕获](./24-compile-and-cudagraph.md)：torch.compile 边界、piecewise CUDA graph、CPU/GPU 差异（GPU guided）
- [练习 D：mini-vLLM III — 端到端生成](./practice-d-mini-vllm-end-to-end.md)

### Part 4 — 服务栈、可观测性与性能工程（Ch 25–30）

- [Ch 25 OpenAI 兼容服务栈](./25-serving-stack.md)：`vllm serve`、api_server、AsyncLLM、EngineCoreClient 与进程间通信
- [Ch 26 请求全链路追踪](./26-request-trace.md)：HTTP → tokenize → 调度 → 采样 → detokenize → SSE
- [Ch 27 指标与可观测性](./27-metrics-and-observability.md)：Prometheus metrics、日志统计行、TTFT/TPOT/前缀命中率
- [Ch 28 基准与调优旋钮](./28-benchmarking-and-tuning.md)：`vllm bench`、核心参数互相影响、CPU 与 GPU 调优差异
- [Ch 29 故障诊断手册](./29-troubleshooting.md)：OOM、KV 不足、启动慢、hang、模型加载失败、CPU backend 特有坑
- [Ch 30 分布式部署与扩展](./30-distributed-serving.md)：多卡 TP/PP serving、PD 分离、KV connector/offload（guided）
- [练习 E：给真实 vLLM 做一个小改动](./practice-e-vllm-patch.md)

### Part 5 — 源码阅读、改动实战与收束（Ch 31–33）

- [Ch 31 源码阅读路线](./31-source-reading-map.md)：三层入口、按问题找文件、接口 checklist、从 issue 反推改动点
- [Ch 32 改动实战：从定位到提交](./32-contribution-workflow.md)：测试体系、CPU 可跑子集、PR 流程与 CI 常见失败
- [Ch 33 全课串联与性能模型](./33-full-stack-recap.md)：一张图钉住所有概念、旋钮 → 变量映射、面试自测
- [Final Project：mini-vLLM / vLLM 扩展](./final-project-mini-vllm.md)

## 学习方式建议

1. **读完一章就动手**：每章的 `动手练习` 与 `code/` 脚本都从仓库根目录跑一遍，改参数看行为变化。
2. **故意把它弄坏**：把 `gpu_memory_utilization` 调回 0.9、删掉 `TRITON_DEFAULT_BACKEND=cpu`、去掉 `if __name__ == "__main__"`、把 `max_model_len` 调到超限——本课很多踩雷条目就是真跑出来的报错。
3. **对着源码读章节**：`git clone --depth 1 --branch v0.35.0 https://github.com/vllm-project/vllm .scratch/vllm-src-v0.35.0`，每遇到 `file:line` 就打开看，vLLM 的代码比论文更能回答「到底怎么做的」。
4. **CPU 上先跑通，再理解 GPU**：本课所有机制都能在 CPU 上用 opt-125m 或纯 Python 模拟验证；GPU 专属部分（FlashAttention、CUDA graph、多卡、量化 kernel）按 `guided` 读源码与官方文档。

## 精选资料库

### 官方文档与源码

- **[vLLM v0.35.0 源码（GitHub tag）](https://github.com/vllm-project/vllm/tree/v0.35.0)**：本课一切 `file:line` 的最终依据；重点目录 `vllm/v1/`、`vllm/config/`、`vllm/model_executor/`、`docs/design/`。
- **[vLLM 官方文档](https://docs.vllm.ai/)**：Getting Started、Serving、Configuration、Features；版本差异以 v0.35.0 源码为准。
- **[vLLM V1 用户指南（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md)**：V1 相对 V0 的行为变化与已知限制；Ch 03/04 的起点。
- **[vLLM 架构总览（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/arch_overview.md)**：入口、进程架构、V1 进程数公式；Ch 04/25/30 的对照。
- **[vLLM 指标设计（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/design/metrics.md)**：指标语义与命名；Ch 27 的权威说明。

### 论文

- **[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)** — Kwon et al., SOSP 2023
  - **核心贡献**：提出 PagedAttention 与 vLLM，把 KV cache 按块分页管理并支持前缀共享；Ch 03/06/09 的思想来源。
- **[Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)** — Yu et al., OSDI 2022
  - **核心贡献**：提出 iteration-level scheduling（连续批处理）的雏形；Ch 03/12 的历史背景。
- **[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)** — Shazeer, 2019
  - **核心贡献**：MQA/GQA 之前的多查询注意力访存分析；Ch 02 的 KV 显存直觉来源。
- **[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)** — Ainslie et al., EMNLP 2023
  - **核心贡献**：GQA 的定义与 KV 头数压缩；Ch 02 的公式依据。

### 博客 / 技术文章

- **[vLLM V1: A Major Upgrade to vLLM's Core Architecture](https://blog.vllm.ai/2025/01/27/v1-alpha-release.html)** — vLLM 团队（2025-01-27）
  - **读什么**：为什么重写核心、V1 的模块化目标与性能取舍；Ch 03/04/13 的背景。
- **[vLLM Blog](https://blog.vllm.ai/)** — vLLM 团队
  - **读什么**：版本发布说明、PagedAttention 与调度相关文章；查某个特性何时引入时最可靠。

### 书籍与延伸

- **《Dive into Deep Learning》** — Aston Zhang 等（在线免费：<https://d2l.ai/>）
  - **定位**：补 Transformer/注意力直觉；Ch 01 的前置读物。
- **[`ml/pytorch`](../pytorch/README.md)**：PyTorch 运行时机制，读 `ModelRunner` 与张量代码时可回查。
- **[`ml/local_llm`](../local_llm/README.md)**：LLM 基础与地端部署，适合作为本课之前的入门。

---

准备开始：先读 [Ch 00 环境搭建与证据基线](./00-environment-setup.md)，把本机 CPU 基线和 KV cache 日志跑出来。
