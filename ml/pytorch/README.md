# PyTorch 全栈学习笔记：从 Tensor 语义到 autograd、训练、编译与导出

> 给有编译器 / GPU 背景、想真正吃透 PyTorch 运行时的工程师。

这门课围绕一个真实问题展开：一次 `model(x)` 调用，在 Python 之下到底发生了什么？我们沿着运行时主线走：Tensor 的存储与 stride → Dispatcher 分派 → Autograd 引擎 → nn.Module 与数据管线 → 训练系统 → 性能与 `torch.compile` 边界 → 自定义算子 → 分布式 → 导出与推理。目标不是背 API，而是能回答：这个张量占了多少内存、反向图怎么建、梯度在哪一步累加、这里为什么 graph break、为什么这个算子没走融合 kernel、DDP 的 all-reduce 什么时候触发。

全课 **32 章 + 5 个练习 + 1 个 Final Project + 本 README，共 39 篇**；各章可运行脚本放在 [`code/`](./code/)。

> **证据约定**：`实测` = 在本机 venv（Python 3.14.4、`torch 2.16.0+cpu`、Linux x86_64、8 逻辑核、无 GPU）真实运行得到的输出；`源码依据` = 对照 PyTorch 2.16.0 的 Python 源码或 GitHub `v2.16.0` tag；`guided` = 需要 CUDA、多卡或额外工具链，本课只给步骤与预期，不伪造输出。

## 为什么学这个？

- **PyTorch 是 AI 系统栈的中枢接口**：上层是模型代码，下层是 TorchInductor、Triton、CUDA、MLIR。读懂 Tensor/Storage、Dispatcher、Autograd、stream/allocator 之后，再看编译器和 kernel 代码，才知道每一层在优化什么。
- **会调用 API 和能定位问题是两回事**：NaN、梯度爆炸、内存/显存暴涨、不收敛、graph break、DDP hang、checkpoint 不可复现——这些都要靠运行时机制判断，而不是换超参。
- **编译器 / GPU 工程师的纵深问题**：stride 与 layout、dispatch key、autograd 图的构建与释放、CUDA caching allocator、stream/event 语义、`torch.compile` 的捕获边界、自定义算子的注册与降级路径。
- **和已有课程互补**：[`ml/local_llm`](../local_llm/README.md) 给的是 PyTorch 入门 + LLM 训练；[`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md) 拆的是 TorchInductor 六段编译；[`compilers/triton_source_deep_dive`](../../compilers/triton_source_deep_dive/README.md) 拆的是 Triton 编译器；[`parallel/gpu_cuda`](../../parallel/gpu_cuda/README.md) 拆的是 CUDA。本课补中间这一层：**PyTorch 运行时本身**。

## 先修知识

| 领域 | 需要到什么程度 | 不要求 |
|---|---|---|
| Python | 类、装饰器、上下文管理器、生成器、`inspect`、多进程 | 元类、异步编程 |
| 张量 / 数值 | 会用 NumPy；知道 shape、stride、broadcast | 手推反向传播公式 |
| 神经网络 | 知道线性层、loss、SGD/Adam、train/val 流程 | 复现论文或调参专家 |
| C++（可选） | 能读模板、虚函数、头文件 | 手写 C++ 扩展（Ch 23 才需要，且标记 guided） |
| GPU / CUDA（可选） | 知道 kernel、stream、shared memory | 本机没有 GPU 也能学完全课，CUDA 章节标 guided |
| 编译器（可选） | 知道 IR、pass、lowering 的基本词 | 写过完整编译器 |

## 课程地图

### Part 0 — 环境、全景与运行时基础（Ch 00–03）

- [Ch 00 环境与基线](./00-environment-and-baseline.md)：venv、`torch 2.16.0+cpu`、能力探测、实验记录约定
- [Ch 01 PyTorch 全景：从 Python 调用到 kernel 的三层栈](./01-pytorch-architecture-map.md)：Python → C++ dispatcher → 后端 kernel；eager / tracing / compile 三条路径
- [Ch 02 Dispatcher 与算子注册](./02-dispatcher-and-operator-registration.md)：dispatch key、backend select、composite/autograd/backend 分派、TorchDispatchMode 入口
- [Ch 03 Tensor 模型](./03-tensor-model.md)：Storage、TensorImpl、dtype、stride、storage offset、numel 与 shape

### Part 1 — Tensor 运算、内存与设备语义（Ch 04–07 + 练习 A）

- [Ch 04 索引、广播与 shape 语义](./04-indexing-broadcasting-and-shape.md)：basic/advanced indexing、expand vs repeat、广播规则与边界
- [Ch 05 dtype、类型提升与数值边界](./05-dtype-promotion-and-numerics.md)：promotion 表、整数溢出、float32/16/bf16、舍入与非确定性
- [Ch 06 内存布局](./06-memory-layout-views-and-contiguity.md)：view / reshape / contiguous / transpose / storage 共享 / channels_last
- [Ch 07 设备、stream 与异步执行语义](./07-device-streams-and-async.md)：`.to()`、pinned memory、CUDA stream/event、allocator 概览（CUDA 部分 guided）
- [练习 A：Tensor 语义实验室](./practice-a-tensor-semantics-lab.md)：用 stride / storage offset 手算并验证广播、视图共享与 contiguity

### Part 2 — Autograd 引擎（Ch 08–11 + 练习 B）

- [Ch 08 动态计算图与反向传播](./08-dynamic-graph-and-backprop.md)：requires_grad、grad_fn、叶张量、grad 累积语义
- [Ch 09 Autograd 引擎](./09-autograd-engine.md)：依赖计数、就绪队列、执行线程、retain_graph、no_grad / inference_mode
- [Ch 10 hooks、高阶梯度与自定义 Function](./10-hooks-higher-order-and-function.md)：tensor/module/full-backward hooks、create_graph、double backward
- [Ch 11 激活重算与 autograd 调试](./11-checkpointing-and-autograd-debugging.md)：checkpoint、anomaly detection、梯度异常排查
- [练习 B：从零实现 MiniAutograd](./practice-b-mini-autograd.md)：numpy 后端，广播反传 + 梯度累积 + 与 torch gradcheck 对照

### Part 3 — nn.Module、数据管线与训练系统（Ch 12–18 + 练习 C）

- [Ch 12 nn.Module 体系](./12-nn-module-system.md)：Parameter、Buffer、模块树、named_parameters、module hooks
- [Ch 13 核心层与 functional API](./13-layers-and-functional-api.md)：Linear / Conv / Norm / Attention、`F.*`、初始化与权重共享
- [Ch 14 序列化与 state_dict](./14-serialization-and-state-dict.md)：save/load、`weights_only`、meta device、跨版本迁移
- [Ch 15 Dataset、Sampler 与 DataLoader](./15-dataset-dataloader-and-pipeline.md)：`collate_fn`、`num_workers`、`pin_memory`、`IterableDataset`、排错
- [Ch 16 损失函数与优化器](./16-loss-and-optimizers.md)：交叉熵/BCE/MSE 的数值语义、SGD/Momentum/Adam/AdamW、参数组
- [Ch 17 训练循环工程](./17-training-loop-engineering.md)：`train`/`eval`、梯度累积、clip、AMP、scheduler、EMA、early stop
- [Ch 18 Checkpoint、可复现性与训练诊断](./18-checkpointing-reproducibility-and-diagnostics.md)：完整训练状态、determinism、loss 曲线与梯度健康
- [练习 C：端到端 mini 训练器](./practice-c-mini-trainer.md)：自定义模块 + DataLoader + AMP + checkpoint/resume + 诊断报告

### Part 4 — 性能、编译边界与自定义算子（Ch 19–23 + 练习 D）

- [Ch 19 CPU 性能与基准测试](./19-cpu-performance-and-benchmarking.md)：线程数、oneDNN、内存分配器、warmup 与多轮测量
- [Ch 20 CUDA 运行时语义](./20-cuda-runtime-semantics.md)：streams/events、caching allocator、pinned memory、CUDA graphs（guided）
- [Ch 21 混合精度与低精度数值](./21-mixed-precision-and-low-precision.md)：autocast、GradScaler、bf16 / fp16 / fp8、溢出与数值稳定性
- [Ch 22 torch.compile 边界](./22-torch-compile-boundary.md)：Dynamo 抓图、graph break、dynamic shape、backend 接口（衔接 TorchInductor 深潜）
- [Ch 23 自定义算子与扩展](./23-custom-operators-and-extensions.md)：`torch.library`、`register_fake`、autograd 接入、C++/CUDA 扩展与 Triton 集成
- [练习 D：自定义算子 + 基准测试 + torch.compile 接入](./practice-d-custom-op-and-compile.md)：CPU 实测，含 fake impl 与 autograd

### Part 5 — 分布式训练（Ch 24–26 + 练习 E）

- [Ch 24 数据并行与 DDP](./24-ddp.md)：all-reduce、梯度桶、no_sync、多进程启动与故障排查
- [Ch 25 FSDP、DTensor 与模型并行](./25-fsdp-dtensor-and-model-parallelism.md)：参数分片、collective 原语、TP / PP 概念（guided）
- [Ch 26 分布式调试与性能](./26-distributed-debugging-and-performance.md)：Gloo / NCCL、collective 剖析、straggler、分片 checkpoint
- [练习 E：CPU/Gloo 多进程 DDP](./practice-e-cpu-ddp.md)：对比单进程梯度 + profiler 报告

### Part 6 — 导出、推理与生态（Ch 27–31 + Final）

- [Ch 27 模型导出与互操作](./27-model-export-and-interop.md)：torch.export、TorchScript、ONNX、ExecuTorch 的边界
- [Ch 28 推理优化](./28-inference-optimization.md)：inference_mode、量化（PT2E / torchao 概念）、KV cache、批处理与服务化
- [Ch 29 调试、自省与测试](./29-profiling-introspection-and-testing.md)：profiler、FX graph、TorchDispatchMode、torch.testing、pytest 风格
- [Ch 30 源码地图与上游生态](./30-source-map-and-upstream-ecosystem.md)：torch 仓库结构、`test/`、CI、issue/PR 流程
- [Ch 31 全链路回顾](./31-full-stack-recap.md)：张量 → autograd → 训练 → compile → export 的一次运行时回放
- [Final Project：端到端 mini 训练-编译-导出系统](./final-project-pytorch-pipeline.md)

## 学习方式建议

1. **读完一章就动手**：每章都有可跑的最小脚本。先自己跑原样，再改一个参数看结果差异，不要只读不跑。
2. **故意把它弄坏**：改 stride、把 `no_grad` 拿掉、提前调 `backward()`、把 dtype 改小、给 `torch.compile` 喂动态 shape——错误信息是这课最好的老师。
3. **区分四层证据**：真实输出、源码路径、profile 数字、你的推断。四者不一致时，先怀疑环境和版本，再怀疑自己的假设。
4. **先看结构再看源码**：用 `torch.__file__` 定位本地 wheel，再到 GitHub `v2.16.0` tag 读 C++ 实现；不要从文件第一行开始读。
5. **把「自我检核」当面试题**：合上书，用自己的话解释机制，再写最小复现。说不清楚的就是还没学会。

## 环境与证据

本课基线环境（2026-12-22 实测）：

- OS：Linux x86_64（`Linux-7.0.0-48-generic-x86_64-with-glibc2.43`）
- CPU / RAM：Intel Core i7-7700，4 物理核 / 8 逻辑核；15 GiB RAM
- GPU：无（`torch.cuda.is_available() == False`；机器没有可用的 NVIDIA 驱动）
- Python：3.14.4
- venv：`.scratch/pytorch-env`（在 `.gitignore` 内，不进仓库）
- PyTorch：`2.16.0+cpu`（CPU-only wheel），NumPy 2.5.5，pytest 9.2.0
- 默认状态：`torch.get_num_threads() == 4`（等于物理核数）、`get_num_interop_threads() == 4`、`get_default_dtype() == torch.float32`、`get_float32_matmul_precision() == "highest"`、`mkldnn / openmp` 均为 True

> 所有「实测」都以这个环境为准。涉及 CUDA、多卡、C++ 扩展、Triton 的章节会明确标 `guided`；本机没有 GPU 时不伪造任何 GPU 输出。

## 源码地图（先记住这几个入口）

| 层 | 路径（Python 为 `site-packages/torch/`，C++ 为 GitHub `v2.16.0`） | 你会在这里看到 |
|---|---|---|
| Tensor（Python 侧） | `torch/_tensor.py`、`torch/_tensor_docs.py` | `Tensor` 的 Python 方法、`__torch_function__` 入口 |
| 算子与分派（Python 侧） | `torch/_ops.py`、`torch/utils/_python_dispatch.py` | `OpOverload`、`TorchDispatchMode` |
| TensorImpl / Storage（C++） | `c10/core/TensorImpl.h`、`c10/core/StorageImpl.h`、`torch/csrc/autograd/variable.h` | sizes/strides、storage offset、autograd meta |
| Autograd（Python 侧） | `torch/autograd/__init__.py`、`torch/autograd/function.py` | `backward`、`grad`、`Function`、`save_for_backward` |
| Autograd 引擎（C++） | `torch/csrc/autograd/engine.cpp`、`torch/csrc/autograd/function.h` | 依赖计数、就绪队列、引擎线程、`Node` |
| nn | `torch/nn/modules/module.py`、`torch/nn/functional.py` | 模块树、hooks、参数注册、functional 算子 |
| 数据管线 | `torch/utils/data/dataloader.py`、`torch/utils/data/dataset.py` | Sampler、collate、worker 进程、pin_memory |
| 优化器 / AMP | `torch/optim/optimizer.py`、`torch/optim/adamw.py`、`torch/amp/autocast_mode.py` | 参数组、step、`GradScaler` |
| 编译 | `torch/_dynamo/`、`torch/_inductor/`、`torch/compiler/` | 捕获、graph break、backend 接口、Inductor 入口 |
| 导出 | `torch/export/`、`torch/_export/` | `export`、`ExportedProgram`、Dynamo 导出路径 |
| 分布式 | `torch/distributed/`、`torch/distributed/fsdp/`、`torch/distributed/tensor/` | `ProcessGroup`、`DistributedDataParallel`、FSDP、DTensor |
| 测试与自省 | `torch/testing/_internal/`、`torch/utils/benchmark/` | `TestCase`、`opcheck`、`Timer`、`benchmark` |

## 和已有课程的关系

| 课程 | 覆盖什么 | 本课如何衔接 |
|---|---|---|
| [`ml/local_llm`](../local_llm/README.md) | 神经网络直觉、PyTorch 入门、Transformer、预训练与 fine-tune | 本课不重讲神经网络直觉，把其中的 Tensor / autograd / nn / DataLoader 拆到运行时机制层 |
| [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md) | TorchInductor 六段编译、IR、scheduler、codegen | Ch 22 只讲 `torch.compile` 的入口边界；要读 Inductor 内部就转去该课 |
| [`compilers/triton_source_deep_dive`](../../compilers/triton_source_deep_dive/README.md) | Triton 编译器全栈（TTIR → PTX/SASS） | Ch 23 讲自定义算子如何注册到 PyTorch、接入 autograd；再往下到 Triton 就是该课 |
| [`parallel/gpu_cuda`](../../parallel/gpu_cuda/README.md) | CUDA 编程、stream、PTX/SASS、kernel 优化 | Ch 07 / 20 只讲 PyTorch 侧的 device/stream/allocator 语义 |

## 精选资料库

### 官方文档

- **[PyTorch Docs — torch.Tensor](https://pytorch.org/docs/stable/tensors.html)**：张量与 view/broadcast 的 API 与语义；Ch 03–06 的查阅手册。
- **[PyTorch Notes — Autograd mechanics](https://pytorch.org/docs/stable/notes/autograd.html)**：反向传播、hooks、`retain_graph`、`no_grad` 的官方说明；Ch 08–11 的权威对照。
- **[PyTorch Notes — Broadcasting semantics](https://pytorch.org/docs/stable/notes/broadcasting.html)**：广播规则的精确定义；Ch 04 的规范来源。
- **[PyTorch Notes — CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)**：streams、events、`pin_memory`、caching allocator；Ch 07/20 的官方原文。
- **[PyTorch Notes — Serialization](https://pytorch.org/docs/stable/notes/serialization.html)**：`state_dict` 与 pickle 的边界；Ch 14 的对照材料。
- **[PyTorch Docs — torch.compiler](https://pytorch.org/docs/stable/torch.compiler.html)**：`torch.compile`、Dynamo、后端的入口文档；Ch 22 的地图。
- **[PyTorch Docs — torch.export](https://pytorch.org/docs/stable/export.html)**：导出语义与 `ExportedProgram`；Ch 27 的主参考。
- **[PyTorch Docs — torch.library](https://pytorch.org/docs/stable/library.html)**：自定义算子注册、fake/meta 实现；Ch 23 的主参考。
- **[PyTorch Docs — torch.distributed](https://pytorch.org/docs/stable/distributed.html)** 与 **[Notes — DDP](https://pytorch.org/docs/stable/notes/ddp.html)**：DDP 与 collective；Ch 24–26 的官方说明。
- **[PyTorch Notes — Randomness](https://pytorch.org/docs/stable/notes/randomness.html)**：可复现性与 determinism；Ch 18 的对照。

### 论文

- **[PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)** — Paszke et al., NeurIPS 2019
  - **核心贡献**：解释 PyTorch 的动态图设计、autograd 与 C++ 后端的工程取舍；Ch 01/08/09 的历史与设计背景。
- **[Mixed Precision Training](https://arxiv.org/abs/1710.03740)** — Micikevicius et al., ICLR 2018
  - **核心贡献**：FP16 训练中的 loss scaling 与 master weights；Ch 21 的直接来源。
- **[Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)** — Loshchilov & Hutter, ICLR 2019
  - **核心贡献**：AdamW 为什么把 weight decay 从梯度里拆出来；Ch 16 的必读。
- **[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)** — Kingma & Ba, ICLR 2015
  - **核心贡献**：Adam 的动量与二阶矩估计；Ch 16 的算法原文。
- **[ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)** — Rajbhandari et al., SC 2020
  - **核心贡献**：参数/梯度/优化器状态分片；Ch 25 FSDP 的思想来源。
- **[PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)** — Zhao et al., VLDB 2023
  - **核心贡献**：FSDP 的工程设计与大规模训练经验；Ch 25 的官方论文。

### 博客与技术文章

- **[PyTorch Internals](http://blog.ezyang.com/2019/05/pytorch-internals/)** — Edward Yang（2019）
  - **读什么**：Tensor、TensorImpl、Storage、`Variable` 与 dispatcher 的关系；Ch 01–03 的最佳外延阅读。
- **[Let's talk about the PyTorch dispatcher](http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)** — Edward Yang（2020）
  - **读什么**：为什么需要 dispatch key、boxed fallback 与注册机制；Ch 02 的深入补充。
- **[PyTorch dev-discuss](https://dev-discuss.pytorch.org/)**：核心开发者讨论设计的地方；搜 "dispatcher"、"autograd"、"DTensor" 能看到设计权衡。
- **[PyTorch Blog](https://pytorch.org/blog/)**：发布说明与特性文章；查 `torch.compile`、FSDP、export 的官方介绍。

### 书籍

- **《Dive into Deep Learning》** — Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smolka（在线免费：<https://d2l.ai/>）
  - **定位**：PyTorch 版深度学习教材；神经网络直觉与训练循环可以当本课的补充读物。
- **《Deep Learning with PyTorch》** — Eli Stevens, Luca Antiga, Thomas Viehmann（Manning, 2020）
  - **定位**：PyTorch 入门到中级实践；API 细节可能略旧，但 Tensor / autograd / nn 的基本概念仍可靠。

---

准备开始：先读 [Ch 00 环境与基线](./00-environment-and-baseline.md)，把本机环境和基线数字跑出来。
