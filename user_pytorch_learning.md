---
name: pytorch-course-scope
description: PyTorch 全栈课程（2026）— 32 章 + 5 练习 + Final，面向编译器/GPU 背景；torch 2.16.0+cpu 实测，CUDA/分布式部分 guided
metadata:
  type: project
---

`ml/pytorch/` 是一套面向编译器 / GPU 背景工程师的 PyTorch 全栈教材：不求 API 大全，求把运行时机制讲透——Tensor/Storage/stride、Dispatcher、Autograd 引擎、nn/数据管线/训练系统、性能与 torch.compile 边界、自定义算子、分布式、导出与推理。

**Why:** 使用者已完成 Triton 源码深潜、TorchInductor 深潜、CUDA/GPU、PMPP、LLVM/MLIR 等课程，有编译器/GPU 背景；本次目标是补上 PyTorch 运行时这层，能独立写、训、调、改、导出模型，并和已有编译器/kernel 课程衔接。用户确认按默认方案：32 章左右完整版，深度到「会用 + 懂关键内部机制（autograd/dispatcher/内存）」，不逐行读 C++ 源码；每 Part 练习 + 综合 Final；代码在 CPU 版 PyTorch 上实测，CUDA/多卡标 guided。

**How to apply:**
- 环境基线：Linux x86_64，Python 3.14.4，venv `.scratch/pytorch-env`，torch 2.16.0+cpu，NumPy 2.5.5，pytest 9.2.0；8 逻辑核 / 4 物理核 / 15 GiB RAM；无 GPU。
- 文件结构：README + Ch 00–31（32 章）+ 练习 A–E（5 个）+ Final，共 39 篇。
- Part 0（00–03）：环境与基线、全景三层栈、Dispatcher 与算子注册、Tensor 模型。
- Part 1（04–07 + 练习 A）：索引/广播、dtype/numerics、内存布局/view/contiguous、device/stream/async。
- Part 2（08–11 + 练习 B）：动态图、Autograd 引擎、hooks/高阶梯度/Functions、checkpoint 与调试。
- Part 3（12–18 + 练习 C）：nn.Module、层与 functional、序列化/state_dict、DataLoader、loss/optimizer、训练循环工程、checkpoint/复现/诊断。
- Part 4（19–23 + 练习 D）：CPU 性能、CUDA 语义、混合精度、torch.compile 边界、自定义算子。
- Part 5（24–26 + 练习 E）：DDP、FSDP/DTensor/模型并行、分布式调试与性能。
- Part 6（27–31 + Final）：导出、推理优化、调试与测试、源码地图与上游生态、全链路回顾；Final 做端到端 mini 训练-编译-导出系统。
- 刻意不重写：`ml/local_llm` 的神经网络直觉与 Transformer 教学、`compilers/inductor_deep_dive` 的 Inductor IR/scheduler/codegen、`compilers/triton_source_deep_dive` 的 Triton 编译器内部；只在边界处衔接。
- 刻意不涵盖：逐行读 PyTorch C++ 源码、完整多卡实测、生产集群运维。
- 证据纪律：每章代码先在本机 venv 跑过再贴；跑不了的（CUDA/CUDA graphs/多卡/NCCL/C++ CUDA 扩展）标 `guided`，不伪造输出；版本以 torch 2.16.0 为准。

状态：已完成（2026-12-22）。全 39 篇 18,649 行：README + Ch 00–31（32 章）+ 练习 A–E（5 篇）+ Final；`ml/pytorch/code/` 122 个 Python 文件 `py_compile` 通过，7 组 pytest 共 185 项通过，Final 端到端训练/续跑/compile/export/CPU Gloo DDP 脚本复跑通过；关键实验在 torch 2.16.0+cpu 实测，CUDA/多卡/NCCL 与部分 Triton/ONNX/PT2E/FSDP2/DTensor 路径标 `guided`。
