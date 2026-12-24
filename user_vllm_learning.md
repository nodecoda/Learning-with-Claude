---
name: vllm-course-scope
description: vLLM 0.35.0（V1 引擎）全栈深挖课程 — 34 章 + 5 练习 + Final，面向 Python 熟/PyTorch 一般、要能读源码并改代码的读者；CPU 实测 + 源码依据 + GPU 标 guided
metadata:
  type: project
---

`ml/vllm/` 是一套面向「Python 熟、PyTorch 一般，想能读 vLLM 源码并做小到中等改动」工程师的 vLLM 0.35.0 全栈教材：从自回归推理基础与 KV cache 账本出发，拆 PagedAttention / BlockPool / 前缀缓存 / 混合 KV、V1 调度器与抢占、ModelRunner / Attention backend / 采样、并行/量化/编译、服务栈与指标、调优与故障诊断，最后落到源码阅读、改动实战与 Final。

**Why:** 使用者只指定「我要学 vLLM」；Step 1 对齐结果为：范围=全栈深挖（约 30 章），背景=Python 熟、PyTorch 一般，深度=能读源码+改代码，环境=只有 CPU/核显（本机实际有 GTX 1050 Pascal CC 6.1，低于 vLLM 0.35.0 要求的 CC 7.5；CPU i7-7700 AVX2、15 GiB RAM）。因此全课以 CPU 实测（vLLM 0.35.0+cpu wheel + opt-125m）与纯 Python/torch 模拟实验为主，GPU 专属部分（FlashAttention/FlashInfer、CUDA graph、多卡 TP/PP、量化 kernel）明确标 `guided`。

**How to apply:**
- 环境基线：`.scratch/vllm-env`（Python 3.14.4，vllm 0.35.0+cpu，torch 2.14.0+cpu，transformers 5.25.1，numpy 2.4.6，pytest）；运行 vLLM 需 `LD_PRELOAD=.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu`（绕 issue #62484），CPU 上 `gpu_memory_utilization=0.4`，脚本必须有 `if __name__ == "__main__"`；缓存的实验模型为 `facebook/opt-125m`。
- 源码依据：`.scratch/vllm-src-v0.35.0/`（tag v0.35.0，commit 4cc0dd4），正文引用 `vllm/...:line`，外部链接用 GitHub blob v0.35.0。
- 文件结构：README + Ch 00–33（34 章）+ 练习 A–E（5 个）+ Final，共 41 篇；代码在 `ml/vllm/code/`。
- Part 0（00–05 + 练习 A）：环境基线、自回归推理基础、KV cache 账本与指标、从 HF generate 到 vLLM、V1 全景架构、第一条 CPU 生成链路。
- Part 1（06–11 + 练习 B）：分页内存模型、BlockPool 与引用计数、APC 前缀缓存、PagedAttention 与 backend 接口、混合 KV cache、容量规划。
- Part 2（12–17 + 练习 C）：连续批处理、V1 Scheduler 源码、抢占与恢复、请求生命周期与队列、投机解码、结构化输出与 logits processor。
- Part 3（18–24 + 练习 D）：ModelRunner 输入张量、模型适配层、Attention backend 体系、采样与输出、TP/PP/DP/EP、MoE 与量化、torch.compile 与 CUDA graph。
- Part 4（25–30 + 练习 E）：OpenAI 兼容服务栈、请求全链路、指标与可观测性、基准与调优、故障诊断、分布式部署。
- Part 5（31–33 + Final）：源码阅读路线、改动实战与贡献流程、全课性能模型；Final 做 mini-vLLM 或给真实 vLLM 加 feature。
- 刻意不重写：`ml/pytorch` 的 PyTorch 运行时、`ml/local_llm` 的 LLM 入门/训练、`compilers/triton_source_deep_dive` 的 Triton 编译器、`parallel/gpu_cuda` 的 CUDA。
- 刻意不涵盖：逐行讲解 CUDA kernel 实现、多卡/集群实测、生产部署运维细节；V0 引擎只作历史背景（V0 已弃用）。
- 证据纪律：每段 code 先在 `.scratch/vllm-env` 跑过再贴；跑不了标 `guided` 不伪造输出；版本钉 0.35.0；耗时数字注明共享机器条件。

状态：全部完成 (2026-12-24)

**完成情况：**
- 41 篇 Markdown（README + 34 章 + 练习 A–E + Final），共 19,744 行；`ml/vllm/code/` 下 58 个 Python 文件（含 `mini_vllm/` 包 6 个文件 + 6 个测试文件）。
- 验证证据：QA 结构/禁词扫描 `0 problems / 0 warnings`；825 处源码/文档行号引用全部存在且在范围内；248 个相对链接全部有效；158 个外部 URL 全部 HTTP 200；33 个非引擎脚本在 CPU 环境全部 rc=0；pytest `733 passed, 1 skipped`（skip 为需 `RUN_VLLM_ENGINE_SMOKE=1` 的可选引擎 smoke）；`py_compile` 全部通过。
- 课程入口：`ml/vllm/README.md`（路线图与阅读顺序）→ `ml/vllm/00-environment-setup.md`（环境基线）。
- 运行命令：`LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu .scratch/vllm-env/bin/python ml/vllm/code/<script>.py`。
- 注意：共享机器上 KV cache 容量数值会在不同次运行间波动（如 135,552 / 136,576 / 137,344 tokens），正文已注明按不同次运行记录；GPU/CUDA/多卡/FP8 量化等标 `guided`。
