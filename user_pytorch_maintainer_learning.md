---
name: pytorch_maintainer-course-scope
description: PyTorch 上游维护者源码课（2026）— 32 章 + 5 练习 + Final；从 issue 到 PR，源码树 2.17.0a0 锚点 + torch 2.16.0+cpu 实测
metadata:
  type: project
---

`ml/pytorch_maintainer/` 是一套面向社区贡献者 / 上游维护者的 PyTorch 源码课：以 **issue → 复现 → 源码定位 → 补丁 → 回归测试 → CI/lint → PR → review → land/revert** 为主线，而不是重复 `ml/pytorch/` 的使用者运行时语义。

**Why:** 用户已学完 `ml/pytorch`（运行时/使用视角，明确“不逐行读 C++ 源码”），现在要的是“以社区贡献者、维护者的角度，深入源码”。目标是能独立：
- 读懂 PyTorch 主干源码结构与跨语言边界；
- 判断一个 issue 是否成立、该改哪一层、是否需要 RFC/BC 讨论；
- 写旧代码失败、新代码通过的回归测试；
- 读懂 CI/lint/构建失败，写出 reviewer 愿意审的 PR；
- 具备代码归属、评审、分诊和长期维护的判断力。

**How to apply:**
- 位置：`ml/pytorch_maintainer/`；独立新课，不覆盖 `ml/pytorch/`。
- 证据基线：源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80`（2026-12-22）；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`（wheel `git_version 3136e671b665`），Linux x86_64，8 逻辑核 / 15 GiB RAM，无 GPU。源码锚点以 `/data/pytorch` 为准，运行输出以 wheel 为准，二者 commit 差异必须显式说明。
- 文件结构：README + Ch 00–31（32 章）+ 练习 A–E（5 个）+ Final，共 39 篇 + `code/` 验证脚本。
- Part 0（00–03 + 练习 A）：证据基线、仓库地图、issue/PR 生命周期、构建/codegen/test 入口、上游考古 dossier。
- Part 1（04–08 + 练习 B）：`native_functions.yaml`/torchgen、ATen kernel/TensorIterator、Dispatcher、TensorImpl/Storage/Python 桥、自定义算子注册。
- Part 2（09–13 + 练习 C）：Autograd 图与引擎、Python autograd/functorch/hooks、内存/设备/stream、核心 bug 定位与最小复现。
- Part 3（14–18 + 练习 D）：nn/协议、序列化与 `weights_only` 安全边界、Dynamo/FX/FakeTensor/Export、AOTAutograd/Inductor、c10d/DDP/FSDP/DTensor。
- Part 4（19–24 + 练习 E）：测试基础设施/OpInfo、回归测试写法、CI/lint/构建失败、BC/弃用、PR 形状与评审沟通、以维护者身份 review。
- Part 5（25–31 + Final）：选题策略、ATen/Inductor 与 Dynamo 与 c10d/序列化真实案例、维护者判断力、前五个 PR 路线图、全课收束、PR-ready final。
- 刻意不重复：`ml/pytorch` 的 API/运行时教程、`compilers/inductor_deep_dive` 的 Inductor 六段详解、`ml/vllm` 的推理引擎内部；只在边界处衔接。
- 刻意不假装：不伪造完整 PyTorch 重编、CUDA/ROCm/NCCL/多机多卡 CI 结果；这些标 `guided`；GitHub 90 天统计标为快照，不当成本地实测。
- 写作纪律：简体中文；每章有源码 `file:line`、可跑命令/脚本与真实输出、维护者视角、踩雷、练习、自检、延伸阅读；练习答案用 `<details>` 折叠。

状态：已完成（2026-12-30）。39 篇、17,868 行；README + Ch 00–31 + 练习 A–E + Final 全部落盘；`verify_course.py` 输出 `files=39/39 problems=0`，扩展审计 2,528 个源码锚点（含行号范围）全部有效；9 个探测/校验脚本通过 `py_compile`。完整重编、CUDA/ROCm/NCCL、多机与内部 CI 明确标 `guided`。
