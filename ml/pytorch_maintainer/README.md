# PyTorch 上游维护者源码课：从 issue 到 PR，读懂 2.17 源码树

> 给已经会写 PyTorch、想把“会调用 API”升级成“能在上游定位问题、写补丁、过 review、把 PR 落地”的工程师。

这门课不按 API 目录讲 PyTorch。它沿着一条真实的上游工作流展开：**issue 是否成立 → 复现与最小化 → 在源码树里定位 → 找到正确的不变量 → 写一个失败于旧代码的测试 → 跑构建/CI/lint → 写 PR 描述 → 应对 review → 处理 BC 与回归 → 落地与复盘**。

课程把 PyTorch 当成一个社区工程系统来读：torchgen 生成的算子表、ATen 与 C10 的 Dispatcher、Tensor/Storage/Python 桥、Autograd 引擎、nn 协议与序列化安全边界、Dynamo/AOTAutograd/Inductor、分布式 c10d/DDP/FSDP/DTensor、测试框架与 CI。目标不是“读过多少文件”，而是能回答维护者每天会问的问题：这个改动该落在哪一层？它会不会破坏 BC？测试为什么在旧代码上必须失败？跨后端怎么保证语义一致？谁拥有这块代码？什么证据足以让 reviewer 说 LGTM？

全课 **32 章 + 5 个练习 + 1 个 Final Project + 本 README，共 39 篇**；可运行脚本放在 [`code/`](./code/)。

> **证据约定**
> - **实测**：在 `/data/Learning-with-Claude/.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，Linux x86_64，8 逻辑核 / 15 GiB RAM，无 GPU）或 `/data/pytorch` 的命令行里真实运行得到的输出。
> - **源码依据**：对照本地源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80`（2026-12-22）；文中 `file:line` 均在该树核对。
> - **GitHub 快照**：少数 issue/PR 统计来自 2026-12-23 的 90 天只读快照，会明确标注；它们不是可离线复现的实验。
> - **guided**：需要完整重编 PyTorch、CUDA/ROCm 硬件、多机多卡、NCCL 或内部构建配置的步骤，只给命令、源码读法与预期，不伪造输出。

## 为什么学这个？

- **“会用 PyTorch”和“能改 PyTorch”之间隔着工程契约**：前者看 API 语义，后者要同时守住 dispatcher 不变量、autograd 正确性、设备泛化、序列化安全、BC 政策和 CI 覆盖。
- **上游 PR 的成败往往不在算法**：小 PR 中位 2 个文件、68 行；46.8% 的提交在 3 文件 / 80 行以内。形状、测试证据、复现质量、review 路由，比“我想到了一个大重构”更能决定是否落地。
- **PyTorch 是 AI 战争的基础设施**：Dynamo/Inductor、分布式、序列化、自定义算子、Profiler、CI/releng 都在同一个仓库里，读懂一次入口就能理解大量下游项目为什么这么写。
- **与已有课程互补**：[`ml/pytorch`](../pytorch/README.md) 讲运行时语义和使用者视角；[`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md) 与 [`compilers/pytorch_compiler_stack`](../../compilers/pytorch_compiler_stack/README.md) 拆编译栈；[`ml/vllm`](../vllm/README.md) 拆推理引擎。本课补的是**上游贡献者/维护者视角：源码归属、变更契约、测试/CI/review 与真实 PR 解剖**。

## 先修知识

| 领域 | 需要到什么程度 | 不要求 |
|---|---|---|
| Python | 会读装饰器、描述符、生成器、`unittest`/`pytest`、CPython 对象模型基础 | 写过 CPython C API 扩展 |
| PyTorch 使用 | 用过 Tensor、`nn.Module`、DataLoader、Autograd、`torch.compile`、DDP | 背过全部 API |
| C++（可选） | 能读模板、虚函数、RAII、`.h/.cpp` 分离 | 每天写 C++；会读即可 |
| 构建/测试 | 知道 CMake、Ninja、pytest、Git 基本命令 | 在本机完整编过 PyTorch |
| 编译/分布式（可选） | 知道 FX graph、IR、collective 的基本词 | 读过 Inductor/c10d 源码 |

## 课程地图

### Part 0 — 进入上游：仓库、流程与可验证基线（Ch 00–03 + 练习 A）

- [Ch 00 环境、版本与证据基线](./00-environment-and-evidence-baseline.md)：源码树 vs wheel、只读 Git/GitHub 纪律、可复现探测脚本、证据标签
- [Ch 01 仓库地图与架构分层](./01-repo-map-and-architecture.md)：`c10` / `aten` / `torch` / `torchgen` / `functorch` / `test` / `tools` 的边界与依赖方向
- [Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)：actionable、triage、labels、PR 模板、AI policy、stale、stack、OWNERSHIP.yaml
- [Ch 03 构建、代码生成与测试入口](./03-build-codegen-and-test-entrypoints.md)：`pip install -e`、`spin`、CMake/codegen、生成文件与源文件、pytest/`run_test.py`/lint 的真实入口
- [练习 A：上游考古与 issue dossier](./practice-a-upstream-archaeology-dossier.md)：选一个真实 commit/issue，产出可复核的定位与复现档案

### Part 1 — 从声明到内核：torchgen、ATen 与 Dispatcher（Ch 04–08 + 练习 B）

- [Ch 04 native_functions.yaml 与 torchgen 流水线](./04-native-functions-yaml-and-torchgen.md)：算子 schema、variants、dispatch、structured、tags、生成器与生成文件
- [Ch 05 ATen 算子落地：structured kernels 与 TensorIterator](./05-aten-operator-implementation-path.md)：从 YAML 到 CPU kernel、Meta/Composite、TensorIterator 的实现路径
- [Ch 06 Dispatcher 源码](./06-dispatcher-internals.md)：DispatchKeySet、dispatch table、registrar、fallback、TLS include/exclude、Python dispatcher
- [Ch 07 Tensor、TensorImpl、Storage 与 Python 桥](./07-tensor-tensorimpl-and-python-bridge.md)：对象布局、wrapper、`THPVariable`、`_C._TensorBase`、subclass 协议
- [Ch 08 算子注册与自定义算子](./08-operator-registration-and-custom-ops.md)：`torch.library`、schema、autograd/meta/fake 注册、C++ `TORCH_LIBRARY`、ABI/扩展边界
- [练习 B：追踪并注册一个算子](./practice-b-trace-and-register-an-operator.md)：从 YAML 条目到 dispatch 轨迹，再到可测试的自定义算子

### Part 2 — 运行时核心：Autograd、内存、设备与调试（Ch 09–13 + 练习 C）

- [Ch 09 Autograd 图模型](./09-autograd-graph-model.md)：Node/Edge、grad_fn、SavedVariable、version counter、图的生命周期
- [Ch 10 Autograd 引擎](./10-autograd-engine.md)：GraphTask、ReadyQueue、worker、AccumulateGrad、reentrant、错误处理
- [Ch 11 Python Autograd、hooks 与 functorch](./11-python-autograd-functorch-and-hooks.md)：Python `Function`、PyNode、hooks、`vmap`/`jvp`/`vjp` 与 AOT 边界
- [Ch 12 内存、分配器、设备与 stream](./12-memory-allocator-device-and-stream.md)：Allocator 接口、CPU/CUDA 分配器、DeviceGuard、stream/event、record_stream
- [Ch 13 核心 bug 定位与最小复现](./13-core-bug-hunting-and-minimal-repro.md)：bisect、最小化、dispatch/autograd 追踪、debug 工具、崩溃与数值错误分类
- [练习 C：核心 bug 源码猎杀](./practice-c-core-bug-source-hunt.md)：在真实源码里定位一个 autograd/dispatch/内存边界问题并提出修复

### Part 3 — 高层子系统：前端、序列化、编译与分布式（Ch 14–18 + 练习 D）

- [Ch 14 nn.Module、协议与 Python 前端](./14-nn-module-protocols-and-python-frontend.md)：Module/hooks/parametrization、`__torch_function__`/`__torch_dispatch__`、subclass 与 torch.compile 交互
- [Ch 15 序列化、weights_only 与 BC](./15-serialization-weights-only-and-bc.md)：zip 格式、`state_dict`、safe globals、`weights_only` 安全边界、旧格式与迁移
- [Ch 16 Dynamo、FX、FakeTensor 与 Export](./16-dynamo-fx-fake-tensor-and-export.md)：字节码捕获、graph break、guard、FakeTensor、FX、`torch.export`
- [Ch 17 AOTAutograd、Inductor 与 compile 边界](./17-aot-autograd-inductor-and-compile.md)：functionalization、decomposition、AOTAutograd、Inductor 接口与 debug 入口
- [Ch 18 分布式源码：c10d、DDP、FSDP、DTensor](./18-distributed-c10d-ddp-fsdp-dtensor.md)：ProcessGroup、Gloo/NCCL、DDP、FSDP2、DTensor 的角色与 CPU 可跑路径
- [练习 D：跨子系统 trace](./practice-d-cross-subsystem-trace.md)：从 `torch.compile`/DDP 入口追到源码层，并解释一个真实边界行为

### Part 4 — 维护者工程：测试、CI、评审与兼容性（Ch 19–24 + 练习 E）

- [Ch 19 测试基础设施与 OpInfo](./19-testing-infrastructure-and-opinfo.md)：`TestCase`、`@parametrize`、`instantiate_device_type_tests`、OpInfo、generated tests、expected failures
- [Ch 20 写一个维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)：旧代码失败/新代码通过、最小化、设备泛化、负例、确定性与覆盖
- [Ch 21 CI、lint 与构建失败诊断](./21-ci-lint-build-failure-triage.md)：workflow 生成、test shard、lintrunner、mypy/docs、artifact、flaky、如何读 CI 日志
- [Ch 22 向后兼容与弃用](./22-backward-compatibility-and-deprecation.md)：Python/C++ BC、序列化格式、torchgen schema、弃用周期、迁移路径
- [Ch 23 PR 形状、描述与评审沟通](./23-pr-shape-description-and-review.md)：小 diff、stack/ghstack、commit message、PR body、reviewer 路由、回应 review、revert
- [Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)：正确性、不变量、BC、测试、性能、安全、blocking vs nit、approval 标准
- [练习 E：PR review 模拟](./practice-e-pr-review-simulation.md)：审一份贴近真实的 diff，给出有证据的 review comments 与测试计划

### Part 5 — 真实贡献闭环与维护者成长（Ch 25–31 + Final）

- [Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)：如何找 actionable issue、评估竞争/维护成本、避开 stale good-first、做连续贡献
- [Ch 26 案例一：ATen / Inductor 正确性修复](./26-case-study-aten-inductor-correctness.md)：整数最小值 `neg/abs` 的 eager/Inductor 语义对齐与测试
- [Ch 27 案例二：Dynamo 协议对齐修复](./27-case-study-dynamo-protocol-parity.md)：`PyNumber_AsSsize_t` 与 Python 序列重复协议的精确对齐
- [Ch 28 案例三：c10d、序列化与 BC](./28-case-study-c10d-serialization-and-bc.md)：TCPStore key 空间隔离与 legacy checkpoint 拒绝策略
- [Ch 29 维护者判断力与社区健康](./29-maintainer-judgment-and-community-health.md)：所有权、RFC、oncall、release、安全、冲突处理、burnout 与可持续贡献
- [Ch 30 前五个 PR 路线图](./30-first-five-prs-roadmap.md)：90 天计划、方向选择、PR 组合、从一次修复到稳定 ownership
- [Ch 31 全课收束：维护者的源码地图](./31-full-course-source-map-and-recap.md)：一张从 issue 到 merge 的总图、常见失败模式与面试/协作自测
- [Final Project：从 issue 到 PR-ready patch](./final-project-issue-to-pr-ready-patch.md)：完成 issue dossier、源码定位、补丁、回归测试、CI 计划、PR 描述与模拟 review 回应

## 建议读法

1. **按 Part 顺序读**：Part 0 先建立“证据 + 流程”基线；没有这个基线，后面的源码阅读容易变成猜。
2. **每章至少跑一次实验**：`code/` 脚本和章内命令都能在仓库根目录复现；改参数、弄坏它、读报错。
3. **把 `file:line` 当链接用**：遇到源码锚点就打开 `/data/pytorch/<path>` 对照，不要只记住结论。
4. **每个 Part 结束做练习**：练习不是抄答案，是模拟一次真实贡献的可交付物。
5. **Final 选真问题**：提交一份可以让 maintainer 在 3 分钟内判断“值不值得 review”的 PR-ready 包；不要为了交作业改无关代码。

## 精选资料库

### 官方流程与源码

- **[PyTorch CONTRIBUTING.md（本地源码树）](/data/pytorch/CONTRIBUTING.md)**：issue/PR 生命周期、构建、testing、lint、CI tips 的源头；Ch 02/03/21/23 的主参考。
- **[PyTorch AI_POLICY.md（本地源码树）](/data/pytorch/AI_POLICY.md)**：AI 辅助贡献的披露、人类责任与禁止完全自主 agent 的规则；Ch 02/23/29 的硬约束。
- **[PyTorch OWNERSHIP.yaml（本地源码树）](/data/pytorch/OWNERSHIP.yaml)**：路径、模块、owner 与标签树的单一事实来源；Ch 02/23/24 的路由依据。
- **[PyTorch GitHub](https://github.com/pytorch/pytorch)**：真实 issue/PR、review 与 CI 日志；书中案例都给出 commit/PR 号，可自行追。
- **[PyTorch Docs — Notes](https://pytorch.org/docs/stable/notes/)**：autograd、broadcasting、CUDA、serialization、randomness 等语义说明。
- **[PyTorch dev-discuss](https://dev-discuss.pytorch.org/)**：设计讨论与 RFC 归档；Ch 22/29 的背景来源。

### 阅读维护者视角

- **[PyTorch `torch/REVIEW.md`（本地源码树）](/data/pytorch/torch/REVIEW.md)**：尤其 `weights_only` allowlist 的 review 指南；Ch 15/24 的活教材。
- **[PyTorch `test/REVIEW.md`（本地源码树）](/data/pytorch/test/REVIEW.md)**：`hw_classification` 与测试重构规则；Ch 19/24 的直接依据。
- **[Edward Yang — PyTorch Internals](http://blog.ezyang.com/2019/05/pytorch-internals/)**：Tensor/Dispatcher 的历史直觉；Ch 06/07 的延伸。
- **[Edward Yang — Let's talk about the PyTorch dispatcher](http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)**：dispatch key 与注册模型；Ch 06 的经典补充。
- **[PyTorch GitHub PR #210436](https://github.com/pytorch/pytorch/pull/210436)**：本课 Ch 27 的案例之一，直接对照真实 review 与测试。

### 相邻课程

- **[`ml/pytorch`](../pytorch/README.md)**：运行时语义与使用主线；读本课前若对 Dispatcher/Autograd/内存语义不熟，先补它的 Ch 01–11。
- **[`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)**：Inductor 六段编译；Ch 17 之后继续深入。
- **[`compilers/pytorch_compiler_stack`](../../compilers/pytorch_compiler_stack/README.md)**：Inductor / vLLM / operator / Triton / MLIR 的源码材料包。
- **[`ml/vllm`](../vllm/README.md)**：推理引擎如何消费 PyTorch 的编译与分布式边界。

---

准备开始：先读 [Ch 00 环境、版本与证据基线](./00-environment-and-evidence-baseline.md)，把 `/data/pytorch` 与 `.scratch/pytorch-env` 的证据基线跑出来。
