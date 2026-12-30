# Ch 31 — 全课收束：维护者的源码地图

> **术语约定**：问题单（issue）、拉取请求（pull request, PR）、评审（review）、持续集成（continuous integration, CI）、代码所有者（owner）、回滚（revert）、事后复盘（postmortem）、PR 栈（stack）。
> 调度（dispatch）、自动微分（autograd）、序列化（serialization）、编译（compile）、向后兼容（backward compatibility, BC）、应用二进制接口（application binary interface, ABI）、允许列表（allowlist）、阻止列表（blocklist）、仅权重加载（`weights_only`）、模型状态字典（`state_dict`）。
> 张量迭代器（TensorIterator）、调度器（Dispatcher）、保存变量（SavedVariable）、分发模式（TorchDispatchMode）、伪张量（FakeTensor）、算子信息（OpInfo）、测试用例基类（`TestCase`）、图捕获编译器（TorchDynamo, Dynamo）、编译后端（TorchInductor, Inductor）、提前自动微分（AOTAutograd）、图 IR（FX）、TorchScript 即时编译器（JIT）、图执行器（GraphExecutor）、分布式数据并行（DistributedDataParallel, DDP）、完全分片数据并行（FSDP2）、分布式张量（DTensor）、CPU 集合通信后端 Gloo、NVIDIA 集合通信库（NCCL）、GPU 计算平台 CUDA/ROCm。
> **目标**：把前 31 章的流程、源码层、测试/CI 与评审判断压缩成一张可执行地图：拿到一个 issue 时知道先证明什么、该改哪一层、怎么让测试在旧代码上失败、如何过 CI/review、何时 revert 与如何复盘。
> **环境/基线**：源码树 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU，`gloo=True`，`nccl=False`）。本章源码锚点与 `code/` 脚本于 2026-12-30 复核；未实测的完整重编、CUDA/ROCm/NCCL、多机、内部 CI 与外部基准均按 `guided` 处理。
> **前置**：[Ch 00 环境、版本与证据基线](./00-environment-and-evidence-baseline.md)、[Ch 01 仓库地图与架构分层](./01-repo-map-and-architecture.md)、[Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 19 测试基础设施与 OpInfo](./19-testing-infrastructure-and-opinfo.md)、[Ch 20 写一个维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)、[Ch 23 PR 形状、描述与评审沟通](./23-pr-shape-description-and-review.md)、[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)；最好完成至少一个 [练习 C（Practice C）](./practice-c-core-bug-source-hunt.md) 或 [练习 D（Practice D）](./practice-d-cross-subsystem-trace.md)。

---

## 31.1 目标、环境与前置

### 31.1.1 学完本章应能

- 用一个流程把 issue 拆成**契约、复现、源码层、owner、不变量、测试、CI、review 与发布后动作**。
- 在 `c10`、`aten`、`torchgen`、`torch`、`torch/csrc`、`test`、`tools/.ci/.github` 之间判断改动归属，说明依赖方向与常见误改。
- 用 32 章速查表在几分钟内找到某类问题的入口、对应章节与维护者提醒。
- 用“七个不变量”检查补丁是否只修现象，并设计旧代码失败、新代码通过的证据。
- 在协作与面试场景中，用源码锚点和证据回答“为什么这样改、为什么不能那样改、何时拒绝或升级”。

### 31.1.2 两个证据平面

| 平面 | 固定值 | 用途 | 不能推出 |
|---|---|---|---|
| 源码平面 | `/data/pytorch`，`2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22 | 所有 `file:line` 锚点、调用链、owner 与测试落点 | 不能代表本机 wheel 的运行结果，也不能推出其他分支 |
| 运行平面 | `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665` | 可复跑的 dispatch、autograd、serialization、compile、Gloo 实验 | 不能推出 CUDA/NCCL、多机或源码 HEAD 尚未构建的行为 |
| GitHub 只读快照 | 2026-12-30 前后只读元数据 | PR 状态、标签、review 与提交关系的案例解读 | 不能当离线可复现实验，也不能作为写操作授权 |
| `guided` | 命令、源码读法与预期结果 | 完整重编、C++ 调试、GPU/NCCL、内部 CI、性能基准 | 不能伪造输出，也不计入“实测” |

`ml/pytorch_maintainer/code/00_probe_baseline.py` 在 2026-12-30 的复核输出仍是 `wheel_matches_source_head: False`；所以读 traceback 行号只能当线索，写进文档的源码锚点必须回到 `/data/pytorch` 核对。`/data/pytorch` 全程只读；GitHub 只读；课程不提交 issue、评论或 PR，也不改 `/data/pytorch`、`ml/pytorch`、根 README 或 MEMORY。

### 31.1.3 可复跑入口

| 脚本 | 作用 | 2026-12-30 本机复核要点 |
|---|---|---|
| `ml/pytorch_maintainer/code/00_probe_baseline.py` | 固定运行/源码平面、HEAD、文件规模、Gloo/NCCL 与 ABI | Python 3.14.4，`torch 2.16.0+cpu`，`gloo=True`，`nccl=False`，`wheel_matches_source_head: False` |
| `ml/pytorch_maintainer/code/01_probe_repo_stats.py` | 统计本地 90 天非 merge 提交形状 | 4,840 个提交；中位 2.0 文件、68.5 行；46.8% 在 3 文件 / 80 行内 |
| `ml/pytorch_maintainer/code/02_probe_native_functions.py` | 用 `torchgen` 解析 `native_functions.yaml` | 系统 Python + PyYAML：3,129 条算子、30 个 backend index、280 个 structured、391 个 delegate |
| `ml/pytorch_maintainer/code/03_probe_dispatch.py` | 查看 dispatch keys、`aten::relu` 注册表与 `TorchDispatchMode` 轨迹 | 示例张量 keys 含 `CPU`、`ADInplaceOrView`、`AutogradCPU`、`AutocastCPU`；`aten::relu` 有 53 条注册 |
| `ml/pytorch_maintainer/code/04_probe_autograd.py` | 观察 `grad_fn`、saved tensors 与 version counter | `y.grad_fn` 为 `ReluBackward0`；`no_grad` 下 in-place 仍把 version 从 0 变为 1 |
| `ml/pytorch_maintainer/code/05_probe_serialization.py` | 检查 zip 布局、默认 `weights_only` 与 `safe_globals` | `is_zipfile: True`；自定义类默认加载抛 `UnpicklingError`；`safe_globals` 后可重载 |
| `ml/pytorch_maintainer/code/06_probe_compile.py` | 用 `torch.compile(..., backend="eager")` 与 `explain` 看图和 guard | `graph_count: 1`、`graph_break_count: 0`、`guard_count: 9` |
| `ml/pytorch_maintainer/code/07_probe_distributed_gloo.py` | 2 进程 CPU Gloo all-reduce | 两个 rank 都得到 `reduced=3.0` |
| `ml/pytorch_maintainer/code/08_probe_test_infrastructure.py` | 用 AST 读取测试框架定义，避开缺失的 `expecttest` | `TestCase`、`instantiate_device_type_tests`、`OpInfo` 行号与源码一致；`expecttest: missing` |

运行 `02_probe_native_functions.py` 时要使用系统 Python 并设置 `PYTHONPATH=/data/pytorch`；课程 venv 缺 PyYAML。`08_probe_test_infrastructure.py` 用 AST 而非导入，是因为 venv 缺 `expecttest`；真正运行 `common_utils` 的测试仍需补依赖或完整环境（`guided`）。

### 31.1.4 前置与课程位置

读本章前，至少完成 [Ch 00](./00-environment-and-evidence-baseline.md)、[Ch 01](./01-repo-map-and-architecture.md)、[Ch 02](./02-issue-pr-lifecycle-and-maintainer-protocol.md)。如果你只准备一次面试，优先复习 [Ch 06 调度器](./06-dispatcher-internals.md)、[Ch 10 autograd 引擎](./10-autograd-engine.md)、[Ch 15 序列化](./15-serialization-weights-only-and-bc.md)、[Ch 17 Inductor/compile](./17-aot-autograd-inductor-and-compile.md)、[Ch 18 分布式](./18-distributed-c10d-ddp-fsdp-dtensor.md)、[Ch 20 回归测试](./20-writing-regression-tests-maintainers-trust.md) 与 [Ch 24 review](./24-reviewing-code-as-a-maintainer.md)。[Final Project（最终项目）](./final-project-issue-to-pr-ready-patch.md) 是本章地图的落地练习。

---

## 31.2 为什么需要一张总图

PyTorch 源码快照有 22,251 个跟踪文件：`test/` 11,163、`torch/` 5,116、`aten/` 2,864（Ch 01）。同一次 `native_functions.yaml` 解析就有 3,129 条算子（Ch 03 与 `02_probe_native_functions.py`）。没有地图时，`rg` 会返回几十个候选，traceback 只带你到“最后报错的位置”，而不是“拥有不变量的层”。结果是常见但昂贵的错误：在 Python 调用点加 workaround、只改一个 CPU/CUDA kernel、或直接改生成文件。

维护者的判断链比“找到报错行”长得多：

```text
契约：用户可见语义与 BC 是什么？
  -> 层：哪个目录/类拥有这个不变量？
  -> 证据：哪条测试在旧代码上失败？
  -> 门禁：代码所有者、静态检查（lint）、持续集成、评审怎么过？
  -> 失败恢复：回归时如何 revert 与复盘？
```

本地 90 天非 merge 提交的中位形状是 2 文件 / 68.5 行，46.8% 的提交在 3 文件 / 80 行内（`01_probe_repo_stats.py`，2026-12-30 复核；Ch 23/25 也引用同一统计口径）。这说明上游主航道是**小而有证据的契约变更**，不是“小到看不出风险”。一张好地图帮助你把 PR 切在正确边界：一处不变量、一组失败于旧代码的测试、一个可路由的 owner；如果小 diff 实际改变了跨层契约，就应该拆 PR、补设计或先开 issue。

因此，本章的总图不是目录列表，而是**带有停止条件与返回点的决策图**：每个阶段都要留下证据；证据不足时回到前一步，而不是把问题推进到 review。

---

## 31.3 从 issue 到 merge/revert 的总流程图

```text
                    ┌───────────────────────────────────────────────┐
issue / bug report ─▶│ 1. 分诊：成立、值得做、是否 actionable？      │
                    └───────────────────────┬───────────────────────┘
                                            │ actionable / 维护者预批准
                                            ▼
                    [2. 复现] 版本、输入、设备、seed、可复制命令
                                            │
                                            ▼
                    [3. 最小化] 去掉模型、训练循环、多进程噪声
                                            │
                                            ▼
                    [4. 源码定位] 层 + owner + 先例 + 现有测试
                                            │
                                            ▼
                    [5. 不变量与契约] 语义 / BC / 安全 / 性能
                                            │
                                            ▼
                    [6. 补丁] 只改拥有不变量的层，生成物回源头
                                            │
                                            ▼
                    [7. 回归测试] 旧代码失败（目标断言/异常）→ 新代码通过
                                            │
                                            ▼
                    [8. 验证] 目标测试 → lint/构建 → CI 归因
                                            │
                                            ▼
                    [9. PR] 草稿（Draft）→就绪（Ready） + linked issue + BC
                            + 人类摘要（Summary） + 人工智能（AI）披露 + 测试计划（Test plan）
                                            │
                                ┌───────────┴───────────┐
                                ▼                       ▼
                       [10. review]             request changes / close
                       automated + human                 │
                                │                        └──▶ 返回 4/6/7/9
                                ▼
                       [11. land] Accepted + CI green
                                  → @pytorchbot merge / stack land
                                │
                         ┌──────┴──────┐
                         ▼             ▼
                 观察 nightly/用户   main 大面积红 / 回归
                         │             │
                         ▼             ▼
                  [12. 复盘关闭]  [13. revert/隔离] → 保留证据
                                                  → postmortem → re-land
```

分诊不是二选一：issue 可以进入 `needs reproduction`、`needs research`、`needs design`、`actionable` 或 `won't fix`（`CONTRIBUTING.md:91`）。默认把“还没复现”留在 issue，不要把猜测带进补丁。

| 阶段 | 进入条件 | 必须留下证据 | 失败时返回 | 相关章节 |
|---|---|---|---|---|
| 1 分诊 | issue 描述、复现线索、影响面 | 状态/标签/assignee；外部贡献者是否有 `actionable` 或预批准 | 回到 issue 补复现、研究或设计 | Ch 02 |
| 2 复现 | issue 已可讨论 | 最小脚本或命令、输入/设备/seed、expected 与 actual | 回 issue 要信息；不能本地复现则标 `guided` | Ch 00/13/20 |
| 3 定位 | 复现稳定 | 完整 `file:line`、调用链、先例 commit、owner、候选测试 | 回到分层/定位，不先改代码 | Ch 01/06/09/13 |
| 4 契约与补丁 | 不变量清楚 | 层选择、BC/安全/性能判断、源头文件与生成关系 | 回 issue/设计；跨层改动先拆 | Ch 04–18/22–24 |
| 5 测试 | 补丁可运行 | 旧代码失败的具体断言/异常，新代码通过；负例与矩阵 | 回补丁或测试；假绿测试重写 | Ch 19/20 |
| 6 CI/lint | 本地目标通过 | 失败 job 日志、归因、重试计数、Artifact；`guided` 项 | 修代码；或归因为 main/不稳定测试（flaky）/硬件 | Ch 03/21 |
| 7 PR 描述 | 测试与 diff 稳定 | linked issue、BC、人类 Summary、Agent details、Test plan | 回描述/拆分；未就绪保持 draft | Ch 02/23 |
| 8 review | PR 进入 `ready for review` | 阻塞（blocking）/疑问（question）/细节（nit）的逐条证据与修改 | 回补丁/测试/设计；方向争议回 issue | Ch 23/24 |
| 9 land | 批准且 CI 绿 | merge/stack 行为、revert 预案、post-merge 观察 | 回 review；stack 需重排 | Ch 02/23/24 |
| 10 复盘 | 合并后信号 | 回归 issue/PR、最小复现、revert 原因、后续 owner | 重新进入定位与修复 | Ch 21/24/29 |

几个必须记住的分支：

- **没有 actionable 或预批准**：外部贡献者先不写 PR，按 `CONTRIBUTING.md:195` 与 `CONTRIBUTING.md:465` 处理；可以贡献复现、补测试或参与设计讨论。
- **修在错误层**：退回第 4 步。典型是只改 `torch/_inductor/codegen/cpp.py:772` 的编译输出，却没有对齐即时执行（eager）/参考语义；或只修 Python 调用点，而 ATen/元数据设备（Meta）仍缺规则。
- **假绿测试**：测试在旧代码上也通过，或失败在 import/fixture/无关断言，不能证明修复；回到第 5 步，见 Ch 20 与 `test/REVIEW.md:85`。
- **CI 红灯**：先归因 PR 相关、main 上游、flaky、硬件、资源或环境；不要用连续 rerun 代替证据。测试分片入口是 `test/run_test.py:1958`，CI 脚本入口是 `.ci/pytorch/test.sh:553`。
- **review 阻塞**：正确性、BC、安全、假绿测试、范围错误是阻塞项（blocking）；方向或设计缺失应回到 issue/设计讨论，而不是在 PR 里补一个请求意见稿（Request for Comments, RFC）。
- **合并后回归**：先控制爆炸半径，revert 或隔离，保留失败日志与最小复现，再写 postmortem；revert 后自动化评审器 GreenLight 不会自动重审，re-land 需要人类批准（`CONTRIBUTING.md:714`）。stack 合并与 revert 的联动见 `CONTRIBUTING.md:681`。

---

## 31.4 分层源码地图

依赖方向可以先用一句话记住：`torch/headeronly` 与 `c10` 是底座，`aten` 依赖 `c10`，`torch/csrc` 桥接 `ATen` 与 Python，`torch/` 是 Python 前端与高层子系统；`torchgen`/`tools` 在构建期生成代码；`test`、`.ci`、`.github` 负责验证与门禁。箭头是“依赖/使用”方向，不是“谁更高级”。

```text
torch/headeronly ─▶ c10 ─▶ aten ─▶ torch/csrc ─▶ torch (Python frontend)
                              ▲          ▲
torchgen + YAML ──(build)─────┴──────────┘ generated ATen/autograd bindings
test + tools + .ci + .github ──(verify / lint / route / gate)
```

### 31.4.1 `c10/` 与 `torch/headeronly/`

- **职责**：底层运行时契约与最小头文件依赖：intrusive_ptr、DispatchKeySet、TensorImpl/StorageImpl、Allocator/DataPtr、DeviceGuard、Stream。`torch/headeronly` 提供可脱离完整 LibTorch 使用的 header-only 组件。
- **关键入口**：`torch/headeronly/README.md:1`、`c10/core/DispatchKeySet.h:167`、`c10/core/TensorImpl.h:550`、`c10/core/StorageImpl.h:62`、`c10/core/Allocator.h:188`、`c10/core/DeviceGuard.h:23`、`c10/core/impl/DeviceGuardImplInterface.h:81`、`c10/core/Stream.h:70`。
- **对应章节**：Ch 01/06/07/12；跨到 Ch 14 的 subclass 与 Ch 18 的 stream/collective。
- **常见误改**：把 Storage 当成 Tensor 元数据；修改 sizes/strides 却漏掉 contiguity/version counter；用 `remove` 清 backend bit；在 CUDA 路径绕过 DeviceGuard/stream；让 `c10` 反向依赖 ATen 或 Python（`c10/util/Half.h:7` 是带注释的 BC 例外，不是可复制模式）。

### 31.4.2 `aten/`

- **职责**：C++ 张量应用程序接口（API）与算子实现层。`native_functions.yaml` 声明算子模式（schema）/变体（variants）/调度（dispatch）/结构化（structured）；`aten/src/ATen/native/` 放内核（kernel）与结构化 meta/impl；TensorIterator 统一广播、dtype、stride 与内存重叠；Dispatcher 保存运行时（runtime）注册表。
- **关键入口**：`aten/src/ATen/native/native_functions.yaml:5100`、`aten/src/ATen/native/BinaryOps.cpp:435`、`aten/src/ATen/TensorIterator.cpp:1512`、`aten/src/ATen/core/dispatch/Dispatcher.h:72`、`aten/src/ATen/core/dispatch/OperatorEntry.h:227`。
- **对应章节**：Ch 04–08；Ch 17/26 讨论编译后端如何消费这套语义；[Practice B](./practice-b-trace-and-register-an-operator.md) 从 YAML 追到注册。
- **常见误改**：直接改生成的 `Register*.cpp`；只修 CPU 或 CUDA 内核，漏掉元数据设备（Meta）/结构化（structured）/组合（Composite）语义；在单个内核里复制广播/dtype 规则而不是用 TensorIterator；把回退（fallback）注册当成局部改动（它影响所有已注册算子（operator））。

### 31.4.3 `torchgen/`

- **职责**：构建期生成器。读取 `native_functions.yaml`、`tags.yaml` 与 autograd 输入，建模 `NativeFunction` 与 `BackendMetadata`，做跨函数校验，生成头文件、源文件与绑定。它不参与运行时 dispatch。
- **关键入口**：`torchgen/gen.py:262`、`torchgen/model.py:520`、`torchgen/gen.py:294`、`torchgen/gen.py:2177`。
- **对应章节**：Ch 03/04/08/21；YAML 修改后的入口与 linter 见 `tools/linter/adapters/nativefunctions_linter.py:53`。
- **常见误改**：改生成产物而不是 YAML/模板/生成器；改 `NativeFunction` 模型却不补 `error_check_native_functions` 与 round-trip lint；忘记 generator 默认 dispatch（缺省常是 `CompositeImplicitAutograd`）；为自动注入的 ufunc 后端手写显式条目。

### 31.4.4 `torch/`

- **职责**：Python 前端与高层子系统：`nn`/hook/state_dict、`torch.library`/custom ops、序列化与 `weights_only`、Dynamo/FX/FakeTensor/导出（Export）、functorch/AOTAutograd/Inductor、分布式 Python API/DDP/FSDP2/DTensor。它调用 `torch._C`，但不应替代 C++ 不变量。
- **关键入口**：`torch/nn/modules/module.py:1787`、`torch/library.py:213`、`torch/serialization.py:1317`、`torch/serialization.py:1646`、`torch/_weights_only_unpickler.py:184`、`torch/_dynamo/convert_frame.py:1341`、`torch/_dynamo/eval_frame.py:2149`、`torch/_subclasses/fake_tensor.py:2000`、`torch/_functorch/aot_autograd.py:739`、`torch/_inductor/compile_fx.py:3292`、`torch/distributed/distributed_c10d.py:2272`、`torch/nn/parallel/distributed.py:465`、`torch/distributed/fsdp/_fully_shard/_fully_shard.py:353`、`torch/distributed/tensor/_api.py:360`。
- **对应章节**：Ch 08/14–18/20/22/27/28；[Practice D](./practice-d-cross-subsystem-trace.md) 连接编译与分布式。
- **常见误改**：在 Python 调用点 monkeypatch，留下 C++/ATen 根因；改 `state_dict` 键或默认值却不写 BC；为让加载成功而扩大序列化 allowlist；用 `__torch_function__` 处理本该由 `__torch_dispatch__`/ATen 层负责的语义；把 compiled 输出当参考语义；把 DTensor 本地 shard 形状当全局形状。

### 31.4.5 `torch/csrc/`

- **职责**：C++ 运行时与 Python C-API 桥：`THPVariable`/PyNode、autograd 引擎与 SavedVariable、分布式通信库（c10d）的 Ops/Reducer/键值存储（TCPStore）、TorchScript JIT 的 IR/GraphExecutor、stable ABI 头文件。这里既有 Python 绑定，也有不可以下放到 Python 的性能/生命周期契约。
- **关键入口**：`torch/csrc/autograd/python_variable.cpp:403`、`torch/csrc/autograd/python_function.cpp:173`、`torch/csrc/autograd/saved_variable.cpp:166`、`torch/csrc/autograd/engine.cpp:1224`、`torch/csrc/distributed/c10d/Ops.cpp:224`、`torch/csrc/distributed/c10d/reducer.cpp:1002`、`torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:775`、`torch/csrc/jit/ir/ir.h:1200`、`torch/csrc/jit/runtime/graph_executor.cpp:871`、`torch/csrc/stable/library.h:359`。
- **对应章节**：Ch 07/09–11/13/18/22/28；JIT 在本课没有独立章，但架构定位与延伸阅读在这里给出。
- **常见误改**：在 `PyNode::apply` 漏掉 GIL/DeviceGuard 或梯度数量校验；绕过 SavedVariable 的 version check；错误假设 CPU backward 也会创建 device thread；把 TorchScript `Graph`/`GraphExecutor` 混同于 Dynamo FX 图；修改 stable ABI 头文件却不看 `docs/source/notes/libtorch_stable_abi.md:60`；改 TCPStore key 空间却不隔离 barrier 状态。

### 31.4.6 `test/` 与 `torch/testing/_internal/`

- **职责**：测试编排与测试框架。`test/` 是实际测试与分片入口；`torch/testing/_internal/` 提供 TestCase、参数化、设备类实例化、OpInfo、expected failure 与硬件分类；`test/REVIEW.md` 是测试重构的审查规则。
- **关键入口**：`test/run_test.py:1958`、`torch/testing/_internal/common_utils.py:4216`、`torch/testing/_internal/common_device_type.py:1385`、`torch/testing/_internal/opinfo/core.py:659`、`test/REVIEW.md:1`、`test/REVIEW.md:85`、`test/dynamo/test_nb_multiply.py:211`、`test/distributed/test_store.py:679`。
- **对应章节**：Ch 19–21/24；[Practice E](./practice-e-pr-review-simulation.md) 用测试与 BC/性能/安全标准审一份补丁。
- **常见误改**：设备无关逻辑写成 `ACCELERATOR` 测试或标错 `hw_classification`；测试没有在旧代码失败；用 skip/删除代替负例；为通过测试降低覆盖；缺 `expecttest` 时把导入失败当测试失败；忽略 shard 与确定性/资源清理。

### 31.4.7 `tools/`、`.ci/` 与 `.github/`

- **职责**：构建/代码生成辅助、linter、CI 编排、workflow 生成、所有权与 merge rules、PR 模板、AI 政策与 CI 容量治理。它们不定义张量（Tensor）语义，但决定改动能否以正确方式进入 main。
- **关键入口**：`tools/autograd/gen_autograd.py:51`、`tools/linter/adapters/nativefunctions_linter.py:53`、`.ci/pytorch/test.sh:553`、`.github/scripts/generate_ci_workflows.py:103`、`.github/PULL_REQUEST_TEMPLATE.md:1`、`.github/merge_rules.yaml:1`、`.github/workflows/REVIEW.md:1`、`OWNERSHIP.yaml:1`、`AI_POLICY.md:29`。
- **对应章节**：Ch 02/03/21/23/24/29。
- **常见误改**：手改带 `DO NOT EDIT MANUALLY` 的 workflow 或 autograd 生成文件；改 `OWNERSHIP.yaml` 却不重新生成；新增昂贵 CI job 却不证明可靠性与延迟；用 `[no-ci]` 规避合并前检查；忽视 `.github/merge_rules.yaml`；AI 贡献缺披露/人类理解；尝试 GitHub 写操作（本课明确禁止）。

---

## 31.5 32 章速查表（Ch 00–31）

> 本章复核时 Ch 00–31 均已落盘；表中行文以对应章节与本章已核对锚点为准，不重复各案例章的具体运行数字。所有 `file:line` 以本 HEAD 为准。

| 章 | 核心问题 | 关键 `file:line` / 入口 | 维护者提醒 |
|---|---|---|---|
| Ch 00 | 如何固定源码/运行基线与证据标签？ | `ml/pytorch_maintainer/code/00_probe_baseline.py`；`AI_POLICY.md:29` | 先固定两个平面与只读边界；不伪造输出。 |
| Ch 01 | 仓库如何分层、依赖向哪边？ | `torch/headeronly/README.md:1`；`aten/src/ATen/core/dispatch/Dispatcher.h:72` | 先判层与 owner，再看具体函数；生成物不在 git。 |
| Ch 02 | issue/PR 何时可进入与合并？ | `CONTRIBUTING.md:91`；`CONTRIBUTING.md:136`；`CONTRIBUTING.md:195` | action/预批准、bot label、AI 披露与人类责任。 |
| Ch 03 | 构建、codegen、测试从哪进？ | `cmake/Codegen.cmake:243`；`test/run_test.py:1958` | 改源头不改生成物；editable 不覆盖 C++。 |
| Ch 04 | YAML 如何变成算子代码？ | `aten/src/ATen/native/native_functions.yaml:5100`；`torchgen/gen.py:262`；`torchgen/model.py:520` | schema/dispatch/structured 是契约；生成物忽略。 |
| Ch 05 | ATen kernel/structured/TensorIterator 如何串？ | `aten/src/ATen/native/BinaryOps.cpp:435`；`aten/src/ATen/TensorIterator.cpp:1512` | meta 先行；TensorIterator 负责广播/dtype/stride。 |
| Ch 06 | dispatch 如何选 kernel？ | `c10/core/DispatchKeySet.h:167`；`aten/src/ATen/core/dispatch/Dispatcher.h:72` | 功能位/后端位、TLS include/exclude、fallback 全局影响。 |
| Ch 07 | Tensor/Storage/Python wrapper 如何共享？ | `c10/core/TensorImpl.h:550`；`c10/core/StorageImpl.h:62`；`torch/csrc/autograd/python_variable.cpp:403` | metadata 与 storage 分开；view 共享 storage、alias 语义要守。 |
| Ch 08 | 如何注册自定义算子并守契约？ | `torch/library.py:213`；`torch/_library/custom_ops.py:70`；`torch/csrc/stable/library.h:359` | schema/`mutates_args`/fake/autograd/ABI 都要有测试。 |
| Ch 09 | Autograd 图如何保存/释放值？ | `torch/csrc/autograd/node.h:126`；`torch/csrc/autograd/saved_variable.cpp:166` | version counter、SavedVariable 与图生命周期。 |
| Ch 10 | 反向如何调度与传播错误？ | `torch/csrc/autograd/engine.cpp:1224`；`torch/csrc/autograd/input_buffer.cpp:350` | GraphTask/ReadyQueue/stream 同步；错误不自动回滚。 |
| Ch 11 | Python Function/hooks/functorch 边界在哪？ | `torch/csrc/autograd/python_function.cpp:173`；`torch/csrc/autograd/python_function.cpp:1742` | `setup_context`、hook 顺序、GIL/DeviceGuard、AOT 分类。 |
| Ch 12 | 内存、设备、stream 谁拥有？ | `c10/core/Allocator.h:188`；`c10/core/DeviceGuard.h:23`；`c10/core/Stream.h:70` | Storage 唯一 data pointer；RAII 与 stream/event；CUDA 标 `guided`。 |
| Ch 13 | 如何最小复现并定位核心 bug？ | `torch/csrc/autograd/saved_variable.cpp:166`；`torch/csrc/autograd/python_anomaly_mode.cpp:85` | 固定输入/版本/seed；终点是源码不变量与旧失败测试。 |
| Ch 14 | nn/state_dict/协议如何工作？ | `torch/nn/modules/module.py:1787`；`torch/_tensor.py:1584` | `__torch_function__` 与 `__torch_dispatch__` 分开；state_dict 键是 BC。 |
| Ch 15 | 序列化安全与 BC 边界是什么？ | `torch/serialization.py:1317`；`torch/serialization.py:1646`；`torch/_weights_only_unpickler.py:184`；`torch/REVIEW.md:3` | `weights_only` allowlist 高严格审查；legacy 拒绝要有迁移。 |
| Ch 16 | Dynamo/FX/FakeTensor/导出（Export）如何抓图？ | `torch/_dynamo/convert_frame.py:1341`；`torch/_dynamo/eval_frame.py:2149`；`torch/_subclasses/fake_tensor.py:2000` | 缓存（cache）由代码对象（code object）+守卫（guard）决定；FakeTensor 谈元数据；导出看语义可靠性。 |
| Ch 17 | AOTAutograd/Inductor 的边界在哪？ | `torch/_functorch/aot_autograd.py:739`；`torch/_inductor/compile_fx.py:3292`；`torch/_subclasses/functional_tensor.py:452` | 函数化（functionalization）/分解（decomposition）影响后端算子集；GPU 性能标 `guided`。 |
| Ch 18 | c10d/DDP/FSDP2/DTensor 如何协作？ | `torch/distributed/distributed_c10d.py:2272`；`torch/nn/parallel/distributed.py:465`；`torch/distributed/fsdp/_fully_shard/_fully_shard.py:353`；`torch/distributed/tensor/_api.py:360` | Gloo CPU 可测；NCCL/多卡 `guided`；集合通信（collective）与放置策略（placement）是契约。 |
| Ch 19 | 测试框架/OpInfo 如何生成测试？ | `torch/testing/_internal/common_utils.py:4216`；`torch/testing/_internal/common_device_type.py:1385`；`torch/testing/_internal/opinfo/core.py:659` | 分类匹配；参数化与 device 展开别混用；缺 `expecttest` 时先读源码。 |
| Ch 20 | 如何写维护者信任的回归测试？ | `test/dynamo/test_nb_multiply.py:211`；`test/distributed/test_store.py:679`；`test/REVIEW.md:85` | 旧代码目标失败、新代码通过；最小化、负例、确定性、分类。 |
| Ch 21 | CI/lint/构建红灯如何归因？ | `test/run_test.py:1958`；`.ci/pytorch/test.sh:553`；`.github/workflows/REVIEW.md:1` | 先归因再 rerun；共享预算；main 大面红先 revert/隔离。 |
| Ch 22 | BC 与弃用如何分类、迁移？ | `test/test_public_bindings.py:65`；`docs/source/notes/libtorch_stable_abi.md:60`；`torch/_functorch/deprecated.py:29` | Python/C++ ABI/序列化分层；弃用走“警告→迁移→移除”；稳定 ABI 至少 2 年。 |
| Ch 23 | PR 如何写清、路由并回应 review？ | `CONTRIBUTING.md:640`；`.github/PULL_REQUEST_TEMPLATE.md:1`；`OWNERSHIP.yaml:1` | 一个契约；人类 Summary；AI 披露；owner 与 merge rules。 |
| Ch 24 | 评审者（reviewer）如何守契约并做决策？ | `torch/REVIEW.md:3`；`test/REVIEW.md:1`；`SECURITY.md:17` | 阻塞/疑问/细节（blocking/question/nit）；证据优先；冲突按 owner/security/行为准则（CoC）升级。 |
| Ch 25 | 如何选题并避开无效竞争？ | `CONTRIBUTING.md:465`；`ml/pytorch_maintainer/code/01_probe_repo_stats.py` | actionable、可复现、CPU 可验证；连续 3–5 个同域 PR。 |
| Ch 26 | 整数最小值 neg/abs 如何对齐？ | `torch/_inductor/codegen/cpp.py:772`；`torch/_inductor/codegen/cpp.py:787`；`test/inductor/test_cpu_repro.py:2980` | 根因在 Inductor C++ 代码生成（codegen）的 `INT_MIN` 有符号溢出未定义行为（UB）；用 dtype/单指令多数据（SIMD）矩阵对齐 eager。 |
| Ch 27 | PyNumber_AsSsize_t 协议如何对齐？ | `torch/_dynamo/variables/object_protocol.py:1814`；`torch/_dynamo/variables/object_protocol.py:1836`；`test/dynamo/test_nb_multiply.py:211` | 对齐 CPython 的 `PyNumber_AsSsize_t`；异常类型/消息与 int 子类跳过 `__index__` 都要测。 |
| Ch 28 | c10d key 空间与 checkpoint BC 如何兼得？ | `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:775`；`torch/serialization.py:1646`；`test/distributed/test_store.py:679` | 谁拥有命名空间/安全边界；显式拒绝要配迁移说明与拒绝测试。 |
| Ch 29 | 维护者如何判断、何时停下？ | `SECURITY.md:13`；`RELEASE.md:273`；`OWNERSHIP.yaml:1` | 正确性/兼容/容量/社区四本账；revert 控制爆炸半径；可持续。 |
| Ch 30 | 前五个 PR 如何排路线？ | `torch/_dynamo/variables/object_protocol.py:1814`；`test/inductor/test_cpu_repro.py:2980`；`CONTRIBUTING.md:465` | 能力线不是 merge 数；小 PR 与同域 follow-up 更重要。 |
| Ch 31 | 如何把全课压成一张地图？ | `ml/pytorch_maintainer/code/verify_course.py`；`OWNERSHIP.yaml:1` | 层、不变量、测试、CI、review 与复盘；自检后进入 Final。 |

---

## 31.6 跨章节“七个不变量”

这七个不变量比具体文件更稳定：文件会移动，行号会变化，但维护者仍会用它们判断“这个补丁是否真正修好”。

### 31.6.1 Dispatch 与语义层

- **违反案例**：只在 `torch/_inductor/codegen/cpp.py:772` 修 compiled 输出，eager/参考语义或 Meta 仍不一致；或者只在 Python 调用点加判断，绕过 ATen schema/dispatch。
- **正确做法**：先在 YAML/schema 与 eager/reference 固定用户语义，再检查 Meta、TensorIterator、Composite、autograd 与后端实现；测试同时覆盖 eager 与编译路径、CPU 与 accelerator。见 `aten/src/ATen/core/dispatch/Dispatcher.h:72`、Ch 04–08/17/26。
- **相关章节**：Ch 04–08、Ch 17、Ch 26、[Practice B](./practice-b-trace-and-register-an-operator.md)。

### 31.6.2 Autograd version 与反向图

- **违反案例**：自定义 Function 绕过 SavedVariable 的 version check，或忽略 view 的 creation meta；在 backward 前 in-place 修改保存的张量；多 stream 下没有同步或 `record_stream`。
- **正确做法**：保留 Tensor 的 version counter 与生成图语义；保存值走 SavedVariable，view/in-place 明确分类，hook 与 `setup_context` 保持契约；测试 anomaly、double backward、gradcheck 与 stream 同步。见 `torch/csrc/autograd/saved_variable.cpp:166`、`torch/csrc/autograd/engine.cpp:1224`。
- **相关章节**：Ch 09–11、Ch 12、Ch 13、Ch 17、[Practice C](./practice-c-core-bug-source-hunt.md)。

### 31.6.3 dtype、device 与 stream

- **违反案例**：只处理 int64/float32 或只测 CPU；忽略 int8/int16、非连续 stride、空张量/大小端/溢出；在 CUDA 假设同步执行，漏 DeviceGuard 或 stream/event 依赖；用 `meta` 结果推断真实数值。
- **正确做法**：在 Meta/structured/TensorIterator 层实现通用规则，按 dtype/device/layout 矩阵测试；设备守卫用 RAII，跨 stream 所有权用 event/`record_stream`；CPU Gloo 实测与 CUDA/NCCL `guided` 分开报告。见 `c10/core/DeviceGuard.h:23`、`c10/core/Stream.h:70`、`aten/src/ATen/TensorIterator.cpp:1512`。
- **相关章节**：Ch 05–07、Ch 12、Ch 17、Ch 18、[Practice E](./practice-e-pr-review-simulation.md)。

### 31.6.4 序列化安全

- **违反案例**：为了让加载成功扩大 allowlist、放松 blocklist，或把 `weights_only=False` 作为默认修复；删除 legacy 拒绝测试；只口头保证“文件可信”，没有对抗测试与迁移路径。
- **正确做法**：把 `weights_only` 当安全边界而非便利开关；allowlist 变更逐类审查，保留 blocklist，补 adversarial regression tests；可信旧文件的迁移是先显式 `weights_only=False` 加载再重存 zip，并在 PR 中写 BC/迁移。见 `torch/REVIEW.md:3`、`torch/_weights_only_unpickler.py:184`、`torch/serialization.py:1646`、`torch/serialization.py:1652`。
- **相关章节**：Ch 15、Ch 22、Ch 24、Ch 28；[Practice E](./practice-e-pr-review-simulation.md)。

### 31.6.5 BC、缓存与 ABI

- **违反案例**：修改默认值、错误类型、算子 schema、`state_dict` 键或 C++ ABI，却在 `BC-breaking?` 写 `No`；修改生成源头却不重生成；依赖 Dynamo/Inductor 旧缓存而不更新 guard/cache key。
- **正确做法**：列出受影响的公开 API/序列化/ABI/缓存面；能兼容则走弃用与迁移，不能兼容则显式说明影响与周期；更新 YAML/templates 后重新生成，补 public binding/stable ABI/guard 测试。见 `test/test_public_bindings.py:65`、`docs/source/notes/libtorch_stable_abi.md:60`、`torch/_dynamo/guards.py:3104`。
- **相关章节**：Ch 03/04、Ch 08、Ch 15–18、Ch 22–24。

### 31.6.6 测试必须旧失败、新通过

- **违反案例**：测试在旧代码上也通过；失败点是 import、fixture、随机数或错误断言；只测 happy path、只测 compiled 路径或标错 `hw_classification`；靠 skip、放宽断言或 rerun 变绿。
- **正确做法**：先在未修复代码上运行并记录目标断言/异常，再在新代码通过；最小化输入，包含正例/负例、dtype/device 矩阵、确定性与清理；按 `GENERIC`/`ACCELERATOR` 分类并确认 CI shard 会跑到。见 `test/REVIEW.md:85`、`test/dynamo/test_nb_multiply.py:211`、`test/distributed/test_store.py:679`。
- **相关章节**：Ch 19–21、Ch 24、[Practice E](./practice-e-pr-review-simulation.md)、[Final Project](./final-project-issue-to-pr-ready-patch.md)。

### 31.6.7 Ownership 与 CI 容量

- **违反案例**：外部贡献者没有 actionable/预批准就开 PR；绕过 owner 或 merge rules；超大 PR 混多个契约；连续 rerun 掩盖 flake；用 AI 生成但人类无法解释；新 CI job 没有可靠性与延迟证据。
- **正确做法**：用 `OWNERSHIP.yaml` / `.github/merge_rules.yaml` 路由；按一个契约拆小 PR 与 stack；CI 先归因再决定修复/等待/隔离/revert；`[no-ci]` 只用于迭代，不绕过合并前检查；AI 披露且人类负责。见 `OWNERSHIP.yaml:1`、`.github/merge_rules.yaml:1`、`AI_POLICY.md:29`、`.github/workflows/REVIEW.md:1`。
- **相关章节**：Ch 02、Ch 21、Ch 23、Ch 24、Ch 29、Ch 30。

---

## 31.7 常见失败模式

| 失败模式 | 典型信号 | 维护者纠正 |
|---|---|---|
| 层次错误 | 在调用点加 workaround；无论修哪个入口，根因仍复制到下一层 | 回到不变量所在层；说明 c10/aten/torchgen/torch/csrc 的选择；补跨层测试。 |
| 只修一个后端 | CPU 绿了，CUDA/ROCm/XPU/Meta/Inductor 仍错；只测一种 dtype | 优先修通用 Meta/TensorIterator/分解规则；建 dtype/device 矩阵；无硬件部分标 `guided` 交 CI/owner。 |
| 假绿测试 | 旧代码也通过；失败在 import/fixture；只断言“不报错”；重跑才绿 | 证明旧代码在目标断言/异常失败；补负例与确定性；按 `test/REVIEW.md:85` 检查分类与覆盖。 |
| BC 漏写 | `BC-breaking? No`，但默认值、错误类型、schema、`state_dict` 或 ABI 变了 | 用 `test/test_public_bindings.py:65` 与 `docs/source/notes/libtorch_stable_abi.md:60` 过清单；写迁移/弃用。 |
| AI 未披露/人类不理解 | 描述缺 Agent details，或只有机器生成的 Summary；作者答不出为何改这一层 | 按 `AI_POLICY.md:29` 要求人类理解、披露范围、写人类 Summary 与验证命令；不贴未审 AI 回复。 |
| 直接改生成文件 | diff 落在 `build/`、生成绑定或带 `DO NOT EDIT` 的 workflow | 回到 YAML/templates/generator 或 `.github/scripts/generate_ci_workflows.py:103`；重新生成并提交源头变更。 |
| 忽略 owner | 随机 ping 或绕过 `merge_rules`；owner 没看到设计变化 | 查 `OWNERSHIP.yaml:1` 与 `.github/merge_rules.yaml:1`；按路径/标签路由，不绕过 mandatory checks。 |
| CI rerun 掩盖 | 连续 rerun 到绿；失败 nodeid 不同但无记录；main 已红仍怪 PR | 先读日志、Artifact、HUD 与重试计数；分类 PR/main/flaky/硬件/资源/环境；必要时 revert/隔离。 |
| 过大 PR | 多契约、多个子系统、顺手格式化；review 无法在合理时间完成 | 按一个不变量拆 PR/stack；无关重构移出；每个 PR 自带测试与回滚说明。 |
| 无证据的性能声明 | 只写“更快”，没有硬件、基线、warmup、重复次数、方差或 profiler | 固定机器/输入/线程数，warmup 后重复测，报告 median/p95 与 profile；GPU/外部基准标 `guided`，不承诺未测结果。 |

---

## 31.8 维护者协作/面试自测

下面 18 题覆盖定位、分层、测试、评审、BC/安全与拒绝/升级。先遮住答案，用 `file:line` 和证据回答；面试时也一样。

<details><summary>1. 拿到 issue 后，先固定什么？</summary>
先固定契约与两个证据平面：源码 HEAD/版本、运行 wheel/设备/seed、最小复现命令与 expected/actual。跑 `ml/pytorch_maintainer/code/00_probe_baseline.py`，并记住 `wheel_matches_source_head: False`；外部贡献者还要确认 `actionable` 或维护者预批准（`CONTRIBUTING.md:195`）。
</details>

<details><summary>2. 只有 Python traceback，如何映射到 `/data/pytorch`？</summary>
把 traceback 的模块路径映射为源码相对路径，用 `rg -n` 找函数名与语句；traceback 行号只是线索，最终锚点以 `/data/pytorch` 的 `nl -ba`/`rg -n` 为准。若来自 wheel 的 `site-packages` 或 `/__w/pytorch/build/...`，不要把该路径当作源码锚点。
</details>

<details><summary>3. 没有 Python traceback 的 C++ 错误怎么定位？</summary>
用 `rg` 搜索 `TORCH_CHECK` 的完整消息，追到调用点与上层 dispatch/kernel；例如先看 `aten/src/ATen/native/LinearAlgebraUtils.h:48` 的文本，再回到 `aten/src/ATen/native/LinearAlgebra.cpp:200`。若有 dispatch dump，先判断它指向生成代码还是手写源码。
</details>

<details><summary>4. 如何证明根因并做最小复现？</summary>
固定版本、输入 dtype/shape/stride、设备、seed 与执行路径（eager 还是 compile），逐步删除模型/训练/多进程噪声；用 dispatch/autograd 观察确认机制，再尝试 bisect（可运行环境）。终点不是“我这里能跑”，而是源码不变量与旧代码失败的测试。
</details>

<details><summary>5. 如何决定改动落在 `c10`、`aten`、`torchgen`、`torch` 还是 `torch/csrc`？</summary>
问“不变量在哪里定义/拥有”：低层内存、DispatchKeySet、DeviceGuard/Stream 在 `c10`；算子 schema/kernel/TensorIterator/Dispatcher 在 `aten`；声明到生成代码的转换在 `torchgen`；Python 协议与高层子系统在 `torch`；Python C-API 桥、autograd 引擎、c10d C++ 与 JIT 在 `torch/csrc`。消费者层的 workaround 不是修复。
</details>

<details><summary>6. 什么时候改 YAML/torchgen，什么时候改 native kernel？</summary>
schema、variants、dispatch、structured/structured_delegate 等声明问题先改 `native_functions.yaml` 与 `torchgen`；shape/dtype/stride/内存与数值语义改 structured meta/impl、TensorIterator 或具体 kernel。生成物不手改；改模型或 YAML 后要跑 `nativefunctions` linter 与生成验证。
</details>

<details><summary>7. 什么才算维护者信任的回归测试？</summary>
测试必须在旧代码上以目标断言/异常失败，在新代码上通过；失败不能来自 import、fixture 或无关路径。它还要最小化、包含正负例、确定、分类正确，并能在 CI shard 中跑到；例如 `test/dynamo/test_nb_multiply.py:211` 与 `test/distributed/test_store.py:679`。
</details>

<details><summary>8. 如何覆盖 dtype/device 矩阵与测试分类？</summary>
设备无关逻辑用 `GENERIC` + `@parametrize`；算子/设备语义用 `ACCELERATOR` + `instantiate_device_type_tests`/`@ops`/OpInfo；硬件专属行为才用 CPU/CUDA/MPS/XPU 类。不要用 CPU 结果替代 CUDA/NCCL，无法本地验证的部分写明 `guided` 并交 CI/owner。见 `torch/testing/_internal/common_device_type.py:1385`、`test/REVIEW.md:85`。
</details>

<details><summary>9. 怎样识别假绿测试？</summary>
检查它是否在旧代码也通过、是否只断言无异常、是否只测 happy path 或 compiled 路径、是否因重跑/顺序而绿、分类是否匹配真实设备依赖。把测试移到旧代码上跑并记录失败点；通过删除 skip 或放宽断言变绿都不可接受。
</details>

<details><summary>10. reviewer 读 PR 的顺序是什么？blocking 与 nit 怎么分？</summary>
先读 linked issue/契约与测试，再读核心 diff，最后看 BC、安全、性能、ownership 与 CI。正确性、BC、安全、假绿测试、范围/层错误是 blocking；设计疑问是 question；命名/风格/可选改进是 nit。每条评论要可执行并给证据。
</details>

<details><summary>11. 如何评审一个“只修一个后端”的补丁？</summary>
先确认 eager/参考语义是否已修正，再看 Meta、Composite、TensorIterator、autograd 与 compiled 路径是否一致；如果只改 `torch/_inductor/codegen/cpp.py:772`，要问为什么 eager/参考语义没有同样的边界规则。要求 dtype/SIMD/设备矩阵与旧代码失败证据；无 GPU 时标 `guided` 并路由 owner/CI。
</details>

<details><summary>12. 如何判断并处理 BC-breaking？</summary>
检查公开 API、默认值、错误类型/文本、算子 schema、序列化格式、`state_dict` 键与 C++ stable ABI；受影响就写清旧/新行为、受影响用户、弃用周期与迁移方式。用 `test/test_public_bindings.py:65`、`docs/source/notes/libtorch_stable_abi.md:60` 和 PR 模板的 `BC-breaking?` 交叉核对。
</details>

<details><summary>13. 为什么 `weights_only` allowlist 审查更严格？</summary>
allowlist 决定哪些对象可以被 unpickler 构造，错误放行可导致任意代码执行；`torch/REVIEW.md:3` 默认对新增 allowlist Request Changes，要求审查完整行为、禁止弱化 blocklist、补对抗测试。legacy 格式与 `weights_only=True` 的拒绝是安全/BC 交叉决策（`torch/serialization.py:1652`），必须配迁移说明与拒绝测试。
</details>

<details><summary>14. 如何评审 AI 辅助的 PR？</summary>
看披露是否完整、Agent details 是否说明参与范围、人类是否读懂并写了 Summary、作者是否能解释层选择与测试；按 `AI_POLICY.md:29`，人类必须负责，不接受完全自主 agent。AI 本身不是拒绝理由，缺证据、缺理解、缺披露才是问题。
</details>

<details><summary>15. PR 太大或包含多个契约怎么办？</summary>
按不变量与层拆成小 PR/stack，每个 PR 自带测试、回滚说明与可路由 owner；把无关格式化、重构和 follow-up 移出。stack 少于 10 个 PR，注意 GitHub-native stack 的 merge/revert 联动（`CONTRIBUTING.md:681`）。不要把“大”当成唯一问题，重点是 reviewer 能否判断契约与风险。
</details>

<details><summary>16. CI 红灯如何归因，什么时候不能继续 rerun？</summary>
先读 job 全名、日志、Artifact、失败 nodeid 与重试计数，区分 PR 相关、main 上游、flaky、硬件、资源与环境；测试入口在 `test/run_test.py:1958` 与 `.ci/pytorch/test.sh:553`。缺少新证据时连续 rerun 不能算修复；若 main 大面积红，优先 revert/隔离恢复绿色。
</details>

<details><summary>17. 什么时候 revert，而不是在 PR 里继续修？</summary>
当回归影响范围大、阻塞 main/CI、或安全边界受损时，先用 revert/隔离控制爆炸半径，保留失败日志与最小复现，再定位与 postmortem。revert 是维护工具，不是失败；被 revert 的 PR 再 land 需要人类批准（`CONTRIBUTING.md:714`）。
</details>

<details><summary>18. 如何礼貌拒绝，何时升级到 owner/RFC/security/CoC？</summary>
缺 `actionable`/预批准、方向不成立或需要设计时，指向 `CONTRIBUTING.md:195` 的状态与恢复路径，不在 PR 里补设计；技术分歧回到 issue 或 owner/oncall，merge 规则看 `.github/merge_rules.yaml:1`。安全漏洞走私密报告（`SECURITY.md:17`），骚扰/歧视按 CoC 渠道升级，不在公开 PR 争吵。
</details>

---

## 31.9 下一季学习路线

本课结束后，不要继续泛读目录；选一条路径，用一个真实 issue 和一个可复现实验贯穿 3–5 个源码入口。

### 31.9.1 路径 A：ATen / dispatch

- **源码入口**：`torchgen/gen.py:262`、`torchgen/model.py:520`、`aten/src/ATen/native/BinaryOps.cpp:435`、`aten/src/ATen/core/dispatch/Dispatcher.h:72`、`c10/core/DispatchKeySet.h:167`。
- **下一步练法**：从 YAML 选一个算子，画出 YAML → generated wrapper → structured meta/impl → TensorIterator → CPU kernel 的路径；给一个错误输入补 `error_inputs`/负例，再用 `torch.library` 注册一个带 fake/autograd 的自定义算子并运行 `03_probe_dispatch.py` 对照轨迹。
- **衔接**：[Practice B](./practice-b-trace-and-register-an-operator.md)、Ch 04–08、Ch 26。

### 31.9.2 路径 B：Autograd

- **源码入口**：`torch/csrc/autograd/node.h:126`、`torch/csrc/autograd/saved_variable.cpp:166`、`torch/csrc/autograd/engine.cpp:1224`、`torch/csrc/autograd/python_function.cpp:173`、`torch/csrc/autograd/input_buffer.cpp:350`。
- **下一步练法**：用 `04_probe_autograd.py` 的表达式加一个 view/in-place 边界，记录 grad_fn、SavedVariable 与 version；写一个带 `setup_context`、hooks、double backward 的自定义 Function，并用 anomaly 与 gradcheck 验证；再追一个 AOT 输出分类问题。
- **衔接**：[Practice C](./practice-c-core-bug-source-hunt.md)、Ch 09–11、Ch 13、Ch 17。

### 31.9.3 路径 C：Compile / Dynamo / Inductor

- **源码入口**：`torch/_dynamo/convert_frame.py:1341`、`torch/_dynamo/eval_frame.py:2149`、`torch/_subclasses/fake_tensor.py:2000`、`torch/_functorch/aot_autograd.py:739`、`torch/_inductor/compile_fx.py:3292`。
- **下一步练法**：用 `06_probe_compile.py` 观察 graph_count/guard，构造一个 graph break 并解释 guard；给同一算子补 eager 对照与 compiled 测试；用 `TORCH_LOGS="aot_graphs,output_code"` 看结构化日志，再读一个 CPU 代码生成边界（见 Ch 26）。
- **衔接**：[Practice D](./practice-d-cross-subsystem-trace.md)、[inductor_deep_dive](../../compilers/inductor_deep_dive/README.md)、[pytorch_compiler_stack](../../compilers/pytorch_compiler_stack/README.md)。

### 31.9.4 路径 D：Distributed / serialization / CI

- **源码入口**：`torch/distributed/distributed_c10d.py:2272`、`torch/nn/parallel/distributed.py:465`、`torch/distributed/fsdp/_fully_shard/_fully_shard.py:353`、`torch/serialization.py:1646`、`test/run_test.py:1958`。
- **下一步练法**：用 `07_probe_distributed_gloo.py` 改 3 进程看 all-reduce；在 DDP 中追 `Reducer::all_reduce_bucket` 与 `finalize_backward`，说明 bucket 与 GC 的边界；保存一个 legacy checkpoint 验证显式拒绝与迁移；最后读一次 CI 分片日志，给一个失败 job 写归因。
- **衔接**：[Practice D](./practice-d-cross-subsystem-trace.md)、[Practice E](./practice-e-pr-review-simulation.md)、Ch 15/18/21/28。

---

## 31.10 全课自检

### 31.10.1 证据与只读

- [ ] 我运行过 `00_probe_baseline.py`，知道源码 HEAD 与运行 wheel 不同，所有 `file:line` 都来自 `/data/pytorch` 而不是 traceback。
- [ ] 我能区分实测、源码依据、GitHub 只读快照与 `guided`，没有把未跑结果写成实测。
- [ ] 我没有改 `/data/pytorch`、没有写 GitHub、没有改课程其他章节或根 README/MEMORY。

### 31.10.2 定位与补丁

- [ ] 我能把一个 issue 写成“契约 + 最小复现 + 源码层 + owner + 先例 + 候选测试”。
- [ ] 我能说明为何改 c10/aten/torchgen/torch/torch/csrc，而不是在消费者层加 workaround。
- [ ] 我检查了 BC、安全、性能、生成物与文档；跨层改动已拆 PR 或说明原因。

### 31.10.3 测试与 CI

- [ ] 我有旧代码失败、新代码通过的证据，失败点精确到目标断言/异常。
- [ ] 测试有正负例、dtype/device 矩阵、确定性与清理，且 `hw_classification` 正确。
- [ ] 我知道测试如何进入 `test/run_test.py:1958` 与 `.ci/pytorch/test.sh:553` 的 shard，能对 CI 红灯做归因而不是只 rerun。
- [ ] 我知道合并后回归时何时 revert，以及 postmortem 要保留哪些证据。

### 31.10.4 PR 与 Final Project

- [ ] PR 描述含 linked issue、BC、人类 Summary、Agent details、Test plan；AI 使用符合 `AI_POLICY.md:29`。
- [ ] 我能按 [Ch 24](./24-reviewing-code-as-a-maintainer.md) 回答 blocking/question/nit，并给作者可执行的下一步。
- [ ] 我已按 [Final Project](./final-project-issue-to-pr-ready-patch.md) 准备 issue dossier、源码定位、补丁、回归测试、CI 计划与模拟 review 回应。

### 31.10.5 运行自检命令

```bash
wc -l ml/pytorch_maintainer/31-full-course-source-map-and-recap.md
python3 ml/pytorch_maintainer/code/verify_course.py
```

`verify_course.py` 会检查全套 39 篇的缺文件、相对链接、`file:line` 范围与禁用词；如果并行章节尚未全部落盘，先单独核对本章锚点/链接，不把缺章混入本章失败。全课齐备后再以 `problems=0` 作为最终门禁。

### 31.10.6 `guided` 清单

- 完整重编 PyTorch、C++ debug build、GDB/ASan、完整 C++ 测试与真实栈帧。
- CUDA/ROCm/XPU/MPS、NCCL、多 GPU/多机、NCCL communicator 生命周期与真实 collective 时序。
- 本机未安装的 `spin`/`lintrunner`、缺 `expecttest`/PyYAML 的完整测试依赖环境。
- CUDA/Inductor/AOTInductor 输出与性能基准；任何没有固定硬件、warmup、重复次数与方差的数据。
- GitHub 写操作、内部 CI/runner 行为与依赖网络的远端快照；本课只允许只读核查。

---

## 31.11 延伸阅读与结尾链接

### 31.11.1 课程内入口

- [课程 README](./README.md)、[Ch 00 证据基线](./00-environment-and-evidence-baseline.md)、[Ch 01 仓库地图](./01-repo-map-and-architecture.md)、[Ch 02 维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)。
- [Ch 23 PR 形状与沟通](./23-pr-shape-description-and-review.md)、[Ch 24 reviewer 判断](./24-reviewing-code-as-a-maintainer.md)、[Practice E review 模拟](./practice-e-pr-review-simulation.md)。
- [Ch 22 BC 与弃用](./22-backward-compatibility-and-deprecation.md)、[Ch 26 ATen/Inductor 案例](./26-case-study-aten-inductor-correctness.md)、[Ch 27 Dynamo 协议案例](./27-case-study-dynamo-protocol-parity.md)。
- [Final Project：从 issue 到 PR-ready patch](./final-project-issue-to-pr-ready-patch.md)。

### 31.11.2 上游资料

- [PyTorch CONTRIBUTING.md](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md)、[AI_POLICY.md](https://github.com/pytorch/pytorch/blob/main/AI_POLICY.md)、[OWNERSHIP.yaml](https://github.com/pytorch/pytorch/blob/main/OWNERSHIP.yaml)。
- [torch/REVIEW.md](https://github.com/pytorch/pytorch/blob/main/torch/REVIEW.md)、[test/REVIEW.md](https://github.com/pytorch/pytorch/blob/main/test/REVIEW.md)、[serialization notes](https://pytorch.org/docs/stable/notes/serialization.html)。
- [PyTorch Internals](http://blog.ezyang.com/2019/05/pytorch-internals/)、[Let's talk about the PyTorch dispatcher](http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/)、[PyTorch dev-discuss](https://dev-discuss.pytorch.org/)。

### 31.11.3 相邻课程

- [ml/pytorch](../pytorch/README.md)：运行时语义与使用主线，补 Dispatcher/Autograd/内存直觉。
- [compilers/inductor_deep_dive](../../compilers/inductor_deep_dive/README.md)：继续深入 Inductor 六段编译与生成代码。
- [compilers/pytorch_compiler_stack](../../compilers/pytorch_compiler_stack/README.md)：Inductor/Triton/MLIR/算子材料包。

课程到此收束。下一步不是继续背文件，而是选一个真实 issue，按本图产出可复核的档案、补丁、测试与 PR 描述。

→ [Final Project：从 issue 到 PR-ready patch](./final-project-issue-to-pr-ready-patch.md)
