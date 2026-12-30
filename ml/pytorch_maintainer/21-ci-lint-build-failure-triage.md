# Ch 21 — CI、lint 与构建失败诊断

> **目标**：把“持续集成（continuous integration, CI）红了”拆成一串可归因的证据：提交坐标、工作流（workflow）/运行器（runner）、分片（shard）与测试选择、代码检查（lint）项、构建/代码生成（codegen）阶段、日志与产物（Artifact），最后判断它属于拉取请求（PR）相关、main 上游已知、不稳定测试（flaky）、硬件/资源还是环境问题。读完后，你能读懂 `test/run_test.py` 的分片逻辑，区分本地命令与 CI 入口，并给出维护者愿意接受的重跑（rerun）、修复或回滚（revert）方案。
> **环境/基线**：源码依据为 `/data/pytorch`（`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境为 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，无 GPU，`gloo=True`，`nccl=False`）。本机**未安装** `spin`、`lintrunner`，venv 缺少 `expecttest`；完整重编、CUDA/ROCm/NCCL、多机与内部 CI 均标 `guided`，不伪造输出。
> **前置**：[Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 03 构建、代码生成与测试入口](./03-build-codegen-and-test-entrypoints.md)、[Ch 19 测试基础设施与 OpInfo](./19-testing-infrastructure-and-opinfo.md)、[Ch 20 写一个维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)。

## 21.1 为什么维护者关心

CI 失败不是“代码错了”的同义词。它至少可能是七类问题：

1. PR 的代码、测试、生成的 `.pyi` 或配置确实引入了回归；
2. `main` 本身已经红了，PR 只是继承了上游失败；
3. 不稳定测试（flaky）/竞态（race）：同一代码在重跑、不同工作进程（worker）、不同 shard 下时红时绿；
4. 某个硬件/后端专属问题：CUDA、ROCm、XPU、MPS、NCCL 或特定 runner；
5. 资源压力：内存、磁盘、进程数、编译 worker、超时；
6. 环境/工具链：Python、编译器、Docker 镜像、依赖版本或缓存不一致；
7. 测试选择或埋点问题：错误的 shard、被过滤的测试套件（suite）、生成文件陈旧。

维护者要做的判断不是“再点一次重跑”，而是：**这条红灯是否可归因到当前 PR？证据是否足以决定修复、等待上游、拆分作业（job）、禁用（disable）、回滚（revert）或补监控？** 判断错误会同时消耗两端成本：作者被要求修一个不属于自己的基础设施（infra）问题，或者一个真实回归被“重跑绿了”掩盖。

PyTorch 的 CI 是共享预算。一次拉取（pull）请求或主干（trunk）运行会编译多套环境、跑多个 shard、上传报告；`docs/source/community/viable_strict.md:15-23` 把失败率与延迟写成可审计指标。维护者因此需要把“CI 是否值得跑、这个 job 是否该阻塞合并”当作工程决策，而不是道德判断。

## 21.2 先建立直觉：从事件到红灯归因

把一次 CI 运行想成一条带多个放大器的信号链：

```text
PR push / tag / workflow_dispatch
  |
  v
workflow 选择（pull / trunk / periodic / generated binary）
  |
  +-> 变更文件过滤 -> lint（clang / pyrefly / other / quick-checks）
  |
  +-> job 过滤 + 测试矩阵 -> build / codegen -> Docker runner
                                              |
                                              v
                              test/run_test.py --shard i N
                                              |
                                              v
                         test/torchci-reports + test/test-reports
                                              |
                                              v
                              GHA 日志 / Artifact / Dr. CI 分类
                                              |
                                              v
                           作者：修 PR；维护者：归因/重跑/隔离/revert
```

这条链上有两个特别容易读错的坐标：

- **提交坐标**：`CONTRIBUTING.md:1668` 讨论 PR CI 用的是 PR head `B` 还是 PR 与 `main` 的合并结果 `C`。大多数情况下可以按 `B` 理解；但 `CONTRIBUTING.md:1695-1700` 说明，如果 workflow 文件被改过（PR 改过，或分支落后后 `main` 改过），workflow 文件取自合并结果 `C`，其余代码与测试仍取自 PR `B`。所以“我本地明明是另一份 workflow”并不一定说明 CI 错了。
- **运行坐标**：同一个测试在 `pull`、`trunk`、`periodic` 或某个 `ciflow/*` tag 下，可能对应不同 matrix、不同 shard、不同硬件。看红灯前先读 job 全名和环境变量，不要只看“test failed”。

```text
        o---o---B  refs/pull/42/head
       /         \
      /           C  refs/pull/42/merge
     /           /
---o---o---o---A  main（合并目标）
```

绝大多数 PR 运行使用 `B` 的代码；workflow 文件变更时，workflow 取自 `C`。把 `B`、`C`、`A` 分清，才能回答“这行失败到底来自我的补丁，还是我自己改的 CI 配置”。

## 21.3 主线：五步把红灯变成可执行结论

### 21.3.1 第一步：固定坐标，先读“最早错误”

在打开几千行日志之前，先把下面六项写在草稿里：

| 坐标 | 要记录什么 | 为什么重要 |
|---|---|---|
| 事件与引用（ref） | `pull_request` / `push` / `ciflow/*` / `workflow_dispatch` | 决定跑的是 PR 代码、main 还是指定工作流 |
| workflow 与 job | job 全名、运行器标签（runner label）、Docker 镜像 | 区分平台与矩阵，不把 CUDA 失败当 CPU 失败 |
| step | setup / build / codegen / test / lint / upload | 先定位阶段，再看错误 |
| 测试选择 | suite、`-k`、`--shard i N`、`--pytest-xdist-workers` | 判断是否漏跑或只跑了一个分片 |
| 环境 | Python、编译器、CUDA/ROCm、是否 debug/ASAN | 复现命令必须匹配这些条件 |
| 日志/Artifact | 失败测试节点 ID（nodeid）、退出码、完整 log、`.xml/.json` | 支持别人复核，而不是“我这边也红了” |

读日志的顺序遵循“最早错误”原则：build 阶段先看第一个 `error:`，因为后面很多 C++ 报错是头文件或生成物缺失的级联结果；test 阶段先看第一个失败的 nodeid 与其完整 traceback，再看最后的 summary。中间大段 skip 和编译输出通常不是根因。

### 21.3.2 第二步：分清 workflow 类型与标签

`CONTRIBUTING.md:510` 把 Testing 入口集中列出，`CONTRIBUTING.md:532` 说明 Python 单元测试的前置依赖，`CONTRIBUTING.md:550` 给出全量入口 `python test/run_test.py`。但 CI 并不是每次都跑全量：

- `.github/scripts/README.md:10-12` 区分三类主干工作流：`pull.yml` 跑 PR 与 main；`trunk.yml` 在 trunk 上验证更昂贵的配置；`periodic.yml` 定时跑主干子集。
- `.github/scripts/README.md:43-44` 说明 `ciflow/trunk` 可以触发 trunk-only job；重新落地因非默认 workflow 失败的 PR 时会用到它。
- `.github/scripts/generate_ci_workflows.py:20-26` 维护 `ciflow/*` 标签集合；`.github/scripts/generate_ci_workflows.py:99` 生成的 workflow 头会写 `# @generated DO NOT EDIT MANUALLY`。
- `CONTRIBUTING.md:638-652` 定义 `[no-ci]`：它必须作为 PR 标题**前缀**，在运行开始时检查；已启动的 CI 不会被取消。移除前缀后要推新 commit，或者重跑失败 workflow（检查会读取当前标题）。
- `.github/workflows/_check-ci.yml:28-31` 实现这个检查；`.github/workflows/_runner-determinator.yml:106-107` 也有同样的早期门禁。
- `CONTRIBUTING.md:661-670` 限制 PR stack 规模：每个 PR 的每次 push 都会跑 CI，大 stack 会消耗共享资源。
- `.github/scripts/filter_test_configs.py:540-558` 把 `keep-going`、`ci-no-td` 等标签或 PR body 标记转成 job 输出。

因此，“PR 上少了某个 job”不一定是 bug：可能是 `test-config/*` 过滤、`ciflow/trunk` 没加，或 PR 只跑了默认 matrix。反过来，加上昂贵标签前要找维护者确认这项覆盖是否值得进入阻塞集。

### 21.3.3 第三步：理解 `run_test.py` 的测试选择与分片

`test/run_test.py:1958-1971` 暴露 `--shard` 与 `--pytest-xdist-workers`：

- `--shard 2 3` 把已选测试分成 3 份并运行第 2 份；`test/run_test.py:2420-2433` 的 `get_sharding_opts` 校验两个正整数且 `which_shard <= num_shards`。
- `--pytest-xdist-workers N` 运行非串行（serial）测试时最多使用 N 个 pytest-xdist worker；`test/run_test.py:2445-2458` 明确：xdist 接管测试级并发时，测试文件在 shard 内按顺序运行，`must_serial` 变成恒真，避免两种并行维度相乘。
- `test/run_test.py:2436-2460` 的 `do_sharding` 把选中测试、文件/类级耗时估计传给 `calculate_shards`；`tools/testing/test_selections.py:223-315` 按耗时估计把 serial 与 parallel 测试分开装载。
- `tools/testing/test_selections.py:277-280` 的估算公式是 `serial_time + parallel_time / NUM_PROCS_FOR_SHARDING_CALC`，所以 shard 的 `est_seconds` 不是“所有测试耗时之和”。
- `test/run_test.py:2060-2072` 的 `must_serial` 会因 distributed 前缀、自定义 handler、并行阻止列表（blocklist）、`NUM_PROCS == 1` 等条件强制串行。

CI 的真实调用在 `.ci/pytorch/test.sh:553-566`：`test_python_shard` 检查 `NUM_TEST_SHARDS`，再调用：

```bash
time python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests $EXCLUDE_CLAUSE $INCLUDE_CLAUSE --shard "$1" "$NUM_TEST_SHARDS" --verbose $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
```

这说明两件事：第一，CI 的默认 Python shard **排除了 distributed 与 quantization 测试**，它们由别的 job/命令承担；第二，本地只跑 `pytest test/test_foo.py` 不能替代 shard 级验证，因为 suite 选择、serial 规则、耗时装载和重试都在编排器（orchestrator）里。

此外，`test/run_test.py:1867-1871` 的 `-k` 传给 pytest，`test/run_test.py:1887-1914` 的 `--include`/`--exclude` 按 suite 名选择，`test/run_test.py:1998-2001` 的 `--dry-run` 只列出测试。读失败日志时，先用这些参数还原“它选了什么”，再谈测试本身。

### 21.3.4 第四步：把 lint 当成契约检查，不当作格式插件

`CONTRIBUTING.md:1627` 说明所有 lint 都经过 `lintrunner`；推荐通过 `spin` 调用：

- `.spin/cmds.py:430-466` 的 `spin lint` 对全量文件跑 fast linters，对变更文件跑 slow linters；显式 `--all-files` 时 slow linters 也覆盖全树。
- `.spin/cmds.py:481-495` 的 `spin quicklint`/`spin quickfix` 只处理变更文件，`quickfix` 会应用自动修复。
- `.spin/cmds.py:505-508` 的 `spin regenerate-github-workflows` 调生成脚本；`CONTRIBUTING.md:528` 也列出这个入口。
- `.github/scripts/lintrunner.sh:38-50` 在 CI 中先重建生成文件、强制暂存 `.pyi`，再用 `spin lint` 跑 lintrunner；失败提示用 `lintrunner -m origin/main` 复现，并提醒先 `lintrunner init`。
- `.github/workflows/lint.yml:39-112` 把 clang、pyrefly、noclang 分成不同 job；`.github/workflows/_lint.yml:35` 先执行 `lintrunner init`。

`.lintrunner.toml` 里的 linter 不只是风格检查。下面这些代码代表不同契约：

| 配置 | 约束 | 维护者为什么关注 |
|---|---|---|
| `.lintrunner.toml:2` FLAKE8 | Python 语法/静态风格 | 低层语法与可疑模式 |
| `.lintrunner.toml:48` CLANGFORMAT | C++/CUDA 格式 | diff 可读性、跨平台一致性 |
| `.lintrunner.toml:121` PYREFLY | Python 类型检查 | 公共签名与类型契约 |
| `.lintrunner.toml:427` NATIVEFUNCTIONS | `native_functions.yaml` 格式/一致性 | 直接影响 torchgen 与算子 schema |
| `.lintrunner.toml:441` GHA | GitHub workflow 配置 | CI 行为本身也会被 lint |
| `.lintrunner.toml:1106` CODEOWNERS_GENERATED | 生成物同步检查 | `OWNERSHIP.yaml` 改动必须同步生成文件 |
| `.lintrunner.toml:1727` RUFF | Python lint/Pyproject | 新规则与代码质量门禁 |

所以 `NATIVEFUNCTIONS` 或 `CODEOWNERS_GENERATED` 红灯不能当成“格式化一下”：前者可能意味着 YAML 模式（schema）/算子声明不一致，后者意味着你改了 ownership 输入却没有重新生成。生成文件也不能手改；`.github/scripts/generate_ci_workflows.py:99` 已写明 “DO NOT EDIT MANUALLY”，应按生成入口重建并提交生成结果。

### 21.3.5 第五步：把构建/codegen 失败与测试失败分开

构建链在 `CMakeLists.txt:24-28` 被总结为：CMake 驱动 `torchgen` 生成 ATen headers/sources，`tools/setup_helpers/generate_code.py` 生成 autograd 与 Python bindings，随后才是编译、链接与打包。具体锚点：

- `cmake/Codegen.cmake:243-254` 调用 `${Python_EXECUTABLE} -m torchgen.gen`，输入 `aten/src/ATen/native/native_functions.yaml` 与模板。
- `cmake/Codegen.cmake:273-285` 为 `headers`、`sources`、`declarations_yaml` 三类输出分别生成命令。
- `cmake/Codegen.cmake:288-293` 在配置阶段执行 `--dry-run` 做引导（bootstrap）。
- `torchgen/gen.py:262` 是 `parse_native_yaml` 入口；`torchgen/gen.py:2886` 是生成器 CLI 的 `main()`。
- `tools/setup_helpers/generate_code.py:23-45` 定义 autograd/pybindings 生成和输出目录。

构建失败的诊断顺序是：

1. 先确认失败在 configure、codegen、compile、link 还是 package；
2. codegen 失败优先看 YAML 解析/schema 错误和生成器参数，而不是后面的 C++ 报错；
3. compile/link 失败先看第一个 `error:` 与缺失头文件/符号；
4. 检查是否需要重建（改 `.py` 与改 C++/`.pyi` 的重建边界见 Ch 03）；
5. 不要在 diff 里提交 `build/`、生成代码或缓存文件；先确认生成物由源码和生成器一致产生。

本机没有 `/data/pytorch/build`，也没有完整工具链来编 2.17 C++，所以“重建后测试通过”在本章标 `guided`：给出命令、源码依据和预期检查项，不把 wheel 2.16 的 Python 行为冒充 2.17 构建结果。

### 21.3.6 日志、报告与 Artifact：先找 nodeid，再找上下文

`test/run_test.py` 有两套报告路径：

- `test/run_test.py:605-611`：在 pytorch/pytorch CI 中默认写 `test/torchci-reports`，供 upload-test-artifacts 上传；
- `test/run_test.py:750-756` 与 `test/run_test.py:1586-1613`：开启 `--pipe-logs` 时把每个测试的输出落到 `test/test-reports`，失败或发生过重跑时打印完整 log，成功且无重跑时只打印摘要与 artifact 路径；
- `tools/testing/upload_artifacts.py:65-75` 把 `.xml`/`.csv`、`.log`、`.json` 分别打包并上传到 `gha-artifacts`；
- `tools/testing/upload_artifacts.py:110-120`：有失败时上传，或每 20 分钟上传一次。

读 Artifact 时按这个顺序：

1. 在 job 日志里找到 `test_label`（如 `test_ops 3/8`）和失败 nodeid；
2. 打开完整 `.log`，看第一处失败断言、异常类型、输入 shape/dtype/device、是否在 rerun 后才失败；
3. 打开对应 `.xml`/`.json` 确认失败/跳过/重跑计数，不要只凭终端最后一行；
4. 对照 `.github/workflows/_check-ci.yml` 与 job 环境变量，确认不是 `[no-ci]` 门禁、缺失依赖或 runner 被撤销；
5. 记录退出码与是否出现 SIGKILL/timeout/磁盘满等资源信号。

### 21.3.7 失败分类表：先把问题放进正确的桶

| 分类 | 典型信号 | 需要的证据 | 推荐动作 |
|---|---|---|---|
| PR 相关 | 新测试/相邻测试失败、lint/codegen 不一致、失败 nodeid 与 diff 相关 | 旧代码/新代码对照、失败断言、可复现命令 | 修代码或测试；补负例；不要重跑掩盖 |
| main 上游已知 | 同一 job 在 main 或 HUD 上已红，PR 未触碰相关路径 | main 的 commit/job 链接、相同 stack/报错 | 在 PR 里说明并引用；等待上游修复，避免把 infra 责任推给作者 |
| flaky/race | 重跑变绿、不同 worker/shard 结果不同、偶发超时 | 多次运行计数、失败与通过日志、隔离/时序证据 | 定位共享状态/时序；用 flakefinder 证明；必要时带 issue disable |
| 硬件/后端 | 只在 CUDA/ROCm/XPU/MPS/NCCL 失败，CPU 正常 | 设备、驱动、后端、job matrix | 标 `guided`；缩小到设备型测试；不要用 CPU 结论替代 |
| 资源 | OOM、磁盘满、编译 worker 过多、超时被杀 | 内存/磁盘/CPU 限制、timeout、runner 日志 | 降低并发、拆 shard、限制 worker；区分逻辑超时 |
| 环境/工具 | 缺 `expecttest`、缺 `lintrunner`、编译器/镜像不匹配 | 实际报错与版本、依赖清单 | 修环境或按 entrypoint 运行；不要把导入失败当测试失败 |

`CONTRIBUTING.md:1650-1660` 的 CI failure tips 明确要求先看日志，并可在 HUD 确认是否上游已失败；`CONTRIBUTING.md:1662-1665` 说明硬件/环境问题通常需要对应环境或 CI wiki 的调试能力。不要把“HUD 绿了”或“我重跑绿了”当成根因分析。

### 21.3.8 flaky、race 与重试：绿一次不代表修好

PyTorch 的测试入口内建了重试，因此日志里的“通过”可能已经经过多次尝试：

- `test/run_test.py:128-131` 定义 `NUM_PYTEST_RERUNS`（默认 2）与 `NUM_PROCESS_RETRIES`（默认 2）；
- `test/run_test.py:760-765` 只有在非 `--subprocess`、非 C++、非 xdist、非 rerun-disabled 模式才启用进程级重试；
- `test/run_test.py:1116-1129` 把失败分成“failed consistently”和“failed then succeeded”；
- `test/run_test.py:1616-1638` 对 distributed 测试关闭 rerun（`--reruns=0`），对 `rerun_disabled_tests` 使用 flakefinder（默认 50 次，ASAN 15 次）；
- `tools/stats/upload_stats_lib.py:33-35` 说明正常 CI 中一次失败通常先重试 3 次，再重跑测试文件 2 次，统计判断阈值是 `3 * 3`。

所以，看到“重跑绿了”时至少要写清：**重跑了几次、是否换了 shard/worker、失败是否同一 nodeid、是否有日志中的 RERUNS 段、是否有并发或端口/临时文件争用**。竞态条件（race condition）的证据通常来自时间顺序、共享资源或并发度变化；只贴一次通过结果不足以让 reviewer 接受。

### 21.3.9 rerun、`[no-ci]` 与 CI 预算礼仪

- 读日志后再 rerun；第一次 rerun 可以用于验证“已知 infra 抖动”，但要有失败 job 与原因；连续 rerun 而不提供新证据会消耗共享资源。
- 已知上游失败时，引用 `main` 的失败 commit/job 或 HUD 链接；需要作者处理的只在失败可归因到 PR 时提出。
- 作者迭代期间可以用 `[no-ci]` 前缀暂停 PR CI；它不是合并绕过：`CONTRIBUTING.md:638-652` 说明移除前缀后要推新 commit 或重跑，且分支 CI 不受影响。
- `keep-going` 标签用于让测试继续跑完以收集全部失败（`test/run_test.py:2573-2576`），但会增加 job 时长；只在需要全量失败地图时使用。
- `ci-no-td` 可关闭测试选择（TD）以排查被跳过的测试；`ciflow/trunk` 会引入更昂贵配置。`CONTRIBUTING.md:618-636` 还提醒：用 `tools/testing/explicit_ci_jobs.py` 裁剪 workflow 会产生低信号的大提交，不推荐在普通 PR 中这样做。
- 新 job/新 shard 的预算不是“多跑总没坏处”。`.github/workflows/REVIEW.md:3-7` 要求新 job 先证明可靠性和延迟，更适合放 `periodic.yml` 的覆盖不要放进每个 commit；`docs/source/community/viable_strict.md:15-23` 给出失败率与 P50 延迟阈值。

### 21.3.10 何时 revert，何时 postmortem

如果红灯已经在 `main` 上造成广泛阻塞，维护者优先恢复绿色：回退到已知可靠 commit 或 revert 引入变更，同时保留失败 job、日志、Artifact 和最小复现。`CONTRIBUTING.md:679` 要求批准且 CI 绿后再合并；`CONTRIBUTING.md:681-683` 说明 `@pytorchbot revert` 与 stack 的行为，merge 也会等待相关 checks。Revert 不是失败，它是控制爆炸半径的工具；postmortem 要回答：

- 哪个 commit/job 首先变红，为什么此前测试没有捕获；
- 是代码、测试、生成物、环境还是预算问题；
- 需要补什么回归测试、监控、runner 隔离或 shard 调整；
- 何时能重新落地，以及谁负责删除临时 disable/skip。

## 21.4 真实源码锚点与命令输出

下列命令和输出均在 2026-12-30 的本机环境执行；只在 `/data/Learning-with-Claude` 或只读 `/data/pytorch` 运行，未修改源码树。

### 21.4.1 锚点表

| 锚点 | 内容 | 用途 |
|---|---|---|
| `CONTRIBUTING.md:510` | Testing 表 | 列测试入口 |
| `CONTRIBUTING.md:532` | Python Unit Testing | 依赖与 `run_test.py` 约定 |
| `CONTRIBUTING.md:550` | `python test/run_test.py` | CI orchestrator 的文档入口 |
| `CONTRIBUTING.md:1627` | Linting before committing | `spin`/`lintrunner` 入口 |
| `CONTRIBUTING.md:1650` | CI failure tips | 先读日志、查 HUD 上游失败 |
| `CONTRIBUTING.md:1668` | Which commit is used in CI | PR head 与 merge workflow 的差异 |
| `CONTRIBUTING.md:638` | Skip CI while iterating | `[no-ci]` 语义 |
| `test/run_test.py:1958` | `--shard` | 测试分片参数 |
| `test/run_test.py:1966` | `--pytest-xdist-workers` | 测试级并发参数 |
| `test/run_test.py:2420` | `get_sharding_opts` | shard 参数校验 |
| `test/run_test.py:2436` | `do_sharding` | shard 调度入口 |
| `.ci/pytorch/test.sh:553` | `test_python_shard` | CI shard 真正执行的命令 |
| `.lintrunner.toml:2` | `FLAKE8` | Python lint 配置 |
| `.lintrunner.toml:48` | `CLANGFORMAT` | C++/CUDA 格式配置 |
| `.lintrunner.toml:427` | `NATIVEFUNCTIONS` | YAML/算子 schema lint |
| `.lintrunner.toml:1106` | `CODEOWNERS_GENERATED` | ownership 生成物同步 |
| `.lintrunner.toml:1727` | `RUFF` | Python lint 配置 |
| `torch/testing/_internal/common_utils.py:4216` | `TestCase` | 测试基类 |
| `torch/testing/_internal/common_utils.py:1767` | `run_tests` | 测试运行入口 |
| `torch/testing/_internal/common_device_type.py:1385` | `instantiate_device_type_tests` | 设备测试展开 |
| `tools/testing/test_selections.py:223` | `calculate_shards` | 耗时加权分片 |
| `tools/testing/upload_artifacts.py:65` | `.xml`/`.csv` 打包 | Artifact 路径 |
| `tools/stats/upload_stats_lib.py:33` | flaky 重试统计 | 解释“重跑绿” |
| `.github/workflows/REVIEW.md:3` | job 放置与预算 | 新 job 的 review 标准 |
| `docs/source/community/viable_strict.md:15` | 可靠性阈值 | CI 预算的公开指标 |

### 21.4.2 输出一：测试框架探测脚本

```bash
python3 ml/pytorch_maintainer/code/08_probe_test_infrastructure.py
```

实测输出：

```text
source: /data/pytorch
TestCase                         torch/testing/_internal/common_utils.py:4216 (ClassDef)
run_tests                        torch/testing/_internal/common_utils.py:1767 (FunctionDef)
instantiate_device_type_tests    torch/testing/_internal/common_device_type.py:1385 (FunctionDef)
OpInfo                           torch/testing/_internal/opinfo/core.py:659 (ClassDef)
test/REVIEW.md: True
note: runtime venv lacks expecttest; importing common_utils fails, so read before running.
expecttest: missing -> ModuleNotFoundError
```

这组输出说明：源码里的 `TestCase`/`run_tests`/设备展开函数都能被 AST 定位；但运行环境缺少 `expecttest`，所以“能读源码”不等于“能直接执行测试”。

### 21.4.3 输出二：`run_test.py --help` 的真实失败

```bash
.scratch/pytorch-env/bin/python /data/pytorch/test/run_test.py --help
```

实测输出：

```text
Traceback (most recent call last):
  File "/data/pytorch/test/run_test.py", line 32, in <module>
    from torch.testing._internal.common_utils import (
    ...<14 lines>...
    )
  File "/data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/testing/_internal/common_utils.py", line 60, in <module>
    import expecttest
ModuleNotFoundError: No module named 'expecttest'
```

它在到达 `parse_args()` 之前就导入 `test/run_test.py:32` 的 `common_utils`，而后者顶层 `import expecttest` 失败。这是环境/依赖故障，不是 argparse 或分片逻辑报错。`requirements.txt:8` 已声明 `expecttest>=0.3.0`，完整运行命令按 `guided` 处理。

### 21.4.4 输出三：本机 lint 工具与 pytest

```bash
command -v lintrunner || echo 'lintrunner: not installed'
command -v spin || echo 'spin: not installed'
.scratch/pytorch-env/bin/python -m pytest --version
```

实测输出：

```text
lintrunner: not installed
spin: not installed
pytest 9.2.0
```

因此本章不能伪造 `spin lint` 或 `lintrunner` 的运行结果；只能依据 `.lintrunner.toml`、`.spin/cmds.py` 与 CI 脚本给出 `guided` 命令与预期。`pytest` 本身可用，但跑 PyTorch 测试文件还会受 `expecttest`、源码构建产物与测试依赖约束。

### 21.4.5 输出四：用真实 `calculate_shards` 观察分片

以下脚本直接导入 `/data/pytorch` 的 `calculate_shards`，用合成耗时演示“串行测试独占、并行测试按 worker 估算”；它不运行 PyTorch 测试，也不写仓库文件：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/pytorch-env/bin/python - <<'PY'
import sys
sys.path.insert(0, '/data/pytorch')
from tools.testing.test_selections import calculate_shards
from tools.testing.test_run import TestRun

tests = [TestRun(name) for name in ('test_a', 'test_b', 'test_c', 'test_d')]
times = {'test_a': 100.0, 'test_b': 90.0, 'test_c': 60.0, 'test_d': 30.0}
shards = calculate_shards(
    num_shards=2,
    tests=tests,
    test_file_times=times,
    test_class_times={},
    must_serial=lambda name: name == 'test_a',
    sort_by_time=True,
)
for index, (estimated, items) in enumerate(shards, 1):
    print(f'shard {index}: est_seconds={estimated:.1f} tests={[str(item) for item in items]}')
PY
```

实测输出：

```text
shard 1: est_seconds=100.0 tests=['test_a 1/1']
shard 2: est_seconds=90.0 tests=['test_b 1/1', 'test_c 1/1', 'test_d 1/1']
```

读法：`test_a` 在 `must_serial` 下独占一个 shard；另外三个并行测试被放到另一个 shard，`est_seconds=90.0` 来自并行估算，不是 `90+60+30`。合成数据不是实际 CI 耗时；它演示的是源码中的调度规则。

### 21.4.6 输出五：CI shard 入口的真实摘录

```bash
cd /data/pytorch
nl -ba .ci/pytorch/test.sh | sed -n '553,566p'
```

实测输出：

```text
   553	test_python_shard() {
   554	  if [[ -z "$NUM_TEST_SHARDS" ]]; then
   555	    echo "NUM_TEST_SHARDS must be defined to run a Python test shard"
   556	    exit 1
   557	  fi
   558
   559	  # Bare --include flag is not supported and quoting for lint ends up with flag not being interpreted correctly
   560	  # shellcheck disable=SC2086
   561
   562	  # modify LD_LIBRARY_PATH to ensure it has the conda env.
   563	  # This set of tests has been shown to be buggy without it for the split-build
   564	  time python test/run_test.py --exclude-distributed-tests --exclude-quantization-tests $EXCLUDE_CLAUSE $INCLUDE_CLAUSE --shard "$1" "$NUM_TEST_SHARDS" --verbose $PYTHON_TEST_EXTRA_OPTION --upload-artifacts-while-running
   565
   566	  assert_git_not_dirty
```

## 21.5 维护者 review 视角

维护者读 CI 诊断 PR/评论时，按下面的顺序问：

- **归因**：失败 job 是 PR 的、main 上游的、基础设施的，还是硬件/资源的？有没有引用具体 commit/job/Artifact？
- **可复现**：作者给出的本地命令是否与 CI 入口一致？是否记录了 `--include`、`-k`、`--shard`、worker 数和环境？
- **失败点**：是目标断言/异常，还是导入、超时、OOM、runner 被抢占？不要把环境失败写成代码失败。
- **flaky 证据**：重跑次数、失败 nodeid、是否并发相关、是否有日志中的 RERUNS 段；禁止用一次通过关闭问题。
- **覆盖变化**：是否删测试、扩大 skip、改 `hw_classification`、把测试移出 shard？如果是，是否有等价覆盖和 issue？
- **lint/codegen**：是否改生成物而没有改源头？`NATIVEFUNCTIONS`、`CODEOWNERS_GENERATED` 是否通过？是否需要 `spin regenerate-*`？
- **CI 预算**：新增 job/shard 是否通过 `.github/workflows/REVIEW.md` 的可靠性、延迟与 cadence 检查？是否该放 `periodic.yml`？
- **合并安全**：是否在 CI 未绿时要求 merge？是否有临时 `[no-ci]`、disable 或 revert 计划？

好的 CI 处理记录通常只有几行，但每行都能被复核：失败 job、失败 nodeid、第一次失败时间、重现命令、分类、下一步与负责人。

## 21.6 踩雷集锦

1. **只读最后一行**：`Process completed with exit code 1` 是结果，不是原因；先找最早的 `error:` 或失败 nodeid。
2. **把 PR head 和 merge commit 混为一谈**：workflow 文件可能来自合并结果，代码/测试仍来自 PR；先看 job 的 ref/event。
3. **看到重跑绿就关闭**：日志可能已经重试 2 次或 3 次；没有重跑计数和并发条件，无法证明 flaky 已消失。
4. **把分片问题当测试本身**：`--shard i N`、`--exclude-*`、`--include` 与 xdist 会改变覆盖面；本地全量 pytest 不是 CI 的等价复现。
5. **手改生成文件**：`.github/workflows/generated-*` 与 ownership 输出应由生成器重建；手改会被 lint 或后续生成覆盖。
6. **把 lint 失败全部归为格式问题**：`NATIVEFUNCTIONS`、`CODEOWNERS_GENERATED`、`PYREFLY` 可能暴露 schema、生成物或类型契约错误。
7. **为了变绿删除断言或扩大 skip**：没有替代覆盖的 skip/disable 会把回归留给用户；临时 disable 要有 owner 与移除 issue。
8. **把 CUDA/ROCm/分布式失败等同逻辑 bug**：无硬件时只能用 Gloo、Meta/Fake 或静态分析缩小范围，其余标 `guided`。
9. **滥用 `[no-ci]`**：它只能作为标题前缀暂停运行，不能作为合并凭据；移除前缀后需要新 commit 或重跑。
10. **只看 job 名称不看 shard**：同名 job 的 shard 1/8 与 8/8 可能跑不同测试；完整 nodeid 才是定位单位。

## 动手练习

1. 用 `test/run_test.py` 的源码选项表设计三条本地命令：只跑 `test_nn`；只跑 `test_nn` 的一个类并限制到 2 个 xdist worker；只列出 `test_ops` 会被分到哪个 shard。标出哪些命令在本机因缺 `expecttest` 只能 `guided`。
2. 用 `calculate_shards` 的合成实验改成 4 个 shard，把 `test_a` 的串行时长改为 30 秒，记录 `est_seconds` 与测试分布变化，并解释为什么某个 shard 更满。
3. 读 `.lintrunner.toml` 中 FLAKE8、NATIVEFUNCTIONS、CODEOWNERS_GENERATED、RUFF 的输入模式，写一段“为什么改 `OWNERSHIP.yaml` 后不能手改 CODEOWNERS”的 review 评论。
4. 选一个近期真实 PR 的失败日志（只读 GitHub），按 21.3.7 的六类分类，写出归因证据、一个本地/CI 复现命令和一个 rerun 或修复建议；没有证据的部分标 `guided`。

## 本章重点整理

- CI 诊断的第一目标是**归因**，不是立刻改代码；区分 PR 相关、main 上游、flaky、硬件、资源和环境问题。
- `CONTRIBUTING.md:1668` 的 PR head/merge workflow 差异，决定了为什么 workflow 文件可能与本地分支不同。
- `test/run_test.py` 是 CI orchestrator：`--shard`、`--pytest-xdist-workers`、`--include`/`--exclude`、`-k` 与耗时加权分片共同决定覆盖率。
- `.ci/pytorch/test.sh:553-566` 的 `test_python_shard` 会排除 distributed/quantization；只跑本地 pytest 不能替代 CI shard。
- lintrunner/spin 覆盖格式、类型、算子 YAML、生成物与 CI 配置；生成文件必须通过生成入口更新。
- 重试会把“失败后通过”包装成绿色；评估 flaky 必须看重试计数、并发条件、nodeid 与日志。
- CI 是共享预算：`viable_strict` 与 `.github/workflows/REVIEW.md` 把可靠性、延迟和 cadence 写成可 review 的约束。
- 大面积红灯优先 revert/隔离恢复绿色，再补回归测试与 postmortem；不要靠连续 rerun 掩盖问题。

## 自我检核

- [ ] 能解释 PR CI 中 commit `B` 与 `C` 的关系，以及 workflow 文件为什么特殊。
- [ ] 能从 `.ci/pytorch/test.sh:553-566` 说明 CI Python shard 的真实调用与排除项。
- [ ] 能说出 `calculate_shards` 为什么按耗时与并行进程估算，而不是简单轮流分配。
- [ ] 能用 `lintrunner`/`.lintrunner.toml` 区分格式检查、算子 YAML 检查与生成物同步检查。
- [ ] 能给出 flaky 结论所需的最小证据，并说明为什么一次重跑绿不够。
- [ ] 能针对一次 CI 红灯写出“归因、复现、分类、下一步”的四行记录。
- [ ] 知道本机哪些命令因缺 `expecttest`/`spin`/`lintrunner` 或硬件而必须标 `guided`。

## 延伸阅读

- **[PyTorch CONTRIBUTING.md](/data/pytorch/CONTRIBUTING.md)**：重点读 `Testing`（第 510 行起）、`Linting before committing`（第 1627 行起）、`CI failure tips`（第 1650 行起）与 `Skip CI while iterating`（第 638 行起）。
- **[PyTorch `.github/scripts/README.md`](/data/pytorch/.github/scripts/README.md)**：读 `Workflows`、`Templates`、`ciflow (trunk)`；理解 pull/trunk/periodic 与生成 workflow 的成本层级。
- **[PyTorch `test/run_test.py`](/data/pytorch/test/run_test.py)**：读 `parse_args`、`get_selected_tests`、`get_sharding_opts`、`do_sharding`、`get_pytest_args` 与 `handle_log_file`。
- **[PyTorch `.ci/pytorch/test.sh`](/data/pytorch/.ci/pytorch/test.sh)**：读 `test_python_shard`、`test_python` 及环境变量分支；对照 CI workflow 的 `SHARD_NUMBER`/`NUM_TEST_SHARDS`。
- **[PyTorch `.github/workflows/REVIEW.md`](/data/pytorch/.github/workflows/REVIEW.md)**：读新 job 的可靠性、延迟、覆盖与 cadence 规则。
- **[PyTorch `docs/source/community/viable_strict.md`](/data/pytorch/docs/source/community/viable_strict.md)**：读 blocking set 的失败率与 P50 延迟阈值；理解 CI 预算为什么是公开政策。
- **[PyTorch HUD](https://hud.pytorch.org)**：只读查看 main 的失败与可靠性；不要把 HUD 当成替代日志与 Artifact 的唯一证据。

> 下一章把 CI 红灯中的“兼容性”问题单独拿出来：哪些变化会破坏用户、checkpoint、C++ ABI 或 compiled artifact，怎样用弃用周期和迁移路径把破坏变成可管理的演进。

→ [Ch 22 向后兼容与弃用](./22-backward-compatibility-and-deprecation.md)
