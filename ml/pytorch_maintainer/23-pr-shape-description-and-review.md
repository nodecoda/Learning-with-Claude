# Ch 23 — PR（Pull Request）形状、描述与评审沟通：让维护者快速判断“值得看”

> **目标**：把“写完补丁”整理成一份维护者能在几分钟内判断价值、风险、测试与下一步的 PR：控制标题与范围、正确拆分 stack（依赖栈）/依赖 PR、走完 Draft（草稿）→Ready（就绪）、补齐 linked issue（关联议题）与前置条件、按五段结构写描述、路由 label（标签）/owner（负责人），并用可复核的证据回应 review。
> **环境/基线**：源码树 `/data/pytorch`，`2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，无 GPU，`gloo=True`、`nccl=False`。源码与文档锚点于 2026-12-30 实测；案例形状取自本地只读 Git 提交对象，不是 GitHub 写操作。完整重编、CUDA/ROCm/NCCL、多机与内部 GitHub 行为标 `guided`（需按指引在目标环境验证）。
> **前置**：[Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 20 写一个维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)。本章把流程和测试证据合到一份 PR 里；下一章从 reviewer 侧反向拆解同样的判断。

---

## 23.1 为什么维护者关心

维护者（maintainer）每天面对的不是“代码够不够多”，而是**判断成本**。一个 PR（Pull Request，拉取请求）进来，reviewer（评审者）要先回答：问题真实吗？范围是不是一个契约？有没有旧代码失败的测试？会不会破坏 BC（Backward Compatibility，向后兼容）？AI（Artificial Intelligence，人工智能）参与了什么、人类理解了什么？该找谁看？如果这些信息散落在几段长文、十几个文件和模糊标题里，reviewer 就得自己重建上下文，PR 会在队列里排更久。

PR 形状就是给 reviewer 省时间的契约：

- **问题契约**：linked issue（关联议题）或维护者预批准说明为什么现在改、改到什么程度。
- **代码契约**：标题、文件数、拆分方式让人一眼看出改的是哪一层。
- **验证契约**：测试计划、旧/新结果、CI（Continuous Integration，持续集成）状态、已知限制让人知道证据边界。
- **责任契约**：label（标签）、owner（负责人）、AI 披露和人类责任让人知道谁来判断、谁来维护。

本地 90 天非 merge 提交的形状（2026-12-30 重跑，脚本 `ml/pytorch_maintainer/code/01_probe_repo_stats.py`）：

```text
$ .scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/01_probe_repo_stats.py
source: /data/pytorch
window: last 90 days, non-merge commits
commits: 4840
avg_files: 4.8
median_files: 2.0
median_changed_lines: 68.5
small_files_le_3_lines_le_80: 2266 (46.8%)
one_file_commits: 1210 (25.0%)
```

README 整理时记录的是 4842 个提交、中位 68.0 行；时间窗口滚动后会有一两行差异，但结论稳定：**中位 PR 约 2 个文件、68 行，46.8% 的提交在 3 文件 / 80 行以内**。小是本课程的默认形状，不是 KPI；一个 2 文件却藏住 BC 变化的 PR，比一个 7 文件但把迁移路径、测试和文档都写清楚的 PR 更危险。

## 23.2 直觉图：PR 是“变更合同”，不是代码附件

```text
Issue actionable / 维护者预批准
              │
              ▼
         Draft PR ──描述/测试/代码就绪──► Ready PR
              │                              │
              │                              ├─ triage + labels + reviewer
              │                              ├─ automated review
              │                              ├─ CI + Dr. CI
              │                              └─ human review
              ▼                              │
   ┌──────────────────────────────┐          ▼
   │ Linked issue / Supported by  │      Accepted
   │ BC-breaking? + migration     │          │
   │ Summary（人类写）+ Agent      │          ▼
   │ Test plan（旧失败/新通过）    │   @pytorchbot merge
   └──────────────────────────────┘
```

写 PR 时从问题出发，提交时按 reviewer 的顺序重组信息：

| 阶段 | 作者通常先写 | reviewer 通常先看 | 提交前要补什么 |
|---|---|---|---|
| 问题 | issue/复现 | linked issue、Supported by | 用 `Fixes` / `Part of` 明确关系 |
| 代码 | 核心 diff | 标题、文件数、改动层 | 把无关改动拆出去 |
| 测试 | 新测试 | 旧代码失败证据、矩阵 | 写命令和结果，不只写“已测试” |
| 风险 | 自己知道的边界 | BC、安全、性能、owner | 给出迁移路径、`guided` 项和 reviewer 路由 |

一个可 review 的最小单元可以写成：

```text
1 个问题契约 + 1 个机制修复 + 1 组旧代码失败的测试 + 0 个无关格式化 = 一个 PR
```

## 23.3 主线：从 commit 到可评审 PR

### 23.3.1 标题：模块、动作、对象，一眼能定位

PyTorch 标题通常使用 `[module]` 或 `subsystem: action`，并保留真实子系统名。最近提交的形态：

```text
$ git -C /data/pytorch log --format='%h %s' -n 8
fd9446a5b80 [Testcase Refactoring] 1. Add instantiate_device_type_tests to generalize device types. 2. Add proper hw_classification attribute to test classes. (#193076)
9892f07dca3 [OpenReg] Add minimal implementation for inductor integration in openreg (#185486)
425411918c6 [Inductor] Fix remaining free-symbol tracking gaps for Sort, Scan, bucketize (#210209)
ecfe3b2df65 [Testcase Refactoring] Migrate test_fsdp_uneven.py to instantiate_device_type_tests (#192216)
d2903b8fed4 [Testcase Refactoring] 1. Add instantiate_device_type_tests to generalize device types. 2. Add proper hw_classification attribute to test classes. (#193146)
8ec4aa6ac05 [inductor][cpu] Wrap neg and abs of the integer minimum like eager (#198601)
a75b850758b [fx] Make Node.is_impure cheaper (#210705)
22d06c95881 [aot_autograd] Read the donated_buffer config last in the backward (#210681)
```

好标题至少回答“哪里、做了什么、对象是什么”：

- `[c10d] Keep TCPStore barrier counters out of the user key space`
- `[dynamo] Use PyNumber_AsSsize_t in sequence repeat`
- `[inductor][cpu] Wrap neg and abs of the integer minimum like eager`
- `torch.load: reject weights_only=True for the legacy format`

避免 `fix bug`、`update code`、只写 `#123456`，或把三个不相关修复塞进一个 `and` 长句。标题不必完美复述实现，但应让 reviewer 能在 10 秒内把它路由到模块。`[no-ci]` 可用于迭代期跳过 CI，但 runner 仍会检查合并前必须有 CI（`CONTRIBUTING.md:640`、`CONTRIBUTING.md:645`）；`ghstack` 的初始标题来自 commit subject，`ghstack -u` 会用新的 subject 覆盖标题（`CONTRIBUTING.md:654`）。

### 23.3.2 范围与拆分：一个 PR 一个契约

先问三个问题：这个改动能否独立解释、独立测试、独立回滚？如果答案是“不能”，它可能是依赖栈中的一层；如果答案是“能”，就应拆成独立 PR。

| 场景 | 推荐做法 | 不要这样做 |
|---|---|---|
| 两个互不依赖的 bug | 两个 PR，各自有测试和 linked issue | 一个 PR 里写“顺便修了另一个问题” |
| 基础重构 + 后续行为修复 | 先合基础层，再开依赖 PR；行为测试放在依赖 PR | 把重构和行为修复放在同一个 diff，让 reviewer 猜哪一行改变了语义 |
| 测试类重构 | 单文件/单职责拆法；遵循 `test/REVIEW.md:10` 的 Scenario 1 | 在功能 PR 里顺手迁移无关测试类 |
| 行为修复同时改了测试文件 | 按 `test/REVIEW.md:29` 的 Scenario 2 检查文件是否在 allowlist | 用“测试重构”名义掩盖行为变化 |
| 需要 stack 的大任务 | 每层可编译、可测试、可独立 review | 把 stack 当作“把大 diff 切碎”的借口 |

stack（依赖栈）/ghstack（GitHub stack 工具）的硬约束：

- stack 必须少于 10 个 PR；每次 push 每个 PR 都会跑 CI（`CONTRIBUTING.md:661`、`CONTRIBUTING.md:663`）。先合栈底，再往上加；不需要 CI 的层用 `[no-ci]`（`CONTRIBUTING.md:665`）。
- `ghstack` 中从栈底数第 10 个或更深的 PR，automated review 会请求修改，CI 也可能失败，除非带 `ciflow/trunk`（`CONTRIBUTING.md:668`）。
- GitHub-native stack 上执行 `@pytorchbot merge` 会合入该 PR 及其下方所有 open PR；`@pytorchbot revert` 也会回滚已落地的上方 PR（`CONTRIBUTING.md:681`）。本地 `git log` 中有的 PR 落地后 GitHub 显示 `CLOSED` 而非 `MERGED`，原因正是 bot 以 push 到 `main` 的方式落地（`CONTRIBUTING.md:687`）。
- 只要 stack 还没全部落地，不要用 `gh stack` 做 rebase/submit/sync；它会按 GitHub 的 merged 状态误判已落地分支（`CONTRIBUTING.md:689`）。用 plain git 或 bot 的 rebase 命令。

依赖关系也要写清楚：`Fixes #NNNNN` 表示这个 PR 解决该 issue；`Part of #NNNNN` 表示只完成一部分，issue 仍需后续 PR；`Supported by @handle` 表示维护者在开 PR 前已同意方向（`.github/PULL_REQUEST_TEMPLATE.md:16`、`.github/PULL_REQUEST_TEMPLATE.md:18`）。不要把 `Part of` 写成 `Fixes`，也不要把“相关 issue”当成预批准。

### 23.3.3 Draft→Ready：状态、前置与关闭条件

PR 模板第一句就是“先开 draft，描述和代码就绪后再标 ready”（`.github/PULL_REQUEST_TEMPLATE.md:1`）。生命周期由 label（标签）驱动（`CONTRIBUTING.md:136`、`CONTRIBUTING.md:166`）：

| 阶段 | 标签/动作 | 谁推动 | 作者要做什么 |
|---|---|---|---|
| Draft | GitHub draft | 作者 | 写描述、跑本机测试、自审 diff |
| Ready | triage bot 或维护者 | bot/维护者 | 满足 pre-conditions，等待 triage |
| Triaged | `triaged` | bot | 等 `in progress` 与 automated review |
| In progress | `in progress` | 作者 | 修 automated review、CI 和评论 |
| Ready for review | `ready for review` | 分配的 reviewer | 处理 human review |
| Accepted | approved review | 作者 | 修完 CI 后执行合并流程 |

`in progress` 与 `ready for review` 由 bot 管理，作者不要手加（`CONTRIBUTING.md:175`）；label 是流程的事实来源（`CONTRIBUTING.md:177`）。进入 `ready for review` 需要同时满足（`CONTRIBUTING.md:179`）：

1. automated review 没有 blocking 项（`CONTRIBUTING.md:181`）；
2. 所有 CI 结束，Dr. CI 把每个失败归类为与本 PR 无关；归到本 PR 的失败必须修（`CONTRIBUTING.md:182`）；
3. maintainer 的每条评论都已用代码修改或解释回复处理；只回复不 push 时，可重新触发 automated review（`CONTRIBUTING.md:183`）。

先处理 automated review，再请人类 reviewer；通过 automated review 不等于一定 land（`CONTRIBUTING.md:189`、`CONTRIBUTING.md:191`）。外部贡献者的 pre-conditions 是三条之一：linked issue 带 `actionable`、作者有写权限、或作者写出预批准维护者（`CONTRIBUTING.md:195`、`CONTRIBUTING.md:196`、`CONTRIBUTING.md:197`）；PR 还必须遵守 AI policy（`CONTRIBUTING.md:199`）。

常见关闭原因包括：没有 `actionable` issue 或预批准、需要设计讨论、违反 AI policy、issue 被标 `won't fix`、使用问题应去论坛、或 PR 过期（`CONTRIBUTING.md:218`、`CONTRIBUTING.md:222`、`CONTRIBUTING.md:224`）。PR 60 天无更新会加 `Stale`，再过 30 天关闭；`high priority` 与 `no-stale` 豁免（`CONTRIBUTING.md:203`）。

### 23.3.4 描述：模板四段 + 测试计划

要忠实于真实模板：`.github/PULL_REQUEST_TEMPLATE.md:16`、`.github/PULL_REQUEST_TEMPLATE.md:24`、`.github/PULL_REQUEST_TEMPLATE.md:28`、`.github/PULL_REQUEST_TEMPLATE.md:33` 明确给出 **Linked issue、BC-breaking、Summary、Agent details** 四段；`Test plan` 不在固定标题里，但 `.github/PULL_REQUEST_TEMPLATE.md:8` 到 `.github/PULL_REQUEST_TEMPLATE.md:11` 要求 lint、测试、文档、性能 benchmark，实际 PR 通常补充 `Test plan`。本章把五段作为可提交描述的最小结构，其中测试计划是工程约定，不冒充模板固定字段。

1. **Linked issue or supporting maintainer**：写 `Fixes #...`、`Part of #...` 或 `Supported by @...`，删掉不适用行（`.github/PULL_REQUEST_TEMPLATE.md:18`）。链接必须指向 `actionable` issue，或写出预批准维护者；只有写权限作者例外（`CONTRIBUTING.md:465`）。
2. **BC-breaking?**：没有就写 `No`；有就写影响与迁移路径（`.github/PULL_REQUEST_TEMPLATE.md:24`）。不要用“可能有一点影响”替代具体行为、错误类型、默认值和迁移步骤。
3. **Summary (human written only)**：用人类语言写一到两句核心变化，设计讨论指向 issue；不要堆叠营销词或过长 AI 文本（`.github/PULL_REQUEST_TEMPLATE.md:28`）。#210436 的 `Summary (human written only)` 仍是模板 TODO，这就是 reviewer 会追问的缺口：Agent details 不能替代人类总结。
4. **Agent details**：如果用了 AI，写清代理参与范围、人类读了什么、验证了什么（`.github/PULL_REQUEST_TEMPLATE.md:33`）。AI policy 要求披露并围栏，且必须有人类评论解释相关性（`AI_POLICY.md:5`、`AI_POLICY.md:8`）；不要贴 raw/轻审文本回复（`AI_POLICY.md:14`）；提交前必须自己读代码（`AI_POLICY.md:20`）；人类对贡献负责，不接受完全自主 agent（`AI_POLICY.md:29`、`AI_POLICY.md:30`、`AI_POLICY.md:31`）。
5. **Test plan**：给出可直接运行的命令、旧代码失败/新代码通过、失败类型、已知限制，以及本机未跑而交给 CI 的 `guided` 项。模板清单要求 lint、测试、文档与性能 benchmark（`.github/PULL_REQUEST_TEMPLATE.md:8`、`.github/PULL_REQUEST_TEMPLATE.md:9`、`.github/PULL_REQUEST_TEMPLATE.md:10`、`.github/PULL_REQUEST_TEMPLATE.md:11`）。

标题、label（标签）与 owner（负责人）是描述外的路由信息：

- `OWNERSHIP.yaml` 是 `CODEOWNERS` 的唯一事实来源；改后运行生成器或 `spin fixlint`，否则生成检查失败（`OWNERSHIP.yaml:1`）。
- `ownership` 条目按 label 组记录 path/owner；`owners` 为 `[]` 表示尚未记录 owner，不是“无人负责”（`OWNERSHIP.yaml:6`、`OWNERSHIP.yaml:10`）。带 handle 的 path 是 active CODEOWNERS 规则（`OWNERSHIP.yaml:12`）。
- `label_parents` 把标签组织成树，例如 `module: dynamo` 和 `module: inductor` 都归到 `oncall: pt2`，`module: c10d` 归到 `oncall: distributed`（`OWNERSHIP.yaml:17`、`OWNERSHIP.yaml:25`、`OWNERSHIP.yaml:26`、`OWNERSHIP.yaml:27`、`OWNERSHIP.yaml:124`）。
- 特殊路径还要看 `.github/merge_rules.yaml`：例如 ONNX exporter 规则列出 `patterns`、`approved_by` 与 `mandatory_checks_name`（`.github/merge_rules.yaml:1`、`.github/merge_rules.yaml:29`、`.github/merge_rules.yaml:36`）。这些是审批/检查路由，不是普通 label 装饰。
- PR triage bot 会向 `OWNERSHIP.yaml` 中记录的 codepath owner 请求 review；语义 reviewer 目前只对少数模块自动分配（`CONTRIBUTING.md:216`）。你知道合适 reviewer 时可以补到 Reviewers 列表（`CONTRIBUTING.md:675`），但不要随机 ping 一串人。
- GreenLight（自动审批机器人）只适用于 `.github/merge_rules.yaml` 中列出的作者，且会跳过 draft、未解决 change request、`Stale`、超大 diff（超过 2000 行或 200 文件）（`CONTRIBUTING.md:704`、`CONTRIBUTING.md:714`）。不要把“自动化可批准”理解为“可以跳过人类责任”。

### 23.3.5 五个真实提交的形状

下表按本地 Git commit 的 `numstat` 与提交信息整理。commit message 可能包含 squash 后的 PR 描述，但不保证与 GitHub 页面逐字一致；数字用于读形状，不用作精确 UI 快照。

```text
$ cd /data/pytorch
$ for c in f71fe07bfbe 3e1482c104d f6136bb8c59 8ec4aa6ac05 4b4cc04096a; do
    git show --numstat --format='COMMIT %h %s' "$c"; done
```

```text
COMMIT f71fe07bfbe Replace dummy-array evaluation-order tricks with fold expressions (#195797)
2 3 aten/src/ATen/core/stack.h
1 2 torch/csrc/autograd/utils/wrap_outputs.h
COMMIT 3e1482c104d [c10d] Keep TCPStore barrier counters out of the user key space (#209426)
12 0 test/distributed/test_store.py
8 13 torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp
COMMIT f6136bb8c59 [dynamo] Use PyNumber_AsSsize_t in sequence repeat (#210436)
47 0 test/dynamo/test_nb_multiply.py
1 1 torch/_dynamo/variables/base.py
2 2 torch/_dynamo/variables/object_protocol.py
COMMIT 8ec4aa6ac05 [inductor][cpu] Wrap neg and abs of the integer minimum like eager (#198601)
12 0 test/inductor/test_cpu_repro.py
13 0 torch/_inductor/codegen/cpp.py
COMMIT 4b4cc04096a torch.load: reject weights_only=True for the legacy format (#204437)
1 1 benchmarks/dynamo/expected_ci_speedup_inductor_torchbench_cpu.csv
4 0 benchmarks/dynamo/torchbench.yaml
6 0 docs/source/notes/serialization.md
3 3 test/quantization/bc/test_backward_compatibility.py
58 15 test/test_serialization.py
17 25 torch/serialization.py
7 1 torch/storage.py
```

| PR / commit | 文件 | 增/删（总计） | 发现关系 | 描述信号 |
|---|---:|---:|---|---|
| #195797 / `f71fe07bfbe` | 2 | +3 / -5（8） | 提交信息未写 `Fixes` | 说明 C++20 fold expression 语义等价；有一句 AI 协助披露 |
| #209426 / `3e1482c104d` | 2 | +20 / -13（33） | `Fixes #208076` | `BC-breaking: No for correct use`；Agent details + 旧失败/新通过表 + 已知限制 |
| #210436 / `f6136bb8c59` | 3 | +50 / -3（53） | `Part of #192126` | `BC-breaking: No`；Summary 仍是 TODO；Agent details 明确 AI 写了代码/测试/文本 |
| #198601 / `8ec4aa6ac05` | 2 | +25 / -0（25） | `Fixes #198555` | 详细 test plan：dtype、simd、旧代码失败与 2.14 CPU 结果 |
| #204437 / `4b4cc04096a` | 7 | +96 / -45（141） | 提交信息未写 `Fixes` | `BC-breaking: Yes` + `weights_only=False` 迁移路径；Agent details + test plan |

读法：

- 5 个提交里 4 个是 2–3 个文件、8–53 行；#204437 是 7 文件 / 141 行，但它同时改了公共行为、测试、文档和 benchmark，**大不是问题，隐藏才是问题**。
- `Part of`（#210436）与 `Fixes`（#209426、#198601）对应不同生命周期；不要把部分实现写成关闭 issue。
- #195797 没有 `Fixes` 行，不能据此推断外部贡献者可以跳过 `actionable`；它可能是写权限作者或已有预批准，规则仍看 `CONTRIBUTING.md:195`、`CONTRIBUTING.md:196`、`CONTRIBUTING.md:197`。
- #195797 的 AI 披露是自然语言句子；#209426 明确写了“我读了 diff 并跑了测试”；#210436 虽然披露了代理写代码/测试/文本，但人类 Summary 缺失，正好说明披露不能替代人类解释。

### 23.3.6 PR 描述：坏例子 vs 好例子

**坏例子（教学构造）**：

```text
Title: fix bug
Fixes #123
BC-breaking?
Summary: This PR improves the implementation and fixes the issue.
         (粘贴一大段未审 AI 分析……)
Test plan: I tested locally.
```

问题：标题无法路由；`BC-breaking?` 空白；Summary 没有说清契约；测试没有旧代码失败证据；AI 文本没有围栏和人类评论；外部贡献者还缺 `actionable` issue/预批准证据。

**好例子（依据 #209426 的提交信息整理成五段模板；这是教学示例，不是该 PR 的 GitHub 原文）**：

```text
Title: [c10d] Keep TCPStore barrier counters out of the user key space

## Linked issue or supporting maintainer
Fixes #208076

## BC-breaking?
No for correct use. A barrier no longer creates, overwrites, or reads a
user store key under its own name; `get`/`check`/`delete_key` no longer
see barrier state. Known limit: a user key deliberately starting with
`"\0barrier\0"` could still collide.

## Summary (human written only)
Barrier arrival counts lived in the user key-value map, so numeric user
values could count as arrivals and non-numeric values could break the
connection. This PR keeps counts in a separate `barrierCounts_` map and
uses a private wait key for waiter registration.

## Agent details (if applicable)
Claude Code helped trace the bug and draft the patch and test. I read
the diff, checked the private wait-key limitation, and ran the tests.

## Test plan
- CPU test: `python -m pytest test/distributed/test_store.py -k test_barrier_does_not_use_user_keys`
- Old code (C++ fix reverted, test kept): 1 failed with `DistStoreError not raised`
- This PR: 1 passed
- Larger store run: 201 passed; 3 unrelated failures due to a local build with `USE_GLOO=0`
- Full rebuild/CUDA/ROCm/NCCL: not run locally (`guided`)
```

这个例子不靠“写得很长”取胜；它让 reviewer 一眼看到问题、行为边界、迁移、代理参与和可复现证据。注意：示例中的 `agent` 细节、命令与结果是对真实提交信息的教学整理，实际 PR 是否合并、是否被 supersede 仍以 GitHub 状态为准。

## 23.4 真实源码/文档锚点与命令输出

| 锚点 | 内容 | 在 PR 形状中的用途 |
|---|---|---|
| `.github/PULL_REQUEST_TEMPLATE.md:1`、`.github/PULL_REQUEST_TEMPLATE.md:7`、`.github/PULL_REQUEST_TEMPLATE.md:16`、`.github/PULL_REQUEST_TEMPLATE.md:24`、`.github/PULL_REQUEST_TEMPLATE.md:28`、`.github/PULL_REQUEST_TEMPLATE.md:33` | draft 提示、提交清单、四段标题 | 描述与提交前检查 |
| `CONTRIBUTING.md:136`、`CONTRIBUTING.md:166`、`CONTRIBUTING.md:179`、`CONTRIBUTING.md:193`、`CONTRIBUTING.md:203`、`CONTRIBUTING.md:218` | PR lifecycle、阶段表、ready 条件、pre-conditions、stale、关闭原因 | 状态机与关闭风险 |
| `CONTRIBUTING.md:465` | 外部贡献者必须有 `actionable` issue 或预批准 | linked issue 的硬规则 |
| `AI_POLICY.md:5`、`AI_POLICY.md:14`、`AI_POLICY.md:20`、`AI_POLICY.md:29` | 披露、禁止 raw AI 回复、提交前读代码、人类责任 | Agent details 与 review 回复 |
| `OWNERSHIP.yaml:1`、`OWNERSHIP.yaml:10`、`OWNERSHIP.yaml:25`、`OWNERSHIP.yaml:124` | 生成规则、owner 状态、label 父树、c10d 父标签 | 路由与 reviewer 选择 |
| `.github/merge_rules.yaml:1`、`.github/merge_rules.yaml:29`、`.github/merge_rules.yaml:36` | ONNX exporter 规则、approvers、mandatory checks | 特殊路径审批示例 |
| `torch/REVIEW.md:3`、`torch/REVIEW.md:20`、`test/REVIEW.md:10`、`test/REVIEW.md:29` | `weights_only` allowlist（允许列表）与测试 PR 场景 | reviewer 会先打开的两份指南 |

### 实验 A：模板、生命周期与 pre-conditions

```bash
cd /data/pytorch
nl -ba .github/PULL_REQUEST_TEMPLATE.md | sed -n '1p;7,11p;16p;18p;24p;28p;33p;35p'
nl -ba CONTRIBUTING.md | sed -n '168,173p;179,183p;193,203p'
```

实测输出（2026-12-30）：

```text
     1	Please open this PR as a draft and mark it ready for review once the description and code are ready to be looked at.
     7	Go through the following checklist
     8	- [ ] Passes lint (`spin fixlint`)
     9	- [ ] Added/updated tests
    10	- [ ] Updated documentation (if applicable)
    11	- [ ] Included benchmark results (for PRs impacting perf)
    16	## Linked issue or supporting maintainer
    18	<!-- Keep the one line that applies and delete the others. Link an issue labeled "actionable", or name the maintainer who agreed to this change beforehand. PRs with neither will be automatically closed, unless the author has write access to the repo. -->
    24	## BC-breaking?
    28	## Summary (human written only)
    33	## Agent details (if applicable)
    35	<!-- You can add here the details from your agent related to this PR. -->

--
   168	| Draft | (GitHub draft) | Author | Mark the PR as ready for review once the description and code are ready to be looked at. |
   169	| Ready | | Triage bot, or a maintainer if the bot fails or the PR has `no automated triage` | PRs that do not meet pre-conditions (detailed below) are closed. Otherwise one reviewer per module or team is assigned and `triaged` is added. |
   170	| Triaged | `triaged` | Bot | The bot adds `in progress`, even if the PR is already approved. This starts the automated review, unless the PR has `no automated review`. |
   171	| In progress | `in progress` | Author | Iterate until the PR meets the `ready for review` criteria below. With the `no automated review` label, this step is skipped. Adding that label also withdraws the automated review's change requests. |
   172	| Ready for review | `ready for review` | Assigned reviewers | An assigned reviewer does the full review. If significant changes are needed, they request changes and the PR goes back to `in progress`, unless it has `no automated review`. Opted-out PRs stay `ready for review` while the author addresses the feedback. |
   173	| Accepted | (approved review) | Author | Fix all CI failures and comment `@pytorchbot merge`. |
   179	**When does my PR become `ready for review`?** The bot replaces `in progress` with `ready for review` once all of the following hold:
   180	
   181	- The automated review ([pr-review skill](.agents/skills/pr-review/SKILL.md)) does not flag anything blocking. You can run the skill locally to check your PR before pushing.
   182	- All CI has finished and Dr. CI classified every failure as unrelated to your PR. Fix the failures it attributes to your PR. Workflows waiting for a maintainer to approve their run do not block this.
   183	- Every comment from a maintainer has been addressed, either with a code change that fixes the specific problem or with a reply explaining why no change is needed. If you reply without pushing, comment `@pytorchbot review` to run the automated review again.
   193	**Pre-conditions**:
   194	
   195	- the PR is linked to an issue labeled `actionable` OR
   196	- the author has write access to the repo OR
   197	- the author names the maintainer who pre-approved the change (see the "Supported by" line of the [PR template](.github/PULL_REQUEST_TEMPLATE.md))
   198	
   199	The PR must follow the [AI policy](AI_POLICY.md).
   200	
   201	**GreenLight**: PRs from authors listed in [`.github/merge_rules.yaml`](.github/merge_rules.yaml) can also be approved directly by [GreenLight](#greenlight).
   202	
   203	**Stale PRs**: PRs without any update for 60 days get the `Stale` label and are closed 30 days later. PRs labeled `high priority` or `no-stale` are exempt.
```

### 实验 B：AI policy、ownership 与特殊 merge rule

```bash
cd /data/pytorch
nl -ba AI_POLICY.md | sed -n '5,7p;14,17p;20,26p;29,32p'
nl -ba OWNERSHIP.yaml | sed -n '6,13p;17,21p;25,27p'
nl -ba .github/merge_rules.yaml | sed -n '1,2p;29,39p'
```

实测输出（节选）：

```text
     5	*AI-generated content in comments, issues, or PRs must be clearly disclosed and
     6	contained*, either under a section heading that labels it as AI-generated (e.g.
     7	the PR template's "Agent details" section) or in a code or quote block.
    14	*Please do not respond to comments+questions by pasting raw or lightly reviewed
    15	AI-generated text.* Other users' comments+questions are requests for your
    16	understanding, reasoning, and judgment. Unreviewed AI output shifts the burden of
    17	verification onto the other party and can make discussions slower, noisier, or
    20	*For pull requests, please carefully read the code before submitting it for
    21	review*, especially if AI tools helped write or rewrite it. Make sure the
    22	implementation is something you understand, that the important ideas are clear,
    25	Before submitting, simplify where possible and make sure the core change is easy
    26	for maintainers to review. If your PR is not ready for review, please use the
    29	All contributions should involve a human who understands and can take
    30	responsibility for the work produced with AI assistance. *We do not accept
    31	contributions created by fully autonomous agents*, and we may close pull requests
    32	that appear to have been generated without meaningful human involvement.

--
     6	# Each entry under `ownership` is a label group: a `name`, its labels, its owners,
     7	# and every path it owns, listed once. The name is a stable identifier that
     8	# doesn't change when a label is renamed; it is the group's most specific label
     9	# followed by its other labels, or the CODEOWNERS section name for paths without
    10	# labels. Ownership status is `owners` alone; `[]` means no owner recorded yet.
    11	# Handles are written without the leading @ and must be user logins, not teams
    12	# or emails. A path with handles is an active CODEOWNERS rule (Auto PR Triage
    13	# requests reviews from those handles); a bare path is a commented rule.
    17	# `label_parents` maps a label to its parent label, so labels form a tree (e.g.
    18	# "module: inductor": "oncall: pt2"); labels not listed are roots. Labels must
    19	# exist on GitHub (tools/linter/adapters/pytorch_labels.json); a child may also be
    20	# a planned label. The generator writes one rule per parent into
    21	# .github/label_to_label.yml, and the label bot uses those rules to add the parent
    25	label_parents:
    26	  "module: dynamo": "oncall: pt2"
    27	  "module: inductor": "oncall: pt2"

--
     1	- name: ONNX exporter
     2	  patterns:
    29	  approved_by:
    30	  - justinchuby
    31	  - liqunfu
    32	  - shubhambhokare1
    33	  - titaiwangms
    34	  - wschin
    35	  - xadupre
    36	  mandatory_checks_name:
    37	  - EasyCLA
    38	  - Lint
    39	  - pull
```

## 23.5 Review 视角：reviewer 前五分钟看什么

reviewer 的第一轮不是逐行读实现，而是判断“这份 PR 是否值得现在进入 human review”：

| 检查 | reviewer 的问题 | 不满足时怎么办 |
|---|---|---|
| 状态/许可 | 是 draft 还是 ready？有没有 `actionable` issue 或 `Supported by`？ | 指向 `.github/PULL_REQUEST_TEMPLATE.md:18` 与 `CONTRIBUTING.md:193` |
| 标题/范围 | 标题能否路由？是否一个契约？文件数是否异常？ | 要求缩范围或拆 stack |
| 描述/BC | BC 是否回答？迁移路径有没有？ | 要求补 `.github/PULL_REQUEST_TEMPLATE.md:24` |
| 测试证据 | 旧代码是否失败？新代码是否通过？哪些是 `guided`？ | 要求补 Test plan 与失败信息 |
| AI 披露 | 是否围栏、是否有人类理解与验证、Summary 是否人写？ | 按 `AI_POLICY.md:5`、`AI_POLICY.md:14` 要求重写 |
| 路由 | 模块 label、owner、特殊 merge rule 是否匹配？ | 按 `OWNERSHIP.yaml:25`、`.github/merge_rules.yaml:1` 找 reviewer |
| 流程 | CI 失败是否相关？是否 stale？ | 按 `CONTRIBUTING.md:181`、`CONTRIBUTING.md:203` 处理 |

author 与 reviewer 的评论分级建议：

| 级别 | 含义 | 示例 | 作者回应 |
|---|---|---|---|
| Blocking | 不解决不能合：正确性、BC、安全、假绿测试、范围错误 | “`torch/serialization.py:1652` 已拒绝 legacy `weights_only=True`，但测试仍在用默认 `weights_only` 加载旧 fixture；这会让测试预期与实际协议不一致。” | 改代码/测试并给出新命令结果，或给出反证；不要只回“同意” |
| Question | 可能有问题，需要说明设计或证据 | “为什么选择在 Dynamo 层补 `PyNumber_AsSsize_t`，而不是在调用点做范围检查？” | 引用源码/CPython 语义/测试，解释层选择 |
| Nit | 可选的命名、注释、格式改进，不阻断 | “这个局部变量名 `n` 能否改成 `count`？” | 可接受，也可说明保留理由；不要伪装成 blocking |

写评论和回应的硬要求：

- 评论要可执行：指出完整 `path:line`、复现命令、期望行为或需要补的测试；避免“看起来不对”“这里不好”这类无法验证的句子。
- 一个评论只放一个核心问题；把“必须修”和“可选建议”分开，避免用 nit 隐藏 blocking。
- 作者回应要带证据：改了哪个提交、跑了什么命令、结果是什么；如果坚持不改，引用契约、源码或先例解释。
- 不要贴未审 AI 文本回复其他评论；其他用户问的是你的理解和判断（`AI_POLICY.md:14`）。如果只回复不 push，按 `CONTRIBUTING.md:183` 触发 automated review。
- 如果 reviewer 认为方向本身需要讨论，回到 linked issue/设计讨论，不要在 PR 里用几十条评论补一个缺失的设计（`CONTRIBUTING.md:191`）。

### 提交前 checklist

- [ ] linked issue 是 `actionable`，或写出 `Supported by` 预批准维护者；没有把 `Part of` 写成 `Fixes`。
- [ ] 标题包含模块、动作、对象；文件数和 diff 只包含一个契约。
- [ ] 已跑本机 lint/测试/docs/benchmark（如适用），并记录命令与结果；无法跑的项标 `guided`。
- [ ] 描述覆盖 Linked issue、BC-breaking、Summary（人类写）、Agent details、Test plan。
- [ ] AI 内容已披露、围栏、有人类解释；没有 raw AI 回复。
- [ ] 旧代码失败、新代码通过；边界/负例/确定性在测试计划中说明。
- [ ] 已核对 label、owner、`OWNERSHIP.yaml` 与 `.github/merge_rules.yaml` 的路由。
- [ ] 已确认 CI 状态、stale 时间与 stack 规模；没有手加 bot 管理的标签。

## 23.6 踩雷集锦

1. **标题写 `fix bug`**：reviewer 无法路由，也不知道影响面；标题应包含子系统、动作和对象。
2. **没有 `actionable` issue 就开 PR**：外部贡献者会被 triage 关闭；先等维护者把 issue 标成 `actionable`，或拿到 `Supported by` 预批准（`CONTRIBUTING.md:195`）。
3. **`Part of` 写成 `Fixes`**：部分实现提前关闭 issue，后续工作失去跟踪；`Part of` 只表示依赖关系。
4. **Summary 留给 TODO**：#210436 的真实提交信息就是反例；Agent details 不能替代人类说明。
5. **把 AI 输出直接贴进描述或 review 回复**：违反披露/围栏/人类评论要求，也会把验证负担推给对方（`AI_POLICY.md:14`）。
6. **只写“测试已通过”**：没有旧代码失败、命令和失败点，reviewer 无法判断测试是否真的锁定不变量。
7. **把重构、行为修复、格式化塞进一个 PR**：diff 越大，越难看清语义变化；按契约拆分或做 stack。
8. **stack 超过 10 个 PR 或反复 push 触发 CI**：浪费共享 CI，还可能触发自动请求修改（`CONTRIBUTING.md:663`、`CONTRIBUTING.md:668`）。
9. **隐藏 BC**：写 `No` 却改变默认值、错误类型、序列化格式或公共符号；应写明影响与迁移路径。
10. **手动加 `in progress`/`ready for review` 或忽略 stale**：这些 label 由 bot 管理（`CONTRIBUTING.md:175`）；60 天无更新会进入 stale 关闭倒计时（`CONTRIBUTING.md:203`）。
11. **PR 等待超过一周只沉默**：可以礼貌 nudge；如果 reviewer 忙碌，补充证据和明确问题，而不是重复 ping 所有人（`CONTRIBUTING.md:675`）。
12. **以为 automated review 通过就能合**：它只是进入 human review 的门槛，reviewer 仍可因方向或设计问题拒绝（`CONTRIBUTING.md:191`）。

## 动手练习

所有练习只写本地文件，不向 GitHub 发评论、不开 issue/PR、不改远端。

1. **形状卡**：从本章五个 commit 中任选一个，运行 `git -C /data/pytorch show --numstat --format='%h %s' <commit>`，写一张“文件数、总行数、linked issue、BC、测试比例、AI 披露”形状卡。说明它是“适合直接合的小修”还是“需要更多上下文的变更”。
2. **五段描述改写**：把 #210436 的提交信息改写成五段模板草稿，补上缺失的 `Summary (human written only)`，并保留 `Part of #192126`、`BC-breaking: No`、三个失败于旧代码的行为与测试命令。明确标注草稿不会提交到 GitHub。
3. **拆分方案**：假设一个 PR 同时做了三件事：改 `torch/_dynamo` 行为、迁移 `test/dynamo` 的一个测试类、格式化两个无关文件。写出拆分方案：哪些独立、哪些是 stack、每层如何测试、为什么不超过 10 个 PR。
4. **review 回复演练**：针对本章“好例子”写三条回复：一条 blocking（缺测试证据）、一条 question（为什么用私有 wait key）、一条 nit（命名）。每条包含完整 `path:line` 或命令、期望动作，以及是否阻塞合并。

验收标准：所有引用均为完整相对路径；不伪造测试输出；能把“作者写作顺序”和“reviewer 阅读顺序”区分开；至少指出一个 `guided` 项。

## 本章重点整理

- PR 形状的目标是降低 reviewer 判断成本，不是追求最小行数；中位约 2 文件 / 68 行、46.8% 的提交在 3 文件 / 80 行内，不代表可以藏 BC 或跳过测试。
- 标题写清子系统、动作、对象；一个 PR 一个契约；依赖 PR 用 `Part of`，完成用 `Fixes`，预批准用 `Supported by`。
- stack 少于 10 个 PR，每层可测试、可 review；`ghstack` 与 GitHub-native stack 的 merge/revert 会联动，部分落地后不要用 `gh stack`。
- Draft→Ready 由 bot/label 驱动；进入 `ready for review` 需要 automated review 无阻塞、CI 完成且 Dr. CI 归类无关、maintainer 评论已处理；通过 automated review 不等于 land。
- 描述按 Linked issue、BC-breaking、Summary（人类写）、Agent details、Test plan 组织；AI 内容要披露、围栏、有人类评论，禁止 raw AI 回复与完全自主 agent。
- `OWNERSHIP.yaml` 与 `.github/merge_rules.yaml` 决定 reviewer 路由和特殊审批/检查；GreenLight 只适用于白名单作者且仍有规模/状态限制。
- review 沟通分 Blocking / Question / Nit；评论要可执行，作者要回证据；stale 60+30 天规则要求及时更新。

## 自我检核

- [ ] 我能解释为什么 PR 形状是维护者的时间工程，而不是格式表演。
- [ ] 我能给一个 PR 写出可直接路由的标题，并判断哪些改动必须拆分。
- [ ] 我能说出 `Fixes`、`Part of`、`Supported by` 的差别与适用条件。
- [ ] 我能画出 Draft→Ready→Accepted 的状态，并列出 ready for review 的三条条件。
- [ ] 我能按五段结构写 PR 描述，并指出模板里没有固定 `Test plan` 标题这一事实。
- [ ] 我能识别未审 AI 文本、缺失人类 Summary、缺旧代码失败证据这三类常见问题。
- [ ] 我能从 `OWNERSHIP.yaml`、`.github/merge_rules.yaml` 找到 reviewer 路由与 mandatory checks。
- [ ] 我能写出三条不同级别的 review 回复，并给出证据或命令。
- [ ] 我知道 60 天 Stale、30 天关闭、stack < 10 与本地/远端写操作边界。

## 延伸阅读

- **[PyTorch `.github/PULL_REQUEST_TEMPLATE.md`](/data/pytorch/.github/PULL_REQUEST_TEMPLATE.md)**：逐字段读 draft 提示、lint/tests/docs/benchmark 清单、linked issue、BC、Summary、Agent details。
- **[PyTorch `CONTRIBUTING.md`](/data/pytorch/CONTRIBUTING.md)**：重点读 PR lifecycle（136 行起）、ready 条件（179 行起）、pre-conditions（193 行起）、stale（203 行起）、stack/merge/GreenLight（661 行起）。
- **[PyTorch `AI_POLICY.md`](/data/pytorch/AI_POLICY.md)**：读披露、围栏、人类评论、提交前读代码、人类责任与禁止完全自主 agent。
- **[PyTorch `OWNERSHIP.yaml`](/data/pytorch/OWNERSHIP.yaml)**：读文件头、`label_parents`、具体模块与路径 owner；对照 `scripts/codeowners/generate_codeowners.py` 理解生成关系。
- **[PyTorch `.github/merge_rules.yaml`](/data/pytorch/.github/merge_rules.yaml)**：看 ONNX exporter 等规则的 patterns/approved_by/mandatory_checks_name。
- **[PyTorch `test/REVIEW.md`](/data/pytorch/test/REVIEW.md)**：读 Scenario 1/2 与 Rule 1–7；写测试 PR 前先判断适用场景。
- **[Final Project：从 issue 到 PR-ready patch](./final-project-issue-to-pr-ready-patch.md)**：把本章的描述、证据和 review 回应放进完整交付包。
- **[Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)**：从 review 视角回到选题，理解维护者注意力如何分配。
- **PR #195797 / #209426 / #210436 / #198601 / #204437**：在 GitHub 只读查看真实讨论、check 与代谢记录，对照本章的 commit 形状表。

→ [Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)
