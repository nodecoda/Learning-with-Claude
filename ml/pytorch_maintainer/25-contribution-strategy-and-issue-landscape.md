# Ch 25 — 选题策略与 issue 地景：把注意力花在维护者愿意看的地方

> **目标**：把“我想给 PyTorch 做贡献”变成一套可执行的选题方法：会读 issue 信号、判断维护者成本、估算自己的验证成本，并能在 90 天里做出 3–5 个相互关联、可被记住的 PR。
>
> **环境/基线**：本地源码树 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；GitHub 只读快照来自 2026-12-23 的 90 天窗口与 2026-12-30 的实时 `gh search` 输出。所有 `gh` 操作只读，不评论、不建 issue、不改远端状态。
>
> **前置**：[Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)。

---

## 25.1 为什么维护者关心你“选了什么”

维护者每天面对的不是“没有 PR”，而是**注意力不够用**。一个 PR 进来，维护者要花时间判断：

1. 这个行为真的错了吗？有没有 issue、有没有共识、是不是 by design？
2. 这个补丁放在正确的层了吗？会不会只修了一个后端，留下另外五个后端？
3. 测试能不能证明旧代码失败、新代码通过？会不会增加 flaky CI 或硬件矩阵成本？
4. 这个改动会不会破坏 BC、序列化格式、ABI、编译器契约或下游项目？
5. 谁来长期维护？如果三个月后回归，谁看得懂？

所以，**选题不是“找一个没人做的任务”，而是“找一个维护者愿意支付 review 成本、你也能支付验证成本的问题”**。这两笔成本加起来，才是 PR 的真实价格。

我们先看本地可复现的 90 天提交形状（`code/01_probe_repo_stats.py` 的真实输出）：

```text
$ .scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/01_probe_repo_stats.py
source: /data/pytorch
window: last 90 days, non-merge commits
commits: 4842
avg_files: 4.8
median_files: 2.0
median_changed_lines: 68.0
small_files_le_3_lines_le_80: 2267 (46.8%)
one_file_commits: 1210 (25.0%)
top_subject_prefixes:
  dynamo                   463
  inductor                 359
  ROCm                     290
  Testcase Refactoring     231
  MPS                      191
  Inductor                 145
  CI                       100
  Test                     90
  CPP FakeTensor           89
  c10d                     80
  xpu                      74
  CUDA                     72
```

这组数字说明两件事：

- **中位 PR 很小**：2 个文件、68 行；46.8% 的提交落在 3 个文件 / 80 行以内。日常吞吐靠小补丁，不靠“重构半个仓库”。
- **热区是 Dynamo / Inductor / ROCm / MPS / CI / c10d**。热区意味着需求多、reviewer 多，也意味着竞争和上下文噪音大；冷区不等于机会，可能只是没人用或硬件门槛高。

GitHub 侧 2026-12-23 的 90 天只读快照（来自作者当时的 GraphQL 抓取，不是本机可离线复现的实验）补充了另一面：

| 指标 | 数值 | 维护者含义 |
|---|---:|---|
| 新建 issue | 3,225 | 需求池很大，重复与噪音也多 |
| 已落地 PR | 3,565 | 吞吐不低，但同期新建 PR 约 9,200，关闭率很高 |
| 90 天内 open issue | 2,061 | 大多数问题不会立刻被修 |
| issue 评论中位数 | 1 | 多数 issue 没有形成社区讨论，别把“热度”当共识 |
| `DISABLED test` 类 issue | 358（11.1%） | CI/测试自动化制造了大量“看起来像 bug”的 issue |
| 小 PR 中位落地时间（Distributed） | 5.6 天（小 PR 4.3 天） | 有明确复现、有测试空间的子系统更快 |
| 小 PR 中位落地时间（Dynamo / Inductor） | 约 5.9 / 5.7 天 | 流量大、影响大，但 reviewer 更谨慎 |
| 纯 performance PR 中位落地时间 | 47.1 天 | benchmark、噪声、回归责任让 review 很重 |

> 口径提醒：PyTorch 大量使用 ghstack，PR 落地后 GitHub API 的 `mergedAt` 常为空、state 仍是 `CLOSED`，但 bot 会打 `Merged` 标签；因此“落地”要用 `label:Merged` + `closedAt` 统计。`authorAssociation` 也不等于“第一次贡献者”。这些数字只适合判断量级和方向，不适合当精确承诺。

## 25.2 先建立直觉：一个 issue 的四道过滤器

```text
                 ┌─────────────────────────────┐
                 │  候选 issue / PR 方向        │
                 └──────────────┬──────────────┘
                                ▼
                 ① 真实性：能复现吗？预期行为有共识吗？
                    ├─ 不能复现 / by design → 停
                    └─ 能复现 + actionable → 继续
                                ▼
                 ② 可验证性：能在本机 CPU / 小规模测试吗？
                    ├─ 需要 H100 / 多机 / 内部构建 → 先评估成本
                    └─ CPU/Gloo/小图可测 → 继续
                                ▼
                 ③ 维护成本：改动落在哪一层？谁拥有？要碰 BC 吗？
                    ├─ 跨 5 个后端 / 改公共 API / 改默认行为 → 先 RFC
                    └─ 1 个不变量 + 1 个回归测试 → 继续
                                ▼
                 ④ 你的优势：你比其他人多什么？
                    ├─ 读过该子系统源码 / 有硬件 / 有工具 → 优先
                    └─ 只是“看起来简单” → 往往不是好起点
```

四道过滤器里，**第一道最容易浪费时间**。很多新手看到标题里写着 “Fix crash” 就动手，结果复现时发现：

- 旧版本已经修了，或 nightly 已修；
- 行为是文档写明的 by design；
- issue 没有 `actionable`，维护者还没同意要改；
- 根因不在报错的那一行，而在一个跨后端语义问题；
- 已经有人在另一个 PR 里处理，只是 issue 没链接。

维护者不会因为“你写了代码”就接受一个方向错误；**方向错了，代码越完整越难拒绝**。

## 25.3 看清 issue 的真实信号

### 25.3.1 标签与状态

先把 issue 上的标签当成状态机，而不是装饰：

| 标签 | 读法 | 对你的动作 |
|---|---|---|
| `actionable` | 维护者认为问题成立、值得做 | 可以作为 PR 前置条件；仍需确认没有 assignee/重复 PR |
| `triaged` | 已被分诊到模块 | 说明路由清楚，优先看 |
| `module: correctness (silent)` | 静默错误，优先级通常高 | 需要精确的 expected/actual 与数值证据 |
| `module: deadlock` / `module: hang` | 并发/死锁 | 需要可重复的多进程最小复现，review 成本高 |
| `oncall: pt2` / `oncall: distributed` | 进入对应 oncall 队列 | reviewer 路由明确，但响应时间受 oncall 影响 |
| `needs design` / `needs triage` | 方向未定 | 不要直接发 PR；先在 issue 讨论 |
| `high priority` | 维护者优先处理 | 竞争可能更激烈，先搜 linked PR |
| `Stale` | 60 天无更新 | 除非你确实推进，否则不要接 |
| `no-stale` | 不会被 stale bot 关闭 | 长期项目，不等于适合新人 |

`CONTRIBUTING.md` 的 workflow 明确：外部作者的 PR 必须链接 `actionable` issue，或有 write access，或由 maintainer 预批准（PR 模板的 `Supported by`）；没有这些前置条件的 PR 会被自动关闭。不要用“我先写，写完再找 issue”倒推，这在 PyTorch 会直接撞流程。

### 25.3.2 一个真实可读的候选池

2026-12-30 的只读查询（只读，不交互）：

```text
$ gh search issues --repo pytorch/pytorch --state open --label actionable --limit 5 \
    --json number,title,createdAt,labels \
    --jq '.[] | "#\(.number) \(.createdAt) [\(.labels | map(.name) | join(", "))] \(.title)"'

#211729 2026-12-29T13:35:20Z [high priority, triage review, oncall: distributed, actionable, module: correctness (silent), module: dtensor, bot-triaged, oncall: distributed parallelisms] DTensor linspace and logspace return wrong values for a Shard placement with an integer dtype
#211720 2026-12-29T10:45:20Z [module: activation checkpointing, triaged, has workaround, actionable, oncall: pt2, module: inductor, bot-triaged, inductor: triton autotuner] [Inductor] Runtime autotuning runs its scratch ops through active dispatch modes; under selective activation checkpointing a kernel first tuned in the recompute raises "not found in storage"
#211592 2026-12-28T20:15:16Z [triaged, actionable, module: correctness (silent), oncall: pt2, module: dynamic shapes, module: inductor, module: guards, oncall: cpu inductor, bot-triaged] CppPrinter emits unparenthesized bitwise ops inside C++ comparisons, causing silent wrong results in Inductor CPU codegen and C++ shape guards
#211551 2026-12-28T14:16:50Z [oncall: distributed, triaged, module: deadlock, actionable, module: viewing and reshaping, module: dtensor, module: empty tensor, bot-triaged, oncall: distributed parallelisms] DTensor `_view_ops.view_groups` mishandles zero-sized dimensions, causing infinite recursion/hang or bogus view groups
#211547 2026-12-28T14:15:01Z [oncall: distributed, triaged, actionable, module: fsdp, bot-triaged, oncall: distributed parallelisms] FSDP `_replace_with_full_state_dict_type` lacks `try`/`finally`, leaking mutated state-dict config on exception
```

这五个 issue 很适合当作“如何读信号”的练习，不是让你立刻去抢：

- `#211729` / `#211551` 都在 DTensor，但一个偏数值正确性，一个偏 shape/view 与死锁；后者复现/验证成本更高。
- `#211592` 在 Inductor CPU codegen 与 C++ shape guards，标签明确指向 `CppPrinter`；如果你读过 `torch/_inductor/codegen/cpp.py`，这是可定位的方向。
- `#211720` 涉及 autotune、dispatch mode、activation checkpointing；上下文复杂，适合有 PT2 经验的贡献者。
- `#211547` 是 FSDP state_dict 异常路径，看起来像小修复，但要检查测试是否覆盖异常路径与配置恢复。

读 issue 时，优先看 **linked PR、comments、复现脚本、版本、硬件、模块标签**，再看标题。标题只告诉你症状，不告诉你契约。

### 25.3.3 用本地历史给方向“定价”

GitHub 标签之外，本地 `git log` 能告诉你某个方向的真实吞吐：

```text
$ cd /data/pytorch
$ git log --since=90.days --oneline --grep='\[c10d\]' | wc -l
86
$ git log --since=90.days --oneline --grep='\[dynamo\]' | wc -l
493
$ git log --since=90.days --oneline --grep='\[inductor\]' | wc -l
428
```

同样的 90 天，Dynamo/Inductor 的提交量远高于 c10d。提交多不代表容易，但说明：

- 该子系统的测试和开发节奏活跃，reviewer 熟悉上下文；
- 社区已有大量先例可以模仿（测试形状、PR 描述、断言写法）；
- 也可能意味着“你想到的修复”已经有人在路上，必须搜索重复 PR。

再看最近 c10d 的真实提交：

```text
$ git log --since=90.days --oneline --grep='\[c10d\]' | head -8
3e1482c104d [c10d] Keep TCPStore barrier counters out of the user key space (#209426)
168f14d20e0 [c10d][nccl2] Run NCCLConfig tests on ROCm (#209923)
08416ef1b41 [c10d][nccl2] Allow ncclSetEncryption on ROCm with RCCL >= 2.32.3 (#209749)
5e19ddce2f3 [c10d][test] Stop waiting on blocked ranks after a MultiProcContinuousTest rank fails (AI-assisted) (#208985)
3d300d5dbc9 [c10d] Serialize nccl2 communicator abort with memory registration (#208902)
3ec1ce69825 [c10d][test] Poll dead lock MultiProcContinuousTest workers quickly and surface root-cause rank errors (#208507)
72b9a816b90 [c10d] Register default-pool segments with nccl2 communicators only on request (#208215)
05d8232b602 [c10d] Fix rank range and return description in get_rank docstring (#207870)
```

这些 commit 的主题前缀、文件范围、测试位置，就是你写 PR 时的“先例库”。维护者看 PR 时会本能地问：“这和已有做法一致吗？”你先在历史里找到一致的形状，review 成本会下降。

## 25.4 方向矩阵：先选“适合你”的，不选“看起来热”的

把 2026-12-23 快照和本地提交结合起来，可以得到一个粗略的方向矩阵。它不是推荐榜，而是**成本/收益地图**：

| 方向 | 热度 | 典型验证门槛 | 外部作者友好度 | 适合作为起点吗 |
|---|---|---|---|---|
| Distributed / c10d / FSDP / DTensor | 高 | 多进程、Gloo/NCCL、死锁复现 | 中高；CPU Gloo 可跑一部分 | 适合有系统经验、能做多进程最小复现的人 |
| Profiler / Kineto | 中 | C++/CUDA、trace 解析 | 高；PR 少、review 集中 | 适合有性能分析/C++ 背景的人 |
| CI / torchci / releng | 中高 | YAML/Python、CI 逻辑 | 高；但大型重构周期长 | 适合先做小工具/测试稳定性修复 |
| Dynamo / Inductor | 极高 | 图捕获、codegen、数值/性能 | 中高；竞争大 | 适合读过编译器/IR、能写精确回归测试的人 |
| Docs / 类型标注 / 错误信息 | 中 | 低；但需准确 | 高 | 适合第一单建立流程熟悉度 |
| CUDA / ROCm / MPS / XPU | 高 | 特定硬件 | 取决于是否有卡 | 有硬件再选；没有硬件不要假装能验证 |
| Quantization / Performance | 中 | 数值/benchmark 噪声大 | 中低；revert/慢 review | 不建议作为第一站 |
| Export / ONNX / AOTI | 中 | 模型导出、后端一致性 | 中；backlog 长 | 适合有具体模型/导出经验的人 |

选择时问自己三个问题：

1. **我能在本机跑出失败吗？** 如果不能，先写最小复现，而不是先写补丁。
2. **我能验证修复在所有相关路径上成立吗？** 例如：CPU 修了，Meta/FakeTensor/编译路径是否也要处理？
3. **如果 reviewer 问“为什么不改另一层”，我能用源码回答吗？** 不能回答，说明还没定位到正确层次。

## 25.5 候选评估卡：把直觉变成可比较的分数

给每个候选 issue 打 1–5 分，不要追求精确，追求可比：

| 维度 | 1 分 | 3 分 | 5 分 |
|---|---|---|---|
| 可复现 | 依赖内部环境/硬件 | 需要搭环境但可复现 | 本机 10 行内稳定复现 |
| 方向共识 | 无 issue/争议大 | 有 issue，未标 actionable | `actionable` + maintainer 讨论清楚 |
| 影响面 | 全局行为/多后端 | 单子系统多路径 | 单函数/单后端 + 明确测试 |
| 验证成本 | 多机/性能噪声 | 多进程/需编译 | 单测 + 现有测试模板 |
| 源码熟悉度 | 没读过 | 读过入口 | 能画出调用链 |
| 维护成本 | 新抽象/新依赖 | 改接口 | 修不变量 + 回归测试 |
| 你的优势 | 无 | 有相关经验 | 有硬件/工具/领域知识 |

分数不是门槛，而是**诚实暴露风险**。如果“可复现”=1，先别碰；“验证成本”=1，准备更长的周期；“维护成本”=1，先发 issue 讨论/RFC。

一个实用规则：**第一单尽量满足 6 项 ≥3、且没有 ≤1 的硬伤**；如果你已经连续做过 3 个同域 PR，可以放宽到“有明确维护者支持 + 你愿意投入”。不要用“我想练手”解释一个维护者看不懂的改动。

## 25.6 怎样读一个 issue 才不浪费时间

### 25.6.1 三分钟预检

```text
1. 标题 + 版本 + 硬件 + 复现脚本：
   是否包含最小代码、expected/actual、完整 traceback？
2. 标签：
   是否 actionable / triaged？是否有 needs design / won't fix？
3. 评论：
   是否已有 maintainer 结论？是否有人认领？是否链接了 PR？
4. 代码：
   git log -S '<symbol>' -- <path> 看最近是否有人改过；
   gh search prs --repo pytorch/pytorch "<keywords>" 看重复。
5. 测试：
   现有测试在哪个文件？有没有类似 device-generic / OpInfo / CPU repro 模板？
```

真实的预检经常得到“不值得做”的结论：

- **重复**：同一个 bug 已经在另一个 issue 或 PR 中被修；
- **by design**：文档或 maintainer 明确说这是预期行为；
- **版本已修**：nightly 已修，只是旧 stable 受影响；
- **信息不足**：复现依赖私有模型，无法最小化；
- **方向未定**：需要先讨论 API/语义，不适合直接 PR。

这时最正确的动作是**在 issue 里补充可复现信息或指出重复**（人类审核后、按 AI 政策披露），而不是硬写一个补丁。

### 25.6.2 用本地历史做“先例检索”

```bash
cd /data/pytorch

# 找某个符号的改动历史
git log -S 'pysequence_repeat' --oneline -- torch/_dynamo/variables/object_protocol.py

# 找某个模块最近的小修
git log --since=90.days --oneline --grep='\[dynamo\]' -- test/dynamo | head -20

# 找某个文件的测试先例
git log -L 1808,1860:torch/_dynamo/variables/object_protocol.py --oneline | head -40
```

注意：`git log -L` 的输出可能很长，先看 commit title 和日期，不要一次翻完整历史。你要找的是**同一类问题的先例**：怎么修、怎么测、有没有 BC 说明、review 关注了什么。

### 25.6.3 用 `gh` 做只读检索

```bash
# 只读：搜索 open PR，避免重复
gh search prs --repo pytorch/pytorch --state open "TCPStore barrier"
gh search prs --repo pytorch/pytorch --state merged "PyNumber_AsSsize_t"
gh pr view 210436 --repo pytorch/pytorch \
  --json number,title,state,labels,comments,reviews
```

你会看到：很多看似“没人做”的 issue，其实在 PR 里以另一种标题出现；很多“新 bug”其实是某次重构的回归。**先搜再写**不是浪费，它直接决定你的 PR 是否会被当作重复关闭。

## 25.7 把“小”做对：第一单的形状

维护者最喜欢的形状通常是这样：

```text
1 个行为变化
+ 1 个旧代码失败、新代码通过的回归测试
+ 必要的文档/类型标注（如果有）
+ 不混入无关格式化/重构
+ PR body 写清 issue、复现、根因、测试命令、BC 影响
```

经验阈值（不是硬规则）：**1–3 个文件、≤100 行 diff、1 个不变量**。为什么不是“越小越好”？因为太小可能没有意义（例如只改错别字）；为什么不是“大而全”？因为 review 成本随 diff 和分支路径超线性增长。

一个可复用的 PR 模板：

```markdown
Fixes #<issue>

## What changes
- <一句话说行为变化>

## Why
- <根因：哪个不变量被破坏；为什么现在修>

## Tests
- `<command>`: `<pass/fail counts>`
- <新测试在旧代码上如何失败：贴关键断言/错误>

## BC / compatibility
- No / <影响与迁移路径>

## AI assistance
- <按 AI_POLICY.md 披露；人类已阅读并验证>
```

这份模板不是套话，它是把 reviewer 的问题提前回答。尤其“**新测试在旧代码上如何失败**”，比“我加了测试”有说服力得多。

## 25.8 连续性：为什么 3–5 个同域 PR 比 10 个散点更强

维护者的记忆是局部的：他记住“那个在 c10d store 上连续修了三个边界问题的人”，比记住“提交过十个随机 docs 修复的人”更容易。连续性带来：

- **上下文复用**：你熟悉该子系统的测试、构建、reviewer、常见坑；
- **信任积累**：第一次修小 bug，第二次补测试，第三次做小接口改进；
- **更低 review 成本**：reviewer 不用每次重新解释架构；
- **更强的作品集**：面试或协作时，你能讲清一条完整问题链，而不是十个碎片。

一个 90 天路线可以是：

1. **第 1–2 周**：选 1 个方向，读入口与测试；做 1 个 docs/错误信息/测试稳定性小 PR，熟悉流程。
2. **第 3–6 周**：在该方向做 2 个 `actionable` 小修复，每个都有旧代码失败测试；积累 reviewer 反馈。
3. **第 7–10 周**：做 1 个测试/诊断/CI 改进，证明你理解维护成本。
4. **第 11–13 周**：挑 1 个略大的问题（或 RFC/设计讨论），把前面积累的上下文用起来。

不要一开始就挑战“重构 FSDP2”“替换调度器”“加新后端”。这类 PR 需要设计共识、benchmark、跨团队 review，适合作为长期目标，不适合作为第一单。

## 25.9 从 issue 到 PR 的决策树

```text
issue 可复现？
├─ 否 → 补最小复现 / 问清版本与硬件 / 先别写补丁
└─ 是
   ├─ 是否 actionable / maintainer 同意？
   │  ├─ 否 → 在 issue 讨论，等维护者确认；不要先发 PR
   │  └─ 是
   │     ├─ 是否有人认领 / 有 linked PR？
   │     │  ├─ 是 → 协作或换题
   │     │  └─ 否
   │     │     ├─ 能否用 CPU/小规模测试验证？
   │     │     │  ├─ 否 → 评估硬件成本，先写 repro/guided 计划
   │     │     │  └─ 是 → 写失败测试 → 修最小根因 → 跑面 → PR
```

注意最后一步的顺序：**先写失败测试，再改实现**。这不是仪式，而是保证你修的是问题而不是症状。

## 25.10 Review 视角：维护者如何判断“值不值得看”

站在 reviewer 角度，一个 PR 的“可 review 性”通常由四件事决定：

1. **问题是否真实**：有 issue、有复现、有 expected/actual；
2. **改动是否在正确层**：不是在上层打补丁绕过底层不变量；
3. **证据是否足够**：测试、日志、benchmark、BC 说明；
4. **作者是否可协作**：能回答“为什么”、愿意拆小、不会把 review 变成辩论。

如果你的 PR 让 reviewer 需要自己复现、自己找根因、自己猜测试覆盖，它就会被推迟。反过来，如果你把“reviewer 需要的信息”提前放进 PR，哪怕代码普通，也更容易被认真看。

## 25.11 踩雷集锦

1. **以为“good first issue”就是好起点**：很多老 good-first issue 已经过时、依赖旧版本、或没有 maintainer 跟进；先看日期、标签、linked PR。
2. **把“actionable”当成“我可以直接改”**：actionable 只说明方向成立，不代表没有 assignee、没有设计讨论、没有跨后端要求；先搜 PR 和评论。
3. **先写代码再找 issue**：PyTorch 的外部 PR 流程要求 issue 前置；方向不对会被自动关闭，代码越完整越浪费。
4. **只修 CPU，忘了其他 dispatch key**：PyTorch 的算子语义跨 CPU/CUDA/Meta/Fake/Composite/BackendSelect；只修一条路径可能制造不一致。
5. **拿性能 PR 当第一单**：性能改动需要 benchmark、噪声控制、回归责任；没有稳定基线和硬件，review 成本极高。
6. **把 AI 生成的长文当 PR 描述**：`AI_POLICY.md` 要求披露、人类理解、简洁；raw/lightly-reviewed AI 文本会直接损害信任。
7. **追热点但不做连续性**：今天 docs、明天 CUDA、后天序列化，每个都停在“改了一行”，维护者很难形成信任。
8. **忽略测试矩阵成本**：新增一个需要 GPU/多机的测试，可能让 PR 在 CI 上排很久；优先想清楚能否 CPU/Gloo 覆盖，剩余标 guided 并说明。

## 25.12 一个可执行的选题工作坊

拿你手边的 3 个候选 issue，做下面这张表：

| 候选 | 复现（1–5） | 共识（1–5） | 影响面（1–5） | 验证成本（1–5） | 源码熟悉度（1–5） | 维护成本（1–5） | 总分 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| #____ |  |  |  |  |  |  |  |  |
| #____ |  |  |  |  |  |  |  |  |
| #____ |  |  |  |  |  |  |  |  |

规则：

- 任何一项 ≤1，先不写代码，先解决这个风险；
- 分数最高的不一定立刻做，先问“我能在 2 小时内写出旧代码失败的测试吗？”；
- 如果 3 个候选分数都低，换方向，不要硬凑。

## 动手练习

1. 用上面的 `gh search issues` 命令（只读）找 5 个 `actionable` issue，记录它们的模块标签、创建时间、是否有 assignee/linked PR。
2. 选其中 1 个，写出 10 行以内的最小复现；如果复现不了，写出缺什么（硬件、私有模型、版本、依赖）。
3. 用 `git log -S` 或 `gh search prs` 查这个 issue 是否已有先例/重复；把证据写进候选表。
4. 给自己排一个 90 天路线：1 个 docs/测试小 PR + 2 个同域修复 + 1 个测试/CI 改进。不要写“有空就做”，写具体周次和验收标准。

## 本章重点整理

- 选题是**注意力经济学**：维护者的 review 成本 + 你的验证成本，共同决定 PR 的真实价格。
- 90 天本地提交中位是 2 文件 / 68 行，46.8% 的提交 ≤3 文件 / 80 行；小而有证据的补丁是主流通量。
- PyTorch 的外部 PR 需要 `actionable` issue 或维护者预批准；先讨论、先复现、先搜重。
- 第一单优先选：可复现、方向有共识、CPU/小规模可验证、1 个不变量、现有测试模板可复用。
- 连续性比散点更有价值：3–5 个同域 PR 能积累上下文、reviewer 信任和可讲述的作品集。
- 不要把“热”当“适合”；性能、量化、XPU、大重构通常不适合作为第一站。

## 自我检核

- [ ] 能解释为什么 PyTorch 的中位 PR 很小，以及这对选题意味着什么
- [ ] 能说出 `actionable`、`triaged`、`Stale`、`oncall:*` 各自代表的状态
- [ ] 能用 `gh search` + `git log -S` 判断一个 issue 是否重复/已有先例
- [ ] 能给出至少 3 个“应该放弃这个 issue”的理由
- [ ] 能写出一个 90 天、可验收的同域贡献路线
- [ ] 知道自己没有硬件时，哪些方向仍能做、哪些必须标 guided

## 延伸阅读

- **[PyTorch CONTRIBUTING.md — Issue and PR Workflow](/data/pytorch/CONTRIBUTING.md)**：读 `Issue lifecycle`（第 91 行起）、`PR lifecycle`（第 136 行起）、`Why was my issue or PR closed?`（第 218 行起）；这是选题和前置条件的权威来源。
- **[PyTorch OWNERSHIP.yaml](/data/pytorch/OWNERSHIP.yaml)**：读文件头与 `label_parents`、`ownership` 结构；用来判断某个路径的模块标签和 reviewer 路由。
- **[PyTorch AI_POLICY.md](/data/pytorch/AI_POLICY.md)**：读全文；理解为什么“AI 生成内容必须披露、人类必须理解、完全自主 agent 不被接受”。
- **[PyTorch `test/REVIEW.md`](/data/pytorch/test/REVIEW.md)**：读 `When the rules apply` 与 `Rule 1–7`；选题时就要预估测试分类与 CI 成本。
- **[PyTorch dev-discuss](https://dev-discuss.pytorch.org/)**：搜索 “triage”、“oncall”、“roadmap”；看维护者如何公开讨论优先级，而不是只从 issue 标题猜。
- **[PyTorch GitHub PR 列表（只读）](https://github.com/pytorch/pytorch/pulls)**：用 `gh search prs` 搜索同模块近期 merged PR，建立你的“先例库”。

> 下一章开始进入真实案例：先看一个 ATen/Inductor 的正确性修复，如何把一个 C++ 有符号溢出的边界问题变成 eager/Inductor 一致、可回归的行为。

→ [Ch 26 案例一：ATen / Inductor 正确性修复](./26-case-study-aten-inductor-correctness.md)
