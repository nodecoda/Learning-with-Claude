# Ch 30 — 前五个 PR 路线图：从一次修复到稳定 ownership

> **目标**：把前 25 章的源码阅读与维护者判断，压缩成一条 90 天可执行的贡献路线：选一条主线、完成 5 个相互关联的 PR、建立可复核的证据习惯，并逐步从“提交者”变成某个小区域的“可信 reviewer”。
>
> **环境/基线**：`/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；90 天提交形状来自 `code/01_probe_repo_stats.py` 的本地实测输出（4,842 个非 merge 提交）；GitHub 只读快照与若干真实 commit 仅用于案例参照，不代表官方统计。
>
> **前置**：[Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)、[Ch 02 Issue/PR 生命周期](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 20 写回归测试](./20-writing-regression-tests-maintainers-trust.md)、[Ch 23 PR 形状与描述](./23-pr-shape-description-and-review.md)。

---

## 30.1 目标不是“五个 merged”，而是“一条可信的能力线”

新手常把 90 天目标写成“合 5 个 PR”。这会诱导三种坏策略：

1. **捡五个互不相关的 typo/文档 PR**：数字好看，但维护者仍不知道你能改哪块源码；
2. **追热点开五个大重构**：每个都缺上下文，最后都停在 draft；
3. **只做 AI 生成的表面修补**：没有复现、没有测试、没有对人类责任的证明。

维护者真正会记住的是另一条线：

```text
一个模块 → 一个可复现问题 → 一个回归测试 → 一个小补丁 → 一次 review 回应
        → 同一模块的第二个问题 → 一次别人 PR 的有效 review
```

所以把目标改成：

- **主线**：选定一个子系统（例如 Inductor CPU codegen、Dynamo 协议、Autograd saved tensor、序列化安全、c10d/TCPStore、测试基础设施）；
- **证据**：每个 PR 至少能证明“旧代码失败/新代码通过”，或证明“无行为变化 + 编译矩阵通过”；
- **连续性**：前 5 个 PR 中至少 3 个落在同一模块，且你读过该模块的 owner、测试入口和至少 3 个历史先例；
- **关系**：至少完成 2 次有实质内容的他人 PR review，让 owner 开始把你当协作者，而不是一次性提交者；
- **可持续**：90 天结束时，你能写出一页“这个区域还有什么问题”的判断，而不是只交作业。

这里的“主线”不一定是最大热区，也不需要一开始就碰 C++。关键是**可验证、可维护、有人愿意 review**。

## 30.2 先选 lane：用维护者成本筛方向

`code/01_probe_repo_stats.py` 的 90 天输出给出了一个现实基线：

```text
commits: 4842
median_files: 2.0
median_changed_lines: 68.0
small_files_le_3_lines_le_80: 2267 (46.8%)
one_file_commits: 1210 (25.0%)
top_subject_prefixes:
  dynamo 463, inductor 359, ROCm 290, Testcase Refactoring 231, MPS 191,
  Inductor 145, CI 100, Test 90, CPP FakeTensor 89, c10d 80
```

这说明两件事：

- **小 PR 是主航道**：中位 2 个文件、68 行；不要用“大重构”当入门证明。
- **热区不等于容易**：dynamo/inductor 流量大、reviewer 严格；ROCm/MPS 需要硬件证据；CI/Testcase Refactoring 有明确审查规则（`test/REVIEW.md:1-58`）。

下面是一张“第一年贡献者”的 lane 选择表。选之前，先问自己：我能否在本机产出真实证据？我能否连续做 3 个同域问题？

| Lane | 适合的起点 | 本机证据 | 常见坑 | 维护者成本 | 建议 |
|---|---|---|---|---|---|
| Inductor CPU codegen | `cpp.py` 的整数/类型/边界语义、CPU repro | CPU 可跑 `test/inductor/test_cpu_repro.py` | 只测单一 dtype / 单 SIMD 长度；忽略 eager 对照 | 中 | 适合第二个 PR；先学 `torch/_inductor/codegen/cpp.py:756-797` |
| Dynamo Python 协议 | `object_protocol.py` / `variables/` 的 Python 语义对齐 | CPU 可跑 `test/dynamo/` | 只修一个协议点，没测 subclass/异常类型 | 中高 | 适合已有 Python 基础；先读 `torch/_dynamo/variables/object_protocol.py:1196` |
| Autograd / hooks | saved tensor、version counter、`autograd.Function`、functorch | CPU 可构造最小张量与 grad 对照 | 把 eager 行为与 compile 行为混在一起；忽略 alias | 中 | 影响面大，建议先做测试/小边界修复 |
| 序列化 / weights_only | allowlist 审查、legacy 格式、checkpoint 错误信息 | CPU 可跑 `test/test_serialization.py` | 扩大攻击面；BC 未写清；只测 happy path | 高 | 必须读 `torch/REVIEW.md:1-26`；第一优先做防御性/测试改动 |
| c10d / TCPStore | key 空间、barrier、store 错误路径 | 本机 gloo 可用；多进程 CPU 测试可跑 | 只测单进程；忽略旧后端/超时语义 | 中高 | 适合有分布式兴趣者；先读 `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:775` |
| 测试基础设施 / Testcase Refactoring | `hw_classification`、`instantiate_device_type_tests`、去重 | CPU 可跑静态测试与 linter | 违反 `test/REVIEW.md` 的“一类一职责”；只做机械迁移 | 中 | 适合建立 reviewer 信任；要证明覆盖不丢 |
| CI / lint / 构建 | `.github`、`tools/linter`、`spin`、`run_test.py` | 部分可本地跑；CI 行为需 guided | 改动权限/缓存/secret 边界；难以本地复现 | 高 | 先做文档/linter 小修，不碰发布流水线 |

### 30.2.1 用四个问题给 lane 打分

给每个候选 lane 打 1–5 分，总分不是越高越好，而是帮你看到短板：

| 问题 | 5 分的样子 | 1 分的样子 |
|---|---|---|
| 我能在本机复现吗？ | 有 CPU 测试/最小脚本，10 分钟内复现 | 必须多机 GPU/NCCL 或内部集群 |
| 我能读懂边界吗？ | 能画出 Python→C++→kernel 的路径 | 只能靠猜或问人 |
| 有清晰先例吗？ | 近 90 天 3+ 个同域 commit | 几乎没人动，或只有大重构 |
| 我能持续做 3 个吗？ | 有多个 related issue / 测试缺口 | 只有一次性 typo |

如果你在三个 lane 上都是“4+”，选**最容易产出真实证据**的那个，而不是最有名的那个。维护者的信任来自可验证的小胜利，不来自“我关注的是大问题”。

## 30.3 90 天节奏：每两周一个可交付物

不要按“每天写多少行”计划；按**可交付物 + gate**计划。下面是一个每周约 8–12 小时的节奏，可按实际时间缩放。

```text
Week 0     选 lane + 读 owner / 测试入口 / 3 个历史先例
Week 1-2   PR 1：issue 复现 / test-only 或小修 + dossier
Week 3-4   PR 2：同域 bug fix + 旧代码失败测试 + PR 描述
Week 5-6   PR 3：错误信息 / 输入校验 / 边界 dtype 或设备一致性
Week 7-8   PR 4：测试基础设施 / 同类问题清理 / 小重构（带不变量证明）
Week 9-10  PR 5：同域 follow-up 或 review 别人 PR 后发现的缺口
Week 11-12 收束：复盘、ownership 路线、下一季 3 个候选
```

每个 gate 的停止条件要写清楚，避免“无限打磨”：

- **PR 1 gate**：issue 能复现；测试在旧代码上失败（或明确说明为什么 test-only）；owner 愿意看；PR 描述含复现/测试/BC/AI 披露。
- **PR 2 gate**：修复落在正确层；有相邻路径检查；CI 目标明确；reviewer 没有未回答的 blocking 问题。
- **PR 3 gate**：至少覆盖一个先前未覆盖的 dtype/错误类型/边界值；没有扩大行为变化范围。
- **PR 4 gate**：不丢测试覆盖；符合 `test/REVIEW.md`；有 linter/静态检查证据；避免顺手加入无关重构。
- **PR 5 gate**：能解释“这个问题为什么之前没被发现”；有可复用的测试/工具/文档；提出下一步但不过度承诺。

如果某个 gate 连续两周过不了，降级目标而不是硬撑：把大修拆成 issue + 复现 + test-only PR；先把证据留下，再等 maintainer 的设计意见。

## 30.4 五个 PR 的形状：从小到大，不是从易到水

下面给五个“形状”，不是固定列表。你可以按自己的 lane 替换题目，但**证据要求不变**。

### PR 1：复现/测试先行（最安全的进入方式）

目标：让一个真实问题变得可复现，或补上缺失的回归测试。

适合的题：

- issue 有复现但测试没有覆盖边界 dtype / 空张量 / 错误类型；
- `DISABLED test` issue 有清晰失败日志，但缺少最小化；
- 现有测试只测 eager，不测 `torch.compile` 或 `autograd` 边界。

交付物：

```text
- 最小复现（命令 + 输出）
- 旧代码失败 / 新代码通过的断言
- 测试放在哪个文件、为什么
- 本机运行命令与结果
- 若测试需要 GPU/多机：明确 guided，并给出 CI 目标
```

维护者视角：test-only PR 不是“低价值”，它降低后续修复的风险。但不要只加“能通过”的测试；要证明它确实能捕获错误。

真实参照：`test/inductor/test_cpu_repro.py:2980` 的 `test_neg_abs_int_min_wraps` 用 `torch.iinfo(dtype).min`、多种 dtype 与 `simd_lengths_to_test()` 覆盖整数最小值的 eager/Inductor 差异；它先于或伴随 `torch/_inductor/codegen/cpp.py` 的修复出现，是“测试矩阵证明边界”的典型。

### PR 2：小 bug fix + 旧代码失败测试

目标：修一个局部、可验证、可 revert 的错误。

适合的题：

- 某个 dtype/设备/输入组合行为与 eager 或文档不一致；
- 错误信息类型/文本错误，导致下游无法处理；
- 边界条件（空 tensor、零长度、整数溢出、`None`/optional）漏判。

交付物：

```text
- issue 链接（actionable 或 maintainer pre-approved，见 CONTRIBUTING.md:465）
- Before/After 行为
- 为什么改这一层，而不是 Python 前端/另一个后端
- 回归测试：旧代码失败、新代码通过
- 相关测试切片（命令 + 结果）
- BC-breaking? 说明
```

真实参照：`8ec4aa6ac05` 的 `[inductor][cpu] Wrap neg and abs of the integer minimum like eager` 修的是 C++ codegen 中 `INT_MIN` 的有符号溢出：`torch/_inductor/codegen/cpp.py:764-774` 的 `abs` 现在对 signed integer 走条件分支，`torch/_inductor/codegen/cpp.py:787-797` 的 `neg` 对 int32/int64 走 unsigned 转换。它同时覆盖 int8/16/32/64 与 SIMD 长度，PR 描述明确写了 before/after 和测试矩阵。

### PR 3：输入校验 / 错误路径 / 可诊断性

目标：让错误更早、更清楚、更一致，防止下游踩坑。

适合的题：

- 非法输入被静默接受，后来在更深层崩溃；
- 错误类型/消息与相邻 API 不一致；
- 缺少 `TORCH_CHECK` 导致难懂的断言；
- Python 协议（`__index__`、`__len__`、`__iter__`）不符合 CPython 语义。

交付物：

```text
- 触发输入 + 当前错误（或静默错误行为）
- 期望错误类型/消息/发生位置
- 与相邻 API/CPython 的对照
- 测试覆盖错误路径，而不仅是成功路径
```

真实参照：`f6136bb8c59` 的 `[dynamo] Use PyNumber_AsSsize_t in sequence repeat` 修的是 Dynamo 的 `pysequence_repeat` / `pysequence_inplace_repeat` 绕过 `_PyNumber_Index` 逻辑：`torch/_dynamo/variables/object_protocol.py:1814` 与 `:1836` 现在调用 `pynumber_as_ssize_t(tx, n, OverflowError)`，测试覆盖 `IndexOverflow`、`IndexReturnsStr`、`IntWithIndex`，并验证旧代码失败。它展示了“协议对齐”类 PR 的关键：**错误类型、消息、subclass 行为都要与 CPython 一致**。

### PR 4：测试基础设施 / 小重构（证明“不改变行为”）

目标：降低维护成本，但不改变用户可见行为。

适合的题：

- 测试类按 `test/REVIEW.md` 拆分责任；
- 给测试类补正确 `hw_classification`；
- 用 C++20 fold 替换旧 workaround；
- 把一个重复 helper 收进 `torch/testing/_internal/`；
- 删除已失效的 workaround/include。

交付物：

```text
- 为什么这是行为保持（或仅测试结构变化）
- 覆盖没有丢：旧测试集合 vs 新测试集合
- 静态检查/lint 结果
- 对 CI shard / 硬件矩阵的影响
- 如果删代码：确认没有外部调用点（搜仓库 + 公开 API 风险）
```

真实参照：`f71fe07bfbe` 用 C++20 fold expression 替换 `std::initializer_list<int>` 的求值顺序技巧；改动只有 2 文件 +3/-5，但维护者仍要检查求值顺序、头文件依赖与编译矩阵。另一个参照是 90 天里 231 个 `Testcase Refactoring` 提交：这类 PR 有明确规则，不是“随便改测试”。

### PR 5：同域 follow-up 或 review 发现

目标：从一次性修复走向“我理解这个区域”。

适合的题：

- PR 2/3 的相邻边界（另一个 dtype、另一个 backend、另一个协议）；
- 你 review 别人 PR 时发现的测试缺口；
- 把 PR 1 的复现变成参数化测试；
- 修一个同类错误但不要扩大重构。

交付物：

```text
- 与前一 PR 的关系（相同不变量/相邻路径）
- 为什么不是重复修复
- 是否需要合并/拆分/stack
- 下一季可继续的方向（但不写空泛 roadmap）
```

维护者视角：第 5 个 PR 是“信任拐点”。如果你能连续在同一模块给出清晰、可复核的改动，owner 会开始把你当作可依赖的 contributor；如果你交了五个散点 typo，数字不会转化为 ownership。

## 30.5 用真实 commit 校准自己的 PR 形状

下面的表把常见 commit 形状映射到维护者关注点。不要照抄题目，照抄**证据结构**。

| 真实 commit / PR | 形状 | 维护者会看什么 | 你可以学什么 |
|---|---|---|---|
| `f71fe07bfbe` / #195797 | 小重构（C++20 fold） | 求值顺序、include、编译矩阵、AI 披露 | 无行为变化也要证明不变量 |
| `3e1482c104d` / #209426 | c10d bug fix | key 空间、旧值兼容、timeout、回归测试 | 用户 key 与内部状态必须隔离 |
| `8ec4aa6ac05` / #198601 | Inductor 语义对齐 | eager 对照、整数溢出、dtype/SIMD 矩阵 | 后端必须与 eager 契约对齐 |
| `f6136bb8c59` / #210436 | Dynamo 协议对齐 | CPython 语义、异常类型、subclass | 协议 PR 要测异常/边界，不只 happy path |
| `4b4cc04096a` / #204437 | BC/安全策略变更 | legacy 格式、`weights_only`、迁移文档、测试矩阵 | BC-breaking 要写迁移路径并更新文档 |

从表中可以看到，**好 PR 的共同点不是“复杂”，而是“边界清楚”**：它知道自己改变哪条契约、影响谁、用什么测试证明、哪些不在范围内。

## 30.6 如何把一次 PR 变成稳定的协作关系

### 30.6.1 开 PR 前：先让 issue 可执行

`CONTRIBUTING.md:91-134` 的 issue lifecycle 要求 issue 先经过 triage，拿到 `actionable` 才适合直接开 PR；`CONTRIBUTING.md:465` 又强调，没有写权限的贡献者不应在没有 `actionable` issue 的情况下直接发 PR（除非 maintainer 预批准）。实践上：

1. 在 issue 里先给**最小复现 + 版本/环境 + 期望/实际**；
2. 如果是 bug，说明是否在 main/nightly 复现、是否有 workaround；
3. 如果是设计问题，先讨论契约，不要直接写大补丁；
4. 拿到 `actionable` 或 maintainer 的明确支持后再开 PR；如果 PR 是文档/测试微调，按仓库当前规则确认是否需要 issue。

### 30.6.2 开 PR 时：让 reviewer 三分钟看懂

PR 描述建议固定五段：

```markdown
## Linked issue
Fixes #NNNNN

## Summary
<两句话：旧行为、新行为、为什么>

## Test plan
- 命令：
- 旧代码：<失败输出>
- 新代码：<通过输出>
- 未覆盖/guided：

## BC / risk
- BC-breaking? Yes/No
- 影响：<设备/后端/序列化/ABI/性能>
- 替代方案与已知限制：

## AI assistance
<是否使用 AI；人类如何验证；如未使用可省略>
```

对应 `AI_POLICY.md:29-32`：AI 辅助必须有能理解并负责的人类，必须披露；完全自主 agent 的贡献不被接受。不要把 AI 生成的长篇解释倒进 PR；维护者需要的是可验证的事实与简洁的决策。

### 30.6.3 Review 期间：把评论分成三类

| 类型 | 特征 | 你的动作 |
|---|---|---|
| Blocking | 正确性、BC、安全、测试缺口、层次错误 | 明确修复或解释；不要用“偏好”绕过 |
| Question | 询问依据/边界/替代方案 | 给源码锚点、测试输出或复现；承认未知 |
| Nit | 命名/格式/小风格 | 接受或简短说明；不要争论成长帖 |

一个高效的回复模板：

```text
Done in <commit>.
For <question>: <evidence/command/output>.
I kept <choice> because <constraint>; the alternative would <risk>.
Not covered: <guided item>, because <reason>.
```

### 30.6.4 合并后：把 credit 和后续做完整

- 在 issue/PR 里感谢 reviewer 与报告者；
- 如果 PR 有 follow-up，开一个范围清晰的 issue，而不是在评论里“以后再说”；
- 更新你对该模块的笔记（测试入口、owner、常见坑），为下一次 PR 降成本；
- 如果发现回归，主动给出 revert/修复方案，不把责任推给 CI。

## 30.7 90 天路线图模板

把下面模板填成自己的计划；每周复盘时只改三件事：当前 gate、最大阻塞、下一步最小动作。

```markdown
# 90-Day PyTorch Contribution Plan

## Lane
- 子系统：
- 为什么选它（本机证据/可读性/连续性）：
- Owner / label / oncall：
- 测试入口：
- 3 个历史先例：<sha/PR> / <sha/PR> / <sha/PR>

## PR portfolio
| # | 类型 | 目标问题 | 证据 | 状态 | gate |
|---|---|---|---|---|---|
| 1 | test/repro | ... | ... | ... | ... |
| 2 | bug fix | ... | ... | ... | ... |
| 3 | validation/error | ... | ... | ... | ... |
| 4 | test infra/refactor | ... | ... | ... | ... |
| 5 | follow-up/review find | ... | ... | ... | ... |

## Weekly review
- 本周完成：
- 失败/返工原因：
- Reviewer 反馈模式：
- 下周最小动作：
- 是否降级/拆分/停止：<yes/no + reason>
```

### 30.7.1 周复盘的五条问题

1. 本周是否产出了**可复核证据**，而不只是改了代码？
2. 有没有一个 PR 在等 reviewer，超过 5 个工作日仍无响应？应该礼貌 ping、找 co-owner，还是拆小？
3. 有没有把“顺手重构”混进了 bug fix？是否需要拆 PR？
4. 本周是否读了 1 个同域历史先例/1 个他人 PR review？
5. 下周的最小动作是什么？如果时间不够，先做哪一件？

## 30.8 不同起点的路线

### 30.8.1 没有 C++ 基础

先走 Python/frontend/test 路线：

1. Dynamo/Inductor 的 Python 测试与最小复现；
2. `torch/testing/_internal/` 的测试基础设施；
3. 文档/错误信息/输入校验；
4. 读 C++ 锚点但不改 C++；
5. 在 Python 侧完成 2–3 个同域修复后，再学一个 C++ 小修。

不要把“不会 C++”当成不能贡献核心源码；也不要停在“永远只改 Python 字符串”。逐步把 `file:line` 读通，就能进入 C++。

### 30.8.2 有 C++/系统基础

可以更早进入 ATen/C10/Autograd/c10d：

1. 先做一个 test-only/复现 PR，熟悉构建与测试入口；
2. 选一个局部 C++ 边界（错误校验、模板/类型、device guard、store key）；
3. 学会用 `rg` 找调用点与历史 `git log -S`；
4. 把“编译证据 + 单测 + 跨后端风险”写进 PR；
5. 不要一上来改 Dispatcher/Autograd 引擎核心；先证明你能守住一个局部不变量。

### 30.8.3 有机器学习/算子背景

可以更快做 Inductor/ATen 语义对齐，但要避免“只写数学不看工程”：

1. 把 eager 行为写成最小测试；
2. 查 Meta/FakeTensor/autograd/Inductor 的一致性；
3. 检查 dtype、device、broadcast、空张量、非连续、SIMD 等边界；
4. 给出 old-code-fails 证据；
5. 不要把性能优化和正确性修复塞进同一个 PR。

## 30.9 失败模式：什么时候应该停

维护者也看“何时停”。以下情况不要继续硬推 PR：

- **issue 被标 `won't fix` / `needs design`**：停；先讨论设计，不要用 PR 逼宫。
- **owner 明确说“by design”**：停；除非你有新的证据能改变结论。
- **改动需要跨 5+ 模块/多团队承诺**：转 RFC/design doc，不要用巨型 PR 试水。
- **测试无法在旧代码失败**：先确认你修的是不是问题；可能是测试没覆盖真实入口，或问题不存在。
- **CI 长期红且与你的改动无关**：保留证据，礼貌 ping；不要把无关修复塞进 PR。
- **你无法解释一行代码为什么存在**：回到源码/历史；不要靠 AI 补全“看起来合理”的注释。

停止不是失败，而是维护者判断的一部分。一个干净的“不做/改设计/拆分”决定，比一个被关闭的巨型 PR 更能建立信誉。

## 30.10 从第五个 PR 到稳定 ownership

当你完成 5 个 PR 后，问自己：

- 我能否不看笔记说出这个模块的 Python→C++ 入口、测试入口和 3 个常见坑？
- 我能否在 15 分钟内判断一个新 issue 是 bug、by design、还是需要设计讨论？
- 我能否 review 同域的小 PR，并给出至少一条 blocking + 一条可执行建议？
- 我是否有 3 个下一季候选，且知道它们各自的 BC/风险？

如果答案大多是“是”，你已经开始从 contributor 走向 reviewer/maintainer 轨道。下一步不是“做更大的 PR”，而是：

1. 在 issue 上帮助 triage（只读讨论、提供复现，不越权改标签）；
2. 对同域 PR 做有证据的 review；
3. 选一个长期痛点做小步改进（测试稳定性、错误信息、文档、工具）；
4. 找 owner 讨论 ownership 路径；如果项目有 maintainer 提名/onboarding 流程，按流程走。

## 动手练习

1. 选一条 lane，填完 30.7 的 90 天计划模板；至少写出 5 个 candidate issue/PR，并给每个写“本机证据”。
2. 从 90 天历史中找 3 个与你 lane 相同的小 commit，按 `practice-a` 的格式写 1 页考古笔记。
3. 挑一个你计划中的 PR，先用 30.6.2 的模板写 PR 描述；如果写不出“旧代码失败/新代码通过”，回到选题。
4. 找一个同域已有 PR，写 3 条 review 评论：1 条 blocking、1 条 question、1 条 nit；不要真的发到 GitHub。
5. 给“如果 90 天后只完成 2 个 PR”写一个诚实复盘：是题目选错、证据不足、还是时间不够？下一步如何调整？

## 本章重点整理

- 前五个 PR 的目标是建立“可验证的能力线”，不是堆 merge 数。
- 选 lane 看四件事：本机证据、边界可读性、历史先例、能否连续做 3 个。
- 小 PR 是主航道：90 天中位 2 文件 / 68 行；不要用大重构证明自己。
- 五个形状：复现/测试 → 小修 → 校验/错误路径 → 测试基础设施/小重构 → 同域 follow-up。
- PR 描述固定五段：issue、summary、test plan、BC/risk、AI disclosure。
- review 分 blocking/question/nit；回复给证据，不争偏好。
- 知道何时停：`won't fix`、`needs design`、by design、跨团队大改，都要转流程。
- 第 5 个 PR 之后，重点从“提交”转向“review、triage、长期维护”。

## 自我检核

- [ ] 我能说出自己选的 lane、owner、测试入口与 3 个历史先例；
- [ ] 我的 90 天计划有 5 个 candidate，而不是 5 个“以后想做”的空话；
- [ ] 每个 candidate 都能回答“本机如何验证”；
- [ ] 我知道第一个 PR 为什么应该是复现/测试或极小的局部修复；
- [ ] 我能写出符合 `AI_POLICY.md:29-32` 的披露；
- [ ] 我能区分 blocking 与 nit，并给出可执行下一步；
- [ ] 我知道至少三种应该停止/转 RFC 的情况。

## 延伸阅读

- **[Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)**：本路线图的候选池与 90 天数据来源。
- **[Ch 23 PR 形状、描述与 review 沟通](./23-pr-shape-description-and-review.md)**：把 30.6 的模板写成可过 review 的 PR。
- **[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)**：从第 5 个 PR 开始做同域 review。
- **[PyTorch CONTRIBUTING.md](/data/pytorch/CONTRIBUTING.md)**：读 issue lifecycle（`CONTRIBUTING.md:91`）、PR lifecycle（`CONTRIBUTING.md:136`）与 “PRs must have an actionable Issue”（`CONTRIBUTING.md:465`）。
- **[PyTorch AI_POLICY.md](/data/pytorch/AI_POLICY.md)**：读 `AI_POLICY.md:29-32`；AI 可以帮你提速，但责任和验证必须由人类承担。
- **[PyTorch `test/REVIEW.md`](/data/pytorch/test/REVIEW.md)**：如果选测试基础设施/重构 lane，必须先读规则与场景划分。
- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：如果选序列化/安全 lane，先读 `weights_only allowlist` 的严格标准。

> 下一章把整门课收束成一张“维护者源码地图”，并给出常见失败模式与面试/协作自测。

→ [Ch 31 全课收束：维护者的源码地图](./31-full-course-source-map-and-recap.md)
