# 练习 A — 上游考古与 issue dossier

> **目标**：任选一个真实 PyTorch 上游 commit/issue，用只读证据产出一份“维护者三分钟能看懂”的 archaeology dossier（考古档案）：它改了什么契约、为什么需要改、源码落点在哪、测试/CI 证据是什么、BC 与风险怎么评估、reviewer 会追问什么。
>
> **环境/基线**：`/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；本练习所有命令均为只读。需要访问 GitHub 时只用 `gh pr view` / `gh api` / 浏览器只读查看；**不要**评论、开 issue、开 PR、改远端状态。
>
> **前置**：[Ch 00 环境与证据基线](./00-environment-and-evidence-baseline.md)、[Ch 01 仓库地图](./01-repo-map-and-architecture.md)、[Ch 02 Issue/PR 生命周期](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 03 构建与测试入口](./03-build-codegen-and-test-entrypoints.md)。

---

## A.1 为什么维护者要做“考古”

收到一个 issue 时，最常见的错误是**从现象直接跳到结论**：

```text
用户：torch.compile 下结果和 eager 不一样
新手：我看到某个 Python 文件里有个 if，改一下？
维护者：先别急——哪个 commit 引入了这个差异？这个行为是 contract 还是 bug？旧版本呢？
```

维护者需要先回答四个问题：

1. **这是新回归，还是长期存在的行为？** 需要 `git log`、`git blame`、issue 时间线、release note。
2. **它改的是哪一层的契约？** Python 前端、Dynamo、AOTAutograd、Inductor、ATen/Dispatcher、Autograd、c10d、序列化，还是构建/CI？
3. **有没有“此前修过类似问题”的先例？** `git log -S`、同目录的相邻提交、issue 里的 linked PR、其他后端的对应实现。
4. **什么证据能让 reviewer 相信？** 最小复现、失败于旧代码的测试、边界矩阵、BC 说明、CI 目标。

“考古”不是背诵 commit 历史，而是**在动手前把变更的上下文固定下来**。一份好的 dossier 可以让老练的 reviewer 在几分钟内判断：这件事值不值得 review、该找谁 review、还缺哪块证据。

### A.1.1 一份 dossier 必须有的九个字段

```text
1. Snapshot        仓库、HEAD、日期、运行环境；哪些是实测，哪些是源码依据
2. Issue/PR        编号、标题、作者、状态、标签、linked issue、review 状态
3. Contract        改动前/后的用户可见或内部不变量；属于哪一层
4. Diff map        改了哪些文件；每一块改动对应哪条契约
5. Source anchors  当前源码树里的 file:line；不要引用过期行号
6. Evidence        命令、输出、复现、测试结果；说明旧代码为什么失败
7. Risk / BC       BC-breaking? 性能、安全、设备、分布式、序列化影响
8. Review asks     你希望 reviewer 重点看什么；已知限制与未覆盖项
9. Stop condition  什么情况下应关掉/改设计/转 RFC，而不是继续写补丁
```

缺任何一项都可能导致返工。例如：

- 没有 `Snapshot`：别人无法复现你的环境，讨论会变成“我这里是好的”。
- 没有 `Contract`：补丁可能修了症状，却破坏另一个后端或旧 checkpoint。
- 没有 `Source anchors`：reviewer 要自己找代码，review 成本上升。
- 没有 `Risk / BC`：看似两行的改动可能在 release 分支上造成不可逆行为变化。

## A.2 怎么选一个适合练手的 commit

不要一上来选“跨 30 个文件的大重构”。对第一次考古，选满足以下条件的 commit：

| 条件 | 为什么 |
|---|---|
| 只改 1–4 个文件，diff 在 200 行以内 | 你能逐行读懂，并把每行映射到契约 |
| 有明确标题、PR 描述、至少一个 review/approval | 可以观察维护者如何判断 |
| 有测试变化，或能用本机 CPU 做最小复现 | 能验证“旧代码为什么错” |
| 不依赖 CUDA/ROCm/NCCL 或内部基础设施 | 本机环境可完成主要证据 |
| 不是纯机械重命名/大规模 format | 机械 diff 的“契约信息”太少 |

可用的候选池（在 `/data/pytorch` 只读执行）：

```bash
cd /data/pytorch

# 最近 90 天的非 merge 提交
git log --no-merges --since=90.days --format='%h %ad %s' --date=short | head -n 80

# 找小 diff：显示每次提交的文件数与增删行数
git log --no-merges --since=30.days --shortstat --format='COMMIT %h %s' | head -n 120

# 找某个主题的历史先例
git log --oneline -S 'weights_only' -- torch/serialization.py | head -n 30
git log --oneline -S 'CreateMeta' -- torch/_dynamo | head -n 30
```

一个实用技巧：**先选 PR，再从 PR 的 `Files changed` 回到 commit**。PR 描述通常包含 issue、测试计划、BC 说明和 review 讨论；commit message 往往只是摘要。

### A.2.1 三个适合的难度档位

- **入口档（建议第一次做）**：C++ 小重构、单函数边界修复、测试基础设施单点修复。变化小，但能练“契约 + 测试 + 风险”三件事。
- **标准档**：Dynamo/AOTAutograd/Inductor 单点语义对齐，带一个可 CPU 跑的最小复现。需要理解 compile 栈边界。
- **挑战档**：c10d/序列化/ABI/BC 变更。需要额外读 `SECURITY.md`、`RELEASE.md`、`torch/REVIEW.md`，并解释跨版本影响。

下面的 worked example 用入口档：一个 C++20 fold expression 重构。它很小，但足以展示维护者如何判断“没有行为变化”的承诺是否成立。

## A.3 Worked example：`f71fe07bfbe` / PR #195797

### A.3.1 先固定 snapshot 与 commit 事实

在 `/data/pytorch` 只读运行：

```bash
cd /data/pytorch
git show --stat --format=fuller f71fe07bfbe
```

真实输出的关键字段（2026-12-22 快照）：

```text
commit f71fe07bfbe60ab66df239705944faf0256e1ca6
Author:     Yuanyuan Chen <cyyever@outlook.com>
AuthorDate: Tue Dec 22 07:20:27 2026 +0000
Commit:     PyTorch MergeBot <pytorchmergebot@users.noreply.github.com>
CommitDate: Tue Dec 22 07:20:27 2026 +0000

    Replace dummy-array evaluation-order tricks with fold expressions (#195797)

 aten/src/ATen/core/stack.h               | 5 ++---
 torch/csrc/autograd/utils/wrap_outputs.h | 3 +--
 2 files changed, 3 insertions(+), 5 deletions(-)
```

commit message 还写了三件事：

1. 两个位置原本都用 `std::initializer_list<int>{(expr, 0)...}` 强制 variadic pack 从左到右求值；
2. 仓库的 C++ 标准下限是 C++20，所以可以改成 comma fold expression，语义等价且不再构造无用数组；
3. 作者明确披露“This change was authored with the assistance of an AI coding agent and reviewed before submission.”

第 3 点与 `AI_POLICY.md:29-32` 的要求一致：AI 辅助必须有能理解并负责的人类，且要披露。维护者读 commit 时，先把这层责任关系确认清楚。

### A.3.2 读 diff：两处改动分别守什么不变量

```bash
cd /data/pytorch
git show --format= f71fe07bfbe -- aten/src/ATen/core/stack.h torch/csrc/autograd/utils/wrap_outputs.h
```

`aten/src/ATen/core/stack.h` 中，`pop` 从栈顶按顺序取出多个值：

- 旧实现：`(void)std::initializer_list<int>{(args = ..., 0)...};`
- 新实现：`((args = std::move(peek(stack, i++, N)).template to<Types>()), ...);`
- 当前源码锚点：`aten/src/ATen/core/stack.h:132` 是函数入口，`aten/src/ATen/core/stack.h:135` 是 fold 表达式，`aten/src/ATen/core/stack.h:136` 才 `drop(stack, N)`。

这里的不变量是：**必须先按 pack 顺序读取栈顶元素，再统一 `drop`**。如果求值顺序变成从右到左，`i++` 的索引会错配，取出的类型和值都会乱。旧 `initializer_list` 技巧依赖“列表元素从左到右求值”；新 comma fold 也保证从左到右，而且没有构造临时数组。

同理，`push` 在 `aten/src/ATen/core/stack.h:182-183`：

```cpp
template <typename... Types>
inline void push(Stack& stack, Types&&... args) {
  (push_one(stack, std::forward<Types>(args)), ...);
}
```

它要求按参数顺序把值压栈。`push_one` 对 `TensorOptions` 还会展开成多个栈元素（见 `aten/src/ATen/core/stack.h:174-179`），所以顺序错误会影响所有走 `Stack` 的 interpreter/JIT 边界。

`torch/csrc/autograd/utils/wrap_outputs.h:109-113` 的 `apply_with_idx_impl` 也是同一模式：按 tuple 下标顺序调用 `f(std::get<Is>(t), Is)`。这里的不变量是**输出 wrapper 的顺序与 tuple 索引一致**；如果顺序变化，返回给 Python 的多个输出可能错位。

### A.3.3 为什么这不是“无风险重构”

“行为不变”的重构，维护者仍会检查四类风险：

1. **求值顺序是否真的等价？** C++17 起，comma fold 的左 fold `(expr, ...)` 保证从左到右；initializer_list 也保证从左到右。两者都对。
2. **是否有类型/重载差异？** `push_one` 有 `c10::TensorOptions` 重载；fold 表达式仍走同一重载解析。`std::forward` 保持完美转发。
3. **是否影响编译/头文件？** `torch/csrc/autograd/utils/wrap_outputs.h` 删除了 `<initializer_list>`，需要确认该头文件的其他位置没有依赖它。维护者会看 include 与编译矩阵。
4. **是否改变生成代码/ABI？** 两处都是模板内联函数，没有导出符号变化；但模板实例化后的代码可能不同，仍需跑编译与核心测试。

因此，这类 PR 的测试计划不一定是“新增一个失败测试”，而是：

- 编译通过（C++20 下限）；
- 相关 stack/autograd 测试通过；
- 人工证明求值顺序等价；
- `lintrunner` 通过（包括 clang-format/头文件检查）。

### A.3.4 用本机做一个最小 fold 实验

为了把“从左到右”从口头承诺变成可复核证据，可以写一个不依赖 PyTorch 的小 C++ 程序（在 `/tmp` 或仓库根目录之外的临时目录）：

```cpp
#include <cstdio>
#include <utility>

template <typename... T>
void push_fold(T&&... xs) {
  ((std::printf("%d ", xs)), ...);
}

int main() {
  push_fold(1, 2, 3);
  std::printf("\n");
}
```

本机实测（2026-12-30，Ubuntu，g++ 15.2.0）：

```bash
g++ --version | head -n 1
g++ -std=c++20 -O2 /tmp/fold_check.cpp -o /tmp/fold_check && /tmp/fold_check
```

```text
g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0
1 2 3
```

这段实验只证明“本机 g++ 15.2.0 下 comma fold 按参数顺序执行”，不证明所有编译器/标准库/优化级别；它作为证据的边界要在 dossier 里写清楚。维护者最反感把“小实验”夸大成“所有平台已验证”。

### A.3.5 把 diff 映射回维护者问题

如果由你 review 这个 PR，你至少要问：

- **为什么现在改？** 是代码清理、可读性，还是为了移除 C++ 已不需要的 workaround？
- **有行为变化吗？** 求值顺序、异常路径、类型推导、模板实例化是否有差异？
- **测试证据是什么？** 没有新增测试时，编译矩阵和现有测试是否足够？
- **影响面多大？** 两处模板在哪些调用点被实例化？是否涉及 JIT/autograd 公共边界？
- **AI 披露与人类责任？** commit 已披露 AI 辅助；提交者是否理解 fold expression 的求值顺序与 C++ 标准要求？

维护者的判断不是“改得短就合”，而是“证据与风险匹配”。三行改动可以很快合，也可以因为一个未证明的求值顺序假设被要求补文档/测试。

## A.4 从 commit 回到 issue/PR：只读查证

### A.4.1 本地能查到的信息

```bash
cd /data/pytorch

# 提交属于哪些分支/标签（只读）
git branch -a --contains f71fe07bfbe | head -n 20
git tag --contains f71fe07bfbe | head -n 20

# 该文件在提交前后的历史
git log --oneline -10 f71fe07bfbe^ -- aten/src/ATen/core/stack.h
git log --oneline -10 f71fe07bfbe -- torch/csrc/autograd/utils/wrap_outputs.h

# 是否有类似模式的先例（例如 initializer_list 强制求值）
git log --oneline -S 'std::initializer_list<int>' -- aten torch | head -n 30
```

`git branch --contains` 能告诉你这个 commit 是否进入了某些 release 分支；`git log -S` 能帮你找到同类模式的历史修复。维护者常用这两个动作判断：**这个问题是局部清理，还是会牵出一串旧模式？**

### A.4.2 GitHub 只读查证

如果本机配置了 `gh`，可以只读查看 PR：

```bash
gh pr view 195797 --repo pytorch/pytorch \
  --json number,title,state,author,createdAt,closedAt,labels,reviews,comments,mergeCommit

gh api repos/pytorch/pytorch/pulls/195797/files --paginate
```

把输出里的关键字段记录下来，而不是把整段 JSON 粘进 dossier：

- `state`：真实状态（Open/Closed/Merged 口径要注意；ghstack PR 可能显示 CLOSED 但带 `Merged` 标签）；
- `author` / `reviews`：谁提出、谁批准；
- `labels`：`module: *`、`oncall: *`、`ciflow/*` 等；
- `comments`：reviewer 问过什么、作者怎么回答；
- `mergeCommit`：最终落地 commit。

**只读纪律**：不要用 `gh pr comment`、`gh issue comment`、`gh pr review`、`gh pr create`，也不要 `git push` 到上游。练习只需证据，不需要改变远端。

## A.5 Dossier 模板

把下面模板复制到你的笔记或 `scratch/`（不要提交到 `/data/pytorch`）：

```markdown
# Archaeology Dossier: <commit/PR>

## 0. Snapshot
- Source tree: /data/pytorch @ <HEAD> (<date>)
- Runtime: <python/torch/device> (if any)
- Evidence labels: 实测 / 源码依据 / GitHub 只读快照 / guided

## 1. Issue/PR
- Issue: #<id> <title> (<state>)
- PR/commit: #<id> / <sha> <title>
- Author / reviewers / labels:
- Linked issue / supporting maintainer:

## 2. Contract
- Before:
- After:
- Layer: <c10 / ATen / dispatcher / autograd / dynamo / inductor / c10d / serialization / tests / CI>
- Is this user-visible, internal, or build/test-only?

## 3. Diff map
| File | Change | Contract/invariant |
|---|---|---|
| ... | ... | ... |

## 4. Source anchors
- `path:line` — what it proves
- ...

## 5. Evidence
- Repro command + output (real only)
- Old-code failure / new-code pass, or compile/test evidence
- What was NOT run and why (guided)

## 6. Risk / BC / security
- BC-breaking? Why?
- Device/backend/distributed/serialization/ABI impact:
- Performance or CI cost:
- Security/trust boundary:

## 7. Reviewer questions
- <question 1>
- <question 2>

## 8. Stop condition / next action
- Merge / request changes / RFC / close? Why?
```

模板的关键不是格式，而是**每一行都要有证据或明确的假设标签**。没有证据的句子要写“待验证”，不要写成事实。

## A.6 交付物与评分标准

### A.6.1 必交文件

至少提交一份 Markdown dossier（文件名建议 `practice-a-<pr>.md`），包含：

1. 1 个真实 issue/PR/commit（编号与 SHA 完整）；
2. 1 张 diff map（文件 → 契约）；
3. 3–6 个当前源码树里的 `file:line` 锚点；
4. 1 段真实命令输出（`git show` / `git log` / 测试 / 小实验均可）；
5. 1 段 BC/风险判断；
6. 3 个 reviewer 会问的问题与你的回答；
7. 1 段“下一步”：合并、要求修改、转 RFC 或关闭。

### A.6.2 评分表（满分 100）

| 维度 | 分值 | 不合格的表现 | 合格的表现 |
|---|---:|---|---|
| 快照与可复核性 | 15 | 没写 HEAD/时间；只贴结论 | 版本、命令、输出、证据标签齐全 |
| 问题/契约理解 | 20 | 只复述标题；说不清改哪层 | 能写 before/after 与不变量 |
| 源码定位 | 20 | 锚点过期/不存在；只看标题 | `file:line` 可打开，能解释控制流 |
| 证据质量 | 15 | 伪造输出；旧代码失败没证明 | 真跑命令；明确未覆盖项 |
| 风险/BC | 15 | 只写“应该没事” | 具体到设备/后端/BC/CI/安全 |
| Reviewer 视角 | 10 | 只说自己想说什么 | 能预判 blocking 问题与下一步 |
| 写作与引用 | 5 | 大段空话；无来源 | 简洁、引用准确、无 AI 空泛语 |

低于 70 分建议重做，不要进入下一章；因为后面的章节会反复使用这套证据习惯。

## A.7 三个常见失败模式

### A.7.1 “标题考古”而不是“契约考古”

只读 PR 标题，会得到“修了一个 bug”这样的结论；维护者需要知道：

- 哪个输入触发了它？
- 旧代码在哪个条件分支错误？
- 新代码如何保证不破坏相邻路径？
- 测试为什么在旧代码上失败？

### A.7.2 用“最新 main”冒充“当时 commit”

源码树 HEAD 可能与 PR 合并时的代码不同。正确做法是：

- 源码锚点用**当前** HEAD，并标注 HEAD；
- 行为分析可以看 PR 合并时的 commit（`git show <sha>`）；
- 如果两者有差异，说明“当前源码已演进到 X，原 PR 在 Y 上发生”。

### A.7.3 把“未实测”写成“已验证”

本练习不要求你完整重编 PyTorch。涉及以下内容时，标 `guided`：

- 完整 `pip install -e .` / CMake 构建；
- CUDA/ROCm/NCCL/多机多卡；
- 内部 CI 配置与 runner；
- 需要私有模型/数据集的复现。

诚实标注比伪造输出更符合维护者文化。reviewer 不会因为你没跑 GPU 而否定你，但会因为伪造证据不再信任你。

## A.8 参考档案（折叠）

下面是一份针对 `f71fe07bfbe` 的简化参考，不是唯一答案；你的 dossier 应补充更多源码阅读与 risk 分析。

<details>
<summary>展开：f71fe07bfbe 的示例 dossier</summary>

```markdown
# Archaeology Dossier: PR #195797 / f71fe07bfbe

## 0. Snapshot
- Source tree: /data/pytorch @ fd9446a5b80c (2026-12-22), version 2.17.0a0
- Evidence: git show / sed 实测；未完整重编；无 GPU 需求

## 1. Issue/PR
- PR: #195797 "Replace dummy-array evaluation-order tricks with fold expressions"
- Commit: f71fe07bfbe60ab66df239705944faf0256e1ca6 (2026-12-22)
- Author: Yuanyuan Chen; Approved by: Skylion007
- Files: aten/src/ATen/core/stack.h, torch/csrc/autograd/utils/wrap_outputs.h
- AI disclosure in commit message; human reviewed before submission

## 2. Contract
- Before: variadic pack evaluation order forced through std::initializer_list<int> dummy array
- After: C++20 comma fold expression; left-to-right order preserved, no temporary array
- Layer: ATen Stack + autograd Python wrapper; internal C++ utility

## 3. Diff map
- stack.h pop/push: preserve argument order
- wrap_outputs.h apply_with_idx_impl: preserve tuple index order; drop unused <initializer_list>

## 4. Source anchors
- aten/src/ATen/core/stack.h:135 — pop fold expression
- aten/src/ATen/core/stack.h:183 — push fold expression
- torch/csrc/autograd/utils/wrap_outputs.h:113 — tuple callback fold

## 5. Evidence
- git show --stat f71fe07bfbe: 2 files, +3/-5
- g++ 15.2.0 C++20 micro-test prints 1 2 3
- Not run: full PyTorch rebuild; marked guided

## 6. Risk / BC
- No public API/ABI change expected; template inline code only
- Main risk: evaluation order/standard compliance; requires C++20 floor
- No serialization/security/device-specific impact

## 7. Reviewer questions
- Does any call site rely on initializer_list lifetime? (No; expressions only for side effects)
- Is comma fold guaranteed left-to-right? (Yes for comma fold in C++17+)
- Was lintrunner/compile matrix run? (Author claims; verify in CI)

## 8. Next action
- Approve if C++20 policy and compile evidence hold; no RFC needed.
```

</details>

## A.9 自我检核

- [ ] 我选的 commit 有明确的 PR 描述、至少一个 review，并且能在本机查到 diff；
- [ ] 我写清了改动前/后的契约，而不是只写“修了个 bug”；
- [ ] 我的每个 `file:line` 都在当前 `/data/pytorch` 里用 `rg -n` 或 `nl -ba` 核实过；
- [ ] 我贴了至少一段真实命令输出，并标注了运行环境；
- [ ] 我把未实测的构建/GPU/CI 部分标成 `guided`；
- [ ] 我预判了至少 3 个 reviewer 会问的问题；
- [ ] 我没有在 GitHub 上评论、开 issue、开 PR 或修改远端状态。

## A.10 延伸阅读

- **[PyTorch CONTRIBUTING.md](/data/pytorch/CONTRIBUTING.md)**：读 issue lifecycle（`CONTRIBUTING.md:91-134`）和 PR lifecycle（`CONTRIBUTING.md:136` 起），理解为什么一个 commit 要挂 issue、要等 `actionable`、要带测试计划。
- **[PyTorch AI_POLICY.md](/data/pytorch/AI_POLICY.md)**：读 `AI_POLICY.md:29-32` 的人类责任与披露要求；把披露当成 dossier 的一部分，而不是装饰。
- **[PyTorch OWNERSHIP.yaml](/data/pytorch/OWNERSHIP.yaml)**：查你的目标路径属于哪个模块 label 与 owner；dossier 里写清“应该请谁 review”。
- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：看安全敏感区域的 review 标准；即使你的第一个 PR 不碰它，也要知道维护者的高严格边界。
- **[PyTorch dev-discuss](https://dev-discuss.pytorch.org/)**：搜索相关主题的 RFC/design 讨论；考古不应只看代码，还要看当时为什么这样设计。

> 完成练习 A 后，你已经有了一套“从 commit 反推契约”的方法。下一章进入 torchgen：从 `native_functions.yaml` 的声明一路追到生成代码与 ATen kernel。

→ [Ch 04 native_functions.yaml 与 torchgen 流水线](./04-native-functions-yaml-and-torchgen.md)
