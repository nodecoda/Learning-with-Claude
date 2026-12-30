# Ch 02 — Issue/PR 生命周期与维护者协议

> **目标**：把“写代码”放回 PyTorch 的真实协作流程：issue 如何从 triage 走到 `actionable`，PR 如何从 draft 走到 `ready for review`、approve 与 merge，`Stale`/stack/`OWNERSHIP.yaml`/AI policy 各自约束什么，以及为什么本课全程禁止写 GitHub。
> **环境/基线**：流程文本来自 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`）；GitHub 部分是 2026-12-30 在本机用 `gh 2.46.0` 做的**只读快照**，会用明确标注；没有写 GitHub。
> **前置**：[Ch 00 环境、版本与证据基线](./00-environment-and-evidence-baseline.md)、[Ch 01 仓库地图与架构分层](./01-repo-map-and-architecture.md)。

## 2.1 为什么维护者关心

上游维护者每天要处理大量 issue 与 PR，真正稀缺的不是代码，而是**可判断性**。一个 PR 能不能进入 review，很大程度取决于它是否落在这套协议里：

- 没有关联 `actionable` issue、也没有维护者预先同意的 PR，会在 triage 阶段被关闭（`CONTRIBUTING.md:222`）。
- 没有按 AI 政策披露、或者看起来没有人类参与的 AI 生成 PR，会被关闭（`CONTRIBUTING.md:224`，`AI_POLICY.md:29-32`）。
- 长时间无更新的 PR 会先被打上 `Stale`，30 天后关闭（`CONTRIBUTING.md:203-204,227`）。
- 即使代码写得好，如果改的是别人 ownership 的路径、stack 过大、描述没有 link/BC/测试证据，review 也会被拖慢或退回。

反过来，从贡献者角度，这套流程也在保护你：`actionable` 标签表示“问题描述足够写 PR，且打标签的维护者愿意 review”（`CONTRIBUTING.md:122`）；明确的生命周期让你知道下一步该做什么、谁在等谁。维护者看 PR 的第一眼通常不是 diff，而是：

```text
这个 PR 有 linked actionable issue 吗？
  -> 描述是否说明 BC、测试、AI 披露？
    -> 标签处于哪个状态（draft / triaged / in progress / ready for review / accepted）？
      -> 改动路径路由到哪些 owner / 模块标签？
        -> 是否 stale、是否超过 stack 限制、需要什么 CI？
```

本章把这些规则拆成可执行的检查项，并用真实 PR `210436` 的只读快照演示“怎么读元数据”。

## 2.2 先建立直觉

两条流水线，状态由 labels 表示，人和 bot 交替推动（图改写自 `CONTRIBUTING.md:95-110` 与 `:138-162`，只保留主干）：

```text
Issue lane
new issue
  -> AI triage (成功: "triaged" + "module: *" / "oncall: *")
     | 失败 / 无自动 triage
     v
  manual triage -> triaged -> module-level triage
                                  |
       +--------------------------+---------------------------+
       v                          v                           v
  needs reproduction        needs research / needs design   actionable / won't fix
       |                          |                           |
       +---- 补证据后移除标签请求重新评估 --------------------+
                                  |
                                  v
                        作者写 PR（需 actionable 或预同意）

PR lane
Draft PR --作者标记 ready--> Ready PR
  -> triage (CODEOWNERS / module / linked issue)
     | pre-condition 不满足 -> Closed
     v
  triaged ("triaged" + 每模块一位 reviewer)
  -> "in progress"（bot 添加，启动 automated review）
  -> automated review 通过 -> "ready for review"
  -> human review --approve--> Accepted --@pytorchbot merge--> Merged
```

读图的关键：

- **issue 的终点不是“有人看”，而是进入五个模块级标签之一**：`needs reproduction`、`needs research`、`needs design`、`actionable`、`won't fix`（`CONTRIBUTING.md:117-123`）。其中只有 `actionable` 表示“可以写 PR”。
- **PR 的状态由 labels 驱动**：`CONTRIBUTING.md:175-177` 明确说 `in progress` 与 `ready for review` 由 bot 管理，作者不要手动加；“labels are the source of truth for where your PR is in the process”。
- **评论、标签、review 都是状态机事件**，不是装饰。一个 PR 即使带有 `Merged` 标签，也要看 `state`、`mergedAt`、commits 与 review 记录才能判断是否真正落地（2.3.6 有真实案例）。
- **自动流程不是全部已上线**：`CONTRIBUTING.md:208-217` 列出 Current status，提醒有些 bot 行为仍是 in progress；读规则时要区分“设计中的协议”和“今天实际执行的 bot 行为”。

## 2.3 主线：从 actionable 到 merge 的完整协议

### 2.3.1 Issue lifecycle：triage、五个状态与 actionable

`CONTRIBUTING.md:91-135` 定义了 issue 生命周期：

1. **Triage**：bot 先给新 issue 打 `triaged` 与一个或多个 `module: *` / `oncall: *` 标签；如果 bot 失败或打上 `no automated triage`，则人工 triage（`:114`）。
2. **Module-level triage**：对应模块的维护者读完 issue，打上五个状态标签之一或直接关闭（`:115`）。五个标签的含义（`:117-123`）：

| 标签 | 含义 | 贡献者能做什么 |
|---|---|---|
| `needs reproduction` | 还没有被复现 | 提供最小复现与完整 traceback，维护者再确认 |
| `needs research` | 还没决定是否是真 bug / 是否要做这个 feature | 提供证据说明价值或问题真实性 |
| `needs design` | 决定要修/要做，但方案未定 | 在 issue 上提出设计，维护者确认 |
| `actionable` | 细节足够任何人写出好 PR，且打标签的维护者愿意 review | 写 PR，进入 PR lifecycle |
| `won't fix` | 报告有效，但收益不抵成本，或决定不修 | 终止状态，不再考虑修复 PR |

补充规则：

- **assigned vs unassigned**：assigned 表示 assignee 正在推进（可以是维护者本人）；unassigned 表示在等社区贡献（`CONTRIBUTING.md:125-126`）。`actionable` + unassigned 通常是社区最容易接手的组合。
- **重新评估**：补上标签要求的信息后，可以移除标签并评论理由请求重新评估（`:128`）；滥用会失去改标签权限，甚至被封禁（`:129`）。
- **正交标签**：`high priority`（回归、硬崩、静默正确性问题）与 `good first issue`（`actionable` 里适合新贡献者的）独立于五个状态（`:131-134`）。注意 `.github/label_to_label.yml:22-25` 会自动从 `good first issue` 推出 `actionable`，但这不改变“maintainer 仍要确认细节”的语义。
- **当前状态**：`CONTRIBUTING.md:208-217` 提醒，`no automated triage` 标签的 bot 行为尚未落地；移除标签请求重评估目前也需要人工在评论里提醒维护者，因为 `@pytorchbot label` 只能加不能减。

一个“可 actionable”的 issue 通常需要：最小可运行复现、环境版本（参考 Ch 00 的四坐标）、完整 traceback/错误消息、期望与实际结果、已经尝试过的定位（`file:line`/怀疑层）、是否影响其他设备或 `torch.compile`。缺少这些，维护者只能打 `needs reproduction` 或 `needs research`，PR 也就无法进入下一阶段。

### 2.3.2 PR lifecycle：draft → ready → review → merge

`CONTRIBUTING.md:136-207` 是 PR 协议。按阶段读：

- **Draft**：PR 创建时默认作为 draft；描述与代码就绪后再标记 ready（表格 `:168`）。`AI_POLICY.md:26-27` 也要求“If your PR is not ready for review, please use the GitHub draft PR feature.” `.github/PULL_REQUEST_TEMPLATE.md:1` 第一行就是“Please open this PR as a draft and mark it ready for review once the description and code are ready to be looked at.”。
- **Ready 与 pre-conditions**：triage bot 检查 pre-conditions；不满足就关闭（`:169`）。pre-conditions 有三条（`:195-197`）：PR 关联 `actionable` issue，**或** 作者有仓库写权限，**或** 作者在模板 “Supported by” 行指明预先同意的维护者。PR 还必须遵守 AI 政策（`:199`）。
- **Triaged**：bot 分配每模块 reviewer 并加 `triaged`（`:170`）。当前状态提醒：bot 会请求 `OWNERSHIP.yaml` 中的全部 codepath owner，但只对少数模块分配语义 reviewer，其余需手动请求（`:216`）。
- **In progress**：bot 加 `in progress`，启动 automated review；作者迭代到满足 `ready for review` 条件（`:171`）。自动化 review 与本地 `pr-review` skill 相关（`.agents/skills/pr-review/SKILL.md`，在 `CONTRIBUTING.md:181` 提到）。
- **Ready for review**：bot 把 `in progress` 换成 `ready for review`，条件（`:179-183`）：automated review 没有 blocking 项；所有 CI 完成且 Dr. CI 判定失败与 PR 无关；维护者的每条评论都已处理（改代码或回复解释）。**维护者不期望在 `ready for review` 之前开始 review**（`:189`）。
- **Human review → Accepted**：分配的 reviewer 做完整 review；需要大改时 request changes，PR 回到 `in progress`（除非带 `no automated review`）；任一 reviewer approve 后进入 Accepted（`:172-173`）。通过 automated review 不保证落地：方向不对、需要设计讨论的 PR 仍可被拒（`:191`）。
- **Merge**：作者在 CI 绿、review 通过后评论 `@pytorchbot merge`（`:173`，`:679`）。注意 `CONTRIBUTING.md:175`：`in progress` 与 `ready for review` 是 bot 管理的标签，作者不要手动加。

`no automated review` 是一个显式逃生口：加上它，PR 跳过 automated review 直接进入 `ready for review`，同时撤回 automated review 的 change request；但维护者仍必须 approve（`CONTRIBUTING.md:171,187`）。它不是“免 review”，只是把自动化检查让位给人工。

### 2.3.3 Stale 与 PR stack：时间成本与共享资源

**Stale（`:203-204`）**：PR 60 天没有任何更新会得到 `Stale` 标签，再过 30 天关闭；带 `high priority` 或 `no-stale` 的 PR 豁免。如果 PR 仍在推进，应移除 `Stale` 标签（或请维护者移除）。`Stale` 也是关闭原因之一（`:227`），而且 GreenLight 会跳过带 `Stale` 的 PR，即使后来 push 了也要先移除标签才重新进入范围（`:714`）。标签池里确实存在这两个标签：`tools/linter/adapters/pytorch_labels.json:12`（`"Stale"`）与 `:563`（`"no-stale"`，在 Ch 02 锚点表中列出）。

**PR stack（`:661-671`）**：stack 必须少于 10 个 PR；每次 push 每个 PR 都会跑 CI，大 stack 浪费共享 CI 资源；应先把 stack 底部 land 掉再加新的。`ghstack` stack 里，离底部第 10 个及以上的 PR 会被 automated review request changes，且 CI 会失败（除非带 `ciflow/trunk`）。`CONTRIBUTING.md:679-690` 进一步说明 `@pytorchbot merge` 会一次性 land 被评论 PR 及其下方 stack、`@pytorchbot revert` 会连同上方已 land 的 PR 一起 revert；GitHub-native stack 的 PR 在 land 后显示为 closed 而不是 merged，因此不要在部分 land 后对未全部 land 的 stack 运行 `gh stack`（`:687-690`）。

**`[no-ci]`（`:638-659`）**：在 PR 标题前加 `[no-ci]` 可在迭代期间禁用 CI；移除前缀并 push 新 commit 才会恢复。这个前缀只在运行开始时读 PR 标题，添加它不会取消已运行的 CI；与 commit message 里的 `[no ci]` 不同。Stack 场景下，`ghstack` 初始标题来自 commit subject，PR 建立后改标题即可，但 `ghstack -u` 会用 commit subject 覆盖标题（`:654-658`）。

### 2.3.4 `OWNERSHIP.yaml`：路径、标签与 owner 的单一事实来源

`OWNERSHIP.yaml:1-30` 开头就把规则说清楚：它是 `scripts/codeowners/CODEOWNERS` 的单一事实来源；修改后必须用 `python scripts/codeowners/generate_codeowners.py` 或 `spin fixlint` 重新生成，否则 `CODEOWNERS_GENERATED` lint 会失败（`:1-4`）。文件结构：

- `planned_labels`：尚未落地/计划中的标签（`:23`）。
- `label_parents`：标签树映射，例如 `"module: dynamo": "oncall: pt2"`（`:26`）、`"module: vmap": "module: functorch"`（`:123`）、`"module: c10d": "oncall: distributed"`（`:124`）。生成器会把父标签规则写入 `.github/label_to_label.yml`，label bot 在 issue 得到子标签时自动加父标签（`OWNERSHIP.yaml:19-21`）。
- `sections`：CODEOWNERS 的 section 顺序（`:146-200`），例如 `core_aten_native_ops`、`core_c10_dispatch`、`core_tests`、`infra_linting`、`infra_codegen`、`infra_test`、`compiler_dynamo`、`compiler_inductor` 等。
- `ownership`：每个 label group 有 `name`、`labels`、`owners`、`section`、`paths`（`:207` 起）。例如 `functorch` 组（`:208-218`）owners 为 `[Chillee, kshitij12345, zou3519]`，paths 跨 `aten/src/ATen/functorch/`、`functorch/`、`test/functorch/`、`torch/_functorch/`、`torch/csrc/functorch/`；单文件可额外加 owner（如 `:219-220` 的 `test/functorch/test_ops.py`；`:248` 的 `torch/_functorch/aot_autograd.py`）。
- 生成结果：`.github/label_to_label.yml:1-2` 说明 label bot 只对 issue 自动加标签，不支持 PR；`:22-25` 是 `good first issue` → `actionable` 规则；`:26` 开始的 `label_parents` 规则由 `scripts/codeowners/generate_codeowners.py` 从 `OWNERSHIP.yaml` 生成。

维护者怎么用这份文件：按 PR 改动路径查 `ownership` 下的 path 规则，有精确 owner 的进入 CODEOWNERS/auto PR triage，没有的看所属组与 section；子模块标签会带出父标签（如 `module: dynamo` → `oncall: pt2`，`OWNERSHIP.yaml:26`）；`.github/CODEOWNERS` 与 `.github/label_to_label.yml` 是生成物，改 `OWNERSHIP.yaml` 后必须重新生成，否则 lint 失败。

### 2.3.5 AI policy：披露、围栏、人类责任

`AI_POLICY.md` 不是“建议”，而是参与协议的一部分；`CONTRIBUTING.md:199` 明确把“遵守 AI policy”列为 PR pre-condition。核心规则：

- **披露并围栏**：评论、issue、PR 中的 AI 生成内容必须清楚披露并围起来——放在标明 AI 生成的 section（例如 PR 模板的 “Agent details”）或 code/quote block；并且必须有人类评论解释其相关性（`AI_POLICY.md:5-12`）。唯一例外是 pytorchbot 自动化。
- **不要贴原始 AI 回复**：别人问的是你的理解、推理与判断；粘贴未审阅的 AI 文本会把验证负担转移给对方，让讨论更慢更吵（`AI_POLICY.md:14-18`）。
- **提交前读代码**：如果 AI 帮助写了代码，PR 作者必须仔细读、简化、确保核心改动清楚易 review；未就绪就用 draft（`AI_POLICY.md:20-27`）。
- **人类负责，不接受完全自主 agent**：所有贡献都必须有人理解并对 AI 辅助产物负责；不接受完全自主 agent 创建的贡献，可能关闭看起来没有有意义人类参与的 PR（`AI_POLICY.md:29-32`）。
- **个人责任与 issue 前置**：`CONTRIBUTING.md:457-466` 提醒你对发出的内容个人负责；非写权限作者必须有 `actionable` issue 或维护者预先同意；新 feature/utility/core extension 先开简短 issue，**不要**在 issue 里塞 AI 生成的“怎么实现”方案。

课程层面的直接推论：**本课不生成任何自动提交**，也不允许把 agent 输出直接贴成 GitHub 评论/PR。练习里的任何 GitHub 操作都只读。

### 2.3.6 真实只读案例：PR `210436` 怎么读

下面所有命令都在 `/data/pytorch` 目录运行（也可加 `-R pytorch/pytorch` 显式指定仓库），都是只读的；输出是 2026-12-30 本机快照。先试裸命令：

```bash
gh pr view 210436
```

实测输出（本机 `gh version 2.46.0`）：

```text
GraphQL: Projects (classic) is being deprecated in favor of the new Projects experience, see: https://github.blog/changelog/2024-05-23-sunset-notice-projects-classic/. (repository.pullRequest.projectCards)
```

退出码为 1（实测 `exit=1`）。这不是 PR 不存在，而是裸 `gh pr view` 的 GraphQL 查询仍请求了已弃用的 `projectCards` 字段，当前 gh 版本与 GitHub 端的兼容性边界。维护者遇到此类工具错误时，应换一个只读查询方式，而不是把“命令失败”当成“PR 不存在”。

改用 `--json` 显式选字段（`--jq` 只做展示）：

```bash
gh pr view 210436 \
  --json number,title,state,author,createdAt,mergedAt,baseRefName,headRefName,additions,deletions,changedFiles,labels \
  --jq '{number,title,state,author:.author.login,createdAt,mergedAt,base:.baseRefName,head:.headRefName,additions,deletions,changedFiles,labels:[.labels[].name]}'
```

实测输出：

```text
{"additions":52,"author":"guilhermeleobas","base":"main","changedFiles":3,"createdAt":"2026-12-20T02:49:09Z","deletions":20,"head":"sequence-repeat-ssize-t","labels":["open source","Merged","ciflow/trunk","module: dynamo","ciflow/inductor","release notes: dynamo","ciflow/torchtitan","GL/superseded"],"mergedAt":null,"number":210436,"state":"CLOSED","title":"[dynamo] Use PyNumber_AsSsize_t in sequence repeat"}
```

再读 body 开头与评论/review/commit 计数：

```bash
gh pr view 210436 --json body --jq .body | sed -n '1,20p'
gh pr view 210436 --json comments,reviews,commits --jq '{comments:(.comments|length),reviews:(.reviews|length),commits:(.commits|length)}'
```

实测输出：

```text
## Linked issue or supporting maintainer

Part of #192126

## BC-breaking?

No

## Summary (human written only)

<!-- TODO(you): write one or two sentences here. -->

## Agent details (if applicable)

Claude Code wrote the code, the tests and the text in this section.

CPython's `sequence_repeat` (used by both `PyNumber_Multiply` and `PyNumber_InPlaceMultiply`) converts the count with `PyNumber_AsSsize_t(n, PyExc_OverflowError)`. Dynamo's `pysequence_repeat` and `pysequence_inplace_repeat` called `n.nb_index_impl()` directly, then did a range check. That skipped the `_PyNumber_Index` logic, so:

- An int subclass that overrides `__index__` had that `__index__` called: `[1, 2] * IntWithIndex(2)` returned 100 repeats instead of 2.
- An `__index__` that returns a non-int crashed with `InternalTorchDynamoError` instead of `TypeError: __index__ returned non-int (type str)`.
```

```text
{"comments":9,"commits":2,"reviews":2}
```

怎么读这个快照（只陈述元数据，不猜测关闭原因）：

- **状态与标签要分开看**：`state` 是 `CLOSED`，`mergedAt` 是 `null`，标签列表里有 `GL/superseded`，同时也有一个叫 `Merged` 的标签。判断是否落地要看 `mergedAt` 与 commit 是否进入 main，不能只看某个标签。这个例子正好说明“标签是流程信号，不是最终事实”。
- **关联 issue**：body 写的是 `Part of #192126`，不是 `Fixes #...`。`Part of` 表示该 PR 是某个更大 issue 的一部分；按 `CONTRIBUTING.md:195`，它仍需关联一个 `actionable` issue（或维护者 pre-approve），练习中应去核对 `#192126` 的标签，但**只读**。
- **AI 披露的位置**：body 在 “Agent details” 写了 “Claude Code wrote the code, the tests and the text in this section.”，符合 `AI_POLICY.md:6-7` 的 section 披露形式。但 “Summary (human written only)” 仍是模板注释 `<!-- TODO(you): write one or two sentences here. -->`——这是 reviewer 会追问的点：人类总结缺失，AI 段落不能替代人类说明。不要把这份 body 当作模板范本。
- **测试证据**：body 给了 `python -m pytest -n 16 ...` 的命令与 “346 passed. The 3 new tests fail without the fix.” 这是 good PR 描述的形态：可执行命令 + 旧代码失败/新代码通过的证据（Ch 20 会展开）。
- **规模与互动**：3 个文件、+52/-20、2 个 commit、9 条评论、2 条 review。小 diff 降低 review 成本，但“small”不保证 land；它仍可能被 supersede 或关闭。
- **时间**：`createdAt` 是 2026-12-20；本快照是 2026-12-30。GitHub 状态会继续变化，所以每次引用都要注明快照日期。

### 2.3.7 本课的硬边界：不得写 GitHub

本机 `gh auth status` 显示已登录（账号 `nodecoda`），但这只是“凭据存在”，不是“允许写”。本课明确禁止：

- `gh issue create` / `gh issue comment` / `gh issue edit` / `gh issue close`；
- `gh pr create` / `gh pr comment` / `gh pr edit` / `gh pr review` / `gh pr merge` / `gh pr close`；
- `gh api` 的 POST/PATCH/PUT/DELETE；`git push` 到任何远端；修改 labels、assignees、reviewers、milestones。

原因有三层：一是课程要求可复核的只读证据，任何写操作都会改变被观察对象；二是 `AI_POLICY.md:29-32` 把责任放在人类身上，禁止完全自主 agent 提交；三是维护者社区对噪声极敏感，自动化评论会直接损害贡献者声誉。练习可以要求你“写出准备提交的 issue/PR 描述草稿”，但只放在本地文件，不发送。

## 2.4 源码落点

| 锚点 | 内容 | 在本章的作用 |
|---|---|---|
| `CONTRIBUTING.md:91-135` | Issue lifecycle 与五个状态标签 | triage / actionable 的规则源 |
| `CONTRIBUTING.md:136-207` | PR lifecycle、阶段表、pre-conditions、stale | PR 状态机与关闭条件 |
| `CONTRIBUTING.md:175-177` | `in progress`/`ready for review` 由 bot 管理；标签是事实来源 | 不要手动加标签 |
| `CONTRIBUTING.md:179-191` | `ready for review` 条件；过 automated review 不等于 land | review 前置条件 |
| `CONTRIBUTING.md:193-199` | 三条 pre-conditions 与 AI policy | PR 是否会被关闭 |
| `CONTRIBUTING.md:203-204` | 60 天无更新 → `Stale`，30 天后关闭 | stale 规则 |
| `CONTRIBUTING.md:208-217` | Current status：哪些自动化仍 in progress | 区分设计与实际 bot 行为 |
| `CONTRIBUTING.md:218-228` | 常见关闭原因 | 为什么 PR 被关闭 |
| `CONTRIBUTING.md:638-671` | `[no-ci]`、stack < 10 与 CI 资源 | stack 与 CI 预算 |
| `CONTRIBUTING.md:672-690` | `@pytorchbot merge`、stack land/revert、`gh stack` 注意 | 落地与回滚语义 |
| `CONTRIBUTING.md:702-716` | GreenLight 适用作者、规则、Stale 跳过、2000 行/200 文件限制 | 自动批准边界 |
| `CONTRIBUTING.md:457-466` | 个人责任、必须关联 actionable issue、feature 先开 issue | 贡献前规则 |
| `AI_POLICY.md:5-12` | AI 内容披露、围栏、人类解释 | AI 披露要求 |
| `AI_POLICY.md:14-18` | 不要贴未审阅 AI 文本回复 | 讨论质量 |
| `AI_POLICY.md:20-27` | 提交前读代码、简化、未就绪用 draft | PR 提交要求 |
| `AI_POLICY.md:29-32` | 人类负责；不接受完全自主 agent | 本课禁止自动提交的硬约束 |
| `OWNERSHIP.yaml:1-30` | 单一事实来源、生成命令、planned_labels、label_parents | ownership 总说明与标签树 |
| `OWNERSHIP.yaml:123-124` | `module: vmap`→`module: functorch`；`module: c10d`→`oncall: distributed` | 标签父规则示例 |
| `OWNERSHIP.yaml:146-200` | CODEOWNERS sections | 路径所属 section |
| `OWNERSHIP.yaml:207-218` | `functorch` ownership 组、owners 与跨路径 | 路由与 owner 示例 |
| `OWNERSHIP.yaml:219-220` | 单文件额外 owner 语法 | 精确路径覆盖 |
| `OWNERSHIP.yaml:248` | `torch/_functorch/aot_autograd.py` owner | 单文件 owner 示例 |
| `.github/PULL_REQUEST_TEMPLATE.md:1-11` | draft 提示与提交检查表 | PR 描述模板 |
| `.github/PULL_REQUEST_TEMPLATE.md:16-35` | Linked issue/Supported by、BC、Summary、Agent details | 字段与 AI 披露位置 |
| `.github/label_to_label.yml:22-26` | `good first issue`→`actionable`；label_parents 生成标记 | 标签树实际输出（label bot 只作用于 issue） |
| `tools/linter/adapters/pytorch_labels.json:12,28,563,751` | 存在 `Stale`、`actionable`、`no-stale`、`triaged` | 标签池校验 |

## 2.5 可跑实验

所有命令均为只读，运行目录 `/data/pytorch`，输出为 2026-12-30 实测；PR 快照会随时间变化。

### 实验 A：核对流程锚点与关键规则

```bash
cd /data/pytorch
rg -n '^### Issue lifecycle|^### PR lifecycle|^\*\*Stale PRs\*\*|^### Current status|^## Merging your Change|^## GreenLight|^\*\*Pre-conditions\*\*' CONTRIBUTING.md
```

实测输出：

```text
91:### Issue lifecycle
136:### PR lifecycle
193:**Pre-conditions**:
203:**Stale PRs**: PRs without any update for 60 days get the `Stale` label and are closed 30 days later. PRs labeled `high priority` or `no-stale` are exempt.
208:### Current status
672:## Merging your Change
702:## GreenLight
```

再查看 PR 阶段表与 pre-conditions 原文：

```bash
cd /data/pytorch
nl -ba CONTRIBUTING.md | sed -n '168,175p;195,204p'
```

实测输出：

```text
   168	| Draft | (GitHub draft) | Author | Mark the PR as ready for review once the description and code are ready to be looked at. |
   169	| Ready | | Triage bot, or a maintainer if the bot fails or the PR has `no automated triage` | PRs that do not meet pre-conditions (detailed below) are closed. Otherwise one reviewer per module or team is assigned and `triaged` is added. |
   170	| Triaged | `triaged` | Bot | The bot adds `in progress`, even if the PR is already approved. This starts the automated review, unless the PR has `no automated review`. |
   171	| In progress | `in progress` | Author | Iterate until the PR meets the `ready for review` criteria below. With the `no automated review` label, this step is skipped. Adding that label also withdraws the automated review's change requests. |
   172	| Ready for review | `ready for review` | Assigned reviewers | An assigned reviewer does the full review. If significant changes are needed, they request changes and the PR goes back to `in progress`, unless it has `no automated review`. Opted-out PRs stay `ready for review` while the author addresses the feedback. |
   173	| Accepted | (approved review) | Author | Fix all CI failures and comment `@pytorchbot merge`. |
   174	
   175	The `in progress` and `ready for review` labels are managed by bots: authors should not add them by hand.
   195	- the PR is linked to an issue labeled `actionable` OR
   196	- the author has write access to the repo OR
   197	- the author names the maintainer who pre-approved the change (see the "Supported by" line of the [PR template](.github/PULL_REQUEST_TEMPLATE.md))
   198	
   199	The PR must follow the [AI policy](AI_POLICY.md).
   200	
   201	**GreenLight**: PRs from authors listed in [`.github/merge_rules.yaml`](.github/merge_rules.yaml) can also be approved directly by [GreenLight](#greenlight).
   202	
   203	**Stale PRs**: PRs without any update for 60 days get the `Stale` label and are closed 30 days later. PRs labeled `high priority` or `no-stale` are exempt.
   204	Remove the `Stale` label (or ask a maintainer to) if the PR is still active.
```

### 实验 B：读 `OWNERSHIP.yaml` 与标签生成规则

```bash
cd /data/pytorch
rg -n '^  - name: functorch|^  "module: vmap"|/torch/_functorch/aot_autograd.py|"module: dynamo": "oncall: pt2"' OWNERSHIP.yaml
nl -ba .github/label_to_label.yml | sed -n '22,32p'
```

实测输出：

```text
26:  "module: dynamo": "oncall: pt2"
123:  "module: vmap": "module: functorch"
208:  - name: functorch
248:      - /torch/_functorch/aot_autograd.py: [bdhirsh, aorenste]
    22	- any:
    23	  - "good first issue"
    24	  then:
    25	  - "actionable"
    26	# BEGIN label_parents rules, generated from OWNERSHIP.yaml by scripts/codeowners/generate_codeowners.py
    27	- any:
    28	  - "module: dynamo"
    29	  - "module: inductor"
    30	  - "module: pt2-dispatcher"
    31	  - "oncall: export"
    32	  - "module: compiled autograd"
```

这段输出对应本章 2.3.4：`OWNERSHIP.yaml:123` 的父子标签、`:208-218` 的 functorch 组、`:248` 的单文件 owner，以及 `.github/label_to_label.yml` 由 generator 生成的规则。

### 实验 C：AI policy 与标签池核对

```bash
cd /data/pytorch
nl -ba AI_POLICY.md | sed -n '5,12p;29,32p'
rg -n '"Stale"|"actionable"|"triaged"' tools/linter/adapters/pytorch_labels.json
```

实测输出：

```text
     5	*AI-generated content in comments, issues, or PRs must be clearly disclosed and
     6	contained*, either under a section heading that labels it as AI-generated (e.g.
     7	the PR template's "Agent details" section) or in a code or quote block.
     8	AI-generated content must
     9	be accompanied by human commentary explaining its relevance. For example:
    10	"Codex produced the following analysis: `<insert codex output here>`, so I
    11	believe that \<insert human analysis here\>". The only exceptions to this rule
    12	are the pytorchbot automations.
    29	All contributions should involve a human who understands and can take
    30	responsibility for the work produced with AI assistance. *We do not accept
    31	contributions created by fully autonomous agents*, and we may close pull requests
    32	that appear to have been generated without meaningful human involvement.
12:  "Stale",
28:  "actionable",
751:  "triaged",
```

### 实验 D：`gh pr view 210436` 的失败路径与只读替代

见 2.3.6 的三次命令与真实输出：

1. 裸 `gh pr view 210436` → GraphQL `projectCards` 弃用错误，退出码 1；
2. `gh pr view 210436 --json ... --jq ...` → PR 元数据 JSON；
3. `gh pr view 210436 --json body ...` 与 `comments,reviews,commits` 计数 → 描述与互动量。

这个实验的教学点：**命令失败时先判定是工具/接口边界，还是对象不存在**；换只读查询路径并记录实际输出，不要把失败包装成结论，也不要为了“让它工作”去写远端。

## 2.6 Review / 贡献视角

从维护者视角看一个 PR，先做协议检查，再看代码：

1. **入口条件**：有没有 `actionable` issue 或 pre-approval（`CONTRIBUTING.md:195-197`）；没有会被 triage 关闭。
2. **阶段**：是否 draft / `ready for review`、是否被 bot 管理标签；作者手改 `in progress`/`ready for review` 会打乱状态机（`:175`）。
3. **AI 披露**：是否有 section/围栏与人类解释（`AI_POLICY.md:5-12`）；`Summary (human written only)` 不能用 AI 段落替代（PR 210436 的 Summary 仍是 TODO）。
4. **描述与测试**：Linked issue / BC-breaking / Summary / Agent details 是否齐全（`.github/PULL_REQUEST_TEMPLATE.md:16-35`），测试计划是否给可执行命令与结果（Ch 20/23）。
5. **owner 与状态**：用 `OWNERSHIP.yaml` 查组与标签树；60 天无更新会 stale；stack < 10；`[no-ci]` 只用于迭代。
6. **GreenLight**：只有 `.github/merge_rules.yaml` 列出的作者且路径完全匹配时才可能自动 approve；超过 2000 行或 200 文件自动拒绝（`CONTRIBUTING.md:704-714`）。

贡献者视角的“PR 提交前 60 秒检查”：

```text
[ ] 关联 issue 标了 actionable，或维护者在 Supported by 行 pre-approve
[ ] 标题/描述是英文、简洁、human written summary；AI 内容在 Agent details 且有人类解释
[ ] BC-breaking? 填 No 或给迁移路径
[ ] 测试命令真实跑过，写清旧代码失败/新代码通过（或说明 guided）
[ ] 改动路径的 OWNERSHIP 组/标签已核对；必要 reviewer 已列出
[ ] 没有 Stale；stack < 10；CI 失败已看 Dr. CI 归因
```

## 2.7 踩雷集锦

1. **错误直觉：有 issue 或 `good first issue` 就能开 PR。**
   正确认识：非写权限作者需要 issue 带 `actionable`（或维护者在 `Supported by` 行 pre-approve），否则 triage 会关闭（`CONTRIBUTING.md:195-197,222`）。`.github/label_to_label.yml:22-25` 会自动从 `good first issue` 加 `actionable`，但 `actionable` 仍意味着“细节足够写好 PR，且维护者愿意 review”（`CONTRIBUTING.md:122`）——还要看 assignee 与设计是否收敛。

2. **错误直觉：PR 标签里有 `Merged` 就代表已经合并。**
   正确认识：PR 210436 的标签列表包含 `"Merged"`，但只读快照显示 `state: "CLOSED"`、`mergedAt: null`、带 `GL/superseded`。判断落地要看 `mergedAt` 与 commit 是否在 main，标签只是流程信号。

3. **错误直觉：`Stale` 只会出现在 issue 上。**
   正确认识：PR 60 天无更新也会得到 `Stale`，30 天后关闭；`high priority`/`no-stale` 豁免，GreenLight 也会跳过 `Stale`（`CONTRIBUTING.md:203-204,714`）。

4. **错误直觉：在 `Agent details` 里写了“AI 生成”就满足 AI policy。**
   正确认识：还需要人类评论解释相关性、人类读懂并简化代码、以及对整体负责；`Summary (human written only)` 不能用 AI 文本替代（`AI_POLICY.md:5-12,20-32`）。完全自主 agent 的 PR 不被接受（`:29-32`）。

5. **错误直觉：`gh pr view` 失败说明 PR 被删了，或者可以直接改用写操作试。**
   正确认识：本机裸 `gh pr view 210436` 因 GraphQL `projectCards` 弃用而失败（exit 1），换 `--json` 只读查询即可；永远不要用写命令来“排查”。

6. **错误直觉：stack 里每个 PR 都会独立跑 CI，所以 stack 越长越省事。**
   正确认识：每个 PR 每次 push 都跑 CI；`CONTRIBUTING.md:663-670` 要求 stack < 10，超过会触发 automated review changes/CI 失败；`[no-ci]` 只适合迭代，且要在标题移除后 push 才恢复。

## 2.8 进阶层

### 读一份 PR 元数据的“证据顺序”

面对任何 PR，按这个顺序读，避免被单个字段带偏：

```text
1. state + mergedAt + commit 是否在 main（最终事实）
2. linked issue + actionability / pre-approval（是否满足入口条件）
3. labels（流程位置：triaged / in progress / ready for review / Stale / GL/*）
4. reviews + comments（谁在什么阶段说了什么；是否会重新进入 in progress）
5. changed files 的 OWNERSHIP 路径与 owner（路由是否正确）
6. body：BC、human summary、Agent details、test plan（是否可 review）
7. CI / Dr. CI 归因（失败是否与 PR 相关）
```

这与 `CONTRIBUTING.md:166-191` 的阶段表一一对应：labels 告诉你当前阶段，pytorchbot 的第一条评论（`:177`）展示状态、CI 结果、doc preview 等。不要把 body 里的单句声明当作“已通过”，也不要把旧标签当作当前状态。

### 标签树与 triage 自动化

`OWNERSHIP.yaml` 不只是 owner 列表，它同时决定：

- `label_parents` 生成的 `.github/label_to_label.yml` 规则（label bot 只应用于 issue，见 `.github/label_to_label.yml:1-2`）；
- CODEOWNERS section 顺序与自动 PR triage 请求的 reviewer；
- `tools/linter/adapters/pytorch_labels.json` 中的合法标签名（改 `OWNERSHIP.yaml` 若引入不存在的标签会失败）。

维护者排 triage 时，常见问题是“标签对了但 owner 没被请求”或“模块标签对但父 oncall 没加”。读 `OWNERSHIP.yaml:1-30` 与生成物，可以判断是 generator 没重跑、标签不在 `pytorch_labels.json`，还是 Current status 里尚未落地的自动流程（`CONTRIBUTING.md:208-217`）。

### GreenLight 的边界

`CONTRIBUTING.md:702-716` 的 GreenLight 是独立于 PR lifecycle automated review 的自动审批器：

- 只对 `.github/merge_rules.yaml` 列出的作者生效，且一条规则要覆盖 PR 改动的全部文件；
- 不 review draft、有 unresolved requested changes、或已被 `merge_rules.yaml` 作者 approve 的 PR；
- 超过 2000 行或 200 个文件的 diff 自动拒绝；`Stale` PR 被跳过；
- 即使 GreenLight approve，仍需作者执行 `@pytorchbot merge`；如果 approval 是唯一授权，merge 会等 GreenLight 对当前 commit 的批准，stack merge 会检查每个被 land 的 PR（`:710`）；
- 被 revert 的 PR，GreenLight 会撤销 approval 且不再重审，re-land 必须人工 approve（`:714`）。

这说明“自动化”并没有取消人类责任，反而把人类审批集中到高风险/不可自动判断的边界上。

## 动手练习

目标：针对只读快照 PR `210436`，写一份不发送到 GitHub 的“PR 协议审查草案”。

1. 运行 2.3.6 的只读命令，记录：`state`、`mergedAt`、labels、changedFiles/additions/deletions、comments/reviews/commits 数量。
2. 对照 `CONTRIBUTING.md:195-199`，判断它满足哪条 pre-condition、还缺什么（只读查看关联 issue `#192126`，不评论）。
3. 对照 `AI_POLICY.md:5-12` 与 `:29-32`，指出 body 中哪些合规、哪些会被 reviewer 追问（提示：`Summary (human written only)` 还是 TODO）。
4. 用 `OWNERSHIP.yaml` 查 `torch/_dynamo` 相关路径的 ownership 组与父标签，说明 `module: dynamo` 会带出什么父标签。
5. 用 2.6 的检查清单写 10 行以内的 review 前反馈草稿，每条都有 `file:line` 或命令输出依据；明确写“本草案不会提交到 GitHub”。

验收标准：不执行任何 GitHub 写命令；区分“标签”“state/mergedAt”“body 声明”三类证据；流程引用都来自已核对的源码行号；能解释 `gh pr view 210436` 失败原因与替代只读命令。

## 本章重点整理

- Issue 状态由五个模块级标签决定：`needs reproduction`、`needs research`、`needs design`、`actionable`、`won't fix`；`actionable` 才允许非写权限作者开 PR（`CONTRIBUTING.md:117-123,195`）。
- PR 状态机：Draft → Ready → triaged → `in progress` → `ready for review` → Accepted → `@pytorchbot merge`；`in progress`/`ready for review` 由 bot 管理（`:166-177`）。
- `ready for review` 需要 automated review 无 blocking、CI 完成且 Dr. CI 归类无关、维护者评论已处理；过 automated review 不等于 land（`:179-191`）。
- Stale：PR 60 天无更新打 `Stale`，30 天后关闭；`high priority`/`no-stale` 豁免（`:203-204`）；stack < 10（`:661-671`）。
- `OWNERSHIP.yaml` 是路径/标签/owner 的单一事实来源；改后要 regenerate，否则 `CODEOWNERS_GENERATED` lint 失败（`:1-4`）。
- AI 政策：披露 + 围栏 + 人类解释；未审阅 AI 文本不回复；未就绪用 draft；人类负责、不接受完全自主 agent（`AI_POLICY.md:5-32`）。
- `gh pr view 210436` 裸命令因 GraphQL `projectCards` 弃用失败；`--json` 只读输出显示 `state=CLOSED`、`mergedAt=null`、`GL/superseded`、3 文件 +52/-20、9 comments/2 reviews/2 commits（2026-12-30 快照）。
- 本课全程禁止写 GitHub；凭据存在不等于允许写。

## 自我检核

- [ ] 我能画出 issue 与 PR 两条状态机，并说出每一步谁推动、看哪个标签。
- [ ] 我能解释 `actionable` 的完整含义，以及非写权限作者开 PR 的三条 pre-condition。
- [ ] 我能解释 `in progress` 与 `ready for review` 为什么不能手加，以及 automated review 的通过条件。
- [ ] 我能说出 Stale 的 60/30 天规则、豁免标签与它对 GreenLight 的影响。
- [ ] 我能用 `OWNERSHIP.yaml` 查一个路径的 owner、标签父规则与 section，并说明 generator 关系。
- [ ] 我能引用 `AI_POLICY.md:5-12,29-32` 判断一段 PR 描述是否合规。
- [ ] 我能复现 `gh pr view 210436` 的失败与 `--json` 成功，并解释为什么标签 `Merged` 不等于落地。
- [ ] 我能列出本课禁止的所有 GitHub 写操作，并说明为什么。

## 延伸阅读

- **[PyTorch `CONTRIBUTING.md:82-228`](/data/pytorch/CONTRIBUTING.md)**：读完 Issue/PR Workflow 全文，对照本章的流程图与阶段表；这是所有流程问题的第一手依据。
- **[PyTorch `AI_POLICY.md:1-32`](/data/pytorch/AI_POLICY.md)**：精读披露、人类解释、draft 与禁止完全自主 agent；与 PR 210436 的 Agent details 对照，理解什么合规、什么仍会被追问。
- **[PyTorch `OWNERSHIP.yaml:1-30`](/data/pytorch/OWNERSHIP.yaml)**：读生成规则与 `label_parents` 设计，再对照 `.github/label_to_label.yml:22-32` 看生成结果；理解 owner 路由与标签树。
- **[PyTorch `.github/PULL_REQUEST_TEMPLATE.md`](/data/pytorch/.github/PULL_REQUEST_TEMPLATE.md)**：逐字段对照本章 2.6 的检查清单，尤其是 Linked issue / BC / Summary / Agent details。
- **[PyTorch `CONTRIBUTING.md:638-716`](/data/pytorch/CONTRIBUTING.md)**：读 `[no-ci]`、stack 限制、`@pytorchbot merge`/revert、GreenLight；把“何时能自动化、何时必须人类”串起来。

→ [Ch 03 构建、代码生成与测试入口](./03-build-codegen-and-test-entrypoints.md)
