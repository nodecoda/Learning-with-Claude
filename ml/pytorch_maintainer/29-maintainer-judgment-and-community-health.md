# Ch 29 — 维护者判断力与社区健康：不是“守门”，是让系统持续可演进

> **目标**：把“会写正确补丁”升级为“能做项目级决策”：在所有权、RFC、BC、安全、oncall、冲突处理与 reviewer 负荷之间做取舍，知道什么时候该合、该拆、该拒、该 revert，以及怎样让社区不靠少数人透支。
>
> **环境/基线**：`/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）中的 `OWNERSHIP.yaml`、`CONTRIBUTING.md`、`AI_POLICY.md`、`CODE_OF_CONDUCT.md`、`torch/REVIEW.md`、`test/REVIEW.md`；GitHub 只读快照（2026-12-30）仅用于观察公开状态，不代表项目官方指标。
>
> **前置**：[Ch 02 Issue/PR 生命周期](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 22 向后兼容与弃用](./22-backward-compatibility-and-deprecation.md)、[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)。

---

## 29.1 维护者不是“最终裁判”，而是四个账本的管家

一个 PR 合进去，表面上是代码变化；对项目来说，它同时改变四本账：

```text
             ┌──────────────────────────────────────────┐
             │             维护者的四个账本              │
             └──────────────────────────────────────────┘
                 │             │             │
        ┌────────▼───┐  ┌──────▼─────┐  ┌────▼────────┐  ┌──────────────┐
        │ 正确性账本 │  │ 兼容性账本 │  │ 容量账本     │  │ 社区账本      │
        │ 语义/不变量│  │ BC/ABI/格式│  │ CI/oncall/   │  │ 信任/归属/    │
        │ 跨后端一致 │  │ 弃用/迁移  │  │ reviewer 时间│  │ 新人/冲突     │
        └────────────┘  └────────────┘  └─────────────┘  └──────────────┘
```

- **正确性账本**：行为是否符合文档/数学/跨后端契约？测试是否证明旧代码错、新代码对？
- **兼容性账本**：会不会破坏用户代码、序列化文件、C++ ABI、编译器缓存、下游项目？迁移路径是什么？
- **容量账本**：CI 要跑多久？新增测试占多少 shard？谁长期维护？oncall 是否会被噪音淹没？
- **社区账本**：贡献者是否被尊重、是否理解决定、是否愿意再来？review 是否集中在少数人身上？

只盯正确性的维护者会不断合并“技术上对、项目上不可持续”的 PR；只盯容量的维护者会拒绝一切变化；只盯社区账本的维护者会放过错误。判断力就是知道**当前这个决定，最该保护哪本账，其他账怎么补偿**。

## 29.2 先建立直觉：一个决定要过四道门

```text
提议
  │
  ├─① 可逆吗？
  │   ├─ 可逆（小修/测试/文档）→ 低门槛，快速 review + 可 revert
  │   └─ 不可逆（公共 API/默认行为/序列化格式/ABI）→ 高门槛，要设计讨论
  │
  ├─② 爆炸半径多大？
  │   ├─ 单个后端/单函数 → 局部测试 + owner review
  │   └─ 全仓库默认路径 → 多团队 review + 迁移/灰度
  │
  ├─③ 证据够吗？
  │   ├─ 复现 + 失败测试 + 测试矩阵 → 可进入 review
  │   └─ 只有“我觉得更快/更干净” → 退回补证据
  │
  └─④ 谁承担长期成本？
      ├─ 有 owner、有测试、有监控 → 可以合
      └─ 只有作者热情、无维护计划 → 先设计/RFC 或拒绝
```

四道门里，**①和②决定流程重量，③决定是否该继续讨论，④决定是否该合**。不要用同一套门槛处理所有 PR：文档 typo 和序列化格式变更不应该走同一条流水线。

## 29.3 所有权：先找 owner，再谈设计

PyTorch 的路径所有权写在 `OWNERSHIP.yaml`，并由脚本生成 `CODEOWNERS` 和标签父子关系。文件头写得很清楚：

- `ownership` 的每个条目是一个 label group：`name`、labels、owners、paths；
- `label_parents` 把 label 组织成树，例如 `module: inductor` 的父标签是 `oncall: pt2`；
- 有 owner 的路径会进入 Auto PR Triage 的 reviewer 请求；裸路径是注释规则；
- 修改后要重新生成（`python scripts/codeowners/generate_codeowners.py` 或 `spin fixlint`），否则 `CODEOWNERS_GENERATED` lint 会失败。

这意味着维护者的第一个动作通常不是“看 diff”，而是**看它落在谁拥有的路径、属于哪个 oncall、谁应该被请求 review**。一个 PR 如果跨了多个 owner，review 成本会立刻上升；如果只碰一个模块，路由清楚得多。

```text
模块标签            父标签              典型路径/主题
────────────────────────────────────────────────────────
module: dynamo      oncall: pt2         torch/_dynamo/**
module: inductor    oncall: pt2         torch/_inductor/**
module: c10d        oncall: distributed torch/csrc/distributed/c10d/**
module: fsdp        oncall: distributed torch/distributed/fsdp/**
module: serialization —                   torch/serialization.py
```

维护者要避免两种极端：

1. **只看代码不看 owner**：改到别人长期维护的子系统，却没有对方参与，合进去后没人接得住；
2. **把 owner 当否决权**：owner 的责任是保护不变量和可维护性，不是阻止所有外来改动；如果 owner 长期不响应，需要通过 oncall/其他维护者升级，而不是让贡献者无限等待。

## 29.4 何时需要 RFC / 设计讨论

不是所有 PR 都要 RFC。判断标准可以写成下面这张表：

| 改动类型 | 是否需要设计讨论 | 典型形式 |
|---|---|---|
| 修 bug、补测试、错误信息、文档 | 通常不需要 | 直接 PR，链接 `actionable` issue |
| 单函数小优化、内部实现重构 | 通常不需要，但要有 benchmark/测试 | PR + 性能证据 |
| 新公共 API、新默认行为、跨后端语义变化 | 需要 | issue + design doc / RFC |
| 序列化格式、checkpoint 兼容、ABI | 需要，且要 BC/迁移计划 | 设计文档 + 多轮 review + release 协调 |
| 删除/弃用公共 API | 需要，按弃用流程 | deprecation warning + 迁移文档 + 移除 PR |
| 新后端/大子系统重构 | 需要，通常跨团队 | RFC / dev-discuss / roadmap + owner 支持 |

维护者的判断不是“我喜不喜欢这个设计”，而是：

- 这个决定是否**不可逆**？
- 是否影响**下游项目**或**外部贡献者**？
- 是否需要**多个 owner/团队**共同承诺维护？
- 是否有**更小的替代方案**（先做内部实验、先加可选开关、先改文档）？

一个实用原则：**能通过内部实现/可选开关验证的，先不要改默认行为；能通过弃用周期过渡的，不要直接删除；能拆成 stack 的，不要塞进一个巨 PR。**

## 29.5 BC、revert 与“先恢复绿色”

PyTorch 的 PR 模板强制写 `BC-breaking?`；`CONTRIBUTING.md` 的 PR lifecycle 要求外部 PR 链接 `actionable` issue；`AI_POLICY.md` 要求人类对内容负责。这些不是形式，而是把“不可逆决策”提前暴露。

维护者面对回归时的优先级通常是：

1. **先恢复主分支/CI 绿色**：revert 不是失败，是控制爆炸半径的工具；
2. **保留证据**：把失败日志、复现、受影响测试贴到 PR/issue；
3. **再讨论修复**：是补丁逻辑错、测试假绿、还是漏了某个 dispatch key/后端？
4. **最后决定是否 reland**：reland 要带“为什么上次失败、这次如何证明不再失败”。

`ch 26–28` 的真实案例都能看到这种文化：有的 commit 是 `[reland]`，有的 PR 描述直接写 “This is prepping for…”、“Confirmed on stock PyTorch 2.12.0”；有的改动虽然小，也明确写 `BC-breaking? Yes` 和迁移步骤。维护者判断一个 PR 是否成熟，不只看它是否通过 CI，还看它是否**知道自己在改变什么契约**。

### 29.5.1 序列化：为什么 allowlist 变更要“最大严格度”

`torch/REVIEW.md` 把 `weights_only` allowlist 单独列为高严格 review 区域。原因很具体：

- `torch.load(weights_only=True)` 是加载**不可信 checkpoint** 的安全边界；
- 一个 allowlist 条目会让攻击者通过 pickle 的 `REDUCE`/`NEWOBJ`/`BUILD` 等路径，以任意参数调用被允许的全局对象；
- 构造函数、`__new__`、`__setstate__`、属性 setter、甚至 `__repr__`/`__hash__` 都可能触发文件读取、网络、环境变量或信息泄露；
- `add_safe_globals` 还会改变**进程级**状态，影响之后所有 `torch.load`。

所以维护者需要的不是“作者说安全”，而是：

- 你读过这个对象及其基类、被调用函数的完整实现吗？
- 所有可达路径是否只做内存数据处理？
- 是否有本地 `safe_globals([...])` 的替代方案？
- 测试是否覆盖了恶意/边界输入？

这类判断是维护者判断力的典型：**代码只有几行，但风险是进程级、不可逆的**。同理，`test/REVIEW.md` 的硬件分类规则看起来繁琐，但它保护的是 CI 容量与设备泛化，不是“形式主义”。

## 29.6 Oncall、分诊与自动化：维护者如何对抗噪音

PyTorch 的 issue/PR 量太大，维护者不可能逐条精读。`CONTRIBUTING.md` 的 workflow 和 `OWNERSHIP.yaml` 的标签树，本质上是一套**注意力路由器**：

- 新 issue 先走 triage，决定是否 `actionable`、属于哪个模块、是否需要设计讨论；
- 自动 PR triage 按路径请求 owner，减少“没人看”的 PR；
- `Stale` 机制清理长期无更新的 PR；
- 大量 `DISABLED test` issue 由机器人/CI 产生，维护者要识别哪些是真实产品 bug，哪些是测试基础设施噪音；
- ghstack/stack 让一批相关 PR 一起落地，也带来批量关闭、`Merged` 标签等特殊口径。

维护者面对自动化的原则：

1. **自动化负责路由，不负责判断**：bot 可以加标签、请求 reviewer，但不能替代人类对语义/BC/安全的判断；
2. **不要让噪音淹没信号**：如果一个模块的 issue 大多是自动生成/重复，维护者要改进模板、去重、批量处理，而不是逐条回复；
3. **给贡献者明确的下一步**：`needs design`、`actionable`、`won't fix`、`duplicate` 都要有理由和后续路径；
4. **保留人类决策记录**：为什么标 `won't fix`、为什么拒绝一个 API、为什么选择 A 而不是 B，应该能在 issue/PR/design doc 里找到。

## 29.7 Review 文化：怎样说“不”，又让人愿意再来

维护者每天都要拒绝。拒绝方式决定社区能否持续：

- **对事不对人**：说“这个改动会破坏 X 不变量/BC/测试矩阵”，而不是“这个想法不行”；
- **给出可执行路径**：需要什么证据、改哪一层、先讨论哪个 issue、找哪位 owner；
- **区分 blocking 与 nit**：正确性/BC/安全/测试缺口是 blocking；命名偏好/风格建议是 nit，不能无限扩大；
- **承认不确定性**：你看不出问题时，说“我不确定这里是否覆盖了 X，能否补一个测试/解释”，而不是假装权威；
- **必要时升级**：owner 之间意见冲突时，找 oncall/模块维护者/设计 doc 决策，不把贡献者夹在中间；
- **公开 credit**：合并后感谢贡献者、reviewer、测试/复现提供者；AI 辅助要按政策披露。

`CODE_OF_CONDUCT.md` 是底线：维护者有责任维护无骚扰、尊重差异的协作环境；遇到人身攻击、骚扰、隐私泄露，要按 enforcement 流程处理，而不是在技术讨论里“各打五十大板”。


## 29.8 值班、发布与安全：维护者的“事故面”

平时讨论看的是“这个 PR 好不好”；事故期间看的是“爆炸半径多大、多久恢复、证据是否完整”。维护者需要把两者分开：事故期先止血，事故后再复盘设计。PyTorch 的发布与安全文档把很多边界写成了明确条款，值得逐条读。

### 29.8.1 从 CI 红灯到 postmortem 的值班 SOP

```text
CI/用户报告红灯
  │
  ├─① 确认影响面：main 全红？单 shard？单平台？单 commit？是否已发布？
  ├─② 找“最后一个好提交”：git bisect / CI 历史 / commit 时间窗
  ├─③ 快速决策：revert / 前滚修复 / 禁用测试 / 暂时关闭功能
  ├─④ 通知与跟踪：PR 贴失败日志，issue 标 owner/oncall，说明当前状态
  └─⑤ 复盘：根因、检测缺口、测试缺口、流程缺口，而不是只写“人为失误”
```

几个维护者动作要形成纪律：

- **先把“可复现”放在“谁写坏了”之前**。缺少复现时，争论只会制造防御心理。
- **revert 优先于长时间猜测**。如果影响 main 或 release，先恢复绿色，再让作者带证据 reland；reland PR 要引用被 revert 的 commit 与失败日志。
- **不要静默禁用测试**。禁用必须带 issue、owner、原因和重新启用的条件；否则“临时禁用”会变成永久盲区。
- **区分 flaky 与真失败**。flaky 测试需要单独治理（重跑、隔离、修根因），不能把所有红灯都归为基础设施；也不能把真回归当作 flaky 反复 rerun。
- **事故沟通要写状态而非情绪**：当前影响、已知事实、正在做什么、下一次更新时间、需要谁决策。

下面是一个“值班记录”模板，比口头同步更容易在异步社区里交接：

```text
Incident: main inductor cpu shard fails on test_neg_abs_int_min_wraps
Started: 2026-12-22 09:20 UTC
Impact: main CI (inductor/cpu), no released binary affected
Suspect: 8ec4aa6ac05 ([inductor][cpu] Wrap neg and abs...)
Evidence: 3 consecutive failures on shard X; local repro with gcc 13
Action: revert 8ec4aa6ac05, open issue #NNNNN, notify module: inductor
Next update: 2026-12-22 10:00 UTC by oncall
```

### 29.8.2 安全披露：公开 issue 不是默认入口

`SECURITY.md:13` 把安全漏洞的报告入口指向 GitHub Security Advisories，而不是普通 issue；并且 `SECURITY.md:23` 明确列出一批“看起来像安全、实际按普通 bug 处理”的类别，例如错误输入导致的崩溃/越界、数值精度差异、内部 `_` 函数、资源型 DoS、本地缓存信任、反序列化对象的后续使用等。这一区分对维护者很重要：

- **不要把可利用边界问题公开成 issue**：可能触发未修复漏洞的细节扩散；先走私密 advisory。
- **也不要把所有崩溃都升级为安全事件**：`SECURITY.md` 说明这类问题通常是普通 bug，按普通 issue 跟踪，避免安全流程被噪音淹没。
- **不要承诺错误的 backport 口径**：`SECURITY.md:91` 写明安全修复只应用到当前 release，不向旧版本 backport；如果用户用的是旧版本，维护者要解释升级路径，而不是私下承诺补丁。
- **CI/CD 本身也是安全边界**：`SECURITY.md:95` 面向修改 workflow/build system 的贡献者与 reviewer，说明为什么 PR 审批、受保护分支、merge bot、sccache、Docker 镜像、ephemeral runner 和发布 secrets 都需要严格审查。`SECURITY.md:110` 特别列出发布流水线的安全原则：冷启动构建、ephemeral runner、受保护的上传环境、不把发布凭据放进 repo secrets。

一个 PR 如果修改 `.github/workflows/**`、构建脚本、发布脚本或下载链路，reviewer 的问题会从“逻辑对不对”变成：

1. 这个改动能否让不可信 PR 获得额外权限或读取 secrets？
2. 缓存/构建产物是否可能被投毒，并被后续发布或 CI 使用？
3. 上传步骤是否仍在受保护的 deployment environment 中执行？
4. 这个改动是否需要 security owner 或 release owner 共同 review？

### 29.8.3 Release、cherry-pick 与 patch release：不是“想合就合”

`RELEASE.md` 把发布拆成 cut branch、RC、health validation、cherry-pick、promote、patch release 等阶段。几个维护者必须知道的边界：

- **cherry-pick 不是自动回填**：`RELEASE.md:273` 起的流程要求针对 release 分支单独提 cherry-pick PR，再由 RelEng team review；`RELEASE.md:314` 还要求：如果被 cherry-pick 的 PR 后来被 revert，对应的 cherry-pick 也必须 revert，branch cut 之前的 revert 也要传播到 release 分支。
- **patch release 有准入门槛**：`RELEASE.md:379` 说明 patch release 是修复上一 minor 版本回归的维护版本；`RELEASE.md:385` 列出标准——是否破坏核心功能、是否有可行 workaround，文档问题通常不进入 patch release。
- **release 分支的改动要更保守**：main 上可以接受的实验性重构，放到 release 分支可能变成用户可见回归；维护者要问“这是回归修复，还是新功能/行为变化？”
- **release note 与 BC 说明要同步**：一个修复如果改变默认行为、错误类型或序列化格式，需要在 PR 描述与 release note 中写清楚，不能只藏在 commit message 里。

维护者在 release 期间最常见的三种错误是：把 main 的“顺手改进”塞进 cherry-pick、在没有复现和测试的情况下要求 backport、把 patch release 当作“补丁收集器”。正确姿势是把“是否影响已发布用户”作为第一问，再决定走向 main、release 分支还是下一个 minor。

## 29.9 社区健康：不要只看 merge 数

一个项目的健康度不能只用“合并了多少 PR”衡量。更值得看的指标：

| 维度 | 观察信号 | 风险 |
|---|---|---|
| Reviewer 负荷 | 多少 PR 只由少数人 review；首次 review 时间 | 少数人 burnout，review 成瓶颈 |
| 新人留存 | 第一次贡献后 90 天内是否再来 | 只吸引“一次性 PR” |
| 分诊质量 | `actionable` 比例、duplicate/stale 比例 | 噪音淹没真实需求 |
| CI 健康 | flaky 率、排队时间、shard 均衡 | 贡献者被迫反复 rerun |
| 决策透明度 | RFC/设计讨论是否公开、理由是否记录 | 贡献者觉得“黑箱” |
| 冲突处理 | 是否有升级路径、是否执行 CoC | 信任流失 |
| 维护者多样性 | 是否只有一家公司/一个团队 | 路线被单一利益绑定 |

维护者可以做的“社区健康动作”往往不显眼，但长期收益高：

- 给新贡献者**小而有反馈**的任务，而不是丢进几千行大重构；
- 把重复问题整理成 FAQ/模板，减少 reviewer 重复劳动；
- 对“by design” issue 写清理由和替代方案；
- 在 release/BC 讨论中提前通知下游；
- 对 AI 辅助贡献执行同一标准：人类理解、披露、可验证，不因为“是 AI 写的”就特殊对待，也不因为“是 AI 写的”就一刀切拒绝；
- 给 reviewer 减负：能自动化的 lint/格式/类型检查交给工具，人类时间留给语义与风险。

## 29.10 维护者如何做判断：几个可复用的问题

遇到争议时，维护者可以按顺序问：

1. **这是 bug、设计问题，还是文档问题？** 三者需要的证据不同。
2. **最小的可逆方案是什么？** 能不能先加可选开关/先改测试/先修一个后端？
3. **如果明天要 revert，代价是什么？** 可 revert 的改动可以先试，不可 revert 的改动要先设计。
4. **谁会在半年后维护它？** 没有 owner 的新抽象，通常不该合。
5. **测试是否证明了用户可见的行为？** 只测内部函数、不测真实入口，容易假绿。
6. **下游会不会被破坏？** 序列化、ABI、默认值、错误类型、性能合同都要考虑。
7. **我们是否在解决症状而不是不变量？** 如果每个调用点都要加 workaround，说明层次错了。
8. **社区是否理解这个决定？** 不理解的拒绝会变成不信任；理解后的拒绝才是共识。

这些问题不保证答案唯一，但能防止维护者被“实现细节”带走。

## 29.11 成为维护者：不是 commit 数，而是可信赖的判断

从贡献者到维护者，通常不是一次“晋升”，而是逐步承担更多责任：

```text
写小补丁 → 写回归测试 → 修同域 bug → review 别人的 PR
   → 分诊 issue → 写设计/RFC → 带新人 → 对模块长期健康负责
```

维护者看重的能力：

- **判断力**：知道何时该停、该拆、该拒、该升级；
- **证据习惯**：复现、测试、benchmark、BC 说明，不靠“我觉得”；
- **沟通**：把复杂问题写清，把拒绝说得可执行，把 credit 给出去；
- **可靠性**：答应 review 会回，遇到阻塞会升级，不在关键路径上消失；
- **跨团队协作**：尊重不同 owner/公司的目标，能找共同最小方案；
- **长期视角**：愿意做不性感的基础工作——测试稳定性、CI、文档、oncall、弃用清理。

AI 时代的额外要求：`AI_POLICY.md` 明确要求人类理解并负责，完全自主 agent 的贡献不被接受。维护者不是“反 AI”，而是要求**人类对语义、测试和长期后果负责**。你可以用 AI 帮你查源码、写初稿、跑实验，但最终提交必须经过你阅读、验证、简化和披露。

## 动手练习

1. 读 `OWNERSHIP.yaml` 的 `label_parents` 与 `ownership` 结构，选 3 个你感兴趣的路径，写出它们的 label、父 label、owner 和最近 90 天提交数（用 `git log --since=90.days -- <path> | wc -l`）。
2. 找 1 个真实 issue，判断它属于“直接修 / 需要设计讨论 / 应拒绝 / 信息不足”哪一类，并写出你的依据（引用 issue 评论/标签/源码行）。
3. 模拟一次 review 冲突：作者坚持“这是性能优化”，你担心 BC 和测试覆盖。写一段 5 句以内的回复，区分 blocking 与 nit，并给出可执行下一步。
4. 读 `torch/REVIEW.md` 的 `weights_only allowlist` 部分，列出 3 种“看起来无害、实际可能扩大攻击面”的 allowlist 变更。

## 本章重点整理

- 维护者管理四本账：正确性、兼容性、容量、社区；不同改动需要不同流程重量。
- 所有权不是否决权，而是路由与长期维护责任；先看 `OWNERSHIP.yaml` / `CODEOWNERS` / oncall。
- 不可逆改动（公共 API、默认行为、序列化格式、ABI）需要设计讨论和 BC/迁移计划。
- 回归时优先恢复绿色、保留证据、再讨论修复；revert 是控制爆炸半径的工具。
- 自动化负责路由，人类负责语义、BC、安全与社区判断。
- 社区健康取决于 reviewer 负荷、新人留存、分诊质量、CI 健康和决策透明度，不是 merge 数。
- 成为维护者的核心是可信赖的判断力与长期责任，不是 commit 数量。

## 自我检核

- [ ] 能用自己的话解释维护者的四本账，并举例说明冲突时如何取舍
- [ ] 能判断一个改动是否需要 RFC/设计讨论，依据是什么
- [ ] 能解释为什么 `weights_only` allowlist 的几行改动需要高严格 review
- [ ] 能说出至少 3 种维护者拒绝 PR 时应当提供的“可执行下一步”
- [ ] 能区分 blocking 评论与 nit，并知道如何升级冲突
- [ ] 能列出 3 个比“merge 数”更能反映社区健康的指标

## 延伸阅读

- **[PyTorch CODE_OF_CONDUCT.md](/data/pytorch/CODE_OF_CONDUCT.md)**：读 `Our Standards`、`Our Responsibilities`、`Enforcement`；理解维护者在行为规范上的责任与升级路径。
- **[PyTorch OWNERSHIP.yaml](/data/pytorch/OWNERSHIP.yaml)**：读文件头、`label_parents`、`ownership`；这是路径/标签/owner 的单一事实来源。
- **[PyTorch CONTRIBUTING.md](/data/pytorch/CONTRIBUTING.md)**：重点读 `Issue lifecycle`、`PR lifecycle`、`Current status`、`Why was my issue or PR closed?`；看流程如何把判断变成可执行状态。
- **[PyTorch AI_POLICY.md](/data/pytorch/AI_POLICY.md)**：读全文；把“人类责任、披露、禁止完全自主 agent”放进你的贡献习惯。
- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：读 `weights_only allowlist` 全节；这是“几行代码、巨大风险”的典型维护判断。
- **[PyTorch dev-discuss](https://dev-discuss.pytorch.org/)**：搜索 RFC、design、oncall、roadmap；观察维护者如何公开做取舍。

> 下一章把判断力落到个人行动：给自己排一个可执行的 90 天路线，把“前五个 PR”做成一条连续的能力证明。

→ [Ch 30 前五个 PR 路线图](./30-first-five-prs-roadmap.md)
