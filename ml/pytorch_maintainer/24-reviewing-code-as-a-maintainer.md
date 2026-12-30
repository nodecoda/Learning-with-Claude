# Ch 24 — 以维护者（maintainer）身份 review（评审）：守契约、控长期成本、帮贡献者落地

> **目标**：用维护者视角审查真实 PyTorch PR：按“issue/契约 → tests → 核心 diff → 跨切面风险”的顺序读改动；掌握正确性、层、兼容、安全、测试、性能、ownership（所有权）七类检查；用可复核证据做 approve / request changes / close 决策；写出可执行、分级别的 review comment（评审评论），并知道冲突升级与 post-merge（合并后）/revert（回滚）的边界。
> **环境/基线**：源码树 `/data/pytorch`，`2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，无 GPU，`gloo=True`、`nccl=False`。源码、文档与本地提交对象于 2026-12-30 实测；完整重编、CUDA/ROCm/NCCL、多机、内部 GitHub 行为与未构建源码树上的测试标 `guided`（需按指引在目标环境验证）。
> **前置**：[Ch 02 Issue/PR 生命周期与维护者协议](./02-issue-pr-lifecycle-and-maintainer-protocol.md)、[Ch 20 写一个维护者愿意合的回归测试](./20-writing-regression-tests-maintainers-trust.md)、[Ch 23 PR 形状、描述与评审沟通](./23-pr-shape-description-and-review.md)。本章换成 reviewer 的第一人称；下一章进入选题策略。

---

## 24.1 为什么维护者关心

maintainer review（维护者评审）不是“帮作者改代码”，也不是风格警察，而是对三类东西负责：

1. **契约**：这个 PR（Pull Request，拉取请求）是否保持了 API 语义、自动微分不变量、设备/后端一致性、序列化安全与 BC（Backward Compatibility，向后兼容）承诺？
2. **长期成本**：这段代码三个月后还能被谁读懂、测试、回滚？是否把复杂度、CI（Continuous Integration，持续集成）时间或 flaky 风险转嫁给未来？
3. **贡献者体验**：评论是否让作者知道下一步怎么改？是明确要求、开放问题，还是不阻塞的 nit？

因此，review 不是“看起来像对就 approve”，也不是“只要作者是大厂/标题头衔就信任”。`CONTRIBUTING.md:191` 明确说通过 automated review 不保证 land，reviewer（评审者）仍可拒绝方向错误或缺少设计讨论的 PR；`AI_POLICY.md:29` 要求贡献必须有人类理解并承担责任，但 AI（Artificial Intelligence，人工智能）披露本身不是拒绝理由，reviewer 仍看代码、测试和证据。

好的 reviewer 会守住两条边界：

- **不做第二个作者**：除非作者卡住，reviewer 指出问题、给方向和可复现条件，不静默重写整份 PR。
- **不做无上限的要求**：只在本次契约相关的风险上 blocking；把重构、命名偏好、未来想法明确标成 question/nit。

## 24.2 直觉图：review 是契约验证流水线

```text
PR 到达
  │
  ├─ 0. 状态与许可：draft/ready？actionable issue 或 Supported by？
  ├─ 1. 契约：issue 要什么？设计讨论/先例是什么？
  ├─ 2. 测试：旧代码失败吗？边界矩阵覆盖了吗？分类正确吗？
  ├─ 3. 核心 diff：改在正确层吗？不变量和错误路径守住了吗？
  ├─ 4. 跨切面风险：BC / 安全 / 性能 / ownership / CI / revert
  │
  └─ 决策：approve / request changes / close-or-redirect
```

读 diff 的固定顺序：

| 顺序 | 读什么 | 关键问题 | 证据/动作 |
|---|---|---|---|
| 1 | issue、PR 描述、提交关系 | 要解决什么问题？`Fixes` 还是 `Part of`？有预批准吗？ | `.github/PULL_REQUEST_TEMPLATE.md:16`、`CONTRIBUTING.md:193` |
| 2 | 测试 diff 与测试报告 | 没有补丁会失败吗？边界、负例、分类正确吗？ | `test/REVIEW.md:10`、`test/REVIEW.md:85` |
| 3 | 核心实现 diff | 为什么在这一层？不变量在哪里建立/保持？ | 源码锚点与调用链；见 24.3.2 |
| 4 | 安全/BC/性能/ownership | 会不会让 tomorrow 的调用方或维护者付出代价？ | `torch/REVIEW.md:3`、`test/test_public_bindings.py:65` |
| 5 | 决策与回复 | 哪些必须修？哪些可选？下一步是什么？ | 24.3.8–24.3.9 |

先读测试不是程序教条，而是为了先拿到作者声称的契约；但 test 也可能过拟合实现，所以读到核心 diff 时要反过来问：测试是否真的覆盖用户可见行为，而不是只验证新 helper？

## 24.3 主线：一次可复现的维护者 review

### 24.3.1 七类检查总表

| 检查 | 核心问题 | 失败信号 | 本章锚点 |
|---|---|---|---|
| 1. 正确性 | 输入、边界、错误类型、状态转换是否对？ | 只测 happy path；边界靠猜；旧代码也通过 | `torch/_inductor/codegen/cpp.py:772` |
| 2. 层 | 修复是否落在拥有该不变量的层？ | 在调用点打补丁；一处修了另一处仍漏 | `torch/_dynamo/variables/object_protocol.py:1814` |
| 3. 兼容性 | API、模块名、ABI、序列化/默认行为是否破坏？ | `BC-breaking? No` 但默认值/错误类型变了 | `test/test_public_bindings.py:503` |
| 4. 安全 | 是否扩大 allowlist、绕过 unpickler 或暴露 secrets？ | 作者口头保证；缺 adversarial test（对抗性测试） | `torch/REVIEW.md:20` |
| 5. 测试 | 旧失败/新通过、边界矩阵、分类、覆盖是否成立？ | 假绿、范围过窄、减少覆盖无解释 | `test/REVIEW.md:178` |
| 6. 性能 | 是否影响热路径、编译时间、CI 成本？ | 没有基线就声称更快；大改动无 benchmark | `.github/PULL_REQUEST_TEMPLATE.md:11` |
| 7. Ownership | 谁维护、谁审批、是否触发特殊 merge rule？ | 作者随意 ping 人；忽略 `owners: []` | `OWNERSHIP.yaml:1` |

### 24.3.2 正确性与层：三个真实源码锚点

**Inductor（编译器后端）CPU 的整数最小值**：`torch/_inductor/codegen/cpp.py:772` 的注释直接写着 `eager wraps abs(INT_MIN) to INT_MIN`，`:773` 把有符号 `abs` 改成条件表达式；`:789` 只在 `int32`/`int64` 的 `neg` 走无符号转换，`:792` 用 `std::make_unsigned_t` 避免 C++ 有符号溢出的未定义行为。对应测试 `test/inductor/test_cpu_repro.py:2979` 对 `int8`、`int16`、`int32`、`int64` 参数化，并循环 `simd_lengths_to_test()`；reviewer 要问的是：其他 signed dtype、SIMD 长度和 `neg/abs` 两个操作是否都在矩阵里？

**Dynamo（图捕获层）的序列重复协议**：`torch/_dynamo/variables/object_protocol.py:1814` 的函数文档说明它镜像 CPython 的 `sequence_repeat`，`:1832` 调用 `pynumber_as_ssize_t` 而不是直接用 `nb_index_impl`。对应测试 `test/dynamo/test_nb_multiply.py:212`、`:223`、`:235` 分别覆盖溢出错误里的类型名、`__index__` 返回非 `int`、`int` 子类不调用 `__index__` 三个边界。reviewer 要问：修复是否在协议层，是否漏了 `inplace` 或反向操作数？

**c10d 的 TCPStore barrier key 空间**：`torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:775` 把到达计数放进独立的 `barrierCounts_`，`:1824` 递增计数，`:1826` 用私有 `waitKey` 注册等待者；对应测试 `test/distributed/test_store.py:679` 同时验证数值用户键不会被当作到达、非数值用户键不会打断连接。reviewer 要问：barrier 状态是否还可能与用户 key 冲突？已知限制（刻意以 `\0barrier\0` 开头的用户键）是否写在描述里？

层检查的通用问题：

- 这个模块拥有什么不变量？修复是在建立/恢复它，还是绕过它？
- 相邻路径（eager/Inductor、out/inplace、不同 dtype/device、legacy/zip）是否共享同一契约？
- 有没有更小、更可逆的改法？如果没有，为什么？

### 24.3.3 测试审查：先看旧代码会不会失败

先判断适用哪条测试规则：改动全在 `test/` 或 `torch/testing/`，且标题/描述表明是测试重构，属于 Scenario 1（`test/REVIEW.md:10`）；否则是日常 Scenario 2（`test/REVIEW.md:29`），按 `tools/linter/adapters/test_linter_allowlist.json` 判断是否检查（`test/REVIEW.md:39`、`test/REVIEW.md:41`）。

核心规则：

- **一个测试类一个责任**（`test/REVIEW.md:60`）；`hw_classification`（硬件分类）必须是 `GENERIC`、`ACCELERATOR`、`CPU`、`CUDA`、`MPS`、`XPU` 之一，并与类职责匹配（`test/REVIEW.md:85`、`test/REVIEW.md:95`）。
- `GENERIC` 不接 device 参数、不碰加速器 API（`test/REVIEW.md:102`、`test/REVIEW.md:104`）；`ACCELERATOR` 每个测试方法用 `device`/`devices`，并通过 `instantiate_device_type_tests` 实例化（`test/REVIEW.md:125`、`test/REVIEW.md:127`、`test/REVIEW.md:131`）。
- 不得无解释减少覆盖（`test/REVIEW.md:178`）；测试重构应处理 allowlist 的 `refactor_required`（`test/REVIEW.md:184`）。approve 前应能说出场景、职责与分类、规则满足情况、allowlist 变化原因（`test/REVIEW.md:193`）。

reviewer 的“假绿”检查表：

| 假绿形态 | 为什么不能证明修复 |
|---|---|
| 旧代码跑同一测试也通过 | 没有锁住旧行为，只是 smoke test |
| 只测新 helper/内部返回值 | 用户可见 API 仍可能坏 |
| `assertRaises(Exception)` 或宽泛匹配 | 任何无关异常都能让测试通过 |
| 只覆盖一个 dtype/device/操作数顺序 | 其他路径仍是旧 bug |
| 测试被 skip、缩范围、删断言且无解释 | 覆盖下降，可能掩盖回归 |
| 依赖固定端口、sleep、随机数 | CI 上表现为 flaky，review 成本上升 |
| 测试镜像实现步骤而非契约 | 改实现就会坏，却不保护用户行为 |

真实例子：#210436 的三个测试分别锁住 CPython 协议差异；#209426 把数值与文本场景放在同一方法里，reviewer 可讨论是否拆分；#198601 用 dtype × SIMD 矩阵覆盖代码生成路径。若本机无法重编，reviewer 应要求作者给出 CI job、失败输出和旧/新对比，并把未跑项标 `guided`，不要伪造“本地全绿”。

### 24.3.4 安全审查：allowlist（允许列表）采用最高严格度

`torch/REVIEW.md:3` 起是 `weights_only` allowlist 的专门指南，`torch/REVIEW.md:20` 要求新 allowlist 条目默认 Request Changes。原因不是保守，而是攻击面：

- `torch.load(weights_only=True)` 是 untrusted checkpoint 的安全边界；恶意 pickle 可用 REDUCE 调用任意 allowlisted global、用 NEWOBJ 跳过 `__init__`、用 BUILD 设置任意状态（`torch/REVIEW.md:7`）。
- `add_safe_globals`/`_add_safe_globals` 改的是进程级状态，会扩大之后所有 `torch.load` 的允许集合（`torch/REVIEW.md:11`）。新注册若在 `torch/serialization.py` 与 `torch/_weights_only_unpickler.py` 之外，默认 Request Changes，并引导局部 `safe_globals` 或库级 allowlist（`torch/REVIEW.md:14`、`torch/REVIEW.md:16`）。
- 每一条都要读完整源码、基类、构造、`__new__`、`__setstate__`、`__setattr__`、属性 setter 与后续 dunder；stdout/stdlib/builtins、generic callable、存路径/callable/format string 的类、第三方类型都要按同一标准审（`torch/REVIEW.md:21`、`torch/REVIEW.md:22`、`torch/REVIEW.md:23`、`torch/REVIEW.md:24`）。
- 不能削弱 `_blocklisted_modules` 或加绕过路径；任何此类改动都是 Request Changes（`torch/REVIEW.md:25`）。allowlist 改动需要带 attacker-chosen REDUCE/NEWOBJ/BUILD 的 adversarial regression test（对抗性回归测试）（`torch/REVIEW.md:26`）。

legacy serialization 是另一条安全/BC 交叉线：`torch/serialization.py:1646` 的 `_legacy_load` 在 `pickle_module is _weights_only_unpickler` 时直接抛 `UnpicklingError`（`torch/serialization.py:1652`），错误消息告诉用户可信文件用 `weights_only=False` 加载后重新保存（`torch/serialization.py:1654`、`torch/serialization.py:1656`）。reviewer 要确认：是否真的堵住了旧格式的安全假象？是否更新了 tests/docs？是否在 PR 描述里标 BC-breaking 并给出迁移路径？发现漏洞应走私密 advisory，不要公开细节（`SECURITY.md:17`）；安全修复只面向当前 release，不向旧版本 backport（`SECURITY.md:93`）。

### 24.3.5 BC 审查：公共面比内部 helper 大

BC 检查要覆盖的不只是 Python 函数签名：

- **顶层绑定**：`test/test_public_bindings.py:65` 阻止 `torch._C` 中不带下划线的新 JIT binding 自动变成 `torch.XXX`；如果确实需要，应放进子模块或明确加入 allowlist（`test/test_public_bindings.py:71`、`test/test_public_bindings.py:73`）。
- **模块名与 `__all__`**：`test/test_public_bindings.py:503` 定义公共 API 的 `__module__` 与 `__all__` 约定；导出对象若归属错误，会改变用户从哪个命名空间看到它（`test/test_public_bindings.py:505`、`test/test_public_bindings.py:508`）。
- **稳定 ABI**：`docs/source/notes/libtorch_stable_abi.md:60` 承诺 stable C headers 至少 2 年不被修改，比普通 LibTorch 更强；但这些头文件仍是 use at your own risk，栈式 dispatcher API 也不保证底层 op 的前后向兼容。触及 `torch/csrc/stable` 或 AOTI shim 时要更保守。
- **序列化/默认行为**：`torch/serialization.py:1646` 的 legacy 拒绝是明确 BC-breaking；#204437 在描述里写 `Yes`，给出 `weights_only=False` 迁移路径，并更新测试/文档。reviewer 应接受“有理由的 BC”，拒绝“没写清影响的 BC”。

判断问题：这是内部实现细节，还是用户能观察到的默认值、错误类型、模块路径、ABI 或文件格式？如果作者写 `No`，请用对应的测试或源码锚点验证。

### 24.3.6 性能审查：先问证据，再问规模

`.github/PULL_REQUEST_TEMPLATE.md:11` 要求影响性能的 PR 提供 benchmark。reviewer 要问：

- 这是修复正确性，还是声称性能提升？#198601 是 `INT_MIN` 正确性修复，代码矩阵和测试是主证据；若作者声称更快，才需要稳定基线与噪声控制。
- 是否在热路径增加分配、分支、反射、解释器操作或编译时间？CI/CI shard 的时间也属于维护成本（`CONTRIBUTING.md:663`）。
- benchmark 是否说明硬件、版本、输入、baseline、重复次数和回归阈值？没有这些，只是一句“looks faster”。

大 diff 本身不是性能问题；GreenLight 对超过 2000 行或 200 文件的 PR 直接拒绝自动批准（`CONTRIBUTING.md:714`），这提醒作者拆 PR、降低 review 负担，而不是替代性能证据。

### 24.3.7 Ownership 与 review 路由

`OWNERSHIP.yaml:1` 是 `CODEOWNERS` 的单一事实来源，`OWNERSHIP.yaml:10` 说明 `owners: []` 只是尚未记录 owner，`OWNERSHIP.yaml:12` 说明带 handle 的路径才会成为 active rule。label 父树把模块路由到 oncall（`OWNERSHIP.yaml:17`、`OWNERSHIP.yaml:25`、`OWNERSHIP.yaml:26`、`OWNERSHIP.yaml:124`）。

review 时要看：

- 改的路径是否有明确 owner？例如 c10d 组有 owners 与逐路径规则（`OWNERSHIP.yaml:972`、`OWNERSHIP.yaml:976`），而 dynamo/inductor 顶层组当前 `owners: []`（`OWNERSHIP.yaml:1202`、`OWNERSHIP.yaml:1246`），要靠模块/oncall 标签与维护者判断，不要假装存在自动 owner。
- 特殊路径是否触发 `.github/merge_rules.yaml`？例如 ONNX exporter 有 `approved_by` 与 `mandatory_checks_name`（`.github/merge_rules.yaml:1`、`.github/merge_rules.yaml:29`、`.github/merge_rules.yaml:36`）。这些是合并前置条件，不是建议。
- PR triage 会向 codepath owner 请求 review（`CONTRIBUTING.md:216`）；你知道合适 reviewer 时可以补到 Reviewers 列表（`CONTRIBUTING.md:675`），但不要把 ownership 当成口味否决权，也不要忽略 mandatory checks。

### 24.3.8 写 review comment：可执行、分级、有证据

| 级别 | 使用条件 | 写法 | 反例 |
|---|---|---|---|
| Blocking | 正确性、安全、BC、假绿测试、范围/契约错误 | 引用完整 `path:line` + 复现/命令 + 期望行为 + 需要补的测试 | “这里不对，改一下” |
| Question | 需要作者解释层选择、设计取舍或未覆盖路径 | “为什么在 A 层修而不是 B？请给出调用链/测试依据” | “我觉得应该换个写法” |
| Nit | 命名、注释、可读性；不影响正确性 | 明确说“非阻塞”，给一个可选改法 | 用 nit 包装安全/BC 问题 |

写评论的规则：

- 一条评论一个核心问题；把必须修和可选建议分开，避免作者在长线程里猜优先级。
- 引用完整相对路径与行号，例如 `torch/serialization.py:1652`；命令要可复制运行，说明环境与预期输出。
- 评论针对代码和契约，不针对人；说明“为什么这会伤到哪个用户/路径”，而不是只给结论。
- 不要贴 raw/轻审 AI 文本回复作者（`AI_POLICY.md:14`）；reviewer 自己用 AI 辅助阅读时也要人类核对，不能把未核验摘要当证据。
- 作者改动后，要求其回复“改了什么/跑了什么/结果”；maintainer 评论必须被代码修改或解释处理（`CONTRIBUTING.md:183`）。

### 24.3.9 Approve / Request Changes / Close 决策树

```text
PR 能满足 pre-conditions 和契约吗？
  ├─ 否：方向/设计未定 → 关闭或 redirect 到 issue 讨论（CONTRIBUTING.md:191、CONTRIBUTING.md:222）
  └─ 是
       ├─ 有 blocking：正确性/安全/BC/假绿测试/范围错误？
       │    └─ 是 → Request Changes，列出最小修复条件
       └─ 否
            ├─ 只有可选 nit/question → 可 Approve，注明非阻塞 follow-up
            └─ 契约、测试、CI、owner/merge rules 都满足 → Approve
```

| 决策 | 适用条件 | 输出 |
|---|---|---|
| Approve | 契约清晰、测试证明旧失败/新通过、BC/安全/性能风险已说明、CI 与 owner 规则满足 | 明确已核验范围与 `guided` 项 |
| Request Changes | 至少一个 blocking；作者能通过具体修改解决 | 按 blocking 优先级列条件，给锚点/命令 |
| Close / redirect | 缺前置、方向错误、需要设计讨论、违反 AI policy、重复/已失效 | 指向 issue/论坛/政策，不在 PR 里补设计 |

不要因为“作者是新人”降低正确性标准，也不要因为“代码来自 AI”自动拒绝；标准是证据和契约。无法在本机验证硬件时，写清 `guided`，依赖 CI/owner，不要把未验证说成已验证。

### 24.3.10 冲突升级：OWNERSHIP、oncall 与 CoC（Code of Conduct，行为准则）

- **技术分歧**：回到 linked issue/设计讨论，引用源码锚点、先例、测试和用户影响；请模块 owner 或 oncall 判断。若 PR 等待超过一周，可礼貌 nudge（`CONTRIBUTING.md:677`），不要重复 ping 所有人。
- **ownership/审批冲突**：先查 `OWNERSHIP.yaml` 的 label/path/owner 与 `.github/merge_rules.yaml` 的 approved_by/mandatory checks；owner 不响应对应升级到模块/oncall 维护者，不要绕过 mandatory checks 合并。
- **行为冲突**：技术争论不是 CoC 事件；若出现骚扰、歧视或其它不可接受行为，按 `CODE_OF_CONDUCT.md:57` 联系 `conduct@pytorch.org`，而不是在 PR 里公开争吵。
- **安全冲突**：潜在漏洞走 security advisory（`SECURITY.md:17`），不要公开贴 exploit；安全修复的 backport 口径看 `SECURITY.md:93`，不要私下承诺旧版本补丁。
- **流程冲突**：缺少 `actionable` issue、预批准、AI 披露或设计共识时，按 `CONTRIBUTING.md:222` 的关闭原因解释，并给出恢复路径。

### 24.3.11 Post-merge 与 revert

批准不等于结束。合并后要关注 CI、nightly、用户报告与后续跟进：

- 通过 review 且 CI 绿后，作者执行 `@pytorchbot merge`（`CONTRIBUTING.md:679`）。
- stack 合并会连下方 PR 一起 land；`@pytorchbot revert` 会回滚上方已落地 PR 并重开相关 PR（`CONTRIBUTING.md:681`）。GitHub-native stack 落地后显示 closed 而非 merged，这是 bot 的 push 语义（`CONTRIBUTING.md:687`）；不要用 `gh stack` 处理未完全落地的 stack（`CONTRIBUTING.md:689`）。
- 被 revert 的 PR，GreenLight 会撤销批准且不再自动重审，re-land 需要人类批准（`CONTRIBUTING.md:714`）。revert 是正常维护动作，不是失败；重提时保留原问题、失败证据与修复差异，避免 force-push 破坏 stack 关系。
- post-merge 回归应新建 issue/PR，引用原 PR 与复现；不要在没有证据的情况下把责任推给作者。

## 24.4 真实源码/文档锚点与命令输出

| 锚点 | 内容 | Review 用途 |
|---|---|---|
| `torch/REVIEW.md:3`、`torch/REVIEW.md:20`、`torch/REVIEW.md:26` | allowlist 范围、默认 Request Changes、adversarial test | 安全审查最高严格度 |
| `test/REVIEW.md:10`、`test/REVIEW.md:29`、`test/REVIEW.md:85`、`test/REVIEW.md:178`、`test/REVIEW.md:193` | 测试场景、`hw_classification`、覆盖、approve 前四问 | 测试 PR 审查 |
| `torch/serialization.py:1646`、`torch/serialization.py:1652` | legacy format 拒绝与迁移提示 | 安全/BC 交叉 |
| `test/test_public_bindings.py:65`、`test/test_public_bindings.py:503` | 顶层 binding 与公共模块名 | BC 审查 |
| `docs/source/notes/libtorch_stable_abi.md:60` | stable ABI 至少 2 年承诺 | C++/ABI 审查 |
| `torch/_inductor/codegen/cpp.py:772`、`torch/_dynamo/variables/object_protocol.py:1814`、`torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:775` | 三个跨子系统修复锚点 | 正确性与层检查 |
| `OWNERSHIP.yaml:972`、`OWNERSHIP.yaml:1202`、`OWNERSHIP.yaml:1246` | c10d owners、dynamo/inductor `owners: []` | reviewer 路由 |
| `CONTRIBUTING.md:679`、`CONTRIBUTING.md:681`、`CONTRIBUTING.md:714` | merge、stack revert、GreenLight 回滚 | post-merge/revert |
| `CODE_OF_CONDUCT.md:57`、`SECURITY.md:17`、`SECURITY.md:93` | conduct 邮箱、security advisory、不做旧版 backport | 冲突升级 |

### 实验 A：三个跨子系统锚点

```bash
cd /data/pytorch
nl -ba torch/_inductor/codegen/cpp.py | sed -n '766,773p;786,793p'
nl -ba torch/_dynamo/variables/object_protocol.py | sed -n '1814,1825p;1832,1833p'
nl -ba torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp | sed -n '774,775p;1824,1827p'
```

实测输出（2026-12-30）：

```text
   766	        if isinstance(x, CppCSEVariable) and x.dtype in (
   767	            torch.int8,
   768	            torch.int16,
   769	            torch.int32,
   770	            torch.int64,
   771	        ):
   772	            # eager wraps abs(INT_MIN) to INT_MIN
   773	            return f"{x} < 0 ? {CppOverrides.neg(x)} : {x}"
   786	    @staticmethod
   787	    def neg(x):
   788	        dtype = x.dtype if isinstance(x, CppCSEVariable) else None
   789	        if dtype is not None and dtype in (torch.int32, torch.int64):
   790	            # -INT_MIN is signed overflow in C++; eager wraps
   791	            cpp_type = DTYPE_TO_CPP[dtype]
   792	            return f"{cpp_type}(-static_cast<std::make_unsigned_t<{cpp_type}>>({x}))"
   793	        return f"decltype({x})(-{x})"

--
  1814	def pysequence_repeat(
  1815	    tx: "InstructionTranslatorBase",
  1816	    seq: VariableTracker,
  1817	    n: VariableTracker,
  1818	) -> VariableTracker:
  1819	    """Mirrors CPython's sequence_repeat helper.
  1820	
  1821	    Validates that ``n`` is index-like, converts it with PyNumber_AsSsize_t
  1822	    (OverflowError on overflow), and dispatches to ``seq.sq_repeat_impl``.
  1823	
  1824	    https://github.com/python/cpython/blob/v3.13.0/Objects/abstract.c#L1156-L1174
  1825	    """
  1832	    count = pynumber_as_ssize_t(tx, n, OverflowError)
  1833	    return seq.sq_repeat_impl(tx, count)

--
   774	  // Barrier arrival counts, kept apart from user keys in tcpStore_.
   775	  std::unordered_map<std::string, int64_t> barrierCounts_;
  1824	  const int64_t count = ++barrierCounts_[key];
  1825	  // Waiters need a key that user set()/wait() on the same name cannot hit.
  1826	  const std::string waitKey = std::string("\0barrier\0", 9) + key;
  1827	  if (count >= worldSize) {
```

### 实验 B：安全、测试与公共 API 规则

```bash
cd /data/pytorch
nl -ba torch/REVIEW.md | sed -n '5,7p;11p;25,26p'
nl -ba test/REVIEW.md | sed -n '85,100p;178,182p;193,203p'
nl -ba test/test_public_bindings.py | sed -n '65,76p;503,510p'
nl -ba docs/source/notes/libtorch_stable_abi.md | sed -n '60p'
```

实测输出（节选）：

```text
     5	Skip this section unless the PR adds a global through `torch.serialization.add_safe_globals`, `torch.serialization.safe_globals`, `torch._weights_only_unpickler._add_safe_globals`, or an edit to `_get_allowed_globals()` or `_tensor_rebuild_functions()` in `torch/_weights_only_unpickler.py`. This includes import-time registrations in `torch/distributed`, `torch/_dynamo`, and vendored code, and docs or examples that tell users to allowlist something. Tests that use `safe_globals([...])` for classes defined in the test itself are exempt. Review everything else with maximum strictness.
     7	`torch.load(weights_only=True)` is the security boundary for untrusted checkpoints. A malicious pickle can call any allowlisted global with arbitrary arguments (REDUCE), create any allowlisted class via `cls.__new__(cls, *args)` with arbitrary args, skipping `__init__` (NEWOBJ), and set arbitrary state on it (BUILD, via `__setstate__`, `__dict__.update`, or `setattr` for slot state). One bad entry turns the safe loader into an arbitrary file read, an information leak, or code execution. For example, #200797 removed `traceback.FrameSummary` from `distributed_c10d`'s import-time `add_safe_globals` registration because its constructor reads arbitrary files through `linecache`.
    11	`add_safe_globals` and `_add_safe_globals` change process-wide state. One module's registration widens every later `torch.load` in the process, including loads of untrusted files by unrelated code, and the entry is never reviewed alongside the rest of the allowlist. Request Changes on any new call outside `torch/serialization.py` and `torch/_weights_only_unpickler.py`, and point the author to one of:
    25	- **Do not weaken the blocklist** - Removing entries from `_blocklisted_modules`, or adding any path that bypasses it, is always Request Changes. When a dangerous module turns up, suggest adding it to `_blocklisted_modules`
    26	- **Adversarial regression test** - An allowlist change needs a test in which a crafted pickle uses the new global with attacker-chosen REDUCE args, NEWOBJ args, and BUILD state, and fails to read files, import modules, or call arbitrary functions

--
    85	## Rule 2: Correct `hw_classification` on every test class
    86	
    87	Every single-responsibility test class (any class that defines a `test*`
    88	method) must declare exactly one:
    89	
    90	    hw_classification = HardwareClassification.<MEMBER>
    91	
    92	Valid values of `<MEMBER>` are `GENERIC`, `ACCELERATOR`, `CPU`, `CUDA`,
    93	`MPS`, `XPU`.
    94	
    95	The `hw_classification` value must match the class's single responsibility;
    96	responsibilities map to HardwareClassification values as follows:
    97	
    98	- **Generic** <-> `GENERIC`
    99	- **Accelerator-agnostic** <-> `ACCELERATOR`
   100	- **Accelerator-specific** <-> `CPU`/`CUDA`/`MPS`/`XPU`
   178	## Rule 6: Preserve test coverage
   179	
   180	Modifying tests must not reduce their existing coverage without an explicit
   181	explanation. Any coverage reduction must be documented in the PR description
   182	with the reason for the change; an undocumented reduction is a finding.
   193	## Before approving
   194	
   195	Be able to state:
   196	
   197	1. which scenario the PR falls into;
   198	2. what the single responsibility of each touched test class is and why its
   199	   `hw_classification` matches;
   200	3. that each touched test class meets the requirements of its classification
   201	   (Rule 3/4/5);
   202	4. whether and why `tools/linter/adapters/test_linter_allowlist.json`
   203	   changed.
    65	    def test_no_new_bindings(self):
    66	        """
    67	        This test aims to stop the introduction of new JIT bindings into torch._C
    68	        whose names do not start with _. Such bindings are made available as
    69	        torch.XXX, which may not be desirable.
    70	
    71	        If your change causes this test to fail, add your new binding to a relevant
    72	        submodule of torch._C, such as torch._C._jit (or other relevant submodule of
    73	        torch._C). If your binding really needs to be available as torch.XXX, add it
    74	        to torch._C and add it to the allowlist below.
    75	
    76	        If you have removed a binding, remove it from the allowlist as well.
   503	    def test_correct_module_names(self):
   504	        """
   505	        An API is considered public, if  its  `__module__` starts with `torch.`
   506	        and there is no name in `__module__` or the object itself that starts with "_".
   507	        Each public package should either:
   508	        - (preferred) Define `__all__` and all callables and classes in there must have their
   509	         `__module__` start with the current submodule's path. Things not in `__all__` should
   510	          NOT have their `__module__` start with the current submodule.
    60	These headers are promised to be ABI stable across releases and adhere to a stronger backwards compatibility policy than LibTorch. Specifically, we promise not to modify them for at least 2 years after they are released. However, this is **use at your own risk**. For example, users must handle the memory lifecycle of objects returned by certain APIs. Further, the stack-based APIs discussed below which allow the user to call into the PyTorch dispatcher do not provide strong guarantees on forward and backward compatibility of the underlying op that is called.
```

## 24.5 Review 视角：证据标准，而不是头衔

reviewer 不看作者头衔、公司或“做过多少 PR”，只看证据链：

| 声称 | 最低证据 | 不足证据 |
|---|---|---|
| 修复了行为 | 旧代码失败（目标断言/异常） + 新代码通过 + 可运行命令 | “我本地测过” |
| 没破坏 BC | 公共 binding/module/ABI/serialization 检查 + 迁移路径 | 描述里写 `No` |
| 安全 | 完整源码路径 + allowlist 审查 + adversarial pickle test | 作者说“这个类型安全” |
| 设备泛化 | `hw_classification` + 目标 CI job / 多设备证据 | CPU 通过就声称所有设备通过 |
| 性能 | baseline、硬件、版本、输入、重复次数、噪声 | “看起来更快” |
| ownership | `OWNERSHIP.yaml` 路径/label/owner + merge rules 检查 | “我 ping 了一个熟人” |

Reviewer 自检：

- 我能用一句话复述这个 PR 的契约吗？
- 如果 revert 这个 PR，会发生什么？是否容易定位和回滚？
- 我能指出至少一个边界/负例，测试真的覆盖了吗？
- 哪些结论来自源码/实跑，哪些只是推断或 `guided`？
- 我的 blocking 是否与本次契约有关？是否把 taste 写成了 requirement？
- 我的回复是否给了作者明确的下一步，而不是只有否定？

## 24.6 踩雷集锦

1. **先读核心 diff 再读 issue**：容易被实现带跑，忘记检查它是否解决了正确问题。
2. **把测试当装饰**：旧代码也通过、断言宽泛、只测 helper、删覆盖无解释，都是假绿。
3. **用“作者说安全”通过 allowlist**：`torch/REVIEW.md:20` 默认 Request Changes；必须读完整调用路径并要 adversarial test。
4. **忽略 BC 面**：只检查函数签名，漏掉顶层 binding、`__all__`、模块名、ABI、默认错误类型和文件格式。
5. **把 AI 披露当质量结论**：披露是责任与透明度，不是代码正确性的证据；无人类理解的 PR 仍应关。
6. **用 nit 掩盖 blocking**：安全、BC、假绿测试都必须明确标 Blocking；nit 只用于非阻塞改进。
7. **要求范围外重构**：把“顺便迁移测试类/换命名/重写整个模块”作为 approve 条件，扩大 PR 风险。
8. **忽略 ownership/merge rules**：dynamo/inductor 的 `owners: []` 不是无人负责；特殊路径还有 `approved_by` 与 mandatory checks。
9. **在错误渠道升级**：技术分歧去 issue/owner/oncall；行为问题走 CoC 邮箱；安全问题走 advisory，不要公开 exploit。
10. **忘记 post-merge/revert**：stack revert 会联动上方 PR，GreenLight 批准被撤销后 re-land 需要人类批准；revert 不是耻辱，缺证据的 re-land 才是风险。
11. **把本地 CPU 结果当全矩阵**：CUDA/ROCm/NCCL/多机/内部构建必须标 `guided`，依赖 CI 或 owner 确认。

## 动手练习

所有练习只在本地写文档，不向 GitHub 发评论、不开 issue/PR、不改远端。

1. **Review dossier**：从 #209426、#210436、#198601、#204437 中选一个，写一页 dossier：契约一句话、改动层、旧代码失败证据、边界矩阵、BC/安全/性能/ownership 结论、`guided` 项。每个源码结论给出完整 `path:line`。
2. **三类评论**：为同一个 PR 写 3 条评论：一条 Blocking、一条 Question、一条 Nit。Blocking 必须引用完整锚点或命令，说明不改会触发什么错误；Nit 必须明确“非阻塞”。然后写出作者应如何回应，区分“改代码”与“解释理由”。
3. **决策树演练**：用 24.3.9 的决策树给选中的 PR 做决定：Approve、Request Changes 或 Close/redirect。若选 Request Changes，列出最小修复条件和重新审查的证据；若选 Approve，列出你未验证的 `guided` 项。
4. **假绿审计**：选一个真实测试（例如 `test/dynamo/test_nb_multiply.py:212` 或 `test/distributed/test_store.py:679`），尝试说出“如果去掉修复，它会怎样失败”。标出你能从静态源码证明的部分、需要重编才能验证的部分，禁止伪造运行结果。
5. **冲突升级草稿**：假设 reviewer 与作者对修复层有分歧，写一段本地消息：先引用 issue/源码/先例，再请 oncall/owner 判断；如果涉及行为问题，写出 CoC 渠道，不发送。

验收标准：不修改 `/data/pytorch`；所有锚点可解析；review comment 明确级别与下一步；能区分“证据/推断/guided”；不使用未审 AI 文本充当自己的判断。

## 本章重点整理

- Review 的目标是守契约、控长期成本、帮贡献者落地；不是替作者重写，也不是风格警察。
- 读顺序：issue/契约 → tests → 核心 diff → 跨切面风险 → 决策；先读测试拿契约，再用实现反查测试是否过拟合。
- 七类检查：正确性、层、兼容性、安全、测试、性能、ownership；三个跨子系统例子分别说明“在协议层对齐”“在 codegen 层对齐 eager”“在状态容器层隔离 key”。
- 测试审查要证明旧代码失败/新代码通过，覆盖边界矩阵，遵守 `hw_classification` 与覆盖规则，识别假绿。
- `torch/REVIEW.md:20` 对新 allowlist 默认 Request Changes；必须读完整源码、禁止削弱 blocklist、要求 adversarial regression test；legacy `weights_only=True` 拒绝是安全/BC 交叉决策。
- BC 不只签名：顶层 binding、公共模块名、stable ABI、序列化格式和默认错误都算；有迁移路径的 BC-breaking 可以讨论，隐瞒的 BC 不行。
- 评论分 Blocking / Question / Nit；决策分 Approve / Request Changes / Close；技术、ownership、CoC、安全走不同升级渠道；merge 后关注 stack revert 与 re-land 规则。

## 自我检核

- [ ] 我能画出 review 流水线，并解释为什么先读 issue/tests 再读核心 diff。
- [ ] 我能对正确性、层、BC、安全、测试、性能、ownership 七类检查各问一个关键问题。
- [ ] 我能从三个跨子系统锚点说出修复层与边界测试的对应关系。
- [ ] 我能识别假绿测试，并说出 `test/REVIEW.md:193` 的 approve 前四问。
- [ ] 我能引用 `torch/REVIEW.md:20`、`torch/REVIEW.md:26` 解释 allowlist 审查为什么默认 Request Changes。
- [ ] 我能用 `test/test_public_bindings.py:65`、`test/test_public_bindings.py:503` 与 `docs/source/notes/libtorch_stable_abi.md:60` 检查 BC 面。
- [ ] 我能写出 Blocking / Question / Nit 三种评论，并区分作者何时应改代码、何时应解释。
- [ ] 我能按决策树选择 Approve / Request Changes / Close，并说明 post-merge/revert 与冲突升级渠道。
- [ ] 我能在无法构建源码树时诚实标注 `guided`，不伪造测试通过。

## 延伸阅读

- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：精读 weights_only allowlist 的完整审查标准，尤其是默认 Request Changes、process-wide state、blocklist 与 adversarial test。
- **[PyTorch `test/REVIEW.md`](/data/pytorch/test/REVIEW.md)**：读 Scenario 1/2、Rule 1–7 与 Before approving 四问；对照 `hw_classification` 与 `instantiate_device_type_tests`。
- **[PyTorch `CONTRIBUTING.md`](/data/pytorch/CONTRIBUTING.md)**：读 PR lifecycle、ready 条件、关闭原因、merge/stack/revert 与 GreenLight；这是 reviewer 流程的权威来源。
- **[PyTorch `OWNERSHIP.yaml`](/data/pytorch/OWNERSHIP.yaml)** 与 **[`.github/merge_rules.yaml`](/data/pytorch/.github/merge_rules.yaml)**：对照路径 owner、label 父树、`approved_by` 与 `mandatory_checks_name`。
- **[PyTorch `SECURITY.md`](/data/pytorch/SECURITY.md)** 与 **[`CODE_OF_CONDUCT.md`](/data/pytorch/CODE_OF_CONDUCT.md)**：区分漏洞报告、普通 bug、行为举报与 backport 口径。
- **[PyTorch `test/test_public_bindings.py`](/data/pytorch/test/test_public_bindings.py)**：读 `test_no_new_bindings` 与 `test_correct_module_names`，理解公共 API 的自动护栏。
- **[PyTorch `docs/source/notes/libtorch_stable_abi.md`](/data/pytorch/docs/source/notes/libtorch_stable_abi.md)**：读 stable C headers 的 2 年承诺与使用风险。
- **[Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)**：从 reviewer 视角回到贡献者选题，理解为什么小而有证据的 PR 更容易被记住。

→ [Ch 25 选题策略与 issue 地景](./25-contribution-strategy-and-issue-landscape.md)
