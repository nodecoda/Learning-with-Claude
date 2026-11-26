# Ch 30 — 上游评审与 PR 流程

> **目标**：把一个「本机能跑」的 qtx 补丁，整理成 reviewer 愿意读完、CI 能验证、合并后不急着 revert 的上游补丁。读完你能拆解一个 `[mlir]` 提交的 diff 形状，能预判 reviewer 的七类问题，能找到正确的 reviewer，能按 LLVM 的 GitHub 流程开 PR、响应 review、squash 合并，并能给 qtx 写出一份可提交的 PR 描述。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（HEAD `a7d90aac02d6`，2026-11-17），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`。qtx 构建在 `/tmp/qtx-build`，lit 5/5。本章引用的 5 个提交都用 `git cat-file -t` 验证为 `commit`；测试结果是在本机跑出的。
>
> **前置**：Ch 25（测试工程）、Ch 28（core vs extension）、Ch 29（文档与版本）。本章不教你「怎么把代码写对」，而教「怎么证明它值得被合并」。

---

## 30.1 为什么需要这个机制

上游评审不是礼貌性检查，而是**接受一份长期维护责任**。MLIR 的每个 op、每个 type 参数、每条 diagnostic 都会进入别人的编译器和存档 IR；reviewer 真正在判断的是：

1. 这个抽象是否属于 MLIR，而不是某个下游项目的私有约定？
2. 它和已有方言的边界在哪里？会不会制造第二个 `quant`？
3. 语义是否足够精确，能写 verifier、fold、conversion 和负控测试？
4. 兼容性代价是什么？文本 IR、bytecode、C API、下游 pass 谁会被破坏？
5. 合并后谁维护？测试能否在别人的机器上复现？

这些问题不会因为「代码能编译」而消失。一个补丁的**形状**——改了哪些文件、测试覆盖哪几层、文档和 release note 是否同步——本身就是评审负担的可读指标。

本章用三个真实 `[mlir]` 提交做解剖：一个小 op 添加、一个属性添加、一个跨层兼容性功能。你会看到「可合并」不是一种风格，而是一组可检查的要素。

---

## 30.2 先建立直觉：一个方言补丁的九个面

| 面 | reviewer 的问题 | qtx 的对应物 | 缺失后果 |
|---|---|---|---|
| 动机 | 解决谁的什么问题？ | 量化边界，前端已决定量化 | 「solution looking for a problem」 |
| spec/design | 语义、边界、非目标写清了吗？ | `qtx-spec.md` | 实现与文档各说各话 |
| ODS | op/type/attr 的约束是否声明式？ | `QtxOps.td`、`QtxTypes.td` | verifier 散落、生成代码不可读 |
| verifier | 非法 IR 是否被拒绝？ | 22 条负控 | 坏 IR 静默通过 |
| fold | 折叠是否语义正确、是否收敛？ | `qtx.add`/`matmul` 规则 | 优化改变数值 |
| conversion | 降级是否合法、是否留源方言？ | `qtx → linalg` | 下游 pipeline 断 |
| 测试 | 正控 + 负控 + bytecode？ | 5 个 lit 文件、无 bytecode | 回归无证据 |
| 文档 | 生成文档是否同步？ | `Qtx*DocGen` | 用户读错 API |
| release note | 用户是否需要知道？ | 新方言条目 | 升级踩坑 |

这九个面不是「越多越好」，而是**每个面只能回答一类问题**。一个 500 行的 ODS 文件不能替代一条负控测试；一条 release note 也不能替代 bytecode 往返测试。

---

## 30.3 底层机制：从 diff 形状反推评审负担

### 30.3.1 案例 A：`7b085fa42237` — 加一个 op

```console
$ git show --stat --oneline 7b085fa42237
7b085fa42237 [mlir][ArmSVE] Add indexed FMLA op (#239175)
 mlir/include/mlir/Dialect/ArmSVE/IR/ArmSVE.td      | 47 ++++++++++++++++++++++
 .../ArmSVE/Transforms/LegalizeForLLVMExport.cpp    |  4 ++
 mlir/test/Dialect/ArmSVE/legalize-for-llvm.mlir    | 17 ++++++++
 mlir/test/Target/LLVMIR/arm-sve.mlir               | 17 ++++++++
 4 files changed, 85 insertions(+)
```

**形状**：ODS 定义 + 4 行 conversion 注册 + 两个测试。没有一个字节的 C++ op 实现——`Pure`、`AllTypesMatch`、`assemblyFormat` 都在 ODS 里表达；`OneToOneConvertToLLVMPattern` 直接复用。

**它回答了哪些面**：

- 动机：提交信息给出 Arm 官方指令链接，并明确「只做 indexed 形式，不做 predicated vector 形式」。
- ODS：`ScalableVectorOfLengthAndType<[4], [F32]>` 把类型约束写进声明；`Pure` 声明无副作用。
- 测试：一条 legalize 测试检查 `arm_sve.fmla → arm_sve.intr.fmla`，一条 translation 测试检查 LLVM intrinsic 名。
- 命名：提交信息主动承认「现在用通用名 `arm_sve.fmla`，以后加 vector 变体要改名，名字 TBD」。

**它没有回答的面**：没有负控（非法类型组合由 ODS 约束兜底，但没有 `expected-error`），没有单独的 release note（ODS description 仍会进入生成文档）。对一个小 op，这可能是可接受的；但它把「命名遗留问题」写进了提交信息，reviewer 一定会在这里追问。真实测试结果：

只贴汇总：

```console
$ $BIN/llvm-lit -sv \
    builds/pr-ctpop/tools/mlir/test/Dialect/ArmSVE/legalize-for-llvm.mlir \
    builds/pr-ctpop/tools/mlir/test/Target/LLVMIR/arm-sve.mlir
Total Discovered Tests: 2
  Passed: 2 (100.00%)
```

### 30.3.2 案例 B：`9e1c09541c57` — 加一个属性

```console
$ git show --stat --oneline 9e1c09541c57
9e1c09541c57 [mlir][SPIR-V] Add #spirv.null attribute for spirv.Constant (#241765)
 .../mlir/Dialect/SPIRV/IR/SPIRVAttributes.td       | 18 +++++++++++--
 .../mlir/Dialect/SPIRV/IR/SPIRVStructureOps.td      |  1 +
 mlir/lib/Dialect/SPIRV/IR/SPIRVAttributes.cpp      | 19 ++++++++-----
 mlir/lib/Dialect/SPIRV/IR/SPIRVOps.cpp             |  9 +++++--
 mlir/test/Dialect/SPIRV/IR/structure-ops.mlir      | 31 ++++++++++++++++++++++
 5 files changed, 67 insertions(+), 11 deletions(-)
```

**形状**：一个 `AttrDef`、一个 op 的 trait/约束、C++ 的 parser/printer 与验证、以及一组正负测试。提交信息只有三句话，但把设计前提说清了：

```text
No attribute can hold a null pointer

ArrayAttr can hold a null array or struct only element by element, and
rejects identified structs

Required for further serialization and lowering to llvm.mlir.zero
```

**它回答了哪些面**：

- 动机：不是「想加个属性」，而是「现有属性表达不了 null pointer」。
- ODS：`SPIRV_NullAttr` 带 `TypedAttrInterface`，`AttributeSelfTypeParameter` 把类型放进属性。
- verifier：`spirv.Constant` 拒绝标量 null、拒绝 result type 与 value type 不匹配。
- 测试：4 条正控 + 2 条负控，负控直接检查 diagnostic 文本。

只贴汇总：

```console
$ $BIN/llvm-lit -sv builds/pr-ctpop/tools/mlir/test/Dialect/SPIRV/IR/structure-ops.mlir
Total Discovered Tests: 1
  Passed: 1 (100.00%)
```

**它没有回答的面**：没有 release note。对 SPIR-V 方言内部的新属性，reviewer 可能接受；但如果这个属性影响序列化/反序列化格式，就应该在 PR 里明确「bytecode 是否需要版本」。

### 30.3.3 案例 C：`64bccb9d9ac0` — 跨层兼容性功能

```console
$ git show --stat --oneline 64bccb9d9ac0
64bccb9d9ac0 [mlir][bytecode] Allow selecting dialect versions in mlir-opt (#233149)
 mlir/docs/BytecodeFormat.md                        |  12 ++++++
 .../mlir/Bytecode/BytecodeDialectInterface.td      |  21 +++++++++
 mlir/include/mlir/Tools/mlir-opt/MlirOptMain.h     |  15 +++++++
 mlir/lib/Bytecode/Writer/BytecodeWriter.cpp        |  11 +++++
 mlir/lib/IR/BuiltinDialectBytecode.cpp             |  28 +++++++++++-
 mlir/lib/Tools/mlir-opt/MlirOptMain.cpp            |  39 +++++++++++++++++
 mlir/test/Bytecode/bytecode_downgrade.mlir         |   4 +-
 .../versioning/emit-builtin-version-dlti.mlir      |  16 +++++++
 .../Bytecode/versioning/emit-dialect-version.mlir  |  36 ++++++++++++++++
 .../versioning/emit-test-version-lossy.mlir        |  12 ++++++
 .../versioned_op_with_native_properties.mlir       |   6 +++
 .../Dialect/Builtin/Bytecode/builtin_fixed.mlir    |  14 ++++--
 .../Builtin/Bytecode/builtin_fixed_0.mlirbc        | Bin 5508 -> 5470 bytes
 .../Builtin/Bytecode/builtin_fixed_1.mlirbc        | Bin 0 -> 5508 bytes
 mlir/test/lib/Dialect/Test/TestDialectInterfaces.cpp |  48 ++++++++++++++++++++-
 mlir/test/lib/Dialect/Test/TestOpDefs.cpp          |   5 ++-
 16 files changed, 256 insertions(+), 11 deletions(-)
```

**形状**：接口 + writer + reader + `mlir-opt` 选项 + 文档 + 三类测试（正控、负控、带二进制 fixture 的 downgrade）。这不是「一个方言的局部改动」，而是改变所有方言表达版本能力的公共机制；所以它必须同时改文档和 Test dialect。

**它回答了哪些面**：

- spec/design：`BytecodeFormat.md` 增加 `--emit-bytecode-version` 与 `--emit-bytecode-dialect-version` 的语义。
- 接口：`parseVersion`/`verifyVersion` 让方言自己决定字符串语法与丢失检查。
- 测试：`emit-test-version-lossy.mlir` 同时验证「指定旧版本会报错」和「指定新版本可 roundtrip」。

只贴汇总：

```console
$ $BIN/llvm-lit -sv builds/pr-ctpop/tools/mlir/test/Bytecode/versioning
Total Discovered Tests: 7
  Passed: 7 (100.00%)
```

**它没有回答的面**：没有 `ReleaseNotes.md` 条目。这正说明「上游提交也不总是完美」；reviewer 可以接受，也可以要求补。你在 qtx 上不要把这个当借口——用户可见的新方言比内部选项更需要 release note。

### 30.3.4 一个负控范本：`7ae0e1c32d90`

```console
$ git show --stat --oneline 7ae0e1c32d90
7ae0e1c32d90 [mlir][bytecode] Reject dialect groups with more entries than declared (#229735)
 mlir/lib/Bytecode/Reader/BytecodeReader.cpp               |   8 ++++++++
 ...valid-attr_type_offset_section-attr_group_count.mlirbc | Bin 0 -> 87 bytes
 ...valid-attr_type_offset_section-type_group_count.mlirbc | Bin 0 -> 131 bytes
 .../invalid/invalid_attr_type_offset_section.mlir         |  13 +++++++++++++
 4 files changed, 21 insertions(+)
```

它只加了 8 行 C++，但带了两个二进制恶意样本和两条 `RUN: not mlir-opt ...`。提交信息写明「fuzzing 发现，assertions 下触发 `SmallVector::operator[]`，release 下内存破坏」。这是「负控测试应该长什么样」的范本：**不是补一条 `expected-error` 就算完，而是把触发条件做成可复现的输入**。

---

## 30.4 reviewer 会问什么

### 30.4.1 「为什么不是上游已有的 dialect？」

这是新方言 PR 的第一道门。对 qtx，最容易被拿来对比的是 `quant` 和 `linalg`。你必须在 PR 开头给出可验证的差异，而不是「我们的更好」：

- `quant` 确实存在，但它提供的是 `quant.qcast` / `quant.dcast` / `quant.scast` 和 `QuantizedType`（`mlir/include/mlir/Dialect/Quant/IR/QuantOps.td:31,105,181`；`QuantTypes.h:51,323`），重点是量化类型系统与 cast 边界。
- `quant` 在 `mlir/Maintainers.md:154` 被标为 **unmaintained**。这不等于「可以随便替代」，反而意味着 reviewer 会问：你是要复活它、扩展它，还是另起一个长期维护的方言？
- qtx 的差异必须落在 IR 上：`!qtx.qtensor` 把 shape/storage/scale/zero point 都放进类型；qtx 提供 `quantize`/`dequantize`/`add`/`requantize`/`matmul`，并把 `matmul` 的 scale 关系写进 verifier。若这些都能用 `quant` + `linalg` 组合表达，reviewer 有理由拒绝新方言。

**准备方式**：在 PR 描述里放一张三列表：`quant` 能做什么、`linalg` 能做什么、qtx 多出什么；每一行都给源码或 spec 链接。

### 30.4.2 「abstraction 边界在哪里？」

qtx 的边界必须能一句话说清，并且能在代码里找到对应的拒绝：

- 只做 per-tensor，不支持 per-channel/block（`qtx-spec.md` 的非目标）。
- 只做静态 ranked tensor，不支持动态 shape。
- 不实现 `BufferizableOpInterface`，先降到 `linalg` 再 bufferize。
- `qtx.matmul` 只支持 2D × 2D、对称量化、zero point 为 0、result scale = lhs.scale × rhs.scale。

reviewer 会拿这些边界去对照 verifier：如果 spec 说「不支持动态 shape」，verifier 必须有一条负控拒绝 `?`；如果 spec 说「matmul 只支持对称量化」，verifier 必须拒绝非零 zero point。**边界不是文档里的形容词，是负控测试。**

### 30.4.3 「命名会不会后悔？」

ArmSVE 的提交信息给了一个真实样本：

```text
For now, I am using the generic name arm_sve.fmla. If we later add the
vector variant, we should rename this op to distinguish the two forms.
The replacement name is TBD.
```

reviewer 对命名的典型追问是：

- `qtx.qtensor` 与 `quant.uniform` 的关系是什么？为什么不是 `qtx.tensor`？
- `qtx.quantize`/`dequantize` 与 `quant.qcast`/`dcast` 是否会让用户混淆？前缀是否足够？
- `qtx.matmul` 只支持 2D，未来支持 batched 时是否要改名？
- `qtx.add` 的溢出语义（wrap）是否应该体现在名字里，还是靠文档？

命名问题的代价不是「不好看」，而是**以后改名要破坏文本 IR 和 bytecode**。能在 PR 阶段定下来的，不要留到 merge 后。

### 30.4.4 「兼容性代价是什么？」

对 qtx 这种新方言，旧 IR 里不会出现 `qtx.*`，所以「新增」本身不破坏旧 IR。但 reviewer 仍会问：

- 新方言是否注册进所有需要的工具/绑定？没有注册的 dialect 在 `mlir-opt` 里会以 unregistered 形式出现。
- type 语法是否稳定？qtx 目前没有 `BytecodeDialectInterface`，type 在 `.mlbc` 里走文本回退；改 `printType`/`parseType` 就是改 bytecode 兼容性（Ch 29）。
- 是否设置 `useStrictPropertiesInAssemblyFormat = 0`？qtx 设了（`QtxDialect.td:44`），而 LLVM 24 已把它标为 deprecated（`mlir/docs/ReleaseNotes.md:38-44`）。上游化前要迁移。
- 是否新增 C API？MLIR C API 目前「no stability guarantees」（`mlir/docs/CAPI.md:3-16`），但 `DeveloperPolicy.md:720-741` 仍要求测试、文档和 release note。

### 30.4.5 「测试覆盖够吗？」

LLVM 的政策很直接：新功能必须有测试（`llvm/docs/DeveloperPolicy.md:197-198`），功能测试优先用 FileCheck + 最贴近的工具。qtx 当前的家底是：

只贴汇总：

```console
$ /home/ubuntu/llvm/builds/pr-ctpop/bin/llvm-lit -sv /tmp/qtx-build/test
Total Discovered Tests: 5
  Passed: 5 (100.00%)
```

五个文件分别是 parse/print、verifier 负控、fold、conversion、show-dialects；`verify-errors.mlir` 里有 22 条 `expected-error`。这比「只有 happy path」好得多，但仍有两个缺口：

- **没有独立 bytecode lit**：`grep -rn "emit-bytecode\|mlbc" qtx/test` 没有结果。
- **没有 e2e**：qtx → linalg → LLVM → 运行的链路还没有测试（Ch 25 的 L5）。

reviewer 不会因为你写了 22 条负控就放过 bytecode；这两层抓的是不同的 bug。

**fold 与 conversion 的评审形状**也不同。fold 不是「能折叠」就算过：reviewer 会问折叠前后的数值是否严格相等、是否引入未注册方言的值、是否破坏 use-list/类型；qtx 的 `qtx.add(x, zero) → x` 需要证明 zero 的每个 stored 值都等于 zero-point，而不是「看起来像零」。conversion 则看 legality、type converter 的 1:N 映射、materialization，以及输出是否真的不再含 `qtx.`；qtx 的测试用 `--implicit-check-not=qtx.` 就是在断言最后一条。

### 30.4.6 「文档和 release note 呢？」

qtx 已经有 `add_mlir_doc` target（`qtx/include/qtx/IR/CMakeLists.txt:12-13`），这是加分项。PR 里要说明：

- `ninja QtxOpsDocGen QtxDialectDocGen` 通过，生成物在 `docs/Qtx/`。
- ODS 的 `summary`/`description` 与 spec 一致，没有 TODO。
- 新方言是用户可见变化，应在 `mlir/docs/ReleaseNotes.md` 的当前 release 小节加条目；如果改变默认行为，放 `Potentially Breaking Changes`。

### 30.4.7 「谁来维护？」

`mlir/Maintainers.md` 把维护者按 Core、Egress、Tensor Compiler 等区域列出；新方言如果没有明确的维护者，reviewer 会担心它变成下一个 `quant`（unmaintained）。PR 里至少要回答：

- 谁是长期维护者？是否已有提交权限？
- 如果维护者离开，方言是删除、移到下游，还是由 core 接管？
- 测试是否足够让非作者也能修？

---

## 30.5 怎么找 reviewer

### 30.5.1 `mlir/Maintainers.md` 是主入口

`llvm/docs/Contributing.md:106-117` 说得很明确：合适的 reviewer 是你要修改的项目的 maintainer，以及在该区域工作的人；找不到人时可以在评论里 `@name`，一周没有回应可以礼貌 ping 一次。

对 qtx，路径大致是：

1. 先看 `mlir/Maintainers.md` 的 **Tensor Compiler → Accessory Dialects**，`quant` 在那里被标为 unmaintained（`:154`），所以不要默认「quant 的维护者会接」。
2. 如果主张这是核心 IR/类型系统变化，看 **Core**（`:12` 起）与 **Dialect Conversion**（`:35`）。
3. 如果只是 op 添加、贴近某个后端，找对应方言维护者，例如 SPIR-V（`:92`）或 arm_sve（`:106`）。
4. 新方言没有条目时，找该区域的 lead maintainer，或在 PR 里明确「需要一位 sponsor」。

### 30.5.2 `.github/CODEOWNERS` 只是补充

本树的 `.github/CODEOWNERS` 只有少量 MLIR 条目：tablegen（`:62-64`）、properties（`:66-67`）、若干 interface（`:69-85`）。它**不覆盖每个方言**，也不会因为你新建 `qtx/` 就自动给你一个 reviewer。正确用法是：

- 改到 `mlir/lib/TableGen` 或 `mlir/tools/mlir-tblgen`：按 CODEOWNERS 找 `@krzysz00`。
- 改到 Tiling/ValueBounds/Subset 等接口：按条目找对应 owner。
- 新方言：以 `Maintainers.md` 为主，CODEOWNERS 只能帮你确认「核心生成器/接口」这一刀该找谁。

### 30.5.3 找人的礼貌与节奏

- 一次只 @ 2–3 个最相关的人，不要群发整个 maintainer 列表。
- 新贡献者没有权限添加 reviewer 时，在 PR 评论里 `@name` 并说明「would you be the right reviewer / could you redirect?」。
- 一周没有回应再 ping；`Contributing.md:119-122` 明确说 ping 频率是一周一次。
- 如果 reviewer 说「这属于 X 的领域」，按他的 redirect 走，不要争辩。

---

## 30.6 PR 流程：从 fork 到 squash

### 30.6.1 分支与提交

LLVM 的 GitHub 指南建议**一个 PR 初始只含一个自包含提交**；多个独立改动拆成多个 PR（`llvm/docs/GitHub.md:45-50`）。典型流程（除 `git remote -v` 外，下面的写操作没有在本树执行——只读树且无 fork 写权限，是流程示意）：

```console
$ git remote -v   # 节选
dsl4llvm  https://github.com/dsl4llvm/llvm-project.git (fetch)
origin    https://github.com/nodecoda/llvm-project.git (fetch)
upstream  https://gh-proxy.com/https://github.com/llvm/llvm-project.git (fetch)
$ git switch -c qtx-upstream
$ git add mlir/include/mlir/Dialect/Qtx mlir/lib/Dialect/Qtx mlir/test/Dialect/Qtx
$ git commit -m "[mlir][qtx] Add quantized tensor dialect"
$ git push <your-fork> qtx-upstream
$ gh pr create --title "[mlir][qtx] Add quantized tensor dialect" \
    --body-file /tmp/qtx-pr.md
```

`git remote -v` 是本树真实输出；`gh --version` 在本机是 `2.103.3`。LLVM 当前流程不要求 `Signed-off-by`，不要照搬其他项目的 DCO 习惯；提交标题的第一行会变成 PR 标题的默认值（`GitHub.md:56-58`）。

### 30.6.2 review 期间：fixup，不要 force push

`GitHub.md:84-94` 的建议是：更新 PR 时追加 fixup 提交，而不是 force push，这样 reviewer 能看见增量；合并前再 squash（以下为流程示意，未在本树执行）：

```console
$ git commit --fixup=<review-comment-commit>
$ git rebase -i --autosquash upstream/main
$ gh pr merge --squash --delete-branch
```

注意 `GitHub.md:107-117`：review 期间一般避免 rebase + force push；只有为了修依赖/测试，或已经批准后准备落地时，才 rebase。强行 force push 会让旧评论失去上下文，reviewer 可能要求你重新走一遍。

### 30.6.3 合并：只有 squash

`GitHub.md:140-172` 明确：LLVM monorepo 的网页界面只提供 **Squash and Merge**；CLI 用 `gh pr merge --squash --delete-branch`，不要用 `--rebase` 或 `--merge`。squash 后：

- PR 标题和描述成为最终 commit message（`GitHub.md:135-137`）。
- PR 内每个 commit 的 message 不会被保留。
- 没有写权限的贡献者要显式请 reviewer 代按 merge（`GitHub.md:151-154`）。

这意味着**PR 描述不是附件，是最终提交信息**。你在描述里写的动机、测试命令、兼容性说明，会永久留在 `git log` 里。

---

## 30.7 qtx PR 描述草稿

下面是一份可以直接改的模板。它按 reviewer 的阅读顺序组织：先动机，再边界，再证据，最后风险。

```markdown
# [mlir][qtx] Add quantized tensor dialect

## Motivation

qtx models the boundary between floating-point tensors and per-tensor
quantized tensors. Frontends that have already decided to quantize need a
small, self-contained IR whose values carry their quantization parameters,
so that real values are computable from the IR alone.

## Design and scope

- `!qtx.qtensor<shape, storage, scale, zeroPoint>`: static ranked tensors,
  integer storage, scale > 0, zero point in storage range.
- Ops: `qtx.constant`, `qtx.quantize`, `qtx.dequantize`, `qtx.add`,
  `qtx.requantize`, `qtx.matmul`.
- Non-goals (v0.1): per-channel/block quantization, dynamic shapes,
  training/fake-quant, `BufferizableOpInterface`.

Spec: <link to the qtx spec / design doc>.

## Why not `quant` / `linalg`?

- `quant` provides cast ops and a quantized type system, and is marked
  unmaintained in `mlir/Maintainers.md`. qtx carries shape and qparams in
  the type and defines arithmetic/requantization semantics.
- `linalg` is the lowering target, not the boundary: qtx lowers to
  `linalg.generic` / `linalg.matmul` plus `arith`.

## Semantics

- quantize: `clamp(round(x / scale) + zero_point, min, max)`.
- dequantize: `(stored - zero_point) * scale`.
- add: integer add in the stored domain, wrap-around on overflow.
- matmul: 2D x 2D, symmetric only, result scale = lhs.scale * rhs.scale,
  i32 accumulation, saturating store.
- requantize: f64 intermediate, then clamp to target storage.

## Tests

- `llvm-lit -sv /tmp/qtx-build/test` -> 5/5.
- 22 `expected-error` checks for malformed types and ops.
- `qtx-opt -convert-qtx-to-linalg` with `--implicit-check-not=qtx.`.
- bytecode: `qtx-opt --emit-bytecode` round-trip (TODO: add lit test).

## Compatibility

- New dialect: no existing IR changes.
- No C API in this patch.
- `useStrictPropertiesInAssemblyFormat = 0` is temporary; migration is
  planned before upstreaming.

## Documentation and release note

- `ninja QtxOpsDocGen QtxDialectDocGen` passes; generated docs under
  `docs/Qtx/`.
- Release note: new dialect, v0.1 scope, lowering path.

## Open questions

- Should `qtx.matmul` be named `qtx.matmul_2d` before batched support?
- Should the bytecode dialect version start at 1 now, or when the first
  type-parameter change lands?
```

这份草稿里有两处故意留成 TODO：bytecode lit 和 strict properties 迁移。**不要把它们藏起来**；reviewer 更愿意看到你明确知道缺口，而不是在 review 里才发现。

---

## 30.8 会被拒的 7 种补丁

**1. 没有动机，只有 API。**
「我加了一个方言」不是动机。reviewer 会问「谁会用、替代了什么、为什么现在需要」。ArmSVE 的提交信息给指令链接和范围，SPIR-V 的提交信息给「现有属性表达不了 null pointer」；qtx 必须给「前端已经决定量化，需要一个自足的边界 IR」。

**2. 重复已有方言，却不解释边界。**
`quant` 存在且 unmaintained（`Maintainers.md:154`），`linalg` 能表达 matmul。如果 qtx 不能用 IR 差异回答「为什么不是它们」，就会被要求改成扩展 `quant` 或下游 dialect。准备一张能力对比表，每行给源码依据。

**3. 语义含糊。**
rounding 是 ties-to-even 还是 toward-zero？溢出是 wrap 还是 saturate？`matmul` 的 scale 必须相等还是乘积？这些不在 PR 里写清，verifier、fold、conversion 就没有共同规格；reviewer 无法判断测试对错。

**4. 只有 happy path。**
只测 `qtx-opt good.mlir` 能输出，等于没测 verifier。LLVM 要求新功能有测试（`DeveloperPolicy.md:197-198`）；qtx 的 22 条 `expected-error` 是正面例子，但还缺 bytecode 负控（截断/坏版本/坏 type）。

**5. 破坏兼容却没有版本/迁移。**
改 type 语法、改 op 名、改默认属性，都会让旧文本 IR 或旧 `.mlbc` 失效。要么保留旧 parser/alias，要么实现 `BytecodeDialectInterface` + `upgradeFromVersion`（Ch 29），并在 release note 里写迁移。`BytecodeFormat.md:9-12` 的兼容性承诺以「方言不变」为前提，方言变了就是你的责任。

**6. 巨型混合 PR。**
功能 + 重命名 + clang-format + 测试重构塞进一个 PR，reviewer 无法分辨哪个 diff 是语义变化。`GitHub.md:45-50` 建议独立改动拆 PR；格式化改动最好单独一个 commit，必要时单独 PR（`Contributing.md` 的 formatting 小节）。

**7. 文档/release note 与行为不一致。**
ODS 的 `summary` 说 per-tensor，实现支持 per-channel；或者新方言没有 release note。生成文档会放大错误，release note 缺失会让用户升级时踩坑。reviewer 有理由直接 block，直到文档与行为对齐。

---

## 30.9 踩雷集锦

**1. PR 标题写成 `fix` 或 `update qtx`。**
squash 后 PR 标题就是 commit 标题（`GitHub.md:135-137`）。`fix` 会让 `git log --grep=qtx` 找不到这次变更，也会让 release note 作者无法归类。正确格式是 `[mlir][qtx] Add ...` / `[mlir][qtx] Fix ...`，和本树真实提交一致。

**2. review 期间 force push。**
`GitHub.md:107-109` 明确说这会让旧评论失去上下文。reviewer 看到的是「整个 PR 变了」，不是「你改了哪三行」；轻则被要求重开 review，重则直接失去耐心。用 fixup commit，合并前再 autosquash。

**3. 只跑自己的 lit，不跑相关套件。**
qtx 的 5/5 只证明 qtx 自己；如果改了 `mlir/lib/TableGen` 或公共接口，必须跑 `check-mlir` 的相关子集。真实反例：`259f23bb2a09` 是对 `c750212b8c7c` 的 revert，原因就是「investigating the build failure」——合并后构建失败，代价是整笔回滚。

**4. 在 PR 里贴未验证的性能数字。**
「qtx 比 linalg 快 20%」如果没有命令、输入、机器、重复次数，reviewer 会当作噪音；更糟的是数字后来复现不了，整段论证失去可信度。要么给可复现脚本和原始输出，要么删掉。

**5. 把「上游也这样」当理由。**
`64bccb9d9ac0` 没有 release note，不代表你的新方言也可以不写。上游提交的缺口是历史事实，不是政策；reviewer 完全可以要求你补。

**6. 忽略 strict properties 迁移。**
qtx 现在用 `useStrictPropertiesInAssemblyFormat = 0`（`QtxDialect.td:44`），LLVM 24 已标 deprecated（`ReleaseNotes.md:38-44`）。如果 PR 里不处理，reviewer 会要求先迁移；迁移会改 assembly format 和测试，最好在开 PR 前做完。

---

## 30.10 对比与取舍

| 选择 | 什么时候用 | 代价 | 什么时候不要用 |
|---|---|---|---|
| 新方言 | 抽象、类型、语义都无法用现有方言表达 | 维护责任、review 门槛最高 | 只是几个 op 的组合，能扩展已有方言 |
| 扩展现有方言 | 语义属于同一抽象层，维护者同意 | 受现有设计约束、兼容性包袱 | 现有方言已 unmaintained 或抽象不匹配 |
| 一个 PR 做完 | 改动自包含、可一次 review | diff 大、review 周期长 | 功能 + 重命名 + 格式化混合 |
| 拆成多个 PR | 每个 PR 可独立验证/回滚 | 需要协调 landing 顺序 | 拆开后每个 PR 都不能独立通过测试 |
| fixup + squash | 正常 review 流程 | 需要最后 autosquash | 已经批准、只差 rebase 落地 |
| 直接 force push | 极少（修依赖/测试） | 丢失评论上下文 | 正常 review 期间 |

一句话：**review 的成本不在 diff 行数，而在 reviewer 需要同时在脑子里持有的不变量数量。**拆 PR、写清语义、补负控，都是在减少这个数量。

---

## 30.11 动手练习

1. **复现 diff 形状**：对 `7b085fa42237`、`9e1c09541c57`、`64bccb9d9ac0` 各跑一次 `git show --stat`，把「改了哪些层、缺哪些面」填进 30.2 的九面表。不要只看行数。
2. **跑真实测试**：分别跑 ArmSVE 两个测试、SPIR-V `structure-ops.mlir`、`Bytecode/versioning`，记录 pass 数；解释为什么 `64bccb9d9ac0` 需要 binary fixture，而 ArmSVE 不需要。
3. **写 qtx PR 描述**：用 30.7 的模板，补上真实的 5/5 输出、22 条负控、conversion 命令；然后圈出你认为 reviewer 最可能追问的三行。
4. **找 reviewer**：从 `mlir/Maintainers.md` 选 3 个可能的相关方，写一句给每个人的具体问题；再从 `.github/CODEOWNERS` 确认哪些文件会触发自动 owner。
5. **revert 复盘**：读 `259f23bb2a09` 的提交信息与 `c750212b8c7c` 的 diff，写一段「如果当时多跑哪条 CI/测试，可能避免 revert」。
6. **七种拒绝自检**：把 30.8 的七条做成 checklist，对 qtx 当前实现逐条打分；把不通过的项变成 PR 里的 TODO 或修复计划。

---

## 30.12 本章重点整理

- 一个方言补丁有九个面：动机、spec、ODS、verifier、fold、conversion、测试、文档、release note；每个面只能回答一类问题。
- diff 形状是可读的评审负担：ODS + 测试 + conversion 注册是最小完整 op；跨层功能必须同时改接口、文档和测试。
- 新方言的第一道门是「为什么不是已有方言」；qtx 必须用 IR 差异回答 `quant`/`linalg`，并面对 `quant` unmaintained 的事实。
- reviewer 会追问命名、兼容性、测试覆盖、维护者；这些都要在 PR 描述里主动回答。
- `mlir/Maintainers.md` 是找 reviewer 的主入口，`.github/CODEOWNERS` 只覆盖少数核心路径。
- LLVM 的 PR 流程：fork/branch、一个自包含提交、review 期间 fixup 不 force push、批准后 rebase、squash merge；PR 标题/描述就是最终 commit message。
- 会被拒的七种补丁：无动机、重复方言、语义含糊、只有 happy path、破坏兼容无迁移、巨型混合 PR、文档/release note 不一致。

---

## 30.13 自我检核

- [ ] 我能用一个真实 hash 说明「最小完整 op 添加」的 diff 形状。
- [ ] 我能解释为什么 `64bccb9d9ac0` 要改文档、接口、reader/writer 和三类测试。
- [ ] 我能用源码证据回答「qtx 为什么不是 quant 的重复」。
- [ ] 我能列出 qtx 当前测试矩阵的五个文件和两个缺口。
- [ ] 我能从 `Maintainers.md` 和 `CODEOWNERS` 各找出一个合适的 reviewer 线索。
- [ ] 我能说出 review 期间为什么用 fixup 而不是 force push。
- [ ] 我能写出一个包含动机、边界、测试、兼容性、release note 的 PR 描述。
- [ ] 我能对七种会被拒的补丁逐条给出 qtx 的自检结果。

---

## 30.14 延伸阅读

- **[LLVM GitHub User Guide](https://llvm.org/docs/GitHub.html)**：读 Creating Pull Requests、Rebasing、Landing your change 三节；本章 30.6 的命令与规则都来自这里。
- **[LLVM Contributing](https://llvm.org/docs/Contributing.html)**：读 Code Reviews 与 Test Cases 两节；reviewer 选择、ping 频率、测试要求。
- **[LLVM Developer Policy](https://llvm.org/docs/DeveloperPolicy.html)**：读 Release Notes、Test Cases、C API Changes；本章 30.4/30.8 的政策依据。
- **`mlir/Maintainers.md`**：读 Core、Egress、Tensor Compiler 三节；注意 `quant` 在 `:154` 被标为 unmaintained。
- **[MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：reviewer 会用这里的 ODS/属性/类型规范来检查你的声明是否合格。
- **[MLIR Bytecode Format](https://mlir.llvm.org/docs/BytecodeFormat/)**：兼容性问题的共同语言；配合 Ch 29 读。
- **真实 PR**：[#239175](https://github.com/llvm/llvm-project/pull/239175)（ArmSVE FMLA）、[#241765](https://github.com/llvm/llvm-project/pull/241765)（SPIR-V null attr）、[#233149](https://github.com/llvm/llvm-project/pull/233149)（dialect version 选择）；对照本树的 `git show` 读 diff。

---

→ 下一章：[Ch 31 — 端到端复盘](./31-end-to-end-retrospective.md)
