# Final Project — 交付一个 upstream-ready 的 qtx 方言

> **目标**：把 qtx v0.1 推进到可评审的 v0.2。v0.1 已经能 parse、verify、fold、降级到 linalg；v0.2 要补的是“让别人敢合并”的那部分：bytecode 往返、五层 lit 矩阵、可再生成的文档、release note、PR 描述，以及一个能证明接口能力的可选扩展。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，LLVM/MLIR `24.0.0git`（assertions ON）。qtx 构建在 `/tmp/qtx-build`，当前 lit 5/5。所有实验放 `/tmp/mlir-de-w13/` 或你自己的 `/tmp/qtx-v02/`。
>
> **前置**：Ch 14–31。你需要已经读过 qtx 的 spec、ODS、verifier、fold、conversion 与 e2e；本 Project 不再解释这些机制，只给交付标准与参考做法。
>
> **交付形态**：一个可 `git format-patch` 的提交序列（建议 5–7 个提交），加上一份能直接粘贴到 GitHub 的 PR 描述。最终目录里应当有 `qtx/test/Bytecode/`、`qtx/test/Integration/`、`qtx/docs/ReleaseNotes.md`（或 PR 里的 release-note 片段）。
>
> **证据约定**：本文中标注 `实测` 的命令都在本机跑过；标注 `参考` 的代码/测试是结构模板，需要你在自己的 v0.2 工作副本里落地后再验证。不要把 `参考` 的输出当成已经发生的输出。

---

## F.1 起点：v0.1 已经有什么，v0.2 还缺什么

先对齐基线。qtx v0.1 的事实（全部可复查）：

| 项 | 事实 | 证据 |
|---|---|---|
| 类型 | `!qtx.qtensor<shape, storage, scale : f32, zp : i32>` | `qtx/include/qtx/IR/QtxTypes.td:24-53` |
| op | 6 个：`constant`/`quantize`/`dequantize`/`add`/`requantize`/`matmul` | `QtxOps.td:21/54/90/123/158/191` |
| 负控 | 22 条 `expected-error` | `grep -c expected-error qtx/test/IR/verify-errors.mlir` |
| lit | 5 个文件 / 5 个测试，5/5 | `ninja -C /tmp/qtx-build check-qtx` |
| conversion | 6 个 pattern，0 个 `qtx.` 残留 | `qtx/test/Conversion/convert-to-linalg.mlir:1-2` |
| e2e | 手工 pipeline 可跑到可执行文件 | Ch 31.8 |
| 文档 | `QtxOpsDocGen`、`QtxDialectDocGen` 已存在 | `qtx/include/qtx/IR/CMakeLists.txt:12-13` |
| bytecode | 无测试 | `find qtx/test -type f` 只有 5 个 `.mlir` |
| 类型文档 | 无 `-gen-typedef-doc` | 同上 |
| release note / PR | 无 | — |

v0.2 的定义不是“功能更多”，而是**每一层都有可回归的证据**：

1. `ninja check-qtx` 从 5 个测试增长到 ≥ 8 个（5 + 3 个新文件），全部通过；
2. `--emit-bytecode` 写出的文件能被 `qtx-opt` 读回，且文本与直接打印一致；
3. 版本拒绝有测试，而不是靠“应该会报错”；
4. `qtx-doc` 能生成类型、op、dialect 三份文档，且 CI 能发现漂移；
5. e2e 从手工脚本变成 lit（或至少一条可复制命令 + 退出码）；
6. PR 描述能独立回答“为什么、怎么做、怎么验、兼容性、替代方案”。

---

## F.2 交付物清单

| # | 交付物 | 必做/选做 | 完成判据 |
|---|---|---|---|
| 1 | bytecode roundtrip | 必做 | `--emit-bytecode` 写、读回、与文本输出 `diff` 一致 |
| 2 | bytecode 版本拒绝 | 必做 | 非法版本请求返回非 0，且诊断被 FileCheck 锁定 |
| 3 | L1 parse/print | 必做 | 至少新增 2 个往返用例（含 0 维、可选 matmul 结果） |
| 4 | L2 verifier 负控 | 必做 | 每个 op 至少 1 条新负控，覆盖 v0.1 未覆盖的分支 |
| 5 | L3 fold | 必做 | 5 类 sound fold 各有正控 + 1 条 anti-fold |
| 6 | L4 conversion | 必做 | 6 个 pattern 都被 FileCheck 覆盖，signedness 有负控 |
| 7 | L5 e2e | 必做 | 从源 IR 到可执行文件，退出码被测试锁定 |
| 8 | 文档 | 必做 | `QtxTypesDocGen` 存在；三份 `.md` 可再生成 |
| 9 | release note + PR | 必做 | 各一份草稿，含测试命令与兼容性说明 |
| 10 | 接口扩展 | 选做（二选一） | Bufferizable external model 或 matmul TilingInterface |

建议的提交拆分：`[qtx] Add bytecode tests`、`[qtx] Add L1/L2 coverage`、`[qtx] Add L3/L4 negative controls`、`[qtx] Add e2e test`、`[qtx] Generate type docs`、`[qtx] Add release note and PR material`、`[qtx] Add <optional interface>`。每个提交都能单独通过 `check-qtx`。

---

## F.3 评分 rubric（总分 100）

必做 80 分，选做 20 分；第 9、10 项**二选一，不叠加**。每项 10–20 分，分数按“证据是否可复现”给，不按代码行数给。

| # | 项目 | 分值 | 满分证据 |
|---|---|---|---|
| 1 | 基线干净 | 10 | 新工作副本 `cmake` + `ninja qtx-opt check-qtx` 成功，原有 5/5 不回归 |
| 2 | L1 parse/print | 10 | 2 个新用例；`qtx-opt %s \| qtx-opt \| diff` 通过；前缀完整 |
| 3 | L2 verifier 负控 | 10 | 每个 op ≥1 条新 `expected-error`；诊断锚在 verifier 而非 ODS 通用约束 |
| 4 | L3 fold | 10 | 5 类规则、6 条正控 + 1 条 anti-fold；手算期望值，不抄输出 |
| 5 | L4 conversion | 10 | 6 个 pattern 全覆盖；`ui8` 的 `extui/maxui/minui` 被锁定 |
| 6 | L5 e2e | 10 | 一条命令跑到可执行文件；`qtx.`/`unrealized` 计数为 0；退出码被 CHECK |
| 7 | bytecode | 10 | 写/读/diff；版本拒绝；测试在 `qtx/test/Bytecode/` |
| 8 | 文档 + release + PR | 10 | `QtxTypesDocGen`；release note 草稿；PR 描述五段齐全 |
| 9 | 选做 A：Bufferizable | 20 | 至少 3 个 op 的 external model + 注册 + one-shot 测试；其余 op 有书面取舍 |
| 10 | 选做 B：Tiling | 20 | `qtx.matmul` 可被 `tile_using_for` 切成 1x1 tile；K 不可切有文档 |

选做细则：

- **A（20 分）**：10 分 = `qtx.quantize` + `qtx.add` + `qtx.dequantize` 能过 one-shot bufferize（函数内、无 qtensor 函数参数/返回值）；6 分 = `requantize` 也覆盖；4 分 = `matmul` 覆盖，或在 PR 里明确写出“为什么不做”并给出测试边界。
- **B（20 分）**：6 分 = ODS 增加 accumulator/init 并通过 verifier；6 分 = 4 个 TilingInterface 方法正确（M/N parallel，K 整个保留）；4 分 = transform 脚本切 1x1 生成 4 个 tile + `insert_slice`；4 分 = 文档说明 K 不可切、未做 fusion。

等级：

| 分数 | 含义 |
|---|---|
| 90–100 | upstream-ready：reviewer 只需要问设计问题，不需要补测试 |
| 75–89 | 可评审：主体完整，有 1–2 个明确 TODO |
| 60–74 | 还需一轮：至少一层测试或文档缺失 |
| < 60 | 不可评审：happy path 之外没有证据 |

---

## F.4 分段实作（6 步）

### Step 1 — 建工作副本与基线（约 30 分钟）

不要直接改课程仓库里的 `qtx/`。复制到 `/tmp/qtx-v02`，用同一套 MLIR 构建：

```console
$ cp -r /home/ubuntu/Learning-with-Claude/compilers/mlir_dialect_engineering/qtx /tmp/qtx-v02
$ cmake -G Ninja -S /tmp/qtx-v02 -B /tmp/qtx-v02-build \
    -DMLIR_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/mlir \
    -DLLVM_DIR=/home/ubuntu/llvm/builds/pr-ctpop/lib/cmake/llvm \
    -DCMAKE_BUILD_TYPE=Release
$ ninja -C /tmp/qtx-v02-build qtx-opt check-qtx
```

期望结尾：

```text
Total Discovered Tests: 5
  Passed: 5 (100.00%)
```

完成判据：`/tmp/qtx-v02-build/bin/qtx-opt` 能跑 `qtx-opt --show-dialects`，输出含 `qtx`。如果这一步失败，先回到 Ch 2 检查 `MLIR_DIR`，不要往下写测试。

### Step 2 — 补 L1/L2，把矩阵骨架搭起来（约 2 小时）

目标不是“多写测试”，而是让每一层有一个明确的入口文件：

```text
qtx/test/
├── IR/parse-print.mlir          # L1（已有，补 0 维与 matmul 可选结果）
├── IR/verify-errors.mlir        # L2（已有，补每个 op 的未覆盖分支）
├── Transforms/fold.mlir         # L3（已有，补 anti-fold 变体）
├── Conversion/convert-to-linalg.mlir  # L4（已有，补 requantize/unsigned）
├── Bytecode/roundtrip.mlir      # 新增
├── Bytecode/version.mlir        # 新增
└── Integration/e2e-linalg-llvm.mlir   # 新增（L5）
```

L1 的两个新用例建议：

1. **0 维类型**：`!qtx.qtensor<si8, 0.25 : f32, 0 : i32>`，配 `dense<-3>`；验证空 shape 的打印与 `dense<>` 的空张量。
2. **matmul 可选结果**：一个带 `->`、一个不带 `->`，两者打印后都应带完整结果类型。

L2 的补法：先跑 `grep -n "emitOpError" qtx/lib/IR/QtxOps.cpp`，每个 `emitOpError` 至少对应一条 `expected-error`。当前 22 条负控里，`qtx.constant` 的 element type 不匹配、`qtx.dequantize` 的 f32 检查、`qtx.matmul` 的 rank 检查都还可以再加边界值。

完成判据：`ninja -C /tmp/qtx-v02-build check-qtx` 仍然全绿，且新增测试在**故意改坏 verifier 时**会变红（至少手动验证一次）。

### Step 3 — bytecode 三件套（约 1.5 小时）

需要三个测试点：

1. **写读往返**：`qtx-opt %s --emit-bytecode -o %t.mlirbc`，再 `qtx-opt %t.mlirbc`，输出与 `qtx-opt %s` 做 `diff`。
2. **版本拒绝（writer 侧）**：`qtx-opt %s --emit-bytecode --emit-bytecode-version=99` 必须失败，诊断含 `unsupported version requested 99`。
3. **方言版本拒绝**：`qtx-opt %s --emit-bytecode --emit-bytecode-dialect-version=qtx=2` 必须失败，诊断含 `dialect 'qtx' does not support emitting bytecode version '2'`。

先手工验证（实测）：

```console
$ QTX=/tmp/qtx-build/bin/qtx-opt
$ $QTX qtx/test/IR/parse-print.mlir --emit-bytecode -o /tmp/mlir-de-w13/pp.mlirbc
$ echo $?
0
$ $QTX /tmp/mlir-de-w13/pp.mlirbc > /tmp/mlir-de-w13/pp.frombc.mlir
$ echo $?
0
$ $QTX qtx/test/IR/parse-print.mlir > /tmp/mlir-de-w13/pp.text.mlir
$ diff /tmp/mlir-de-w13/pp.text.mlir /tmp/mlir-de-w13/pp.frombc.mlir && echo BYTECODE_ROUNDTRIP_OK
BYTECODE_ROUNDTRIP_OK
```

版本拒绝（实测）：

```console
$ $QTX qtx/test/IR/parse-print.mlir --emit-bytecode --emit-bytecode-version=7 -o /tmp/x.bc
... error: unsupported version requested 7, must be in range [0, 6]
$ $QTX qtx/test/IR/parse-print.mlir --emit-bytecode --emit-bytecode-dialect-version=qtx=2 -o /tmp/x.bc
... error: dialect 'qtx' does not support emitting bytecode version '2'
```

注意：`kVersion = 6` 在 `mlir/include/mlir/Bytecode/Encoding.h:53`；上界会随上游变化。测试里用 `99`，只 CHECK `unsupported version requested 99`，不要 CHECK `[0, 6]`。

完成判据：两个新测试文件在 `check-qtx` 里 PASS；把 `--emit-bytecode` 改成 `--emit-bytecode-version=0` 时测试仍然通过（说明版本没有写死）。

### Step 4 — L3/L4 深挖：负控与边界（约 2 小时）

L3 要补的不是更多 fold，而是**fold 的边界**：

- `qtx.quantize` 的输入是 `arith.constant` 且含 `nan/inf` 时不折（代码在 `QtxOps.cpp:344-380` 里有 `isfinite` 早退）；写一条测试锁住“非有限输入不折”。
- `qtx.add` 的 zero 常量必须“所有 stored 等于 zero point”；写一条“部分等于 zero point”的负控，确认不折。
- `qtx.matmul` 的 `K == 0` 折成全 zero point；再写一条 `K > 0` 但 operand 是常量的用例，确认**不**折（v0.1 没有 matmul 常量折叠）。

L4 要补两个接缝：

1. **函数返回 `!qtx.qtensor`**：确认转换后签名变成 `tensor<...>`，`func.return` 的 operand 也变。参考 `qtx/test/Conversion/convert-to-linalg.mlir:27-42`。
2. **unsigned storage**：`qtx.matmul` 的 `ui8` 版本必须出现 `arith.extui` / `arith.maxui` / `arith.minui`，不能出现 signed 变体。参考 `:63-71`。

再写一条**结构性**检查：转换后 `grep -c 'qtx\.'` 必须为 0，`grep -c 'unrealized_conversion_cast'` 必须为 0。后者不是所有 pipeline 都能保证，但在 `--convert-qtx-to-linalg` 单独跑时应当成立。

完成判据：L4 的每个 pattern 都至少有一条 CHECK 命中；把 `createExtendToI32` 的 unsigned 分支删掉，测试必须变红。

### Step 5 — L5 e2e 与回归（约 2 小时）

L5 的最小形态是一个 lit 文件，跑完整 pipeline 并执行程序。参考结构：

```mlir
// RUN: qtx-opt %s --convert-qtx-to-linalg \
// RUN:   --one-shot-bufferize='bufferize-function-boundaries' \
// RUN:   --convert-linalg-to-loops --convert-scf-to-cf \
// RUN:   --convert-cf-to-llvm --finalize-memref-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-index-to-llvm \
// RUN:   --convert-func-to-llvm --reconcile-unrealized-casts > %t.llvm.mlir
// RUN: FileCheck %s --check-prefix=NOQTX < %t.llvm.mlir
// RUN: mlir-translate --mlir-to-llvmir %t.llvm.mlir > %t.ll
// RUN: clang %t.ll -o %t.exe 2>/dev/null
// RUN: %t.exe > /dev/null 2>&1; echo $? | FileCheck %s --check-prefix=EXIT
// NOQTX-NOT: qtx.
// NOQTX-NOT: unrealized_conversion_cast
// EXIT: 1
```

需要在 `qtx/test/lit.cfg.py` 的 `tools` 里加入 `mlir-translate` 与 `clang`：

```python
tools = ["FileCheck", "mlir-opt", "mlir-translate", "clang", "qtx-opt"]
```

实测的等价命令与退出码（Ch 31.8）：pipeline 0、translate 0、clang 0、程序 1。注意 `clang` 会打印 `warning: overriding the module target triple...`，这不影响退出码；测试里重定向 stderr 即可。

完成判据：L5 在 `check-qtx` 里 PASS；把 `--convert-cf-to-llvm` 删掉，`mlir-translate` 必须报 `Dialect 'cf' not found for custom op 'cf.br'`。

### Step 6 — 文档、release note、PR（约 2 小时）

文档分三份：

```console
$ BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$ TREE=/home/ubuntu/llvm/trees/pr-ctpop
$ $BIN/mlir-tblgen --gen-op-doc -I qtx/include -I qtx/include/qtx/IR \
    -I $TREE/mlir/include qtx/include/qtx/IR/QtxOps.td -dialect=qtx -o /tmp/QtxOps.md
$ wc -l /tmp/QtxOps.md
279 /tmp/QtxOps.md
$ $BIN/mlir-tblgen --gen-typedef-doc -I qtx/include -I qtx/include/qtx/IR \
    -I $TREE/mlir/include qtx/include/qtx/IR/QtxTypes.td -o /tmp/QtxTypes.md
$ echo $?
0
```

已有的 CMake 目标（实测；已生成时输出如下，首次运行会实际生成）：

```console
$ ninja -C /tmp/qtx-build QtxOpsDocGen QtxDialectDocGen
ninja: no work to do.
```

v0.2 在 `qtx/include/qtx/IR/CMakeLists.txt` 追加一行，让类型文档也进入构建：

```cmake
add_mlir_doc(QtxTypes QtxTypes Qtx/ -gen-typedef-doc)
```

然后在 `check-qtx` 之外加一个 `check-qtx-docs`（或在 CI 里）验证 `docs/Qtx/QtxTypes.md` 存在且包含 `QTensorType`。

release note 草稿放在 `qtx/docs/ReleaseNotes.md`，上游 PR 时再移到 `mlir/docs/ReleaseNotes.md` 的 `## LLVM 24` 下（`mlir/docs/ReleaseNotes.md:11`）。PR 描述用 F.6 的模板。

完成判据：三份文档都能由命令再生成；release note 明确写出“这是新方言、会改变 IR 兼容性、需要 RFC”；PR 描述里的每条测试命令都能复制运行。

---

## F.5 五个卡点提示

1. **bytecode 测试不是“比字节”**。bytecode 里包含文件名、location、producer（Ch 6 实测：同一段 IR 换个文件名大小就变）。正确做法是“写 bytecode → 读回 → 打印文本 → 与直接打印的文本 diff”，不要 diff 二进制。
2. **lit 的 `tools` 列表是白名单**。`qtx/test/lit.cfg.py` 目前只有 `FileCheck`、`mlir-opt`、`qtx-opt`；L5 用到 `mlir-translate` 与 `clang` 时必须显式加入，否则报 `could not find 'mlir-translate'`。`clang` 在 `llvm_tools_dir`（构建的 `bin/`）里。
3. **`not` 与 `2>&1 | FileCheck` 的顺序**。版本拒绝测试要写 `not qtx-opt ... 2>&1 | FileCheck %s`，让 `not` 包住被测命令；如果写成 `qtx-opt ... 2>&1 | not FileCheck`，你测的是 FileCheck 的退出码，不是编译器的。
4. **版本上界不要写死**。`Encoding.h:53` 的 `kVersion` 会变。测试用 `--emit-bytecode-version=99`，只 CHECK “requested 99”；reader 侧的“新版本拒绝”需要手工改 bytecode header，**不要**放进 lit（字节布局随版本变）。
5. **strict properties 会改语法**。qtx 现在用 `useStrictPropertiesInAssemblyFormat = 0`（`QtxDialect.td:44`），但 24.0.0git 已把它标为 deprecated（`mlir/docs/ReleaseNotes.md:36-43`）。把选项改成 1 后，TableGen 直接报 `strict properties in assembly format requires prop-dict ... missing attribute 'round'`；改成 `prop-dict` 后，输入语法从 `{round = #qtx.round<toward_zero>}` 变成 `<round = "toward_zero">`，旧测试全部要改。这是一个**兼容性决策**，不是一行开关；如果 v0.2 不做迁移，必须在 PR 里写明“保留 legacy 到下一次 breaking change”。

---

## F.6 参考做法（关键片段）

以下 `<details>` 只给结构与关键代码，不贴完整实现。每个片段落地后都要用 F.4 的命令重新验证。

<details>
<summary>① bytecode roundtrip 测试（`qtx/test/Bytecode/roundtrip.mlir`）</summary>

```mlir
// RUN: qtx-opt %s --emit-bytecode -o %t.mlirbc
// RUN: qtx-opt %t.mlirbc | FileCheck %s
// RUN: qtx-opt %s | FileCheck %s

// CHECK-LABEL: func.func @roundtrip
// CHECK: qtx.quantize
// CHECK: qtx.matmul
func.func @roundtrip(%f: tensor<2x2xf32>,
                     %a: !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>,
                     %b: !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32>) {
  %q = qtx.quantize %f {round = #qtx.round<toward_zero>}
      : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  %m = qtx.matmul %a, %b
      : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>,
        !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32>
     -> !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32>
  return
}
```

要点：`qtx-opt %t.mlirbc` 的 FileCheck 与 `qtx-opt %s` 共用同一组 CHECK，证明“读回来的文本 == 直接打印的文本”的**结构**部分。若要逐字节相等，再加一条 `%t.first`/`%t.second`/`diff` 的 RUN（参考 `parse-print.mlir:3-5`）。

</details>

<details>
<summary>② 版本拒绝测试（`qtx/test/Bytecode/version.mlir`）</summary>

```mlir
// RUN: not qtx-opt %s --emit-bytecode --emit-bytecode-version=99 -o %t.bc 2>&1 | FileCheck %s --check-prefix=BADVER
// RUN: not qtx-opt %s --emit-bytecode --emit-bytecode-dialect-version=qtx=2 -o %t.bc 2>&1 | FileCheck %s --check-prefix=BADDIALECT
// BADVER: error: unsupported version requested 99
// BADDIALECT: error: dialect 'qtx' does not support emitting bytecode version '2'

func.func @v() {
  return
}
```

要点：不要 CHECK `must be in range [0, 6]`，上界会随 `kVersion` 变。方言版本测试会随着你实现 `BytecodeDialectInterface` 而过期；如果选做里加了它，记得把 `BADDIALECT` 改成“合法版本往返”。

</details>

<details>
<summary>③ L5 lit 与 lit.cfg 改动（`qtx/test/Integration/e2e-linalg-llvm.mlir`）</summary>

```mlir
// RUN: qtx-opt %s --convert-qtx-to-linalg \
// RUN:   --one-shot-bufferize='bufferize-function-boundaries' \
// RUN:   --convert-linalg-to-loops --convert-scf-to-cf \
// RUN:   --convert-cf-to-llvm --finalize-memref-to-llvm \
// RUN:   --convert-arith-to-llvm --convert-index-to-llvm \
// RUN:   --convert-func-to-llvm --reconcile-unrealized-casts > %t.llvm.mlir
// RUN: FileCheck %s --check-prefix=NOQTX < %t.llvm.mlir
// RUN: mlir-translate --mlir-to-llvmir %t.llvm.mlir > %t.ll
// RUN: clang %t.ll -o %t.exe 2>/dev/null
// RUN: %t.exe > /dev/null 2>&1; echo $? | FileCheck %s --check-prefix=EXIT
// NOQTX-NOT: qtx.
// NOQTX-NOT: unrealized_conversion_cast
// EXIT: 1

func.func @main() -> i32 {
  %c0 = arith.constant 0 : index
  %c = arith.constant dense<[[1.5, 1.0], [2.0, 3.0]]> : tensor<2x2xf32>
  %q = qtx.quantize %c : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> -> tensor<2x2xf32>
  %e = tensor.extract %d[%c0, %c0] : tensor<2x2xf32>
  %i = arith.fptosi %e : f32 to i32
  return %i : i32
}
```

`qtx/test/lit.cfg.py` 的 `tools` 列表补成（把多行列表合并成一行即可）：

```python
tools = ["FileCheck", "mlir-opt", "mlir-translate", "clang", "qtx-opt"]
```

要点：`EXIT: 1` 是程序返回值，不是测试失败；`%t.exe ...; echo $? | FileCheck` 让 lit 的退出码来自 FileCheck。不要把 `%t.exe` 单独放一行——它返回 1 会让该 RUN 行失败。

</details>

<details>
<summary>④ 文档生成与 release note / PR 模板</summary>

类型文档（已实测的 tblgen 命令见 Step 6）之后，在 `qtx/include/qtx/IR/CMakeLists.txt` 追加：

```cmake
add_mlir_doc(QtxTypes QtxTypes Qtx/ -gen-typedef-doc)
```

分别构建 `QtxDialectDocGen`、`QtxOpsDocGen`、`QtxTypesDocGen` 后，生成物在 `/tmp/qtx-v02-build/docs/Qtx/` 下，三份文件：`QtxDialect.md`、`QtxOps.md`、`QtxTypes.md`（本条已实测：`QtxTypesDocGen` 生成成功，输出含 `QTensorType`）。CI 里加一条：

```console
$ test -f /tmp/qtx-v02-build/docs/Qtx/QtxTypes.md
$ grep -q 'QTensorType' /tmp/qtx-v02-build/docs/Qtx/QtxTypes.md
```

release note 草稿（`qtx/docs/ReleaseNotes.md`）：

```markdown
### Quantized Tensor (`qtx`) Dialect

Added the `qtx` dialect for per-tensor quantized tensors. `!qtx.qtensor`
carries its shape, storage element type, scale and zero point in the type,
so the real value of every element is computable from the IR alone. The
dialect provides `qtx.quantize`, `qtx.dequantize`, `qtx.requantize`,
`qtx.add`, `qtx.matmul` and `qtx.constant`, with a verified lowering to
`linalg`/`arith`. Bytecode roundtrip and version rejection are covered by
`qtx/test/Bytecode/`.
```

PR 描述模板：

```text
[mlir][qtx] Add a quantization boundary dialect

Motivation: frontends decide quantization before tensor lowering; today the
qparams live in side tables, so the IR is not self-describing. qtx makes the
quantization parameters part of the type.

Design: !qtx.qtensor<shape, storage, scale, zero_point>; six ops; verifier
rejects dynamic shapes, non-integer storage, non-positive scale, out-of-range
zero points. Non-goals: per-channel, dynamic shape, training, bufferization.

Lowering: qtx -> linalg/arith (6 patterns); unsigned storage is extended and
saturated with extui/maxui/minui; function boundaries are converted with the
standard Func dialect patterns.

Verified:
- ninja -C /tmp/qtx-v02-build check-qtx -> N tests, all passed
- qtx-opt ... --emit-bytecode + read-back -> identical text
- e2e pipeline -> executable returns 1

Compatibility: new dialect; no existing IR changes. The assembly format keeps
`useStrictPropertiesInAssemblyFormat = 0` for now; migration to `prop-dict`
changes `{round = ...}` to `<round = ...>` and is tracked as a follow-up.

Alternatives considered: tensor encoding attr (rejected: qparams must
participate in type identity); direct LLVM lowering (rejected: duplicates
linalg/bufferization).
```

</details>

<details>
<summary>⑤ 选做 A：BufferizableOpInterface external model（骨架）</summary>

先明确范围：**只做函数内、qtensor 值由 op 定义的链**；函数参数/返回值仍走 `qtx → linalg`。这样你不需要改 func 的 bufferization 契约。最小覆盖 `qtx.quantize`、`qtx.add`、`qtx.dequantize`——测试从 `tensor<f32>` 函数参数开始，链上不出现 qtensor 函数边界。

下面这段是**未编译的骨架**（签名对照本树 `BufferizableOpInterface.td:505-540`），落地时先补 include、link 与注册，再用 Step 1 的构建验证。

```cpp
// qtx/lib/Transforms/QtxBufferization.cpp（新增）
struct AddBufferizable
    : public BufferizableOpInterface::ExternalModel<AddBufferizable,
                                                    qtx::AddOp> {
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const { return true; }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const { return false; }
  // 结果不与任何 operand 别名；one-shot 会为结果分配新 buffer。
  AliasingValueList getAliasingValues(Operation *, OpOperand &,
                                      const AnalysisState &) const {
    return {};
  }
  FailureOr<BufferLikeType> getBufferType(
      Operation *op, Value value, const BufferizationOptions &,
      const BufferizationState &, SmallVector<Value> &) const {
    auto qty = cast<qtx::QTensorType>(value.getType());
    auto storage = cast<IntegerType>(qty.getStorageType());
    return cast<BufferLikeType>(MemRefType::get(
        qty.getShape(), IntegerType::get(op->getContext(), storage.getWidth())));
  }
  LogicalResult bufferize(Operation *op, RewriterBase &rewriter,
                          const BufferizationOptions &options,
                          BufferizationState &state) const {
    auto addOp = cast<qtx::AddOp>(op);
    FailureOr<Value> lhs = getBuffer(rewriter, addOp.getLhs(), options, state);
    FailureOr<Value> rhs = getBuffer(rewriter, addOp.getRhs(), options, state);
    if (failed(lhs) || failed(rhs))
      return failure();
    SmallVector<Value> stack;
    auto resultType = cast<MemRefType>(
        *getBufferType(op, addOp.getResult(), options, state, stack));
    // 生成 memref 上的 elementwise loop（scf.for 或 linalg.generic）。
    // ... 省略 20 行 ...
    return success();
  }
};

void registerQtxBufferizationExternalModels(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, qtx::QtxDialect *) {
    qtx::AddOp::attachInterface<AddBufferizable>(*ctx);
    // qtx::ConstantOp / qtx::DequantizeOp 同理
  });
}
```

注册入口在 `qtx-opt.cpp` 里调用 `registerQtxBufferizationExternalModels(registry)`。测试用一个只含 `qtx.constant` + `qtx.add` + `qtx.dequantize` 的函数，跑：

```console
$ QTX=/tmp/qtx-v02-build/bin/qtx-opt
$ $QTX qtx-a.mlir --one-shot-bufferize='bufferize-function-boundaries' | grep -c 'qtx\.'
0
```

注意：`qtx.qtensor` 不是 `TensorType`，one-shot 的 `getOrCreateDestination` 不认识它，所以 `getBufferType` 必须显式返回 `memref<... x signless>`；否则会报 `unable to create initial tensors for tiling` 或 bufferization 的 type 错误。`qtx.matmul` 不在最小范围里：它的 i32 累加器需要单独设计，写清“不做”的理由即可拿满 20 分。

</details>

<details>
<summary>⑥ 选做 B：qtx.matmul 的 minimal TilingInterface（骨架）</summary>

关键设计点（Ch 18 已经论证过）：**`qtx.matmul` 没有 init，`tile_using_for` 无法为 qtensor 结果创建 destination**（`tensor::getOrCreateDestination` 只接受 `TensorType`，`mlir/lib/Dialect/Tensor/IR/TensorOps.cpp:100-103`）。所以选做 B 必须同时做一件事：给 `qtx.matmul` 加一个 accumulator/init operand，或新增 `qtx.matmul_accumulate`。最小方案是加 `accumulator`：

```tablegen
def Qtx_MatmulOp : Qtx_Op<"matmul", [Pure,
    DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let arguments = (ins Qtx_QTensorType:$lhs, Qtx_QTensorType:$rhs,
                       Qtx_QTensorType:$accumulator);
  // 语义：result = saturate(accumulator + lhs * rhs)
  // verifier：accumulator 的 shape/storage/scale 与 result 相同，zp 为 0
}
```

TilingInterface 只切 M/N，K 整段保留：

```cpp
struct MatmulTiling
    : public TilingInterface::ExternalModel<MatmulTiling, qtx::MatmulOp> {
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *) const {
    return {utils::IteratorType::parallel, utils::IteratorType::parallel};
  }
  SmallVector<Range> getIterationDomain(Operation *op, OpBuilder &b) const {
    auto ty = cast<QTensorType>(cast<qtx::MatmulOp>(op).getResult().getType());
    Value zero = b.create<arith::ConstantIndexOp>(op->getLoc(), 0);
    Value one = b.create<arith::ConstantIndexOp>(op->getLoc(), 1);
    return {Range{zero, b.create<arith::ConstantIndexOp>(op->getLoc(), ty.getShape()[0]), one},
            Range{zero, b.create<arith::ConstantIndexOp>(op->getLoc(), ty.getShape()[1]), one}};
  }
  FailureOr<TilingResult> getTiledImplementation(
      Operation *op, OpBuilder &b, ArrayRef<OpFoldResult> offsets,
      ArrayRef<OpFoldResult> sizes) const {
    // extract_slice lhs [mOff, 0] [mSize, K]
    // extract_slice rhs [0, nOff] [K, nSize]
    // extract_slice accumulator [mOff, nOff] [mSize, nSize]
    // 生成 tile 上的 qtx.matmul，insert_slice 回 accumulator
  }
  LogicalResult getResultTilePosition(
      Operation *, unsigned, OpBuilder &, ArrayRef<OpFoldResult> offsets,
      ArrayRef<OpFoldResult> sizes, SmallVector<OpFoldResult> &resultOffsets,
      SmallVector<OpFoldResult> &resultSizes) const {
    resultOffsets = {offsets[0], offsets[1]};
    resultSizes = {sizes[0], sizes[1]};
    return success();
  }
};
```

验证脚本（transform 语法已用 `linalg.matmul` 实测过；换成 `qtx.matmul` 需要上面四个方法都实现）：

```mlir
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["qtx.matmul"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    %1, %loops:2 = transform.structured.tile_using_for %0 tile_sizes [1, 1]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

```console
$ qtx-opt qtx-tile.mlir --transform-interpreter | grep -c 'scf.for'
2
$ qtx-opt qtx-tile.mlir --transform-interpreter | grep -c 'qtx.matmul'
4
```

上面两条期望输出是**实现后应得到**的结构，未在 qtx 上实测；transform 的语法本身已用 `linalg.matmul` 在同一构建上验证。要点：K 方向写 `0`（不切）是**有意**的；`qtx.matmul` 的 reduction 需要 i32 累加，切 K 需要额外的 partial-sum 语义。文档里写清“只 tile M/N，K 不切，未做 fusion”，这就是 minimal 的边界。

</details>

---

## F.7 什么算完成、什么算加分、什么会被退回

| 类别 | 内容 |
|---|---|
| **完成** | 8 项必做交付；`check-qtx` 全绿；bytecode 写读一致；版本拒绝有测试；L5 可执行；三份文档可再生成；release note 与 PR 描述成稿 |
| **加分** | 迁移到 strict properties（`prop-dict`）并更新所有测试/文档；给 bytecode 加 reader 侧“新版本拒绝”手工实验；给 qtx.matmul 做 K 方向累加与 fusion；把 qtx 挂进 C API 或 Python binding；加一条 `-canonicalize` 收敛性测试（跑两次结果不变） |
| **会被退回** | 只有 happy path；bytecode 测试 diff 二进制；L5 用 `; echo $?` 但不 CHECK 返回值；`useStrictPropertiesInAssemblyFormat = 0` 不写说明；文档是手写的、与 ODS 不一致；PR 混入无关重构；负控只靠 ODS 通用约束；测试里有 `TODO` 或注释掉的 CHECK |

reviewer 最可能追问的五个问题，提前在 PR 里回答：

1. 为什么 qparams 在类型里，而不是 op attr？
2. 为什么不做 per-channel / 动态 shape？
3. 为什么 `qtx.matmul` 的 result storage 必须等于 lhs？
4. bytecode 兼容性边界是什么（新方言、无旧 IR）？
5. strict properties 迁移什么时候做，语法 breaking change 怎么沟通？

---

## F.8 提交前检查表

- [ ] `/tmp/qtx-v02-build` 从零 `cmake` + `ninja` 成功，不是增量构建的假绿。
- [ ] `ninja check-qtx` 的测试数 ≥ 8（原有 5 + 新增 3），全部 PASS。
- [ ] `qtx-opt %s --emit-bytecode` 的读回文本与直接打印文本 `diff` 为空。
- [ ] `--emit-bytecode-version=99` 与 `--emit-bytecode-dialect-version=qtx=2` 都被测试锁定。
- [ ] L1 的 `qtx-opt | qtx-opt | diff` 通过。
- [ ] L2 的每条 `expected-error` 都锚在 verifier 的具体分支。
- [ ] L3 有 6 条正控 + 1 条 anti-fold，覆盖 5 类规则。
- [ ] L4 的 `ui8` 用例出现 `extui/maxui/minui`。
- [ ] L5 的 IR 里 `qtx.` 与 `unrealized_conversion_cast` 计数为 0。
- [ ] `docs/Qtx/QtxTypes.md` 存在且含 `QTensorType`。
- [ ] release note 写了“新方言 + 兼容性 + 后续 strict properties”。
- [ ] PR 描述里的每条命令都能从干净副本复制运行。
- [ ] 没有把 `/tmp` 路径、调试输出、`TODO` 带进提交。

---

## F.9 全课概念覆盖表

| 概念簇 | 在本 Project 里的落点 | 对应章节 |
|---|---|---|
| IR 不变量 / SSA / 类型身份 | `!qtx.qtensor` 四参数、`qtx.add` 三类型相等 | Ch 4–5、14–15 |
| 类型与属性存储 | `QTensorType` 参数、`#qtx.round` EnumAttr | Ch 5、15 |
| Properties / bytecode | bytecode roundtrip、版本拒绝、strict properties 迁移 | Ch 6 |
| Verifier / diagnostics | 22 条负控 + 每个 op 的新边界 | Ch 7 |
| ODS / TableGen | `QtxOps.td`、`QtxTypes.td`、`-gen-op-doc`/`-gen-typedef-doc` | Ch 9–10 |
| Assembly format / roundtrip | L1 三重 RUN、前缀、可选 matmul 结果 | Ch 11 |
| Traits / interfaces | `Pure`、`InferTypeOpInterface`、选做 A/B | Ch 12、18 |
| Fold / canonicalization | 5 类 fold、anti-fold、`materializeConstant` | Ch 17 |
| Dialect conversion / TypeConverter | 6 个 pattern、倒序注册、函数边界 | Ch 20–21 |
| Bufferization | e2e `one-shot-bufferize`；选做 A | Ch 22 |
| LLVM lowering / execution | `mlir-translate` + `clang` + 退出码 | Ch 23–24 |
| 测试工程 | 五层矩阵 + bytecode + lit 配置 | Ch 25 |
| 调试 | 用回退实验定位接缝（Ch 31.11） | Ch 26 |
| 文档 / 版本 / 评审 | 三份文档、release note、PR 描述、rubric | Ch 29–31 |

这 14 个概念簇覆盖了全课的核心内容；即使只完成必做项，也已经把它们全部走了一遍。选做 A/B 额外覆盖 `BufferizableOpInterface`/`TilingInterface` 与 external model 的注册机制。

---

## F.10 本章重点整理

- v0.2 的核心不是新 op，而是**证据**：bytecode、五层矩阵、文档、release note、PR。
- 评分按“可复现证据”给：每条命令、每个期望输出、每个负控都要能被别人重跑。
- bytecode 测试要比“读回后的文本”，不要比二进制；版本测试不要写死上界。
- L5 的关键是退出码语义：程序返回 1 不是测试失败，测试要 CHECK 这个 1。
- strict properties 是 v0.2 最容易被 reviewer 追问的兼容性点：`{round = ...}` 与 `<round = ...>` 是两种语法。
- 选做 A 的难点是 `qtx.qtensor` 不是 `TensorType`，`getBufferType` 必须显式映射到 memref；选做 B 的难点是 `qtx.matmul` 没有 init，必须先补 accumulator/init。
- 一个可评审的 PR = 动机 + 设计 + 降级 + 测试 + 兼容性 + 替代方案；缺一段就会被追问。

---

## F.11 自我检核

- [ ] 我能从零配置 `/tmp/qtx-v02-build` 并跑出 5/5 基线。
- [ ] 我能写出 bytecode 写/读/diff 的 lit，并解释为什么不 diff 二进制。
- [ ] 我能写出 writer 侧与 dialect 侧的版本拒绝测试，并说明上界为什么不写死。
- [ ] 我能给 L5 写一条 `EXIT: 1` 的 CHECK，并解释 `%t.exe; echo $? | FileCheck` 的作用。
- [ ] 我能指出 `qtx.qtensor` 不是 `TensorType` 对 bufferization/tiling 的两个具体影响。
- [ ] 我能解释 `{round = ...}` 与 `<round = ...>` 的语法差异来自哪个选项。
- [ ] 我能把 14 个概念簇各自指到本 Project 的一个文件或一条命令。
- [ ] 我能在 PR 里主动回答 reviewer 最可能追问的五个问题。

---

## F.12 延伸阅读

- **`qtx-spec.md`（本课）**：第 1、4、5 节；v0.2 的每个交付物都应当能回溯到 spec 的目标或非目标。
- **`qtx/test/IR/parse-print.mlir:1-5`（本课）**：三重 RUN 的最小 roundtrip 模板；L1 直接复用。
- **`mlir/include/mlir/Bytecode/Encoding.h:29-53`（本树）**：`kMinSupportedVersion`、`kVersion`、`kNativePropertiesODSSegmentSize`；版本测试的上界来源。
- **`mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td:40-540`（本树）**：`bufferizesToMemoryRead/Write`、`getAliasingValues`、`bufferize`、`getBufferType` 的契约；选做 A 的必读。
- **`mlir/include/mlir/Interfaces/TilingInterface.td:81-200`（本树）**：四个必需方法的签名；选做 B 的必读。
- **`mlir/docs/ReleaseNotes.md:36-43`（本树）**：strict properties 的迁移要求；F.5 第 5 条的源码依据。
- **[MLIR Defining Dialects](https://mlir.llvm.org/docs/DefiningDialects/)**：ODS、类型、assembly format、文档生成的官方说明。
- **[MLIR Bufferization](https://mlir.llvm.org/docs/Bufferization/)**：one-shot 分析与 `BufferizableOpInterface` 的官方文档；选做 A 前先读。
- **[MLIR Transform Dialect](https://mlir.llvm.org/docs/Dialects/Transform/)**：`tile_using_for` 的语义；选做 B 的验证脚本用它。

---

→ 回到 README：[课程目录](./README.md)
