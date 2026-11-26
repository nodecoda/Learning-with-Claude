# Ch 25 — 测试工程：lit、负控、update、bytecode

> **目标**：把「这个方言能跑」变成「这个方言在别人机器上、在下一次重构后、在 bytecode 往返后仍然能跑」。读完你能设计一套分层测试矩阵，知道每条 `RUN:` 行在验证哪一层不变量，也知道哪些 `CHECK` 可以机械生成、哪些必须手写。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（HEAD `a7d90aac02d6`，2026-11-17），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`（LLVM 24.0.0git，assertions ON）。参考实现 `qtx-opt` 在 `/tmp/qtx-build/bin/qtx-opt` 可用。实验目录 `/tmp/mlir-de-w8/`。
>
> **前置**：Ch 7（verifier 与 diagnostics）、Ch 11（assembly format）、Ch 17（fold/canonicalize）。本章所有输出都是在本机实际粘贴，命令可逐条复现。

---

## 25.1 为什么需要这个机制

方言实现最容易骗过自己的三种方式：

1. **只测 happy path**。`qtx-opt good.mlir` 能输出，就认为 verifier 写对了。实际上 verifier 的每一条 `emitOpError` 都可能永远不触发，因为没有一个输入能让它失败。
2. **只测文本**。自定义 printer 少打一个属性、parser 用默认值把它补回来，文本测试仍然通过；bytecode 往返才会暴露 properties 编码问题。
3. **把「当前输出」当规格**。用脚本把今天的输出抄成 `CHECK`，明天实现改了，测试红；但更糟的是实现**错了**，测试也红不了，因为 `CHECK` 就是错的输出。

MLIR 的测试体系不是「跑一下」，而是三层彼此独立的证据：

- **lit** 负责“这个文件在该环境下应该以什么方式跑”，包括 feature gate、并行、split。
- **FileCheck** 负责“输出里必须出现/不能出现什么”，是模式匹配，不是语义比较。
- **bytecode / verifier / diagnostics** 负责“文本之外的不变量”，尤其是属性、类型、错误锚点。

本章的主线是：**先问这条测试在防哪一种回归，再决定它写在哪一层**。

---

## 25.2 先建立直觉：五层测试矩阵

把 qtx 的测试需求摊开，会看到五种完全不同的问题：

| 层 | 问题 | 典型工具 | 失败时说明什么 |
|---|---|---|---|
| L1 parse/print | 这段 IR 能否被解析、打印后能否再解析 | `--verify-roundtrip`、`--mlir-print-op-generic` | parser/printer 不对称，或属性被静默丢弃 |
| L2 verifier 负控 | 非法 IR 是否被拒绝，错误锚点是否正确 | `--split-input-file --verify-diagnostics` | verifier 漏检、错检，或诊断文本/位置漂移 |
| L3 fold/canonicalize | 折叠结果是否语义正确、是否收敛 | `--canonicalize` + `FileCheck` | fold 返回错值、不收敛、fold 出未注册 dialect |
| L4 conversion | 降级后的 IR 是否合法、是否还含源方言 | `--convert-qtx-to-linalg` + `FileCheck` | legality 漏配、type converter 错、pattern 不触发 |
| L5 e2e | 从源 IR 到可执行结果是否一致 | `mlir-runner` / 外部 harness | ABI、数据布局、运行时约定 |

五层不是「越多越好」，而是**每层只能抓自己那类 bug**。L1 抓不到 L2，L2 抓不到 L3，L4 的成功也不能证明 L5 的数值正确。后面 25.10 会把这张表落到 qtx 的具体文件。

---

## 25.3 底层机制：lit 如何发现并运行一个测试

### 25.3.1 三个根目录

`mlir/test/lit.cfg.py` 先确定测试套件的三个位置：

```python
# mlir/test/lit.cfg.py:41-45
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.mlir_obj_root, "test")
```

- `test_source_root` 是**源树**里的 `mlir/test`，测试文件本身在这里。
- `test_exec_root` 是**构建树**里对应的目录，测试运行时的临时文件写这里。
- `config.mlir_obj_root` 来自 `lit.site.cfg.py.in`，由 CMake 的 `configure_lit_site_cfg` 生成。

这解释了一个常见困惑：为什么给 `llvm-lit` 一个构建树路径，它却能运行源树里的文件？因为 `lit.site.cfg.py` 里的 `test_source_root` 把路径重映射到了源树。下面这条命令传入的是构建树路径，文件在构建树里并不存在，但 lit 仍然找到了源文件：

```console
$ $BIN/llvm-lit -v /home/ubuntu/llvm/builds/pr-ctpop/tools/mlir/test/Dialect/Arith/canonicalize.mlir
-- Testing: 1 tests, 1 workers --
PASS: MLIR :: Dialect/Arith/canonicalize.mlir (1 of 1)

Testing Time: 0.27s

Total Discovered Tests: 1
  Passed: 1 (100.00%)
```

注意：如果传错根（例如 `builds/pr-ctpop/test/...`），lit 会报 `contained no tests`，因为它找不到对应的 `lit.site.cfg.py`。**先找 config，再谈测试路径**。

### 25.3.2 哪些文件会被当成测试

```python
# mlir/test/lit.cfg.py:27-39
config.suffixes = [
    ".td", ".mlir", ".toy", ".ll", ".tc", ".py",
    ".yaml", ".test", ".pdll", ".c", ".spvasm",
]
```

`Inputs/`、`CMakeLists.txt`、`lit.cfg.py` 等被排除：

```python
# mlir/test/lit.cfg.py:165-173
config.excludes = [
    "Inputs", "CMakeLists.txt", "README.txt", "LICENSE.txt",
    "lit.cfg.py", "lit.site.cfg.py", "get_darwin_real_python.py",
]
```

这条规则的实际后果：你在 `test/Inputs/` 下放一个 `bad.mlir` 当负例，lit **不会**把它当独立测试跑；它只能被某个测试通过 `%s` 或 `split-file` 引用。把负例直接放在 `test/` 下、又忘了写 `RUN:`，lit 会把它当测试发现，然后报“没有 RUN 行”。

### 25.3.3 `--filter` 与 `-j`

`--filter` 是正则匹配测试的显示名，不是路径 glob。`--filter=canonicalize` 会在 31 个测试里只留 1 个；把 filter 放宽到两个名字，并显式给 8 个 worker：

```console
$ $BIN/llvm-lit -j 8 --filter='canonicalize|invalid' .../tools/mlir/test/Dialect/Arith
PASS: MLIR :: Dialect/Arith/canonicalize.mlir (2 of 3)
PASS: MLIR :: Dialect/Arith/invalid.mlir (3 of 3)

Testing Time: 0.50s

Total Discovered Tests: 31
  Excluded: 28 (90.32%)
  Passed  :  3 (9.68%)
```

注意输出里的 `Total Discovered Tests` 仍是 31：`--filter` 只是排除不匹配的测试，不改变发现总数。`-j` 只影响并发执行，不改变测试之间的隔离边界；测试之间共享的临时文件名会在 `-j` 下变成 flaky。

### 25.3.4 `REQUIRES` 与 `UNSUPPORTED`

feature 由 `lit.site.cfg.py.in` 和 `lit.cfg.py` 注入。assertions 构建会加 `asserts`：

```python
# mlir/test/lit.cfg.py:363-364
if config.enable_assertions:
    config.available_features.add("asserts")
```

真实用法：

```mlir
// mlir/test/IR/test-pattern-logging-listener.mlir:1
// REQUIRES: asserts
```

```mlir
// mlir/test/mlir-runner/async-error.mlir:12
// UNSUPPORTED: system-windows
```

区别是语义：

- `REQUIRES: asserts`：**没有这个 feature 就不跑**，测试被 skip。
- `UNSUPPORTED: system-windows`：**命中这个 feature 就不跑**，也是 skip，但表达的是“已知不支持”。

两者都不是“测试通过”。CI 上看到 `Unsupported` 增多，通常意味着配置变了（例如 assertions 被关掉），不是代码变好了。qtx 的 `-debug-only` 测试、依赖 `assert` 文本的测试都应该加 `REQUIRES: asserts`，否则 release 构建会红。

---

## 25.4 `split-input-file` 与 `verify-diagnostics`：负控的最小闭环

`--split-input-file` 把文件按 `// -----` 切成多个独立 buffer，每个 buffer 单独 parse、单独跑 pipeline。它解决两个问题：

1. 一个文件里放多个互不影响的用例，失败时能定位到第几段。
2. 一段非法 IR 不会阻止后面的用例被解析。

`--verify-diagnostics` 则把 `expected-error` / `expected-note` / `expected-remark` 当成断言：**实际诊断必须与期望逐条匹配，且不能有未期望的诊断**。

先看一个“看起来对、其实不匹配”的真实失败。下面把期望消息写成自己以为的句子：

```mlir
// split.mlir（错误版本）
func.func @bad_quantize_shape(%a: tensor<2x4xf32>) -> !qtx.qtensor<2x8xsi8, 0.5 : f32, 0 : i32> {
  // expected-error @+1 {{'qtx.quantize' op requires the same shape for input and result}}
  %0 = qtx.quantize %a : tensor<2x4xf32> -> !qtx.qtensor<2x8xsi8, 0.5 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x8xsi8, 0.5 : f32, 0 : i32>
}
```

运行结果不是“测试失败”这么简单，而是三条诊断：

```text
split.mlir:12:8: error: unexpected error: 'qtx.quantize' op input shape 2, 4 does not match the result shape 2, 8
split.mlir:11:6: error: expected error "'qtx.quantize' op requires the same shape for input and result" was not produced
  // expected-error @+1 {{'qtx.quantize' op requires the same shape for input and result}}
```

读法：

- `unexpected error`：verifier 真的报了错，但文本和期望不一致。**这通常是你把实现消息记错了**，不是 verifier 没工作。
- `expected error ... was not produced`：期望的那条没有出现。两条一起看，才知道“实际是什么、期望是什么”。
- 位置也有讲究：`@+1` 是相对下一行，`@-1` 是上一行，直接写在行尾则锚当前行。类型错误往往在 **type 那一行** 就发出，不在 op 那一行。

把消息改成实际文本后：

```mlir
func.func @bad_quantize_shape(%a: tensor<2x4xf32>) -> !qtx.qtensor<2x8xsi8, 0.5 : f32, 0 : i32> {
  // expected-error @+1 {{'qtx.quantize' op input shape 2, 4 does not match the result shape 2, 8}}
  %0 = qtx.quantize %a : tensor<2x4xf32> -> !qtx.qtensor<2x8xsi8, 0.5 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x8xsi8, 0.5 : f32, 0 : i32>
}

// -----

func.func @bad_type() -> !qtx.qtensor<2x4xsi8, -1.0 : f32, 0 : i32> { // expected-error {{scale must be finite and strictly positive, got -1.000000e+00}}
  %0 = qtx.constant dense<0> : !qtx.qtensor<2x4xsi8, -1.0 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x4xsi8, -1.0 : f32, 0 : i32>
}
```

```console
$ /tmp/qtx-build/bin/qtx-opt split.mlir --split-input-file --verify-diagnostics
module {
  func.func @ok(%arg0: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
    %0 = qtx.quantize %arg0 : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  }
}

// -----
// -----
exit=0
```

两个细节值得记住：

1. **`verify-diagnostics` 不阻止正常输出**。合法段仍然会被打印；如果加了 `| FileCheck`，`CHECK` 要能跨过这些输出。
2. **每段仍然会跑完整 pipeline**。`--split-input-file` 不是“只 parse”，它把每段当成独立输入喂给同一组 pass；所以负控测试里不要放会触发 crash 的段，除非你就是在测 crash。

---

## 25.5 FileCheck 变量与 generic form

### 25.5.1 变量作用域

MLIR 的 lit 配置默认打开两个 FileCheck 选项：

```python
# mlir/test/lit.cfg.py:344
config.environment["FILECHECK_OPTS"] = "-enable-var-scope --allow-unused-prefixes=false"
```

后果：

- `[[NAME:regex]]` 定义后，默认只在当前 `CHECK-LABEL` 作用域内可见；跨 label 复用要写 `$[[NAME]]` 或显式设计。这防止两个函数里的 `%0` 被误认为同一个 SSA 值。
- 定义了但没用到的变量会报错。写模板时留下的 `[[FOO:.*]]` 不会静默通过。

一个真实生成的片段：

```mlir
// CHECK-LABEL:   func.func @f(
// CHECK-SAME:                 %[[ARG0:.*]]: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
// CHECK:           %[[QUANTIZE_0:.*]] = qtx.quantize %[[ARG0]] : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
// CHECK:           return %[[QUANTIZE_0]] : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
```

这里 `[[ARG0]]` 在 `CHECK-LABEL` 里定义，后面的 `CHECK-SAME` / `CHECK` 复用；如果中间插入第二个函数，旧写法可能把两个 `%arg0` 混为一谈，`-enable-var-scope` 就是防这个。

### 25.5.2 generic form 是另一条测试线

自定义 printer 可能省略默认属性、改变括号、重排类型。`--mlir-print-op-generic` 打印的是 op 的通用形式，属性以字典出现，适合验证“属性真的在 IR 里”，而不是“printer 恰好打出来了”。

```text
"func.func"() <{function_type = ...}> ({
^bb0(%arg0: tensor<2x4xf32>):
  %0 = "qtx.quantize"(%arg0) <{round = #qtx.round<toward_zero>}> : (tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
  "func.return"(%0) : (!qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>) -> ()
})
```

注意 `round` 在 generic form 里是 `<{round = ...}>`，在自定义 form 里是 `{round = ...}`。两者都能被 parser 接受，但只有 generic 形式能让你确信“这个属性没有被 printer 吃掉”。

一个更强的检查：把 generic 输出再喂回 parser：

```console
$ /tmp/qtx-build/bin/qtx-opt round.mlir --mlir-print-op-generic | /tmp/qtx-build/bin/qtx-opt --verify-roundtrip > /dev/null
exit=0
```

这比文本 diff 可靠，因为文本 diff 会被 `module { }` 包裹、`%arg0` 重命名、浮点格式（`0.5` vs `5.000000e-01`）干扰。`--verify-roundtrip` 比较的是 parse→print→parse 的语义结果。

---

## 25.6 update 脚本：只对“机械可推”的 CHECK 成立

### 25.6.1 先确认这个脚本存不存在

本树里**没有** `mlir/utils/update_mlir_test_checks.py`。`mlir/utils/` 下与测试生成相关的是：

```console
$ ls $TREE/mlir/utils | grep -i 'test\|update'
generate-test-checks.py
```

`llvm/utils/update_test_checks.py` 是给 LLVM IR 的 `opt` 测试用的（它的 docstring 第一行就是 “generate FileCheck statements for 'opt' regression tests”），不能直接套 MLIR 的自定义 op 语法。

MLIR 的脚本是 `mlir/utils/generate-test-checks.py`，它的定位写得很清楚：

```text
The script is designed to make adding checks to a test case fast, it is *not*
designed to be authoritative about what constitutes a good test!
```

（`mlir/utils/generate-test-checks.py:20-21`）

### 25.6.2 一次真实的 before/after

准备一个只有 `RUN` 和函数的源文件：

```mlir
// gen.mlir（before）
// RUN: qtx-opt %s | FileCheck %s
func.func @f(%a: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> {
  %0 = qtx.quantize %a {round = #qtx.round<nearest_even>} : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>
}
```

运行：

```console
$ /tmp/qtx-build/bin/qtx-opt gen.mlir \
  | python3 $TREE/mlir/utils/generate-test-checks.py --source gen.mlir -i
```

`--source` 指定“把生成的 CHECK 插回哪个文件”，`-i` 才是原地写。生成的 diff（节选，省略脚本插入的说明注释与结尾 CHECK）：

```diff
+// NOTE: Assertions have been autogenerated by utils/generate-test-checks.py
 // RUN: qtx-opt %s | FileCheck %s
+// CHECK-LABEL:   func.func @f(
+// CHECK-SAME:                 %[[ARG0:.*]]: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> {
+// CHECK:           %[[QUANTIZE_0:.*]] = qtx.quantize %[[ARG0]] : tensor<2x4xf32> -> !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
+// CHECK:           return %[[QUANTIZE_0]] : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
 func.func @f(%a: tensor<2x4xf32>) -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> {
```

生成后必须再跑一次 FileCheck：

```console
$ /tmp/qtx-build/bin/qtx-opt gen.mlir | $BIN/FileCheck gen.mlir
exit=0
```

### 25.6.3 边界在哪里

`generate-test-checks.py` 能做的是：**从一段确定性输出里，按行提取 op 文本、SSA 名、属性，生成 `CHECK`/`CHECK-LABEL`/`CHECK-SAME`**。它不能做：

- **不能判断语义重要性**：会把临时 SSA 编号、默认属性、无关注释都写成承诺。
- **不能生成负控**：`expected-error` 的文本、锚点、`@+1` 必须人读 verifier 后写。
- **不能删除过期 CHECK**：只插入它认识的段，旧手写断言可能残留并互相矛盾。
- **不能处理不确定输出**：指针地址、hash、timing、诊断顺序都会让下一次跑变红；也不能发现实现本身错了。

判断标准很简单：**如果“正确输出”可以由输入和规格唯一推出，且不依赖实现细节，才适合机械生成**。parse/print 的骨架、简单 op 的打印格式可以；fold 的数值、conversion 的 legality、诊断文本不行。

---

## 25.7 bytecode 测试：文本之外的第二条证据

### 25.7.1 生成与读回

```console
$ /tmp/qtx-build/bin/qtx-opt t.mlir -o t1.mlir
$ /tmp/qtx-build/bin/qtx-opt t.mlir --emit-bytecode -o t.mlbc
$ /tmp/qtx-build/bin/qtx-opt t.mlbc -o t2.mlir
$ diff -u t1.mlir t2.mlir
exit=0
```

字节流头部不是文本：

```console
$ xxd -l 16 t.mlbc
00000000: 4d4c ef52 0d4d 4c49 5232 342e 302e 3067  ML.R.MLIR24.0.0g
```

`4d 4c ef 52` 是 bytecode magic，后面是 producer/version 字符串。`t.mlbc` 只有 304 字节，而文本 `t.mlir` 是几百字节；对小文件差别不大，对大 IR 会非常明显（Ch 27 有 6.9 MB → 2.5 MB 的实测）。

### 25.7.2 bytecode 测试到底在测什么

- **属性编码**：`round`、`scale`、`zero_point` 是否按 schema 写入、读出；printer 省略默认值时文本测试可能漏掉，bytecode 不会。
- **类型编码**：`!qtx.qtensor` 的参数顺序、`f32` scale 的位模式、`i32` zero point 的符号。
- **版本兼容**：`--emit-bytecode-version` / `--emit-bytecode-dialect-version` 生成旧版本再用新 reader 读，是 Ch 29 的基础。
- **不测**：数值语义、verifier 规则、conversion 正确性；bytecode 只是编码/解码。

一个最小的 lit 写法：

```mlir
// RUN: qtx-opt %s --emit-bytecode -o %t.mlbc
// RUN: qtx-opt %t.mlbc | FileCheck %s
// CHECK: qtx.quantize
// CHECK-SAME: #qtx.round<toward_zero>
```

`%t` 是 lit 提供的临时文件前缀，`-j` 并行时每个测试独立，不会互相覆盖。

---

## 25.8 单测：`mlir/unittests`

lit 测“工具行为”，单测测“C++ API 行为”。`mlir/unittests` 覆盖 `IR/`、`Bytecode/`、`Parser/`、`Pass/`、`Conversion/` 等子系统，通过 `add_mlir_unittest` 挂到 `MLIRUnitTests`（`mlir/unittests/CMakeLists.txt:4-6`）。典型形状是 `OperationSupportTest.cpp:31-54` 的 `OperandStorageTest`：直接构造 `Operation`、设置 operands、用 `EXPECT_EQ` 验证 storage 行为。

单测适合验证 `Operation::create` 的 operand storage、`TypeID`/`classof`、`StorageUniquer` 的 uniquing、`PatternRewriter` 的 listener 顺序；不适合验证打印格式（那是 lit 的活）。**本构建没有构建 `MLIRUnitTests`**（`$BIN` 下没有 `mlir-unittests`），要跑需要 `ninja MLIRUnitTests`；本章未实测单测运行。

---

## 25.9 qtx 的五层测试矩阵（可运行版本）

我把 L1–L4 做成了一个最小 lit 套件，放在 `/tmp/mlir-de-w8/lit/`，用 qtx 自带的 `lit.cfg.py` 加载，只把 `test_source_root` 指到临时目录。运行结果：

```console
$ $BIN/llvm-lit -v /tmp/mlir-de-w8/lit
-- Testing: 4 tests, 4 workers --
PASS: QTX :: roundtrip.mlir (1 of 4)
PASS: QTX :: verifier.mlir (2 of 4)
PASS: QTX :: conversion.mlir (3 of 4)
PASS: QTX :: fold.mlir (4 of 4)

Testing Time: 0.22s

Total Discovered Tests: 4
  Passed: 4 (100.00%)
```

四个文件分别对应：

| 层 | 文件 | `RUN:` 核心 | 断言什么 |
|---|---|---|---|
| L1 | `roundtrip.mlir` | `--verify-roundtrip` + FileCheck | `toward_zero` 经 parse/print 后仍在 |
| L2 | `verifier.mlir` | `--split-input-file --verify-diagnostics` | 两段非法 IR 的消息与锚点 |
| L3 | `fold.mlir` | `--canonicalize` + FileCheck | `1.0/2.5/3.5/4.0` 量化成 `2/5/7/8` |
| L4 | `conversion.mlir` | `--convert-qtx-to-linalg` + FileCheck | 含 `linalg.generic`、`arith.divf`，不再含 `qtx.quantize` |

L3 的关键是**期望值必须手算**，不能从当前输出抄：

```mlir
// RUN: qtx-opt %s --canonicalize | FileCheck %s
// CHECK: qtx.constant dense<{{.*}}2, 5{{.*}}7, 8{{.*}}>
func.func @fold() -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> {
  %c = arith.constant dense<[[1.0, 2.5], [3.5, 4.0]]> : tensor<2x2xf32>
  %q = qtx.quantize %c {round = #qtx.round<nearest_even>} : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return %q : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
}
```

为什么是 `2,5,7,8`？`nearest_even` 下这四个值都没有 `.5` 舍入边界；这条测试验证的是量化公式与 scale 方向。要测 tie，得另加 `0.25`（→0）、`0.75`（→2）。

L5 只做到了工具级 smoke test：本构建**有** `mlir-runner`（ExecutionEngine 已编进来），直接跑 LLVM dialect 的官方用例可以执行：

```console
$ $BIN/mlir-runner $TREE/mlir/test/mlir-runner/simple.mlir
8.000000e+00
```

但 qtx 的 L5 还没跑通：快照里的 `--convert-qtx-to-linalg` 产出的是 tensor 上的 `linalg.generic`，还缺 bufferization、memref/LLVM lowering 和结果打印 harness。**这一层标记为未实测，障碍是 qtx 的 lowering 链不完整，不是 runner 缺失。** 补 L5 时，先照 `practice-d` 把 `tensor` 变成 `memref`，再用 `mlir-runner -e main -entry-point-result=void` 跑。

---

## 25.10 踩雷集锦

### 雷 1：`verify-diagnostics` 的“unexpected error”不是 verifier 没工作

现象：

```text
error: unexpected error: 'qtx.quantize' op input shape 2, 4 does not match the result shape 2, 8
error: expected error "'qtx.quantize' op requires the same shape for input and result" was not produced
```

后果：你以为 verifier 漏检，去改 verifier；实际是测试文本写错。正确做法是先把实际消息抄进 `expected-error`，再判断这个消息是否**应该**是这句。消息本身也是 API，改它要同步改所有负控测试。

### 雷 2：机械生成的 CHECK 会把 bug 固化

`generate-test-checks.py` 的警告不是客套：

```text
It is *not* authoritative about what constitutes a good test.
```

后果：某次 `fold` 把 `2.5` 错算成 `2`（toward_zero 当成了 nearest_even），脚本把 `2` 写成 `CHECK`，CI 全绿。**数值断言必须从规格手算**；脚本只用于 parse/print 骨架、op 名字、属性存在性。

### 雷 3：文本 roundtrip 不能直接用 `diff`

```console
$ qtx-opt round.mlir | qtx-opt | diff -u round.mlir -
```

会看到 `module {` 包裹、`%a` → `%arg0`、`0.5` → `5.000000e-01` 等差异。这些不是语义错误。正确工具是 `--verify-roundtrip`，或比较两次规范化输出（例如都先 `--mlir-print-op-generic`）。

### 雷 4：fold 到另一个 dialect 的 op，测试要覆盖 dialect 加载

本快照里，`qtx.dequantize` 的 fold 会物化 `arith.constant`；如果输入 IR 里没有 arith，canonicalize 会在 `Operation::create` 报：

```text
LLVM ERROR: arith.constant created with unregistered dialect. If this is intended, please call allowUnregisteredDialects() on the MLIRContext, or use -allow-unregistered-dialect with the MLIR tool used.
```

这条不是测试写错，而是 dialect 的 `getDependentDialects` 没声明 `arith`。测试矩阵里要有一条“fold 结果落到其他 dialect”的用例；只测 `qtx.constant` 的 fold 会漏掉它。修复方向见 Ch 28：在 `QtxDialect::initialize` 之外实现 `getDependentDialects`，而不是改 core。

---

## 25.11 对比与取舍

| 选择 | 什么时候用 | 代价 | 什么时候不要用 |
|---|---|---|---|
| `split-input-file` + `verify-diagnostics` | verifier 负控、诊断文本/位置 | 每段都跑 pipeline，段多时慢 | 需要跨函数/跨模块状态时 |
| `generate-test-checks.py` | parse/print 骨架、快速起步 | 固化实现细节、不删旧 CHECK | 数值、legality、诊断文本 |
| 手写 `CHECK` | 语义断言、必须稳定的接口 | 维护成本高 | 大段机械输出 |
| bytecode 往返 | 属性/类型编码、版本兼容 | 不验证语义 | 验证 fold 数值 |
| 单测 | C++ API、对象生命周期、并发 | 构建重、不能测文本 | 工具行为、pass pipeline |
| e2e runner | ABI、数值、运行时 | 需要执行引擎和目标环境 | 只想验证 IR 形状 |

一句话：**越靠近“规格”的断言越要手写，越靠近“格式”的断言越可以生成**。

---

## 25.12 动手练习

1. **让一条负控测试失败得有价值**：把 `verifier.mlir` 里 `bad_quantize_shape` 的期望消息改一个词，运行并解释这些诊断各自说明什么。然后把 `@+1` 改成行尾锚点，观察位置变化。
2. **补一条 rounding tie 测试**：给 `fold.mlir` 加输入 `dense<[[0.25, 0.75]]>`，分别用 `nearest_even` 和 `toward_zero`，手算期望值后写 `CHECK`。不要先跑再抄输出。
3. **做一次 bytecode 负控**：用 `qtx-opt --emit-bytecode` 生成 `.mlbc`，故意截断 10 个字节，读回并记录诊断。它属于哪一层测试？
4. **设计 L5**：写一个 `practice-d` 风格的 e2e 计划：qtx → linalg → loops → LLVM → runner，列出需要哪些工具、哪些数值容差、哪些输入形状。

---

## 25.13 本章重点整理

- lit 的三根目录：`test_source_root`（源）、`test_exec_root`（构建）、`mlir_obj_root`（CMake 注入）；路径重映射靠 `lit.site.cfg.py`。
- `--filter` 是显示名正则，`-j` 是并发；两者都不改变测试隔离，临时文件必须用 `%t`。
- `REQUIRES` 是“缺 feature 就 skip”，`UNSUPPORTED` 是“命中 feature 就 skip”；assertions 构建才有 `asserts`。
- `split-input-file` 切 buffer，`verify-diagnostics` 逐条匹配诊断；`unexpected error` 与 `expected ... not produced` 要成对读。
- FileCheck 默认 `-enable-var-scope`、`--allow-unused-prefixes=false`；generic form 是验证属性存在的更强证据。
- MLIR 没有 `update_mlir_test_checks.py`；只有 `generate-test-checks.py`，且它明确声明自己不是“好测试”的权威。
- bytecode 测试验证编码/解码与版本，不验证语义；文本 diff 不是 roundtrip 测试。
- 五层矩阵：L1 parse/print、L2 verifier 负控、L3 fold、L4 conversion、L5 e2e；每层只能抓自己那类 bug。

---

## 25.14 自我检核

- [ ] 我能解释为什么给 `llvm-lit` 一个构建树路径，它却能运行源树文件。
- [ ] 我能说出 `REQUIRES` 和 `UNSUPPORTED` 在 CI 上的不同表现。
- [ ] 我能手写一条 `expected-error @+1`，并把类型错误的锚点放在正确行。
- [ ] 我知道 `generate-test-checks.py` 不能做哪三件事，并能举例。
- [ ] 我能区分“文本 roundtrip”和“`--verify-roundtrip`”。
- [ ] 我能为 qtx 的 fold 写一条手算期望值的测试，而不是抄输出。
- [ ] 我知道 bytecode 测试能抓什么、不能抓什么。
- [ ] 我能说出当前构建为什么跑不了 L5。

---

## 25.15 延伸阅读

- **[MLIR Testing Guide](https://mlir.llvm.org/getting_started/TestingGuide/)**：lit、FileCheck、`split-input-file`、`verify-diagnostics` 的官方说明。注意：本树的 `mlir/docs/TestingGuide.md` 已在 2019 年被删除（`git show c6a5534ea4f8`，提交信息 “Remove static MLIR doc ; they are already on the website”），所以要以网站在线版为准。
- **`mlir/test/lit.cfg.py`**：读 27–45 行的 roots/suffixes、165–173 行的 excludes、344 行的 `FILECHECK_OPTS`、363–364 行的 asserts feature。它是本章所有“lit 行为”的源码依据。
- **`mlir/test/CMakeLists.txt:282`**：`add_lit_testsuite(check-mlir ...)`；同文件 139–141 行的 `MLIR_TEST_DEPENDS` 包含 `mlir-opt`、`mlir-reduce`，说明“依赖声明”不等于“当前构建已生成二进制”。
- **`mlir/utils/generate-test-checks.py`**：读文件头 1–30 行和 `--source`/`-i` 的参数定义（约 301–330 行），理解它的能力边界。
- **`mlir/unittests/IR/OperationSupportTest.cpp`**：看一个真实的 gtest 如何构造 `Operation`、验证 operand storage；对照 lit 测试，理解两层测试的分工。
- **[LLVM lit 文档](https://llvm.org/docs/CommandGuide/lit.html)**：`--filter`、`-j`、`%t`、feature 的通用语义；MLIR 只是在其上加了自己的 config。

---

→ 下一章：[Ch 26 — 调试：IR dump、-debug-only、gdb、mlir-reduce](./26-debugging.md)
