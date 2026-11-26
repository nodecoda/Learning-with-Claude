# 练习 A — 给 qtx 装 verifier、bytecode 与负控

> **目标**：把 Part 1 的四个不变量落成可执行的证据。你要给 qtx 增加一个真实的 op，为它写覆盖至少 6 类非法输入的 verifier，用 `-verify-diagnostics` 把每条规则钉死，用 bytecode 往返证明类型/属性不是「只活在文本里」，最后用 C++ 证明「相同类型是同一个对象」。完成后你应该能回答：一条诊断是在 parse 还是 verify 阶段产生的？bytecode 里 qtx 类型靠什么存活？为什么 `get` 与 `getChecked` 的差别是安全性问题而不是风格问题？
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（只读），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`（LLVM/MLIR `24.0.0git`，assertions ON），参考实现 `QTX=/tmp/qtx-build/bin/qtx-opt`（已构建，lit 5/5）。实验目录 `/tmp/mlir-de-w10/a/`。本章所有输出均为本机实测；地址、耗时这类会变化的量已注明。
>
> **前置**：Ch 4（Operation/Block/Region/Value）、Ch 5（Type storage 与 uniquing）、Ch 6（properties 与 bytecode）、Ch 7（verifier 与 diagnostics）、Ch 8（安全修改 IR）。你需要能在 out-of-tree 工程里跑 `cmake`/`ninja`，并读过 `qtx/test/IR/verify-errors.mlir` 的写法——但不要抄它，练习要求你自己设计规则。

---

## A.1 任务与验收

你要在 qtx 的一份**实验副本**里新增一个 op `qtx.pad`：它把量化张量按每维的 `low`/`high` 数量扩展，填充值定义为该类型的 zero point（实数 0 的 stored 表示）。选择 pad 而不是再写一个 add，是因为它同时涉及类型参数一致性、shape 算术和负值/溢出三类约束，正好覆盖 verifier 的典型边界。

不要修改仓库里的 `compilers/mlir_dialect_engineering/qtx/`。把它复制到 `/tmp`，在副本上工作；这样参考实现保持可对照，你的实验也不会污染课程树。

四项任务与全套回归的验收命令：

| # | 交付物 | 验收命令 | 通过标准 |
|---|---|---|---|
| A1 | 新 op + 手写 verifier，至少 6 类非法输入 | `"$LAB/build/bin/qtx-opt" "$LAB/pad.mlir"` | 合法 IR 原样打印，类型/属性前缀完整 |
| A2 | `-split-input-file -verify-diagnostics` 负控 | `"$LAB/build/bin/qtx-opt" -split-input-file -verify-diagnostics "$LAB/qtx-lab/test/IR/pad-verify.mlir"` | 退出码 0，无 `unexpected error` / `was not produced` |
| A3 | `.mlir → .mlirbc → .mlir` 往返 + 版本实验 | `"$LAB/build/bin/qtx-opt" --emit-bytecode ...` 与改版本字节 | 往返文本一致；writer 拒绝 7，reader 对伪造文件报 `bytecode version 7 is newer than the current version 6` |
| A4 | C++ 构造两个相同 type | `"$LAB/build/bin/qtx-uniquing"` | 两个 type 的 opaque pointer 相同，不同参数/不同 context 不同 |
| A5 | 全套回归 | `ninja -C "$LAB/build" check-qtx` | lit 全绿（加入你的测试后应为 6 个） |

题干只给约束类别，不给具体规则：参数自身的静态性质、参数之间的交叉关系、shape 算术的边界。你要自己决定先检查哪一类、诊断文本怎么写、锚点放在哪。

---

## A.2 先建立直觉：四条不变量，四个不同的失败面

同一个「非法 qtx IR」在四个位置会被四种机制拦住，混淆它们会导致测试写错层：

```text
文本
 │  parse
 ├─► 类型构造（QTensorType::getChecked）── 非法 scale/zp/shape → 解析期诊断
 │
 ├─► op 构造 + verifyInvariants ────────── 跨操作数/结果的规则 → verifier 诊断
 │
 ├─► bytecode 序列化/反序列化 ──────────── 结构编码，不经过 assembly
 │
 └─► 进程内 Type 指针 ─────────────────── 相同参数 → 同一个 storage
```

三个直接推论：

1. **类型级错误在 parse 期就发生**。`!qtx.qtensor<2x2xsi8, 0.0 : f32, 0 : i32>` 不会构造出一个「待验证」的类型，`QTensorType::verify` 在 `getChecked` 里同步失败（`qtx/lib/IR/QtxTypes.cpp:99` 调 `getChecked`，`:116` 是 `verify`）。负控测试里，`expected-error` 必须锚在**出现该类型的那一行**，不能锚在下一行。
2. **op 级错误在 verify 期发生**。`qtx.pad` 的 shape 关系只有在操作数和结果类型都存在时才可判断，所以它在 `PadOp::verify()` 里。`func.return` 的类型检查又是另一个 op 的 verifier，可能比你的诊断先报——这就是第一个卡点。
3. **bytecode 不保存 assembly**。它保存 dialect 名字、类型/属性参数和 op 结构；读回时走方言的 bytecode 读取路径（必要时回退到通用构造），不经过你写的 assembly parser。因此「文本能过」不等于「bytecode 能过」，反过来也一样。

`qtx` 的类型参数是 `(shape, storageType, scale, zeroPoint)`（`qtx/include/qtx/IR/QtxTypes.td`），四个参数都可 hash、可比较，这决定了它在 `StorageUniquer` 里的键。`qtx.pad` 不引入新类型，只消费这个类型，所以它的 verifier 主要做**参数投影比较**与**shape 算术**。

---

## A.3 分步实作（5 步）

### 准备：建实验副本并确认基线

在仓库根目录执行：

```console
$ export TREE=/home/ubuntu/llvm/trees/pr-ctpop
$ export BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
$ export LAB=/tmp/mlir-de-w10/a
$ mkdir -p "$LAB"
$ cp -r compilers/mlir_dialect_engineering/qtx "$LAB/qtx-lab"
$ cmake -S "$LAB/qtx-lab" -B "$LAB/build" -G Ninja \
>   -DMLIR_DIR="$BIN/../lib/cmake/mlir" \
>   -DLLVM_DIR="$BIN/../lib/cmake/llvm" \
>   -DCMAKE_BUILD_TYPE=Release
$ ninja -C "$LAB/build" qtx-opt
```

本机从零编译约 9 秒（静态库，18 个构建步骤）。先跑一次基线，确认你拿到的是同一个起点：

```console
$ ninja -C "$LAB/build" check-qtx
-- Testing: 5 tests, 5 workers --
...
  Passed: 5 (100.00%)
```

如果这里不是 5/5，先别改代码：检查 `MLIR_DIR` 是否指向 `$BIN/../lib/cmake/mlir`，以及 `qtx-opt` 是否真的来自 `$LAB/build/bin`（`which` 不算，用绝对路径）。

### 第 1 步：声明 op，先让它能 parse/print

下面的具体规则与文本只是参考实现的一种选择。先按 A.1 的约束自己想一遍要拒绝什么，再对照本节与 A.4。

在 `include/qtx/IR/QtxOps.td` 末尾、`#endif` 之前加入 `Qtx_PadOp`。属性用 `DenseI64ArrayAttr`，这样 `low`/`high` 在 attr-dict 里以 `array<i64: ...>` 出现，verifier 拿到的就是 `ArrayRef<int64_t>`。assembly 里保留 `custom<QtxTensorType>` 而不是裸 `type($result)`，原因见卡点 5。

```tablegen
def Qtx_PadOp : Qtx_Op<"pad", [Pure]> {
  let arguments = (ins Qtx_QTensorType:$input,
                       DenseI64ArrayAttr:$low,
                       DenseI64ArrayAttr:$high);
  let results = (outs Qtx_QTensorType:$result);
  let assemblyFormat = [{
    $input attr-dict `:` custom<QtxTensorType>(type($input)) `->`
        custom<QtxTensorType>(type($result))
  }];
  let hasVerifier = 1;
}
```

同时写下合法样例 `$LAB/pad.mlir`：

```mlir
func.func @pad_ok(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) -> !qtx.qtensor<3x6xsi8, 0.5 : f32, 0 : i32> {
  %0 = qtx.pad %q {low = array<i64: 1, 0>, high = array<i64: 0, 2>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x6xsi8, 0.5 : f32, 0 : i32>
  return %0 : !qtx.qtensor<3x6xsi8, 0.5 : f32, 0 : i32>
}
```

在补上 `PadOp::verify()` 之前，ODS 已经生成了对它的调用（`QtxOps.cpp.inc` 里 `verifyInvariants()` 是 `verifyInvariantsImpl() && verify()`），所以这一步的编译/链接会在 `verify` 处失败；先实现空 `return success();` 也能让链接通过。

### 第 2 步：写 verifier，先定顺序再写消息

顺序不是随意的：先检查「长度与参数是否可比较」，再检查每维 shape；顺序错了会在长度不匹配时越界访问 `low[i]`。每类错误保持稳定的首条诊断，负控才能逐条锚定。

一个真实的反例。把 `rt-bad.mlir` 写成「requantize 到新参数、但函数返回旧类型」：

```mlir
func.func @rt(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) -> !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> {
  %r = qtx.requantize %q {round = #qtx.round<toward_zero>} : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<2x4xsi8, 0.25 : f32, -3 : i32>
  return %r : !qtx.qtensor<2x4xsi8, 0.25 : f32, -3 : i32>
}
```

本机实测：

```console
$ cd "$LAB"
$ "$LAB/build/bin/qtx-opt" rt-bad.mlir
rt-bad.mlir:3:3: error: type of return operand 0 ('!qtx.qtensor<2x4xsi8, 2.500000e-01 : f32, -3 : i32>') doesn't match function result type ('!qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>') in function @rt
```

你的 `qtx.pad` verifier 根本没跑：`func.return` 先失败。写负控时若遇到「规则明明错了却报别的」，先看是不是外层 op 抢答。

### 第 3 步：负控测试，一条规则一个 chunk

把测试放在 `test/IR/pad-verify.mlir`，首行固定：

```mlir
// RUN: qtx-opt -split-input-file -verify-diagnostics %s
```

`lit` 会把 `qtx-opt` 替换成 `$LAB/build/bin/qtx-opt`。手工验收时直接对该文件跑同一条命令，退出码为 0 即通过：

```console
$ "$LAB/build/bin/qtx-opt" -split-input-file -verify-diagnostics \
>   "$LAB/qtx-lab/test/IR/pad-verify.mlir"; echo $?
// -----
// -----
...
0
```

中间那些 `// -----` 是 splitter 回显的分隔符，不是输出污染。任何一条 `expected-error` 没匹配上，都会出现 `was not produced`；任何一条多余诊断会出现 `unexpected error`，两种情况都不是 0。

### 第 4 步：bytecode 往返与版本实验

`--emit-bytecode` 走的是 `BytecodeWriter`，它编码类型参数而不是文本。先做往返：

```console
$ cd "$LAB"
$ "$LAB/build/bin/qtx-opt" --emit-bytecode pad.mlir -o pad.mlirbc
$ stat -c '%s bytes' pad.mlirbc
370 bytes
$ "$LAB/build/bin/qtx-opt" pad.mlirbc
module {
  func.func @pad_ok(%arg0: !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>) -> !qtx.qtensor<3x6xsi8, 5.000000e-01 : f32, 0 : i32> {
    %0 = qtx.pad %arg0 {high = array<i64: 0, 2>, low = array<i64: 1, 0>} : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32> -> !qtx.qtensor<3x6xsi8, 5.000000e-01 : f32, 0 : i32>
    return %0 : !qtx.qtensor<3x6xsi8, 5.000000e-01 : f32, 0 : i32>
  }
}
```

再做「文本输出 vs bytecode 读回」的字节级比较，这是排除 printer 顺序差异的最强检查：

```console
$ "$LAB/build/bin/qtx-opt" pad.mlir > pad.text.mlir
$ "$LAB/build/bin/qtx-opt" pad.mlirbc > pad.roundtrip.mlir
$ diff -u pad.text.mlir pad.roundtrip.mlir && echo IDENTICAL
IDENTICAL
```

版本实验分两种失败，都是真实错误路径：

```console
$ "$LAB/build/bin/qtx-opt" --emit-bytecode --emit-bytecode-version=7 \
>   pad.mlir -o /dev/null
pad.mlir:0:0: error: unsupported version requested 7, must be in range [0, 6]
```

第二种是伪造一个「未来文件」：版本号是魔数 `ML\xEFR` 之后的 varint，6 编码为 `0x0d`，7 编码为 `0x0f`，位置在偏移 4。

```console
$ cp pad.mlirbc pad.bad-version.mlirbc
$ printf '\x0f' | dd of=pad.bad-version.mlirbc bs=1 seek=4 conv=notrunc status=none
$ "$LAB/build/bin/qtx-opt" pad.bad-version.mlirbc
pad.bad-version.mlirbc:0:0: error: bytecode version 7 is newer than the current version 6
```

这两个错误来自不同层：前者是 writer 的参数检查（`mlir/lib/Bytecode/Writer/BytecodeWriter.cpp:753`），后者是 reader 的版本校验（`mlir/lib/Bytecode/Reader/BytecodeReader.cpp:2038`）。版本常量在 `mlir/include/mlir/Bytecode/Encoding.h:53`。

再做一个反向验证：bytecode 存活的前提是 reader 认识 `qtx`。用没注册 qtx 的 `mlir-opt` 读同一个文件：

```console
$ "$BIN/mlir-opt" pad.mlirbc
!qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>:1:6: error: `!"qtx"<"qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>">` type created with unregistered dialect. ...
!qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>:1:6: note: in bytecode version 6 produced by: MLIR24.0.0git
```

### 第 5 步：C++ 证明 uniquing

新增目标 `tools/qtx-uniquing`，在 `tools/qtx-opt` 之后 `add_subdirectory`：

```cmake
add_llvm_executable(qtx-uniquing qtx-uniquing.cpp)
llvm_update_compile_flags(qtx-uniquing)
target_link_libraries(qtx-uniquing PRIVATE MLIRQtxIR MLIRIR MLIRSupport)
```

程序里每次 `make()` 都新建 `FloatAttr`/`IntegerAttr`，所以两个类型相等只能来自 context 内的 uniquing。验收：

```console
$ ninja -C "$LAB/build" qtx-uniquing
$ "$LAB/build/bin/qtx-uniquing"
a          = !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
a.ptr      = 0x56420cb8e720
b.ptr      = 0x56420cb8e720
a == b     : 1
same ptr   : 1
a == c     : 0
other==a   : 0
```

指针值是本次运行的（每次会变），但 `same ptr : 1` 与 `other==a : 0` 必须稳定。`other==a : 0` 说明 uniquing 的作用域是 `MLIRContext`，不是进程。

---

## A.4 参考解答

以下代码全部在本机编译并通过。它对应 `$LAB/qtx-lab/` 中的实验副本，不是仓库里的参考实现。

<details>

<summary>展开：QtxOps.td 追加内容</summary>

```tablegen
//===----------------------------------------------------------------------===//
// qtx.pad
//===----------------------------------------------------------------------===//

def Qtx_PadOp : Qtx_Op<"pad", [Pure]> {
  let summary = "Pad a quantized tensor with its zero point";
  let description = [{
    Pads a quantized tensor with `low` elements before and `high` elements
    after each dimension. The padding value is the zero point of the operand
    type, i.e. the stored representation of the real value zero.

    ```mlir
    %r = qtx.pad %q {low = array<i64: 1, 0>, high = array<i64: 0, 2>}
        : !qtx.qtensor<2x4xsi8, 5.000000e-01 : f32, 0 : i32>
       -> !qtx.qtensor<3x6xsi8, 5.000000e-01 : f32, 0 : i32>
    ```
  }];

  let arguments = (ins Qtx_QTensorType:$input,
                       DenseI64ArrayAttr:$low,
                       DenseI64ArrayAttr:$high);
  let results = (outs Qtx_QTensorType:$result);

  let assemblyFormat = [{
    $input attr-dict `:` custom<QtxTensorType>(type($input)) `->`
        custom<QtxTensorType>(type($result))
  }];

  let hasVerifier = 1;
}
```

</details>

<details>

<summary>展开：PadOp::verify（含 7 类规则）</summary>

```cpp
LogicalResult PadOp::verify() {
  auto inputType = dyn_cast<QTensorType>(getInput().getType());
  auto resultType = dyn_cast<QTensorType>(getResult().getType());
  if (!inputType || !resultType)
    return emitOpError("operand and result must be qtx.qtensor types");

  ArrayRef<int64_t> low = getLow();
  ArrayRef<int64_t> high = getHigh();
  int64_t rank = inputType.getRank();
  if (static_cast<int64_t>(low.size()) != rank ||
      static_cast<int64_t>(high.size()) != rank)
    return emitOpError("padding rank ")
           << low.size() << " and " << high.size()
           << " does not match the operand rank " << rank;

  if (resultType.getStorageType() != inputType.getStorageType())
    return emitOpError("result storage type ")
           << resultType.getStorageType()
           << " does not match the operand storage type "
           << inputType.getStorageType();
  if (resultType.getScale() != inputType.getScale())
    return emitOpError("result scale ")
           << resultType.getScale() << " does not match the operand scale "
           << inputType.getScale();
  if (resultType.getZeroPoint() != inputType.getZeroPoint())
    return emitOpError("result zero point ")
           << resultType.getZeroPoint()
           << " does not match the operand zero point "
           << inputType.getZeroPoint();

  for (int64_t i = 0; i < rank; ++i) {
    if (low[i] < 0 || high[i] < 0)
      return emitOpError("padding must be non-negative, got low ")
             << low[i] << " and high " << high[i] << " at dimension " << i;
    int64_t padded;
    if (llvm::AddOverflow(inputType.getShape()[i], low[i], padded) ||
        llvm::AddOverflow(padded, high[i], padded))
      return emitOpError("padded dimension ") << i << " overflows int64_t";
    if (padded != resultType.getShape()[i])
      return emitOpError("result dimension ")
             << i << " is " << resultType.getShape()[i] << ", expected "
             << padded << " (operand " << inputType.getShape()[i] << " + low "
             << low[i] << " + high " << high[i] << ")";
  }
  return success();
}
```

需要 `#include "llvm/Support/MathExtras.h"`。`AddOverflow` 比手写 `a + b > INT64_MAX` 可靠，因为后者本身就会溢出。

</details>

<details>

<summary>展开：test/IR/pad-verify.mlir（7 条负控）</summary>

```mlir
// RUN: qtx-opt -split-input-file -verify-diagnostics %s

// 1. Padding list length must match the operand rank.
func.func @pad_rank(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{padding rank 1 and 2 does not match the operand rank 2}}
  %0 = qtx.pad %q {low = array<i64: 1>, high = array<i64: 0, 2>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x6xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

// 2. Negative padding is rejected.
func.func @pad_negative(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{padding must be non-negative, got low -1 and high 0 at dimension 0}}
  %0 = qtx.pad %q {low = array<i64: -1, 0>, high = array<i64: 0, 2>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x6xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

// 3. The result shape must be operand shape + low + high.
func.func @pad_shape(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{result dimension 1 is 5, expected 6 (operand 4 + low 0 + high 2)}}
  %0 = qtx.pad %q {low = array<i64: 1, 0>, high = array<i64: 0, 2>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x5xsi8, 0.5 : f32, 0 : i32>
  return
}

// -----

// 4. Padding must not change the storage element type.
func.func @pad_storage(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{result storage type 'si16' does not match the operand storage type 'si8'}}
  %0 = qtx.pad %q {low = array<i64: 1, 0>, high = array<i64: 0, 2>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x6xsi16, 0.5 : f32, 0 : i32>
  return
}

// -----

// 5. Padding must not change the scale.
func.func @pad_scale(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{result scale 2.500000e-01 : f32 does not match the operand scale 5.000000e-01 : f32}}
  %0 = qtx.pad %q {low = array<i64: 1, 0>, high = array<i64: 0, 2>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x6xsi8, 0.25 : f32, 0 : i32>
  return
}

// -----

// 6. Padding must not change the zero point.
func.func @pad_zero_point(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{result zero point 3 : i32 does not match the operand zero point 0 : i32}}
  %0 = qtx.pad %q {low = array<i64: 1, 0>, high = array<i64: 0, 2>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x6xsi8, 0.5 : f32, 3 : i32>
  return
}

// -----

// 7. Shape arithmetic must not overflow int64_t.
func.func @pad_overflow(%q: !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32>) {
  // expected-error @+1 {{padded dimension 0 overflows int64_t}}
  %0 = qtx.pad %q {low = array<i64: 9223372036854775807, 0>, high = array<i64: 0, 0>}
      : !qtx.qtensor<2x4xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<3x4xsi8, 0.5 : f32, 0 : i32>
  return
}
```

</details>

<details>

<summary>展开：qtx-uniquing.cpp</summary>

```cpp
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "qtx/IR/QtxDialect.h"
#include "qtx/IR/QtxTypes.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

/// Every call creates fresh attribute objects, so equality can only come from
/// uniquing inside the context.
static qtx::QTensorType make(MLIRContext &ctx, double scale) {
  auto si8 = IntegerType::get(&ctx, 8, IntegerType::Signed);
  auto f32 = Float32Type::get(&ctx);
  auto i32 = IntegerType::get(&ctx, 32);
  return qtx::QTensorType::get(&ctx, {2, 4}, si8,
                               FloatAttr::get(f32, scale),
                               IntegerAttr::get(i32, 0));
}

int main() {
  MLIRContext ctx;
  ctx.loadDialect<qtx::QtxDialect>();

  qtx::QTensorType a = make(ctx, 0.5);
  qtx::QTensorType b = make(ctx, 0.5);
  qtx::QTensorType c = make(ctx, 0.25);

  llvm::outs() << "a          = " << a << "\n";
  llvm::outs() << "a.ptr      = " << a.getAsOpaquePointer() << "\n";
  llvm::outs() << "b.ptr      = " << b.getAsOpaquePointer() << "\n";
  llvm::outs() << "a == b     : " << (a == b) << "\n";
  llvm::outs() << "same ptr   : "
               << (a.getAsOpaquePointer() == b.getAsOpaquePointer()) << "\n";
  llvm::outs() << "a == c     : " << (a == c) << "\n";

  MLIRContext other;
  other.loadDialect<qtx::QtxDialect>();
  qtx::QTensorType d = make(other, 0.5);
  llvm::outs() << "other==a   : " << (Type(d) == Type(a)) << "\n";
  return 0;
}
```

`getAsOpaquePointer()` 而不是 `getImpl()`：`getImpl()` 需要 storage 的完整定义，而它只在生成的 `.cpp.inc` 里，头文件里只有前向声明；在普通 TU 里调用会得到 `incomplete type` 编译错误。

</details>

---

## A.5 卡点提示

1. **外层 op 抢答**。`func.return` 的类型检查发生在 `qtx.pad` verifier 之前；如果你把 `qtx.pad` 的结果接到错误的函数返回类型上，看到的诊断会来自 `func.return`。负控测试要保证 chunk 里只有被测规则会失败。
2. **parse 期错误锚在同一行**。类型级规则在 `getChecked` 里触发，`expected-error` 必须放在类型出现的那一行之前；放到下一行会得到 `was not produced`。
3. **split 标记会误伤注释**。`-split-input-file` 按行找标记，测试文件的注释里出现完整标记也可能被当成分隔符，导致 chunk 从句子中间开始并报 `unexpected character`（本章正文不是测试文件，不受影响）。
4. **attr-dict 是排序打印的**。`{low = ..., high = ...}` 输出成 `{high = ..., low = ...}`。FileCheck 不要锚定字典顺序；要么用正则跨过，要么只检查单个属性。
5. **`type($x)` 会省略 dialect 前缀**。MLIR 在所属方言的 op 内打印类型时会省掉前缀：练习 B 里同一个 `fxa` op 的 operand 类型被打印成 `<si32, <wrap>>`（连属性的 `#fxa.mode` 也省了）。文本仍然能 parse，但不是自包含的。qtx 用 `custom<QtxTensorType>` 强制完整前缀；这是可移植文本格式的要求，不是审美。

---

## A.6 加分挑战

- **给 `qtx.pad` 实现 `InferTypeOpInterface`**：结果 shape 完全由 operand + low/high 推出，可以让结果类型在文本里可省略。注意 overflow 时 `inferReturnTypes` 必须返回 `failure()`，parse 阶段会把它变成诊断。
- **加 fold/canonicalize**：`pad(pad(x, l1, h1), l2, h2)` 可以合并成一次 pad（对应维度相加），但必须先证明相加不溢出。写一条 `// RUN: qtx-opt -canonicalize` 的测试，并验证收敛。
- **bytecode dialect versioning**：用 `--emit-bytecode-dialect-version=qtx=1` 观察 dialect 段的变化，再读 `BytecodeDialectInterface` 的源码，解释为什么自定义类型在没有版本接口时只能靠参数结构兼容。
- **把 pad 接到 qtx→linalg**：在 conversion 里把它降成 `tensor.pad` + `linalg`，用 `-convert-qtx-to-linalg` 验证不再含 `qtx.pad`。这是 Part 4 的预演。

---

## A.7 本章重点整理

- verifier 的四个失败面：parse（`getChecked`）、op verify、bytecode、进程内 uniquing；测试必须打在你声称的那一层。
- 负控的价值不在「会报错」，而在「报的是这条规则、锚的是这个位置、没有多余诊断」。
- bytecode 往返验证的是结构编码；版本号是 varint，writer 与 reader 的校验消息不同。
- `Type` 相等是 storage 指针相等；uniquing 以 `MLIRContext` 为边界。
- ODS 的 `hasVerifier = 1` 只是生成调用点，真正的规则和顺序仍由你负责。

---

## A.8 自我检核

- [ ] 我能说出一条 `qtx.pad` 非法 IR 是在 parse 还是 verify 阶段被拒绝，并给出对应命令。
- [ ] 我的负控（至少 6 条）里，每条都单独失败，且没有依赖其他规则的副作用。
- [ ] 我能解释 `--emit-bytecode-version=7` 与手改版本字节为什么报不同的消息。
- [ ] 我能解释 `same ptr : 1` 与 `other==a : 0` 同时成立说明什么。
- [ ] 我知道为什么 `getImpl()` 在这个 driver 里编译不过，以及替代写法。
- [ ] 我能指出 `type($x)` 省略前缀的行为，并知道何时必须用 `custom<...>`。

---

## A.9 延伸阅读

- **[MLIR Bytecode Format](https://mlir.llvm.org/docs/BytecodeFormat/)**：读 "Bytecode Version" 与 "Dialect Section" 两节，对照 `mlir/include/mlir/Bytecode/Encoding.h:29-53` 的版本常量；本章的版本实验就是这两处的交叉验证。
- **[MLIR Verifier](https://mlir.llvm.org/docs/Verifier/)**：读 "Verification Ordering" 与 "Diagnostics"；对照 `mlir/lib/IR/Verifier.cpp:272`（entrance）与 `:355`（exit），理解为什么 op 的 `verify()` 早于 region 验证。
- **[Defining Dialects — Type/Attribute Uniquing](https://mlir.llvm.org/docs/DefiningDialects/)**：读 "Type/Attribute Uniquing" 段；对照 `mlir/include/mlir/IR/StorageUniquerSupport.h:189` 的 `getChecked`，分清 `get` 与 `getChecked` 的安全边界。
- **[MLIR Testing Guide](https://mlir.llvm.org/docs/TestingGuide/)**：读 `-verify-diagnostics` 与 `-split-input-file` 两节，特别是 `expected-error` 的行锚定规则。
- 源码：`compilers/mlir_dialect_engineering/qtx/test/IR/verify-errors.mlir`（22 条负控）与 `parse-print.mlir:1-5`（5 条 RUN 行）。先数一遍它覆盖了哪些类型参数，再对照你写的 7 条，找出没覆盖的边界。

→ 下一章：[Ch 9 — ODS 语言与语义](./09-ods-language.md)
