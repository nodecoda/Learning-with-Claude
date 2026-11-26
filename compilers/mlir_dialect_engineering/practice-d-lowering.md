# 练习 D — qtx → linalg → LLVM → 运行

> **目标**：把 Part 4 的四章（conversion / type converter / bufferization / lowering）接成一条可复现的流水线，并用**进程退出码**和**JIT 输出**两种方式证明语义正确。
>
> **前置**：Ch 20–24。你需要知道 `ConversionTarget` 的 legality、`tensor → memref` 的 bufferize、以及 packed wrapper 的 `void **` ABI。
>
> **环境**：`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，`QTX=/tmp/qtx-build/bin/qtx-opt`（`24.0.0git`，assertions ON）。实验目录 `/tmp/mlir-de-w9/d/`。本练习所有命令与输出均为实测。
>
> **交付物**：一个 `run.sh`（或等价脚本）+ 一张证据表（命令 → 期望 → 实际）。

## 为什么做这个练习

单章实验都是「一个 pass、一个现象」；真实降级 bug 出在**接缝**：

- `qtx → linalg` 成功，不代表 `linalg → loops` 能过——`linalg.matmul` 的 `i32` 累加器会引入新的 `arith.extsi`。
- `bufferize` 成功，不代表 `func-to-llvm` 能过——函数签名里的 `tensor` 还在就会 legalization 失败。
- 全部 conversion 成功，不代表能链接——rounding 引入的 `fmod` 需要 `-lm`。
- 能链接，不代表**语义**对——退出码和 JIT 输出是两种独立的证据。

这个练习要求五个 op 全部出现在同一条链上，就是为了让这些接缝同时暴露。你已经有的材料：`qtx` 参考实现（`compilers/mlir_dialect_engineering/qtx/`）与它的 conversion 测试（`qtx/test/Conversion/convert-to-linalg.mlir`）。

## 先建立直觉：流水线与四个检查点

```text
qtx-d.mlir（5 个 op + 3 个 extract）
   │ ① --convert-qtx-to-linalg
   ▼
linalg on tensors        检查点 A：qtx 残留 = 0
   │ ② --one-shot-bufferize='bufferize-function-boundaries'
   ▼
linalg on memrefs        检查点 B：tensor< = 0
   │ ③ --convert-linalg-to-loops → --convert-scf-to-cf → --convert-cf-to-llvm
   ▼
cf + memref              检查点 C：scf 残留 = 0
   │ ④ finalize-memref / arith / index / func → llvm
   ▼
LLVM dialect             检查点 D：unrealized cast = 0
   ├─ mlir-translate → clang → 进程退出码
   └─ mlir-runner → stdout
```

四个检查点分别回答：方言消失了吗？内存语义完成了吗？控制流落到 `cf` 了吗？类型系统闭环了吗？**任何一步失败，先看对应检查点，不要直接读最终报错。**

## 环境自检

写流水线之前先确认三个工具是同一版本、同一构建类型（实测输出）：

```bash
$QTX --version | head -3
$BIN/mlir-translate --version | head -3
$BIN/mlir-runner --version | head -3
```

```text
LLVM (http://llvm.org/):
  LLVM version 24.0.0git
  Optimized build with assertions.
```

三者一致才继续。`mlir-runner` 若不存在，先 `ninja -C /home/ubuntu/llvm/builds/pr-ctpop mlir-runner`；`qtx-opt` 若不存在，说明 `/tmp/qtx-build` 没配好，回到 Ch 2。

## 任务规格

### 输入

把下面的 IR 保存为 `/tmp/mlir-de-w9/d/qtx-d.mlir`（40 行，逐字）：

```mlir
func.func @main() -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index

  // 1) quantize：1.5/1.0/2.0/3.0，scale 0.5 -> stored 3/2/4/6
  %f = arith.constant dense<[[1.5, 1.0], [2.0, 3.0]]> : tensor<2x2xf32>
  %q = qtx.quantize %f : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>

  // 2) dequantize：取回 1.5，fptosi -> 1
  %d = qtx.dequantize %q : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> -> tensor<2x2xf32>
  %e0 = tensor.extract %d[%c0, %c0] : tensor<2x2xf32>
  %r0 = arith.fptosi %e0 : f32 to i32

  // 3) add：stored 3/2/4/6 + 1/2/3/4 = 4/4/7/10，取 [1,1] -> 10*0.5 = 5
  %k = qtx.constant dense<[[1, 2], [3, 4]]> : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  %s = qtx.add %q, %k : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  %ds = qtx.dequantize %s : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> -> tensor<2x2xf32>
  %e1 = tensor.extract %ds[%c1, %c1] : tensor<2x2xf32>
  %r1 = arith.fptosi %e1 : f32 to i32

  // 4) requantize：4 (real 2.0) -> scale 0.25 -> stored 8；dequantize -> 2.0 -> 2
  %rq = qtx.requantize %s : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32>
  %dr = qtx.dequantize %rq : !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32> -> tensor<2x2xf32>
  %e2 = tensor.extract %dr[%c0, %c0] : tensor<2x2xf32>
  %r2 = arith.fptosi %e2 : f32 to i32

  // 5) matmul：2x3 * 3x2，splat 4 与 splat 8，stored 3*4*8 = 96
  //    result scale 0.5*0.25 = 0.125 -> 96*0.125 = 12
  %a = qtx.constant dense<4> : !qtx.qtensor<2x3xsi8, 0.5 : f32, 0 : i32>
  %b = qtx.constant dense<8> : !qtx.qtensor<3x2xsi8, 0.25 : f32, 0 : i32>
  %m = qtx.matmul %a, %b : !qtx.qtensor<2x3xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<3x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32>
  %dm = qtx.dequantize %m : !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32> -> tensor<2x2xf32>
  %e3 = tensor.extract %dm[%c0, %c0] : tensor<2x2xf32>
  %r3 = arith.fptosi %e3 : f32 to i32

  %t0 = arith.addi %r0, %r1 : i32
  %t1 = arith.addi %t0, %r2 : i32
  %t2 = arith.addi %t1, %r3 : i32
  return %t2 : i32
}
```

### 语义预算（先算再跑）

| 环节 | stored / 实数 | 取哪个元素 | `fptosi` 结果 |
|---|---|---|---|
| quantize→dequantize | 1.5 → 3 → 1.5 | `[0,0]` | 1 |
| add | 3+1=4 → 2.0；6+4=10 → 5.0 | `[1,1]` | 5 |
| requantize | 2.0 / 0.25 = 8 → 2.0 | `[0,0]` | 2 |
| matmul | 3·4·8=96 → 96·0.125=12.0 | `[0,0]` | 12 |
| 合计 | — | — | **20** |

先手算这张表，再运行；否则你无法区分「流水线错了」和「预算错了」。

### 交付验收（至少 5 条，负控与边界各占一条）

```bash
QTX=/tmp/qtx-build/bin/qtx-opt
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
cd /tmp/mlir-de-w9/d
```

**V1 — 方言消失**：

```bash
$QTX qtx-d.mlir --convert-qtx-to-linalg > step-linalg.mlir; echo $?
grep -c 'qtx\.' step-linalg.mlir
```

期望 `0` 与 `0`。实测：`grep -c` 输出 `0`。

**V2 — 结构符合预期**：

```bash
grep -c 'linalg.generic' step-linalg.mlir
grep -c 'linalg.matmul'  step-linalg.mlir
grep -c 'linalg.fill'    step-linalg.mlir
```

实测：`9`、`1`、`1`。数量不是重点，「matmul 前有 fill、后有饱和 generic」才是。

**V3 — bufferize 完整**：

```bash
$QTX qtx-d.mlir --convert-qtx-to-linalg \
  --one-shot-bufferize='bufferize-function-boundaries' > buf.mlir
grep -c 'tensor<' buf.mlir
grep -c 'memref'  buf.mlir
```

实测：`0` 与 `35`。`tensor<` 归零说明没有半 bufferize 的函数签名。

**V4 — 最终 IR 闭环**：

```bash
$QTX qtx-d.mlir --convert-qtx-to-linalg \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --convert-scf-to-cf --convert-cf-to-llvm \
  --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-index-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts > qtx-d-llvm.mlir; echo $?
grep -c 'unrealized' qtx-d-llvm.mlir
grep -c 'qtx\.'      qtx-d-llvm.mlir
```

实测：`0`、`0`、`0`。

**V5 — AOT 语义（进程退出码）**：

```bash
$BIN/mlir-translate --mlir-to-llvmir qtx-d-llvm.mlir > qtx-d.ll
$BIN/clang qtx-d.ll -lm -o qtx-d
./qtx-d; echo $?
```

实测：`20`。注意 `-lm`：`requantize` 的 rounding 会用到 `fmod`，漏掉就是 `undefined reference to fmod`。

**V6 — JIT 语义（stdout）**：

```bash
$BIN/mlir-runner qtx-d-llvm.mlir --entry-point-result=i32 -e main
```

实测输出 `20`，命令自身 `exit=0`（runner 的退出码不承载返回值）。

**V7 — 负控：类型不一致必须被 verifier 拒绝**：

```bash
$QTX neg-add.mlir; echo $?
```

实测（`neg-add.mlir` 是 `qtx.add` 两侧 scale `0.5` 与 `0.25`）：

```text
neg-add.mlir:3:8: error: 'qtx.add' op expected the operand and result types to be identical, got '!qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>', '!qtx.qtensor<2x2xsi8, 2.500000e-01 : f32, 0 : i32>' and '!qtx.qtensor<2x2xsi8, 5.000000e-01 : f32, 0 : i32>'
```

退出码 `1`。另一条负控（`qtx.matmul` 的 operand zero-point 非 0）：

```text
neg-mm.mlir:3:8: error: 'qtx.matmul' op only symmetric quantization is supported: operand zero points must be zero
```

**V8 — 边界：饱和与舍入**：

```bash
$QTX sat.mlir --canonicalize
```

实测：

```text
%cst = arith.constant dense<[1.270000e+02, -1.280000e+02]> : tensor<2xf32>
```

`round.mlir` 的 `[-2.5, -1.5, 1.5, 2.5]` 在 `nearest_even`、scale 1.0 下：

```bash
$QTX round.mlir --canonicalize
```

```text
%cst = arith.constant dense<[-2.000000e+00, -2.000000e+00, 2.000000e+00, 2.000000e+00]> : tensor<4xf32>
```

matmul 饱和的端到端版本：两个 splat `100`、K=3 → 累加 30000 → clamp 到 127 → `127*0.125 = 15.875` → `fptosi` = **15**（`mlir-runner` 实测输出 `15`）。

### 验收用的边界小 IR

把下面五段分别存成同名文件（与 `qtx-d.mlir` 同目录），V7/V8 直接引用它们。

`neg-add.mlir`（负控：`qtx.add` 两侧 scale 不一致）：

```mlir
func.func @bad(%a: !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>,
               %b: !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32>) -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> {
  %0 = qtx.add %a, %b : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<2x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
}
```

`neg-mm.mlir`（负控：matmul operand zero-point 非 0）：

```mlir
func.func @bad(%a: !qtx.qtensor<2x3xsi8, 0.5 : f32, 1 : i32>,
               %b: !qtx.qtensor<3x2xsi8, 0.25 : f32, 0 : i32>) -> !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32> {
  %0 = qtx.matmul %a, %b : !qtx.qtensor<2x3xsi8, 0.5 : f32, 1 : i32>, !qtx.qtensor<3x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32>
  return %0 : !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32>
}
```

`sat.mlir`（边界：量化饱和）：

```mlir
func.func @saturate() -> tensor<2xf32> {
  %f = arith.constant dense<[200.0, -200.0]> : tensor<2xf32>
  %q = qtx.quantize %f : tensor<2xf32> -> !qtx.qtensor<2xsi8, 1.0 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<2xsi8, 1.0 : f32, 0 : i32> -> tensor<2xf32>
  return %d : tensor<2xf32>
}
```

`round.mlir`（边界：`nearest_even` 的 tie）：

```mlir
func.func @ties() -> tensor<4xf32> {
  %f = arith.constant dense<[-2.5, -1.5, 1.5, 2.5]> : tensor<4xf32>
  %q = qtx.quantize %f : tensor<4xf32> -> !qtx.qtensor<4xsi8, 1.0 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<4xsi8, 1.0 : f32, 0 : i32> -> tensor<4xf32>
  return %d : tensor<4xf32>
}
```

`mm-sat.mlir`（边界：matmul 累加溢出 i8 后饱和）：

```mlir
func.func @main() -> i32 {
  %c0 = arith.constant 0 : index
  %a = qtx.constant dense<100> : !qtx.qtensor<2x3xsi8, 0.5 : f32, 0 : i32>
  %b = qtx.constant dense<100> : !qtx.qtensor<3x2xsi8, 0.25 : f32, 0 : i32>
  %m = qtx.matmul %a, %b : !qtx.qtensor<2x3xsi8, 0.5 : f32, 0 : i32>, !qtx.qtensor<3x2xsi8, 0.25 : f32, 0 : i32> -> !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32>
  %d = qtx.dequantize %m : !qtx.qtensor<2x2xsi8, 0.125 : f32, 0 : i32> -> tensor<2x2xf32>
  %e = tensor.extract %d[%c0, %c0] : tensor<2x2xf32>
  %i = arith.fptosi %e : f32 to i32
  return %i : i32
}
```

`mm-sat.mlir` 代入 V4 的流水线后交给 runner：

```bash
$QTX mm-sat.mlir --convert-qtx-to-linalg \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --convert-scf-to-cf --convert-cf-to-llvm \
  --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-index-to-llvm --convert-func-to-llvm \
  --reconcile-unrealized-casts > mm-sat-llvm.mlir
$BIN/mlir-runner mm-sat-llvm.mlir --entry-point-result=i32 -e main
```

实测输出 `15`（不是 12，也不是 6）。

`wrap.mlir`（边界：stored 域加法回绕）：

```mlir
func.func @main() -> i32 {
  %c0 = arith.constant 0 : index
  %a = qtx.constant dense<127> : !qtx.qtensor<1xsi8, 1.0 : f32, 0 : i32>
  %b = qtx.constant dense<1> : !qtx.qtensor<1xsi8, 1.0 : f32, 0 : i32>
  %s = qtx.add %a, %b : !qtx.qtensor<1xsi8, 1.0 : f32, 0 : i32>, !qtx.qtensor<1xsi8, 1.0 : f32, 0 : i32> -> !qtx.qtensor<1xsi8, 1.0 : f32, 0 : i32>
  %d = qtx.dequantize %s : !qtx.qtensor<1xsi8, 1.0 : f32, 0 : i32> -> tensor<1xf32>
  %e = tensor.extract %d[%c0] : tensor<1xf32>
  %i = arith.fptosi %e : f32 to i32
  return %i : i32
}
```

代入同一套流水线并链接；`./wrap; echo $?` 实测 `128`（`-128` 的低 8 位）。

## 分段实作建议

不要一次跑 V4。按下面五步，每步都有独立可观察的结果；这样失败时能定位到 op。

### 第 1 步：quantize / dequantize

先用「函数参数」而不是常量，否则你会看不到 lowering——实测 `qtx.quantize` 的输入是 `arith.constant` 时，conversion 期间它的 `fold`（`qtx/lib/IR/QtxOps.cpp:344`）会直接把它折成 `arith.constant dense<[[3, 2], [4, 6]]>`，`linalg.generic` 根本不出现。想观察 lowering，用：

```mlir
func.func @q(%f: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %q = qtx.quantize %f : tensor<2x2xf32> -> !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32>
  %d = qtx.dequantize %q : !qtx.qtensor<2x2xsi8, 0.5 : f32, 0 : i32> -> tensor<2x2xf32>
  return %d : tensor<2x2xf32>
}
```

`$QTX step1.mlir --convert-qtx-to-linalg` 的真实片段（quantize 的 `linalg.generic` 体）：

```text
%4 = arith.extf %in : f32 to f64
%5 = arith.divf %4, %cst : f64
%6 = arith.maximumf %5, %cst_0 : f64
%7 = arith.minimumf %6, %cst_1 : f64
%8 = arith.fptosi %7 : f64 to i64
%9 = arith.sitofp %8 : i64 to f64
%10 = arith.subf %7, %9 : f64
%11 = arith.remf %9, %cst_4 : f64
```

观察：rounding 走 `f64`，并显式 clamp 到 `[-129, 128]`。这就是为什么只要链里有未折叠的 `quantize`/`requantize`，链接就可能需要 `fmod`。

### 第 2 步：add

`qtx.add` 在 stored 域做整数加法，期望看到**没有** clamp：

```text
^bb0(%in: i8, %in_7: i8, %out: i8):
  %28 = arith.addi %in, %in_7 : i8
  linalg.yield %28 : i8
```

这是 wrap-around 语义的直接证据。想验证边界：`127 + 1` 应得到 `-128`，端到端程序返回 `-128` 时 shell 显示 `128`（补码低 8 位）——实测 `./wrap; echo $?` 输出 `128`。

### 第 3 步：requantize

requantize 是整条链里最重的一段：还原实数、按目标 scale 重新量化、再 clamp 到目标 storage。真实片段：

```text
%31 = arith.mulf %30, %cst_8 : f64        // 源 scale
%32 = arith.divf %31, %cst_9 : f64        // 目标 scale
%33 = arith.maximumf %32, %cst_10 : f64
%34 = arith.minimumf %33, %cst_11 : f64
...
%38 = arith.remf %36, %cst_14 : f64
%51 = arith.select %45, %48, %50 : f64
...
%55 = arith.fptosi %54 : f64 to i32
%56 = arith.trunci %55 : i32 to i8
```

检查点：`remf` 出现 = clang 链接需要 `-lm`；`trunci` 的源宽度 = 目标 storage 宽度。

### 第 4 步：matmul

`qtx.matmul` 的目标形态是「扩展到 i32 → fill 0 → `linalg.matmul` → 饱和回 i8」。真实片段（来自 `step-linalg.mlir`）：

```text
%18 = linalg.fill ins(%c0_i32 : i32) outs(%17 : tensor<2x2xi32>) -> tensor<2x2xi32>
%19 = linalg.matmul ins(%14, %16 : tensor<2x3xi32>, tensor<3x2xi32>) outs(%18 : tensor<2x2xi32>) -> tensor<2x2xi32>
%21 = linalg.generic ... ins(%19 : tensor<2x2xi32>) outs(%20 : tensor<2x2xi8>) {
^bb0(%in: i32, %out: i8):
  %c-128_i32 = arith.constant -128 : i32
  %c127_i32 = arith.constant 127 : i32
  %28 = arith.maxsi %in, %c-128_i32 : i32
  %29 = arith.minsi %28, %c127_i32 : i32
  %30 = arith.trunci %29 : i32 to i8
```

两个必须检查的点：累加器是 `i32`（不是 i8），饱和发生在 `trunci` **之前**。把 `maxsi/minsi` 删掉再跑，你会得到 `trunci(30000) = 48`，反量化后是 6 而不是 15（实测：删掉 clamp 的 `mm-sat` 版本输出 `6`）——这就是「matmul 饱和」的可见后果。

### 第 5 步：端到端

把前四步拼成 V4，然后分别跑 V5 与 V6。两者结果必须一致；不一致时优先查 bufferization（AOT 与 JIT 走同一份 LLVM dialect，理论上不该分叉）。

## 参考解答（完整可复现）

<details>
<summary>展开：脚本、完整命令、关键输出</summary>

### 0. 准备

```bash
mkdir -p /tmp/mlir-de-w9/d && cd /tmp/mlir-de-w9/d
QTX=/tmp/qtx-build/bin/qtx-opt
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin
```

把「任务规格/输入」里的 IR 存成 `qtx-d.mlir`。

### 1. 一条脚本

```bash
#!/usr/bin/env bash
set -euo pipefail
QTX=/tmp/qtx-build/bin/qtx-opt
BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin

$QTX qtx-d.mlir \
  --convert-qtx-to-linalg \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops \
  --convert-scf-to-cf \
  --convert-cf-to-llvm \
  --finalize-memref-to-llvm \
  --convert-arith-to-llvm \
  --convert-index-to-llvm \
  --convert-func-to-llvm \
  --reconcile-unrealized-casts > qtx-d-llvm.mlir

$BIN/mlir-translate --mlir-to-llvmir qtx-d-llvm.mlir > qtx-d.ll
$BIN/clang qtx-d.ll -lm -o qtx-d
./qtx-d
```

### 2. 关键中间 IR

`--convert-qtx-to-linalg` 之后的 `matmul` 区域（节选，真实输出）：

```text
%17 = tensor.empty() : tensor<2x2xi32>
%c0_i32 = arith.constant 0 : i32
%18 = linalg.fill ins(%c0_i32 : i32) outs(%17 : tensor<2x2xi32>) -> tensor<2x2xi32>
%19 = linalg.matmul ins(%14, %16 : tensor<2x3xi32>, tensor<3x2xi32>) outs(%18 : tensor<2x2xi32>) -> tensor<2x2xi32>
%20 = tensor.empty() : tensor<2x2xi8>
%21 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%19 : tensor<2x2xi32>) outs(%20 : tensor<2x2xi8>) {
^bb0(%in: i32, %out: i8):
  %c-128_i32 = arith.constant -128 : i32
  %c127_i32 = arith.constant 127 : i32
  %28 = arith.maxsi %in, %c-128_i32 : i32
  %29 = arith.minsi %28, %c127_i32 : i32
  %30 = arith.trunci %29 : i32 to i8
  linalg.yield %30 : i8
}
```

`--convert-qtx-to-linalg` 之后的 `main` 尾部（真实输出，此时还是 tensor 语义）：

```text
%extracted_6 = tensor.extract %23[%c0, %c0] : tensor<2x2xf32>
%24 = arith.fptosi %extracted_6 : f32 to i32
%25 = arith.addi %2, %7 : i32
%26 = arith.addi %25, %12 : i32
%27 = arith.addi %26, %24 : i32
return %27 : i32
```

最终 LLVM dialect 的对应片段（`qtx-d-llvm.mlir` 末尾，`%93`/`%217`/`%342` 是三个前置结果）：

```text
%586 = llvm.load %585 : !llvm.ptr -> f32
%587 = llvm.fptosi %586 : f32 to i32
%588 = llvm.add %93, %217 : i32
%589 = llvm.add %588, %342 : i32
%590 = llvm.add %589, %587 : i32
llvm.return %590 : i32
```

### 3. 预期输出

```text
$ ./qtx-d; echo $?
20
$ $BIN/mlir-runner qtx-d-llvm.mlir --entry-point-result=i32 -e main
20
```

### 4. 证伪清单（做错时你会看到什么）

| 症状 | 根因 |
|---|---|
| `Dialect 'cf' not found for custom op 'cf.br'` | 漏 `--convert-cf-to-llvm`（实测报在生成的 `no-cf.mlir:76`） |
| `undefined reference to 'fmod'` | round 走 `arith.remf`，漏 `-lm` |
| `only single f32 function result supported` | 漏 `--entry-point-result=i32` |
| 输出 `6` 而不是 `15`（matmul 饱和用例） | 饱和被删，`trunci` 先截断 |
| 输出 `15` 而不是 `12`（本练习 e2e） | 把 scale 记成 0.125 以外的值，或 K 算错 |

</details>

## 卡点提示

1. **`cf` 必须在 `index` 之前？不，是 `scf → cf → llvm`**：`--convert-cf-to-llvm` 要排在 `--convert-scf-to-cf` 之后；实测漏掉它时，`mlir-translate` 在生成的 `no-cf.mlir:76` 报 `Dialect 'cf' not found for custom op 'cf.br'`。而 `--convert-index-to-llvm` 在本练习里即使省略也没有残留（`grep -c unrealized` = 0），因为它不是 Ch 23 那个 `tensor.extract → memref.load` 的形状；**不要背 pass 清单，按检查点判断**。
2. **bufferize 的边界选项**：本练习的 `main` 没有 tensor 参数/返回值，去掉 `'bufferize-function-boundaries'` 仍能过；但只要函数签名里有 tensor，`--convert-func-to-llvm` 就会报 `failed to legalize operation 'func.func'`（Ch 23 已实测）。写脚本时保留该选项，避免换 IR 就崩。
3. **`unrealized_conversion_cast` 是结果不是原因**：`--reconcile-unrealized-casts` 只合并「两端都能被转换」的 cast；残留说明某个 dialect 还没 legal。先 `grep 'unrealized'` 定位类型对（例如 `i64 to index`），再补对应 conversion，而不是反复加 `reconcile`。
4. **matmul 的 i8 累加是错的**：`qtx.matmul` 语义是 `i32` 累加再饱和。`linalg.matmul` 的 accumulator 类型由 `outs` 决定；写成 `tensor<...xi8>` 会静默溢出。检查点：`ins` 是 `tensor<...xi32>`，`fill` 的零是 `i32`。
5. **rounding 与链接是同一件事的两面**：`nearest_even` 展开成 `fptosi` + `remf` + `select`；`remf` 在 LLVM IR 是 `frem`，本机 lowering 成 `fmod`。看到 `undefined reference to fmod` 不要怀疑流水线，先加 `-lm`；看到结果在 `.5` 上偏 1，再回去查 rounding 模式。

## 对比与取舍

| 决策 | 选 A | 选 B | 判断依据 |
|---|---|---|---|
| 先 bufferize 还是先转 loops | linalg on tensors 上先跑优化，再 bufferize | 先 bufferize 再转 loops（本练习） | 要做 tiling/fusion 就必须 A；只求跑通 B 更短 |
| matmul 降到 `linalg.matmul` 还是手写 `linalg.generic` | `linalg.matmul`（本练习） | generic 三循环 | 想复用后端 matmul 优化选 A；想完全控制循环顺序选 B |
| 验收用 clang 还是 `mlir-runner` | clang（真实链接、退出码） | runner（stdout、无链接） | CI 里两者都跑：一个证明可交付，一个证明语义 |
| requantize 中间精度 | f64（本练习） | f32 | spec 要求避免二次舍入误差，选 f64 |

## 加分挑战

**A. 写一个「降级后无 qtx 残留」的检查 pass。**

思路：`func.func` 上跑 `walk`，遇到 `op->getDialect()->getNamespace() == "qtx"` 就 `emitError` 并带 `op->getLoc()`；注册成 `qtx-opt` 的一个 pass，接在 `--convert-qtx-to-linalg` 后面。验收：正常 IR 通过；把 `--convert-qtx-to-linalg` 删掉后必须报错（这就是负控）。参考 Ch 7 的 verifier 与 Ch 19 的 pass 注册。

**B. 给 `qtx.matmul` 加一个最小 `TilingInterface` 实现。**

最小面：`getIterationDomain`（返回 `M`、`N` 两个 `Range`）、`getLoopIteratorTypes`（两个 `parallel`）。接口定义在 `mlir/include/mlir/Interfaces/TilingInterface.td:19`，一个真实的最小实现可以对照 `mlir/lib/Dialect/Linalg/IR/LinalgOps.cpp:3118`（`SoftmaxOp::getIterationDomain`）。注意：v0.1 的 `qtx.matmul` 是纯 tensor 语义，tiling 之后仍需 `tensor.extract_slice`/`insert_slice`，先想清楚结果类型怎么表达再动手。

## 评分标准

| 项 | 分值 | 判定 |
|---|---|---|
| V1–V4 四个检查点全绿 | 40 | 每条命令退出码 0，且 `grep` 计数符合预期 |
| V5/V6 两种语义证据一致 | 30 | 退出码 20 且 stdout 20 |
| V7 负控真实失败 | 10 | verifier 报错、退出码 1 |
| V8 边界（饱和/舍入/matmul） | 10 | 三组输出逐字匹配 |
| 脚本可重跑、无手工步骤 | 10 | 新终端里一次执行成功 |

## 自我检核

- [ ] 我能不看解答写出 V4 的 10 个 pass，并解释每个 pass 消掉哪个检查点
- [ ] 我能解释为什么 `qtx-d` 的 `quantize` 在中间 IR 里消失了，而 `add` 没有
- [ ] 我能从 `step-linalg.mlir` 里指出 `matmul` 的 `fill`、`matmul`、饱和三段
- [ ] 我知道 `20` 这个退出码由哪四个 `fptosi` 结果相加得到
- [ ] 我能复现 `cf` 缺失、`fmod` 缺失、`entry-point-result` 缺失三种报错
- [ ] 我能说出 `127+1 → -128` 为什么是 wrap 而不是饱和

## 延伸阅读

- **`compilers/mlir_dialect_engineering/qtx/lib/Conversion/QtxToLinalg.cpp`** — 第 506 行是 pass 参数名，第 40 行起是 type converter；对照本练习的中间 IR 读。
- **`compilers/mlir_dialect_engineering/qtx/test/Conversion/convert-to-linalg.mlir`** — 每个 op 的 CHECK 行就是「合法降级」的最小断言集。
- **`mlir/lib/Conversion/LinalgToLLVM/`** — `linalg` 到 loops/LLVM 的真实 pattern；本练习第 4 步的 `linalg.matmul` 就靠它。
- **`mlir/docs/Bufferization.md`** — one-shot bufferize 的边界规则；解释为什么 `bufferize-function-boundaries` 会影响 `func-to-llvm`。
- **`mlir/test/mlir-runner/`** — 端到端测试的 RUN 行范式；把本练习的 V6 改写成 lit 测试时照抄结构。
- **MLIR Tiling 文档**（https://mlir.llvm.org/docs/Tiling/）— 加分挑战 B 的背景；重点读 `TilingInterface` 的方法契约。

→ 下一章：[Ch 25 — 测试工程](./25-test-engineering.md)
