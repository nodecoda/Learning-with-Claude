# Ch 23 — 降到 LLVM dialect：ABI 与数据布局

> **目标**：把 `qtx → linalg → memref → LLVM` 的每一步接起来，理解为什么「IR 合法」离「能跑」还差 ABI、数据布局和三个 conversion pass；学完你能独立设计并调试一条从自定义方言到可执行文件的降级流水线。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`，`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`，`QTX=/tmp/qtx-build/bin/qtx-opt`（本课参考实现，LLVM/MLIR `24.0.0git`，assertions ON）。本章所有输出均为本机实测。

## 23.1 为什么需要这个：LLVM dialect 不是 LLVM IR

很多人第一次做降级时会以为「`--convert-func-to-llvm` 跑完就等于 LLVM IR」。不是。MLIR 的 LLVM dialect 是 **LLVM IR 的 MLIR 表示**：它有自己的 op 类、类型系统和 verifier，仍然要经过 `mlir-translate` 才能变成 `.ll`。中间至少有三层语义差：

1. **类型层**：`index`、`memref`、`tensor`、自定义类型都不存在于 LLVM IR；必须被 `TypeConverter` 换成整数、指针、struct。
2. **ABI 层**：MLIR 的 `func.func` 是「语言级函数」，`llvm.func` 要遵循 C ABI（参数/返回值、struct 传递、`main` 的特殊约定）。
3. **数据布局层**：`memref<2x2xf32>` 的 stride、对齐、`index` 位宽在 LLVM IR 里必须显式化成常量；这些值由 `DataLayout` 与 conversion 参数决定。

本章用一条真实流水线把这些差异逐层拆开。主线不是「背 pass 名」，而是回答：**这一步之后，IR 里还剩下哪些不属于 LLVM IR 的东西？**

## 23.2 先建立直觉：五层下降

```text
qtx IR                 !qtx.qtensor<2x2xsi8, 0.5, 0>
  │  convert-qtx-to-linalg        （方言自己的 conversion）
  ▼
linalg on tensors       tensor<2x2xi8> + linalg.generic
  │  one-shot-bufferize
  ▼
linalg on memrefs       memref<2x2xi8, strided<[2,1]>>
  │  convert-linalg-to-loops → scf → cf
  ▼
control flow            cf.br / cf.cond_br
  │  finalize-memref-to-llvm / arith / index / func / cf → llvm
  ▼
LLVM dialect            !llvm.ptr, !llvm.struct<(ptr, ptr, i64, ...)>, llvm.func
  │  mlir-translate --mlir-to-llvmir
  ▼
LLVM IR                 define i32 @main() { ... }
```

每一层都只解决一件事；把两层混在一个 pass 里，失败时就无法判断是 **legality** 问题、**类型转换** 问题，还是 **ABI** 问题。

## 23.3 底层机制：基线 IR 与完整流水线

本章用下面这段 IR（`/tmp/qtx-e2e2.mlir`）作基线：量化一个 2×2 常量，再反量化，取 `[0,0]` 转成 `i32` 返回。输入值 `1.5`，scale `0.5`，所以 stored 是 `3`，反量化回 `1.5`，`fptosi` 得 `1`——这个 `1` 是整条链路的端到端证据。

```mlir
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

完整命令（`qtx-opt` 内置了 MLIR 的 pass registry，所以能直接调标准 pass）：

```bash
$QTX /tmp/qtx-e2e2.mlir \
  --convert-qtx-to-linalg \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops \
  --convert-scf-to-cf \
  --convert-cf-to-llvm \
  --finalize-memref-to-llvm \
  --convert-arith-to-llvm \
  --convert-index-to-llvm \
  --convert-func-to-llvm \
  --reconcile-unrealized-casts > /tmp/qtx-e2e2-llvm.mlir
```

这条命令的每一步都能单独跑、单独 dump。新手最常见的错误是「一口气跑完，报错不知道哪步」；正确做法是每次只加一个 pass，用 `--mlir-print-ir-after-all` 或分文件观察。

### 23.3.1 第一步：qtx 消失

`--convert-qtx-to-linalg` 的输出里已经没有 `!qtx.qtensor`：

```text
%0 = tensor.empty() : tensor<2x2xi8>
%1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
     ins(%cst : tensor<2x2xf32>) outs(%0 : tensor<2x2xi8>) {
  ^bb0(%in: f32, %out: i8):
    ...
    %q = arith.fptosi ...   // round
    ...
    linalg.yield %trunc : i8
}
```

注意两件事：

- `qtx.quantize` 的语义（round、clamp、zero-point）被展开成 `arith`，`qtx` 的类型信息（scale/zero-point）变成了**常量**。
- 这一步仍然是 **tensor 语义**：没有 `memref`、没有循环。conversion 的边界设计得好，后面的 bufferization 才能复用 MLIR 的标准流程。

`qtx` 的 conversion pattern 用 `OpConversionPattern` + `ConversionTarget`，把 `qtx` 标成 illegal、`linalg/arith/tensor` 标成 legal；`ConversionTarget` 的 API 在 `mlir/include/mlir/Transforms/DialectConversion.h:1079`，`applyPartialConversion` 在 `:1518`。Ch 20 会逐行讲这套机制。

### 23.3.2 第二步：bufferize 之后 memref 长什么样

`--one-shot-bufferize='bufferize-function-boundaries'` 把 `tensor<2x2xi8>` 换成 `memref<2x2xi8>`。`memref` 不只是「指针」；它的完整类型是：

```text
memref<2x2xi8, strided<[2, 1]>, 0>
  │        │      │           │
  │        │      │           └─ memory space（默认 0）
  │        │      └─ layout：stride（行主序时是 [2,1]）
  │        └─ element type
  └─ shape
```

到 LLVM dialect 之后，它被展开成一个 5 字段 struct：

```text
!llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
                 │    │    │         │                  │
                 │    │    │         │                  └─ strides
                 │    │    │         └─ sizes
                 │    │    └─ offset
                 │    └─ aligned pointer
                 └─ allocated pointer
```

这个 struct 不是 MLIR 随便发明的，而是 `memref` 的 ABI 约定；`finalize-memref-to-llvm` 负责把 `memref` 类型和 `memref.*` op 换成它（实现入口在 `mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp:2085` 的 `populateFinalizeMemRefToLLVMConversionPatterns`）。

真实输出里能看到这套描述符：

```text
%1 = call ptr @malloc(i64 80)
%7 = insertvalue { ptr, ptr, i64, [2 x i64], [2 x i64] } poison, ptr %1, 0
%8 = insertvalue { ... } %7, ptr %6, 1        ; aligned ptr
%9 = insertvalue { ... } %8, i64 0, 2         ; offset
%10 = insertvalue { ... } %9, i64 2, 3, 0     ; size[0]
%11 = insertvalue { ... } %10, i64 2, 3, 1    ; size[1]
%12 = insertvalue { ... } %11, i64 2, 4, 0    ; stride[0]
%13 = insertvalue { ... } %12, i64 1, 4, 1    ; stride[1]
```

这里已经能看到两个「不是 IR 语义、而是布局」的常量：`80 = 4 个 i8 + 对齐`（实际分配 80 字节，含 64 字节对齐余量），以及 `2/1` 的 stride。**同一段 tensor IR，在不同 data layout 下会降到不同常量**；这就是为什么「IR 看起来一样，跑出来不一样」的根因经常在布局层。

### 23.3.3 第三步：循环、cf 与 `br`

`--convert-linalg-to-loops` 把 `linalg.generic` 展开成 `scf.for`，`--convert-scf-to-cf` 再把它变成 `cf.br` / `cf.cond_br`。此时如果直接 `mlir-translate`，会得到：

```text
error: Dialect `cf' not found for custom op 'cf.br'
```

这是本章第一个实测坑：`cf` **不是** LLVM dialect，必须先 `--convert-cf-to-llvm`。正确顺序是：

```text
convert-linalg-to-loops → convert-scf-to-cf → convert-cf-to-llvm
```

如果你把 `--convert-cf-to-llvm` 放在 `--convert-scf-to-cf` 前面，`scf` 还没变成 `cf`，`cf` 的 conversion 看不到任何 op，等于白跑；后面仍然会留下 `cf.br`。**conversion 的顺序不是风格问题，是 legality 的依赖顺序。**

### 23.3.4 第四步：`index` 与 `unrealized_conversion_cast`

`tensor.extract` 的下标是 `index`。LLVM IR 没有 `index`，`--convert-index-to-llvm` 把它映射成整数（默认 64 位）。如果漏了这一步，`--reconcile-unrealized-casts` 之后仍会留下：

```text
%4 = builtin.unrealized_conversion_cast %3 : i64 to index
```

实测在漏掉 `--convert-index-to-llvm` 时，输出里有 **7 处** `unrealized_conversion_cast`。这些 cast 是合法的 MLIR，但 `mlir-translate` 不认识 `index` 的语义，最终要么报错，要么生成错误 ABI。

> **规则**：`--reconcile-unrealized-casts` 只能消掉「源/目标类型都能被同一个 converter 处理」的 cast；它不会替你补一个缺失的 conversion。看到残留 cast，先问「哪个 dialect 还没标 legal」。

### 23.3.5 第五步：`llvm.func` 与 C ABI

`--convert-func-to-llvm` 把 `func.func` 换成 `llvm.func`。真实输出：

```text
llvm.func @main() -> i32 {
  ...
  %33 = llvm.call @malloc(%32) : (i64) -> !llvm.ptr
  ...
  llvm.return %77 : i32
}
```

`FuncOpConversion` 在 `mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp:520`，它调用 `convertFuncOpToLLVMFuncOp` 处理函数签名、参数属性和调用约定。`main` 返回 `i32` 这一点很重要：C 的 `main` 返回值就是进程退出码，所以最后运行得到 `1`，正好对应输入 `1.5 → 3 → 1.5 → 1`。

### 23.3.6 第六步：translate、链接、运行

```bash
$BIN/mlir-translate --mlir-to-llvmir /tmp/qtx-e2e2-llvm.mlir > /tmp/qtx-e2e2.ll
$BIN/clang /tmp/qtx-e2e2.ll -o /tmp/qtx-e2e2
/tmp/qtx-e2e2; echo $?
```

真实结果：

```text
1
```

`clang` 会打印一条 warning（`overriding the module target triple`），因为 `mlir-translate` 生成的模块没有显式 triple；这不影响本机运行，但在交叉编译时必须补 `--mlir-print-...`/target triple 或用 `llvm.target_triple` 属性。

生成的 `.ll` 开头也值得看一眼：

```llvm
@__constant_2x2xi8 = private constant [2 x [2 x i8]] [[2 x i8] c"\03\02", [2 x i8] c"\04\06"], align 64
@__constant_2x2xf32 = private constant [2 x [2 x float]] [[2 x float] [float 1.500000e+00, ...]], align 64
declare ptr @malloc(i64)
define i32 @main() {
  %1 = call ptr @malloc(i64 80)
  ...
}
```

`1.5` 被量化成 `3`，直接出现在 `i8` 常量的第一个字节；这就是「qtx 的语义在 LLVM IR 里已经变成纯整数运算」的证据。

## 23.4 数据布局：三个容易忽略的参数

| 参数 | 默认 | 影响 | 什么时候必须改 |
|---|---|---|---|
| `index` 位宽 | 64 | 所有 `index` 常量、GEP、stride 的整数宽度 | 32 位 target、与外部 ABI 对齐 |
| memref layout | identity（行主序） | stride 常量、`getelementptr` 的偏移计算 | 非连续 tensor、转置、subview |
| 对齐 | 64（本流水线） | `malloc` 大小、aligned pointer 计算 | 与 SIMD/ABI 要求对齐时 |

`index-bitwidth=32` 不是给一个 pass 就够：`func`、`cf`、`arith` 的 conversion 都要拿到同一个 `index-bitwidth`，否则会出现「一部分 i32、一部分 i64」的 ABI 不一致。本课在 Ch 21 会实测这个坑；本章只需要记住：**布局参数是流水线级配置，不是单个 pass 的私有选项。**

实测把整条流水线的 `index-bitwidth` 设为 32：

```bash
$QTX /tmp/qtx-e2e2.mlir \
  --convert-qtx-to-linalg \
  --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops \
  --convert-scf-to-cf \
  --convert-cf-to-llvm='index-bitwidth=32' \
  --finalize-memref-to-llvm='index-bitwidth=32' \
  --convert-arith-to-llvm='index-bitwidth=32' \
  --convert-index-to-llvm='index-bitwidth=32' \
  --convert-func-to-llvm='index-bitwidth=32' \
  --reconcile-unrealized-casts
```

输出里的 `malloc` 签名从 `llvm.func @malloc(i64) -> !llvm.ptr` 变成：

```text
llvm.func @malloc(i32) -> !llvm.ptr
llvm.func @main() -> i32
```

这不是「好看一点」，而是 ABI 变了：所有 `index` 派生的大小、偏移、GEP 下标都变成 32 位。只给其中一个 pass 加参数，会得到混合位宽的 IR——verifier 可能仍然通过，但 ABI 已经错了。

## 23.5 对比：三条「跑起来」的路径

| 路径 | 命令 | 优点 | 缺点 | 适用 |
|---|---|---|---|---|
| translate + clang | `mlir-translate` → `.ll` → `clang` | 直观；能看 LLVM IR；不需要 ExecutionEngine | 多一步链接；target triple 要自己管 | 教学、调试、离线产物 |
| `mlir-runner` | `mlir-runner` 直接执行 LLVM dialect | 一条命令；适合 lit 测试 | 本构建未默认编译（`ninja mlir-runner` 才生成）；JIT 行为与 AOT 有差异 | 回归测试、快速验证 |
| ExecutionEngine C++ | 链接 `MLIRExecutionEngine` | 可嵌入、可传参、可 JIT | 代码量大；错误处理复杂 | 工具/服务集成 |

本构建里 `mlir-cpu-runner` 这个旧名字**不存在**；24.0.0git 的工具名是 `mlir-runner`（`ninja -t targets | grep mlir-runner` 可见）。这是一个典型的版本迁移坑：网上大量教程仍写 `mlir-cpu-runner`。

## 23.6 踩雷集锦

1. **漏 `--convert-cf-to-llvm`**：`mlir-translate` 报 `Dialect 'cf' not found for custom op 'cf.br'`。这不是 translate 的 bug，是你把非 LLVM dialect 留在了最终 IR 里。
2. **漏 `--convert-index-to-llvm`**：`reconcile` 后仍有 `unrealized_conversion_cast ... i64 to index`；实测 7 处。最终要么 translate 失败，要么 ABI 错位。
3. **`--convert-scf-to-cf` 与 `--convert-cf-to-llvm` 顺序反了**：后者看不到 `cf` op，等于没跑；最终仍残留 `cf.br`。
4. **`--one-shot-bufferize` 不加 `bufferize-function-boundaries`**：函数签名仍是 tensor，后面 `func-to-llvm` 无法把 tensor 变成 LLVM 兼容类型，报 `failed to legalize operation 'func.func'`。
5. **target triple 缺失**：`clang` 链接时 warning；交叉编译时可能生成错误架构的代码。生产流水线要显式设置 `llvm.target_triple` 或 translate 的 triple 选项。
6. **把 `malloc` 的 80 字节当成「4 个 i8」**：80 包含对齐余量；改对齐方式会改这个常量，不要把它写进测试的硬编码断言。

## 23.7 进阶：为什么 qtx 不直接降到 LLVM

一个自然的疑问：既然最终都要到 LLVM，为什么不给 `qtx` 写一套 `qtx → llvm` 的 pattern，跳过 linalg？

三个理由：

- **语义层次不匹配**：`qtx.quantize` 是逐元素、带 rounding 的 tensor 运算；直接降到 LLVM 意味着你要自己写循环、下标、边界检查，等于在方言里重实现 linalg。
- **复用 bufferization**：tensor → memref 的别名分析、in-place 决策、函数边界处理，是 MLIR 已经解决好的问题；自己写会重复踩坑。
- **可组合性**：降到 linalg 后，用户可以先 tiling/fusion 再 bufferize；直接到 LLVM 就把优化空间锁死了。

这就是 Ch 22 的核心论点：**高层方言的 conversion 应该停在「下一个可复用抽象层」，而不是直接到机器层。** qtx 的边界是 linalg；linalg 的边界才是 LLVM。

## 23.8 动手练习

1. 把基线 IR 的 `tensor.extract` 下标改成 `[1,1]`，预测返回值并实际跑一遍（提示：`3.0/0.5=6`，反量化 `3.0`，`fptosi` 得 `3`）。
2. 删掉 `--convert-index-to-llvm`，用 `grep -c unrealized` 数残留 cast，再加回来对比。
3. 把 `--convert-cf-to-llvm` 移到 `--convert-scf-to-cf` 前面，记录真实错误。
4. 用 `--mlir-print-ir-after-all` 跑完整流水线，找出 `memref` 第一次出现的 pass。
5. 把 `qtx.quantize` 的 scale 改成 `0.25`，观察 `.ll` 里常量字节的变化，并解释为什么 `1.5 → 6`。

## 23.9 本章重点整理

- LLVM dialect 不是 LLVM IR；`mlir-translate` 才是最后的语义桥。
- 降级顺序由 legality 依赖决定：linalg → loops → scf → cf → llvm。
- `memref` 到 LLVM 是 5 字段 struct；stride/offset/对齐都是布局常量，不是 IR 语义。
- `index` 位宽与 ABI 是流水线级配置；漏一个 conversion 会留下 `unrealized_conversion_cast`。
- 高层方言应降到可复用的下一层（qtx → linalg），不要直接跳到 LLVM。

## 23.10 自我检核

- [ ] 能画出 `qtx → linalg → memref → LLVM → .ll` 的五层图，并说出每层解决什么
- [ ] 能解释 `memref` 的 5 字段 struct 各是什么
- [ ] 能说出漏 `cf`/`index` conversion 的真实症状
- [ ] 能解释为什么 `--convert-cf-to-llvm` 必须在 `--convert-scf-to-cf` 之后
- [ ] 能判断一个方言该停在哪个抽象层，而不是一律降到 LLVM

## 23.11 延伸阅读

- **`mlir/docs/DialectConversion.md`** — 读 "Conversion Target" 与 "Type Conversion" 两节；本章的每条 pass 顺序都对应这里的 legality 规则。
- **`mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp`** — 从 `FuncOpConversion`（:520）读到 `convertFuncOpToLLVMFuncOp`，理解 ABI 与签名转换。
- **`mlir/lib/Conversion/MemRefToLLVM/MemRefToLLVM.cpp`** — 看 `populateFinalizeMemRefToLLVMConversionPatterns`（:2085）如何把 memref 展开成 descriptor struct。
- **`mlir/docs/Dialects/LLVM.md`** — LLVM dialect 的类型与 op 约定；注意它明确说「不是 LLVM IR」。
- **LLVM 官方 `DataLayout` 文档**（https://llvm.org/docs/LangRef.html#data-layout）— 读 "Data Layout" 一节；本章的 stride/对齐常量最终都由它决定。

→ 下一章：[Ch 24 — 从 MLIR 到可执行：translate、ExecutionEngine、C API](./24-execution-and-c-api.md)
