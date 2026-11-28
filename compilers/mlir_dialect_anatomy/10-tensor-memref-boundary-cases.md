# Ch 10 tensor↔memref 边界案例

> **目标**：把前面几章的契约放到真实边界上检验。学完本章，你能处理函数边界、layout conflict、alias/escape、`unrealized_conversion_cast`、动态 shape 五类边界；能看懂从 tensor 到 LLVM descriptor 的完整 lowering；能判断一个边界问题是“类型问题”还是“生命周期问题”。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

前面几章单独看每个 op 都合法；一到边界就出问题：

- `tensor<4xf32>` 参数 bufferize 后变成 `memref<4xf32, strided<[?], offset: ?>>`，函数内部却按 identity 用；
- 返回一个 `memref.alloc`，调用者拿到的是一个“会泄漏的指针”；
- `memref.alloca` 被返回，栈帧已经销毁；
- 部分 conversion 留下 `unrealized_conversion_cast`，`mlir-translate` 直接拒绝；
- 动态 shape 的 `tensor<?x?xf32>` 变成 memref 后，sizes/strides 都是 `?`，地址计算需要运行时值。

一句话：**边界不是“类型转换”，是“契约交接”。**

## 边界 1：函数参数/返回值

先看一个纯 tensor 函数：

```mlir
func.func @add(%A: tensor<4xf32>, %B: tensor<4xf32>) -> tensor<4xf32> {
  %init = tensor.empty() : tensor<4xf32>
  %0 = linalg.generic {indexing_maps = [...], iterator_types = ["parallel"]}
       ins(%A, %B : tensor<4xf32>, tensor<4xf32>)
       outs(%init : tensor<4xf32>) { ... } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
```

跑 `-one-shot-bufferize="bufferize-function-boundaries"` 后：

```text
func.func @add(%arg0: memref<4xf32, strided<[?], offset: ?>>,
               %arg1: memref<4xf32, strided<[?], offset: ?>>) -> memref<4xf32> {
  %alloc = memref.alloc() alignment = 64 : memref<4xf32>
  ...
  return %alloc : memref<4xf32>
}
```

三个边界决定：

1. **参数是 strided**：调用者可能传任意 layout；bufferization 不能假设 identity。
2. **返回值是 identity**：`%alloc` 是新分配的 identity memref；函数签名允许更动态的类型，所以可能插 `memref.cast`。
3. **函数内部要 cast**：如果 `linalg` op 需要 identity，bufferization 会对参数做 `memref.cast`。

### 为什么参数不直接用 identity

因为 `func.func` 是一个公共边界：调用者可能把 `memref<4xf32, strided<[8], offset: 3>>` 的 view 传进来。如果签名写 identity，调用者就必须先复制成 identity；这会破坏“零拷贝”的意图。所以边界选**最保守**的 strided layout，函数内部再按需 cast。

## 边界 2：layout conflict

`memref.cast` 只能做兼容性转换。下面两个方向不对称：

```mlir
// 合法：identity → 更动态的 strided
%0 = memref.cast %m : memref<4x4xf32> to memref<4x4xf32, strided<[?, ?], offset: ?>>

// 非法：具体 strided → identity（除非你能证明 offset/stride 匹配）
%1 = memref.cast %n : memref<4x4xf32, strided<[8, 1], offset: 9>> to memref<4x4xf32>
// error: ... are cast incompatible
```

规则：**目标可以比源更动态，但不能比源更具体。** 这就是为什么 bufferization 的函数边界选 `strided<[?], offset: ?>`：它是最动态的合法目标。

## 边界 3：alias 与 escape

### 返回 `memref.alloc`

```mlir
func.func @make() -> memref<4xf32> {
  %0 = memref.alloc() : memref<4xf32>
  return %0 : memref<4xf32>
}
```

这是合法的，但**所有权转移给调用者**：调用者必须负责 `dealloc`。如果调用者不 dealloc，就是泄漏。MLIR 的类型系统不表达所有权；这是运行时约定。

### 返回 `memref.alloca`

```mlir
func.func @bad() -> memref<4xf32> {
  %0 = memref.alloca() : memref<4xf32>
  return %0 : memref<4xf32>
}
```

这是**悬垂指针**：`alloca` 的内存在函数返回时销毁。verifier 不一定拦你，但运行时是 UB。`memref.alloca` 只能用于函数内部，不能逃逸。

### alias 的边界

如果两个 memref 指向同一块内存（比如 `subview`），写一个会影响另一个。bufferization 的 alias 分析就是为了避免这种冲突；但手写 memref IR 时，你要自己保证不违反别名假设。

## 边界 4：`unrealized_conversion_cast`

部分 conversion 会留下：

```mlir
%0 = builtin.unrealized_conversion_cast %arg : tensor<4xf32> to memref<4xf32>
```

它是“临时桥”，不是合法出口：

- 在 conversion 过程中可以存在。
- conversion 结束前必须消掉（`--reconcile-unrealized-casts`）。
- `mlir-translate` 不认它。

如果你在 pipeline 末尾看到它，说明有 op 没降干净，或者两个 conversion 的 type converter 不一致。

## 边界 5：动态 shape

```mlir
func.func @dyn(%t: tensor<?x?xf32>, %n: index, %m: index) -> tensor<?x?xf32> {
  %0 = tensor.empty(%n, %m) : tensor<?x?xf32>
  ...
}
```

bufferize 后：

```text
func.func @dyn(%arg0: memref<?x?xf32, strided<[?, ?], offset: ?>>,
               %arg1: index, %arg2: index) -> memref<?x?xf32, strided<[?, ?], offset: ?>> {
  ...
}
```

- sizes 和 strides 都是 `?`；运行时从 descriptor 读。
- 地址计算需要 `memref.dim` 或 `extract_strided_metadata` 拿运行时值。
- 不能假设 `stride0 = size1`；动态 shape 的 layout 可能不是 row-major。

## 完整链路：tensor → LLVM

把 Ch 04 的 `add` 一路降到底：

```bash
"$MLIR/mlir-opt" \
  --one-shot-bufferize="bufferize-function-boundaries" \
  --convert-linalg-to-loops \
  --convert-scf-to-cf \
  --convert-func-to-llvm \
  --finalize-memref-to-llvm \
  --convert-arith-to-llvm \
  --convert-cf-to-llvm \
  --reconcile-unrealized-casts \
  add.mlir
```

本机实测的关键片段：

```text
llvm.func @malloc(i64) -> !llvm.ptr
llvm.func @add(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, %arg3: i64, %arg4: i64,
               %arg5: !llvm.ptr, %arg6: !llvm.ptr, %arg7: i64, %arg8: i64, %arg9: i64)
    -> !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)> {
  ...
  %22 = llvm.call @malloc(%21) : (i64) -> !llvm.ptr
  ...
  %31 = llvm.insertvalue %22, %30[0] : ...
  %32 = llvm.insertvalue %29, %31[1] : ...
  %34 = llvm.insertvalue %33, %32[2] : ...
  %35 = llvm.insertvalue %15, %34[3, 0] : ...
  %36 = llvm.insertvalue %16, %35[4, 0] : ...
  llvm.br ^bb1(%14 : i64)
```

读法：

- 每个 `memref<4xf32>` 参数变成 **5 个标量**：allocated ptr、aligned ptr、offset、size、stride。
- 返回值是一个 **descriptor struct**：`(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)`。
- `memref.alloc` 变成 `llvm.call @malloc` + 对齐计算（`ptrtoint`/`add`/`urem`/`sub`/`inttoptr`）。
- `linalg` 已经被 `convert-linalg-to-loops` 变成 `scf.for`，再变成 `llvm.br`/`llvm.cond_br`。

这条链路就是“从值语义到机器”的全过程：tensor（shape）→ memref（地址）→ LLVM（descriptor + 指针）。

## 踩雷集锦

1. **函数边界假设 identity**：tensor 参数 bufferize 成 `strided<[?], offset: ?>`；不要假设 row-major。
2. **返回 `alloca`**：悬垂指针；`alloca` 不能逃逸。
3. **返回 `alloc` 不 dealloc**：所有权转移给调用者；不释放就是泄漏。
4. **`memref.cast` 从具体到更具体**：只能变动态，不能变具体。
5. **留下 `unrealized_conversion_cast`**：conversion 没完成；`mlir-translate` 会拒绝。
6. **动态 shape 假设 stride**：`stride0 = size1` 只对 row-major 成立；动态 shape 不一定。
7. **alias 写冲突**：两个 view 指向同一块内存；手写 memref IR 要自己保证不冲突。
8. **忘记 `memref.dim` 返回 `index`**：和 `i64` 混用要 `index_cast`。
9. **pipeline 顺序错**：`finalize-memref-to-llvm` 要在 `convert-func-to-llvm` 之后、`reconcile-unrealized-casts` 之前；顺序错会留下未降的 op。

## 动手练习

1. **函数边界**：跑本章的 `add.mlir` bufferize，写出参数/返回值的 memref 类型。
2. **布局 cast**：写 identity→strided 和 strided→identity 两个 `memref.cast`，确认后者报错。
3. **escape**：写一个返回 `memref.alloc` 的函数和一个返回 `memref.alloca` 的函数；解释为什么后者是 UB。
4. **unrealized cast**：构造一个 `unrealized_conversion_cast`，跑 `mlir-translate`，读错误。
5. **动态 shape**：写 `tensor<?x?xf32>` 的函数，bufferize，指出哪些字段变成 `?`。
6. **完整链路**：跑本章的七段 pipeline，指出 `memref.alloc` 变成了什么、参数变成了几个标量。
7. **pipeline 顺序**：把 `finalize-memref-to-llvm` 放到 `convert-func-to-llvm` 之前，看是否报错；解释原因。

## 本章重点整理

- **函数边界是保守布局**：tensor 参数 → `strided<[?], offset: ?>`；内部按需 cast。
- **layout cast 只能变动态**：不能从具体 strided 变 identity。
- **`alloca` 不能逃逸**：返回 `alloca` 是悬垂指针；`alloc` 逃逸则所有权转移。
- **`unrealized_conversion_cast` 是临时桥**：conversion 结束前必须 reconcile。
- **动态 shape 的 descriptor 字段都是 `?`**：运行时读 sizes/strides。
- **完整链路**：tensor → memref → LLVM descriptor；每个 memref 参数变成 5 个标量。

## 自我检核

- [ ] 能写出 tensor 函数 bufferize 后的参数/返回类型
- [ ] 能解释为什么函数边界选 `strided<[?], offset: ?>`
- [ ] 能判断两个 layout 之间的 `cast` 是否合法
- [ ] 能解释 `alloca` 逃逸为什么是 UB
- [ ] 能说出 `unrealized_conversion_cast` 什么时候必须消掉
- [ ] 能说出动态 shape 的 memref descriptor 哪些字段是 `?`
- [ ] 能跑通 tensor→memref→LLVM 的七段 pipeline

## 延伸阅读

- **[MLIR 文档：Bufferization](https://mlir.llvm.org/docs/Bufferization/)**
  - **读哪里**：Function boundaries、`to_tensor`/`to_buffer`、`bufferize-function-boundaries`。
  - **和本章的关联**：解释函数边界为什么选 strided layout。

- **[MLIR 文档：Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)**
  - **读哪里**：`unrealized_conversion_cast`、type converter、materialization。
  - **和本章的关联**：解释边界 4 的临时桥。

- **[MLIR 源码：`MemRefToLLVM`](https://github.com/llvm/llvm-project/tree/main/mlir/lib/Conversion/MemRefToLLVM)**
  - **读哪里**：descriptor struct 的构造、`memref.alloc` 的 malloc 路径。
  - **和本章的关联**：解释完整链路的 LLVM 输出。

- **[MLIR 源码：`OneShotModuleBufferize.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Bufferization/Transforms/OneShotModuleBufferize.cpp)**
  - **读哪里**：函数边界的 buffer 类型选择。
  - **学什么**：为什么参数是 `strided<[?], offset: ?>`。

- **[MLIR 源码：`FuncBufferizableOpInterfaceImpl.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp)**
  - **读哪里**：`func.func`/`func.call` 的 bufferization 实现。
  - **学什么**：调用边界怎么处理。

---

Part 1 结束。下一章进入 Linalg：indexing maps、iterator types、named vs generic，以及 structured op 的三件套。

→ [Ch 11 Linalg 类型系统与 indexing maps](./11-linalg-types-and-maps.md)
