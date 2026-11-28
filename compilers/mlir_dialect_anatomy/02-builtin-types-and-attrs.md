# Ch 02 builtin：类型与属性的宪法

> **目标**：把 `builtin` 当成 MLIR 的“类型与属性宪法”来读。学完本章，你能拆开 `tensor`/`memref`/`vector` 类型的每个字段，解释 `affine_map`/`dense`/`sparse`/`strided` 属性的语义，知道 `module` 和 `unrealized_conversion_cast` 为什么特殊；也能判断一个类型/属性组合为什么过不了 verifier。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

因为**所有方言的类型，最后都落在 `builtin` 的类型上**。你写一个自定义方言，类型是 `!qtx.qtensor<...>`；但它的 shape 用 `tensor` 的规则，它的 layout 用 `memref` 的规则，它的常量用 `dense` 属性。`builtin` 不是“内置工具类”，它是所有方言共享的**类型系统与属性系统**。

三个具体后果：

1. **看不懂 `memref` 类型，就看不懂 bufferization 的 conflict。** `memref<4x8xf32, strided<[8, 1], offset: 0>, 3>` 不是“一个 4×8 的数组”，它是 shape + element type + layout + memory space 四件事。
2. **看不懂 `affine_map`，就看不懂 `linalg` 的 indexing maps。** `linalg.matmul` 的三张 map 就是 `affine_map` 属性；`memref` 的 layout 也是 `affine_map`。
3. **看不懂 `dense`/`sparse`/`dense_resource`，就看不懂常量怎么表示。** 同一个 `tensor<4xf32>` 的常量，可能是 splat、可能是 dense array、可能是外部资源。

一句话：**`builtin` 定义了“什么能被称为类型/属性”，其他方言只是在这个宪法下加条款。**

## 先建立直觉：一个类型是一份带参数的合同

看这个 `memref` 类型：

```mlir
memref<4x8xf32, strided<[8, 1], offset: 0>, 3>
```

它由四段组成：

```text
memref< shape , layout , memory space >
         │        │            │
         │        │            └─ 内存空间：3（比如 GPU shared memory）
         │        └────────────── 布局：第 0 维 stride 8，第 1 维 stride 1，offset 0
         └─────────────────────── 形状：4×8，元素类型 f32
```

把它和 `tensor<4x8xf32>` 对比：

| 字段 | `tensor<4x8xf32>` | `memref<4x8xf32, strided<[8, 1]>, 3>` | `vector<4x8xf32>` |
|---|---|---|---|
| shape | 4×8 | 4×8 | 4×8 |
| element type | f32 | f32 | f32 |
| layout | 无 | `strided<[8, 1]>` | 无 |
| memory space | 无 | 3 | 无 |
| encoding | 可选 | 无 | 无 |
| 是否有地址 | 没有（值语义） | 有 | 没有（SIMD 值） |

**这三者不是同一个“4×8 数组”的三种写法**。`tensor` 只知道 shape；`memref` 还知道“怎么落到内存”；`vector` 只知道“这是一组 SIMD 值”。类型字段决定了哪一层能做什么变换。

## 类型族：`BuiltinTypes.td` 里的宪法条款

`builtin` 的类型定义在 `mlir/include/mlir/IR/BuiltinTypes.td`。下面是最常用的一组，行号以 `7c7a9072f736` 为准：

| 类型 | 语法 | ODS 定义 | 关键字段 | 典型用途 |
|---|---|---|---|---|
| `IntegerType` | `i32`、`si32`、`ui32` | `Builtin_Integer:645` | bitwidth、signedness | 标量整数；`arith` 主要吃 signless |
| `IndexType` | `index` | `Builtin_Index:612` | 无（target-dependent 位宽） | 循环下标、shape、GEP 索引 |
| `FloatType` | `f16`、`bf16`、`f32`、`f64`、`f80`、`f128`、FP8 族 | `Builtin_Float16:496` 等 | bitwidth、语义 | 浮点计算 |
| `ComplexType` | `complex<f32>` | `Builtin_Complex:50` | element type | 复数 |
| `VectorType` | `vector<4x8xf32>`、`vector<[4]xf32>` | `Builtin_Vector:1517` | shape、element type、scalable dims | SIMD |
| `RankedTensorType` | `tensor<4x8xf32>` | `Builtin_RankedTensor:1170` | shape、element type、encoding | 值语义张量 |
| `UnrankedTensorType` | `tensor<*xf32>` | `Builtin_UnrankedTensor:1460` | element type | 未知 rank 的边界 |
| `MemRefType` | `memref<4x8xf32, ...>` | `Builtin_MemRef:757` | shape、element type、layout、memory space | 内存语义 |
| `UnrankedMemRefType` | `memref<*xf32>` | `Builtin_UnrankedMemRef:1381` | element type、memory space | 未知 rank 的边界 |
| `FunctionType` | `(i32, i32) -> i32` | `Builtin_Function:605` | inputs、results | 函数签名 |
| `TupleType` | `tuple<i32, f32>` | `Builtin_Tuple:1314` | 元素类型列表 | 多返回值 |
| `NoneType` | `none` | `Builtin_None:1100` | 无 | “无值” |
| `OpaqueType` | `!foo` | `Builtin_Opaque:1130` | dialect、data | 方言自定义类型的占位 |

### `IntegerType` 的 signedness：为什么 `i32` 不是“有符号整数”

MLIR 的整数类型有三种 signedness：

- `i32`：**signless**，没有符号语义。
- `si32`：signed。
- `ui32`：unsigned。

`arith` 的大多数整数 op 要求 **signless** 类型（`SignlessFixedWidthIntegerLike`，`ArithOps.td:159`）。符号语义由 op 决定：

- `arith.divsi`：按有符号解释。
- `arith.divui`：按无符号解释。
- `arith.cmpi slt`：有符号比较。
- `arith.cmpi ult`：无符号比较。

所以“`i32` 是有符号还是无符号”这个问题本身就不对：**`i32` 没有符号，解释权在 op**。

### `index`：不是 `i64`

`index` 是 target-dependent 的整数类型，专门表示“下标/尺寸”。它的位宽由数据布局决定（常见是 64 位，但不保证）。所以：

- 不能把 `index` 当 `i64` 直接做 `arith.addi`（类型不匹配）。
- 要用 `arith.index_cast` / `arith.index_castui` 在 `index` 和整数之间转换。
- `memref` 的 shape、`tensor.dim`、`scf.for` 的边界都用 `index`。

### `memref` 的 layout：`strided` 与 `affine_map`

`memref` 的 layout 有两种写法：

```mlir
// 1. strided layout：显式 offset + strides
memref<4x8xf32, strided<[8, 1], offset: 0>>

// 2. affine map layout：用 affine_map 描述地址
memref<4x8xf32, affine_map<(d0, d1) -> (d0 * 8 + d1)>>
```

`strided<[8, 1]>` 是 `affine_map<(d0, d1) -> (d0 * 8 + d1)>` 的特例。为什么需要两种？

- `strided` 更适合 bufferization 和 alias 分析：offset/stride 是显式字段，容易比较和重写。
- `affine_map` 更通用：可以表达非仿射的复杂布局（但 verifier 会限制）。

本机实测：`offset: 0` 在打印时会被省略：

```bash
cat > /tmp/types.mlir <<'MLIR'
func.func @types(%a: memref<4x8xf32, strided<[8, 1], offset: 0>, 3>) {
  return
}
MLIR
"$MLIR/mlir-opt" /tmp/types.mlir
```

```text
module {
  func.func @types(%arg0: memref<4x8xf32, strided<[8, 1]>, 3>) {
    return
  }
}
```

这不是“offset 丢了”，而是 canonical print：offset 0 是默认值，省略不改变类型。

### `tensor` 的 encoding：不是装饰

`tensor` 类型可以带 encoding：

```mlir
tensor<4x8xf32, #sparse_tensor.encoding<{ dimLevelType = ["dense", "compressed"] }>>
```

encoding 是属性，不是注释。它会影响：

- `sparse_tensor` 的 codegen：哪些维 dense、哪些 compressed。
- bufferization：带 encoding 的 tensor 不能直接 bufferize 成普通 `memref`，需要先转换。
- tiling/vectorization：encoding 可能改变 layout 假设。

所以看到 `tensor<... , #encoding>`，先问“这个 encoding 是谁定义的、谁消费”。

## 属性族：`BuiltinAttributes.td` 里的另一批宪法条款

属性是 op 的“常量参数”。`builtin` 提供了一组基础设施属性：

| 属性 | 语法 | ODS 定义 | 语义 | 典型用途 |
|---|---|---|---|---|
| `AffineMapAttr` | `affine_map<(d0, d1) -> (d0, d1)>` | `Builtin_AffineMapAttr:40` | 仿射映射 | `linalg` indexing maps、`memref` layout |
| `IntegerSetAttr` | `affine_set<(d0) : (d0 >= 0)>` | `Builtin_IntegerSetAttr:795` | 仿射约束集 | `affine.if` 条件 |
| `DenseElementsAttr` | `dense<0.0>`、`dense<[1.0, 2.0]>` | `Builtin_DenseTypedElementsAttr:241` | 密集元素常量（含 splat） | 权重、常量张量 |
| `DenseResourceElementsAttr` | `dense_resource<...>` | `Builtin_DenseResourceElementsAttr:468` | 外部资源常量 | 大权重、blob |
| `SparseElementsAttr` | `sparse<...>` | `Builtin_SparseElementsAttr:874` | 稀疏常量 | 稀疏矩阵 |
| `DictionaryAttr` | `{foo = 1, bar = "x"}` | `Builtin_DictionaryAttr:535` | 有序字典 | op 属性、metadata |
| `ArrayAttr` | `[1, 2, 3]` | `Builtin_ArrayAttr:86` | 数组 | 列表参数 |
| `StringAttr` | `"foo"` | `Builtin_StringAttr:1088` | 字符串 | 符号名、消息 |
| `UnitAttr` | `unit` | `Builtin_UnitAttr:1269` | 单位属性（存在即 true） | 布尔 flag |
| `TypeAttr` | `type<i32>` | `Builtin_TypeAttr:1236` | 类型作为属性 | 类型参数 |
| `FlatSymbolRefAttr` | `@foo` | `BuiltinAttributes.td` | 符号引用 | 函数/全局引用 |
| `StridedLayoutAttr` | `strided<[8, 1], offset: 0>` | `StridedLayoutAttr:1030` | strided 布局 | `memref` layout |

### `dense` 的两种形态：splat 与 array

```mlir
%0 = arith.constant dense<0.0> : tensor<4xf32>          // splat：所有元素都是 0.0
%1 = arith.constant dense<[0.0, 1.0, 2.0, 3.0]> : tensor<4xf32>  // 显式数组
```

`splat` 不是“一个元素”，它是“整个 tensor 都是这个值”的紧凑表示。为什么要区分？

- `dense<0.0>` 的存储是 O(1)，`dense<[...]>` 是 O(N)。
- 一些 pass 对 splat 有特殊优化（比如把 `tensor.empty` + `linalg.fill` 折叠成 splat 常量）。
- 打印时，splat 会显示成 `dense<0.000000e+00>`，这是 `FloatAttr` 的默认格式，不是错误。

本机实测：

```bash
"$MLIR/mlir-opt" /tmp/dense.mlir --mlir-print-op-generic
```

```text
%0 = "arith.constant"() <{value = dense<0.000000e+00> : tensor<4xf32>}> : () -> tensor<4xf32>
```

### `DictionaryAttr` 是有序的

`DictionaryAttr` 按名字排序，不是按插入顺序。这意味着：

- 两个 `DictionaryAttr` 只要键值相同，就是同一个属性（uniquing）。
- 打印顺序是稳定的，方便 diff。
- 不要依赖“我插入的顺序”。

## 两个特殊 op：`module` 与 `unrealized_conversion_cast`

### `builtin.module`

`module` 是 MLIR 的顶层容器，定义在 `BuiltinOps.td:33`。它有几个特殊之处：

- 它是一个 `SymbolTable`：里面的 `func.func`、`gpu.module`、`memref.global` 都有符号名。
- 它可以嵌套：`module { module { ... } }`。
- 它承载 module 级属性：`module attributes {llvm.data_layout = "..."} { ... }`。
- 它没有 result，是 `IsolatedFromAbove` 的：内部符号不能直接引用外部（除非通过符号）。

```mlir
module attributes {llvm.data_layout = "e-m:e-p270:32:32"} {
  func.func @f() { return }
}
```

### `builtin.unrealized_conversion_cast`

定义在 `BuiltinOps.td:111`。它不是“真正的 cast”，而是 dialect conversion 期间的**临时桥**：

```mlir
func.func @cast(%arg: tensor<4xf32>) -> memref<4xf32> {
  %0 = builtin.unrealized_conversion_cast %arg : tensor<4xf32> to memref<4xf32>
  return %0 : memref<4xf32>
}
```

它的语义是：“我知道这两个类型在源/目标 dialect 之间可以对应，但转换还没完成，先放一个占位符”。规则：

- 它可以在 conversion 过程中存在。
- conversion 结束时，所有 `unrealized_conversion_cast` 必须被消掉；否则说明有 op 没降干净。
- 它不能被 `mlir-translate` 翻译成 LLVM IR。

本机实测：

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/unrealized.mlir
```

```text
error: cannot be converted to LLVM IR: missing `LLVMTranslationDialectInterface` registration for dialect for op: func.func
```

这个错误的表面原因是 `func.func` 没降；深层原因是：**`mlir-translate` 只认 `llvm` 方言**，而 `unrealized_conversion_cast` 本身也不是合法出口。

## 为什么 `builtin` 是“宪法”，不是“工具箱”

三条理由：

1. **所有类型都基于 `builtin` 的 storage。** 自定义类型 `!qtx.qtensor<...>` 的 shape 参数通常还是 `builtin` 的 `TensorType` 或 `ArrayRef<int64_t>`；它的属性参数还是 `IntegerAttr`/`FloatAttr`/`DenseElementsAttr`。
2. **`builtin` 永远注册。** 你不需要 `load-dialect` 就能用 `tensor`/`memref`/`vector`；它们是 MLIR 的“公共基础设施”。
3. **改 `builtin` 是全局变更。** 改 `memref` 的 layout 语义，会影响 bufferization、vectorization、GPU lowering、LLVM translation。所以 `builtin` 的设计非常保守：能不加字段就不加，能用属性表达就不改类型。

理解了这一点，你就不会问“为什么 `tensor` 不直接带 layout”——因为 layout 是内存层的事，值语义层不该知道。

## 踩雷集锦

1. **把 `i32` 当有符号整数**：`i32` 是 signless；符号由 `divsi`/`divui`/`cmpi slt`/`cmpi ult` 决定。
2. **把 `memref` 当 `tensor`**：`memref<4x8xf32>` 和 `memref<4x8xf32, strided<[1, 4]>>` 是不同类型；layout 是类型的一部分。
3. **把 `index` 当 `i64`**：`index` 的位宽 target-dependent；跨类型要 `arith.index_cast`。
4. **把 `tensor` 的 encoding 当装饰**：encoding 会影响 sparse codegen、bufferization、layout 假设。
5. **把 `dense<0.0>` 当一个元素**：它是 splat，表示整个 tensor 都是 0.0。
6. **把 `unrealized_conversion_cast` 当合法 cast**：它只是 conversion 期间的占位符，结束前必须消掉。
7. **依赖 `DictionaryAttr` 的插入顺序**：它按名字排序，不按插入顺序。
8. **忘了 `offset: 0` 会被省略**：打印省略不等于类型丢了 offset；用 `--mlir-print-op-generic` 看完整属性。

## 动手练习

1. **拆类型**：把 `memref<4x8xf32, strided<[8, 1], offset: 0>, 3>` 拆成 shape/element/layout/memory space 四个字段。再写一个 `memref<4x8xf32>`，解释两者为什么不是同一个类型。
2. **看打印规范化**：把上面的 `memref` 跑一遍 `mlir-opt`，确认 `offset: 0` 被省略。再用 `--mlir-print-op-generic` 看它是否还在。
3. **splat vs array**：写 `dense<0.0>` 和 `dense<[0.0, 1.0, 2.0, 3.0]>` 两个 `arith.constant`，用 `--mlir-print-op-generic` 对比属性表示。
4. **弄坏 `unrealized_conversion_cast`**：把本章的 `unrealized.mlir` 跑 `mlir-opt`（能过），再跑 `mlir-translate`（会失败）。解释为什么。
5. **找宪法条款**：在 `BuiltinTypes.td` 里找到 `Builtin_RankedTensor`、`Builtin_MemRef`、`Builtin_Vector`，列出它们各自的参数（shape、element type、layout、memory space、encoding）。
6. **符号表**：写一个 `module`，里面两个 `func.func`，其中一个调用另一个。观察 `func.call` 怎么引用符号。

## 本章重点整理

- **`builtin` 是类型/属性宪法**：所有方言共享它的类型系统和属性基础设施。
- **类型是带参数的合同**：`tensor` = shape + element + encoding；`memref` = shape + element + layout + memory space；`vector` = shape + element。
- **`i32` 是 signless**：符号语义由 `arith` op 决定；`index` 不是 `i64`。
- **`dense` 有 splat 和 array 两种形态**；`DictionaryAttr` 按名字排序。
- **`module` 是符号表容器**；`unrealized_conversion_cast` 是 conversion 期间的临时桥，不是合法出口。

## 自我检核

- [ ] 能拆开 `memref<4x8xf32, strided<[8, 1], offset: 0>, 3>` 的四个字段
- [ ] 能解释 `tensor` / `memref` / `vector` 的类型字段差异
- [ ] 能解释 `i32` 为什么是 signless，`arith.divsi` 和 `arith.divui` 有什么区别
- [ ] 能解释 `index` 为什么不能直接当 `i64`
- [ ] 能说出 `dense<0.0>` 和 `dense<[...]>` 的区别
- [ ] 能解释 `unrealized_conversion_cast` 什么时候合法、什么时候必须消掉
- [ ] 知道 `module` 是符号表，不是普通 op

## 延伸阅读

- **[MLIR 官方文档：Builtin Dialect](https://mlir.llvm.org/docs/Dialects/Builtin/)**
  - **读哪里**：Types、Attributes 两节；先把 `tensor`/`memref`/`vector` 的语法过一遍。
  - **和本章的关联**：本章的“类型字段表”就是这份文档的源码版。

- **[MLIR 源码：`BuiltinTypes.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/BuiltinTypes.td)**
  - **读哪里**：`Builtin_Integer`、`Builtin_Index`、`Builtin_MemRef`、`Builtin_RankedTensor`、`Builtin_Vector`。
  - **学什么**：每个类型的参数、verifier、打印格式。

- **[MLIR 源码：`BuiltinAttributes.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/BuiltinAttributes.td)**
  - **读哪里**：`AffineMapAttr`、`DenseTypedElementsAttr`、`DictionaryAttr`、`StridedLayoutAttr`。
  - **学什么**：属性的 storage、uniquing、打印格式。

- **[MLIR 源码：`BuiltinOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/BuiltinOps.td)**
  - **读哪里**：`ModuleOp`、`UnrealizedConversionCastOp`。
  - **学什么**：为什么 `module` 是 `IsolatedFromAbove`，为什么 `unrealized_conversion_cast` 存在。

- **[MLIR 文档：Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/)**
  - **读哪里**：`unrealized_conversion_cast` 的 materialization 一节。
  - **和本章的关联**：解释这个 op 为什么是“临时桥”，以及 conversion 怎么消掉它。

---

类型宪法读完了。下一章进入标量世界：`arith` 的 signless 整数、`index`、overflow flags、fastmath 和 cast 族。这些看起来最简单，但 verifier 和 lowering 的坑最多。

→ [Ch 03 arith：标量语义与 index/signless/overflow](./03-arith-scalar-semantics.md)
