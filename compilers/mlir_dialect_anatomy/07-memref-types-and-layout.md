# Ch 07 memref 类型、strided layout 与 memory space

> **目标**：把 `memref` 当成“内存层”来读。学完本章，你能拆开 `memref` 类型的 shape / element / layout / memory space 四个字段；能解释 `strided` 与 `affine_map` 布局的区别；能看懂 `memref.extract_strided_metadata` 的六个返回值；能预测 `finalize-memref-to-llvm` 把 memref 变成一个什么样的 descriptor struct。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

`tensor` 只知道 shape；`memref` 还必须知道“数据在哪、怎么排、属于哪个内存空间”。这三件事不是注释，是类型的一部分：

```mlir
memref<4x8xf32, strided<[8, 1], offset: 0>, 3>
```

如果你把 `memref` 当成“一个数组”，就会在下面这些地方卡住：

- `memref.subview` 的 offset/size/stride 组合过不了 verifier；
- `memref.cast` 的 layout 兼容性说不清；
- bufferization 后函数签名变成 `memref<4xf32, strided<[?], offset: ?>>`，不知道为什么；
- `finalize-memref-to-llvm` 输出一个六字段的 struct，看不懂每个字段是什么。

一句话：**`memref` 是“带布局的地址”，不是“带 shape 的指针”。**

## 先建立直觉：memref 是一个 descriptor，不是裸指针

在 LLVM 层，一个 `memref<4x8xf32>` 通常被 lower 成一个 descriptor：

```text
struct {
  ptr allocatedPtr;   // 原始分配指针
  ptr alignedPtr;     // 对齐后的数据指针
  i64 offset;         // 起始偏移（以元素为单位）
  i64 sizes[2];       // 每一维的大小
  i64 strides[2];     // 每一维的步长
}
```

本机实测：把 `memref.load` 降到 LLVM，会看到这个 struct 的构造：

```text
%0 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
%1 = llvm.insertvalue %arg0, %0[0] : ...
%2 = llvm.insertvalue %arg1, %1[1] : ...
%3 = llvm.insertvalue %arg2, %2[2] : ...
...
%8 = llvm.extractvalue %7[1] : ...
%9 = llvm.mlir.constant(8 : i64) : i64
%10 = llvm.mul %arg7, %9 overflow<nsw, nuw> : i64
%11 = llvm.add %10, %arg8 overflow<nsw, nuw> : i64
%12 = llvm.getelementptr inbounds|nuw %8[%11] : (!llvm.ptr, i64) -> !llvm.ptr, f32
%13 = llvm.load %12 : !llvm.ptr -> f32
```

也就是说：`memref.load %m[%i, %j]` 的地址计算是 `alignedPtr + (i * stride0 + j * stride1 + offset)`。这就是为什么 `strided` 布局要显式存 offset 和 strides。

## `memref` 类型：四个字段

| 字段 | 语法 | 例子 | 作用 |
|---|---|---|---|
| shape | `4x8` | `4x8` | 每维大小；`?` 表示动态 |
| element type | `f32` | `f32` | 元素类型 |
| layout | `strided<[8, 1], offset: 0>` 或 `affine_map<...>` | 见下 | 地址计算 |
| memory space | `3` 或 `#gpu.address_space<workgroup>` | 见下 | 内存归属 |

### layout 的三种形态

1. **identity（省略）**：`memref<4x8xf32>` 等价于 row-major 连续布局，strides = `[8, 1]`，offset = 0。
2. **strided**：`memref<4x8xf32, strided<[8, 1], offset: 0>>`。显式 offset + strides；可以动态：`strided<[?, 1], offset: ?>`。
3. **affine map**：`memref<4x8xf32, affine_map<(d0, d1) -> (d0 * 8 + d1)>>`。更通用，但很多 pass 会先把它规范化成 strided。

本机实测：`offset: 0` 在打印时被省略：

```text
memref<4x8xf32, strided<[8, 1]>, 3>
```

这不是 offset 丢了，而是 canonical print。

### memory space

memory space 可以是整数或属性：

```mlir
memref<4x8xf32, 3>                                      // 整数 3
memref<4x8xf32, #gpu.address_space<workgroup>>          // GPU workgroup
memref<4x8xf32, #gpu.address_space<global>>             // GPU global
```

它决定 lowering 到哪个地址空间：

- CPU：通常是 0（默认）。
- GPU：`global`、`shared`/`workgroup`、`private`。
- 自定义 target：可以用 `#dialect<...>` 属性。

`memref.memory_space_cast`（`MemRefOps.td:1377`）在 memory space 之间转换；它不是免费的重解释，可能涉及地址转换。

## `memref` 的 op 族

| op | ODS 行号 | 语义 |
|---|---|---|
| `memref.alloc` | 227 | 堆分配；有 alignment 参数 |
| `memref.alloca` | 377 | 栈分配；作用域结束自动释放 |
| `memref.dealloc` | 613 | 释放 `alloc` 的内存 |
| `memref.load` | 1264 | 读一个元素 |
| `memref.store` | 2064 | 写一个元素 |
| `memref.dim` | 640 | 查询某一维大小 |
| `memref.rank` | 1717 | 查询 rank |
| `memref.copy` | 580 | 拷贝两个 memref |
| `memref.extract_strided_metadata` | 1000 | 拆出 base/offset/sizes/strides |
| `memref.reinterpret_cast` | 1505 | 用显式 offset/sizes/strides 重解释 |
| `memref.reshape` | 1741 | 用 shape tensor 改 shape |
| `memref.collapse_shape` | 1957 | 合并相邻维 |
| `memref.expand_shape` | 1832 | 拆开一维 |
| `memref.transpose` | 2434 | 转置 view |
| `memref.view` | 2471 | 从字节 buffer 构造 memref |
| `memref.memory_space_cast` | 1377 | 改 memory space |
| `memref.prefetch` | 1452 | 预取 |
| `memref.atomic_rmw` | 2552 | 原子读改写 |

`memref.alloc` 和 `memref.alloca` 的区别：

- `alloc` 是堆；生命周期由 `dealloc` 管理。
- `alloca` 是栈；作用域结束自动释放，不能 `dealloc`。
- 两者都可以带 `alignment`；`alloc` 还会带 `alignment` 属性。

## `memref.extract_strided_metadata`：拆 descriptor

```mlir
%base, %offset, %s0, %s1, %st0, %st1 = memref.extract_strided_metadata %m
    : memref<4x8xf32, strided<[8, 1], offset: 0>>
      -> memref<f32>, index, index, index, index, index
```

六个返回值：

1. `%base`：一个 `memref<f32>`，指向原始分配（rank 0 的 view）。
2. `%offset`：起始偏移。
3. `%s0`、`%s1`：每一维的大小。
4. `%st0`、`%st1`：每一维的 stride。

本机实测的输出：

```text
%base_buffer, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %arg0
    : memref<4x8xf32, strided<[8, 1]>> -> memref<f32>, index, index, index, index, index
return %base_buffer, %offset, %sizes#0, %sizes#1, %strides#0, %strides#1 : ...
```

这个 op 是 `InferStridedMetadataInterface` 的消费者：任何实现这个接口的 op（`subview`、`cast`、`reinterpret_cast`、`view`）都可以被问“你的 base/offset/sizes/strides 是什么”。这是 bufferization 和 lowering 做地址分析的基础。

## `memref.reinterpret_cast`：显式重解释

```mlir
%0 = memref.reinterpret_cast %m to offset: [%o], sizes: [4, 8], strides: [8, 1]
     : memref<4x8xf32> to memref<4x8xf32, strided<[8, 1], offset: ?>>
```

- 它不复制数据，只改 descriptor 的 offset/sizes/strides。
- 没有 verifier 能证明新布局一定在原始 buffer 内；越界是 UB。
- 常见于 `memref.view`、`memref.transpose`、手动 buffer 重解释。

## lowering：memref → LLVM

`finalize-memref-to-llvm` 把 memref 类型变成 descriptor struct，把 op 变成字段操作：

| memref | LLVM |
|---|---|
| `memref<4x8xf32>` | `!llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>` |
| `memref.load` | `llvm.extractvalue` + `llvm.mul/add` + `llvm.getelementptr` + `llvm.load` |
| `memref.store` | 同上 + `llvm.store` |
| `memref.dim` | `llvm.extractvalue`（静态维可能是常量） |
| `memref.extract_strided_metadata` | 多个 `llvm.extractvalue` |
| `memref.alloc` | `llvm.call @malloc` 或 `llvm.alloca`（取决于选项） |

本机实测的完整命令：

```bash
"$MLIR/mlir-opt" --convert-func-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --reconcile-unrealized-casts load.mlir
```

输出里能看到：

- 函数参数从 `memref<4x8xf32>` 变成 9 个标量参数（两个 ptr + offset + 2 sizes + 2 strides，加上两个索引）。
- `memref.load` 变成 `llvm.getelementptr` + `llvm.load`。
- 地址计算用 `llvm.mul`/`llvm.add`，带 `overflow<nsw, nuw>`。

## 踩雷集锦

1. **把 identity 当唯一布局**：`memref<4x8xf32>` 和 `memref<4x8xf32, strided<[1, 4]>>` 是不同类型。
2. **忘记 memory space 是类型的一部分**：`memref<4x8xf32>` 和 `memref<4x8xf32, 3>` 不能直接混用。
3. **把 `memref` 当 `tensor`**：memref 有地址、有布局、有生命周期；tensor 没有。
4. **`alloc` 后忘记 `dealloc`**：堆内存泄漏；`alloca` 不需要 dealloc。
5. **对 `alloca` 调 `dealloc`**：非法；`alloca` 是栈分配。
6. **`reinterpret_cast` 越界**：它不检查 buffer 大小；越界是 UB。
7. **`extract_strided_metadata` 的返回值顺序记错**：base、offset、sizes、strides；不是 base、sizes、strides、offset。
8. **把 `offset: 0` 的省略当类型变化**：打印省略不改变类型。
9. **unranked memref 直接 load**：`memref<*xf32>` 没有静态 rank，不能直接 `memref.load`；要先 cast 成 ranked。

## 动手练习

1. **拆类型**：把 `memref<4x8xf32, strided<[8, 1], offset: 0>, 3>` 拆成四个字段。
2. **布局对比**：写 `memref<4x8xf32>`、`memref<4x8xf32, strided<[8, 1]>>`、`memref<4x8xf32, affine_map<(d0, d1) -> (d0 * 8 + d1)>>`，用 `mlir-opt` 看它们是否都 parse，打印是否一致。
3. **metadata**：跑本章的 `meta.mlir`，确认六个返回值的顺序。
4. **LLVM lowering**：跑本章的 `load.mlir`，用 `--convert-func-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm --reconcile-unrealized-casts`，指出 descriptor struct 的每个字段。
5. **memory space**：写一个带 `#gpu.address_space<workgroup>` 的 memref，看是否能 parse；再试 `memref.memory_space_cast`。
6. **alloc vs alloca**：各写一个，跑 `mlir-opt`；对 `alloca` 加 `dealloc`，看 verifier 是否报错。

## 本章重点整理

- **`memref` 是带布局的地址**：shape + element + layout + memory space。
- **layout 是类型的一部分**：identity、strided、affine map 不能随便互换。
- **descriptor 六字段**：allocatedPtr、alignedPtr、offset、sizes、strides。
- **`extract_strided_metadata` 是地址分析的入口**：base、offset、sizes、strides。
- **memory space 决定 lowering 的地址空间**：CPU 默认 0；GPU 有 global/workgroup/private。

## 自我检核

- [ ] 能拆开一个 `memref` 类型的四个字段
- [ ] 能解释 identity / strided / affine map 三种 layout
- [ ] 能说出 `memref.alloc` 和 `memref.alloca` 的区别
- [ ] 能说出 descriptor struct 的六个字段
- [ ] 能读懂 `extract_strided_metadata` 的返回值顺序
- [ ] 能解释 memory space 在 GPU 上的作用
- [ ] 知道 `reinterpret_cast` 不检查越界

## 延伸阅读

- **[MLIR 官方文档：MemRef Dialect](https://mlir.llvm.org/docs/Dialects/MemRef/)**
  - **读哪里**：Types、`alloc`/`alloca`/`load`/`store`、`extract_strided_metadata`。
  - **和本章的关联**：本章的类型/op 表就是这份文档的源码版。

- **[MLIR 源码：`BuiltinTypes.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/IR/BuiltinTypes.td)**
  - **读哪里**：`Builtin_MemRef:757`、`Builtin_UnrankedMemRef:1381`。
  - **学什么**：MemRefType 的参数、layout 约束、memory space。

- **[MLIR 源码：`MemRefOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/MemRef/IR/MemRefOps.td)**
  - **读哪里**：`MemRef_AllocOp:227`、`LoadOp:1264`、`StoreOp:2064`、`ExtractStridedMetadataOp:1000`、`ReinterpretCastOp:1505`。
  - **学什么**：op 的参数、verifier、assemblyFormat。

- **[MLIR 文档：Bufferization](https://mlir.llvm.org/docs/Bufferization/)**
  - **读哪里**：memref 作为 buffer 的表示、layout 的选择。
  - **和本章的关联**：解释 bufferization 后为什么函数签名变成 strided memref。

- **[MLIR 源码：`MemRefToLLVM`](https://github.com/llvm/llvm-project/tree/main/mlir/lib/Conversion/MemRefToLLVM)**
  - **读哪里**：`MemRefToLLVM.cpp` 的 descriptor 构造、load/store 地址计算。
  - **学什么**：本章的 LLVM 输出是怎么生成的。

---

`memref` 的类型和布局立住了。下一章拆 view 族：`subview`、`cast`、`reinterpret_cast`、`reshape`、`transpose`，以及它们的 verifier 为什么最难写。

→ [Ch 08 memref view 族：subview/cast/reinterpret/reshape](./08-memref-view-family.md)
