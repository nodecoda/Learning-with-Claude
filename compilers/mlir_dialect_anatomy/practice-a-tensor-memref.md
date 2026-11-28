# 练习 A 写一个可 bufferize 的 tensor op

> **目标**：把 Part 1 的契约落到手上。你要用现有 op 拼出一个 DPS 风格的 tensor 计算，跑通 `one-shot-bufferize`；再故意制造一个 alias 冲突，观察 copy 插入；最后为一个自定义 op 写出 ODS + DPS + `BufferizableOpInterface` 的设计方案。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 前置

- Ch 04：`tensor` 类型、`tensor.empty`、DPS
- Ch 05：`extract_slice`/`insert_slice`
- Ch 09：one-shot bufferize、冲突、copy
- Ch 10：函数边界、layout cast

## 任务 A1：写一个可 bufferize 的 elementwise 计算

给定两个 `tensor<4xf32>`，计算 `out[i] = a[i] + b[i]`，要求：

1. 用 `tensor.empty` 作为 `outs`。
2. 用 `linalg.generic`，显式写 `indexing_maps` 和 `iterator_types`。
3. 函数签名是 `func.func @add(%A: tensor<4xf32>, %B: tensor<4xf32>) -> tensor<4xf32>`。
4. 跑 `one-shot-bufferize="bufferize-function-boundaries"`，确认 `tensor.empty` 变成 `memref.alloc`。

**验收标准**：

- `mlir-opt` 能 parse。
- bufferize 后函数参数是 `memref<4xf32, strided<[?], offset: ?>>`。
- bufferize 后有一个 `memref.alloc`，`linalg.generic` 的 `outs` 是它。

## 任务 A2：制造一个 alias 冲突

写一个函数，把 `%t[1..5]` 写到 `%t[0..4]`：

```mlir
func.func @overlap(%t: tensor<8xf32>) -> tensor<8xf32> {
  %0 = tensor.extract_slice %t[1] [4] [1] : tensor<8xf32> to tensor<4xf32>
  %1 = tensor.insert_slice %0 into %t[0] [4] [1] : tensor<4xf32> into tensor<8xf32>
  return %1 : tensor<8xf32>
}
```

要求：

1. 跑 bufferize，观察 `memref.alloc` + 两次 `memref.copy`。
2. 解释第一次 copy 和第二次 copy 各自在保护什么。
3. 把 `extract_slice` 的 offset 改成 `0`（不重叠），再跑一次，观察 copy 是否减少。

**验收标准**：

- 能指出 `%alloc` 是临时 buffer。
- 能解释“如果不 copy，源 slice 会被目标写坏”。

## 任务 A3：把非 DPS 计算改成 DPS

下面这个函数直接返回 `tensor.extract_slice` 的结果，不是 DPS：

```mlir
func.func @slice(%t: tensor<8x8xf32>) -> tensor<4x4xf32> {
  %0 = tensor.extract_slice %t[0, 0] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
```

要求：

1. 改成“写到一个 `tensor.empty` 目的地”的 DPS 形式（用 `tensor.insert_slice` 或 `linalg.generic`）。
2. 跑 bufferize，比较两种形式的 IR：哪一种会产生 `memref.alloc`？哪一种只是 `memref.subview`？
3. 解释“DPS 不是免费的”：什么时候 DPS 帮你省 copy，什么时候反而多一次分配。

## 任务 A4：设计一个自定义 op（纸面 + 可选实现）

设计 `mytensor.scale`：

```mlir
%0 = mytensor.scale ins(%input : tensor<4xf32>) outs(%init : tensor<4xf32>) {factor = 2.0 : f32}
     -> tensor<4xf32>
```

要求写出：

1. ODS 定义：operands、results、`DestinationStyleOpInterface`、`Pure`、`assemblyFormat`。
2. `BufferizableOpInterface` 的方法：`bufferizesToMemoryRead`、`bufferizesToMemoryWrite`、`getAliasingOpOperands`、`bufferize`。
3. verifier：`ins`/`outs` 的 shape 和 element type 必须一致。
4. 至少一条 lit 测试：正控 + 负控。

**提示**：不需要真的编译；把 ODS 和 C++ 方法签名写出来即可。如果你有 out-of-tree 方言环境，可以实现并跑 `one-shot-bufferize`。

## 分段实现建议

1. **A1**：先写 `tensor.empty` + `linalg.generic`，确认 parse；再加 `one-shot-bufferize`。
2. **A2**：先跑重叠版本，保存输出；再改 offset 0，对比。
3. **A3**：先把 `extract_slice` 改成 `tensor.insert_slice` 到 `tensor.empty`；再跑 bufferize。
4. **A4**：先写 ODS，再写 interface 方法，最后写 verifier/lit。
5. **复盘**：把 A1–A3 的 IR 放在一起，画一张“tensor → memref”的边界图。

## 完整参考解答

<details>
<summary>点击展开 A1 的参考 IR 和命令</summary>

```mlir
func.func @add(%A: tensor<4xf32>, %B: tensor<4xf32>) -> tensor<4xf32> {
  %init = tensor.empty() : tensor<4xf32>
  %0 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
    ins(%A, %B : tensor<4xf32>, tensor<4xf32>)
    outs(%init : tensor<4xf32>) {
  ^bb0(%a: f32, %b: f32, %c: f32):
    %s = arith.addf %a, %b : f32
    linalg.yield %s : f32
  } -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --one-shot-bufferize="bufferize-function-boundaries" add.mlir
```

关键输出：

```text
func.func @add(%arg0: memref<4xf32, strided<[?], offset: ?>>,
               %arg1: memref<4xf32, strided<[?], offset: ?>>) -> memref<4xf32> {
  %alloc = memref.alloc() alignment = 64 : memref<4xf32>
  linalg.generic ... outs(%alloc : memref<4xf32>) { ... }
  return %alloc : memref<4xf32>
}
```

</details>

<details>
<summary>点击展开 A2 的参考输出和解释</summary>

```bash
"$MLIR/mlir-opt" --one-shot-bufferize="bufferize-function-boundaries" overlap.mlir
```

```text
%subview = memref.subview %arg0[1] [4] [1] : ...
%alloc = memref.alloc() alignment = 64 : memref<4xf32>
memref.copy %subview, %alloc : ...
%subview_0 = memref.subview %arg0[0] [4] [1] : ...
memref.copy %alloc, %subview_0 : ...
return %arg0 : ...
```

- 第一次 `memref.copy`：把源 slice `%t[1..5]` 保存到临时 buffer，避免被后面的写覆盖。
- 第二次 `memref.copy`：把临时 buffer 写到目标 slice `%t[0..4]`。
- 如果不插 copy，写 `%t[0]` 会覆盖 `%t[1]`，而 `%t[1]` 还没读，结果错。

把 `extract_slice` 的 offset 改成 `0` 后，源和目标重合，bufferization 可能不再需要临时 buffer（具体取决于分析）。

</details>

<details>
<summary>点击展开 A3 的 DPS 版本</summary>

非 DPS（返回 view）：

```mlir
func.func @slice(%t: tensor<8x8xf32>) -> tensor<4x4xf32> {
  %0 = tensor.extract_slice %t[0, 0] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
```

bufferize 后：

```text
%subview = memref.subview %arg0[0, 0] [4, 4] [1, 1] : ...
return %subview : ...
```

DPS（写到 `tensor.empty`）：

```mlir
func.func @slice_dps(%t: tensor<8x8xf32>) -> tensor<4x4xf32> {
  %init = tensor.empty() : tensor<4x4xf32>
  %0 = tensor.extract_slice %t[0, 0] [4, 4] [1, 1] : tensor<8x8xf32> to tensor<4x4xf32>
  %1 = tensor.insert_slice %0 into %init[0, 0] [4, 4] [1, 1] : tensor<4xf32> into tensor<4x4xf32>
  return %1 : tensor<4x4xf32>
}
```

DPS 版本会多一个 `memref.alloc`（目的地的分配），非 DPS 版本只是 `subview`。结论：**DPS 不是 Always Better**；它适合“必须写目的地”的计算（matmul、conv），不适合“只是取 view”的操作。

</details>

<details>
<summary>点击展开 A4 的 ODS / interface 草图</summary>

```tablegen
def MyTensor_ScaleOp : MyTensor_Op<"scale", [
    Pure,
    DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<BufferizableOpInterface>]> {
  let arguments = (ins AnyRankedTensor:$input,
                       AnyRankedTensor:$init,
                       F32Attr:$factor);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "`ins` `(` $input `:` type($input) `)` "
                       "`outs` `(` $init `:` type($init) `)` "
                       "attr-dict `->` type($result)";
  let hasVerifier = 1;
}
```

C++ interface 草图：

```cpp
bool ScaleOp::bufferizesToMemoryRead(OpOperand &opOperand,
                                     const AnalysisState &state) {
  return opOperand.getOperandNumber() == 0; // input
}

bool ScaleOp::bufferizesToMemoryWrite(OpOperand &opOperand,
                                      const AnalysisState &state) {
  return opOperand.getOperandNumber() == 1; // init
}

AliasingValueList ScaleOp::getAliasingValues(OpOperand &opOperand,
                                             const AnalysisState &state) {
  if (opOperand.getOperandNumber() == 1)
    return {{getResult(), BufferRelation::Equivalent}};
  return {};
}

LogicalResult ScaleOp::bufferize(RewriterBase &rewriter,
                                 const BufferizationOptions &options) {
  // 1. bufferize input/init
  // 2. create memref.scale or linalg.generic on memrefs
  // 3. replace result with the buffer of init
}
```

verifier 草图：

```cpp
LogicalResult ScaleOp::verify() {
  auto inputType = cast<RankedTensorType>(getInput().getType());
  auto initType = cast<RankedTensorType>(getInit().getType());
  if (inputType.getShape() != initType.getShape())
    return emitOpError("input and init must have the same shape");
  if (inputType.getElementType() != initType.getElementType())
    return emitOpError("input and init must have the same element type");
  return success();
}
```

lit 草图：

```mlir
// RUN: mlir-opt %s -split-input-file -verify-diagnostics

func.func @ok(%a: tensor<4xf32>, %init: tensor<4xf32>) -> tensor<4xf32> {
  %0 = mytensor.scale ins(%a : tensor<4xf32>) outs(%init : tensor<4xf32>) {factor = 2.0 : f32} -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

func.func @bad(%a: tensor<4xf32>, %init: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{input and init must have the same shape}}
  %0 = mytensor.scale ins(%a : tensor<4xf32>) outs(%init : tensor<8xf32>) {factor = 2.0 : f32} -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
```

</details>

## 卡点提示

1. **`tensor.empty` 的动态尺寸数量不对**：`tensor<4xf32>` 是 0 个动态维，不能写 `tensor.empty(%n)`。
2. **`linalg.generic` 的 `indexing_maps` 数量不对**：必须等于 operands 数量（ins + outs）。
3. **bufferize 后看不到 `memref.alloc`**：可能 `tensor.empty` 被消掉了；换一个必须分配的例子，或先跑 `--empty-tensor-to-alloc-tensor`。
4. **`to_tensor` 没加 `restrict`**：one-shot bufferize 会拒绝；加上 `restrict writable`。
5. **自定义 op 的 `bufferize` 没替换结果**：结果必须替换成 init 的 buffer，否则 IR 里会留下 tensor 值。

## 加分挑战

1. 把 A1 改成 `tensor<4x4xf32>`，用 `linalg.generic` 做 `out[i,j] = a[i,j] * 2 + b[i,j]`。
2. 在 A2 里加一个 `memref.copy` 的替代方案：用 `memref.alloca` 做临时 buffer，比较生命周期。
3. 给 A4 加一个 `TilingInterface` 实现，让 `mytensor.scale` 可以被 tile。
4. 把 A4 的 op 降到 `linalg.generic`，再降到 `scf.for`，跑通完整链路。
5. 写一个负控 lit，测试 `ins`/`outs` 的 element type 不一致。

---

Part 1 的练习结束。下一章进入 Linalg 的类型系统和 indexing maps。

→ [Ch 11 Linalg 类型系统与 indexing maps](./11-linalg-types-and-maps.md)
