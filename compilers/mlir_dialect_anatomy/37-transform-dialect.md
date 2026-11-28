# Ch 37 transform：调度方言的定位

> **目标**：能说清 payload IR 与 transform IR 的边界；能写 `transform.named_sequence` + `match` + `tile_using_for` 并用 `--transform-interpreter` 执行；能诊断三类失败——空句柄、handle 失效、入口点找不到。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。本章全部命令在本机实测。

## 为什么需要这个？

Pass 的粒度是"整个 func/module"，但真实调度需要"只切这个 matmul、只对这条链做 fusion、切完再 vectorize 内层"。transform 方言把调度写进 IR：**选择哪些 payload op、给它们打 handle、按顺序施加变换**。

它解决三个工程问题：

1. **选择**：`transform.structured.match` 按 op 名/接口/属性筛出目标，而不是让 pass 遍历所有 op。
2. **组合**：一个脚本里 tile → fuse → vectorize，句柄在步骤之间传递，tiling 产生的新 op 能被下一步接住。
3. **诊断**：失败是"哪个 transform op、哪个 handle、哪个 payload op"，比 pass 的全局报错精确。

但它是**调度层，不是变换实现**。`transform.structured.tile_using_for` 本身不写循环，它调用 `TilingInterface`；`transform.apply_patterns` 也不实现 canonicalization，它调用各 dialect 的 pattern。读 transform 代码时要一直区分：这一行是"选择/驱动"，还是"真正改 IR"。

## 先建立直觉：两个世界，一个解释器

```
┌─ payload IR（被变换） ─────────────┐    ┌─ transform IR（调度程序） ─────────┐
│ module {                          │    │ module attributes {                │
│   func.func @matmul {             │    │   transform.with_named_sequence} { │
│     linalg.matmul   ◄─────────────┼────┤   transform.named_sequence         │
│   }                               │    │     @__transform_main(%root) {     │
│ }                                 │    │       match → tile → print         │
└───────────────▲───────────────────┘    └───────────────┬────────────────────┘
                │                                        │
                │        --transform-interpreter          │
                └──────────── 解释执行 ──────────────────┘
                     handle 映射只存在于解释器状态
```

三条边界规则：

- **payload IR** 是普通 IR，最终会被 lower 到 LLVM；**transform IR** 是调度，解释器跑完后通常原样留在 module 里（本章实测）。
- **handle**（`!transform.any_op`）是"指向一组 payload op"的 SSA 值；它不进 payload，也不等于指针。
- **interpreter** 负责找入口、绑定 root、执行序列、维护 handle 映射和失效检查。

`%root: !transform.any_op {transform.readonly}` 是参数效果标注：声明入口参数不被 consume；它不冻结内部 op——3.1 脚本照样 tile module 里的 matmul。

`Transform.md:11` 的定义很直接：被变换的 IR 叫 payload IR，指导变换的 IR 叫 transform IR；transform 不是 pass 基础设施的替代品，最常见的用法就是由一个 pass 来解释执行它。

## payload 与 transform IR 的边界

一个文件同时放两层（`/tmp/mlir-anatomy/probe/tile.mlir`，即 Ch14 的 3.1 脚本）：

```mlir
func.func @matmul(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                     outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiled, %loops:2 = transform.structured.tile_using_for %0 tile_sizes [4, 8]
       : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

执行：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/probe/tile.mlir
```

（节选：省略了重复的常量定义与部分类型，结构与关键值保持原样。）

```text
module {
  func.func @matmul(%arg0: tensor<4x8xf32>, %arg1: tensor<8x16xf32>, %arg2: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %c8 = arith.constant 8 : index
    %0 = scf.for %arg3 = %c0 to %c4 step %c4 iter_args(%arg4 = %arg2) -> (tensor<4x16xf32>) {
      %1 = scf.for %arg5 = %c0_0 to %c16 step %c8 iter_args(%arg6 = %arg4) -> (tensor<4x16xf32>) {
        %extracted_slice = tensor.extract_slice %arg0[%arg3, 0] [4, 8] [1, 1]
        %extracted_slice_2 = tensor.extract_slice %arg1[0, %arg5] [8, 8] [1, 1]
        %extracted_slice_3 = tensor.extract_slice %arg6[%arg3, %arg5] [4, 8] [1, 1]
        %2 = linalg.matmul ins(%extracted_slice, %extracted_slice_2 : ...) outs(%extracted_slice_3 : ...)
        %inserted_slice = tensor.insert_slice %2 into %arg6[%arg3, %arg5] [4, 8] [1, 1]
        scf.yield %inserted_slice : tensor<4x16xf32>
      }
      scf.yield %1 : tensor<4x16xf32>
    }
    return %0 : tensor<4x16xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["linalg.matmul"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled_linalg_op, %loops:2 = transform.structured.tile_using_for %0 tile_sizes [4, 8] : ...
      transform.yield
    }
  }
}
```

两个观察：

- payload 的 `linalg.matmul` 变成了两层 `scf.for` + 小 matmul；**transform module 原封不动还在**。解释器不会自动删调度。
- `%loops:2` 是因为 `tile_sizes` 里有两个非零值；`tile_using_for` 的返回值约定是"1 个 tiled op + N 个 loop"（`LinalgTransformOps.td:2280` 起，`:2303` 明确 loop 数等于非零 tile size 数）。

入口点和属性是硬契约：

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| 入口符号默认叫 `__transform_main` | `TransformDialect.td:25` | 改名后报 `could not find a nested named sequence with name: __transform_main` | 看 `named_sequence` 名字 |
| 外层 symbol table 带 `transform.with_named_sequence` | `TransformDialect.td:30` | 缺属性报 `expects the parent symbol table to have the 'transform.with_named_sequence' attribute` | 看 module 属性 |
| `transform.named_sequence` 只能在顶层 | `TransformOps.td:1007` | 嵌套在 transform op 里被 verifier 拒 | 放 module 下 |
| external/called 的 transform 符号参数必须标 consumed 或 readonly | `TransformOps.cpp:1443-1452` | `must provide consumed/readonly status for arguments` | 看 `transform.include` 的目标 |
| 解释器默认以 pass anchor 为 payload root | `InterpreterPass.cpp:129-137` | 要对子 op 执行需 `debug-payload-root-tag` | 看 `-debug-payload-root-tag` |

`--transform-interpreter` 自身的选项也来自 `Passes.td:64`：命令行是 `--entry-point`、`--debug-payload-root-tag`、`--transform-library-paths`（对应 option 名 `entryPoint` 等）。

## `named_sequence` 与 `sequence`

`named_sequence` 是顶层、有符号名、可被 `transform.include` 调用（`TransformOps.td:1007`）；`sequence` 是匿名、可嵌套的块，适合把一段调度封装在当前位置（`TransformOps.td:1254`）。两者都以 `transform.yield` 结束，失败传播模式写在 `failures(...)` 里。

把上一节的脚本改成"named_sequence 里套 sequence"（`/tmp/mlir-anatomy/ch37/seq.mlir`）：

```mlir
transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
  transform.sequence %root : !transform.any_op failures(propagate) {
  ^bb0(%arg: !transform.any_op):
    %m = transform.structured.match ops{["linalg.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    transform.print %m name="in_sequence" : !transform.any_op
  }
  transform.yield
}
```

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch37/seq.mlir
```

```text
[[[ IR printer: in_sequence ]]]
%0 = linalg.matmul ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x16xf32>) outs(%arg2 : tensor<4x16xf32>) -> tensor<4x16xf32>
```

`failures(propagate)` 表示内部失败向上冒泡；`failures(suppress)` 则把 silenceable failure 吞掉（`transform.include` 上常用，见 `TransformOps.td:873` 起的说明）。注意 `sequence` 的 block 参数是**新绑定的 root**，不是自动继承外层 `%root`；写 `%root` 进 sequence 的 operand 才建立映射。

## handle 语义：`match` 是导航，不是断言

`transform.structured.match` 的关键行为写在 `LinalgTransformOps.td:878-886`：

- 它遍历 target 下的 op，返回**所有**匹配的 handle；
- target 必须恰好是一个 op，否则 definite failure（实测两个 func 时：`requires exactly one target handle`）；
- **不消费** target，是 navigation op；
- 匹配不到时**仍然成功**，返回空 handle。

最后一条是本章最重要的行为。`/tmp/mlir-anatomy/ch37/empty_match.mlir` 把 `ops{["linalg.generic"]}` 用在只有 matmul 的 payload 上：

```mlir
%0 = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
transform.print %0 name="empty" : !transform.any_op
```

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch37/empty_match.mlir; echo "exit=$?"
```

（节选：`...` 处省略了未变化的 func 尾部与 transform module；IR printer 之后是 `mlir-opt` 的最终 module。）

```text
[[[ IR printer: empty ]]]
module {
  func.func @matmul(%arg0: tensor<4x8xf32>, %arg1: tensor<8x16xf32>, %arg2: tensor<4x16xf32>) -> tensor<4x16xf32> {
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x16xf32>) outs(%arg2 : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %0 : tensor<4x16xf32>
  }
  ...
}
exit=0
```

没有 `error`，没有非零退出码；`transform.print` 只打印了标题和最终 module（后者是 `mlir-opt` 的正常输出）。如果后面接 `tile_using_for`，同样是零次应用：IR 不变、exit 0。

要让空句柄变成硬失败，最直接的是数一数。`transform.num_associations`（`TransformOps.td:470`）返回 `!transform.param<i64>`，再用 `transform.match.param.cmpi` 断言：

```mlir
%0 = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
%n = transform.num_associations %0 : (!transform.any_op) -> !transform.param<i64>
%c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
transform.match.param.cmpi eq %n, %c1 : !transform.param<i64>
```

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch37/count3.mlir; echo "exit=$?"
```

```text
/tmp/mlir-anatomy/ch37/count3.mlir:11:5: error: expected parameter to be equal to 1, got 0
    transform.match.param.cmpi eq %n, %c1 : !transform.param<i64>
    ^
exit=1
```

把 `ops` 改名成 `linalg.matmul`（`count2.mlir`）则 exit 0。这条 "match → num_associations → cmpi" 是生产脚本里最便宜的防空转检查。

第二种检查是 `transform.match.operation_name`（`TransformOps.td:944`）：它要求 handle 恰好指向一个 op。对空 handle 使用会得到 trait 级错误：

```text
error: SingleOpMatchOpTrait requires the operand handle to point to a single payload op
```

反过来，`transform.match.operation_empty`（`TransformOps.td:929`）在空 handle 上成功，在非空时报 `operation is not empty`，适合断言"这里应该没有目标 op"。

`transform.print` 本身（`TransformOps.td:1156`，实现 `TransformOps.cpp:3050`）只做 printf 调试：带 target 时逐个打印 payload op，不带 target 时打印 top-level op。它写到 stdout，**发生在 `mlir-opt` 打印最终 IR 之前**，所以输出里会先看到 `[[[ IR printer: ... ]]]`，再看到最终 module；不要把两者混成一份 IR。

## `transform.foreach` 与 `apply_patterns`

`transform.foreach`（`TransformOps.td:622`）对 handle 里的每个 payload op 执行一次 body。`/tmp/mlir-anatomy/ch37/foreach.mlir` 里有两个 matmul：

```mlir
%0 = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
transform.foreach %0 : !transform.any_op {
^bb0(%arg: !transform.any_op):
  transform.print %arg name="one_matmul" : !transform.any_op
}
```

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch37/foreach.mlir
```

```text
[[[ IR printer: one_matmul ]]]
%0 = linalg.matmul ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x16xf32>) outs(%arg2 : tensor<4x16xf32>) -> tensor<4x16xf32>
[[[ IR printer: one_matmul ]]]
%1 = linalg.matmul ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<8x16xf32>) outs(%0 : tensor<4x16xf32>) -> tensor<4x16xf32>
```

两次 body、两个 op，顺序与 walk 顺序一致。body 里做 tile 也可以：`%arg` 是单 op handle，直接喂给 `tile_using_for` 即可；但要注意 tile 会 consume `%arg`，不要再在 body 末尾使用它。

`apply_patterns` 是"把 pattern 集合施加到目标 op 的 body"。`/tmp/mlir-anatomy/ch37/canon.mlir` 对 func 做 canonicalization：

```mlir
%f = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op
transform.apply_patterns to %f {
  transform.apply_patterns.canonicalization
} : !transform.any_op
```

payload 是 `addi %x, 0` 再 `muli %y, 0`：

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch37/canon.mlir
```

```text
module {
  func.func @fold_me(%arg0: index) -> index {
    %c0 = arith.constant 0 : index
    return %c0 : index
  }
```

两个 op 都折掉，只剩常量。注意 `TransformOps.td:303-308` 的措辞：pattern **不作用于 target 本身**，只作用于它的 body。所以"match 到 matmul 再 apply_patterns"不会对 matmul 自身做 canonicalize；要改它就 match 它的父 op（或直接用专门的 transform op）。

## handle 的生命周期：consume 之后就失效

`tile_using_for` 消费 target handle。`/tmp/mlir-anatomy/ch37/tiled_print.mlir` 在 tile 之后又打印旧的 `%m`：

```mlir
%tiled, %loops:2 = transform.structured.tile_using_for %m tile_sizes [2, 8] : ...
transform.print %tiled name="tiled" : !transform.any_op
transform.print %m name="old_handle" : !transform.any_op
```

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch37/tiled_print.mlir
```

（节选：`...` 省略类型细节，note 只保留首句。）

```text
[[[ IR printer: tiled ]]]
%2 = linalg.matmul ins(%extracted_slice, %extracted_slice_1 : ...) outs(%extracted_slice_2 : ...) -> tensor<2x8xf32>
/tmp/mlir-anatomy/ch37/tiled_print.mlir:13:5: error: op uses a handle invalidated by a previously executed transform op
/tmp/mlir-anatomy/ch37/tiled_print.mlir:8:10: note: handle to invalidated ops
/tmp/mlir-anatomy/ch37/tiled_print.mlir:10:24: note: invalidated by this transform op that consumes its operand #0
```

正确做法只有一条：用返回的新 handle `%tiled`，不要复用 `%m`。

失效检查和替换跟踪是两套机制：

- **consume**：op 声明自己会消费 handle（由 `MemoryEffectsOpInterface` 表达），执行后所有指向这些 payload op 的 handle 失效；再用就是上面的错误。
- **replacement tracking**：非消费型变换如果替换/擦除了 payload op，`TrackingListener`（`TransformInterfaces.h:979`）尝试把旧 handle 映射到替换 op。默认只在"替换值由同一个 op 定义且类型相同"或"cast-like/`FindPayloadReplacementOpInterface`"时更新；否则丢弃映射并按 op 的 trait 报错。tiling 的 op 定义带 `ReportTrackingListenerFailuresOpTrait`（`LinalgTransformOps.td:2280` 起），所以映射失败会变成可见的诊断，而不是静默错位。

调 transform 脚本时，看到 "handle invalidated" 先找是哪个 op 消费了它；看到 "payload replacement not found" 再查替换链是否被 listener 认识。

## 契约与语义：收口表

### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| 入口名 `__transform_main` | `TransformDialect.td:25` | `could not find a nested named sequence` | 符号名 |
| symbol table 带 `transform.with_named_sequence` | `TransformDialect.td:30` | verifier 报缺属性 | module 属性 |
| `match` 的 target 恰好一个 op | `LinalgTransformOps.td:878` | `requires exactly one target handle` | 先 match func/module |
| `match` 不命中 = 成功 + 空 handle | `LinalgTransformOps.td:880-886` | 后续变换静默零次应用 | `num_associations` + `cmpi` |
| `tile_using_for` 只接受 `TilingInterface` | `LinalgTransformOps.td:2319` | `only ops implementing TilingInterface are supported` | 别对 func tile |
| tile 结果数 = 1 + 非零 tile size 数 | `LinalgTransformOps.td:2303` | `operation defines 3 results but was provided 2 to bind` | 数 `%loops:N` |
| 被 consume 的 handle 立即失效 | transform state + 失效检查 | `op uses a handle invalidated...` | 用返回值而非旧 handle |
| `apply_patterns` 只作用于 body | `TransformOps.td:303-308` | 对 target 本身无效果 | match 父 op |

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 容器 | `transform.named_sequence` | 顶层命名序列，可 include | interpreter 入口、库 |
| 容器 | `transform.sequence` | 匿名块，可嵌套，带失败模式 | 局部调度封装 |
| 导航 | `transform.structured.match` | 按 op 名/接口/属性筛选，不消费 target | tile/fuse/vectorize |
| 断言 | `transform.match.operation_name` | 要求单 op 且名字匹配 | 防空句柄 |
| 断言 | `transform.match.operation_empty` | 要求 handle 为空 | 断言"没有目标" |
| 观测 | `transform.print` | 打印 payload op 到 stdout | 调试脚本 |
| 观测 | `transform.num_associations` | 返回 payload 个数参数 | 防空转断言 |
| 迭代 | `transform.foreach` | 对每个 payload op 执行 body | 批量施加变换 |
| 变换 | `transform.structured.tile_using_for` | 调 `TilingInterface` 生成 `scf.for` | 后续 fuse/vectorize |
| 模式 | `transform.apply_patterns` | 在 body 上跑 greedy pattern | canonicalize/CSE |

## 踩雷集锦

1. **忘记 `transform.with_named_sequence`**。verifier 直接报 `expects the parent symbol table to have the 'transform.with_named_sequence' attribute`，并指到 module。正确做法：把属性挂在包含 `named_sequence` 的 symbol table 上。
2. **入口点改名**。把 `@__transform_main` 改成 `@main` 后，interpreter 报 `could not find a nested named sequence with name: __transform_main`（默认入口名写死在 `TransformDialect.td:25`）。要么改回名字，要么用 `--entry-point`。
3. **把空 match 当失败**。`match` 不到 op 时 exit 0，`tile` 也零次应用，最终 IR 与输入相同（实测）。正确做法：接 `num_associations` + `match.param.cmpi`，或至少 `transform.print` 确认句柄非空。
4. **对空/多 op 用 `match.operation_name`**。空 handle 报 `SingleOpMatchOpTrait requires the operand handle to point to a single payload op`；多 op 也一样。它是单 op 断言，不是过滤器。
5. **tile 结果个数写错**。`tile_sizes [4, 8]` 却写 `%loops:1`，verifier 报 `operation defines 3 results but was provided 2 to bind`。`%loops:N` 的 N 必须等于非零 tile size 数。
6. **对 func 用 `tile_using_for`**。报 `only ops implementing TilingInterface are supported`，note 指向 func。先 match 到 linalg op，再 tile。
7. **复用被 consume 的 handle**。tile 之后再用 `%m`，运行期报 `op uses a handle invalidated by a previously executed transform op`，并列出失效来源。用 `%tiled`。
8. **把 `transform.print` 的输出当成最终 IR**。print 走 stdout，内容出现在 `mlir-opt` 最终 module 之前；带 target 时只打印目标 op，不带 target 才打印 top-level。调试时给每次 print 加不同 `name`。
9. **以为 `apply_patterns` 会改 target 本身**。文档明确"Patterns are not applied to the targeted op itself"（`TransformOps.td:306`）。要 canonicalize matmul，就 match 它的父 func/region，或换专用 transform op。

## 动手练习

1. **在 3.1 脚本里加观测**。把下面的文件存成 `tile_print.mlir`：`match` 后打印一次，`tile` 后打印一次。

```mlir
func.func @matmul(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                     outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.print %0 name="before_tile" : !transform.any_op
    %t, %loops:2 = transform.structured.tile_using_for %0 tile_sizes [4, 8]
       : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.print %t name="after_tile" : !transform.any_op
    transform.yield
  }
}
```

```bash
"$MLIR/mlir-opt" --transform-interpreter tile_print.mlir | grep -c 'IR printer'
```

期望输出 `2`：一次 before、一次 after。这证明 `print` 只观测、不改 IR；最终 module 里仍然是两层 `scf.for`。

2. **制造并修复空句柄**。把下面的文件存成 `assert_count.mlir`，`ops` 先写 `linalg.matmul`（应通过），再用 `sed` 换成 `linalg.generic`（应失败）。

```mlir
func.func @matmul(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>, %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                     outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %n = transform.num_associations %0 : (!transform.any_op) -> !transform.param<i64>
    %c1 = transform.param.constant 1 : i64 -> !transform.param<i64>
    transform.match.param.cmpi eq %n, %c1 : !transform.param<i64>
    transform.yield
  }
}
```

```bash
"$MLIR/mlir-opt" --transform-interpreter assert_count.mlir > /dev/null; echo $?
sed 's/\["linalg.matmul"\]/["linalg.generic"]/' assert_count.mlir > assert_empty.mlir
"$MLIR/mlir-opt" --transform-interpreter assert_empty.mlir 2>&1 | grep 'expected parameter'
```

第一条命令输出 `0`；第二条输出 `expected parameter to be equal to 1, got 0`。想去掉断言、只看静默行为，就删掉后三行再跑，exit 仍是 0。

3. **foreach 里做 tile**。给两个 matmul 的 payload 写 `match` → `foreach`，在 body 里对 `%arg` 调 `tile_using_for [2, 8]`；确认两个 matmul 都被切（输出里应有 4 个 `scf.for`：每个 matmul 两层），且 tile 返回值只使用一次。

4. **验证 handle 失效**。在练习 3 的 body 里，tile 之后再 `transform.print %arg`，应看到 `op uses a handle invalidated by a previously executed transform op`；改成打印 `%tiled` 后通过。

## 本章重点整理

- **payload vs transform IR**：前者被改，后者是调度；解释器跑完不删除调度。
- **入口契约**：`__transform_main` + `transform.with_named_sequence`，缺一不可。
- **`match` 是导航**：不消费 target，不命中返回空 handle 且成功。
- **空句柄是静默的**：tile 零次应用、exit 0；用 `num_associations` + `cmpi` 变硬失败。
- **`print` 只写 stdout**：带 target 打 op，不带 target 打 top-level；与最终 IR dump 分开看。
- **`foreach` 逐 op 执行**，`apply_patterns` 只作用于 body。
- **consume 后 handle 失效**：tile 返回新 handle，旧 handle 再用就报 `handle invalidated`。
- **tracking listener** 负责替换映射；映射失败会按 trait 报诊断，不保证静默兼容。

## 自我检核

- [ ] 能画出 payload/transform/interpreter 三者的关系图
- [ ] 能说出 `named_sequence` 与 `sequence` 的三个差别
- [ ] 能解释 `%root: !transform.any_op {transform.readonly}` 的含义
- [ ] 能预测 `match` 不命中时脚本的行为和退出码
- [ ] 能写出"空句柄变硬失败"的三行断言
- [ ] 能解释 `tile_using_for` 的 `%loops:N` 中 N 从哪来
- [ ] 能区分 handle 失效与 replacement tracking
- [ ] 知道 `apply_patterns` 为什么不改 target 本身

## 延伸阅读

- **[MLIR 文档：`Transform.md`](https://github.com/llvm/llvm-project/blob/main/mlir/docs/Dialects/Transform.md)**
  - **读哪里**：开头的 Overview（payload IR / transform IR 定义）、handle 与 parameter 的说明。
  - **学什么**：这套方言的设计边界：调度，不是 pass 或 pattern 基础设施的替代。
  - **和本章的关联**：本章"两个世界"的直觉就来自这里。

- **[MLIR 源码：`TransformOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Transform/IR/TransformOps.td)**
  - **读哪里**：`:298` `apply_patterns`（body-only 语义）、`:470` `num_associations`、`:622` `foreach`、`:929/:944` 两个 match 断言、`:1007/:1254` 两种 sequence、`:1156` `print`。
  - **学什么**：每个 transform op 的返回模式、消费语义和失败模式。
  - **和本章的关联**：本章所有脚本行为的权威来源。

- **[MLIR 源码：`LinalgTransformOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.td)**
  - **读哪里**：`:852` `structured.match`（`:878-886` 的 return modes）、`:2280` `tile_using_for`（`:2303` loop 数、`:2319` TilingInterface 限制）。
  - **学什么**：match 的空句柄语义与 tile 的 handle/loop 契约。
  - **和本章的关联**：踩雷 3、5、6 的直接依据。

- **[MLIR 源码：`TransformInterfaces.h`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Transform/Interfaces/TransformInterfaces.h)**
  - **读哪里**：`:979` 起的 `TrackingListener`，尤其是 replacement 的默认规则与 cast-like 例外。
  - **学什么**：handle 在替换/擦除后的映射规则，以及为什么会"payload replacement not found"。
  - **和本章的关联**：解释 tile 之后旧 handle 为什么失效、pattern 改写后 handle 为什么有时还能用。

- **[MLIR 源码：`InterpreterPass.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Transform/Transforms/InterpreterPass.cpp)**
  - **读哪里**：`:129` 的 `runOnOperation`：找 payload root、找入口、绑定参数、调用 `applyTransformNamedSequence`。
  - **学什么**：`--transform-interpreter` 到底做了什么，以及失败如何变成 pass failure。
  - **和本章的关联**：入口点/root/退出码行为的实现层解释。

---

transform 解决"怎么调度已知方言"。下一章把七刀法套到一个没学过的方言上：以 TOSA 为例做 30 分钟解剖。

→ [Ch 38 陌生方言解剖：以 TOSA 为例](./38-anatomy-of-unknown-dialect.md)
