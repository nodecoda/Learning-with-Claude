# Ch 18 scf.for/if/while：region 与 iter_args

> **目标**：能解释 `scf.for` 的 region 为什么不是 isolated-from-above，分清“捕获外层值”和“用 iter_args 传递状态”；能写出 iter_args 累加、带结果的 `scf.if`、before/after 两段式 `scf.while`；遇到 `scf.yield` 类型不匹配或缺 yield 时，能直接定位到 region-branch 契约。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

> **证据**：`实测` 为本次会话真实命令与输出；`文件:行号` 为已核对的源码依据；无法本机验证的部分标 `guided`。

## 为什么需要这个？

你会在三个地方反复撞上 SCF 的 region 契约：

1. **读 tiling 产物**：`linalg` tile 之后，部分结果通过 `scf.for` 的 `iter_args` 在迭代间传递；看不懂 `iter_args`，就读不懂 tile 后的数据流。
2. **手写 loop transform**：想把一个循环携带值改成两个、想把 `scf.for` 换成 `scf.while`、想往 body 里塞多 block 控制流，都必须先过 `scf.yield` 这一关。
3. **降到 CF**：`--convert-scf-to-cf` 之后，`iter_args` 变成 block argument，`scf.condition` 变成 `cf.cond_br`。region 契约直接决定 phi 节点长什么样。

最常见的误解有两个：

- 以为 `scf.for` 的 region 像 `func.func` 一样 isolated，外层值进不去。实际上它**能读外层值**，只是不能直接改。
- 以为 `iter_args` 是“可变变量”。它是 SSA 值：每轮产生一个新值，由 `scf.yield` 送回下一次迭代。

## 先建立直觉：SSA 值跨 region 边界的传送带

```text
 outside SSA                              scf.for region (exactly 1 block)
 ───────────                              ────────────────────────────────
 %scale ─────────────────── read ───────> ^bb0(%i: index, %acc: i32)
 %init  ───── iter_args ────────────────>    %next = f(%acc, %scale)
                                             scf.yield %next : i32
                                                  │
        next iteration  <─────────────────────────┘
        final value     ─────────────────────────> %sum
```

三条规则先记住：

- **read**：body 里可以直接用外层 SSA 值；region 没有 `IsolatedFromAbove`。
- **carry**：要跨迭代更新的值，必须走 `iter_args` → block argument → `scf.yield` 回边。
- **exit**：`scf.for` 的结果就是最后一次 `scf.yield` 的值；没有迭代时就是 `iter_args` 的初值。

`scf.if` 和 `scf.while` 用同一套“block argument + terminator”协议，只是 region 数和 terminator 不同。

## scf.for：单 block、iter_args、非 isolated

`ForOp` 的定义在 `SCFOps.td:157`。关键 trait 是 `SingleBlockImplicitTerminator<"scf::YieldOp">`（`SCFOps.td:170`）：body 恰好一个 block，缺省时 parser 会补一个空 `scf.yield`。

### iter_args 是显式 loop-carried 值

```mlir
func.func @sum_to_n(%n: index) -> i32 {
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %sum = scf.for %i = %c0 to %n step %c1
      iter_args(%acc = %c0_i32) -> (i32) {
    %iv = arith.index_cast %i : index to i32
    %next = arith.addi %acc, %iv : i32
    scf.yield %next : i32
  }
  return %sum : i32
}
```

实测：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch18/iter_args.mlir
```

```text
%0 = scf.for %arg1 = %c0 to %arg0 step %c1 iter_args(%arg2 = %c0_i32) -> (i32) {
  %1 = arith.index_cast %arg1 : index to i32
  %2 = arith.addi %arg2, %1 : i32
  scf.yield %2 : i32
}
```

block argument 的顺序固定：先是 induction variable，再按 `iter_args` 的顺序排列。`scf.yield` 的操作数也按同样顺序对应。

### region 不是 isolated-from-above

把 `%scale` 定义在循环外，body 里直接用：

```mlir
%sum = scf.for %i = %c0i to %n step %c1
    iter_args(%acc = %c0) -> (i32) {
  %next = arith.addi %acc, %scale : i32
  scf.yield %next : i32
}
```

实测 `"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch18/capture.mlir` 输出：

```text
%0 = scf.for %arg2 = %c0 to %arg0 step %c1 iter_args(%arg3 = %c0_i32) -> (i32) {
  %1 = arith.addi %arg3, %arg1 : i32
  scf.yield %1 : i32
}
```

`%arg1` 就是外层的 `%scale`。这合法，因为 `ForOp` 没有 `IsolatedFromAbove`。但“能读”不等于“能写”：如果每轮要更新 `%scale`，它必须变成 `iter_args` 的一员。

### 没有 iter_args 时 yield 可以省

```mlir
scf.for %i = %c0 to %n step %c1 {
  %v = arith.addi %i, %i : index
}
```

实测 parser 接受，打印时也不出现 `scf.yield`。这是 `SingleBlockImplicitTerminator` 的行为：无结果时补空 terminator；**一旦有 iter_args，就必须显式写 yield**。

### scf.for 的契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| body 恰好 1 个 block | `SingleBlockImplicitTerminator`（`SCFOps.td:170`） | parse/verify 失败 | body 里 `^bb` 数量 |
| body 参数 = IV + 每个 iter_arg 一个 | `ForOp::verifyRegions`（`SCF.cpp:377`） | `mismatch in number of basic block args and defined values` | yield 操作数个数 |
| yield 类型逐个等于对应 iter_arg 类型 | RegionBranch verifier（`ControlFlowInterfaces.cpp:216`） | 实测类型报错 | 对照 init 的类型 |
| 结果数 = iter_args 数 | `ForOp::verify`（`SCF.cpp:358`） | `mismatch in number of loop-carried values and defined values` | `-> (...)` 的类型个数 |
| 无 iter_args 时可省略 yield | `SingleBlockImplicitTerminator` | 无（parser 自动补） | 是否出现 `iter_args` |
| region 可捕获外层 SSA | `ForOp` 未加 `IsolatedFromAbove` | 捕获只读；写回需 iter_args | body 内是否重新赋值 |
| `LB + n*Step` 必须可表示 | op 语义（文档） | 未定义行为，无 verifier | 边界算术是否溢出 |
| lower/upper/step 类型一致 | `AllTypesMatch`（`SCFOps.td:157` 起） | parse/verify 失败 | 三者的 `: type` |

## scf.yield：唯一的回边协议

`scf.yield` 是 `scf.for`、`scf.if`、`scf.while`、`scf.execute_region` 共用的 terminator（`SCFOps.td:1242`）。它本身不做类型检查，检查发生在父 op 的 region-branch verifier。

### 类型不匹配的真实报错

把 `i32` 累加器 yield 成 `f32`：

```mlir
%sum = scf.for %i = %c0 to %n step %c1
    iter_args(%acc = %c0_i32) -> (i32) {
  scf.yield %f0 : f32
}
```

实测：

```text
error: 'scf.for' op along control flow edge from Operation scf.yield to Region #0:
successor operand type #0 'f32' should match successor input type #0 'i32'
```

报错点指向 `scf.for`，不是 `scf.yield`。因为 verifier 检查的是“这条回边的后继输入类型”，而回边的目标就是 region 的 block argument。看到 `successor operand type #N`，先数第 N 个 `iter_args`。

### 有 iter_args 但忘记 yield

```mlir
%sum = scf.for %i = %c0i to %n step %c1
    iter_args(%acc = %c0) -> (i32) {
  %next = arith.addi %acc, %acc : i32
}
```

实测报错：

```text
error: 'scf.for' op along control flow edge from Operation scf.yield to Region #0:
region branch point has 0 operands, but region successor needs 1 inputs
```

parser 插入了一个**空** `scf.yield`，然后 verifier 发现它提供的操作数数量不对。注意错误里的 `scf.yield` 是隐式插入的，源码里看不到。

## scf.if：有结果时两条路径都要交值

`IfOp` 在 `SCFOps.td:718`，两个 region 都没有 block argument（`NoRegionArguments`），条件直接从外层捕获。有结果时，then 和 else 都必须以 `scf.yield` 结束，且类型匹配。

正确写法：

```mlir
%r = scf.if %cond -> i32 {
  scf.yield %c0 : i32
} else {
  %c1 = arith.constant 1 : i32
  scf.yield %c1 : i32
}
```

### 缺 else yield 的真实报错

```mlir
%r = scf.if %cond -> i32 {
  scf.yield %c0 : i32
} else {
  %c1 = arith.constant 1 : i32
}
```

实测：

```text
error: 'scf.if' op along control flow edge from Operation scf.yield to Operation scf.if:
region branch point has 0 operands, but region successor needs 1 inputs
```

`IfOp::verify`（`SCF.cpp:2182`）只检查“有结果时 else region 不能为空”。上面的 else region 存在但缺少 yield，parser 补了空 yield，最后由 region-branch verifier 抓住。两层检查分工要分清。

### 没有结果时 else 可省

`scf.if %cond { ... }` 合法；没有结果就不需要 `else`，也不需要显式 `scf.yield`。实测输出会省略 terminator。

## scf.while / scf.condition：before/after 两段式

`WhileOp` 在 `SCFOps.td:1021`，有两个单 block region：

- **before**：参数是 `scf.while` 的操作数；用 `scf.condition` 决定继续还是退出。
- **after**：参数是 `scf.condition` 转发过来的值；用 `scf.yield` 把新值送回 before。

```mlir
func.func @count_down(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %res = scf.while (%x = %n) : (i32) -> i32 {
    %cond = arith.cmpi sgt, %x, %c0 : i32
    scf.condition(%cond) %x : i32
  } do {
  ^bb0(%x_next: i32):
    %y = arith.subi %x_next, %c1 : i32
    scf.yield %y : i32
  }
  return %res : i32
}
```

实测输出与输入同构：

```text
%0 = scf.while (%arg1 = %arg0) : (i32) -> i32 {
  %1 = arith.cmpi sgt, %arg1, %c0_i32 : i32
  scf.condition(%1) %arg1 : i32
} do {
^bb0(%arg1: i32):
  %1 = arith.subi %arg1, %c1_i32 : i32
  scf.yield %1 : i32
}
```

`scf.condition` 的契约（`SCFOps.td:57`）：第一个操作数必须是 `i1`，其余操作数类型必须和 `scf.while` 的结果类型、after region 的参数类型对上。写错条件类型时，实测报错是：

```text
error: use of value '%x' expects different type than prior uses: 'i1' vs 'i32'
```

它甚至没走到 verifier，parser 在解析 `scf.condition(%x)` 时就发现第一个操作数不是 `i1`。

### 用 `--scf-for-to-while` 看两者的等价性

```bash
"$MLIR/mlir-opt" --scf-for-to-while /tmp/mlir-anatomy/ch18/iter_args.mlir
```

实测把 IV 和累加器一起搬进 `scf.while` 的操作数：

```text
%0:2 = scf.while (%arg1 = %c0, %arg2 = %c0_i32) : (index, i32) -> (index, i32) {
  %1 = arith.cmpi slt, %arg1, %arg0 : index
  scf.condition(%1) %arg1, %arg2 : index, i32
} do {
^bb0(%arg1: index, %arg2: i32):
  %1 = arith.addi %arg1, %c1 : index
  %2 = arith.index_cast %arg1 : index to i32
  %3 = arith.addi %arg2, %2 : i32
  scf.yield %1, %3 : index, i32
}
```

这印证了：`iter_args` 不是特殊机制，只是 `scf.for` 对“循环携带值”的语法糖；换成 `scf.while` 后，它们就是普通的 region 参数和 `scf.condition` 转发值。

## scf.execute_region：给单 block 位置塞多 block

`ExecuteRegionOp` 在 `SCFOps.td:82`。它解决一个很具体的问题：某些父 op 只允许单 block region，但你想在里面写 CFG。

```mlir
%r = scf.execute_region -> i32 {
  cf.cond_br %cond, ^true, ^false
^true:
  %a = arith.addi %c0, %c1 : i32
  scf.yield %a : i32
^false:
  %b = arith.subi %c0, %c1 : i32
  scf.yield %b : i32
}
```

实测 parse 通过，打印保留两个 block：

```text
%0 = scf.execute_region -> i32 {
  cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
  %1 = arith.addi %c0_i32, %c1_i32 : i32
  scf.yield %1 : i32
^bb2:
  %2 = arith.subi %c0_i32, %c1_i32 : i32
  scf.yield %2 : i32
}
```

契约：

- 没有 operands，region 没有 block arguments（`ExecuteRegionOp::verify`，`SCF.cpp:177`）；外层 SSA 直接捕获。
- region 执行且仅执行一次；结果由各条路径的 `scf.yield` 提供。
- 多 block、多个不同 terminator 都允许；`scf.yield` 只是其中一种出口。
- `no_inline` 属性要求 canonicalize 尽量保留它（`SCF.cpp:258` 的 pattern 会检查 `getNoInline()`）。

### canonicalize 会把它拆掉

```bash
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch18/execute_region.mlir
```

实测直接常量折叠成 `arith.select`：

```text
%0 = arith.select %arg0, %c1_i32, %c-1_i32 : i32
return %0 : i32
```

所以 `scf.execute_region` 是“临时容器”，不是稳定 IR 形态。需要保留结构时加 `no_inline`。

## 降级视角：scf → cf 后 block args 就是 phi

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf /tmp/mlir-anatomy/ch18/iter_args.mlir
```

实测：

```text
cf.br ^bb1(%c0, %c0_i32 : index, i32)
^bb1(%0: index, %1: i32):  // 2 preds: ^bb0, ^bb2
  %2 = arith.cmpi slt, %0, %arg0 : index
  cf.cond_br %2, ^bb2, ^bb3
^bb2:
  %3 = arith.index_cast %0 : index to i32
  %4 = arith.addi %1, %3 : i32
  %5 = arith.addi %0, %c1 overflow<nsw> : index
  cf.br ^bb1(%5, %4 : index, i32)
^bb3:
  return %1 : i32
```

`iter_args` 变成了 `^bb1` 的 block arguments。block argument 在 CFG 里就是 phi 的显式形式；Ch 20 会接着讲 `cf.br` 的参数和 `func.call`。

`scf.while` 降下来更直观：before/after 两个 block，`scf.condition` 变成 `cf.cond_br`，`scf.yield` 变成 `cf.br` 回边。

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| counted loop | `scf.for` | 单 block，IV + iter_args，`scf.yield` 回边 | linalg tiling、`--convert-scf-to-cf` |
| conditional | `scf.if` | 两 region，条件 `i1`，有结果时两边 yield | bufferization、canonicalize、CF |
| generic loop | `scf.while` | before 算条件，after 算 body | loop pipelining、`--scf-for-to-while` |
| multi-block region | `scf.execute_region` | 执行一次、可多 block、结果由 terminator 提供 | 结构化控制流、canonicalize 内联 |
| value terminator | `scf.yield` | 把值交给父 op | for / if / while / execute_region |
| loop terminator | `scf.condition` | `i1` 决定继续/退出，其余值转发 | while |

## 踩雷集锦

1. **把 `scf.for` 当 isolated-from-above**
   错误写法：为读 `%scale` 额外加 `iter_args`。后果：多余状态；忘记 yield 就报 `region branch point has 0 operands`。正确做法：只读外层值直接捕获，只有跨迭代更新才进 `iter_args`。

2. **用捕获变量做累加**
   错误写法：在 body 里 `%acc = arith.addi %acc, %x`。后果：每轮基于同一个外层值，结果错误。正确做法：把累加器放进 `iter_args`，每轮 yield 新值。

3. **yield 类型与 iter_arg 不一致**
   错误写法：`iter_args(%acc = %c0_i32)` 配 `scf.yield %f0 : f32`。真实报错：`successor operand type #0 'f32' should match successor input type #0 'i32'`。正确做法：按 `iter_args` 顺序逐个核对类型。

4. **有 iter_args 但忘记 yield**
   错误写法：body 只计算不 yield。真实报错：`region branch point has 0 operands, but region successor needs 1 inputs`。正确做法：显式写 `scf.yield`，操作数数量等于 iter_args 数量。

5. **`scf.if` 有结果却只在一个分支 yield**
   错误写法：then 有 yield、else 没有。真实报错：同样是 `region branch point has 0 operands...`。正确做法：有结果时两个分支都 yield。

6. **以为 `scf.if` 的 region 有 block argument**
   错误写法：`^bb0(%x: i32)`。后果：parse 失败，`IfOp` 带 `NoRegionArguments`。正确做法：条件直接从外层捕获。

7. **`scf.condition` 的第一个操作数不是 `i1`**
   错误写法：`scf.condition(%x) %x : i32`。真实报错：`use of value '%x' expects different type than prior uses: 'i1' vs 'i32'`。正确做法：先用 `arith.cmpi` 产生 `i1`。

8. **把 `scf.execute_region` 当普通函数调用**
   错误写法：给它传 operands 或写 block arguments。后果：`ExecuteRegionOp::verify` 要求 region 无参数，op 也不接受 operands。正确做法：外层值直接捕获。

9. **以为 `scf.execute_region` 会稳定保留**
   错误写法：依赖它包住 CFG。后果：实测被内联并常量折叠成 `arith.select`。正确做法：需要保留时加 `no_inline`。

## 动手练习

1. **iter_args 累加平方和**：写 `sum_sq(n) = Σ i²`，用 `iter_args` 携带 `i32` 累加器。

```bash
cat > /tmp/mlir-anatomy/ch18/ex1_sumsq.mlir <<'MLIR'
func.func @sum_sq(%n: index) -> i32 {
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0_i32) -> (i32) {
    %iv = arith.index_cast %i : index to i32
    %sq = arith.muli %iv, %iv : i32
    %next = arith.addi %acc, %sq : i32
    scf.yield %next : i32
  }
  return %s : i32
}
MLIR
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch18/ex1_sumsq.mlir
```

2. **故意破坏 yield 类型**：把练习 1 的 `scf.yield %next : i32` 改成 `scf.yield %next : f32`，重跑。

   ```bash
   sed 's/scf.yield %next : i32/scf.yield %next : f32/' \
     /tmp/mlir-anatomy/ch18/ex1_sumsq.mlir > /tmp/mlir-anatomy/ch18/ex2_bad.mlir
   "$MLIR/mlir-opt" /tmp/mlir-anatomy/ch18/ex2_bad.mlir 2>&1 | head -3
   ```

   预期：`use of value '%next' expects different type than prior uses: 'f32' vs 'i32'`。这是 parser 在 yield 处先发现类型标注冲突；正文里用真正的 `f32` 值 `%f0` 才能看到 region-branch 的 `successor operand type` 报错。再改回 `i32`，确认通过。

3. **看 for 与 while 的等价**：

   ```bash
   "$MLIR/mlir-opt" --scf-for-to-while /tmp/mlir-anatomy/ch18/iter_args.mlir
   "$MLIR/mlir-opt" --convert-scf-to-cf /tmp/mlir-anatomy/ch18/iter_args.mlir
   ```

4. **给 execute_region 加第三条路径**：复制 `execute_region.mlir`，增加 `^other` block，三条路径都 `scf.yield` 同类型值。跑 `--canonicalize` 看是否折叠；加 `no_inline` 再看是否保留。

## 本章重点整理

- `scf.for` 的 region **不是 isolated**：外层值可读，跨迭代更新必须走 `iter_args`。
- block argument 顺序固定：IV 在前，`iter_args` 按声明顺序在后；`scf.yield` 按同样顺序回传。
- 有 `iter_args` 就必须显式 `scf.yield`；没有 iter_args 时 parser 会补空 terminator。
- `scf.yield` 的类型错误由 region-branch verifier 报在父 op 上，错误里的 `#N` 是 iter_arg 下标。
- `scf.if` 有结果时两个 region 都必须 yield；`IfOp::verify` 只查 else 是否存在，缺 yield 由 region-branch verifier 查。
- `scf.while` 的 before region 用 `scf.condition(i1, ...)` 决定继续/退出；after region 用 `scf.yield` 回传。
- `scf.execute_region` 是“单 block 位置里的多 block 容器”：无 operands、无 region 参数、可捕获外层、结果由 terminator 提供。
- `--convert-scf-to-cf` 把这些结构拍平：`iter_args` → block arguments，`scf.condition` → `cf.cond_br`。

## 自我检核

- [ ] 能说清 `scf.for` region 为什么能读外层 `%scale`，以及什么时候必须改成 `iter_args`
- [ ] 能手写一个带两个 `iter_args` 的 `scf.for`，并让 `scf.yield` 顺序正确
- [ ] 看到 `successor operand type #1 'f32' should match ... 'i32'` 能定位到第 2 个 iter_arg
- [ ] 能解释“有 iter_args 但缺 yield”为什么报 `region branch point has 0 operands`
- [ ] 能写出带结果且两个分支都 yield 的 `scf.if`
- [ ] 能画出 `scf.while` 的 before/after 数据流，并说明 `scf.condition` 的第一个操作数
- [ ] 能说明 `scf.execute_region` 与普通 region 的三个差别（无 operands、无 block args、可多 block）

## 延伸阅读

- **[MLIR 官方文档：SCF Dialect](https://mlir.llvm.org/docs/Dialects/SCF/)**
  - **读哪里**：`scf.for`、`scf.if`、`scf.while`、`scf.condition`、`scf.execute_region` 的语义段。
  - **学什么**：每个 op 的 region 数、terminator、结果语义。
  - **和本章的关联**：本章所有语法和契约都以此为准，源码坐标用于核对本版本行为。

- **[MLIR 源码：`SCFOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)**
  - **读哪里**：`ConditionOp:57`、`ExecuteRegionOp:82`、`ForOp:157`、`IfOp:718`、`WhileOp:1021`、`YieldOp:1242`。
  - **学什么**：trait 组合（`SingleBlockImplicitTerminator`、`RecursiveMemoryEffects`、`NoRegionArguments`）如何定义契约。
  - **和本章的关联**：契约表的“谁保证”列全部来自这些定义。

- **[MLIR 源码：`SCF.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/SCF/IR/SCF.cpp)**
  - **读哪里**：`ExecuteRegionOp::verify:177`、`ExecuteRegionOp::getCanonicalizationPatterns:258`、`ForOp::verify:358`、`ForOp::verifyRegions:377`、`IfOp::verify:2182`。
  - **学什么**：哪些检查在 op verifier，哪些在 region trait/接口 verifier。
  - **和本章的关联**：解释“为什么报错指向父 op 而不是 yield”。

- **[MLIR 源码：`ControlFlowInterfaces.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Interfaces/ControlFlowInterfaces.cpp)**
  - **读哪里**：`ControlFlowInterfaces.cpp:216` 附近的 successor 类型检查。
  - **学什么**：`successor operand type #N` 报错的生成逻辑。
  - **和本章的关联**：`scf.yield` 类型不匹配和缺 yield 的报错都从这里来。

---

region 契约讲完了。下一章把“顺序循环”换成“并行 iteration space”：`scf.forall` 如何用 `shared_outs` 和 `scf.forall.in_parallel` 聚合结果，以及本版本的 `mapping` 语法。

→ [Ch 19 scf.forall/parallel：并行语义与 mapping](./19-scf-forall-and-parallel.md)
