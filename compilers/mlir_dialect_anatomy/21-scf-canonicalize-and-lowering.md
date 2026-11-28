# Ch 21 scf 的 canonicalize 与 lowering

> **目标**：能区分 `--canonicalize`（同方言局部改写）与 `--convert-scf-to-cf`（换方言）；能说明常量边界 `scf.for` 在 canonicalize 前后**不会**被展开；能逐块读懂 `scf.for` 的 CFG 产物，并把它接到 `--convert-cf-to-llvm` 直到 `llvm.func`。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

两个误解会直接导致错误的流水线设计：

1. **以为 `--canonicalize` 会把常量 trip count 的循环展开**。于是把“展开”交给 canonicalize，结果循环原样留在 IR 里。
2. **以为 `scf.for` 有直接的 LLVM 出口**。本构建没有 `--convert-scf-to-llvm`；必须 `scf → cf → llvm`。

这两个误解的共同根源，是把“同一方言内的改写”和“跨方言的转换”混成一件事。本章用真实输出把两者拆开：先看 canonicalize 对常量循环做了什么（答案是什么都不做），再看它真正会做的三类改写，最后走完 `scf → cf → llvm`。

## 先建立直觉：两条正交的轴

```text
   同方言改写（canonicalize）              跨方言转换（conversion）
   ─────────────────────────              ─────────────────────────
   scf.for ──► scf.for / scf.if            scf.for ──► cf.br / cf.cond_br
   （删冗余、折常量、单迭代内联）           （块结构重建、block args 承载值）
        │                                        │
        │ 不改变方言、不保证减少 op               │ 改变方言、必须覆盖所有 op
        ▼                                        ▼
   仍可再次 canonicalize                    必须一次降到目标方言
```

- `--canonicalize` 是 pattern 重写：只做“有收益且不增代码”的局部变换，跑完仍是 SCF。
- `--convert-scf-to-cf` 是 dialect conversion：把所有 SCF op 换成 CFG，跑完不允许残留 `scf.*`。
- 两者都不负责“展开循环”。展开是 `--affine-loop-unroll`（affine）或变换脚本的事，SCF 没有默认 unroll pass。

## 常量边界循环：canonicalize 前后形状不变

输入 `/tmp/mlir-anatomy/ch21/const.mlir`，trip count 是常量 4：

```mlir
func.func @const_loop() -> i32 {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %init = arith.constant 0 : i32
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (i32) {
    %v = arith.index_cast %i : index to i32
    %s = arith.addi %acc, %v : i32
    scf.yield %s : i32
  }
  return %r : i32
}
```

`实测` 前后对比：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch21/const.mlir
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch21/const.mlir
```

```text
  func.func @const_loop() -> i32 {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    %0 = scf.for %arg0 = %c0 to %c4 step %c1 iter_args(%arg1 = %c0_i32) -> (i32) {
      %1 = arith.index_cast %arg0 : index to i32
      %2 = arith.addi %arg1, %1 : i32
      scf.yield %2 : i32
    }
    return %0 : i32
  }
```

两次输出**结构逐条相同**（只有 SSA 打印名被归一化）。结论：

- `--canonicalize` 不会因为 `%c0/%c4/%c1` 是常量就展开循环。
- 也不会把 `scf.for` 折成 `1+2+3` 这类常量表达式。
- 想展开，需要显式的变换（affine unroll、transform 脚本或手写 rewrite），且要自己承担代码体积。

`源码依据`：`ForOp::getCanonicalizationPatterns`（`SCF.cpp:1077`）只注册了三类 pattern：`ForOpTensorCastFolder`（`SCF.cpp:1031`）、RegionBranch 通用 canonicalization、以及 `populateRegionBranchOpInterfaceInliningPattern`（`SCF.cpp:1085`）。没有 unroll pattern。

## canonicalize 真正会做的三类改写

### 1. trip count 0/1：内联循环体

`promoteIfSingleIteration`（`SCF.cpp:465`）的语义：trip count 为 0 时用 init 替换结果；为 1 时把循环体操作搬到父块，IV 替换为 lower bound，iter_args 替换为 init，结果替换为 `scf.yield` 的操作数。

`实测`（`/tmp/mlir-anatomy/ch21/one2.mlir`，两个函数分别是一迭代和零迭代）：

```bash
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch21/one2.mlir
```

```text
  func.func @one(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
  func.func @zero(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
```

一迭代的循环被完全消掉：`%arg0 + 0` 再被 arith folding 折回 `%arg0`。注意这是“单迭代内联 + 常量折叠”的组合，不是循环展开。

### 2. 未使用的 iter_arg：删除

`实测`（`/tmp/mlir-anatomy/ch21/unused.mlir`，两个 iter_args，第二个从不被读）：

```bash
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch21/unused.mlir
```

```text
    %0 = scf.for %arg1 = %c0 to %arg0 step %c1 iter_args(%arg2 = %c0_i32) -> (i32) {
      %1 = arith.index_cast %arg1 : index to i32
      %2 = arith.addi %arg2, %1 : i32
      scf.yield %2 : i32
    }
```

第二个 iter_arg（`%u`）连同它的 init 常量一起消失。这来自 RegionBranch 的 `RemoveDeadRegionBranchOpSuccessorInputs`（`SCF.cpp:1077` 注册）。

### 3. `tensor.cast` 贴着循环边界的折叠

`ForOpTensorCastFolder`（`SCF.cpp:1031`）处理 `iter_args` 的 init 来自 `tensor.cast`、结果又被 cast 回去的模式，把 cast 吸收进循环。这条只对 tensor 值生效，与本章的标量例子无关，但它解释了为什么真实流水线里 canonicalize 后的循环类型经常“变窄”。

### canonicalize 不会做的：LICM

循环不变量提升是独立 pass。`实测`（`/tmp/mlir-anatomy/ch21/licm.mlir`，循环体里 `%k * %k` 与 IV 无关）：

```bash
"$MLIR/mlir-opt" --canonicalize /tmp/mlir-anatomy/ch21/licm.mlir
"$MLIR/mlir-opt" --loop-invariant-code-motion /tmp/mlir-anatomy/ch21/licm.mlir
```

```text
# --canonicalize：mul 仍在循环体内
    %0 = scf.for %arg2 = %c0 to %arg0 step %c1 iter_args(%arg3 = %c0_i32) -> (i32) {
      %1 = arith.muli %arg1, %arg1 : i32
      %2 = arith.addi %arg3, %1 : i32

# --loop-invariant-code-motion：mul 被提到循环外
    %0 = arith.muli %arg1, %arg1 : i32
    %1 = scf.for %arg2 = %c0 to %arg0 step %c1 iter_args(%arg3 = %c0_i32) -> (i32) {
      %2 = arith.addi %arg3, %0 : i32
```

所以“canonicalize 会做 LICM”是错的；它只做注册过的 pattern。

## `--convert-scf-to-cf` 的精确产物

对同一个 `const.mlir` 跑转换：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf /tmp/mlir-anatomy/ch21/const.mlir
```

```text
  func.func @const_loop() -> i32 {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %c0_i32 = arith.constant 0 : i32
    cf.br ^bb1(%c0, %c0_i32 : index, i32)
  ^bb1(%0: index, %1: i32):  // 2 preds: ^bb0, ^bb2
    %2 = arith.cmpi slt, %0, %c4 : index
    cf.cond_br %2, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %3 = arith.index_cast %0 : index to i32
    %4 = arith.addi %1, %3 : i32
    %5 = arith.addi %0, %c1 overflow<nsw> : index
    cf.br ^bb1(%5, %4 : index, i32)
  ^bb3:  // pred: ^bb1
    return %1 : i32
  }
```

四个结构事实：

1. 入口只留一个 `cf.br`，把 lower bound 和 init 传给头块。
2. 头块两个 block args：IV 与累加值；比较用 `slt`（`scf.for` 默认有符号解释）。
3. 体块末尾先算 `%iv + %step`，溢出标记是 `nsw`；再 `cf.br` 回头块，传“新 IV + 新累加值”。
4. 出口块直接 `return %1`——`scf.for` 的结果被替换成头块参数去掉 IV（`SCFToControlFlow.cpp:405`）。

即使 trip count 是常量 4，产物仍是循环，不是四份体。转换只负责结构，不负责展开。零迭代由头块第一次比较直接走出口处理，不需要额外 guard（`scf.for` 语义允许 `max(0, ...)`）。

op 语义族表：

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 结构化循环 | `scf.for` / `scf.while` / `scf.forall` | 单块 region，IV/iter_args 为块参数 | `--convert-scf-to-cf`、loop 变换 |
| 结构化分支 | `scf.if` / `scf.index_switch` | 条件执行，结果为 join 块参数 | `--convert-scf-to-cf` |
| region 终止符 | `scf.yield` / `scf.condition` | 把值交给父 op 的下一轮或结果 | 父 op 语义 |
| CFG 分支 | `cf.br` / `cf.cond_br` / `cf.switch` | 显式跳转，操作数 = 目标块实参 | `--convert-cf-to-llvm` |
| 循环后置算术 | `arith.cmpi` / `arith.addi`（带 `nsw`/`nuw`） | 条件与步进 | LLVM `icmp`/`add` |
| LLVM 终止符 | `llvm.br` / `llvm.cond_br` / `llvm.return` | CFG 的最终形态 | `mlir-translate`、后端 |

## 接 `--convert-cf-to-llvm`：类型边界与完整链

只跑 `--convert-cf-to-llvm` 时，`cf` 变 `llvm.br`，但 `index` 需要变成 `i64`，于是插入 `builtin.unrealized_conversion_cast`：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf --convert-cf-to-llvm \
  /tmp/mlir-anatomy/ch21/const.mlir
```

```text
    %0 = builtin.unrealized_conversion_cast %c0 : index to i64
    llvm.br ^bb1(%0, %c0_i32 : i64, i32)
  ^bb1(%1: i64, %2: i32):
    %3 = builtin.unrealized_conversion_cast %1 : i64 to index
    %4 = arith.cmpi slt, %3, %c4 : index
    llvm.cond_br %4, ^bb2, ^bb3
```

- `cf.br` → `llvm.br`、`cf.cond_br` → `llvm.cond_br`（`ControlFlowToLLVM.cpp:153`、`:180`）。
- `index` 的 ABI 是 `i64`，但 `arith` 还没转换，所以边界处用 unrealized cast 顶着。

补齐 `func`/`arith` 并 reconcile，才得到干净的 LLVM：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf --convert-cf-to-llvm \
  --convert-func-to-llvm --convert-arith-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch21/const.mlir
```

```text
  llvm.func @const_loop() -> i32 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    %1 = llvm.mlir.constant(4 : i64) : i64
    %2 = llvm.mlir.constant(1 : i64) : i64
    %3 = llvm.mlir.constant(0 : i32) : i32
    llvm.br ^bb1(%0, %3 : i64, i32)
  ^bb1(%4: i64, %5: i32):
    %6 = llvm.icmp "slt" %4, %1 : i64
    llvm.cond_br %6, ^bb2, ^bb3
  ^bb2:
    %7 = llvm.trunc %4 : i64 to i32
    %8 = llvm.add %5, %7 : i32
    %9 = llvm.add %4, %2 overflow<nsw> : i64
    llvm.br ^bb1(%9, %8 : i64, i32)
  ^bb3:
    llvm.return %5 : i32
  }
```

注意 `%7 = llvm.trunc`：`arith.index_cast index to i32` 在 LLVM 层变成 `i64 → i32` 截断。这条转换由 `--convert-arith-to-llvm` 完成，不是 CF 转换的职责。

降级契约表：

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| canonicalize 只做注册过的 pattern | `getCanonicalizationPatterns`（`SCF.cpp:1077`） | 期望的展开/提升不会发生 | 先 `--help` 确认没有对应 pass |
| 单迭代循环可被内联 | `promoteIfSingleIteration`（`SCF.cpp:465`） | 手工展开反而引入重复代码 | trip count 是否为 1 |
| 未使用 iter_arg 可删 | RegionBranch canonicalization | 循环签名比预期长 | `scf.yield` 是否真的用到该值 |
| `--convert-scf-to-cf` 不残留 `scf.*` | dialect conversion（`SCFToControlFlow.cpp:740`） | 下游 LLVM 转换报未知 op | 产物里 grep `scf.` |
| 转换后结果来自头块参数 | `ForLowering`（`SCFToControlFlow.cpp:405`） | 误以为结果来自 `return` | 出口块读的是哪个 block arg |
| `cf → llvm` 只处理 `cf` | `ControlFlowToLLVM.cpp:153` | 残留 `func`/`arith`/unrealized cast | 产物里 grep `func.`、`arith.` |
| `index` ABI 为 `i64` | LLVM type converter | 出现 `unrealized_conversion_cast` | 是否跑了 `--convert-arith-to-llvm` |
| 完整链需要 reconcile | `--reconcile-unrealized-casts` | `mlir-translate` 拒绝 unrealized cast | 最后一遍 pass |

## `scf.forall` 的出口

`scf.forall` 有多个出口，选哪个决定了“并行”是否被保留。`实测` 同一个 memref 写入（`/tmp/mlir-anatomy/ch21/forall.mlir`）：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf /tmp/mlir-anatomy/ch21/forall.mlir
"$MLIR/mlir-opt" --scf-forall-to-for /tmp/mlir-anatomy/ch21/forall.mlir
"$MLIR/mlir-opt" --scf-forall-to-parallel /tmp/mlir-anatomy/ch21/forall.mlir
```

三条产物的关键行：

```text
# --convert-scf-to-cf：串行 CFG 循环
  cf.br ^bb1(%c0_0 : index)
^bb1(%0: index):
  %1 = arith.cmpi slt, %0, %c4_1 : index
  cf.cond_br %1, ^bb2, ^bb3

# --scf-forall-to-for：变成一个 scf.for
  scf.for %arg1 = %c0_0 to %c4_1 step %c1_2 {
    memref.store %cst, %arg0[%arg1] : memref<4xf32>
  }

# --scf-forall-to-parallel：变成 scf.parallel
  scf.parallel (%arg1) = (%c0_0) to (%c4_1) step (%c1_2) {
    memref.store %cst, %arg0[%arg1] : memref<4xf32>
    scf.reduce
  }
```

选择规则：

| 出口 | 保留的语义 | 适用场景 |
| --- | --- | --- |
| `--convert-scf-to-cf` | 串行 CFG，无并行信息 | 只想尽快到 LLVM |
| `--scf-forall-to-for` | 串行 `scf.for` | 下游只认 `scf.for` |
| `--scf-forall-to-parallel` | `scf.parallel`，可继续 reductions | 还要做并行 lowering |
| `--convert-scf-to-openmp` | OpenMP 并行 + workshare | CPU 多线程 |
| `--convert-scf-to-spirv` | SPIR-V 结构 | GPU（本机未验证，guided） |

`scf.forall` 带 `shared_outs` 时不能直接 `--convert-scf-to-cf`：

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf /tmp/mlir-anatomy/ch21/forall_outs.mlir
```

```text
error: failed to legalize operation 'scf.forall' that was explicitly marked illegal
```

先走 `--scf-forall-to-parallel`，或把输出改写成 `tensor.parallel_insert_slice` 形态再降。

GPU 路线要经过 mapped `scf.parallel`：`scf.forall` → `--scf-forall-to-parallel` → `--convert-parallel-loops-to-gpu` → `--gpu-kernel-outlining` → `--convert-gpu-to-nvvm`。本 MLIR 构建未注册 NVPTX target，nvvm 之后标 guided。

## 踩雷集锦

1. **以为 canonicalize 会展开常量 trip count 循环**：前后字节相同；展开要用显式 unroll/transform。
2. **以为 canonicalize 会做 LICM**：不变量仍在体内；用 `--loop-invariant-code-motion`。
3. **找 `--convert-scf-to-llvm`**：不存在。必须 `--convert-scf-to-cf` 再 `--convert-cf-to-llvm`。
4. **只跑 `--convert-cf-to-llvm` 就交给 `mlir-translate`**：残留 `arith`/`func`/unrealized cast，翻译失败。
5. **以为单迭代循环会保留**：`promoteIfSingleIteration` 会把它内联掉，调试时看不到循环。
6. **先 `--convert-cf-to-llvm` 再 `--convert-scf-to-cf`**：顺序反了，SCF 没被转换，最后仍有 `scf.*`。
7. **对 `forall` 直接 `--convert-scf-to-cf` 还期待并行**：产物是串行 CFG 循环。
8. **忘了 `nsw` 的含义**：`scf.for` 的无溢出契约被编码进 `arith.addi overflow<nsw>`；手写 CFG 时丢掉它，优化器就少一个事实。
9. **把 canonicalize 当“清理一切”**：它只跑注册 pattern，不做全局 DCE/内联/LICM 的组合。

## 动手练习

1. **复现否定结论**：对 `const.mlir` 分别跑 `--canonicalize`、`--canonicalize --cse`、`--scf-for-loop-canonicalization`，用 `diff` 证明三者都不展开。
2. **造单迭代/零迭代**：把 upper bound 改成常量 1 和 0，观察循环消失；解释结果为什么等于 init（或 init+0）。
3. **手算 CFG**：在 `--convert-scf-to-cf` 产物上标出每个 block arg 的来源，核对回边实参顺序是 `(iv+step, yielded...)`。
4. **补全 LLVM 链**：先只跑 `cf-to-llvm`，把 unrealized cast 数出来；再加 `func`/`arith`/reconcile，确认 cast 归零。

## 本章重点整理

- **canonicalize 与 lowering 正交**：前者同方言局部改写，后者跨方言重建结构。
- **常量边界不触发展开**：`scf.for` 前后形状不变，展开是显式决策。
- **canonicalize 会做的**：0/1 迭代内联、未用 iter_arg 删除、tensor cast 折叠。
- **canonicalize 不会做 LICM**：提升是 `--loop-invariant-code-motion`。
- **CFG 产物固定四块**：entry、header、body、exit；头块参数 = IV + loop-carried。
- **步进带 `nsw`**：`scf.for` 的无溢出契约被保留到 arith。
- **`cf → llvm` 不是终点**：还要 `func`/`arith` 转换与 reconcile，`index` 走 `i64`。
- **forall 出口要选**：串行 CFG、`scf.for`、`scf.parallel`、OpenMP、SPIR-V 各有语义代价。

## 自我检核

- [ ] 能用一句话说清 canonicalize 与 convert 的区别
- [ ] 能预测常量 trip count 循环在 `--canonicalize` 后是否变化
- [ ] 能列出 canonicalize 对 `scf.for` 真正会做的三类改写
- [ ] 能画出 `--convert-scf-to-cf` 的四个块并标出 block args
- [ ] 能解释 `overflow<nsw>` 从哪来、为什么重要
- [ ] 能说明 `--convert-cf-to-llvm` 后为什么还有 unrealized cast
- [ ] 能写出完整 `scf → cf → llvm` 命令链
- [ ] 能说出 `scf.forall` 至少三个出口及各自语义

## 延伸阅读

- **[MLIR 官方文档：SCF Dialect](https://mlir.llvm.org/docs/Dialects/SCFDialect/)**
  - **读哪里**：`scf.for` 的 trip count 语义、`scf.yield`、`scf.condition`。
  - **和本章的关联**：第 2、4 节的语义都以此为准。

- **[MLIR 源码：`SCF.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/SCF/IR/SCF.cpp)**
  - **读哪里**：`ForOpTensorCastFolder:1031`、`ForOp::getCanonicalizationPatterns:1077`、`promoteIfSingleIteration:465`。
  - **学什么**：canonicalize 到底注册了哪些 pattern。

- **[MLIR 源码：`SCFToControlFlow.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/SCFToControlFlow/SCFToControlFlow.cpp)**
  - **读哪里**：`ForLowering:330`、`IfLowering:409`、`WhileLowering:585`、`ForallLowering:735`。
  - **学什么**：块结构、block args、结果替换的精确做法。

- **[MLIR 源码：`ControlFlowToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.cpp)**
  - **读哪里**：`BranchOpLowering:153`、`CondBranchOpLowering:180`。
  - **学什么**：`cf` 到 `llvm.br`/`llvm.cond_br` 的映射。

- **[MLIR 源码：`SCFOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td)**
  - **读哪里**：`ForOp:157`、`IfOp:718`、`WhileOp:1021`、`YieldOp:1242`、`ConditionOp:57`。
  - **学什么**：region 数量、终止符、结果语义的 ODS 定义。

---

SCF 的 canonicalize 与 lowering 走完了。下一章进入 SIMD：vector 类型、`vector.transfer_read/write`、`permutation_map` 与 `in_bounds`。

→ [Ch 22 vector 类型与 transfer_read/write](./22-vector-types-and-transfer.md)
