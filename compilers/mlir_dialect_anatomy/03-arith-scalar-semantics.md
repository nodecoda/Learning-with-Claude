# Ch 03 arith：标量语义与 index/signless/overflow

> **目标**：把 `arith` 当成“标量语义层”来读。学完本章，你能解释 `i32` 为什么没有符号、`divsi`/`divui` 怎么分工、`overflow<nsw>` 改变了什么、`fastmath` 为什么危险、`index` 为什么不能当 `i64`；也能预测 `-canonicalize` 会折叠掉哪些 `arith` op。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

`arith` 是出现频率最高的方言。几乎每段 MLIR 都有 `arith.constant`、`arith.addi`、`arith.cmpi`。但“常见”不等于“简单”：

- 很多 bug 不是“加法写错了”，而是**符号解释错了**：`i32` 是 signless，`divsi` 和 `divui` 对同一串位模式给出不同结果。
- 很多优化 bug 不是 pattern 写错了，而是**overflow flag 给了错误假设**：`overflow<nsw>` 告诉优化器“不会溢出”，一旦溢出就是 poison。
- 很多 lowering 错误不是 pass 没跑，而是**`index` 和 `i64` 混用**：`index` 的位宽是 target-dependent。

一句话：**`arith` 不是数学库，它是标量语义的合同层。** 每个 flag 都是在告诉优化器“你可以假设什么”。

## 先建立直觉：`arith` 的 op 族

```text
arith
├── 整数算术   addi/subi/muli/divsi/divui/remsi/remui/ceildivsi/floordivsi
├── 浮点算术   addf/subf/mulf/divf/remf/negf/maxf/minf
├── 位运算     andi/ori/xori/shli/shrsi/shrui
├── 比较       cmpi/cmpf  → i1（或 vector/tensor of i1）
├── 选择       select     → 同 true/false 类型
├── cast       extsi/extui/trunci/sitofp/uitofp/fptosi/fptoui/index_cast/bitcast
└── 常量       constant
```

按语义分族之后，你会发现 `arith` 的 op 不多，但每个都有“类型约束 + flag”两层合同。本章重点讲四个最容易踩的：signless、index、overflow、fastmath。

## signless 整数：`i32` 没有符号

MLIR 的整数类型有三种 signedness：

```mlir
i32    // signless：没有符号语义
si32   // signed
ui32   // unsigned
```

`arith` 的大多数整数 op 只接受 **signless** 类型。源码依据：`ArithOps.td:193` 的 `Arith_IntBinaryOpWithOverflowFlags` 把操作数约束为 `Arith_SignlessIntegerOrIndexLike`；`ArithOps.td:159` 的 `SignlessFixedWidthIntegerLike` 排除 `index`，用于 cast。

### 符号由 op 决定，不由类型决定

同一串位模式 `0xFFFFFFFF`，在不同 op 下含义不同：

| op | 解释 | 结果 |
|---|---|---|
| `arith.divsi` | 有符号除法 | `-1 / 2 = 0`（向零截断） |
| `arith.divui` | 无符号除法 | `4294967295 / 2 = 2147483647` |
| `arith.remsi` | 有符号取余 | 符号跟被除数 |
| `arith.remui` | 无符号取余 | 结果非负 |
| `arith.cmpi slt` | 有符号比较 | `-1 < 0` 为 true |
| `arith.cmpi ult` | 无符号比较 | `0xFFFFFFFF < 0` 为 false |
| `arith.shrsi` | 算术右移 | 高位补符号位 |
| `arith.shrui` | 逻辑右移 | 高位补 0 |
| `arith.maxsi` / `maxui` | 有/无符号最大值 | 对负数结果不同 |
| `arith.extsi` / `extui` | 有/无符号扩展 | 对负数结果不同 |

本机实测：同样是比较 `-1` 和 `0`，`slt` 和 `ult` 折叠出相反的结果。

```mlir
func.func @signedness() -> (i1, i1) {
  %m1 = arith.constant -1 : i32
  %z = arith.constant 0 : i32
  %s = arith.cmpi slt, %m1, %z : i32
  %u = arith.cmpi ult, %m1, %z : i32
  return %s, %u : i1, i1
}
```

```bash
"$MLIR/mlir-opt" --canonicalize signedness.mlir
```

```text
module {
  func.func @signedness() -> (i1, i1) {
    %true = arith.constant true
    %false = arith.constant false
    return %true, %false : i1, i1
  }
}
```

`slt` 看到的是 `-1 < 0`（true）；`ult` 看到的是 `0xFFFFFFFF < 0`（false）。**同一个常量，两个谓词，两个答案。**

### 写代码时的判断顺序

1. 这个值是“有符号数”还是“无符号位模式”？
2. 如果是无符号，用 `divui`/`remui`/`shrui`/`cmpi ult`/`extui`。
3. 如果是有符号，用 `divsi`/`remsi`/`shrsi`/`cmpi slt`/`extsi`。
4. 如果只是位操作（and/or/xor），用 `andi`/`ori`/`xori`，它们不关心符号。

## `index`：不是 `i64`

`index` 是 target-dependent 的整数类型，专门表示“下标/尺寸”。它的位宽由数据布局决定，常见是 64 位，但**不保证**。

```mlir
%i = arith.index_cast %n : i32 to index
%j = arith.index_cast %i : index to i64
```

规则：

- `index` 不能直接和 `i32`/`i64` 做 `arith.addi`；类型不匹配。
- 在 `index` 和整数之间转换，用 `arith.index_cast`（有符号）或 `arith.index_castui`（无符号）。
- `memref` 的 shape、`tensor.dim`、`scf.for` 的边界都用 `index`。
- `index` 的位宽在 lowering 时才确定；不要假设它等于 `i64`。

本机实测：

```mlir
func.func @casts(%a: i8, %b: i32, %c: f32) -> (i32, index, i32) {
  %e = arith.extsi %a : i8 to i32
  %i = arith.index_cast %b : i32 to index
  %t = arith.fptosi %c : f32 to i32
  return %e, %i, %t : i32, index, i32
}
```

```text
%0 = arith.extsi %arg0 : i8 to i32
%1 = arith.index_cast %arg1 : i32 to index
%2 = arith.fptosi %arg2 : f32 to i32
```

三个 cast 各有合同：`extsi` 做符号扩展，`index_cast` 做位宽转换，`fptosi` 做浮点→有符号整数（截断方向由语义决定）。

## overflow flags：`nsw` / `nuw`

`arith.addi`/`subi`/`muli`/`shli` 支持 overflow flags：

```mlir
%0 = arith.addi %a, %b overflow<nsw> : i32
%1 = arith.addi %a, %b overflow<nuw> : i32
%2 = arith.addi %a, %b overflow<nsw, nuw> : i32
```

含义：

- `nsw` = **no signed wrap**：如果发生有符号溢出，结果是 poison。
- `nuw` = **no unsigned wrap**：如果发生无符号溢出，结果是 poison。
- 默认是 `none`；generic 形式会显式打印 `overflowFlags = #arith.overflow<none>`。

本机实测：

```mlir
func.func @ovf(%a: i32, %b: i32) -> i32 {
  %0 = arith.addi %a, %b overflow<nsw> : i32
  return %0 : i32
}
```

```bash
"$MLIR/mlir-opt" ovf.mlir --mlir-print-op-generic
```

```text
%0 = "arith.addi"(%arg0, %arg1) <{overflowFlags = #arith.overflow<nsw>}> : (i32, i32) -> i32
```

### 为什么 overflow flag 危险

它是在给优化器“授权”：

- 有了 `nsw`，优化器可以假设 `a + b - b == a`，即使 `a + b` 会溢出。
- 有了 `nuw`，优化器可以把 `a + b < a` 折叠成 false。
- 如果运行时真的溢出，结果是 poison；poison 会传播，最终可能变成任意值。

所以：**只在你能证明不会溢出时加 flag。** 加了 flag 再喂一个会溢出的输入，不是“结果不对”，是“整个程序进入未定义行为”。

### `exact` flag：除法/右移的“整除”承诺

`arith.divsi`/`divui`/`shrui`/`shrsi` 支持 `exact`：

```mlir
%0 = arith.divui %a, %b exact : i32
%1 = arith.shrui %a, %b exact : i32
```

含义：

- 除法：没有余数（`a % b == 0`）。
- 右移：被移出的位全是 0。

违反承诺 → poison。generic 形式打印成 unit attr：

```text
%0 = "arith.divui"(%arg0, %arg1) <{isExact}> : (i32, i32) -> i32
```

源码依据：`ArithOps.td:207` 的 `Arith_IntBinaryOpWithExactFlag` 把 `isExact` 声明为 `UnitAttr`。

## fastmath：浮点的“放宽合同”

`arith.addf`/`subf`/`mulf`/`divf`/`remf`/`negf`/`cmpf` 等支持 `fastmath`：

```mlir
%0 = arith.addf %a, %b fastmath<fast> : f32
%1 = arith.addf %a, %b fastmath<reassoc> : f32
%2 = arith.addf %a, %b fastmath<nnan, ninf> : f32
```

常见 flag：

| flag | 允许优化器假设 |
|---|---|
| `reassoc` | 加法/乘法可重结合 |
| `nnan` | 没有 NaN |
| `ninf` | 没有 Inf |
| `nsz` | 没有 ±0 的区别 |
| `arcp` | 允许倒数近似 |
| `contract` | 允许 FMA 收缩 |
| `afn` | 允许近似函数 |
| `fast` | 以上全部 |

本机实测：

```text
%2 = "arith.addf"(%arg2, %arg3) <{fastmath = #arith.fastmath<fast>}> : (f32, f32) -> f32
```

`fastmath<fast>` 不是“更快”，是“允许编译器改变浮点语义”。如果你的数值结果对 NaN/Inf/结合顺序敏感，不要加。

## `cmpi` / `cmpf`：谓词是合同的一部分

`cmpi` 的谓词（`ArithOps.td:1938` 的 ODS 描述）：

```text
eq, ne, slt, sle, sgt, sge, ult, ule, ugt, uge
```

`cmpf` 的谓词（`ArithOps.td:2018`）：

```text
false, oeq, ogt, oge, olt, ole, one, ord,
ueq, ugt, uge, ult, ule, une, uno, true
```

`o*` 是 ordered（NaN 参与比较时为 false），`u*` 是 unordered（NaN 参与比较时为 true）。这不是“命名风格”，是 IEEE 754 的 NaN 语义。

`cmpi` 返回 `i1`；对 vector/tensor，返回同 shape 的 `i1` 元素。generic 形式把谓词打成整数：

```text
%0 = "arith.cmpi"(%arg0, %arg1) <{predicate = 2 : i64}> : (i32, i32) -> i1
```

`2` 就是 `slt`。custom 形式用字符串是为了人读，底层还是 enum。

## `select`：条件必须是 `i1`

```mlir
%0 = arith.select %cond, %true_val, %false_val : i32
```

规则：

- `%cond` 必须是 `i1`（或 vector/tensor of `i1`）。
- `%true_val` 和 `%false_val` 类型必须相同。
- 结果是该类型。

canonicalize 会做这些折叠（`ArithOps.cpp:3289`）：

- `select true, %t, %f` → `%t`。
- `select false, %t, %f` → `%f`。
- `select %x, true, false` → `%x`（当类型是 `i1`）。
- `select (cmpi eq, %a, %b), %a, %b` → `%b`。

## canonicalize：arith 自己承认的等价

`arith` 的 fold 很积极。`AddIOp::fold`（`ArithOps.cpp:471`）至少做四件事：

- `addi(x, 0) -> x`
- `addi(subi(a, b), b) -> a`
- `addi(b, subi(a, b)) -> a`
- 常量折叠

`MulIOp::fold`（`ArithOps.cpp:686`）类似：`muli(x, 1) -> x`、`muli(x, 0) -> 0`、常量折叠。

本机实测：下面这段经过 `-canonicalize` 后只剩 `return %arg0`。

```mlir
func.func @folds(%x: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %a = arith.addi %x, %c0 : i32
  %m = arith.muli %a, %c1 : i32
  %c = arith.constant true
  %s = arith.select %c, %m, %x : i32
  return %s : i32
}
```

```text
module {
  func.func @folds(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
}
```

这就是“规范形式”：`addi 0`、`muli 1`、`select true` 都不该出现在稳定 IR 里。

## lowering：`arith` → LLVM

`convert-arith-to-llvm` 把每个 op 映射到 LLVM 指令。源码在 `mlir/lib/Conversion/ArithToLLVM/ArithToLLVM.cpp`。

| arith | LLVM | 备注 |
|---|---|---|
| `arith.addi` | `llvm.add` | 整数加法 |
| `arith.addf` | `llvm.fadd` | 浮点加法 |
| `arith.divsi` | `llvm.sdiv` | 有符号除法 |
| `arith.divui` | `llvm.udiv` | 无符号除法 |
| `arith.cmpi slt` | `llvm.icmp slt` | 谓词直接映射 |
| `arith.select` | `llvm.select` | 条件选择 |
| `arith.extsi` | `llvm.sext` | 符号扩展 |
| `arith.extui` | `llvm.zext` | 零扩展 |
| `arith.trunci` | `llvm.trunc` | 截断 |
| `arith.index_cast` | `llvm.sext`/`trunc` | 取决于 index 位宽 |
| `arith.constant` | `llvm.mlir.constant` | 常量 |

注意：`arith` 的 op 大多是 `Pure`，所以 CSE、fold、LICM 都能用；但 `overflow`/`fastmath`/`exact` 这些 flag 会改变“能不能优化”，不会改变 lowering 的目标指令（LLVM 侧有对应的 `nsw`/`nuw`/`fast` 标志）。

## 踩雷集锦

1. **把 `i32` 当有符号**：用 `divui` 处理负数会得到巨大正数；用 `cmpi ult` 比较负数会得到反直觉结果。
2. **`divsi` / `divui` 混用**：同一个位模式，两个 op 的结果不同；选错就是语义 bug。
3. **把 `index` 当 `i64`**：`index` 的位宽 target-dependent；跨类型必须 `index_cast`。
4. **滥用 `overflow<nsw>`/`<nuw>`**：一旦溢出就是 poison；不是“结果稍微不对”，是 UB。
5. **滥用 `fastmath<fast>`**：NaN/Inf/结合顺序都会变；数值敏感代码不要加。
6. **忘记 `select` 的条件必须是 `i1`**：`i32` 条件会过不了 verifier。
7. **把 `cmpi` 的结果当 `i32`**：它返回 `i1`；要转整数得 `arith.extui`。
8. **除零**：整数除零是未定义行为，不要依赖“会 trap”或“返回 0”。
9. **`remf` 的符号**：浮点取余的符号跟随被除数；不要按整数取余的直觉用。

## 动手练习

1. **符号对比**：跑本章的 `signedness.mlir`，确认 `slt` 折叠成 `true`、`ult` 折叠成 `false`。把 `-1` 改成 `1`，再跑一遍，观察结果。
2. **overflow flag**：写一个带 `overflow<nsw>` 的 `addi`，用 `--mlir-print-op-generic` 看 `overflowFlags`。再写一个不带 flag 的，对比 generic 输出。
3. **exact flag**：写 `arith.divui %a, %b exact : i32`，看 generic 里的 `isExact`。把 `exact` 去掉，对比。
4. **fastmath**：写 `arith.addf %a, %b fastmath<fast> : f32`，看 generic 里的 `#arith.fastmath<fast>`。再试 `fastmath<reassoc>`。
5. **cast 链**：把 `i8` 扩展到 `i32`，再 `index_cast` 到 `index`，再 `index_cast` 回 `i64`。每一步都需要哪个 op？为什么不能一步到位？
6. **找 lowering**：在 `ArithToLLVM.cpp` 里找 `AddIOp`、`CmpIOp`、`IndexCastOp` 的转换，确认本章的表。

## 本章重点整理

- **`i32` 是 signless**：符号由 op 决定；`divsi`/`divui`、`cmpi slt`/`ult`、`shrsi`/`shrui` 是成对的。
- **`index` 不是 `i64`**：target-dependent 位宽；跨类型用 `index_cast`。
- **overflow flag 是授权**：`nsw`/`nuw` 让优化器假设不溢出；违反就是 poison。
- **`exact` 是整除承诺**：除法无余数、右移移出位为 0；违反就是 poison。
- **`fastmath` 改变浮点语义**：不是单纯“更快”；NaN/Inf/结合顺序都可能变。
- **canonicalize 很积极**：`addi 0`、`muli 1`、`select true` 都会被折掉。

## 自我检核

- [ ] 能解释 `i32` 为什么没有符号，`divsi` 和 `divui` 的区别
- [ ] 能说出 `cmpi slt` 和 `cmpi ult` 对 `-1` 的不同结果
- [ ] 能解释 `index` 和 `i64` 的区别，以及什么时候必须 `index_cast`
- [ ] 能解释 `overflow<nsw>` 和 `overflow<nuw>` 的含义，以及为什么它们危险
- [ ] 能解释 `exact` flag 对除法和右移的承诺
- [ ] 能说出至少三个 `fastmath` flag 及其影响
- [ ] 能预测 `addi(x,0)`、`muli(x,1)`、`select true` 的 canonicalize 结果
- [ ] 能说出 `arith.cmpi` 返回什么类型

## 延伸阅读

- **[MLIR 官方文档：Arith Dialect](https://mlir.llvm.org/docs/Dialects/ArithOps/)**
  - **读哪里**：每个 op 的 summary 和 semantics；重点看 `cmpi`/`cmpf` 的谓词表。
  - **和本章的关联**：本章的 op 族表就是这份文档的源码版。

- **[MLIR 源码：`ArithOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)**
  - **读哪里**：`Arith_IntBinaryOpWithOverflowFlags:193`、`Arith_IntBinaryOpWithExactFlag:207`、`Arith_CmpIOp:1938`、`SelectOp:2071`。
  - **学什么**：类型约束、flag 的 ODS 声明、assemblyFormat。

- **[MLIR 源码：`ArithOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Arith/IR/ArithOps.cpp)**
  - **读哪里**：`AddIOp::fold:471`、`MulIOp::fold:686`、`SelectOp::fold:3289`。
  - **学什么**：哪些等价是方言自己承认的；折叠的合法性条件。

- **[LLVM IR 语言参考：`add`/`sdiv`/`udiv`/`icmp`](https://llvm.org/docs/LangRef.html)**
  - **读哪里**：`add` 的 `nsw`/`nuw`、`sdiv`/`udiv` 的 `exact`、`icmp` 的谓词。
  - **和本章的关联**：`arith` 的 flag 最终映射到这些 LLVM 标志；理解 LLVM 侧语义才能理解 `arith` 侧合同。

- **[What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)** — David Goldberg, 1991
  - **读哪里**：NaN、Inf、舍入、结合顺序。
  - **和本章的关联**：解释 `fastmath` 为什么不是“免费的加速”。

---

标量层读完了。下一章进入值语义世界：`tensor` 的 shape、DPS、`tensor.empty`，以及它为什么不是“分配”。

→ [Ch 04 tensor 类型系统与 Destination-Passing Style](./04-tensor-types-and-dps.md)
