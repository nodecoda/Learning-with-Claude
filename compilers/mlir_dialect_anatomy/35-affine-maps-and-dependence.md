# Ch 35 AffineMap、IntegerSet 与依赖分析

> **目标**：能说清 `AffineMap` 的 dims/symbols/results 三组数字谁管什么；能读写 `(d0)[s0] -> (...)` 形式的 map，并用组合、`inversePermutation`、常量求值解释索引折叠；能手写 `affine.if` 并用 `--lower-affine` 读出对应的 `arith.cmpi`/`scf.if`；能用 distance/direction vector 判定 RAW/WAR/WAW，并从 `--test-memref-dependence-check` 的真实输出反推距离。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

> **证据**：`实测` 为本次会话真实命令与输出；`文件:行号` 为已核对源码；需要真实设备或本构建未注册的 pass 时标 `guided`。

## 为什么需要这个？

affine 方言的卖点是**编译期可判定**：索引是迭代变量的仿射函数，循环边界是多面体，依赖问题可以化成 Presburger 算术。这个承诺落在两个数据结构上：

1. `AffineMap`：把迭代空间映射到地址或另一组索引。`linalg` 的 `indexing_maps`、`vector.transfer` 的 `permutation_map`、affine 的内存访问，底层都是它。
2. `IntegerSet`：描述可行域，是 `affine.if` 的条件，也是依赖分析里的约束系统。

依赖分析则是这两者的消费者：判断“两次访问会不会碰同一地址”，决定 tile 能不能切、fusion 能不能做、循环能不能并行。你会在 `transform.structured.tile_using_for` 的合法性检查、`--affine-loop-fusion` 的拒绝理由、以及向量化的 mask 生成里反复遇到它。

读懂本章，才能回答三个具体问题：

- 这个 map 的 `d0` 和 `s0` 分别是谁？写错了为什么 verifier 不报而结果错？
- `affine.if` 降到 `scf.if` 后，条件表达式长什么样？
- 依赖距离 `[1, 1]` 是元素距离还是迭代距离？

| 概念 | API | 用途 |
| --- | --- | --- |
| `AffineMap` | `AffineMap::get` / `compose` / `inversePermutation` | 索引计算、索引映射求逆 |
| `IntegerSet` | `IntegerSet::get` / `isEmptyIntegerSet` | `affine.if` 条件、可行域 |
| 依赖 | `MemRefAccess` / `checkMemrefAccessDependence` | tile/fusion/并行的合法性 |

## 先建立直觉：三张表描述一个循环

以 `C[i][j] += A[i][k] * B[k][j]` 的内层为例：

```text
iteration space                access function              memory
(i, j, k)  ──────────────►  (i, k) -> (i * N + k)   ──►  A[addr]
     │                              AffineMap
     │
     ├── 可行域: 0 <= i < M, 0 <= j < N, 0 <= k < K   ──►  IntegerSet
     │
     └── 两次迭代访问同一地址?
             store C[i][j] @ iter (i,j)  ─┐
             load  C[i][j] @ iter (i',j') ─┴─►  dependence
                                              distance = (i-i', j-j')
                                              direction = sign(...)
```

三个对象各管一件事：**map 管“地址怎么算”，set 管“哪些迭代合法”，依赖管“两个迭代是否冲突”**。依赖不是新数据结构，它就是两个访问 map 的像集求交，再加上迭代顺序约束。

## AffineMap：dims、symbols、results

`AffineMap` 由三组数字和一个表达式列表构成（`AffineMap.h:46`）：

| 组成 | 含义 | 绑定来源 | 例子 |
| --- | --- | --- | --- |
| dims (`d0…`) | 迭代变量，随循环改变 | `affine.for` 的 IV、affine scope 内的 block arg | `(d0, d1) -> (d0 * 4 + d1)` |
| symbols (`s0…`) | 区域内**不变**的值 | 函数参数、外层不变值 | `(d0)[s0] -> (d0 + s0)` |
| results | 输出的仿射表达式个数 | map 的右端 | `(d0, d1) -> (d1, d0)` 有 2 个 |

构造入口是 `AffineMap::get(dimCount, symbolCount, results, ctx)`（`AffineMap.h:58/63/68`）。`实测`：写一个小 C++ 程序直接打印 map 的元数据（编译命令见本章末）。

```text
m: (d0, d1) -> (d1 * 8 + d0)  dims=2 syms=0 results=1 perm=0
  apply(2,3) = 26
swap: (d0, d1) -> (d1, d0)  dims=2 syms=0 results=2 perm=1
inversePermutation(swap): (d0, d1) -> (d1, d0)  dims=2 syms=0 results=2 perm=1
m3.compose(m2): (d0) -> (d0 * 2 + 1)  dims=1 syms=0 results=1 perm=0
sym: (d0)[s0] -> (d0 * 4 + s0 * 2 + 1)  dims=1 syms=1 results=1 perm=0
```

注意 `swap` 的 `results=2`：多结果 map 是索引映射的常态。反过来，`affine.apply` 只接受**单结果** map，`AffineOps.td:53-57` 写得很明确：“the affine mapping has to be one-dimensional, and so the `affine.apply` operation always returns one value”。`实测` 写多结果会直接失败：

```text
error: 'affine.apply' op requires one result
note: see current operation: %0:2 = "affine.apply"(%arg0, %arg1)
      <{map = affine_map<(d0, d1) -> (d1, d0)>}> : (index, index) -> (index, index)
```

这个报错来自通用的 `HasOneResult` 校验（`Operation.cpp:1032`），不是 Affine 方言自己写的，所以在别处看到同一句话不要意外。

### 手写与降级：map 只剩算术

`实测` 输入（`/tmp/mlir-anatomy/ch35/apply.mlir`，节选）：

```mlir
func.func @apply_sym(%i: index, %s: index) -> index {
  %0 = affine.apply affine_map<(d0)[s0] -> (d0 * 2 + s0 + 1)>(%i)[%s]
  return %0 : index
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --lower-affine /tmp/mlir-anatomy/ch35/apply.mlir
```

`实测` 输出（节选）：

```text
func.func @apply_sym(%arg0: index, %arg1: index) -> index {
  %c2 = arith.constant 2 : index
  %0 = arith.muli %arg0, %c2 overflow<nsw> : index
  %1 = arith.addi %0, %arg1 : index
  %c1 = arith.constant 1 : index
  %2 = arith.addi %1, %c1 : index
  return %2 : index
}
```

结论：dims 变成操作数，symbols 也是操作数，**区别只在语义和验证规则**，降级后都是 `index` 值。`--lower-affine` 之后没有 map 可看，调试要在 lower 之前做。

### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| 操作数个数 = dims + symbols | parser/verifier，`AffineOps.cpp:566` | `dimension or symbol index mismatch` | 数 map 左端的 `(d…)[s…]` |
| `affine.apply` 的 map 只能 1 个 result | `AffineOps.td:53-57` + `HasOneResult` | `requires one result` | 多结果改用多值 op 或拆成多个 apply |
| 索引表达式必须仿射 | verifier | `non-affine expression: at least one of the multiply operands has to be either a constant or symbolic` | 乘法至多一个非常量因子 |
| symbol 必须是 affine scope 内的有效符号 | verifier | `operand cannot be used as a symbol` | 用循环外的不变量或函数参数 |
| `AffineMap::compose(values)` 只吃无符号 map | `AffineMap.cpp:596` assert | assertions 构建直接 abort | 有 symbol 用 `partialConstantFold` |

`AffineMap` 的消费者不止 affine 方言：

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 索引计算 | `affine.apply` | map + SSA → 单值 | 循环边界、地址计算 |
| 内存访问 | `affine.load` / `affine.store`（`AffineOps.td:509/885`） | memref + 索引 map → 元素 | `--lower-affine`、依赖分析 |
| 结构化 op | `linalg.*` 的 `indexing_maps` | 多结果 map 描述循环↔张量 | tiling、fusion、vectorization |
| 向量传输 | `vector.transfer_read/write` 的 `permutation_map` | 投影置换 map | vector lowering |
| 分析 | `MemRefAccess` / `AffineValueMap` | 访问关系 = map ∘ 域 | dependence、fusion 合法性 |

## 组合、inversePermutation 与 apply

### compose：把两个 apply 压成一个

`AffineMap::compose(AffineMap map)` 返回 `this ∘ map`：`this` 的每个 dim 用 `map` 的 result 替换（`AffineMap.h:336-353`）。前置条件是 `this.getNumDims() == map.getNumResults()`；结果的 dims 来自 `map`，symbols 是 `this` 的 symbols 拼上 `map` 的 symbols。

`实测` 两段 `affine.apply` 串起来，跑 `--canonicalize`：

```mlir
func.func @compose(%i: index) -> index {
  %0 = affine.apply affine_map<(d0) -> (d0 * 2)>(%i)
  %1 = affine.apply affine_map<(d0) -> (d0 + 1)>(%0)
  return %1 : index
}
```

```text
#map = affine_map<()[s0] -> (s0 * 2 + 1)>
func.func @compose(%arg0: index) -> index {
  %0 = affine.apply #map()[%arg0]
  return %0 : index
}
```

两个 map 合成了一个：`(d0*2)` 代入 `(d0+1)` 得到 `s0*2+1`。注意结果里 `d0` 变成了 `s0`——合并后没有真正的循环维，canonicalizer 把剩下的输入降级成 symbol。这是合法且常见的形态，不要以为“必须全是 dim”。

### inversePermutation：置换 map 的逆

`inversePermutation(map)`（`AffineMap.h:541`）只对**置换**（每个 result 是互不重复的 dim，且无符号/常量）返回逆；其它 map 返回空 map。`实测` 用 `getPermutationMap({1, 0})` 造 `(d0,d1) -> (d1,d0)`，它的逆还是自己：

```text
swap: (d0, d1) -> (d1, d0)  dims=2 syms=0 results=2 perm=1
inversePermutation(swap): (d0, d1) -> (d1, d0)  dims=2 syms=0 results=2 perm=1
```

用途：给定 `memref` 的索引 map，反推“哪个迭代访问这个元素”；tiling/fusion 在重排循环时需要它，`vector.transfer` 在判断 `permutation_map` 是否可逆时也用它。对非置换 map（例如带 `* 8` 的 row-major 展平）不要调用后假设有结果，先 `isPermutation()`。

### apply：常量求值

`AffineMap::compose(ArrayRef<int64_t>)`（`AffineMap.h:357`）把常量代入并返回结果列表，用于编译期折叠。`实测` 上文的 `m`：

```text
m: (d0, d1) -> (d1 * 8 + d0)
  apply(2,3) = 26
```

它有一个硬前提：map 必须**没有 symbol**。`AffineMap.cpp:595-596` 是

```cpp
SmallVector<int64_t, 8> AffineMap::compose(ArrayRef<int64_t> values) const {
  assert(getNumSymbols() == 0 && "Expected symbol-less map");
```

`实测` 对带 `[s0]` 的 map 调用，assertions 构建直接 abort：

```text
mapapi: AffineMap.cpp:596: ... Assertion `getNumSymbols() == 0 && "Expected symbol-less map"' failed.
```

带 symbol 的常量折叠走 `partialConstantFold(ArrayRef<Attribute>, ...)`（`AffineMap.h:335`），它保留 symbol 结构。

map 的常量折叠在 op 层同样生效。`实测`：

```mlir
%c3 = arith.constant 3 : index
%c5 = arith.constant 5 : index
%0 = affine.apply affine_map<(d0)[s0] -> (d0 * 4 + s0 * 2 + 1)>(%c3)[%c5]
```

`--canonicalize` 后只剩 `%c23 = arith.constant 23 : index`（3×4 + 5×2 + 1）。

编译命令（可复现上文全部 C++ 输出）：

```bash
cd /tmp/mlir-anatomy/ch35
clang++ -std=c++17 -fno-exceptions \
  -I/home/ubuntu/llvm/llvm-project/mlir/include \
  -I/home/ubuntu/llvm/builds/pr-ctpop/tools/mlir/include \
  -I/home/ubuntu/llvm/llvm-project/llvm/include \
  -I/home/ubuntu/llvm/builds/pr-ctpop/include \
  mapapi.cpp -L/home/ubuntu/llvm/builds/pr-ctpop/lib \
  -lMLIRIR -lMLIRSupport -lLLVMSupport \
  -Wl,-rpath,/home/ubuntu/llvm/builds/pr-ctpop/lib -o mapapi
./mapapi
```

## IntegerSet 与 affine.if

### IntegerSet 的结构

`IntegerSet` 是“dims + symbols + 一组约束 + 每条约束是否等式”的四元组（`IntegerSet.h:44`）。构造入口 `IntegerSet::get(dimCount, symbolCount, constraints, eqFlags)`（`IntegerSet.h:51`）；查询有 `getNumDims/getNumSymbols/getNumConstraints/getNumEqualities/getNumInequalities`（`IntegerSet.h:80-85`），`isEmptyIntegerSet()` 判断是否无解（`IntegerSet.h:64`）。

`实测` 打印上一节同一个程序里的 set：

```text
set: (d0, d1)[s0] : (d0 >= 0, d1 >= 0, d0 + d1 - s0 == 0)  dims=2 syms=1 constraints=3 eq=1 ineq=2 empty=0
```

三个约束、其中 1 个等式：`eqFlags` 就是 `{false, false, true}`。语义是**合取**——所有约束同时成立；没有 `or`。需要析取时用嵌套 `affine.if`，或者把两个 set 分开写。

文本语法 `affine_set<...>` 里的写法与 C++ 一致，`>=`、`==`、`mod`、`floordiv` 都允许，但必须保持仿射（除法只能除以常量）。

### affine.if：带整数集的守卫

语法（`AffineOps.td:353`）：

```mlir
%r = affine.if #set(%dim_operands)[%sym_operands] -> f32 {
  affine.yield %then_value : f32
} else {
  affine.yield %else_value : f32
}
```

- 条件由 IntegerSet 表示，`AffineOps.td:372` 的原话是“a conjunction of affine constraints”。
- 没有结果时可以省略 `affine.yield`（隐式终止符）；有结果时两个 region 都必须 yield，类型要对上。
- `else` 可省，但**有结果时不能省**。

`实测`（`/tmp/mlir-anatomy/ch35/affine_if.mlir`，节选）：

```mlir
#set = affine_set<(d0, d1)[s0] : (d0 >= 0, d1 >= 0, d0 + d1 - s0 == 0)>

func.func @guard(%i: index, %j: index, %n: index) -> f32 {
  %zero = arith.constant 0.0 : f32
  %r = affine.if #set(%i, %j)[%n] -> f32 {
    %one = arith.constant 1.0 : f32
    affine.yield %one : f32
  } else {
    affine.yield %zero : f32
  }
  return %r : f32
}
```

```bash
"$MLIR/mlir-opt" --lower-affine /tmp/mlir-anatomy/ch35/affine_if.mlir
```

`实测` 输出（节选）：

```text
%c0 = arith.constant 0 : index
%0 = arith.cmpi sge, %arg0, %c0 : index
%1 = arith.cmpi sge, %arg1, %c0 : index
%2 = arith.andi %0, %1 : i1
%3 = arith.addi %arg0, %arg1 : index
%c-1 = arith.constant -1 : index
%4 = arith.muli %arg2, %c-1 overflow<nsw> : index
%5 = arith.addi %3, %4 : index
%6 = arith.cmpi eq, %5, %c0 : index
%7 = arith.andi %2, %6 : i1
%8 = scf.if %7 -> (f32) { ... } else { ... }
```

三条约束变成三个比较 + 两次 `arith.andi`，整个 set 变成一个 `i1` 喂给 `scf.if`。等式 `d0 + d1 - s0 == 0` 被改写成 `d0 + d1 + (-1)*s0 == 0`：solver 只做加法和常量乘。

`mod` 的条件会多一层。`实测` `affine_set<(d0) : (d0 mod 4 == 0)>(%i)` 的降级：

```text
%c4 = arith.constant 4 : index
%0 = arith.remsi %arg0, %c4 : index
%1 = arith.cmpi slt, %0, %c0 : index
%2 = arith.addi %0, %c4 : index
%3 = arith.select %1, %2, %0 : index
%4 = arith.cmpi eq, %3, %c0 : index
scf.if %4 { ... }
```

`remsi` 是截断取余，`mod` 要的是 floor 语义，所以补了 `select` 把负余数加回一个周期。这条链是 `--lower-affine` 生成的，不是 canonicalize；读产物时不要以为是冗余代码。

## 依赖：RAW / WAR / WAW 与 distance/direction vector

### 三种依赖

依赖是“两条访问 + 一对迭代”的关系。以单层循环 `for i` 和数组 `a[i]` 为例：

| 类型 | 程序顺序 | 迭代关系 | 例子（距离 +1） | 方向 |
| --- | --- | --- | --- | --- |
| RAW（flow，真依赖） | 先写后读 | 读发生在**后面**的迭代 | `a[i+1] = a[i]` | `>` |
| WAR（anti，反依赖） | 先读后写 | 写发生在**后面**的迭代 | `v = a[i+1]; a[i] = v` | `>` |
| WAW（output，输出依赖） | 先写后写 | 两个写落在同一地址 | `a[i] = c; a[i+1] = c` | `>` |
| RAR（input） | 先读后读 | 不构成依赖 | `x = a[i]; y = a[i]` | 无 |

只有写参与的三种才限制重排：RAW 阻止“读提前到写之前”，WAR/WAW 阻止“写提前”或“两次写交换”。RAR 随便并行——`--test-memref-dependence-check` 默认 `allowRAR=false`（`AffineAnalysis.h:177`），所以它根本不报告 RAR（`AffineAnalysis.cpp:649-651` 的提前返回）。

### distance 与 direction

- **distance vector**：每个公共循环层上，两次访问的迭代差。是整数或整数区间。
- **direction vector**：把 distance 按符号压成 `<` / `=` / `>` / `*`（未知）。

`实测`（`/tmp/mlir-anatomy/ch35/dep5.mlir`）：

```mlir
func.func @raw(%a: memref<16xf32>) {
  affine.for %i = 0 to 15 {
    %v = affine.load %a[%i] : memref<16xf32>
    affine.store %v, %a[%i + 1] : memref<16xf32>
  }
  return
}
```

```bash
"$MLIR/mlir-opt" --test-memref-dependence-check /tmp/mlir-anatomy/ch35/dep5.mlir 2>&1 >/dev/null \
  | grep remark | grep -v false
```

`dep5.mlir` 里是三个同构函数（`@raw`/`@war`/`@waw`），访问编号在整份文件内累计，所以从 1 开始。`实测` 输出（三条分别是 RAW、WAR、WAW）：

```text
dep5.mlir:4:5: remark: dependence from 1 to 0 at depth 1 = [1, 1]
dep5.mlir:11:10: remark: dependence from 2 to 3 at depth 1 = [1, 1]
dep5.mlir:21:5: remark: dependence from 5 to 4 at depth 1 = [1, 1]
```

`[1, 1]` 是“该层上 distance 的下界与上界”，不是方向向量。方向要自己读：`[1,1]` → `>`，`[0,0]` → `=`，`[lb,ub]` 跨零 → `*`。数值是**迭代差**，不是元素差：`实测` 把索引改成 stride 2（`a[i*2]` 与 `a[i*2+2]`）仍然得到 `[1, 1]`，因为地址差 2 个元素、迭代差 1。

二维例子更能看出“每层一个分量”。`实测`：

```mlir
func.func @dep_2d(%a: memref<16x16xf32>) {
  affine.for %i = 0 to 15 {
    affine.for %j = 0 to 16 {
      %v = affine.load %a[%i + 1, %j] : memref<16x16xf32>
      affine.store %v, %a[%i, %j] : memref<16x16xf32>
    }
  }
  return
}
```

```text
dep_2d: dependence from 4 to 5 at depth 1 = [1, 1][0, 0]
```

两层循环，两个分量：`i` 方向距离 1（方向 `>`），`j` 方向距离 0（方向 `=`）。整条依赖只在 `i` 上传递。

还有一个容易误读的输出：`true`。`实测` 同一循环体内两条同址 `affine.store %c, %a[%i]`：

```text
dependence from 0 to 1 at depth 2 = true
```

深度 2 超过了公共循环层数 1。`getDirectionVectorStr` 在这种情况下不打印分量（`TestMemRefDependenceCheck.cpp:47-51`），只用 ordering 约束判断“同一迭代内、按程序顺序”的依赖是否存在。它对应 loop-independent 依赖，不是“距离未知”。

### pass 怎么算的

`--test-memref-dependence-check` 是 test pass（`TestMemRefDependenceCheck.cpp:34`），逻辑很直白：收集函数内所有 `affine.load/store`，两两调用 `checkMemrefAccessDependence`，对 `d = 1..numCommonLoops+1` 各查一次（`TestMemRefDependenceCheck.cpp:74-99`）。

真正的算法在 `AffineAnalysis.cpp`：

1. 每个访问造一个 access relation（map ∘ 迭代域）。
2. `dstRel.inverse()` 后与 `srcRel` 组合，得到“同一地址”的迭代对关系（`AffineAnalysis.cpp:700-708`）。
3. `addOrderingConstraints` 加上 src 先于 dst 的字典序约束（`AffineAnalysis.cpp:400`、调用在 `:713`）。
4. 投影掉除方向变量外的所有变量，方向变量定义为 **dst 迭代 − src 迭代**（`AffineAnalysis.cpp:445-448` 的注释），再取每层的常量上下界（`:464-471`）。

因此这个 pass 的输出天然是非负距离：它只报告“src 在前、dst 在后”的解。真正的 `WAR` 反方向由配对顺序体现（上例里 `from 2 to 3` 是 load→store，`from 5 to 4` 是后一个 store→前一个 store），不要用编号大小猜类型。

`solver` 的边界也要记住：`AffineAnalysis.cpp:633` 写着 `TODO: Support AffineExprs mod/floordiv/ceildiv`，这块是尽力而为。`实测` `affine.for %i = 0 to 16` 里的 `a[i mod 4]` 仍能被分析，给出 `[4, 15]` 这种保守区间；但分析失败时 pass 走 `emitError("dependence check failed")`（`TestMemRefDependenceCheck.cpp:90`），不是静默返回 false。

## 踩雷集锦

1. **给 `affine.apply` 多结果 map**。`实测` 报 `requires one result`；`AffineOps.td:53-57` 已经写明只能一维。拆成多个 `affine.apply`，或改用 `linalg`/`vector` 的多结果 map。
2. **操作数个数对不上 dims+symbols**。`实测`：`affine_map<(d0, d1) -> (d0 + d1)>(%i)` → `dimension or symbol index mismatch`（`AffineOps.cpp:566`）。数左端的 `(d…)[s…]`，别只看用了几个变量。
3. **把循环变量绑成 symbol**。`实测`：`affine.if ... (%i)[%i]` → `'affine.if' op operand cannot be used as a symbol`。symbol 必须是 affine scope 外定义、循环内不变的值；IV 只能当 dim。
4. **非线性索引**。`实测`：`affine.load %a[%i * %j]` → `non-affine expression: at least one of the multiply operands has to be either a constant or symbolic`。需要乘两个变量就先物化到 memref/循环，别硬塞 affine。
5. **`affine.if` 有结果却没写 else**。`实测`：`region branch point has 0 operands, but region successor needs 1 inputs`。报错不提“else”，容易看懵；补 else 并 yield 同类型值。
6. **以为 IntegerSet 支持 or**。它只有合取。`d0 < 4 || d0 > 8` 要写成两个 `affine.if`，或者用 `affine_set` 的补集加 `else`。
7. **对带 symbol 的 map 调 `compose(ArrayRef<int64_t>)`**。`实测` assert abort（`AffineMap.cpp:596`）。用 `partialConstantFold`，或先把 symbol 用常量替换。
8. **把 `[1, 1]` 当元素距离**。它是迭代差；stride 访问会骗你。判断 tile 大小时换算成地址差。
9. **在 `--lower-affine` 之后找 affine op**。此时已经是 `arith`/`scf`/`memref`；要么在 lower 前 dump，要么用 `--mlir-print-op-generic` 看原始属性。

## 动手练习

### 练习 1：给 batch matmul 写索引 map

写一个 `(d0, d1, d2, d3) -> (d0 * 16 + d1 * 4 + d2, d2 * 8 + d3)` 的 map，用 `affine.apply` 单结果形式分别算两个索引，跑 `--lower-affine`，确认产物只剩 `arith` 算术（两个 apply 各一组 `muli/addi`，映射本身不再出现）。再故意把 result 写成两个，观察 `requires one result`。

### 练习 2：IntegerSet 守卫的两种写法

把 `affine_set<(d0) : (d0 mod 4 == 0)>` 改成 `affine_set<(d0) : (d0 floordiv 4 * 4 - d0 == 0)>`，分别 `--lower-affine`，比较 `remsi+select` 与 `floordiv` 的产物行数。不要假设哪种更短，以实际输出为准。

### 练习 3：手算并验证三类依赖

对下面三个循环，先手写每类的 distance/direction，再跑 pass 对照：

```bash
"/home/ubuntu/llvm/builds/pr-ctpop/bin/mlir-opt" --test-memref-dependence-check \
  /tmp/mlir-anatomy/ch35/dep5.mlir 2>&1 >/dev/null | grep remark | grep -v false
```

期望：三个 `[1, 1]`，但访问编号分别是 `1→0`（RAW）、`2→3`（WAR）、`5→4`（WAW）。再复制 `@raw`，把 `a[i+1]` 改成 `a[i+4]`，期望变成 `[4, 4]`；把 `a[i+1]` 改成 `a[i*2+2]` 配合 `a[i*2]`，期望仍是 `[1, 1]`，解释为什么。

### 练习 4：用 C++ API 检查一个真实 linalg map

从 `linalg.matmul` 的 `indexing_maps` 里取出 `(d0,d1,d2)->(d0,d2)`，构造同构 `AffineMap`，打印 `getNumDims/getNumResults/isPermutation`，再对 `(d0,d1,d2)->(d0,d2)` 调 `inversePermutation` 并解释为什么返回空 map（它不是置换：少了一个 dim）。用本章上面的 `mapapi` 编译命令即可，不需要 GPU。

## 本章重点整理

- `AffineMap` = dims（随迭代变）+ symbols（区域内不变）+ results（表达式个数）；`affine.apply` 只接受单结果。
- 组合是 `this ∘ map`，结果的 dims 来自内层 map；canonicalize 会把两段 apply 合成一段，并把无维输入降级为 symbol。
- `inversePermutation` 只对置换有效；`compose(ArrayRef<int64_t>)` 只对无 symbol map 有效（assert）。
- `IntegerSet` 是合取约束系统，`affine.if` 的条件就是它；降级为 `cmpi` + `andi` + `scf.if`，`mod` 会多出 `remsi`/`select`。
- 依赖三兄弟：RAW（写→读）、WAR（读→写）、WAW（写→写）；RAR 不算依赖。
- distance 是迭代差、可以是一个区间；direction 是它的符号分类；pass 的 `[lb, ub]` 不是方向向量。
- `--test-memref-dependence-check` 只报 src 在前的解，所以距离非负；类型要靠访问顺序判断。
- `mod/floordiv/ceildiv` 的支持是 TODO（`AffineAnalysis.cpp:633`）：可能得到保守区间，失败时会 `emitError` 而不是“无依赖”。

## 自我检核

- [ ] 能不看文档说出 `(d0, d1)[s0] -> (d0 * 4 + s0)` 的 dims、symbols、results 各是几。
- [ ] 能解释为什么 `affine.apply` 不能返回两个值，以及多结果 map 在索引映射场景中为何合法。
- [ ] 能写出 `m3.compose(m2)` 的结果并说明 symbols 的拼接顺序。
- [ ] 能说出 `inversePermutation` 对 `(d0,d1,d2)->(d0,d2)` 返回空 map 的原因。
- [ ] 能手写一个带 else 和结果的 `affine.if`，并预测它的 `scf.if` 形态。
- [ ] 能区分 `[1,1]`、`[0,0]`、`true` 三种 pass 输出的含义。
- [ ] 能对一个 `a[i] = a[i-1] + 1` 的循环画出 RAW 的 distance/direction，并说明 tile 后是否仍然合法。
- [ ] 知道依赖分析对 `mod/floordiv` 的限制，并能给出规避写法。

## 延伸阅读

- **读哪里**：`mlir/include/mlir/IR/AffineMap.h:46-120`、`:336-360`、`:520-545`。
  **学什么**：map 的构造、组合、逆置换与投影置换的完整 API。
  **和本章的关联**：本章只用了 `get`/`compose`/`inversePermutation`，其余（`replaceDimsAndSymbols`、`getSubMap`）在 tiling 里会用到。

- **读哪里**：`mlir/lib/Dialect/Affine/Analysis/AffineAnalysis.cpp:400-480`。
  **学什么**：direction vector 如何从依赖多面体投影出来，`[lb,ub]` 的真实来源。
  **和本章的关联**：解释 pass 输出为什么永远非负。

- **读哪里**：`mlir/test/lib/Analysis/TestMemRefDependenceCheck.cpp:47-99`。
  **学什么**：test pass 的输出格式与 `true` 的分支；也示范了如何在自己的工具里调用 `checkMemrefAccessDependence`。
  **和本章的关联**：本章所有 `实测` 依赖输出都来自它。

- **读哪里**：`mlir/include/mlir/Dialect/Affine/IR/AffineOps.td:48-120`、`:353-430`。
  **学什么**：`affine.apply`/`affine.if` 的 ODS 契约与示例。
  **和本章的关联**：verifier 报错文本与语义都以这里为准。

- **读哪里**：`mlir/test/Dialect/Affine/memref-dependence-check.mlir` 全文。
  **学什么**：更多边界案例（`affine.if` 让 store 永不执行、不同 memref、同址不同迭代）。
  **和本章的关联**：本构建没有拷贝 Affine lit，但可以直接 `mlir-opt` 复现 RUN 行。

---

map 与 set 解决“单个访问怎么描述”。下一章把它们放进循环变换：`affine.for` 的 tiling、`--lower-affine` 的完整产物，以及 affine 与 linalg tiling 的分工。

→ [Ch 36 Affine tiling 与 lower-affine](./36-affine-tiling-and-lowering.md)
