# Ch 36 affine tiling、lower-affine 与 linalg 的分工

> **目标**：能手写 `affine.for/if/load/store` 的 matmul 并预测 `--affine-loop-tile` 后的循环嵌套；能逐条说出 `--lower-affine` 把每个 affine op 变成什么；能判断一个 tiling 任务该走 linalg（op 级）还是 affine（loop 级）。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。本章命令全部在本机实测。

## 为什么需要这个？

linalg 章节里，tiling 是"对一个 op 的 iteration domain 切块"；到了 affine，tiling 变成"对一层已经存在的 `affine.for` 重写 bound"。两者产出的都是循环，但**作用对象、依赖的信息、失败模式完全不同**。

生产 pipeline 里常见的分工是：

1. 在 tensor/linalg 层做 tile、fuse、vectorize（Ch14–Ch16），因为那里有 `TilingInterface` 和 shape 信息。
2. bufferize 之后，如果还有手写或 `--convert-linalg-to-affine-loops` 生成的仿射循环，就在 loop 层用 `--affine-loop-tile` 切 cache/register。
3. 进 LLVM 之前，必须用 `--lower-affine` 把 `affine.*` 降成 `scf/arith/memref`——LLVM 不认识 affine 方言。

混淆这两层会得到两种典型事故：在 tensor 上跑 `--convert-linalg-to-affine-loops` 静默无操作；跳过 `--lower-affine` 直接进 LLVM 转换，`mlir-opt` 返回 0 但产物里还留着 `affine.for`，直到 `mlir-translate` 才炸。

## 先建立直觉：affine 是"带索引代数的 for"

```
linalg 层（op + indexing_map）        affine 层（loop + affine_map）
┌────────────────────────┐          ┌─────────────────────────────┐
│ linalg.matmul          │          │ affine.for %i = 0 to 8      │
│  ins/outs + maps       │  ─────►  │   affine.load %A[%i, %k]    │
│ iteration domain(M,N,K)│          │   affine.store %v, %C[%i,%j]│
└────────────────────────┘          └──────────────┬──────────────┘
         tile = 切 domain                          │ --lower-affine
         → scf.for + slice                         ▼
                                      ┌─────────────────────────────┐
                                      │ scf.for / scf.if            │
                                      │ memref.load / memref.store  │
                                      │ arith.addi / muli / minsi   │
                                      └─────────────────────────────┘
```

affine tiling 的动作只有一种：把

```
for i = 0 to 8            →     for i0 = 0 to 8 step 4
  body(i)                         for i1 = i0 to min(i0+4, 8)
                                    body(i1)
```

也就是说，**tiling 不改变 body 里的 op，只改 IV 和 bound**。这正是它和 linalg tiling 的分水岭：linalg tiling 会生成 `extract_slice`/`subview` 和更小的 linalg op；affine tiling 只留下新的 `affine.for`（不整除时再加 `affine.min`）。

三条必须先记住的规则：

1. affine 的循环边界和访存下标必须是 **IV/symbol 的仿射表达式**（线性组合 + 常量），不能是任意 SSA 计算。
2. affine 访存只认 **memref**；`affine.load` 作用在 `tensor` 上直接 parse 失败。
3. `affine.for` 的 `step` 必须是**正常量**；`step 0` 被 verifier 拒绝。

## 最小 matmul：三个 `affine.for` + `affine.load/store`

`matmul.mlir`（`/tmp/mlir-anatomy/ch36/matmul.mlir`）：

```mlir
func.func @matmul(%A: memref<8x8xf32>, %B: memref<8x8xf32>, %C: memref<8x8xf32>) {
  affine.for %i = 0 to 8 {
    affine.for %j = 0 to 8 {
      affine.for %k = 0 to 8 {
        %a = affine.load %A[%i, %k] : memref<8x8xf32>
        %b = affine.load %B[%k, %j] : memref<8x8xf32>
        %c = affine.load %C[%i, %j] : memref<8x8xf32>
        %p = arith.mulf %a, %b : f32
        %s = arith.addf %c, %p : f32
        affine.store %s, %C[%i, %j] : memref<8x8xf32>
      }
    }
  }
  return
}
```

先不跑 pass，确认契约成立：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch36/matmul.mlir
```

```text
module {
  func.func @matmul(%arg0: memref<8x8xf32>, %arg1: memref<8x8xf32>, %arg2: memref<8x8xf32>) {
    affine.for %arg3 = 0 to 8 {
      affine.for %arg4 = 0 to 8 {
        affine.for %arg5 = 0 to 8 {
          %0 = affine.load %arg0[%arg3, %arg5] : memref<8x8xf32>
          %1 = affine.load %arg1[%arg5, %arg4] : memref<8x8xf32>
          %2 = affine.load %arg2[%arg3, %arg4] : memref<8x8xf32>
          %3 = arith.mulf %0, %1 : f32
          %4 = arith.addf %2, %3 : f32
          affine.store %4, %arg2[%arg3, %arg4] : memref<8x8xf32>
```

以上是输出开头（省略了末尾的闭合行）。本章 `text` 块都是真实输出；为节省篇幅只保留关键行，`...` 表示省略。


`affine.for` 的语法契约写在 `AffineOps.td:134`：半开区间 `[lower, upper)`，`step` 是正常量，body 单 block 且以 `affine.yield` 结束（自定义格式下省略）。`affine.load/store` 的契约在 `AffineOps.td:509` 与 `:885`：每个 memref 维一个仿射下标，类型必须是 memref。

加一个 `affine.if` 就是 masked 版本。完整文件在 `/tmp/mlir-anatomy/ch36/guarded.mlir`，可直接跑；下面是它的骨架（省略累加体）：

```mlir
affine.if affine_set<(d0, d1) : (d0 - d1 >= 0)>(%i, %j) {
  affine.for %k = 0 to 8 {
    // 累加 A[i,k] * B[k,j] 到 C[i,j]
  }
} else {
  affine.store %zero, %C[%i, %j] : memref<8x8xf32>
}
```

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch36/guarded.mlir | grep -c 'affine.if'
```

```text
1
```

`affine.if` 的条件是 `IntegerSet`（若干仿射约束的**合取**），定义见 `AffineOps.td:353`。注意它没有短路语义：lower 之后是 `cmpi` 逐条计算再 `andi` 合起来。

## `--affine-loop-tile`：先查选项，再看 bound 怎么变

本构建的选项来自 `Passes.td:186`；先查帮助，不凭记忆写 flag：

```text
$ "$MLIR/mlir-opt" --help-hidden | grep -A1 -- '--tile-size='
        --tile-size=<uint>                                       - Use this tile size for all loops
        --tile-sizes=<uint>                                      - List of tile sizes for each perfect nest (overridden by -tile-size)
```

`tile-size` 对所有 loop 生效；`tile-sizes` 是 per-nest 列表。对 8×8×8 的 matmul 跑 `tile-size=4`：

```bash
"$MLIR/mlir-opt" --affine-loop-tile='tile-size=4' \
  /tmp/mlir-anatomy/ch36/matmul.mlir
```

```text
#map = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0) -> (d0 + 4)>
    affine.for %arg3 = 0 to 8 step 4 {
      affine.for %arg4 = 0 to 8 step 4 {
        affine.for %arg5 = 0 to 8 step 4 {
          affine.for %arg6 = #map(%arg3) to #map1(%arg3) {
            affine.for %arg7 = #map(%arg4) to #map1(%arg4) {
              affine.for %arg8 = #map(%arg5) to #map1(%arg5) {
                %0 = affine.load %arg0[%arg6, %arg8] : memref<8x8xf32>
                %1 = affine.load %arg1[%arg8, %arg7] : memref<8x8xf32>
                %2 = affine.load %arg2[%arg6, %arg7] : memref<8x8xf32>
```

对比很直接：

| 指标 | 输入 | `tile-size=4` |
| --- | --- | --- |
| `affine.for` 个数 | 3 | 6 |
| 外层 step | 1 | 4 |
| 内层 bound | `0 to 8` | `#map(i0) to #map1(i0)` |
| body 的 op | load/mul/add/store | 完全相同 |
| 是否出现 `affine.min` | 否（8 被 4 整除） | 否 |

不整除时才会出现 `affine.min`。`tile-size=3`：

```bash
"$MLIR/mlir-opt" --affine-loop-tile='tile-size=3' \
  /tmp/mlir-anatomy/ch36/matmul.mlir
```

```text
#map1 = affine_map<(d0) -> (d0 + 3, 8)>
        affine.for %arg6 = #map(%arg3) to min #map1(%arg3) {
```

`#map1` 有两个 result：`d0 + 3` 和常量 `8`，外面套 `min`。lower 之后它会变成 `arith.addi` + `arith.minsi`（下一节实测）。

`tile-sizes` 有一个容易踩的补齐规则。给 3 层 nest 只写两个数：

```bash
"$MLIR/mlir-opt" --affine-loop-tile='tile-sizes=2,2' \
  /tmp/mlir-anatomy/ch36/matmul.mlir
```

```text
      affine.for %arg3 = 0 to 8 step 2 {
        affine.for %arg4 = 0 to 8 step 2 {
          affine.for %arg5 = 0 to 8 step 4 {
```

i、j 是 2，k 却成了 4。原因在 `LoopTiling.cpp:126-128`：`tile-sizes` 先整体拷入，再 `resize(band.size(), kDefaultTileSize)`；`kDefaultTileSize = 4` 定义在 `:54`。**缺的维度不是"不切"，而是补 4。** 要逐维控制就写满 `tile-sizes=2,2,2`。

`separate` 会把满 tile 和边界 tile 分开（实测 `tile-size=3 separate`，节选）：

```text
          affine.if #set(%arg3, %arg4, %arg5) {
            affine.for %arg6 = #map(%arg3) to #map1(%arg3) {
            ...
          } else {
            affine.for %arg6 = #map(%arg3) to min #map2(%arg3) {
```

then 分支是 full-tile 路径（`#map1 = d0 + 3`），else 分支是 partial-tile 路径（`min(d0 + 3, 8)`）。body 被复制成两份，代码体积翻倍。默认 `separate=false`，只有带 `min` 的一套循环。

## `--lower-affine`：每个 affine op 的去向

这个 pass 的转换目标在 `AffineToStandard.cpp:563-575`：把 affine 降成 `arith + memref + scf + vector`，用 `applyPartialConversion`。逐 op 的 pattern 在同一个文件里：`AffineForLowering:147`、`AffineIfLowering:275`、`AffineApplyLowering:334`、`AffineLoadLowering:353`、`AffineStoreLowering:401`、`AffineMinLowering:98`、`AffineMaxLowering:114`。

| affine op | lower 后 | 备注 |
| --- | --- | --- |
| `affine.for` | `scf.for` | 边界里的 `affine.apply` 先展开成 arith；`iter_args` 原样保留 |
| `affine.if` | `scf.if` | IntegerSet 每条约束 → `cmpi`，多条用 `andi` 合取 |
| `affine.load` | `memref.load` | 下标 map 先展开成 arith 计算 |
| `affine.store` | `memref.store` | 同上 |
| `affine.apply` | `arith.addi/muli/...` | 纯索引计算，无运行时分支 |
| `affine.min` | `arith.minsi` | 多 result 的 min 逐个比较 |
| `affine.max` | `arith.maxsi` | 同上 |
| `affine.parallel` | `scf.parallel` | reduction 语义由 `scf.parallel` 承接 |
| `affine.yield` | `scf.yield` | region inline 后被删除 |

最小 matmul 的 lowering：

```bash
"$MLIR/mlir-opt" --lower-affine /tmp/mlir-anatomy/ch36/matmul.mlir
```

```text
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    scf.for %arg3 = %c0 to %c8 step %c1 {
      scf.for %arg4 = %c0_0 to %c8_1 step %c1_2 {
        scf.for %arg5 = %c0_3 to %c8_4 step %c1_5 {
          %0 = memref.load %arg0[%arg3, %arg5] : memref<8x8xf32>
          %1 = memref.load %arg1[%arg5, %arg4] : memref<8x8xf32>
          %2 = memref.load %arg2[%arg3, %arg4] : memref<8x8xf32>
```

tiled 版本同样能降。`tile-size=4` 的 `#map1` 变成 `addi`：

```text
          %c4_6 = arith.constant 4 : index
          %0 = arith.addi %arg3, %c4_6 : index
          scf.for %arg6 = %arg3 to %0 step %c1 {
```

`tile-size=3` 的 `min` 变成 `minsi`：

```text
          %0 = arith.addi %arg3, %c3_6 : index
          %1 = arith.minsi %0, %c8_7 : index
          scf.for %arg6 = %arg3 to %1 step %c1 {
```

`affine.if` 的条件展开（`guarded.mlir`）：

```text
        %c-1 = arith.constant -1 : index
        %0 = arith.muli %arg4, %c-1 overflow<nsw> : index
        %1 = arith.addi %arg3, %0 : index
        %2 = arith.cmpi sge, %1, %c0_3 : index
        scf.if %2 {
```

两条约束则是 `cmpi` + `andi`（实测 `(d0-d1>=0, d1>=1)`）：

```text
    %2 = arith.cmpi sge, %1, %c0 : index
    %4 = arith.cmpi sge, %3, %c0 : index
    %5 = arith.andi %2, %4 : i1
    scf.if %5 {
```

单独的 `affine.apply` 和带 map 的 `affine.load`：

```bash
"$MLIR/mlir-opt" --lower-affine /tmp/mlir-anatomy/ch36/apply.mlir
"$MLIR/mlir-opt" --lower-affine /tmp/mlir-anatomy/ch36/loadmap.mlir
```

两段输出拼接（各自只保留关键行）：

```text
# apply.mlir: (d0) -> (d0 * 2 + 1)
    %0 = arith.muli %arg1, %c2 overflow<nsw> : index
    %1 = arith.addi %0, %c1 : index
# loadmap.mlir: affine.load %A[%i + 1, %j * 2]
    %0 = arith.addi %arg1, %c1 : index
    %1 = arith.muli %arg2, %c2 overflow<nsw> : index
    %2 = memref.load %arg0[%0, %1] : memref<16x16xf32>
```

验收标准是"没有 affine op 残留"，不是"grep 不到 affine"：

```bash
"$MLIR/mlir-opt" --affine-loop-tile='tile-size=4' --lower-affine \
  /tmp/mlir-anatomy/ch36/matmul.mlir > /tmp/mlir-anatomy/ch36/lowered_chain.mlir
grep -c 'affine\.' /tmp/mlir-anatomy/ch36/lowered_chain.mlir   # 0
grep -c 'scf.for' /tmp/mlir-anatomy/ch36/lowered_chain.mlir    # 6
```

## affine tiling 与 linalg tiling 的分工

先用 linalg tiling 切一个 **memref 版** matmul（transform 脚本见 Ch37）：

```bash
"$MLIR/mlir-opt" --transform-interpreter /tmp/mlir-anatomy/ch36/linalg_memref_tile.mlir
```

（节选：`...` 表示省略的类型细节。）

```text
      scf.for %arg3 = %c0 to %c8 step %c4 {
        scf.for %arg4 = %c0_0 to %c8_1 step %c4_2 {
          %subview = memref.subview %arg0[%arg3, 0] [4, 8] [1, 1]
          %subview_3 = memref.subview %arg1[0, %arg4] [8, 4] [1, 1]
          %subview_4 = memref.subview %arg2[%arg3, %arg4] [4, 4] [1, 1]
          linalg.matmul ins(%subview, %subview_3 : ...) outs(%subview_4 : ...)
```

产物是 `scf.for` + `memref.subview` + **小 linalg.matmul**，没有 affine op。linalg tiling 知道 iteration domain 和 DPS 操作数，所以能自动切片。

再看 loop 层路线。`--convert-linalg-to-affine-loops` 把 memref linalg 变成仿射循环：

```bash
"$MLIR/mlir-opt" --convert-linalg-to-affine-loops \
  /tmp/mlir-anatomy/ch36/linalg_memref.mlir
```

```text
    affine.for %arg3 = 0 to 8 {
      affine.for %arg4 = 0 to 8 {
        affine.for %arg5 = 0 to 8 {
          %0 = affine.load %arg0[%arg3, %arg5] : memref<8x8xf32>
```

之后可以接 affine tiling：

```bash
"$MLIR/mlir-opt" --convert-linalg-to-affine-loops \
  --affine-loop-tile='tile-size=4' \
  /tmp/mlir-anatomy/ch36/linalg_memref.mlir
```

```text
    affine.for %arg3 = 0 to 8 step 4 {
      affine.for %arg4 = 0 to 8 step 4 {
        affine.for %arg5 = 0 to 8 step 4 {
          affine.for %arg6 = #map(%arg3) to #map1(%arg3) {
```

两条路线的差别：

| 维度 | linalg tiling（`transform.structured.tile_using_for`） | affine tiling（`--affine-loop-tile`） |
| --- | --- | --- |
| 作用对象 | 单个 linalg op 的 iteration domain | 一层已存在的 `affine.for` |
| 需要的抽象 | `TilingInterface` + shape/maps | 只有 loop bound 和 IV |
| 输入语义 | tensor 或 memref 都可 | 只有 memref（affine 访存） |
| 产物 | `scf.for`/`scf.forall` + slice/subview + 小 op | 新 `affine.for`（不整除时 + `affine.min`），body 不变 |
| 能否 fuse/vectorize | 可以，下游有完整 linalg 生态 | 不能，只有 loop 变换 |
| 典型时机 | bufferize 前后都可；tensor 层还能继续 fuse/vectorize | bufferize 之后，或 `--convert-linalg-to-affine-loops` 之后 |

选择规则：

- 还想在 tile 后做 fusion、vectorization、GPU 映射 → 留在 linalg，用 transform tiling。
- 已经是手写 affine 循环，或目标只是 cache/register 分块 → 用 `--affine-loop-tile`。
- 需要多面体调度（skewing、fusion、依赖驱动）→ 用 affine 分析/调度设施，而不是这两个 tiling pass。

## 契约与语义：收口表

### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
| --- | --- | --- | --- |
| `affine.for` 的 step 是正常量 | `AffineForOp` parser/verifier | parse error：`expected step to be representable as a positive signed integer` | `step 0` / `step -1` |
| `affine.load/store` 的 memref 类型匹配 | op verifier | parse error：`expected builtin.memref` | 对 `tensor` 做 affine.load |
| 下标是 IV/symbol 的仿射表达式 | Affine dialect 限制 | 非仿射 SSA 计算不能直接当 index | 复杂下标先 `affine.apply` |
| `affine.if` 条件是 IntegerSet 合取 | op verifier | 非仿射条件被拒 | 多约束写成 set |
| `--affine-loop-tile` 只处理 maximal perfect nest | `LoopTiling.cpp:64-74` | `affine.if` 截断 band，内部循环不切 | 看循环深度 |
| `tile-sizes` 缺省维补 4 | `LoopTiling.cpp:126-128` | 以为"不切"，实际被切 | 数 step |
| `--lower-affine` 只落 arith/memref/scf/vector | `AffineToStandard.cpp:563-575` | 其他方言原样保留，不保证合法 | 跑完 grep affine op |
| affine 层只做语法降级，不做依赖分析 | pass 职责 | 期待它自动并行/融合会失望 | 看 pass 名与输出 |

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
| --- | --- | --- | --- |
| 循环 | `affine.for` | 半开区间、正常量 step、单 block | `--affine-loop-tile`、`--lower-affine` |
| 并行循环 | `affine.parallel` | 多维并行 + reduction | 并行化、`scf.parallel` |
| 条件 | `affine.if` | IntegerSet 合取守卫 then/else | 边界处理、`scf.if` |
| 访存 | `affine.load` / `affine.store` | 仿射下标读写 memref | `memref.load/store` |
| 索引计算 | `affine.apply` | 一维 AffineMap 应用到 SSA 值 | arith 算术链 |
| 边界裁剪 | `affine.min` / `affine.max` | 多表达式取 min/max | `arith.minsi/maxsi` |
| 终止 | `affine.yield` | region 终止符 | `scf.yield` |

## 踩雷集锦

1. **`tile-sizes` 写少了以为"不切"**。`tile-sizes=2,2` 在 3 层 nest 上让 k 变成 step 4，因为 `LoopTiling.cpp:128` 用 `kDefaultTileSize` 补齐。正确做法：写满每维，或用 `tile-size` 明确"全部一样"。
2. **以为 `affine.if` 内的循环也会被 tile**。`--affine-loop-tile` 从 func 的直接子 `affine.for` 出发取 maximal perfect nest（`LoopTiling.cpp:64-74`），band 在 `affine.if` 处截断。实测 guarded 版本里 i/j 被切成 2，k 仍是 `0 to 8`。
3. **在 tensor 上跑 `--convert-linalg-to-affine-loops`**。exit 0、IR 原样不动——linalg-on-tensors 没有 buffer 语义，转换 pattern 不匹配。正确做法：先 bufferize，或接受它是 no-op 并加检查。
4. **跳过 `--lower-affine` 直接进 LLVM**。`mlir-opt` 会 exit 0，产物里仍有 `affine.for/load/store`；直到 `mlir-translate` 才报找不到 affine 方言（`Dialect ... not found for custom op 'affine.for'`）。正确做法：在 `--convert-scf-to-cf` 之前放 `--lower-affine`。
5. **`affine.for` 写 `step 0` 或负 step**。报错 `expected step to be representable as a positive signed integer`。正确做法：step 用正常量；反向遍历自己改下标。
6. **`affine.load` 作用在 tensor 上**。报错 `invalid kind of type specified: expected builtin.memref`。正确做法：先 bufferize 成 memref。
7. **把 `--lower-affine` 当成优化 pass**。它只做语法降级，不做依赖分析、不融合、不并行化；输出里 `affine_map` 属性可能仍挂在 linalg op 上（那是 linalg 的 indexing_maps，不是 affine op）。检查时 grep `affine.for|affine.load|affine.store`，而不是 grep `affine`。
8. **tiling 后拿旧 IV 解释新下标**。`tile-size=4` 后 body 用的是内层 IV（`%arg6/%arg7/%arg8`），外层 `%arg3` 只是 tile 起点；`affine.load` 的 map 仍是 identity，但操作数换了。调试时先看 bound 再看 body。

## 动手练习

1. **改 tile 尺寸做预测**。把 `matmul.mlir` 复制成 `matmul_10.mlir`，把 8×8 改成 10×10（memref 类型和三个 `to` 一起改），分别跑 `tile-size=4` 和 `tile-size=3`，预测并验证 `affine.min` 出现在哪些 bound。

```bash
"$MLIR/mlir-opt" --affine-loop-tile='tile-size=4' matmul_10.mlir | grep -c 'affine.for'
"$MLIR/mlir-opt" --affine-loop-tile='tile-size=4' matmul_10.mlir | grep 'min #'
"$MLIR/mlir-opt" --affine-loop-tile='tile-size=3' matmul_10.mlir | grep 'min #'
```

2. **完整链路到 LLVM**。从 `matmul.mlir` 跑 tile → lower-affine → scf-to-cf → LLVM，确认 `affine.*` 清零、`memref.load/store` 变成 `llvm.load/store`。

```bash
"$MLIR/mlir-opt" --affine-loop-tile='tile-size=4' --lower-affine \
  --convert-scf-to-cf --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
  matmul.mlir | grep -c 'affine\.'
```

3. **对比两条 tiling 路线**。对同一个 8×8×8 matmul，一条走 `--convert-linalg-to-affine-loops --affine-loop-tile`，一条走 transform linalg tiling；把两份输出的循环层数、是否出现 `subview`/`extract_slice`、是否出现 `affine.min` 填进表格。

4. **制造 lower-affine 之前的非法 IR**。删掉 `--lower-affine`，只跑 `--convert-scf-to-cf ... --reconcile-unrealized-casts`，把输出喂给 `mlir-translate --mlir-to-llvmir`，记录真实报错行号。

## 本章重点整理

- **affine 是 loop 层方言**：`affine.for/if/load/store` 的边界与下标必须是仿射表达式，访存只认 memref。
- **`--affine-loop-tile` 只重写 bound**：body 不变，外层 step 变大，内层用 `#map(i0) to min #map1(i0)`。
- **不整除才出现 `affine.min`**：`#map1 = (d0) -> (d0 + tile, ub)`，lower 后是 `addi + minsi`。
- **`tile-sizes` 缺省补 4**（`LoopTiling.cpp:128`），不是"不切"；逐维控制要写满。
- **band 在 `affine.if` 处截断**：只有 direct-child `affine.for` 形成的 maximal perfect nest 会被 tile。
- **`--lower-affine` 是语法降级**：for→scf.for、if→scf.if、load/store→memref、apply/min/max→arith。
- **linalg tiling 与 affine tiling 不同层**：前者切 op 的 iteration domain（tensor 可），后者切已有循环（memref only）。
- **漏掉 `--lower-affine` 不会立刻失败**：`mlir-opt` 可能 exit 0，`mlir-translate` 才炸。

## 自我检核

- [ ] 能默写 8×8×8 的 affine matmul，并说明三个循环各对应哪个维度
- [ ] 能预测 `tile-size=4` 后 `affine.for` 的个数和每层 step
- [ ] 能解释 `tile-size=3` 时 `affine.min` 的 `#map1` 两个 result 分别是什么
- [ ] 知道 `tile-sizes=2,2` 为什么让第三维变成 step 4
- [ ] 能说出 `affine.if` 条件 lower 后的 `cmpi`/`andi` 结构
- [ ] 能列出 `affine.load`、`affine.apply`、`affine.min` 各自 lower 成什么
- [ ] 能判断一个 tiling 任务该用 linalg 还是 affine
- [ ] 知道漏掉 `--lower-affine` 时错误会在哪个工具暴露

## 延伸阅读

- **[MLIR 源码：`AffineOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Affine/IR/AffineOps.td)**
  - **读哪里**：`:134` `AffineForOp` 的语法与半开区间语义，`:353` `AffineIfOp` 的 IntegerSet 条件，`:509`/`:885` load/store 的仿射下标约束。
  - **学什么**：affine op 的 parser/verifier 到底允许什么样的边界和下标。
  - **和本章的关联**：本章所有手写 IR 的合法性都由这几段定义。

- **[MLIR 源码：`LoopTiling.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Affine/Transforms/LoopTiling.cpp)**
  - **读哪里**：`:64-74` 如何选取 top-level perfect nest，`:114-131` 的 tile size 解析与补齐，`:54` 的 `kDefaultTileSize = 4`。
  - **学什么**：`tile-sizes` 的补齐规则、band 的截断条件、为什么 if 内循环不切。
  - **和本章的关联**：踩雷 1、2 的直接来源。

- **[MLIR 源码：`AffineToStandard.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/AffineToStandard/AffineToStandard.cpp)**
  - **读哪里**：`:147` for、`:275` if、`:334` apply、`:353` load、`:401` store 的 lowering，`:563-575` 的 pass 与合法方言集合。
  - **学什么**：每个 affine op 的精确降级目标，以及 partial conversion 的边界。
  - **和本章的关联**：`--lower-affine` 产物表的每一行都对应这里的一个 pattern。

- **[MLIR 源码：`Passes.td`（Affine）](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Affine/Transforms/Passes.td)**
  - **读哪里**：`:186` 的 `AffineLoopTiling`，`:196` 起的 `tile-sizes`/`tile-size`/`separate` 定义。
  - **学什么**：命令行选项的真实名字与默认值，避免凭记忆写 flag。
  - **和本章的关联**：本章所有 `--affine-loop-tile` 命令都来自这段定义。

---

affine 层解决"已有循环怎么切"。下一章换到调度层：用 transform 方言描述"切哪个 op、按什么顺序切"。

→ [Ch 37 transform：调度方言的定位](./37-transform-dialect.md)
