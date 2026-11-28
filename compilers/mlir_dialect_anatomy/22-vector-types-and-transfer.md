# Ch 22 vector 类型与 transfer：permutation_map、in_bounds、padding

> **目标**：把 `vector.transfer_read/write` 当成“带坐标、地图和边界承诺的内存搬运”来读。学完本章，你能独立拆解 transfer 的六个字段；能预测 `in_bounds` 全 true 与部分 false 在 LLVM 层的产物差异；能用 `mlir-runner` 验证 padding 的运行时值；能解释 `vector<[4]xf32>` 的 scalable 语义并把它降到 `<vscale x 4 x float>`。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

向量化后真正难的通常不是算术，而是“这段数据到底从哪读、写到哪、越界怎么办”。`vector.contract` 写错会立刻在 verifier 或数值上暴露；transfer 写错往往只是读到错误的 lane，或者把 padding 值写进了结果。

下面三个问题都只能靠 transfer 字段回答：

- 一个 `linalg.matmul` 向量化后，为什么读 A 用 `permutation_map = (d0,d1)->(d1,d0)`，而读 B 不用？
- 同一个 kernel，为什么有时生成 `llvm.load`，有时生成 `llvm.masked.load` 外加一个常量向量？
- 尾块处理里，`padding` 和 `mask` 到底谁先生效？

一句话：**transfer 是 vector 方言和内存之间的唯一契约面。**

## 先建立直觉：transfer 是带地图的内存搬运

```text
   memref<4x8xf32> / tensor<4x8xf32>
              │
              │ base + indices 选切片起点
              ▼
      ┌─────────────────┐
      │ transfer_read   │◄── permutation_map: 切片怎么摆进 vector
      │                 │◄── in_bounds: 哪一维可以越界
      │                 │◄── padding: 越界/被 mask 的 lane 填什么
      └────────┬────────┘
               │  vector<8x4xf32>
               ▼
      ┌─────────────────┐
      │ transfer_write  │──► permutation_map: vector 怎么摆回内存
      └────────┬────────┘
               ▼
      memref<8x4xf32> / tensor<8x4xf32>
```

把 transfer 想成“带仿射地图的 memcpy”：

- `indices` 决定起点；
- `permutation_map` 决定切片和 vector 形状的对应；
- `in_bounds` 决定这张地图是否允许越界；
- `padding` 决定越界 lane 的替代值；
- `mask` 决定哪些 lane 参与访问。

## vector 类型：shape、元素类型与 scalable

vector 是 SSA 值，不带地址、不带 layout、不带 memory space。它只有 shape 和元素类型：

```mlir
func.func @vector_types(%a: vector<4xf32>,
                        %b: vector<4x8xf32>,
                        %c: vector<[4]xf32>,
                        %d: vector<f32>) {
  return
}
```

| 类型 | rank | lane 数 | 说明 |
|---|---|---|---|
| `vector<4xf32>` | 1 | 4 | 固定长度，编译期已知 |
| `vector<4x8xf32>` | 2 | 32 | 多维固定长度，按行主序理解 |
| `vector<[4]xf32>` | 1 | `vscale * 4` | scalable，长度由 target 的 `vscale` 决定 |
| `vector<f32>` | 0 | 1 | 0-D vector；`vector.mask` 不支持 0-D |
| `vector<4x[4]xf32>` | 2 | `4 * vscale * 4` | 固定维和 scalable 维可以混写 |

`vector<[4]xf32>` 里的方括号是类型的一部分，不是数组语法。它表示“最小 4 lane，实际 lane 数是 4 的 `vscale` 倍”。

`vector.type_cast` 和类型系统配合，用来把一块标量内存看成“一个 vector 的内存”：

```mlir
%buf = memref.alloca() : memref<vector<4x8xf32>>
%rows = vector.type_cast %buf : memref<vector<4x8xf32>> to memref<4xvector<8xf32>>
```

这不是数据搬移，只是换一个 memref view。`--convert-vector-to-scf` 在把 2-D transfer 拆成按行循环时，就会生成这种临时 buffer 和 `vector.type_cast`（本章后面有实测输出）。

## transfer_read/write 的字段契约

两个 op 的字段几乎对称，差别只有 padding 和结果：

| 字段 | `transfer_read` | `transfer_write` | 语义 |
|---|---|---|---|
| `base` | 必选 | 必选 | memref 或 ranked tensor |
| `indices` | rank 个 index | rank 个 index | 切片起点，必须全 rank |
| `permutation_map` | 必选（可省略打印） | 必选（可省略打印） | 输入是 base 的维，结果是 vector 的维 |
| `padding` | 必选 | 无 | 越界或被 mask 的 lane 的替代值 |
| `mask` | 可选 `vector<...xi1>` | 可选 `vector<...xi1>` | 参与访问的 lane |
| `in_bounds` | 长度 = vector rank | 长度 = vector rank | 每一 vector 维是否保证在界内 |

`源码依据`：`VectorOps.td:1345-1350`（read 的字段）、`VectorOps.td:1605-1610`（write 的字段）。

`transfer_write` 在 tensor 上返回新 tensor，在 memref 上没有结果。不要把它当“总是原地写”：tensor 形式仍然是值语义。

op 语义族：

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 搬入 | `vector.transfer_read` | 从 memref/tensor 读一个超向量切片 | linalg 向量化、`--convert-vector-to-scf` |
| 搬入 | `vector.load` / `vector.maskedload` | 直接读连续 vector / 带谓词读 | transfer 降低后的产物、LLVM lowering |
| 搬出 | `vector.transfer_write` | 把超向量写回切片 | linalg 向量化、tensor 值更新 |
| 搬出 | `vector.store` / `vector.maskedstore` | 直接写连续 vector / 带谓词写 | transfer 降低后的产物 |
| 谓词 | `vector.mask` | 用一个 region 包住单个可 mask 的 op | `vector.transfer_*`、reduction |
| 谓词 | `vector.constant_mask` | 生成编译期已知的 mask | 尾块特化、测试 |
| 视图 | `vector.type_cast` | 标量 memref 变“单 vector 元素”memref | transfer 拆行时的临时 buffer |
| 形状 | `vector.shape_cast` / `vector.bitcast` | 改 shape / 按位重解释 | layout 合法化、低精度模拟 |

契约表：

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| base 必须是 memref 或 ranked tensor | verifier（`VectorOps.cpp:5268`） | parse 报错 | `mlir-opt` 直接拒绝 |
| `permutation_map` 结果数 = vector rank | verifier（`VectorOps.cpp:5293/5311`） | parse 报错 | 看 map 的 result 数 |
| `permutation_map` 输入数 = base rank | verifier（`VectorOps.cpp:5319`） | parse 报错 | 看 map 的 input 数 |
| `in_bounds` 长度 = map result 数 | verifier（`VectorOps.cpp:5328`） | parse 报错 | 数 `[true, false]` 的项数 |
| write 不允许 broadcast 维 | verifier（`VectorOps.cpp:5977`） | parse 报错 | map 里不能出现常量 `0` |
| padding 类型 = base 元素类型（base 为 vector 元素时取该 vector 类型） | `TransferReadOp::verify`（`VectorOps.cpp:5488`） | 类型不一致报错 | literal 后缀与 memref 元素类型 |
| 静态 shape 与 map 一致 | **无人保证** | 越界读写、错误 lane、UB | 只能人工核对或下游 assert |

最后一行是本章最重要的坑：这个版本的 verifier 只查 rank，不查“`memref<4x8>` + `vector<8x4>` + identity map”这种静态尺寸不匹配（后文有实测）。

## permutation_map：用仿射映射改写切片

`permutation_map` 是 `affine_map`：输入维对应 base 的维，输出维对应 vector 的维。

- 输出项 `dK`：vector 的这一维从 base 的第 K 维取值；
- 输出项常量 `0`：广播维，只允许出现在 `transfer_read`；
- 省略该属性时，默认是 minor identity map（不转置、不广播）。

先看一个转置读：

```mlir
func.func @transpose_read(%src: memref<4x8xf32>, %dst: memref<8x4xf32>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant -1.0 : f32
  %v = vector.transfer_read %src[%c0, %c0], %pad
      {permutation_map = affine_map<(d0, d1) -> (d1, d0)>, in_bounds = [true, true]}
      : memref<4x8xf32>, vector<8x4xf32>
  vector.transfer_write %v, %dst[%c0, %c0]
      {permutation_map = affine_map<(d0, d1) -> (d1, d0)>, in_bounds = [true, true]}
      : vector<8x4xf32>, memref<8x4xf32>
  return
}
```

`实测`：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch22/perm.mlir
```

```text
#map = affine_map<(d0, d1) -> (d1, d0)>
%0 = vector.transfer_read %arg0[%c0, %c0], %cst {in_bounds = [true, true], permutation_map = #map} : memref<4x8xf32>, vector<8x4xf32>
vector.transfer_write %0, %arg1[%c0, %c0] {in_bounds = [true, true], permutation_map = #map} : vector<8x4xf32>, memref<8x4xf32>
```

这里 `memref<4x8>` 的 8 个列被读成 vector 的第 0 维，所以结果是 `vector<8x4>`。`in_bounds` 的长度跟着 vector rank 走，是 2。

语义不能只看形状，跑一次最清楚。把 `A[i,j]` 填成 `10*i + j`，转置读后取 lane `[7,3]`，它应该等于 `A[3,7] = 37`；转置写后取 `dst[7,3]`，也应该是 37：

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --convert-ub-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts /tmp/mlir-anatomy/ch22/perm_runtime.mlir \
  > /tmp/mlir-anatomy/ch22/perm_runtime.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/ch22/perm_runtime.ll.mlir -e main_read --entry-point-result=f32
"$MLIR/mlir-runner" /tmp/mlir-anatomy/ch22/perm_runtime.ll.mlir -e main_write --entry-point-result=f32
```

```text
3.700000e+01
3.700000e+01
```

`实测`：转置读和转置写都得到 37。注意 `--convert-ub-to-llvm`：`vector.extract` 降低时会留下 `ub.poison`，`mlir-runner` 不认 `ub` 方言，必须把它转掉。

广播维是 read 专属。下面这个 write 会真的报错：

```mlir
vector.transfer_write %v, %dst[%c0, %c0]
    {permutation_map = affine_map<(d0, d1) -> (0, d1)>, in_bounds = [true, true]}
    : vector<4x8xf32>, memref<4x8xf32>
```

```text
error: 'vector.transfer_write' op should not have broadcast dimensions
```

`源码依据`：拒绝广播在 `VectorOps.cpp:5977-5978`；`VectorOps.td:1636` 也明确写了 “write ops cannot have broadcast dimensions”。

## in_bounds 与 padding：静态承诺决定 lowering

`in_bounds` 是一个 `BoolArrayAttr`，长度等于 `permutation_map` 的结果数（也就是 vector rank）。它的语义是“沿这个 vector 维增大索引时，是否保证不越界”：

- `true`：这一维保证在界内，lowering 可以不做检查；
- `false`（默认）：可能越界；read 的越界 lane 用 `padding`，write 的越界 lane 被丢弃；
- 非 vector 维必须始终在界内，`in_bounds` 不覆盖它们。

注意：`in_bounds = true` 是**你对编译器的承诺**。承诺错了，行为是 UB，不会在运行时帮你检查。

用动态 memref 才能看出 true / false 的 lowering 差异：

```mlir
func.func @read_true(%src: memref<?x?xf32>, %i: index, %j: index) -> vector<4x8xf32> {
  %pad = arith.constant 42.0 : f32
  %v = vector.transfer_read %src[%i, %j], %pad {in_bounds = [true, true]}
      : memref<?x?xf32>, vector<4x8xf32>
  return %v : vector<4x8xf32>
}

func.func @read_mixed(%src: memref<?x?xf32>, %i: index, %j: index) -> vector<4x8xf32> {
  %pad = arith.constant 42.0 : f32
  %v = vector.transfer_read %src[%i, %j], %pad {in_bounds = [true, false]}
      : memref<?x?xf32>, vector<4x8xf32>
  return %v : vector<4x8xf32>
}
```

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf /tmp/mlir-anatomy/ch22/bounds_dyn.mlir
```

```text
%3 = vector.transfer_read %arg0[%2, %arg2], %cst {in_bounds = [true]} : memref<?x?xf32>, vector<8xf32>
...
%3 = vector.transfer_read %arg0[%2, %arg2], %cst : memref<?x?xf32>, vector<8xf32>
```

`实测`：第一行显式打印 `[true]`，第二行因为默认全 false 而省略属性。SCF 层还看不到 mask，真正的差异在 LLVM：

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch22/bounds_dyn.mlir
```

全 true 的函数里是一条普通 load：

```text
%40 = llvm.load %39 <alignment = 4> : !llvm.ptr -> vector<8xf32>
```

部分 false 的函数里先算 mask，再用 padding 作为 passthru：

```text
%9  = llvm.mlir.constant(dense<4.200000e+01> : vector<8xf32>) : vector<8xf32>
...
%46 = llvm.icmp "sgt" %45, %11 : vector<8xi32>
...
%52 = llvm.intr.masked.load(%51, %46, %9), alignment(4) : (!llvm.ptr, vector<8xi1>, vector<8xf32>) -> vector<8xf32>
```

把 42 换成一个 4x8 的“全 1”memref，从 `[0,4]` 读 `vector<4x8xf32>`，第 0 行第 7 lane 落在列 11，越界，应该拿到 padding：

| `in_bounds` | 起点 | 取 lane | 运行时值 |
|---|---|---|---|
| `[true, true]` | `[0,0]` | `[0,7]` | `1.0`（真实数据） |
| `[true, false]` | `[0,4]` | `[0,7]` | `42.0`（padding） |

```bash
"$MLIR/mlir-opt" --convert-vector-to-scf --convert-scf-to-cf \
  --convert-vector-to-llvm --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch22/padding.mlir > /tmp/mlir-anatomy/ch22/padding.ll.mlir
"$MLIR/mlir-runner" /tmp/mlir-anatomy/ch22/padding.ll.mlir -e main --entry-point-result=f32
```

```text
4.200000e+01
```

`实测`：padding 不是注释，它会变成 `masked.load` 的 passthru 常量，并真的写进结果 lane。

### mask 与 padding 的分工

`vector.transfer_read` 的 `mask` 是访问谓词：

- read 的 mask shape 匹配“应用 permutation 之前”的读取形状（`VectorOps.td:1384`）；
- write 的 mask shape 匹配“应用 permutation 之后”的写入形状（`VectorOps.td:1642`）；
- mask 为 0 的 lane 不访问内存；read 用 `padding` 填，write 保留内存旧值；
- `mask` 和 `in_bounds` 可以同时出现在同一条 transfer 上（本版本 parse 允许；源码 TODO 说要收紧）。

padding 负责“值”，mask 负责“是否访问”，`in_bounds` 负责“是否检查边界”。三者不是替代关系。

## 从 transfer 到 LLVM：三条实测路径

同一个 transfer，走不同 pass 的结果完全不同。本构建的实测结论：

| 输入 | 只跑 `--convert-vector-to-llvm` | 先跑 `--convert-vector-to-scf` | 推荐链路 |
|---|---|---|---|
| 固定 `vector<4x8xf32>` 的 transfer | 原样保留，不报错也不 lowering | 拆成按行 `vector<8xf32>` + `vector.type_cast` | scf → cf → vector-to-llvm |
| scalable `vector<[4]xf32>` 的 transfer | 直接生成 `stepvector` + `masked.load/store` | 原样保留（no-op） | vector-to-llvm 直接走 |
| 全 true 的固定 transfer | 原样保留 | 普通 `vector.load` 路径 | 与普通 load 相同 |

`实测`：对 `/tmp/mlir-anatomy/ch22/copy.mlir` 只跑 `--convert-vector-to-llvm`，输出里的 `vector.transfer_read/write` 一条没少；对 `scalable.mlir` 只跑同一 pass，则直接出现 `llvm.intr.masked.load`。

固定 transfer 的 SCF 拆行输出里，能看到临时 buffer 和 `vector.type_cast`：

```text
%alloca = memref.alloca() : memref<vector<4x8xf32>>
%0 = vector.type_cast %alloca : memref<vector<4x8xf32>> to memref<4xvector<8xf32>>
scf.for %arg1 = %c0 to %c4 step %c1 {
  %2 = vector.transfer_read %arg0[%arg1, %c0], %cst {in_bounds = [true]} : memref<4x8xf32>, vector<8xf32>
  memref.store %2, %0[%arg1] : memref<4xvector<8xf32>>
}
%1 = memref.load %alloca[] : memref<vector<4x8xf32>>
```

这就是 `vector.type_cast` 的用途：临时 buffer 的元素类型是“整个 vector”，但按行写的时候需要 `memref<4xvector<8xf32>>` 这个 view。

顺序坑：只跑 `--convert-vector-to-llvm` 对固定 transfer 是**静默不 lowering**，不是报错。看到输出里还有 transfer，不要以为 pass 成功了。

## scalable vector：`vector<[4]xf32>` 是什么

scalable vector 的长度在编译期只知道“最小倍数”，运行时由 `vscale` 决定：

```text
vector<[4]xf32>  =  vscale * 4 个 f32 lane
vscale           =  target 定义的运行时缩放因子
```

先验证 parse：

```mlir
func.func @scalable_copy(%src: memref<?xf32>, %dst: memref<?xf32>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %src[%c0], %pad {in_bounds = [false]}
      : memref<?xf32>, vector<[4]xf32>
  vector.transfer_write %v, %dst[%c0] {in_bounds = [false]}
      : vector<[4]xf32>, memref<?xf32>
  return
}
```

```bash
"$MLIR/mlir-opt" /tmp/mlir-anatomy/ch22/scalable.mlir
```

```text
%0 = vector.transfer_read %arg0[%c0], %cst : memref<?xf32>, vector<[4]xf32>
vector.transfer_write %0, %arg1[%c0] : vector<[4]xf32>, memref<?xf32>
```

`实测`：`in_bounds = [false]` 被省略，但类型里的 `[4]` 保留。降低到 LLVM dialect：

```bash
"$MLIR/mlir-opt" --convert-vector-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
  /tmp/mlir-anatomy/ch22/scalable.mlir > /tmp/mlir-anatomy/ch22/scalable.ll.mlir
```

```text
%15 = llvm.intr.stepvector : vector<[4]xi32>
%23 = llvm.icmp "slt" %15, %22 : vector<[4]xi32>
%26 = llvm.intr.masked.load(%25, %23, %12), alignment(4) : (!llvm.ptr, vector<[4]xi1>, vector<[4]xf32>) -> vector<[4]xf32>
llvm.intr.masked.store(%26, %38, %36), alignment(4) : vector<[4]xf32>, vector<[4]xi1> into !llvm.ptr
```

再翻译成 LLVM IR，scalable 类型直接变成 `<vscale x 4 x float>`：

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir /tmp/mlir-anatomy/ch22/scalable.ll.mlir
```

```text
%22 = call <vscale x 4 x i32> @llvm.stepvector.nxv4i32()
%27 = icmp slt <vscale x 4 x i32> %22, %26
%30 = call <vscale x 4 x float> @llvm.masked.load.nxv4f32.p0(ptr align 4 %29, <vscale x 4 x i1> %27, <vscale x 4 x float> zeroinitializer)
call void @llvm.masked.store.nxv4f32.p0(<vscale x 4 x float> %30, ptr align 4 %39, <vscale x 4 x i1> %37)
```

`guided`：在真实 SVE/RVV 机器上运行 scalable kernel 需要 target 支持 `+sve` 或 `+v`，并用 `mlir-runner --march=<arch>` 或交叉编译。本机是固定宽度 CPU，只验证到 LLVM IR 的 `<vscale x 4 x float>`，未执行。

## 踩雷集锦

1. **`in_bounds` 全 true 但实际越界**：不会生成 mask，直接变成普通 `llvm.load`。后果是 UB，可能读到垃圾或段错误。正确做法：动态边界用 `false`，或在上层用 `scf.if` / mask 证明范围。
2. **以为 verifier 会检查 permutation 与静态 shape**：`memref<4x8xf32>` + `vector<8x4xf32>` + identity map 能 parse 成功（实测）。后果是 lane 语义完全错。正确做法：按 map 手算切片形状，别只看能否 parse。
3. **给 `transfer_write` 加广播维**：`(d0,d1)->(0,d1)` 直接报 `should not have broadcast dimensions`。正确做法：先在 read 端广播成完整 vector，再写完整 vector。
4. **`in_bounds` 长度写成 1**：`vector<4x8xf32>` 配 `[true]` 报 `expects the in_bounds attr of same rank as permutation_map results`。正确做法：长度跟 vector rank，不是 memref rank。
5. **只跑 `--convert-vector-to-llvm` 处理固定 transfer**：pass 成功退出，但 transfer 原样留在 IR 里。正确做法：先 `--convert-vector-to-scf`，再 `--convert-vector-to-llvm`。
6. **对 scalable transfer 先跑 `--convert-vector-to-scf`**：这个 pass 对 scalable transfer 是 no-op。正确做法：scalable 直接走 `--convert-vector-to-llvm`。
7. **padding 写成 vector**：标量元素的 memref 要求 padding 是标量元素类型；给 `f32` 的 memref 传 `vector<4xf32>` 会类型不匹配。只有 base 的元素类型本身是 vector 时，padding 才是 vector。
8. **mask 形状按写入后的形状写**：read 的 mask 是 permutation **之前**的形状（`VectorOps.td:1384`）；write 的 mask 是 permutation **之后**的形状（`VectorOps.td:1642`）。写反了会报 inferred mask type 不匹配。
9. **`vector.extract` 降低后留下 `ub.poison` 就喂给 `mlir-runner`**：会报 `Dialect 'ub' not found`。正确做法：加 `--convert-ub-to-llvm`。

## 动手练习

1. **同一 copy 的两种承诺**：把 `/tmp/mlir-anatomy/ch22/copy.mlir` 的 `in_bounds` 从 `[true, true]` 改成 `[false, false]`，跑完整 LLVM 链路，确认 `llvm.load` 变成 `llvm.intr.masked.load` 且 padding 常量出现。
2. **转置读的 lane 预测**：把 `/tmp/mlir-anatomy/ch22/perm_runtime.mlir` 里 `main_read` 的 lane 从 `[7,3]` 改成 `[3,7]`，先手算它对应 `A[7,3] = 73`，再跑 `mlir-runner` 验证。
3. **改 padding 值**：把 `padding.mlir` 的 `42.0` 改成 `7.5`，起点仍为 `[0,4]`，取 lane `[0,5]`（列 9，越界），预期得到 `7.5`；再用 `in_bounds=[true,true]` 跑一次，观察结果不再是 padding。
4. **scalable 落地**：给 `scalable.mlir` 的 read 加一个 `permutation_map`（例如 2-D 版本 `(d0,d1)->(d1,d0)`），先确认能否 parse；再跑 `--convert-vector-to-llvm`，看 `stepvector` 和 mask 是否仍然生成。

## 本章重点整理

- **vector 是值，不是内存**：类型只有 shape + 元素类型；scalable 维用 `[N]` 写。
- **transfer 的六个字段**：base、indices、permutation_map、padding、mask、in_bounds。
- **permutation_map 的输入是 base 维，输出是 vector 维**：write 不允许广播维。
- **in_bounds 是承诺不是检查**：true 走普通 load，false 走 mask + padding；承诺错了是 UB。
- **padding 管值，mask 管访问，in_bounds 管边界**：三者分工不同。
- **固定 transfer 要先过 SCF**：`--convert-vector-to-scf` 拆行并引入 `vector.type_cast` 临时 buffer。
- **scalable transfer 直接走 LLVM**：`vector<[4]xf32>` 变成 `vector<[4]xf32>`（LLVM dialect）再变成 `<vscale x 4 x float>`。

## 自我检核

- [ ] 能写出 `vector<[4]xf32>` 的实际 lane 数表达式
- [ ] 能说出 `transfer_read` 与 `transfer_write` 的字段差异
- [ ] 能解释 `(d0,d1)->(d1,d0)` 在 `memref<4x8>` 上得到什么 vector 形状
- [ ] 能预测 `in_bounds` 全 true 与部分 false 的 LLVM 产物
- [ ] 能解释 padding 与 mask 的区别
- [ ] 能说出固定 transfer 与 scalable transfer 的 lowering 路径差异
- [ ] 知道 verifier 不检查静态 shape 与 permutation_map 的一致性
- [ ] 能把 `vector<[4]xf32>` 追到 `<vscale x 4 x float>`

## 延伸阅读

- **[MLIR 官方文档：Vector Dialect](https://mlir.llvm.org/docs/Dialects/Vector/)**
  - **读哪里**：Types、`vector.transfer_read`、`vector.transfer_write`、`vector.mask`。
  - **学什么**：字段的官方语义和示例，尤其是 permutation_map 的切片推导。
  - **和本章的关联**：本章的字段表和实测就是这份文档的可执行版。

- **[MLIR 源码：`VectorOps.td`](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td)**
  - **读哪里**：`Vector_TransferReadOp:1334`、`Vector_TransferWriteOp:1594`、`Vector_TypeCastOp:2667`、`Vector_MaskOp:2821`。
  - **学什么**：ODS 参数、默认值、assemblyFormat、verifier 入口。
  - **和本章的关联**：所有“契约表”条目的源头。

- **[MLIR 源码：`VectorOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Vector/IR/VectorOps.cpp)**
  - **读哪里**：`verifyTransferOp:5257`、`TransferReadOp::verify:5452`、`TransferWriteOp::verify:5962`。
  - **学什么**：哪些约束真的被检查，哪些没有。
  - **和本章的关联**：解释“为什么静态 shape 不匹配也能 parse”。

- **[LLVM LangRef：Scalable Vector Types](https://llvm.org/docs/LangRef.html#scalable-vector-types)**
  - **读哪里**：`<vscale x N x T>` 的定义和 `llvm.vscale`。
  - **学什么**：`vscale` 的运行时语义、目标相关取值范围。
  - **和本章的关联**：`vector<[4]xf32>` 最终落到 `<vscale x 4 x float>` 的依据。

---

transfer 的字段契约立住了。下一章把 vector 从“搬运”推进到“计算”：`vector.contract` 的 indexing_maps、iterator_types 与 reduction kind。

→ [Ch 23 contract/reduction/fma/outerproduct](./23-vector-contract-and-reduction.md)
