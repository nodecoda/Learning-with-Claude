# 练习 E memref → LLVM：descriptor、subview 与数值验收

> **目标**：把 memref 函数完整降到 LLVM 方言，解释 5 字段 descriptor 的 ABI；处理 `memref.subview` 与动态 shape；用 `mlir-runner` 做数值验收。做完 E1–E4，你应能独立判断“类型对了但地址错了”和“translate 不认这个 op”两类问题。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。E1–E3 均已在本机跑到 `.o` 与运行期数值；E4 已跑通断言。

## 为什么需要这个？

memref 降到 LLVM 时，最容易犯的错是把它当指针：

- `memref<4xf32>` 不是一个 `ptr`，是 5 个值：allocated ptr、aligned ptr、offset、size、stride。
- `memref.subview` 不是“加个偏移”，要先展开成 `extract_strided_metadata` + `reinterpret_cast`。
- `memref<?xf32>` 的 size 不在类型里，在 descriptor 的运行时字段里。

这四道题按依赖顺序排：E1 建立 descriptor ABI；E2 加 view；E3 把 size 变成运行时值；E4 用数值证明前面都对。

## 先建立直觉：memref 是一个五字段结构

```text
 memref<4xf32>                    LLVM 边界
 ┌─────────────────────┐         ┌──────────────────────────────┐
 │ allocated ptr       │  ────►  │ %arg0: !llvm.ptr             │
 │ aligned ptr         │  ────►  │ %arg1: !llvm.ptr             │
 │ offset: 0           │  ────►  │ %arg2: i64                   │
 │ size: 4             │  ────►  │ %arg3: i64                   │
 │ stride: 1           │  ────►  │ %arg4: i64                   │
 └─────────────────────┘         └──────────────────────────────┘
```

流水线：

```text
 e1.mlir ──mlir-opt──► e1.ll.mlir ──mlir-translate──► e1.ll ──llc──► e1.o
   memref              LLVM dialect                    LLVM IR
                           │
                           └──mlir-runner -e main──► 8.000000e+00
```

两个关键点：

1. `mlir-opt` 的产物仍是 MLIR，只是方言变成了 LLVM；`mlir-runner` 只认这个形态。
2. `mlir-translate` 只认 LLVM 方言；任何 `memref.` / `arith.` / `scf.` 残留都会让它报“方言不存在”。

## 通用工作流：三件产物、四道验收

| 步骤 | 命令 | 通过标准 |
|---|---|---|
| 验证 | `"$MLIR/mlir-opt" e1.mlir` | exit 0，无报错 |
| 降到 LLVM 方言 | `"$MLIR/mlir-opt" <passes> e1.mlir > e1.ll.mlir` | 无 `memref.` / `arith.` / `scf.` |
| 审计 | `grep -nE 'memref\.\|arith\.\|scf\.\|unrealized' e1.ll.mlir` | 无输出（或 `clean`） |
| 翻译 | `"$MLIR/mlir-translate" --mlir-to-llvmir e1.ll.mlir > e1.ll` | exit 0 |
| 目标码 | `"$MLIR/llc" -filetype=obj e1.ll -o e1.o` | 生成 `.o` |
| 数值 | `"$MLIR/mlir-runner" -e main --entry-point-result=f32 e1.ll.mlir` | 返回期望值 |

先做一次环境检查：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" --version
```

```text
LLVM version 24.0.0git
Optimized build with assertions.
```

## E1 把一个 memref 函数降到 LLVM 并跑出 8.0

### 目标

`@scale` 接收两个 `memref<4xf32>` 和一个 `f32`，逐元素相乘；`@main` 分配、填 `1..4`、调用、返回 `out[3]`。期望 `4 * 2 = 8`。

### 输入 IR（保存为 e1.mlir）

```mlir
func.func @scale(%in: memref<4xf32>, %out: memref<4xf32>, %k: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %v0 = memref.load %in[%c0] : memref<4xf32>
  %v1 = memref.load %in[%c1] : memref<4xf32>
  %v2 = memref.load %in[%c2] : memref<4xf32>
  %v3 = memref.load %in[%c3] : memref<4xf32>
  %s0 = arith.mulf %v0, %k : f32
  %s1 = arith.mulf %v1, %k : f32
  %s2 = arith.mulf %v2, %k : f32
  %s3 = arith.mulf %v3, %k : f32
  memref.store %s0, %out[%c0] : memref<4xf32>
  memref.store %s1, %out[%c1] : memref<4xf32>
  memref.store %s2, %out[%c2] : memref<4xf32>
  memref.store %s3, %out[%c3] : memref<4xf32>
  return
}

func.func @main() -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %k = arith.constant 2.0 : f32
  %a0 = arith.constant 1.0 : f32
  %a1 = arith.constant 2.0 : f32
  %a2 = arith.constant 3.0 : f32
  %a3 = arith.constant 4.0 : f32
  %in = memref.alloc() : memref<4xf32>
  %out = memref.alloc() : memref<4xf32>
  memref.store %a0, %in[%c0] : memref<4xf32>
  memref.store %a1, %in[%c1] : memref<4xf32>
  memref.store %a2, %in[%c2] : memref<4xf32>
  memref.store %a3, %in[%c3] : memref<4xf32>
  func.call @scale(%in, %out, %k) : (memref<4xf32>, memref<4xf32>, f32) -> ()
  %r = memref.load %out[%c3] : memref<4xf32>
  memref.dealloc %in : memref<4xf32>
  memref.dealloc %out : memref<4xf32>
  return %r : f32
}
```

### 命令

```bash
"$MLIR/mlir-opt" --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --reconcile-unrealized-casts \
  e1.mlir > e1.ll.mlir
grep -nE 'memref\.|arith\.|func\.|scf\.|unrealized_conversion_cast' e1.ll.mlir || echo clean
"$MLIR/mlir-translate" --mlir-to-llvmir e1.ll.mlir > e1.ll
"$MLIR/llc" -filetype=obj e1.ll -o e1.o
"$MLIR/mlir-runner" -e main --entry-point-result=f32 e1.ll.mlir
```

### 期望

```text
clean
8.000000e+00
```

### 验收表

| 检查项 | 命令 | 期望 | 实测 |
|---|---|---|---|
| verifier | `"$MLIR/mlir-opt" e1.mlir` | exit 0 | 0 |
| 无高层 op | `grep -nE 'memref\.\|arith\.\|func\.\|scf\.' e1.ll.mlir` | 无输出 | `clean` |
| translate | `"$MLIR/mlir-translate" --mlir-to-llvmir e1.ll.mlir` | exit 0 | 0 |
| llc | `"$MLIR/llc" -filetype=obj e1.ll -o e1.o` | 生成 `.o` | 1472 B |
| 运行 | `"$MLIR/mlir-runner" -e main --entry-point-result=f32 e1.ll.mlir` | `8.0` | `8.000000e+00` |
| ABI | `grep 'llvm.func @scale' e1.ll.mlir` | 11 个参数 | 11 |

### 参考答案要点

`@scale` 的 LLVM 签名是：

```text
llvm.func @scale(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64,
                 %arg3: i64, %arg4: i64,
                 %arg5: !llvm.ptr, %arg6: !llvm.ptr, %arg7: i64,
                 %arg8: i64, %arg9: i64, %arg10: f32)
```

前 5 个是 `%in` 的 descriptor，后 5 个是 `%out`，最后是 `%k`。`memref.load` 被降成“从 descriptor 取 aligned ptr（`llvm.extractvalue`）+ GEP + `llvm.load`”；`memref.alloc` 变成 `llvm.call @malloc`，`memref.dealloc` 变成 `llvm.call @free`。

## E2 加 memref.subview：先 expand，再 finalize

### 目标

把 E1 的 `memref<4xf32>` 改成 `memref<8xf32>`，用 `memref.subview [2] [4] [1]` 取中间 4 个元素。`@main` 在 `in[2..5]` 填 `3..6`，`k=10`，期望 `out[5] = 6 * 10 = 60`。

### 输入 IR（保存为 e2.mlir）

```mlir
func.func @scale_slice(%in: memref<8xf32>, %out: memref<8xf32>, %k: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %in_sub = memref.subview %in[2] [4] [1]
      : memref<8xf32> to memref<4xf32, strided<[1], offset: 2>>
  %out_sub = memref.subview %out[2] [4] [1]
      : memref<8xf32> to memref<4xf32, strided<[1], offset: 2>>
  %v0 = memref.load %in_sub[%c0] : memref<4xf32, strided<[1], offset: 2>>
  %v1 = memref.load %in_sub[%c1] : memref<4xf32, strided<[1], offset: 2>>
  %v2 = memref.load %in_sub[%c2] : memref<4xf32, strided<[1], offset: 2>>
  %v3 = memref.load %in_sub[%c3] : memref<4xf32, strided<[1], offset: 2>>
  %s0 = arith.mulf %v0, %k : f32
  %s1 = arith.mulf %v1, %k : f32
  %s2 = arith.mulf %v2, %k : f32
  %s3 = arith.mulf %v3, %k : f32
  memref.store %s0, %out_sub[%c0] : memref<4xf32, strided<[1], offset: 2>>
  memref.store %s1, %out_sub[%c1] : memref<4xf32, strided<[1], offset: 2>>
  memref.store %s2, %out_sub[%c2] : memref<4xf32, strided<[1], offset: 2>>
  memref.store %s3, %out_sub[%c3] : memref<4xf32, strided<[1], offset: 2>>
  return
}

func.func @main() -> f32 {
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %c5 = arith.constant 5 : index
  %k = arith.constant 10.0 : f32
  %a3 = arith.constant 3.0 : f32
  %a4 = arith.constant 4.0 : f32
  %a5 = arith.constant 5.0 : f32
  %a6 = arith.constant 6.0 : f32
  %in = memref.alloc() : memref<8xf32>
  %out = memref.alloc() : memref<8xf32>
  memref.store %a3, %in[%c2] : memref<8xf32>
  memref.store %a4, %in[%c3] : memref<8xf32>
  memref.store %a5, %in[%c4] : memref<8xf32>
  memref.store %a6, %in[%c5] : memref<8xf32>
  func.call @scale_slice(%in, %out, %k) : (memref<8xf32>, memref<8xf32>, f32) -> ()
  %r = memref.load %out[%c5] : memref<8xf32>
  memref.dealloc %in : memref<8xf32>
  memref.dealloc %out : memref<8xf32>
  return %r : f32
}
```

### 命令

```bash
"$MLIR/mlir-opt" --expand-strided-metadata --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm \
  --convert-cf-to-llvm --reconcile-unrealized-casts \
  e2.mlir > e2.ll.mlir
grep -nE 'memref\.|arith\.|func\.|scf\.|unrealized_conversion_cast' e2.ll.mlir || echo clean
"$MLIR/mlir-translate" --mlir-to-llvmir e2.ll.mlir > e2.ll
"$MLIR/llc" -filetype=obj e2.ll -o e2.o
"$MLIR/mlir-runner" -e main --entry-point-result=f32 e2.ll.mlir
```

### 期望

```text
clean
6.000000e+01
```

### 验收表

| 检查项 | 命令 | 期望 | 实测 |
|---|---|---|---|
| expand 必要 | 去掉 `--expand-strided-metadata` 再 translate | `memref.subview` 报错 | 复现 |
| 无高层 op | `grep -nE 'memref\.' e2.ll.mlir` | 无输出 | `clean` |
| translate | `"$MLIR/mlir-translate" --mlir-to-llvmir e2.ll.mlir` | exit 0 | 0 |
| llc | `"$MLIR/llc" -filetype=obj e2.ll -o e2.o` | 生成 `.o` | 1472 B |
| 运行 | `"$MLIR/mlir-runner" -e main --entry-point-result=f32 e2.ll.mlir` | `60.0` | `6.000000e+01` |
| subview 降级 | `grep -c 'extractvalue\|insertvalue' e2.ll.mlir` | 非 0 | 有 |

### 参考答案要点

`memref.subview` 的类型 `memref<4xf32, strided<[1], offset: 2>>` 已经写明静态 offset=2。`--expand-strided-metadata` 把它变成 `memref.extract_strided_metadata` + `memref.reinterpret_cast`，`--finalize-memref-to-llvm` 再把这两个 op 变成 descriptor 的 `llvm.extractvalue` / `llvm.insertvalue`。

如果跳过 expand，translate 会报：

```text
error: Dialect `memref' not found for custom op 'memref.subview'
```

如果把 finalize 放在 expand 前面，会留下 `memref.extract_strided_metadata`，报错同理。顺序必须是 **expand → finalize**。

## E3 动态 shape：descriptor 的 size 字段

### 目标

`@dyn_fill` 接收 `memref<?xf32>`，用 `memref.dim` 取运行时长度，循环写入 `%v`；`@main` 分配 5 个元素，填 `3.5`，返回 `m[4]`。期望 `3.5`。

### 输入 IR（保存为 e3.mlir）

```mlir
func.func @dyn_fill(%m: memref<?xf32>, %v: f32) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %n = memref.dim %m, %c0 : memref<?xf32>
  scf.for %i = %c0 to %n step %c1 {
    memref.store %v, %m[%i] : memref<?xf32>
  }
  return
}

func.func @main() -> f32 {
  %n = arith.constant 5 : index
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %v = arith.constant 3.5 : f32
  %m = memref.alloc(%n) : memref<?xf32>
  func.call @dyn_fill(%m, %v) : (memref<?xf32>, f32) -> ()
  %r = memref.load %m[%c4] : memref<?xf32>
  memref.dealloc %m : memref<?xf32>
  return %r : f32
}
```

### 命令

```bash
"$MLIR/mlir-opt" --convert-scf-to-cf --expand-strided-metadata \
  --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts e3.mlir > e3.ll.mlir
grep -nE 'memref\.|arith\.|func\.|scf\.' e3.ll.mlir || echo clean
"$MLIR/mlir-translate" --mlir-to-llvmir e3.ll.mlir > e3.ll
"$MLIR/llc" -filetype=obj e3.ll -o e3.o
"$MLIR/mlir-runner" -e main --entry-point-result=f32 e3.ll.mlir
```

### 期望

```text
clean
3.500000e+00
```

### 验收表

| 检查项 | 命令 | 期望 | 实测 |
|---|---|---|---|
| 动态 signature | `grep 'llvm.func @dyn_fill' e3.ll.mlir` | 5 字段 + `f32` | 6 参数 |
| size 读取 | `grep 'extractvalue.*\[3, 0\]' e3.ll.mlir` | 从 descriptor 取 size | 有 |
| 无高层 op | `grep -nE 'memref\.\|scf\.' e3.ll.mlir` | 无输出 | `clean` |
| translate | `"$MLIR/mlir-translate" --mlir-to-llvmir e3.ll.mlir` | exit 0 | 0 |
| llc | `"$MLIR/llc" -filetype=obj e3.ll -o e3.o` | 生成 `.o` | 1304 B |
| 运行 | `"$MLIR/mlir-runner" -e main --entry-point-result=f32 e3.ll.mlir` | `3.5` | `3.500000e+00` |

### 参考答案要点

`memref<?xf32>` 的 descriptor 类型仍是
`!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>`；动态性体现在字段是运行时值，不是类型里的 `?`。函数内 `memref.dim` 被降成：

```text
%8 = llvm.extractvalue %5[3, 0] : !llvm.struct<...>
```

`memref.alloc(%n)` 分配的是 `n * sizeof(f32)` 字节；LLVM 输出用 `llvm.getelementptr %zero[%n] : (!llvm.ptr, i64) -> !llvm.ptr, f32` 再 `ptrtoint` 得到字节数，元素大小折进 GEP 的 `elem_type`，没有单独的乘法指令。

## E4 用 mlir-runner 做数值验收

### 目标

把 E1–E3 的输出当作黑盒：只通过 `mlir-runner` 的返回值判断对错；错误期望必须让脚本失败。

### 命令

```bash
check() {
  file=$1; want=$2
  got=$("$MLIR/mlir-runner" -e main --entry-point-result=f32 "$file")
  awk -v g="$got" -v e="$want" -v f="$file" 'BEGIN {
    if (g+0 != e+0) { printf "FAIL %s got=%s want=%s\n", f, g, e; exit 1 }
    printf "PASS %s got=%s\n", f, g
  }'
}
check e1.ll.mlir 8.0
check e2.ll.mlir 60.0
check e3.ll.mlir 3.5
check e1.ll.mlir 9.0 || echo "negative check failed as expected"
```

### 期望

```text
PASS e1.ll.mlir got=8.000000e+00
PASS e2.ll.mlir got=6.000000e+01
PASS e3.ll.mlir got=3.500000e+00
FAIL e1.ll.mlir got=8.000000e+00 want=9.0
negative check failed as expected
```

### 验收表

| 检查项 | 命令 | 期望 | 实测 |
|---|---|---|---|
| E1 数值 | `check e1.ll.mlir 8.0` | PASS | PASS |
| E2 数值 | `check e2.ll.mlir 60.0` | PASS | PASS |
| E3 数值 | `check e3.ll.mlir 3.5` | PASS | PASS |
| 负例 | `check e1.ll.mlir 9.0` | exit 1 | FAIL |
| 输入形态 | 直接喂 `e1.mlir` | 解析失败 | `Dialect 'func' not found` |

### 卡点与前提

E4 没有卡点，但有一个硬前提：**`mlir-runner` 只解析 LLVM 方言**。直接喂高级 IR：

```bash
"$MLIR/mlir-runner" -e main --entry-point-result=f32 e1.mlir
```

```text
loc("e1.mlir":1:1): error: Dialect `func' not found for custom op 'func.func'
could not parse the input IR
```

所以 E4 必须跑 `e1.ll.mlir` / `e2.ll.mlir` / `e3.ll.mlir`，不能跑 `e1.mlir`。另外，`mlir-runner` 打印的是 C 风格浮点（`8.000000e+00`），用字符串比较会误判，脚本里必须做数值比较。

## 速查：契约与 op 族
### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| memref 参数在 LLVM 边界展开为 5 字段 | `LLVMTypeConverter` | call 参数数错、offset/stride 错 | 数 `llvm.func` 参数 |
| descriptor 顺序：allocated, aligned, offset, sizes, strides | `MemRefDescriptor` | 读错地址或 size | 看 `insertvalue` / `extractvalue` 下标 |
| `memref.alloc/dealloc` 变成 malloc/free | `finalize-memref-to-llvm` | leftover `memref.alloc` | translate 前 grep |
| `memref.subview` 先展开成 metadata + reinterpret | `expand-strided-metadata` | `memref.subview` 残留 | grep `memref.` |
| expand 必须在 finalize 之前 | pass pipeline | `memref.extract_strided_metadata` 残留 | 检查命令顺序 |
| 静态 memref 的 size/stride 是常量，动态的是运行时值 | descriptor + lowering | 误以为类型里有 `?` | 看 `extractvalue` |
| `llvm.func` 只接受 LLVM 类型 | parser | memref/index 直接 parse 失败 | `mlir-opt` 首读 |
| `mlir-translate` 只接受 LLVM 方言 | `ModuleTranslation` | `Dialect ... not found` | grep + translate |
| `mlir-runner` 只接受 LLVM 方言 | runner parser | `Dialect 'func' not found` | 先降级再跑 |

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 分配 | `memref.alloc` / `memref.dealloc` | 堆 buffer 与 descriptor | finalize → `malloc` / `free` |
| 视图 | `memref.subview` | offset/size/stride 视图 | expand → metadata + reinterpret |
| 访问 | `memref.load` / `memref.store` | 按 descriptor 算地址 | finalize → GEP + load/store |
| 形状 | `memref.dim` | 读运行时 size | finalize → `extractvalue` |
| 高级调用 | `func.func` / `func.call` | 高级签名与调用 | `convert-func-to-llvm` |
| LLVM 调用 | `llvm.func` / `llvm.call` | 展开后的 ABI 签名 | translate / llc |
| descriptor | `llvm.insertvalue` / `llvm.extractvalue` | pack/unpack 5 字段 | memref lowering |
| 地址 | `llvm.getelementptr` | 元素地址与分配大小 | load/store / malloc size |
| 算术 | `arith.mulf` → `llvm.fmul` | 标量乘法 | `convert-arith-to-llvm` |
| 控制 | `scf.for` → `llvm.br` / `llvm.cond_br` | 循环 CFG | `convert-scf-to-cf` + `convert-cf-to-llvm` |

## 踩雷集锦

1. **把 memref 当一个指针**：错误写法是 `llvm.call @scale(%in, %out, %k)`；真实报错 `expected 11, but got 3`；正确做法是按 5 字段展开。
2. **跳过 `--expand-strided-metadata`**：错误写法是只跑 finalize；真实报错 `Dialect 'memref' not found ... memref.subview`；正确做法是 expand 在前。
3. **expand 与 finalize 顺序反了**：错误写法 `--finalize-memref-to-llvm --expand-strided-metadata`；真实报错 `... memref.extract_strided_metadata`；正确做法是 expand 先跑。
4. **直接对 `func.func` 跑 runner**：错误写法 `mlir-runner e1.mlir`；真实报错 `Dialect 'func' not found`；正确做法是先 `mlir-opt` 降到 LLVM 方言。
5. **用字符串比较浮点输出**：错误写法 `[ "$out" = "8.0" ]`；后果是 `8.000000e+00` 判不等；正确做法是 awk 数值比较。
6. **以为 `memref<?xf32>` 的 descriptor 类型里有 `?`**：错误写法是找 `array<? x i64>`；后果是找不到；正确做法是看运行时 `extractvalue`，类型仍是 `array<1 x i64>`。
7. **忘记 `--convert-scf-to-cf`**：错误写法是只跑 finalize；后果是 `scf.for` 残留；正确做法是 E3 的命令顺序。

## 动手练习（加练）

1. 把 E1 的 `%k` 改成 `3.5`，期望 `out[3] = 14.0`；用 E4 的 `check` 验证。
2. 把 E3 的 `%n` 改成 `7`，把 `%c4` 改成 `%c6`，期望仍为 `3.5`；验证动态 size 确实来自 descriptor。

## 本章重点整理

- **memref 是 descriptor，不是指针**：rank-r 参数在 LLVM 边界占 `2+1+2r` 个标量。
- **descriptor 字段顺序固定**：allocated、aligned、offset、sizes、strides。
- **静态与动态的差别在运行时值**：`memref<?xf32>` 的 size 仍是 `array<1 x i64>` 的一个元素。
- **subview 要两段降级**：expand-strided-metadata → finalize-memref-to-llvm。
- **translate 是方言门**：任何 `memref.` / `arith.` / `scf.` 残留都会失败。
- **runner 是执行门**：只吃 LLVM 方言，数值比较要用 awk 而不是字符串。

## 自我检核

- [ ] 能画出 memref descriptor 的 5 个字段
- [ ] 能算出 rank-1 / rank-2 memref 参数各占几个 LLVM 参数
- [ ] 能解释 `memref.subview` 为什么需要 `expand-strided-metadata`
- [ ] 能说出 expand 和 finalize 的先后顺序
- [ ] 能解释 `memref<?xf32>` 的 size 在 LLVM 里怎么读
- [ ] 能写出 E4 的数值断言脚本

## 延伸阅读

- **源码：`mlir/include/mlir/Conversion/LLVMCommon/MemRefBuilder.h`**
  - **读哪里**：`MemRefDescriptor` 与 `pack` 的字段顺序。
  - **学什么**：5 字段 descriptor 的真实构造。
  - **和本章关联**：E1/E3 的 ABI 解释。

- **源码：`mlir/include/mlir/Conversion/Passes.td:1040`**
  - **读哪里**：`finalize-memref-to-llvm` 的 description。
  - **学什么**：它明确要求复杂 memref op 先跑 `expand-strided-metadata`。
  - **和本章关联**：E2 的报错根因。

- **源码：`mlir/include/mlir/Dialect/MemRef/Transforms/Passes.td:270`**
  - **读哪里**：`ExpandStridedMetadataPass` 的定义。
  - **学什么**：subview 被展开成哪些 op。
  - **和本章关联**：E2 的中间产物。

---

下一章把同样的方法搬到 GPU：`gpu.launch`、grid/block/thread 与 kernel outlining。

→ [Ch 31 GPU 执行模型](./31-gpu-execution-model.md)
