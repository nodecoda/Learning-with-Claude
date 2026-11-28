# Ch 29 translation 与 ABI：从 MLIR 到 LLVM IR 到 .o

> **目标**：学完本章，你能独立跑通 tensor→memref→LLVM→translate→llc；能数清每个 memref 参数在 ABI 上展开成几个标量；能解释 `llvm.emit_c_interface` 生成的包装器形状；能用 `mlir-runner` 验证一个最小函数的真实返回值。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。本章所有 `实测` 均在该构建上运行，输入使用课程基线 `e2e.mlir`（matmul + relu，tensor 语义）。

## 为什么需要这个？

本章跨过最后两条边界：`mlir-translate --mlir-to-llvmir` 把 LLVM dialect 逐 op 翻译成 `llvm::Module`；`llc` 把 `.ll` 变成目标文件。

跨边界时最容易出问题的不是指令，而是 **ABI**：一个 `memref<4x8xf32>` 参数到了 LLVM IR 会变成 7 个标量；返回 memref 的函数会返回 5 字段 struct；从 C 调用还需要 `_mlir_ciface_` 包装器。这些数字都能从源码和真实输出里数出来。

## 先建立直觉：三段流水线，两个类型边界

```text
tensor IR（shape 是类型的一部分）
    │  --one-shot-bufferize='bufferize-function-boundaries'
    ▼
memref IR（descriptor 语义：ptr/ptr/offset/sizes/strides）
    │  --convert-linalg-to-loops --convert-scf-to-cf
    │  --finalize-memref-to-llvm --convert-arith-to-llvm
    │  --convert-func-to-llvm --convert-cf-to-llvm
    │  --reconcile-unrealized-casts
    ▼
LLVM dialect（!llvm.ptr / !llvm.struct / llvm.func）
    │  mlir-translate --mlir-to-llvmir
    ▼
LLVM IR（define { ptr, ptr, i64, [2 x i64], [2 x i64] } @...）
    │  llc -filetype=obj
    ▼
e2e.o
```

两个边界各有一张“类型翻译表”：

- bufferize：`tensor<4x8xf32>` → `memref<4x8xf32, strided<[?, ?], offset: ?>>`；
- LLVM lowering：`memref<4x8xf32>` → `!llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>`，函数参数再拆成 `3 + 2*rank = 7` 个标量。

## 全链路实测：复现 3.2

输入 `e2e.mlir`：

```mlir
func.func @matmul_relu(%A: tensor<4x8xf32>, %B: tensor<8x16xf32>,
                       %C: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %zero = arith.constant 0.0 : f32
  %0 = linalg.matmul ins(%A, %B : tensor<4x8xf32>, tensor<8x16xf32>)
                     outs(%C : tensor<4x16xf32>) -> tensor<4x16xf32>
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%0 : tensor<4x16xf32>) outs(%C : tensor<4x16xf32>) {
    ^bb0(%in: f32, %out: f32):
      %m = arith.maximumf %in, %zero : f32
      linalg.yield %m : f32
  } -> tensor<4x16xf32>
  return %1 : tensor<4x16xf32>
}
```

命令：

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
mkdir -p /tmp/mlir-anatomy/ch29 && cd /tmp/mlir-anatomy/ch29

"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --convert-scf-to-cf --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts e2e.mlir > e2e.ll.mlir

"$MLIR/mlir-translate" --mlir-to-llvmir e2e.ll.mlir > e2e.ll
"$MLIR/llc" -filetype=obj e2e.ll -o e2e.o
```

真实结果：

```text
opt rc=0
translate rc=0
llc rc=0
-rw-rw-r-- 1 ubuntu ubuntu 7367 e2e.ll
-rw-rw-r-- 1 ubuntu ubuntu 1216 e2e.o
```

`1216` 字节与课程基线一致。`.ll` 里的函数定义：

```text
define { ptr, ptr, i64, [2 x i64], [2 x i64] } @matmul_relu(
    ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6,
    ptr %7, ptr %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13,
    ptr %14, ptr %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20)
```

这不是“21 个随便的参数”。它是 3 个 memref × 7 个标量，顺序固定。

## 数清参数：descriptor 5 字段，展开 3+2r 标量

`memref` 的 LLVM 类型是一个 5 字段 struct：

| 字段下标 | 字段 | 类型 | 含义 |
|---|---|---|---|
| 0 | allocatedPtr | `!llvm.ptr` | 原始分配指针（给 dealloc 用） |
| 1 | alignedPtr | `!llvm.ptr` | 对齐后的数据指针 |
| 2 | offset | `i64` | 起始元素偏移 |
| 3 | sizes | `array<rank x i64>` | 每维大小 |
| 4 | strides | `array<rank x i64>` | 每维步长 |

字段常量定义在 `MemRefDescriptor.h:16`：allocatedPtr=0、alignedPtr=1、offset=2、size=3、stride=4。

函数参数会被 **unpack** 成标量。元素个数由 `MemRefBuilder.cpp:262` 的 `getNumUnpackedValues` 给出：

```text
return 3 + 2 * type.getRank();
```

于是有：

| rank | struct 字段数 | 展开标量数 | 例子 |
|---|---|---|---|
| 0 | 3（ptr/ptr/offset，无数组） | 3 | `memref<f32>` |
| 1 | 5 | 5 | `memref<4xi32>` |
| 2 | 5 | 7 | `memref<4x8xf32>`（e2e 的 A/B/C） |
| 3 | 5 | 9 | `memref<2x3x4xf32>` |

e2e 的 21 个参数按 7 个一组切分：`%arg0..%arg6` 是 A，`%arg7..%arg13` 是 B，`%arg14..%arg20` 是 C。用一条命令复核：

```bash
sed -n '2p' e2e.ll.mlir | sed 's/^[^(]*(//; s/).*//' | tr ',' '\n' | wc -l
```

```text
21
```

注意这里第一个 `sed` 必须锚定 `^[^(]*`：函数返回类型里也有 `struct<(`，贪婪匹配会从那里切开，数出 5。

### 返回值：56 字节 struct 与 sret

返回的 memref 不再拆成参数，而是一个 5 字段 struct 按值返回。大小：

```text
2 * 8 (ptr) + 8 (offset) + 2 * 8 (sizes) + 2 * 8 (strides) = 56 字节
```

x86-64 SysV 的返回值超过 16 字节，因此 `llc` 用隐藏指针（sret）传递。`e2e.s` 的开头和结尾能直接看到：

```text
matmul_relu:
	movq	%rdi, %rax          # 保存 sret 结果指针
	...
	movq	%r11, (%rcx)        # 之后 7 条 store，每 8 字节
	movq	%rdx, 48(%rcx)      # 合计 56 字节
```

这就是“MLIR 层返回 memref，C 层实际多一个隐藏参数”的完整链路。

## mlir-translate 到底做什么

`mlir-translate` 不是 lowering pass。它只做逐 op 翻译：

- 输入必须是 LLVM dialect（或已注册 `LLVMTranslationInterface` 的方言）；
- 每个 op 调 `convertOperation`，由对应方言实现生成 `llvm::Instruction`；
- 遇到不认识的方言，直接失败，不会“顺手 lower 一下”。

源码路径：

- 注册入口：`mlir/lib/Target/LLVMIR/ConvertToLLVMIR.cpp:25` 的 `registerToLLVMIRTranslation()`，注册名就是 `mlir-to-llvmir`；
- 逐 op 分发：`ModuleTranslation.cpp:1032` 的 `convertOperationImpl`；
- 接口定义：`LLVMTranslationInterface.h:38`；
- 模块入口：`ModuleTranslation.cpp:2727` 的 `translateModuleToLLVMIR`。

### 实测：把 tensor IR 直接喂给 translate

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir e2e.mlir
```

```text
e2e.mlir:2:11: error: Dialect `arith' not found for custom op 'arith.constant'
  %zero = arith.constant 0.0 : f32
          ^
note: Available dialects: acc, arm_neon, arm_sme, arm_sve, builtin, dlti,
func, gpu, llvm, nvvm, omp, ptr, rocdl, spirv, vcix, xevm
```

这是一条很有用的错误：它列出了 translate 实际注册的方言。`arith` 不在其中，所以必须先落成 LLVM dialect。

### 实测：漏掉 reconcile 会留下 cast

```bash
"$MLIR/mlir-opt" --one-shot-bufferize='bufferize-function-boundaries' \
  --convert-linalg-to-loops --convert-scf-to-cf --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  e2e.mlir > no-reconcile.mlir
grep -c 'unrealized_conversion_cast' no-reconcile.mlir
```

```text
27
```

translate 会明确拒绝：

```text
error: LLVM Translation failed for operation: builtin.unrealized_conversion_cast
    %8 = builtin.unrealized_conversion_cast %7
        : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
          to memref<8x16xf32, strided<[?, ?], offset: ?>>
```

`--reconcile-unrealized-casts` 不是可选的美化步骤，而是让 IR 变成可翻译形态的收尾。

## emit_c_interface：给 C 调用者的入口

默认情况下，一个 `func.func` 里的 memref 参数会被拆成标量。C 调用者没法按这个签名传参，因为 C 只认识“指向 descriptor struct 的指针”。

`llvm.emit_c_interface` 解决这个问题。属性名定义在 `LLVMDialect.td:95`；`FuncToLLVM.cpp:476` 检查它，`:514` 决定是否生成包装器。

```mlir
module {
  func.func @addi(%a: memref<4xi32>, %b: memref<4xi32>, %out: memref<4xi32>)
      attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %x = memref.load %a[%c0] : memref<4xi32>
    %y = memref.load %b[%c0] : memref<4xi32>
    %z = arith.addi %x, %y : i32
    memref.store %z, %out[%c0] : memref<4xi32>
    return
  }
}
```

```bash
"$MLIR/mlir-opt" --convert-func-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --reconcile-unrealized-casts ciface.mlir > ciface.ll.mlir
grep -n 'llvm.func' ciface.ll.mlir
```

真实输出（节选）：

```text
llvm.func @addi(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64,
                %arg3: i64, %arg4: i64,
                %arg5: !llvm.ptr, ... %arg9: i64,
                %arg10: !llvm.ptr, ... %arg14: i64)
    attributes {llvm.emit_c_interface}

llvm.func @_mlir_ciface_addi(%arg0: !llvm.ptr, %arg1: !llvm.ptr,
                             %arg2: !llvm.ptr)
    attributes {llvm.emit_c_interface}
```

三件事同时发生：原函数 `@addi` 仍是 15 个标量（3 个 rank-1 memref × 5）；额外生成 `@_mlir_ciface_addi`，每个 memref 变成一个 `!llvm.ptr`；包装器内部 `llvm.load` 出 descriptor、`extractvalue` 拆字段，再调用 `@addi`。

translate 后的包装器开头：

```text
define void @_mlir_ciface_addi(ptr %0, ptr %1, ptr %2) {
  %4 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %0, align 8
  %5 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %4, 0
  ...
  call void @addi(ptr %5, ptr %6, i64 %7, i64 %8, i64 %9, ptr %11, ...)
```

命名规则是 `_mlir_ciface_{原函数名}`（`FuncToLLVM.cpp:131`、`:198`）。包装器分两种：

- 原函数有定义 → `wrapForExternalCallers`（`:119`），给外部调用者用；
- 原函数是声明 → `wrapExternalFunction`（`:179`），把标量调用打包成 descriptor 指针再转发给外部实现。

### 返回 memref：结果变成第一个参数

```mlir
func.func @ident(%a: memref<4xi32>) -> memref<4xi32>
    attributes {llvm.emit_c_interface} {
  return %a : memref<4xi32>
}
```

```text
llvm.func @_mlir_ciface_ident(%arg0: !llvm.ptr, %arg1: !llvm.ptr)
```

`%arg0` 是结果 descriptor 的写出地址，`%arg1` 才是输入。包装器最后一条：

```text
llvm.store %6, %arg0
    : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>, !llvm.ptr
```

这对应源码注释“returned memrefs are passed via pointers to a C struct as additional argument”（`FuncToLLVM.cpp:114`）。

bare pointer 调用约定会关掉包装器：

```bash
"$MLIR/mlir-opt" --convert-func-to-llvm='use-bare-ptr-memref-call-conv=1' \
  --finalize-memref-to-llvm --convert-arith-to-llvm \
  --reconcile-unrealized-casts ciface.mlir > ciface-bare.mlir
grep -c '_mlir_ciface' ciface-bare.mlir
```

```text
0
```

签名变成 3 个裸 `!llvm.ptr`，`llvm.emit_c_interface` 属性还在，但不再生成包装器。原因在 `FuncToLLVM.cpp:476`：`emitCWrapper` 只有在 `!useBarePtrCallConv` 时才生效。

### ABI 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| 参数按 `3+2*rank` 个标量展开 | `getNumUnpackedValues`（`MemRefBuilder.cpp:262`） | 调用方少传/多传，栈错位 | 数 `llvm.func` 参数 |
| 字段顺序 ptr/ptr/offset/sizes/strides | `MemRefDescriptor.h:16` | 把 offset 当 size，地址全错 | 看 `insertvalue` 的下标 |
| memref 返回值是 5 字段 struct | `convertMemRefType`（`TypeConverter.cpp:539`） | C 侧按指针收结果，读到垃圾 | 看 `define` 的返回类型 |
| C 入口名是 `_mlir_ciface_<name>` | `FuncToLLVM.cpp:131` | `dlsym` 找不到符号 | `grep _mlir_ciface` |
| 返回 memref 时结果指针是第 0 个参数 | `wrapForExternalCallers`（`:119`） | 参数整体错位 | 看包装器签名 |
| translate 只接受已注册方言 | `LLVMTranslationInterface`（`:38`） | `Dialect ... not found` | 先跑完全部 lowering |

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 函数边界 | `func.func` / `llvm.func` | 源签名与 LLVM 签名；参数展开发生在这里 | `convert-func-to-llvm` |
| C 接口 | `llvm.emit_c_interface` + `_mlir_ciface_*` | 把 descriptor 指针适配成标量调用 | C/C++、ExecutionEngine |
| 调用 | `llvm.call` | 按声明签名直接调用，无隐式适配 | 包装器、跨模块函数 |
| 聚合 | `llvm.insertvalue` / `llvm.extractvalue` | pack/unpack descriptor | `MemRefDescriptor` |
| 访存 | `llvm.load` / `llvm.store` | 包装器从指针读/写 descriptor | C 接口边界 |
| 常量 | `llvm.mlir.constant` | size/stride/索引常量 | bufferize 后的静态形状 |

## mlir-runner：验证 ABI 真的能跑

`mlir-runner` 是 JIT 执行器。它接受 LLVM dialect 模块，用 `-e` 指定入口函数，用 `--entry-point-result` 告诉它怎么解释返回值。

### 最小函数

```mlir
module {
  llvm.func @main() -> i32 {
    %c = llvm.mlir.constant(42 : i32) : i32
    llvm.return %c : i32
  }
}
```

```bash
"$MLIR/mlir-runner" run.mlir -e main --entry-point-result=i32
```

```text
42
```

不加 `--entry-point-result` 会失败：

```text
Error: only single f32 function result supported
```

这不是函数错了，而是 runner 不知道把返回值按 i32 还是 f32 解释。

### 实测：跑一个带 memref 参数的函数

```mlir
func.func @id1(%m: memref<1xi32>) -> i32 {
  %c0 = arith.constant 0 : index
  %v = memref.load %m[%c0] : memref<1xi32>
  return %v : i32
}
func.func @main() -> i32 {
  %buf = memref.alloca() : memref<1xi32>
  %c0 = arith.constant 0 : index
  %c100 = arith.constant 100 : i32
  memref.store %c100, %buf[%c0] : memref<1xi32>
  %s = func.call @id1(%buf) : (memref<1xi32>) -> i32
  return %s : i32
}
```

先 lower，再跑：

```bash
"$MLIR/mlir-opt" --convert-func-to-llvm --finalize-memref-to-llvm \
  --convert-arith-to-llvm --reconcile-unrealized-casts run-sum.mlir > run-sum.ll.mlir
"$MLIR/mlir-runner" run-sum.ll.mlir -e main --entry-point-result=i32
```

```text
100
```

调用点的形状正是 ABI：

```text
%19 = llvm.call @id1(%14, %15, %16, %17, %18)
    : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i32
```

### 不能直接跑 func/arith

```bash
"$MLIR/mlir-runner" run-memref.mlir -e main --entry-point-result=i32
```

```text
error: Dialect `func' not found for custom op 'func.func'
could not parse the input IR
```

runner 的方言注册范围比 `mlir-opt` 窄。实践规则：**先降到 LLVM dialect，再交给 runner。**

## 踩雷集锦

1. **把 tensor IR 直接喂给 translate**：`Dialect 'arith' not found for custom op 'arith.constant'`。正确做法：先跑完整 lowering 到 LLVM dialect。
2. **漏掉 `--reconcile-unrealized-casts`**：留下 27 个 cast，translate 报 `LLVM Translation failed for operation: builtin.unrealized_conversion_cast`。正确做法：把它作为 pipeline 最后一步。
3. **把 `.ll.mlir` 直接交给 llc**：`error: expected 'module asm'`。正确做法：先 `mlir-translate --mlir-to-llvmir` 得到 `.ll`。
4. **以为每个 memref 参数都是 5 个标量**：rank-2 是 7 个，rank-3 是 9 个。正确做法：用 `3 + 2*rank`，或数 `llvm.func` 的参数。
5. **把 descriptor 第 0、1 个字段搞反**：`allocatedPtr` 是给 dealloc 的，`alignedPtr` 才是数据指针。地址计算用错会偏移到分配区头部。
6. **加了 `llvm.emit_c_interface` 却仍用 bare pointer 调用约定**：包装器数量为 0。正确做法：确认 `use-bare-ptr-memref-call-conv` 没开。
7. **以为返回 memref 还是一个参数**：C 接口下返回 memref 会变成第 0 个指针参数，后面才是输入。
8. **runner 不带 `--entry-point-result`**：`Error: only single f32 function result supported`。正确做法：显式写 `i32` / `i64` / `f32` / `void`。

## 动手练习

1. **复现并计数**：从空目录重建 `e2e.ll.mlir`，用本章的 `sed` 命令数出 21，再把 21 按 7 个一组标注 A/B/C。

   ```bash
   export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
   sed -n '2p' e2e.ll.mlir | sed 's/^[^(]*(//; s/).*//' | tr ',' '\n' | wc -l
   grep -n 'llvm.func @matmul_relu' e2e.ll.mlir
   ```

2. **给 e2e 加 C 接口**：在 `@matmul_relu` 上加 `attributes {llvm.emit_c_interface}`，重跑 pipeline，观察是否多出 `_mlir_ciface_matmul_relu`，以及它的第一个参数是不是结果指针。

3. **改数验证**：把 `run-sum.mlir` 的 `100` 改成 `10`，预测并验证 runner 输出 `10`。

## 本章重点整理

- 全链路是 tensor→memref→LLVM dialect→LLVM IR→`.o`，每一步都有独立的验证点。
- `mlir-translate` 只翻译、不 lowering；输入必须是 LLVM dialect。
- descriptor 是 5 字段 struct；函数参数展开成 `3 + 2*rank` 个标量。
- rank-2 memref = 7 个标量；3 个 memref = 21 个参数；这一点可以直接数出来。
- 返回 memref 是 56 字节 struct，SysV 下用 sret 隐藏指针。
- `llvm.emit_c_interface` 生成 `_mlir_ciface_*` 包装器：memref 参数变成 descriptor 指针，返回 memref 变成第 0 个参数。
- bare pointer 调用约定会关闭包装器生成。
- `mlir-runner` 能验证真实返回值，但只接受 LLVM dialect，且需要 `--entry-point-result`。

## 自我检核

- [ ] 能独立写出 3.2 的完整命令并复现 1216 字节 `.o`
- [ ] 能解释 `mlir-translate` 与 lowering pass 的区别
- [ ] 能默写 descriptor 的 5 个字段与顺序
- [ ] 能用 `3 + 2*rank` 算出任意 rank 的标量参数个数
- [ ] 能解释为什么 rank-2 memref 返回类型是 56 字节 struct
- [ ] 能说出 `_mlir_ciface_` 包装器的参数形状
- [ ] 知道 bare pointer 调用约定对包装器的影响
- [ ] 能用 `mlir-runner` 跑通一个带 memref 参数的最小函数

## 延伸阅读

- **[MLIR 文档：Converting to the LLVM Dialect](https://mlir.llvm.org/docs/ConversionToLLVMDialect/)**
  - **读哪里**：memref 的 descriptor 表示、函数签名转换、C 接口。
  - **学什么**：本章 ABI 表的官方版本。
  - **和本章关联**：解释 21 个参数和 5 字段 struct 的来源。

- **[MLIR 源码：`FuncToLLVM.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp)**
  - **读哪里**：`wrapForExternalCallers`（`:119`）、`wrapExternalFunction`（`:179`）、`wrapWithCInterface`（`:432`）、`emit_c_interface` 检查（`:476`）。
  - **学什么**：包装器何时生成、名字怎么来、返回 memref 为什么变成第一个参数。
  - **和本章关联**：`emit_c_interface` 全部实测输出的出处。

- **[MLIR 源码：`ModuleTranslation.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Target/LLVMIR/ModuleTranslation.cpp)**
  - **读哪里**：`convertOperationImpl`（`:1032`）、`translateModuleToLLVMIR`（`:2727`）。
  - **学什么**：translate 如何逐 op 调用方言接口。
  - **和本章关联**：解释为什么未注册方言会直接失败。

---

到这里，MLIR 的函数已经变成可链接的目标文件。下一章不再往前翻译，而是回头看：当 verifier、translate、llc 报错时，如何定位到具体 op 和具体契约。

→ [Ch 30 LLVM 调试：verifier、translate、llc 的报错定位](./30-llvm-debugging.md)
