# Ch 27 llvm 类型系统与 opaque pointer

> **目标**：把任意一段 LLVM dialect 类型读成 LLVM IR 类型：`!llvm.ptr` 为什么不带元素类型、addrspace 如何编码、struct/array/vector 如何落成聚合类型。能手写一个含 `llvm.func`、`llvm.mlir.global`、`llvm.mlir.constant/undef/poison/zero` 的 module，跑通 `mlir-translate` 与 `llc`。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。

## 为什么需要这个？

前面所有方言的终点都是 `llvm`。到了这一层，类型不再是“方便写程序”的抽象，而是 **ABI**：

- `memref<4x4xf32>` 在 LLVM 里不存在。`finalize-memref-to-llvm` 把它展开成 5 字段 descriptor，函数签名里摊成 7 个标量。
- `vector<4xf32>` 在 LLVM 里是值类型 `<4 x float>`，不是指针。
- `!llvm.ptr` 没有元素类型；GEP 的 source element type 必须由 op 显式给出。

所以读 LLVM dialect 的正确姿势是**把每个 MLIR 类型翻译成 LLVM 类型，再检查这个翻译是否满足 ABI**。GEP/load/store 的细节留给 Ch 28。

## 先建立直觉：三层类型契约与两张总表

```text
 MLIR 语义层      tensor<4x4xf32>  memref<4x4xf32>   vector<4xf32>
                       │                │                  │
                       │ 无隐式转换      │ descriptor       │ 值类型
                       ▼                ▼                  ▼
 LLVM dialect     llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
                  !llvm.array<4 x i32>   !llvm.ptr<3>   vector<4xf32>
                       │
                       │ mlir-translate --mlir-to-llvmir
                       ▼
 LLVM IR          { ptr, ptr, i64, [2 x i64], [2 x i64] }
                  <4 x float>   ptr addrspace(3)
                       │
                       │ llc -filetype=obj
                       ▼
 机器码            调用约定、对齐、结构体布局由 data layout 决定
```

1. **没有隐式转换**：`llvm.func` 只收 LLVM 类型；`memref`、`index`、`tensor` 必须先被别的 pass 转掉。
2. **指针不透明**：`!llvm.ptr` 只带地址空间；元素类型放在 GEP 的 source type 或 load 的结果类型上。
3. **聚合布局由 LLVM 决定**：MLIR 只描述字段序列与 packed 与否，size/offset 由 data layout 算。

### 契约表：LLVM dialect 保什么

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| 指针只带 addrspace，不带元素类型 | `LLVMPointerType` 仅参数化 `addressSpace`（`LLVMTypes.td:299`） | 写 `!llvm.ptr<i32>` parse 失败 | 指针类型里只有数字 |
| struct 字段序列/packed 决定布局 | `LLVMStructType` + `DataLayoutTypeInterface`（`LLVMTypes.td:154`） | offset/size 与后端不一致，GEP/ABI 错 | translate 后看 `{...}`/`<{...}>` |
| 函数签名只用 LLVM 类型 | `LLVMFuncOp` verifier（`LLVMOps.td:2122`） | `expected LLVM type for function arguments` | 每个参数都能 translate |
| global 必须在 module 顶层 | `GlobalOp::verify`（`LLVMModuleOps.cpp:405`） | `symbol's parent must have the SymbolTable trait` | 父 op 是 `builtin.module` |
| constant 属性类型 = 结果类型 | `ConstantOp` verifier（`LLVMOps.td:2376`） | `attribute and type have different integer types` | 属性与 `:` 后类型逐字一致 |
| 聚合下标在字段范围内 | `InsertValueOp` verifier（`LLVMOps.td:1097`） | `position out of bounds` | 下标 < 字段数 |
| data layout 与目标一致 | module 的 `llvm.data_layout` 或 DLTI（`Passes.td:14`） | 对齐/结构体大小与后端不一致 | translate 后 `target datalayout` |
| 跨地址空间必须显式 cast | `LLVM_AddrSpaceCastOp`（`LLVMOps.td:675`） | 类型不匹配，verifier 拒绝 | `ptr<AS>` 是否一致 |
| `undef` 与 `poison` 语义不同 | LLVM 常量语义（`LLVMOps.td:2305`/`2327`） | 把 poison 当“随便一个值”，优化后行为漂移 | 用 `freeze` 截断 poison |

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 类型 | `!llvm.ptr`/`!llvm.struct`/`!llvm.array`/`vector` | 构造 LLVM 类型 | `mlir-translate`、`LLVMTypeConverter` |
| 函数 | `llvm.func`/`llvm.return`/`llvm.call` | 定义/声明函数，cconv 与 linkage 用属性 | `convert-func-to-llvm`、ABI |
| 全局 | `llvm.mlir.global`/`llvm.mlir.addressof` | 定义全局变量/常量；取地址 | `mlir-translate`、`llc` |
| 常量 | `llvm.mlir.constant` | 标量、向量、字符串、聚合常量 | canonicalize、translate |
| 未定义值 | `llvm.mlir.undef`/`poison`/`zero` | undef / poison / 全零 | 聚合构造、降级中间值 |
| 聚合读写 | `llvm.extractvalue`/`insertvalue` | 按字段下标读写 struct/array | memref descriptor 构造 |
| 指针转换 | `addrspacecast`/`bitcast`/`ptrtoint`/`inttoptr` | 改地址空间、改解释、指针↔整数 | ABI、地址计算 |
| 内存 | `llvm.alloca`/`load`/`store`/`getelementptr` | 栈分配、访存、地址计算（Ch 28） | 所有 lowering 出口 |

## `!llvm.ptr`：不透明指针与 addrspace

`!llvm.ptr` 只有一个可选参数：地址空间。写 `!llvm.ptr<i32>` 会被 parser 拒绝：

```mlir
llvm.func @f(%p: !llvm.ptr<i32>) {
  llvm.return
}
```

```text
perr.mlir:2:30: error: expected integer value
perr.mlir:2:30: error: failed to parse LLVMPointerType parameter 'addressSpace' which is to be a `unsigned`
```

元素类型去了使用指针的 op：`llvm.load` 的结果类型说明读什么，`llvm.getelementptr` 的 source element type 说明按什么步长走。

地址空间是类型的一部分，不是 op 属性：

```mlir
!llvm.ptr       // addrspace 0
!llvm.ptr<1>    // addrspace 1
!llvm.ptr<3>    // addrspace 3
```

`llvm.mlir.global` 用 `addr_space` 指定；`llvm.mlir.addressof` 的结果类型必须匹配；跨空间用 `llvm.addrspacecast`。实测：

```mlir
module {
  llvm.mlir.global internal @shared(7 : i32) {addr_space = 3 : i32} : i32
  llvm.func @use() -> !llvm.ptr<3> {
    %p = llvm.mlir.addressof @shared : !llvm.ptr<3>
    llvm.return %p : !llvm.ptr<3>
  }
}
```

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-translate" --mlir-to-llvmir dl.mlir
```

```text
@shared = internal addrspace(3) global i32 7

define ptr addrspace(3) @use() {
  ret ptr addrspace(3) @shared
}
```

同空间的 `addrspacecast` 会被折叠成 no-op（实测输出 `ret ptr %0`），写了不报错但没用。

## 聚合类型：struct / array / vector

### `!llvm.struct`

```mlir
!llvm.struct<(i32, f32)>                 // literal
!llvm.struct<"pair", (i32, f32)>         // identified
!llvm.struct<"pair", packed (i8, i32)>   // identified + packed
```

翻译结果（实测）：

```text
%pair = type { i32, float }
%pair_packed = type <{ i8, i32 }>
```

literal struct 内联成 `{ i32, float }`；identified struct 生成 `%name = type ...`；packed 用 `<{ ... }>`，字段间不插 padding。字段访问用 `extractvalue`/`insertvalue`，下标是字段序号：

```mlir
%0 = llvm.extractvalue %s[0] : !llvm.struct<(i32, f32)>
%1 = llvm.insertvalue %c, %u[0] : !llvm.struct<(i32, f32)>
```

这也是 memref descriptor 的造法：`finalize-memref-to-llvm` 用 `llvm.mlir.poison` 起头，再逐字段 `insertvalue`。

### `!llvm.array`

`!llvm.array<N x T>` 是内存中连续 N 个 T，不是 SSA 向量：

```mlir
!llvm.array<4 x i32>              // [4 x i32]
!llvm.array<4 x vector<4xf32>>    // [4 x <4 x float>]
```

实测第二种作为函数参数时翻译成 `define <4 x float> @f([4 x <4 x float>] %0)`。数组常量可用 `dense`：

```mlir
llvm.mlir.global internal @table(dense<[1, 2, 3, 4]> : tensor<4xi32>) : !llvm.array<4 x i32>
```

```text
@table = internal global [4 x i32] [i32 1, i32 2, i32 3, i32 4]
```

### vector：没有 `!llvm.vec`

本版本没有 `!llvm.vec`；把类型换成 `!llvm.vector<4xf32>` 同样不认，两个真实的 parse 报错：

```mlir
llvm.func @f(%a: !llvm.vec<4 x i32>) {
  llvm.return
}
```

```text
t2.mlir:2:26: error: unknown LLVM type: vec
vv.mlir:2:26: error: unexpected type, expected keyword
```
LLVM 向量直接用 builtin `vector`：`vector<4xf32>` → `<4 x float>`，`vector<4x4xf32>` → `<4 x 4 x float>`。`llvm.func`、`llvm.mlir.constant`、`llvm.fadd` 都接受它；scalable 用 `vector<[4]xf32>`（后端支持依目标，本机未验证 lowering）。

## `llvm.func` 与 `llvm.mlir.global`

`llvm.func` 无 body 即声明，vararg 与 linkage 用属性：

```mlir
llvm.func @vararg(%fmt: !llvm.ptr, ...) -> i32
llvm.func @ext(%x: i32) -> i32
    attributes {llvm.cconv = #llvm.cconv<ccc>, llvm.linkage = #llvm.linkage<external>}
```

```text
declare i32 @vararg(ptr, ...)
declare i32 @ext(i32)
```

函数体必须以 terminator 结尾，否则报 `block with no terminator`。参数只接受 LLVM 类型：

```mlir
llvm.func @idx(%i: index) {
  llvm.return
}
```

```text
idx.mlir:2:13: error: custom op 'llvm.func' failed to construct function type: expected LLVM type for function arguments
```

`memref`/`tensor`/`index` 都要先转换；`index` 走 `--convert-index-to-llvm`。

`llvm.mlir.global` 支持内联属性与 initializer region：

```mlir
llvm.mlir.global internal @counter(42 : i32) : i32
llvm.mlir.global internal constant @pair() : !llvm.struct<(i32, f32)> {
  %u = llvm.mlir.undef : !llvm.struct<(i32, f32)>
  %c = llvm.mlir.constant(1 : i32) : i32
  %z = llvm.mlir.zero : f32
  %s0 = llvm.insertvalue %c, %u[0] : !llvm.struct<(i32, f32)>
  %s1 = llvm.insertvalue %z, %s0[1] : !llvm.struct<(i32, f32)>
  llvm.return %s1 : !llvm.struct<(i32, f32)>
}
```

external 声明要写空括号 `@ext()`；漏了报 `expected '('`。global 放函数里会被 symbol 检查拦下：

```text
error: 'llvm.mlir.global' op symbol's parent must have the SymbolTable trait
```

## 常量四件套：constant / undef / poison / zero

| op | 产生什么 | 翻译后 | 语义 |
|---|---|---|---|
| `llvm.mlir.constant` | 具体常量（标量/向量/字符串/聚合） | 对应 LLVM 常量 | 值确定 |
| `llvm.mlir.undef` | 未定义值 | `undef` | 每次使用可以是不同的任意值 |
| `llvm.mlir.poison` | poison 值 | `poison` | 传播性强，触发 UB 前的“毒” |
| `llvm.mlir.zero` | 零初始化 | `null`/`0.0`/零聚合 | 全零，含指针 null |

实测三个函数的返回值（省略函数定义行）：

```mlir
llvm.func @ret_zero() -> !llvm.ptr<1> {
  %z = llvm.mlir.zero : !llvm.ptr<1>
  llvm.return %z : !llvm.ptr<1>
}
llvm.func @ret_poison() -> vector<4xf32> {
  %p = llvm.mlir.poison : vector<4xf32>
  llvm.return %p : vector<4xf32>
}
llvm.func @ret_undef() -> !llvm.struct<(i32, f32)> {
  %u = llvm.mlir.undef : !llvm.struct<(i32, f32)>
  llvm.return %u : !llvm.struct<(i32, f32)>
}
```

```text
ret ptr addrspace(1) null
ret <4 x float> poison
ret { i32, float } undef
```

`constant` 的属性类型必须等于结果类型：

```mlir
%0 = llvm.mlir.constant(1 : i32) : i64
```

```text
error: 'llvm.mlir.constant' op attribute and type have different integer types: 'i32' vs. 'i64'
```

`undef` 每次读可以得到不同的任意值，多数算子仍产出 undef；`poison` 更积极，参与分支/除数等操作可直接触发 UB，`freeze` 能把 poison 固定成具体值。降级路径里 `vector.contract` 会产生 `ub.poison`，必须 `--convert-ub-to-llvm` 转掉。常量是 `ConstantLike`，未使用的会被折叠掉，不会出现在 LLVM IR。

## 类型映射表与 data layout

| MLIR 类型 | LLVM IR 类型 | 注意点 |
|---|---|---|
| `!llvm.ptr` | `ptr` | 无元素类型；addrspace 0 |
| `!llvm.ptr<3>` | `ptr addrspace(3)` | 地址空间在类型里 |
| `!llvm.struct<(i32, f32)>` | `{ i32, float }` | literal，字段顺序即布局 |
| `!llvm.struct<"S", (i32)>` | `%S = type { i32 }` | identified，可递归 |
| `!llvm.struct<"S", packed (i8, i32)>` | `%S = type <{ i8, i32 }>` | packed，无 padding |
| `!llvm.array<4 x i32>` | `[4 x i32]` | 内存连续，不是 SSA 向量 |
| `vector<4xf32>` | `<4 x float>` | 没有 `!llvm.vec` |
| `i1/i8/i32/i64` | `i1/i8/i32/i64` | signless，语义由 op 决定 |
| `f32/f64` | `float/double` | 无隐式转换 |
| `index` | 不允许出现在 `llvm.func` | 先 `--convert-index-to-llvm` |

data layout 可以直接写字符串，也可以从 `#llvm.target` 派生：

```bash
"$MLIR/mlir-opt" --llvm-target-to-data-layout tdl.mlir
```

实测 translate 后：

```text
target datalayout = "e-m:e-n8:16:32:64-S128-p270:32:32:32:32-p271:32:32:32:32-p272:64:64:64:64-i64:64-i128:128-f80:128-p0:64:64:64:64-i1:8-i8:8-i16:16-i32:32-f16:16-f64:64-f128:128"
```

`#llvm.target` 要同时给 `triple` 和 `chip`，只写 triple 会报 `struct is missing required parameter: chip`。data layout 决定结构体 offset、指针对齐、`index` 位宽，不是装饰。

## 实测：手写 module → LLVM IR → 目标文件

下面这个 module 覆盖本章所有类型与常量 op，不依赖前置 pass：

```mlir
module attributes {llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"} {
  llvm.mlir.global internal constant @splat(dense<1.500000e+00> : vector<4xf32>) : vector<4xf32>
  llvm.mlir.global internal @counter(42 : i32) : i32
  llvm.mlir.global internal @shared(7 : i32) {addr_space = 3 : i32} : i32
  llvm.mlir.global internal constant @pair() : !llvm.struct<(i32, f32)> {
    %u = llvm.mlir.undef : !llvm.struct<(i32, f32)>
    %c = llvm.mlir.constant(1 : i32) : i32
    %z = llvm.mlir.zero : f32
    %s0 = llvm.insertvalue %c, %u[0] : !llvm.struct<(i32, f32)>
    %s1 = llvm.insertvalue %z, %s0[1] : !llvm.struct<(i32, f32)>
    llvm.return %s1 : !llvm.struct<(i32, f32)>
  }
  llvm.func @ret_zero() -> !llvm.ptr<1> {
    %z = llvm.mlir.zero : !llvm.ptr<1>
    llvm.return %z : !llvm.ptr<1>
  }
  llvm.func @ret_poison() -> vector<4xf32> {
    %p = llvm.mlir.poison : vector<4xf32>
    llvm.return %p : vector<4xf32>
  }
  llvm.func @ret_undef() -> !llvm.struct<(i32, f32)> {
    %u = llvm.mlir.undef : !llvm.struct<(i32, f32)>
    llvm.return %u : !llvm.struct<(i32, f32)>
  }
  llvm.func @touch(%p: !llvm.ptr, %s: !llvm.struct<(i32, f32)>, %a: !llvm.array<2 x i32>) -> i32 {
    %x = llvm.extractvalue %s[0] : !llvm.struct<(i32, f32)>
    %i = llvm.ptrtoint %p : !llvm.ptr to i64
    %t = llvm.trunc %i : i64 to i32
    %g = llvm.addrspacecast %p : !llvm.ptr to !llvm.ptr<1>
    %sum = llvm.add %x, %t : i32
    llvm.return %sum : i32
  }
  llvm.func @vararg(%fmt: !llvm.ptr, ...) -> i32
}
```

```bash
"$MLIR/mlir-opt" final.mlir > final.out.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir final.out.mlir > final.ll
"$MLIR/llc" -filetype=obj final.ll -o final.o
```

`mlir-translate` 的真实输出（节选：省略末尾 metadata，函数间空行有压缩）：

```text
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

@splat = internal constant <4 x float> splat (float 1.500000e+00)
@counter = internal global i32 42
@shared = internal addrspace(3) global i32 7
@pair = internal constant { i32, float } { i32 1, float 0.000000e+00 }

define ptr addrspace(1) @ret_zero() {
  ret ptr addrspace(1) null
}
define <4 x float> @ret_poison() {
  ret <4 x float> poison
}
define { i32, float } @ret_undef() {
  ret { i32, float } undef
}

define i32 @touch(ptr %0, { i32, float } %1, [2 x i32] %2) {
  %4 = extractvalue { i32, float } %1, 0
  %5 = ptrtoint ptr %0 to i64
  %6 = trunc i64 %5 to i32
  %7 = addrspacecast ptr %0 to ptr addrspace(1)
  %8 = add i32 %4, %6
  ret i32 %8
}

declare i32 @vararg(ptr, ...)
```

`llc` 实测生成 1304 字节目标文件，`touch` 的汇编：

```text
touch:                                  # @touch
	.cfi_startproc
# %bb.0:
                                        # kill: def $esi killed $esi def $rsi
	leal	(%rdi,%rsi), %eax
	retq
```

两点注意：`%g` 即使未使用也会变成 `addrspacecast` 指令（LLVM IR 不做 DCE）；`@splat` 打印成 `splat (float 1.5)`，已经不是 MLIR 的 `dense` 属性。

## 踩雷集锦

1. **写 `!llvm.ptr<i32>`**：报 `expected integer value` / `failed to parse LLVMPointerType parameter 'addressSpace'`。正确做法：指针只写 `!llvm.ptr`，元素类型放到 GEP/load 上。
2. **把 `memref` 塞进 `llvm.func`**：报 `expected LLVM type for function arguments`。先 `--finalize-memref-to-llvm`，或手写 descriptor struct。
3. **把 `index` 当 `i64` 传参**：同样报 `expected LLVM type for function arguments`。用 `--convert-index-to-llvm` 或显式 cast。
4. **在 `llvm.func` 里定义 global**：报 `'llvm.mlir.global' op symbol's parent must have the SymbolTable trait`。global 放 module 顶层；函数内用 `llvm.alloca`。
5. **constant 属性与结果类型不一致**：报 `attribute and type have different integer types: 'i32' vs. 'i64'`。两边逐字一致。
6. **insertvalue/extractvalue 下标越界**：报 `position out of bounds: 2`。先数清字段数，嵌套聚合写 `[3, 0]`。
7. **按旧资料写 `!llvm.vec<4 x i32>`**：报 `unknown LLVM type: vec`。用 builtin `vector<4xi32>`。
8. **把 `!llvm.func` 或 opaque struct 当函数参数**：报 `invalid function argument type`，随后 assertions 构建 `Assertion ... failed` abort。函数指针用 `!llvm.ptr`，opaque struct 不按值传参；这是本版本的 verifier 缺口，不要依赖。

## 动手练习

### 练习 1：packed 与 unpacked 的翻译差异

把 `@pair` 的类型改成 `!llvm.struct<packed (i32, f32)>`（region 里的 4 处类型一起改），重新 translate，观察 `{ i32, float }` 变成 `<{ i32, float }>`。再写一个 `@f` 接受 `!llvm.struct<packed (i8, i32)>`，解释 packed 下 `i8` 后为何不插 padding。

```bash
"$MLIR/mlir-opt" pk.mlir && "$MLIR/mlir-translate" --mlir-to-llvmir pk.mlir
```

期望：`define i32 @f(<{ i8, i32 }> %0)`（实测）。

### 练习 2：undef / poison / zero 的可见差异

写三个函数，分别返回 `llvm.mlir.undef : vector<4xf32>`、`llvm.mlir.poison : vector<4xf32>`、`llvm.mlir.zero : !llvm.ptr`，翻译后确认三行分别是 `ret <4 x float> undef`、`ret <4 x float> poison`、`ret ptr null`。

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir three.mlir
```

### 练习 3：从 target 派生 data layout

给 module 加 `llvm.target = #llvm.target<triple = "x86_64-unknown-linux-gnu", chip = "generic">`，跑：

```bash
"$MLIR/mlir-opt" --llvm-target-to-data-layout tdl.mlir > tdl.out.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir tdl.out.mlir | head -4
```

期望：输出含 `target datalayout = "e-m:e-..."`；删掉 chip 会报 `struct is missing required parameter: chip`。

## 本章重点整理

- `!llvm.ptr` 只有 addrspace：`!llvm.ptr<i32>` 是 parse error，元素类型属于 GEP/load。
- addrspace 是类型的一部分；global 用 `addr_space`，跨空间用 `addrspacecast`，同空间 cast 折叠为 no-op。
- `!llvm.struct` 有 literal/identified/packed 三态；`!llvm.array<N x T>` 是内存连续数组；LLVM 向量用 builtin `vector<...>`，没有 `!llvm.vec`。
- `llvm.func` 只收 LLVM 类型；`memref`/`index`/`tensor` 必须先转换；vararg/linkage 用属性。
- `llvm.mlir.global` 必须在 module 顶层，支持内联属性与 initializer region。
- 常量四件套：`constant` 确定、`undef` 每次可不同、`poison` 会传播、`zero` 全零；类型翻译就是 ABI 翻译，descriptor、packed、data layout 都会影响机器码。

## 自我检核

- [ ] 能解释 `!llvm.ptr` 为什么不带元素类型，以及 GEP 的 source element type 补了什么。
- [ ] 能写出 `!llvm.ptr<3>`、`!llvm.struct<packed (i8, i32)>`、`!llvm.array<4 x vector<4xf32>>` 并预测翻译结果。
- [ ] 能说明 `llvm.func` 为什么拒绝 `memref` 和 `index`，以及各自的前置 pass。
- [ ] 能区分 `constant`、`undef`、`poison`、`zero` 的语义与翻译文本。
- [ ] 能写出带 initializer region 的 `llvm.mlir.global`。
- [ ] 能解释 data layout 如何影响 struct 布局和 `index` 位宽。
- [ ] 能跑通 `mlir-opt → mlir-translate → llc` 并说清每步的输入输出类型。
- [ ] 遇到 `!llvm.vec`、`ptr<i32>`、global 位置错误时，能定位到契约表哪一行。

## 延伸阅读
**读哪里**：`LLVMTypes.td:299`（`LLVMPointerType`）  
**学什么**：opaque pointer 只有 addressSpace 参数，没有 elementType。  
**和本章关联**：解释 `!llvm.ptr<i32>` 的 parse 失败与 addrspace 的类型地位。

**读哪里**：`LLVMTypes.td:29/94/154`（array/function/struct）  
**学什么**：聚合类型的参数、assembly format、DataLayoutTypeInterface 挂载点。  
**和本章关联**：对照类型映射表理解 packed 与 identified struct。

**读哪里**：`LLVMModuleOps.cpp:396`（`GlobalOp::verify`）  
**学什么**：global 的类型合法性、module 层约束、linkage/initializer 规则。  
**和本章关联**：解释“global 放进函数里”的真实报错来源。

**读哪里**：`LLVMOps.td:2305/2327/2350/2376`（undef/poison/zero/constant）  
**学什么**：四个常量 op 的 ODS 定义、builder 与 folding。  
**和本章关联**：把 undef/poison 的语义差异落到源码。

---

下一章把类型落到地址计算：GEP 的 source element type、struct/array 下标、load/store 对齐，以及 memref descriptor 的 GEP 展开。

→ [Ch 28 llvm op 族：GEP/load/store/alloca/call](./28-llvm-ops-and-gep.md)
