# Ch 28 llvm ops：GEP、load/store、alloca、call

> **目标**：学完本章，你能从 `llvm.getelementptr` 的 `source element type` 反推出字节偏移；能判断一个 GEP 会不会被 verifier 拒绝；能说清 `llvm.load/store` 的 alignment 是承诺还是检查；能读懂 memref descriptor 在 LLVM 层被拆成的两段 GEP。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。本章所有 `实测` 均在该构建上运行。

## 为什么需要这个？

到了 LLVM dialect，MLIR 的类型信息基本已经“用完”了：`!llvm.ptr` 是不带 pointee 的 opaque pointer，`memref` 已经被拆成 descriptor，shape 不再是类型的一部分。剩下的事情只有三件——算地址、读写内存、调用函数。

这三件事全部由 op 自己携带语义：

- `llvm.getelementptr` 把布局知识放进 `elem_type`；
- `llvm.load/store` 把对齐承诺放进 `alignment`；
- `llvm.call` 把 ABI 放进“参数个数与顺序”里。

问题在于，这些信息大多**不会被 verifier 完整检查**。写错了常常不报错，而是生成偏移错误的机器码。本章的目标就是把这些“静默错误”变成可检查的契约。

## 先建立直觉：GEP 是带类型剧本的指针算术

`llvm.getelementptr` 不读内存。它只做一件事：根据你给的“类型剧本”和下标，算出新的指针。

```text
!llvm.struct<(i32, array<4 x f32>)>   align 4, size 20
byte:   0        4    8    12   16   20
       +--------+----+----+----+----+
       |  i32   | f0 | f1 | f2 | f3 |
       +--------+----+----+----+----+
                  ^
                  array 字段从 byte 4 开始

GEP %p[0, 1, 2]
  [0] 跨过 0 个整个 struct   -> +0
  [1] 进入字段 1（array）    -> +4
  [2] 取 array 第 2 个元素   -> +2*4
  合计                        -> +12
```

所以 GEP 的 `source element type` 不是注释。它是“每个下标按什么布局缩放”的唯一依据。opaque pointer 下没有第二种地方能恢复这个信息。

## GEP：base、indices、elem_type 三件事必须同时正确

最小写法：

```mlir
module {
  llvm.func @gep_struct(%p: !llvm.ptr) -> !llvm.ptr {
    %q = llvm.getelementptr %p[0, 1, 2]
        : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, array<4 x f32>)>
    llvm.return %q : !llvm.ptr
  }
}
```

拆开看：

| 部分 | 本例 | 作用 |
|---|---|---|
| base | `%p` | 起始指针，必须是 `!llvm.ptr` |
| indices | `[0, 1, 2]` | 第一个缩放整个 elem_type，后续逐层进入聚合类型 |
| elem_type | `!llvm.struct<(i32, array<4 x f32>)>` | 布局剧本；opaque pointer 下唯一的类型来源 |
| result | `!llvm.ptr` | 永远还是 opaque pointer，不能从结果反推 pointee |

索引规则来自 LLVM LangRef，MLIR 原样保留：

1. 第一个下标按 `sizeof(elem_type)` 缩放；
2. 之后的下标必须落在 struct / array / vector 里；
3. **struct 字段下标必须是常量**（字面量或 constant SSA 值）；
4. array / vector 下标可以是动态 SSA 值；
5. 下标走到标量（i32、f32）就结束，再给一层就是错误；
6. GEP 不做越界检查；`inbounds` 只是你额外给的 UB 承诺。

### 实测：偏移确实是 12

```bash
export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
"$MLIR/mlir-opt" gep.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir gep.mlir > gep.ll
"$MLIR/llc" -O0 gep.ll -o - | sed -n '/gep_struct:/,/Lfunc_end/p'
```

LLVM IR：

```text
define ptr @gep_struct(ptr %0) {
  %2 = getelementptr { i32, [4 x float] }, ptr %0, i32 0, i32 1, i32 2
  ret ptr %2
}
```

x86-64 汇编：

```text
gep_struct:
	.cfi_startproc
	movq	%rdi, %rax
	addq	$12, %rax
	retq
```

`addq $12` 与手算 `4 + 2*4` 一致。注意 IR 里仍然保留完整类型 `{ i32, [4 x float] }`——translate 时必须把它写回去，否则 LLVM 也不知道怎么缩放。

## verifier 只检查“索引对声明类型合法”

这是最容易误解的地方：verifier 检查的是**索引与 `elem_type` 的自洽性**，不是 `elem_type` 与真实对象是否一致。

### 真实报错一：struct 字段用了动态下标

```mlir
%q = llvm.getelementptr %p[0, %i]
    : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.struct<(i32, array<4 x f32>)>
```

```text
error: 'llvm.getelementptr' op expected index 1 indexing a struct to be constant
note: see current operation: %0 = "llvm.getelementptr"(%arg0, %arg1)
      <{elem_type = !llvm.struct<(i32, array<4 x f32>)>, ...
      rawConstantIndices = array<i32: 0, -2147483648>}> : (!llvm.ptr, i32) -> !llvm.ptr
```

`-2147483648` 是 `kDynamicIndex` 的哨兵值。verifier 在 `LLVMMemoryOps.cpp:274` 的 `verifyStructIndices` 里发现这一位是动态的，直接拒绝。

### 真实报错二：字段下标越界

```mlir
%q = llvm.getelementptr %p[0, 3]
    : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, array<4 x f32>)>
```

```text
error: 'llvm.getelementptr' op index 1 indexing a struct is out of bounds
```

struct 只有字段 0 和 1，`3` 越界。对应源码 `LLVMMemoryOps.cpp:293`。

### 真实报错三：把标量当聚合继续索引

```mlir
// 第一个字段是 i32，却又给了一层 [0]
%q = llvm.getelementptr %p[0, 0, 0]
    : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, array<4 x f32>)>
```

```text
error: 'llvm.getelementptr' op type 'i32' cannot be indexed (index #2)
```

把 `elem_type` 整个写成标量也会得到同类错误：

```mlir
%q = llvm.getelementptr %p[0, 0] : (!llvm.ptr) -> !llvm.ptr, f32
```

```text
error: 'llvm.getelementptr' op type 'f32' cannot be indexed (index #1)
```

对应源码 `LLVMMemoryOps.cpp:307` 的 `Default` 分支。

### 最危险的情况：类型撒谎，verifier 沉默

下面两个函数对同一个指针做同一条 `[0, 1]`，只是声明的 struct 第二个字段不同：

```mlir
llvm.func @right(%p: !llvm.ptr) -> !llvm.ptr {
  %q = llvm.getelementptr %p[0, 1]
      : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, f32)>
  llvm.return %q : !llvm.ptr
}
llvm.func @lie(%p: !llvm.ptr) -> !llvm.ptr {
  %q = llvm.getelementptr %p[0, 1]
      : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, i64)>
  llvm.return %q : !llvm.ptr
}
```

```bash
"$MLIR/mlir-opt" gep-lie.mlir >/dev/null && echo "parse+verify OK (no diagnostic)"
"$MLIR/mlir-translate" --mlir-to-llvmir gep-lie.mlir > gep-lie.ll
"$MLIR/llc" -O0 gep-lie.ll -o - | grep -A4 -E '^(right|lie):'
```

```text
parse+verify OK (no diagnostic)
right:
	movq	%rdi, %rax
	addq	$4, %rax
lie:
	movq	%rdi, %rax
	addq	$8, %rax
```

同一个 `[0, 1]`，一个加 4，一个加 8，全程没有诊断。结论：**`elem_type` 是写 IR 的人对布局的断言，verifier 只保证这条断言内部自洽。**

### GEP 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| `elem_type` 与实际对象布局一致 | 写 IR 的人 | 地址偏移错，静默 miscompile | 对照分配处的真实类型；看 `llc` 的常量偏移 |
| struct 字段索引是常量 | GEPOp verifier（`LLVMMemoryOps.cpp:274`） | parse/verify 报错 | 字段下标只用字面量或 constant |
| 索引层级与类型匹配 | verifier（`LLVMMemoryOps.cpp:307`） | `type ... cannot be indexed` | 每层问“这层是 struct/array/vector 还是标量” |
| `inbounds` 只在确实不越界时使用 | 写 IR 的人 | UB，优化器可假设不越界 | 检查负偏移、动态下标上界 |
| GEP 结果仍是 opaque pointer | LLVM dialect 类型系统 | 无法从结果恢复 pointee | 回头读 op 的 `elem_type` |

## load/store：alignment 是承诺，不是检查

`llvm.load` / `llvm.store` 的 alignment 表示“我保证这个地址按 N 字节对齐”。它不改变数据，也不做运行时检查。

本版本的 alignment 是 **property**，写在 `<...>` 里：

```mlir
%0 = llvm.load %p <alignment = 16> : !llvm.ptr -> f32
llvm.store %v, %p <alignment = 4> : f32, !llvm.ptr
```

```bash
"$MLIR/mlir-opt" mem.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir mem.mlir
```

```text
define float @ldst(ptr %0, float %1) {
  %3 = load float, ptr %0, align 16
  store float %1, ptr %0, align 4
  ret float %3
}
```

如果写成旧的 attr-dict 形式，本版本会直接拒绝：

```text
error: custom op 'llvm.load' inherent attribute 'alignment' cannot be parsed
from attr-dict when strict properties in assembly format is enabled
```

### alignment = 0 与 alignment = 3 的真实行为

- `alignment = 0`：表示“未指定”，translate 时给 ABI 自然对齐。`llvm.load %p <alignment = 0> : !llvm.ptr -> f32` 输出 `load float, ptr %0, align 4`。
- `alignment = 3`：MLIR verifier **接受**，因为这里不检查 2 的幂；translate 在构造 `llvm::Align` 时触发断言。

```mlir
// mem-bad.mlir
llvm.func @bad(%p: !llvm.ptr) -> f32 {
  %0 = llvm.load %p <alignment = 3> : !llvm.ptr -> f32
  llvm.return %0 : f32
}
```

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir mem-bad.mlir
```

```text
mlir-translate: .../llvm/Support/Alignment.h:67:
llvm::Align::Align(uint64_t): Assertion `llvm::isPowerOf2_64(Value) &&
"Alignment is not a power of 2"' failed.
Aborted (core dumped)
```

这是本机构建（assertions on）的行为。不要把“`mlir-opt` 通过了”当成“alignment 合法”。

`memref.load/store` 的 lowering 会把 `op.getAlignment().value_or(0)` 直接传给 `LLVM::LoadOp`（`MemRefToLLVM.cpp:989`、`:1012`），所以同一条规则也适用于 buffer 化的代码。

## alloca 与 call：栈分配和调用边界

### llvm.alloca

```mlir
%0 = llvm.alloca %n x f32 : (i64) -> !llvm.ptr
%1 = llvm.alloca %n x f32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
```

```bash
"$MLIR/mlir-translate" --mlir-to-llvmir alloca.mlir
```

```text
define ptr @a(i64 %0) {
  %2 = alloca float, i64 %0, align 4
  %3 = alloca float, i64 %0, align 64
  ret ptr %2
}
```

要点：

- 元素个数是 `i64`，可以是动态值；
- 内存在栈上，函数返回即失效，不需要也不能 `dealloc`；
- 内容未初始化；
- `alignment` 这里仍可用 attr-dict 写（与 load/store 的 strict property 不同）。

`memref.alloca` 不是同一个东西：它 lower 成 `llvm.alloca` **加** descriptor 构造（`MemRefToLLVM.cpp:344`，创建 alloca 在 `:380`）。`allocatedPtr` 与 `alignedPtr` 相同，offset 为 0，size/stride 从类型填入。

### llvm.call

```mlir
llvm.func @scale(f32, f32) -> f32

llvm.func @use(%x: f32) -> f32 {
  %c2 = llvm.mlir.constant(2.0 : f32) : f32
  %r = llvm.call @scale(%x, %c2) : (f32, f32) -> f32
  llvm.return %r : f32
}
```

translate 结果：

```text
declare float @scale(float, float)
define float @use(float %0) {
  %2 = call float @scale(float %0, float 2.000000e+00)
  ret float %2
}
```

calling convention 写在 callee 前面：

```mlir
llvm.call fastcc @fast(%x) : (f32) -> f32
```

```text
declare fastcc float @fast(float)
%2 = call fastcc float @fast(float %0)
```

MLIR 不会替你适配 ABI。参数个数、顺序、类型必须与声明完全一致。少传一个参数的真实报错：

```text
error: 'llvm.call' op incorrect number of operands for callee:
expected 2, but got 1
```

## memref descriptor 的 GEP 展开

Ch 29 会完整复现 3.2 的全链路。这里先看它生成的 `e2e.ll.mlir`：函数签名把每个 rank-2 memref 参数展开成 7 个标量，返回一个 5 字段 struct。

```text
llvm.func @matmul_relu(
  %arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64,
  %arg3: i64, %arg4: i64, %arg5: i64, %arg6: i64,   // A: 7 个
  %arg7: !llvm.ptr, ... %arg13: i64,                // B: 7 个
  %arg14: !llvm.ptr, ... %arg20: i64)               // C: 7 个
  -> !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
```

循环体里一次 `A[i, k]` 的寻址：

```mlir
%36 = llvm.extractvalue %15[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
%37 = llvm.extractvalue %15[2] : ...
%38 = llvm.getelementptr %36[%37] : (!llvm.ptr, i64) -> !llvm.ptr, f32
%39 = llvm.extractvalue %15[4, 0] : ...
%40 = llvm.mul %30, %39 overflow<nsw> : i64
%41 = llvm.extractvalue %15[4, 1] : ...
%42 = llvm.mul %34, %41 overflow<nsw> : i64
%43 = llvm.add %40, %42 overflow<nsw> : i64
%44 = llvm.getelementptr inbounds %38[%43] : (!llvm.ptr, i64) -> !llvm.ptr, f32
%45 = llvm.load %44 : !llvm.ptr -> f32
```

把它画成数据流：

```text
descriptor %desc
  [1] alignedPtr ─────────────┐
  [2] offset ─────────────────┴─ gep（无 inbounds）──► base
  [4,0] stride0 ── mul i ──┐
  [4,1] stride1 ── mul j ──┴─ add ── gep inbounds ──► addr ──► load
```

两段 GEP 的分工：

1. **offset GEP**：`base = alignedPtr + offset`。这里没有 `inbounds`，因为 offset 可能为负；源码见 `MemRefBuilder.cpp:191` 的 `bufferPtr`。
2. **linear-index GEP**：`addr = base + i*stride0 + j*stride1`，带 `inbounds`，因为 `memref.load` 的语义要求索引在界内（`Pattern.cpp:628`）。

一个容易忽略的细节：`bufferPtr` 在静态 offset 为 0 时会直接返回 `alignedPtr`，不生成第一段 GEP。e2e 里之所以有 `%38`，是因为 one-shot bufferize 生成的 memref 带 `offset: ?`，offset 是动态的。

`extractvalue` 的下标直接对应 descriptor 字段常量：`0=allocatedPtr`、`1=alignedPtr`、`2=offset`、`3=sizes`、`4=strides`（`MemRefDescriptor.h:16`）。

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 地址计算 | `llvm.getelementptr` | 按 elem_type 做指针算术，不访存 | memref load/store lowering |
| 访存 | `llvm.load` / `llvm.store` | 按对齐承诺读写标量/聚合 | buffer 化后的所有读写 |
| 栈分配 | `llvm.alloca` | 当前栈帧分配，未初始化 | `memref.alloca` lowering |
| 聚合 | `llvm.insertvalue` / `llvm.extractvalue` | 构造/拆解 descriptor struct | `MemRefDescriptor::pack/unpack` |
| 常量 | `llvm.mlir.constant` | 标量常量 | size/stride/索引 |
| 调用 | `llvm.call` | 按声明签名直接调用 | C 函数、runtime、跨模块函数 |
| 控制 | `llvm.br` / `llvm.cond_br` / `llvm.return` | CFG 与函数出口 | scf/cf lowering |

## 踩雷集锦

1. **struct 字段用动态下标**：`%p[0, %i]` → `expected index 1 indexing a struct to be constant`。正确做法：字段下标用常量，动态部分放到 array 层。
2. **字段下标越界**：`%p[0, 3]`（只有两个字段）→ `index 1 indexing a struct is out of bounds`。正确做法：先数清字段数。
3. **把 `elem_type` 当注释随便写**：`struct<(i32, i64)>` 代替 `struct<(i32, f32)>` 不报错，但偏移从 4 变 8。正确做法：从分配点复制真实类型，不要手抄。
4. **索引走到标量还继续**：`%p[0, 0, 0]`（字段 0 是 i32）→ `type 'i32' cannot be indexed (index #2)`。正确做法：画类型树，确认每层还是聚合。
5. **load/store 用 attr-dict 写 alignment**：`{alignment = 16 : i64}` → `inherent attribute 'alignment' cannot be parsed from attr-dict...`。正确做法：用 `<alignment = 16>`。
6. **alignment 写非 2 的幂**：`<alignment = 3>` 能过 `mlir-opt`，但 `mlir-translate` abort。正确做法：只用 2 的幂；不确定就写 0。
7. **把 alignment 0 当成“不要对齐”**：translate 会落到 ABI 自然对齐（f32 是 4），不是 1。正确做法：需要弱对齐时显式写 `<alignment = 1>`。
8. **对 GEP 结果做 `inbounds` 但实际越界**：不报错，生成 UB。正确做法：只在能证明不越界时加 `inbounds`。
9. **`llvm.call` 参数个数与声明不一致**：`incorrect number of operands for callee: expected 2, but got 1`。正确做法：对照 `llvm.func` 签名，别按调用点的直觉传。

## 动手练习

1. **预测偏移再验证**：把 `gep.mlir` 的下标改成 `[1, 1]`，先手算（`sizeof(struct)=20`，字段 1 偏移 4），再跑 `mlir-translate` + `llc` 看 `addq` 的立即数。

   ```bash
   export MLIR=/home/ubuntu/llvm/builds/pr-ctpop/bin
   "$MLIR/mlir-translate" --mlir-to-llvmir gep.mlir > gep.ll
   "$MLIR/llc" -O0 gep.ll -o - | sed -n '/gep_struct:/,/retq/p'
   ```

2. **复现“类型撒谎”**：把 `gep-lie.mlir` 的 `@lie` 改成 `!llvm.struct<(i32, f64)>`，验证偏移变成 8，且全程无诊断。这说明 verifier 不会救你。

3. **alignment 崩溃**：写 `llvm.load %p <alignment = 3>`，先跑 `mlir-opt`（通过），再跑 `mlir-translate`（abort）。记录两条命令的返回码。

   ```bash
   "$MLIR/mlir-opt" mem-bad.mlir >/dev/null; echo "opt rc=$?"
   "$MLIR/mlir-translate" --mlir-to-llvmir mem-bad.mlir >/dev/null; echo "translate rc=$?"
   ```

4. **拆 descriptor**：在 `e2e.ll.mlir` 里找到三处 `extractvalue ...[1]` 与 `[2]`，标出它们分别属于 A、B、C 哪个 memref，并写出对应的 `base = alignedPtr + offset` 表达式。

## 本章重点整理

- GEP 的 `source element type` 是 opaque pointer 下唯一的布局来源，写错不会报错，只会算错地址。
- verifier 只检查“索引对声明类型是否合法”，不检查“声明类型对真实对象是否合法”。
- struct 字段下标必须是常量；array/vector 下标可以动态；标量不能再索引。
- `alignment` 是承诺：0 表示 ABI 自然对齐，非 2 的幂能过 MLIR verifier 但会在 translate 崩。
- `llvm.alloca` 是裸栈分配；`memref.alloca` 还会构造 descriptor。
- `llvm.call` 不做 ABI 适配，参数必须与 `llvm.func` 声明逐项匹配。
- memref 寻址固定是两段 GEP：先 `alignedPtr + offset`，再 `+ Σ index*stride`。

## 自我检核

- [ ] 能说出 GEP 三个组成部分，以及为什么 `elem_type` 不能省
- [ ] 能手算 `struct<(i32, array<4 x f32>)>` 上 `[0, 1, 2]` 的字节偏移
- [ ] 能区分“索引对类型不合法”和“类型对对象不正确”两类错误
- [ ] 能解释为什么动态 struct 字段下标会被拒绝
- [ ] 知道 `<alignment = N>` 与 `{alignment = N}` 在本版本的区别
- [ ] 能说出 alignment 0 的真实含义
- [ ] 能画出 descriptor 的 5 个字段与两段 GEP 的数据流
- [ ] 能解释 `llvm.call fastcc` 在 LLVM IR 里长什么样

## 延伸阅读

- **[LLVM LangRef: getelementptr](https://llvm.org/docs/LangRef.html#getelementptr-instruction)**
  - **读哪里**：`getelementptr` 的索引规则、`inbounds`、struct 索引必须常量。
  - **学什么**：本章所有索引规则的原始定义。
  - **和本章关联**：MLIR 的 `llvm.getelementptr` 是它的 1:1 映射，连报错都对应。

- **[MLIR 源码：`LLVMMemoryOps.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/LLVMIR/IR/LLVMMemoryOps.cpp)**
  - **读哪里**：`verifyStructIndices`（`:274`）、`GEPOp::verify`（`:319`）。
  - **学什么**：verifier 到底检查了哪几件事，哪些没检查。
  - **和本章关联**：三类真实报错的来源。

- **[MLIR 源码：`MemRefBuilder.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/LLVMCommon/MemRefBuilder.cpp)**
  - **读哪里**：`bufferPtr`（`:191`）、`getNumUnpackedValues`（`:262`）。
  - **学什么**：offset GEP 何时生成，以及 `3 + 2*rank` 的展开公式。
  - **和本章关联**：e2e 里两段 GEP 的出处。

- **[MLIR 源码：`Pattern.cpp`](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/LLVMCommon/Pattern.cpp)**
  - **读哪里**：`getStridedElementPtr`（`:628`）。
  - **学什么**：stride 乘法、offset 加法、`noWrapFlags`（inbounds/nuw）如何传入 GEP。
  - **和本章关联**：`memref.load` 地址计算的完整实现。

---

GEP 和访存立住了。下一章走完最后一段：`mlir-translate` 如何把 LLVM dialect 变成 LLVM IR，memref descriptor 在 ABI 上如何展开，以及 `mlir-runner` 怎样真的把函数跑起来。

→ [Ch 29 translation 与 ABI：从 MLIR 到 LLVM IR 到 .o](./29-llvm-translation-and-abi.md)
