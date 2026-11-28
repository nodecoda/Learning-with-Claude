# Ch 30 调试 LLVM 方言：从报错到根因

> **目标**：看到 LLVM 方言的 verifier / translate / llc 报错时，能在 5 分钟内判断是“类型契约”“ABI 展开”还是“conversion 没跑完”；能修好本章 8 类真实错误，并写出对应的提前检查命令。

> **环境**：LLVM 24.0.0git（`7c7a9072f736`），`/home/ubuntu/llvm/builds/pr-ctpop/bin`。本章所有 `实测` 都在本机跑过。

## 为什么需要这个？

LLVM 方言的错误有一个共同陷阱：**报错位置不等于根因位置**。

- `mlir-opt` 全部通过，`mlir-translate` 却报 `Dialect 'memref' not found`——不是缺插件，是 IR 里还有 `memref.load`。
- `llc` 成功生成 `.o`，程序运行却读到错地址——GEP 的 source element type 写错，verifier 不会替你检查真实分配类型。
- 手写 `llvm.call` 只传了 3 个参数，报错说 `expected 11, but got 3`——因为两个 memref 已经展开成 10 个标量。

## 先建立直觉：四道门，四种错误面

```text
 high-level IR: memref / func / arith / scf
          │
          │ ① conversion: type converter + ABI expansion
          ▼
 LLVM dialect: llvm.func / llvm.call / llvm.getelementptr
          │
          │ ② verifier: 每个 op 的类型 / arity / index 契约
          ├──────────────► A/B/C 类错误：IR 仍是 LLVM 方言
          │
          │ ③ reconcile + translate: 方言注册 + 翻译接口
          ├──────────────► D 类错误：leftover op / unrealized cast
          ▼
 LLVM IR (.ll)
          │
          │ ④ llc: target / data layout
          ▼
 .o / mlir-runner
```

四道门分别管：conversion 的类型映射与 ABI 展开；verifier 的 op 契约；translate 的方言注册与 cast 清理；llc/runner 的目标与运行期 ABI。

关键事实：LLVM 方言使用 **opaque pointer**，`!llvm.ptr` 不带 pointee 类型。因此 verifier 只能检查你显式写出的 `elem_type`、`function_type`、operand 类型；它无法知道指针真实指向什么。**显式类型写错，verifier 可能完全放行。**

## 诊断工具链：先定位门，再改 IR

| 命令 | 回答的问题 | 典型信号 |
|---|---|---|
| `mlir-opt --verify-each` | 哪个 pass 之后 IR 不合法 | 报错定位到 op 与 pass 边界 |
| `mlir-opt --mlir-print-ir-after-all` | pass 之间 IR 长什么样 | 看到 leftover `memref.load` / `unrealized` |
| `mlir-opt --mlir-print-op-generic` | 属性与类型的真实形态 | `function_type`、`elem_type`、raw indices |
| `grep -nE 'memref\.\|arith\.\|scf\.\|unrealized'` | 还有没有未降的 op | 有匹配就还不能 translate |
| `mlir-translate --mlir-to-llvmir` | 方言注册与翻译接口 | `Dialect ... not found` |
| `llc -filetype=obj` | 目标后端与 data layout | 目标相关错误 |

`--mlir-print-ir-after-all` 的价值是让你看到“哪个 pass 引入了非法 op”，而不是只看最终报错。实测：

```bash
"$MLIR/mlir-opt" --mlir-print-ir-after-all memref_left.mlir \
  --convert-func-to-llvm
```

```text
// -----// IR Dump After ConvertFuncToLLVMPass: convert-func-to-llvm{...} //----- //
    %6 = builtin.unrealized_conversion_cast %5 : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)> to memref<4xf32>
    %14 = memref.load %13[%c0] : memref<4xf32>
```

这两行已经预告了后面的 translate 失败：`memref.load` 还在，且带着 `unrealized_conversion_cast`。

## 错误档案 A：GEP 与显式布局
### A1：source element type 与下标对不上

`llvm.getelementptr` 末尾的类型不是结果类型，而是 **source element type**。它决定每个下标的缩放和 struct 字段偏移。

```mlir
llvm.func @gep_bad(%p: !llvm.ptr) -> !llvm.ptr {
  %0 = llvm.getelementptr %p[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, f32)>
  llvm.return %0 : !llvm.ptr
}
```

实测：

```bash
"$MLIR/mlir-opt" --verify-each gep_bad.mlir
```

```text
gep_bad.mlir:2:8: error: 'llvm.getelementptr' op index 1 indexing a struct is out of bounds
  %0 = llvm.getelementptr %p[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, f32)>
       ^
```

**根因**：`struct<(i32, f32)>` 只有字段 0 和 1；下标 2 越界。更危险的情况是 source type 字段数对、但字段类型写错（例如真实布局是 `struct<(i32, f32)>`，你写成 `struct<(i32, i32)>`）：opaque pointer 下 verifier 只按你写的类型算偏移，错误会静默传到运行时。

**修法**：字段 1 用下标 1；如果指针来自 memref descriptor，source type 必须是
`!llvm.struct<(ptr, ptr, i64, array<rank x i64>, array<rank x i64>)>`。

**提前发现**：`--verify-each` 抓越界；`--mlir-print-op-generic` 把 `elem_type` 和 `rawConstantIndices` 打出来；对每个 GEP 手工核对 source type 与真实分配。

同族限制：struct 字段偏移是编译期常量；动态下标会报 `expected index ... to be constant`，只能用于 array/vector。要按运行时字段选择值，用 `llvm.extractvalue` 或 `llvm.switch`，不要用 GEP。

源码依据：`mlir/lib/Dialect/LLVMIR/IR/LLVMMemoryOps.cpp:285`（常量检查）、`:293`（越界检查）；op 定义在 `mlir/include/mlir/Dialect/LLVMIR/LLVMOps.td:301`。

## 错误档案 B：call 的类型与 ABI

### B1：operand 类型不匹配

```mlir
llvm.func @callee(%x: f64) -> f64 {
  llvm.return %x : f64
}
llvm.func @caller(%x: i32) -> f64 {
  %0 = llvm.call @callee(%x) : (i32) -> f64
  llvm.return %0 : f64
}
```

实测：

```bash
"$MLIR/mlir-opt" --verify-each call_type.mlir
```

```text
error: 'llvm.call' op operand type mismatch: expected operand type 'f64', but provided 'i32' for operand number 0
  %0 = llvm.call @callee(%x) : (i32) -> f64
       ^
```

**根因**：opaque pointer 只抹掉了指针的 pointee 类型，没有抹掉函数签名。`llvm.call` 的 verifier 会解析 `@callee` 的 `function_type`，逐个比较 operand 类型。这里 callee 要 `f64`，caller 给 `i32`。

**修法**：在 LLVM 方言里显式转换（在 `@caller` 内）：

```mlir
%0 = llvm.sitofp %x : i32 to f64
%1 = llvm.call @callee(%0) : (f64) -> f64
```

或者改 callee 签名。不要指望 call 自动做隐式转换。

**提前发现**：`--mlir-print-op-generic` 会同时打出 callee 的 `function_type = !llvm.func<f64 (f64)>` 和 call 的 `: (i32) -> f64`，并排看即可。源码依据：`mlir/lib/Interfaces/CallInterfaces.cpp:217`。

### B2：memref 参数在 ABI 上不是一个参数

先看一个合法的 11 参数声明，再故意按“高级类型”只传 3 个：

```mlir
llvm.func @scale(!llvm.ptr, !llvm.ptr, i64, i64, i64,
                 !llvm.ptr, !llvm.ptr, i64, i64, i64, f32)
llvm.func @bad_caller(%in: !llvm.ptr, %out: !llvm.ptr, %k: f32) {
  llvm.call @scale(%in, %out, %k) : (!llvm.ptr, !llvm.ptr, f32) -> ()
  llvm.return
}
```

实测：

```bash
"$MLIR/mlir-opt" --verify-each abi_arity.mlir
```

```text
error: 'llvm.call' op incorrect number of operands for callee: expected 11, but got 3
  llvm.call @scale(%in, %out, %k) : (!llvm.ptr, !llvm.ptr, f32) -> ()
  ^
```

**根因**：每个 `memref<4xf32>` 在 LLVM 边界展开成 5 个标量：allocated ptr、aligned ptr、offset、size、stride。两个 memref 是 10 个，再加 `f32` 因子，共 11 个。`func.func` 层面看到的是 3 个参数，`llvm.func` 层面看到的是 11 个。

**修法**：按 descriptor 顺序补齐。静态 `memref<4xf32>` 的 offset=0、size=4、stride=1：

```mlir
llvm.func @scale(!llvm.ptr, !llvm.ptr, i64, i64, i64,
                 !llvm.ptr, !llvm.ptr, i64, i64, i64, f32)
llvm.func @caller(%in: !llvm.ptr, %out: !llvm.ptr, %k: f32) {
  %c0 = llvm.mlir.constant(0 : i64) : i64
  %c4 = llvm.mlir.constant(4 : i64) : i64
  %c1 = llvm.mlir.constant(1 : i64) : i64
  llvm.call @scale(%in, %in, %c0, %c4, %c1,
                   %out, %out, %c0, %c4, %c1, %k)
      : (!llvm.ptr, !llvm.ptr, i64, i64, i64,
         !llvm.ptr, !llvm.ptr, i64, i64, i64, f32) -> ()
  llvm.return
}
```

**提前发现**：`grep 'llvm.func @scale' e1.ll.mlir` 数参数；每个 rank-r memref 占 `2 + 1 + r + r` 个。源码依据：descriptor 字段顺序见 `mlir/include/mlir/Conversion/LLVMCommon/MemRefBuilder.h:102-108`；arity 检查见 `CallInterfaces.cpp:212`。

## 错误档案 C：函数签名与返回值

### C1：llvm.func 的签名混入非 LLVM 类型

```mlir
llvm.func @takes_memref(%m: memref<4xf32>) {
  llvm.return
}
```

实测：

```bash
"$MLIR/mlir-opt" --verify-each func_memref.mlir
```

```text
error: custom op 'llvm.func' failed to construct function type: expected LLVM type for function arguments
llvm.func @takes_memref(%m: memref<4xf32>) {
          ^
```

**根因**：`llvm.func` 的 parser 用 `isCompatibleType` 检查参数和结果；`memref`、`index`、`tensor` 都不是 LLVM 类型。`index` 同样会报这一句。

**修法**：不要在 `llvm.func` 里写高级类型。用 `func.func` 写，再跑 `--convert-func-to-llvm`；手写 LLVM 方言时改成 `!llvm.ptr` + `i64` + descriptor struct。

**提前发现**：这是 parse-time 错误，`mlir-opt` 一读就报；`grep -nE 'llvm\.func.*(memref|index|tensor)'` 可在提交前扫一遍。源码依据：`mlir/lib/Dialect/LLVMIR/IR/LLVMModuleOps.cpp:835-836`。

### C2：llvm.return 的类型和函数结果不一致

```mlir
llvm.func @ret_bad(%x: i32) -> i64 {
  llvm.return %x : i32
}
```

实测：

```bash
"$MLIR/mlir-opt" --verify-each ret_mismatch.mlir
```

```text
error: 'llvm.return' op mismatching result types
  llvm.return %x : i32
  ^
note: when returning from function
```

**根因**：函数结果声明为 `i64`，return operand 是 `i32`；LLVM 方言不做隐式提升。

**修法**：显式扩展或改签名：

```mlir
%0 = llvm.sext %x : i32 to i64
llvm.return %0 : i64
```

**提前发现**：`--verify-each` 直接抓；`--mlir-print-op-generic` 里 return 的类型是 `(i32) -> ()`，与 `llvm.func` 的 `function_type` 并排看。源码依据：`mlir/lib/Dialect/LLVMIR/IR/LLVMTerminatorOps.cpp:264`。

## 错误档案 D：conversion 没跑完

### D1：memref 没 finalize，translate 连方言都不认识

输入是一个普通 memref 函数：

```mlir
func.func @copy(%a: memref<4xf32>, %b: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %v = memref.load %a[%c0] : memref<4xf32>
  memref.store %v, %b[%c0] : memref<4xf32>
  return
}
```

只跑 func 和 arith 的 conversion，然后 translate：

```bash
"$MLIR/mlir-opt" --convert-func-to-llvm --convert-arith-to-llvm \
  memref_left.mlir > memref_left.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir memref_left.ll.mlir > /dev/null
```

实测：

```text
error: Dialect `memref' not found for custom op 'memref.load'
  %16 = memref.load %13[%15] : memref<4xf32>
        ^
note: Available dialects: acc, arm_neon, ..., llvm, nvvm, ...
```

**根因**：`mlir-translate` 只注册能翻译到 LLVM IR 的方言；`memref` 不在列表里。它不是缺插件，而是 IR 里还有没降完的 op。`--convert-func-to-llvm` 只负责函数签名与调用，不负责 `memref.load/store`。

**修法**：在 translate 前加 `--finalize-memref-to-llvm`：

```bash
"$MLIR/mlir-opt" --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts memref_left.mlir > memref_left.ll.mlir
```

**提前发现**：translate 前先跑

```bash
grep -nE 'memref\.|arith\.|scf\.|func\.|unrealized_conversion_cast' out.mlir \
  || echo clean
```

有输出就不要 translate。源码依据：`mlir/lib/AsmParser/Parser.cpp:2127-2130`；`finalize-memref-to-llvm` 定义在 `mlir/include/mlir/Conversion/Passes.td:1040`。

### D2：memref.subview 必须先把 strided metadata 展开

```mlir
%in_sub = memref.subview %in[2] [4] [1]
    : memref<8xf32> to memref<4xf32, strided<[1], offset: 2>>
```

只跑 `--finalize-memref-to-llvm`，再 translate：

```bash
"$MLIR/mlir-opt" --finalize-memref-to-llvm --convert-arith-to-llvm \
  --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts e2.mlir > e2.ll.mlir
"$MLIR/mlir-translate" --mlir-to-llvmir e2.ll.mlir > /dev/null
```

实测：

```text
error: Dialect `memref' not found for custom op 'memref.subview'
  %subview = memref.subview %13[2] [4] [1] : memref<8xf32> to memref<4xf32, strided<[1], offset: 2>>
             ^
```

**根因**：`finalize-memref-to-llvm` 的文档明确说它不会转换复杂的 memref op，要求先跑 `expand-strided-metadata`。`memref.subview` 要先变成 `memref.extract_strided_metadata` + `memref.reinterpret_cast`，finalize 才能接。

**修法**：把 `--expand-strided-metadata` 放在 finalize **之前**：

```bash
"$MLIR/mlir-opt" --expand-strided-metadata --finalize-memref-to-llvm \
  --convert-arith-to-llvm --convert-func-to-llvm --convert-cf-to-llvm \
  --reconcile-unrealized-casts e2.mlir > e2.ll.mlir
```

顺序反了同样会留下 op。实测 `--finalize-memref-to-llvm --expand-strided-metadata` 会得到：

```text
error: Dialect `memref' not found for custom op 'memref.extract_strided_metadata'
```

因为 finalize 已经跑过，expand 新生成的 metadata op 没人接。

**提前发现**：translate 前 `grep -n 'memref\.' out.mlir`；看到 `subview`、`extract_strided_metadata`、`reinterpret_cast` 都说明还没降完。源码依据：`mlir/include/mlir/Conversion/Passes.td:1046`；expand pass 定义在 `mlir/include/mlir/Dialect/MemRef/Transforms/Passes.td:270`。

### D3：unrealized_conversion_cast 残留

```mlir
llvm.func @f(%p: !llvm.ptr) -> i64 {
  %0 = builtin.unrealized_conversion_cast %p : !llvm.ptr to i64
  llvm.return %0 : i64
}
```

实测：

```bash
"$MLIR/mlir-opt" unrealized.mlir          # verifier 通过
"$MLIR/mlir-translate" --mlir-to-llvmir unrealized.mlir > /dev/null
```

```text
error: LLVM Translation failed for operation: builtin.unrealized_conversion_cast
  %0 = builtin.unrealized_conversion_cast %p : !llvm.ptr to i64
       ^
```

**根因**：`builtin.unrealized_conversion_cast` 是类型系统之间的临时桥；它的 dialect 没有 `LLVMTranslationDialectInterface`，translate 不会替它编造转换。它通常意味着某个 conversion 的 type converter 与消费者不一致，或者某个 op 没降干净。

**修法**：先找 producer/consumer。如果是 `memref` 与 descriptor 的桥，补上对应的 conversion；如果是两个 pass 的 converter 不一致，统一 type converter；只有“成对且互为逆”的 cast 才能靠 `--reconcile-unrealized-casts` 消掉。

**提前发现**：

```bash
grep -n 'unrealized_conversion_cast' out.mlir || echo clean
"$MLIR/mlir-opt" --reconcile-unrealized-casts out.mlir | \
  grep -n 'unrealized_conversion_cast' || echo clean
```

注意：`--reconcile-unrealized-casts` 退出码为 0 **不代表**消掉了。实测对上面的 `ptr -> i64` 语义 cast，它原样保留；reconcile 只会折叠可抵消的 cast 对。源码依据：`mlir/lib/Target/LLVMIR/ModuleTranslation.cpp:1036-1044`；op 定义在 `mlir/include/mlir/IR/BuiltinOps.td:111`。

## 速查：症状、契约与 op 族
### 症状 / 根因 / 定位命令

| 症状 | 根因 | 定位命令 |
|---|---|---|
| `index 1 indexing a struct is out of bounds` | GEP source type 字段数少于下标 | `mlir-opt --verify-each`；核对 `elem_type` |
| `expected index ... to be constant` | 对 struct 用了动态下标 | 同上；struct 偏移必须编译期常量 |
| `operand type mismatch` | call operand 与 callee `function_type` 不一致 | `--mlir-print-op-generic` 并排看两个类型 |
| `expected 11, but got 3` | memref 参数按 5 字段展开，调用方没展开 | 数 `llvm.func` 参数；rank-r memref 占 `2+1+2r` |
| `expected LLVM type for function arguments` | `llvm.func` 里写了 memref/index/tensor | `mlir-opt` 直接报；grep 签名 |
| `mismatching result types` | return operand 与函数结果类型不同 | `--verify-each`；看 generic return 类型 |
| `Dialect 'memref' not found` | IR 里还有 memref op，translate 不认 | `grep -nE 'memref\.' out.mlir` |
| `LLVM Translation failed ... unrealized_conversion_cast` | 类型桥没消掉，或 converter 不一致 | grep + reconcile 后再 grep |

### 契约表

| 契约 | 谁保证 | 违反后果 | 检查点 |
|---|---|---|---|
| `llvm.func` 参数/结果必须是 LLVM 类型 | parser 的 `isCompatibleType` | parse 失败，IR 根本进不来 | `mlir-opt` 首读 |
| `llvm.call` operand 数量与类型匹配 callee | `CallOpInterface` verifier | call 被拒；或运行期 ABI 错 | generic form 对比 `function_type` |
| `llvm.getelementptr` 的 `elem_type` 与 indices 自洽 | GEP verifier | 越界报错；类型写错则静默错址 | `--verify-each` + 人工核对 |
| `llvm.return` operand 类型等于函数结果 | return verifier | verifier 报 `mismatching result types` | `--verify-each` |
| memref 参数在 LLVM 边界展开为 5 字段 | `LLVMTypeConverter` | call arity 错、offset/stride 错 | 数参数；看 descriptor 顺序 |
| `finalize-memref-to-llvm` 前处理复杂 memref op | `expand-strided-metadata` | `memref.subview` 等残留 | translate 前 grep |
| conversion 结束不应有 `unrealized_conversion_cast` | pass pipeline / type converter | translate 直接失败 | grep + reconcile 后复检 |
| translate 只接受注册了翻译接口的方言 | `ModuleTranslation` | `Dialect ... not found` | 先 grep 再 translate |

### op 语义族表

| 族 | op | 语义 | 典型消费者 |
|---|---|---|---|
| 函数边界 | `llvm.func` / `llvm.call` / `llvm.return` | LLVM 函数签名、调用、返回 | translate、llc |
| 地址计算 | `llvm.getelementptr` | 按 source element type 算元素地址 | load/store、descriptor 字段 |
| 结构存取 | `llvm.insertvalue` / `llvm.extractvalue` | 按索引 pack/unpack struct | memref descriptor |
| 内存 | `llvm.alloca` / `llvm.load` / `llvm.store` | 栈分配、读写 | 降级后的 memref 访问 |
| 常量 | `llvm.mlir.constant` / `zero` / `undef` / `poison` | LLVM 常量与未定义值 | 所有 LLVM op |
| 类型构造 | `!llvm.ptr` / `!llvm.struct` / `!llvm.array` | opaque 指针、结构、数组 | descriptor、GEP |
| 控制流 | `llvm.br` / `llvm.cond_br` / `llvm.icmp` | CFG 与整数比较 | scf/cf 降级 |
| 算术 | `llvm.add` / `llvm.fmul` / `llvm.sext` | 标量算术与类型扩展 | arith 降级 |
| 转换桥 | `builtin.unrealized_conversion_cast` | 临时跨类型系统桥 | conversion materialization |

## 踩雷集锦

1. **把 `mlir-opt` 通过当成可翻译**：错误写法是只跑 `--convert-func-to-llvm` 就 translate；真实报错 `Dialect 'memref' not found ... memref.load`；正确做法是先 grep leftover，再补 `--finalize-memref-to-llvm`。
2. **在 `llvm.func` 里写 `index`**：错误写法 `llvm.func @f(%i: index)`；真实报错 `expected LLVM type for function arguments`；正确做法是先 `--convert-func-to-llvm`，或手写成 `i64`。
3. **按高级类型数 call 参数**：错误写法 `llvm.call @scale(%in, %out, %k)`；真实报错 `expected 11, but got 3`；正确做法是按 5 字段 descriptor 展开。
4. **看到 `!llvm.ptr` 就以为 GEP 安全**：错误写法是随手写 `!llvm.struct<(i32, i32)>`；后果是 verifier 通过但偏移按错误布局算；正确做法是对照真实分配类型写 `elem_type`。
5. **把 `--reconcile-unrealized-casts` 当万能**：错误写法是看到 cast 就只跑 reconcile；后果是语义 cast 原样保留、translate 仍失败；正确做法是找 producer/consumer 补 conversion。
6. **`memref.subview` 直接 finalize**：错误写法是只加 `--finalize-memref-to-llvm`；真实报错 `Dialect 'memref' not found ... memref.subview`；正确做法是先 `--expand-strided-metadata`。
7. **expand 和 finalize 顺序反了**：错误写法 `--finalize-memref-to-llvm --expand-strided-metadata`；真实报错 `... memref.extract_strided_metadata`；正确做法是 expand 在前。
8. **`llc` 成功就以为 ABI 对**：错误写法是只看 `.o` 生成；后果是跨函数调用约定错在运行期才炸；正确做法是同时核对 `llvm.func` 签名与 call 参数。
## 动手练习

1. **修 GEP**：把 `gep_bad.mlir` 的下标改成合法字段，跑 `"$MLIR/mlir-opt" --verify-each`；再把 source type 改成 `!llvm.struct<(i32, i32)>`，观察 verifier 是否仍然通过——解释为什么它是静默风险。
2. **补 ABI**：用 `abi_arity.mlir` 复现 `expected 11, but got 3`；然后按 `%in, %in, %c0, %c4, %c1, %out, %out, %c0, %c4, %c1, %k` 补齐，确认 `mlir-opt` 通过。
3. **修 subview 顺序**：对 `e2.mlir` 先跑 `--finalize-memref-to-llvm` 再 translate，读 `memref.subview` 报错；加上 `--expand-strided-metadata` 放前面，确认输出里出现 `llvm.extractvalue` / `llvm.insertvalue`。
## 本章重点整理

- **先定位门**：verifier、converter、translator、llc 四面，报错文本对应不同根因。
- **opaque pointer 不检查 pointee**：GEP 的 `elem_type` 是唯一布局依据，写错就静默错址。
- **memref 参数是 5 字段 descriptor**：rank-r memref 在 LLVM 边界占 `2+1+2r` 个标量。
- **translate 只认注册了翻译接口的方言**：`Dialect not found` 通常意味着 leftover op。
- **复杂 memref op 先 expand**：`subview` 等要 `--expand-strided-metadata`，且必须在 finalize 前。
- **reconcile 不是万能**：它只折叠可抵消的 cast，不解决 converter 不一致。

## 自我检核

- [ ] 能说出四道门各自检查什么
- [ ] 能解释为什么 GEP source type 写错可能不被 verifier 抓到
- [ ] 能数出一个 rank-2 memref 参数在 LLVM 边界占几个标量
- [ ] 能解释 `Dialect 'memref' not found` 的真实根因
- [ ] 能说出 `memref.subview` 为什么要先 `--expand-strided-metadata`
- [ ] 能解释 `--reconcile-unrealized-casts` 为什么可能退出 0 但 cast 还在

## 延伸阅读

- **MLIR 文档：LLVM Dialect**
  - **读哪里**：类型系统、opaque pointer、GEP 与 call 的语法。
  - **学什么**：LLVM 方言为什么不是 LLVM IR 的逐行镜像。
  - **和本章关联**：A1/B1/C1 的类型契约都来自这里。

- **源码：`mlir/lib/Dialect/LLVMIR/IR/LLVMMemoryOps.cpp`**
  - **读哪里**：`verifyStructIndices` 与 GEP verifier。
  - **学什么**：struct 下标为什么必须常量、越界怎么报。
  - **和本章关联**：A1 的两条真实报错。

- **源码：`mlir/lib/Target/LLVMIR/ModuleTranslation.cpp`**
  - **读哪里**：`convertOperationImpl` 的 dialect interface 查找。
  - **学什么**：为什么 `unrealized_conversion_cast` 无法翻译。
  - **和本章关联**：D3。

- **源码：`mlir/include/mlir/Conversion/Passes.td`**
  - **读哪里**：`finalize-memref-to-llvm` 的 description 与选项。
  - **学什么**：哪些 memref op 它不负责、为什么要求先 expand。
  - **和本章关联**：D1/D2。

---

下一章把这些 LLVM 方言知识放回执行模型：grid/block/thread 三层、`gpu.launch` 与 kernel outlining。

→ [Ch 31 GPU 执行模型](./31-gpu-execution-model.md)
