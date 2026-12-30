# Ch 06 — Dispatcher 源码：DispatchKeySet、注册表、fallback 与 Python dispatcher

> **目标**：把一个 `aten::add.Tensor` 调用拆成 dispatcher 的真实步骤：从 tensor 的 `DispatchKeySet`、TLS included/excluded、`DispatchKeyExtractor`，到 `OperatorEntry` 的 `dispatchTable_`/`kernels_`，再到 `KernelFunction` 的 unboxed/boxed 调用与 fallback；同时理解 `RegistrationHandleRAII` 如何管理注册生命周期，以及 `Python` key、`TorchDispatchMode`、`PythonDispatcher` 和 `PythonTLSSnapshot` 之间的关系。
> **环境/基线**：源码树 `/data/pytorch` 为 `2.17.0a0`、HEAD `fd9446a5b80c`；运行时为 `.scratch/pytorch-env` 的 `torch 2.16.0+cpu`（wheel `3136e671b665`）。dispatch table 输出里的 `/__w/pytorch/...` 是 wheel 构建时的记录路径，不是本机 `/data/pytorch` 的源码行号；源码锚点仍以 `/data/pytorch` 为准。
> **前置**：[Ch 05 ATen 算子实现路径](./05-aten-operator-implementation-path.md)。

## 6.1 为什么维护者关心

Dispatcher 是 ATen 的“中央路由表”。几乎每个运行时问题最后都会落到它：

- 一个 CPU tensor 为什么没有走 CPU kernel，而是走了 `CompositeExplicitAutogradNonFunctional`？
- 为什么注册了 fallback 后，某些 op 的行为突然变了，另一些没变？
- `torch.no_grad()`、`Functionalize`、`FakeTensor`、`TorchDispatchMode` 为什么能“同时”拦截同一个 op？
- 为什么在 `__torch_dispatch__` 里直接调用 `torch.*` 会无限递归，或者为什么有时又正确转发到下一层？
- 为什么扩展库卸载后，某个 op 的 `dispatchTable_` 仍指向旧 kernel，或者报出“kernel already registered”？
- 为什么某个后端只注册了 boxed kernel，unboxed 调用仍然能工作（或者报错）？

这些问题不能靠背 `torch._C._dispatch_dump_table` 的输出解决。维护者需要知道 dispatch table 是怎么从 `kernels_` 计算出来的、优先级是什么、TLS 如何改变 key set、fallback 在什么条件下被选中，以及 Python key 如何在 C++ dispatcher 中回调 Python。

Dispatcher 的核心设计目标有两个：

1. **热路径快**：一次 unboxed 调用只做 key set 计算、最高优先级索引、一次小数组查表，然后调用 kernel。
2. **注册灵活**：允许动态注册/覆盖/卸载 kernel、fallback，支持 composite、alias、autograd、functionalize、Python 子类与 mode 等扩展层。

这两个目标决定了它的数据结构：`dispatchTable_` 是固定大小数组，追求 CPU cache 友好；`kernels_` 是每个 key 下的链表，保存全部历史注册并按新到旧排序；注册表更新时同步维护不变量。理解这两层，比记住某一条 dump 输出更重要。

## 6.2 先建立直觉

一次普通调用可以压缩成下面这条链：

```text
Python / C++: aten::add.Tensor -> Dispatcher::call(op, args...)
  |
  +-> DispatchKeyExtractor::getDispatchKeySetUnboxed(args...)
  |     合并 tensor key_set -> 读 TLS included/excluded
  |     计算 (ks | included_) - excluded_ -> & nonFallthroughKeys_
  |
  +-> OperatorEntry::lookup(dispatchKeySet)
  |     idx = getDispatchTableIndexForDispatchKeySet()
  |     KernelFunction& k = dispatchTable_[idx]
  |
  +-> kernel.call<Return, Args...>(op, dispatchKeySet, args...)
         direct kernel -> CEA-NF/CEA/CIA -> Autograd/BatchedDecomposition
         -> backendFallbackKernels_[idx] -> missingKernel()
```

dispatch table 的“查表”不是从 `DispatchKeySet` 直接得到枚举值，而是用位图计算一个整数索引：

```text
DispatchKeySet bits: [ functionality bits ... ][ backend bits ... ]
  功能层（Dense/Autograd/Python/...） <--|--> 后端（CPU/CUDA/...）
```

`OperatorEntry::dispatchTable_` 的大小是 `c10::num_runtime_entries`（`aten/src/ATen/core/dispatch/OperatorEntry.h:227`），每个 entry 是一个 `KernelFunction`。`getDispatchTableIndexForDispatchKeySet()` 把“最高优先级的功能性 bit”和“该功能下最高优先级的 backend bit”组合为一个线性下标；`OperatorEntry::lookup` 直接用这个下标取 kernel。

另一个容易混淆的层次是 **TLS 与 tensor key set 的合并时机**：`TensorImpl::key_set_` 只描述 tensor 自身（例如 `CPU`、`AutogradCPU`、`ADInplaceOrView`、`AutocastCPU`）；`torch.no_grad()`、`Autocast`、`TorchDispatchMode` 等线程局部状态通过 `LocalDispatchKeySet` 的 included/excluded 在每次调用时叠加。因此同一个 tensor 在不同线程局部状态下可以走不同 kernel，而 tensor 本身的 `key_set_` 不必改变。

## 6.3 主线：从 DispatchKeySet 到 Python dispatcher

### 6.3.1 `DispatchKeySet`：功能位与后端位

`c10/core/DispatchKeySet.h:167` 的 `DispatchKeySet` 是一个 `uint64_t` 位图的封装。它不是一个只有 64 个枚举值的简单集合，而是把 key 分成两类：

- **functionality bits**：例如 `Dense`、`Sparse`、`Quantized`、`Autograd`、`Python`、`Functionalize`；
- **backend bits**：例如 `CPU`、`CUDA`、`XLA`、`MPS`、`Meta`。

每个运行时的 per-backend key（如 `CPU`、`AutogradCPU`、`QuantizedCPU`）都由一个 functionality building block 和一个 backend building block 组合表示。源码注释在 `c10/core/DispatchKeySet.h:120-165` 解释了这种表示法：它允许“12 个 backend × 若干 functionality”的组合扩展，而不需要为每个组合手写一个独立 bit 语义。`DispatchKeySet(DispatchKey)` 的构造函数（`:206` 起）会根据 key 类型设置功能位、后端位或两者。

几个必须掌握的操作：

- `operator|`、`operator&`（`c10/core/DispatchKeySet.h:322`、`:326`）就是位集合并/交集；
- `operator-`（`:334`）和 `remove(DispatchKey)`（`:381`）**只移除 functionality bits**，不会移除 backend bits；源码注释在 `:361-380` 明确解释了原因：`CPU` 与 `AutogradCUDA` 这类 key 共享后端位，无法从位图中“区分”某个后端是否应被删；
- 要移除 backend bit，必须显式调用 `remove_backend(BackendComponent)`（`:388-390`）；
- `highestPriorityTypeId()`（`:430`）返回当前 key set 中最高优先级的功能层与后端组合；
- `getDispatchTableIndexForDispatchKeySet()`（`:484-495`）用 `functionality_idx` 与 `offsetsAndMasks()` 计算线性下标；
- `empty()`（`:392`）的 zero 表示 undefined tensor；默认构造函数保持 `repr_ = 0` 是 TLS 零初始化要求的一部分（`:173-175`）。

一个实际例子：一个 `requires_grad=True` 的 CPU tensor 的 key set 可能是：

```text
DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)
```

这来自 `03_probe_dispatch.py` 输出的 `torch._C._dispatch_keys(x)`。这里有三个层次：

- `CPU` 是 `Dense + CPU` 的运行时 key；
- `AutogradCPU` 是 `Autograd + CPU`；
- `ADInplaceOrView` 与 `AutocastCPU` 是额外的功能层。

它们不是按枚举数值比较，而是按 `DispatchKey.h`/`DispatchKeySet.h` 定义的功能优先级和 backend 维度计算最高优先级。`Autograd` 通常高于 `Dense`，`ADInplaceOrView` 也有自己的优先级；因此同一个 tensor 可以同时挂多个 key，最终由优先级决定先落在哪个 kernel。

### 6.3.2 `Dispatcher`、`OperatorEntry` 与两个表

`c10::Dispatcher` 是单例（`aten/src/ATen/core/dispatch/Dispatcher.h:72`；`singleton()` 在 `:113-133`）。它维护：

- `std::list<OperatorDef> operators_`（`aten/src/ATen/core/dispatch/Dispatcher.h:411`），每个 `OperatorDef` 包含一个 `OperatorEntry` 与引用计数；
- `LeftRight<flat_hash_map<OperatorName, OperatorHandle>> operatorLookupTable_`（`:412-413`），用于按 operator name 查找；
- `backendFallbackKernels_`（`:418-419`），按 dispatch table index 存储 fallback；
- `guard_`（`:441`），一个 `shared_ptr<Guard>`，防止 dispatcher 销毁后 RAII 回调再访问它。

每个 `OperatorEntry` 有两套存储：

1. `dispatchTable_`：`std::array<KernelFunction, c10::num_runtime_entries>`（`aten/src/ATen/core/dispatch/OperatorEntry.h:227`），热路径只读这里；
2. `kernels_`：`flat_hash_map<DispatchKey, std::list<AnnotatedKernel>>`（`:263`），保存每个 dispatch key 注册过的所有 kernel，按注册时间**新到旧**排列。

`aten/src/ATen/core/dispatch/OperatorEntry.h:232-263` 的注释列出了三个不变量：

- `dispatchTable_[dispatch_key]` 指向 `kernels_[dispatch_key].front()`；
- `dispatchTable_[dispatch_key]` 不存在，当且仅当 `kernels_[dispatch_key]` 不存在；
- 如果 `kernels_[dispatch_key]` 存在，它一定非空。

为什么需要 `kernels_` 链表？因为它支持同一 key 的多次注册与撤销：扩展库可能在 Jupyter 里重复加载，先注册的 kernel 会留在链表中，后注册的覆盖到 `dispatchTable_`；卸载时把链表节点删掉，再恢复前一个 kernel 到 `dispatchTable_`。如果把两者合成一个大 map，热路径就会变大、cache locality 变差，注册时也可能破坏正在读取的 dispatch table。

### 6.3.3 注册路径：`registerDef`、`registerImpl` 与 `RegistrationHandleRAII`

Dispatcher 的注册 API 主要分为三类：

- `registerDef(schema, ...)`：注册 operator schema（`aten/src/ATen/core/dispatch/Dispatcher.cpp:242`）；
- `registerImpl(op_name, dispatch_key, kernel, ...)`：注册某个 dispatch key 的 kernel（`aten/src/ATen/core/dispatch/Dispatcher.cpp:359`）；
- `registerFallback(dispatch_key, kernel, ...)`：注册某个 key 的全局 fallback（`aten/src/ATen/core/dispatch/Dispatcher.cpp:441`）。

`registerImpl` 的关键步骤（`aten/src/ATen/core/dispatch/Dispatcher.cpp:359-391`）：

```text
lock guard_->mutex
op = findOrRegisterName_(op_name)       // 没有 OperatorEntry 就创建
handle = op.operatorDef_->op.registerKernel(...)
++op.operatorDef_->def_and_impl_count
return RegistrationHandleRAII([guard, this, op, op_name, dispatch_key, handle] {
    lock guard->mutex
    if (!guard->alive) return
    deregisterImpl_(op, op_name, dispatch_key, handle)
})
```

`OperatorEntry::registerKernel`（`aten/src/ATen/core/dispatch/OperatorEntry.cpp:164-233`）会：

1. 校验 C++ signature（`cpp_signature` 存在时比较，`:179-196`）；
2. 如果已有 schema 与 inferred schema，做 `checkSchema`（`:198-200`）；
3. 从 `kernels_[*dispatch_key]` 取链表，把新 kernel `emplace_front`（`:223`）；
4. 调用 `updateDispatchTable_(dispatcher, *dispatch_key)` 或 `updateDispatchTableFull_`（`:227-231`），重建 `dispatchTable_` 并同步 fallthrough 标记；
5. 返回链表中新节点的迭代器。

如果同一个 key 已有 kernel，`registerKernel` 会发出警告（`aten/src/ATen/core/dispatch/OperatorEntry.cpp:207-221`），但允许覆盖；被覆盖的旧 kernel 仍在链表中，等待 `deregisterKernel_` 或后续撤销。`deregisterKernel_`（`aten/src/ATen/core/dispatch/OperatorEntry.cpp:235-251`）删除节点、必要时删除空链表，并再次 `updateDispatchTable_`。

`RegistrationHandleRAII`（`aten/src/ATen/core/dispatch/RegistrationHandleRAII.h:7-34`）是一个只能移动、不能复制的 RAII 句柄：

- 构造时保存 `std::function<void()>` 回调（`:9-10`）；
- 析构时若有回调则调用（`:12-16`）；
- 移动后把源对象的回调置空（`:21-30`）。

这意味着 `registerImpl`、`registerDef`、`registerFallback` 的返回值只要离开作用域，就会自动撤销对应注册。扩展库卸载、Python `Library` 对象析构、测试临时注册，都依赖这个机制。回调捕获了 `guard`（`std::shared_ptr<Guard>`），因此在 `Dispatcher` 已销毁的情况下会检查 `guard->alive` 并安全返回（`aten/src/ATen/core/dispatch/Dispatcher.cpp:384-388`）；这个设计避免了析构顺序问题，但代价是回调需要持有锁并在注销时更新 dispatch table。

### 6.3.4 `computeDispatchTableEntry`：谁优先

`OperatorEntry::computeDispatchTableEntryWithDebug`（`aten/src/ATen/core/dispatch/OperatorEntry.cpp:342`）是 dispatch table 构建的核心。它按固定顺序为某个 runtime dispatch key 选择 kernel：

1. **直接注册**（`:378`）：`getKernelForDispatchKey(dispatch_key)` 命中的 kernel 优先；
2. **CompositeExplicitAutogradNonFunctional**（`:384`）：若当前 key 属于该 alias，且有对应 kernel，使用它；
3. **CompositeExplicitAutograd**（`:392`）：同理；
4. **CompositeImplicitAutograd**（`:424`）：对 `Undefined` 或属于该 alias 的 key，且没有 backend kernel/CEA 时使用；
5. **Autograd**（`:436`）：对属于 `Autograd` alias 的 key 使用 `Autograd` kernel；
6. **FuncTorchBatchedDecomposition**（`:444`）：对 batched key 使用 batched decomposition kernel；
7. **backend fallback**（`:450-457`）：查 `dispatcher.backendFallbackKernels_[dispatch_ix]`；
8. **missingKernel()**（`:459-460`）：返回 missing kernel，调用时报错。

注意这不是“运行时逐级搜索”。运行时只看 `dispatchTable_[idx]`，上述优先级在注册/更新时已经固化进表项。`aten/src/ATen/core/dispatch/OperatorEntry.cpp:469-475` 的 `updateDispatchTableEntry_` 会把选中的 kernel 写进表，并把 `isFallthrough()` 状态同步给 `DispatchKeyExtractor`（`setOperatorHasFallthroughForKey`），从而让下一次调用能够跳过 fallthrough 的 key。

`CompositeImplicitAutograd` 在 autograd key 下的优先级有一个额外条件：`aten/src/ATen/core/dispatch/OperatorEntry.cpp:400-433` 检查 backend kernel 与 `CompositeExplicitAutograd`，避免 `CompositeImplicitAutograd` 在不该覆盖已注册后端时抢占。`AutogradOther` 还有“ambiguous autogradother”分支（`:426-429`），防止多个后端同时给 `AutogradOther` 提供不同实现时静默选错。

### 6.3.5 `Dispatcher::call` 与 `redispatch`

热路径调用在 `aten/src/ATen/core/dispatch/Dispatcher.h:788-843`：

```text
dispatchKeySet = op.operatorDef_->op.dispatchKeyExtractor()
                   .getDispatchKeySetUnboxed(args...)
kernel = op.operatorDef_->op.lookup(dispatchKeySet)
return kernel.call<Return, Args...>(op, dispatchKeySet, args...)
```

`lookup` 在 `aten/src/ATen/core/dispatch/OperatorEntry.h:174-192`：

- 用 `ks.getDispatchTableIndexForDispatchKeySet()` 得到 `idx`；
- `idx == -1` 时调用 `reportError(ks.highestPriorityTypeId())`；
- 取 `dispatchTable_[idx]`；
- 如果 kernel 不是 valid unboxed，检查是否是 valid boxed；若两者都无效则报错。

`redispatch`（`aten/src/ATen/core/dispatch/Dispatcher.h:847-863`）与 `call` 的差别是：它**不重新计算** dispatch key set，而是接收调用者提供的 `currentDispatchKeySet`，直接 lookup 并调用 kernel。`callBoxed`（`:865-907`）与 `redispatchBoxed`（`:933-949`）则使用 `torch::jit::Stack` 和 boxed 参数，便于 Python、JIT、autograd fallback 等不依赖 C++ 模板类型的路径。`callBoxedForDispatchKey`（`:910-931`）允许按指定 key 选择 kernel，缺省走 backend fallback。

为什么需要 `redispatch`？因为一个 kernel 在执行时要告诉 dispatcher：“我已经处理过当前 key，请从现在这个 key set 继续往下分派。”例如 autograd kernel 执行完自己的逻辑后，可能调用 `redispatch` 把 `AutogradCPU` 去掉，让 CPU kernel 接手；Python fallback 执行完 `__torch_dispatch__` 后，也可能用 `redispatchBoxed` 把 `Python` key 去掉。`redispatch` 的 `currentDispatchKeySet` 是调用者显式传入的，通常已经由 `dispatch_keys.remove(...)` 或 `dispatch_keys - ...` 计算好。

### 6.3.6 fallback：全局兜底与更新所有 operator

Fallback 是“某个 dispatch key 下，所有没有专门 kernel 的 operator 都使用的默认实现”。`Dispatcher::registerFallback`（`aten/src/ATen/core/dispatch/Dispatcher.cpp:441-472`）的关键在于：

1. 通过 `getDispatchTableIndexForDispatchKey(dispatchKey)` 找到 `backendFallbackKernels_[idx]`；
2. 检查是否已有 fallback（除 `AutogradPrivateUse1` 的历史兼容特例外，禁止重复注册，`:448-456`）；
3. 把 `AnnotatedKernel` 写入 `backendFallbackKernels_[idx]`（`:459`）；
4. **遍历所有 `operators_`，调用 `op.op.updateFallback(*this, dispatchKey)`**（`:461-463`）；
5. 返回一个 `RegistrationHandleRAII`，析构时 `deregisterFallback_` 会清空 fallback 并再次遍历所有 operator（`:474-481`）。

这意味着 fallback 不是“只影响以后注册的算子”，而是立即更新当前所有已注册算子的 `dispatchTable_`。如果 fallback 注册得早，之后新注册的算子也会在 `registerKernel`/`updateDispatchTableFull_` 时计算进去。源码里 `OperatorEntry::updateFallback`（`aten/src/ATen/core/dispatch/OperatorEntry.cpp:253-255`）就是调用 `updateDispatchTable_(dispatcher, dispatch_key)`，所以 fallback 的优先级总是排在 direct/composite/autograd 之后，但在 missing kernel 之前。

运行时 dump 里可以看到全局 fallback 的实际样子。`03_probe_dispatch.py` 对 `aten::relu` 的输出（节选）包含：

```text
BackendSelect: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/BackendSelectFallbackKernel.cpp:3 [backend fallback]
Fake: registered at /__w/pytorch/pytorch/torch/csrc/FakeFallbackKernel.cpp:1780 [backend fallback]
Python: registered at /__w/pytorch/pytorch/aten/src/ATen/core/PythonFallbackKernel.cpp:192 [backend fallback]
FuncTorchDynamicLayerBackMode: registered at /__w/pytorch/pytorch/aten/src/ATen/functorch/DynamicLayer.cpp:479 [backend fallback]
Functionalize: registered at /__w/pytorch/pytorch/aten/src/ATen/FunctionalizeFallbackKernel.cpp:411 [backend fallback]
```

这几行说明：`BackendSelect`、`Fake`、`Python`、functorch、`Functionalize` 都通过全局 fallback 参与 dispatch；它们不是每个 op 单独注册的 kernel，而是 Dispatcher 对所有 op 统一提供的默认行为。`BackendSelect` 的 `fallthrough` 标记来自 `updateDispatchTableEntry_` 对 `KernelFunction.isFallthrough()` 的同步（`aten/src/ATen/core/dispatch/OperatorEntry.cpp:469-475`），它允许 `DispatchKeyExtractor` 在计算 key set 时跳过它。

### 6.3.7 TLS include/exclude：线程本地的“临时视角”

`c10/core/impl/LocalDispatchKeySet.h:8-17` 说明了 TLS（thread-local storage）的两套集合：

- **included type set**：把某个功能层临时加入 dispatch 考虑范围（例如 profiler、TorchDispatchMode）；
- **excluded type set**：临时排除某个功能层（例如 redispatch 时去掉 Autograd）；
- **exclusion 优先于 inclusion**。

这两套集合存在 `thread_local PODLocalDispatchKeySet raw_local_dispatch_key_set`（`c10/core/impl/LocalDispatchKeySet.cpp:14`；声明在 `c10/core/impl/LocalDispatchKeySet.h:68`）。由于 Windows/某些平台要求 thread_local 零初始化，实际的默认 included/excluded 通过 XOR 默认集合得到（`c10/core/impl/LocalDispatchKeySet.h:31-50`；`c10/core/impl/LocalDispatchKeySet.cpp:5-14` 的 `Note [TLS Initialization]`）：

```text
PODLocalDispatchKeySet::included() = raw.included_ ^ default_included_set
PODLocalDispatchKeySet::excluded() = raw.excluded_ ^ default_excluded_set
```

RAII 守卫定义在 `c10/core/impl/LocalDispatchKeySet.h:82-110`，实现在 `c10/core/impl/LocalDispatchKeySet.cpp:48-64`：

- `IncludeDispatchKeyGuard` 保存旧的 included，析构恢复；
- `ExcludeDispatchKeyGuard` 保存旧的 excluded，析构恢复；
- 两者都将保存的状态限制在具体 key set，避免覆盖同一线程中其他 key 的临时修改。

TLS 与 tensor key set 在 `DispatchKeyExtractor::getDispatchKeySetFromRawDispatchKeySet`（`aten/src/ATen/core/dispatch/DispatchKeyExtractor.h:163-178`）合并：

```cpp
c10::impl::LocalDispatchKeySet tls = c10::impl::tls_local_dispatch_key_set();
auto dispatch_keys = (ks | tls.included_) - tls.excluded_;
// 然后 & nonFallthroughKeys_（或 per-backend 版本、key_mask）
```

这里的 `-` 走的是 `DispatchKeySet::operator-`，因此只去掉 functionality bits；典型 excluded 是 `Autograd`、`Autocast`、`Python` 等功能层 key。如果包含 backend bit 的 key 进入 excluded，语义会受到位图表示限制（见 6.3.1 和 6.7 的雷区）；要移除 backend component，应使用 `remove_backend`。

真实 TLS 探针（与 `03_dispatch.py` 同环境）：

```bash
.scratch/pytorch-env/bin/python - <<'PY'
import torch
from torch.utils._python_dispatch import TorchDispatchMode
class M(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))
print('default include:', torch._C._dispatch_tls_local_include_set())
with M():
    print('mode include:', torch._C._dispatch_tls_local_include_set())
print('after include:', torch._C._dispatch_tls_local_include_set())
PY
```

真实输出：

```text
default include: DispatchKeySet(BackendSelect, ADInplaceOrView)
mode include: DispatchKeySet(BackendSelect, Python, ADInplaceOrView, PythonTLSSnapshot)
after include: DispatchKeySet(BackendSelect, ADInplaceOrView)
```

这个探针把“mode 如何进入 dispatcher”具体化了：进入 `TorchDispatchMode` 前，默认 included 只有 `BackendSelect`、`ADInplaceOrView`；进入 mode 后，`Python` 与 `PythonTLSSnapshot` 被加入；退出后恢复。对应的源码在 `c10/core/impl/TorchDispatchModeTLS.cpp:26-34`（push 非 infra mode 时，若 stack 为空则 include `Python` 与 `PythonTLSSnapshot`）与 `:36-62`（pop 到空时清除）。`set_mode`/`unset_mode`（`:128-158`）对 infra mode 做同样的操作。

默认 excluded 集合在本机 wheel 中输出为 `AutocastCPU`、`AutocastMTIA`、`AutocastMAIA`、`AutocastXPU`、`AutocastIPU`、`AutocastHPU`、`AutocastXLA`、`AutocastMPS`、`AutocastCUDA`、`AutocastPrivateUse1`；这是因为没有开启自动混合精度时这些 autocast key 不应参与 dispatch。这个集合来自默认 TLS state 与硬件/构建配置，不是 `native_functions.yaml` 的内容。

### 6.3.8 Python dispatcher：`Python` key、mode 与 subclass

Python 子类与 `TorchDispatchMode` 都通过 dispatcher 的 `Python` key 进入 `aten/src/ATen/core/PythonFallbackKernel.cpp:55` 的 `pythonFallback`。这个函数是理解 Python 协议的关键：

1. 先创建 `ExcludeDispatchKeyGuard exclude_guard(after_Python_keyset)`（`aten/src/ATen/core/PythonFallbackKernel.cpp:59`）。`after_Python_keyset` 定义在 `:26-28`，是 `FULL ^ (FULL_AFTER Python | Python)` 的集合。这个 guard 让在执行 Python 回调时不会再次命中 `Python` key，避免无限递归。
2. 如果 `TorchDispatchModeTLS::stack_len() > 0`（`:65-71`），取栈顶 mode 的 `PyInterpreter`，调用 `pyinterpreter()->dispatch(op, stack)` 并返回。这就是 `TorchDispatchMode.__torch_dispatch__` 的 C++ 入口。
3. 没有 mode 时，遍历参数中的 tensor，检查是否有 `DispatchKey::Python`、是否有 `pyobj_slot()` 对应的 `PyInterpreter`（`:73-114`）。如果找到 interpreter 且 tensor 带 Python key，调用 `(*interpreter)->dispatch(op, stack)`（`:115-116`）。
4. 如果找到 interpreter 但所有 tensor 都没有 Python key（例如有 Python subclass 的包装对象但当前 op 的参数不带 Python key），则移除 `DispatchKey::Python`，用 `ForceDispatchKeyGuard` 从 TLS included 中也移除 Python，然后 `op.redispatchBoxed(keyset, stack)`（`:121-130`）。这防止 `Python` key 被错误地再次命中。
5. 如果既没有 mode，也没有带 Python key 的 tensor/interpreter，触发 `TORCH_INTERNAL_ASSERT`（`:135`），说明 dispatcher 选中了 Python key 却没有可用 Python 上下文。

Python 层对应代码在 `torch/utils/_python_dispatch.py`：

- `TorchDispatchMode` 类在 `:93`，文档在 `:94-122`；
- `__torch_dispatch__` 抽象方法在 `:164`；
- `__enter__` 在 `:167-194`，调用 `_push_mode(self)`（`:193`）；
- `__exit__` 在 `:196-215`，调用 `_pop_mode(...)`（`:214`）；
- `_push_mode` 在 `:368-387`：无 `_dispatch_key` 时调用 `_push_on_torch_dispatch_stack(mode)`，否则处理 `PreDispatch` 特殊路径；
- `_pop_mode` 在 `:389-397`。

C++ 侧 `torch/csrc/autograd/init.cpp:1580-1600` 暴露了 `_push_on_torch_dispatch_stack` 与 `set_mode`/`push_non_infra_mode_onto_stack`，`torch/utils/_python_dispatch.py` 通过它们操作 `TorchDispatchModeTLS`。`torch/csrc/utils/python_dispatch.cpp:1411` 的 `ExcludeDispatchKeyGuard exclude_guard(kKeysAbovePython)` 与 `aten/src/ATen/core/PythonFallbackKernel.cpp:59` 的 `after_Python_keyset` 作用相同：Python dispatcher 在调用 `__torch_dispatch__` 时排除“Python 之上的 key”，防止重入。`torch/csrc/utils/python_dispatch.cpp:1418` 根据 `has_mode` 选择记录名 `"PythonDispatchMode"` 或 `"PythonSubclass"`；`:1450-1457` 调用 `handle_torch_function_no_python_arg_parser(..., TorchFunctionName::TorchDispatch)`；`:1486-1517` 对 `PythonTLSSnapshot` 与 `Python` key 做了快速路径；`:1525` 最终 redispatch 回 C++ dispatcher。

另一个容易混淆的 key 是 `PythonDispatcher`。它不是 `TorchDispatchMode` 的 mode key，而是供 Python 侧 dispatcher 实现使用的 TLS 状态：`c10/core/impl/PythonDispatcherTLS.cpp:7` 定义 thread_local `pythonDispatcherState`，`set_state` 在非空时 include `DispatchKey::PythonDispatcher`（`:9-17`），`reset_state` 清除（`:23-27`）。`aten/src/ATen/core/PythonFallbackKernel.cpp:138-142` 的 `pythonDispatcherFallback` 取到该 state 后，移除 `PythonDispatcher` key 并回调 `python_dispatcher(op, ...)`。`pythonTLSSnapshotFallback`（`:144-151`）则把 TLS snapshot 保存/恢复（`MaybeSetTLSOnEntryGuard`），再 redispatch 到 `PythonTLSSnapshot` 之后的 key。

`03_probe_dispatch.py` 的 `TorchDispatchMode` 真实 trace 在 6.5 实验 A 完整列出：`mul.Tensor`、`add.Tensor`、`relu.default`、`detach.default`。`types` 列表在不同 op/调用路径上可能不同，不应作为协议判断依据，应始终按 `func`（`OpOverload`）和 `args`/`kwargs` 处理；在 `__torch_dispatch__` 中再次调用 `torch.*` 默认转发给栈上的下一层 mode，递归调用自己需按 `torch/utils/_python_dispatch.py:113-121` 使用 `self` 上下文。

### 6.3.9 真实注册表 dump 与边界

`_dispatch_dump_table` 展示某个 operator 的每个 key 当前解析到的 kernel/fallback，而不是只包含显式 `m.impl` 的平面表；`[kernel]`、`[default backend kernel]`、`[backend fallback]` 三类的完整真实输出见 6.5 实验 A 与实验 C。`registered entries` 会把 direct、composite 和全局 fallback 一并计入，`/__w/pytorch/...` 与 `.scratch/...` 是 wheel 路径，不能当作 `/data/pytorch` 的源码锚点；96/51/53 这类数字也不要写进跨版本断言。

## 6.4 源码落点

| 主题 | 源码位置 | 读什么 |
|---|---|---|
| Dispatcher 单例与热路径 | `aten/src/ATen/core/dispatch/Dispatcher.h:72`、`:113`、`:788`、`:847`、`:865`、`:933` | `call`、`redispatch`、`callBoxed`、`redispatchBoxed` 的控制流 |
| Dispatcher 注册表 | `aten/src/ATen/core/dispatch/Dispatcher.h:411-419`、`:441`；`aten/src/ATen/core/dispatch/Dispatcher.cpp:242`、`:359`、`:441`、`:474` | `operators_`、`LeftRight` 查找表、fallback 数组、注册/注销 |
| `RegistrationHandleRAII` | `aten/src/ATen/core/dispatch/RegistrationHandleRAII.h:7`、`:9`、`:12`、`:21` | 析构回调、移动语义、只可移动不可复制 |
| `OperatorEntry` 查找 | `aten/src/ATen/core/dispatch/OperatorEntry.h:174`、`:227`、`:232`、`:263` | `lookup` 下标计算、`dispatchTable_`、`kernels_` 不变量 |
| 注册 kernel | `aten/src/ATen/core/dispatch/OperatorEntry.cpp:164`、`:223`、`:227`、`:235`、`:253`、`:469` | `kernels_` 新到旧、更新 dispatch table、fallthrough 标记 |
| dispatch 优先级 | `aten/src/ATen/core/dispatch/OperatorEntry.cpp:342`、`:378`、`:384`、`:392`、`:424`、`:436`、`:444`、`:450`、`:459` | direct → CEA-NF → CEA → CIA → Autograd → batched → fallback → missing |
| `DispatchKeySet` | `c10/core/DispatchKeySet.h:167`、`:175`、`:206`、`:322`、`:334`、`:381`、`:388`、`:430`、`:484` | 位图、功能位/后端位、`operator-`/`remove`、最高优先级与表索引 |
| TLS 管理 | `c10/core/impl/LocalDispatchKeySet.h:8`、`:31`、`:68`、`:82`、`:100`；`c10/core/impl/LocalDispatchKeySet.cpp:14`、`:48`、`:57` | included/excluded、默认值 XOR、RAII guard |
| 路由 keyset | `aten/src/ATen/core/dispatch/DispatchKeyExtractor.h:124`、`:163`、`:168`、`:211` | 合并 tensor key、`(ks | included) - excluded`、fallthrough 掩码 |
| Python fallback | `aten/src/ATen/core/PythonFallbackKernel.cpp:26`、`:55`、`:59`、`:65`、`:121`、`:138`、`:144`、`:159`、`:195` | 排除 after_Python、mode/subclass、redispatch、全局 fallback 注册 |
| Python mode 状态 | `c10/core/impl/TorchDispatchModeTLS.cpp:10`、`:26`、`:36`、`:128`、`:148` | 模式栈、Python/PythonTLSSnapshot include/exclude |
| Python 侧入口 | `torch/utils/_python_dispatch.py:93`、`:164`、`:167`、`:196`、`:368`、`:389`；`torch/csrc/utils/python_dispatch.cpp:1411`、`:1418`、`:1450`、`:1486`、`:1507`、`:1525` | mode 栈、`__torch_dispatch__` 调用、TLS snapshot/Python key 快速路径 |
| `PythonDispatcher` TLS | `c10/core/impl/PythonDispatcherTLS.cpp:7`、`:9`、`:23` | 独立于 TorchDispatchMode 的 Python dispatcher 状态 |

## 6.5 可跑实验

### 实验 A：运行 dispatch trace 脚本

```bash
.scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/03_probe_dispatch.py
```

真实输出（本机 wheel `2.16.0+cpu`）：

```text
torch: 2.16.0+cpu
dispatch keys of x: DispatchKeySet(CPU, ADInplaceOrView, AutogradCPU, AutocastCPU)

== TorchDispatchMode trace ==
  dispatch: aten.mul.Tensor types=[]
  dispatch: aten.add.Tensor types=[]
  dispatch: aten.relu.default types=[]
  dispatch: aten.detach.default types=['Tensor']
y: tensor([3., 5.], grad_fn=<ReluBackward0>)

== dispatch table: aten::relu ==
registered entries: 53
CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_2.cpp:3943 [kernel]
Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_meta_registrations.py:61 [kernel]
QuantizedCPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterQuantizedCPU_0.cpp:834 [kernel]
MkldnnCPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterMkldnnCPU_0.cpp:631 [kernel]
SparseCPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterSparseCPU_0.cpp:1749 [kernel]
SparseCsrCPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterSparseCsrCPU_0.cpp:1483 [kernel]
SparseCsrMeta: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterSparseCsrMeta_0.cpp:1402 [kernel]
NestedTensorCPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterNestedTensorCPU_0.cpp:1094 [kernel]
NestedTensorHPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterNestedTensorHPU_0.cpp:987 [kernel]
BackendSelect: fallthrough registered at /__w/pytorch/pytorch/aten/src/ATen/core/BackendSelectFallbackKernel.cpp:3 [backend fallback]
Fake: registered at /__w/pytorch/pytorch/torch/csrc/FakeFallbackKernel.cpp:1780 [backend fallback]
Python: registered at /__w/pytorch/pytorch/aten/src/ATen/core/PythonFallbackKernel.cpp:192 [backend fallback]
FuncTorchDynamicLayerBackMode: registered at /__w/pytorch/pytorch/aten/src/ATen/functorch/DynamicLayer.cpp:479 [backend fallback]
Functionalize: registered at /__w/pytorch/pytorch/aten/src/ATen/FunctionalizeFallbackKernel.cpp:411 [backend fallback]

== has kernel on CPU / Meta ==
aten::add.Tensor CPU: True Meta: True
aten::relu CPU: True Meta: True
```

这个脚本帮你观察三件事：tensor 的 key set、mode 看到的 op、某个 op 在注册表中解析到哪些后端/fallback。注意 `registered entries` 不是 `m.impl` 的显式数量；它混合了 direct kernel、composite 和全局 fallback。

### 实验 B：观察 TLS 的 included 变化

运行前面 6.3.7 的 `default include` 探针，真实输出为：

```text
default include: DispatchKeySet(BackendSelect, ADInplaceOrView)
mode include: DispatchKeySet(BackendSelect, Python, ADInplaceOrView, PythonTLSSnapshot)
after include: DispatchKeySet(BackendSelect, ADInplaceOrView)
```

如果把 `TorchDispatchMode` 嵌套两层，栈顶 mode 会先处理，退出内层后外层接管；C++ 侧 `TorchDispatchModeTLS::stack_len()` 和 `get_stack_at(len - 1)` 在 `aten/src/ATen/core/PythonFallbackKernel.cpp:65-69` 体现为后进先出。你可以自行把探针中的 `with M():` 改成两层嵌套，确认退出后 include 仍恢复为默认值；如果恢复失败，通常意味着 guard 被异常路径/手动修改 TLS 破坏。

### 实验 C：比较 `add.Tensor`、`add.out`、`sub.out` 的注册表

```bash
.scratch/pytorch-env/bin/python - <<'PY'
import torch
for op in ('aten::add.Tensor', 'aten::add.out', 'aten::sub.out'):
    lines = [l for l in torch._C._dispatch_dump_table(op).splitlines() if l.strip()]
    print(f'== {op}: {len(lines)} entries ==')
    for l in lines:
        if l.startswith(('CPU:', 'CUDA:', 'Meta:', 'CompositeExplicitAutograd:', 'Python:')):
            print(l)
PY
```

本机真实输出（节选）：

```text
== aten::add.Tensor: 96 entries ==
CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_0.cpp:1312 [kernel]
CUDA: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCompositeExplicitAutogradNonFunctional_0.cpp:1358 [default backend kernel]
Meta: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterMeta_0.cpp:1134 [kernel]
Python: registered at /__w/pytorch/pytorch/aten/src/ATen/core/PythonFallbackKernel.cpp:192 [backend fallback]
== aten::add.out: 51 entries ==
CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_0.cpp:1312 [kernel]
Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_meta_registrations.py:61 [kernel]
== aten::sub.out: 47 entries ==
CPU: registered at /__w/pytorch/pytorch/build/aten/src/ATen/RegisterCPU_1.cpp:5091 [kernel]
Meta: registered at /data/Learning-with-Claude/.scratch/pytorch-env/lib/python3.14/site-packages/torch/_meta_registrations.py:61 [kernel]
```

这些 dump 行的路径是 wheel 构建路径，不是本机源码路径；它们的作用是让你看到“同一个 op 同时有 CPU/Meta kernel、Python fallback、Composite 默认实现”。读源码时请回到 `/data/pytorch` 的 `RegisterCPU` 生成模板（`torchgen/gen.py:2502`）和 `OperatorEntry.cpp` 的解析顺序，而不是在 `/__w/pytorch` 路径里找文件。

### 实验 D（`guided`）：在 C++ 调试器中看 `Dispatcher::call`

本机没有完整重编 PyTorch，下面的断点验证未执行，标 `guided`。如果你有 debug build，可以用 `gdb --args .scratch/pytorch-env/bin/python <小脚本>`，在 `c10::Dispatcher::call`（`aten/src/ATen/core/dispatch/Dispatcher.h:788`）、`c10::impl::OperatorEntry::lookup`（`aten/src/ATen/core/dispatch/OperatorEntry.h:174`）、`at::impl::pythonFallback`（`aten/src/ATen/core/PythonFallbackKernel.cpp:55`）设断点，观察：

- `dispatchKeySet` 在 `getDispatchKeySetUnboxed` 前后的 raw bits；
- `lookup` 计算出的 `idx` 与 `dispatchTable_[idx]`；
- `redispatch` 时传入的 `currentDispatchKeySet` 比原 key set 少了哪个 functionality bit；
- Python mode 进入前后 `raw_local_dispatch_key_set` 的 included/excluded。

这类 C++ 证据比 Python `_dispatch_dump_table` 更接近真实调用栈，但需要构建产物与 debug symbols。没有构建产物时，应以 `03_dispatch.py` 的 Python 结果和源码阅读为主，不要把 `guided` 的预期行为写成实测观察。

## 6.6 Review / 贡献视角

涉及 Dispatcher 的改动通常是高风险改动，reviewer 会集中检查以下方面：

1. **是否改了热路径？** `Dispatcher::call`、`OperatorEntry::lookup`、`getDispatchKeySetUnboxed` 位于每次 ATen 调用的关键路径。新增字段、额外指针跳转、额外分配或锁都会影响所有算子；优先考虑是否能在注册/构建期完成，不要给热路径加“方便调试”的分支。
2. **`DispatchKeySet` 位图语义是否保持？** `operator-`/`remove` 只清 functionality bits，新增 backend bit 或 alias key 时必须检查 `DispatchKeySet.h` 的布局、`offsetsAndMasks` 和 `getDispatchTableIndex...` 的计算。不要把 `DispatchKey` 枚举当成普通整数集合使用。
3. **fallback 影响面是否可控？** `Dispatcher::registerFallback` 会遍历所有已注册 operator 更新 dispatch table。新增/修改 fallback 需要测试：已注册 op、之后注册的 op、重复注册的错误、注销后恢复、并发注册/查找，以及 fallback 是否被更高优先级的 composite/autograd 正确覆盖。
4. **TLS 守卫是否异常安全？** `IncludeDispatchKeyGuard`/`ExcludeDispatchKeyGuard` 的析构需要恢复旧状态。修改 `TorchDispatchMode`、`Autograd`、`Functionalize` 等路径时，检查异常路径、嵌套 guard、线程迁移和多解释器场景；不要在函数中直接改 `raw_local_dispatch_key_set` 而绕过 RAII。
5. **`redispatch` 的 keyset 是否去掉了正确的 key？** 如果 kernel 执行完不 redispatch，可能反复命中同一层；如果提前去掉错误的 key，可能跳过必须的 Autograd/Functionalize 层。检查 `dispatch_keys.remove(...)` 使用的是 functionality key 还是 backend key，必要时显式 `remove_backend`。
6. **Python fallback 是否会造成递归或丢失上下文？** `pythonFallback`、`pythonDispatcherFallback`、`pythonTLSSnapshotFallback` 与 `torch/csrc/utils/python_dispatch.cpp` 的快速路径有重复逻辑；`aten/src/ATen/core/PythonFallbackKernel.cpp:52-54` 的注释明确要求两处保持同步。改用 `TorchDispatchMode` 时，注意 mode stack 的 push/pop、`after_Python_keyset`/`kKeysAbovePython` 的排除，以及 `TorchFunctionName::TorchDispatch` 调用边界。
7. **`RegistrationHandleRAII` 生命周期是否安全？** 扩展库、测试 fixture、`torch.library` 注册都可能销毁句柄；回调必须在锁下检查 `guard->alive`，并且不能捕获会先于注册释放的栈对象。reviewer 会特别看 `Dispatcher` 析构后回调是否会悬垂访问。
8. **测试是否覆盖注册顺序与注销？** 单次 `m.impl` 测试不够；至少要覆盖“注册→覆盖→注销→回退到旧 kernel”“注册 fallback→新 op→注销 fallback”“异常退出 guard 后 TLS 恢复”“多个 mode 嵌套”和“Python 子类在 mode 内外行为”。这些测试常常放在 `test/` 的 dispatcher/custom op/subclass 测试文件里，CI 也会覆盖不同构建配置。

## 6.7 踩雷集锦

**雷 1：把 `DispatchKeySet` 当普通 64 位枚举集合。**
它不是“每个枚举占一位”的简单 set，而是 functionality bits + backend bits 的组合表示。`CPU` 与 `AutogradCUDA` 共享 backend bit，`remove(DispatchKey::CPU)` 只去掉 functionality bit，不会清掉 CPU 后端位（`c10/core/DispatchKeySet.h:334-390`）。要清 backend，必须用 `remove_backend`。

**雷 2：认为 included 和 excluded 同时有同一个 key 时 included 生效。**
`c10/core/impl/LocalDispatchKeySet.h:8-17` 明确写了“Exclusion wins over inclusion”。`DispatchKeyExtractor` 的公式 `(ks | tls.included_) - tls.excluded_` 也先并入再减去 excluded。调试“为什么 mode 没有生效”时，先看 excluded 是否覆盖了 include。

**雷 3：认为 `kernels_` 就是 `dispatchTable_`。**
`kernels_` 保存每个 key 的所有历史注册（新到旧），`dispatchTable_` 是热路径使用的计算后数组；注册/注销 kernel 必须同时更新两者，且 `aten/src/ATen/core/dispatch/OperatorEntry.h:245-250` 给出不变量。直接改 `kernels_` 而不调用 `updateDispatchTable_`，会让查找结果和注册表不一致。

**雷 4：认为注册 fallback 只影响之后的新 op。**
`Dispatcher::registerFallback` 在 `aten/src/ATen/core/dispatch/Dispatcher.cpp:461-463` 会遍历当前所有 `operators_` 并调用 `updateFallback`；`deregisterFallback_` 在 `:478-480` 也会再次遍历。因此 fallback 是全局状态变更，老 op 会立刻重算 dispatch table；注销时旧 op 也会恢复/报错。

**雷 5：把 Python key 当成普通 kernel，忽略重入保护。**
`aten/src/ATen/core/PythonFallbackKernel.cpp:55-59` 的 `pythonFallback` 先 `ExcludeDispatchKeyGuard(after_Python_keyset)`，`torch/csrc/utils/python_dispatch.cpp:1411` 也排除 `kKeysAbovePython`；这些 guard 防止 `__torch_dispatch__` 里再次调用 PyTorch API 时立即重入同一层。没有这些排除，简单的 `return func(*args)` 就可能递归。注意 `TorchDispatchMode` 的默认行为是转发到栈上的下一层 mode（`torch/utils/_python_dispatch.py:113-121`），不是自动再次调用自己。

**雷 6：把 `Python`、`PythonTLSSnapshot`、`PythonDispatcher`、`PreDispatch` 当成同义词。**
它们走不同路径：`Python` 处理 mode/subclass；`PythonTLSSnapshot` 保存/恢复 TLS snapshot 并 redispatch；`PythonDispatcher` 是 Python-side dispatcher 的 TLS 状态；`PreDispatch` 是 mode 体系中的前置分派 key。源码分别在 `aten/src/ATen/core/PythonFallbackKernel.cpp:138/144/159`、`c10/core/impl/PythonDispatcherTLS.cpp:7-27` 和 `TorchDispatchModeTLS.cpp` 中处理。

**雷 7：用 wheel 的路径当源码锚点。**
`03_dispatch.py` 的 dump 里出现 wheel 构建路径 `/__w/pytorch/.../RegisterCPU_2.cpp`（后跟行号 `3943`）；这是 wheel 构建时记录的文件路径，当前机器没有 `/__w/pytorch`。阅读源码应回到 `/data/pytorch` 的 `aten/src/ATen/core/dispatch/...` 与 `torchgen` 源；wheel 输出只作为运行时行为证据，不能直接当作 `file:line` 锚点。

**雷 8：忽略 `set_check_mem_overlap` 等上游语义，在 fallback 里重算 key。**
Fallback 收到的 `dispatchKeySet` 是 dispatcher 已经合并 TLS、fallthrough 掩码后的结果；在 fallback 里自行根据 tensor key 重新推导，容易漏掉 excluded/fallthrough 或 `redispatch` 语义。需要修改 key 时，优先使用 `dispatch_keys.remove(...)` / `redispatchBoxed` 等已有协议，而不是手工拼位图。

## 6.8 进阶层

第一层是 **key set 的优先级与索引布局**。`DispatchKeySet` 的位布局不是随意选择的：功能位放在高位、后端位放在低位，`getDispatchTableIndexForDispatchKeySet` 用 `offsetsAndMasks()` 把最高功能位映射到一个 table 区域，再用 backend bits 选区域内偏移。这种布局让 `OperatorEntry::lookup` 在热路径只需几次位运算和一次数组读取，而不用遍历 hash map。阅读 `c10/core/DispatchKeySet.h:420-510` 时，可以顺手验证：如果把两个不同功能层的 key 放在同一个 tensor 上，哪一个会先被 `highestPriorityTypeId()` 选中；`DispatchKeySet` 的 `highestPriorityTypeId()` 与 `getDispatchTableIndex...` 必须给出一致结果（后者是热路径优化）。

第二层是 **alias key 与 composite 的组合**。`DispatchKey::CompositeImplicitAutograd`、`CompositeExplicitAutograd`、`CompositeExplicitAutogradNonFunctional` 不是普通的后端 kernel，而是“对所有后端生效”的别名空间。`OperatorEntry::computeDispatchTableEntryWithDebug` 在 `:378-448` 为每个 runtime key 展开 alias；`hasKernelForAnyDispatchKey` 与 `isIncludedInAlias` 让同一个 composite kernel 可以覆盖 CPU、CUDA、XLA 等多个后端，同时保留 `Autograd`、batched 的更高优先级。理解这一点，才能解释为什么一个 op 的 dump 里会出现既没有手写 CPU kernel、却能解析出 `[default backend kernel]` 的情况。

第三层是 **注册生命周期与多解释器/扩展场景**。`Dispatcher::OperatorDef`（`aten/src/ATen/core/dispatch/Dispatcher.h:77-94`）保存 `def_count` 与 `def_and_impl_count`：schema 注销与 impl 注销分开计数；`cleanup` 只在所有 impl 都注销后删除 operator 条目。`LeftRight<flat_hash_map<...>>` 提供读多写少的并发查找；`RegistrationListenerList` 让多解释器/Multipy 等场景监听注册变化。`RegistrationHandleRAII` 的回调持有 `guard_` 并在 `Dispatcher` 销毁后短路，这是为了避免扩展卸载顺序导致的 use-after-free。修改注册路径时，需要同时考虑：单线程注册、并发查找、重复注册覆盖、逆序注销、扩展库卸载和多解释器同步。

第四层是与 Python 子类和模式实现者的契约。`TorchDispatchMode` 通过 `Python` key 获得所有 ATen op 的拦截权，包括无 tensor 参数的 factory op（`torch/utils/_python_dispatch.py:101-103`）；Tensor 子类通过 `set_python_dispatch(true)` 把 `Python`/`PythonTLSSnapshot` 加入 key set（`c10/core/TensorImpl.h:2127-2137`）。`PythonFallbackKernel.cpp` 中的 `pythonDispatcherFallback`/`pythonTLSSnapshotFallback`/`preDispatchFallback` 以及 `python_dispatch.cpp` 的快速路径，都是为不同 Python 集成场景准备的分层。做自定义算子或编译器集成时，能判断应该走 `torch.library` 注册、`__torch_dispatch__` 子类还是 `TorchDispatchMode`，通常比写一个“万能 fallback”更可靠。

## 动手练习

1. **解释一条 `_dispatch_dump_table` 行**。选择一个本机可用的 op（例如 `aten::relu` 或 `aten::add.Tensor`），运行 `torch._C._dispatch_dump_table`，标出哪些行是 `[kernel]`、哪些是 `[default backend kernel]`、哪些是 `[backend fallback]`，并逐一映射到 `aten/src/ATen/core/dispatch/OperatorEntry.cpp:378-460` 的优先级分支。验收：你能说出某个 key 为什么不是 direct kernel，却能解析成功。
2. **观察 fallback 的全局影响**。在独立 Python 进程中用 `torch.library.Library`/`m.impl` 或 C++ 扩展注册一个临时 fallback（如果当前 wheel 暴露相关 API），对比注册前后任意 op 的 dispatch table；再在作用域结束时注销。验收：你记录了“已注册 op 的 dispatch table 立即变化”和“注销后恢复”，并解释这与 `aten/src/ATen/core/dispatch/Dispatcher.cpp:461-463`/`:478-480` 的遍历一致。
3. **嵌套 `TorchDispatchMode` 并观察栈与 TLS**。写两个 mode，只打印 `func` 并转发；嵌套进入，记录顺序、`_dispatch_tls_local_include_set()` 和退出后状态。验收：内层先于外层，退出后默认 include 恢复为 `DispatchKeySet(BackendSelect, ADInplaceOrView)`（本机 wheel 的默认值），没有残留 `Python`/`PythonTLSSnapshot`。
4. **构造一个 `DispatchKeySet` 推理题**。假设 tensor key set 有 `CPU`、`AutogradCPU`、`ADInplaceOrView`，TLS included 有 `Python`、`PythonTLSSnapshot`，excluded 有 `AutogradCPU`；按 `aten/src/ATen/core/dispatch/DispatchKeyExtractor.h:168-176` 的公式写出合并结果，并说明哪些 key 会被 `operator-` 移除、哪些 backend bits 会保留。验收：你能区分 `remove(DispatchKey::CPU)` 与 `remove_backend(BackendComponent::CPUBit)`。
5. **设计一个回归测试**。为一个“重复注册同一 key 的 kernel 后卸载，旧 kernel 必须恢复”的 bug 写测试计划，列出需要断言的 dispatch table、调用结果、并发/异常路径和 `RegistrationHandleRAII` 生命周期。验收：测试不依赖内部 hash map 迭代顺序，只通过公开/稳定行为验证。

## 本章重点整理

- `DispatchKeySet` 是 functionality bits + backend bits 的位图；`operator-`/`remove` 只清 functionality bits，清 backend 要用 `remove_backend`。
- 每次调用由 `DispatchKeyExtractor` 合并 tensor key 与 TLS：`(ks | included_) - excluded_`，再与 fallthrough 掩码相交；excluded 优先于 included。
- `OperatorEntry` 同时维护 `kernels_`（全部历史注册，新到旧）与 `dispatchTable_`（热路径固定数组）；两者必须通过注册/注销同步。
- 解析优先级：direct kernel → CompositeExplicitAutogradNonFunctional → CompositeExplicitAutograd → CompositeImplicitAutograd → Autograd → FuncTorchBatchedDecomposition → backend fallback → missing。
- `Dispatcher::registerFallback` 会更新所有已注册 operator；fallback 注销也会再次遍历所有 operator，影响面是全局的。
- `RegistrationHandleRAII` 析构时执行注销回调；回调捕获 `guard_`，在 Dispatcher 销毁后安全短路。
- Python 集成分为 `Python` fallback、`TorchDispatchModeTLS`、`PythonDispatcherTLS`、`PythonTLSSnapshot` 与 `PreDispatch`；`after_Python_keyset`/`kKeysAbovePython` 的排除是防止递归的关键。
- 本机 wheel 的 dump 路径 `/__w/pytorch/...` 不是 `/data/pytorch` 源码锚点；所有源码行号仍以源码树为准。

## 自我检核

- [ ] 我能写出 `DispatchKeyExtractor` 合并 tensor key、TLS included/excluded 与 fallthrough 掩码的公式。
- [ ] 我能解释 `DispatchKeySet::operator-` 为什么只影响 functionality bits，并说出 `remove_backend` 的用途。
- [ ] 我能按顺序列出 `OperatorEntry::computeDispatchTableEntryWithDebug` 的优先级分支，并解释 direct kernel 为何总是最高。
- [ ] 我能说明 `kernels_` 与 `dispatchTable_` 的不变量，以及注册/注销时谁更新谁。
- [ ] 我能解释 `registerFallback` 为什么会影响已注册 operator，以及 `RegistrationHandleRAII` 如何避免析构顺序问题。
- [ ] 我能区分 `Python`、`PythonTLSSnapshot`、`PythonDispatcher`、`PreDispatch` 四个 key 的用途，并指出 `after_Python_keyset` 的防递归作用。
- [ ] 我能解释 `TorchDispatchMode` 嵌套时的栈顺序与 TLS include 恢复行为，并知道 `types` 不应作为协议判断依据。
- [ ] 我能说明 wheel dump 路径与本机源码锚点的差异，不会把 `/__w/pytorch/...` 当成 `/data/pytorch` 的源码位置。

## 延伸阅读

1. **`/data/pytorch/c10/core/DispatchKeySet.h`**：从 `:120-165` 的表示法说明读到 `:167` 的类定义、`:334-390` 的 remove 语义、`:430-510` 的优先级和表索引。重点理解位图布局如何同时支持功能层与后端层；这是 Dispatcher 热路径性能的基础。
2. **`/data/pytorch/aten/src/ATen/core/dispatch/Dispatcher.h` 与 `Dispatcher.cpp`**：先读 `:72-133` 的单例与 `Guard`，再读 `:788-949` 的 `call`/`redispatch`/`callBoxed`，最后读 `aten/src/ATen/core/dispatch/Dispatcher.cpp:242-481` 的注册与 fallback 生命周期。对照 `RegistrationHandleRAII.h` 一起读，能把“注册动作”和“注销回调”闭环起来。
3. **`/data/pytorch/aten/src/ATen/core/dispatch/OperatorEntry.cpp`**：从 `:164-255` 看 `kernels_`/`dispatchTable_` 的同步，从 `:342-475` 看优先级计算。这是本章最应该逐行读的文件；很多“为什么这个 key 选了那个 kernel”的答案在这里，而不是在 `_dispatch_dump_table` 的输出里。
4. **`/data/pytorch/c10/core/impl/LocalDispatchKeySet.h` 与 `/data/pytorch/aten/src/ATen/core/dispatch/DispatchKeyExtractor.h`**：前者解释 TLS 两套集合、默认值 XOR 与 RAII guard，后者解释 tensor key 合并、fallthrough 掩码和 per-backend 掩码。把两者连起来读，可以完整复现“TLS 如何改变一次调用”的过程。
5. **`/data/pytorch/aten/src/ATen/core/PythonFallbackKernel.cpp` 与 `/data/pytorch/torch/csrc/utils/python_dispatch.cpp`**：前者是 C++ fallback 层，后者是 Python 侧 dispatcher 的快速路径。先读 `aten/src/ATen/core/PythonFallbackKernel.cpp:52-209`，再读 `torch/csrc/utils/python_dispatch.cpp:1330-1535`，重点看 `after_Python_keyset`/`kKeysAbovePython`、mode 栈、subclass 判断与 `pyobject_dispatch_*` 的分工。配合 `torch/utils/_python_dispatch.py:93-122` 的文档，可以理解 `TorchDispatchMode` 的递归与转发语义。

→ [Ch 07 Tensor、TensorImpl、Storage 与 Python 桥：对象布局、视图与 subclass 协议](./07-tensor-tensorimpl-and-python-bridge.md)
