# Ch 07 — Tensor、TensorImpl、Storage 与 Python 桥：对象布局、视图与 subclass 协议

> **目标**：拆开 Python 层看到的 `torch.Tensor`，沿着 `THPVariable`、`at::Tensor`/`TensorBase`、`TensorImpl`、`Storage`、`StorageImpl` 找到对象布局与生命周期；理解 view 为什么共享 storage、`storage_offset` 与 `data_ptr` 的关系、`_C.TensorBase`/`_C._TensorBase` 的 MRO，以及 `as_subclass`、`_make_subclass`、`_make_wrapper_subclass`、`__torch_dispatch__`、`__torch_function__` 各自的边界。
> **环境/基线**：源码树 `/data/pytorch` 为 `2.17.0a0`，HEAD `fd9446a5b80c`；Python 探针使用 `.scratch/pytorch-env/bin/python` 的 `torch 2.16.0+cpu`（wheel `git_version 3136e671b665`）。源码行号以 `/data/pytorch` 为准；运行时 wheel 与源码树不是同一快照。本机不能完整重编 PyTorch/C++，因此 C++ 调试栈或编译期布局验证一律标 `guided`；Python 对象布局、MRO 与 subclass 探针均已实测。
> **前置**：[Ch 06 Dispatcher 源码：DispatchKeySet、注册表、fallback 与 Python dispatcher](./06-dispatcher-internals.md)。

## 7.1 为什么维护者关心

维护者看到的 tensor 问题，往往不是“数值算错”，而是对象关系被误判：

- 一个 slice/transpose/permute 是复制数据，还是创建新的 `TensorImpl` 并共享同一块 `StorageImpl`？
- 为什么 `view.untyped_storage() is base.untyped_storage()` 为真，但 `view._cdata != base._cdata`？
- 为什么 `tensor.data_ptr()` 和 `tensor.untyped_storage().data_ptr()` 对非零 `storage_offset` 的 tensor 不相等？
- 为什么 `t.as_subclass(MyTensor)` 之后 `_cdata` 变了，而 `data_ptr` 没变？
- 为什么没有定义 `__torch_dispatch__` 的 wrapper subclass 在 `_make_wrapper_subclass` 阶段就被拦住？
- 为什么 `__torch_function__` 能拦截 `torch.mul`，而 `__torch_dispatch__` 拦截的是 `aten::add.Tensor`？
- 为什么复制一个 C++ `Tensor` 不会复制 payload，但会提高 `TensorImpl` 引用计数？
- 为什么 `c10/core/StorageImpl.h:39-61` 把“一个 storage 唯一拥有一个 data pointer”写成不变量，并明确说 deepcopy 与 version counter 都依赖它？

这些问题跨越 Python、ATen、c10 和 autograd 四层。只读 `torch/_tensor.py` 会把 `Tensor` 当成一个 Python 类；只读 `TensorImpl.h` 又会忽略 Python 对象缓存与 subclass 协议。维护者需要同时掌握两条链：**C++ 侧的 metadata/payload 所有权链**，以及 **Python 侧的 `PyObject`/`THPVariable` 包装链**。

本章围绕三条真实路径展开：普通 tensor 的 `Tensor` → `TensorImpl` → `Storage` → `StorageImpl`；切片 view 的共享 storage 与独立 metadata；Python subclass 的 `THPVariable` 包装、`_C._TensorBase` 继承限制与两种 dispatch 协议。读完后，你应该能仅凭对象地址、`_cdata`、`untyped_storage()`、`storage_offset()` 和 `stride()` 判断一个 tensor 是 view、alias、subclass 还是独立副本，并知道该去哪个源码文件验证。

## 7.2 先建立直觉

把 Python 侧与 C++ 侧画成一张对象图：

```text
Python object                       C++ handle                         metadata / payload
+----------------------+            +-------------------+              +--------------------------------------+
| THPVariable          |  cdata     | at::Tensor /      |  impl_       | TensorImpl                           |
| - PyObject_HEAD      | ---------> | TensorBase        | -----------> | - sizes_and_strides_                 |
| - at::Tensor cdata   |            | intrusive_ptr     |              | - storage_offset_  (元素个数)         |
| - backward_hooks     |            +-------------------+              | - numel_ / data_type_ / key_set_      |
| - post_accumulate... |                                               | - version_counter_ / autograd_meta_  |
+----------------------+                                               | - pyobj_slot_ (缓存的 PyObject*)      |
          ^                                                           | - Storage storage_                    |
          | PyObjectPreservation::get_or_init                         +------------------+-------------------+
          | (PyObjectSlot 缓存与竞争处理)                                                  |
          +----------------------------------------------------------------------------+  |
                                                                                       v
                                                                     +--------------------------------------+
                                                                     | Storage (intrusive_ptr<StorageImpl>) |
                                                                     +------------------+-------------------+
                                                                                        |
                                                                                        v
                                                                     +--------------------------------------+
                                                                     | StorageImpl                          |
                                                                     | - DataPtr data_ptr_                  |
                                                                     | - size_bytes_ / allocator_           |
                                                                     | - pyobj_slot_ (Storage Python 包装)  |
                                                                     +------------------+-------------------+
                                                                                        |
                                                                                        v
                                                                     +--------------------------------------+
                                                                     | 实际字节缓冲区（CPU 内存 / 设备内存等） |
                                                                     +--------------------------------------+
```

记住三个“不是一回事”：

| 概念 | 谁拥有 | 复制/视图时的变化 |
|---|---|---|
| Python 包装对象 | `PyObject` 引用计数；`TensorImpl::pyobj_slot_` 可缓存它 | 同一个 `TensorImpl` 可复用缓存 wrapper；不同 `TensorImpl` 有不同 wrapper |
| `Tensor` / `TensorBase` | 轻量 handle，持有 `intrusive_ptr<TensorImpl>` | 复制 handle 只增加 `TensorImpl` 引用计数，不复制 metadata 或数据 |
| `TensorImpl` | 每个 tensor 的 metadata、dispatch key、autograd/version 状态 | view/as_subclass 会创建新的 `TensorImpl`，但复制同一份 metadata 并共享 storage |
| `StorageImpl` | 唯一拥有 `DataPtr` 与 `size_bytes_` | 同一 storage 的多个 `TensorImpl` 共享它；跨 storage 的 alias 会破坏不变量 |

直觉上可以把它类比成“文件句柄（`Tensor`）—打开位置/偏移信息（`TensorImpl`）—磁盘文件（`StorageImpl`）”。修改一个 view 的 shape 或 offset 只改变它自己的“打开位置”，但读取数据仍然指向同一份文件。`c10/core/TensorImpl.h:2139` 开始还有 `NOTE [ TensorImpl Shallow-Copying ]`，专门讨论 shallow-copy 时哪些字段共享、哪些字段必须复制，值得顺着读。

## 7.3 主线：从 `Tensor` 到 storage，再到 Python

### 7.3.1 `TensorBase` 与 `Tensor`：轻量 handle 和 intrusive pointer

`aten/src/ATen/core/TensorBase.h:93` 定义 `class TORCH_API TensorBase`。它最重要的成员是一个 `intrusive_ptr<TensorImpl, UndefinedTensorImpl>`：构造函数在 `aten/src/ATen/core/TensorBase.h:109-113` 接收这个指针并检查非空；`aten/src/ATen/core/TensorBase.h:128-133` 的 `dim()`、`storage_offset()` 直接转发给 `impl_`。

`aten/src/ATen/templates/TensorBody.h:75-92` 的注释把语义说得很清楚：`Tensor` 是持有一个 `TensorImpl` 指针的通用对象，`TensorImpl` 内嵌引用计数；`Tensor b = a` 会创建新的 handle 并增加引用计数，析构时减少引用计数。因此：

- C++ 函数按值传 `Tensor` 的代价是一次引用计数操作，不是复制 tensor 数据；
- 两个 `Tensor` handle 可以指向同一个 `TensorImpl`，此时它们共享 metadata 与 autograd 语义；
- 要让两个 tensor 各自拥有不同 shape/stride/offset，必须创建不同的 `TensorImpl`。

`Tensor` 在 `aten/src/ATen/templates/TensorBody.h:92` 继承 `TensorBase`；`aten/src/ATen/core/TensorBase.h:590-604` 的 `const_data_ptr()`、`mutable_data_ptr()`、`data_ptr()` 都通过 `unsafeGetTensorImpl()` 转发到 `TensorImpl`。注意当前源码的 `TensorBase::data_ptr()` 返回的是 `mutable_data_ptr()`（`aten/src/ATen/core/TensorBase.h:602-604`），并带有 `TODO(#97856)` 注释；阅读调用链时不要假定它走 const overload。

### 7.3.2 `TensorImpl`：metadata 的真正所在

`c10/core/TensorImpl.h:550` 是 `struct C10_API TensorImpl : public c10::intrusive_ptr_target`。它的关键字段集中在类尾部：

| 字段/方法 | 源码位置 | 含义 |
|---|---|---|
| `Storage storage_` | `c10/core/TensorImpl.h:2986` | 持有 `Storage` handle；view 共享的是这里的底层 `StorageImpl` |
| `version_counter_` | `c10/core/TensorImpl.h:3017` | 版本计数；in-place 检查与 autograd 依赖它 |
| `pyobj_slot_` | `c10/core/TensorImpl.h:3019` | `PyObjectSlot`，缓存对应的 Python wrapper |
| `sizes_and_strides_` | `c10/core/TensorImpl.h:3021` | shape 与 stride 的紧凑存储 |
| `storage_offset_` | `c10/core/TensorImpl.h:3023` | 相对 storage 起始的元素偏移，不是字节偏移 |
| `numel_` | `c10/core/TensorImpl.h:3028` | 元素总数 |
| `data_type_` | `c10/core/TensorImpl.h:3032` | `caffe2::TypeMeta`，决定 itemsize 与 dtype |
| `key_set_` | `c10/core/TensorImpl.h:3143` | 描述 tensor 的 dispatch keys（不含历史上的 Autograd） |

访问器也能看出这些字段的去向：`sizes()` 在 `:655-660` 返回 `IntArrayRef`，`numel()` 在 `:734-739` 返回 `numel_`，`strides()` 在 `:823-828` 返回 `IntArrayRef`，`storage_offset()` 在 `:789-795` 返回 `storage_offset_` 并明确警告“NOT computed in bytes”。`is_contiguous()` 在 `:896-902` 根据 sizes/strides 判定连续性；`key_set()` 在 `:630-632` 暴露 dispatch 位图。

`has_storage()` 与 `storage()` 定义了访问 storage 的安全边界：`has_storage()` 在 `:1089-1103` 允许 subclass 报告自己是否有 storage；`storage()` 在 `:1113-1118` 检查 `storage_access_should_throw_`，需要绕过检查时使用 `unsafe_storage()`（`:1125-1127`）。维护者看到“某个 subclass 没有 storage”时，应该检查 `has_storage()`/`storage_access_should_throw_`，而不是假定 `TensorImpl::storage_` 总可读。

### 7.3.3 `Storage` 与 `StorageImpl`：数据指针的唯一所有者

`c10/core/Storage.h:42-46` 的构造函数通过 `c10::make_intrusive<StorageImpl>` 创建 `StorageImpl`，并把 `intrusive_ptr` 存进 `Storage`。`Storage` 的方法只是转发：`nbytes()` 在 `c10/core/Storage.h:121-123`，`data()` 在 `:130-132`，`device()` 在 `:167-169`，`unsafeGetStorageImpl()` 在 `:175-177`。

`c10/core/StorageImpl.h:39-61` 的设计注释是本章最重要的不变量之一：storage 被设计为**唯一拥有一个 data pointer**；两个非空 data pointer 只有在来自同一个 storage 时才应 alias。注释列出违反不变量时的后果：普通 deleter 的所有权假设失效、Python deepcopy 依赖 storage equality 而不是 data pointer equality、version count 在 storage 级别跟踪会漏掉同一指针上的写入。

`c10/core/StorageImpl.h:62` 定义 `StorageImpl : public c10::intrusive_ptr_target`。构造器 `:66-83` 接收 `SymInt size_bytes`、`at::DataPtr`、`Allocator*` 与 `resizable`，并保存到 `data_ptr_`（`:433`）与 `size_bytes_`（`:434`）。`nbytes()` 在 `:130-134`；`data_ptr()` 在 `:159-167` 返回 `DataPtr` 并可能触发 COW/不可变检查；`mutable_data_ptr()` 在 `:169-183` 处理可写与 materialize 逻辑。`release_resources()` 在 `:118-124` 清空 data pointer，是析构/释放路径的一部分。

因此，一个 view 与 base 共享的是 `Storage` 中那个 `intrusive_ptr<StorageImpl>`，而不是各自复制一份 buffer；两者可以有不同的 `sizes_and_strides_`、`storage_offset_` 与 `TensorImpl`，但 `StorageImpl` 只有一个。这也解释了为什么 `c10/core/StorageImpl.h:45-61` 把“唯一拥有 data pointer”看作不可轻易打破的不变量。

### 7.3.4 view 与 base：共享 storage，独立 `TensorImpl`

理解了 `TensorImpl` 与 `StorageImpl` 的分工，view 的行为就不再神秘。下面的真实探针创建 `base = torch.arange(12).reshape(3, 4)`，再切出 `view = base[1:3, 1:4:2]`：

```python
import torch
base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
view = base[1:3, 1:4:2]
for name, t in (("base", base), ("view", view)):
    st = t.untyped_storage()
    print(
        f"{name}: shape={tuple(t.shape)} stride={t.stride()} "
        f"storage_offset={t.storage_offset()} "
        f"data_ptr={t.data_ptr():#x} storage_data_ptr={st.data_ptr():#x} "
        f"storage_nbytes={st.nbytes()} itemsize={t.element_size()} "
        f"contiguous={t.is_contiguous()}"
    )
print("same storage object?", view.untyped_storage() is base.untyped_storage())
print("storage ptr delta:", view.data_ptr() - base.data_ptr())
print("expected delta:", view.storage_offset() * view.element_size())
print("view values:", view.tolist())
print("view._base.shape:", tuple(view._base.shape))
print("view._cdata == base._cdata?", view._cdata == base._cdata)
print("view.untyped_storage()._cdata == base.untyped_storage()._cdata?",
      view.untyped_storage()._cdata == base.untyped_storage()._cdata)
```

真实输出（地址随一次运行变化）：

```text
base: shape=(3, 4) stride=(4, 1) storage_offset=0 data_ptr=0x111c85c0 storage_data_ptr=0x111c85c0 storage_nbytes=48 itemsize=4 contiguous=True
view: shape=(2, 2) stride=(4, 2) storage_offset=5 data_ptr=0x111c85d4 storage_data_ptr=0x111c85c0 storage_nbytes=48 itemsize=4 contiguous=False
same storage object? True
storage ptr delta: 20
expected delta: 20
view values: [[5.0, 7.0], [9.0, 11.0]]
view._base.shape: (12,)
view._cdata == base._cdata? False
view.untyped_storage()._cdata == base.untyped_storage()._cdata? True
```

逐条读：

1. `base` 与 `view` 的 `storage_data_ptr` 都是 `0x111c85c0`，`storage_nbytes` 都是 48；`view.untyped_storage() is base.untyped_storage()` 为 `True`。这来自 `torch/csrc/Storage.cpp:63-67` 的 `THPStorage_Wrap`：它用 `PyObjectPreservation::get_or_init(*storage_impl, ...)` 复用同一个 `StorageImpl` 的 Python wrapper。
2. `base` 的 `storage_offset=0`，`view` 的 `storage_offset=5`。`view.data_ptr() - base.data_ptr() = 20`，等于 `5 * 4`（`itemsize=4`）。源码依据是 `TensorImpl::data_impl`（`c10/core/TensorImpl.h:1834-1852`）：非空 tensor 返回 `data + data_type_.itemsize() * storage_offset_`；`data_ptr_impl_impl`（`:1775-1793`）则在 typed pointer 上加上 `storage_offset_`。
3. `view` 的 `stride=(4, 2)`，不是 contiguous；`storage_offset` 与 stride 都是**元素单位**，不是字节单位。`c10/core/TensorImpl.h:787-788` 的警告直接说明这一点。
4. `view._cdata != base._cdata`，说明它有独立的 `TensorImpl`；`_cdata` 的 Python getter 在 `torch/csrc/autograd/python_variable.cpp:2767-2775` 返回 `TensorImpl*`。因此 view 可以有自己的 shape/stride/offset、dispatch keys 与 autograd 关系，但共享 storage。
5. `view._base.shape` 是 `(12,)`，不是 `(3, 4)`。因为 `reshape` 本身也返回 view，`base._base` 与 `view._base` 指向最初的 1-D `arange(12)`；不要把 `_base` 误认为“上一层 Python 变量 `base`”。

这里也能看出为什么 `untyped_storage()._cdata` 相等而 `data_ptr` 相差 20：`torch/csrc/Storage.cpp:426-430` 的 `THPStorage_get_cdata` 返回 `StorageImpl*`，它标识的是共享的 storage；而 `TensorImpl::data_impl` 会把每个 view 自己的 `storage_offset_` 乘上 itemsize 加到基址上。

### 7.3.5 Python 桥：`THPVariable` 与 wrapper 复用

Python 看到的 tensor 对象不是裸 `TensorImpl`。`torch/csrc/autograd/python_variable.h:17-28` 定义了：

```cpp
struct THPVariable {
  PyObject_HEAD
  at::Tensor cdata;
  PyObject* backward_hooks = nullptr;
  PyObject* post_accumulate_grad_hooks = nullptr;
};
```

`THPVariable` 的 `cdata` 是一个 `at::Tensor` handle；`THPVariable_Unpack()`（`torch/csrc/autograd/python_variable.h:74-80`）直接从 `THPVariable` 取出 `cdata`。`THPVariable_CheckExact`/`THPVariable_Check` 在 `:56-72` 区分精确类型与子类；`THPVariable_CheckTypeExact`（`:46-54`）只把 `THPVariableClass` 和 `ParameterClass` 视为精确类型，其他 Python subclass 需要走更慢的 `PyObject_IsInstance` 路径。

从 C++ `Tensor` 创建 Python 对象的统一入口是 `THPVariable_WrapWithType`（`torch/csrc/autograd/python_variable.cpp:403-436`）：

1. 未定义的 tensor 直接返回 `None`（`:406-408`）；
2. 取 `TensorImpl*`（`:410`），以它为 key 调用 `PyObjectPreservation::get_or_init`（`:411`）；
3. 如果 `pyobj_slot_` 已有 wrapper，直接增加引用并返回；否则在 lambda 中选择类型（默认 `THPVariableClass`，`desired_type` 优先，XLA 设备可查 `device_to_py_class_`），调用 `type->tp_alloc(type, 0)`（`:421`）；
4. 在已分配内存的 `THPVariable::cdata` 上 placement new 一个 `Tensor`（`:428-429`）；
5. 如果传入了 `desired_type`，用 `check_tensor_subclass`（`:433-435`，定义在 `:390-399`）验证已有 wrapper 的类型关系。

`PyObjectPreservation` 在 `torch/csrc/utils/pyobject_preservation.h:42-97` 实现跨线程的 get-or-create 逻辑：先用 `slot->load_pyobj()` 读取缓存；没有缓存时调用 factory 创建；如果 `TensorImpl` 当前只有唯一引用，走无 CAS 的 fast path（`:55-64`）；否则用 `compare_exchange_strong` 竞争 slot（`:68-73`），输掉竞争的一方销毁自己的 wrapper，返回胜者的 wrapper。`c10/core/impl/PyObjectSlot.h:16-68` 里 `pyobj_` 是原子 `PyObject*`，`PyObjectPreservation` 通过 friend 关系维护它的引用计数与 `kHasPyObject` 状态。

`Storage` 的 Python 包装也走同一机制：`torch/csrc/Storage.cpp:63-67` 的 `THPStorage_Wrap` 以 `StorageImpl*` 为 key 调用 `PyObjectPreservation::get_or_init`。因此 `view.untyped_storage() is base.untyped_storage()` 为 `True`，不只是 Python 层巧合，而是 `StorageImpl` 上 `PyObjectSlot` 的缓存结果。`THPVariable_traverse`（`torch/csrc/autograd/python_variable.cpp:3878-3916`）则处理 Python GC 需要看到的 `backward_hooks`、`post_accumulate_grad_hooks` 与 autograd `grad_fn` 边；修改 wrapper 所有权或缓存逻辑时，这个函数和 `PyObjectSlot` 必须一起审查。

### 7.3.6 `_C.TensorBase`、`_C._TensorBase` 与 MRO

源码里有两层“TensorBase”命名，容易混淆：

- `torch/csrc/autograd/python_variable.cpp:3714-3716` 定义 `THPVariableType`，其 `tp_name` 是 `"torch._C.TensorBase"`；它的 metaclass 是 `THPVariableMetaType`（`tp_name` 为 `"torch._C._TensorMeta"`，见 `:3668-3670`）。
- `THPVariable_initModule` 在 `:4006-4012` 把这个 type 注册到 `_C`，同时以 `"_TensorBase"` 名字再 `PyModule_AddObject` 一次。因此 `_C.TensorBase` 与 `_C._TensorBase` 是同一个 C 类型的不同导出名。
- `torch/_tensor.py:102` 定义 `class Tensor(torch._C.TensorBase)`，Python 层真正的 `torch.Tensor` 是它的子类；`torch/nn/parameter.py:30` 的 `Parameter` 又继承 `torch.Tensor`。
- `torch/__init__.py:1514-1516` 在模块加载时删除 `torch` 命名空间里的 `TensorBase`，源码注释指向 issue 109438 / PR 109940；所以运行时 `hasattr(torch, "TensorBase")` 为 `False`，但 `torch._C.TensorBase` 仍存在。
- 类型存根 `torch/_C/__init__.pyi.in:2050` 声明 `class TensorBase`，`:2091` 声明 `_TensorBase = TensorBase`。

真实探针输出：

```text
torch: 2.16.0+cpu 3136e671b6655d0fc6b0ac390914ce030fdb473c
torch.TensorBase? False
torch._TensorBase? False
torch._C.TensorBase? True
torch._C._TensorBase? True
_TensorBase is TensorBase: True
MRO: ['torch.Tensor', 'torch._C.TensorBase', 'builtins.object']
type(x): <class 'torch.Tensor'>
isinstance(x, torch._C._TensorBase): True
issubclass(torch.Tensor, torch._C._TensorBase): True
Parameter MRO: ['torch.nn.parameter.Parameter', 'torch.Tensor', 'torch._C.TensorBase', 'builtins.object']
direct subclass error: RuntimeError Cannot subclass _TensorBase directly
```

为什么不能直接继承 `_TensorBase`？`THPVariableMetaType_init` 在 `torch/csrc/autograd/python_variable.cpp:3928-3940` 遍历新类的 MRO，要求其中必须出现 `THPVariableClass`；否则设置 `RuntimeError("Cannot subclass _TensorBase directly")`。`THPVariable_pynew` 在 `:3759-3766` 同时禁止直接构造 `TensorBase`，错误信息是 `"Cannot directly construct TensorBase; subclass it and then construct that"`。这条 guard 保护的是 `torch.Tensor` 层提供的方法、`__torch_function__` 与 subclass 元类协议；绕过 `torch.Tensor` 直接继承 C 类型会失去这些 Python 侧约定。

### 7.3.7 三种 subclass 入口与两种协议

`torch.Tensor` 上有三个容易混淆的入口，实际绑定在 `torch/csrc/autograd/python_variable.cpp:3598-3610` 的 `extra_methods`：

| 入口 | C++ 实现 | 新 `TensorImpl`？ | storage 行为 | 典型用途 |
|---|---|---|---|---|
| `as_subclass(cls)` | `THPVariable_as_subclass`，`torch/csrc/autograd/python_variable.cpp:598-620` | 是，调用 `self.alias()`（`:615`） | 共享原 storage，`data_ptr` 相同 | 把已有 tensor 转成一个 Python subclass 视图 |
| `_make_subclass(cls, data, ...)` | `THPVariable_make_subclass`，`:623-672` | 是，先 `data.detach()`（`:639-640`） | 通常共享 detached tensor 的 storage | 创建带自定义 sizes/strides/device/layout 策略的 subclass |
| `_make_wrapper_subclass(cls, size, ...)` | `THPVariable_make_wrapper_subclass`，`:733-824` | 是，调用 `make_tensor_for_subclass_helper`（`:677-731`） | 构造 `DataPtr{nullptr, device}` 与 Meta allocator 的 storage，仅用于追踪 alias | 不持有真实数据、用 `__torch_dispatch__` 实现语义的 wrapper（如 dist/嵌套/布局抽象） |

先看 `as_subclass`。它先校验 `cls` 是 tensor subtype（`:610`），用 `StashTorchDispatchStackGuard` 与 `DisablePythonDispatcher` 暂关 dispatch mode（`:611-614`），再调用 `THPVariable_WrapWithType(self.alias(), (PyTypeObject*)cls)`（`:615`）。如果 subclass 自定义了 `__torch_dispatch__`，`check_has_torch_dispatch(obj)` 为真，就把新 `TensorImpl` 的 Python dispatch 位加上（`:616-618`）。`alias()` 是 view 语义，所以 `_cdata` 变了、storage 没变、`data_ptr` 不变；下面的真实输出会验证这一点。

再看 `_make_subclass`。它解析 `cls` 与 `data` 后调用 `data.detach()`（`:639-640`），允许 subclass 通过可选参数覆盖 sizes/strides policy、device、layout，并在必要时改写 backend component keys（`:652-665`）；最后 wrap 成目标类型并按需 `set_python_dispatch(true)`（`:667-670`）。

最后看 `_make_wrapper_subclass`。它要求 `cls` 是 `torch.Tensor` 子类（`:768`），并强制要求 `__torch_dispatch__` 非空且不是 disabled 实现（`:777-782`），否则抛出 `"<Name> must define __torch_dispatch__"`。源码注释（`:770-775`）说明原因：wrapper 的 data pointer 是空的，如果没有 `__torch_dispatch__` 拦住调用，默认会继续落到 CPU/CUDA kernel 并访问 null pointer，直接 segfault。它调用 `make_tensor_for_subclass_helper`（`:798-804`），后者构造的 storage 使用 `DataPtr{nullptr, options.device()}` 与 `c10::GetAllocator(c10::kMeta)`（`:703-710`），注释明确说这些 storage 只用于 tracing 时追踪 subclass 的 aliasing，真实 data pointer 无效。随后设置 `set_python_dispatch(true)`（`:806`）、自定义 device/layout 策略（`:816-821`）并 wrap 目标类型（`:823`）。

两种协议的分工则是：

- **`__torch_function__`**：Python API/函数层拦截。`torch/_tensor.py:1556-1582` 的默认实现用 `_C.DisableTorchFunctionSubclass()` 关掉 subclass 递归，再通过 `_convert(ret, cls)` 把结果转回 subclass；它拦截的是 `torch.mul` 这类 Python callable。
- **`__torch_dispatch__`**：ATen operator 层拦截。它通过 `TensorImpl::set_python_dispatch(true)` 把 `Python`/`PythonTLSSnapshot` keys 加进 `key_set_`（`c10/core/TensorImpl.h:2127-2137`，`python_ks` 定义在 `c10/core/DispatchKeySet.h:694-697`），随后由 Ch 06 的 `PythonFallbackKernel` 进入 Python。
- `torch.Tensor` 自身把 `__torch_dispatch__` 设置为 `_C._disabled_torch_dispatch_impl`（`torch/_tensor.py:1584`）。`THPVariableMetaType_init` 在 `torch/csrc/autograd/python_variable.cpp:3943-3969` 检测到 subclass 自定义了 `__torch_dispatch__` 时，如果它仍在使用默认 `__torch_function__`，就把后者的默认实现禁用，避免同一操作在两层都触发默认逻辑。

### 7.3.8 真实 subclass 探针

下面的探针验证三个事实：wrapper subclass 能通过 `__torch_dispatch__` 拦到 `aten.add.Tensor`；缺少 `__torch_dispatch__` 在构造期就被拦住；`__torch_function__` 是另一层协议。

```python
import torch

def unwrap(x):
    return x.elem if isinstance(x, WrapperTensor) else x

class WrapperTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, elem):
        return torch.Tensor._make_wrapper_subclass(
            cls, elem.shape, strides=elem.stride(), storage_offset=elem.storage_offset(),
            dtype=elem.dtype, device=elem.device)
    def __init__(self, elem):
        self.elem = elem
    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        print('  __torch_dispatch__', func, [t.__name__ for t in types])
        if func is torch.ops.aten.add.Tensor:
            a, b = args[:2]
            return torch.add(unwrap(a), unwrap(b), **kwargs)
        return NotImplemented

x = torch.tensor([5., 7.])
w = WrapperTensor(x)
print('wrapper subclass test:')
y = w + 6.
print('  result:', y, 'type:', type(y).__name__)

print('missing __torch_dispatch__ guard:')
try:
    class Bad(torch.Tensor):
        @staticmethod
        def __new__(cls, elem):
            return torch.Tensor._make_wrapper_subclass(cls, elem.shape)
    Bad(x)
except Exception as e:
    print(' ', type(e).__name__ + ':', e)

class FunctionTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, elem):
        return torch.Tensor._make_subclass(cls, elem, False)
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.mul:
            print('  __torch_function__', func.__name__, [t.__name__ for t in types])
            a, b = args
            return torch.mul(a.as_subclass(torch.Tensor), b, **kwargs)
        return super().__torch_function__(func, types, args, kwargs)

print('__torch_function__ test:')
f = FunctionTensor(torch.tensor([3., 4.]))
r = torch.mul(f, 2.)
print('  result:', r, 'type:', type(r).__name__)

class Sub(torch.Tensor):
    pass
s = x.as_subclass(Sub)
print('as_subclass:')
print('  type:', type(s).__name__, 'same _cdata?', s._cdata == x._cdata,
      'same untyped_storage()?', s.untyped_storage() is x.untyped_storage(),
      'data_ptr delta:', s.data_ptr() - x.data_ptr())
```

真实输出：

```text
wrapper subclass test:
  __torch_dispatch__ aten.add.Tensor ['WrapperTensor']
  result: tensor([11., 13.]) type: Tensor
missing __torch_dispatch__ guard:
  TypeError: Bad must define __torch_dispatch__
__torch_function__ test:
  __torch_function__ mul ['FunctionTensor']
  result: tensor([6., 8.]) type: Tensor
as_subclass:
  type: Sub same _cdata? False same untyped_storage()? True data_ptr delta: 0
```

`WrapperTensor` 的 `__torch_dispatch__` 收到的 `types` 是 `['WrapperTensor']`；它 unwrap 后调用普通 `torch.add`，返回的是普通 `Tensor`。`FunctionTensor` 的 `__torch_function__` 收到的是 `mul` 与 `['FunctionTensor']`，说明它拦截的是 Python callable 层；`as_subclass` 则给出“新 `TensorImpl`、旧 storage、相同 `data_ptr`”的组合，与源码 `self.alias()` 的路径一致。

## 7.4 源码落点

| 主题 | 源码位置 | 读什么 |
|---|---|---|
| `TensorImpl` 定义与字段 | `c10/core/TensorImpl.h:550`、`:2986`、`:3017`、`:3019`、`:3021`、`:3023`、`:3028`、`:3032`、`:3143` | `TensorImpl` 持有 storage、version counter、`PyObjectSlot`、sizes/strides、offset、dtype、dispatch key set |
| metadata 访问器 | `c10/core/TensorImpl.h:630-632`、`:655-660`、`:734-739`、`:789-795`、`:823-828`、`:896-902` | `key_set()`、`sizes()`、`numel()`、元素级 `storage_offset()`、`strides()`、`is_contiguous()` |
| storage 访问与数据指针 | `c10/core/TensorImpl.h:1089-1127`、`:1775-1793`、`:1808-1811`、`:1823-1826`、`:1834-1852` | `has_storage()`/`storage()` 的安全检查；typed 与 byte 两套 pointer 计算 |
| `Storage` / `StorageImpl` | `c10/core/Storage.h:42-46`、`:121-123`、`:130-132`、`:175-177`；`c10/core/StorageImpl.h:39-62`、`:66-83`、`:130-134`、`:159-167`、`:169-183`、`:433` | storage 的唯一 data pointer 不变量、构造、nbytes、DataPtr 字段 |
| `TensorBase` handle | `aten/src/ATen/core/TensorBase.h:93`、`:109-113`、`:128-133`、`:590-604`；`aten/src/ATen/templates/TensorBody.h:75-92` | intrusive_ptr 语义、`dim()`/`storage_offset()`、`data_ptr()` 转发 |
| Python 对象布局 | `torch/csrc/autograd/python_variable.h:17-28`、`:46-72`、`:74-80` | `THPVariable` 的 `PyObject_HEAD`、`cdata`、hooks；类型检查与 unpack |
| wrapper 创建与复用 | `torch/csrc/autograd/python_variable.cpp:403-436`；`torch/csrc/utils/pyobject_preservation.h:42-97`；`c10/core/impl/PyObjectSlot.h:16-68` | `THPVariable_WrapWithType`、`PyObjectPreservation::get_or_init` 的缓存/竞争/引用计数 |
| `_cdata` 与 storage 包装 | `torch/csrc/autograd/python_variable.cpp:2767-2775`；`torch/csrc/Storage.cpp:63-67`、`:426-430` | `TensorImpl*` 与 `StorageImpl*` 如何暴露给 Python；storage wrapper 复用 |
| 类型导出与继承限制 | `torch/csrc/autograd/python_variable.cpp:3714-3716`、`:3759-3780`、`:3928-3969`、`:4006-4012`；`torch/_tensor.py:102`、`:1556-1584`；`torch/__init__.py:1514-1516` | `torch._C.TensorBase`/`_TensorBase`、MRO、禁止直接继承与构造 |
| subclass 入口 | `torch/csrc/autograd/python_variable.cpp:598-620`、`:623-672`、`:677-731`、`:733-824` | `as_subclass`、`_make_subclass`、`_make_wrapper_subclass` 与安全 guard |

## 7.5 可跑实验

### 实验 A：对象布局与 view/storage 关系

上文 7.3.4 的脚本已在本机运行，真实输出见上。建议额外观察两件事：把 `view` 改成 `view + 0`（普通计算会得到新 tensor，通常有新 storage），再检查 `data_ptr` 与 `untyped_storage()` 是否仍相同；把 `base[1:3]` 与 `view` 对比，验证 stride、offset、contiguity 的变化。验收标准：你能用 `_cdata`、`untyped_storage()._cdata`、`storage_offset()`、`stride()` 与 `data_ptr()` 解释每个张量的身份。

### 实验 B：MRO 与 `_C._TensorBase`

上文 7.3.6 的 MRO 探针已在本机运行。再补一个最小测试：

```bash
.scratch/pytorch-env/bin/python - <<'PY'
import torch
print('has torch.TensorBase:', hasattr(torch, 'TensorBase'))
print('has torch._C.TensorBase:', hasattr(torch._C, 'TensorBase'))
print('has torch._C._TensorBase:', hasattr(torch._C, '_TensorBase'))
print('same C type:', torch._C.TensorBase is torch._C._TensorBase)
print('Tensor MRO:', [c.__name__ for c in torch.Tensor.__mro__])
PY
```

验收：输出中 `torch.TensorBase` 为 `False`，`torch._C.TensorBase`/`_TensorBase` 为 `True`，`same C type` 为 `True`。这个实验把 `torch/__init__.py:1514-1516` 的删除行为与 `torch/csrc/autograd/python_variable.cpp:4006-4012` 的重复导出对应起来。

### 实验 C：三种 subclass 入口

运行 7.3.8 的探针，并补充两个检查：

1. 比较 `s = x.as_subclass(Sub)` 与 `f = FunctionTensor(torch.tensor([3., 4.]))` 的 `_cdata`、`untyped_storage()._cdata`、`data_ptr()`；确认 `as_subclass` 产生新 `TensorImpl`、共享 storage，`_make_subclass` 走 `detach()` 后也有独立 `TensorImpl`。
2. 给 `Bad` 加上 `__torch_dispatch__` 后再次 `_make_wrapper_subclass`，观察它不再抛 `TypeError`；再故意在 `WrapperTensor.__torch_dispatch__` 中对 `aten.add.Tensor` 直接调用底层 CPU 计算而不 unwrap，说明为什么 wrapper 必须显式处理 null data pointer 的语义。

验收：你能区分“Python 类型改变”“`TensorImpl` 改变”“`StorageImpl` 改变”三件事，并知道 `_make_wrapper_subclass` 的 storage 主要是 aliasing 记账而非可读 buffer。

### 实验 D：验证 `PyObjectPreservation` 的缓存效果

```bash
.scratch/pytorch-env/bin/python - <<'PY'
import torch
t = torch.arange(4)
print('storage wrapper reused:', t.untyped_storage() is t.untyped_storage())
v = t[1:]
print('view shares storage wrapper:', v.untyped_storage() is t.untyped_storage())
print('view TensorImpl differs:', v._cdata != t._cdata)
PY
```

验收：前两行应为 `True`，第三行为 `True`。这与 `PyObjectSlot` + `PyObjectPreservation::get_or_init` 的缓存设计一致；如果某次运行出现 wrapper 不同，优先检查是否跨越了不同 `StorageImpl`/`TensorImpl`，而不是直接怀疑 Python identity 语义。

## 7.6 Review / 贡献视角

这个主题上的补丁通常落在四个层，reviewer 会先要求你说清楚改的是哪一层：

1. **Python 绑定层**（`python_variable.cpp`、`python_variable.h`、`_tensor.py`）：新增/调整方法签名、类型检查、`__torch_function__`/`__torch_dispatch__` 行为。Reviewer 会问：是否影响 subclass？是否复用 `THPVariable_WrapWithType`？是否需要 `DisablePythonDispatcher`/dispatch mode guard？C++ 与 Python stub（`torch/_C/__init__.pyi.in`）是否同步？
2. **`TensorImpl` metadata 层**（`TensorImpl.h`）：新增字段、改变 sizes/strides/offset/data_ptr 语义。Reviewer 会检查 `TensorImpl size constraints`（`c10/core/TensorImpl.h:3173-3190` 提到 160 bytes/20 words 的参考值）与 ABI/内存占用，检查 shallow-copy/view 路径是否同步，检查 `has_storage()`、symbolic sizes/strides 与 subclass override 是否覆盖。
3. **Storage 层**（`StorageImpl.h`/`Storage.h`）：改 data pointer 所有权、allocator、COW 或释放路径。Reviewer 会检查 `c10/core/StorageImpl.h:39-61` 的唯一 data pointer 不变量是否被破坏，检查 deepcopy/version counter/alias 的连锁反应。
4. **subclass 协议层**：`_make_subclass`/`_make_wrapper_subclass`/`as_subclass` 与 `__torch_dispatch__` 的边界。Reviewer 会问：wrapper 没有真实 data pointer 时如何防止误入 CPU kernel？是否保留 `check_tensor_subclass` 类型检查？是否会影响 `_C._TensorBase` 的 MRO guard？

好的回归测试应同时断言对象身份与数值行为：例如 view 测试同时检查 `untyped_storage()._cdata` 相等、`tensor._cdata` 不等、`storage_offset` 与 `data_ptr` 的字节差；subclass 测试同时检查 `__torch_dispatch__` 被调用、结果类型、缺少协议时的异常信息。不要只断言 `torch.equal`，那会漏掉 alias/storage 语义错误。

## 7.7 踩雷集锦

1. **错误直觉：C++ `Tensor` 拥有数据，复制它会复制 buffer。** 正确认识：`Tensor`/`TensorBase` 是持有 `intrusive_ptr<TensorImpl>` 的轻量 handle（`aten/src/ATen/templates/TensorBody.h:75-92`、`aten/src/ATen/core/TensorBase.h:109-113`）；复制 handle 只增加引用计数，数据与 metadata 仍在 `TensorImpl`/`StorageImpl` 中。
2. **错误直觉：`storage_offset()` 是字节偏移。** 正确认识：`c10/core/TensorImpl.h:787-788` 明确说不是 bytes；在上述探针中 `storage_offset=5`、`itemsize=4`，`data_ptr` 相差 20 字节。`data_impl` 在 `c10/core/TensorImpl.h:1851` 做 `itemsize * storage_offset_` 的乘法。
3. **错误直觉：`tensor.untyped_storage().data_ptr()` 永远等于 `tensor.data_ptr()`。** 正确认识：storage 的 `data_ptr()` 是 buffer 基址，tensor 的 `data_ptr()` 还包含自己的 `storage_offset_`；只有 offset 为 0 时两者相等。
4. **错误直觉：`view` 与 base 共享同一个 `TensorImpl`。** 正确认识：view 有独立 `TensorImpl`（所以 `_cdata` 不同、shape/stride/offset 可不同），共享的是 `StorageImpl`（所以 `untyped_storage()._cdata` 相同）。`c10/core/StorageImpl.h:39-61` 讨论的是同一 storage 内 data pointer 的唯一所有权。
5. **错误直觉：`as_subclass` 只是改 Python 对象的 `__class__`，复用同一个 `TensorImpl`。** 正确认识：`THPVariable_as_subclass` 调用 `self.alias()`（`torch/csrc/autograd/python_variable.cpp:615`）再 wrap，探针显示 `_cdata` 不同、storage 相同、`data_ptr` 相同。
6. **错误直觉：`_make_wrapper_subclass` 会分配一块真实 buffer。** 正确认识：`make_tensor_for_subclass_helper` 用 `DataPtr{nullptr, device}` 与 Meta allocator 构造仅用于 aliasing 追踪的 storage（`torch/csrc/autograd/python_variable.cpp:703-710`）；因此 `_make_wrapper_subclass` 强制要求 `__torch_dispatch__`（`:770-782`），否则默认 kernel 可能访问 null pointer。
7. **错误直觉：`__torch_function__` 与 `__torch_dispatch__` 可以互换。** 正确认识：前者在 Python callable 层拦截（`torch.mul`），后者在 ATen operator 层拦截（`aten.add.Tensor`）；`set_python_dispatch` 修改 `key_set_`（`c10/core/TensorImpl.h:2127-2137`），而 `__torch_function__` 不依赖 `Python` dispatch key。
8. **错误直觉：可以直接继承或构造 `_C._TensorBase`。** 正确认识：metaclass 的 `THPVariableMetaType_init` 要求 MRO 中出现 `THPVariableClass`（`torch/csrc/autograd/python_variable.cpp:3928-3940`），`THPVariable_pynew` 禁止直接构造 `TensorBase`（`:3759-3766`）；正常入口是 `torch.Tensor` 或其 Python 子类。

## 7.8 进阶层

第一层是 **version counter 与 shallow copy**。`c10/core/TensorImpl.h:3017` 把 `version_counter_` 放在 `TensorImpl` 内，`:1129-1131` 提供 `unique_version()`。view 是否共享 version counter、`detach()` 是否断开 version、in-place 修改如何触发 autograd 检查，都与 `TensorImpl` 的 shallow-copy 逻辑有关；`c10/core/TensorImpl.h:2139` 附近的 `NOTE [ TensorImpl Shallow-Copying ]` 是入口。读的时候要记住：storage 共享不等于 version 状态必然共享，二者在 view/inplace/detach 的组合下有不同的设计。

第二层是 **Python wrapper 的跨线程与 GC**。`PyObjectPreservation::get_or_init`（`torch/csrc/utils/pyobject_preservation.h:42-97`）在 slow path 用 CAS 处理两个线程同时为同一 `TensorImpl` 创建 wrapper 的竞争；`c10/core/impl/PyObjectSlot.h:68` 的原子指针与 `kHasPyObject` 状态保证引用计数不丢。`THPVariable_traverse`（`torch/csrc/autograd/python_variable.cpp:3878-3916`）则只遍历当前 Python 对象独占的 `grad_fn`/hook 引用，注释中有历史 bug 链接。修改这块逻辑需要同时考虑 GIL、free-threaded Python、GC 遍历与析构顺序。

第三层是 **subclass 与 dispatcher 的交叉**。自定义 `__torch_dispatch__` 在构造时触发 `set_python_dispatch(true)`，把 `python_ks` 加入 `key_set_`；Ch 06 的 `PythonFallbackKernel.cpp` 再把这些 key 路由到 Python。`as_subclass`/`_make_subclass`/`_make_wrapper_subclass` 对 `set_python_dispatch` 的处理并不完全相同（有的按是否自定义 dispatch 条件设置，有的直接设置），这正是 subclass 行为差异的来源。继续阅读 `aten/src/ATen/core/PythonFallbackKernel.cpp:52-209`、`DispatchKeySet.cpp`/`DispatchKeySet.h` 与 `torch/utils/_python_dispatch.py`，可以把 Ch 06 与本章连接成完整调用链。

第四层是 **对象大小与 ABI**。`c10/core/TensorImpl.h:3173-3190` 明确把 `TensorImpl` 的 64-bit word 数量与内存占用联系起来；在 400M live tensor 的训练场景中，每个 word 都可能变成数 GB。给 `TensorImpl` 添加字段不只是 C++ 源码问题，还会影响 `C10_TensorImpl_Size_Check_Dummy_Class`、Python 扩展 ABI 与部署内存预算，review 时必须说明收益与替代方案。

## 动手练习

1. **画出你机器上的 view 对象图。** 对 `base = torch.arange(12, dtype=torch.float32).reshape(3, 4)` 与 `v = base[1:3, 1:4:2]`，打印 `_cdata`、`untyped_storage()._cdata`、`data_ptr`、`storage_offset`、`stride`、`is_contiguous`。再用 `v = v.transpose(0, 1)` 观察 metadata 变化，确认 storage 是否仍相同。验收：你能解释每个字段变化对应 `TensorImpl` 的哪个字段。
2. **验证 `as_subclass` 与 `_make_subclass` 的差异。** 写两个最小 subclass：一个用 `as_subclass`，一个用 `_make_subclass`，分别检查 `_cdata`、`untyped_storage()`、`data_ptr()` 与 `requires_grad`；再阅读 `torch/csrc/autograd/python_variable.cpp:598-672`，指出 `detach()` 与 `alias()` 的行为差别。验收：你能说出哪个路径会保留原 tensor 的 storage、哪个会创建新的 TensorImpl。
3. **实现一个能处理标量参数的 wrapper subclass。** 扩展 7.3.8 的 `WrapperTensor`，使其同时支持 `aten.add.Tensor`、`aten.mul.Tensor` 与 `aten.relu.default`，并在 `__torch_dispatch__` 中递归 unwrap 任意嵌套的 tensor 参数。验收：`w + 6.`、`w * w`、`torch.relu(w)` 均正确返回普通 tensor，且每次 dispatch 的 `func` 都打印出来。
4. **为 wrapper 的 null data pointer 写失败测试。** 构造一个没有 `__torch_dispatch__` 的 `Bad` subclass，确认 `_make_wrapper_subclass` 抛出 `TypeError`；再阅读 `torch/csrc/autograd/python_variable.cpp:770-782`，把“为什么不能直接执行 CPU kernel”写成 3 行注释。验收：测试在没有 guard 的旧路径上会触发异常或崩溃，而不是静默返回错误结果。
5. **写一个 storage identity 回归测试。** 对 `t = torch.arange(8); v = t[2:6]` 断言 `v._cdata != t._cdata`、`v.untyped_storage() is t.untyped_storage()`、`v.data_ptr() - t.data_ptr() == 2 * t.element_size()`、`v.storage_offset() == 2`。验收：测试在旧实现若错误地 copy storage 或错误地复用 TensorImpl 时会失败。

## 本章重点整理

- `Tensor`/`TensorBase` 是持 `intrusive_ptr<TensorImpl>` 的 handle；复制 handle 只增加引用计数，不复制 metadata 或数据（`aten/src/ATen/templates/TensorBody.h:75-92`、`aten/src/ATen/core/TensorBase.h:109-113`）。
- `TensorImpl` 持有 sizes/strides、`storage_offset_`、`numel_`、`data_type_`、`key_set_`、version counter、`pyobj_slot_` 与 `Storage` handle（`c10/core/TensorImpl.h:2986-3143`）；`storage_offset()` 的单位是元素。
- `Storage` 通过 `intrusive_ptr<StorageImpl>` 共享底层 buffer；`c10/core/StorageImpl.h:39-61` 要求一个 storage 唯一拥有一个 data pointer，deepcopy 与 version counting 依赖该不变量。
- Python 侧由 `THPVariable` 持有 `at::Tensor cdata`；`THPVariable_WrapWithType` 通过 `PyObjectPreservation::get_or_init` 复用/竞争 `TensorImpl::pyobj_slot_` 中的 wrapper（`torch/csrc/autograd/python_variable.cpp:403-436`、`torch/csrc/utils/pyobject_preservation.h:42-97`）。
- view 共享 storage 但拥有独立 `TensorImpl`；实测 `_cdata` 不同、`untyped_storage()._cdata` 相同、`data_ptr` 相差 `storage_offset * itemsize`。
- `torch._C.TensorBase` 与 `torch._C._TensorBase` 是同一个 C 类型的不同导出名；`torch.Tensor` 继承 `torch._C.TensorBase`，`torch` 顶层 `TensorBase` 被删除；直接继承 `_TensorBase` 会被 metaclass 拒绝（`torch/csrc/autograd/python_variable.cpp:3928-3940`）。
- `as_subclass` 走 `self.alias()`，`_make_subclass` 走 `data.detach()`，`_make_wrapper_subclass` 用 null `DataPtr`/Meta allocator 并强制 `__torch_dispatch__`。
- `__torch_function__` 拦截 Python callable，`__torch_dispatch__` 拦截 ATen op；后者通过 `set_python_dispatch(true)` 添加 `python_ks`（`c10/core/TensorImpl.h:2127-2137`、`c10/core/DispatchKeySet.h:694-697`）。
- 本机不能完整重编 PyTorch/C++；Python 对象布局、MRO、subclass 与 storage wrapper 探针已实测，C++ 调试栈与编译期对象布局结论需标 `guided`。

## 自我检核

- [ ] 我能画出 `THPVariable → at::Tensor → TensorImpl → Storage → StorageImpl` 的对象图，并指出哪一层持有引用计数。
- [ ] 我能解释为什么 view 的 `_cdata` 不同、`untyped_storage()._cdata` 相同，以及 `data_ptr` 为什么相差 `storage_offset * itemsize`。
- [ ] 我能说明 `c10/core/StorageImpl.h:39-61` 的唯一 data pointer 不变量对 deepcopy 与 version counter 的影响。
- [ ] 我能解释 `THPVariable_WrapWithType` 如何复用 `PyObjectSlot`，以及 `PyObjectPreservation::get_or_init` 的 fast path/slow path。
- [ ] 我能说出 `torch._C.TensorBase`、`torch._C._TensorBase`、`torch.Tensor` 与 `Parameter` 的 MRO 关系，并解释为何禁止直接继承 `_TensorBase`。
- [ ] 我能区分 `as_subclass`、`_make_subclass`、`_make_wrapper_subclass` 对 `TensorImpl` 与 storage 的不同处理。
- [ ] 我能解释 `__torch_function__` 与 `__torch_dispatch__` 的层次差异，以及 wrapper 为什么必须定义 `__torch_dispatch__`。
- [ ] 我知道 C++ 调试栈/编译期验证在本机不可运行，不会把源码阅读结论伪装成实测结果。

## 延伸阅读

1. **`/data/pytorch/c10/core/TensorImpl.h`**：先读 `:550` 的类定义与 `:2986-3143` 的字段区，再读 `:1775-1793`、`:1808-1852` 的 pointer 计算，最后读 `:2139` 的 shallow-copy 注释与 `:3173-3190` 的 size constraints。重点理解“metadata 在 TensorImpl，payload 在 StorageImpl”。
2. **`/data/pytorch/c10/core/StorageImpl.h`**：从 `:39-61` 的不变量说明读到 `:62` 的类定义、`:66-83` 的构造器与 `:159-183` 的 data pointer 访问。把这段注释与 Python deepcopy、version counter 的实际行为对照，能理解为什么“两个 Storage 指向同一 data pointer”是危险状态。
3. **`/data/pytorch/torch/csrc/autograd/python_variable.cpp` 与 `python_variable.h`**：先读 `torch/csrc/autograd/python_variable.h:17-28` 的 `THPVariable` 布局与 `:46-80` 的类型检查，再读 `torch/csrc/autograd/python_variable.cpp:403-436`、`:598-824` 的 wrapper 与 subclass 路径，最后读 `:3928-3969` 的 metaclass guard。重点是 Python 对象复用与 subclass 安全边界。
4. **`/data/pytorch/torch/csrc/utils/pyobject_preservation.h` 与 `c10/core/impl/PyObjectSlot.h`**：读 `get_or_init` 的 fast path、CAS 竞争和引用计数处理，再对照 `PyObjectSlot` 的原子 `pyobj_` 与 `PyObjectPreservation` friend 关系。它解释了一个 `TensorImpl` 如何安全地缓存自己的 Python wrapper。
5. **`/data/pytorch/torch/_tensor.py` 与 `/data/pytorch/torch/_C/__init__.pyi.in`**：看 `Tensor` 的 `__torch_function__`（`:1556-1582`）、`__torch_dispatch__` 默认值（`:1584`）与类型存根中的 `TensorBase`/`_TensorBase`（`:2050`、`:2091`）。把 Python 层声明与 C++ 类型导出对照，能避免把 `_C._TensorBase`、`_C.TensorBase` 与 `torch.Tensor` 混为一谈。

→ [Ch 08 算子注册与自定义算子：`torch.library`、schema、autograd/meta/fake 注册、C++ `TORCH_LIBRARY` 与 ABI 边界](./08-operator-registration-and-custom-ops.md)
