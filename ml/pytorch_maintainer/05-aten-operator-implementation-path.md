# Ch 05 — ATen 算子实现路径：structured kernel、TensorIterator 与 CPU kernel

> **目标**：沿着一条算子调用从 YAML 声明走到真实的 CPU 计算：读懂 `TORCH_META_FUNC2`/`TORCH_IMPL_FUNC`、structured wrapper、`TensorIteratorBase::build`、`DispatchStub` 与 `AT_DISPATCH_SWITCH`；以 `add.Tensor`、`add.out`、`sub.out` 为例，能判断某段实现是手写源码还是 `torchgen` 生成，能指出 `TensorIterator` 的真实落点和验证边界。
> **环境/基线**：源码树 `/data/pytorch` 为 `2.17.0a0`、HEAD `fd9446a5b80c`；运行时为 `.scratch/pytorch-env` 的 `torch 2.16.0+cpu`（wheel `3136e671b665`）。本机**不能完整重编 PyTorch/C++**，所以所有需要编译产物或 C++ 调试器的步骤明确标 `guided`；YAML/torchgen 解析、生成器运行、Python dispatch 与普通 Python 调用均已实测。
> **前置**：[Ch 04 native_functions.yaml 与 torchgen 流水线](./04-native-functions-yaml-and-torchgen.md)。

## 5.1 为什么维护者关心

算子正确性 bug 经常表现为 Python 层的一个错误值、一个 dtype/promotion 问题、一个非连续 tensor 的越界访问，或一个 backend 上“有 dispatch 条目却没有 kernel”。要定位它，维护者必须知道调用链在哪一层落地：

- **声明层**：`native_functions.yaml` 决定有哪些 functional/out/inplace schema，以及哪个后端绑定到哪个 C++ 函数。
- **生成层**：`torchgen` 决定 structured wrapper 如何创建输出、何时调用 `meta()`、何时调用 `impl()`、是否生成 CPU/CUDA ufunc kernel。
- **形状/类型层**：`TensorIterator` 负责 broadcast、dtype promotion、输出 resize、stride/存储区检查、维度合并和循环粒度。
- **kernel 层**：手写 `TORCH_IMPL_FUNC`、`DispatchStub`、`REGISTER_DISPATCH` 或生成的 `ufunc` 循环，最终读写 `data_ptr` 对应的内存。

如果跳过前三层，只盯 `BinaryOpsKernel.cpp`，很容易得出错误结论。例如，`add.out` 的 CPU 计算并不在 `BinaryOpsKernel.cpp` 里；它由 `ufunc_inner_loop` 触发 `torchgen` 生成 `UfuncCPUKernel_add.cpp`。反过来，`sub.out` 确实有手写的 `TORCH_IMPL_FUNC(sub_out)`（`aten/src/ATen/native/BinaryOps.cpp:435`），但它最终调的是 `add_stub(..., neg_alpha)`，不是名字更对称的 `sub_stub`。

本章以三条真实路径为主：

1. `add.Tensor` 通过 `structured_delegate: add.out` 生成 functional wrapper；
2. `add.out` 通过 `ufunc_inner_loop` 生成 `TORCH_IMPL_FUNC(ufunc_add_CPU)` 与 CPU `add_kernel`；
3. `sub.out` 通过显式 dispatch 落到 `aten/src/ATen/native/BinaryOps.cpp:435` 的 `sub_out`，再复用 `add_stub`。

读完后，你应该能回答：一次 `torch.add(x, y, alpha=2)` 在 Python 层看到什么 op？在 C++ 层经过哪些函数？如果结果形状错了，应该先查 `Meta`/`TensorIterator` 还是查 CPU kernel？如果要新增 dtype，应该改 YAML、生成器还是手写 kernel？

## 5.2 先建立直觉

把 `add` 的两条入口画成一条共同的 structured 管线：

```text
YAML: add.Tensor                       YAML: add.out
(schema: self, other, alpha)            (schema: self, other, alpha, out)
      | structured_delegate                    | structured: True
      v                                        v
generated wrapper_CPU_add_Tensor      generated wrapper_CPU_add_out_out
      |                                        |
      | struct structured_ufunc_add_CPU_functional
      |   继承 structured_add_Tensor : TensorIteratorBase
      +---------------------+------------------+
                            |
                op.meta(self, other, alpha)
                = TORCH_META_FUNC2(add, Tensor)
                   -> build_borrowing_binary_op(...)
                   -> TensorIteratorBase::build(...)
                      broadcast / dtype / stride / resize output
                op.impl(self, other, alpha, out)
                = TORCH_IMPL_FUNC(ufunc_add_CPU)
                   -> add_stub(device_type(), *this, alpha)
                      -> generated add_kernel
                         -> AT_DISPATCH_SWITCH(common_dtype)
                            -> cpu_kernel / cpu_kernel_vec
                               -> ufunc::add(self, other, alpha)
```

另一条对照路径是 `sub`：

```text
YAML: sub.Tensor --structured_delegate--> YAML: sub.out --dispatch CPU--> sub_out
                                                                           |
                                                    BinaryOps.cpp:435 TORCH_IMPL_FUNC(sub_out)
                                                                           |
                                                    neg_alpha = ...        |
                                                    add_stub(device_type(), *this, neg_alpha)
                                                                           |
                                                            generated CPU add_kernel
```

这两张图有两个重要结论：

- **structured delegate 是编译期 wrapper 复用，不是运行时额外 dispatch**。`add.Tensor` 和 `add.out` 共享 `op.meta` 与 `op.impl`，但各自有不同的 output 适配器（functional 创建新输出，out 使用传入缓冲区，inplace 使用 `self`）。
- **`TensorIterator` 是 meta 与 impl 的共同上下文**。`op.meta` 先把 iterator 建好（shape、dtype、stride、是否 resize 输出），`op.impl` 再把这个 iterator 交给类 CPU kernel 执行；Meta 设备上则会在分配存储前提前返回。

## 5.3 主线：从 YAML 到 structured kernel

### 5.3.1 先看 `add.Tensor` 与 `add.out` 的关系

`aten/src/ATen/native/native_functions.yaml:540-551` 的 `add.Tensor` 写了 `structured_delegate: add.out`，但没有 `structured: True`。`aten/src/ATen/native/native_functions.yaml:565-584` 的 `add.out` 写了 `structured: True` 和 `structured_inherits: TensorIteratorBase`。

解析时，`torchgen` 会把它们放进同一个 `NativeFunctionsGroup`。对树内后端，`BackendIndex.use_out_as_primary` 固定为 `True`（`torchgen/gen.py:217-227`），`BackendIndex.primary`（`torchgen/model.py:1445-1449`）会返回 `out` 变体。然后 structured 生成器根据 `out` 的 schema 生成三个 adaptor：

- functional：新建输出，把 `op.meta` 算出的 sizes/strides/options 交给 `create_out`；
- out：使用传入的 `out`，必要时 `resize_out`；
- inplace：使用 `self`，先做 `check_inplace`，再走同样的 meta/impl。

生成后的 CPU wrapper 结构（本机临时生成物 `RegisterCPU_0.cpp`，不是源文件锚点）可以简化理解为：

```cpp
struct structured_ufunc_add_CPU_functional final
    : public at::native::structured_ufunc_add_CPU {
  at::Tensor wrapper_CPU_add_Tensor(
      const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
    structured_ufunc_add_CPU_functional op;
    op.meta(self, other, alpha);              // 计算 shape/dtype/stride
    op.impl(self, other, alpha, op.outputs_[0]); // 执行 kernel
    return std::move(op.outputs_[0]);
  }
};
```

`op.meta` 定义在 `aten/src/ATen/native/BinaryOps.cpp:152-157`（通过 `TORCH_META_FUNC2` 宏定义），`op.impl` 是生成出来的 `TORCH_IMPL_FUNC(ufunc_add_CPU)`。这说明读 `BinaryOps.cpp` 时看到的 `TORCH_META_FUNC2(add, Tensor)` 并不是只给 `add.Tensor` 用；它同时是 `add.out` structured 类的 meta 方法。

### 5.3.2 `TORCH_META_FUNC2(add, Tensor)` 做了什么

`aten/src/ATen/native/BinaryOps.cpp:152-157`：

```cpp
TORCH_META_FUNC2(add, Tensor) (
  const Tensor& self, const Tensor& other, const Scalar& alpha
) {
  build_borrowing_binary_op(maybe_get_output(), self, other);
  native::alpha_check(dtype(), alpha);
}
```

宏定义在 `aten/src/ATen/TensorMeta.h:27-28`：`TORCH_META_FUNC2(name, overload)` 展开为 `void structured_##name##_##overload::meta`。因此这段代码实际定义的是 `structured_add_Tensor::meta`。

它做两件事：

1. 调用 `TensorIteratorBase::build_borrowing_binary_op(maybe_get_output(), self, other)`。`maybe_get_output()` 是 structured `MetaBase` 的虚方法（`aten/src/ATen/TensorMeta.h:65-72` 附近）：functional 返回一个空/未定义输出，out 返回传入的 `out`，inplace 返回 `self`。`build_borrowing_binary_op` 随后用 `BINARY_OP_CONFIG()` 建立 `TensorIterator`。
2. 调用 `native::alpha_check(dtype(), alpha)` 检查 `alpha` 与结果 dtype 的兼容性。这个检查发生在 kernel 之前，因此错误的 `alpha` 在进入 CPU 循环前就会抛出。

与 `add` 对比，`sub` 的 meta 多一步 `native::sub_check(self, other)`（`aten/src/ATen/native/BinaryOps.cpp:159-165`），因为 `sub` 对 Bool tensor 等组合有更严格的限制；`sub_out` 的手写 impl 还会专门处理 `neg_alpha` 的浮点 `-0` 与整数溢出问题。维护者修改 promotion/dtype 规则时，通常先改这里的 meta，而不是先改向量化循环。

### 5.3.3 `add.out` 的 ufunc 路径：CPU kernel 是生成的

`add.out` 的 YAML 字段 `ufunc_inner_loop` 由 `torchgen/model.py:928-966` 解析：

```yaml
ufunc_inner_loop:
  Generic: add (AllAndComplex, BFloat16, Half, ComplexHalf)
  ScalarOnly: add (Bool)
```

解析器会为 `UFUNC_DISPATCH_KEYS`（`CPU`、`CUDA`）注入 `BackendMetadata`，kernel 名由 `torchgen/api/ufunc.py:28-31` 的 `schema_kernel_name` 生成，结果是 `ufunc_add_CPU` / `ufunc_add_CUDA`。它还断言 `dispatch:` 中不能显式写 CPU/CUDA（`torchgen/model.py:957-961`）。

生成 CPU wrapper 的代码在 `torchgen/dest/ufunc.py:388-401` 的 `compute_ufunc_cpu`。它输出的形状是：

```cpp
TORCH_IMPL_FUNC(ufunc_add_CPU)(...) {
  add_stub(device_type(), *this, alpha);
}
```

`torchgen/gen.py:2513-2537` 把这个结果写入 `UfuncCPU_add.cpp` 与 `UfuncCPUKernel_add.cpp`。本机临时生成目录中的 `UfuncCPU_add.cpp` 真实包含：

```cpp
TORCH_IMPL_FUNC(ufunc_add_CPU)(const at::Tensor & self, const at::Tensor & other, const at::Scalar & alpha, const at::Tensor & out) {
  add_stub(device_type(), *this, alpha);
}
```

CPU 内层循环由 `torchgen/dest/ufunc.py:502` 的 `compute_ufunc_cpu_kernel` 生成。临时生成的 `UfuncCPUKernel_add.cpp` 中能看到：

```cpp
void add_kernel(TensorIteratorBase& iter, const at::Scalar & alpha) {
  AT_DISPATCH_SWITCH(iter.common_dtype(), "add_stub",
    AT_DISPATCH_CASE(at::ScalarType::Bool,
      [&]() {
        auto _s_alpha = alpha.to<scalar_t>();
        cpu_kernel(iter,
          [=](scalar_t self, scalar_t other) { return ufunc::add(self, other, _s_alpha); });
      })
    )
    AT_DISPATCH_CASE(at::ScalarType::Byte, ... cpu_kernel_vec(...) ...)
    ...
  );
}
...
REGISTER_DISPATCH(add_stub, &add_kernel)
```

这段生成 kernel 直接调用 `aten/src/ATen/native/ufunc/add.h` 中的模板：

- 标量模板 `ufunc::add` 在 `aten/src/ATen/native/ufunc/add.h:15-17`：`return self + alpha * other;`
- 向量模板 `ufunc::add` 在 `aten/src/ATen/native/ufunc/add.h:22-25`：`return vec::fmadd(other, alpha, self);`

注意 `ufunc/add.h` 的 dtype 支持写在 YAML 的 `allows` 注释里（`AllAndComplex`、`BFloat16`、`Half`、`ComplexHalf`、`Bool`），而 `AT_DISPATCH_SWITCH` 的 case 是 `torchgen` 按这些类型生成的。修改 dtype 支持时，要同时检查 YAML 的 `ufunc_inner_loop`、`ufunc/add.h` 的模板可实例化性和生成 kernel 的 dtype 覆盖。

### 5.3.4 `sub.out` 的手写路径：复用 `add_stub`

`aten/src/ATen/native/native_functions.yaml:6961-6969` 的 `sub.out` 没有 `ufunc_inner_loop`，而是在 `dispatch:` 中把 `CPU, CUDA, MPS, XPU` 指向 `sub_out`。因此 `sub_out` 必须由手写 C++ 提供。`aten/src/ATen/native/BinaryOps.cpp:435-444`：

```cpp
TORCH_IMPL_FUNC(sub_out) (
  const Tensor& self, const Tensor& other, const Scalar& alpha, const Tensor& result
) {
  // Negate in the arithmetic type, preserving -0 and avoiding integer overflow.
  const auto neg_alpha = common_dtype() == kFloat && alpha.isIntegral(false)
      ? Scalar(-alpha.to<float>())
      : -alpha;
  add_stub(device_type(), *this, neg_alpha);
  TORCH_INTERNAL_ASSERT(result.scalar_type() == output().dtype());
}
```

这里的 `TORCH_IMPL_FUNC(sub_out)` 定义的是 `structured_sub_out::impl`，宏定义在 `aten/src/ATen/TensorMeta.h:57-58`。它的关键点是：

- `sub` 不在 CPU kernel 里再写一份减法循环，而是把 `alpha` 取负后调用 `add_stub`。因此 `sub` 的 dtype/向量化行为与 `add` 共享同一套生成 kernel。
- `neg_alpha` 的类型与符号处理有语义要求：注释明确说“preserving -0 and avoiding integer overflow”。修改这段代码时，不能用“只是取个负号”来简化；`-0.0` 与整数加法/浮点转换边界会影响无穷大、NaN 或极值输入。
- `sub_stub` 虽然在 `aten/src/ATen/native/BinaryOps.h:61` 声明、在 `aten/src/ATen/native/BinaryOps.cpp:380` 定义，但当前源码树中搜索 `sub_stub` 只能找到这两处，没有 `REGISTER_DISPATCH(sub_stub, ...)`；`sub_out` 实际调用的是 `add_stub`。这是一个典型的“名字对称但路径不对称”维护陷阱。

`sub.Tensor`（`aten/src/ATen/native/native_functions.yaml:6971-6980`）通过 `structured_delegate: sub.out` 生成 functional wrapper，`sub_.Tensor`（`:6982-6988`）生成 inplace wrapper。它们不需要在运行时再 dispatch 到 `sub.out`；生成的 wrapper 直接调用 `structured_sub_out` 的 meta/impl。

### 5.3.5 `TensorIterator` 如何统一形状、dtype 与 stride

`TensorIteratorBase` 定义在 `aten/src/ATen/TensorIterator.h:246`。它继承 `impl::MetaBase`，因此 structured meta 类可以直接以它为基类。它的关键成员与入口：

- `TensorIteratorBase::build(TensorIteratorConfig&)` 声明在 `aten/src/ATen/TensorIterator.h:251`；
- `loop2d_t` 类型在 `aten/src/ATen/TensorIterator.h:263`，描述一维/二维循环回调；
- `for_each` 在 `aten/src/ATen/TensorIterator.h:444-448` 声明，CPU kernel 通过它遍历元素；
- `build_binary_op`、`build_borrowing_binary_op` 在 `aten/src/ATen/TensorIterator.h:573-579`；
- `mark_resize_outputs`、`compute_types`、`allocate_or_resize_outputs` 在 `aten/src/ATen/TensorIterator.h:625-633`；
- `TensorIteratorConfig` 的默认策略在 `aten/src/ATen/TensorIterator.h:977-982` 附近。

`aten/src/ATen/TensorIterator.cpp:960-965` 定义了 `BINARY_OP_CONFIG()`：

```cpp
#define BINARY_OP_CONFIG() \
  TensorIteratorConfig() \
    .set_check_mem_overlap(true) \
    .allow_cpu_scalars(true) \
    .promote_inputs_to_common_dtype(true) \
    .cast_common_dtype_to_outputs(true) \
    .enforce_safe_casting_to_output(true)
```

这五个配置分别对应二元算子的五个重要语义：检查输出与输入内存重叠、允许 CPU scalar tensor 参与、将输入 promotion 到共同 dtype、把共同 dtype 转换到输出、以及禁止不安全的输出 cast。`TensorIterator::build_binary_op`（`aten/src/ATen/TensorIterator.cpp:967-974`）使用 `add_owned_output`/`add_owned_const_input` 接管所有权；`build_borrowing_binary_op`（`:974-982`）使用 `add_output`/`add_const_input`，不接管所有权，适合 structured meta 中的 `maybe_get_output()` 与外部参数生命周期。两者不是可以随意互换的等价函数。

真正的 `TensorIteratorBase::build` 在 `aten/src/ATen/TensorIterator.cpp:1482-1512`，控制流如下：

```text
builder:
  populate_operands(config)             // 填充 operands_
  mark_outputs()                        // 设置 is_output / is_read_write
  compute_mem_overlaps(config)          // 检查内部重叠与输入输出重叠
  compute_shape(config)                 // broadcast 后的共同形状
  mark_resize_outputs(config)           // 标记哪些输出需要 resize
  compute_types(config)                 // 共同 dtype / device / safe cast
  if (!fast_set_up(config)):
    compute_strides(config)             // broadcast 后的 stride
    reorder_dimensions()                // 改善 coalescing 的维度顺序
    allocate_or_resize_outputs()        // 必要时分配/调整输出
    coalesce_dimensions()               // 合并可合并维度（meta 跳过）
  if (is_meta_) return                  // Meta 设备不分配/不计算 data ptr
```

三个维护者经常忽略的细节：

1. **Meta 在 `aten/src/ATen/TensorIterator.cpp:1512` 提前返回**。`is_meta_` 为真时，前面的 shape、dtype、stride 计算仍会执行，但不会 `allocate_or_resize_outputs`，也不会进入循环。这样 `Meta` kernel 可以计算输出元数据而不触碰真实内存。
2. **Meta 与 CPU kernel 共享同一个 `TensorIterator` 配置**。`add` 的 `TORCH_META_FUNC2` 与 `UfuncCPU_add.cpp` 都使用 `*this` 这个 iterator 对象；如果 meta 阶段漏了 `alpha_check` 或 `binary_op` 配置，CPU kernel 可能在一个错误的 dtype/shape 上运行。
3. **`for_each` 处理空 tensor 与并行阈值**。`aten/src/ATen/TensorIterator.cpp:742-754` 在 `numel == 0` 时直接返回；`numel < grain_size` 或单线程时走 `serial_for_each`；否则用 `at::parallel_for` 分块。`serial_for_each`（`:763` 起）会用 `get_base_ptrs` 与 `get_strides` 计算每个 operand 的基址和步长，再调用 kernel 的二维循环。

`aten/src/ATen/TensorIterator.h:372` 的 `cast_outputs()` 与 `aten/src/ATen/TensorIterator.cpp:810` 的实现负责在需要时把内部计算 dtype 写回 output 的 dtype；`aten/src/ATen/TensorIterator.h:263` 的 `loop2d_t` 让 `cpu_kernel`/`cpu_kernel_vec` 可以在标量循环和向量化循环之间复用同一份 iterator。维护者排查“CPU kernel 看到错误 stride”时，通常先检查 `compute_strides`/`reorder_dimensions` 是否改变了 iterator 的维度视图，而不是先怀疑 kernel 的 `data_ptr` 计算。

### 5.3.6 手写 kernel 与生成 kernel 的真实落点

`aten/src/ATen/native/cpu/BinaryOpsKernel.cpp` 里确实有很多 CPU 二元算子：

- `add_clamp_kernel` 在 `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp:40`；
- `mul_kernel` 在 `:126`；
- `REGISTER_DISPATCH(add_clamp_stub, &add_clamp_kernel)` 在 `:1457`；
- `REGISTER_DISPATCH(mul_stub, &mul_kernel)` 在 `:1458`。

但这个文件没有 `add_kernel`，也没有 `sub_kernel`。`add` 的 CPU kernel 在生成物 `UfuncCPUKernel_add.cpp` 中，`sub_out` 复用 `add_stub`（`aten/src/ATen/native/BinaryOps.cpp:442`）。因此，看到 `add`/`sub` 问题就只读 `BinaryOpsKernel.cpp`，会跳过真正的实现路径。

`add_stub` 的声明在 `aten/src/ATen/native/BinaryOps.h:58`；`DEFINE_DISPATCH(add_stub)` 出现在生成的 `UfuncCPU_add.cpp` 第 27 行，而 生成的 `UfuncCPUKernel_add.cpp` 第 205 行通过 `REGISTER_DISPATCH(add_stub, &add_kernel)` 绑定 CPU kernel。注意 `aten/src/ATen/native/BinaryOps.cpp:378` 是 `DEFINE_DISPATCH(add_clamp_stub)`，不是 `add_stub`。相比之下，`sub_stub` 在 `aten/src/ATen/native/BinaryOps.h:61` 声明、`aten/src/ATen/native/BinaryOps.cpp:380` 定义，却没有对应的 `REGISTER_DISPATCH`。

## 5.4 源码落点

| 主题 | 源码位置 | 读什么 |
|---|---|---|
| structured 宏 | `aten/src/ATen/TensorMeta.h:27`、`:57` | `TORCH_META_FUNC2` 生成 `structured_add_Tensor::meta`；`TORCH_IMPL_FUNC` 生成 `structured_<name>::impl` |
| `add` meta | `aten/src/ATen/native/BinaryOps.cpp:152`、`:155`、`:156` | `build_borrowing_binary_op` 与 `alpha_check` |
| `sub` meta | `aten/src/ATen/native/BinaryOps.cpp:159`、`:162`、`:163`、`:164` | `sub_check`、binary iterator、`alpha_check` |
| `sub_out` impl | `aten/src/ATen/native/BinaryOps.cpp:435`、`:438`、`:442`、`:443` | `neg_alpha` 的语义处理、调用 `add_stub`、结果 dtype 断言 |
| stub 声明/定义 | `aten/src/ATen/native/BinaryOps.h:58`、`:61`；`aten/src/ATen/native/BinaryOps.cpp:380` | `add_stub` 声明、`sub_stub` 声明/定义；`add_stub` 的 `DEFINE_DISPATCH` 在生成 `UfuncCPU_add.cpp` 第 27 行 |
| ufunc 模板 | `aten/src/ATen/native/ufunc/add.h:15`、`:22` | 标量 `self + alpha * other` 与向量 `vec::fmadd` |
| 手写 CPU 文件 | `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp:40`、`:126`、`:1457`、`:1458` | `add_clamp`/`mul` 的真实 `REGISTER_DISPATCH`；确认没有 add/sub |
| 生成 ufunc 逻辑 | `torchgen/dest/ufunc.py:388`、`:502`；`torchgen/gen.py:2513-2537` | CPU wrapper/kernel 的生成源码与输出文件 |
| TensorIterator 接口 | `aten/src/ATen/TensorIterator.h:246`、`:251`、`:263`、`:372`、`:444`、`:573`、`:577`、`:625`、`:631`、`:633` | 基类、loop 类型、build/binary op、resize/type/alloc 入口 |
| TensorIterator 实现 | `aten/src/ATen/TensorIterator.cpp:960`、`:967`、`:974`、`:1482`、`:1512` | `BINARY_OP_CONFIG`、owned/borrowing、build 顺序、Meta 早退 |
| 循环执行 | `aten/src/ATen/TensorIterator.cpp:742`、`:763`、`:810` | `for_each` 分块、`serial_for_each` 基址/步长、输出 cast |
| 输出设置 | `aten/src/ATen/TensorIterator.cpp:1558`、`:1628` | structured wrapper 如何通过 `set_output_raw_strided` 写入 shape/stride/options |

## 5.5 可跑实验

### 实验 A：解析 `add.out` 与 `sub.out` 的后端条目

运行 Ch 04 实验 B 的查询脚本（或以下最小版本）：

```bash
PYTHONPATH=/data/pytorch /usr/bin/python3 - <<'PY'
from torchgen.gen import parse_native_yaml
p = parse_native_yaml(
    '/data/pytorch/aten/src/ATen/native/native_functions.yaml',
    '/data/pytorch/aten/src/ATen/native/tags.yaml',
)
for n in ('add.Tensor', 'add.out', 'sub.Tensor', 'sub.out'):
    f = next(x for x in p.native_functions if str(x.func.name) == n)
    print(n, 'structured=', f.structured, 'delegate=', f.structured_delegate,
          'ufunc=', bool(f.ufunc_inner_loop))
    for k in ('CPU', 'CUDA', 'Meta'):
        from torchgen.model import DispatchKey
        m = p.backend_indices[DispatchKey.parse(k)].get_kernel(f)
        print(' ', k, None if m is None else (m.kernel, m.structured))
PY
```

真实输出（节选）：

```text
add.Tensor structured= False delegate= add.out ufunc= False
  CPU None
  CUDA None
  Meta ('add_Tensor_meta', False)
add.out structured= True delegate= None ufunc= True
  CPU ('ufunc_add_CPU', True)
  CUDA ('ufunc_add_CUDA', True)
  Meta None
sub.Tensor structured= False delegate= sub.out ufunc= False
  CPU None
  CUDA None
  Meta ('sub_Tensor_meta', False)
sub.out structured= True delegate= None ufunc= False
  CPU ('sub_out', True)
  CUDA ('sub_out', True)
  Meta None
```

`add.out` 的 CPU/CUDA 是隐式 ufunc 条目；`sub.out` 的 CPU/CUDA 是显式 YAML 条目。`add.Tensor`/`sub.Tensor` 的 CPU 条目显示 `None`，因为它们通过 `structured_delegate` 生成 wrapper，而不是在 YAML 的 per-op index 里直接写 CPU。

### 实验 B：复现 `add.out` 显式写 CPU 的解析失败

把真实 YAML 加载到内存，只在 `add.out` 的 `dispatch` 中加 `CPU: add_out_cpu`，再调用 `parse_native_yaml_struct`：

```bash
PYTHONPATH=/data/pytorch /usr/bin/python3 - <<'PY'
import yaml
from torchgen.gen import parse_native_yaml_struct, parse_tags_yaml, LineLoader
path = '/data/pytorch/aten/src/ATen/native/native_functions.yaml'
tags = '/data/pytorch/aten/src/ATen/native/tags.yaml'
with open(path) as f:
    es = yaml.load(f, Loader=LineLoader)
for e in es:
    if e.get('func', '').startswith('add.out('):
        e['dispatch']['CPU'] = 'add_out_cpu'
        break
try:
    parse_native_yaml_struct(es, parse_tags_yaml(tags), path=path, skip_native_fns_gen=True)
except Exception as exc:
    print(type(exc).__name__ + ':', exc)
PY
```

真实输出：

```text
AssertionError: ufunc should not have explicit dispatch entry for CPU
  in /data/pytorch/aten/src/ATen/native/native_functions.yaml:565:
    add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
```

这就是“`ufunc_inner_loop` 自动生成 CPU/CUDA”规则的边界：不是可选约定，而是解析期硬断言。维护者若要为 `add.out` 写一个独立 CPU kernel，必须移除或改造 `ufunc_inner_loop`，而不是在 `dispatch` 里覆盖 CPU。

### 实验 C：运行 `torchgen/gen.py` 并检查生成物

本机已经运行过下面的命令（没有编译 PyTorch）：

```bash
out=$(mktemp -d /tmp/pytorch-torchgen-probe.XXXXXX)
PYTHONPATH=/data/pytorch /usr/bin/python3 torchgen/gen.py \
  -s /data/pytorch/aten/src/ATen -d "$out" \
  --aoti-install-dir "$out/aoti" --headeronly-install-dir "$out/headeronly" \
  --per-operator-headers --native-aot-ops-dir '' \
  --generate headers sources
find "$out" -type f | wc -l
```

真实结果：生成 `7219` 个文件；CPU 注册文件有 `RegisterCPU_0.cpp` 到 `RegisterCPU_3.cpp` 4 片；生成 `UfuncCPU_add.cpp`、`UfuncCPUKernel_add.cpp`、`ops/add.h`、`ops/add_meta.h`、`ops/add_native.h` 等。

在临时生成目录中可以用 `rg` 看到：

```text
UfuncCPU_add.cpp:29: TORCH_IMPL_FUNC(ufunc_add_CPU)(...)
UfuncCPU_add.cpp:30:   add_stub(device_type(), *this, alpha);
UfuncCPUKernel_add.cpp:16: void add_kernel(TensorIteratorBase& iter, const at::Scalar & alpha)
UfuncCPUKernel_add.cpp:205: REGISTER_DISPATCH(add_stub, &add_kernel)
RegisterCPU_0.cpp:1319: m.impl("add.Tensor", TORCH_FN(wrapper_CPU_add_Tensor));
RegisterCPU_0.cpp:1320: m.impl("add.out", TORCH_FN(wrapper_CPU_add_out_out));
```

这些行的路径是临时生成目录；请不要把它们写成 `/data/pytorch` 的源文件锚点。它们的作用是证明 `add.out` 的 CPU kernel 由 `ufunc` 生成，而不是来自 `BinaryOpsKernel.cpp`。

### 实验 D：Python 层观察 `add.Tensor` 与 `add.out`

```bash
.scratch/pytorch-env/bin/python - <<'PY'
import torch
from torch.utils._python_dispatch import TorchDispatchMode
class Log(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        print('dispatch:', func)
        return func(*args, **(kwargs or {}))
x = torch.tensor([1., 2.])
y = torch.tensor([3., 4.])
out = torch.empty(2)
with Log():
    z = torch.add(x, y, alpha=2)
    torch.add(x, y, alpha=2, out=out)
print('z:', z, 'out:', out)
PY
```

真实输出：

```text
dispatch: aten.add.Tensor
dispatch: aten.add.out
z: tensor([ 7., 10.]) out: tensor([ 7., 10.])
```

这个探针证明：没有显式传 `out=` 时，Python 看到的 op 是 `aten.add.Tensor`，不会额外看到 `aten.add.out`；显式传 `out=` 时，看到的是 `aten.add.out`。这从侧面验证了 Ch 04 的 `structured_delegate` 是生成期复用，不是运行时 dispatcher 二次跳转。

### 实验 E（`guided`）：在已编译的 C++ debug build 中看真实栈

**本机未重编 PyTorch，以下不是实测输出，标记 `guided`。** 如果你已有启用 debug symbols 的 PyTorch 构建目录，可以用 `gdb --args .scratch/pytorch-env/bin/python <脚本>`，对生成文件中的 `TORCH_IMPL_FUNC(ufunc_add_CPU)` 函数体（生成的 `UfuncCPU_add.cpp`，路径随构建目录而定）设断点，或在 `aten/src/ATen/native/BinaryOps.cpp:442` 的 `add_stub` 处设断点，观察：

```text
Python -> aten::add / aten::add.out
       -> structured_ufunc_add_CPU_functional/out::meta
          -> structured_add_Tensor::meta
             -> TensorIteratorBase::build_borrowing_binary_op
       -> structured_ufunc_add_CPU::impl
          -> add_stub(device_type(), *this, alpha)
             -> generated add_kernel
                -> AT_DISPATCH_SWITCH -> cpu_kernel / cpu_kernel_vec
```

如果你真的在构建产物中跑这一步，重点检查 `iter.common_dtype()`、`iter.shape()`、每个 operand 的 `stride_bytes`，以及 `for_each` 是否走了 `serial_for_each` 或 `parallel_for`。没有 C++ debug build 时，不要用 Python `TorchDispatchMode` 的输出冒充 C++ 栈；两者只能互相印证，不能互相替代。

## 5.6 Review / 贡献视角

修改 ATen 算子实现时，reviewer 通常会按以下维度检查：

1. **改的是语义层还是 kernel 层？** 如果改 shape/dtype/promotion/alpha 检查，应该落在 `TORCH_META_FUNC2` 或 `TensorIteratorConfig`，而不是在 CPU kernel 里加特判。如果改数值计算/向量化，应该落在手写 `TORCH_IMPL_FUNC` 或 `ufunc` 模板，并检查 Meta 路径仍能算出正确输出形状。
2. **structured 与委托是否一致？** `structured_delegate` 的函数必须与 `out` 同组；`out` 的 `dtype`、alias 标注、`structured_inherits` 和 `precomputed` 要与所有 functional/inplace wrapper 一致。改 `add.out` 的 schema 会影响 `add.Tensor` 和 `add_.Tensor` 的生成结果。
3. **CPU 路径是否真的注册？** 如果新增的是 `ufunc_inner_loop`，需要确认 `torchgen/model.py:948-966` 自动注入 CPU/CUDA 并生成 `UfuncCPUKernel_*.cpp`；如果是手写 dispatch，需要确认 `dispatch:` 的 key、`DECLARE_DISPATCH`、`DEFINE_DISPATCH`、`REGISTER_DISPATCH` 四件套一致。当前 `sub_stub` 是一个“只声明/定义、未注册”的反例，不能误认为所有命名对称的 stub 都被使用。
4. **dtype、广播、非连续、空张量是否覆盖？** `TensorIterator` 会把 broadcast、promotion、stride 和 resize 统一起来，但 kernel 仍可能假设 contiguous 或固定向量宽度。测试至少应覆盖：非连续输入、broadcast、scalar tensor、空 tensor、dtype promotion、`alpha` 类型变化、输出与输入重叠时的错误语义。
5. **Meta/Fake 是否仍然正确？** `aten/src/ATen/TensorIterator.cpp:1512` 的 `is_meta_` 早退意味着 Meta 只算元数据。如果新逻辑依赖 `data_ptr`、`storage_offset` 的实际读取，Meta/Fake tensor 会失败。需要运行 meta/fake 相关测试，至少验证 `torch.empty(..., device="meta")` 下的 shape/dtype 推导。
6. **`sub_out` 这类复用路径有没有破坏边界？** `sub_out` 把 `alpha` 取负后交给 `add_stub`，这会影响 `-0.0`、整型极值、NaN/Inf 等输入。修改 `neg_alpha` 或 `add_stub` 的签名时，必须同时检查 `sub` 与 `add` 两个入口，不能只看其中一条。
7. **`ufunc_inner_loop` 的 dtype 集合与模板是否匹配？** `Generic`/`ScalarOnly` 中的 dtype 列表决定生成哪些 `AT_DISPATCH_CASE`。添加一个 dtype 时，要确认 `aten/src/ATen/native/ufunc/add.h` 的标量/向量重载可实例化，并且 `AT_DISPATCH_SWITCH` 生成的 case 不会漏掉或重复。

如果改动涉及 structured 生成器，不能只跑一个 `add` 案例。应至少运行生成器相关单测（`tools/test/test_codegen.py`）并检查 `add`/`sub` 的 `RegisterCPU_*.cpp`、`UfuncCPU_*.cpp`、`ops/*_meta.h` 输出；如果改动涉及 `TensorIterator` 配置，应检查所有使用 `BINARY_OP_CONFIG` 的二元算子，而不只是当前 issue 的算子。

## 5.7 踩雷集锦

- **雷 1：认为 `add.out` 的 CPU kernel 在 `BinaryOpsKernel.cpp`。** 该文件有 `add_clamp_kernel` 和 `mul_kernel`，但没有 `add_kernel`；`add.out` 的 CPU kernel 是 `UfuncCPUKernel_add.cpp` 生成的 `add_kernel`，来自 `torchgen/dest/ufunc.py:502` 和 `ufunc/add.h`。
- **雷 2：认为 `sub_out` 调用 `sub_stub`。** `aten/src/ATen/native/BinaryOps.h:61` 声明、`aten/src/ATen/native/BinaryOps.cpp:380` 定义了 `sub_stub`，但整棵树中没有 `REGISTER_DISPATCH(sub_stub, ...)`；`aten/src/ATen/native/BinaryOps.cpp:442` 实际调用 `add_stub(device_type(), *this, neg_alpha)`。用命名推断实现路径不可靠，必须沿符号搜索或读 dispatch 表。
- **雷 3：把 `structured_delegate` 当作运行时 dispatcher 的第二次跳转。** `add.Tensor` 的 wrapper 直接构造 `structured_ufunc_add_CPU_functional`，调用 `op.meta` 和 `op.impl`；它不会在运行时再 `aten::add.out` 一次。`TorchDispatchMode` 探针中，不传 `out=` 时只出现 `aten.add.Tensor`，就是直接证据。
- **雷 4：认为 Meta kernel 也会执行循环或访问 `data_ptr`。** `aten/src/ATen/TensorIterator.cpp:1512` 在 `is_meta_` 为真时直接返回；`TensorIterator` 前面仍计算 shape/dtype/stride，但不会 `allocate_or_resize_outputs`。`add_Tensor_meta`/`sub_Tensor_meta` 这类 Meta 路径如果用 `data_ptr` 或依赖真实存储，会在 Meta/Fake 设备上失败。
- **雷 5：把 `build_binary_op` 与 `build_borrowing_binary_op` 当成可随意替换的别名。** 两者都使用 `BINARY_OP_CONFIG`，但前者用 `add_owned_output`/`add_owned_const_input`，后者用 `add_output`/`add_const_input`。structured meta 使用 borrowing 版本（`aten/src/ATen/native/BinaryOps.cpp:155`），因为输出与输入的生命周期由 wrapper 管理；随意互换可能改变引用计数/所有权语义，甚至导致悬垂引用或额外拷贝。
- **雷 6：把 `neg_alpha` 当成无足轻重的性能细节。** `aten/src/ATen/native/BinaryOps.cpp:438-441` 明确处理 `common_dtype() == kFloat && alpha.isIntegral(false)` 时的取负方式，注释说明要保留 `-0` 并避免整数溢出。对于带符号零、Inf/NaN、整型极值，`sub` 与 `add` 的等价变换不总是数值完全一致；测试必须覆盖这些边界。
- **雷 7：没有 C++ 构建却声称验证了 CPU kernel 栈。** 本机能运行的是 YAML 解析、torchgen 生成和 Python 层调用；不能重编 `torch_cpu` 或加载 debug symbols。任何 `TORCH_IMPL_FUNC`/`add_kernel` 的 C++ 栈帧、`TensorIterator` 内部变量和向量化路径，都要标记 `guided`，除非你另有真实构建产物和可复核日志。

## 5.8 进阶层

第一层是**structured kernel 的生成期复用模型**。`torchgen` 为同一个 `NativeFunctionsGroup` 生成 functional/out/inplace 三种 adapter，adapter 只负责“输出如何创建、resize、赋值”，真正的 `meta` 与 `impl` 来自 `out` 算子。`op.meta` 是虚方法，`set_output_raw_strided`/`set_output_strided` 在 adapter 中覆盖；`op.impl` 是 `TORCH_IMPL_FUNC` 定义的 `structured_<name>::impl`。因此，`add.Tensor` 与 `add.out` 共享计算逻辑，但共享的是**编译后的类层次**，不是运行时的 dispatcher 调用。

第二层是**`TensorIterator` 的几何模型**。它把一组 tensor 的 shape、stride、dtype、device 和输出布局统一到一个 iterator 中，再通过 `reorder_dimensions`、`coalesce_dimensions` 和 `fast_set_up` 把高层语义压缩成可循环的 1D/2D 视图。维护者调性能时，需要看 `aten/src/ATen/TensorIterator.cpp:1482-1512` 的每一步是否被 `fast_set_up` 跳过、`reorder_dimensions` 是否产生期望的维度顺序、`BINARY_OP_CONFIG` 的 `allow_cpu_scalars`/`set_check_mem_overlap` 是否对当前算子过于严格或过于宽松。性能 profiling 如果只看 `BinaryOpsKernel.cpp` 的向量循环，会漏掉 iterator 构造和输出 resize 的成本。

第三层是**生成器与手写 kernel 的混合生态**。`add` 走 ufunc 生成，`sub` 走手写 structured impl 并复用 `add_stub`，`add_clamp` 与 `mul` 走手写 `BinaryOpsKernel.cpp`。这种混合不是历史包袱，而是有意的维护权衡：

- 纯逐元素、dtype 规则的算子适合 `ufunc_inner_loop`，生成代码统一标量/向量路径；
- 有特殊 alpha 语义或 dtype 限制的算子可以手写 `TORCH_META_FUNC2` 和 `TORCH_IMPL_FUNC`；
- 需要 DispatchStub 在不同 CPU 架构间选择 kernel 时，手写 `REGISTER_DISPATCH` 仍有价值。

当新 issue 是“CPU 与 CUDA 对某个 dtype 的 promotion 不一致”时，优先检查 `TORCH_META_FUNC2` 与 `TensorIterator` 配置；当 issue 是“某个 CPU 向量宽度下数值不同”时，检查生成 kernel 的 `cpu_kernel_vec` 与 `ufunc/add.h` 的向量重载；当 issue 是“某个后端没有 kernel”时，回到 Ch 04/Ch 06 的 dispatch 解析和注册表，而不是只搜算子名。

## 动手练习

1. **画出 `add` 与 `sub` 的两条 C++ 调用路径**。要求把 `wrapper`（generated）、`op.meta`、`op.impl`、`add_stub`、`add_kernel` 五个节点都画出来，并在每个节点旁标出源码或生成文件来源。验收：`add` 的 `op.impl` 来自生成的 `ufunc_add_CPU`，`sub` 的 `op.impl` 来自 `aten/src/ATen/native/BinaryOps.cpp:435`；`sub` 最终也落到生成的 `add_kernel`。
2. **写一个静态检查脚本**。用 Python 读取 `BinaryOps.cpp`、`BinaryOps.h` 与 `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`，输出每个 `*_stub` 的声明、定义、`REGISTER_DISPATCH` 和调用点。验收：脚本能指出 `sub_stub` 没有注册，而 `add_stub` 在生成物中注册；脚本不要把生成物当成 `/data/pytorch` 的源文件。
3. **验证 `TensorIterator` 的 Meta 早退**。本机有 wheel，可用 `torch.empty(2, device="meta") + torch.empty(2, device="meta")` 观察 shape/dtype；再阅读 `aten/src/ATen/TensorIterator.cpp:1482-1512`，列出哪些步骤在 `is_meta_` 前发生、哪些步骤只在非 Meta 路径发生。验收：你的列表与 `:1488-1512` 的调用顺序一致。
4. **构造 `alpha` 边界用例**。用 Python 对 `sub` 测试 `alpha=0.0`、`alpha=0`、负零、最大/最小整型值（在安全范围内）和 `inf/nan` 输入，记录结果；然后阅读 `aten/src/ATen/native/BinaryOps.cpp:438-441` 解释为什么 `sub_out` 需要特别处理 `neg_alpha`。验收：你能区分“数值结果”与“实现为什么这样写”，不把某个平台的结果当成所有平台保证。
5. **设计一个失败于旧代码的测试**。假设要修复“某个 dtype 在 `add` 的 `alpha` 检查上漏判”，先用一个当前失败的 Python 用例锁定行为，再定位应该改 `TORCH_META_FUNC2(add, Tensor)` 还是 `alpha_check`。验收：测试在旧 wheel 上失败、修复逻辑清晰，不依赖内部未公开函数名。

## 本章重点整理

- `TORCH_META_FUNC2(add, Tensor)`（`aten/src/ATen/native/BinaryOps.cpp:152-157`）通过 `build_borrowing_binary_op` 建立 `TensorIterator`，做 shape/dtype/stride/promotion 与 `alpha_check`；`TORCH_IMPL_FUNC(sub_out)`（`:435-444`）把手写 impl 与 `add_stub` 连接起来。
- `add.out` 的 CPU/CUDA 路径由 `ufunc_inner_loop` 自动生成：`torchgen/model.py:948-966` 注入 `ufunc_add_CPU`/`ufunc_add_CUDA`，`torchgen/dest/ufunc.py:388` 生成 wrapper，`:502` 生成 `add_kernel`，`UfuncCPUKernel_add.cpp` 中 `REGISTER_DISPATCH(add_stub, &add_kernel)`。
- `sub.out` 通过 YAML 显式 dispatch 到 `sub_out`，后者处理 `neg_alpha` 语义并调用 `add_stub`；`sub_stub` 当前只声明/定义，没有注册，不能按名字对称性推断。
- `TensorIteratorBase::build` 的顺序是 `populate_operands -> mark_outputs -> compute_mem_overlaps -> compute_shape -> mark_resize_outputs -> compute_types -> (fast_set_up 或 strides/reorder/alloc/coalesce)`，`is_meta_` 在 `aten/src/ATen/TensorIterator.cpp:1512` 提前返回。
- `BINARY_OP_CONFIG` 的五个选项（`set_check_mem_overlap`、`allow_cpu_scalars`、`promote_inputs_to_common_dtype`、`cast_common_dtype_to_outputs`、`enforce_safe_casting_to_output`）定义在 `aten/src/ATen/TensorIterator.cpp:960-965`，是二元算子语义的一部分。
- 本机不能完整重编 PyTorch/C++；YAML 解析、完整 `torchgen` 生成（7,219 个文件）和 Python dispatch 已实测，C++ debug build 下的真实栈帧必须标 `guided`。

## 自我检核

- [ ] 我能解释 `TORCH_META_FUNC2` 和 `TORCH_IMPL_FUNC` 在 `TensorMeta.h` 中展开成什么类成员。
- [ ] 我能指出 `add.Tensor` 的 CPU wrapper 是什么生成路径，以及它为什么不在 `TorchDispatchMode` 中多产生一次 `aten.add.out`。
- [ ] 我能说出 `add.out` 的 `ufunc_add_CPU` 和 `sub.out` 的 `sub_out` 分别由哪个生成/手写机制提供。
- [ ] 我能按顺序复述 `TensorIteratorBase::build` 的步骤，并说明 `is_meta_` 早退在哪里。
- [ ] 我能解释 `BINARY_OP_CONFIG` 五个配置项对二元算子的意义。
- [ ] 我能说明 `sub_stub` 为什么不是当前 CPU 路径，以及搜索符号时应如何验证。
- [ ] 我能区分 `add.out` 的 Meta 生成路径与 `add.Tensor` 的 `add_Tensor_meta` 条目，不把两者混为一个注册。
- [ ] 我不会在没有 C++ 构建证据时声称观察到了 `add_kernel` 栈帧或向量化循环。

## 延伸阅读

1. **`/data/pytorch/aten/src/ATen/native/README.md`**：先读 `:16-30` 的注册格式，再读 `:279-356` 的 dispatch/composite 说明。它解释了为什么 `add.out` 这类逐元素算子可以走生成路径，以及为什么 Composite 与后端 kernel 的边界需要提前设计。
2. **`/data/pytorch/aten/src/ATen/TensorMeta.h` 与 `/data/pytorch/aten/src/ATen/TensorIterator.h`**：`aten/src/ATen/TensorMeta.h:27` 和 `:57` 是 structured 宏的入口；`aten/src/ATen/TensorIterator.h:246-263` 与 `:573-633` 给出 iterator 的对外契约。配合 `aten/src/ATen/TensorIterator.cpp:1482-1512` 读，能建立“meta 计算布局、impl 做计算”的心智模型。
3. **`/data/pytorch/torchgen/dest/ufunc.py` 与 `/data/pytorch/torchgen/dest/register_dispatch_key.py`**：`torchgen/dest/ufunc.py:388/502` 生成 CPU wrapper 与 kernel；`torchgen/dest/register_dispatch_key.py:810-826` 说明 structured 的 functional/inplace 如何基于 out 生成，以及为什么 out 不会自动生成默认实现。读它能理解 `add` 与 `sub` 为何路径不同。
4. **`/data/pytorch/aten/src/ATen/native/BinaryOps.cpp` 与 `/data/pytorch/aten/src/ATen/native/cpu/BinaryOpsKernel.cpp`**：对照 `aten/src/ATen/native/BinaryOps.cpp:152-165`、`:435-444` 和 `aten/src/ATen/native/cpu/BinaryOpsKernel.cpp:40/126/1457/1458`。重点不是背函数名，而是看哪些逻辑共享、哪些逻辑必须手写，以及现有 stub 注册关系。
5. **`/data/pytorch/docs/source/notes/tensor_iterator.md`**：官方 TensorIterator note（172 行）。读它对 broadcast、stride、输出 resize 和循环粒度的解释，再把每个概念映射回 `TensorIterator.cpp` 的实现；这比只读头文件更容易理解为什么 `for_each` 需要 `serial_for_each` 与 `parallel_for` 两条路径。

→ [Ch 06 Dispatcher 源码：DispatchKeySet、注册表、fallback 与 Python dispatcher](./06-dispatcher-internals.md)
