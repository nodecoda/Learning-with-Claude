# Ch 09 — Autograd 引擎：依赖计数、队列与梯度累积

> **目标**：读懂反向传播不再把它当成「按链式法则递归调用」，而是理解引擎如何为 `GraphTask` 统计依赖、把就绪节点放进优先级队列、在节点执行后递减依赖并把梯度写入 `InputBuffer`；同时掌握 `retain_graph`、保存张量释放、版本计数、reentrant backward 与线程边界。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核，无 GPU。源码引用以 GitHub `v2.16.0` tag 为准；加速器上的多线程反向路径本机无法实测，文中标为 `guided`。

## 为什么需要这个？

上一章已经知道前向会留下 `grad_fn` 和 `next_functions`。一个自然的问题是：反向图既然是有向无环图，为什么不直接写一个递归函数，从 `loss.grad_fn` 一路调用每个节点的 `backward`？

把图摊开后会发现三件事让朴素递归失效：

1. **节点会被多条路径共享**。`x` 被 `a = x * 2` 和 `b = x * 3` 同时使用，反向时 `a`、`b` 两条支路都要往 `x` 的 `AccumulateGrad` 送梯度。如果递归一遇到 `x` 就立刻累加，另一个分支还没算完，梯度就漏了；如果每个分支都重复遍历公共子图，又会重复计算。
2. **节点的执行顺序受拓扑约束**。一个节点必须等到它所有需要的上游梯度都到齐后才能计算局部 VJP；否则输入缓冲区不完整。
3. **图不是免费的**。前向为了反向保存了中间张量；反向结束后何时释放它们、什么时候需要保留图（`retain_graph`）、如何检测过期保存值，都必须由引擎统一管理。

真实训练还会同时使用多个设备；引擎需要为不同设备分配就绪队列，在 CPU 与加速器之间协调执行，并处理「在反向过程中又触发一次反向」的重入调用（reentrant backward）。因此，PyTorch 的 autograd 不只是数学公式的实现，而是一套围绕 `GraphTask` 构建的任务调度器。

本章沿着 `torch/csrc/autograd/engine.cpp` 的实际执行路径，解释依赖计数、就绪队列、保存张量释放和梯度累积。读完后再看 Ch 11 的激活重算，才能理解为什么「不保存中间值」和「再算一遍前向」是一笔显存/内存交易。

## 先建立直觉

想象一张有两个分支的菱形反向图：

```
前向：
        a = x * 2
      /            \
  x                   y = a + b
      \            /
        b = x * 3

反向依赖计数（每个节点还等多少条消费者边把梯度送回来）：
  y (AddBackward0)             ← 根：直接由 grad_output 入队
  ├─ a (MulBackward0)          ← 等 y 送梯度，依赖数 1
  └─ b (MulBackward0)          ← 等 y 送梯度，依赖数 1
       │
       ├──► AccumulateGrad(x)  ← 等待 a 与 b 两条边，依赖数 2
       └──► AccumulateGrad(x)
```

初始时，根节点 `y` 直接由调用入口入队；`a`、`b` 各有一条来自 `y` 的边，依赖数都是 1；`AccumulateGrad(x)` 有两条来自 `a`、`b` 的边，依赖数是 2。当 `y` 执行后，它把梯度发给 `a`、`b`，两者的剩余计数减到 0，进入就绪队列；`a` 和 `b` 都执行完后，`AccumulateGrad(x)` 的计数才减到 0 并执行。这里计的是**还没送达的梯度边数**；一个节点有多个消费者时，就必须等这些消费者全都把梯度送回来。

这里的「就绪」是图上的语义：**一个节点的全部前驱梯度已经到达 InputBuffer**，可以计算它的局部 VJP。这个模型和编译器里的数据流分析、拓扑排序、worklist 算法是同一类结构；区别在于 autograd 还要处理张量版本、设备流、内存释放、线程队列和重入。

## 引擎的数据结构

不要把 Python 属性当成全部实现。真正执行反向时，引擎维护以下几类对象：

| 对象 | 源码位置（v2.16.0） | 职责 |
|---|---|---|
| `Node` | `torch/csrc/autograd/node.h:130` | 图节点：`next_edges()`、`sequence_nr()`、`apply()`、`release_variables()` |
| `Edge` / `next_edges` | `torch/csrc/autograd/node.h:335` | 从当前节点指向输入节点的边；`input_nr` 指定连到输入的第几个槽 |
| `GraphTask` | `torch/csrc/autograd/graph_task.h:18` | 一次反向执行的上下文：`dependencies_`、`not_ready_`、`keep_graph_`、`cpu_ready_queue_` |
| `InputBuffer` | `torch/csrc/autograd/input_buffer.h` | 节点等待期间缓存已到达的梯度；`not_ready_` 保存未齐的缓冲区 |
| `ReadyQueue` | `torch/csrc/autograd/engine.h:87` | 存放已就绪 `NodeTask` 的优先队列 |
| `Engine` | `torch/csrc/autograd/engine.cpp` | 创建 `GraphTask`、计算依赖、驱动线程和节点执行 |

`GraphTask` 的核心成员在 `graph_task.h:25-31`：`keep_graph_` 对应 `retain_graph`，`not_ready_` 存放还没凑齐输入的节点，`dependencies_` 保存每个节点的剩余输入边数。`Engine::execute` 为一次 `backward()` 或 `grad()` 创建它，然后把根节点入队（`engine.cpp:1472` 起）。

`Node` 的 `apply()` 是计算局部 VJP 的虚函数；生成的 `AddBackward0`、`MmBackward0` 和用户自定义的 `FunctionBackward` 都继承自它。`Node::operator()` 包了一层调用与 hook/调试边界（`node.h:172`），`release_variables()` 用来释放保存的中间张量（`node.h:588`）。

## 一次 backward 的执行流程

把 `engine.cpp` 的主线压缩成五步：

```
1. Engine::execute
   ├─ 创建 GraphTask(keep_graph, grad_mode, roots, cpu_ready_queue)
   ├─ 构造 GraphRoot（或单根直接使用 root edge）
   └─ compute_dependencies(graph_root, graph_task, min_topo_nr)

2. compute_dependencies
   ├─ 从根沿 next_edges 反向遍历可达节点
   ├─ dependencies[next_node] += 1   // 每个输入边一份
   └─ 记录 nodes_in_graph_，便于后续统计/调试

3. execute_with_graph_task
   ├─ 把根节点包装成 NodeTask，推入 ReadyQueue
   └─ 调用 thread_main(graph_task)

4. thread_main 循环
   ├─ 从 ReadyQueue pop 一个 NodeTask
   ├─ 取 InputBuffer 中已到齐的输入梯度
   ├─ evaluate_function -> call_function -> apply()
   ├─ if (!keep_graph_) fn.release_variables()
   └─ 对每个输出边递减 dependencies；到 0 则推入 ReadyQueue

5. GraphTask 完成
   ├─ 收集 captured_vars（grad() 的返回值）
   ├─ 运行 final callbacks / post processing
   └─ 若有异常则传播给调用线程
```

源码里最关键的三个函数分别是：

- `Engine::compute_dependencies`（`engine.cpp:1404`）：在 `while (!queue.empty())` 中遍历节点；对每条有效 `next_edges` 执行 `dependencies[next_ptr] += 1`（`:1456`），并把新节点加入待处理队列。
- `Engine::thread_main`（`engine.cpp:577`）：循环 `local_ready_queue->pop()`，调用 `evaluate_function`，再递减 `outstanding_tasks_`；队列为空且任务完成时退出。
- `Engine::evaluate_function`（`engine.cpp:1205`）：调用 `call_function`；若 `!graph_task->keep_graph_` 则 `fn.release_variables()`（`:1284-1285`）；随后对每个输出边 `--it->second`，减到 0 时把 `NodeTask` 推入目标设备的队列（`:1332` 起）。

注意 `compute_dependencies` 统计的是**边数**，不是节点数。如果 `a` 有两个输入都来自 `x`，`AccumulateGrad` 的计数会增加两次；如果同一节点被多个边界连接，也按边逐条计数。这样 `InputBuffer` 收到第 N 个梯度后才知道该节点已 ready，而不是按「已见节点集合」猜测。

### 多输出节点与边编号

一个 `Node` 可以有多个输出，`num_outputs()` 等于它的 `next_edges` 数量（`node.h:343`）。`evaluate_function` 先取 `auto num_outputs = outputs.size()`（`engine.cpp:1288`），再对每个输出槽 `i` 调用 `fn.next_edge(i)`（`:1319`），把输出梯度送进目标节点的 `InputBuffer`，位置由 `next.input_nr` 指定。也就是说，`input_nr` 解决的是「这条梯度连到目标节点的第几个输入槽」，而 `i` 解决的是「当前节点产物列表中的第几个输出」。

这解释了两个常见现象：

- 同一算子返回多个张量时，每个张量可以挂不同的输出槽和下游边；某个输出未被使用，对应边为空时引擎会跳过它。
- 自定义 `autograd.Function` 的 `forward` 返回多个输出时，`backward` 也必须为每个输出准备对应的梯度槽（参数个数与输出的可微数量匹配），并最终为每个输入返回一个梯度或 `None`（Ch 10 会实测输出数量不匹配的报错）。

把多输出和共享输入放在一起看，`InputBuffer` 的槽位设计有了明确理由：一个节点不仅要判断「有没有收到梯度」，还要按输入槽缓存每个生产者送来的梯度，直到所有边都到达。

## 就绪队列与 `sequence_nr`

`ReadyQueue` 不是先进先出队列，而是按优先级排序的堆。`engine.h:91-103` 的比较器先处理 shutdown/空任务和 reentrant depth；在相同 reentrant depth 下比较 `sequence_nr()`：

```cpp
// engine.h:99-101 的等价含义：sequence_nr 大的任务先出队
return t1.fn_->sequence_nr() < t2.fn_->sequence_nr();
```

`sequence_nr` 在前向创建节点时递增，因此反向里「后创建的前向节点」通常先执行，靠近 loss 的节点先算；`AccumulateGrad` 在 `torch/csrc/autograd/functions/accumulate_grad.cpp:84-87` 被显式设成 `UINT64_MAX`，保证它在所有输入边都到齐后最后执行。`node.h:350` 的注释说明 sequence number 同时用于引擎优先级和 profiler 的节点关联。

下面用一条分支脚本观察结构。完整脚本见 [`code/09_01_graph_structure.py`](./code/09_01_graph_structure.py)：

```python
import torch

x = torch.tensor([1.0], requires_grad=True)
a = x * 2.0
b = x * 3.0
y = a + b
print(type(y.grad_fn).__name__, [(type(fn).__name__, nr) for fn, nr in y.grad_fn.next_functions])
acc_a = a.grad_fn.next_functions[0][0]
acc_b = b.grad_fn.next_functions[0][0]
print("same AccumulateGrad:", acc_a is acc_b)
print("sequence_nr:", a.grad_fn._sequence_nr(), b.grad_fn._sequence_nr(), y.grad_fn._sequence_nr(), acc_a._sequence_nr())
order = []
a.register_hook(lambda g: order.append("a") or g)
b.register_hook(lambda g: order.append("b") or g)
y.backward()
print("hook order:", order, "x.grad:", x.grad.tolist())
```

本机实测输出：

```text
AddBackward0 [('MulBackward0', 0), ('MulBackward0', 0)]
same AccumulateGrad: True
sequence_nr: 0 1 2 18446744073709551615
hook order: ['b', 'a'] x.grad: [5.0]
```

这里的 `AccumulateGrad` 是叶子 `x` 在反向图里的累积节点；`a` 和 `b` 两条边都指向**同一个** `AccumulateGrad` 对象（`same AccumulateGrad: True`），所以两条支路最后都通过它写 `x.grad`。`a` 的序列号 0、`b` 的序列号 1；两条支路都就绪时，队列先弹出序列号更大的 `b`，因此 hook 顺序是 `['b', 'a']`。这个顺序只是本机 CPU 路径在这个图上的实测结果，跨设备/多线程时不要把分支 hook 的先后当作 API 契约。

## `retain_graph` 与保存张量的生命周期

默认反传在节点执行完后释放保存张量，目的是尽早降低内存峰值。调用 `*.backward()` 后立刻对同一图再次 `backward()`，会得到真实错误：

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
y = x * x
y.sum().backward()
print("first:", x.grad.tolist())
try:
    y.sum().backward()
except RuntimeError as exc:
    print("second:", type(exc).__name__, str(exc).splitlines()[0])

xr = torch.tensor([2.0], requires_grad=True)
yr = xr * xr
yr.sum().backward(retain_graph=True)
yr.sum().backward()
print("retained twice:", xr.grad.tolist())

s = torch.tensor([2.0, 3.0], requires_grad=True)
events = []

def pack(t):
    events.append("pack")
    return t.detach().clone()

def unpack(t):
    events.append("unpack")
    return t

with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
    ys = (s * s).sum()
print("saved after forward:", events)
ys.backward()
print("saved after backward:", events, "s.grad:", s.grad.tolist())
```

本机实测输出：

```text
first: [4.0]
second: RuntimeError Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
retained twice: [8.0]
saved after forward: ['pack', 'pack']
saved after backward: ['pack', 'pack', 'unpack', 'unpack'] s.grad: [4.0, 6.0]
```

逐项读：

- **默认释放**：`keep_graph_` 为 `false` 时，`evaluate_function` 在节点结束后调用 `release_variables()`；`MulBackward0` 保存的 `x` 被释放，第二次反传就找不到它。完整脚本 [`code/09_02_retain_and_saved.py`](./code/09_02_retain_and_saved.py) 还演示了 `torch.autograd.grad` 的相同行为，以及 `retain_graph=True` 两次返回 `[4.0]` 而不写入 `.grad`。
- **`retain_graph=True` 的代价**：它把 `keep_graph_` 置真，跳过释放；同样叶子第二次反传会继续累加，`[4.0]` 变成 `[8.0]`。保留整张图的 saved tensors 会抬高峰值内存，不应为了「防止报错」而全局打开。

### `autograd.grad` 也会释放图

`torch.autograd.grad` 走的是同一个 `GraphTask` 与 `keep_graph_` 机制，只是它不把梯度累积到 `.grad`，而是把请求的输入梯度 capture 出来返回。默认 `retain_graph` 跟随 `create_graph`（通常为 `False`），所以第二次 `grad()` 一样会失败：

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
y = x * x
(g1,) = torch.autograd.grad(y.sum(), x)
print("first:", g1.tolist(), "x.grad:", x.grad)
try:
    torch.autograd.grad(y.sum(), x)
except RuntimeError as exc:
    print("second:", type(exc).__name__, str(exc).splitlines()[0])

x2 = torch.tensor([2.0], requires_grad=True)
y2 = x2 * x2
(ga,) = torch.autograd.grad(y2.sum(), x2, retain_graph=True)
(gb,) = torch.autograd.grad(y2.sum(), x2)
print("retained:", ga.tolist(), gb.tolist(), "x2.grad:", x2.grad)
```

本机实测输出：

```text
first: [4.0] x.grad: None
second: RuntimeError Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
retained: [4.0] [4.0] x2.grad: None
```

`grad()` 两次得到相同数值 `[4.0]`，因为它的契约是「返回本次对输入的梯度」，不负责把结果加到 `x.grad`；`.backward()` 两次则不同，叶子的 `.grad` 会累积成 `[8.0]`。这也解释了训练循环为什么用 `.backward()` 配合优化器，而诊断、裁剪、高阶导或只取子集梯度时更常用 `autograd.grad`。

### 从内存视角看 `keep_graph_`

`GraphTask` 的 `keep_graph_` 只有 true/false 两态，却影响整条节点链的 saved tensors 生命周期。默认释放的策略让内存峰值大致与反向推进同步下降：靠近输出的节点执行完后，它的 saved tensors 很快可以释放。若把 `retain_graph=True` 放在整个训练循环里，图与保存张量都留到 Python 引用消失前，长图或多层网络的峰值会显著抬高；如果只是局部需要保留，缩小到那一次 `grad()` 调用，或在下一轮前把中间引用和图丢掉。

```text
默认 keep_graph=False:   前向保存 ──► 反向消费一个节点 ──► 立即释放该节点 saved tensors
keep_graph=True:         前向保存 ──► 反向消费所有节点 ──► 整张图仍保留到 GraphTask 完成/引用消失
```
- **`saved_tensors_hooks`**：前向 `pack` 两次、反向 `unpack` 两次，说明中间张量的保存/取回都经过这个边界。`pack` 的返回值在官方语义里是任意对象，`unpack` 负责把它恢复为张量；Ch 11 会用它演示 checkpoint/重算，Ch 10 会把它当作 hook 的一类来分析。

## 版本计数与 in-place：为什么保存张量会过期

前向在保存 `x` 时记录它的版本号；若反向之前有人原地修改了 `x`，引擎在 `unpack` / 校验时发现版本不一致，就会报错。下面的片段把「`no_grad` 中允许 in-place」和「旧图随后反传失败」放在一起：

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
y = x * x
with torch.no_grad():
    x.mul_(2.0)
print("x:", x.tolist(), "version:", x._version)
try:
    y.sum().backward()
except RuntimeError as exc:
    print("version error:", type(exc).__name__, str(exc).splitlines()[0])

with torch.inference_mode():
    inf = torch.ones(2)
print("inference:", inf.is_inference(), "requires_grad:", inf.requires_grad)
try:
    inf.requires_grad_(True)
except RuntimeError as exc:
    print("inference error:", type(exc).__name__, str(exc))
```

本机实测输出：

```text
x: [4.0] version: 1
version error: RuntimeError one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [1]] is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
inference: True requires_grad: False
inference error: RuntimeError Setting requires_grad=True on inference tensor outside InferenceMode is not allowed.
```

为什么 `no_grad` 里可以改、反传却报错？`no_grad` 管的是「这次运算是否记录新图」，不是「旧图保存的快照是否还有效」。`x.mul_(2.0)` 把 `x._version` 从 0 增到 1；旧图里的 `MulBackward0` 仍期望版本 0，于是报错。完整脚本 [`code/09_03_versions_threads_inference.py`](./code/09_03_versions_threads_inference.py) 还实测了：`no_grad` 创建的普通张量之后可以 `requires_grad_(True)` 并正常参与反向；`inference_mode` 创建的 tensor 带 inference 标记，离开上下文后不能随意设 `requires_grad=True`，把它混进需要保存张量的 autograd 计算会报 `Inference tensors cannot be saved for backward`。训练和推理不要混用这两种上下文。

## 线程、interop 与 reentrant backward

本机没有 GPU，`torch.cuda.is_available() == False`。查看线程基线：

```text
threads: 4 interop: 4
```

`torch.get_num_threads()` 是处理器内并行（intra-op）线程数；`torch.get_num_interop_threads()` 是算子间并行（inter-op）线程池的基线。它们都不是「autograd 引擎 worker 数」的同义词。源码 `engine.cpp:1779` 的 `Engine::start_device_threads()` 在发现没有非 CPU 设备时直接返回（`:1795` 注释明确写着「If there are no device except cpu, no need to create worker threads」）；CPU-only 的反向由调用线程驱动 `thread_main`。有 CUDA/加速器时，每个设备/设备类型会创建 worker thread 与独立的 `device_ready_queues_`；这部分需要 GPU 才能验证，标 `guided`。

### reentrant backward

「重入」指在一次反向还没结束时，hook 或自定义 Function 又触发一次新的反向。引擎在 `engine.cpp:1620` 检查 `worker_device == NO_DEVICE`：首次 CPU 反向会把当前线程设为 `CPU_DEVICE` 并直接执行 `thread_main`；如果当前已在反向中，新的 `GraphTask` 会以更大的 `reentrant_depth_` 入队，在深度未到上限时继续驱动，超过上限则通过 `add_thread_pool_task`（`:1825`）交给线程池。

下面的片段在 `y` 的 hook 中触发 `inner.backward()`（`inner` 图在 hook 外提前建好），并检查 `set_multithreading_enabled(False)` 的行为：

```python
import torch

print("threads:", torch.get_num_threads(), "interop:", torch.get_num_interop_threads())
x = torch.tensor([2.0], requires_grad=True)
y = x * x
z = torch.tensor([3.0], requires_grad=True)
inner = z * z
fired = []

def hook(grad):
    if not fired:
        fired.append(True)
        inner.backward()
        print("nested z.grad:", z.grad.tolist())
    return grad

y.register_hook(hook)
y.backward()
print("outer x.grad:", x.grad.tolist(), "nested fired:", bool(fired))

a = torch.tensor([1.0], requires_grad=True)
b = a * 2.0
c = a * 3.0
order = []
b.register_hook(lambda g: order.append("b") or g)
c.register_hook(lambda g: order.append("c") or g)
with torch.autograd.set_multithreading_enabled(False):
    (b + c).backward()
print("multithreading disabled, order:", order, "a.grad:", a.grad.tolist())
```

本机实测输出：

```text
threads: 4 interop: 4
nested z.grad: [6.0]
outer x.grad: [4.0] nested fired: True
multithreading disabled, order: ['c', 'b'] a.grad: [5.0]
```

`torch.autograd.set_multithreading_enabled(False)` 在本机存在且可作上下文管理器；官方文档说明它主要改变加速器反向的执行线程（关闭时在调用线程执行），对 forward-mode AD 不适用。CPU-only 路径上，实测 hook 顺序仍由 `sequence_nr` 决定为 `['c', 'b']`；CUDA/多设备下是否以及如何改变跨设备调度属于 `guided`，需要 GPU 环境验证。reentrant 路径还需要注意：嵌套反向会增加深度和栈/线程资源，hook 中不要无限递归地再触发反向；若嵌套图依赖外层图的保存张量，要显式管理 `retain_graph`，否则会在嵌套结束时释放外层还要用的值。

## 对比与取舍

| 机制 | 作用 | 代价 / 限制 | 何时使用 |
|---|---|---|---|
| 默认 `backward()` | 一次反向，结束后释放 saved tensors | 同一图不能再次反传 | 正常训练循环 |
| `retain_graph=True` | 保留 saved tensors 与图 | 内存占用更高，重复反传继续累加 `.grad` | 确实要二次反传或调试 |
| `autograd.grad` | 返回指定 inputs 的梯度元组 | 不写 `.grad`；默认同样释放图 | 求子集梯度、梯度裁剪、高阶导 |
| `saved_tensors_hooks` | 拦截保存/恢复张量 | hook 有额外开销，`pack/unpack` 要可逆 | 统计、卸载、重算（Ch 11） |
| `set_multithreading_enabled(False)` | 关闭加速器多线程反向 | 线程局部设置；CPU 路径本来就单线程驱动 | 复现性调试、设备 hook 顺序控制 |

## 踩雷集锦

1. **把 `retain_graph=True` 当默认修复**：错误直觉是「报第二次反传错误就加 `retain_graph=True`」。实测保留图后第二次 `.backward()` 会把 `x.grad` 从 `[4.0]` 变成 `[8.0]`，还保留了 saved tensors；如果目标只是取多个输入的梯度，应使用一次 `autograd.grad(loss, inputs)`，并在需要时明确清零 `.grad`。
2. **在反传前原地改参与保存的张量**：错误直觉是「在 `no_grad` 里改叶子就没问题」。实测 `x.mul_(2.0)` 把版本从 0 推到 1，随后旧图反传报 `version 1; expected version 0`。前向和反传之间避免修改被保存张量；必须修改时先完成反传或重建前向图。
3. **把 `autograd.grad` 当成 `.backward` 的别名**：错误直觉是「`grad()` 也会写 `.grad`」。实测 `torch.autograd.grad(y, x)` 返回 `[4.0]`，而 `x.grad` 仍是 `None`；它默认也不保留图。需要优化器更新时用 `.backward()`，需要返回值时用 `grad()`。
4. **依赖跨分支 hook 的执行先后**：错误直觉是「注册顺序就是反向执行顺序」。实测两条支路的 hook 先执行序列号更大的 `b`，而不是注册更早的 `a`；带上 `set_multithreading_enabled(False)` 也没有把 CPU 分支顺序改成注册顺序。hook 应只做局部、与顺序无关的统计或裁剪；不要用 hook 顺序协调跨支路状态。
5. **把 `interop` 线程数当成 autograd worker 数**：错误直觉是「`get_num_interop_threads()==4` 表示反传用了 4 个 autograd 线程」。源码显示 CPU-only 时引擎不创建设备 worker（`engine.cpp:1795`），由调用线程驱动；interop 线程池是另一套算子级并行机制。设备 worker 的实测需要 GPU，标 `guided`。
6. **把 `inference_mode` 当 `no_grad` 的更快写法随意混用**：错误直觉是「两者都关梯度，可以互换」。实测 inference tensor 离开上下文后调用 `requires_grad_(True)` 报错；它被带进需要保存张量的 autograd 计算还会报 `Inference tensors cannot be saved for backward`。`no_grad` 创建的普通张量可以之后再参与训练，`inference_mode` 只用于纯推理边界（Ch 28 详述）。

## 进阶：再往深一层

### `GraphTask` 的后处理与回调

`GraphTask::mark_as_completed_and_run_post_processing`（`engine.cpp` 中 `GraphTask` 方法段）会在所有节点完成后运行 final callbacks、整理 captured grads，并同步调用方/叶子的 accelerator streams。本章只覆盖 CPU 路径；CUDA 的 stream 同步、跨设备事件等待与 `exec_post_processing` 中的 CUDA Graph capture 分支都属于 `guided`，源码位置在 `graph_task.h` 的 `caller_current_streams_` 与 `engine.cpp` 的 `exec_post_processing`。把这一层放在脑中有助于理解为什么 Ch 20 会说「`.item()` 或同步点会打断异步流水线」。

### 部分执行与 `ExecInfo`

`autograd.grad(outputs, inputs)` 不一定需要整张图的所有节点。`GraphTask::exec_info_` 记录每个节点是否 `needed_`，`init_to_execute` 在 `graph_task.h:141` 附近根据 outputs 与 `min_topo_nr` 标记可执行子图；`evaluate_function` 会跳过不需要执行的节点。这个机制是 `autograd.grad` 比「先 `.backward()` 再读全部 `.grad`」更合适的底层原因之一，也是 Ch 11 checkpoint 只重算局部子图时的执行基础。

### CPU 线程数、interop 与 autograd

在本机基线上，`torch.get_num_threads() == 4`、`torch.get_num_interop_threads() == 4`。`get_num_threads()` 主要影响矩阵乘等算子内部的并行分块，和 `torch.autograd` 的节点级调度不是同一个维度；`get_num_interop_threads()` 也不等于引擎 worker 数。若要研究反向性能，先在单线程下建立确定性基线，再分别调整 intra-op 线程与观察 `torch.profiler` 中的 backward 事件；不要用 `nproc=8` 或 interop 数字推断 autograd 并行度。

## 动手练习

1. 修改 `09_01_graph_structure.py`，把 `y = a + b` 改成 `y = a * b`，比较 `y.grad_fn`、两个 `next_functions` 和 `sequence_nr`；`x.grad` 的公式是什么？用链式法则手算验证。
2. 构造 `x` 被三个分支使用的图，分别用 `.backward()` 和一次 `torch.autograd.grad` 取三个中间节点的梯度；观察 `AccumulateGrad` 的边数如何变化，以及 `retain_graph=True` 前后 `.grad` 的差异。
3. 在 `09_02_retain_and_saved.py` 中把 `retain_graph=True` 改成 `False` 对第二次 `backward()` 的影响去掉，再给 `saved_tensors_hooks` 的 `pack` 增加一个 `print(id(t))`，观察一个张量被保存了几次。
4. 把 `09_03_versions_threads_inference.py` 的 `with torch.no_grad(): x.mul_(2.0)` 改成 `x.mul_(2.0)`（在 grad mode 下对叶子 in-place），记录新的错误；再改成在前向之前修改，说明为什么版本检查不触发。
5. 在 `09_03` 的 reentrant 示例里，让 hook 每次触发两次嵌套 `inner.backward()`，观察第二次是否因图释放报错；然后只保留一次并加 `retain_graph=True`，比较行为。用 `torch.autograd.set_multithreading_enabled(False)` 包住外层反传，记录是否改变当前 CPU 路径的 hook 顺序。

## 本章重点整理

- Autograd 引擎把一次反传建模为 `GraphTask`：`compute_dependencies` 为每个节点的输入边计数，`not_ready_` 缓存未齐梯度，`ReadyQueue` 调度就绪节点。
- 反传不是朴素递归遍历；共享子图通过依赖计数等待所有梯度边到齐，`AccumulateGrad` 统一累积叶子梯度；`sequence_nr` 决定同层就绪节点优先级，`AccumulateGrad` 为 `UINT64_MAX`。
- `evaluate_function` 执行节点后，默认（`keep_graph=False`）调用 `release_variables()` 释放 saved tensors；默认图只能反传一次，`retain_graph=True` 保留图但提高内存并允许 `.grad` 继续累加。
- `saved_tensors_hooks` 把保存/取回张量的边界暴露出来，是 Ch 11 重算和检查显存占用的基础。
- 版本计数保护 saved tensors：`no_grad` 中的 in-place 仍会推进版本并在旧图反传时报错；`.data` 绕过版本检查会产生静默错误（Ch 08）。
- CPU-only 时 autograd 由调用线程驱动，`get_num_threads()` 与 `get_num_interop_threads()` 不是 autograd worker 数；加速器 worker 线程、CUDA stream 同步与重入的跨设备部分为 `guided`。

## 自我检核

- [ ] 能不用看源码，画出 `x -> a, x -> b, a+b -> y` 的依赖计数与 `AccumulateGrad` 边的数量，并解释为什么先执行 `b` 而不是 `a`。
- [ ] 能说出 `GraphTask` 中 `dependencies_`、`not_ready_`、`keep_graph_`、`cpu_ready_queue_` 各自解决什么问题。
- [ ] 能解释 `retain_graph=True` 为什么既允许第二次反传又增加内存，并说明它和 `autograd.grad` 默认行为的关系。
- [ ] 遇到 `one of the variables needed for gradient computation has been modified by an inplace operation` 时，能从版本计数、保存张量和 in-place 操作三者的时间顺序定位问题。
- [ ] 能区分 CPU 路径的 `thread_main` 驱动、`get_num_interop_threads()`、`get_num_threads()` 和加速器 worker 线程，不会把四者混成一个数字。
- [ ] 能解释一次 reentrant backward 会在 `worker_device`、`GraphTask.reentrant_depth_` 和线程池之间经历什么，并说明为什么 hook 中嵌套反传要控制深度与图生命周期。

## 延伸阅读

- **[Autograd mechanics — PyTorch 2.16 文档](https://docs.pytorch.org/docs/2.16/notes/autograd.html)**
  - **读哪里**：「Saved tensors」「Graph retaining」「Multithreaded Autograd」「Concurrency on CPU」「Non-determinism」「Backward Hooks execution」几节；先对照本章的 `keep_graph_` 和 `saved_tensors_hooks`，再读多线程与 hooks。
  - **能学到什么**：官方对保存张量释放、重复反传、线程/非确定性与 hook 顺序的说明；本章实测的 `retain_graph` 报错和 `AccumulateGrad` 顺序都能在这里找到规则依据。
  - **前提知识**：Ch 08 的 VJP、`grad_fn`、叶子与版本计数。

- **[`torch.autograd.backward` 文档 — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.backward.html)**
  - **读哪里**：`retain_graph`、`create_graph`、`grad_tensors` 参数说明，以及 `create_graph=True` 可能造成引用环的 note。
  - **能学到什么**：`.backward()` 与 `autograd.grad()` 的参数差异；为什么高阶导更适合用 `autograd.grad`（Ch 10）。
  - **注意**：文档中 CUDA stream 的说明属于本机无 GPU 的 `guided` 部分，不能拿 CPU 输出替代设备验证。

- **[`torch.autograd.set_multithreading_enabled` 文档 — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.grad_mode.set_multithreading_enabled.html)**
  - **读哪里**：整页很短；重点读「When mode=False, backward runs on the calling thread」和「does not apply to forward-mode AD」两句。
  - **能学到什么**：为什么这是一个线程局部的调试开关，而不是设置引擎 worker 数；在本机 CPU-only 上它能调用，但加速器线程切换效果需要 GPU 实测（`guided`）。
  - **关联**：本章 reentrant 与线程边界一节。

- **[PyTorch v2.16.0 `torch/csrc/autograd/engine.cpp`](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/csrc/autograd/engine.cpp)**
  - **读哪里**：`Engine::execute`（约 1472 行）、`Engine::compute_dependencies`（约 1404 行）、`Engine::evaluate_function`（约 1205 行）、`Engine::thread_main`（约 577 行）、`Engine::start_device_threads`（约 1779 行）。
  - **能学到什么**：把本章的流程图落到真实 C++ 控制流：依赖递减、`release_variables()`、`add_thread_pool_task` 和 accelerator 线程创建；读 `engine.h:87` 可对照 `ReadyQueue` 的优先队列比较器。
  - **前提知识**：基本 C++、`Node`/`Edge` 概念和本章的 `GraphTask` 字段表。

下一章从「引擎怎样跑」转到「怎样在图上插入观察与自定义节点」：hooks、高阶导与 `autograd.Function`。

→ [Ch 10 hooks、高阶梯度与自定义 autograd.Function](./10-hooks-higher-order-and-function.md)
