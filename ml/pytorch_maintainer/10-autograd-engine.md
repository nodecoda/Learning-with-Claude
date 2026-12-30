# Ch 10 — Autograd 引擎

> **目标**：读懂一次 `backward()` 在 C++ 里如何变成 `GraphTask`、依赖计数、`ReadyQueue`、`NodeTask`、worker 循环与 `evaluate_function`；理解 `AccumulateGrad`、hooks、错误传播和 reentrant 反向执行，并能用 CPU 实验验证执行顺序与重入行为。
> **环境/基线**：源码依据为 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80`，2026-12-22）；运行输出来自 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，Linux x86_64，无 GPU）。源码行号按 `/data/pytorch` 核对，运行输出明确来自 wheel 2.16。
> **前置**：[Ch 09](./09-autograd-graph-model.md)。

## 10.1 为什么维护者关心

Ch 09 解释了图“长什么样”：Node、Edge、SavedVariable。但一次 `backward()` 还要回答动态问题：

- 从哪个节点开始？哪些节点不需要执行（例如 `autograd.grad` 只关心部分输出的路径）？
- 一个节点有多个上游时，什么时候才算“输入梯度齐了”？
- CPU-only 进程是否真的会启动 worker 线程？多个线程如何避免读写同一个 `InputBuffer`？
- 节点的执行顺序由什么决定？为什么 `AccumulateGrad` 经常第一时间执行？
- 反向里再次调用 `backward()`/`autograd.grad` 为什么不会立刻死锁？
- 一个节点抛异常时，其他已经入队的任务如何停止？错误如何从 `Future` 传回 Python？

维护者改 autograd 引擎时的风险远高于改一个算子的公式：错误可能表现为偶发挂起、梯度少加一次、异常被吞、TSAN 竞争，或只在 CUDA 多 stream 下出现。理解 `GraphTask`/`ReadyQueue`/`thread_main`/`evaluate_function` 的分工，是读 `torch/csrc/autograd/engine.cpp` 和写并发回归测试的前提。

## 10.2 先建立直觉

把一次 `backward()` 拆成五个角色：

```text
        Engine::execute(root_edges, inputs, keep_graph, create_graph)
                              │
                              ▼
        ┌──────────────── GraphTask ────────────────┐
        │ outstanding_tasks_   has_error_            │
        │ dependencies_        not_ready_            │
        │ exec_info_           captured_vars_        │
        │ cpu_ready_queue_     future_result_        │
        └───────────────────────────────────────────┘
                              │
              compute_dependencies() 预先数每个 Node 的上游依赖
                              │
                              ▼
                    ReadyQueue（按优先级取 NodeTask）
                              │
                    worker: thread_main()
                              │
                    evaluate_function()
                      ├─ call pre hooks
                      ├─ call Node::apply()（算局部梯度）
                      ├─ call post hooks
                      ├─ 递减 next Node 的 dependency
                      └─ 把梯度写入 InputBuffer；ready 就 push
                              │
                              ▼
                    AccumulateGrad（leaf sink）
                              │
                              ▼
                 GraphTask::completed() → Future 完成
```

核心思想是：**图的拓扑在准备阶段已经确定，运行时是一个带依赖计数的任务队列**。`GraphTask` 不是 Tensor 图本身，而是一次反向执行的元数据与调度状态；Node/Edge 图则在 Ch 09 的 `grad_fn` 里。

## 10.3 `GraphTask`、`NodeTask` 与 `ReadyQueue`

### 10.3.1 `GraphTask` 的字段

`torch/csrc/autograd/graph_task.h:18` 定义了 `GraphTask`。最关键字段：

| 字段 | 行号 | 作用 |
|---|---|---|
| `outstanding_tasks_` | `:19` | 已入队但未完成的任务计数；归零表示本 GraphTask 完成 |
| `has_error_` | `:22` | 任一 worker 抛错后置位，其他 worker 检查后停止执行新节点 |
| `keep_graph_` | `:25` | 传给 `evaluate_function`，决定是否释放 SavedVariable |
| `dependencies_` | `:31` | `unordered_map<Node*, int>`，Node 还需要多少个上游梯度才 ready |
| `not_ready_` | `:30` | `unordered_map<Node*, InputBuffer>`，已到达但依赖未齐的输入缓冲区 |
| `nodes_in_graph_` | `:34` | 本次任务涉及的节点集合，用于调试/查询 |
| `exec_info_` | `:122` | 当调用 `autograd.grad` 或指定 `inputs` 时，记录哪些节点/路径需要执行 |
| `captured_vars_` | `:126` | `autograd.grad` 要返回的捕获梯度 |
| `future_result_` | `:190` | 完成/异常传播的 Future；`Engine::execute` 在最后 `wait()` |
| `exit_on_error_` | `:179` | 收到第一个异常时是否立刻终止本任务 |

`GraphTask` 的构造函数在 `torch/csrc/autograd/engine.cpp:715`，初始化 `keep_graph_`、`graph_roots_`、`reentrant_depth_`、`cpu_ready_queue_`、`future_result_` 与线程局部状态（grad mode）。

`GraphTask` 的 `completed()` 只有两行（`torch/csrc/autograd/engine.cpp:734`）：`outstanding_tasks_ == 0`，或在 `exit_on_error_` 且 `has_error_` 时提前结束。`mark_as_completed_and_run_post_processing()`（`torch/csrc/autograd/engine.cpp:739`）用 `future_completed_.exchange(true)` 保证只有一个线程执行 post-processing，然后 `future_result_->markCompleted(vars)` 或 `setErrorIfNeeded(...)`。

### 10.3.2 `NodeTask`

`torch/csrc/autograd/engine.h:52` 的 `NodeTask` 是队列中的真正工作单元：

```cpp
struct NodeTask {
  std::weak_ptr<GraphTask> base_;
  c10::intrusive_ptr<Node> fn_;
  InputBuffer inputs_;
  bool isShutdownTask_;
};
```

- `base_` 用 `weak_ptr` 指向 `GraphTask`，避免队列任务延长整个任务的寿命；worker pop 后 `task.base_.lock()`，若已过期就跳过（`torch/csrc/autograd/engine.cpp:603`）。
- `fn_` 是待执行的 `Node`，即 `grad_fn` 或 `AccumulateGrad`。
- `inputs_` 是该节点各输入槽已经收到的梯度缓冲区。
- `isShutdownTask_` 是 Engine 析构时发给设备线程的退出标记，不是业务任务。

### 10.3.3 `ReadyQueue` 的优先级规则

`torch/csrc/autograd/engine.h:87` 的 `ReadyQueue` 内部是：

```cpp
std::priority_queue<NodeTask, std::vector<NodeTask>, CompareNodeTaskTime> heap_;
```

比较器 `CompareNodeTaskTime`（`torch/csrc/autograd/engine.h:91`）给出的顺序是：

1. shutdown task 最先；
2. 空 `fn_` 的 dummy task 次之；
3. 相同 `reentrant_depth` 时，`sequence_nr` 较大的节点先执行；
4. 不同 `reentrant_depth` 时，深度较小的节点先执行。

为什么用 `sequence_nr`？`torch/csrc/autograd/node.h:355` 的注释说明：序列号在 forward 侧随 Node 构造递增，backward 时让“后构造的节点”（更靠近输出）先执行；`AccumulateGrad` 被显式设置为 `UINT64_MAX`（`torch/csrc/autograd/functions/accumulate_grad.cpp:86`），因此只要依赖满足就会尽快执行。注意 `sequence_nr` 是 thread-local 的，跨线程构造的节点不保证全局顺序，这也是多线程 autograd 下不能假设单线程序列的根源。

`ReadyQueue::push` 在 `torch/csrc/autograd/engine.cpp:236`：持锁、`outstanding_tasks_` 加一、压堆、通知一个等待线程。`ReadyQueue::pop` 在 `torch/csrc/autograd/engine.cpp:264`：等待 `heap_` 非空，取堆顶并弹出。`push`/`pop` 成对更新任务的“未完成”计数，这是 `completed()` 能否可靠判断的关键。

## 10.4 Engine 执行流：从 `execute` 到 `evaluate_function`

### 10.4.1 `Engine::execute` 的准备阶段

`torch/csrc/autograd/engine.cpp:1491` 的 `Engine::execute` 做四件事：

1. 校验输出梯度（`validate_outputs`）与 `accumulate_grad`/`create_graph` 的约束；
2. 初始化当前线程的 `local_ready_queue`，并决定 `not_reentrant_backward_call = worker_device == NO_DEVICE`（`:1530`）；
3. 创建 `GraphTask`，设置 `reentrant_depth`（`:1540`）、`keep_graph`、`grad_mode` 和 `cpu_ready_queue`；
4. 通过 `compute_dependencies`（`:1423`）遍历图，给每个上游 Node 的 `dependencies_` 计数；若有 `outputs`（`autograd.grad` 指定输入），再调用 `GraphTask::init_to_execute`（`:1886`）填充 `exec_info_`。

`compute_dependencies` 的逻辑很直接：从 root 出发，对每条有效 `next_edge`，把 `dependencies[next_ptr] += 1` 并记录节点；这就是“一个 Node 要等所有上游 producer 都送完梯度”才入队的依据。`init_to_execute` 则从 outputs 反向标记 `needed_`/`captures_`，让 `evaluate_function` 在节点不需要执行时跳过计算，但仍可运行必要的 tensor pre-hook 与捕获逻辑。

### 10.4.2 CPU 不启动额外 worker 线程

`Engine::execute_with_graph_task`（`torch/csrc/autograd/engine.cpp:1629`）根据 `worker_device` 分两种路径：

- **CPU-only 新调用**：`worker_device == NO_DEVICE`，引擎 `set_device(CPU_DEVICE)`，把 roots 放进 `local_ready_queue`，然后直接调用 `thread_main(graph_task)`（`:1652-1658`）。**没有后台 CPU worker 线程**；调用 `backward()` 的线程就是 CPU worker。
- **已有 worker/设备线程中的调用**：进入 reentrant 分支（`:1665`），详见 10.6。

`Engine::start_device_threads` 在 `torch/csrc/autograd/engine.cpp:1798` 计算非 CPU 设备数量；`:1815` 在 `num_devices == 0` 时直接返回，所以纯 CPU 环境不会创建 `pt_autograd_*` 线程。CUDA/XLA 设备线程是长期运行线程，一个设备一个队列；CPU ready queue 属于每个 GraphTask，由调用线程驱动。

### 10.4.3 `thread_main`：worker 的循环

`Engine::thread_main` 在 `torch/csrc/autograd/engine.cpp:577`。注释（`:561-576`）列出三种调用者：

1. 设备线程：`graph_task == nullptr`，长期 spin，直到 Engine 析构收到 shutdown task；
2. 用户/调用线程：同步执行当前 GraphTask，直到 `future_result_->completed()`；
3. reentrant 调用：执行嵌套 GraphTask，完成后返回。

循环体（`:586-668`）做：

1. `local_ready_queue->pop()` 取 `NodeTask`；
2. 若 `isShutdownTask_`，退出；
3. 若 `task.fn_` 存在且 `!local_graph_task->has_error_`，设置 `ThreadLocalStateGuard`，构造 `GraphTaskGuard` 和 `NodeGuard`，调用 `evaluate_function`；
4. 捕获 `std::exception& e`，调用 `thread_on_exception`（`:638-640`）设置错误；
5. 递减 `outstanding_tasks_`；
6. 若 `completed()`，执行 post-processing，并通知 graph owner 的队列，避免 owner 在 `pop()` 上睡死（`:649-666`）。

`NodeGuard`（`torch/csrc/autograd/node.h:50`）把当前执行的 Node 写入 thread-local `get_current_node()`；`GraphTaskGuard`（`torch/csrc/autograd/engine.cpp:393`）让 `queue_callback()` 等内部 API 找到当前 GraphTask。profiler 中看到的 `autograd::engine::evaluate_function: <name>` 就是 `:628` 的 `RECORD_FUNCTION`。

### 10.4.4 `evaluate_function`：节点执行的九个动作

`torch/csrc/autograd/engine.cpp:1224` 的 `evaluate_function` 是理解引擎的核心。按控制流读：

1. **流同步**（`:1242-1261`）：CUDA 等 accelerator 上，按 `InputBuffer` 记录的 ready event 等待上游 stream；CPU 直接跳过。
2. **过滤与捕获**（`:1263-1298`）：若 `exec_info_` 非空，检查 `needed_`；对 `captures_` 记录 `captured_vars_`；不需要执行的节点在必要时跑 tensor pre-hook 后提前返回。
3. **调用函数**（`:1300`）：`call_function`（`:1116`）负责 pre-hooks、`fn(...)`、梯度校验、post-hooks。
4. **释放 SavedVariable**（`:1303-1305`）：若 `!keep_graph_`，调用 `fn.release_variables()`，对应 Ch 09 的生命周期。
5. **零输出返回**（`:1308-1316`）：像 `AccumulateGrad` 这样的 sink 返回空梯度列表，不继续传播，但仍记录 leaf stream。
6. **anomaly NaN 检查**（`:1318-1331`）：异常模式下检查输出梯度是否含 NaN。
7. **锁 GraphTask**（`:1335`）：下面修改 `dependencies_`/`not_ready_` 需要互斥。
8. **遍历每个输出的 next_edge**（`:1336-1407`）：找到上游 Node，递减 dependency；若归零则 `is_ready=True`；把当前输出梯度送进上游的 `InputBuffer`；ready 则 push `NodeTask`，否则留在 `not_ready_`。
9. **fan-in 累加**（`InputBuffer::add`，`torch/csrc/autograd/input_buffer.cpp:350`）：同一输入槽收到第二个梯度时，非 accelerator 分支直接调用 `accumulate`（`:382`）；多路径梯度就在这里求和，最后交给 `AccumulateGrad`。

`call_function` 的细节（`:1116-1186`）也值得逐行看：

- `call_tensor_pre_hooks`（`:907`）先跑 Tensor 级 pre-hook 与 `retains_grad` hook；
- `call_pre_hooks`（`:900`）再跑 Node 级 pre-hook；
- 若 `!keep_graph_`，先 `will_release_variables()` 做释放前检查；
- 执行 `fn(std::move(inputs))`；
- `validate_outputs` 校验梯度形状/设备/布局；
- 若存在 post-hook，先把输入复制一份（`inputs_copy`），再执行 node 并调用 `call_post_hooks`（`:917`）。

post-hook 存在时输入要多保留一份引用，这个 refcount 会影响 `AccumulateGrad` 是否可以“偷走”梯度而不是 clone；源码注释（`:1156-1171`）明确提醒改这段逻辑必须同步检查 `accumulate_grad.cpp`。

## 10.5 `AccumulateGrad`、hooks 与错误处理

### 10.5.1 `AccumulateGrad` 是 leaf 的 sink

`torch/csrc/autograd/functions/accumulate_grad.cpp:86`：

```cpp
AccumulateGrad::AccumulateGrad(Variable variable_)
    : Node(/*sequence_nr=*/UINT64_MAX), variable(std::move(variable_)) {
```

它的 `apply()`（`:97`）做：

- 检查 `!variable.grad_fn()`，防止 leaf 被移动到图内部；
- 取 `variable.mutable_grad()`；
- 调用 `AccumulateGrad_apply_impl`，根据 `num_expected_refs`、现有 grad、layout contract 决定“偷走新梯度”“克隆后赋值”或“in-place 相加”；
- 执行 `tensor_post_acc_grad_hooks()`（`:120`）；
- 返回空列表，不再向后传播。

`torch/csrc/autograd/functions/accumulate_grad.h:69` 的注释描述了“Gradient Layout Contract”：新建 grad 时尽量保持与变量一致的非重叠稠密 stride，否则 row-major；已有 grad 时默认原地 `+=`。这不是纯优化细节：某些优化器/分布式 reducer 对 grad layout 有假设，改 layout 策略需要跑性能与生态测试。

### 10.5.2 Hooks 在引擎里的位置

引擎内部有三类 hook 点：

- **tensor pre-hook**：`call_tensor_pre_hooks`（`torch/csrc/autograd/engine.cpp:907`），包含用户 `Tensor.register_hook` 与 `retains_grad` hook；
- **Node pre-hook / post-hook**：`call_pre_hooks`（`:900`）与 `call_post_hooks`（`:917`），由 C++ Node 或引擎内部注册；
- **AccumulateGrad 之后**：`AccumulateGrad::apply` 的 `tensor_post_acc_grad_hooks()`（`torch/csrc/autograd/functions/accumulate_grad.cpp:120`），以及 GraphTask 的 final callbacks（`torch/csrc/autograd/graph_task.h:192`，在 `torch/csrc/autograd/engine.cpp:766` 的 `exec_post_processing` 中执行）。

Python 侧 `register_hook`、`register_multi_grad_hook`、`torch.autograd.Function` 的 `PyNode` 包装和 functorch hooks 会把这些能力组合起来，细节放到 [Ch 11](./11-python-autograd-functorch-and-hooks.md)。本章要记住的是：**hook 也在 `evaluate_function` 的同步执行路径里，hook 抛异常同样走 `thread_on_exception`**。

### 10.5.3 错误处理：停止后续任务并传回 Future

错误路径可以概括为：

1. `thread_main` 捕获节点/hook 抛出的 `std::exception`（`torch/csrc/autograd/engine.cpp:638`），调用 `thread_on_exception`（`:704`）；
2. `thread_on_exception` 调用 `graph_task->set_exception(std::current_exception(), fn)`；
3. `GraphTask::set_exception`（`:891`）通过 `set_exception_without_signal` 把 `has_error_` 置为真，并在首次完成时执行 `future_result_->setError(eptr)`；
4. 其他 worker 在下一次循环看到 `has_error_`，跳过新节点（`:612`）；
5. `GraphTask::completed()` 在 `exit_on_error_ && has_error_` 或 `outstanding_tasks_ == 0` 时完成；`Engine::execute` 最后 `future_result_->wait()`（`:1612`），`future->value()` 重新抛出异常。

实测一个自定义 `Function.backward` 抛错：

```python
import torch
from torch.autograd import Function

class Boom(Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()
    @staticmethod
    def backward(ctx, grad):
        raise RuntimeError("boom from custom backward")

x = torch.tensor(1.0, requires_grad=True)
try:
    Boom.apply(x).backward()
except Exception as exc:
    print("caught:", type(exc).__name__ + ":", exc)
```

输出：

```text
caught: RuntimeError: boom from custom backward
```

这里的异常类型和消息都被保留，不会变成笼统的“autograd failed”。注意：多线程下其他已经在执行的节点可能已经产生副作用；`has_error_` 只能阻止后续被 worker 取走的新节点，不能回滚已完成的 `AccumulateGrad` 累加。因此测试错误处理时，不能假设“任何节点失败后所有 `.grad` 都保持原样”。

## 10.6 Reentrant 反向：在 worker 里再次启动引擎

### 10.6.1 问题是什么

`Engine::thread_main` 的注释说明：CPU/GPU worker 既可能是“调用线程”，也可能是正在处理某个 GraphTask 的设备线程。如果在节点 backward 里再次调用 `backward()`/`autograd.grad()`：

- 外层的调用线程需要阻塞，等待内层完成；
- 如果它仍然占着唯一的 worker，内层任务就没人执行，形成死锁；
- 如果设备线程池被耗尽，也需要能创建/唤醒替代线程。

源码在 `torch/csrc/autograd/engine.cpp:148-176` 的 `Note [Reentrant backwards]` 把方案讲得很清楚：当前线程阻塞时，从线程池唤醒一个线程来完成原本排给它的任务；若没有可用线程则创建新线程；新线程复用同一 `ReadyQueue`；任务完成后再通知等待的线程。

### 10.6.2 实现分支

`Engine::execute` 在创建 `GraphTask` 时计算 `reentrant_depth`：

```cpp
/* reentrant_depth */ not_reentrant_backward_call ? 0 : total_depth + 1
```

见 `torch/csrc/autograd/engine.cpp:1540-1545`。`execute_with_graph_task`（`:1665-1698`）在 `worker_device != NO_DEVICE` 时：

- 先把新 GraphTask 的 owner 设为当前 worker；
- 若 `current_depth >= max_recursion_depth_`，调用 `add_thread_pool_task(graph_task)`，由 `reentrant_thread_init`（`:676`）的线程池 worker 执行；
- 否则 `++total_depth; ++current_depth; thread_main(graph_task);`，在当前线程递归驱动内层任务。

`MAX_DEPTH = 60`（`torch/csrc/autograd/engine.h:38`）的注释解释了原因：TSAN 的死锁检测对单线程持有过多锁敏感，深度到 60 就切换到新线程更安全。`max_recursion_depth_` 是 `Engine` 成员（`torch/csrc/autograd/engine.h:257`）；`ThreadPoolShared`（`torch/csrc/autograd/engine.h:259`）维护 `num_workers_`、条件变量和 `graphtasks_queue_`。

### 10.6.3 实测：backward 里嵌套 `autograd.grad`

```python
import torch
from torch.autograd import Function

class Nested(Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2
    @staticmethod
    def backward(ctx, grad):
        with torch.enable_grad():
            z = torch.tensor(3.0, requires_grad=True)
            (inner,) = torch.autograd.grad(z * z, z)
        print("  nested grad inside backward:", inner.item())
        return grad * 2

x = torch.tensor(2.0, requires_grad=True)
Nested.apply(x).backward()
print("x.grad:", x.grad)
```

输出：

```text
  nested grad inside backward: 6.0
x.grad: tensor(2.)
```

为什么这里必须 `torch.enable_grad()`？进入 `backward` 时 autograd 默认把 grad mode 关掉（防止在反向中意外构图）；不重新开启的话，`z * z` 不会建立 `grad_fn`，`autograd.grad` 会报 “does not require grad”。这同时说明 reentrant 不是“重入同一个 `Node::apply`”，而是**在既有 worker 线程上启动一个新的 `Engine::execute`/`GraphTask`**。

## 10.7 可跑实验：顺序、fan-in、hooks 与错误

下面是一个综合探针（CPU wheel 2.16 实测）。它把执行顺序、fan-in、hooks、异常和 reentrant 放在一个脚本里：

```python
import torch
from torch.autograd import Function

print("torch:", torch.__version__, "git:", torch.version.git_version[:12])

print("\n== graph task order ==")
actual, predicted = [], []
t = torch.tensor(1.0, requires_grad=True)
a = t.clone(); b = a.sin(); c = b.exp()
for name, tensor in [("CloneBackward0", a), ("SinBackward0", b), ("ExpBackward0", c)]:
    tensor.register_hook(lambda g, n=name: actual.append(n))
c.register_hook(lambda _: predicted.append([
    n.name().split("::")[-1]
    for n in torch._C._current_graph_task_execution_order()
]))
with torch.autograd.set_multithreading_enabled(False):
    c.backward()
print("predicted:", predicted[-1])
print("actual hooks:", actual)

print("\n== fan-in ==")
x = torch.tensor([2.0], requires_grad=True)
y = x * x + x
print("y.grad_fn:", type(y.grad_fn).__name__)
print("y.next_functions:", [
    (type(n).__name__ if n else None, i) for n, i in y.grad_fn.next_functions
])
y.sum().backward()
print("x.grad:", x.grad)

print("\n== hooks ==")
x = torch.tensor([1.0, 2.0], requires_grad=True)
a = x * 2
h1 = a.register_hook(lambda g: print("  hook a:", g) or g)
h2 = x.register_hook(lambda g: print("  hook x:", g) or g)
(a * 3).sum().backward()
print("x.grad:", x.grad)
h1.remove(); h2.remove()
```

输出（同一进程，时间地址省略）：

```text
torch: 2.16.0+cpu git: 3136e671b665

== graph task order ==
predicted: ['ExpBackward0', 'SinBackward0', 'CloneBackward0', 'AccumulateGrad']
actual hooks: ['ExpBackward0', 'SinBackward0', 'CloneBackward0']

== fan-in ==
y.grad_fn: AddBackward0
y.next_functions: [('MulBackward0', 0), ('AccumulateGrad', 0)]
x.grad: tensor([5.])

== hooks ==
  hook a: tensor([3., 3.])
  hook x: tensor([6., 6.])
x.grad: tensor([6., 6.])
```

读法：

- `predicted` 是在输出 `c` 的 hook 里调用 `_current_graph_task_execution_order()` 得到的静态执行顺序；必须配合 `set_multithreading_enabled(False)`，否则引擎会在 `torch/csrc/autograd/engine.cpp:492` 直接拒绝（该 API 只用于单线程调试）。
- `actual hooks` 是各节点运行时真实触发顺序；`ExpBackward0 → SinBackward0 → CloneBackward0` 与预测一致。预测里多出的 `AccumulateGrad` 是 leaf `t` 的 sink，hook 列表没有挂到它上面。
- `fan-in` 中 `y` 是 `AddBackward0`，两个上游分别是 `MulBackward0` 与 leaf 的 `AccumulateGrad`；`x.grad = 5` 来自 `2x + 1`，由 `InputBuffer` 在 `AccumulateGrad` 输入槽求和。
- `hook a` 收到 `3`（`a * 3` 的上游梯度），`hook x` 收到 `6`，说明 hook 在节点级梯度链上按连接顺序执行；`hook a` 可以修改梯度再传给上游，`hook x` 看到的是修改后的结果。

错误与 reentrant 的实测输出（使用 10.5.3 和 10.6.3 的代码）：

```text
caught: RuntimeError: boom from custom backward
  nested grad inside backward: 6.0
x.grad: tensor(2.)
```

再用 `torch.profiler` 观察 reentrant 的时间嵌套（CPU 单次实测；时间为相对微秒，每次会有波动）：

```python
import torch
from torch.profiler import profile, ProfilerActivity

class Nested(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2
    @staticmethod
    def backward(ctx, grad):
        with torch.enable_grad():
            z = torch.tensor(3.0, requires_grad=True)
            (inner,) = torch.autograd.grad(z * z, z)
        return grad * 2

x = torch.tensor(2.0, requires_grad=True)
y = Nested.apply(x)
with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
    y.backward()
base = min(e.time_range.start for e in prof.events())
for e in prof.events():
    if "evaluate_function" in e.name:
        print(e.name, "start_us=%.1f end_us=%.1f" % (e.time_range.start - base, e.time_range.end - base))
```

实测输出（过滤掉 profiler 的 USDT 日志；微秒数随运行变化）：

```text
autograd::engine::evaluate_function: NestedBackward start_us=106.0 end_us=359.4
autograd::engine::evaluate_function: MulBackward0 start_us=233.5 end_us=301.9
autograd::engine::evaluate_function: torch::autograd::AccumulateGrad start_us=309.7 end_us=310.4
autograd::engine::evaluate_function: torch::autograd::AccumulateGrad start_us=364.4 end_us=385.5
```

`MulBackward0`（内层 `z*z`）与其 `AccumulateGrad` 的时间区间落在 `NestedBackward` 的 `106.0–359.4` 内，说明内层 `autograd.grad` 确实在外层 worker 执行期间重入了引擎；外层随后完成自己的 `AccumulateGrad`（`364.4–385.5`）。

## 10.8 源码落点

1. `torch/csrc/autograd/graph_task.h:18` — `GraphTask` 字段：`:19` `outstanding_tasks_`、`:22` `has_error_`、`:30` `not_ready_`、`:31` `dependencies_`、`:122` `exec_info_`、`:190` `future_result_`。
2. `torch/csrc/autograd/engine.h:52` — `NodeTask`；`:87` — `ReadyQueue` 与 `CompareNodeTaskTime`；`:131` — `Engine`；`:153` — `execute`；`:167` — `execute_with_graph_task`；`:257` — `max_recursion_depth_`。
3. `torch/csrc/autograd/engine.cpp:1224` — `evaluate_function`；`:1116` — `call_function`；`:900`/`:907`/`:917` — pre/post hooks；`:1303` — 释放 SavedVariable。
4. `torch/csrc/autograd/engine.cpp:1491` — `Engine::execute`；`:1423` — `compute_dependencies`；`:1886` — `GraphTask::init_to_execute`；`:1629` — `execute_with_graph_task`；`:577` — `thread_main`；`:676` — `reentrant_thread_init`。
5. `torch/csrc/autograd/engine.cpp:236`/`:264` — `ReadyQueue::push`/`pop`；`torch/csrc/autograd/input_buffer.cpp:350` — `InputBuffer::add`；`:382` — 多梯度累加。
6. `torch/csrc/autograd/functions/accumulate_grad.cpp:86`/`:97` — `AccumulateGrad` 构造与 `apply`；`torch/csrc/autograd/functions/accumulate_grad.h:69` — grad layout contract；`torch/csrc/autograd/node.h:355` — sequence_nr 规则。
7. `torch/csrc/autograd/engine.cpp:704` — `thread_on_exception`；`:739` — `mark_as_completed_and_run_post_processing`；`:766` — `exec_post_processing`；`:882`/`:891` — `set_exception`；`:1612` — `Future::wait`。
8. `test/test_autograd.py:5462` — `_current_graph_task_execution_order` 的上游测试；`:5459` — 要求 backward 活跃、单线程的限制说明。

## 10.9 Review / 贡献视角

**改动该放哪一层？**

- 某个算子的反向公式错误：改 `derivatives.yaml` / `FunctionsManual` / 自定义 `autograd.Function`；不要在 `engine.cpp` 加特判。
- 执行顺序或梯度累加错误：先确认 Node 的 `sequence_nr`、`next_edges`、`InputBuffer` 与 `AccumulateGrad` 的依赖；再决定是否改队列优先级。
- 并发/错误处理错误：必须同时审查 `outstanding_tasks_`、`dependencies_`、`has_error_`、`exit_on_error_` 与 `Future` 完成路径；单独改一个原子变量很容易引入竞态。
- Reentrant 或线程池：涉及 `worker_device`、`current_depth`、`total_depth`、`max_recursion_depth_`、`ThreadPoolShared` 的全局不变量；没有压力测试和 TSAN 不应动。

**Reviewer 会问什么？**

- 新逻辑是否保持 `outstanding_tasks_` 的加减配对？异常路径是否会让 GraphTask 永远不完成？
- 对 `not_ready_`/`dependencies_` 的访问是否都在 `GraphTask::mutex_` 下？`captured_vars_` 是否有竞态？
- 是否改变 `keep_graph_`/SavedVariable 释放时机？会不会破坏 `retain_graph=True` 或 `create_graph=True`？
- 是否考虑无 CPU worker 的纯 CPU 路径、CPU+GPU 混合路径、以及多设备 reentrant？
- 是否增加 `test/test_autograd.py` 的回归测试？是否有 `set_multithreading_enabled(False)` 下的确定性测试，以及异常后 `.grad` 状态的断言？
- profiler/性能是否退化？`ReadyQueue`、`InputBuffer`、`AccumulateGrad` 都在热路径，改动需要用 benchmark 和 profiler 证明。

## 10.10 踩雷集锦

- **错误直觉**：`backward()` 总会创建后台线程。  
  **正确认识**：纯 CPU 路径由调用线程直接 `thread_main`；`start_device_threads` 在无 accelerator 时直接返回。只有设备线程或 reentrant 深度达到上限时才使用/创建额外线程。

- **错误直觉**：`GraphTask` 就是 Tensor 的反向图。  
  **正确认识**：图在 Ch 09 的 `grad_fn`/`next_edges` 中；`GraphTask` 是一次执行的依赖计数、队列、错误状态和 Future。

- **错误直觉**：一个节点有多个上游，就会并发执行多次 `apply()`。  
  **正确认识**：每个 Node 只有在一个 `InputBuffer` 收集齐所有输入槽的梯度、`dependencies_` 减到 0 后才入队；fan-in 在 `InputBuffer::add` 中完成。

- **错误直觉**：`AccumulateGrad` 只是最后一步，顺序无所谓。  
  **正确认识**：它的 `sequence_nr` 是 `UINT64_MAX`，依赖满足后会优先执行；在 fan-in 场景中，它必须等所有路径的梯度到达，顺序错误会导致少加梯度。

- **错误直觉**：捕获到节点异常后，整个反向过程没有任何副作用。  
  **正确认识**：`has_error_` 只阻止后续任务；已完成节点的 `AccumulateGrad` 可能已经写入 `.grad`，测试必须按实际路径设计，必要时在调用前保存/清空 `.grad`。

## 10.11 进阶层

1. **多线程 autograd 的确定性**：`set_multithreading_enabled(False)` 会强制 CPU 任务走同一个 ready queue，`_current_graph_task_execution_order` 才能安全计算全图顺序；多线程下同一层的节点可能交错，顺序依赖需要显式同步。
2. **CUDA stream 与 event**：`evaluate_function` 开头等待 `InputBuffer` 的 ready events（`torch/csrc/autograd/engine.cpp:1244`），`exec_post_processing` 同步 `leaf_streams` 与调用者 stream。多 stream/Graph capture 下的 bug 应优先看这些代码与 Ch 12，不要只改 CPU 路径。
3. **Compiled Autograd**：`Engine::set_compiled_autograd`（`torch/csrc/autograd/engine.cpp:1723`）允许 Python/FX 编译路径替换执行器；它仍复用 `GraphTask` 的依赖/完成语义，但在 `execute` 的分支中会走专门实现（`:1571`）。
4. **分布式 autograd**：`torch/csrc/distributed/autograd` 有自己的 engine 与 `GraphTask` 生命周期，`DistEngine` 会复用/扩展依赖计数与异常传播；在改公共 `Engine` 前要检查是否影响 `test/distributed` 与 `test/test_autograd.py`。

> **guided（多设备与并发压力）**：本章实测为无 GPU、单进程 CPU wheel。CUDA/XLA 设备线程、CPU+GPU 混合 reentrant、NCCL/DistEngine、TSAN 压力测试都需要对应硬件/构建环境；未在本机实测，不伪造多设备结果。

## 动手练习

1. 把 `10.7` 的顺序探针改成 `Exp → Sin → Clone` 的分叉图，预测 hook 顺序并与 `_current_graph_task_execution_order` 对比；去掉 `set_multithreading_enabled(False)`，观察会得到什么错误。
2. 构造一个有三个上游的 fan-in，给 `AccumulateGrad` 前挂 leaf hook，确认 `InputBuffer` 先求和再调用 hook。
3. 在 `autograd.grad` 中传 `inputs=[...]`，打印 `exec_info_` 的影响：哪些节点被跳过，`captured_vars_` 什么时候被填。
4. 在 `backward` 里嵌套两层 `autograd.grad`，用 profiler 查看 `evaluate_function` 时间区间，解释 `MAX_DEPTH=60` 在更深的递归下何时触发新线程。
5. 写一个异常测试：让一个分支的 backward 在 fan-in 之前抛错，断言 Python 收到原始消息，并记录此时另一个分支的 `.grad` 是否已经写入；把结果写成 review comment。

## 本章重点整理

- `GraphTask` 保存一次反向的 dependencies、not_ready、exec_info、错误状态和 Future；`NodeTask` 是调度单元；`ReadyQueue` 是按 reentrant depth、sequence_nr 排序的优先队列。
- 纯 CPU backward 由调用线程直接执行；device thread 才长期 spin；`start_device_threads` 在无 accelerator 时不创建线程。
- `evaluate_function` 串联 stream 同步、过滤/捕获、pre-hooks、Node::apply、SavedVariable 释放、梯度校验、post-hooks、依赖递减与入队。
- `AccumulateGrad` 是 leaf sink，`sequence_nr = UINT64_MAX`；多路径梯度由 `InputBuffer::add` 求和后再交给它。
- 错误通过 `has_error_` 阻止后续任务、通过 `future_result_` 传回 Python；已完成节点的副作用不会自动回滚。
- Reentrant 反向在 worker 中启动嵌套 GraphTask，浅深度递归执行，达到 `MAX_DEPTH` 切换到线程池；`enable_grad()` 是嵌套构图的前提。

## 自我检核

- [ ] 能描述 `GraphTask::outstanding_tasks_` 与 `dependencies_` 的区别，以及 `completed()` 的判定条件。
- [ ] 能解释 `ReadyQueue` 为什么让 `AccumulateGrad` 优先，以及 `sequence_nr` 的线程局限。
- [ ] 能按顺序复述 `evaluate_function` 的关键步骤，并指出 `keep_graph_` 在哪里释放 SavedVariable。
- [ ] 能解释纯 CPU 反向为什么没有后台线程，以及什么时候会创建 reentrant 线程。
- [ ] 能设计一个复现错误传播和 `.grad` 部分写入的测试，并说明为什么不能假设事务性回滚。

## 延伸阅读

- **PyTorch Docs — Autograd Engine / `autograd.grad`**（https://pytorch.org/docs/stable/autograd.html）：`backward`/`grad`、`retain_graph`、`create_graph` 与 grad mode 的 API 语义；读完再对照 `Engine::execute` 的参数。
- **本地 `torch/csrc/autograd/graph_task.h:18`**：`GraphTask` 的字段与注释，是理解调度、错误和 reentrant 状态的单页索引。
- **本地 `torch/csrc/autograd/engine.cpp:1224`**：`evaluate_function` 的完整控制流；建议对照 `call_function`（`:1116`）、`thread_main`（`:577`）、`execute_with_graph_task`（`:1629`）一起读。
- **本地 `torch/csrc/autograd/input_buffer.cpp:350`**：fan-in 累加、stream 同步与直接累加的细节；解释“多条路径为什么不会重复/漏加”。
- **Edward Yang — Let's talk about the PyTorch dispatcher**（http://blog.ezyang.com/2020/09/lets-talk-about-the-pytorch-dispatcher/）与 **PyTorch Internals**（http://blog.ezyang.com/2019/05/pytorch-internals/）：从 dispatcher 到 autograd 的历史直觉；适合与 Ch 06、Ch 10 交叉阅读。

→ 下一章：[Ch 11 — Python Autograd、hooks 与 functorch](./11-python-autograd-functorch-and-hooks.md)
