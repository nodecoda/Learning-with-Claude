# Practice D — 跨子系统 trace：`torch.compile` graph break × Gloo DDP

> **背景**：真实维护工作里，一个问题经常横跨前端编译栈与分布式训练栈。用户说“`torch.compile` 包了模型之后 DDP 梯度不对”，但调用栈里既有 Dynamo 的 graph break，也有 DDP 的 `Reducer`、c10d 的 `ProcessGroup` 与 Gloo 的 `AsyncWork`。维护者要在几分钟内判断“现象发生在哪一段、哪一段应该被修、哪条证据能支持这个判断”。
>
> **目标**：在无 GPU 的机器上完成一次可复现的跨子系统 trace：捕获一个显式 graph break，把编译后的模型交给 2 进程 Gloo DDP，验证梯度与单进程 full-batch 对齐，然后写出包含源码路径、调用链、验证命令和边界解释的短报告。
> **环境/基线**：源码树 `/data/pytorch`，`2.17.0a0`，HEAD `fd9446a5b80c`；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，Gloo 可用、NCCL/CUDA 不可用。**运行 wheel 与源码 HEAD 不是同一快照**；源码锚点用于阅读，输出用于证明本机行为。
> **前置**：[Ch 16 Dynamo、FX、FakeTensor 与 Export](./16-dynamo-fx-fake-tensor-and-export.md)、[Ch 17 AOTAutograd、Inductor 与 compile 边界](./17-aot-autograd-inductor-and-compile.md)、[Ch 18 分布式源码](./18-distributed-c10d-ddp-fsdp-dtensor.md)。建议先完成第 18 章的 CPU/Gloo 与 DDP 小实验。

## D.1 背景与动机

`torch.compile(model)` 与 `DDP(model)` 的嵌套顺序经常出现在训练代码里。常见写法有两种：

```python
compiled = torch.compile(model, backend="eager")
ddp = DDP(compiled)
```

或者：

```python
ddp = DDP(model)
compiled = torch.compile(ddp, backend="eager")
```

两种写法对外都表现为“有 DDP 封装的模型”，但内部层次不同：前者是 DDP 包 `OptimizedModule`，后者是编译图里包含 DDP 的 forward 与反向副作用。再加上 `graph_break`、动态 shape、分布式通信，问题很容易被误判成“DDP 不支持 compile”或“compile 导致梯度丢失”。

这次练习不要求你修 PyTorch，而是要求你像一个维护者一样，把一次真实的运行拆成三层证据：

1. **编译层**：Dynamo 捕获了几个 FX graph？为什么发生 graph break？break reason 来自哪个 API？
2. **DDP 层**：`DDP` 包住了什么对象？本地 loss 为什么不同？梯度为什么相同？反向中的 `Reducer` 何时发起 all-reduce？
3. **c10d 层**：`all_reduce` 如何从 Python 包装层走到 C++ `ProcessGroup`，最后落到 Gloo backend？同步调用在哪里等待？

这个练习的现实意义是：当你在 issue 或 PR 里写“我在 `torch.compile` + DDP 下验证了”，reviewer 会继续问“你验证的是编译层、梯度层还是通信层？环境是不是 CPU/Gloo？旧代码上是否能复现失败？”。能把调用链和证据列清楚，沟通成本会下降很多。

### D.1.1 三种最容易出现的误判

**误判一：把本地 loss 不一致当成 DDP 故障。** DDP 只同步参数梯度，不把每个 rank 的标量 loss 自动平均。本练习两个 rank 的 `loss` 必然不同；没有先检查输入切分和参考梯度，就去改 `DistributedDataParallel`，会把数据层问题误修成通信层问题。

**误判二：把 graph break 当成 compile 失败。** `torch._dynamo.graph_break()` 是显式的图切分机制，不是异常退出；本练习用 `backend="eager"` 观察两个图。真正的失败要看 `fullgraph=True`、backend 限制或 guard 重编译，不能只凭“看到 graph break”下结论。

**误判三：把 `OptimizedModule` 当成透明包装。** `torch.compile` 改变了模块类型，DDP 的 `module` 类型会出现在调试输出里。排查参数、梯度与 state dict 时，要区分 `DDP` 外壳、`OptimizedModule` 与原始 `TinyNet` 三个对象，不能假设它们都是同一个类。

### D.1.2 本练习的证据链

```text
+-----------------------------+      +-----------------------------+
| 编译平面                     |      | 分布式平面                   |
| torch.compile / explain      |      | mp.spawn 2 ranks             |
|   -> compile_frame           |      |   -> init_process_group      |
|   -> graph_break             |      |   -> DDP(OptimizedModule)    |
|   -> graph_count=2           |      |   -> loss / backward         |
|      break_count=1           |      |   -> Reducer / bucket        |
+--------------+--------------+      +--------------+--------------+
               |                                    |
               +----------------+-------------------+
                                v
                 +-------------------------------+
                 | 运行证据：原始 stdout / 梯度  |
                 | 源码证据：/data/pytorch 路径   |
                 | 参考证据：单进程 full-batch   |
                 +-------------------------------+
```

维护者信任的不是“我看过代码”，而是这三类证据能互相解释：原始输出说明机器上发生了什么，源码路径说明控制流为什么如此，参考实现说明数值契约是否正确。

## D.2 任务规格

### 输入

- 工作目录：`/data/Learning-with-Claude`。
- 解释器：`/data/Learning-with-Claude/.scratch/pytorch-env/bin/python`。
- 脚本：保存为 `/tmp/practice_d_probe.py`（临时文件，不写入仓库，不修改 `/data/pytorch`）。
- 依赖：只使用标准库、`torch`、`torch.distributed`、`torch.multiprocessing`、`torch.nn`；无 GPU、无 NCCL、无网络依赖。
- 数据：2 个 rank，每个 rank 2 个样本、输入维度 2、输出维度 1；所有 rank 使用相同初始权重（`torch.manual_seed(11)`）。

### 必须实现的模型与执行流

1. 一个带显式 graph break 的函数 `fn_with_break(x)`：先 `x * 2.0`，调用 `torch._dynamo.graph_break()`，再 `+ 1.0`。
2. 一个两层线性模型 `TinyNet`：`nn.Linear(2, 1, bias=False)`，在 `forward` 中先算线性层，调用一次 `torch._dynamo.graph_break()`，再把输出乘 `2.0`。
3. 编译层用 `torch._dynamo.explain(fn_with_break)(torch.ones(2, 2))`，打印 `graph_count`、`graph_break_count` 和第一条 `break_reasons`。
4. 分布式层用 `mp.spawn` 启动 2 个进程，使用 `file://` 初始化和 `gloo` backend；每个 worker 创建 `torch.compile(model, backend="eager")`，再套 `DDP(compiled_model)`。
5. 反向传播后，把两个 rank 的 loss、`model.lin.weight.grad`、DDP 外壳类型与内层模块类型写出来；不要在 `spawn` 后依赖未关闭的进程组。
6. 单进程参考：用同一随机种子初始化 `TinyNet`，对两个 rank 的 batch 各算一次损失，取平均后反向，得到 full-batch mean 的参考梯度。

### 必须交付的 trace 报告

报告建议放在 `/tmp/practice_d_report.md`，也可以直接作为练习答案；至少包含以下部分：

1. **环境与命令**：解释器、wheel 版本、运行命令、退出状态。
2. **原始输出**：编译层、DDP 两层、手动参考三层各自的关键输出；不要重排字段语义。
3. **源码路径表**：至少 10 条 `/data/pytorch` 下的 `file:line`，覆盖 Dynamo 入口、DDP forward/Reducer、Python `all_reduce`、C++ `ProcessGroup`、Gloo backend。
4. **调用链 A（编译层）**：从 `torch.compile`/`explain` 到 `compile_frame` 再到 `graph_break`，说明为什么产生两个 graph。
5. **调用链 B（分布式层）**：从 `DDP.forward` 到 `prepare_for_backward`，再到 `Reducer::autograd_hook`、bucket all-reduce、`finalize_backward` 的等待。
6. **边界解释**：至少解释两个现象：为什么两个 rank 的 `loss` 不同但梯度相同；为什么把 `torch.compile(model)` 放在 DDP 内部时，DDP 的 `module` 是 `OptimizedModule` 而不是 `TinyNet`。
7. **验证命令**：至少给出再次运行脚本、检查源码锚点、确认 DDP 外壳/内层类型的命令。
8. **证据边界**：明确哪些是 wheel 实测、哪些是 `/data/pytorch` 源码依据、哪些没有在本机运行。

### 验收标准

- `compile graph_count: 2` 且 `compile graph_break_count: 1`。
- `break_reasons` 的第一行是 `Call to \`torch._dynamo.graph_break()\``。
- 两个 rank 的梯度一致，且与手动 full-batch 参考梯度的 `allclose` 为真；本机输出应接近 `1e-8` 量级误差。
- 能指出 `DDP` 外壳与 `OptimizedModule` 内层的类型关系。
- 所有 `file:line` 在 `/data/pytorch` 中存在，且行号与所描述函数/代码一致。
- 不把“本地 loss 相同”当作通过条件；不以 `sleep` 或未关闭的进程组收尾。
- 至少包含一条 `guided` 或未实测声明；如果只做 CPU 部分，明确写出没有验证 NCCL/多 GPU。

### D.2.1 评分细则（自检用）

| 维度 | 通过标准 | 不合格表现 |
|---|---|---|
| 编译证据 | 明确给出 `graph_count=2`、`graph_break_count=1` 与 break reason | 只贴“运行成功”，没有计数或 reason |
| 分布式证据 | 两个 rank 的 loss、grad、外壳/内层类型齐全 | 只打印一个 rank，或没有打印梯度 |
| 参考证据 | 单进程 full-batch mean 梯度与 DDP 梯度比较 | 比较本地 loss，或没有随机种子 |
| 调用链 | 编译链与 DDP/c10d 链分开画，且能对上源码 | 把 graph break 与 all-reduce 混成一层 |
| 源码锚点 | 至少 10 个 `/data/pytorch` 路径，行号可核对 | 只写函数名或凭记忆写路径 |
| 边界解释 | 解释 loss 不同、梯度相同、`OptimizedModule` | 把三者都归因于“DDP 自动平均” |
| 验证闭环 | 给出可重跑命令、临时目录与进程组清理 | 依赖残留 store 文件或未关闭进程组 |
| 证据诚实 | 区分 wheel 实测、源码依据与 guided | 用 CPU 结果声称 NCCL/多 GPU 已验证 |

## D.3 期望输出示例（本机实测）

在仓库根目录执行：

```bash
.scratch/pytorch-env/bin/python /tmp/practice_d_probe.py
```

输出应为：

```text
compile graph_count: 2
compile graph_break_count: 1
compile break_reasons: ['Call to `torch._dynamo.graph_break()`']
rank=0 loss=15.29884911 grad=[[-137.18679809570312, -163.83001708984375]] ddp_type=DistributedDataParallel inner_type=OptimizedModule
rank=1 loss=96.86408234 grad=[[-137.18679809570312, -163.83001708984375]] ddp_type=DistributedDataParallel inner_type=OptimizedModule
manual mean full-batch grad: [[-137.18679809570312, -163.83001708984375]]
```

先不要急着解释。把输出拆成三组：

- **编译组**：`graph_count=2`、`graph_break_count=1`、一条 `graph_break` reason。它证明 `fn_with_break` 被切成两个图，而不是一个包含 break 前后所有算子的图。
- **分布式组**：两个 rank 的 `loss` 分别是 `15.29884911` 与 `96.86408234`；梯度完全相同；`ddp_type` 是 `DistributedDataParallel`，`inner_type` 是 `OptimizedModule`。
- **参考组**：手动把两个本地 MSE 平均后反向，得到的梯度与 DDP 梯度相同。这里比较的是**梯度**，不是本地 loss。

### D.4.0 先把两条调用链画出来

在写代码前，先在纸上画出两条链，能防止把问题和时间顺序混在一起：

```text
链 A：编译 frontend
  torch.compile(model, backend="eager")              [torch/__init__.py:3198]
        |
        v
  Dynamo 捕获帧 / 解释执行                             [torch/_dynamo/eval_frame.py:2149]
        |
        v
  compile_frame（compile 与 export 共享）              [torch/_dynamo/convert_frame.py:1341]
        |
        v
  graph_break() 强制切图                               [torch/_dynamo/decorators.py:800]
        |
        v
  graph 1 (linear) + graph 2 (mul) -> OptimizedModule

链 B：DDP + c10d 执行
  DDP.forward                                          [torch/nn/parallel/distributed.py:1921]
        -> OptimizedModule.forward -> TinyNet.forward -> forward hook
        -> loss.backward()
        -> Reducer::autograd_hook                      [torch/csrc/distributed/c10d/reducer.cpp:697]
        -> Reducer::all_reduce_bucket                  [torch/csrc/distributed/c10d/reducer.cpp:1002]
        -> process_group_->allreduce                   [torch/csrc/distributed/c10d/reducer.cpp:1035]
        -> c10d::allreduce_ dispatcher                 [torch/csrc/distributed/c10d/Ops.cpp:224]
        -> ProcessGroupGloo::allreduce                 [torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:1054]
        -> Reducer::finalize_backward / wait           [torch/csrc/distributed/c10d/reducer.cpp:1800]
        -> 两个 rank 的梯度一致
```

链 A 决定“模型怎么被切图”，链 B 决定“梯度什么时候跨 rank 同步”。两者在 `DDP.forward` 调用内层 `OptimizedModule` 的位置相遇，但它们的失败信号完全不同：链 A 看 graph count、break reason、guards；链 B 看梯度数值、Work 是否等待、rank 是否以相同顺序调用 collective。

## D.4 四步分段建议

### 第 1 步：先只做编译层（约 30 行）

先把 `fn_with_break` 与 `explain` 跑通，不引入 DDP。记录 `graph_count`、`graph_break_count`、`break_reasons`。然后读三个位置：

- `torch/__init__.py:3198`：`torch.compile` 入口，负责解析 backend、mode 和动态 shape 等参数。
- `torch/_dynamo/eval_frame.py:2149`：`explain`，它把 compiler 换成累积器，收集 graph、op、break reason 与 guards。
- `torch/_dynamo/convert_frame.py:1341`：`compile_frame`，是 `torch.compile` 与 `torch.export` 共用的帧捕获接口。

用一个最小图确认：`torch._dynamo.graph_break()` 本身没有返回值，它通过 `_disallow_in_graph_helper` 让 Dynamo 在当前点断开，并把前面已经捕获的图先编译/执行（`torch/_dynamo/decorators.py:800-801`）。

### 第 2 步：构建可复现的 DDP worker

采用“DDP 包 `OptimizedModule`”的写法，这样前端与分布式的边界最清楚：

```python
model = TinyNet()
compiled_model = torch.compile(model, backend="eager")
ddp_model = DDP(compiled_model)
```

使用 `tempfile.TemporaryDirectory()` 创建初始化文件，以 `file://` 启动 Gloo；给 `init_process_group` 设置有限的 `timeout`；在 `finally` 中调用 `dist.destroy_process_group()`。把 worker 输出写入临时文件，再由主进程读取，避免 `mp.spawn` 子进程的 stdout 交错。每个 worker 都要在构造模型前 `torch.manual_seed(11)`，否则不同 rank 的初始权重不同，梯度对比就没有意义。

### 第 3 步：把本地 loss 与全局梯度分开看

每个 rank 的 `nn.functional.mse_loss` 默认对**本地 batch** 求 mean。两个 rank 的本地 batch 大小相同，所以 DDP 对本地梯度求平均，等价于对整个 full-batch 的 MSE 求梯度；但 loss 本身没有经过 DDP 的平均，因此两个 rank 打印不同的 loss 是预期行为。手动参考应写成：

```text
full_loss = (loss_rank0 + loss_rank1) / 2
full_loss.backward()
```

注意这里只对参考模型做一次 `backward`，平均的是损失；这与分别计算两个本地损失、再把梯度平均，在等大 batch 下等价。若改为不等大 batch，就需要按样本数加权，而不是按 rank 等权平均。

### 第 4 步：从 DDP 入口追到 c10d

DDP 的 `forward` 在 `torch/nn/parallel/distributed.py:1921`，内部调用 `self.module.forward`；`_post_forward` 在 `torch/nn/parallel/distributed.py:1852`，其中 `prepare_for_backward` 在 `torch/nn/parallel/distributed.py:1876` 附近。反向时：

```text
autograd 产生参数梯度
  -> Reducer::autograd_hook            torch/csrc/distributed/c10d/reducer.cpp:697
  -> Reducer::all_reduce_bucket        torch/csrc/distributed/c10d/reducer.cpp:1002
  -> process_group_->allreduce(...)    torch/csrc/distributed/c10d/reducer.cpp:1035
  -> c10d::allreduce_ dispatcher       torch/csrc/distributed/c10d/Ops.cpp:224
  -> ProcessGroupGloo::allreduce       torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:1054
  -> Reducer::finalize_backward wait   torch/csrc/distributed/c10d/reducer.cpp:1800
```

把这条链与编译层的 `graph_break` 放在同一份报告里，说明两者是不同层的事件：graph break 发生在 forward 图捕获阶段；DDP all-reduce 发生在 backward 的 autograd hook 阶段，二者通过 `OptimizedModule` 的 forward 串在同一个进程中。

## D.5 卡点提示

- **`mp.spawn` 不能 pickle 局部函数**：`worker` 与 `TinyNet` 必须是模块级可导入对象；脚本应通过 `if __name__ == "__main__":` 保护主流程。
- **初始化文件与进程组清理**：每个 worker 用同一个 `file://` 路径，但只有主进程负责创建临时目录；`destroy_process_group()` 放在 `finally`，否则失败路径可能留下悬挂连接。不要依赖进程退出自动清理。
- **`torch.compile` 返回对象不是原来的 `TinyNet`**：`ddp_model.module` 是 `OptimizedModule`；原始 `model` 仍可通过闭包拿到其参数梯度。验证类型时用 `type(ddp_model).__name__` 与 `type(ddp_model.module).__name__`，不要打印整个对象。
- **不要用本地 loss 做跨 rank 相等断言**：本地 batch 不同，loss 不同是正常的。要断言的是 `grad` 与参考梯度的 `allclose`、两个 rank 梯度的 `allclose`，以及 `torch.isfinite`。
- **`graph_break` 的数量依赖代码结构**：把 break 放在 `TinyNet.forward` 中间，预期是 2 个 graph；若你移动了 break，或使用 `fullgraph=True`，计数与报错会变化。以脚本的实际输出为准，不要硬抄预期。
- **CPU 与 GPU 的路径不同**：本练习只验证 `gloo`/CPU；不要在报告里把“CPU 两进程通过”写成“NCCL 多卡通过”。涉及 CUDA/NCCL 的扩展必须标 `guided`。

### D.5.1 失败时的排查顺序

1. **先确认进程数与环境**：`world_size` 是否等于启动的进程数；本机是否 `gloo=True`、`cuda=False`；不要让两个进程共用同一个残留 store 文件。
2. **只跑编译层**：去掉 DDP，单独运行 `explain(fn_with_break)`；确认 2 个 graph 与 1 个 break，排除 backend 参数错误。
3. **只跑 DDP、不 compile**：把 `compiled_model` 换成原始 `TinyNet`，对比梯度；如果 DDP 已经不对，先查输入切分与种子。
4. **固定随机种子**：每个 worker 在构造模型前 `torch.manual_seed(11)`，参考模型也一样；否则梯度比较没有基准。
5. **检查输出对象的层次**：`type(ddp_model)`、`type(ddp_model.module)`、原始 `model` 三者分别打印；不要把 `OptimizedModule` 当作用户模型。
6. **检查集合通信顺序**：两个 rank 是否都只调用一次 `loss.backward()`、是否都执行相同的 collective；在 `init_process_group` 上设置有限 timeout，便于快速失败。
7. **比较梯度而不是 loss**：用 `torch.allclose` 比较两个 rank 的 grad 与手动 full-batch grad，并打印最大绝对误差；不要要求浮点逐位相等。
8. **最后才读深源码**：确认现象稳定复现后，再沿调用链读 `reducer.cpp`、`ProcessGroup.hpp`、`Ops.cpp`；把“观察”与“推断”分开写。

<details>
<summary>参考解答</summary>

### 完整可运行脚本 `/tmp/practice_d_probe.py`

```python
from __future__ import annotations
import datetime as dt
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch._dynamo import explain
from torch.nn.parallel import DistributedDataParallel as DDP


def fn_with_break(x: torch.Tensor) -> torch.Tensor:
    y = x * 2.0
    torch._dynamo.graph_break()
    return y + 1.0


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.lin(x)
        torch._dynamo.graph_break()
        return y * 2.0


def trace_compile() -> None:
    result = explain(fn_with_break)(torch.ones(2, 2))
    print("compile graph_count:", result.graph_count)
    print("compile graph_break_count:", result.graph_break_count)
    print("compile break_reasons:", [r.reason.splitlines()[0] for r in result.break_reasons])


def make_batch(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    if rank == 0:
        return torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[1.0], [2.0]])
    return torch.tensor([[5.0, 6.0], [7.0, 8.0]]), torch.tensor([[3.0], [4.0]])


def worker(rank: int, world: int, store_path: str, out_dir: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world,
        timeout=dt.timedelta(seconds=20),
    )
    try:
        torch.manual_seed(11)
        model = TinyNet()
        compiled_model = torch.compile(model, backend="eager")
        ddp_model = DDP(compiled_model)
        x, y = make_batch(rank)
        loss = nn.functional.mse_loss(ddp_model(x), y)
        loss.backward()
        with open(os.path.join(out_dir, f"rank{rank}.txt"), "w") as f:
            f.write(
                f"rank={rank} loss={loss.item():.8f} "
                f"grad={model.lin.weight.grad.tolist()} "
                f"ddp_type={type(ddp_model).__name__} inner_type={type(ddp_model.module).__name__}\n"
            )
    finally:
        dist.destroy_process_group()


def expected_grad() -> list[list[float]]:
    torch.manual_seed(11)
    ref = TinyNet()
    total = 0.0
    for rank in range(2):
        x, y = make_batch(rank)
        total = total + nn.functional.mse_loss(ref(x), y)
    (total / 2).backward()
    return ref.lin.weight.grad.tolist()


def run_ddp() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        mp.spawn(worker, args=(2, init_file, tmp), nprocs=2, join=True)
        for rank in range(2):
            print(open(os.path.join(tmp, f"rank{rank}.txt")).read().strip())
    print("manual mean full-batch grad:", expected_grad())


if __name__ == "__main__":
    trace_compile()
    run_ddp()
```

### 参考运行结果

```text
$ .scratch/pytorch-env/bin/python /tmp/practice_d_probe.py
compile graph_count: 2
compile graph_break_count: 1
compile break_reasons: ['Call to `torch._dynamo.graph_break()`']
rank=0 loss=15.29884911 grad=[[-137.18679809570312, -163.83001708984375]] ddp_type=DistributedDataParallel inner_type=OptimizedModule
rank=1 loss=96.86408234 grad=[[-137.18679809570312, -163.83001708984375]] ddp_type=DistributedDataParallel inner_type=OptimizedModule
manual mean full-batch grad: [[-137.18679809570312, -163.83001708984375]]
```

### 调用链 A：编译与 graph break

1. `torch.compile(model, backend="eager")` 从 `torch/__init__.py:3198` 进入，解析 backend 与选项；`backend="eager"` 让 Dynamo 捕获图后用 eager 执行，不经过 Inductor 代码生成。
2. `explain(fn_with_break)` 定义在 `torch/_dynamo/eval_frame.py:2149`。它把图累积 compiler 传给 `optimize`，因此能收集 `graphs`、`break_reasons`、`out_guards` 等诊断信息。
3. 帧捕获的共享实现在 `torch/_dynamo/convert_frame.py:1341` 的 `compile_frame`；注释说明它同时服务 `torch.compile` 与 `torch.export`。
4. `torch._dynamo.graph_break()` 定义在 `torch/_dynamo/decorators.py:800-801`，强制在当前帧断开图。`fn_with_break` 中 break 前是 `x * 2.0`，break 后是 `+ 1.0`，因此 `graph_count=2`、`graph_break_count=1`。
5. `TinyNet.forward` 中的 break 位于线性层之后、`return y * 2.0` 之前；这段 forward 在 DDP 内层执行，图被切成两段，但不改变参数梯度的 autograd 语义。

### 调用链 B：DDP 与 c10d

1. `torch.compile(model)` 返回 `OptimizedModule`，`DDP(compiled_model)` 的外壳是 `DistributedDataParallel`，内层 `module` 是 `OptimizedModule`。因此 `ddp_model.forward` 先进入 DDP 的 `forward`（`torch/nn/parallel/distributed.py:1921`），再调用 `self.module.forward`。
2. `_post_forward`（`torch/nn/parallel/distributed.py:1852`）在需要梯度同步时调用 `prepare_for_backward`（`torch/nn/parallel/distributed.py:1876`），登记本轮反向的 bucket 与参数依赖。
3. DDP 初始化时的 `_ddp_init_helper`（`torch/nn/parallel/distributed.py:1387`）计算参数 bucket（`torch/nn/parallel/distributed.py:1432-1439`），并把反转后的 bucket 列表交给 `dist.Reducer`（`torch/nn/parallel/distributed.py:1450-1473`）。
4. 反向阶段，参数梯度触发 `Reducer::autograd_hook`（`torch/csrc/distributed/c10d/reducer.cpp:697`）；bucket 就绪后进入 `Reducer::all_reduce_bucket`（`torch/csrc/distributed/c10d/reducer.cpp:1002`），调用 `process_group_->allreduce(tensors)`（`torch/csrc/distributed/c10d/reducer.cpp:1035`）。
5. C++ `ProcessGroup::allreduce` 通过 dispatcher 进入 `c10d::allreduce_`（`torch/csrc/distributed/c10d/ProcessGroup.hpp:258`）；`Ops.cpp` 的 `IMPL_ALLREDUCE(DEV)` 按设备选 backend（`torch/csrc/distributed/c10d/Ops.cpp:224-244`），CPU 落到 `ProcessGroupGloo::allreduce`（`torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:1054`）。
6. `Reducer::finalize_backward`（`torch/csrc/distributed/c10d/reducer.cpp:1800`）等待 future 与 `allreduce_work`（`torch/csrc/distributed/c10d/reducer.cpp:1825-1827`）。Python 层 `dist.all_reduce` 的同步等待则发生在 `torch/distributed/distributed_c10d.py:3969-3974`；DDP 不走 Python 这一层，而是直接在 C++ `Reducer` 中持有 `Work`。

### 源码路径总表（对照报告模板）

| 阶段 | 源码路径 | 在本练习中证明什么 |
|---|---|---|
| `torch.compile` 入口 | `torch/__init__.py:3198` | backend、mode 等参数进入编译栈，返回 `OptimizedModule` |
| `explain` | `torch/_dynamo/eval_frame.py:2149` | 收集 graph、op、break reason 与 guard 的诊断入口 |
| 帧捕获共享层 | `torch/_dynamo/convert_frame.py:1341` | `compile_frame` 同时服务 compile 与 export |
| 显式断图 | `torch/_dynamo/decorators.py:800` | `graph_break()` 为什么把 `forward` 切成两段 |
| DDP 类与契约 | `torch/nn/parallel/distributed.py:465` | DDP 不切输入；要求默认进程组已初始化 |
| DDP forward | `torch/nn/parallel/distributed.py:1921` | 外层 DDP 如何调用内层 `OptimizedModule.forward` |
| DDP 后处理 | `torch/nn/parallel/distributed.py:1852` | `prepare_for_backward` 与梯度同步开关 |
| bucket 初始化 | `torch/nn/parallel/distributed.py:1387` | 参数分桶、反转、`dist.Reducer` 构造位置 |
| 反向 hook | `torch/csrc/distributed/c10d/reducer.cpp:697` | 参数梯度产生后进入 `Reducer` |
| bucket all-reduce | `torch/csrc/distributed/c10d/reducer.cpp:1002` | 一个 bucket 何时发通信 |
| all-reduce 调用 | `torch/csrc/distributed/c10d/reducer.cpp:1035` | DDP 最终调用 `process_group_->allreduce` |
| 反向收尾 | `torch/csrc/distributed/c10d/reducer.cpp:1800` | `finalize_backward` 等待 future 与 work |
| Python `all_reduce` | `torch/distributed/distributed_c10d.py:3867` | 用户 API 的同步/异步与 options 包装 |
| C++ `ProcessGroup` | `torch/csrc/distributed/c10d/ProcessGroup.hpp:258` | 虚 `allreduce` 通过 dispatcher 分发 |
| c10d 算子调度 | `torch/csrc/distributed/c10d/Ops.cpp:224` | 按 device key 取 backend 并调用 `allreduce` |
| Gloo backend | `torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:1054` | CPU/Gloo 的最终集合通信实现 |
| 初始化入口 | `torch/distributed/distributed_c10d.py:2272` | `init_process_group` 与 rendezvous 生命周期 |
| PrefixStore | `torch/distributed/distributed_c10d.py:2513` | 默认进程组 key 的命名空间隔离 |

### 边界行为解释

**为什么两个 rank 的 loss 不同？** `nn.functional.mse_loss` 对本地 batch 求平均，rank 0 的输入与 rank 1 的输入不同，因此 `15.29884911` 与 `96.86408234` 是本地损失，不是全局损失。DDP 的 all-reduce 针对梯度，而非自动平均各 rank 的标量 loss。

**为什么梯度相同？** 两个 rank 的本地 batch 大小都为 2，DDP 对等权梯度求平均；完整数据集的 MSE 梯度正好等于两个本地 batch 梯度的平均。手动参考先求两个 full-batch 损失的平均再反向，因此得到相同的 `[[-137.18679809570312, -163.83001708984375]]`。若两个 rank 的 batch 大小不同，按 rank 等权平均就不等于按样本加权，参考实现必须对应调整。

**为什么 `inner_type` 是 `OptimizedModule`？** DDP 只要求传入的模块可迭代参数并可调用；`torch.compile` 返回的 `OptimizedModule` 保留了原模型参数并包装 forward，所以 DDP 的 `module` 是 `OptimizedModule`，而不是 `TinyNet`。这意味着排查梯度问题时，应沿 `ddp_model.module` 或原始 `model` 拿参数，不要假设 `ddp_model.module` 的类型是用户类。

### 为什么 graph break 不破坏 DDP 梯度

graph break 改变的是 Dynamo 的**图边界**，不是 autograd 的梯度链。`TinyNet.forward` 在线性层后断开，线性层输出仍然关联到 `lin.weight` 的 `grad_fn`；后半段 `* 2.0` 继续接在这条 autograd 链上。反向时参数梯度仍然落到同一个 leaf tensor，DDP 注册在参数上的 `Reducer` hook 因而照常触发。

`backend="eager"` 还会让两个被捕获的 graph 按 eager 方式执行，因此我们能在不依赖 Inductor 代码生成的情况下观察“图切分 + 梯度同步”的组合。若使用 `fullgraph=True`，Dynamo 会对显式 graph break 报错；若换用 Inductor 或其他 backend，可能看到后端特有限制。这些扩展没有在本练习中实测，属于 `guided` 验证项。

### 验证命令

```bash
# 1. 重新运行完整实验（CPU/Gloo）
.scratch/pytorch-env/bin/python /tmp/practice_d_probe.py

# 2. 确认源码帧捕获与 graph_break 入口
rg -n "def compile\\(|def explain\\(|def compile_frame\\(|def graph_break\\(" \
  /data/pytorch/torch/__init__.py \
  /data/pytorch/torch/_dynamo/eval_frame.py \
  /data/pytorch/torch/_dynamo/convert_frame.py \
  /data/pytorch/torch/_dynamo/decorators.py

# 3. 确认 DDP 与 c10d 落点
rg -n "class DistributedDataParallel|def _ddp_init_helper|def forward\\(self, \\*inputs|Reducer::all_reduce_bucket|def all_reduce\\(" \
  /data/pytorch/torch/nn/parallel/distributed.py \
  /data/pytorch/torch/distributed/distributed_c10d.py \
  /data/pytorch/torch/csrc/distributed/c10d/reducer.cpp

# 4. 确认 wheel 与源码基线（不要把两者混为同一版本）
/data/Learning-with-Claude/.scratch/pytorch-env/bin/python -c \
  "import torch; print(torch.__version__, torch.version.git_version)"
git -C /data/pytorch rev-parse --short HEAD
```

预期关键输出与本文一致：`graph_count: 2`、`graph_break_count: 1`、两个 rank 的梯度相同、手动参考梯度相同；源码查询能命中 `compile_frame`、`graph_break`、`_ddp_init_helper`、`all_reduce_bucket` 等定义。

### 证据边界

- 本机实测：`compile graph_count=2`、`graph_break_count=1`、两个 rank 的 loss/grad、`OptimizedModule` 类型、手动参考梯度；运行环境是 `torch 2.16.0+cpu` / `3136e671b665`。
- 源码依据：`/data/pytorch` 的 `2.17.0a0` / `fd9446a5b80c`；章节中的行号均在该树核对。
- 未实测：NCCL、CUDA、多 GPU、多机，以及把 `DDP` 放在 `torch.compile` 内部的写法的梯度结果。若扩展这些实验，标 `guided`，不要复用本小节的 CPU 输出。

</details>

## 加分挑战

1. **三 rank、非等大 batch（guided/需实测）**：把世界大小改成 3，让每个 rank 的 batch 大小不同，分别对比“按 rank 等权平均”与“按样本数加权”的参考梯度，说明 DDP 默认平均的契约。若没有运行，不要写结果。
2. **`DDP` 外层、`torch.compile` 内层**：交换包装顺序，重新记录 `graph_count`、`break_reasons` 和梯度。重点观察编译图是否包含 DDP 的同步副作用，以及是否出现不同的图断裂点；把新输出与本题对照。
3. **`no_sync` 边界**：在最后一个 backward 前使用 `ddp_model.no_sync()`，打印梯度是否尚未同步、何时恢复同步；用两个 rank 的梯度差异作为证据。不要只写“no_sync 有效”，要给出具体数值。
4. **导出路径**：对 `TinyNet` 尝试 `torch.export.export`，看显式 graph break 在 export 下是报错、跳过还是产生不同约束；这是 `compile_frame` 共享接口的另一条前端路径（`torch/_dynamo/convert_frame.py:1341`）。本项未在本机实测，标 `guided`。
5. **写一份 400 字 issue 回复**：假设用户报告“compile+DDP 梯度不对”，用本题的输出结构回复：先问 backend/设备、数据切分与比较对象（loss 还是 grad），再给出 CPU/Gloo 最小复现和三条源码路径；避免在没有证据时归因于 PyTorch。

## 练习自检

- [ ] 我能在 2 分钟内解释 `graph_count=2` 与 `graph_break_count=1` 的对应关系。
- [ ] 我能画出 `DDP.forward -> prepare_for_backward -> autograd_hook -> all_reduce_bucket -> ProcessGroupGloo::allreduce -> finalize_backward` 的路径。
- [ ] 我能解释为什么 rank loss 不同但梯度相同，并说出 batch 不等大时结论如何变化。
- [ ] 我能区分 `DDP` 外壳、`OptimizedModule` 内层和原始 `TinyNet` 三个对象。
- [ ] 我的报告里每个 `file:line` 都在 `/data/pytorch` 核对过，且明确标出 wheel 与源码版本差异。
- [ ] 我没有把 CPU/Gloo 的实测扩展成 NCCL/多 GPU 的结论。

→ [Ch 19 测试基础设施与 OpInfo](./19-testing-infrastructure-and-opinfo.md)
