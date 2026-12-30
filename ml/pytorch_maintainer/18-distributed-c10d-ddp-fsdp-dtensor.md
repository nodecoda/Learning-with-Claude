# Ch 18 — 分布式源码：c10d、DDP、FSDP2 与 DTensor

> **目标**：把分布式问题拆成四层来看：rendezvous 与进程组（c10d）、集合通信后端（Gloo/NCCL）、数据并行梯度归约（DDP）、参数分片与张量布局（FSDP2/DTensor）。读完后，你能从一条报错决定该先看 `distributed_c10d.py`、C++ `ProcessGroup`、`reducer.cpp`，还是 FSDP/DTensor 的布局传播。
> **环境/基线**：源码树 `/data/pytorch`，`version.txt = 2.17.0a0`，HEAD `fd9446a5b80c`（2026-12-22）；运行环境 `.scratch/pytorch-env`，Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version = 3136e671b665`，8 逻辑核、无 GPU，`gloo=True`、`nccl=False`。运行 wheel 与源码 HEAD 不是同一个快照；源码行号只用于“这份源码怎么组织”，实际输出只证明本机 wheel 的行为。
> **前置**：[Ch 16 Dynamo、FX、FakeTensor 与 Export](./16-dynamo-fx-fake-tensor-and-export.md)、[Ch 17 AOTAutograd、Inductor 与 compile 边界](./17-aot-autograd-inductor-and-compile.md)，以及 [Ch 00 证据基线](./00-environment-and-evidence-baseline.md)。NCCL、多 GPU、多机训练在本机无法实测，相关段落统一标 `guided` 或“本段未实测，为理论预期行为”。

## 18.1 为什么维护者关心

分布式 issue 最难的地方，不是“某行代码抛异常”，而是**同一个 API 名字在不同层上有不同契约**。用户写的是 `dist.all_reduce(t)`，DDP 用户写的是 `loss.backward()`，FSDP2 用户只调用 `fully_shard(model)`，DTensor 用户则在 `Shard`、`Replicate`、`Partial` 三种布局之间做张量运算。它们在调用栈里最终可能都会碰到 c10d，但“应该在哪一层修”取决于不变量坏在哪一层。

维护者每天要回答的问题很具体：

- 是 rendezvous 阶段没建起默认进程组，还是集合通信阶段后端不匹配？
- `all_reduce` 是 Python 包装层没有等待 `Work`，还是 C++ dispatcher 选错了设备后端？
- DDP 的梯度不对，是 bucket 顺序、`find_unused_parameters`、通信 hook，还是测试数据没有等分？
- FSDP2 的 `state_dict` 里为什么是 DTensor，为什么 forward 内参数临时变大？
- DTensor 的某个算子输出为什么是 `Partial`，什么时候会自动通信，什么时候必须显式 `redistribute`？

如果没有分层直觉，常见结果是“在 DDP 里补一个特判”或“在 Python 层绕过后端”，短期看测试绿了，长期却把契约打穿。反过来，能先把现象映射到层，再读对应源码，review 时就能用几条 `file:line` 说明“改动应该落在哪里、为什么不会影响其他后端”。

本章先跑一个最小的 CPU/Gloo 两进程实验，把真实输出固定下来：

```text
$ .scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/07_probe_distributed_gloo.py
rank=0 world_size=2 reduced=3.0
rank=1 world_size=2 reduced=3.0
```

脚本只有一件事：两个 rank 各创建 `[rank + 1.0]`，执行 `dist.all_reduce(t)`，最后都得到 `3.0`。这个结果同时经过 Python `all_reduce`、C++ `ProcessGroup`/`Backend`、Gloo transport 和 `Work.wait()`。本章后面会把这个看似简单的路径逐层打开。

## 18.2 先建立直觉：五层与三种“数据视图”

先把 API 名字按层排开：

```text
用户层
  dist.init_process_group / dist.all_reduce   DDP(model)   fully_shard(model)   distribute_tensor(...)
        |                                      |               |                    |
Python c10d 包装层                           nn.parallel      FSDP2 状态机       DTensor API
  group/options/Work.wait                    DDP.forward      unshard/reshard    DeviceMesh/placements
        |                                      |               |                    |
C++ c10d 调度层                              C++ Reducer     参数组 all-gather   C++ dispatch fast path
  ProcessGroup -> c10d::allreduce_ -> Backend  hook/bucket      /reduce-scatter     或 Python OpDispatcher
        |                                      |               |                    |
通信后端                                    通信后端         通信后端            通信后端
  Gloo（本机 CPU 实测）                      同一 Gloo/NCCL   同一 Gloo/NCCL      同一 Gloo/NCCL
  NCCL（CUDA，guided）
        |
Rendezvous / 存储
  TCPStore / FileStore / env:// + PrefixStore
```

这张图里有三个不同的“数据视图”，读源码时不要把它们混在一起：

1. **进程组视图**：一组 rank 共享一个 `ProcessGroup`，集合通信只在该组的 rank 间发生；默认组由 `init_process_group()` 创建。
2. **梯度视图**：DDP 不切分模型参数，也不切分输入；它把所有副本上的梯度按 bucket 做 all-reduce。每个 rank 的模型参数形状相同，梯度最终相同。
3. **张量布局视图**：DTensor 把“逻辑全局张量”描述为 `DeviceMesh` 上的 `Shard`/`Replicate`/`Partial`，FSDP2 则用 dim-0 `Shard` 的 DTensor 表示被分片的参数，并在 forward 前临时 all-gather 成普通张量。逻辑形状和本地存储形状可以不同。

可以用一个检查表快速定位现象：

| 现象 | 先怀疑的层 | 典型源码入口 | 暂不要做什么 |
|---|---|---|---|
| `Default process group has not been initialized` | Python c10d / 生命周期 | `torch/distributed/distributed_c10d.py:1960`、`:2272` | 先在 DDP 内部加兜底初始化 |
| 初始化时报 backend/device 组合错误 | 后端选择 / 设备能力 | `torch/distributed/distributed_c10d.py:396`、`:559`、`:577` | 直接改 C++ `ProcessGroup` 默认分支 |
| `all_reduce` 卡住或结果只在一个 rank 正确 | Work 等待 / group / 后端 | `torch/distributed/distributed_c10d.py:3867`、`:3967`、`:3969` | 在用户脚本里无限加 `sleep` |
| DDP 梯度与单进程不一致 | bucket / hook / 数据切分 / 同步上下文 | `torch/nn/parallel/distributed.py:1387`、`torch/csrc/distributed/c10d/reducer.cpp:1002` | 直接把 `all_reduce` 换成手写通信 |
| FSDP2 参数形状在 forward 内外变化 | unshard/reshard 状态机 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:375`、`:412` | 把参数当成始终完整的普通 Tensor |
| DTensor 结果带着 `Partial` | placements 传播 | `torch/distributed/tensor/_api.py:360`、`:722` | 直接访问 `_local_tensor` 绕过布局 |

## 18.3 主线：从 `init_process_group` 到 DTensor 布局

### 18.3.1 `init_process_group`：先把世界建起来

`torch/distributed/distributed_c10d.py:2272` 的 `init_process_group` 是分布式生命周期的入口。源码先做几项硬检查，顺序本身就体现了不变量：

- 默认进程组只能初始化一次：`GroupMember.WORLD is not None` 时直接抛 `ValueError("trying to initialize the default process group twice!")`（`torch/distributed/distributed_c10d.py:2386-2387`）。
- `store` 与 `init_method` 互斥：两者同时给出会触发断言（`torch/distributed/distributed_c10d.py:2402-2403`）。`store` 适合测试、外部已有 rendezvous；`init_method` 适合 URL 形式，例如 `env://`、`file://`。
- 两边都没给时，默认 `init_method = "env://"`（`torch/distributed/distributed_c10d.py:2410-2411`）。
- 如果给了 `device_id` 而没给 `backend`，会按设备类型查询 `Backend.default_device_backend_map`（`torch/distributed/distributed_c10d.py:2449-2452`）；仍无法推断时使用 `"undefined"` 并依靠后续初始化（`torch/distributed/distributed_c10d.py:2457-2458`）。

默认后端映射在 `Backend.default_device_backend_map` 中：`cpu -> gloo`、`cuda -> nccl`、`xpu -> xccl`、`mps -> gloo`（`torch/distributed/distributed_c10d.py:396-401`）。这张表只负责“没指定 backend 时猜什么”，不负责“某个 backend 一定能跑什么设备”；设备能力在下面的 `backend_capability` 里另列（`torch/distributed/distributed_c10d.py:403-410`）。

接下来是 rendezvous。没有显式 `store` 时，代码调用 `rendezvous(init_method, rank, world_size, timeout)`，从迭代器拿到 `(store, rank, world_size)`（`torch/distributed/distributed_c10d.py:2505-2509`），再用 `PrefixStore("default_pg", store)` 包一层，避免与其他系统（例如 RPC）的 key 冲突（`torch/distributed/distributed_c10d.py:2511-2513`）。随后 `_new_process_group_helper(...)` 真正创建后端（`torch/distributed/distributed_c10d.py:2515-2527`），最后更新默认进程组、rank 映射和当前 backend（`torch/distributed/distributed_c10d.py:2531-2535`）。

两个具体后端工厂是：

- Gloo：`_create_gloo_process_group`（`torch/distributed/distributed_c10d.py:559-574`），先检查 `is_gloo_available()`（`torch/distributed/distributed_c10d.py:1881-1883`），再构造 `ProcessGroupGloo`。
- NCCL：`_create_nccl_process_group`（`torch/distributed/distributed_c10d.py:577-612`），先检查 `is_nccl_available()`（`torch/distributed/distributed_c10d.py:1876-1878`），支持 `ProcessGroupNCCL.Options`、timeout 覆盖与 `split_from`；注意 OSS 构建下 legacy NCCL 只用于内部构建，`ProcessGroupNCCL` 是 `ProcessGroupNCCL2` 的别名（`torch/distributed/distributed_c10d.py:241-242`），因此源码树里的主要实现路径是 `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp:134`。

初始化末尾还有一个容易忽略的可选 barrier：`TORCH_DIST_INIT_BARRIER=1` 时，`init_process_group` 会在返回前做一次 store-based barrier（`torch/distributed/distributed_c10d.py:2560-2581`）。它存在是为了确保所有 rank 的全局状态就绪，但注释明确说明大规模运行中成本高，默认关闭（`torch/distributed/distributed_c10d.py:2564-2568`）。排查“初始化返回后另一个 rank 仍然没看到组”时，这个开关值得先确认。

### 18.3.2 `all_reduce`：Python 包装层做了什么

`all_reduce` 在 `torch/distributed/distributed_c10d.py:3845` 有 `async_op` 的 overload，真正实现从 `torch/distributed/distributed_c10d.py:3867` 开始。实现顺序是：

1. 如果张量参与 `__torch_function__` 协议，先走 `handle_torch_function`（`torch/distributed/distributed_c10d.py:3929-3939`）。这让 legacy distributed op 能在 Dynamo、non-strict export 等环境里重定向到 functional collectives。
2. 检查参数是单个张量（`torch/distributed/distributed_c10d.py:3941`），并处理“当前 rank 不在指定 group”的提前返回（`torch/distributed/distributed_c10d.py:3942-3944`）。
3. 复数张量若不支持对应 reduce op 就报错，否则临时 `view_as_real`（`torch/distributed/distributed_c10d.py:3946-3949`）。这是 Python 层的形状适配，不是后端特殊逻辑。
4. 构造 `AllreduceOptions`，填入 `reduceOp`、`asyncOp`、`config`（`torch/distributed/distributed_c10d.py:3951-3954`）；未指定 group 时取默认组（`torch/distributed/distributed_c10d.py:3955-3956`）。
5. 如果当前 group 处于 coalescing 上下文，不立即发包，只把 `_CollOp` 追加到队列（`torch/distributed/distributed_c10d.py:3958-3965`）。
6. 否则调用 `group.allreduce([tensor], opts)`（`torch/distributed/distributed_c10d.py:3967`）。`async_op=True` 直接返回 `Work`；同步模式则在 `work is not None` 时调用 `work.wait()`（`torch/distributed/distributed_c10d.py:3969-3976`）。

这里的契约很关键：`all_reduce` 是**原地**操作，函数返回值不是结果张量；同步模式返回 `None`，异步模式返回 `Work`。因此“异步调用后直接读 tensor”或“忽略返回的 Work”都会制造竞态。维护者 review 分布式补丁时，会先看 async 路径是否被保留、错误路径是否清理 Work、同步等待是否仍然发生。

### 18.3.3 C++ `ProcessGroup` 与 dispatcher：给哪个设备选哪个 backend

Python 的 `group.allreduce(...)` 最终落到 C++。`torch/csrc/distributed/c10d/ProcessGroup.hpp:78` 定义了 `ProcessGroup`，它带有虚方法 `allreduce`（`torch/csrc/distributed/c10d/ProcessGroup.hpp:258-281`）。这个虚方法默认并不直接写网络代码，而是通过 `c10::Dispatcher` 找 schema `c10d::allreduce_`（`torch/csrc/distributed/c10d/ProcessGroup.hpp:261-263`），再调用 dispatcher 的实现。

dispatcher 的注册在 `torch/csrc/distributed/c10d/Ops.cpp`：

- `TORCH_LIBRARY(c10d, m)` 声明 `allreduce_` schema（`torch/csrc/distributed/c10d/Ops.cpp:9`、`:25`）。
- `IMPL_ALLREDUCE(DEV)` 宏把 tensor list 转成 vector、触发 pre-hook，然后按 `DeviceType::DEV` 取 backend，调用 `process_group->getBackend(...)->allreduce(...)`（`torch/csrc/distributed/c10d/Ops.cpp:224-255`，关键分发在 `:237-244`）。
- 注册宏把 `allreduce_` 挂到 `CPU`、`CUDA`、`PrivateUse1`、`XPU`、`MPS` 等设备 key 上（`torch/csrc/distributed/c10d/Ops.cpp:793-813`）。

`Backend` 基类位于 `torch/csrc/distributed/c10d/Backend.hpp:83`，它的虚 `allreduce` 默认抛“不支持”（`torch/csrc/distributed/c10d/Backend.hpp:364-370`），所以每个具体后端必须覆盖。这解释了为什么“backend 不支持某设备”通常不是 Python 层能修的问题：注册、设备 key、具体 `Backend` 覆盖三者必须一致。

### 18.3.4 Gloo 与 NCCL：同一个 `allreduce`，两种系统契约

Gloo 的类在 `torch/csrc/distributed/c10d/ProcessGroupGloo.hpp:47`，`allreduce` 覆盖在 `torch/csrc/distributed/c10d/ProcessGroupGloo.hpp:373-375`。构造时 `ProcessGroupGloo` 会连接 context、创建 worker 线程池（`torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:643-676`）；`ProcessGroupGloo::allreduce`（`torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:1054`）检查非空、layout、type/size 和设备类型，然后从 `GlooAllreduceRegistry` 创建 `AsyncWork`（`torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:1084-1095`）。本机 CPU/Gloo 两进程实验走的就是这条路径。

NCCL 的源码路径在 OSS 下是 `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp:134`，它覆盖 `allreduce` 在 `:164-167`；注册时若没有强制 legacy，默认使用 nccl2 creator（`torch/distributed/distributed_c10d.py:775-801`）。**以下为 `guided`，本机无 GPU 且 `is_nccl_available() == False`，未实测：**

```bash
# guided：需要至少 2 张 CUDA GPU、带 NCCL 的 PyTorch 构建
torchrun --standalone --nproc_per_node=2 -m your.train_module
```

在真实多卡环境中，`device_id=torch.device("cuda", local_rank)` 会让初始化推断 `nccl`，张量必须在对应 CUDA 设备上；Gloo 与 NCCL 的通信域、设备绑定和同步语义不能互相替代。NCCL 的 communicator 生命周期、stream 与超时诊断需要额外读 `nccl2` 实现、NCCL 文档和 profiler 证据；本课只要求你能定位到“Python 注册 → `ProcessGroupNCCL` → NCCL 后端”这条链，不伪造多卡结果。

### 18.3.5 DDP：不切输入，切的是梯度归约的时机

`DistributedDataParallel` 类在 `torch/nn/parallel/distributed.py:465`。它的文档直接写了两条常被忽略的契约：DDP 不会切分或 shard 输入，数据切分由用户负责（例如 `DistributedSampler`）；创建 DDP 之前必须已经调用 `init_process_group`（`torch/nn/parallel/distributed.py:471-480`）。

DDP 初始化时，`_ddp_init_helper`（`torch/nn/parallel/distributed.py:1387`）做参数分桶、状态重置、梯度 hook 注册等工作。它调用 `dist._compute_bucket_assignment_by_size` 计算 bucket 归属（`torch/nn/parallel/distributed.py:1432-1439`），然后把 bucket 列表反转后交给 `dist.Reducer`（`torch/nn/parallel/distributed.py:1450-1473`）。反转是为了近似反向传播中梯度生成的顺序，让靠后的参数先形成 bucket，减少等待。

运行时，`DDP.forward`（`torch/nn/parallel/distributed.py:1921-1929`）依次走 `_pre_forward`、`self.module.forward`、`_post_forward`。`_post_forward` 在需要梯度同步时调用 `reducer.prepare_for_backward(...)`（`torch/nn/parallel/distributed.py:1865-1876`），为下一轮反向做准备。

反向传播中的关键路径在 C++：

- 参数梯度一产生，autograd hook 进入 `Reducer::autograd_hook`（`torch/csrc/distributed/c10d/reducer.cpp:697`）。
- 一个 bucket 准备好后进入 `Reducer::all_reduce_bucket`（`torch/csrc/distributed/c10d/reducer.cpp:1002`），最终调用 `process_group_->allreduce(tensors)`（`torch/csrc/distributed/c10d/reducer.cpp:1035`），把通信转换成 `Work` 和 future。
- 一轮反向结束时 `Reducer::finalize_backward`（`torch/csrc/distributed/c10d/reducer.cpp:1800`）等待 future 与 `allreduce_work`（`torch/csrc/distributed/c10d/reducer.cpp:1825-1827`），再展开 bucket 梯度。

本机 CPU/Gloo 的两进程 DDP 实测可以直接验证“梯度平均等于单进程 full-batch”：

```text
$ .scratch/pytorch-env/bin/python ml/pytorch/code/24_01_cpu_gloo_ddp_grad.py
availability: gloo=True nccl=False mpi=False cuda=False
single full-batch loss=0.7814810872
rank0: backend=gloo world=2 local_loss=0.2515640557 error=None
rank1: backend=gloo world=2 local_loss=1.3113980293 error=None
fc1.weight: max_abs_diff rank0=3.725e-09 rank1=3.725e-09 allclose=True
fc1.bias: max_abs_diff rank0=7.451e-09 rank1=7.451e-09 allclose=True
fc2.weight: max_abs_diff rank0=1.490e-08 rank1=1.490e-08 allclose=True
fc2.bias: max_abs_diff rank0=0.000e+00 rank1=0.000e+00 allclose=True
destroyed: [True, True]
after_spawn_initialized: False
```

两个 rank 的 `local_loss` 不同，因为它们各自只算了本地 batch 的 MSE；但 DDP 对等大 batch 的梯度做平均，所以最终参数梯度与单进程 full-batch 的平均梯度在 `1e-8` 量级内一致。若本地 batch 大小不等，梯度权重会变成按 rank 等权而不是按样本数加权，这是数据切分层的契约，不是 DDP 自动修正的。

### 18.3.6 FSDP2：参数分片、all-gather 与 reduce-scatter

FSDP2 的入口是 `fully_shard`（`torch/distributed/fsdp/_fully_shard/_fully_shard.py:108`）。它的文档把生命周期写得很清楚：初始化时把模块参数、梯度和优化器状态按 data-parallel workers 分片；forward 前 all-gather 出完整参数；需要时 forward 后释放并再次在 backward 前 all-gather；梯度计算后释放完整参数并把梯度 reduce-scatter（`torch/distributed/fsdp/_fully_shard/_fully_shard.py:120-141`）。实现用 dim-0 `Shard` 的 DTensor 表示分片参数，未分片参数则尽量保持原来的普通 Tensor 形态（`torch/distributed/fsdp/_fully_shard/_fully_shard.py:133-136`）。

几个实现落点：

- `fully_shard` 先取得模块状态、调用 `_init_param_group` 初始化参数组（`torch/distributed/fsdp/_fully_shard/_fully_shard.py:294-313`），再把 `FSDPModule` 插到模块 MRO 左侧（`torch/distributed/fsdp/_fully_shard/_fully_shard.py:320-323`）。
- `FSDPModule` 定义在 `torch/distributed/fsdp/_fully_shard/_fully_shard.py:353`，提供 `reshard()`（`:375-385`）和 `unshard()`（`:412-435`）等运行时控制。
- 参数组的 `unshard` 在 `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py:494`，通过 `foreach_all_gather` 或 parameter-major all-gather 发起通信（`:530-544`）；`reshard` 在 `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py:686-696`。
- backward 前重新 unshard 的入口由 autograd Function `RegisterPreBackwardFunction` 触发（`torch/distributed/fsdp/_fully_shard/_fsdp_state.py:764-780`）。

本机 CPU/Gloo 的 FSDP2 实测（`ml/pytorch/code/25_03_fsdp2_cpu_gloo.py`）展示了“注册时小、forward 内大、forward 后小”的状态变化。下面是关键行摘录（省略重复的形状细节与完整 state_dict）：

```text
single full-batch loss=1.0467282534
rank0: local_loss=1.1530916691 before_fwd_fc1=[8, 8] inside_fc1=[16, 8] inside_fc2=[4, 16] after_fwd_fc1=[8, 8] after_bwd_fc1=[8, 8]
rank0 grad_local_shapes: {'fc1.weight': [8, 8], 'fc1.bias': [8], 'fc2.weight': [2, 16], 'fc2.bias': [2]}
rank0 state_dict: {'fc1.weight': {'type': 'DTensor', 'shape': [16, 8], 'full_shape': [16, 8]}, ...}
rank1: local_loss=0.9403648973 ... 相同的形状变化
full_tensor gradient vs single full-batch:
  fc1.weight: rank0 diff=2.980e-08 rank1 diff=2.980e-08 allclose=True
  fc1.bias: rank0 diff=7.451e-09 rank1 diff=7.451e-09 allclose=True
  fc2.weight: rank0 diff=2.235e-08 rank1 diff=2.235e-08 allclose=True
  fc2.bias: rank0 diff=2.980e-08 rank1 diff=2.980e-08 allclose=True
```

注意 `state_dict` 中的 `shape` 与 `full_shape` 都是逻辑全局形状 `[16, 8]`，但本地梯度形状是 `[8, 8]`；`full_tensor()` 汇总后的梯度与单进程 full-batch 对齐。FSDP2 的 review 重点通常不是“有没有调用 all-gather”，而是 unshard/reshard 的时机、参数组划分、state dict 的 DTensor 语义、以及通信与计算重叠是否正确。

### 18.3.7 DTensor：逻辑张量与本地 shard 的分离

`DTensor` 是 `torch.Tensor` 子类，定义在 `torch/distributed/tensor/_api.py:360`。它用 `DeviceMesh` 和一组 `Placement` 描述逻辑张量：`Shard(dim)` 按维度切分、`Replicate()` 在每个 rank 复制、`Partial(op)` 表示待归约的局部结果（`torch/distributed/tensor/_api.py:362-375`）。`DeviceMesh` 定义在 `torch/distributed/device_mesh.py:187`，其文档明确要求所有 rank 的 mesh 数组一致，否则会静默挂起（`torch/distributed/device_mesh.py:202-206`）。

创建路径有两类：

- `distribute_tensor(tensor, device_mesh, placements)`（`torch/distributed/tensor/_api.py:951-957`）把逻辑全局张量分发出去；默认从 mesh 每个维度的 rank 0 取源数据，保持单设备语义（`torch/distributed/tensor/_api.py:958-985`）。
- `DTensor.from_local(...)`（`torch/distributed/tensor/_api.py:531`）在已有本地张量上构造 DTensor，适合作图中间结果；`to_local()`（`torch/distributed/tensor/_api.py:657`）取回本地张量；`redistribute(...)`（`torch/distributed/tensor/_api.py:722`）在 placements 之间转换。

DTensor 的算子分发在源码树里有两条路径。`DTensor.__torch_dispatch__`（`torch/distributed/tensor/_api.py:508`）现在主要服务于子类向基类委托；注释说明基础 DTensor 通常由 C++ fast path 处理（`torch/distributed/tensor/_api.py:509-513`）。顶层入口已迁到 C++ `dispatchDTensorOp()`（`torch/csrc/autograd/python_variable.cpp:1492`），先尝试原生 OpSchema + 缓存 fast path（`torch/csrc/autograd/python_variable.cpp:1531-1540`），失败后再回 Python 做 sharding propagation。Python 侧 `OpDispatcher` 保留少量自定义 handler（`torch/distributed/tensor/_dispatch.py:245-260`）。

本机 CPU/Gloo 的 DTensor 实测（`ml/pytorch/code/25_01_dtensor_cpu_gloo.py`）验证了布局传播。下面是原始输出的关键行摘录（rank1 只保留求和差异）：

```text
=== rank0 error=None
  sum_partial: {'name': 'sum()', 'shape': [], 'placements': ['P(sum)'], 'local_shape': []}
  sum_partial_local: 15.0
  sum_replicated_local: 66.0
  mm_s0_s0: {'name': 'Shard(0) @ Replicate', 'shape': [4, 4], 'placements': ['S(0)'], 'local_shape': [2, 4]}
  mm_rep_s1: {'name': 'Replicate @ Shard(1)', 'shape': [4, 4], 'placements': ['S(1)'], 'local_shape': [4, 2]}
  mm_s1_s0: {'name': 'Shard(1) @ Shard(0)', 'shape': [4, 4], 'placements': ['P(sum)'], 'local_shape': [4, 4]}
=== rank1 error=None
  sum_partial_local: 51.0
  sum_replicated_local: 66.0
```

`d_shard.sum()` 先得到 `Partial(sum)`：每个 rank 只处理自己的本地 shard，本地和分别为 `15.0` 与 `51.0`；显式 `redistribute(mesh, [Replicate()])` 后才变成全量 `66.0`。矩阵乘的布局传播也直观：`Shard(0) @ Replicate -> Shard(0)`，`Replicate @ Shard(1) -> Shard(1)`，`Shard(1) @ Shard(0) -> Partial(sum)`。CPU 进程组在 all-to-all 上会走 `allgather + chunk` fallback（脚本输出了 `CPU process group does not support alltoall yet` 警告），这属于后端能力限制，不是 DTensor 语义错误。

### 18.3.8 三条并行路径的会合与差异

把 DDP、FSDP2、DTensor 放在同一张表里，能避免把“并行”当成同一种东西：

| 路径 | 参数/张量怎么放 | 主要通信 | 用户看到的视图 | 典型失败信号 | 关键入口 |
|---|---|---|---|---|---|
| DDP | 每 rank 一份完整参数；输入由用户切分 | 反向中按 bucket all-reduce 梯度 | 参数始终完整；`loss` 是本地 batch | 梯度不一致、backward 卡住、unused params 报错 | `torch/nn/parallel/distributed.py:1387`、`torch/csrc/distributed/c10d/reducer.cpp:1002` |
| FSDP2 | 参数/梯度/优化器状态 shard；用 dim-0 DTensor 表示 | forward 前 all-gather，backward 前后 unshard/reshard，梯度 reduce-scatter | 注册时是 shard，forward 内暂时完整 | 参数形状变化、`state_dict` 是 DTensor、显存峰值异常 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:108`、`torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py:494` |
| DTensor | 逻辑全局张量 + placements | 由算子语义或 `redistribute` 触发的集合通信 | `Shard`/`Replicate`/`Partial` 的逻辑张量 | 结果带 `Partial`、placement 不匹配、mesh 不一致挂起 | `torch/distributed/tensor/_api.py:360`、`:722` |
| 底层 c10d | 进程组 + backend | `all_reduce`/`all_gather`/`reduce_scatter` 等 | `Work`/同步调用 | backend/device 不匹配、超时、未等待 | `torch/csrc/distributed/c10d/ProcessGroup.hpp:258`、`torch/csrc/distributed/c10d/Ops.cpp:224` |

这张表也说明了修复落点：DDP 的“本地 loss 不同”不是 bug，而是它只保证梯度同步；FSDP2 的“forward 内参数变大”不是 bug，而是 unshard；DTensor 的 `Partial` 不是 bug，而是尚未归约的布局。只有把这些预期行为与真正的不变量分开，review 才不会被表面现象带偏。

### 18.3.9 一次 `all_reduce` 的逐帧走读

把一个小实验拆成帧，可以训练维护者读栈的能力：

1. 调用方执行 `dist.all_reduce(t)`，进入 Python 实现（`torch/distributed/distributed_c10d.py:3867`），先做 tensor、group 与 `__torch_function__` 检查。
2. 未传 `group` 时调用 `_get_default_group()`（`torch/distributed/distributed_c10d.py:1960`）；若尚未初始化，会在这里抛出 `ValueError`。
3. 构造 `AllreduceOptions`（`torch/distributed/distributed_c10d.py:3951-3954`），检查是否处于 coalescing 上下文（`:3958-3965`），正常路径调用 `group.allreduce([tensor], opts)`（`:3967`）。
4. Python `ProcessGroup` 把调用转到 C++ 虚方法 `ProcessGroup::allreduce`（`torch/csrc/distributed/c10d/ProcessGroup.hpp:258`），后者通过 dispatcher 调用 schema `c10d::allreduce_`。
5. dispatcher 在 `torch/csrc/distributed/c10d/Ops.cpp:224-255` 的 `IMPL_ALLREDUCE(DEV)` 中按 device key 选 backend，再调用 `process_group->getBackend(c10::DeviceType::DEV)->allreduce(...)`（`torch/csrc/distributed/c10d/Ops.cpp:237-244`）。
6. CPU/Gloo 落到 `ProcessGroupGloo::allreduce`（`torch/csrc/distributed/c10d/ProcessGroupGloo.cpp:1054`），CUDA/NCCL 在带 GPU 构建中落到 `ProcessGroupNCCL::allreduce`（`torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp:164`，guided）。
7. backend 返回 `Work`；Python 同步模式调用 `work.wait()`（`torch/distributed/distributed_c10d.py:3969-3974`），异步模式把 handle 返回给调用者。
8. 所有 rank 按相同顺序完成后，各 rank 的张量获得同一归约结果；这个返回路径正是本章实验打印 `reduced=3.0` 的地方。

## 18.4 源码落点速查

| 层 | 锚点 | 读什么、守什么不变量 |
|---|---|---|
| 初始化 | `torch/distributed/distributed_c10d.py:2272` | 默认组只建一次；`store`/`init_method` 互斥；后端推断与 rendezvous 顺序 |
| 默认组 | `torch/distributed/distributed_c10d.py:1960` | 未初始化时抛错；`all_reduce` 未指定 group 时取这里 |
| `all_reduce` | `torch/distributed/distributed_c10d.py:3845`、`:3867` | 原地语义；`__torch_function__` 重定向；coalescing；同步 `wait()` |
| 后端选择 | `torch/distributed/distributed_c10d.py:396`、`:559`、`:577` | 设备到默认 backend 的映射；Gloo/NCCL 工厂的可用性检查 |
| C++ PG 抽象 | `torch/csrc/distributed/c10d/ProcessGroup.hpp:78`、`:258` | 虚 `allreduce` 通过 `c10d::allreduce_` dispatcher 进入具体后端 |
| c10d 算子表 | `torch/csrc/distributed/c10d/Ops.cpp:224`、`:237` | 设备 key → `process_group->getBackend(DEV)` → backend `allreduce` |
| Gloo | `torch/csrc/distributed/c10d/ProcessGroupGloo.hpp:47`、`:373` | CPU/CUDA 校验、线程池、`AsyncWork` 生命周期 |
| NCCL（guided） | `torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp:134`、`:164` | OSS 默认 nccl2；CUDA 设备绑定与 communicator 生命周期 |
| DDP 构造 | `torch/nn/parallel/distributed.py:465`、`:1387` | 不切输入；bucket 分配；`dist.Reducer` 注册梯度 hook |
| DDP 反向 | `torch/csrc/distributed/c10d/reducer.cpp:697`、`:1002`、`:1800` | autograd hook → bucket all-reduce → finalize 等待 |
| FSDP2 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py:108`、`:353` | `fully_shard` 参数组；`FSDPModule` 的 unshard/reshard 控制面 |
| DTensor | `torch/distributed/tensor/_api.py:360`、`:722`、`:951` | `DeviceMesh` + placements；本地/全局语义；`redistribute` 触发通信 |
| DTensor 分发 | `torch/csrc/autograd/python_variable.cpp:1492` | C++ fast path 与 Python sharding propagation 的边界 |

## 18.5 可跑实验与 guided 边界

### 18.5.0 运行环境核对（本机实测）

在跑分布式实验之前，先固定运行平面，避免把源码 HEAD 与 wheel 混写：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import torch, torch.distributed as dist, sys
print('python:', sys.version.split()[0])
print('torch:', torch.__version__)
print('git_version:', torch.version.git_version)
print('gloo:', dist.is_gloo_available(), 'nccl:', dist.is_nccl_available(), 'cuda:', torch.cuda.is_available())
PY
python: 3.14.4
torch: 2.16.0+cpu
git_version: 3136e671b6655d0fc6b0ac390914ce030fdb473c
gloo: True nccl: False cuda: False
```

这组输出是本章所有 CPU 分布式实验的环境声明：Gloo 可用、NCCL/CUDA 不可用。源码锚点仍以 `/data/pytorch` 的 `2.17.0a0`/`fd9446a5b80c` 为准，不把 wheel 的 `3136e671b665` 套到源码行号上。

### 18.5.1 两进程 Gloo `all_reduce`（本机实测）

`ml/pytorch_maintainer/code/07_probe_distributed_gloo.py` 的关键代码：

```python
dist.init_process_group(
    "gloo", init_method=f"file://{store_path}", rank=rank, world_size=world
)
t = torch.tensor([rank + 1.0])
dist.all_reduce(t)
print(f"rank={rank} world_size={world} reduced={t.item()}", flush=True)
dist.destroy_process_group()
```

运行命令与 `07_gloo.txt` 的真实输出：

```text
$ .scratch/pytorch-env/bin/python ml/pytorch_maintainer/code/07_probe_distributed_gloo.py
rank=0 world_size=2 reduced=3.0
rank=1 world_size=2 reduced=3.0
```

可做的边界变化：

- 把 `world_size=1`，结果变成各自的 `1.0`；这提醒我们**单 rank 测试无法覆盖集合通信语义**。
- 把 `t` 改成不同的 dtype 或非连续张量，观察 `ProcessGroupGloo` 的校验与复制行为。
- 在两进程之间打印 `dist.get_backend()`、`dist.get_rank()`、`dist.get_world_size()`，验证 Python 包装层与 C++ `ProcessGroup` 的状态一致。

### 18.5.2 DDP、DTensor、FSDP2（本机 CPU 实测）

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/24_01_cpu_gloo_ddp_grad.py
.scratch/pytorch-env/bin/python ml/pytorch/code/25_01_dtensor_cpu_gloo.py
.scratch/pytorch-env/bin/python ml/pytorch/code/25_03_fsdp2_cpu_gloo.py
```

三条命令的完整输出分别在上面的 DDP、DTensor、FSDP2 小节摘录。它们都能在无 GPU 机器上跑，依赖只有 Gloo 和 `mp.spawn`。注意每个脚本都用 `tempfile.TemporaryDirectory()` 或临时 init 文件，避免在仓库里留下 store 文件；每个 worker 在 `finally` 中调用 `destroy_process_group()`，DDP 脚本还验证了 `after_spawn_initialized: False`。

### 18.5.3 NCCL/多卡（`guided`）

本机没有 CUDA 与 NCCL，不能给出真实 NCCL 日志。若你在带 GPU 的环境复现，最小闭环是：

1. 用 `torch.cuda.device_count()` 确认至少 2 张卡，用 `torch.distributed.is_nccl_available()` 确认构建可用。
2. 用 `torchrun --standalone --nproc_per_node=2 train.py` 启动；脚本内以 `LOCAL_RANK` 选择 `torch.device("cuda", local_rank)`，并把这个 `device_id` 传给 `init_process_group`。
3. 在 `all_reduce` 前后打印 tensor 的 device 和检查是否所有 rank 数值一致；对比 `backend="gloo"` 的 CPU 版本，确认差异来自设备与后端，而不是模型逻辑。
4. 若挂起，先用有限的 `timeout` 缩小等待时间，再检查 rank、world_size、设备绑定、集合调用次数是否在所有 rank 一致。

本段未实测，为理论预期行为。不要把 CPU 上 Gloo 通过当作 NCCL 通过；也不能把 NCCL 的显存/stream 问题归到 Python 层的 DDP 逻辑。

### 18.5.4 生命周期失败：三个可复现的边界（本机实测）

分布式 bug 不全是数值问题，很多是生命周期契约。下面三个调用都在本机 wheel 上真实失败，适合作为最小复现模板：

```text
$ .scratch/pytorch-env/bin/python - <<'PY'
import os, tempfile, torch, torch.distributed as dist
try:
    dist.all_reduce(torch.ones(1))
except Exception as e:
    print('before init:', type(e).__name__, str(e))
try:
    dist.init_process_group('gloo', init_method='env://', store=dist.HashStore(), rank=0, world_size=1)
except Exception as e:
    print('store+init_method:', type(e).__name__, str(e))
with tempfile.TemporaryDirectory() as d:
    init = os.path.join(d, 'init')
    dist.init_process_group('gloo', init_method=f'file://{init}', rank=0, world_size=1)
    try:
        dist.init_process_group('gloo', init_method=f'file://{init}', rank=0, world_size=1)
    except Exception as e:
        print('double init:', type(e).__name__, str(e))
    finally:
        dist.destroy_process_group()
PY
before init: ValueError Default process group has not been initialized, please make sure to call init_process_group.
store+init_method: AssertionError Cannot specify both init_method and store.
double init: ValueError trying to initialize the default process group twice!
```

三条错误分别对应 `torch/distributed/distributed_c10d.py:1960`、`:2402`、`:2386` 的检查。维护者写测试时，应该验证错误类型与关键信息，而不是只写 `with self.assertRaises(Exception)`；否则错误可能在别的层提前抛出，测试却仍然“通过”。

## 18.6 Review / 贡献视角

分布式补丁的 review，先问“修在哪层”，再问“测试是否覆盖真实契约”。可以按下面的顺序检查：

1. **层是否选对**：Python API 的参数校验/重定向、C++ `ProcessGroup` 的通用调度、具体 `Backend` 的设备实现、DDP `Reducer` 的 bucket 逻辑、FSDP/DTensor 的布局传播，改动职责不同。跨层修复要在 PR 描述里说明为什么不能放在更窄的层。
2. **是否改变了所有后端的默认行为**：只在 Gloo 上复现的问题，不应无条件改变 NCCL 或所有设备的默认路径；需要按 backend/device 能力限定，或给出跨后端的语义理由。
3. **异步与生命周期**：任何涉及 `Work`、future、stream、process group 创建/销毁的改动，都要检查异常路径是否仍能 wait/cleanup；`init_process_group` 的重复初始化、`destroy_process_group` 后的状态也属于契约。
4. **测试是否只有单 rank**：单 rank 通过不能证明集合语义。至少要有 2 rank 的 CPU/Gloo 测试，或用 `MultiProcessTestCase`；涉及 NCCL 的测试要明确硬件需求并标 skip 条件。
5. **是否保持梯度/张量语义**：DDP 的 bucket 顺序、平均方式、unused parameters；FSDP2 的 shard/reshard 时机；DTensor 的 placement propagation 与 `Partial` 归约，都需要用数值对照或布局断言，而不只是“不报错”。
6. **文档与错误信息**：后端不支持某设备、`init_method`/`store` 冲突、mesh 不一致导致挂起，都是用户可见契约；错误信息应该指出层和下一步，而不是只抛底层断言。

## 18.7 踩雷集锦

- **误区：DDP 会自动切分数据。** 正确认识：`DistributedDataParallel` 只同步梯度；输入分片由 `DistributedSampler` 或用户代码负责（`torch/nn/parallel/distributed.py:471-474`）。两个 rank 喂同样数据，梯度仍然“正确归约”，但训练信号是错的。
- **误区：`all_reduce` 返回结果张量。** 正确认识：它原地修改输入；同步模式返回 `None`，异步模式返回 `Work`（`torch/distributed/distributed_c10d.py:3967-3976`）。拿到 `Work` 不等待就读取 tensor，是竞态。
- **误区：有 Gloo 就能跑 NCCL 代码。** 正确认识：默认映射里 `cpu -> gloo`、`cuda -> nccl`，NCCL 的能力列表只有 CUDA（`torch/distributed/distributed_c10d.py:396-409`）；本机 `nccl=False`。跨设备/后端问题先检查 backend 与 tensor device。
- **误区：`Partial` 的 DTensor 已经是最终值。** 正确认识：`Partial(sum)` 只表示每个 rank 上有局部贡献，必须 `redistribute` 到 `Replicate` 等布局才会完成归约；本地值 `15`/`51` 与全局 `66` 的差异就是证据。
- **误区：FSDP2 的 `state_dict` 只是普通参数。** 正确认识：`state_dict` 里可以是 DTensor，逻辑形状与本地 shard 形状不同；加载、保存、优化器状态要按 FSDP2 的 DTensor 语义处理。
- **误区：用 `sleep` 解决 rank 同步。** 正确认识：集合通信要求所有 rank 以相同顺序调用；用 sleep 或 `TORCH_DISTRIBUTED_DEBUG` 猜测并不能修复协议不一致。先比对调用次数、group、rank 与 timeout。
- **误区：源码 HEAD 与 wheel 行为可以互相替代。** 正确认识：本课源码树是 `2.17.0a0`/`fd9446a5b80c`，运行 wheel 是 `2.16.0+cpu`/`3136e671b665`。本机实测只证明 wheel；源码行号只证明文件结构，不能把两者混写成同一版本的证据。

## 18.8 进阶层：从集合通信到 functional collectives

读完上面的路径后，可以继续追三条更深的线：

- **`Work` 与异步执行**：`ProcessGroupGloo::allreduce` 创建 `AsyncWork` 后交给线程池执行；`Work.wait()` 只是同步外壳。理解 `Work` 的 future、超时与异常传播，才能解释“某 rank 卡住”时是通信没发、通信没等，还是 autograd hook 没触发。
- **DDP communication hook**：`Reducer::run_comm_hook` 与 `run_allreduce_hook`（`torch/csrc/distributed/c10d/reducer.cpp:987-1000`）允许把默认 all-reduce 替换成自定义梯度压缩/分桶策略；这里是 FSDP 之外另一条性能与正确性交汇路径。
- **functional collectives 与 DTensor**：Python 层 `__torch_function__` 会尝试把 legacy distributed op 重定向到 functional collectives（`torch/distributed/distributed_c10d.py:3926-3939`），DTensor 的 C++ fast path 则在 `dispatchDTensorOp` 中先查 sharding cache（`torch/csrc/autograd/python_variable.cpp:1531-1540`）。这也是 `torch.compile`、export、DTensor、分布式训练交叉问题的入口，练习 D 会从这里开始做跨子系统 trace。

## 动手练习

1. **把两进程实验变成 3 进程**：修改 `07_probe_distributed_gloo.py` 的 `nprocs/world_size` 为 3，确认每个 rank 的输入是 `1/2/3` 时 all-reduce 结果是 `6.0`。记录命令、输出与 `init_method` 文件清理方式。
2. **验证 DDP 的数据切分契约**：在 `24_01_cpu_gloo_ddp_grad.py` 中让两个 rank 使用同一 batch，比较梯度与单进程 full-batch；解释为什么“梯度一致”不等于“训练语义正确”。
3. **观察 DTensor 的 `Partial`**：在 `25_01_dtensor_cpu_gloo.py` 中去掉 `total.redistribute(...)`，只打印 `to_local()`；再用 `redistribute(mesh, [Replicate()])` 对比。回答：哪些通信是布局转换触发的，哪些是算子语义要求的？
4. **写一个故障定位小记**：任选下表一个现象，给出“现象 → 先看哪个层 → 两条源码锚点 → 一个可跑验证命令”：`init_process_group` 重复初始化、DDP 梯度不一致、FSDP2 参数形状变化、DTensor 结果停在 `Partial`。

## 本章重点整理

- `init_process_group` 先检查默认组唯一性、`store`/`init_method` 互斥、backend 推断，再通过 rendezvous + `PrefixStore` 创建默认进程组（`torch/distributed/distributed_c10d.py:2272`、`:2386`、`:2402`、`:2513`）。
- Python `all_reduce` 负责协议重定向、复数/参数检查、options、coalescing 和 `Work.wait()`；C++ `ProcessGroup`/dispatcher 负责按设备选 `Backend`，Gloo/NCCL 各自实现 transport（`torch/distributed/distributed_c10d.py:3867`、`torch/csrc/distributed/c10d/ProcessGroup.hpp:258`、`torch/csrc/distributed/c10d/Ops.cpp:224`）。
- DDP 不切输入；它按 bucket 在反向中 all-reduce 梯度，`Reducer::finalize_backward` 等待通信完成（`torch/nn/parallel/distributed.py:471`、`torch/csrc/distributed/c10d/reducer.cpp:1002`、`:1825`）。
- FSDP2 用 DTensor 表示 sharded 参数，forward 前 all-gather、forward 后/backward 前后按策略 reshard，梯度 reduce-scatter；`state_dict` 的 DTensor 语义是 review 重点。
- DTensor 的 `Shard`/`Replicate`/`Partial` 是逻辑布局；本地 shard 形状不等于全局形状，`Partial` 需要显式或算子语义驱动的通信。
- 本机可用 Gloo 做 2 进程 CPU 实测；NCCL/多 GPU 必须标 `guided`，不能伪造结果。

## 自我检核

- [ ] 我能不看笔记画出 `init_process_group → rendezvous → ProcessGroup → c10d::allreduce_ → Backend` 的路径，并说出三个错误检查点。
- [ ] 我能解释 `dist.all_reduce` 为什么是原地操作，以及 `async_op=True` 时为什么必须保存并等待 `Work`。
- [ ] 我能从 `reducer.cpp` 的 `autograd_hook` 追到 `all_reduce_bucket` 与 `finalize_backward`，并说明 bucket 反转的原因。
- [ ] 我能解释 FSDP2 的 unshard/reshard 生命周期，以及为什么 `before_fwd`、`inside_fwd`、`after_fwd` 的参数形状不同。
- [ ] 我能用 `Shard`/`Replicate`/`Partial` 解释 `25_01` 的三条矩阵乘输出，并指出 CPU all-to-all fallback 是后端能力限制。
- [ ] 我知道哪些结论来自本机 wheel 实测、哪些来自 `/data/pytorch` 源码、哪些是 `guided`。

## 延伸阅读

- **PyTorch Distributed 文档（官方）**：https://pytorch.org/docs/stable/distributed.html 。读 `init_process_group`、`all_reduce`、`Work` 与 backend 表格，确认 API 语义；与本章 `distributed_c10d.py` 的包装层对照，重点看 async/sync 与设备约束。
- **PyTorch FSDP2 文档与源码**：`/data/pytorch/torch/distributed/fsdp/_fully_shard/_fully_shard.py` 与 `/data/pytorch/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py`。读 `fully_shard` 的 docstring、`unshard`/`reshard` 与参数组 all-gather，理解“分片参数如何暂时变成完整参数”。
- **DTensor 设计文档与源码**：`/data/pytorch/torch/distributed/tensor/_api.py`、`/data/pytorch/torch/distributed/tensor/_dispatch.py`、`/data/pytorch/torch/distributed/device_mesh.py`。读 `Placement`、`DeviceMesh` 的 SPMD 要求与 `dispatchDTensorOp` 的 fast path，建立布局传播直觉。
- **Gloo 源码**：`/data/pytorch/torch/csrc/distributed/c10d/ProcessGroupGloo.cpp`。重点读构造函数、`allreduce`、`AsyncWork` 与线程池；配合本章 CPU 两进程实验理解“Python 一行调用如何变成 work item”。
- **NCCL 与 `torchrun` 文档（guided）**：https://pytorch.org/docs/stable/elastic/run.html 与 https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/ 。读 `torchrun` 启动、rank 环境变量和 NCCL 基本调试；没有 GPU 时只读不跑，不要编造多卡日志。

→ [练习 D：跨子系统 trace](./practice-d-cross-subsystem-trace.md)
