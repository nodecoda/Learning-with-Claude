# Ch 25 — FSDP、DTensor 与模型并行：参数切分、分片集合通信与 CPU/Gloo 实测

> **目标**：理解单卡放不下模型状态时，参数、梯度、优化器状态如何被切分；分清数据并行分片（ZeRO / FSDP）、张量并行（TP）与流水线并行（PP）各自切什么、通信什么；能在 CPU/Gloo 上实测 DTensor 的 `Shard`/`Replicate`/`Partial`、`parallelize_module` 的 TP 切分和 FSDP2 `fully_shard` 的生命周期。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`，Linux x86_64，4 物理核 / 8 逻辑核，15 GiB RAM，无 GPU；`is_gloo_available() == True`，NCCL/MPI 不可用。`code/25_01`–`25_04` 均在 2 个 CPU 进程 + Gloo 上实测；GPU/NCCL、混合精度、offload、多机 TP/PP 与 `torch.distributed.pipelining` 标 `guided`。

## 为什么需要这个？

[Ch 24 — DDP](./24-ddp.md) 的每个 rank 都保存完整模型：参数、梯度、优化器状态各一份。设参数量为 $P$，用 fp32 训练加 Adam，每个参数要存：

- 参数本身：4 字节
- 梯度：4 字节
- Adam 的一阶动量 `exp_avg`：4 字节
- Adam 的二阶动量 `exp_avg_sq`：4 字节

合计 16 字节/参数；若混合精度训练还保留 fp32 master weights、bf16/fp16 参数副本或额外缩放缓冲，常到 18–20 字节/参数。一个 1B 参数的模型仅训练状态就约 16 GB；7B 模型约 112 GB，单张 24 GB 显卡连优化器状态都放不下。**数据并行增加吞吐，但不降低每份模型状态的内存**。

这一章要解决的就是“单卡放不下”的三条路线：

| 路线 | 切什么 | 何时使用 | 主要代价 |
| --- | --- | --- | --- |
| 数据并行 + 状态分片（ZeRO/FSDP） | 参数、梯度、优化器状态按 rank 分片 | 模型单层能算，但完整状态放不下 | 每层 forward/backward 前后的集合通信 |
| 张量并行（TP） | 单层权重按维度切到多个 rank | 单层本身就很大（大 Linear/Attention） | 每层内部都要 all-reduce / all-gather |
| 流水线并行（PP） | 按层切成阶段，每 rank 放几层 | 层数很多、模型很深 | micro-batch 调度与流水线气泡 |

三者可以叠加：常见的大模型训练拓扑是“TP 在机内、PP 跨机、DP/FSDP 包住各层”，即 3D 并行。DTensor 是这些切分方式的统一张量抽象，FSDP2 则建立在 DTensor 之上。

本章与 [Ch 07 — Device 与异步](./07-device-streams-and-async.md)、[Ch 16 — 损失与优化器](./16-loss-and-optimizers.md) 相连：显存账本里的“优化器状态”就是 `optimizer.state_dict()` 里的动量；集合通信则和 Ch 24 的 all-reduce 同属 `torch.distributed` 原语。

## 先建立直觉

先看一个 16→32→4 的小 MLP 在 DDP、FSDP、TP 下的切法差异（示例形状，不代表真实模型大小）：

```
DDP（Ch 24）：每个 rank 都有完整层
  rank0: fc1[32,16]  fc2[4,32]   ← 完整副本
  rank1: fc1[32,16]  fc2[4,32]   ← 完整副本
  forward/backward 本地算，backward 后 all-reduce 梯度

FSDP2 / ZeRO-3：每层参数按行切，计算前临时拼回来
  存储：rank0: fc1 行 0..15      rank1: fc1 行 16..31
  forward 进入 fc1：all-gather 出完整 [32,16] → 两个 rank 都算完整 fc1
  forward 离开 fc1：丢掉非本地行，恢复 [16,16]
  backward：再 all-gather 参数，算完梯度后 reduce-scatter，
            每个 rank 只保留自己那半的梯度

TP（Colwise + Rowwise）：一层的矩阵乘拆到两个 rank，输出保持正确
  fc1 按输出维切（Colwise）：rank0 算前 16 个神经元，rank1 算后 16 个
  fc2 按输入维切（Rowwise）：rank0/rank1 各算部分和，再 all-reduce 相加
  → 单层权重减半，但每层都要通信
```

一句话记忆：**FSDP 切“整份模型状态”，TP 切“单个矩阵乘”，PP 切“层的顺序”**。

### 显存账本：为什么 16–20 bytes/param 很关键

对 $P$ 个参数、world size 为 $W$，忽略激活值、临时缓冲和碎片，各方案的每 rank 训练状态为：

| 方案 | 每 rank 参数元素 | 每 rank 梯度元素 | 每 rank 优化器状态元素（Adam m+v） | 总元素 |
| --- | --- | --- | --- | --- |
| DDP | $P$ | $P$ | $2P$ | $4P$ |
| ZeRO-1 | $P$ | $P$ | $2P/W$ | $2P + 2P/W$ |
| ZeRO-2 | $P$ | $P/W$ | $2P/W$ | $P + 3P/W$ |
| ZeRO-3 / FSDP full shard | $P/W$ | $P/W$ | $2P/W$ | $4P/W$ |

表中每元素按 fp32 的 4 字节计，所以 DDP 每参数是 $4 \times 4 = 16$ B（参数 4 B + 梯度 4 B + Adam 两个动量 8 B）。代回 7B 参数、W=8（十进制 GB）：

- DDP：$7\times 10^9 \times 16 = 112$ GB/rank；
- ZeRO-1：$28 + 28 + 7 = 63$ GB/rank；
- ZeRO-2：$28 + 3.5 + 7 = 38.5$ GB/rank；
- ZeRO-3 / FSDP：$112 / 8 = 14$ GB/rank（计算某层时临时 all-gather 完整层）。

这就是为什么“有 8 张 24 GB 卡”不代表“7B 模型一定能用普通 DDP 训练”：DDP 每张卡都要 112 GB 状态，ZeRO-2 仍要 38.5 GB，而 FSDP full shard 才降到 14 GB 量级。激活值、通信缓冲和 CUDA context 还没有算进去。以上是算术示例，不是本机实测（本机无 GPU）。

### ZeRO 三阶段与 FSDP 的对应关系

DeepSpeed ZeRO 把数据并行的冗余状态逐级切开：

1. **Stage 1**：只切优化器状态。每个 rank 仍需完整参数和梯度；在 backward 后 reduce-scatter 梯度，各 rank 更新自己负责的优化器状态，再 all-gather 更新后的参数。
2. **Stage 2**：再切梯度。backward 中每个参数的梯度直接 reduce-scatter 到负责的 rank，避免每 rank 保存完整梯度。
3. **Stage 3**：连参数也切。计算某层前 all-gather 参数，用完立即释放非本地分片；backward 中再 all-gather 一次，并把梯度 reduce-scatter。FSDP 的 full shard 就是这一路线的 PyTorch 原生实现。

PyTorch 2.16 的 FSDP1 `ShardingStrategy` 枚举实测为：`FULL_SHARD`、`SHARD_GRAD_OP`、`NO_SHARD`、`HYBRID_SHARD`、`_HYBRID_SHARD_ZERO2`。其中 `FULL_SHARD` 对应 ZeRO-3，`SHARD_GRAD_OP` 对应 ZeRO-2，`NO_SHARD` 退化为 DDP 式分片（但用 FSDP 包装器），`HYBRID_SHARD` 是机内 full shard + 机间复制。FSDP2 的 `fully_shard` 默认按 full shard 工作，`reshard_after_forward` 可控制 forward 后是否立刻重新分片。

## DTensor：把“分片”变成张量类型

DTensor（Distributed Tensor）是 PyTorch 2.x 的分布式张量抽象：逻辑上它是一个全局张量（`shape`、`dtype` 和普通张量相同），物理上每个 rank 只持有其中一个分片（`to_local()` 返回本地张量）。它由两部分描述：

- `DeviceMesh`：哪些 rank 组成网格、设备类型是什么。2.16 中 `DeviceMesh("cpu", [0, 1])` 表示一维 CPU 网格；`str()` 为 `DeviceMesh((2,), 'cpu', stride=(1,))`。多维网格可以命名字段（如 `("dp", "tp")`），本章只实测一维。
- `placements`：每个网格维上的放置方式：
  - `Shard(dim)`：沿张量第 `dim` 维切分，字符串表示为 `S(dim)`；
  - `Replicate()`：每个 rank 都持有一份完整副本，表示为 `R`；
  - `Partial()`：每个 rank 持有部分和（尚未归约），表示为 `P(sum)`，表示归约语义为求和。

`distribute_tensor(tensor, device_mesh, placements)` 从 `src_data_rank`（默认 0）的完整张量构造 DTensor。脚本 [`code/25_01_dtensor_cpu_gloo.py`](./code/25_01_dtensor_cpu_gloo.py) 在 2 个 CPU 进程上构造 `arange(12).reshape(4, 3)`（示例形状 4×3，共 12 个元素），实测输出节选（进程号与时间戳省略）：

```text
[rank1]:W... CPU process group does not support alltoall yet, falling back with allgather + chunk!
=== rank0 error=None
  mesh: DeviceMesh((2,), 'cpu', stride=(1,))
  shard: {'name': 'Shard(0)', 'shape': [4, 3], 'placements': ['S(0)'], 'local_shape': [2, 3]}
  shard_local: [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
  rep: {'name': 'Replicate', 'shape': [4, 3], 'placements': ['R'], 'local_shape': [4, 3]}
  sum_partial: {'name': 'sum()', 'shape': [], 'placements': ['P(sum)'], 'local_shape': []}
  sum_partial_local: 15.0
  sum_replicated_local: 66.0
  mm_s0_s0: {'name': 'Shard(0) @ Replicate', 'shape': [4, 4], 'placements': ['S(0)'], 'local_shape': [2, 4]}
  mm_rep_s1: {'name': 'Replicate @ Shard(1)', 'shape': [4, 4], 'placements': ['S(1)'], 'local_shape': [4, 2]}
  mm_s1_s0: {'name': 'Shard(1) @ Shard(0)', 'shape': [4, 4], 'placements': ['P(sum)'], 'local_shape': [4, 4]}
=== rank1 error=None
  shard_local: [[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]
  sum_partial_local: 51.0
  sum_replicated_local: 66.0
```

逐条读：

- **`Shard(0)`**：全局形状仍是 `[4, 3]`，但每个 rank 的 `to_local()` 是 `[2, 3]`。rank0 拿第 0–1 行（0..5），rank1 拿第 2–3 行（6..11），拼起来才是完整张量。
- **`Replicate()`**：本地形状 `[4, 3]`，两个 rank 拿完整数据，没有切分。
- **`sum()` 产生 `Partial(sum)`**：全局求和是 0..11 之和 66；rank0 本地部分和 15，rank1 本地部分和 51。`partial` 不是最终答案，因为两个 rank 都只有自己那一半的贡献。`redistribute(mesh, [Replicate()])` 触发一次 all-reduce（求和），两个 rank 的本地值都变成 66.0。
- **矩阵乘的 placement 传播**是 TP 的理论基础：
  - `Shard(0) @ Replicate` → `S(0)`：左矩阵按行切，输出也按行切，右矩阵复制即可，不额外通信；
  - `Replicate @ Shard(1)` → `S(1)`：右矩阵按列切，输出按列切，左矩阵复制即可；
  - `Shard(1) @ Shard(0)` → `P(sum)`：内维（3）在两边都被切分，每个 rank 算出的是部分积，需要 all-reduce 求和后才得到完整的 `[4, 4]`。

第一行的 Gloo warning 是实测行为：CPU 进程组暂不支持 all-to-all，需要 all-to-all 的重分布会回退成 all-gather + chunk。功能正确，但性能路径与 GPU/NCCL 不同；在 GPU 上这段提示通常不会出现（`guided`）。

**Placement 是运行时契约，不是注解。** 把 `Shard(0)` 的数据送进要求不同 placement 的算子时，DTensor 可能自动插入 `redistribute` 通信，也可能在 sharding propagation 失败时抛 `RuntimeError`。排查时先打印每个张量的 `placements` 与 `to_local().shape`，再对照上面的传播规则；看到 `.to_local()` 只是本地分片，把它当“完整张量”继续做需要全局语义的运算就会算错。

## Tensor Parallel：用 `parallelize_module` 切一个 MLP

[`code/25_02_tp_parallelize_cpu.py`](./code/25_02_tp_parallelize_cpu.py) 把 `fc1: Linear(8, 16)` 和 `fc2: Linear(16, 4)` 的示例 MLP 用两路 TP 切分：

```python
# 摘自 code/25_02_tp_parallelize_cpu.py（完整可运行脚本）
from torch.distributed.tensor import DeviceMesh
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)

mesh = DeviceMesh("cpu", [0, 1])
model = parallelize_module(
    model,
    mesh,
    {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()},
)
```

为什么这样配：

- `fc1` 是第一个线性层，权重形状 `[out=16, in=8]`。`ColwiseParallel()` 沿**输出维**切列，于是 `fc1.weight` 的 placement 为 `S(0)`，每 rank 的局部形状 `[8, 8]`（两个 rank 拼回 16 行）。输入 `x` 保持复制，各 rank 计算不同输出神经元，得到输出 `[B, 8]`，它天然按特征维分片。
- `fc2` 紧接着消费这个分片特征，权重形状 `[out=4, in=16]`。`RowwiseParallel()` 沿**输入维**切，placement 为 `S(1)`，局部形状 `[4, 8]`。每个 rank 算的是输出的一部分和，`RowwiseParallel` 在输出处安排一次 all-reduce，把部分和相加后恢复为完整的 `[B, 4]`。

本机实测（2 个 rank，batch=3，3 步 SGD，初始化种子 7）：

```text
single-process losses: [0.776712715626, 0.690509021282, 0.620242297649]
rank0: losses=[0.776712715626, 0.690509021282, 0.620242297649] max_loss_diff=0.000e+00 out_diff=5.960e-08
  fc1.weight: {'type': 'DTensor', 'placements': ['S(0)'], 'local_shape': [8, 8]}
  fc2.weight: {'type': 'DTensor', 'placements': ['S(1)'], 'local_shape': [4, 8]}
rank1: losses=[0.776712715626, 0.690509021282, 0.620242297649] max_loss_diff=0.000e+00 out_diff=5.960e-08
  fc1.weight: {'type': 'DTensor', 'placements': ['S(0)'], 'local_shape': [8, 8]}
  fc2.weight: {'type': 'DTensor', 'placements': ['S(1)'], 'local_shape': [4, 8]}
```

三个观察：

- 两个 rank 的 loss 与单进程对照的最大差是 `0.000e+00`，输出最大差 `5.960e-08`，属于 all-reduce 归约顺序的浮点舍入。TP 改变的是计算/存储布局，不改变数学结果。
- 参数类型变成了 `DTensor`，两个 rank 的 `placements` 和局部形状相同，但各自保存不同的分片。`parallelize_module` 不只切权重，还插入了输入/输出布局转换和必要的集合通信。
- `fc1.weight` 全局形状 `[16, 8]` 被均分到 2 个 rank（每 rank `[8, 8]`），`fc2.weight` 全局 `[4, 16]` 按输入维切（每 rank `[4, 8]`）。16 能被 2 整除，属于均分情形；不能整除时的行为本章未展开，使用前要在目标 shape 上检查分片与上下游布局。

2.16 的 `torch.distributed.tensor.parallel` 还导出 `SequenceParallel`、`PrepareModuleInput`、`PrepareModuleOutput`，以及 `loss_parallel` 用于并行交叉熵；多卡 NCCL 下的 TP + Sequence Parallel 性能与用法按官方 TP 教程验证（`guided`）。本机只验证了 CPU/Gloo 的 `ColwiseParallel`/`RowwiseParallel`。

## FSDP2：`fully_shard` 在 CPU/Gloo 上的真实生命周期

FSDP2 的入口是 `torch.distributed.fsdp.fully_shard`（2.16 已导出）。它把每个参数按第 0 维切到 `DeviceMesh` 上，参数本身以 `DTensor`（`Shard(0)`）形式存在；forward 时需要完整参数时做 all-gather，计算后重新分片；backward 中计算梯度后 reduce-scatter。脚本 [`code/25_03_fsdp2_cpu_gloo.py`](./code/25_03_fsdp2_cpu_gloo.py) 对两层 `Linear` 分别调用 `fully_shard(layer, mesh=mesh)`，再对根模型调用一次 `fully_shard(model, mesh=mesh)`（根层负责输入输出与通信调度）：

```python
# 摘自 code/25_03_fsdp2_cpu_gloo.py（完整可运行脚本）
mesh = torch.distributed.device_mesh.init_device_mesh("cpu", (world,))
torch.manual_seed(7)
model = MLP()
for layer in (model.fc1, model.fc2):
    fully_shard(layer, mesh=mesh)
fully_shard(model, mesh=mesh)
```

每次 forward 前打印参数本地形状，并在 `fc1` 的 `forward` 里记录进入层时的权重本地形状；两个 rank 各取 4 个样本（共 8 个，等价于全局 batch 8）。本机实测输出：

```text
single full-batch loss=1.0467282534
rank0: local_loss=1.1530916691 before_fwd_fc1=[8, 8] inside_fc1=[16, 8] inside_fc2=[4, 16] after_fwd_fc1=[8, 8] after_bwd_fc1=[8, 8]
  grad_local_shapes: {'fc1.weight': [8, 8], 'fc1.bias': [8], 'fc2.weight': [2, 16], 'fc2.bias': [2]}
  state_dict: {'fc1.weight': {'type': 'DTensor', 'shape': [16, 8], 'full_shape': [16, 8]}, 'fc1.bias': {'type': 'DTensor', 'shape': [16], 'full_shape': [16]}, 'fc2.weight': {'type': 'DTensor', 'shape': [4, 16], 'full_shape': [4, 16]}, 'fc2.bias': {'type': 'DTensor', 'shape': [4], 'full_shape': [4]}}
rank1: local_loss=0.9403648973 before_fwd_fc1=[8, 8] inside_fc1=[16, 8] inside_fc2=[4, 16] after_fwd_fc1=[8, 8] after_bwd_fc1=[8, 8]
  grad_local_shapes: {'fc1.weight': [8, 8], 'fc1.bias': [8], 'fc2.weight': [2, 16], 'fc2.bias': [2]}
  state_dict: {'fc1.weight': {'type': 'DTensor', 'shape': [16, 8], 'full_shape': [16, 8]}, 'fc1.bias': {'type': 'DTensor', 'shape': [16], 'full_shape': [16]}, 'fc2.weight': {'type': 'DTensor', 'shape': [4, 16], 'full_shape': [4, 16]}, 'fc2.bias': {'type': 'DTensor', 'shape': [4], 'full_shape': [4]}}
full_tensor gradient vs single full-batch:
  fc1.weight: rank0 diff=2.980e-08 rank1 diff=2.980e-08 allclose=True
  fc1.bias: rank0 diff=7.451e-09 rank1 diff=7.451e-09 allclose=True
  fc2.weight: rank0 diff=2.235e-08 rank1 diff=2.235e-08 allclose=True
  fc2.bias: rank0 diff=2.980e-08 rank1 diff=2.980e-08 allclose=True
```

读懂这些数字，就理解了 FSDP2 的完整一轮：

- **分片存储**：`before_fwd_fc1=[8, 8]`，即 `fc1.weight` 全局 `[16, 8]` 的一半。`fc2.weight` 全局 `[4, 16]`，按第 0 维切后本地 `[2, 16]`，所以 `grad_local_shapes` 里 `fc2.weight` 是 `[2, 16]`、`fc2.bias` 是 `[2]`。
- **forward 前 all-gather**：进入 `fc1` 时 `inside_fc1=[16, 8]`，说明两个 rank 都临时拿到了完整权重；`fc2` 同理 `inside_fc2=[4, 16]`。forward 结束后 `after_fwd_fc1=[8, 8]`，非本地分片被释放。这是“用通信换显存”的核心。
- **backward 再 all-gather + reduce-scatter**：`after_bwd_fc1=[8, 8]`，且每 rank 的 `grad` 也是分片形状。用 `p.grad.full_tensor()` 拼出全局梯度后，与单进程 full-batch 梯度的最大差在 `2.98e-08` 以内，`allclose=True`。
- **loss 也满足加权平均**：两个 rank 的局部 loss 平均为 `(1.1530916691 + 0.9403648973) / 2 = 1.0467282832`，与单进程 full-batch 的 `1.0467282534` 差约 `3e-8`，和梯度结论一致。局部 loss 不同只是因为两个 rank 看到不同的 4 个样本。
- **`state_dict` 里的值是 `DTensor`**：`shape` 是全局形状，`full_tensor()` 也是全局形状；直接取 `to_local()` 得到的是本 rank 分片。保存全量 checkpoint 时对每个值调用 `full_tensor()`（或官方提供的 full state dict 工具），保存分片 checkpoint 时保留 DTensor/DCP 格式并带上 mesh 信息，否则加载端无法还原分片布局。

`fully_shard` 的 2.16 签名（`inspect.signature` 实测）包含 `mesh`、`reshard_after_forward`、`shard_placement_fn`、`mp_policy`、`offload_policy`、`ignored_params`、`dp_mesh_dims`。`mp_policy` 默认是 `MixedPrecisionPolicy(param_dtype=None, reduce_dtype=None, output_dtype=None, cast_forward_inputs=True)`，`offload_policy` 默认是 `OffloadPolicy()`（不分 offload）。`reshard_after_forward` 默认 `None`：对非根模块取 `True`（forward 后重新分片），对根模块取 `False`（保留完整参数到 backward，省一次 all-gather）；传 `True`/`False` 可逐模块覆盖，传 `int` 表示 forward 后 reshard 到的 world size（例如按机内卡数）。文档要求 `fully_shard` 自底向上调用（先子模块、再根模块），与 25_03 的顺序一致；25_03 里 `fc1` 是非根模块，所以默认 `after_fwd_fc1=[8, 8]`。

## FSDP1 与 FSDP2：名字、CPU 限制与真实报错

很多旧教程使用 FSDP1 的 `FullyShardedDataParallel`。2.16 的 `torch.distributed.fsdp` 包同时导出两套 API：FSDP1 的 `FullyShardedDataParallel` 与 FSDP2 的 `fully_shard`、`FSDPModule`。需要注意两个本机实测事实：

1. **没有 `FSDP` 这个包级导出名**。执行 `from torch.distributed.fsdp import FSDP` 在本机报：

   ```text
   ImportError: cannot import name 'FSDP' from 'torch.distributed.fsdp'
   ```

   应写成 `from torch.distributed.fsdp import FullyShardedDataParallel as FSDP`，或直接使用 FSDP2 的 `fully_shard`。

2. **FSDP1 在 CPU 上默认拒绝初始化**。脚本 [`code/25_04_fsdp1_cpu_limits.py`](./code/25_04_fsdp1_cpu_limits.py) 先不传 `device_id`，再显式传 `device_id=torch.device("cpu")`，实测输出：

```text
=== FSDP1 without device_id on CPU/Gloo
rank0: RuntimeError: FSDP needs a non-CPU accelerator device, but no accelerator device is detected.
rank1: RuntimeError: FSDP needs a non-CPU accelerator device, but no accelerator device is detected.
=== FSDP1 with device_id=torch.device('cpu')
rank0: losses=[0.8522478342, 0.6230542064] param_names=['_fsdp_wrapped_module._flat_param']
rank1: losses=[0.8522478342, 0.6230542064] param_names=['_fsdp_wrapped_module._flat_param']
```

第一条说明 FSDP1 假设运行在加速器上，默认从当前 accelerator 推断 device；CPU-only 环境没有 accelerator，就抛 `RuntimeError`。第二条说明显式给 CPU device 之后 FSDP1 也能跑通 2 个 rank 的两步训练，并且参数名变成扁平的 `_fsdp_wrapped_module._flat_param`：FSDP1 把模块参数 flatten 成一个 `FlatParameter`（`torch.distributed.fsdp` 导出 `FlatParameter`），再对这个扁平张量做分片。两个 rank 的 loss 完全相同，是因为这个脚本让两个 rank 用了同一组完整输入，只验证包装器能运行，不是数据并行对照。

FSDP1 的构造签名（`inspect.signature` 实测）支持 `process_group`、`sharding_strategy`、`cpu_offload`、`auto_wrap_policy`、`backward_prefetch`、`mixed_precision`、`ignored_modules`、`param_init_fn`、`device_id`、`sync_module_states`、`forward_prefetch`、`limit_all_gathers`、`use_orig_params`、`ignored_states`、`device_mesh`。FSDP2 的 `fully_shard` 省掉了包装器动作：直接原地把模块的每个 Parameter 替换为 DTensor，参数仍保留原名字和逐参数结构，不再依赖 `FlatParameter` 和 `use_orig_params`。新项目优先 FSDP2；维护 FSDP1 代码时再读 `ShardingStrategy` 与 `auto_wrap_policy`。

## 底层机制：all-gather、reduce-scatter 与通信量

FSDP 每一步的集合通信可以画成下面这张图（以单层权重 $W$、world size 2 为例）：

```
参数状态（始终分片存储）：
  rank0: W[0]        rank1: W[1]        （各占一半）

forward 进入该层：
  rank0: W[0] ─┐
               ├── all-gather ──► rank0 得到完整 W，rank1 得到完整 W
  rank1: W[1] ─┘
  计算 y = x @ W^T
  离开该层（reshard_after_forward=True）：释放非本地分片，回到 W[0] / W[1]

backward：
  all-gather 参数 → 计算 dL/dW（每 rank 有本地 batch 的部分梯度）
  reduce-scatter 梯度 → rank0 得到 sum 后的 g[0]，rank1 得到 g[1]
  optimizer 用各自分片参数与分片梯度更新，参数继续分片
```

这里有两个容易混淆的点：

- **FSDP 的 forward 也要 all-gather 参数**。DDP 只在 backward all-reduce 梯度；FSDP 为了执行一层计算，需要先把该层参数拼出来，所以通信模式是“前向 all-gather + 反向 all-gather + 反向 reduce-scatter”。子模块默认 `reshard_after_forward=True`，前向用完即分片，显存省得更多，但反向还需要再收集；根模块默认 `False`，完整参数保留到反向。
- **梯度是分片的**。脚本 25_03 的 `grad_local_shapes` 已经验证：每个 rank 的 `p.grad` 是本地分片，不是全局梯度。若你在 FSDP 下直接对 `p.grad` 做全局范数、梯度裁剪或自定义优化器，必须意识到它只是本地 shard；需要全局语义时先 `full_tensor()` 或使用 PyTorch 提供的分布式工具。

### 混合精度与 offload（guided）

FSDP2 的 `MixedPrecisionPolicy` 有四个主要字段：`param_dtype`、`reduce_dtype`、`output_dtype`、`cast_forward_inputs`。典型配置是参数与计算用 bf16、梯度归约用 fp32：

```python
# 摘自 2.16 MixedPrecisionPolicy 签名（guided，GPU 上未实测）
from torch.distributed.fsdp import MixedPrecisionPolicy

mp_policy = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16,
    reduce_dtype=torch.float32,
    output_dtype=None,
)
fully_shard(module, mesh=mesh, mp_policy=mp_policy)
```

这段代码的签名来自本机 `inspect.signature`，但 bf16 参数收集/归约的实际数值与显存收益**未在本机实测**（无 GPU，且本机实验只测了默认 fp32 路径），标 `guided`。读官方 FSDP2 文档与源码 `torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py` 可确认：all-gather 时按 `param_dtype` 转换参数，reduce-scatter 时按 `reduce_dtype` 归约梯度，根模块的 `output_dtype` 控制输出。CPU 上想做低精度训练可先用 [Ch 21 — 混合精度](./21-mixed-precision-and-low-precision.md) 的 `torch.autocast`，它和 FSDP 的 `MixedPrecisionPolicy` 是两套机制，不要混为一谈。

Offload 用 `CPUOffloadPolicy(pin_memory=True)`（FSDP2）或 `cpu_offload=CPUOffload(offload_params=True)`（FSDP1）。它把分片参数/梯度放在 CPU 内存，需要计算时经 PCIe 搬到 GPU。结果是“用 PCIe 带宽换显存”，在小 batch、通信受限或 PCIe 慢的机器上可能让每步明显变慢；本机无 GPU，CPU offload 路径未实测，`guided`。若 CPU 内存也放不下，考虑 NVMe offload 或更细的分片/并行组合，但那已超出本章范围。

**BatchNorm 与 FSDP**：FSDP 不会自动把各 rank 的 BatchNorm 当前 batch 统计量合并。每个 rank 只看到自己的本地 batch，`running_mean/running_var` 是普通 buffer；需要跨 rank 统计时要使用 `SyncBatchNorm`（GPU）或改用 LayerNorm/GroupNorm。本机 CPU/Gloo 实测过 `SyncBatchNorm` 直接报 `ValueError: SyncBatchNorm layers only work with GPU modules`（见 [Ch 24](./24-ddp.md)），FSDP 下同理不能靠 CPU 路径验证 GPU 的同步行为，`guided`。

## 对比与取舍

| 方案 | 参数 | 梯度 | 优化器状态 | 通信模式 | 适用场景 | 主要限制 |
| --- | --- | --- | --- | --- | --- | --- |
| DDP | 复制 | 复制 | 复制 | backward 后 all-reduce 梯度 | 模型状态能放进单卡，追求实现简单 | 每卡内存随模型线性增长 |
| FSDP1 `FULL_SHARD` | 分片 | 分片 | 分片 | 前/反向 all-gather + 反向 reduce-scatter | 单卡状态放不下，需要成熟包装器 | FlatParameter、配置项多；CPU 需显式 `device_id` |
| FSDP2 `fully_shard` | DTensor 分片 | 分片 | 分片 | 同上，按模块 all-gather/reshard | 新项目、需要 per-parameter 控制 | 2.16 API 较新；部分 GPU 路径未在本机实测 |
| FSDP1 `SHARD_GRAD_OP` | 复制 | 分片 | 分片 | backward 后 reduce-scatter | 只放不下优化器/梯度 | 参数仍每卡一份，省内存不如 full shard |
| TP（Colwise/Rowwise） | 按层内维切 | 按层内维切 | 按层内维切 | 每层 all-reduce / all-gather | 单层太大，机内高带宽（如 NVLink） | 通信频繁，依赖层内维度可整除；跨机带宽不够时效率低 |
| PP（pipeline） | 按层分阶段 | 按层分阶段 | 按层分阶段 | 相邻 stage 传激活/梯度 | 层数多，模型很深 | 需要 micro-batch 调度，有气泡；本机未实测 |

几个选择建议：

- **模型能放进单卡**：先用 DDP，不要为了“看起来分布式”上 FSDP；FSDP 的 all-gather/reshard 对小模型往往是额外开销。
- **参数放得下、优化器状态放不下**：优先考虑 ZeRO-2 式方案（FSDP1 `SHARD_GRAD_OP` 或 FSDP2 的对应策略），通信和实现成本介于 DDP 与 full shard 之间。
- **参数本身都放不下**：FSDP full shard（FSDP2 `fully_shard`）是首选起点；需要跨机扩展时再叠 `HYBRID_SHARD` 或 2D/3D 并行。
- **单层矩阵太大、卡间带宽高**：TP 把单层拆开，通常和 FSDP/DP 组合使用；TP 的通信每层都发生，放在 NVLink 域内更合适（`guided`）。
- **只做推理或导出**：不需要 FSDP，参考 [Ch 27](./27-model-export-and-interop.md) 与 [Ch 28](./28-inference-optimization.md) 的推理优化路径。

## 踩雷集锦

1. **wrap 粒度太细或太粗**：
   错误直觉：把每个 `Linear` 甚至每个 `Parameter` 都包一层，或者只包整个大模型，都会有同样好的效果。
   正确认识：每包一个 FSDP 层就多一次 all-gather/reduce-scatter 往返。细粒度能更早释放参数、让通信与计算重叠，但小张量集合通信延迟占比高；粗粒度（整模型一次）显存峰值高且前向/反向期间一直持有完整参数。实测时从“主要层（Transformer block、大 MLP）”开始，用 profiler/显存峰值调整；小模型先用 DDP。

2. **以为 FSDP 会同步 BatchNorm 统计**：
   错误直觉：每个 rank 都把梯度同步了，BatchNorm 的 batch 均值/方差自然也会合并。
   正确认识：FSDP 分片的是参数/梯度/优化器状态，不会自动合并各 rank 的 BN 统计；本机 CPU 上 `SyncBatchNorm` 直接报错。模型里需要跨 rank 统计时用 `SyncBatchNorm`（GPU）或改 LayerNorm，并在目标硬件上验证。

3. **shared parameters 被重复分片或重复注册**：
   错误直觉：两个子模块共享同一个 `nn.Parameter`，FSDP 会自动只处理一次。
   正确认识：FSDP1 的 FlatParameter 与 FSDP2 的 per-parameter 分片对共享参数的处理不同；共享参数若被多个模块重复包装，可能出现重复 shard、梯度归约语义不清或加载失败。建模时尽量避免跨 FSDP 根边界的参数共享，必须共享时查看 `ignored_params` / `ignored_states` 与官方限制，并核对 `named_parameters(remove_duplicate=True)`。

4. **把 `state_dict()` 当成普通全量权重保存或加载**：
   错误直觉：FSDP2 的 `model.state_dict()` 就是普通 `torch.Tensor`，直接 `torch.save` 后随便加载。
   正确认识：25_03 实测 `state_dict()` 的每个值都是 `DTensor`，全局 `shape` 正确但本地只有分片。保存全量权重需逐项 `full_tensor()`（大模型会产生全量内存峰值），加载时要在相同或兼容的 mesh 上重新用 `fully_shard` 包装后再 `load_state_dict`；跨 world size 恢复要先转成全量 checkpoint 或使用分布式 checkpoint。保存分片 checkpoint 也需要带上分片布局。

5. **DTensor placement 不匹配**：
   错误直觉：DTensor 的 `shape` 和普通张量一样，所以可以当普通张量随意传给任意算子，不会出问题。
   正确认识：placement 是算子分派的契约。`Shard(1) @ Shard(0)` 的结果是 `Partial(sum)`（25_01 实测），未归约前直接取 `.to_local()` 得到的是部分积；很多算子会自动插入 `redistribute`（例如把 `Shard` 与 `Replicate` 对齐、把两个不同分片拼成 `Replicate`），在 CPU/Gloo 上还可能回退到 all-gather + chunk 并打印 warning。遇到结果不对，先打印 `placements` 和 `to_local().shape`，不要只看全局 `shape`。

6. **offload 期待“省显存又加速”**：
   错误直觉：参数放到 CPU 内存就免费省显存，速度不受影响。
   正确认识：offload 把数据经 PCIe 搬运，延迟和带宽都远低于显存；只有显存放不下、且计算/通信能掩盖搬运时才值得。先做纯分片（full shard），仍不够再考虑 offload/更细切分，并在目标机器上测 step time（`guided`）。

7. **把 FSDP 当成小模型的加速器 / 忽略 FSDP1 的 CPU 限制**：
   错误直觉：FSDP 一定比 DDP 快；CPU 上直接 `FSDP(model)` 也能跑。
   正确认识：FSDP 增加集合通信，小模型/低带宽环境可能更慢；本机 25_04 实测 `FSDP(model)` 不带 `device_id` 会报 `RuntimeError: FSDP needs a non-CPU accelerator device, but no accelerator device is detected.`。另外 2.16 中包级类名是 `FullyShardedDataParallel`，`from torch.distributed.fsdp import FSDP` 报 `ImportError`。

8. **TP 的维度切错或忽略输入输出布局**：
   错误直觉：切完权重就能得到相同结果。
   正确认识：`fc1` 必须把输出特征交给按输入维切的 `fc2`，`ColwiseParallel` 与 `RowwiseParallel` 要配对使用；`RowwiseParallel` 的输出需要 all-reduce 才能成为完整张量。25_02 的 `fc1.weight` 是 `S(0)`、`fc2.weight` 是 `S(1)`，两者布局衔接正确才得到与单进程一致的 loss。

## 进阶：再往深一层

- **2D/3D DeviceMesh**：把 `DeviceMesh` 构造成二维（如 `("dp", "tp")`）后，可以在 `tp` 维上 `parallelize_module`，在 `dp` 维上 `fully_shard`。这是 TP + FSDP 组合的常见方式；本机只验证一维 CPU mesh，多维组合标 `guided`，可读官方 FSDP2 与 TP 文档。
- **FSDP2 的 `reshard_after_forward` 与 `ignored_params`**：前者可让某些层在 forward 后保留完整参数（省一次 all-gather，费显存）；后者把很小的参数（如某些 norm、bias 或不适合切分的参数）排除在分片之外。两者都是显存/通信调参旋钮，需要在目标模型上 profile。
- **分布式 checkpoint**：2.16 提供 `torch.distributed.checkpoint`，可避免在 rank0 上把所有参数拼成完整 `full_tensor()` 导致内存峰值。本章未实测 DCP 的保存/加载与跨 world size 恢复，属 `guided`；先掌握 `state_dict()` 是 DTensor 这一事实，再读 DCP 教程。
- **Pipeline 并行**：2.16 的 wheel 中可导入 `torch.distributed.pipelining`（本机 `importlib.import_module` 验证存在），但本机未做任何 PP 实验。它把模型按 stage 切分并在 micro-batch 间调度 forward/backward；与 TP、FSDP 正交，属于另一个维度。
- **通信与计算重叠**：FSDP 在 backward 中会预取下一层参数（`BackwardPrefetch`、`forward_prefetch` 等 FSDP1 参数）来隐藏 all-gather 延迟。具体收益依赖模型层大小、网络带宽和 bucket 顺序，本机无 NCCL/GPU，未测；用 profiler 看 all-gather 与计算是否重叠（Ch 26 有 profiler 方法，CPU 部分实测）。

## 动手练习

1. 修改 `code/25_01_dtensor_cpu_gloo.py`，对一个 6×4 的 `Shard(0)` 张量做 `.sum()`，先手算两个 rank 的 `P(sum)` 本地值，再运行验证；最后 `redistribute` 到 `Replicate`，确认两个 rank 都得到全局和。
2. 在 `code/25_02_tp_parallelize_cpu.py` 中把 `fc2` 从 `RowwiseParallel` 改成 `ColwiseParallel`，或只切 `fc1` 不切 `fc2`，观察 `placements`、输出形状或报错；解释为什么 `RowwiseParallel` 需要配合前面的列切分。
3. 修改 `code/25_03_fsdp2_cpu_gloo.py`，对 `fc1` 传入 `reshard_after_forward=False`，记录 `after_fwd_fc1` 与 `after_bwd_fc1` 是否变化，并说明这省了哪次通信、增加了多少显存。
4. 用本章公式计算：一个 1.5B 参数模型用 fp32 + Adam、8 卡训练，DDP/ZeRO-1/ZeRO-2/ZeRO-3 每卡状态各多少 GB？若单卡显存 24 GB，哪一档还可能放下（只算训练状态，不算激活与碎片）？
5. （`guided`，需 GPU）用 `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` 包装一个小 MLP，在 forward 中打印参数 dtype，并与 `torch.autocast` 路径对比；记录显存与 step time，注明 GPU 型号、batch 与 world size。

## 本章重点整理

- DDP 复制完整模型状态；ZeRO/FSDP 把参数、梯度、优化器状态按 rank 分片。fp32 + Adam 约 16 B/参数（混合精度可到 18–20 B），1B 参数仅训练状态就约 16 GB，7B 约 112 GB。
- ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 连参数一起切；FSDP full shard ≈ ZeRO-3，`SHARD_GRAD_OP` ≈ ZeRO-2。FSDP2 的 `fully_shard` 用 DTensor per-parameter 分片，FSDP1 用 `FlatParameter`。
- DTensor 由 `DeviceMesh` + `placements` 描述：`Shard(dim)` 沿维切分，`Replicate()` 复制，`Partial()` 是未归约的部分和；矩阵乘的 placement 传播是 TP 的基础。CPU/Gloo 上 all-to-all 缺失会回退并打印 warning。
- `parallelize_module` + `ColwiseParallel`/`RowwiseParallel` 在 CPU/Gloo 实测与单进程 loss 一致（输出差 `5.96e-08`）；每层 TP 引入集合通信，通常放在高带宽域内并配合 FSDP/DP。
- FSDP2 生命周期：存储分片 → forward 前 all-gather → forward 后 reshard（子模块默认；根模块默认保留完整参数）→ backward 再 all-gather + reduce-scatter 梯度；实测全局梯度与单进程 full-batch 差 `~3e-8`，`state_dict()` 的值是 DTensor。
- FSDP1 在 2.16 的类名是 `FullyShardedDataParallel`（不是 `FSDP`），CPU 上默认初始化报 `RuntimeError: FSDP needs a non-CPU accelerator device...`，显式 `device_id=torch.device("cpu")` 可运行。
- GPU 混合精度、offload、多机 TP/PP、分布式 checkpoint 与 DCP 均未在本机实测，按官方文档 `guided`。

## 自我检核

- [ ] 写出 fp32 + Adam 的每参数字节数，并解释 7B 模型在 DDP、ZeRO-2、ZeRO-3（8 卡）下的每卡状态量。
- [ ] 为什么 `Shard(1) @ Shard(0)` 的结果是 `Partial(sum)`，而 `Shard(0) @ Replicate` 是 `Shard(0)`？各需要什么通信？
- [ ] `distribute_tensor` 的 `Replicate` 与 `Partial` 在 `.to_local()` 语义上有什么区别？如何把 `Partial` 变成每个 rank 都正确的完整值？
- [ ] FSDP2 一次 forward + backward 中，参数在什么时刻被 all-gather、什么时候 reshard、梯度在什么时刻 reduce-scatter？
- [ ] 为什么 FSDP2 的 `state_dict()` 不能直接当成普通 `torch.Tensor` 字典保存/加载？保存全量权重会带来什么内存峰值？
- [ ] FSDP1 与 FSDP2 在参数表示上的核心差异是什么？2.16 中 FSDP1 在 CPU 上如何启动，类名是什么？
- [ ] TP 的 `ColwiseParallel`/`RowwiseParallel` 各自切权重的哪一维？为什么 `fc1` 用列切、`fc2` 用行切？
- [ ] 模型能放进单卡时为什么仍可能不该用 FSDP？列出至少三个判断因素。

## 延伸阅读

- **[PyTorch FSDP 文档（2.16）](https://pytorch.org/docs/2.16/distributed/fsdp.html)**
  - **读哪里**：FSDP2 与 FSDP1 的对比、`fully_shard` 使用示例、分片策略、混合精度与状态字典章节。
  - **学什么**：`fully_shard` 的 wrap 粒度建议、`reshard_after_forward`/`ignored_params`、FSDP1 `ShardingStrategy` 与 FSDP2 的对应关系，以及官方对 `state_dict`/checkpoint 的处理方式。
  - **和本章的关联**：本章 `25_03` 的 CPU 实测是本文档最小 MLP 例子的运行时对照；GPU 混合精度与 offload 部分以本文档为准。

- **[`torch.distributed.fsdp.fully_shard` API（2.16）](https://pytorch.org/docs/2.16/distributed/fsdp.fully_shard.html)**
  - **读哪里**：函数签名、参数说明、返回的 `FSDPModule` 及其 `reshard()`/`unshard()` 方法。
  - **学什么**：每个参数的准确语义与默认值（`mp_policy`、`offload_policy`、`reshard_after_forward`、`shard_placement_fn`）。
  - **和本章的关联**：对应 25_03 的 `fully_shard` 调用与 `inspect.signature` 实测结果；写生产代码前以页面为准。

- **[PyTorch DTensor 文档（2.16）](https://pytorch.org/docs/2.16/distributed/tensor.html)**
  - **读哪里**：`DeviceMesh`、`distribute_tensor`、`Placement`（`Shard`/`Replicate`/`Partial`）、`redistribute` 与算子支持列表。
  - **学什么**：DTensor 的全局/本地语义、placement 传播规则和 `redistribute` 的通信代价。
  - **和本章的关联**：25_01 的 `sum()` → `Partial(sum)` → `Replicate` 输出，与 25_02 的权重 placement 都可以在文档里找到定义。

- **[Tensor Parallelism 文档（2.16）](https://pytorch.org/docs/2.16/distributed/tensor.parallel.html)**
  - **读哪里**：`parallelize_module`、`ColwiseParallel`、`RowwiseParallel`、`SequenceParallel`、`PrepareModuleInput/Output`、`loss_parallel`。
  - **学什么**：TP 的官方切分模板与输入输出布局约定，以及多维并行时的组合方式。
  - **和本章的关联**：25_02 的 `{"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}` 是文档中的基本模式，GPU/NCCL 下的完整 Transformer TP 示例可沿页面进入 TP 教程。

- **[ZeRO: Memory Optimizations Toward Training Trillion Parameter Models（arXiv 1910.02054）](https://arxiv.org/abs/1910.02054)**
  - **读哪里**：第 3 节 ZeRO 的 Stage 1/2/3 定义、内存收益公式与通信量分析。
  - **学什么**：为什么按“优化器状态 → 梯度 → 参数”的顺序分片，以及每阶段省多少内存、增加哪些通信。
  - **和本章的关联**：本章“显存账本”和 ZeRO 三阶段表格的原始出处。

- **[PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel（arXiv 2304.11277）](https://arxiv.org/abs/2304.11277)**
  - **读哪里**：FSDP 的分片/收集/归约流程、wrap 粒度、通信重叠与训练实践。
  - **学什么**：FSDP 在真实大规模训练中的工程取舍，尤其是为什么 all-gather/reshard 粒度会影响性能。
  - **和本章的关联**：对应 25_03 的生命周期实测与“踩雷集锦”中的 wrap 粒度、通信重叠讨论。

模型的完整参数和优化器状态已经切开了，但多进程训练还会以新的方式失败：集合通信顺序不一致、默认 30 分钟超时、某一位 rank 变慢。下一章把这些排障和性能工具放到一起，用真实的 Gloo 实验逐项验证。

→ [Ch 26 分布式调试与性能](./26-distributed-debugging-and-performance.md)
