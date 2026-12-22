# Ch 26 — 分布式调试与性能：后端、挂起定位、集合通信计时与 profiler

> **目标**：能判断一次分布式训练“卡住/变慢/结果不对”属于哪一类问题；会读 Gloo/NCCL 后端错误、显式 timeout、`TORCH_DISTRIBUTED_DEBUG`、`monitored_barrier` 与 `torch.profiler` 的输出；能在 CPU/Gloo 上复现 collective 不一致导致的超时、straggler 拖慢和 all-reduce 计时，并知道 GPU/NCCL 路径需要另测什么。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`，Linux x86_64，4 物理核 / 8 逻辑核，15 GiB RAM，无 GPU；Gloo 可用，NCCL/MPI 不可用。`code/26_01`–`26_07` 均在 1–2 个 CPU 进程 + Gloo + 文件初始化 + 显式 timeout 上实测；NCCL、CUDA profiler/kineto、多机诊断与环境变量行为标 `guided`。

## 为什么需要这个？

分布式训练把单个进程内的错误变成了跨进程的时间问题。单进程里，某一行代码抛异常会立刻带栈回溯退出；多进程里，一个 rank 少调用一次 `all_reduce`，其他 rank 会在通信点等待，既不打印异常也不退出，看起来像“训练卡住了”。默认进程组超时是 30 分钟（本节实测 `default_pg_timeout=0:30:00`），如果没显式设置 timeout，排查一轮可能要等半小时才拿到第一条错误。

同时，“慢”也很难归因：

- 是数据加载慢，还是某个 rank 是 straggler，让所有 rank 在 `barrier`/all-reduce 处等它？
- 是集合通信本身慢，还是 CPU 线程开太多互相抢核，或者每个 rank 的 DataLoader 都开了满额 worker？
- 是通信与计算没有重叠，还是 profiler 里看到的只是 `Self CPU` 时间、漏掉了等待和 GPU kernel？

本章把排障顺序固定成一套可重复的动作：**先确认后端与 timeout → 再确认各 rank 是否走到同一个 collective → 用 debug 环境变量和 `monitored_barrier` 找慢/缺 rank → 用计时和 profiler 区分通信、计算与等待**。底座仍是 [Ch 24 — DDP](./24-ddp.md) 的 `init_process_group`、`destroy_process_group` 和 [Ch 25 — FSDP/DTensor](./25-fsdp-dtensor-and-model-parallelism.md) 的集合通信原语。

## 先建立直觉

先看一个最小的挂起时间线：rank0 调用了一次 `all_reduce`，rank1 没有调用，而是先 sleep 再调用 `barrier`（脚本 `26_02` 的真实行为）：

```
时间 →
rank0:  init ──► all_reduce(等待 rank1) ──► [3s timeout] 抛 RuntimeError，destroy PG
rank1:  init ──► sleep 5s ─────────────────────────────────► barrier ──► Connection closed by peer
                  （rank0 已退出并关闭连接）
```

两个 rank 看到的是**完全不同**的错误：rank0 说“Timed out waiting 3000ms for recv operation”，rank1 说“Connection closed by peer”。如果日志只打印 rank0，你会以为是 rank0 自己超时；如果只看 rank1，你会以为是奇怪的连接中断。真相是 collective 的数量/顺序不一致。

排障时按下面这张决策表走：

```
训练卡住/报错
├─ 所有 rank 在 init 阶段就挂？
│   ├─ 检查 MASTER_ADDR/MASTER_PORT、file:// 路径、world_size 是否与启动进程数一致
│   └─ 检查是否有子进程提前退出（看每个 rank 的 stderr）
├─ init 成功后卡在某个 step？
│   ├─ 是否某个 rank 在条件分支里多/少调用了 collective？
│   ├─ 是否某个 rank 已抛异常退出，其他 rank 在通信点等它？
│   └─ 用短 timeout 复现 → TORCH_DISTRIBUTED_DEBUG=DETAIL + TORCH_CPP_LOG_LEVEL=INFO
│       → 对比各 rank 的 SequenceNumber / OpType / TensorShape
├─ 能跑但每步很慢？
│   ├─ 打印每个 rank 的 step 时间与 data time，找 straggler
│   ├─ 检查 CPU 线程、DataLoader worker 数、共享文件系统竞争
│   └─ 用 torch.profiler 看 allreduce 占比与通信/计算是否重叠
└─ 数值或 checkpoint 不对？
    └─ 先查 per-rank data、loss 缩放、sampler.set_epoch、BN 统计（Ch 24/25）
```

## 后端选择：Gloo、NCCL 与 MPI

`torch.distributed` 允许一个进程组用不同后端。先看本机实测（脚本 [`code/26_01_backend_probe.py`](./code/26_01_backend_probe.py)，单进程探测，文件初始化，timeout 5 秒）：

```text
torch=2.16.0+cpu cuda=False gloo=True nccl=False mpi=False
default_pg_timeout=0:30:00
default_pg_nccl_timeout=None
gloo init ok: backend=gloo rank=0 world=1 initialized=True
after destroy: initialized=False
nccl: RuntimeError: Distributed package doesn't have NCCL built in
mpi: RuntimeError: Distributed package doesn't have MPI built in. MPI is only included if you build PyTorch from source on a host that has MPI installed.
foo: AssertionError: Unknown backend type foo
```

同一脚本运行时出现的 warning（路径与行号省略）：

```text
UserWarning: For MPI backend, world_size (1) and rank (0) are ignored since they are assigned by the MPI runtime.
UserWarning: Device capability of foo unknown, assuming `cpu` and the current accelerator. You can specify it in `device:backend` format in `init_process_group` call.
```

后端对比：

| 后端 | 支持设备 | 本机可用 | 典型用途 | 注意点 |
| --- | --- | --- | --- | --- |
| `gloo` | CPU（部分 CUDA 支持存在但非主要场景） | 是 | 本课 CPU 实验、小规模 CPU 集合通信 | 部分集合操作实现有限；Ch 25 实测 CPU 上 all-to-all 会回退并打印 warning；`monitored_barrier` 只支持 Gloo |
| `nccl` | NVIDIA GPU（tensor 必须在 CUDA 上） | 否（`nccl=False`） | GPU 训练的主力后端 | 需要 NCCL 库与多卡环境；性能与拓扑、NVLink/InfiniBand 相关；错误与调试开关和 Gloo 不同 |
| `mpi` | CPU/GPU 取决于 MPI 构建 | 否（`mpi=False`） | 已有 MPI 集群的 HPC 环境 | 需要从源码或带 MPI 的发行包构建；本机报错明确写了这一点 |
| 自定义/拼写错误 | — | 否 | — | `foo` 报 `AssertionError: Unknown backend type foo` |

几条实用结论：

- 2.16 的 `init_process_group` 支持 `device:backend` 形式的字符串（上面的 warning 原文即提示这种格式），也支持默认推断设备。实验脚本显式写 `"gloo"` 即可。
- 默认 timeout 是 30 分钟（`0:30:00`）。**实验和调试一律显式传 `timeout=dt.timedelta(seconds=5–30)`**；生产任务若需要等待慢节点冷启动，再单独评估超时，不要沿用这个默认值当“安全”。
- `destroy_process_group()` 之后 `dist.is_initialized()` 变为 `False`（本机实测），这是判断清理是否完成的最直接信号。退出路径上漏掉它，可能导致端口/文件句柄未释放、下次初始化冲突或残留进程。

`nccl`、`mpi` 在本机都不可用，本章涉及 NCCL 拓扑、`NCCL_DEBUG`、多机通信的内容均为 `guided`，依据是官方 NCCL 环境变量文档和 PyTorch 分布式文档；本机不给出任何 NCCL 实测输出。

## collective 不一致：真实超时与两端错误

collective（`all_reduce`、`broadcast`、`barrier` 等）是跨 rank 的隐式协议：所有 rank 必须以**相同的顺序**调用**相同类型**的 collective，并且张量数量/形状/dtype 需要满足后端约束。一旦不一致，先进入后离开的 rank 会在通信点等待，直到 timeout 或对端连接关闭。

脚本 [`code/26_02_collective_mismatch_timeout.py`](./code/26_02_collective_mismatch_timeout.py) 故意让 rank0 调 `all_reduce`，rank1 不调用它而是 sleep 5 秒后调 `barrier`，进程组 timeout 设为 3 秒。本机实测输出（rank1 错误消息末尾截断）：

```text
=== rank0
  error: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/unbound_buffer.cc:78] Timed out waiting 3000ms for recv operation to complete
  elapsed_s: 3.01
=== rank1
  sleep_s: 5
  barrier_error: RuntimeError: [/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:561] Connection closed by peer [127.0.1.1]:17840. This is typically caused by a remote worker crashing. Check the logs of the remote worker before reporting an error. ...
```

怎么读：

- rank0 的 `elapsed_s=3.01` 与 timeout 3000 ms 吻合，错误来自 Gloo TCP 的 recv 等待超时；它并不知道 rank1 在做什么。
- rank1 睡满 5 秒后才调用 `barrier`，此时 rank0 已经在 3 秒时抛异常并在 `finally` 里销毁进程组，于是 rank1 看到 `Connection closed by peer`。错误末尾还建议检查 remote worker 的日志——这正是本章强调“每个 rank 都要留日志”的原因。
- 如果 rank1 永远不调用任何 collective，它可能一直存活到进程退出；如果它调用了不同顺序的 collective，不同后端可能表现为超时、连接重置或直接 assertion。不要假设“错误信息会告诉你哪个 rank 少调了一次”。

更隐蔽的一类不一致来自**数据相关分支**：

```python
# 反例示意（完整可运行版本见 code/26_02_collective_mismatch_timeout.py）
for batch in loader:
    if batch is not None:           # 某 rank 可能为 None
        loss = model(batch).sum()
        loss.backward()             # DDP 内部会触发 all-reduce
    else:
        continue                    # 这个 rank 跳过了一步 collective
```

当 rank0 的 batch 为 `None` 而 rank1 正常时，rank0 已经进入下一步，rank1 还在上一步的 all-reduce 等待，最终挂起。条件分支、`try/except` 吞异常、某个 rank 提前 `break`、不同 rank 的 batch 数不同（DataLoader 长度不一致）都会造成同类问题。修复方式是让 collective 调用次数在所有 rank 上恒等：尾部 batch 用空张量补齐、`join()`（DDP 提供）或把条件分支改成对 loss/梯度的数值处理而不是跳过通信。

## 底层机制：等待、timeout 与错误传播

把一次 `all_reduce` 拆开看：

1. 每个 rank 在 Python 调用 `dist.all_reduce(tensor)`，进入进程组后端（Gloo/NCCL）。
2. Gloo 在 TCP 连接上执行集合算法（本机是同机 loopback）；每个 rank 都需要发出并接收数据。若某个 rank 没来，已到达的 rank 阻塞在 recv，直到进程组 `timeout` 到期（`26_02` 实测 3 秒时抛错）。
3. timeout 在 C++ 后端被检测到，抛出 `RuntimeError` 到 Python；异常回到用户代码，`finally` 里 `destroy_process_group()` 关闭连接。
4. 对端如果稍后仍在通信，会看到连接关闭（`Connection closed by peer`）；如果对端还没调用 collective，它可能继续运行到下一步才失败。

因此分布式超时有两个时间尺度：**你设置的进程组 timeout**（决定一个卡住的 collective 多久报错）和**进程/作业级超时**（决定整个脚本多久被外部杀掉，比如 `torchrun` 或 shell 的 `timeout`）。实验里两者都要设，且进程组 timeout 应小于外部 timeout，让 Python 先打印带 rank 的错误并走清理路径。

`TORCH_DISTRIBUTED_DEBUG=DETAIL` 下的 `ProcessGroupWrapper` 在每次 collective 调用前后记录 `SequenceNumber`、`OpType`、`TensorShape` 等指纹，并在多个 rank 的序列不一致时提供诊断信息（`26_04` 实测的 `CollectiveFingerPrint(SequenceNumber=0, ...)`）。这是“给通信协议插入编号探针”的思路：不改模型计算，只给每个 collective 编号；先在最早分叉的编号对齐各 rank，再排查模型或数据问题。

NCCL 的等待模型不同（`guided`）：计算与通信在 CUDA stream 上异步提交，Host 线程不一定阻塞在 collective 上；错误可能延迟到同步点才暴露，或者通过异步错误处理在超时后中止进程。NCCL 不支持 `monitored_barrier`，调试手段主要是 `NCCL_DEBUG` 日志、CUDA 同步点与 `torch.profiler` 的 CUDA trace。

## 诊断工具：`monitored_barrier` 与 debug 环境变量

### `monitored_barrier`：让 barrier 指出哪个 rank 迟到

普通 `barrier()` 超时只报一个通用的通信超时；`torch.distributed.monitored_barrier`（2.16 签名实测为 `(group=None, timeout=None, wait_all_ranks=False)`）把“谁没到”作为错误信息返回。官方文档明确它**只支持 Gloo 后端**。

脚本 [`code/26_03_monitored_barrier.py`](./code/26_03_monitored_barrier.py) 在正常模式让两个 rank 都调用 `monitored_barrier(timeout=5s)`；失败模式让 rank0 等 2 秒、rank1 先睡 4 秒再继续。本机实测：

```text
=== mode=ok
{'rank': 0, 'result': 'ok'}
{'rank': 1, 'result': 'ok'}
=== mode=fail
{'rank': 0, 'error': 'RuntimeError: [Rank 0]: Rank 1 failed to pass monitoredBarrier in 2000 ms\n Original exception: \n[/__w/pytorch/pytorch/third_party/gloo/gloo/transport/tcp/unbound_buffer.cc:78] Timed out waiting 2000ms for recv operation to complete', 'elapsed_s': 2.0}
{'rank': 1, 'sleep_s': 4, 'result': 'slept past barrier'}
```

同时 stderr 会打印来自 `ProcessGroupGloo.cpp:68` 的日志（时间戳省略）：

```text
[rank0]:[E... ProcessGroupGloo.cpp:68] [Rank 0]: Rank 1 failed to pass monitoredBarrier in 2000 ms
```

失败模式的要点：

- rank0 在 2 秒时明确报出“Rank 1 failed to pass monitoredBarrier”，并附上原始异常；这比普通 `barrier` 的通用超时更容易定位到具体 rank。
- rank1 睡满 4 秒后仍返回 `slept past barrier`，它并没有在自己这边立即报错。`monitored_barrier` 的报错只出现在等待方；排查时仍需检查所有 rank 的日志。`wait_all_ranks=True` 可让等待方等待/收集所有 rank 的失败信息，具体行为以官方文档为准（本机未单独实测该参数）。
- 它只支持 Gloo。若生产是 NCCL，不能把 `monitored_barrier` 当通用工具；NCCL 的超时/异步错误由 `TORCH_NCCL_ASYNC_ERROR_HANDLING` 等机制控制（`guided`，见 NCCL/PyTorch 文档）。

### `TORCH_DISTRIBUTED_DEBUG` 与 `TORCH_CPP_LOG_LEVEL`

要在不修改业务代码的情况下看到每个 collective 的序列号，设置 `TORCH_DISTRIBUTED_DEBUG=DETAIL`。脚本 [`code/26_04_debug_env_and_logging.py`](./code/26_04_debug_env_and_logging.py) 用下面的命令运行（显式 `timeout 30` 防止调试日志拖慢后挂住）：

```bash
TORCH_DISTRIBUTED_DEBUG=DETAIL TORCH_CPP_LOG_LEVEL=INFO timeout 30 \
  .scratch/pytorch-env/bin/python ml/pytorch/code/26_04_debug_env_and_logging.py
```

实测输出节选（保留原始时间戳与线程号，过长的 `TensorDeviceTypes` 字段用 `...` 省略）：

```text
[I1222 10:39:02.488763622 debug.cpp:49] [c10d] The debug level is set to DETAIL.
...
[rank0]:[I1222 10:39:04.121810249 debug.cpp:49] [c10d] The debug level is set to DETAIL.
[rank1]:[I1222 10:39:04.121818503 debug.cpp:49] [c10d] The debug level is set to DETAIL.
[rank0] world=2 backend=gloo
[rank1]:[I1222 10:39:04.122051837 ProcessGroupWrapper.cpp:753] [Rank 1] Running collective: CollectiveFingerPrint(SequenceNumber=0, OpType=ALLREDUCE, TensorShape=[1], TensorDtypes=[Float], ..., PythonGcCounts=[35, 0, 0], SteadyClockTimeMs=727366122)
[rank0]:[I1222 10:39:04.122051718 ProcessGroupWrapper.cpp:753] [Rank 0] Running collective: CollectiveFingerPrint(SequenceNumber=0, OpType=ALLREDUCE, TensorShape=[1], TensorDtypes=[Float], ..., PythonGcCounts=[35, 0, 0], SteadyClockTimeMs=727366122)
[rank0] all_reduce=3.0
result: {'rank': 0, 'value': 3.0, 'debug_env': 'DETAIL', 'cpp_log_level': 'INFO'}
result: {'rank': 1, 'value': 3.0, 'debug_env': 'DETAIL', 'cpp_log_level': 'INFO'}
```

注意两个环境变量的配合：如果只设 `TORCH_DISTRIBUTED_DEBUG=DETAIL` 而不设 `TORCH_CPP_LOG_LEVEL=INFO`，本机同样命令的对照输出只有 Python 侧的 rank0 日志和结果，没有上面的 `CollectiveFingerPrint` 行：

```text
[rank0] world=2 backend=gloo
[rank0] all_reduce=3.0
result: {'rank': 0, 'value': 3.0, 'debug_env': 'DETAIL', 'cpp_log_level': None}
result: {'rank': 1, 'value': 3.0, 'debug_env': 'DETAIL', 'cpp_log_level': None}
```

为什么这样设计：`TORCH_DISTRIBUTED_DEBUG=DETAIL` 在 Gloo 可用时把进程组包一层 `ProcessGroupWrapper`（2.16 源码 `torch/distributed/distributed_c10d.py` 的 `_create_process_group_wrapper` 分支），在 C++ 侧记录每个 collective 的 `SequenceNumber`、`OpType`、`TensorShape` 等指纹；C++ 日志是否输出到 stderr 由 `TORCH_CPP_LOG_LEVEL` 控制。把每个 rank 的 `SequenceNumber` 按顺序对齐，第一个对不上的位置就是 collective 数量/顺序分叉的位置。代价是额外日志和包装开销，只在复现问题时打开，不要常驻生产。

### 日志策略：为什么“只打印 rank0”会掩盖问题

只打印 rank0 是常见但有条件的做法：

- **适合**：训练进度的周期性指标（loss、step time），避免 N 份重复日志。
- **不适合**：错误、异常、warmup/初始化细节、通信前后的事件。原因在 `26_02` 的输出里已经出现：rank0 报 `Timed out waiting 3000ms`，真正的原因线索是 rank1 的 `Connection closed by peer` 或 rank1 自身抛出的异常；只留 rank0 日志会把多进程故障误判成单点超时。

实践上：所有错误路径都带 rank 前缀（`[rank{r}/{world}]`）并 `flush=True`；调试时可加环境变量开关（如 `DIST_LOG_LEVEL=DEBUG`）或按 rank 写独立文件，避免多进程 stdout 交错；不要把日志拼在同一个共享文件上而不加锁，文件系统竞争和截断会制造新的“慢 rank”。

## CPU/Gloo all_reduce 小基准：带条件的量级

脚本 [`code/26_05_gloo_allreduce_bench.py`](./code/26_05_gloo_allreduce_bench.py) 测 2 进程同机 Gloo 的 `all_reduce` 延迟，**条件**如下：

- 机器：8 逻辑核（`os.cpu_count() == 8`）的共享 CPU 环境，2 个 rank 跑在同一台机器上（TCP loopback）；
- 每进程 `torch.set_num_threads(1)`，避免 OpenMP 线程互相抢核；
- warmup 10 次，然后在每次计时前 `dist.barrier()`，避免把不同步的等待算进 all_reduce；
- 1 KB、1 MB 各测 200 次，8 MB 测 50 次（示例尺寸，覆盖小消息延迟与大消息带宽；`float32` 元素数分别是 256、262144、2097152）；
- 统计 median / min / p90。

本机实测输出：

```text
torch=2.16.0+cpu cuda=False logical_cpus=8
rank0:
  1KB: {'bytes': 1024, 'iters': 200, 'median_ms': 0.213, 'min_ms': 0.16, 'p90_ms': 0.273}
  1MB: {'bytes': 1048576, 'iters': 200, 'median_ms': 0.589, 'min_ms': 0.451, 'p90_ms': 0.697}
  8MB: {'bytes': 8388608, 'iters': 50, 'median_ms': 4.953, 'min_ms': 3.902, 'p90_ms': 5.473}
rank1:
  1KB: {'bytes': 1024, 'iters': 200, 'median_ms': 0.211, 'min_ms': 0.16, 'p90_ms': 0.269}
  1MB: {'bytes': 1048576, 'iters': 200, 'median_ms': 0.593, 'min_ms': 0.458, 'p90_ms': 0.699}
  8MB: {'bytes': 8388608, 'iters': 50, 'median_ms': 4.983, 'min_ms': 3.94, 'p90_ms': 5.469}
```

怎么解读这些数字：

- 1 KB 的 median 约 `0.21 ms`，主要是启动一次集合通信的延迟开销，消息大小几乎不占主导；1 MB 约 `0.59 ms`；8 MB 约 `4.95–4.98 ms`。
- 按 8 MiB = 8,388,608 字节、median 约 4.95 ms 粗算，有效吞吐约 `8.39e6 / 4.95e-3 ≈ 1.7 GB/s`（同机 loopback、float32、2 rank、上述线程条件下）。这是本机这次运行的量级估计，不是 Gloo 的通用性能上限，也不能直接类比 NCCL/NVLink。
- rank0 与 rank1 的数字接近但 `min`/`p90` 有波动；机器上可能有其它并发任务（本课编写期间就是共享环境）。性能结论至少重复 3 次、取多组条件后再下；不要把一次 median 当成硬件指标。
- `dist.barrier()` 放在计时外只用于对齐起点；如果你把 barrier 放进计时，会把 straggler 等待也算进去，那时测到的是“最慢 rank 的同步时间”而不是单次 all_reduce 延迟。

## straggler：一个 rank 慢，所有 rank 一起等

同步数据并行里，每一步的耗时由最慢的 rank 决定。人工构造一个最小例子：脚本 [`code/26_06_straggler_barrier.py`](./code/26_06_straggler_barrier.py) 让 rank0 在每次 `barrier` 前 `sleep(0.15)`，rank1 不睡，共 5 步。本机实测：

```text
rank0: steps_ms=[150.6, 150.4, 150.4, 150.5, 150.5] median=150.5ms
rank1: steps_ms=[142.7, 150.4, 150.4, 150.5, 150.5] median=150.4ms
```

rank1 自己没做任何事，每步也要等约 150 ms。第一步 rank1 略短（142.7 ms）是因为启动阶段两进程进入 barrier 的时序差，之后稳定在 rank0 的 150 ms 左右。

真实训练中的 straggler 来源：

1. **数据加载不均**：某个 rank 分到的样本更长、解码更慢，或 DataLoader worker 不足；GPU 在等 H2D 拷贝或 Python collate。
2. **CPU 线程/worker 过载**：每个 rank 都按整机核数设置 `torch.set_num_threads` 或 `DataLoader(num_workers=...)`，W 个 rank 的线程数相加超过物理核数。`torchrun` 默认会给子进程设置 `OMP_NUM_THREADS=1`（Ch 24 实测 `OMP_NUM_THREADS=1 torch_threads=1`），而手写 `mp.spawn` 不会自动设置；用 `mp.spawn` 时要显式 `torch.set_num_threads(1)` 或限制 worker 数。
3. **文件系统竞争**：所有 rank 同时读取同一个大文件、checkpoint 或网络文件系统（NFS）上的数据，带宽被 N 路争抢；或者所有 rank 同时写 checkpoint 到同一路径。
4. **控制流/动态 shape**：某些 batch 触发不同的编译/回退路径（`torch.compile` 重编译、动态 shape 分支），只有部分 rank 变慢。
5. **GPU 侧（`guided`）**：单卡降频、ECC 错误、PCIe 带宽不均、NCCL 拓扑中某些链路拥塞；NCCL 的 ring/tree 算法会把最慢链路的影响放大到整个集合通信。

定位 straggler 的最小做法：在每步记录 `data_time`、`forward_time`、`backward_time`、step wall time，**按 rank 打印**并比较中位数与 p90，而不是只看全局平均；发现某个 rank 持续偏离，再查该 rank 的数据加载和线程设置。`DistributedSampler` 只保证样本数量接近，不保证每个样本的计算/IO 成本相同。

## profiler 在 DDP 下：看通信占比与等待

脚本 [`code/26_07_profiler_ddp.py`](./code/26_07_profiler_ddp.py) 用 2 个 CPU/Gloo rank 跑一个小 MLP 的 DDP，先做 2 步 warmup，再用 `torch.profiler.profile(activities=[ProfilerActivity.CPU])` 包住 3 步，rank0 打印 `key_averages().table(sort_by="self_cpu_time_total", row_limit=10)`。本机实测节选：

```text
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------
                                                   Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------
                        DistributedDataParallel.forward        27.41%     330.013us        42.04%     506.152us     168.717us             3
                                       c10d::allreduce_         6.95%      83.738us         6.95%      83.738us      27.913us             3
                                            aten::addmm         5.89%      70.886us         8.09%      97.465us      16.244us             6
autograd::engine::evaluate_function: torch::autograd...         5.38%      64.791us        21.39%     257.510us      21.459us            12
                                               aten::mm         4.12%      49.661us         4.26%      51.353us       5.706us             9
                                                aten::t         3.99%      48.073us         6.92%      83.355us       3.087us            27
                                            aten::copy_         3.46%      41.707us         3.46%      41.707us       1.264us            33
                                              aten::sum         3.37%      40.548us         4.15%      49.991us       5.555us             9
                                       aten::as_strided         3.26%      39.284us         3.26%      39.284us       0.818us            48
                                              aten::mul         3.09%      37.198us         6.24%      75.133us       6.261us            12
-------------------------------------------------------  ------------  ------------  ------------  ------------  ------------  ------------
Self CPU time total: 1.204ms
```

三行值得看：

- `DistributedDataParallel.forward` 占据 `Self CPU 27.41%` / `CPU time avg 168.717us`、3 次调用，这是 Python 包装层加通信钩子/校验的 CPU 开销；它不代表全部壁钟时间。
- `c10d::allreduce_` 3 次、`CPU time avg 27.913us`、`Self CPU 6.95%`。3 次对应 3 次 backward；是否与计算重叠要看 trace 的时间轴，而不能只看总 CPU 百分比。
- 其余是 `aten::addmm`/`aten::mm`/`aten::t`/`aten::copy_` 等内核。小模型下通信占比不低；大模型会不同，必须用自己的模型和真实数据测。

**Profiler 的三个边界**：

1. `Self CPU` 是 CPU 线程消耗的时间，不包含 GPU kernel 执行时间、CUDA 同步等待或睡眠；在 DDP 中某个 rank 等 all-reduce 对端时，等待可能表现为 wall time 而不是某条 op 的 Self CPU。要测分布式等待，结合每步 wall time 和 trace 时间轴；GPU 上要加 `ProfilerActivity.CUDA` 并导出 Chrome trace 看 kineto 事件（`guided`）。
2. Profiler 有采样/记录开销，而且只在 2–3 步上测时数字会受 warmup 和 JIT/缓存状态影响；脚本先用 2 步 warmup 再录 3 步，是本机这个量级的折中。做性能对比时固定条件并多次重复。
3. 多 rank 同时 profile 时，每个 rank 都要写自己的 trace/table 文件（文件名带 `rank`），不要让所有 rank 写同一个路径；不要只 profile rank0 就推断“通信不慢”，straggler 可能恰好在 rank1。

CUDA/kineto 的 `ProfilerActivity.CUDA`、`record_shapes=True`、`profile_memory=True`、`schedule` 与 Chrome trace 导出，以及 NCCL kernel 在 trace 中的表示，本机无 GPU 未实测，按官方 `torch.profiler` 文档操作（`guided`）。

## 对比与取舍：症状、证据与处理

| 现象 | 优先怀疑 | 第一手证据 | 处理 |
| --- | --- | --- | --- |
| 启动就挂起/报端口或 rendezvous 错 | `MASTER_ADDR/PORT`、`file://` 路径、world size 与进程数不符 | 每个 rank 的 stderr；`init_process_group` 返回 | 用空闲端口或 `file://` + `TemporaryDirectory`；显式 timeout；检查启动命令 |
| init 通过，某个 step 卡住 | collective 次数/顺序不一致；某 rank 提前抛异常 | 短 timeout 复现；`TORCH_DISTRIBUTED_DEBUG=DETAIL` + `TORCH_CPP_LOG_LEVEL=INFO` 看 `SequenceNumber` | 对齐所有 rank 的分支，空 batch 补齐，收集所有 rank 错误日志 |
| 一端 `Timed out`，另一端 `Connection closed by peer` | 先失败的 rank 销毁了进程组，另一端还在等 | 两端完整错误文本与时间戳 | 不要只看单 rank；定位先退出的 rank |
| 报错只在一端，且需要指出迟到 rank | 普通 barrier 信息太少 | `monitored_barrier`（仅 Gloo） | 在 Gloo 调试脚本里使用；NCCL 用其异步错误机制（`guided`） |
| 每步慢但 GPU/计算不忙 | Straggler、数据加载、CPU 线程/worker 过载、共享文件系统 | 每 rank 的 data/step 时间、CPU 使用、线程设置 | 限制每 rank 线程与 worker；分片数据；定位最慢 rank |
| 通信占比高 | 消息太小/太频繁、bucket 太细、无重叠 | profiler table + trace 时间轴 | 调 bucket/层粒度，检查是否与计算重叠（Ch 24/25） |
| 数值/checkpoint 不对 | sampler、loss 缩放、BN、分片 state_dict | 单进程对照、placement、state_dict 类型 | 回到 Ch 24/25 的数值契约逐项核对 |

## 踩雷集锦

1. **只打印 rank0 日志**：
   错误直觉：rank0 是主进程，错误一定先出现在它那里。
   正确认识：`26_02` 实测 rank0 报 `Timed out waiting 3000ms`，rank1 报 `Connection closed by peer`；`26_03` 中迟到的是 rank1 但 rank0 才报 monitored 错。只留 rank0 会丢失另一半因果链。错误路径和关键通信点必须在每个 rank 留带前缀的日志。

2. **collective 次数/顺序不一致导致 hang**：
   错误直觉：各 rank 的代码一样，循环次数自然一样。
   正确认识：条件分支、`try/except`、空 batch、动态长度、某个 rank 先 `break` 都会让 collective 次数分叉。`26_02` 的 3 秒超时只是演示；真实训练里一个 rank 少一次 all-reduce 会让所有 rank 等到 30 分钟默认超时。用短 timeout 复现，再用 fingerprint 对齐 `SequenceNumber`。

3. **沿用默认 30 分钟 timeout**：
   错误直觉：timeout 只是保险丝，越大越不容易误杀。
   正确认识：默认 `default_pg_timeout=0:30:00`（`26_01` 实测）意味着真正的 deadlock 要等半小时才暴露；测试/调试一律 5–30 秒，并确保 `finally` 里 `destroy_process_group()`。生产超时按冷启动时间与故障定位需求单独设定。

4. **每个 rank 都按整机配置开满线程和 DataLoader worker**：
   错误直觉：一台 8 核机器，每个 rank 开 8 个线程、4 个 DataLoader worker 才快。
   正确认识：W 个 rank 共享同一组核，线程数相乘会严重超额订阅，制造 straggler。`torchrun` 默认设置 `OMP_NUM_THREADS=1`（Ch 24 实测），`mp.spawn` 需要手动设置；`num_workers` 也应按 rank 数分摊并验证数据加载时间。

5. **所有 rank 读写同一个文件/路径**：
   错误直觉：共享文件系统让每个 rank 都读完整数据或写同一 checkpoint 最省事。
   正确认识：N 路并发读写会争抢带宽和锁，表现为某个 rank 突然变慢；checkpoint 覆盖会损坏文件。做法是由 rank0 读取后 broadcast（适合小数据/配置），或把数据分片到 rank、checkpoint 按 rank 分文件或仅 rank0 写并加原子 rename。

6. **把 hang 当“代码慢”或反过来**：
   错误直觉：训练卡住就是模型太大/计算太慢，多等一会就好；或者把慢归因于通信库。
   正确认识：hang 时没有 step 推进、没有新日志、CPU 可能接近空闲；慢时 step 仍在推进。先在卡住处确认是否停在一个 collective，再看每 rank 时间；`26_06` 的 straggler 是“每步都完成但都被最慢 rank 拖到 150 ms”，与 deadlock 的“永不完成”性质不同。

7. **`monitored_barrier` 用在 NCCL 上，或 `TORCH_DISTRIBUTED_DEBUG` 只设一半**：
   错误直觉：这两个工具在任何后端都一样工作。
   正确认识：`monitored_barrier` 文档明确只支持 Gloo（本机在 Gloo 上实测成功）；NCCL 需要它的错误处理机制（`guided`）。`TORCH_DISTRIBUTED_DEBUG=DETAIL` 要配合 `TORCH_CPP_LOG_LEVEL=INFO` 才能看到本机实测的 `CollectiveFingerPrint` C++ 日志；只设前者时只有 Python 侧输出。

8. **把 CPU loopback 的 all_reduce 数字当网络/NCCL 性能**：
   错误直觉：`26_05` 测到 8 MB 约 5 ms，就能推出 8 卡 GPU 的通信时间。
   正确认识：这是 2 进程同机 Gloo TCP、线程 1、共享机器下的量级，受 CPU 调度与 loopback 影响；NCCL 走 NVLink/InfiniBand，带宽和延迟数量级不同，且受拓扑影响。性能结论必须在目标硬件上用相同消息大小、warmup 和迭代数重测。

## 进阶：再往深一层

- **Flight recorder 与异步错误处理（`guided`）**：2.16 源码 `distributed_c10d.py` 中出现 `TORCH_FR_BUFFER_SIZE` / `TORCH_NCCL_TRACE_BUFFER_SIZE` 环境变量，用于收集最近 collective 的环形缓冲以便超时后 dump；`TORCH_NCCL_ASYNC_ERROR_HANDLING` 出现在 elastic agent 的默认环境里，用于 NCCL 通信超时/错误时的进程处理。这些主要面向 NCCL/GPU，本机未实测；在 GPU 集群上先查官方 PyTorch 分布式文档与 NCCL 环境变量文档，再决定是否开启（开启会增加内存/CPU 开销）。
- **NCCL 调试环境变量（`guided`）**：`NCCL_DEBUG=INFO` 输出初始化与拓扑/通道信息，`NCCL_DEBUG_SUBSYS=INIT,NET,COLL` 可聚焦子系统，`NCCL_DEBUG_FILE` 可把日志写到文件（避免多 rank stdout 交错）。本机没有 NCCL，无输出可展示；具体变量名与取值以 NVIDIA NCCL 官方文档为准。
- **ProcessGroupWrapper 的检查原理**：`TORCH_DISTRIBUTED_DEBUG=DETAIL` 在 Gloo 上包一层 wrapper，记录每个 collective 的序列号与指纹；源码在 `torch/distributed/distributed_c10d.py` 的 `_create_process_group_wrapper` 附近，配套 C++ 日志在 `ProcessGroupWrapper.cpp`。读源码可以理解为什么它能发现“一个 rank 多调一次”的顺序不一致。
- **分布式 profiler 的导出与对比（`guided`）**：`prof.export_chrome_trace(path)` 把事件写入 Chrome trace，多 rank 时按 rank 分文件，比较同一时间轴上各 rank 的 all-reduce 起止；CUDA 路径需要 `ProfilerActivity.CUDA` 和 kineto，可能出现“GPU kernel 时间不在 CPU 表中”的情况。本机只实测了 CPU activity 与 `key_averages().table`。
- **弹性启动与失败重启**：`torchrun` 的 elastic 机制会在 worker 失败时按策略重启，日志里的 rank 与重启世代需要区分。本课只实测 `--standalone` 启动（Ch 24）；多机 rendezvous、`--max_restarts` 与故障恢复按 `torchrun` 文档操作（`guided`）。

## 动手练习

1. 修改 `code/26_02_collective_mismatch_timeout.py`，让 rank0 连续调用两次 `all_reduce`、rank1 只调用一次后进入 `barrier`，timeout 设为 2 秒。预测哪个 collective 超时、两个 rank 各看到什么错误，再运行验证；记录时间戳顺序。
2. 修改 `code/26_03_monitored_barrier.py`，让 rank1 分别 sleep 1 秒和 3 秒，rank0 的 `monitored_barrier(timeout=2s)` 保持不变。记录两种情况下 rank0 是成功还是报错、rank1 是否感知到失败。
3. 在 `code/26_05_gloo_allreduce_bench.py` 中把 `torch.set_num_threads(1)` 改成 4，或把 `world` 改成 4 个进程（注意本机 8 逻辑核），重新测 1 MB/8 MB 的 median 与 p90；解释为什么数据可能变差，并注明机器负载与线程条件。
4. 在 `code/26_07_profiler_ddp.py` 中给两个 rank 各写一份 profiler table（文件名带 rank），在 1 个 rank 上额外加 `time.sleep(0.05)` 模拟 straggler，比较两个 rank 的 `Self CPU` 与总 step wall time 的差异；说明为什么只看 CPU 表看不出等待。
5. （`guided`，需 GPU）用 2 卡 NCCL 运行一个小 DDP 训练，分别设置 `NCCL_DEBUG=INFO` 和 `torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])`，记录能看到哪些初始化/通道信息与 NCCL kernel 事件，并导出每个 rank 的 trace 文件。

## 本章重点整理

- 后端选择：本机只有 Gloo（CPU）；NCCL 需要 NVIDIA GPU 与对应构建，MPI 需要 MPI 支持；`nccl`/`mpi`/未知后端在本机分别报明确错误（`Distributed package doesn't have NCCL built in`、`MPI is only included if you build PyTorch from source...`、`Unknown backend type foo`）。
- 默认进程组 timeout 是 30 分钟；实验/调试显式设 `timeout`（示例 3–30 秒），并在 `finally` 中 `destroy_process_group()`，之后 `is_initialized()` 为 `False`。
- collective 顺序/次数不一致会挂起；两端错误不同（`Timed out waiting ...` 与 `Connection closed by peer`）。用短 timeout 复现，用 `TORCH_DISTRIBUTED_DEBUG=DETAIL` + `TORCH_CPP_LOG_LEVEL=INFO` 对齐各 rank 的 `CollectiveFingerPrint` 序列号。
- `monitored_barrier` 只在 Gloo 上可用（2.16 签名 `(group=None, timeout=None, wait_all_ranks=False)`）；实测能把“Rank 1 failed to pass monitoredBarrier in 2000 ms”报给等待方，但迟到 rank 自身未必立即报错。
- 只打印 rank0 会掩盖 rank1 的错误；错误与通信日志应带 rank 前缀并覆盖所有 rank。
- CPU/Gloo all_reduce 小基准（2 rank、线程 1、warmup 10、每次计时前 barrier）：1 KB median ~0.21 ms、1 MB ~0.59 ms、8 MB ~4.95–4.98 ms；这是共享机器上的量级，不是 NCCL/跨机性能结论。
- straggler 使所有 rank 受最慢者拖累（实测 rank0 sleep 0.15 s 时两 rank 每步都约 150 ms）；排查每 rank 的 data/step 时间、线程/worker 过载与文件系统竞争。
- profiler 的 `Self CPU` 不含等待和 GPU kernel；DDP 下要看 `c10d::allreduce_`、`DistributedDataParallel.forward` 与 trace 时间轴，CUDA/kineto 路径标 `guided`。

## 自我检核

- [ ] 为什么 rank0 报 `Timed out waiting 3000ms` 而 rank1 报 `Connection closed by peer`？两者分别发生在什么时刻？
- [ ] 哪一类代码模式会让各 rank 的 collective 调用次数不一致？如何在代码层面防止？
- [ ] `init_process_group` 的默认 timeout 是多少？为什么调试时要设小 timeout，同时用 `timeout 30` 包住外部命令？
- [ ] `TORCH_DISTRIBUTED_DEBUG=DETAIL` 与 `TORCH_CPP_LOG_LEVEL=INFO` 各自负责什么？`CollectiveFingerPrint` 里哪个字段最适合对齐各 rank 的调用顺序？
- [ ] `monitored_barrier` 的报告出现在哪个 rank？迟到 rank 会立刻收到什么？它为什么不能直接用于 NCCL？
- [ ] 为什么只打印 rank0 日志会误导排障？设计错误日志时至少需要包含哪些字段？
- [ ] `26_05` 的 8 MB 约 5 ms 能否用来估计 8 卡 NCCL 的 all-reduce 时间？说明你的理由和重测条件。
- [ ] `Self CPU` 与 wall time 有什么区别？在 profiler 表里看到 `c10d::allreduce_` 占 6.95% 时，能否断定通信不是瓶颈？

## 延伸阅读

- **[Distributed communication package — torch.distributed（PyTorch 2.16）](https://pytorch.org/docs/2.16/distributed.html)**
  - **读哪里**：`Backends`、`Initialization`、`Collective functions`、`Debugging torch.distributed applications`、`monitored_barrier`。
  - **学什么**：Gloo/NCCL/MPI 的支持范围、`init_process_group` 的 timeout/初始化语义、各 collective 的要求，以及 `monitored_barrier` 只支持 Gloo 的官方说明。
  - **和本章的关联**：`26_01`–`26_04` 的后端可用性、超时、monitored barrier 与 debug 开关都对应本文档章节。

- **[torchrun (Elastic Launch)（PyTorch 2.16）](https://pytorch.org/docs/2.16/distributed/elastic/run.html)**
  - **读哪里**：`Usage`、`Environment Variables`、`Failure Modes`、`Single-node multi-worker` 示例。
  - **学什么**：`RANK`/`WORLD_SIZE`/`LOCAL_RANK`/`MASTER_ADDR`/`MASTER_PORT` 与 `OMP_NUM_THREADS` 等环境变量如何被设置，启动失败时的错误与重启行为。
  - **和本章的关联**：Ch 24 实测了 `torchrun --standalone` 的环境变量；这里补上弹性启动与失败模式，帮助判断“启动挂起/重复进程”的来源。

- **[torch.profiler（PyTorch 2.16）](https://pytorch.org/docs/2.16/profiler.html)**
  - **读哪里**：`ProfilerActivity`、`profile` 参数（`activities`、`record_shapes`、`profile_memory`、`schedule`）、`key_averages()`、`export_chrome_trace`。
  - **学什么**：CPU 与 CUDA activity 的区别、Self 与 Total 时间的定义、trace 如何看时间轴与重叠，以及多 rank 时如何分别导出。
  - **和本章的关联**：`26_07` 的 table 字段直接来自 `key_averages().table()`；CUDA/kineto 与 trace 导出是按本文档操作、本机未实测的部分。

- **[torch.distributed — monitored_barrier（PyTorch 2.16）](https://pytorch.org/docs/2.16/distributed.html#monitored-barrier)**
  - **读哪里**：`monitored_barrier` 的函数说明、`timeout` 与 `wait_all_ranks` 参数、仅支持 Gloo 的限制。
  - **学什么**：正常 barrier 与 monitored barrier 的差异、超时错误包含哪些信息、迟到 rank 与等待方的行为。
  - **和本章的关联**：对应 `26_03` 的实测输出；生产 NCCL 环境不能直接照搬。

- **[NCCL Environment Variables（NVIDIA NCCL User Guide）](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)**
  - **读哪里**：`NCCL_DEBUG`、`NCCL_DEBUG_SUBSYS`、`NCCL_DEBUG_FILE`、拓扑与算法相关变量。
  - **学什么**：GPU 通信日志怎么打开、写到文件、按子系统过滤，以及不同日志级别带来的开销。
  - **和本章的关联**：NCCL 路径的调试点（`guided`）；本机无 NCCL，不提供实测输出，变量名与语义以这份官方文档为准。

- **[PyTorch Distributed Tutorial（PyTorch Tutorials）](https://pytorch.org/tutorials/intermediate/dist_tuto.html)**
  - **读哪里**：初始化、点对点通信、集合通信、DDP 示例与常见问题。
  - **学什么**：把本章的 collective 规则放回完整的多进程程序里看，查看官方最小 DDP 程序的结构。
  - **和本章的关联**：作为 `26_01`–`26_07` 这些“拆开的最小实验”的完整程序对照；教程中的多 GPU 部分属 `guided`。

分布式训练机制到这里完整了一圈：数据并行、分片/模型并行，以及排障与性能工具。接下来把这些能力合起来，完成一个可运行的 CPU/Gloo 多进程 DDP 练习：切数据、跑 DDP、与单进程 full-batch 对梯度、保存 rank0 checkpoint，并输出每 rank 的 loss 与 profiler 报告。

→ [练习 E：CPU/Gloo 多进程 DDP](./practice-e-cpu-ddp.md)
