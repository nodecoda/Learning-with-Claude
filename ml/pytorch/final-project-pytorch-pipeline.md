# Final Project — 端到端 mini 训练-编译-导出系统

> **目标**：把全课 32 章的核心机制串成一条可执行、可复现、可续跑、可编译、可导出的 CPU 训练流水线，并产出一套可放进 CI 的自测脚本。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64（4 物理核 / 8 逻辑核，无 GPU），pytest 9.2.0。训练固定 `torch.set_num_threads(1)` 与 `torch.use_deterministic_algorithms(True)`。CUDA/NCCL、Triton 与 C++ 扩展部分标 `guided`。

## 为什么需要这个？

前 31 章分别拆开了数据集、`nn.Module`、Dispatcher、Autograd、优化器、AMP、checkpoint、`torch.compile`、`torch.export` 和推理模式。真实项目里，这些部件不是并排存在的，而是共享同一套状态：

- **数据顺序与随机性**：`DataLoader(shuffle=True)` 的抽样序列、Dropout 的 mask、模型初始化，都会改变训练轨迹；
- **自定义算子的契约**：一个 `torch.library` 算子要同时满足 eager 执行、fake/meta 推导、反向传播、`torch.compile` 捕获与 `torch.export` 导出，任何一处不一致都会在某个环节炸出来；
- **训练循环的顺序**：梯度累积、裁剪、优化器 `step()`、scheduler `step()`、清零 `.grad` 的先后次序决定了有效学习率和更新方向；
- **checkpoint 是一份协议**：只保存 `model.state_dict()` 不等于续跑，优化器动量、scheduler 进度、RNG 和 DataLoader generator 缺一不可；
- **训练态与导出态不同**：`torch.compile` 优化 Python 调用点，`torch.export` 产出可序列化的图与约束，`inference_mode` 改变张量的 autograd 语义。

只用现成 `Trainer` 看不到这些接缝。Final Project 用 131 个参数的小模型把每个接缝显式写出来：小到能在 CPU 上几秒跑完，又完整覆盖「训练 → 诊断 → 续跑 → 编译 → 导出 → 推理」全链路。

## 先建立直觉

把系统想成两个时钟域：左边是**会变化、按 step 记账的训练进程状态**，右边是**被冻结、可移交给推理端的图**。

```
[数据域]  BlobDataset(96/24) ── DataLoader(shuffle, generator)
              │
              ▼
[模型域]  MiniNet: Linear(2,16) → AffineAct(16) → Dropout(0.1) → Linear(16,3)
              │                    └─ 自定义层调用自定义算子 affine_relu
              ▼
[训练域]  autocast(cpu, bf16) → CE loss → (loss/2).backward() ×2（梯度累积）
              → grad_abs_max / clip_grad_norm_(2.0) → AdamW.step() → StepLR.step()
              │
              ├─► 诊断记录：lr / train_loss / val_loss / val_acc / grad_norm_max / finite
              │
              └─► 完整 checkpoint（model + optimizer + scheduler + torch RNG + DataLoader generator
                                    + epoch/global_step + config + history）
                        │ 新进程重建对象并加载
                        ▼
                  逐位续跑对比（bitwise / max_param_diff）

[导出域]  model.eval()
              ├─► torch.compile(fullgraph=True) → Dynamo 单图捕获（custom op 保持不透明节点）
              ├─► torch.export(..., dynamic_shapes={"batch": 1..64}) → ExportedProgram → .pt2
              └─► torch.inference_mode() → 推理张量（requires_grad=False, is_inference=True）
```

训练域是**有状态**的：同一个 checkpoint 必须能在新进程里还原出同一条轨迹。导出域是**无状态**的：`ExportedProgram` 的 `state_dict` 冻结参数，图里只保留算子与 shape 约束，供推理端加载。自定义算子同时出现在两边，所以它的 fake 实现与 autograd 注册是整条流水线的契约核心。

## 系统规格与概念覆盖

规格固定如下，后文每条数字都对应本机实测：

- **数据**：3 类二维高斯团，每类 40 个样本；前 32 个进训练集（96），后 8 个进验证集（24），类间样本数均衡。
- **模型**：`Linear(2,16) → AffineAct(16) → Dropout(0.1) → Linear(16,3)`，共 131 个参数。
- **自定义算子**：`pytorch_course_final::affine_relu(x, weight, bias)`，带 fake 实现与 `register_autograd`。
- **训练**：`batch_size=16`、`accum_steps=2`（有效 batch 32）、`AdamW(lr=0.05, weight_decay=0.01)`、`StepLR(step_size=2, gamma=0.5)`、`clip_grad_norm_(2.0)`、CPU `bfloat16` autocast，共 6 epoch / 18 个优化器 step。
- **续跑**：完成 3 个 epoch 后保存完整 checkpoint，在全新对象（初始化种子故意设为 999）上恢复并训练剩余 3 个 epoch。
- **产物**：诊断 JSON 记录、`.pt2` 导出文件、两个可运行脚本与 5 个 pytest 用例。

| 核心概念 | 本项目中的落点 | 对应章节 |
|---|---|---|
| `Dataset` / `DataLoader` / generator | `BlobDataset`、`shuffle=True, generator=loader_gen` | Ch 15 |
| `nn.Module` / `Parameter` / `state_dict` | `MiniNet`、`AffineAct`、6 个参数张量 | Ch 12–14 |
| `torch.library` 自定义 op + fake + autograd | `affine_relu`、`opcheck`、`gradcheck` | Ch 02、23 |
| Autograd 梯度累积 | 两个 microbatch 的 `(loss/2).backward()` | Ch 08–09 |
| 优化器与梯度裁剪 | `AdamW`、`clip_grad_norm_` | Ch 16–17 |
| 学习率调度 | `StepLR.state_dict()` / 恢复 | Ch 17 |
| CPU bf16 混合精度 | `torch.autocast("cpu", dtype=torch.bfloat16)` | Ch 21 |
| 完整 checkpoint / RNG / 确定性 | 10 个字段的 payload、原子写、逐位续跑 | Ch 14、18 |
| 训练诊断 | epoch JSON、梯度范数、有限值检查 | Ch 18、29 |
| `torch.compile` | `fullgraph=True`、`torch._dynamo.explain` | Ch 22 |
| `torch.export` / 动态 shape / `.pt2` | `Dim("batch", 1, 64)`、`save/load` | Ch 27 |
| `inference_mode` | 验证集与导出模块推理 | Ch 28 |
| 序列化安全 | `torch.load(..., weights_only=True)` | Ch 14 |
| 可选 DDP | CPU Gloo、2 进程梯度平均 | Ch 24 |

这张表覆盖课程 32 章中 14 个可运行机制模块，加上数据布局、dtype 提升、异常信息与基准条件说明，超过 70% 的核心概念在同一个系统里被实际调用和验证。

## 里程碑与验收路线

| 里程碑 | 交付物 | 验收证据 | 通过条件 |
|---|---|---|---|
| M1 数据管线 | 均衡的 96/24 数据集与确定性 loader | 形状/类计数、`batches=6` | 同 seed 抽样序列相同 |
| M2 自定义层与算子 | `AffineAct` + `affine_relu` | `opcheck`、`gradcheck`、autocast dtype | 全部 SUCCESS 且梯度一致 |
| M3 训练循环 | 6 epoch、累积/裁剪/bf16/scheduler | 每 epoch 诊断 JSON | loss 下降、`finite=True` |
| M4 完整 checkpoint | 原子写 payload、恢复函数 | `bitwise=True` | 参数与 history 逐位一致 |
| M5 诊断报告 | 梯度范数、最大值、有限值记录 | 诊断字段表 + 续跑 history | 可定位 loss/梯度异常 |
| M6 编译与导出 | `torch.compile`、`ExportedProgram`、`.pt2` | `graph_count=1`、动态 batch 输出 | 与 eager 数值一致 |
| M7（可选）DDP | CPU Gloo 2 进程 | 梯度最大差 ≤ 1e-8 | 与单进程全 batch 一致 |

## Milestone 1 — 数据与确定性管线

`make_data()` 用独立 `torch.Generator().manual_seed(7)` 生成三类点，避免依赖全局 RNG；训练与验证在每个类内切分，训练集 96、验证集 24。`build()` 里 `torch.manual_seed(2026)` 只负责模型初始化，DataLoader 使用独立的 `torch.Generator().manual_seed(42)`。

这样拆成三个随机源（数据、模型、DataLoader）是为了能在 checkpoint 中分别保存和恢复：模型权重进 `state_dict`，全局 torch RNG 进 `torch_rng_state`，DataLoader 抽样序列进 `loader_generator_state`。如果把所有随机性都赌在全局 seed 上，续跑时无法在不重放整个初始化过程的前提下恢复抽样位置。`num_workers=0` 是这里的有意选择：多 worker 的 worker seed、预取顺序与持久化策略会增加验证面（Ch 15、18），本项目把可复现性放在首位。

```text
torch=2.16.0+cpu threads=1 train=96 val=24
batches=6 accum=2 bf16=True
```

验收：`len(train_set) == 96`、`len(val_set) == 24`，每类训练 32 / 验证 8；`len(train_loader) == 6` 且能被 `accum_steps=2` 整除。

## Milestone 2 — 自定义层与 `torch.library` 算子

`AffineAct` 是一个带可学习 `weight`/`bias` 的自定义 `nn.Module`，前向调用自定义算子 `affine_relu`。算子包含四个契约：

1. **schema**：`pytorch_course_final::affine_relu(Tensor x, Tensor weight, Tensor bias) -> Tensor`；
2. **eager 实现**：`relu(x * weight + bias)`，输入 `x: (N, D)`、`weight/bias: (D,)`；
3. **fake 实现**：`torch.empty_like(x)` 声明输出 shape、stride、dtype 与 `x` 一致，供 Dynamo/FakeTensor/export 推导元数据；
4. **autograd 注册**：`setup_context` 保存 `x, weight, output`，反向用 `mask = output > 0` 计算 `dx/dw/db`，并把 `dw/db` 转回参数的 `float32` dtype。

关键细节是 bf16 autocast 下的 dtype 契约。CPU autocast 会把 `Linear` 输出变成 `torch.bfloat16`，而模块参数仍是 `torch.float32`。如果 eager 实现直接写 `x * weight`，类型提升会得到 `float32`，与 fake 声明的 `bfloat16` 不一致；因此 eager 实现显式把 `weight/bias` 转成 `x.dtype`，反向再把参数梯度转回原 dtype。项目里的 `opcheck` 会专门检查 fake 与具体执行结果的元数据是否一致。

```text
custom_op: {'test_schema': 'SUCCESS', 'test_autograd_registration': 'SUCCESS', 'test_faketensor': 'SUCCESS', 'test_aot_dispatch_dynamic': 'SUCCESS'}
autocast: logits=torch.bfloat16 loss=torch.float32 param_grad=torch.float32
```

`torch.autograd.gradcheck` 在 float64 输入上返回 `True`；由 `(4, 5)` 转置得到的非连续输入 `(5, 4)` 也能通过 `opcheck`。验收：`opcheck` 四项全 `SUCCESS`、`gradcheck` 为真、bf16 下 logits 为 bf16 而 loss/参数梯度保持 fp32。

## Milestone 3 — 训练循环：累积、裁剪、bf16 与 scheduler

训练循环的顺序是整套系统最容易写错的部分，代码固定为：

```text
model.train(); opt.zero_grad(set_to_none=True)        # 每个 epoch 开头清零一次
for step, (xb, yb) in enumerate(train_loader):        # 6 个 microbatch
    with autocast(cpu, bf16): loss = CE(model(xb), yb)
    (loss / accum_steps).backward()                   # 累加到 .grad，图在此释放
    if (step + 1) % accum_steps == 0:                 # 每 2 个 microbatch 更新一次
        record grad_abs_max
        clip_grad_norm_(params, max_norm=2.0)         # 返回裁剪前总范数
        opt.step(); opt.zero_grad(set_to_none=True)
sched.step()                                          # 每个 epoch 调一次
val_loss, val_acc = evaluate(model, val_loader)       # eval() + inference_mode()
```

梯度累积需要除以 `accum_steps`：两个大小为 16 的 microbatch 拼起来等价于一个大小为 32 的 batch，`CE` 默认按样本平均，除以 2 后累加的梯度才等于大 batch 的平均梯度。`zero_grad` 只在每组开始前调用一次；放进 microbatch 循环里会把上一半梯度清掉。`len(train_loader)=6` 能被 2 整除，所以没有余数 batch 的缩放分支；若不能整除，需要对最后一组按实际 microbatch 数缩放，或直接 `drop_last=True`。

`clip_grad_norm_` 返回的是裁剪前总范数，便于诊断；本项目主训练中最大 pre-clip 范数为 `0.880318`，小于阈值 2.0，因此没有触发缩放；自测用例把阈值改为 0.2，真实触发了 `0.4493 → 0.2000` 的裁剪。scheduler 每 epoch 调一次（`step_size=2, gamma=0.5`），记录的是 epoch 开始时的学习率：

```text
  {"epoch": 0, "lr": 0.05, "train_loss": 0.747244, "val_loss": 0.329323, "val_acc": 1.0, "grad_norm_max": 0.880318, "grad_abs_max": 0.336914, "finite": true}
  {"epoch": 1, "lr": 0.05, "train_loss": 0.244579, "val_loss": 0.085926, "val_acc": 1.0, "grad_norm_max": 0.49105, "grad_abs_max": 0.279785, "finite": true}
  {"epoch": 2, "lr": 0.025, "train_loss": 0.076518, "val_loss": 0.039863, "val_acc": 1.0, "grad_norm_max": 0.206557, "grad_abs_max": 0.132568, "finite": true}
  {"epoch": 3, "lr": 0.025, "train_loss": 0.031674, "val_loss": 0.017422, "val_acc": 1.0, "grad_norm_max": 0.127671, "grad_abs_max": 0.082764, "finite": true}
  {"epoch": 4, "lr": 0.0125, "train_loss": 0.025292, "val_loss": 0.011764, "val_acc": 1.0, "grad_norm_max": 0.079452, "grad_abs_max": 0.035767, "finite": true}
  {"epoch": 5, "lr": 0.0125, "train_loss": 0.026387, "val_loss": 0.008258, "val_acc": 1.0, "grad_norm_max": 0.061092, "grad_abs_max": 0.030151, "finite": true}
```

验证集 `val_acc=1.0` 是因为三类高斯团在二维上可分，目的是让验收数值稳定，不代表真实任务难度。验收：6 个 epoch 均 `finite=True`，train loss 从 `0.747244` 降到 `0.026387`，val loss 从 `0.329323` 降到 `0.008258`，18 个优化器 step 与 lr 曲线符合 `StepLR(step_size=2)`。

## Milestone 4 — 完整 checkpoint 与精确续跑

checkpoint payload 共 10 个键，缺任何一个都会让续跑轨迹偏离：

| 字段 | 保存内容 | 缺失后的症状 |
|---|---|---|
| `format_version` | 结构版本号 `1` | 向后兼容判断失效 |
| `epoch` | 已完成 epoch 数（下一个从这里开始） | 数据重复或跳过 |
| `global_step` | 优化器 step 计数（6 epoch 共 18） | 日志与调度错位 |
| `config` | `Config` 的全部超参 | 加载到不一致配置而无从察觉 |
| `model` | `state_dict()`：6 个参数张量 | 权重丢失 |
| `optimizer` | AdamW 的 `exp_avg`、`exp_avg_sq`、`step`、param groups | 动量清零，下一步方向改变 |
| `scheduler` | `last_epoch`、`base_lrs` 等 | 学习率从头衰减 |
| `torch_rng_state` | 全局 CPU RNG 状态（Dropout mask 依赖它） | 后续 Dropout mask 不同 |
| `loader_generator_state` | DataLoader 的 `Generator` 状态 | 下一 epoch 抽样顺序不同 |
| `history` | 已完成的诊断记录 | 续跑后曲线缺前半段 |

写入采用「临时文件 + `os.replace`」的原子替换，加载使用 `torch.load(path, weights_only=True)`；payload 只有张量、字符串、数字、列表和字典，`weights_only=True` 可以安全加载，不执行任意 pickle 对象。恢复时用 `build(cfg, seed=999)` 故意使用不同初始化种子创建全新对象，再依次恢复 model、optimizer、scheduler、loader generator 和 torch RNG；这证明恢复结果不依赖新进程的初始化。

```text
checkpoint: bytes=21013 keys=['config', 'epoch', 'format_version', 'global_step', 'history', 'loader_generator_state', 'model', 'optimizer', 'scheduler', 'torch_rng_state']
resume: bitwise=True max_param_diff=0.0 steps=18/18 history_equal=True
```

`bitwise=True` 的条件是本机 x86 CPU、单线程、`torch.use_deterministic_algorithms(True)`、相同 torch 版本与相同算子实现；换机器或换 BLAS/oneDNN 构建后，应按数值等价（`allclose`）而非逐位相等验收（Ch 18）。自测里还做了反例：只加载模型权重、丢弃优化器与 scheduler 状态时 `model_only_bitwise=False`；单独丢弃 `torch_rng_state` 的探测也得到 `resume_without_torch_rng_bitwise_equal: False`。CUDA 训练的完整 checkpoint 还需保存 `torch.cuda.get_rng_state_all()`，本机无 GPU，标 `guided`。

## Milestone 5 — 诊断报告

每个 epoch 的诊断记录是结构化字典，既有给 CI 断言的布尔值，也有定位训练故障的连续量：

- `lr`：该 epoch 实际使用的学习率（在 `sched.step()` 之前取样）；
- `train_loss` / `val_loss`：按样本数加权的平均值，避免最后一个 batch 大小不同造成偏差；
- `val_acc`：在 `model.eval()` + `torch.inference_mode()` 下计算，不走 autograd；
- `grad_norm_max`：该 epoch 所有优化器 step 中裁剪前梯度总范数的最大值；
- `grad_abs_max`：裁剪前所有参数梯度元素绝对值的最大值；
- `finite`：epoch 结束后所有参数是否有限。

诊断记录只保存 Python 数字与布尔值（通过 `.item()` / `float()` 提取），不把带 `grad_fn` 的张量塞进 history，否则计算图会被长期持有。生产训练还会在 `opt.step()` 之前检查梯度是否有限、遇到 NaN/Inf 跳过该 step，并可用 `torch.autograd.set_detect_anomaly(True)` 定位反向源头（Ch 11、18）。本项目把有限值检查放在 epoch 结束后作为报告字段，方便与续跑 history 对齐。

## Milestone 6 — `torch.compile`、`torch.export` 与 `inference_mode`

训练完成后，`compile_and_export()` 对 `model.eval()` 做三件事。第一，`torch.compile(model, fullgraph=True)` 要求整个前向进入单图；自定义算子因为有 fake 实现，在图中保持为一个 `call_function` 节点。第二，`torch._dynamo.explain` 验证没有 graph break；第三，`torch.export.export(..., dynamic_shapes={"x": {0: Dim("batch", 1, 64)}})` 导出带动态 batch 约束的 `ExportedProgram`，保存为 `.pt2` 后重新加载执行。

```text
compile: fullgraph=True first_call_ms=1415.0 is_inference=True
dynamo: graph_count=1 break_count=0
export nodes: [('placeholder', 'p_fc1_weight'), ('placeholder', 'p_fc1_bias'), ('placeholder', 'p_act_weight'), ('placeholder', 'p_act_bias'), ('placeholder', 'p_fc2_weight'), ('placeholder', 'p_fc2_bias'), ('placeholder', 'x'), ('call_function', 'aten.linear.default'), ('call_function', 'pytorch_course_final.affine_relu.default'), ('call_function', 'aten.dropout.default'), ('call_function', 'aten.linear.default'), ('output', 'output')]
export state_dict keys: ['fc1.weight', 'fc1.bias', 'act.weight', 'act.bias', 'fc2.weight', 'fc2.bias']
export range_constraints: {s77: VR[1, 64]}
pt2: bytes=15649
inference batch=1: shape=(1, 3) is_inference=True requires_grad=False close=True
inference batch=4: shape=(4, 3) is_inference=True requires_grad=False close=True
inference batch=17: shape=(17, 3) is_inference=True requires_grad=False close=True
```

三点解释：

- **`first_call_ms=1415.0` 只是编译延迟示例**：条件为 CPU-only、`threads=1`、输入 `(4, 2)`、共享机器，且包含 Dynamo + Inductor 首次编译，不是稳态推理延迟；测性能要先 warmup 再取多轮中位数（Ch 19）。
- **导出图里仍有 `aten.dropout.default`**：查看节点参数可知它是 `aten.dropout.default(affine_relu, 0.1, False)`，第三个参数 `False` 表示 training=False，因此图里不包含随机分支；若在 train 模式导出，随机性会成为导出图的固定行为，推断结果不再可复现。
- **`torch.compile` 与 `torch.export` 职责不同**：前者优化 Python 调用点的执行，可以保留 guard、重编译与 Python 层控制流；后者把模型冻结成带 `state_dict`、输入/输出签名和 shape 约束的 `ExportedProgram`，可保存为 `.pt2` 交给推理端。完整导出语义见 Ch 27。

`inference_mode` 用于验证集循环与 `.pt2` 模块推理，输出张量满足 `is_inference=True`、`requires_grad=False`。它比 `no_grad` 更强：inference 张量没有版本计数器，不能在后续 autograd 中参与反向；`model.eval()` 只切换 Dropout/BatchNorm 的 training 标志，并不关闭梯度。两者要分开使用（Ch 28）。

## 可选里程碑 — CPU Gloo 两进程 DDP

本机无 GPU，但 Gloo 后端可用。`final_pipeline.py --ddp` 用 `mp.spawn` 启动 2 个进程，每个进程拿 4 个样本，包一层 `DDP(MiniNet(p=0.0))`，各自计算本地交叉熵并反向；DDP 在反向时对梯度做 all-reduce 平均。对比基准是单进程对 8 个样本做全 batch 前向/反向。

```text
ddp: gloo_available= True errors= [None, None]
rank0: local_loss=1.093292
rank1: local_loss=1.051455
  fc1.weight: close=True max_abs_diff=1.86e-09
  fc1.bias: close=True max_abs_diff=1.86e-09
  act.weight: close=True max_abs_diff=1.16e-09
  act.bias: close=True max_abs_diff=1.86e-09
  fc2.weight: close=True max_abs_diff=1.49e-08
  fc2.bias: close=True max_abs_diff=0.00e+00
ddp: averaged grads match single-process full batch
```

两个 rank 的本地 loss 不同，因为各自只看一半数据；DDP 同步的是梯度而不是 loss，平均后的梯度与单进程全 batch 等价（差异来自浮点求和顺序，最大 `1.49e-08`）。这里实测的是单步梯度同步；完整多 epoch DDP 训练还需要 `DistributedSampler`、`no_sync` 配合梯度累积、rank 0 保存 checkpoint（Ch 24、26），作为延伸挑战，本机不再铺开；CUDA/NCCL 多卡为 `guided`。

## 完整参考实现

主脚本 [`code/final_pipeline.py`](./code/final_pipeline.py) 覆盖 M1–M7 的全部逻辑，从仓库根目录直接运行；自测脚本 [`code/final_selfcheck.py`](./code/final_selfcheck.py)（158 行）复用这里的模型与训练函数，提供 5 个 pytest 用例。

<details>
<summary>完整参考实现：<code>ml/pytorch/code/final_pipeline.py</code>（303 行，本机实测通过）</summary>

```python
"""Final Project — 端到端 mini 训练-编译-导出系统（CPU，torch 2.16.0+cpu）。

从仓库根目录运行：
    .scratch/pytorch-env/bin/python ml/pytorch/code/final_pipeline.py
    .scratch/pytorch-env/bin/python ml/pytorch/code/final_pipeline.py --ddp
"""
from __future__ import annotations

import argparse, dataclasses, datetime as dt, json, os, tempfile, time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

# 1. 自定义算子：torch.library + fake + autograd
@torch.library.custom_op("pytorch_course_final::affine_relu", mutates_args=())
def affine_relu(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """y = relu(x * weight + bias)，x: (N, D)，weight/bias: (D,)。"""
    return torch.relu(x * weight.to(x.dtype) + bias.to(x.dtype))

@affine_relu.register_fake
def _affine_relu_fake(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    return torch.empty_like(x)

def _setup_context(ctx: Any, inputs: tuple[Tensor, Tensor, Tensor], output: Tensor) -> None:
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight, output)
    ctx.weight_dtype, ctx.bias_dtype = weight.dtype, bias.dtype

def _backward(ctx: Any, grad: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    x, weight, output = ctx.saved_tensors
    g = grad * (output > 0).to(grad.dtype)
    dims = tuple(range(x.ndim - 1))
    d_weight = (g * x.to(grad.dtype)).sum(dim=dims).to(ctx.weight_dtype)
    d_bias = g.sum(dim=dims).to(ctx.bias_dtype)
    return g * weight.to(grad.dtype), d_weight, d_bias

affine_relu.register_autograd(_backward, setup_context=_setup_context)

# 2. 自定义层、模型与数据
class AffineAct(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
    def forward(self, x: Tensor) -> Tensor:
        return affine_relu(x, self.weight, self.bias)

class MiniNet(nn.Module):
    def __init__(self, in_dim: int = 2, hidden: int = 16, num_classes: int = 3, p: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = AffineAct(hidden)
        self.drop = nn.Dropout(p)
        self.fc2 = nn.Linear(hidden, num_classes)
    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))

class BlobDataset(Dataset):
    def __init__(self, x: Tensor, y: Tensor) -> None:
        self.x, self.y = x, y
    def __len__(self) -> int:
        return len(self.y)
    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.x[index], self.y[index]

def make_data() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    gen = torch.Generator().manual_seed(7)
    centers = torch.tensor([[-1.2, -1.0], [0.0, 1.4], [1.4, -0.4]])
    train_x, train_y, val_x, val_y = [], [], [], []
    for cls in range(3):
        pts = centers[cls] + 0.22 * torch.randn(40, 2, generator=gen)
        labels = torch.full((40,), cls, dtype=torch.long)
        train_x.append(pts[:32])
        train_y.append(labels[:32])
        val_x.append(pts[32:])
        val_y.append(labels[32:])
    return torch.cat(train_x), torch.cat(train_y), torch.cat(val_x), torch.cat(val_y)

# 3. 配置、构建与训练循环
@dataclasses.dataclass(frozen=True)
class Config:
    seed: int = 2026
    epochs: int = 6
    batch_size: int = 16
    accum_steps: int = 2
    lr: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 2.0
    bf16: bool = True
    hidden: int = 16
    dropout: float = 0.1

def build(cfg: Config, seed: int):
    torch.manual_seed(seed)
    model = MiniNet(hidden=cfg.hidden, p=cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return model, opt, sched, torch.Generator().manual_seed(42)

def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb)
            total_loss += F.cross_entropy(logits, yb).item() * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum())
            count += len(yb)
    return total_loss / count, correct / count

def train_epochs(cfg, model, opt, sched, loader_gen, train_set, val_set, start_epoch, end_epoch, global_step=0):
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, generator=loader_gen)
    val_loader = DataLoader(val_set, batch_size=24, shuffle=False)
    assert len(train_loader) % cfg.accum_steps == 0, "batch 数必须能被 accum_steps 整除"
    history = []
    for epoch in range(start_epoch, end_epoch):
        lr = opt.param_groups[0]["lr"]
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum, seen, grad_norms, grad_abs_max = 0.0, 0, [], 0.0
        for step, (xb, yb) in enumerate(train_loader):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=cfg.bf16):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            (loss / cfg.accum_steps).backward()
            loss_sum += loss.detach().item() * len(yb)
            seen += len(yb)
            if (step + 1) % cfg.accum_steps == 0:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                grad_abs_max = max(grad_abs_max, max(float(g.abs().max()) for g in grads))
                grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)))
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
        sched.step()
        val_loss, val_acc = evaluate(model, val_loader)
        finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        record = {"epoch": epoch, "lr": lr, "train_loss": round(loss_sum / seen, 6),
                  "val_loss": round(val_loss, 6), "val_acc": round(val_acc, 4),
                  "grad_norm_max": round(max(grad_norms), 6), "grad_abs_max": round(grad_abs_max, 6),
                  "finite": finite}
        history.append(record)
        print("  " + json.dumps(record))
    return history, global_step

# 4. 完整 checkpoint / resume
def save_checkpoint(path, completed_epoch, global_step, model, opt, sched, loader_gen, cfg, history):
    payload = {
        "format_version": 1, "epoch": completed_epoch, "global_step": global_step,
        "config": dataclasses.asdict(cfg), "model": model.state_dict(),
        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "loader_generator_state": loader_gen.get_state(), "history": history,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

def load_checkpoint(path):
    return torch.load(path, weights_only=True)

def restore_training_state(ckpt, model, opt, sched, loader_gen):
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    sched.load_state_dict(ckpt["scheduler"])
    loader_gen.set_state(ckpt["loader_generator_state"])
    torch.set_rng_state(ckpt["torch_rng_state"])

# 5. compile / export / inference_mode
def compile_and_export(model: nn.Module, example: Tensor) -> None:
    model.eval()
    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True)
    start = time.perf_counter()
    compiled(example)
    elapsed_ms = (time.perf_counter() - start) * 1000
    with torch.inference_mode():
        eager = model(example)
        compiled_out = compiled(example)
    torch.testing.assert_close(compiled_out, eager, atol=1e-6, rtol=1e-5)
    print(f"compile: fullgraph=True first_call_ms={elapsed_ms:.1f} is_inference={compiled_out.is_inference()}")
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(model)(example)
    print(f"dynamo: graph_count={explanation.graph_count} break_count={explanation.graph_break_count}")
    batch_dim = torch.export.Dim("batch", min=1, max=64)
    ep = torch.export.export(model, (example,), dynamic_shapes={"x": {0: batch_dim}})
    nodes = [(n.op, str(n.target)) for n in ep.graph.nodes]
    print("export nodes:", nodes)
    print("export state_dict keys:", list(ep.state_dict.keys()))
    print("export range_constraints:", ep.range_constraints)
    assert any("pytorch_course_final.affine_relu" in target for _, target in nodes)
    with tempfile.TemporaryDirectory() as tmp:
        pt2_path = Path(tmp) / "final_mininet.pt2"
        torch.export.save(ep, pt2_path)
        loaded = torch.export.load(pt2_path)
        print(f"pt2: bytes={pt2_path.stat().st_size}")
        with torch.inference_mode():
            for batch in (1, 4, 17):
                xb = example[:1].repeat(batch, 1)
                out = loaded.module()(xb)
                torch.testing.assert_close(out, model(xb), atol=1e-6, rtol=1e-5)
                print(f"inference batch={batch}: shape={tuple(out.shape)} is_inference={out.is_inference()} requires_grad={out.requires_grad} close=True")

# 6. 可选：CPU Gloo + 2 进程 DDP
def _ddp_make_batch() -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(0)
    return torch.randn(8, 2, generator=gen), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)

def ddp_worker(rank: int, world_size: int, init_file: str, out_dir: str) -> None:
    x, y = _ddp_make_batch()
    result: dict[str, Any] = {"rank": rank}
    try:
        dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank,
                                world_size=world_size, timeout=dt.timedelta(seconds=30))
        torch.manual_seed(123)
        model = MiniNet(p=0.0)
        ddp_model = DDP(model)
        chunk = len(x) // world_size
        xb, yb = x[rank * chunk:(rank + 1) * chunk], y[rank * chunk:(rank + 1) * chunk]
        loss = F.cross_entropy(ddp_model(xb), yb)
        loss.backward()
        result["loss"] = loss.item()
        result["grads"] = {k: p.grad.clone().tolist() for k, p in model.named_parameters() if p.grad is not None}
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(result))
        if dist.is_initialized():
            dist.destroy_process_group()

def run_ddp_check() -> None:
    x, y = _ddp_make_batch()
    torch.manual_seed(123)
    ref = MiniNet(p=0.0)
    F.cross_entropy(ref(x), y).backward()
    ref_grads = {name: p.grad.clone() for name, p in ref.named_parameters()}
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(ddp_worker, args=(2, os.path.join(tmp, "init"), tmp), nprocs=2, join=True)
        results = [json.loads(Path(tmp, f"rank{r}.json").read_text()) for r in range(2)]
    print("ddp: gloo_available=", dist.is_gloo_available(), "errors=", [r.get("error") for r in results])
    for r in results:
        print(f"rank{r['rank']}: local_loss={r['loss']:.6f}")
    all_close = True
    for name, ref_grad in ref_grads.items():
        got = torch.tensor(results[0]["grads"][name])
        close = torch.allclose(got, ref_grad, atol=1e-6, rtol=1e-5)
        all_close = all_close and close
        print(f"  {name}: close={close} max_abs_diff={(got - ref_grad).abs().max().item():.2e}")
    assert all_close
    print("ddp: averaged grads match single-process full batch")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddp", action="store_true", help="运行可选的 CPU Gloo 2 进程 DDP 验证")
    args = parser.parse_args()
    if args.ddp:
        run_ddp_check()
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Config()
    train_x, train_y, val_x, val_y = make_data()
    train_set, val_set = BlobDataset(train_x, train_y), BlobDataset(val_x, val_y)
    print(f"torch={torch.__version__} threads={torch.get_num_threads()} train={len(train_set)} val={len(val_set)}")
    print(f"batches={len(DataLoader(train_set, batch_size=cfg.batch_size))} accum={cfg.accum_steps} bf16={cfg.bf16}")

    print("== full run ==")
    model_full, opt_full, sched_full, gen_full = build(cfg, seed=cfg.seed)
    history_full, steps_full = train_epochs(
        cfg, model_full, opt_full, sched_full, gen_full, train_set, val_set, 0, cfg.epochs)

    print("== split run: 3 epochs + checkpoint + resume ==")
    model_a, opt_a, sched_a, gen_a = build(cfg, seed=cfg.seed)
    history_a, steps_a = train_epochs(cfg, model_a, opt_a, sched_a, gen_a, train_set, val_set, 0, 3)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "final_ckpt.pt"
        save_checkpoint(ckpt_path, 3, steps_a, model_a, opt_a, sched_a, gen_a, cfg, history_a)
        ckpt = load_checkpoint(ckpt_path)
        print(f"checkpoint: bytes={ckpt_path.stat().st_size} keys={sorted(ckpt)}")
        assert ckpt["config"] == dataclasses.asdict(cfg)
    model_b, opt_b, sched_b, gen_b = build(cfg, seed=999)
    restore_training_state(ckpt, model_b, opt_b, sched_b, gen_b)
    history_b, steps_b = train_epochs(
        cfg, model_b, opt_b, sched_b, gen_b, train_set, val_set,
        ckpt["epoch"], cfg.epochs, ckpt["global_step"])
    full_state, resumed_state = model_full.state_dict(), model_b.state_dict()
    bitwise = all(torch.equal(full_state[k], resumed_state[k]) for k in full_state)
    max_diff = max((full_state[k] - resumed_state[k]).abs().max().item() for k in full_state)
    print(f"resume: bitwise={bitwise} max_param_diff={max_diff} steps={steps_full}/{steps_b} history_equal={history_full == history_a + history_b}")
    assert bitwise and steps_full == steps_b and history_full == history_a + history_b

    print("== compile / export / inference_mode ==")
    compile_and_export(model_full, val_x[:4])

if __name__ == "__main__":
    main()
```

</details>

## 验收测试与评分表

运行方式（均从仓库根目录执行）：

```bash
.scratch/pytorch-env/bin/python ml/pytorch/code/final_pipeline.py
.scratch/pytorch-env/bin/python ml/pytorch/code/final_pipeline.py --ddp
.scratch/pytorch-env/bin/python ml/pytorch/code/final_selfcheck.py
.scratch/pytorch-env/bin/pytest -q ml/pytorch/code/final_selfcheck.py
FINAL_RUN_DDP=1 .scratch/pytorch-env/bin/pytest -q ml/pytorch/code/final_selfcheck.py -k ddp -s
```

本机实测：直接运行自测脚本输出 `SELFCHECK PASSED (4 checks)`；pytest 收集 5 个用例（含默认跳过的可选 DDP 用例），结果为 `5 passed in 3.31s`；设置 `FINAL_RUN_DDP=1` 时 DDP 用例通过，结果为 `1 passed, 4 deselected in 4.34s`（耗时随机器负载变化）。

| 用例 | 核心断言 | 期望 |
|---|---|---|
| `test_custom_op_contract` | 前向与梯度对比 `relu(x*w+b)`；`opcheck`；`gradcheck`；非连续输入 | 全部通过，4 项 SUCCESS |
| `test_autocast_and_accumulation` | bf16 logits / fp32 loss 与梯度；两 microbatch 梯度等于全 batch；裁剪后范数 ≤ 0.2 | 通过，`0.4493 → 0.2000` |
| `test_checkpoint_resume_bitwise` | 1+1 epoch 续跑与连续 2 epoch 逐位一致；仅恢复模型权重则不相等 | `full_bitwise=True`、`model_only=False` |
| `test_compile_export_inference` | `fullgraph` 编译、`graph_count=1`、导出节点含自定义 op、`.pt2` 动态 batch 1/3/17 | 全部 close，`is_inference=True` |
| `test_ddp_cpu_gloo_optional` | 2 进程 Gloo 平均梯度与单进程一致 | 默认跳过；设 `FINAL_RUN_DDP=1` 通过 |

评分表（满分 100，可选 DDP 另加 5 分）：

| 项目 | 分值 | 通过标准 |
|---|---|---|
| M1 数据与确定性 | 10 | 96/24 均衡切分；generator 独立；batch 数可被累积步数整除 |
| M2 自定义层与算子 | 20 | schema / fake / autograd 齐备；`opcheck`、`gradcheck` 通过；dtype 契约正确 |
| M3 训练循环 | 20 | 累积梯度正确；裁剪只在更新边界执行；bf16 autocast 与 scheduler 顺序正确 |
| M4 完整 checkpoint | 20 | 10 个字段齐全；原子写；`weights_only=True`；续跑 `bitwise=True` |
| M5 诊断报告 | 10 | 记录 lr/loss/val/grad 范数/finite；不保留计算图 |
| M6 compile/export/inference | 20 | `graph_count=1`；动态 batch；`.pt2` 重载数值一致；输出为 inference 张量 |
| 可选 M7 DDP | +5 | 2 进程 Gloo 梯度与全 batch 一致 |

<details>
<summary>独立可运行的续跑断言片段（直接复用 <code>final_pipeline.py</code>，完整测试见 <code>final_selfcheck.py</code>）</summary>

```python
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, ".")
import torch
from ml.pytorch.code.final_pipeline import (
    BlobDataset, Config, build, load_checkpoint, make_data,
    restore_training_state, save_checkpoint, train_epochs,
)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
cfg = Config(epochs=2, hidden=8)
tx, ty, vx, vy = make_data()
train_set, val_set = BlobDataset(tx, ty), BlobDataset(vx, vy)
m_full, o_full, s_full, g_full = build(cfg, seed=cfg.seed)
h_full, steps_full = train_epochs(cfg, m_full, o_full, s_full, g_full, train_set, val_set, 0, 2)
m_a, o_a, s_a, g_a = build(cfg, seed=cfg.seed)
h_a, steps_a = train_epochs(cfg, m_a, o_a, s_a, g_a, train_set, val_set, 0, 1)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "ckpt.pt"
    save_checkpoint(path, 1, steps_a, m_a, o_a, s_a, g_a, cfg, h_a)
    ckpt = load_checkpoint(path)
m_b, o_b, s_b, g_b = build(cfg, seed=999)
restore_training_state(ckpt, m_b, o_b, s_b, g_b)
h_b, steps_b = train_epochs(cfg, m_b, o_b, s_b, g_b, train_set, val_set, 1, 2, ckpt["global_step"])
bitwise = all(torch.equal(m_full.state_dict()[k], m_b.state_dict()[k]) for k in m_full.state_dict())
assert bitwise and steps_full == steps_b and h_full == h_a + h_b
print("bitwise:", bitwise, "steps:", steps_full, steps_b, "history_equal:", h_full == h_a + h_b)
```
从仓库根目录运行（保存为脚本或通过 `python -`），末行实测输出：`bitwise: True steps: 6 6 history_equal: True`。
</details>

## 踩雷集锦（卡点提示）

1. **fake 实现的 dtype 与 eager 不一致**：若在 bf16 autocast 下写 `x * weight`（bf16 × fp32 → fp32），而 fake 返回 `empty_like(x)`（bf16），`opcheck` 直接失败：`OpCheckError ... found mismatched tensor metadata: Dtypes torch.float32 and torch.bfloat16 are not eq`。修正办法是在 eager 实现内显式 cast 到 `x.dtype`，反向再 cast 回参数 dtype。
2. **忘记 `register_fake`**：`torch.compile` / `torch.export` 需要 fake 实现推导元数据。缺失时本机真实报错为 `RuntimeError: There was no fake impl registered for <CustomOpDef(...)>. This is necessary for torch.compile/export/fx tracing to work.`，并且会直接阻断 sketch/export 路径。
3. **把「模型权重」当成「训练 checkpoint」**：只加载 `model.state_dict()` 会丢掉 AdamW 一阶/二阶矩与 scheduler 进度，自测里 `model_only_bitwise=False`；单独漏掉 `torch_rng_state` 也会因 Dropout mask 不同得到 `resume_without_torch_rng_bitwise_equal: False`。完整 payload 必须同时包含 optimizer、scheduler、torch RNG、loader generator 与进度字段。
4. **梯度累积写错清零位置或漏除累积步数**：在 microbatch 循环里调用 `opt.zero_grad()` 会把上一半梯度清空；不除 `accum_steps` 会把梯度放大 2 倍，等价于把学习率翻倍。若最后一个累积组不足 `accum_steps` 个 microbatch，还要按实际数量缩放或 `drop_last`。
5. **scheduler 的 step 单位与位置错位**：`StepLR` 本项目按 epoch 调用一次，所以 6 个 epoch 的 lr 是 `0.05, 0.05, 0.025, 0.025, 0.0125, 0.0125`；若在优化器 step 循环里每次调用，衰减速度会按 3 倍加速。`OneCycleLR` 等按 step 调度的 scheduler 则应在每个 `opt.step()` 后调用，不能混用单位（Ch 17）。
6. **把 `eval()`、`inference_mode()` 和「关闭梯度」混为一谈**：`model.eval()` 只切换 Dropout/BatchNorm 的 `training` 标志，`torch.is_grad_enabled()` 仍为 `True`；`inference_mode()` 才创建 inference 张量，且这类张量不能再参与 autograd 反向（Ch 28）。
7. **导出动态维度越界**：`Dim("batch", min=1, max=64)` 是导出的运行约束。用 batch=65 调用加载后的 `.pt2` 模块，本机真实报错为 `AssertionError: Guard failed: x.size()[0] <= 64`。部署侧必须把 batch 限制写进服务层，或在导出时放宽上界。

## 延伸挑战（guided）

- **GPU 训练与混合精度**：把模型和数据搬到 CUDA，CPU `autocast` 改为 `cuda` autocast；fp16 需配合 `GradScaler("cuda")`，checkpoint 增加 `torch.cuda.get_rng_state_all()`。本机无 GPU，未实测，标 `guided`（Ch 20、21）。
- **Triton 自定义算子**：把 `affine_relu` 的 eager 实现替换为 Triton kernel（通过 `torch.library.custom_op` 包裹），保留 fake 与 autograd 注册，跑 `opcheck` 与 `torch.compile` 对比。需要 CUDA + Triton，标 `guided`（Ch 23；内核细节转 Triton 源码课）。
- **ONNX / ExecuTorch 导出**：为自定义 op 提供分解或自定义 symbolic lowering，导出 ONNX 并在边缘 runtime 验证；本课基线只验证 `.pt2`，标 `guided`（Ch 27）。
- **C++/CUDA 扩展**：用 `TORCH_LIBRARY` + `torch.utils.cpp_extension` 实现同名 schema 并注册 CPU/CUDA kernel，对比 Python custom op 的 dispatch 开销（Ch 02、23）。
- **完整 DDP 训练循环**：在 CPU Gloo 两进程上加入 `DistributedSampler`、`no_sync` 梯度累积、rank 0 checkpoint 保存与全体恢复；本项目只实测了单步梯度等价，完整循环未实测，标 `guided`（Ch 24、26）。
- **FSDP2 / DTensor 与分片 checkpoint**：把 `MiniNet` 包成 FSDP2 或对参数做 DTensor 切分，验证 sharded state dict 的保存/加载（Ch 25、26）。

## 自我检核

合上代码，逐题用一句话回答并写最小复现：

1. 为什么 `affine_relu` 同时需要 `register_fake` 与 `register_autograd`？缺每个分别会在哪一步失败？
2. CPU bf16 autocast 下，为什么 `Linear` 输出是 bf16，而 loss 与参数梯度仍是 fp32？fake 实现如何避免 dtype 不匹配？
3. 两段 `(loss/2).backward()` 为什么等于一个全 batch 的梯度？把 `zero_grad` 放进 microbatch 循环会发生什么？
4. 一个能精确续跑的 checkpoint 至少需要哪些字段？分别缺失时训练轨迹如何分叉？
5. 为什么 `build(cfg, seed=999)` 重建对象后仍能逐位续跑？恢复顺序中哪一步必须在模型前向后？
6. `torch.compile` 与 `torch.export` 的职责边界是什么？导出的图为什么把自定义算子保留为单个节点？
7. 为什么导出图里仍会出现 `aten.dropout.default`？它的 `training=False` 如何影响推理可复现性？
8. DDP 中两个 rank 的 local loss 不同，为什么平均后的梯度与单进程全 batch 等价？`no_sync` 会改变哪一部分？

## 延伸阅读

以下 URL 已于 2026-12-22 用 `curl -L` 验证返回 200（PyTorch 2.16 文档路径）：

- **[torch.library — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/library.html)**
  - **读哪里**：`custom_op`、`register_fake`、`register_autograd`、`opcheck` 的 API 说明。
  - **能学到什么**：把 M2 的契约扩到多设备、可变参数与 schema 变体；核对 fake/autograd 的边界条件。
  - **前提**：Ch 02 的 dispatcher 与 Ch 23 的自定义算子章节。
- **[torch.compiler — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler.html)**
  - **读哪里**：Dynamo、AOTAutograd、Inductor 的分工，graph break 的原因，以及自定义 backend 接口。
  - **能学到什么**：为什么 `fullgraph=True` 能证明没有隐式回退；如何用自定义 backend 检查 Dynamo 捕获到的 FX 图。
  - **前提**：Ch 22；深入 Inductor 内部转 `compilers/inductor_deep_dive`。
- **[torch.export — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/export.html)**
  - **读哪里**：`ExportedProgram` 工作流、动态 shape 约束、分解与保存/加载。
  - **能学到什么**：把项目中的 `Dim("batch", 1, 64)` 扩展到多输入动态维度，理解 `.pt2` 的部署边界。
  - **前提**：Ch 27 与 M6 的实测输出。
- **[Reproducibility — PyTorch 2.16 Notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html)**
  - **读哪里**：随机种子、`torch.Generator`、`use_deterministic_algorithms`、DataLoader worker 种子。
  - **能学到什么**：解释 `bitwise=True` 的适用边界，以及多 worker DataLoader 需要额外处理哪些随机源。
  - **前提**：Ch 15 与 Ch 18。
- **[Automatic Mixed Precision — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/amp.html)**
  - **读哪里**：`autocast` 的 device/dtype 策略、CPU bf16 支持范围、`GradScaler` 的适用场景。
  - **能学到什么**：判断哪些算子会被 autocast 转换、为什么 bf16 通常不需要 loss scaling，而 fp16 需要。
  - **前提**：Ch 05、Ch 21 与 M3 的 dtype 实测。
- **[Distributed — PyTorch 2.16 documentation](https://docs.pytorch.org/docs/2.16/distributed.html)**
  - **读哪里**：`init_process_group`、Gloo/NCCL 后端、`DistributedDataParallel` 与 collectives。
  - **能学到什么**：把 M7 的单步梯度同步扩展为完整训练循环，理解 `no_sync`、桶与 all-reduce 的时机。
  - **前提**：Ch 24–26。
- **[Serialization — PyTorch 2.16 Notes](https://docs.pytorch.org/docs/2.16/notes/serialization.html)**
  - **读哪里**：`torch.save`/`torch.load` 的格式、`weights_only` 的行为与安全边界。
  - **能学到什么**：设计可跨版本迁移的 checkpoint 格式，避免加载不受信任的 pickle。
  - **前提**：Ch 14 与 M4 的 payload 设计。
- **[torch/library.py — PyTorch v2.16.0 source](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/library.py)**
  - **读哪里**：`custom_op` 装饰器、`register_fake`、`register_autograd` 与 `opcheck` 的实现入口。
  - **能学到什么**：从 Python API 追到 C++ dispatcher 注册路径，理解为什么 fake 实现是编译/导出的硬前提。
  - **前提**：Ch 23、Ch 30。

## 课程完成总结

走到这里，这门课的主线已经闭合：Tensor 的 storage/stride 语义决定了数据如何进入内存；Dispatcher 与 Autograd 引擎决定了算子如何分派、反向图如何构建与释放；`nn.Module`、DataLoader、优化器与 scheduler 组成了可续跑的训练状态；`torch.compile` 与 `torch.export` 划出了 JIT 优化与可交付图之间的边界；`inference_mode` 把推理张量的语义与训练张量分开。Final Project 用 131 个参数的小模型把这些机制放进同一个可执行系统，所有输出都来自本机 `torch 2.16.0+cpu` 实测。

下一步可以按兴趣三条路继续：想深入编译器后端，读 [`compilers/inductor_deep_dive`](../../compilers/inductor_deep_dive/README.md)；想深入 kernel 与 GPU，读 [`compilers/triton_source_deep_dive`](../../compilers/triton_source_deep_dive/README.md) 与 [`parallel/gpu_cuda`](../../parallel/gpu_cuda/README.md)；想回到课程目录继续复习，查看 [PyTorch 课程 README](./README.md) 与 [Ch 31 全链路回顾](./31-full-stack-recap.md)。

→ [返回课程首页 README](./README.md)
