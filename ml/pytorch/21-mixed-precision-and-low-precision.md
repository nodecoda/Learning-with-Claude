# Ch 21 — 混合精度与低精度数值

> **目标**：理解 fp32、bf16、fp16、fp8 的位宽与数值范围如何决定舍入、溢出和下溢；掌握 `torch.amp.autocast` 的算子级策略（哪些 op 降精度、哪些保持 fp32、哪些按输入透传），理解 master weights 与 GradScaler 各自解决什么问题；在 CPU 上实测 bf16 autocast，并分清哪些结论只对 CUDA fp16 成立。

> **环境**：Linux x86_64（Intel i7-7700，4 物理核 / 8 逻辑核，15 GiB RAM），Python 3.14.4，`torch 2.16.0+cpu`，无 GPU。本章 CPU 数值、CPU bf16 autocast、`GradScaler('cpu')` 与 `set_float32_matmul_precision` 的输出来自真实运行；**所有 CUDA fp16 autocast / `GradScaler('cuda')` 训练语义不断地标为 `guided`，未在本机 CUDA 上实测**。

## 为什么需要这个？

训练大模型时，显存和带宽往往先成为瓶颈：fp32 参数占 4 字节，bf16/fp16 只占 2 字节；梯度与 Adam 的两个状态张量（`exp_avg`、`exp_avg_sq`）也按比例缩小。同时 GPU 的低精度矩阵乘单元可以在相同时间内完成更多乘加。低精度训练的目标不是「所有数都用 16 位算」，而是**只在适合的算子上降精度，在数值敏感的地方保留 fp32**。

PyTorch 用两个机制分工：

- `torch.amp.autocast` 是**算子级**精度切换：进入上下文后，策略表里的算子会自动把输入 cast 到 bf16/fp16；另一些数值敏感算子以 fp32 计算；未注册的算子按输入 dtype 执行。
- `torch.amp.GradScaler` 是**梯度级**的溢出保护：主要服务 fp16。它把 loss 乘以缩放系数，反向后再除回去；若梯度出现 inf/NaN 就跳过本次参数更新并调低缩放系数。

两者生命周期不同：autocast 只影响 forward 中间 dtype（以及保存给 backward 的张量），**不修改参数与优化器状态**；GradScaler 只参与 backward 之后的 unscale/step/update。把「用了 AMP」理解成「模型变成一半精度」，会导致参数 dtype 混乱，或在 CPU 上期待 fp16 加速。

本章与 [Ch 05 类型提升与数值](./05-dtype-promotion-and-numerics.md) 的位级讨论衔接，并把 [Ch 17 训练循环](./17-training-loop-engineering.md) 中的 AMP 一行展开为运行时机制。

## 先建立直觉

浮点数由三组位控制行为：**符号位**、**指数位**（动态范围：最大/最小正规数）、**尾数位**（相对精度：`eps` 与相邻可表示数的间距）：

```
fp32       [1 符号] [ 8 指数] [23 尾数]    ~7 位十进制有效数字，范围 ~1e-38 到 ~3.4e38
tf32       [1 符号] [ 8 指数] [10 尾数]    CUDA 内部计算格式，不是存储 dtype
bf16       [1 符号] [ 8 指数] [ 7 尾数]    与 fp32 同动态范围，精度约 3 位十进制
fp16       [1 符号] [ 5 指数] [10 尾数]    尾数多于 bf16，但动态范围小得多
fp8 e4m3fn [1 符号] [ 4 指数] [ 3 尾数]    范围 ±448，没有 inf
fp8 e5m2   [1 符号] [ 5 指数] [ 2 尾数]    范围 ±57344，类似 IEEE 有 inf/NaN
```

```
bf16：指数位同 fp32                 fp16：尾数比 bf16 多，指数位只有 5 位
范围 ~1e-38 .. ~3.4e38               范围 ~6e-5(正规) .. 65504
精度 eps = 7.8e-3                    精度 eps = 9.8e-4
1.0 + 0.004 → 1.0078125              65504 * 2 → inf（静默）
1e-39 仍非零                          1e-39 → 0（下溢）
```

所以 **bf16 保范围、丢精度**：适合激活/梯度，细粒度参数更新应留在 fp32。**fp16 保精度、丢范围**：1.0 附近分辨率约为 bf16 的 8 倍，但最大值 65504、最小正规数约 6.1e-5，小梯度会下溢成 0、大梯度会溢出成 inf——这正是 GradScaler 存在的理由。

`autocast` 在「每个算子」这一层选择位宽。一次 forward 可以看成被策略表注解的流水线：

```
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    x (fp32) ─► Linear ─► ReLU ─► Linear ─► CrossEntropyLoss ─► loss (fp32)
                   │        │        │             │
              cast w,x→bf16 透传bf16 cast→bf16    fp32 策略，输出 fp32
             输出 bf16     输出bf16 输出 bf16    供 backward 使用
```

关键点：**参数 `weight` 本身一直是 fp32**；`Linear` 每次前向把权重 cast 到低精度参与计算（权重 cast 结果默认被缓存），输出是 bf16。离开 `autocast` 后，张量的 dtype 不会自动变回 fp32，需要显式 `.float()` 或由后续 fp32 策略算子处理。

## 数值边界：`torch.finfo`、舍入与溢出实测

以下代码与输出来自 `ml/pytorch/code/21_01_dtype_limits_and_rounding.py` 在本机的真实运行：

```python
import warnings
import torch
print("== torch.finfo ==")
for name in ("float64", "float32", "float16", "bfloat16", "float8_e4m3fn", "float8_e5m2"):
    info = torch.finfo(getattr(torch, name))
    print(f"{name:>16}: bits={info.bits:>2} eps={info.eps:<12.6g} max={info.max:<12.6g} tiny={info.tiny:<12.6g}")
print("== rounding near 1.0 ==")
for value in (1.0, 1.001, 1.0039, 1.004, 1.01, 1.015, 16777216.0):
    source = torch.tensor(value, dtype=torch.float32)
    print(f"{value:>12g} -> bf16={source.to(torch.bfloat16).float().item():<14.8g} fp16={source.to(torch.float16).float().item():<14.8g}")
a_bf16 = torch.tensor(1.0, dtype=torch.bfloat16); b_bf16 = torch.tensor(0.004, dtype=torch.bfloat16)
a_fp32 = torch.tensor(1.0, dtype=torch.float32); b_fp32 = torch.tensor(0.004, dtype=torch.float32)
print("bf16 1.0 + 0.004:", (a_bf16 + b_bf16).float().item())
print("fp32 1.0 + 0.004:", (a_fp32 + b_fp32).item())
print("== fp16 overflow and underflow ==")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    overflow = torch.tensor(65504.0, dtype=torch.float16) * 2
    print("fp16 65504 * 2:", overflow.item(), "warnings:", len(caught))
print("fp32 65504 * 2:", (torch.tensor(65504.0) * 2).item())
print("1e-39 cast:", "fp16=", torch.tensor(1e-39, dtype=torch.float16).item(), "bf16=", torch.tensor(1e-39, dtype=torch.bfloat16).item())
```

真实输出：

```text
== torch.finfo ==
         float64: bits=64 eps=2.22045e-16  max=1.79769e+308 tiny=2.22507e-308
         float32: bits=32 eps=1.19209e-07  max=3.40282e+38  tiny=1.17549e-38 
         float16: bits=16 eps=0.000976562  max=65504        tiny=6.10352e-05 
        bfloat16: bits=16 eps=0.0078125    max=3.38953e+38  tiny=1.17549e-38 
   float8_e4m3fn: bits= 8 eps=0.125        max=448          tiny=0.015625    
     float8_e5m2: bits= 8 eps=0.25         max=57344        tiny=6.10352e-05 
== rounding near 1.0 ==
           1 -> bf16=1              fp16=1             
       1.001 -> bf16=1              fp16=1.0009766     
      1.0039 -> bf16=1              fp16=1.0039062     
       1.004 -> bf16=1.0078125      fp16=1.0039062     
        1.01 -> bf16=1.0078125      fp16=1.0097656     
       1.015 -> bf16=1.015625       fp16=1.0146484     
 1.67772e+07 -> bf16=16777216       fp16=inf           
bf16 1.0 + 0.004: 1.0078125
fp32 1.0 + 0.004: 1.003999948501587
== fp16 overflow and underflow ==
fp16 65504 * 2: inf warnings: 0
fp32 65504 * 2: 131008.0
1e-39 cast: fp16= 0.0 bf16= 1.0101904577379033e-39
```

读法：

- `eps` 是 1.0 附近相邻可表示数的间距：bf16 的 `0.0078125 = 2^-7`，fp16 的 `0.000976562 = 2^-10`，fp8 e4m3fn 的 `0.125 = 2^-3`。`max`/`tiny` 由指数位决定：fp16 只有 5 位指数，范围远小于与 fp32 同指数范围的 bf16。
- **舍入步长**：`1.001`、`1.0039` 都落到 bf16 的 `1.0`；参数更新若只有 `1e-3` 量级，在 bf16 里会被吞掉。fp16 能区分 `1.0009766` 与 `1.0039062`，仍不如 fp32 的 `1.19e-7`。
- **溢出静默**：`16777216.0`（`2^24`）与 `65504 * 2` 在 fp16 中都是 `inf`，且 `warnings: 0`。`1e-39` 在 fp16 中下溢为 `0.0`，在 bf16 中保留为 `1.01e-39`（共享 fp32 的指数范围）。

这解释了两条实践规则：

- fp16 训练必须处理梯度下溢（`< 6e-8` 变 0）与溢出（`> 65504` 变 `inf`，无 warning）；GradScaler 通过动态缩放检测 inf/NaN 并跳过更新。
- bf16 没有范围问题，但有尾数精度问题：所以参数与优化器状态留在 fp32，前向/反向用 bf16。

## FP8 在 2.16 CPU 上的真实边界

PyTorch 2.16 提供 `torch.float8_e4m3fn` 与 `torch.float8_e5m2`（`fn` 表示 e4m3 没有 inf；e5m2 类似 IEEE 有 inf/NaN）。它们主要用于支持 FP8 的加速器与训练/量化配方。CPU 侧能做什么，`21_01` 实测如下：

```python
import warnings
import torch
values = torch.tensor([0.0, 0.5, 1.0, 2.0, 448.0], dtype=torch.float32)
for name in ("float8_e4m3fn", "float8_e5m2"):
    dtype = getattr(torch, name)
    quantized = values.to(dtype)
    print(name, "cast round-trip:", quantized.float().tolist())
    for op_name, fn in (("add", lambda q=quantized: q + q), ("matmul", lambda q=quantized: q @ q)):
        try:
            fn()
        except Exception as exc:  # 记录真实 CPU 缺失实现
            print(f"{name} {op_name}: {type(exc).__name__}: {str(exc).splitlines()[0]}")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    with torch.autocast(device_type="cpu", dtype=torch.float8_e4m3fn):
        enabled = torch.is_autocast_enabled("cpu")
        out = values[:4].reshape(2, 2) @ values[:4].reshape(2, 2)
    first_warning = str(caught[0].message).splitlines()[0] if caught else "none"
    print("autocast_enabled=", enabled, "out_dtype=", out.dtype, "warnings=", len(caught), "first_warning=", first_warning)
```

真实输出：

```text
float8_e4m3fn cast round-trip: [0.0, 0.5, 1.0, 2.0, 448.0]
float8_e4m3fn add: NotImplementedError: "add_stub" not implemented for 'Float8_e4m3fn'
float8_e4m3fn matmul: NotImplementedError: "dot" not implemented for 'Float8_e4m3fn'
float8_e5m2 cast round-trip: [0.0, 0.5, 1.0, 2.0, 448.0]
float8_e5m2 add: NotImplementedError: "add_stub" not implemented for 'Float8_e5m2'
float8_e5m2 matmul: NotImplementedError: "dot" not implemented for 'Float8_e5m2'
autocast_enabled= False out_dtype= torch.float32 warnings= 1 first_warning= In CPU autocast, but the target dtype is not supported. Disabling autocast.
```

结论分两层：

- **本机实测**：CPU 上 FP8 只支持 cast（存成 8 位再转回 float 可用）；`add`/`matmul` 没有 CPU 实现，抛 `NotImplementedError`（`add_stub` / `dot`）。`torch/amp/autocast_mode.py` 的 CPU `device_supported_dtypes` 是 `[torch.bfloat16, torch.float16]`，传入 FP8 会 warning 并关闭 autocast，实际计算仍留在 fp32。
- **未在本机实测**：CUDA 上的 FP8 矩阵乘、FP8 训练配方与 `torch._scaled_mm` 等需要支持 FP8 的 GPU 与对应 wheel；不同 CUDA 版本/架构的支持细节以 2.16 文档与具体算子页面为准，本章不给出这些路径的性能或精度数字。

## CPU bf16 autocast 实测

`torch.amp.autocast` 在 2.16 的签名（本机 `inspect.signature` 实测）是 `(device_type, dtype=None, enabled=True, cache_enabled=None)`。CPU 默认 `dtype` 为 `torch.bfloat16`（本机 `torch.amp.autocast("cpu").fast_dtype` 实测），CUDA 默认 `torch.float16`（官方文档口径，未在本机实测）。CPU 也支持 `dtype=torch.float16` 的 autocast，但本机 CPU 没有 GPU 类矩阵加速单元，是否能变快取决于指令集与后端；不要把 GPU 上 fp16 更快的经验搬到 CPU。

`ml/pytorch/code/21_02_cpu_autocast_and_scaler.py` 的前向、loss、反向实测：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
def make_model():
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
torch.manual_seed(0)
x = torch.randn(8, 16)
target = torch.randint(0, 4, (8,))
model = make_model()
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    hidden1 = model[0](x)
    logits = model[2](model[1](hidden1))
    loss = F.cross_entropy(logits, target)
    probs = torch.softmax(logits, dim=-1)
    total = logits.sum()
print("dtypes:", "hidden1=", hidden1.dtype, "logits=", logits.dtype, "loss=", loss.dtype, "softmax=", probs.dtype, "sum=", total.dtype)
print("outside autocast:", torch.is_autocast_enabled("cpu"))
loss.backward()
print("after backward:", "weight=", model[0].weight.dtype, "grad=", model[0].weight.grad.dtype)
```

真实输出：

```text
dtypes: hidden1= torch.bfloat16 logits= torch.bfloat16 loss= torch.float32 softmax= torch.bfloat16 sum= torch.bfloat16
outside autocast: False
after backward: weight= torch.float32 grad= torch.float32
```

逐项解释：

- `hidden1`、`logits` 是 `bfloat16`：`nn.Linear` 对应 `aten::linear`/`aten::addmm`，在 CPU autocast 的 `lower_precision_fp` 列表里（`aten/src/ATen/autocast_mode.cpp` 的 `KERNEL_CPU(linear, lower_precision_fp)`、`KERNEL_CPU(addmm, lower_precision_fp)`），算子内部把输入与权重 cast 到 bf16，输出也是 bf16。`ReLU` 不在低精度/强制 fp32 列表，按输入 dtype 透传。
- `loss` 是 `float32`：`KERNEL_CPU(cross_entropy_loss, fp32)` 在策略表中，归约与对数计算按 fp32 执行，避免在 bf16 中累计误差。
- `softmax`、`sum` 是 `bfloat16`：它们没有在 CPU 的 `fp32` 列表里，按输入 bf16 执行；长归约或大规模求和时低精度累加会放大误差。
- `after backward`：权重与梯度都是 fp32。autocast 不修改 `Parameter`；反向由保存的中间张量决定 dtype，参数梯度回写为参数 dtype。`loss.backward()` 放在 autocast 外也能正确执行。

同一组权重与输入下，fp32 与 bf16 autocast 的 logits 差异，以及嵌套 autocast / CPU fp16 实测：

```python
import warnings
import torch
import torch.nn as nn
torch.manual_seed(0)
x = torch.randn(8, 16)
target = torch.randint(0, 4, (8,))  # 与 21_02 相同的 RNG 顺序，使初始化权重一致
model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).eval()
state = {k: v.detach().clone() for k, v in model.state_dict().items()}
model_bf16 = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).eval()
model_bf16.load_state_dict(state)
with torch.no_grad():
    logits_fp32 = model(x)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits_bf16 = model_bf16(x)
    diff = (logits_fp32 - logits_bf16.float()).abs()
print("logits max_abs_diff=", round(diff.max().item(), 8), "mean_abs_diff=", round(diff.mean().item(), 8))
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    outer = model(x)
    with torch.autocast(device_type="cpu", enabled=False):
        inner = model(x)
    back = model(x)
print("nested dtypes:", outer.dtype, inner.dtype, back.dtype)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        fp16_out = model(x)
    print("cpu fp16 autocast dtype:", fp16_out.dtype, "warnings:", len(caught))
```

真实输出：

```text
logits max_abs_diff= 0.00250882 mean_abs_diff= 0.000758
nested dtypes: torch.bfloat16 torch.float32 torch.bfloat16
cpu fp16 autocast dtype: torch.float16 warnings: 0
```

差异量级（约 `2.5e-3`）与 bf16 在 1.0 附近的步长 `7.8e-3` 相符：权重和激活被舍入到 bf16 后，单次线性层累积了约 `1e-3` 的偏差。这也是把参数更新与损失归约留在 fp32 的原因。嵌套 `enabled=False` 可让局部模块强制回到 fp32；CPU fp16 autocast 没有 warning，能输出 fp16，但这只说明接口支持，不说明能加速。

## master weights 与优化器状态

「master weights」指保留一份 fp32 参数作为主副本，前向/反向在低精度副本上进行，参数更新与优化器状态在 fp32。在 PyTorch autocast 模式下这一步自动成立：`Parameter.data` 始终是 fp32，`optimizer.state_dict()` 中的动量与二阶矩也是 fp32。`21_02` 中 Adam 跑一步 bf16 autocast 后的实测：

```text
param_dtype= torch.float32 exp_avg_dtype= torch.float32 exp_avg_sq_dtype= torch.float32 step_dtype= torch.float32
```

对比另一种做法：手动 `model.to(torch.bfloat16)` 会把参数本身变成 bf16，优化器状态也随之变成 bf16，参数更新直接在 bf16 上做。那是「纯 bf16 训练」而非 autocast 混合精度：显存更省，但 `1e-3` 量级的小更新会被 bf16 的 `7.8e-3` 步长吞掉，收敛行为不同。两种方式不要混用，也不要在 autocast 区域内对模型或输入调用 `.half()`/`.bfloat16()`。

## GradScaler：为什么 fp16 需要、bf16 通常不需要

`torch.amp.GradScaler` 在 2.16 的签名（本机 `inspect.signature` 实测）是 `(device=None, init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000, enabled=True)`。流程如下：

```
loss ─┬─ scaler.scale(loss)   乘 S（默认 65536），梯度同步放大，避免 fp16 下溢到 0
      ├─ backward()
      ├─ unscale_(optimizer)  除回 S，同时记录 inf/NaN
      ├─ step(optimizer)      发现 inf/NaN 则跳过本次参数更新
      └─ update()             连续 N 步正常 → S *= 2；遇到 inf/NaN → S *= 0.5
```

bf16 的指数范围与 fp32 相同（`max=3.39e38`、`tiny=1.18e-38`），梯度下溢风险小；给 loss 乘除一个系数对 bf16 没有收益，反而增加检查开销。fp16 的 `tiny=6.1e-5`（次正规数下界约 `6e-8`），很多梯度会变 0，而 `max=65504` 又让大梯度变 `inf`；动态缩放把梯度乘大以保住小梯度，并控制溢出概率。

### CPU 上 `GradScaler('cpu')` 的真实行为

`GradScaler('cpu')` 在 CPU 上可用（`enabled=True`）。`21_02` 的正常路径与溢出跳过路径实测：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(1)
x_small = torch.randn(3, 4); y_small = torch.randn(3, 1)
probe = nn.Linear(4, 1)
reference_model = nn.Linear(4, 1); scaled_model = nn.Linear(4, 1)
reference_model.load_state_dict(probe.state_dict()); scaled_model.load_state_dict(probe.state_dict())
ref_opt = torch.optim.SGD(reference_model.parameters(), lr=0.1)
ref_opt.zero_grad()
F.mse_loss(reference_model(x_small), y_small).backward()
ref_grad = reference_model.weight.grad.detach().clone()
ref_opt.step()
scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=2)
scaled_opt = torch.optim.SGD(scaled_model.parameters(), lr=0.1)
scaled_opt.zero_grad()
scaled_loss = F.mse_loss(scaled_model(x_small), y_small)
scaler.scale(scaled_loss).backward()
print("enabled=", scaler.is_enabled(), "scale=", scaler.get_scale(), "grad_is_1024x=", torch.equal(scaled_model.weight.grad, ref_grad * 1024.0))
scaler.step(scaled_opt)
print("weights_match_reference=", torch.allclose(scaled_model.weight, reference_model.weight, rtol=0.0, atol=1e-8), "state_after_step=", scaler.state_dict())
scaler.update()
print("state_after_update=", scaler.state_dict())
over_model = nn.Linear(1, 1, bias=False)
with torch.no_grad():
    over_model.weight.fill_(1.0)
over_opt = torch.optim.SGD(over_model.parameters(), lr=0.1)
over_scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=1)
before = over_model.weight.detach().clone()
over_loss = F.mse_loss(over_model(torch.ones(1, 1)), torch.tensor([[1e38]]))
over_scaler.scale(over_loss).backward()
over_scaler.step(over_opt)
over_scaler.update()
print("loss_finite=", torch.isfinite(over_loss).item(), "grad_finite=", torch.isfinite(over_model.weight.grad).item(), "weight_unchanged=", torch.equal(before, over_model.weight.detach()), "scale_after_update=", over_scaler.get_scale())
```

真实输出：

```text
enabled= True scale= 1024.0 grad_is_1024x= True
weights_match_reference= True state_after_step= {'scale': 1024.0, 'growth_factor': 2.0, 'backoff_factor': 0.5, 'growth_interval': 2, '_growth_tracker': 0}
state_after_update= {'scale': 1024.0, 'growth_factor': 2.0, 'backoff_factor': 0.5, 'growth_interval': 2, '_growth_tracker': 1}
loss_finite= False grad_finite= False weight_unchanged= True scale_after_update= 512.0
```

- `grad_is_1024x=True`：`scale(loss)` 后反向得到参考梯度的 1024 倍；`step()` 在更新前 unscale，因此 `weights_match_reference=True`，与不缩放的 SGD 一步一致。
- `state_after_step` 中 `_growth_tracker=0`，`update()` 后为 `1`；`growth_interval=2` 表示连续两次未跳过 step 后 scale 才乘 `growth_factor=2.0`。
- 溢出用例里 `1e38` 的目标让 loss 与梯度非有限（`loss_finite=False`、`grad_finite=False`）；`step()` 检测到 `inf` 后跳过更新（`weight_unchanged=True`），`update()` 把 scale 乘 `backoff_factor=0.5`，从 1024 降到 512。

两个边界（同样在 `21_02` 实测）：在 CPU-only wheel 上构造 `torch.amp.GradScaler("cuda")` 会发 warning 并自动禁用（`cuda scaler enabled= False warnings= 1 first_warning= torch.cuda.amp.GradScaler is enabled, but CUDA is not available.  Disabling.`）；未调用 `scale()` 就 `update()` 会抛 `AssertionError: Attempted update but _scale is None. ...`。检查 `is_enabled()`，并确保缩放调用先于 `update()`。

### CUDA fp16 + GradScaler（guided）

下面摘自 `ml/pytorch/code/21_03_cuda_amp_guided.py`。**guided：本段未在本机实测，为官方文档与源码描述的 CUDA fp16 AMP 流程；需要 CUDA wheel 与 NVIDIA GPU**：

```python
# guided：需要在有 CUDA 的机器上运行；本机未实测
import torch
import torch.nn as nn
import torch.nn.functional as F
def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA 不可用：guided CUDA AMP 演示分支跳过（本机未实测）。")
        return
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda")
    for step in range(3):
        x = torch.randn(8, 16, device=device)
        target = torch.randint(0, 4, (8,), device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(x)
            loss = F.cross_entropy(logits, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        print(f"step={step} loss={loss.item():.4f} scale={scaler.get_scale()}")
if __name__ == "__main__":
    main()
```

本机运行该脚本只走 guard 分支，真实输出是：

```text
CUDA 不可用：guided CUDA AMP 演示分支跳过（本机未实测）。
```

三个顺序点（依据 `torch/amp/grad_scaler.py` 与官方 AMP examples）：

1. `scaler.scale(loss).backward()`：把缩放乘进 loss，反向传播的梯度同步放大。
2. `scaler.unscale_(optimizer)` 必须在 `clip_grad_norm_` 之前：裁剪要针对真实梯度范数；对放大后的梯度用 `max_norm=1.0`，等价于把原始梯度裁到 `1.0 / scale`，会几乎全裁成 0。
3. `scaler.step(optimizer)` 之后再 `scaler.update()`：`step` 检查 inf/NaN 决定是否执行 `optimizer.step()`，`update` 根据是否被跳过来调整 scale；顺序颠倒会用错状态。

## `set_float32_matmul_precision`：CUDA TF32 开关，不是 CPU 降精度开关

2.16 官方文档对该函数的定义：

| 取值 | 内部计算 | 输出 dtype |
|---|---|---|
| `highest`（默认） | fp32（23 位显式尾数） | float32 |
| `high` | TF32（10 位显式尾数）或两个 bf16 之和的算法（约 16 位精度），取决于可用实现 | float32 |
| `medium` | bf16（7 位显式尾数），取决于可用实现 | float32 |

文档明确标注：**该 flag 当前只影响 CUDA**，不改变输出 dtype，也不改变卷积精度（卷积由 `torch.backends.cudnn.allow_tf32` 等控制）。本机 CPU 实测三种取值对 512×512 float32 矩阵乘完全没有差异：

```python
import warnings
import torch
torch.manual_seed(0)
a = torch.randn(512, 512); b = torch.randn(512, 512)
reference = (a.double() @ b.double()).float()
for mode in ("highest", "high", "medium"):
    torch.set_float32_matmul_precision(mode)
    diff = (a @ b - reference).abs()
    print(f"{mode:>7}: max_abs_diff={diff.max().item():.9g} mean_abs_diff={diff.mean().item():.9g}")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    torch.set_float32_matmul_precision("invalid")
    print("invalid mode:", torch.get_float32_matmul_precision(), "warning:", str(caught[0].message) if caught else "no warning")
torch.set_float32_matmul_precision("highest")
```

真实输出：

```text
highest: max_abs_diff=3.81469727e-05 mean_abs_diff=4.08698224e-06
   high: max_abs_diff=3.81469727e-05 mean_abs_diff=4.08698224e-06
 medium: max_abs_diff=3.81469727e-05 mean_abs_diff=4.08698224e-06
invalid mode: medium warning: invalid is not one of 'highest', 'high', or 'medium'; the currentsetFloat32MatmulPrecision call has no effect. (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/Context.cpp:531.)
```

两个结论：CPU 上 `high`/`medium` 不会开启 TF32/bf16（无 CUDA 后端）；非法值不抛异常，发 warning 并保持当前设置（此前是 `medium`，所以打印 `invalid mode: medium`）。脚本最后恢复 `highest`。CPU 上要低精度矩阵乘，应直接使用 bf16 张量或 CPU autocast，而不是依赖这个 flag。

## 对比与取舍

| 方案 | 参数/优化器状态 | 前向计算 | 需要的保护 | 适用与限制 |
|---|---|---|---|---|
| 纯 fp32 | fp32 | fp32 | 无 | 基准与数值敏感任务；显存/带宽成本最高 |
| CPU bf16 autocast | fp32 | 策略表算子 bf16，loss fp32 | 通常不需要 GradScaler | 本机实测可用；保留 fp32 更新；是否变快取决于指令集与算子 |
| CUDA fp16 autocast | fp32 | 策略表算子 fp16，loss 等 fp32 | `GradScaler('cuda')` + unscale 后裁剪 | 需要支持 fp16 的 GPU；动态范围小，需防下溢/溢出（guided） |
| CUDA bf16 autocast | fp32 | 策略表算子 bf16 | 通常不需要 scaler | 支持 bf16 的 GPU 上常用；范围大、精度低于 fp16（guided） |
| 纯 bf16 模型（`model.to(bfloat16)`） | bf16 | bf16 | 视任务而定 | 省显存；小更新易被舍入，优化器状态也变 bf16，与 autocast 不同 |
| FP8（加速器） | 视配方（常配 fp32 master） | FP8 存储/矩阵乘 | 视缩放/配方 | CPU 仅 cast，算术与 autocast 不支持（本章实测）；CUDA 路径不在本章范围（guided） |

## 踩雷集锦

1. **错误直觉：CPU 上转 fp16 或开 fp16 autocast 会加速。** 本机 `autocast("cpu", dtype=torch.float16)` 能跑并输出 fp16，但 CPU 上没有 GPU 类矩阵单元；是否更快取决于指令集与后端。正确认识：CPU 上优先 bf16 autocast，并实测；不要照搬 GPU 经验。
2. **错误直觉：用了 autocast，参数就变成 bf16/fp16。** 本机实测参数、梯度、Adam 的 `exp_avg`/`exp_avg_sq`/`step` 全是 fp32。正确认识：autocast 只改算子执行与中间张量 dtype；参数是 fp32 master weights。要纯低精度模型需显式 `model.to(dtype)`。
3. **错误直觉：bf16 训练也要配 GradScaler。** bf16 与 fp32 共享指数范围，梯度下溢风险小；缩放与 inf 检查没有收益。正确认识：GradScaler 主要服务 fp16。CPU-only 下 `GradScaler('cuda')` 会自动禁用并 warning，要检查 `is_enabled()`。
4. **错误直觉：低精度下 loss 怎么累加都行。** 长序列的 `sum`/`mean` 在 bf16 中会因每次加法舍入而积累误差；CPU autocast 把 `cross_entropy_loss`/`mse_loss` 留在 fp32，但 `softmax`/`sum` 仍是 bf16。正确认识：loss 与统计累加器留 fp32，检查哪些归约不在 fp32 列表。
5. **错误直觉：autocast 只包 forward，loss/backward 怎么写都一样。** backward 由保存张量决定 dtype；但 loss 或关键数值步骤若在 autocast 外，会按当前输入 dtype 执行，可能产生意外的 bf16 归约。正确认识：把 forward 与 loss 计算一起放进 `autocast`；局部 fp32 用嵌套 `enabled=False`，并验证 dtype。
6. **错误直觉：`set_float32_matmul_precision("high")` 在 CPU 上也会用 TF32/bf16。** 文档明确只影响 CUDA；本机 CPU 三种模式误差完全相同。正确认识：CPU 降精度用 bf16 或 autocast；TF32 是 CUDA 概念，且不改变输出 dtype。
7. **错误直觉：FP8 dtype 存在就能在 CPU 上算。** 本机实测 FP8 只支持 cast，`add`/`matmul` 抛 `NotImplementedError`，CPU autocast 传入 FP8 会 warning 并禁用。正确认识：确认后端支持前，把 FP8 当作存储/cast 格式。
8. **错误直觉：fp16 溢出会报错或 warning。** 本机 `65504 * 2` 直接得到 `inf`，`warnings=0`。正确认识：用 GradScaler 防梯度溢出，监控 `torch.isfinite`，出现 `NaN` 时追查第一次非有限值。

## 进阶：再往深一层

- **读 autocast 策略表**：`aten/src/ATen/autocast_mode.cpp` 的 `TORCH_LIBRARY_IMPL(aten, AutocastCPU, m)` 由 `KERNEL_CPU(op, lower_precision_fp)`、`KERNEL_CPU(op, fp32)`、`KERNEL_CPU(op, promote)` 三类组成；某个 op 输出什么 dtype，最可靠的依据是这张表。
- **权重 cast 缓存**：`AutocastCPU` 的 `cached_cast` 缓存 fp32 权重到低精度的转换结果（受 `cache_enabled` 控制；本机 `autocast("cpu", dtype=torch.bfloat16, cache_enabled=False)` 可关闭）。权重频繁变化或显存紧张时，缓存策略的影响要结合场景评估。
- **CPU bf16 与 CUDA bf16 不是同一个数值实验**：目标 dtype 相同但后端内核不同，CPU 上的误差量级不能当作 GPU 一致性保证；跨设备对比需分别固定 shape、dtype 与线程。
- **与编译/分布式的衔接**：autocast 在 `torch.compile` 下的捕获见 [Ch 22](./22-torch-compile-boundary.md)；DDP 下 GradScaler 的 inf 检查需要跨 rank 一致，见 [Ch 24](./24-ddp.md)；这些不在本章实测范围。
- **缩放状态要进 checkpoint**：保存 `scaler.state_dict()`，否则 resume 后 scale 与 `_growth_tracker` 从头开始，可能触发不必要的溢出跳步。

## 动手练习

1. 运行 `ml/pytorch/code/21_01_dtype_limits_and_rounding.py`，自选 5 个接近 1.0 的数，先预测 bf16/fp16 结果再对照脚本输出；解释 `1.004` 在 bf16 中为何得到 `1.0078125`。
2. 把 `21_02` 的 `dtype=torch.bfloat16` 改为 `torch.float16`，跑一次 forward/loss/backward，记录各输出 dtype 与 logits 数值，再与 bf16 版本对比；说明 CPU 上为何更常用 bf16。
3. 给 `21_02` 的模型加一个 4096 长度的 `x.sum()`，在 fp32 与 bf16 下分别计算并与 float64 参考比较，再尝试 `sum(dtype=torch.float32)` 的写法。
4. 写一个 `GradScaler` 循环：固定 `init_scale=1024.0, growth_interval=2`，连续跑 4 步正常更新并打印 scale 与 `_growth_tracker`；再人为让第 5 步 loss 溢出，确认 step 被跳过、scale 减半，与 `21_02` 对照。
5. 阅读 `aten/src/ATen/autocast_mode.cpp` 的 CPU 段，列出至少 5 个 `lower_precision_fp` 算子与 5 个 `fp32` 算子；用 `21_02` 的方式验证其中一个 `fp32` 算子（如 `F.cross_entropy`）的输出 dtype。

## 本章重点整理

- fp32/bf16/fp16/FP8 的关键差别在指数位（范围）与尾数位（精度）：bf16 范围同 fp32、精度低；fp16 精度较高、范围窄；FP8 更窄。`torch.finfo` 可查 `bits`/`eps`/`max`/`tiny`。
- 本机实测：`1.0 + 0.004` 在 bf16 中为 `1.0078125`；fp16 `65504 * 2` 为 `inf` 且无 warning；`1e-39` 在 fp16 下溢为 0、bf16 保留。
- CPU 上 FP8 只有 cast，不支持算术与 autocast；CPU autocast 支持 bf16（默认）与 fp16。
- `torch.amp.autocast` 是算子策略表：低精度列表执行 bf16/fp16，fp32 列表（如 CPU `cross_entropy_loss`、`mse_loss`）保持 fp32，其余按输入 dtype 透传；参数与优化器状态保持 fp32。
- GradScaler 为 fp16 服务：scale→backward→unscale_→（裁剪）→step→update；bf16 一般不需要；CPU-only 下 `GradScaler('cuda')` 自动禁用并 warning。
- `set_float32_matmul_precision` 在 2.16 只影响 CUDA；CPU 上 high/medium 与 highest 结果相同，且它不改变输出 dtype、不控制卷积。
- 本章 CUDA fp16 与 `GradScaler('cuda')` 流程为 guided；CPU 数值与 CPU bf16 autocast 均为本机真实输出。

## 自我检核

- [ ] 不看表，能说出 bf16 与 fp16 各牺牲了什么、换来了什么，并解释为什么 bf16 通常不需要 GradScaler？
- [ ] 为什么 `1.0 + 0.004` 在 bf16 中得到 `1.0078125`？fp32 与 bf16 的 `eps` 相差多少倍？
- [ ] CPU bf16 autocast 中，为什么 `logits` 是 bf16 而 `loss`、参数与 Adam 状态是 fp32？决策发生在哪一层？
- [ ] GradScaler 的 `unscale_` 为什么必须放在 `clip_grad_norm_` 之前？`step` 与 `update` 各做什么？
- [ ] 为什么 `set_float32_matmul_precision("medium")` 在 CPU 上测不出差异？它真正生效的范围是什么？
- [ ] 本机 FP8 的 `add`/`matmul` 会报什么？autocast 传入 `float8_e4m3fn` 时发生什么？

## 延伸阅读

- **[Mixed Precision Training — Micikevicius et al., 2017 (arXiv:1710.03740)](https://arxiv.org/abs/1710.03740)**
  - **读哪里**：第 2–3 节（fp16 与 master weights）、第 4 节（loss scaling）。
  - **学什么 / 关联**：GradScaler 与 fp32 master copy 的原始问题定义，对应本章「master weights」与「为什么 fp16 需要缩放」。
- **[FP8 Formats for Deep Learning — Micikevicius et al., 2022 (arXiv:2209.05433)](https://arxiv.org/abs/2209.05433)**
  - **读哪里**（前置：本章 `torch.finfo` 表与 FP8 CPU 边界）：E4M3/E5M2 格式定义、动态范围与精度取舍、缩放因子的作用。
  - **学什么 / 关联**：解释为何有两种 FP8 格式、为何 FP8 训练常需 per-tensor/per-channel scaling；本章 CPU 只测到存储与 cast 层。
- **[Automatic Mixed Precision examples — PyTorch 2.16 Notes](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html)**
  - **读哪里**：*Autocasting*、*Gradient scaling*、*Gradient accumulation*、*Working with multiple models/optimizers*。
  - **学什么 / 关联**：官方 GradScaler 与 autocast 的标准顺序，把本章 `21_03` 的 guided 流程扩展到真实训练循环。
- **[Automatic Mixed Precision — PyTorch 2.16 文档](https://docs.pytorch.org/docs/2.16/amp.html)**
  - **读哪里**：`torch.autocast` 与 `torch.amp.GradScaler` 的 API 说明、autocast op reference（CPU 与 CUDA 策略表）。
  - **学什么 / 关联**：本章只展开 CPU 策略表的代表算子；完整算子列表与 CUDA 默认 dtype 以该页为准。
- **[`aten/src/ATen/autocast_mode.cpp` — PyTorch v2.16.0 源码](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/autocast_mode.cpp)**
  - **读哪里**（前置：Ch 02 的 dispatcher 与 dispatch key）：`TORCH_LIBRARY_IMPL(aten, AutocastCPU, m)` 段、`cached_cast` 与 CUDA 的 `KERNEL_CUDA` 注册段。
  - **学什么 / 关联**：把「算子白名单」落到源码：`lower_precision_fp`、`fp32`、`promote` 如何决定执行 dtype。
- **[`torch/amp/grad_scaler.py` — PyTorch v2.16.0 源码](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/amp/grad_scaler.py)**
  - **读哪里**：`scale`、`unscale_`、`step`、`update`、`_lazy_init_scale_growth_tracker` 与状态字典。
  - **学什么 / 关联**：本章 `GradScaler('cpu')` 实测状态（`_growth_tracker`、scale、overflow skip）与 `update()` 早于 `scale()` 的 `AssertionError` 的源码依据。

[Ch 20](./20-cuda-runtime-semantics.md) 的 CUDA 异步运行时与本章的精度策略合起来，覆盖了一个训练步骤里「算得对」与「算得快」各自依赖什么。下一步进入 `torch.compile`：当 Python 代码被捕获成图时，autocast、动态控制流与图断裂如何与编译边界交互。

→ [Ch 22 torch.compile 边界：Dynamo、graph break 与 backend 接口](./22-torch-compile-boundary.md)
