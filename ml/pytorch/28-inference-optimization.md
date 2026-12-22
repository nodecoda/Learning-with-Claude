# Ch 28 — 推理优化：inference_mode、量化与 KV cache

> **目标**：分清推理时的几组独立开关——autograd 记录（`no_grad` vs `inference_mode`）、模块模式（`train`/`eval`）、权重精度（动态量化）与自回归状态（KV cache）；能实测它们的收益与代价，并知道哪些结论必须靠自己的 benchmark 和精度评估得出。

> **环境**：Python 3.14.4 + `torch 2.16.0+cpu`（CPU-only wheel），Linux x86_64，4 物理核 / 8 逻辑核、无 GPU，默认 4 线程；`torch.ao.quantization` 在本版本已发出弃用警告，`torchao` 未安装。

## 为什么需要这个？

训练和推理对运行时提出的要求不同。训练要建反向图、保存中间激活、记录版本计数；推理只算前向，但会反复调用很多次，于是瓶颈从"能不能算"变成"每次调用多做多少无用工作、权重占多少内存、自回归生成为什么越来越慢"。

最常见的误区是把"优化推理"当成一个开关：调用了 `model.eval()` 就以为不再建图；用了 `torch.no_grad()` 就以为和 `inference_mode` 等价；做了 dynamic quantization 就以为一定更快。这三件事分别作用于模块行为、autograd 记录与权重表示，彼此不替代。它们的效果必须分开验证：是否影响正确性、是否减少内存、是否真的降低延迟，以及目标硬件是否支持对应的 kernel。

## 先建立直觉

把一次推理调用想成四层可独立调节的阀门：

```text
输入张量 (batch, seq, ...)
   │
   ├─ [模块模式] train() / eval()     ── Dropout、BatchNorm 用哪套行为
   ├─ [autograd 模式] no_grad / inference_mode
   │      决定是否记录 grad_fn、saved tensors、版本计数
   ├─ [权重表示] float32 / qint8 ...   矩阵乘走哪种 kernel、占多少内存
   └─ [状态] KV cache / 批处理缓冲      自回归 decode 是否重算历史
   ↓
输出张量
```

四层里，`eval()` 只管模块的前向行为（例如 Dropout 停用、BatchNorm 用 running stats），**不会**关闭梯度记录；`no_grad()` / `inference_mode()` 管 autograd 记录，**不会**把 Dropout 切到 eval；量化换的是权重与算子的表示；KV cache 只适用于有因果注意力的自回归生成。真正高效的推理通常要同时配好这四层，而不是只改其中一个。

另一个直觉：推理优化不是"越快越好"的单目标。量化模型能缩小体积，但输出有误差；动态量化把激活量化放在运行时，精度损失通常较小，却增加每次调用的量化/反量化开销；`torch.compile` 能优化稳态，但首次调用有编译开销，小模型可能反而变慢。本章会把这些取舍逐项实测出来。

## inference_mode vs no_grad：都关梯度，但关掉的层次不同

`torch.no_grad()` 只关闭 autograd 的图构建：op 仍然照常跟踪版本计数、允许张量之后回到 grad 模式继续参与反向。`torch.inference_mode()` 更进一步，把在推理模式内创建的张量标记为 **inference tensor**：这些张量不跟踪版本计数、在推理模式外不能做 in-place 更新，也不能进入 autograd 的反向图。看实测。

```python
import torch
import torch.nn as nn

x = torch.tensor([1.0, 2.0], requires_grad=True)
with torch.no_grad():
    y = x * 2
with torch.inference_mode():
    z = x * 2
    flag_inside = torch.is_inference_mode_enabled()
print("no_grad: is_inference=", y.is_inference(), "grad_fn=", y.grad_fn)
print("inference_mode: is_inference=", z.is_inference(), "grad_fn=", z.grad_fn, "flag=", flag_inside)

with torch.inference_mode():
    created = torch.ones(3)
print("created: is_inference=", created.is_inference())
try:
    created._version
except Exception as exc:
    print("version counter:", type(exc).__name__, exc)
try:
    created.add_(1)
except Exception as exc:
    print("in-place outside:", type(exc).__name__, str(exc).split("You can")[0].strip())

w = torch.ones(3, requires_grad=True)
try:
    (w * created).sum().backward()
except Exception as exc:
    print("autograd:", type(exc).__name__, str(exc).splitlines()[0])

with torch.no_grad():
    with torch.enable_grad():
        regrad = x * 3
with torch.inference_mode():
    with torch.enable_grad():
        inf_regrad = x * 3
print("no_grad + enable_grad:", regrad.requires_grad, type(regrad.grad_fn).__name__)
print("inference_mode + enable_grad:", inf_regrad.requires_grad, inf_regrad.grad_fn, inf_regrad.is_inference())

torch.manual_seed(0)
drop = nn.Dropout(0.5)
inp = torch.ones(8)
drop.train()
print("dropout train:", drop(inp).tolist())
drop.eval()
print("dropout eval: ", drop(inp).tolist())
```

本机实测输出：

```text
no_grad: is_inference= False grad_fn= None
inference_mode: is_inference= True grad_fn= None flag= True
created: is_inference= True
version counter: RuntimeError Inference tensors do not track version counter.
in-place outside: RuntimeError Inplace update to inference tensor outside InferenceMode is not allowed.
autograd: RuntimeError Inference tensors cannot be saved for backward. Please do not use Tensors created in inference mode in computation tracked by autograd. To work around this, you can make a clone to get a normal tensor and use it in autograd, or use `torch.no_grad()` instead of `torch.inference_mode()`.
no_grad + enable_grad: True MulBackward0
inference_mode + enable_grad: False None True
dropout train: [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0]
dropout eval:  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

逐项解读：

- `no_grad` 下得到的 `y`：`is_inference() == False`，`grad_fn is None`。它没有计算图，但仍是普通张量，离开上下文后可以重新要求梯度、参与后续 autograd。
- `inference_mode` 下得到的 `z` 和新建的 `created`：`is_inference() == True`。inference tensor 不记录版本计数，读取 `_version` 会抛 `RuntimeError: Inference tensors do not track version counter.`；在推理模式外对它做 in-place 更新会抛 `Inplace update to inference tensor outside InferenceMode is not allowed.`
- 把 inference tensor 塞进需要梯度的表达式，反向时会报 `Inference tensors cannot be saved for backward`。这不是 bug，而是推理模式放弃了 autograd 所需的保存与版本信息。若确实要在 autograd 里用它，官方错误消息给出的办法是 `clone()` 成普通张量，或改用 `no_grad()`。
- `inference_mode` 的优先级高于 `torch.enable_grad()`：在内层重新打开梯度，输出仍是 `is_inference=True` 且 `requires_grad=False`；而 `no_grad` 内层 `enable_grad` 可以恢复建图。需要精确切换时用 `torch.inference_mode(False)` 嵌套退出（实测可恢复普通张量与梯度）。
- `eval()` 只改变 Dropout 的行为（上面 `[0,0,2,...]` 变成 `[1,1,...]`），与是否建图无关；本机实测 `eval()` 后 `torch.is_grad_enabled()` 仍为 `True`。推理前把两者都设好。

选型结论：纯推理（模型不再训练、张量不回流到 autograd）用 `torch.inference_mode()`；训练中的评估、或者这段结果之后还要参与反向计算，用 `torch.no_grad()`。`inference_mode` 减少了 autograd 的簿记，但本机小算子闪烁的计时噪声下不适合用单次计时下结论；以你 GPU/CPU 上的批量基准为准。

## 动态量化：quantize_dynamic 实测

动态量化（dynamic quantization）把权重离线转成 int8（`qint8`），把激活在每次运行时动态量化，再走量化矩阵乘。它不需要校准数据集，API 就是 `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`。2.16 中 `torch.ao.quantization` 已发出弃用警告，提示迁移到 `torchao`；但本机仍可运行，实测如下。

```python
import io
import warnings

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        return self.fc3(self.relu(self.fc2(self.relu(self.fc1(x)))))


def sd_bytes(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return len(buf.getvalue())


torch.manual_seed(0)
model = MLP().eval()
x = torch.randn(32, 128)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    qmodel = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
print("first warning:", caught[0].category.__name__, "|", str(caught[0].message).splitlines()[0])
warnings.filterwarnings("ignore")

print("fc1:", type(qmodel.fc1).__name__, qmodel.fc1.weight().dtype, qmodel.fc1.weight().qscheme())
with torch.inference_mode():
    diff = (qmodel(x) - model(x)).abs().max().item()
print("max abs diff:", diff)
print("bytes:", sd_bytes(model), "->", sd_bytes(qmodel), "ratio:", round(sd_bytes(qmodel) / sd_bytes(model), 3))

for engine in ("x86", "fbgemm", "qnnpack", "onednn"):
    torch.backends.quantized.engine = engine
    q = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    with torch.inference_mode():
        d = (q(x) - model(x)).abs().max().item()
    print(f"{engine}: {d:.6f}")
torch.backends.quantized.engine = "x86"
```

本机实测输出：

```text
first warning: DeprecationWarning | torch.ao.quantization is deprecated and will be removed in 2.10. 
fc1: Linear torch.qint8 torch.per_tensor_affine
max abs diff: 0.005739256739616394
bytes: 203157 -> 55807 ratio: 0.275
x86: 0.005739
fbgemm: 0.005739
qnnpack: 0.002917
onednn: 0.005739
```

读这张表要注意四件事：

- **换了什么**：`qmodel.fc1` 是 `torch.ao.nn.quantized.dynamic.modules.linear.Linear`，其 `weight()` 返回 `torch.qint8`、形状 `(256, 128)`、qscheme 为 `torch.per_tensor_affine`。权重只量化一次；激活在每次 `forward` 时动态量化，所以叫 dynamic。
- **体积**：同一个模型 `state_dict` 的序列化字节从 203157 降到 55807，比例 0.275（约 3.6 倍缩小）。对权重占大头的模型，这个比例接近 4 倍；但本模型激活/偏置与容器开销占比不小，所以不是严格的 4 倍。
- **精度**：最大绝对差 0.00574；`torch.allclose` 默认容差下为 `False`。这不是"量化不能用"，而是提醒你**必须做精度评估**：在验证/测试集上比较任务指标（准确率、F1、生成质量），而不是只看一个随机输入的最大差。对不敏感的层或任务，0.005 的差异可能可接受；对数值敏感的输出则需要校准、混合精度或放弃量化。
- **引擎**：本机支持 `x86`（默认）、`fbgemm`、`qnnpack`、`onednn` 四个 qengine，均能执行并返回结果；`qnnpack` 的误差与前三个不同（0.002917 vs 0.005739），原因是不同后端的量化/打包实现可能采用不同的 scale/zero_point 策略与 kernel。切换 `torch.backends.quantized.engine` 会改变数值，部署时要固定引擎并在目标机器上复验。
- **只对支持的模块生效**：实测 `quantize_dynamic(..., {nn.Linear, nn.Conv2d})` 中 `Conv2d` 仍是原始 `Conv2d`，只有 `Linear` 被换掉。动态量化主要覆盖 `nn.Linear`、`nn.LSTM` 等；卷积模型需要静态量化（PT2E/校准）或其他后端支持。

最后是延迟。完整脚本 [`code/28_02_dynamic_quantization.py`](./code/28_02_dynamic_quantization.py) 在 `batch=32, d_model=128, float32, 4 线程, warmup=10, iters=50` 条件下取中位数，本机一次运行得到：

```text
float median=0.077 ms min=0.076 ms
quant median=0.152 ms min=0.149 ms
```

这份样本里量化模型更小，但延迟反而约 2 倍。原因与模型尺寸和实现有关：这点层数下，每次调用的动态量化/反量化开销可能超过矩阵乘节省；CPU 上 4 线程的小矩阵也未必吃到 int8 kernel 的吞吐优势。共享机器负载会放大或缩小这种差异，所以这组数字只说明"量化不保证更快"，不能外推成通用性能结论。正确做法是固定 dtype、batch、线程、warmup 与轮数，在目标硬件上比较模型体积、延迟与精度三项。

## PT2E 与量化生态：2.16 的现状

PyTorch 2.x 的新量化路线是 **PT2E**（PyTorch 2 Export based quantization）：先用 `torch.export` 捕获图，在图上插 observer 校准，再把量化后的图交给后端（如 X86InductorQuantizer）。它支持静态量化、动态量化和 QAT 的统一流程，并且比 eager `quantize_dynamic` 更容易被编译器后端优化。问题是：在 2.16 的 wheel 与源码里，PT2E 已经迁移到 `torchao`，本机探测结果如下：

```python
import torch
try:
    import torch.ao.quantization.quantize_pt2e
except Exception as exc:
    print("quantize_pt2e:", type(exc).__name__, exc)
try:
    import torchao
except Exception as exc:
    print("torchao:", type(exc).__name__, exc)
```

本机实测输出：

```text
quantize_pt2e: ModuleNotFoundError No module named 'torch.ao.quantization.quantize_pt2e'
torchao: ModuleNotFoundError No module named 'torchao'
```

2.16 的 `torch/ao/quantization/utils.py` 中 `DEPRECATION_WARNING` 明确写着："pt2e quantization has been migrated to torchao"，并指向 `torchao/quantization/pt2e`。GitHub `v2.16.0` 上 `torch/ao/quantization/quantize_pt2e.py`、`torch/export/pt2e/__init__.py` 均不存在（404）。因此本章的 PT2E 属于 **guided**：本机没有安装 `torchao`，不能给出实测输出。迁移到有依赖的环境后，流程是：

```text
model → torch.export.export(model, example_inputs).module()
      → torchao.quantization.pt2e.quantize_pt2e.prepare_pt2e(exported, quantizer)
      → 用校准数据运行若干次（observer 收集激活范围）
      → torchao.quantization.pt2e.quantize_pt2e.convert_pt2e(prepared)
      → 在目标后端执行并评估精度/延迟
```

选择建议：如果只是对现成 `Linear` 快速试水、且接受动态激活量化，`quantize_dynamic` 仍然可用（注意弃用警告）；需要静态量化、Conv 网络、QAT 或与 Inductor 后端协同，主流路线已经转到 `torchao` 的 PT2E，按官方迁移说明安装并验证，不要在本课环境里假设旧 API 存在。

## KV cache：手写因果注意力的 prefill 与 decode

自回归生成（GPT 类）每次只新增一个 token，但如果每次都把全部历史重新算一遍注意力，第 `t` 步的代价与 `t²` 相关。因果掩码保证了第 `t` 个位置的输出只依赖 `≤ t` 的 K/V，所以可以把历史 K/V 缓存在 `cache` 里：**prefill** 一次处理整段提示并写入 cache，之后每个 decode 步只算新 token 的 Q/K/V，把新 K/V 追加到 cache 再算注意力。

```python
import math

import torch
import torch.nn as nn


class CausalAttention(nn.Module):
    def __init__(self, d_model=16, n_heads=2):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cache=None, causal=True):
        b, t, d = x.shape
        h, dh = self.n_heads, self.d_head
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, h, dh).transpose(1, 2)
        k = k.view(b, t, h, dh).transpose(1, 2)
        v = v.view(b, t, h, dh).transpose(1, 2)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        if cache is None and causal:
            mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(out), (k, v)


torch.manual_seed(0)
model = CausalAttention().eval()
x = torch.randn(1, 6, 16)
with torch.inference_mode():
    full, _ = model(x)
    prefill, cache = model(x[:, :4])
    print("prefill:", tuple(prefill.shape), "K:", tuple(cache[0].shape))
    outs = [prefill]
    current = cache
    for pos in (4, 5):
        step, current = model(x[:, pos : pos + 1], cache=current)
        print("decode", pos, tuple(step.shape), "cache T:", current[0].shape[2])
        outs.append(step)
    cached = torch.cat(outs, dim=1)
    print("max diff:", (cached - full).abs().max().item())
    torch.testing.assert_close(cached, full, rtol=1e-4, atol=1e-5)
    leaky, _ = model(x[:, :4], causal=False)
    print("no-causal diff at pos0:", (leaky[:, 0] - prefill[:, 0]).abs().max().item())
```

本机实测输出：

```text
prefill: (1, 4, 16) K: (1, 2, 4, 8)
decode 4 (1, 1, 16) cache T: 5
decode 5 (1, 1, 16) cache T: 6
max diff: 7.078051567077637e-08
no-causal diff at pos0: 1.0189251899719238
```

这段小例验证了三个不变量：

- **形状**：prefill 后 cache 的 K/V 形状是 `(batch, heads, T=4, d_head=8)`；每 decode 一步，cache 的第二维时间长度从 4 增到 5、6；新 token 的输出形状是 `(1, 1, 16)`，拼回去与整段 `(1, 6, 16)` 输出一致（最大差 `7.08e-08`，属于浮点归约顺序差异，`assert_close` 通过）。
- **因果掩码是 cache 正确的前提**：prefill 时若漏掉上三角 mask，位置 0 会偷看未来 token，与带 mask 的 prefill 在 pos 0 相差 `1.0189`。decode 阶段只喂 1 个 token，不需要再构造方形 mask，因为它只 attend 到已有历史（全部 `≤ t`）；但如果 cache 里混入了未来信息或位置对齐错误，结果会静默错。
- **内存账**：fp32 下 `K/V` 各 `(B, H, T, d_head)`，本例 prefill 后单个 cache 总字节为 `2 × 1 × 2 × 4 × 8 × 4 = 512 B`（实测脚本输出 `cache bytes (fp32): 512`）。真实 LLM 的 cache 随 `batch × heads × seq_len × d_head × 2(K,V) × bytes` 增长，长上下文时会成为显存/内存的主要占用；这解释了为什么推理引擎要做 paged attention、cache 驱逐等管理。

位置编码（position embedding / RoPE）需要单独小心：本小例没有位置编码；真实模型在 decode 时，新 token 的位置索引应是已有长度 `T`，而不是 0。把 cache 与位置索引分开传参，或在 cache 中记录长度，能避免"第一步对、后面越生成越偏"。

## torch.compile 推理：首调用编译与稳态

`torch.compile` 在推理时同样可用：包一层 `OptimizedModule`，首次调用触发捕获与编译，后续调用走编译结果。完整脚本见 [`code/28_04_compile_inference.py`](./code/28_04_compile_inference.py)。

```python
import time

import torch
import torch.nn as nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)).eval()
x = torch.randn(8, 16)
compiled = torch.compile(model)
t0 = time.perf_counter()
with torch.inference_mode():
    y = compiled(x)
t1 = time.perf_counter()
with torch.inference_mode():
    y2 = compiled(x)
t2 = time.perf_counter()
print(type(compiled).__name__, "first_ms:", round((t1 - t0) * 1000, 1), "second_ms:", round((t2 - t1) * 1000, 2))
with torch.inference_mode():
    torch.testing.assert_close(y2, model(x))
print("matches eager")
```

本机实测输出（共享 CPU，单次样本）：

```text
OptimizedModule first_ms: 811.3 second_ms: 0.12
matches eager
```

第一次 811 ms 包含图捕获与编译，第二次 0.12 ms 只是已编译结果的执行；不要把首调用时间算进吞吐。完整脚本在 `batch=8, threads=4, warmup=10, iters=50` 下还得到 `eager median=19.8 us`、`compiled median=45.8 us`——对这个两层小模型，编译包装和调度开销超过了算子本身，稳态反而更慢。`torch.compile` 的收益依赖模型大小、op 可融合程度和是否固定 shape；要用真实 workload 测，且注意动态 shape 会触发重编译（见 Ch 22）。

## 批处理与服务化要点

- **批处理**：增大 batch 能摊薄 Python 与 kernel launch 开销，但会线性增加激活和 KV cache 体积；在线服务常用动态 batching 凑批，同时设置最大延迟上限。
- **padding 与 mask**：变长序列要 padding 并在注意力里屏蔽 padding 位置；padding 多了浪费算力，可用 length bucketing 或连续批处理缓解。
- **shape 策略**：`torch.compile` 与量化内核都偏好稳定 shape；把常见 batch/seq 分桶，或在动态 shape 下接受 guard 检查，不要让每个请求触发重编译。
- **预热**：服务启动后先跑几次 dummy 请求，把 `torch.compile` 的编译、cuDNN/oneDNN 的 kernel 选择和量化权重打包做完，再对外开放流量。
- **量化评估矩阵**：在固定引擎与线程数下同时记录模型体积、p50/p99 延迟、吞吐与任务精度；只报告"小了 4 倍"而省略精度和延迟，不算结论。
- **状态隔离**：每个请求/序列应有独立 KV cache；cache 在请求结束后释放，避免跨请求复用导致上下文污染。

## 对比与取舍

| 手段 | 改什么 | 主要收益 | 代价/边界 | 适用 |
|---|---|---|---|---|
| `model.eval()` | 模块行为 | Dropout 停用、BN 用 running stats | 不关闭梯度；不减少显存图 | 所有推理前必做 |
| `torch.no_grad()` | autograd 记录 | 不建图、不存激活 | 张量仍是普通张量，可回流训练 | 评估、需要后续 autograd 的片段 |
| `torch.inference_mode()` | autograd 记录 + inference tensor | 省去版本/autograd 记录 | 推理张量不能进 autograd、不能在模式外 in-place | 纯推理、离线批量 |
| `quantize_dynamic` | Linear/LSTM 权重 + 动态激活 | 模型体积缩小（本例约 0.275×） | 有精度损失；延迟不一定降；旧 API 已弃用 | 快速试水、内存受限 |
| PT2E（torchao） | 导出图上的静态/动态量化 | 更广覆盖、可与后端协同 | 需额外依赖与校准；本机未安装（guided） | 生产量化、Conv/QAT |
| KV cache | 自回归注意力状态 | decode 每步只算新 token | 占内存；位置编码与 mask 需正确 | 生成式 Transformer |
| `torch.compile` | 整个前向图 | 融合与 kernel 优化（模型足够大时） | 首调用编译、shape guard、小模型可能变慢 | 稳定 shape 的批量推理 |

## 踩雷集锦

1. **把 inference tensor 带回训练**：`with torch.inference_mode()` 里产生的张量之后用于需要梯度的计算，反向会报 `Inference tensors cannot be saved for backward`；要么 `clone()` 成普通张量，要么该段改用 `no_grad()`。
2. **以为 `eval()` 会关梯度**：`eval()` 只切换 Dropout/BatchNorm 等模块行为；本机实测 `eval()` 后 `torch.is_grad_enabled()` 仍为 `True`，还要叠加 `inference_mode()`/`no_grad()`。
3. **量化后只看体积不评精度**：本例最大绝对差约 0.0057，`allclose` 不通过；没有验证集指标或输出误差评估就不能上线。不同 qengine 的输出也会不同。
4. **以为动态量化一定更快**：本机这批小 MLP 上量化后的中位延迟反而从 0.077 ms 增到 0.152 ms；动态量化只替换支持模块（实测 Conv2d 未变），收益依赖模型尺寸、batch、线程与后端。
5. **在 2.16 里直接 `import torch.ao.quantization.quantize_pt2e`**：PT2E 已迁往 `torchao`，本机报 `ModuleNotFoundError`；先查当前版本的量化文档和依赖，不要沿用旧教程的导入路径。
6. **KV cache 漏 mask 或位置错位**：prefill 忘加因果 mask，位置 0 会看到未来（实测差 1.0189）；decode 时新 token 的位置编码若仍从 0 开始，输出会逐步偏移。
7. **把首调用编译时间算进推理延迟**：`torch.compile` 首调用可能几百毫秒（本机 811 ms），第二次才 0.12 ms；压测前要做 warmup，并报告测量条件。
8. **吞吐测试没有固定条件**：不写 batch、dtype、线程数、warmup、轮数和硬件，任何延迟数字都不可复现；共享 CPU 上更要把计时当样本而非定论。

## 进阶：再往深一层

- **inference tensor 的逃逸**：在 inference 模式内对普通张量做 view，产物是否带 inference 标志取决于输入的来源；需要跨越边界时显式 `clone()` 或 `torch.inference_mode(False)`。写库代码时，不要把 `inference_mode` 当成"更快的 no_grad"全局替换，因为它改变张量的语义约束。
- **量化线性层的内部表示**：动态量化线性层把权重打包在 `_packed_params` 里（内部 `LinearPackedParams`），`weight()` 返回 `qint8` 张量并附带 scale/zero_point；`state_dict` 里存的是 `_packed_params._packed_params`、`scale`、`zero_point` 等，而不是普通 float 参数。需要自定义后端或序列化时，用 `q.fc1._packed_params._weight_bias()` 检查打包后的权重与偏置；但这些下划线接口不是稳定 API，以目标版本源码为准。
- **qengine 选择**：x86 CPU 上常见 `fbgemm`/`x86`/`onednn`；ARM 或移动端常见 `qnnpack`。引擎必须在模型转换前设定（转换时按引擎选择算子实现），运行时保持一致；切换引擎后重新量化并重跑精度测试。
- **KV cache 的工程化**：本章用 `torch.cat` 追加，每次会分配新张量；生产实现常用预分配 `(B, H, max_len, dh)` 缓冲区 + 长度计数，或 paged cache 按 block 管理。批量 decode 还要处理每个序列长度不同（ragged）与位置偏移；这些是推理引擎的核心工程，而不是 PyTorch 自动完成的事。
- **量化与 compile 组合**：在 torchao PT2E 路径下，量化后的 `ExportedProgram`/模型通常再交给 Inductor 后端编译，才能吃到融合的 int8 kernel；动态量化 eager 模块与 compile 组合时，要确认 compile 能捕获量化算子而不是 graph break，具体以 Ch 22 的图捕获检查为准。
- **低精度与量化不同**：bf16/fp16 改变浮点指数/尾数位宽（Ch 21），量化把权重映射到整数网格并引入 scale；两者可以叠加，但要分开评估数值误差来源。

## 动手练习

1. 把 `b28_1` 中 `created.add_(1)` 移入 `with torch.inference_mode():` 内，确认成功；再在模式外执行，记录真实报错。用 `torch.inference_mode(False)` 包一层，观察 `is_inference()` 与 `requires_grad` 的变化。
2. 用 `model.eval()` + `inference_mode()` 与仅 `eval()` 分别跑 100 次前向，比较输出是否一致、是否存在 `grad_fn`；说明为什么计时要包含 warmup。
3. 把 `28_02` 的模型改为 `nn.Conv2d` 网络，验证动态量化后哪些层类型改变；再对 `MLP` 跑四个 qengine，记录 `max_abs_diff` 与预测类别变化。
4. 写一个带 `BatchNorm1d` 的小模型，比较导出（Ch 27）前 `eval()` 与 train 模式下 buffer 的差异；解释为什么推理部署必须固定 running stats。
5. 扩展 KV cache 小例到 3 个头、批量 2，打印每步 cache 形状与字节数；故意把 decode 位置编码写成 0，观察输出误差随步数增长。

## 本章重点整理

- `no_grad` 只关闭 autograd 建图，张量仍是普通张量；`inference_mode` 产生 inference tensor，无版本计数、不能进入 autograd、不能在模式外 in-place；`enable_grad` 也覆盖不了 inference_mode，需用 `inference_mode(False)`。
- `eval()` 只切换模块行为，不关闭梯度；推理应同时设置 `eval()` 与 `inference_mode()`（或 `no_grad()`）。
- `quantize_dynamic` 把支持的 `Linear`/`LSTM` 权重打包为 qint8，本例体积降到 0.275×、最大误差 0.00574；四个 qengine 均可跑但误差不同；小模型上量化未必更快，需实测体积、延迟、精度。
- 2.16 的 `torch.ao.quantization` 已弃用，PT2E 迁移到 `torchao`，本机无该依赖（guided）；生产量化需查当前版本 API 与校准流程。
- KV cache 让 decode 只计算新 token 并追加 K/V；正确性依赖因果 mask、形状 `(B, H, T, dh)` 与位置编码对齐；内存随 batch×heads×seq×dh 增长。
- `torch.compile` 在推理中可用，但首调用包含编译、稳态收益取决于模型与 shape；服务化需 warmup、批处理、shape 分桶与独立 cache。

## 自我检核

- [ ] 不看笔记，能说出 `no_grad` 与 `inference_mode` 产生的张量在 `is_inference()`、`_version`、in-place、autograd 四方面的差异。
- [ ] 能解释为什么 `eval()` 之后仍然需要 `no_grad`/`inference_mode`，以及 train 模式 Dropout 在导出与推理中各自会出什么问题。
- [ ] 能根据实测数据说明动态量化改变了什么、模型体积为何约为 1/4、为什么本机延迟反而可能变高。
- [ ] 能说出 PT2E 在 2.16 的依赖现状（torchao 迁移），以及没有装依赖时该如何标注验证范围。
- [ ] 能手推 KV cache 的形状 `(B, H, T, d_head)` 与字节数，并解释 prefill 的 causal mask 为什么是 cache 正确的前提。
- [ ] 能说出 `torch.compile` 首调用与稳态的差别，为什么小模型上编译后可能更慢。
- [ ] 能列出至少五个推理踩雷点，并给出对应的验证手段（精度集、固定引擎、warmup、边界 shape）。

## 延伸阅读

- **[torch.autograd.grad_mode.inference_mode — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.grad_mode.inference_mode.html)**
  - **读哪里**：`inference_mode` 与 `no_grad` 的区别、inference tensor 的限制、嵌套 `inference_mode(False)` 与 `clone()` 说明。
  - **能学到什么 / 关联**：本章实测的 `_version`、in-place、autograd 报错都直接对应这份文档；它解释了为什么 inference tensor 不能回流训练。
- **[torch.no_grad — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.no_grad.html)**
  - **读哪里**：函数装饰器/上下文管理器用法、与 `enable_grad` 的嵌套语义。
  - **能学到什么 / 关联**：对照本章 `no_grad + enable_grad` 恢复建图的实测，理解 `no_grad` 只影响图构建，不改变张量类型。
- **[Quantization — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/quantization.html) 与 [torch.ao.quantization.quantize_dynamic — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.ao.quantization.quantize_dynamic.html)**
  - **读哪里**：量化模式总览、`quantize_dynamic` 的参数（`qconfig_spec`、`dtype`、`mapping`）与支持模块列表、迁移到 torchao 的说明。
  - **能学到什么 / 关联**：解释本章实测的 `qint8`、`per_tensor_affine`、仅 Linear/LSTM 生效，以及为什么调用时会看到弃用警告。
- **[A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295)** — Nagel et al.（2021）
  - **读哪里**：Section 2–4（量化基础、PTQ、QAT），先跳过 Appendix 的推导细节。
  - **能学到什么 / 关联**：本章的 scale/zero_point、per-tensor 与 per-channel、动态与静态量化差异，都来自这套理论框架；它解释为什么量化必须评估精度而非只看体积。
- **[pt2e quantization — torchao 源码目录](https://github.com/pytorch/ao/tree/main/torchao/quantization/pt2e)**
  - **读哪里**：`prepare_pt2e`、`convert_pt2e`、`quantize_pt2e` 与 backend config 的组织方式。
  - **能学到什么 / 关联**：2.16 已把 PT2E 迁到这里；本机未安装 torchao，这份源码是补依赖后继续实现 guided 流程的入口。
- **[torch.nn.functional.scaled_dot_product_attention — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html)**
  - **读哪里**：`is_causal`、`attn_mask`、GQA 参数与后端选择说明。
  - **能学到什么 / 关联**：本章 KV cache 手算的是注意力核心语义；生产路径通常调用 SDPA/FlashAttention 并把 cache 传入，这份文档给出 mask 与后端选择的权威定义。
- **[torch.compile 用户指南 — PyTorch 2.16](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler.html)**
  - **读哪里**：编译流程、动态 shape 与重编译、backends 与 warmup 注意事项。
  - **能学到什么 / 关联**：解释本章 `OptimizedModule` 首调用几百毫秒、稳态收益依赖模型大小，以及服务化时如何安排预热与 shape 策略。

推理的语义与性能开关之外，下一章把"怎么看见发生了什么"补齐：profiler、FX 图、TorchDispatchMode 与 `torch.testing`。

→ [Ch 29 — 调试、自省与测试：profiler、FX graph、TorchDispatchMode、torch.testing](./29-profiling-introspection-and-testing.md)
