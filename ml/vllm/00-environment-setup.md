# Ch 00 — 环境搭建与证据基线

> **目标**：在一台只有 CPU（AVX2、无可用 vLLM GPU）、15 GiB 内存的 Linux 机器上装好 vLLM 0.35.0 的 CPU wheel，跑通第一条生成链路，并把后面 33 章要用的**证据基线**（版本、日志、KV cache 数字、三个本机坑）先钉死。

> **环境**：Ubuntu 26.04（glibc 2.43），Python 3.14.4，`vllm 0.35.0+cpu`，`torch 2.14.0+cpu`，`transformers 5.25.1`，`numpy 2.4.6`，pytest 9.2.0；Intel i7-7700（4 核 8 线程，AVX2，无 AVX512），15.02 GiB RAM；另有 GTX 1050（Pascal，CC 6.1），低于 vLLM 要求的 CC 7.5。本章所有命令与输出均为本机实测。

## 为什么需要这个？

vLLM 的“安装”对 CPU 用户不是一句 `pip install vllm` 就结束。本机实测会依次撞上四件事：

1. **CPU wheel 在另一条发布轨道上**：PyPI 上的 `vllm` 是 CUDA 构建；CPU 用户要从 GitHub release 下 `vllm-<ver>+cpu-...whl`，并配 `torch ...+cpu` 的 index。版本、glibc、Python 三个约束必须同时满足。
2. **Intel OpenMP 要预加载**：CPU wheel 文档明确要求 `LD_PRELOAD` 指向 `libiomp5.so`，否则推理阶段的 OpenMP 运行时可能出问题。
3. **“机器上看得到 NVIDIA 驱动、但 torch 是 CPU 版”会触发 Triton 选错后端**：本机有 `nvidia-smi`，而 `torch.cuda.is_available()` 为 `False`。vLLM 0.35.0 的 CPU 路径在 `gumbel_sample` 里走 Triton，Triton 看到 NV 驱动就调用 `torch.cuda.current_device()`，于是报出 `AssertionError: Torch not compiled with CUDA enabled`（vLLM issue #62484）。不解决这个，后面一章都跑不起来。
4. **CPU 上的 `gpu_memory_utilization` 是内存预算而不是显存预算**：默认 0.92 × 15.02 GiB ≈ 13.82 GiB，超过当前可用内存，启动会在 KV cache 分配前抛 `ValueError`。

把这几件事和“什么是实测、什么是源码依据、什么是 guided”一起写清楚，后面的章节才不会把环境噪声误当模型行为。

## 先建立直觉

把运行环境想成四层，每一层都可能单独出错：

```
┌─────────────────────────────────────────────────────────────┐
│ Layer 4  模型与缓存    facebook/opt-125m（HF cache，~0.47 GiB）│
├─────────────────────────────────────────────────────────────┤
│ Layer 3  运行时环境    LD_PRELOAD=libiomp5.so                │
│                        TRITON_DEFAULT_BACKEND=cpu            │
│                        gpu_memory_utilization=0.4            │
├─────────────────────────────────────────────────────────────┤
│ Layer 2  Python 包     vllm 0.35.0+cpu                      │
│                        torch 2.14.0+cpu  transformers 5.25.1 │
│                        triton 3.8.0+cpu  intel-openmp        │
├─────────────────────────────────────────────────────────────┤
│ Layer 1  解释器        /data/Learning-with-Claude/           │
│                        .scratch/vllm-env（Python 3.14.4）     │
└─────────────────────────────────────────────────────────────┘
```

这张图的读法：每一层只“看见”下一层的接口。vLLM 判断自己跑在 `CpuPlatform`（Layer 2 的 `vllm.platforms.current_platform`），但它调用的 Triton 是从操作系统动态库去猜驱动（Layer 3），于是 NV 驱动把 Triton 拉走了。后面排查任何问题，先问「错在哪一层」，再看报错堆栈。

> 这张分层图是理解责任的模型，不是 vLLM 的模块划分。真实运行时这些层都在同一个进程树里，靠 `vllm` 的进程模型（Ch 04）分成 API server、EngineCore、Worker 等进程。

## 第 1 步：创建 venv 并安装 CPU wheel

不要复用其它课程的 venv（例如 `.scratch/pytorch-env` 里是 torch 2.16.0+cpu，而 vLLM 0.35.0+cpu 绑定 torch 2.14.0+cpu）。新建一个：

```bash
cd /data/Learning-with-Claude
python3 -m venv .scratch/vllm-env
.scratch/vllm-env/bin/pip install --upgrade pip
.scratch/vllm-env/bin/pip install \
  "https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl" \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

为什么是这些文件：

- **wheel 文件名里的 `v0.35.0+cpu`**：CPU 构建；`cp38-abi3` 表示使用 Python 3.8 ABI，所以能装进 Python 3.14；`manylinux_2_39` 要求 glibc ≥ 2.39，本机 glibc 2.43 满足（`ldd --version` 可查）。
- **`--extra-index-url https://download.pytorch.org/whl/cpu`**：vLLM CPU wheel 依赖 `torch==2.14.0+cpu`，这个版本只在 PyTorch 的 CPU index 上有。
- 为什么不用官方 `uv` 命令：本机没有 `uv`；`pip` 与 `uv` 安装的是同一个 wheel，命令等价。

安装完成后确认版本：

```bash
.scratch/vllm-env/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__)"
# 0.35.0 2.14.0+cpu
```

官方安装文档把 CPU 支持描述为 “basic model inferencing and serving on x86 CPU platform, with data types FP32, FP16 and BF16”，并要求 CPU 支持 `avx512f`（推荐）或 `avx2`（功能受限）。本机 i7-7700 只有 **AVX2**，属于功能受限档——能跑，但后面看到 `oneDNN linear` 回退、性能数字偏低，都与它有关。

## 第 2 步：找到 Intel OpenMP，并固定运行命令

`.scratch/vllm-env` 里已经带了 `intel-openmp` 包，`libiomp5.so` 位于 venv 的 `lib/`：

```bash
find .scratch/vllm-env -name "libiomp5.so"
# .scratch/vllm-env/lib/libiomp5.so
```

本课程所有运行 vLLM 的命令都按下面的前缀来（先 `cd` 到仓库根目录，让 `$PWD` 展开正确）：

```bash
cd /data/Learning-with-Claude
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/NN_xxx.py
```

`LD_PRELOAD` 来自官方文档的 “set `LD_PRELOAD`” 警告段：在使用 wheel 安装的 vLLM CPU 前，把 Intel OpenMP 加进预加载列表。`TRITON_DEFAULT_BACKEND=cpu` 的由来见下一节的坑 1。

## 第 3 步：跑环境探测

[`code/00_env_probe.py`](./code/00_env_probe.py) 把解释器、CPU flags、内存、GPU、torch、vLLM 平台一次性打印出来：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/00_env_probe.py
```

本机实测输出：

```text
python: 3.14.4 | /data/Learning-with-Claude/.scratch/vllm-env/bin/python
platform: Linux-7.0.0-44-generic-x86_64-with-glibc2.43
cpu_count logical: 8
cpu_flags: {'avx2': True, 'avx512f': False}
ram: total=15.02 GiB available=12.24 GiB
gpu: GPU 0: NVIDIA GeForce GTX 1050 (UUID: GPU-...)
torch: 2.14.0+cpu | cuda_available: False
torch num_threads: 4
vllm: 0.35.0
platform: CpuPlatform | device_type: cpu
LD_PRELOAD: /data/Learning-with-Claude/.scratch/vllm-env/lib/libiomp5.so
TRITON_DEFAULT_BACKEND: cpu
CUDA_VISIBLE_DEVICES: <unset>
```

两行要特别看：

- `platform: CpuPlatform | device_type: cpu`：vLLM 正确把设备选成 CPU（来自 `vllm.platforms.current_platform`）。
- `gpu: ... GTX 1050` 与 `cuda_available: False` 同时出现——这正是坑 1 的温床。

## 第 4 步：第一条生成链路

[`code/00_first_generation.py`](./code/00_first_generation.py) 是最小可跑脚本，注意三处关键设置：`if __name__ == "__main__"`、`gpu_memory_utilization=0.4`、`enforce_eager=True`。

```python
from __future__ import annotations

import time

from vllm import LLM, SamplingParams


def main() -> None:
    t0 = time.time()
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,  # CPU 后端：保留 40% host RAM 给 worker
    )
    load_s = time.time() - t0
    print(f"load_seconds={load_s:.2f}")

    params = SamplingParams(temperature=0.0, max_tokens=8)
    outputs = llm.generate(["Hello, my name is"], params)
    out = outputs[0]
    print("prompt_token_ids:", out.prompt_token_ids)
    print("output_token_ids:", out.outputs[0].token_ids)
    print("text:", repr(out.outputs[0].text))
    print("finish_reason:", out.outputs[0].finish_reason)
    print(f"total_seconds={time.time() - t0:.2f}")


if __name__ == "__main__":
    main()
```

运行（模型首次会从 HF Hub 下载到 `~/.cache/huggingface/`；本机下载约 150 秒，之后走缓存）：

```bash
LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so \
TRITON_DEFAULT_BACKEND=cpu \
.scratch/vllm-env/bin/python ml/vllm/code/00_first_generation.py
```

本机实测输出（第二次运行、模型已在缓存）：

```text
load_seconds=49.95
prompt_token_ids: [2, 31414, 6, 127, 766, 16]
output_token_ids: [344, 4, 347, 4, 8, 38, 524, 10]
text: ' J.C. and I am a'
finish_reason: length
total_seconds=50.22
```

`load_seconds≈50` 里包含引擎启动、权重加载、`profile_run` 与一次预热；真正 `generate` 8 个 token 用了约 0.3 秒。耗时是共享机器上的示例，后面的章节只把它当量级参考。

## 读启动日志：哪些行值得背下来

同样的运行会打印几十行日志。挑出真正会影响后面章节理解的几类（节选，已去掉 pid）：

```text
INFO [scheduler.py:394] Chunked prefill is enabled with max_num_batched_tokens=4096.
INFO [core.py:156] Initializing a V1 LLM engine (v0.35.0) with config: model='facebook/opt-125m', ..., dtype=torch.float16, max_seq_len=256, ..., enable_prefix_caching=True, enable_chunked_prefill=True, ...
WARNING [utils.py:909] Failed to create oneDNN linear, fallback to torch linear. Exception: could not create a primitive descriptor for the matmul primitive. ...
INFO [utils.py:415] Backends selected for OPTForCausalLM (facebook/opt-125m):
INFO [utils.py:415]   attention |    12 | CPU_ATTN                | model.decoder.layers.[0-11].self_attn.attn
INFO [utils.py:415]   linear    |    50 | unquantized [w=float16] | ...
INFO [model_runner.py:461] Model loading took 0.47 GiB memory and 3.127754 seconds
INFO [utils.py:428] Using LBHNC KV cache layout.
INFO [model_runner.py:13] Warming up model for the compilation...
INFO [model_runner.py:16] Warming up done.
INFO [cpu_worker.py:255] Auto set (4.66/15.02) GiB for KV cache on node 0, with 6.01 GiB requested memory for the worker. 1.35 GiB memory was consumed by non-kv usages.
INFO [kv_cache_utils.py:1218] CPU KV cache size: 135,552 tokens, Maximum concurrency for 256 tokens per request: 529.50x
```

逐行解释：

- **`Chunked prefill is enabled`**：V1 默认开 chunked prefill，默认 `max_num_batched_tokens=4096`（Ch 12–13 会拆它怎么花这个预算）。
- **`dtype=torch.float16`**：opt-125m 的 HF config 里 `torch_dtype` 是 `float16`（我核对了缓存里的 `config.json`），`dtype="auto"` 会跟它走。注意本机的 `oneDNN linear` 失败并回退到 `torch linear`，但模型照样能跑。
- **`Backends selected`**：注意力层全部选了 `CPU_ATTN`；线性层是 `unquantized [w=float16]`。这批行在 Ch 20 会讲 selector 怎么选。
- **`Using LBHNC KV cache layout`**：CPU 后端的 KV cache 物理布局名（Ch 09 讲 block table 与 layout 的关系）。
- **`Auto set (4.66/15.02) GiB for KV cache`** 与 **`CPU KV cache size: 135,552 tokens`**：这是本章最重要的一组数字。下面推导它。

## 亲手推导 135,552 tokens

vLLM 0.35.0 的 `CacheConfig.DEFAULT_BLOCK_SIZE` 是 **64**（`vllm/config/cache.py:185`），`DEFAULT_GPU_MEMORY_UTILIZATION` 是 **0.92**（同文件 `:186`）。

opt-125m 的 config（本机缓存 `config.json` 实测）：`num_hidden_layers=12`、`num_attention_heads=12`、`hidden_size=768`（所以 `head_dim=64`）、MHA 即 `num_kv_heads=12`、`torch_dtype=float16`。

每 token 的 KV cache 字节数（K 和 V 各一份）：

```
bytes_per_token = 2 × layers × kv_heads × head_dim × bytes_per_elem
               = 2 × 12 × 12 × 64 × 2
               = 36,864 B/token
```

不过 64 只是**配置类的默认值**：`vllm/platforms/cpu.py:586-589` 在用户没有显式传 `--block-size` 时，会把 `128` 传给后端选择逻辑（`vllm/platforms/interface.py:722` 的 `_preferred_block_size_for_backends`），CPU attention backend 接受 32 的倍数，于是本机生效的 `block_size` 是 **128**。写容量计算或读日志时，以 `llm.llm_engine.vllm_config.cache_config.block_size` 或启动日志为准（Ch 02/06 会展开这段）。

每块（128 token）：

```
bytes_per_block = 128 × 36,864 = 4,718,592 B = 4.5 MiB
```

日志说 `CPU KV cache size: 135,552 tokens`，按 block_size 取整：

```
135,552 / 128 = 1,059 blocks（正好整除）
1,059 × 4,718,592 B = 4,996,988,928 B ≈ 4.65 GiB
```

和日志里的 `Auto set (4.66/15.02) GiB` 对上（舍入与 KiB 换算差异）。`Maximum concurrency for 256 tokens per request: 529.50x` 的算法是 `135,552 / 256`（= 529.5）。这个“能装多少 token”与“能并发多少 256-token 请求”的换算，Ch 02/11 会反复用到。

> 注意 `gpu_memory_utilization=0.4` 给出的 `6.01 GiB requested`：0.4 × 15.02 ≈ 6.01 GiB。worker 自身（权重 + 运行时）用了 1.35 GiB，余下 4.66 GiB 全给了 KV cache。也就是说在 CPU 上，这个 flag 控制的是 **host RAM 预留比例**，与它名字里的 `gpu` 无关。

## 坑 1：Triton 抢走 NVIDIA 驱动

第一次跑（未设 `TRITON_DEFAULT_BACKEND=cpu`）会在 warmup 阶段失败：

```text
ERROR [multiproc_executor.py:1235] WorkerProc hit an exception.
...
  File ".../vllm/v1/worker/gpu/sample/gumbel.py", line 451, in gumbel_sample
    _gumbel_sample_kernel[(num_tokens, num_blocks)](
...
  File ".../triton/backends/nvidia/driver.py", line 368, in get_current_target
...
  File ".../torch/cuda/__init__.py", line 584, in _lazy_init
    raise AssertionError("Torch not compiled with CUDA enabled")
AssertionError: Torch not compiled with CUDA enabled
```

根因（vLLM issue #62484 写得很清楚）：CPU wheel 依赖 `triton 3.8.0+cpu`，但 Triton 的驱动选择逻辑会优先选任何“活跃”的非 CPU 驱动；本机有 NVIDIA 驱动，`triton.backends.nvidia.is_active()` 返回 True，于是 CPU worker 里调用的 `_gumbel_sample_kernel` 走到 NVIDIA driver，再调用 `torch.cuda.current_device()`，而 torch 是 CPU-only，直接断言失败。

两个等价修法：

```bash
TRITON_DEFAULT_BACKEND=cpu ...   # 本课统一用这个
CUDA_VISIBLE_DEVICES="" ...      # 也可以让 nvidia driver 看起来不活跃
```

> 为什么这个问题在“纯无 GPU 的机器”上不容易出现：没有 `/dev/nvidia*` 时 `triton.backends.nvidia.is_active()` 是 False，Triton 会落到 CPU driver。有 NVIDIA 驱动但没有 CUDA 版 torch（本机、WSL2 旁路、桌面机装 CPU wheel）才会中招。

## 坑 2：CPU 内存预算超了

不带 `gpu_memory_utilization` 时，默认 0.92 会把 worker 内存预算设成 13.82 GiB，而当时节点可用内存只有约 10.37 GiB：

```text
ValueError: Available memory on node 0 (10.37/15.02 GiB) on kv cache allocation
is less than requested memory for kv (12.34/13.82 GiB).
Reduce CPU memory used by other processes.
```

源码位置在 `vllm/v1/worker/cpu_worker.py` 的 `determine_available_memory()`（约 185–255 行）。可选修法：

- `gpu_memory_utilization=0.4`（本课采用，留 40% = 6 GiB，够 worker 自身 + 4.66 GiB KV）。
- 或显式给 `VLLM_CPU_KVCACHE_SPACE=2`（单位 GiB，见 `vllm/platforms/cpu.py:358` 附近）／`--kv-cache-memory-bytes`，直接指定 KV 大小，绕过按比例分配。
- 或先关掉其它占内存的进程（本机并行跑其它任务时会明显触发）。

## 坑 3：没有 main guard 的 spawn 报错

`LLM` 在 V1 里会通过 multiprocessing spawn 起 EngineCore 与 Worker 进程。如果脚本顶层直接写 `llm = LLM(...)` 而没有 `if __name__ == "__main__":`，子进程会重新 import 主模块、再次执行顶层代码，于是 Python 抛出：

```text
RuntimeError:
        An attempt has been made to start a new process before the
        current process has finished its bootstrapping phase.
...
        if __name__ == '__main__':
            freeze_support()
            ...
```

本机第一次运行（脚本没包 main guard）就是这样失败的。记住：**所有会创建 `LLM` 或 `vllm serve` 的脚本、以及被它们 import 的入口，都必须有 main guard**；Ch 05 之后的每个脚本都遵守这一点。

## 对比与取舍：CPU 实测 / 源码依据 / guided

本课程每个章节的核心数据都会标成三档之一，混用会误导读者：

| 标记 | 含义 | 例 |
|---|---|---|
| `实测` | 在本机 venv 真跑得到的输出 | 本章 `135,552 tokens`、`text: ' J.C. and I am a'` |
| `源码依据` | 对照 vLLM v0.35.0 源码（commit 4cc0dd4）的行号/行为 | `DEFAULT_BLOCK_SIZE = 64`（`vllm/config/cache.py:185`） |
| `guided` | 需要支持 CUDA 的 GPU（CC ≥ 7.5）、多卡或额外工具链，本机跑不了 | FlashAttention 后端、CUDA Graph、TP=4、FP8 kernel |

关于 GPU：vLLM 0.35.0 的 CUDA 安装文档写明要求 **compute capability 7.5 or higher**（T4、RTX 20xx、A100、L4、H100、B200 等）。本机的 GTX 1050 是 Pascal（CC 6.1），即使装了 CUDA 版 torch 也不在支持列表内。所以本课的 GPU 章节（Ch 22/23/24/30 的部分小节、Ch 20 的 GPU 后端）一律 `guided`，只给原理、源码位置和步骤，不伪造运行输出。

## 踩雷集锦

1. **错误直觉：CPU 版的 `gpu_memory_utilization` 没用、显存参数在 CPU 上可以不管。** 正确认识：CPU worker 用它算 host RAM 预算（`requested_cpu_memory`），设置过大直接启动失败；本机用 0.4 起步。
2. **错误直觉：`import vllm` 成功就说明环境好了。** 正确认识：`import` 只验证了 Python 包导入；`TRITON_DEFAULT_BACKEND=cpu`、`LD_PRELOAD`、内存预算、main guard 都是在真正起引擎后才暴露的坑。
3. **错误直觉：有 `nvidia-smi` 就能跑 GPU 版 vLLM。** 正确认识：还要看 compute capability（需 ≥ 7.5）与 torch 是否为 CUDA 构建；本机两个条件都不满足。
4. **错误直觉：看到 `Failed to create oneDNN linear, fallback to torch linear` 以为环境坏了。** 正确认识：这是 CPU 后端在 AVX2 机器上的能力回退，会改用 torch 线性层继续跑；日志里紧接着的 `Backends selected` 会告诉你实际用的后端。
5. **错误直觉：第一次运行慢是模型太大。** 正确认识：本机 opt-125m 权重只有 0.47 GiB、加载 3.1 秒；第一次慢的 150 秒来自从 HF Hub 下载（`Time spent downloading weights ... 151.65 seconds`），第二次走缓存后总启动约 50 秒。

## 进阶：再往深一层

- **看 CPU 线程与绑定**：日志里有 `VLLM_CPU_OMP_THREADS_BIND='auto'`、`core ids=[4, 5, 6]`、`reserved_cpus=[7]`。CPU worker 会给每个 rank 绑定一组物理核并预留一个核；如果你在容器里看到线程数异常，先查 `VLLM_CPU_OMP_THREADS_BIND` 与 `OMP_NUM_THREADS`（`vllm/platforms/cpu.py` 附近有实现）。
- **切换 KV cache 大小的另一种方式**：`VLLM_CPU_KVCACHE_SPACE=2` 会把 `cache_config.kv_cache_memory_bytes` 直接设成 2 GiB（`vllm/platforms/cpu.py:358-361`），适合脚本里不想算比例时用。
- **关掉编译/预热做快速试验**：本章用了 `enforce_eager=True`，日志显示它等价于 `-cc.mode=none -cc.cudagraph_mode=none --kernel_config.enable_jit_warmup=False`。GPU 上它还会关掉 torch.compile 与 CUDA graph；CPU 上 warmup 仍会跑 `profile_run`，所以启动仍需几十秒。
- **查看装好的 wheel 内容**：`.scratch/vllm-env/lib/python3.14/site-packages/vllm/` 就是带编译产物的安装树；阅读源码时以 `.scratch/vllm-src-v0.35.0/`（同版本 tag 的干净 clone）为准，避免和缓存文件混淆。

## 动手练习

1. 跑通 `00_env_probe.py` 与 `00_first_generation.py`，把输出里的 `vllm`、`torch`、`platform`、`load_seconds`、`CPU KV cache size` 抄进自己的实验记录。
2. 把 `SamplingParams` 改成 `temperature=0.8, max_tokens=16` 再跑一次，观察输出是否变化（提示：固定 `seed` 才能复现；见 `SamplingParams(seed=...)`）。
3. 用 Ch 02 的公式手算：如果 `max_model_len=512`（其余不变），`Maximum concurrency` 会变成多少？再用日志验证思路（不强制重跑）。
4. 故意复现坑 3：把 `00_first_generation.py` 的 `main()` 调用移到顶层（去掉 main guard）跑一次，确认报错与本章一致，然后改回去。
5. 查一下 `lscpu | grep -o avx512f` 的结果（本机为空），解释为什么日志里会出现 oneDNN 回退。

## 本章重点整理

- CPU 版 vLLM 0.35.0 的安装 = venv + GitHub release 的 `+cpu` wheel + PyTorch CPU index；本机还需 `LD_PRELOAD=libiomp5.so` 与 `TRITON_DEFAULT_BACKEND=cpu`。
- `LLM` 脚本必须有 `if __name__ == "__main__"`（multiprocessing spawn）；CPU 上 `gpu_memory_utilization` 是 host RAM 预算比例，本机取 0.4。
- 启动日志里的 `CPU KV cache size: 135,552 tokens` 可由 `block_size=128`（CPU 解析值；配置类默认是 64）、`36,864 B/token`、1,059 个 block 推导出来；`Maximum concurrency = 135,552 / 256`。
- 证据分三档：`实测`、`源码依据`（v0.35.0 的 `file:line`）、`guided`（GPU/多卡）；GTX 1050 CC 6.1 < 7.5，因此 GPU 内容全部 guided。

## 自我检核

- [ ] 不看笔记，能否说出在“有 NVIDIA 驱动、torch 为 CPU 版”的机器上 `TRITON_DEFAULT_BACKEND=cpu` 解决的是哪个具体调用链？（提示：`gumbel_sample` → `triton.backends.nvidia.driver` → `torch.cuda.current_device`）
- [ ] 给定 layers、kv_heads、head_dim、dtype、block_size、可用内存，能否在纸上算出可容纳的 token 数与请求并发数？
- [ ] 能否解释为什么本课的 GPU 内容全部标 `guided`，而不是“尽量跑跑看”？
- [ ] `gpu_memory_utilization=0.4` 在 CPU 上改变了什么对象？换成 `VLLM_CPU_KVCACHE_SPACE=2` 又改变了什么？
- [ ] 面试式问题：如果一个 vLLM CPU 实例启动时在 warmup 阶段报 `Torch not compiled with CUDA enabled`，你会按什么顺序排查？（先确认 torch 构建 → 再看 Triton driver 选择 → 再看是否有 NV 驱动可见）

## 延伸阅读

- **[vLLM v0.35.0 — CPU x86 安装文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/cpu.x86.inc.md)**
  - **读哪里**：`pre-built wheels` 与 `set LD_PRELOAD` 两段，以及 `requirements` 的 `avx512f (Recommended), avx2 (Limited features)`。
  - **能学到什么 / 关联**：本章第 1、2 步的原始依据；解释为什么本机（AVX2）能跑但会看到 oneDNN 回退，以及 `libiomp5.so` 为什么要预加载。
  - **前提**：读过本章的 Layer 图，知道 wheel 文件名里的 `+cpu` 与 `manylinux` 含义。
- **[vLLM issue #62484 — CPU build fails with 'Torch not compiled with CUDA enabled' in gumbel_sample when an NVIDIA driver is visible](https://github.com/vllm-project/vllm/issues/62484)**
  - **读哪里**：issue 正文的 “Probe output” 与结尾的两个 workaround（`TRITON_DEFAULT_BACKEND=cpu` 或 `CUDA_VISIBLE_DEVICES=""`）。
  - **能学到什么 / 关联**：本章坑 1 的完整根因分析；它同时展示了如何用最小 probe 区分“torch 构建问题”与“Triton 驱动选择问题”。
  - **前提**：知道 `triton.runtime.driver.active` 是什么；否则先读 Triton 课程的 driver 小节。
- **[vLLM v0.35.0 — GPU CUDA 安装文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/getting_started/installation/gpu.cuda.inc.md)**
  - **读哪里**：`Requirements` 一段（compute capability 7.5 or higher）与 `Pre-built wheels` 的 `cu130` 示例。
  - **能学到什么 / 关联**：本章“GTX 1050 不能跑”的依据；也是 Ch 19–24 中 GPU 后端边界（哪类 GPU 支持哪些 kernel）的入口。
  - **前提**：了解 compute capability 与显卡代际的关系。
- **[vLLM v0.35.0 — Environment Variables 文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/env_vars.md)**
  - **读哪里**：`VLLM_CPU_KVCACHE_SPACE`、`VLLM_CPU_OMP_THREADS_BIND`、`VLLM_LOGGING_LEVEL`、`VLLM_ATTENTION_BACKEND` 等条目。
  - **能学到什么 / 关联**：本章只用了其中 3 个变量；这页是后面 Ch 11/28 调参时会回来查的索引。
  - **前提**：能在本机复现本章基线，知道每条变量作用于哪一层。
- **[vLLM V1 用户指南（v0.35.0）](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/usage/v1_guide.md)**
  - **读哪里**：顶部的 V0 弃用公告与 “Differences from V0” 前几节（Chunked Prefill 默认开启、CUDA Graph 显存、logprobs 语义）。
  - **能学到什么 / 关联**：解释日志里 `enable_chunked_prefill=True` 的来历，也告诉读者为什么本课只讲 V1；Ch 03/04 会继续展开。
  - **前提**：听过 V0/V1 的版本 story，或直接按本章读完这段。

环境就绪，KV cache 的第一笔账也算清楚了。下一章先把“自回归推理”这件事从 token 到 logits 走一遍，给 PyTorch 背景一般的读者补齐后面读源码所需的最小模型。

→ [Ch 01 从 Transformer 到自回归推理](./01-inference-basics.md)
