# 练习 A — FMCW 信号处理链（Python → C 定点）

> **目标**：把 Ch 03–07 的 FMCW 物理、range FFT、Doppler FFT、CFAR 与角度维串成一条**能跑、能测、能移植**的处理链：先用 Python/NumPy 写出浮点参考，再把核心运算改成 C 的 Q15/32-bit 定点实现，并用误差预算和回归测试证明两者对得上。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5 + pytest 9.2.0）、`gcc 15.2.0`，Linux x86_64。纯仿真，无雷达硬件，不使用 `arm-none-eabi-gcc`（仅需 Python + host gcc）。本文所有输出均为本机真实运行结果。

## 背景与动机

量产毫米波雷达的一帧数据并不是「直接得到点云」。前端 MMIC 输出的是每个 chirp 上的 ADC 实采样；SoC/MCU 上的 DSP、硬件加速器或软件链依次做：

```
4×RX ADC 采样 (实采样, Q15)
        │
        ▼
per-chirp 去 DC ──► 窗函数 ──► Range FFT ────────► range bin
        │
        ▼
慢时间窗 ──► Doppler FFT + fftshift ────────────► range-Doppler map
        │
        ▼
RX 功率非相干积分 ──► 2D CA-CFAR ──► NMS ───────► 检测 cell
        │
        ▼
该 cell 的 RX 复数快照 ──► Angle FFT + 插值 ────► range / velocity / angle / SNR
```

这条链路在实车上会分给不同硬件：Range/Doppler FFT 可能跑在硬件加速器（HWA）或 DSP，CFAR 在 DSP/向量核，角度估计和点云打包在 MCU/SoC。但无论哪一层，工程师都要能回答三个问题：

- **算法对不对**：peak 位置和物理公式、符号约定一致吗？
- **定点误差多大**：Q15 舍入、窗函数量化、FFT 逐级缩放、CFAR 门限会不会把弱目标吃掉或造出虚警？
- **边界怎么表现**：强目标旁瓣、ADC 削顶、近距 DC、速度模糊、无目标帧时，输出符合预期吗？

这个练习把 Ch 03–07 的公式落成 4 个可复用的交付物：浮点参考、定点 C、测试和可对照的输出格式。你写完的 `practice_a_fixed.c` 就是「没有浮点单元的嵌入式信号链」的缩影。

## 任务规格

### 固定参数

沿用 Ch 03–07 的 77 GHz 车载雷达量级，但把距离维点数取成 256（2 的幂，方便定点 radix-2 FFT）：

| 参数 | 值 | 说明 |
|---|---|---|
| `fc` | 77 GHz | 载频，`λ = c/fc = 3.8934 mm` |
| `B` | 1 GHz | 扫频带宽 |
| `Tc` | 40 µs | 单 chirp 周期；`S = B/Tc = 25 MHz/µs` |
| `Fs` | 10 MHz | ADC 采样率 |
| `N_range` | 256 | 每 chirp 采样点；采样窗 `25.6 µs` |
| `N_chirp` | 64 | 每帧 chirp 数；`T_frame = 2.56 ms` |
| 天线 | 1TX × 4RX | ULA，`d = λ/2`，无 TDM 相位补偿 |
| `Pfa` | `1e-5` | 默认 CFAR 虚警概率 |
| CFAR 窗 | guard `(2,2)`，train `(4,6)` | 2D CA-CFAR，`N_train = 196` |

由此得到的关键刻度（代码里是常量，不是魔法数）：

| 量 | 公式 | 数值 |
|---|---|---|
| Range bin 间隔 | `c·Fs/(2·S·N_range)` | `0.234213 m` |
| 理论距离分辨率（全带宽） | `c/(2B)` | `0.149896 m` |
| 最大无模糊距离 | `c·Fs/(4S)` | `29.979 m` |
| Doppler bin | `λ/(2·N_chirp·Tc)` | `0.760431 m/s` |
| 最大无模糊速度 | `λ/(4·Tc)` | `24.3338 m/s`（87.6 km/h） |
| CFAR 门限因子 | `N·(Pfa^(-1/N)-1)` | `11.8578`（`10.74 dB`） |
| 4 元 ULA 角度 bin | 256 点 angle FFT（零填充） | `sinθ` 步进 `1/128` |

> **注意**：`c/(2B)=0.15 m` 是完整 1 GHz 带宽的理论分辨率；本练习每 chirp 只采 256 点（`25.6 µs`），有效带宽 `B_eff = S·25.6 µs = 0.64 GHz`，所以实际 FFT 网格是 `0.234 m`，Blackman 窗还会把主瓣再展宽一点。验收容差按**实际网格**给，不要拿 `0.15 m` 当 bin 间距。

### 输入格式

Python 端 `simulate_frame()` 生成实数 beat 数据，形状 `(n_rx, n_chirp, n_range) = (4, 64, 256)`，范围 `[-1, 1]`；导出给 C 的二进制格式为：

- 小端 `int16`，按 C 顺序 `[rx][chirp][range]` 连续存放；
- 量化规则：`q = round(clip(x, -1, 1) * 32767)`，共 `4×64×256×2 = 131072` 字节；
- 不含文件头、不含元数据：参数是练习规格的一部分，C 端按固定常量读取。

每个目标的仿真模型（与 Ch 05 一致）：

```
x[n,m,k] = A·cos(2π·f_b·k/Fs + 4π·v·m·Tc/λ + 2π·n·d·sinθ/λ) + DC + noise
f_b = 2·S·r/c
```

约定：**径向速度 `v > 0` 表示目标远离雷达（距离增大）**（慢时间相位斜率为正）；角度 `θ` 为阵列法线起算的方位角，正负对应两侧。

### 输出格式与验收容差

Python 和 C 都输出可解析的文本行（`key=value`）：

```text
FRAME ... detections=N
DET r_bin=<int> d_bin=<int> range_m=<float> velocity_mps=<float> angle_deg=<float> snr_db=<float>
```

`snr_db` 定义为该 cell 功率与 CFAR 训练窗局部噪声均值的比值（dB）：`10·log10(P_cut / P_noise)`，不是前端 ADC 的输入 SNR。

验收阈值（双目标/单目标场景，`Pfa=1e-5`）：

| 量 | 容差 | 说明 |
|---|---|---|
| 距离 | `±0.25 m` | 约 1 个 range bin |
| 速度 | `±0.5 m/s` | 小于 1 个 Doppler bin，符号必须正确 |
| 角度 | `±2°` | 4 元阵角度精度取决于 SNR 与插值 |
| 定点 vs 浮点 | 距离 `±0.05 m`、速度 `±0.10 m/s`、角度 `±0.5°`、SNR `±0.5 dB` | 同一帧输入，比较检测结果 |
| 检测数 | 场景目标数一致；noise-only 为 0，weak 为 0 | 不允许靠调低门限硬凑 |

### 禁止与要求

- Python 参考实现必须是**浮点参考**，但参数、窗函数、CFAR 公式必须可复用、可 import，不能写死场景。
- C 实现必须是**真正的定点链**：range/Doppler FFT、功率、CFAR、寻峰、角度 FFT 都要用整数/定点运算；不能「先用 `double` 算完整条链再截成 `int16`」。允许的浮点只出现在最后输出端的 `asin()`、`log10()` 和文本格式化（不影响检测判定）。
- 必须处理饱和与舍入：`int16` 加/乘饱和到 `[-32768, 32767]`，乘法先进入 `int64`/`int32` 中间量，再 round-to-nearest-even 右移；禁止依赖未定义溢出。
- 必须做 DC 去除（先减每 chirp 均值再加窗），否则 0 m 附近 DC 会顶出假峰（Ch 04）。
- 窗函数、CFAR 参数、Pfa 不能被 C 端硬编码成和 Python 不一致的值；默认参数应与 Python 相同。
- 不能修改 `README.md`、`MEMORY.md`、`user_*.md` 与其他章节；不要留下未实现标记或占位内容。

### 性能与内存要求

- C 程序 `gcc -O2` 编译；本机 x86_64 实测一帧耗时约 `0.01 s`、最大 RSS 约 `3.4 MB`（含 libc；**未做目标 MCU 的 WCET/周期实测**，属 guided）；
- 帧缓冲 `4×64×256×2 B = 128 KiB`；RD 复数图 `4×129×64×2×4 B ≈ 258 KiB`；含检测数组在内静态缓冲约 `700 KiB`，超过 64 KiB SRAM，需要按 RX/range 分块才能上小 MCU（见延伸挑战）；
- 不动态分配大规模内存，不递归；读者应能指出哪些 buffer 可以流式化/复用。

## 期望输出示例

以下输出全部由本机真实运行得到。

Python 三目标默认场景（`T1=(8 m, +7 m/s, -12°)`、`T2=(14 m, -5 m/s, +20°)`、`T3=(22 m, +4 m/s, +4°)`）：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_a_radar.py --scenario demo
```

```text
FRAME scenario=demo rx=4 chirp=64 range=256 pfa=1.0e-05 range_bin_m=0.2342 v_bin_mps=0.7604 vmax_mps=24.33 detections=3
DET r_bin=34 d_bin=41 range_m=7.986 velocity_mps=6.944 angle_deg=-12.01 snr_db=53.67
DET r_bin=60 d_bin=25 range_m=14.019 velocity_mps=-5.048 angle_deg=19.98 snr_db=50.99
DET r_bin=94 d_bin=37 range_m=22.007 velocity_mps=3.936 angle_deg=4.01 snr_db=51.92
```

单目标（9 m, +7 m/s, +12°）：

```text
FRAME scenario=single rx=4 chirp=64 range=256 pfa=1.0e-05 range_bin_m=0.2342 v_bin_mps=0.7604 vmax_mps=24.33 detections=1
DET r_bin=38 d_bin=41 range_m=8.985 velocity_mps=6.945 angle_deg=12.01 snr_db=54.24
```

近距离双目标（8.0 m 与 9.2 m，均 +4 m/s，角度 -15°/+18°）：

```text
FRAME scenario=dual rx=4 chirp=64 range=256 pfa=1.0e-05 range_bin_m=0.2342 v_bin_mps=0.7604 vmax_mps=24.33 detections=2
DET r_bin=34 d_bin=37 range_m=7.986 velocity_mps=3.936 angle_deg=-15.01 snr_db=18.42
DET r_bin=39 d_bin=37 range_m=9.179 velocity_mps=3.936 angle_deg=18.00 snr_db=16.85
```

速度符号（单目标 +8 m/s / -5 m/s）：

```text
FRAME scenario=velocity rx=4 chirp=64 range=256 pfa=1.0e-05 range_bin_m=0.2342 v_bin_mps=0.7604 vmax_mps=24.33 detections=2
DET r_bin=43 d_bin=43 range_m=10.021 velocity_mps=8.017 angle_deg=-10.01 snr_db=51.03
DET r_bin=77 d_bin=25 range_m=18.013 velocity_mps=-5.048 angle_deg=14.99 snr_db=52.53
```

速度模糊（30 m/s 超过 `v_max=24.33 m/s`，折到负半边）：

```text
FRAME scenario=alias rx=4 chirp=64 range=256 pfa=1.0e-05 range_bin_m=0.2342 v_bin_mps=0.7604 vmax_mps=24.33 detections=1
DET r_bin=51 d_bin=8 range_m=11.981 velocity_mps=-18.631 angle_deg=0.01 snr_db=50.55
```

无目标与弱目标（幅度 0.001，低于 `Pfa=1e-5` 门限）：

```text
FRAME scenario=noise rx=4 chirp=64 range=256 pfa=1.0e-05 range_bin_m=0.2342 v_bin_mps=0.7604 vmax_mps=24.33 detections=0
FRAME scenario=weak rx=4 chirp=64 range=256 pfa=1.0e-05 range_bin_m=0.2342 v_bin_mps=0.7604 vmax_mps=24.33 detections=0
```

C 定点程序处理同一帧（先由 Python 导出 `frame_demo.bin`）：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_a_radar.py --scenario demo --export /tmp/frame_demo.bin
gcc -O2 -std=c11 -Wall -Wextra -o /tmp/practice_a_fixed embedded/mmwave_radar/code/practice_a_fixed.c -lm
/tmp/practice_a_fixed /tmp/frame_demo.bin
```

```text
FRAME mode=fixed_q15 rx=4 chirp=64 range=256 pfa=1.0e-05 detections=3
DET r_bin=34 d_bin=41 range_m=7.986 velocity_mps=6.944 angle_deg=-12.01 snr_db=53.66
DET r_bin=60 d_bin=25 range_m=14.019 velocity_mps=-5.048 angle_deg=19.98 snr_db=50.96
DET r_bin=94 d_bin=37 range_m=22.007 velocity_mps=3.936 angle_deg=4.01 snr_db=51.91
```

定点基础算子自检（饱和/舍入）：

```text
SELFTEST sat_add=32767 sat_sub=-32768 sat_mul=32767 sat32=2147483647 rshift(1,1)=0 rshift(3,1)=2 rshift(-1,1)=0 rshift(-3,1)=-2 PASS
```

## 边界输入与行为

| 输入/场景 | 预期行为 | 为什么 |
|---|---|---|
| 无目标（只有噪声 + DC） | CFAR 无检测（本实现 `Pfa=1e-5`，5616 个 valid cell 期望 0.056 个虚警） | `alpha=11.86` 是功率比，噪声超过门限概率极低 |
| 强目标 + 弱目标 | 强目标检出；弱目标可能漏检 | CFAR 是局部自适应，弱目标 SNR 不够时不能承诺检测率 |
| 两目标距离很近（1.2 m） | 两个检测；但 SNR 读数明显下降（约 17–18 dB vs 单目标 54 dB） | 近目标落在彼此训练窗里，CA-CFAR 噪声估计被抬高；必要时换 OS/GO-CFAR 或增大 guard |
| 速度 `30 m/s > v_max` | 折到 `-18.63 m/s`（真实 `-18.67 m/s`） | 单 TX 慢时间采样不足，多普勒混叠；量产要用多 PRF/解模糊或 TDM 设计折中 |
| 距离接近 0 m | 去 DC 后可能被削掉，近距检测变差 | DC 去除相当于高通，`f_b` 接近 0 的目标与 DC 混在一起 |
| 目标幅度和超过 1.0 | ADC 削顶产生互调/谐波假峰 | 实数采样 + 非线性削顶；调试时若看到远超目标数的检测，先查 `frame` 是否被 clip |
| 输入二进制短于 131072 字节 | C 程序返回非 0 并报 `short input` | 固定帧长协议；不要静默处理半帧数据 |
| `Pfa` 非法（≤0 或 ≥1） | C 程序返回非 0 并报 `invalid pfa` | 防止 `pow` 除零/无意义门限 |

## 如果你卡住了

1. **FFT 输出对不上 Python 的 bin**：先确认 Python 用的是 `rfft`（索引 0..128，共 129 个 bin）还是全 FFT；C 端取全 FFT 的前 129 个 bin，且 Doppler 做了 `fftshift`（索引 `d` 对应频率 bin `(d - 32) mod 64`）。把 `fftshift` 写成 `(d + 32) % 64` 或方向反了，会看到速度符号翻转。
2. **定点 SNR 看起来低了很多**：检查 range FFT 是否每级 `/2` 缩放、Doppler FFT 是否**不要**再每级 `/2`。Doppler 若继续缩放，噪声只剩几个 LSB，平方后会被截成 0，CFAR 直接失效；正确做法是 Doppler 用 `int32` 宽状态（Q16.15）承载，不缩放。
3. **角度总是差很多或乱跳**：C 端 angle FFT 后要做 `fftshift`，使索引 `j=0..255` 对应 `sinθ=(j-128)/128`；做完零填充后，4 个 RX 的复数要在同一个 range-Doppler cell 上取，别把 RX 维和 chirp 维搞反。
4. **强目标周围一圈全是检测**：先看功率谱是不是有旁瓣/削顶，再看 CFAR guard 是否把主瓣包进去了。Hann 的 -31 dB 旁瓣在 50 dB 强目标下仍高于噪声 19 dB；本练习选 Blackman（-58 dB）并用 Blackman 窗压低旁瓣，代价是主瓣变宽。
5. **close target 检测到了但 SNR 很低**：这不是 bug，而是 CA-CFAR 的训练窗被邻近目标污染；在测试里用「检测数 + 峰位置」验收，不要用绝对 SNR 与单目标场景比较。

## 实现步骤建议

### Step 1：写 Python 仿真与参数常量

先只做 `simulate_frame()` 和常量表，确认 `range_bin_m`、`v_bin_mps`、`vmax_mps` 与 Ch 03–05 一致。跑 `--scenario single`，检查一帧的幅度不超过 ±1、DC 约为 0.06。

### Step 2：range/Doppler 2D FFT

实现 `range_doppler_map()`：每 chirp 减均值 → Blackman 窗 → `rfft` → 慢时间 Blackman → `fft` → `fftshift`。对 `single` 场景，确认峰值在 `r_bin≈38`、`d_bin≈41`（对应 9 m、+7 m/s）。

### Step 3：CFAR + NMS + 距离/速度估计

实现 `cfar_2d_ca()`（valid 边缘 + 积分图或直接滑窗）和 `nms_peaks()`。用同一组 `guard=(2,2)`、`train=(4,6)` 计算 `N_train=196` 与 `alpha`。用三点功率抛物线插值估计 bin 偏移；不要用 log magnitude 和 power 混着比较，C 端也要同一种插值。

### Step 4：角度维与 SNR

对每个检测 cell 取 4 个 RX 的复数快照，零填充到 256 点做 angle FFT + `fftshift` + 功率抛物线插值，映射 `sinθ=(k+off-128)/128`。SNR 用 `10·log10(P_cut / noise_avg)`，并在输出中保留 `r_bin/d_bin` 方便和 C 对照。

### Step 5：把 core 换成 C 定点并跑回归

先把 `simulate_frame()` 导出为 int16 二进制；C 端按相同几何做 Q15 range FFT（逐级 `/2`）、宽状态 Doppler FFT（不缩放）、int64 功率、整数 CFAR、整数 NMS/插值、angle FFT。最后用 pytest 对照浮点与定点输出，并补饱和/溢出边界测试。

## 完整参考解答

**先自己写一遍再看。** 下面是本练习仓库中的可运行实现位置与关键段落，完整代码在 `embedded/mmwave_radar/code/`：

- `practice_a_radar.py`：参数、仿真、RD/CFAR/DOA、CLI、二进制导出（325 行）
- `practice_a_fixed.c`：Q15/32-bit 定点链（443 行）
- `practice_a_test.py`：7 个 pytest 测试（207 行）

<details>
<summary>点开参考实现（关键代码 + 设计说明）</summary>

### Python：仿真与参数

```python
C = 299_792_458.0
FC_HZ = 77e9
B_HZ = 1e9
TC_S = 40e-6
FS_HZ = 10e6
N_RANGE, N_CHIRP, N_RX = 256, 64, 4
D_LAMBDA = 0.5
SLOPE_HZ_S = B_HZ / TC_S
RANGE_BIN_M = C * FS_HZ / (2.0 * SLOPE_HZ_S * N_RANGE)
V_RES_MPS = LAMBDA_M / (2.0 * N_CHIRP * TC_S)
V_MAX_MPS = LAMBDA_M / (4.0 * TC_S)

@dataclass(frozen=True)
class Target:
    range_m: float
    velocity_mps: float      # + 表示远离（距离增大）
    angle_deg: float
    amplitude: float
```

```python
def simulate_frame(targets, *, noise_sigma=0.02, dc_offset=0.06, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(N_RANGE) / FS_HZ
    m = np.arange(N_CHIRP, dtype=float)
    n = np.arange(N_RX, dtype=float)
    frame = np.full((N_RX, N_CHIRP, N_RANGE), dc_offset)
    for tgt in targets:
        f_beat = 2.0 * SLOPE_HZ_S * tgt.range_m / C
        slow = 4.0 * np.pi * tgt.velocity_mps * m * TC_S / LAMBDA_M
        spatial = 2.0 * np.pi * n * D_LAMBDA * math.sin(math.radians(tgt.angle_deg))
        phase = 2.0 * np.pi * f_beat * t[None, :] + slow[:, None] + spatial[:, None, None]
        frame += tgt.amplitude * np.cos(phase)
    frame += rng.normal(0.0, noise_sigma, size=frame.shape)
    return np.clip(frame, -1.0, 1.0)
```

关键决策：

- **窗口选 Blackman**：Ch 04 对比过 Hann/Blackman 的旁瓣；Hann 的 -31 dB 旁瓣在 50 dB 强目标下会变成高于噪声的假峰，试探 CFAR 会检出几十个旁瓣。Blackman 旁瓣约 -58 dB，本练习的三目标 50 dB 场景能干净地只剩 3 个检测。
- **幅度预算**：多目标总幅度 + DC + 噪声必须留在 ±1 内，否则 `np.clip` 会削顶，削顶的互调会造出假目标（调试时三目标幅度和 1.25 就出现过 24 个检测）。
- 导出 Q15 时用 `round(frame * 32767)` 并裁剪到 int16；C 端收到的就是 ADC 实际能给出的格式。

### Python：RD map、CFAR、角度与检测

```python
W_RANGE = np.blackman(N_RANGE)
W_CHIRP = np.blackman(N_CHIRP)

def range_doppler_map(frame):
    x = frame - frame.mean(axis=2, keepdims=True)
    x = x * W_RANGE[None, None, :]
    rfft = np.fft.rfft(x, axis=2)                  # (rx, chirp, 129)
    rfft = rfft * W_CHIRP[None, :, None]
    rd = np.fft.fft(rfft, axis=1)
    rd = np.fft.fftshift(rd, axes=1)               # 0 Hz → N/2
    return np.transpose(rd, (0, 2, 1))             # (rx, range_bin, doppler_bin)

def power_map(rd):
    return np.sum(np.abs(rd) ** 2, axis=0)         # 4 RX 非相干积分
```

2D CA-CFAR 用积分图做矩形求和；`valid` 边缘策略下只检测拥有完整训练窗的内部 cell：

```python
def cfar_2d_ca(power, *, guard=(2, 2), train=(4, 6), pfa=1e-5):
    R, D = power.shape
    gr, gd = guard
    off_r, off_d = gr + train[0], gd + train[1]
    n_train = (2 * off_r + 1) * (2 * off_d + 1) - (2 * gr + 1) * (2 * gd + 1)
    alpha = n_train * (pfa ** (-1.0 / n_train) - 1.0)
    I = np.zeros((R + 1, D + 1))
    I[1:, 1:] = np.cumsum(np.cumsum(power, axis=0), axis=1)
    # 对每个内部 r：outer = rect(r±off_r, d±off_d)，inner = rect(r±gr, d±gd)
    # noise = (outer - inner) / n_train;  det = power > alpha * noise
```

角度与参数估计：

```python
def estimate_angle_deg(rd_cell, d_lambda=0.5, nfft=256):
    spec = np.fft.fftshift(np.fft.fft(rd_cell, n=nfft))
    p = np.abs(spec) ** 2
    k = int(np.argmax(p))
    off = parabolic_offset(p[k - 1], p[k], p[k + 1]) if 0 < k < nfft - 1 else 0.0
    sin_theta = (k + off - nfft // 2) / (nfft / 2.0) / (2.0 * d_lambda)
    return float(np.degrees(np.arcsin(np.clip(sin_theta, -1.0, 1.0))))
```

`detect()` 的流程：`power_map` → `cfar_2d_ca` → `nms_peaks`（在 mask 内做 5×5 局部最大）→ 对每个峰做 range/Doppler 功率抛物线插值、角度 FFT、SNR 计算。`snr_db = 10·log10(P_cut / noise_avg)`。

### C：Q15 定点链的关键点

C 端把 4×64×256 的 int16 帧读入后，**核心运算全是整数**：

- Q15 基本算子：`sat16`、`sat32`、`rshift_even`（round-to-nearest-even）、`qmul16`、`qmul_wide`；
- Range FFT：`fft_q15()` 每级 `/2`，总缩放 `1/N=1/256`，防止 256 点 FFT 中间溢出；
- Doppler FFT：输入乘以 Blackman 后仍为 Q15，但用 `fft_q15_wide()` 的 `int32` 状态（Q16.15）**不逐级缩放**，乘积走 `int64` 右移 15 位，避免噪声下溢；
- 功率：`sum_rx (re²+im²)` 存 `int64`；CFAR 直接把 `power*32768` 与 `alpha_q15*noise` 做整数比较；
- 角度：对检测 cell 的 4 个 RX 复数做 256 点宽 FFT，`pows[j]` 按 `fftshift` 重排（`k=(j+128)%256`），再映射 `sinθ`；
- 输出端 `asin()`/`log10()` 只用于把整数结果换成角度/ dB 文本。

```c
static int64_t rshift_even(int64_t v, int s) {
    int64_t q = v >> s;                 /* floor(v / 2^s) */
    int64_t r = v - (q << s);
    int64_t half = 1LL << (s - 1);
    if (r > half || (r == half && (q & 1))) q++;
    return q;
}

static int16_t qmul16(int16_t a, int16_t b) {
    return sat16(rshift_even((int64_t)a * (int64_t)b, 15));
}

/* Range FFT：Q15 入/出，每级 /2。Doppler 用 fft_q15_wide()，不缩放。 */
static void fft_q15(int16_t *re, int16_t *im, int n,
                    const int16_t *twr, const int16_t *twi) {
    /* bit reversal ... */
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1, step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < half; k++) {
                int32_t ur = re[i+k], ui = im[i+k];
                int32_t vr = re[i+k+half], vi = im[i+k+half];
                int16_t wr = twr[k*step], wi = twi[k*step];
                int32_t tr = qmul16(vr, wr) - qmul16(vi, wi);
                int32_t ti = qmul16(vr, wi) + qmul16(vi, wr);
                re[i+k]        = sat16(rshift_even((int64_t)ur + tr, 1));
                im[i+k]        = sat16(rshift_even((int64_t)ui + ti, 1));
                re[i+k+half]   = sat16(rshift_even((int64_t)ur - tr, 1));
                im[i+k+half]   = sat16(rshift_even((int64_t)ui - ti, 1));
            }
        }
    }
}
```

CFAR 与门限比较（`alpha_q15 = llround(alpha * 32768)`）：

```c
for (int rb = OFF_R; rb < R_BINS - OFF_R; rb++) {
    for (int d = OFF_D; d < N_CHIRP - OFF_D; d++) {
        int64_t sum = 0;
        for (int rr = rb - OFF_R; rr <= rb + OFF_R; rr++)
            for (int dd = d - OFF_D; dd <= d + OFF_D; dd++) {
                if (rr >= rb - GUARD_R && rr <= rb + GUARD_R &&
                    dd >= d - GUARD_D && dd <= d + GUARD_D) continue;
                sum += power_map[rr][dd];
            }
        int64_t noise = (sum + N_TRAIN / 2) / N_TRAIN;
        cfar_noise[rb][d] = noise;
        cfar_mask[rb][d] = (power_map[rb][d] * 32768 > alpha_q15 * noise);
    }
}
```

Doppler 的 `fftshift` 在写入 `rd_re/rd_im` 时完成：

```c
for (int d = 0; d < N_CHIRP; d++) {
    int k = (d + N_CHIRP / 2) % N_CHIRP;   /* fftshift: 0 Hz 在 d=32 */
    rd_re[rx][rb][d] = re[k];
    rd_im[rx][rb][d] = im[k];
}
```

角度 FFT 后先按 shift 重排再找峰，避免把未 shift 的 DC 当成 `sinθ=-1`：

```c
for (int j = 0; j < N_ANGLE; j++) {
    int k = (j + N_ANGLE / 2) % N_ANGLE;
    pows[j] = (int64_t)re[k] * re[k] + (int64_t)im[k] * im[k];
}
int64_t k_q15 = (int64_t)best * 32768 + off;
int64_t sin_q15 = (k_q15 - 128 * 32768) / 128;
```

**设计说明**：

- **为什么不把 Doppler 也逐级 `/2`**：那样一级级缩完噪声只有 1–2 LSB，平方后几乎全成 0，CFAR 的噪声估计失真；Q16.15 宽状态给噪声留了动态范围，同时仍在 int32 内。
- **为什么用 Blackman 而不是 Hann**：旁瓣决定强目标周围的虚警；Blackman 主瓣更宽但本练习的距离/速度网格足够，双目标 1.2 m ≈ 5 个 bin 仍能分清。
- **为什么 `detect()` 也要做 NMS**：CFAR 会把目标主瓣内多个 cell 标成超过门限，NMS 只留下局部最大，输出才是一目标一条 DET。
- **定点与浮点对齐的结果**：同一帧下两者 range/velocity/angle 基本到 0.01 精度一致，SNR 差 <0.05 dB；主要误差来自 Q15 输入量化、窗/旋转因子量化和逐级舍入。

</details>

## 测试与验收

运行命令：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python -m pytest embedded/mmwave_radar/code/practice_a_test.py -v
```

真实输出（本机）：

```text
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.2.0, pluggy-1.7.0 -- /data/Learning-with-Claude/.scratch/radar-env/bin/python
rootdir: /data/Learning-with-Claude
collecting ... collected 7 items

embedded/mmwave_radar/code/practice_a_test.py::test_single_target_range_velocity_angle PASSED
embedded/mmwave_radar/code/practice_a_test.py::test_two_target_range_resolution PASSED
embedded/mmwave_radar/code/practice_a_test.py::test_velocity_sign_convention PASSED
embedded/mmwave_radar/code/practice_a_test.py::test_velocity_aliasing_beyond_vmax PASSED
embedded/mmwave_radar/code/practice_a_test.py::test_cfar_false_alarm_and_missed_detection_boundary PASSED
embedded/mmwave_radar/code/practice_a_test.py::test_fixed_vs_float_error PASSED
embedded/mmwave_radar/code/practice_a_test.py::test_fixed_saturation_and_overflow PASSED

============================== 7 passed in 0.62s ===============================
```

| 测试 | 输入 | 验证点 |
|---|---|---|
| `test_single_target_range_velocity_angle` | 9 m / +7 m/s / +12° | 单目标距离、速度、角度误差与 SNR |
| `test_two_target_range_resolution` | 8.0 m 与 9.2 m，同 +4 m/s，-15°/+18° | 距离维分辨、两目标各出一个检测 |
| `test_velocity_sign_convention` | +8 m/s 与 -5 m/s | 远离为正、靠近为负，符号不翻转 |
| `test_velocity_aliasing_beyond_vmax` | 12 m，30 m/s（>24.33 m/s） | 速度混叠到 `-18.67 m/s` 附近 |
| `test_cfar_false_alarm_and_missed_detection_boundary` | 20 帧复高斯噪声 + 阈值上下 10% + noise/weak/strong 场景 | 实测 Pfa 在目标量级、上下边界检出/漏检正确 |
| `test_fixed_vs_float_error` | 5 个场景同帧喂 Python/C | 检测数一致；距离/速度/角度/SNR 在定点误差预算内 |
| `test_fixed_saturation_and_overflow` | `--selftest` + 满量程 DC/Nyquist 帧 | 饱和、舍入、int32 钳位与不崩溃 |

额外手工验收（可选）：

```bash
# 确认导出二进制大小与定点输出
.scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_a_radar.py --scenario demo --export /tmp/frame_demo.bin
ls -l /tmp/frame_demo.bin          # 应为 131072 字节
/tmp/practice_a_fixed --selftest
/tmp/practice_a_fixed /tmp/frame_demo.bin
```

## 延伸挑战（加分）

1. **改成 1TX×8RX 或 2TX×2RX TDM**：把 `N_RX` 扩到 8，或实现 2TX TDM 的慢时间相位补偿（Ch 05 的 `4πvTc/λ`），观察 `v_max` 减半、角度分辨率变好的取舍。
2. **换 OS-CFAR / 2D GO-CFAR**：在 `dual` 或多目标场景里比较 CA 与 OS 的噪声估计与漏检；把 CFAR 窗口参数化并重新标定 `alpha`。
3. **定点误差预算实验**：把 Q15 输入改成 Q12/Q10，或把 Blackman 系数截成 8 bit，画 range/velocity/angle 误差随量化位数的变化；用同一个 pytest 参数化。
4. **把 C 链拆成流式分块**：不保存整帧 `4×129×64` RD map，而是按 chirp 流式做 range FFT、按 range bin 缓存 64 个 chirp 做 Doppler/CFAR；把静态缓冲压到 64 KiB 以内。
5. **加入 range/Doppler 维的 TDM 多普勒模糊解算**：对 30 m/s 目标用两个不同 chirp 间隔的帧做余数/CRT 解模糊，验证符号和真实速度。

## 自我检核

- [ ] 能不看代码解释：为什么 range FFT 要每级 `/2`，而 Doppler FFT 反而不缩放？
- [ ] 能说出 `r_bin=34`、`d_bin=41` 分别怎么映射到 8 m、+7 m/s，`d_bin=8` 为什么对应负速度？
- [ ] 能解释 `Pfa=1e-5` 时 `alpha=11.8578` 的来历，以及为什么不能把 `alpha` 当成 `Pfa`。
- [ ] 能解释为什么本练习用 Blackman 而不是 Hann，以及旁瓣/主瓣/分辨率之间的取舍。
- [ ] 能说出 C 定点链里哪些量用了 Q15、哪些用了 int32/int64，饱和和 round-to-nearest-even 分别发生在哪里。
- [ ] 能根据 `dual` 场景 SNR 明显低于 `single` 的现象，解释 CA-CFAR 训练窗被邻近目标污染的原因，并提出至少一种改法。

这条链跑通后，你已经具备「从 ADC 帧到点云检测」的完整可验证参考；下一步可以读 Ch 08 把检测点云接入聚类/跟踪，或读 Ch 29 继续做定点性能与误差预算。

→ [Ch 08 点云、聚类与跟踪](./08-tracking-and-pointcloud.md)
