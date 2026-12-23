# Ch 05 — 速度维处理

> **目标**：理解慢时间（slow-time）相位如何把「距离」变成「距离 + 速度」，能独立推导并验证速度分辨率、最大无模糊速度与 TDM MIMO 的多普勒相位，能读懂并修改 range-Doppler 处理脚本。

> **环境**：Python 3.14.4 + NumPy 2.5.5（`.scratch/radar-env/bin/python`），Linux x86_64；纯仿真，无雷达硬件。本章不依赖 `arm-none-eabi-gcc` 或 `qemu-system-arm`。

## 为什么需要这个？

Ch 04 的距离 FFT 把每个 chirp 的 beat 信号变成距离轴。问题是：**同一个距离 bin 里可能有两个速度不同的目标**——前车在减速、旁边车道的车在超车，它们的回波在距离上重叠，距离 FFT 完全分不开。更早的雷达靠 MTI（动目标显示）只回答「有没有东西在动」，量不出速度。

FMCW 的解决办法是多发几个 chirp：每个 chirp 内部重复同样的距离测量，但目标在相邻 chirp 之间移动了一小段距离，回波相位因此旋转。把同距离 bin 的复数结果按 chirp 排成慢时间序列再做一次 FFT，速度就变成了可分辨的维度。这一步同时决定了三件事：

- 能不能区分同距离、不同速度的目标；
- 速度分辨率够不够（例如 0.76 m/s 还是 0.19 m/s）；
- 最大无模糊速度够不够（高速公路上 Relative speed 超过 100 km/h 很常见）。

后面 Ch 06 的角度估计、Ch 07 的 CFAR、Ch 08 的跟踪都建立在 range-Doppler map 之上。速度符号或相位校准错了，角度和跟踪也会跟着错。

## 先建立直觉

先看一个 frame 的维度：

```
一个 frame = N_chirp 个 chirp，每个 chirp 采 N 个 ADC 样本
                fast time (每 chirp 内, 采样间隔 1/Fs)
                      ───────────────────────────────▶
               ┌──────────────────────────────────────┐
  chirp 0      │  s[0,0]  s[0,1] ... s[0,N-1]         │
  chirp 1      │  s[1,0]  s[1,1] ... s[1,N-1]         │  slow time
  ...          │  ...                                 │  (chirp 间隔 Tc)
  chirp M-1    │  s[M-1,0] ...       s[M-1,N-1]       │
               └──────────────────────────────────────┘
                      │
                      │ 对每行做 range FFT（快时间）
                      ▼
               距离轴 N 个 bin
                      │
                      │ 对同一距离 bin 跨 chirp 做 Doppler FFT（慢时间）
                      ▼
               range-Doppler map：每个 cell = (距离, 速度)
```

把每个距离 bin 想象成一根「旋转的指针」：

```
静止目标（v=0）：      每个 chirp 的相位相同
  chirp 0   ●
  chirp 1   ●         慢时间序列恒定 → Doppler 在 0 m/s
  chirp 2   ●

远离雷达的目标（v>0）：每过一个 chirp，相位多转 +Δφ = 4π v Tc / λ
  chirp 0   ↗
  chirp 1     →      慢时间序列是复正弦 → Doppler 峰在 +v
  chirp 2       ↘

靠近雷达的目标（v<0）：相位反方向转 -Δφ
  chirp 0   ↖
  chirp 1     ←      Doppler 峰在 -v
  chirp 2       ↙
```

关键参数先钉死（与 Ch 00、Ch 03、Ch 04 一致）：

| 参数 | 数值 | 说明 |
|---|---|---|
| 载频 `fc` | 77 GHz | `λ = c/fc ≈ 3.896 mm` |
| 扫频带宽 `B` | 1 GHz | 距离分辨率 `c/(2B) ≈ 0.15 m` |
| 调频斜率 `S` | `B/Tc = 2.5e13 Hz/s` | `Tc = 40 us` |
| ADC 采样率 `Fs` | 10 MHz | 每 chirp `N = 400` 点 |
| chirp 数 `N_chirp` | 64 | 一个 frame 的慢时间长度 |
| frame 时长 `T_frame` | `T_frame = N_chirp · Tc = 64 × 40 us = 2.56 ms` | 决定速度分辨率 |
| 速度分辨率 `v_res` | `λ/(2 T_frame) ≈ 0.760 m/s` | `1/T_frame` 对应的 Doppler bin |
| 最大速度 `v_max` | `λ/(4Tc) ≈ 24.33 m/s`（87.6 km/h） | 单 TX，无模糊范围 ±v_max |

## 从 chirp 到 frame：慢时间与相位

设目标初始距离为 `R`、径向速度 `v`（本章约定 `v > 0` 表示远离雷达），目标在慢时间 `m` 时刻的距离是 `R + v m Tc`。FMCW 的 beat 信号可写成：

```
s(m, t) = A · cos( 2π f_b t + 4π v m Tc / λ + φ0 )
f_b = 2 S R / c
```

其中 `f_b` 是快时间 beat 频率，`4π v m Tc / λ` 是慢时间相位。相邻 chirp 的相位增量是：

```
Δφ = 4π v Tc / λ = 2π f_D Tc
f_D = 2 v / λ
```

对每个 chirp 做 range FFT 后，目标所在距离 bin 的复数值为 `A' exp(j(4π v m Tc/λ + φ0))`。再沿 `m` 做 FFT，峰值出现在：

```
f_D = 2v/λ  →  k = f_D · T_frame = (2v/λ) · (N_chirp Tc) = v / v_res
```

所以速度轴上的 bin 间隔就是 `v_res = λ/(2 T_frame)`。注意 `v_res` 只取决于 `T_frame`，不取决于窗函数；窗函数只改变主瓣宽度和旁瓣。

### 处理步骤（脚本里的顺序）

1. **逐 chirp 去 DC**：`x = beat - mean(beat, axis=fast_time)`。ADC 的 DC offset 会泄漏到零多普勒附近，Ch 04 已经示范过去均值。
2. **快时间加窗**：`x *= hann(N)`，压低距离旁瓣。
3. **range FFT**：`rfft(x, axis=1)`，得到 `(N_chirp, N_range)` 的复数矩阵。
4. **慢时间加窗**：对每个距离 bin 的 64 个 chirp 乘 Hann 窗。
5. **Doppler FFT**：`fft(rd, axis=0)`，再 `fftshift` 把零速度移到中间。
6. **取幅度并找峰**：`|RD|` 上做 2D 局部极大值，必要时用对数幅度的抛物线插值细化。

## 仿真：三目标 range-Doppler map

脚本在 `embedded/mmwave_radar/code/05_doppler_fft.py`，直接运行：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/05_doppler_fft.py
```

设置三个目标：`15 m, +8 m/s`、`24 m, -12 m/s`、`24 m, +5 m/s`。后两个在同一距离 bin 的不同速度上，用来观察 Doppler 维如何把它们分开。实测输出：

```text
== range-Doppler map（3 目标：15m +8m/s, 24m -12m/s, 24m +5m/s）==
rd_shape=(201, 64)  range_bin=0.1499 m  v_bin=0.7604 m/s
v_max_single_tx=24.33 m/s (87.6 km/h)
peak1: r_bin=100 d_bin=43 range= 15.00 m v=  +8.00 m/s mag=2708.0
peak2: r_bin=160 d_bin=16 range= 24.00 m v= -11.99 m/s mag=2418.9
peak3: r_bin=160 d_bin=39 range= 24.00 m v=  +4.99 m/s mag=1668.9
same_data_with_ifft_first_peak_v=-8.00 m/s (符号翻转)
```

三个峰都落在真值上：

- `15 m` 对应 `r_bin = 15 / 0.1499 ≈ 100`，`+8 m/s` 对应 `k = 8 / 0.7604 ≈ 10.5`，`fftshift` 后的索引在 `32 + 10.5 ≈ 42.5`，实测 `d_bin = 43`，插值后 `+8.00 m/s`。
- `24 m` 对应 `r_bin = 24 / 0.1499 ≈ 160`，两个目标在距离维重叠，但速度分别是 `-12 m/s` 和 `+5 m/s`，在 Doppler 维分成两个峰。
- 最后一个 `mag` 较小是因为目标幅度设为 0.6，且慢时间 Hann 窗有相干增益损失；这不影响峰值位置。

### 速度分辨率与最大速度

脚本第二段实测：

```text
== 速度分辨率、盲速与 TDM 折中 ==
single-TX: n_chirp=64 T_frame=2.56 ms v_res=0.760 m/s v_max=24.33 m/s
TDM 2TX (32 loops): T_frame=2.56 ms v_res=0.760 m/s v_max=12.17 m/s (43.8 km/h)
TDM 3TX (21 loops): T_frame=2.52 ms v_res=0.773 m/s v_max=8.11 m/s (29.2 km/h)
TDM 4TX (16 loops): T_frame=2.56 ms v_res=0.760 m/s v_max=6.08 m/s (21.9 km/h)
v_true=+30.00 m/s -> aliased_est=-18.66 m/s (analytic_wrap=-18.67)
```

读法：

- `v_res` 随 `T_frame` 变长而变小；`T_frame` 由 `N_chirp × Tc` 决定。要更细的速度分辨率，就发更多 chirp 或更长 chirp，代价是 frame 延迟和内存增加。
- 最大无模糊速度 `v_max = λ/(4Tc)` 只取决于相邻 chirp 的间隔 `Tc`。**增加 `N_chirp` 不会提高 `v_max`**，因为慢时间采样率是 `1/Tc`，不是 `1/T_frame`。
- TDM MIMO 让每个 TX 轮流发 chirp，等效采样间隔变成 `N_TX × Tc`，所以 `v_max` 缩小为 `1/N_TX`。2TX 时只有 43.8 km/h，高速场景必须注意折叠。
- 30 m/s 超过单 TX 的 `v_max = 24.33 m/s`，真实目标被折到 `30 - 2×24.33 ≈ -18.66 m/s`，与仿真峰完全一致。这就是速度模糊（velocity aliasing）。

### 速度符号约定

同一份数据，处理链里的 FFT 方向不同，速度符号就会翻。脚本特意把同一个 `rd` 用 `ifft` 处理，第一峰从 `+8.00` 变成 `-8.00`：

```text
same_data_with_ifft_first_peak_v=-8.00 m/s (符号翻转)
```

在一个项目里必须把符号链固定下来，推荐做法：

1. 时域模型写清楚：`beat = cos(2π f_b t + 4π v m Tc/λ)`，`v > 0` 远离（距离增大）；
2. range FFT 用 `rfft`，慢时间 FFT 用 `fft`（不是 `ifft`），`fftshift` 后正频率在右半边；
3. 在算法接口/协议层显式声明「正速度 = 远离」还是「正速度 = 靠近」，不要靠命名猜。

## TDM MIMO 与多普勒偏移

TDM（Time Division Multiplexing）MIMO 让多个 TX 轮流发射，例如 TX0 在偶数 chirp、TX1 在奇数 chirp。这样做可以在接收端拼出 `N_TX × N_RX` 的虚拟阵列（Ch 06），但引入两个速度相关的问题：

1. **盲速缩小**：等效慢时间间隔是 `N_TX Tc`，`v_max` 变成 `λ/(4 N_TX Tc)`。
2. **TX 之间的多普勒相位**：TX1 比 TX0 晚 `Tc` 发射，同一目标在 TX1 上的回波多走了 `4π v Tc/λ` 的慢时间相位。如果不补偿，这个相位会被误当成阵列相位，直接污染角度估计。

脚本实测 `v = 10 m/s, Tc = 40 us`：

```text
== TDM MIMO 多普勒相位偏移与补偿（v=+10 m/s, Tc=40us）==
dphi_per_one_chirp=1.2910 rad (73.97 deg)
tx1_minus_tx0_phase_mean=+73.97 deg  residual_after_comp=8.142e-13 deg
```

补偿方法：先从 Doppler 维估计速度 `v_hat`，算出 `Δφ_hat = 4π v_hat Tc/λ`，再把 TX1 的 chirp 乘以 `exp(-j Δφ_hat)`。补偿后残差可以做到数值精度量级。注意两点：

- 补偿用的是**估计速度**，速度有误差，角度就会残留偏差。Ch 06 的仿真里，不补偿时 15° 目标被估成 17.30°；补偿后回到 15.00°。
- 补偿要在形成虚拟阵列或做角度 FFT **之前**，按 TX/慢时间索引做，而不是事后对角度谱平移。

## 窗函数与峰值

慢时间加窗影响 Doppler 维的主瓣宽度、旁瓣和离格损失。脚本用 10.5 bin 的单音、1024 点过采样实测（`offbin_loss_dB` 是 64 点 FFT 网格上的 scalloping loss）：

```text
== Doppler 窗函数对比（单音 10.5 bin，1024 点过采样）==
window    3dB_width_bins   PSL_dB offbin_loss_dB
rect                0.94   -13.26          -3.92
hann                1.44   -31.50          -1.38
hamming             1.31   -42.48          -1.72
blackman            1.69   -58.14          -1.06
```

怎么选：

- **矩形窗**主瓣最窄（0.94 bin），但 PSL 只有 -13.26 dB，强目标的旁瓣会掩盖邻近速度上的弱目标；离格损失也最大（-3.92 dB）。
- **Hann** 把 PSL 压到 -31.50 dB，代价是主瓣展宽到 1.44 bin。日常处理默认 Hann 是合理的折中。
- **Hamming** PSL 更低（-42.48 dB），主瓣 1.31 bin，适合对旁瓣要求高的场景；Blackman 的主瓣最宽（1.69 bin），速度相近的两个目标更容易糊在一起。
- 窗函数有相干增益损失（`sum(w)/N`），如果下游要用绝对幅度/RCS，需要把窗增益补偿回去；如果只看峰值位置和相对门限，CFAR 会自己估计噪声，不必单独补。

## 底层机制：它是怎么运作的？

把数字代进 bin 映射，输出就完全可解释：

- 快时间：`Fs = 10 MHz`，`N = 400`，频率 bin 间隔 `10 MHz / 400 = 25 kHz`。距离换算是 `r = c f_b / (2S)`，所以 `range_bin = c × 25 kHz / (2 × 2.5e13) = 0.1499 m`。15 m → `100.06` bin，24 m → `160.10` bin。
- 慢时间：`N_chirp = 64`，`T_frame = 2.56 ms`，Doppler bin 间隔 `1/T_frame = 390.625 Hz`。速度换算 `v = λ f_D / 2`，所以 `v_bin = 0.003896 × 390.625 / 2 = 0.7604 m/s`。
- `fftshift` 后，Doppler 轴索引 `d ∈ [0, 63]` 对应 `k = d - 32`，速度 `v = k × 0.7604 m/s`。`+8 m/s` 的 `k = 10.52`，落在 `d = 42.52` 附近；仿真峰在 `d = 43`，抛物线插值拉回 `+8.00 m/s`。
- 相参积累：沿慢时间对 64 个 chirp 做 FFT，理论上把白噪声下的 SNR 提高 `10 log10(64) ≈ 18.1 dB`（未计窗损失）。这就是为什么弱目标在距离 FFT 里看不见、做完整 frame 的 Doppler 积累后能看见。
- 距离徙动：`v = 30 m/s` 在一个 frame 内移动 `30 × 2.56 ms = 0.0768 m`，约 `0.51` 个距离 bin。低速时影响小；高速或超长 frame 时目标会跨距离 bin，需要更短 frame、Keystone 变换或距离徙动补偿。
- 实时预算：`64 × 400` 复数样本/RX，8 个 RX 约 20 万复数/帧；frame 周期 2.56 ms。雷达 SoC 通常用 HWA/SPT 做 2D FFT（Ch 31），DSP 做后续检测，MCU 做控制与通信；ping-pong buffer 让下一帧采集和当前帧处理重叠（Ch 14、Ch 20）。

## 对比与取舍

| 选择 | 得到 | 代价 | 适用场景 |
|---|---|---|---|
| 增加 `N_chirp` | `v_res` 更细、积累增益更高 | `T_frame`/延迟/内存增加；距离徙动风险 | 需要区分近距离速度差的目标 |
| 增大 `Tc` | `v_max` 提高（`λ/(4Tc)`） | 斜率 `S=B/Tc` 变小、带宽/扫频时间约束变化 | 高速场景需要更大无模糊速度 |
| TDM 增加 `N_TX` | 虚拟孔径/角度分辨率提高 | `v_max` 按 `1/N_TX` 下降、需要相位补偿 | 角度分辨率优先且速度范围可控 |
| 矩形窗 | 主瓣窄 | 旁瓣高（-13.26 dB），弱目标被强目标旁瓣掩盖 | 目标稀疏、对分辨率极敏感 |
| Hann 窗 | 旁瓣低（-31.50 dB） | 主瓣展宽 1.44 bin、相干增益损失 | 通用 FMCW 处理默认 |
| 只做单 frame | 延迟低、实现简单 | 无法解速度模糊；丢帧无历史 | 低速短距、资源紧张 |
| 多帧/多 PRF 解模糊 | 扩展无模糊速度 | 复杂度、延迟、数据关联难度上升 | 高速 ADAS、长距雷达 |

## 踩雷集锦

1. **速度符号约定**
   - 错误直觉：「FFT 出来的正频率就是靠近（或远离），各模块不用再对」。
   - 正确认识：符号由 beat 相位模型、FFT/IFFT 方向、是否 `fftshift`、以及厂商输出定义共同决定。同一份数据用 `ifft` 会把 `+8.00 m/s` 变成 `-8.00 m/s`。在接口文档里写死正方向，并在单元测试里固定一个已知速度目标做回归。

2. **PRF / 速度模糊**
   - 错误直觉：「`v_res = 0.76 m/s`，所以雷达能测任意速度」。
   - 正确认识：分辨率不是量程。无模糊范围是 `±λ/(4Tc) = ±24.33 m/s`（单 TX），30 m/s 会折到 -18.66 m/s；TDM 2TX 进一步减半到 ±12.17 m/s（43.8 km/h）。高速场景要用更短 `Tc`、多 PRF/多 frame 解模糊，或在系统层限制目标速度假设。

3. **窗函数影响**
   - 错误直觉：「加窗只是让图好看，或者窗越窄越好」。
   - 正确认识：Hann 把 PSL 从 -13.26 dB 降到 -31.50 dB，但 3 dB 主瓣从 0.94 bin 展宽到 1.44 bin；窗改变了峰值幅度（相干增益）和离格损失，不能用加窗后的幅度直接和未加窗的绝对门限比较。先明确要压旁瓣还是保分辨率，再选窗。

4. **TDM 相位校准**
   - 错误直觉：「TDM MIMO 把 TX 的 chirp 拼起来就是虚拟阵列，直接做角度 FFT」。
   - 正确认识：TX1 比 TX0 晚 `Tc`，多出 `4π v Tc/λ` 的多普勒相位。`v=10 m/s, Tc=40 us` 时是 73.97°；不补偿会把 15° 目标推到 17.30°（Ch 06 实测）。必须用速度估计先补偿，再形成虚拟阵列；速度估计误差会传播成角度偏差。

5. **忽略静止杂波与 MTI 直觉**
   - 错误直觉：「Doppler 做完就只剩目标，零速度附近不用管」。
   - 正确认识：静止杂波、护栏、地面回波集中在 `v≈0` 附近，强杂波的旁瓣会污染邻近速度 bin。实际系统会在 Doppler 维做高通/MTI、剔除零多普勒附近 cell，或加窗压低旁瓣；但 MTI 也会削弱低速目标，需要和检测策略一起评估（Ch 07）。

## 进阶：再往深一层

- **MTI 与杂波图**：一阶 MTI 用相邻 chirp 相减 `H(z) = 1 - z^-1`，在零频处形成零点，抑制静止杂波；代价是低速目标也衰减。多普勒滤波器组（Doppler filter bank）比单纯 MTI 保留速度信息；实际雷达把 Doppler FFT 当作一组窄带滤波器，再加 CFAR。
- **解速度模糊**：多 PRF / stagger PRF、Chinese Remainder Theorem、多 frame 联合估计；也可以用 TDM 之外的 MIMO 波形（DDM、相位编码）降低盲速损失，但会引入分离/解码和相位噪声问题。
- **距离徙动与长 frame**：高速目标在长 `T_frame` 内跨距离 bin，导致 Doppler 峰展宽/分裂；可用 Keystone、分段 frame 或距离-速度联合估计。
- **TDM 相位误差传播**：补偿用 `v_hat`，角度误差约与 `Δv` 成正比；高精度角度需要高精度速度估计或联合估计。Ch 09 的通道相位校准也必须在 TDM 补偿之前/之后明确顺序，否则误差叠加。
- **硬件实现**：2D FFT 在 HWA/SPT 上按矩阵转置分块做；慢时间窗、fftshift、峰值搜索都可以流水线化；内存布局和 cache/DMA 对齐会影响能否在 2.56 ms 内完成（Ch 14、Ch 29、Ch 31）。

## 动手练习

1. 修改 `05_doppler_fft.py` 的目标列表，加入一个 `v = +30 m/s` 的目标，分别用 `N_chirp = 32/64/128` 运行，记录估计速度与理论折叠值 `((v+v_max) mod (2v_max)) - v_max`。解释为什么 `N_chirp` 改变不影响折叠结果。
2. 把 Doppler 窗从 Hann 改成矩形窗，构造两个同距离、速度相差约 1 m/s 的目标（例如 `+8.0` 与 `+9.2 m/s`），比较峰值分离和旁瓣；再换成 Blackman，记录主瓣宽度变化。
3. 在脚本里实现从 `mag` 估计 `v_hat` 后再补偿 TX1 相位，给速度估计加 ±0.2 m/s 的误差，分别观察角度偏差（可调用 Ch 06 的 angle FFT 函数）。验证补偿残差随速度误差的变化。
4. 设计参数：要求 `v_max ≥ 200 km/h` 且 `v_res ≤ 0.5 m/s`，载频 77 GHz，`N_chirp` 与 `Tc` 各自受 frame 延迟 ≤ 5 ms 约束。列出可行组合，并说明 TDM 2TX 下能否同时满足；如果不能满足，提出系统级折中。

<details>
<summary>练习提示与验收标准</summary>

- 第 1 题：先手算 `T_frame` 与 `v_res`，再对照脚本输出；折叠公式只依赖 `v_max = λ/(4Tc)`。
- 第 2 题：观察 Hann 的主瓣变宽与 PSL 下降；两个峰是否能分开取决于主瓣宽度和窗类型，不要只看峰值高度。
- 第 3 题：补偿公式为 `x[TX1] *= exp(-j 4π v_hat Tc/λ)`；记录 `v_hat` 偏差与角度偏差的方向关系。
- 第 4 题：`v_max ≥ 55.6 m/s` 要求 `Tc ≤ λ/(4×55.6) ≈ 17.5 us`；再结合 `v_res` 计算 `T_frame` 与 `N_chirp`，检查 5 ms 延迟和 TDM 损失。

</details>

## 本章重点整理

- 一个 frame 是 `(N_chirp, N_samples)` 的 2D 数据；快时间 FFT 给距离，慢时间 FFT 给速度。
- `v_res = λ/(2 N_chirp Tc)`，`v_max = λ/(4Tc)`（单 TX）；TDM 后 `v_max` 按 `1/N_TX` 缩小。
- 慢时间相位 `Δφ = 4π v Tc/λ`，TDM 的 TX 间相位必须用估计速度补偿。
- range-Doppler 峰位置要能和 bin 公式对上：`range_bin = 0.1499 m`，`v_bin = 0.7604 m/s`（本章参数）。
- 窗函数在主瓣宽度、PSL、离格损失之间取舍；Hann 是通用折中，但会带来相干增益损失。
- 符号约定必须从相位模型到接口层统一，并用已知目标做回归测试。
- 高速度/长 frame 要考虑速度模糊、TDM 盲速和距离徙动。

## 自我检核

- [ ] 不看公式，能画出「chirp 内快时间 FFT → 跨 chirp 慢时间 FFT」的数据流图，并标出 `T_frame` 在哪里起作用。
- [ ] 能解释为什么 `N_chirp` 加倍让 `v_res` 变细，却不让 `v_max` 变大。
- [ ] 给定 `v = +30 m/s` 和 `v_max = 24.33 m/s`，能口算出折叠后的速度和它落在哪个 Doppler bin。
- [ ] 能说出 TDM MIMO 为什么会让 `v_max` 变小，以及 73.97° 的相位差是怎么算出来的。
- [ ] 能比较矩形窗和 Hann 窗的 PSL、主瓣宽度、离格损失，并说明在什么情况下选哪一个。
- [ ] 如果同事说「FFT 正频率就是靠近」，你会用哪一步实验和哪条相位公式反驳？
- [ ] 能说出 range-Doppler map 之后为什么要做 CFAR，而不是直接对所有 cell 设固定门限。

## 延伸阅读

- **TI 应用报告 SWRA581B**（[PDF](https://www.ti.com/lit/an/swra581b/swra581b.pdf)）
  - 读什么：range/velocity/angle 估计与 FMCW 信号链相关章节，重点看 chirp/frame 参数与 range-Doppler 处理流程。
  - 能学到什么：把本章的公式对应到 TI mmWave 器件的实际参数命名（chirp、frame、ADC samples、Doppler FFT）。
  - 前提知识：Ch 03 的 beat frequency 与 Ch 04 的 range FFT。
- **TI 白皮书 SPYY005**（[PDF](https://www.ti.com/lit/wp/spyy005/spyy005.pdf)）
  - 读什么：FMCW 基础与 chirp 时序部分，配合本章的慢时间相位图看。
  - 能学到什么：更短的直觉版 FMCW 推导，适合在进入 TDM/MIMO 前巩固「为什么相位随距离和速度变化」。
  - 前提知识：复数相位、正弦信号与 FFT。
- **Merrill I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001**
  - 读什么：CW and Frequency-Modulated Radar、MTI and Pulse Doppler Radar 两章，重点看多普勒处理、盲速和 MTI 的动机。
  - 能学到什么：雷达系统层面的速度模糊、PRF 选择与 MTI 取舍，补足本章偏信号处理的视角。
  - 前提知识：Ch 03 的 FMCW 原理与基本傅里叶变换。
- **Jian Li, Petre Stoica, "MIMO Radar with Colocated Antennas", *IEEE Signal Processing Magazine*, 2007**
  - 读什么：TDM/colocated MIMO 与虚拟阵列的章节，重点看波形正交性与虚拟孔径。
  - 能学到什么：为什么 TDM 会牺牲盲速、虚拟阵列如何形成，为 Ch 06 的角度维做铺垫。
  - 前提知识：阵列信号处理基础（或先读 Ch 06 的 ULA 部分）。

速度维把「距离」扩展成「距离-速度」，下一章把接收天线阵列加进来，得到角度维，并把 TDM 拼成虚拟阵列。

→ [Ch 06 角度维与 MIMO](./06-angle-mimo.md)
