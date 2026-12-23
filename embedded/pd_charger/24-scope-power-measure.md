# Ch 24 — 示波器、功率与纹波测量

> **目标**：掌握 PD 充电器测量链：差分探头的 CMRR/衰减/量程、纹波 Vpp 与 AC RMS、负载瞬态压降与恢复、效率、PF/THD、BMC 位时间、测量带宽/采样率/存储深度；运行 `embedded/pd_charger/code/24_scope_power.py` 复现 `vpp=114.02mV, ac_rms=39.3mV`、`droop=180mV` 对模型 `177.66mV`（1.32%）、效率 `94.63%`、PF `0.8211` / THD `33.54%`、BMC `3.7037µs/270kbps`。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4），本章脚本 [`code/24_scope_power.py`](./code/24_scope_power.py)，只依赖标准库 `math` 与 [`code/pd_core.py`](./code/pd_core.py) 的 `bmc_encode()`。脚本输出全部来自**确定性合成波形/解析模型**；真实示波器测量、差分探头负载效应、电子负载瞬态、功率分析仪 PF/THD 和 BMC 边沿抖动均属于 `guided`，需要仪器与样机验证。

## 为什么需要这个？

PD 充电器的“能握手”与“能稳定供电”是两件事。协议看的是消息，硬件还要回答：

- **VBUS 纹波有多大？** 300kHz 开关纹波叠加 600kHz 谐波，会不会让后级设备或 PD 采样误判？
- **负载一跳变，VBUS 掉多少？** 20V/3.25A 从轻载切到重载，输出电容 ESR、容值和环路响应各贡献多少压降？多久恢复？
- **65W 输出要消耗多少输入功率？** 效率 94% 意味着 4W 损耗，散热和温升能不能承受？
- **AC 侧 PF/THD 怎么样？** 非线性负载电流谐波会拉低功率因数，影响能效与前端设计。
- **BMC 位时间对不对？** 270kbps 对应 3.7037µs/bit，示波器/探头带宽和采样率不够时，看起来“有波形”但测不准。
- **存储深度够不够？** 采样率 × 捕获窗口超过示波器内存时，仪器会降采样或缩短窗口，导致纹波/瞬态漏抓。

这些测量必须分清“合成模型能算什么”和“真实仪器能证明什么”。本章脚本用确定性波形验证公式和统计口径；真实探头负载、共模、地弹、带宽限制、校准和不确定度，必须在台架上用仪器确认（`guided`）。

## 先建立直觉

### 直觉 1：测量链每一级都会改变结果

```text
DUT VBUS ─► 探头/衰减 ─► 示波器前端 ─► ADC/采样 ─► 存储深度 ─► 数学统计
            CMRR/衰减    带宽/量程      fs/量化     窗口/触发    Vpp/RMS/PF
任何一级不足，测到的都不是理想 VBUS，而是“测量系统的假象”
```

- **探头**：差分探头抑制共模，衰减比把高压变小；但探头有输入电容、有限 CMRR（随频率下降）、最大差分/共模电压限制。
- **示波器前端**：带宽限制上升时间；垂直量程影响量化；AC/DC 耦合和偏置影响纹波读数。
- **采样**：采样率不足会混叠；触发和插值会影响峰值/边沿；高采样率需要足够存储深度。
- **数学**：Vpp 对噪声/尖峰极敏感；AC RMS 对窗口和谐波敏感；效率/PF/THD 需要同步 V/I 和正确的通道带宽。

### 直觉 2：差分探头不是“两个单端探头相减”

```text
V_diff = V+ - V-；V_cm = (V+ + V-)/2；输出 = (V_diff + V_cm/CMRR_linear)/attenuation
CMRR_dB = 20 log10(CMRR_linear)：60dB→1000×（1V 泄漏 1mV）；80dB→10000×（0.1mV）
```

测 20V VBUS 时，VBUS 对地本身有很大的共模摆幅和开关尖峰；用两个单端探头分别测正负端再相减，会受地线电感、探头电容不匹配和示波器 CMRR 限制，20V 共模误差可能远大于 1mV。差分探头把共模抑制放在探头前端，但仍有量程和 CMRR 限制。

### 直觉 3：不同测量需要不同的时间尺度

| 测量 | 典型时间尺度 | 关注点 | 主要工具 |
|---|---|---|---|
| VBUS 纹波 | µs 级周期，ms 级窗口 | Vpp、AC RMS、开关谐波、探头接地 | 差分/高阻探头 + 示波器 |
| 负载瞬态 | µs 级跌落，ms 级恢复 | droop、恢复时间、环路稳定性 | 电子负载 + 差分探头 + 长存储 |
| 效率 | 稳态 | Pin/Pout、损耗、温度 | 功率计/高精度 DMM + 电子负载 |
| PF/THD | 工频周期（50/60Hz） | 位移因数、谐波、非线性 | 功率分析仪 |
| BMC 位时间 | 3.7µs/bit（270kbps） | 边沿、位宽、抖动 | 示波器（高带宽/采样）或协议分析仪 |

不能拿测纹波的 20MHz 带宽限制去测 100ns 边沿，也不能拿 2.7MSa/s 的 BMC 位时间捕获去量化 100ns 上升时间。先确定测量目标，再选探头、带宽、采样率和存储深度。

## 核心：运行脚本与真实输出

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/24_scope_power.py
```

本机实测输出（2026-12-23，与 `.scratch/pd_samples/group3.txt` 的 24 段逐行一致）：

```text
== 1. 差分探头 ==
10x/100MHz/CMRR=60dB diff=20V cm=1V -> {'scope_v': 2.0001, 'cm_error_mv': 1.0, 'reported_mv': 20001.0, 'in_range': False}
100x/50MHz/CMRR=80dB diff=20V cm=1V -> {'scope_v': 0.2, 'cm_error_mv': 0.1, 'reported_mv': 20000.1, 'in_range': True}

== 2. 纹波（5MSa/s 合成样本，含 300kHz 基波与 600kHz 谐波） ==
{'mean_mv': 20000.0, 'vpp_mv': 114.02, 'ac_rms_mv': 39.3}

== 3. 负载瞬态压降 ==
measured={'droop_mv': 180.0, 'min_mv': 19820, 'recover_us': 20, 'tol_mv': 100.0}
model={'esr_mv': 50.0, 'cap_mv': 127.66, 'total_mv': 177.66} error_vs_measured=1.32%

== 4. 效率（20V/3.25A 输出，24.1V/2.85A 输入） ==
{'p_out_w': 65.0, 'p_in_w': 68.685, 'loss_w': 3.685, 'eff_pct': 94.63}

== 5. 功率因数 / THD 估算（50Hz，230Vrms，电流含 3/5 次谐波） ==
{'vrms': 230.0, 'irms': 10.55, 'p_w': 1991.86, 'pf': 0.8211, 'thd_pct': 33.54, 'displacement_pf': 0.866}
提示：PF = 位移因数 / sqrt(1+THD^2)；非线性负载 THD 高会拉低 PF。

== 6. BMC 位时间测量（2.7MSa/s，10 采样/bit） ==
{'edges': 24, 'half_bit_us': 1.8519, 'bit_time_us': 3.7037, 'bit_rate_kbps': 270.0, 'error_pct': 0.0}
目标 270 kbps -> bit=3.7037 us，实测误差 +0.00%

== 7. 采样率 / 带宽要求 ==
BMC 270kbps (tr=100ns)             {'min_bw_mhz': 3.5, 'recommended_bw_mhz': 7.0, 'recommended_fs_msa': 17.5}
BMC 270kbps (half-bit=1.85us)      {'min_bw_mhz': 0.54, 'recommended_bw_mhz': 1.08, 'recommended_fs_msa': 2.7}
Buck 纹波 300kHz (5次谐波=1.5MHz)       {'min_bw_mhz': 1.5, 'recommended_bw_mhz': 3.0, 'recommended_fs_msa': 7.5}
负载瞬态 tr=20us                       {'min_bw_mhz': 0.017, 'recommended_bw_mhz': 0.035, 'recommended_fs_msa': 0.087}
公式：BW≈0.35/tr；推荐采样率≈5×BW；存储深度 = 采样率×捕获窗口。
限制：BMC 位时间为合成波形；真实边沿抖动/探头负载效应需示波器实测（guided）。
```

### 1. 差分探头：10x 与 100x 的取舍

- **10x/100MHz/CMRR=60dB**：1V 共模经 60dB（1000×）抑制后泄漏 `1.0mV`；20V 差分经 10x 衰减得到 `2.0001V`，反算 `20001.0mV`。但 `max_diff_mv=8000mV`，20V > 8V，所以 `in_range=False`：数学上算得出，电气上超量程。
- **100x/50MHz/CMRR=80dB**：80dB（10000×）把 1V 共模压到 `0.1mV`；20V 经 100x 衰减得到 `0.2V`，反算 `20000.1mV`；`max_diff_mv=100000mV`，`in_range=True`。
- 代价：100x 的示波器端信号只有 0.2V，噪声/量化相对更敏感；带宽也从 100MHz 降到 50MHz。选探头不是“衰减越大越好”，而是量程、带宽、CMRR、噪声和负载效应的折中。

### 2. 纹波：`vpp=114.02mV, ac_rms=39.3mV`

脚本生成 `20000 + 55·sin(2π·300k·k/5M) + 8·sin(2π·600k·k/5M)`，在 5MSa/s 下取 200 个点：

- `mean_mv=20000.0`：直流均值正好是 20V；
- `vpp_mv=114.02`：样本最大值减最小值；
- `ac_rms_mv=39.3`：去均值后交流分量的 RMS。

注意：Vpp 不是简单把 55+8 相加成 126mV；它取决于两个正弦的相位、采样点和窗口内实际出现的峰谷。真实测量中 Vpp 还会受开关尖峰、探头地线电感、示波器带宽限制和噪声影响；必须注明测量带宽、耦合方式、探头接地和捕获窗口。

### 3. 负载瞬态：`droop=180mV` vs 模型 `177.66mV`（1.32%）

- 合成波形在 20µs 时从 20000mV 跌到 19820mV，最低点 `min_mv=19820`，所以 `droop_mv=180.0`。
- 恢复判据是回到 nominal ±0.5%（`tol_mv=100.0`）；最低点在 20µs，40µs 时 19930mV 已在 100mV 内，所以 `recover_us=20`。
- 模型：`ΔI=2000mA`，`ESR=25mΩ` → `50.0mV`；`C_out=470µF`，`t_response=30µs` → `ΔI·t/C = 2A×30µs/470µF = 127.66mV`；总 `177.66mV`。
- 与实测模型值比较：`(180 - 177.66) / 177.66 = 1.32%`。这里的“实测”也是合成波形，不是示波器结果；它只验证公式在给定波形上的自洽性。

### 4. 效率：`94.63%`（65W / 68.685W）

- `Pout = 20V × 3.25A = 65.0W`；
- `Pin = 24.1V × 2.85A = 68.685W`；
- `loss = 3.685W`；
- `eff = 65.0 / 68.685 × 100% = 94.63%`。

这是**DC 输入到 DC 输出**的效率：输入是 24.1V/2.85A，不是墙插 AC 功率。若测整机墙插效率，还要包含 AC-DC 级、PFC、待机和控制损耗；若测 65W 满载温升，3.685W 损耗要乘热阻估算结温/壳温，不能只看效率数字。真实效率测量还要考虑表计负担、线缆压降、同步采样、预热和负载稳定时间。

### 5. PF 与 THD：`PF=0.8211`、`THD=33.54%`

脚本合成 50Hz、230Vrms 电压和含 3/5 次谐波、相位滞后 30° 的电流：

- `vrms=230.0`、`irms=10.55`：电流 RMS 因 3/5 次谐波大于基波 10A；
- `p_w=1991.86W`：平均有功功率；
- `pf=0.8211`：`P/(Vrms×Irms)`；
- `thd_pct=33.54`：2–15 次谐波相对基波的 RMS 比；
- `displacement_pf=0.866`：基波电压/电流相位差的余弦（cos 30°）。

关系是 `PF = displacement_pf / sqrt(1 + THD²)`：`0.866 / sqrt(1 + 0.3354²) ≈ 0.8211`。这说明非线性负载的 THD 会把 PF 拉低，即使基波位移因数只有 30°。真实充电器若有 PFC，满载 PF/THD 通常应明显更好；具体限值按产品规格和适用标准核对，不能把本合成值当作合格/不合格判据。

### 6. BMC 位时间：`3.7037µs / 270kbps`

- 采样率 2.7MSa/s → 采样周期 `1/2.7e6 = 0.37037µs`；
- 10 采样/bit → 5 采样/半 bit → `half_bit_us=1.8519µs`；
- 一个 bit = 两个半 bit → `bit_time_us=3.7037µs`；
- `bit_rate_kbps = 1000 / 3.7037 = 270.0kbps`；
- `edges=24`，`error_pct=0.0`。

这是合成 BMC 波形在“刚好 10 采样/bit”下的理想结果；真实测量要面对边沿速率、抖动、阈值判决、探头负载、SOP 前导和示波器带宽。位时间测量与边沿测量也不同：2.7MSa/s 足够看 3.7µs 的位宽，但采样周期 0.370µs，100ns 上升时间不到 0.3 个采样点；即使按脚本 17.5MSa/s 也只有约 1.75 点/100ns 边沿，量化边沿仍需更高采样率。

### 7. 带宽、采样率与存储深度

脚本的 `bandwidth_plan()` 输出：

| 目标 | `min_bw_mhz` | `recommended_bw_mhz` | `recommended_fs_msa` |
|---|---:|---:|---:|
| BMC 270kbps（tr=100ns） | 3.5 | 7.0 | 17.5 |
| BMC 270kbps（half-bit=1.85µs） | 0.54 | 1.08 | 2.7 |
| Buck 纹波 300kHz（5 次谐波 1.5MHz） | 1.5 | 3.0 | 7.5 |
| 负载瞬态 tr=20µs | 0.017 | 0.035 | 0.087 |

公式：

```text
BW_min ≈ 0.35 / tr
recommended_bw ≈ 2 × BW_min
recommended_fs ≈ 5 × BW_min
memory_depth = fs × capture_window × channels
```

例：17.5MSa/s 捕获 10ms，需要 `175,000` 采样点/通道；捕获 100ms，需要 `1,750,000` 点/通道；双通道再乘 2。7.5MSa/s 捕获 10ms 需要 `75,000` 点/通道。若示波器存储深度不足，仪器会自动降低采样率或缩短捕获窗口，必须检查“采样率 × 时间 ≤ 存储深度”。

注意：`fs≈5×BW_min` 是规划下限；对 100ns 上升时间，3.5MHz 最小带宽、7MHz 推荐带宽、17.5MSa/s 采样率只能保证“能看见大致边沿”，要量化上升时间/抖动通常需要更高带宽和采样率（并确认探头带宽足够）。不要把“协议位时间能测”误当成“边沿能测准”。

## 底层机制

### 1. 差分探头模型：衰减、共模与量程

`DifferentialProbe.measure()` 在 [`embedded/pd_charger/code/24_scope_power.py:19-32`](./code/24_scope_power.py)：

```python
# embedded/pd_charger/code/24_scope_power.py:19-32（节选；默认 attenuation=10, cmrr_db=60,
# max_diff_mv=8000, max_cm_mv=60000）
    def measure(self, v_diff_mv: float, v_cm_mv: float = 0.0) -> dict:
        cm_err = v_cm_mv / (10 ** (self.cmrr_db / 20.0))
        scope_v = (v_diff_mv + cm_err) / 1000.0 / self.attenuation
        return {"scope_v": round(scope_v, 4), "cm_error_mv": round(cm_err, 3),
                "reported_mv": round(scope_v * self.attenuation * 1000.0, 2),
                "in_range": abs(v_diff_mv) <= self.max_diff_mv and abs(v_cm_mv) <= self.max_cm_mv}
```

公式逐项：

- `cm_err = V_cm / 10^(CMRR_dB/20)`：CMRR 用 dB 表示，转成线性倍数后除共模电压；60dB→1000，80dB→10000。
- `scope_v = (V_diff + cm_err)/1000/attenuation`：先由 mV 转 V，再除以衰减比；`scope_v` 是示波器输入端看到的电压。
- `reported_mv = scope_v × attenuation × 1000`：把示波器读数乘回衰减比，得到“测到的差分电压”；它包含共模泄漏误差。
- `in_range` 同时检查差分和共模是否超过探头额定值；超量程时即使数学结果看起来合理，也不能相信测量。

真实探头的 CMRR 不是常数：在 DC/工频可能 80dB，在高频开关边沿可能降到 40–50dB 甚至更低；探头输入电容、线缆和接地方式会形成额外负载。VBUS 上 20V 共模、几百 kHz/几 MHz 的开关振铃会通过有限 CMRR 泄漏到读数里，所以不能只凭 datasheet 的“60dB/80dB”下结论。

### 2. 纹波统计：Vpp 与 AC RMS

`ripple_stats()` 在 [`24_scope_power.py:34-41`](./code/24_scope_power.py)：

```python
# embedded/pd_charger/code/24_scope_power.py:34-41（节选）
    mean = sum(samples_mv) / len(samples_mv)
    ac_rms = math.sqrt(sum((x - mean) ** 2 for x in samples_mv) / len(samples_mv))
    return {"mean_mv": round(mean, 2), "vpp_mv": round(max(samples_mv) - min(samples_mv), 2),
            "ac_rms_mv": round(ac_rms, 2)}
```

- `mean` 是直流分量；`ac_rms` 是去均值后的 RMS，反映交流能量；
- `vpp` 是窗口内最大/最小之差，对单个尖峰、噪声和采样相位非常敏感；
- 样本是 200 点，5MSa/s 对应 40µs 窗口；300kHz 周期 3.33µs，600kHz 周期 1.67µs。窗口长度会决定能看到多少个周期、是否包含最坏峰谷。
- 真实测量通常用 AC 耦合 + 偏置，或差分探头加 DC 偏置；接地使用短弹簧/专用地线，避免长地线引入振铃。是否开 20MHz 带宽限制取决于测试计划和产品规格，但必须在报告中写明。

### 3. 负载瞬态：droop 与恢复时间

`transient_droop()` 和 `droop_model()` 在 [`24_scope_power.py:43-59`](./code/24_scope_power.py)：

```python
# embedded/pd_charger/code/24_scope_power.py:43-59（节选；上为 transient_droop，下为 droop_model）
    lo = min(samples_mv); i_min = samples_mv.index(lo)
    tol = nominal_mv * tol_pct / 100.0
    rec = next((round(t_us[j] - t_us[i_min], 2) for j in range(i_min, len(samples_mv))
                if abs(samples_mv[j] - nominal_mv) <= tol), None)
    return {"droop_mv": round(nominal_mv - lo, 2), "min_mv": round(lo, 2),
            "recover_us": rec, "tol_mv": round(tol, 1)}

    esr_mv = i_step_ma * esr_mohm / 1000.0
    cap_mv = (i_step_ma / 1000.0) * (t_response_us * 1e-6) / (c_out_uf * 1e-6) * 1000.0
    return {"esr_mv": round(esr_mv, 2), "cap_mv": round(cap_mv, 2),
            "total_mv": round(esr_mv + cap_mv, 2)}
```

- **ESR 分量**：`ΔI × ESR`；电流阶跃瞬间，电容电压先跳变 `ΔV=ΔI·R_ESR`。
- **电容分量**：`ΔI × t_response / C_out`；在环路来得及增加输入功率前，负载电流由输出电容提供，电压按 `I·t/C` 下降。
- **总 droop**：两者相加；模型假设负载阶跃理想、ESR 恒定、电容不降额、控制环路在 `t_response` 后理想补上电流。真实系统还有负载 slew、线缆/连接器阻抗、电容 DC bias/温度降额、ESR/ESL、控制环路带宽和相位裕度。
- **恢复时间**：从最低点开始，到第一次回到 `nominal ± tol_pct` 的时间；本样本 `droop=180mV`、`tol=100mV`、最低点在 20µs、40µs 回到 19930mV，所以 `recover_us=20`。

真实测试要用可编程电子负载设置电流阶跃和 slew，尽量在连接器端测量 VBUS，注意负载线缆压降和地弹；同时抓 VBUS、负载电流和 enable/触发信号，确认采样率/存储深度足以覆盖跌落和恢复。

### 4. 效率：输入/输出功率与测量位置

`efficiency()` 在 [`24_scope_power.py:61-66`](./code/24_scope_power.py)：

```python
# embedded/pd_charger/code/24_scope_power.py:61-66（节选）
p_out = vout_mv * iout_ma / 1e6; p_in = vin_mv * iin_ma / 1e6
return {"p_out_w": round(p_out, 3), "p_in_w": round(p_in, 3),
        "loss_w": round(p_in - p_out, 3), "eff_pct": round(100.0 * p_out / p_in, 2)}
```

- 单位换算：mV × mA / 1e6 = W；
- 65W 输出、68.685W 输入 → 3.685W 损耗、94.63% 效率；
- 这里的 24.1V/2.85A 是 DC 输入，属于 DC-DC 级效率；整机墙插效率要把 AC-DC 级和 PF/THD 一起算进去；
- 真实效率测量要用校准过的功率计/高精度 DMM，注意量程、线缆压降、表计内阻、同步采样、预热和负载稳定；效率差 0.5% 就可能对应约 0.35W 的损耗差，不能忽略测量不确定度。

### 5. PF/THD：位移因数与波形失真

`estimate_pf_thd()` 在 [`24_scope_power.py:80-103`](./code/24_scope_power.py) 中先合成 V/I，再做离散傅里叶系数和 RMS/功率计算：

```python
# embedded/pd_charger/code/24_scope_power.py:80-103（节选；省略 n、去均值、coeff()、p1/s1 计算）
    vrms = math.sqrt(sum(x * x for x in v) / n); irms = math.sqrt(sum(x * x for x in i) / n)
    p = sum(a * b for a, b in zip(v, i)) / n
    a1, b1 = coeff(i, 1); i1 = math.hypot(a1, b1)
    harm = sum(c * c + s * s for c, s in (coeff(i, h) for h in range(2, 16)))
    thd = math.sqrt(harm) / i1 if i1 else 0.0
    return {"vrms": round(vrms, 2), "irms": round(irms, 2), "p_w": round(p, 2),
            "pf": round(p / (vrms * irms), 4), "thd_pct": round(thd * 100.0, 2),
            "displacement_pf": round(p1 / s1, 4)}
```

- 电压是 50Hz 正弦、230Vrms；电流含基波（滞后 30°）和 3/5 次谐波（0.30/0.15 相对幅度）；
- 采样 10kHz、2000 点覆盖 100 个工频周期；`coeff()` 用正交分解算各次谐波；
- `THD = sqrt(sum(I_h² for h=2..15)) / I_1 = 33.54%`；
- `PF = P/(Vrms×Irms) = 0.8211`；`displacement_pf = cos(30°)=0.866`；
- 真实测量要用功率分析仪/带谐波分析的功率计，确认电压/电流通道带宽、量程、相位校准、基频同步和谐波次数；示波器 Math 通道只能做粗看，不能替代合规功率分析。

### 6. BMC 位时间：从采样点找最小半 bit

`measure_bmc_bit_time()` 在 [`24_scope_power.py:105-118`](./code/24_scope_power.py)：

```python
# embedded/pd_charger/code/24_scope_power.py:105-118（节选；省略参数校验与 error_pct）
    levels = [lv for lv in bmc_encode(bits) for _ in range(samples_per_bit // 2)]
    edges = [k for k in range(1, len(levels)) if levels[k] != levels[k - 1]]
    period_us = 1e6 / sample_rate_hz
    half_bit = min(edges[k] - edges[k - 1] for k in range(1, len(edges))) * period_us
    bit_us = 2.0 * half_bit; kbps = 1000.0 / bit_us
    return {"edges": len(edges), "half_bit_us": round(half_bit, 4),
            "bit_time_us": round(bit_us, 4), "bit_rate_kbps": round(kbps, 2)}
```

- `bmc_encode()` 每个 bit 输出两个半 bit 电平；`samples_per_bit // 2` 把每个半 bit 重复 5 次，得到 10 采样/bit；
- `edges` 是相邻采样电平变化的位置数；
- `min(edges[k] - edges[k-1])` 取最小半 bit 间隔，本样本是 5 个采样点；
- `period_us = 1/2.7MHz = 0.37037µs`；`half_bit = 5×0.37037 = 1.8519µs`；`bit = 2×half = 3.7037µs`；`kbps = 1000/3.7037 = 270.0`。
- 真实 BMC 还有边沿速率、抖动、过冲、阈值和 preamble/SOP；这个函数只测合成位流的最小半 bit，不判断眼图/边沿合规（`guided`）。

### 7. 带宽/采样率/存储深度公式

`bandwidth_plan()` 在 [`24_scope_power.py:120-129`](./code/24_scope_power.py)：

```python
# embedded/pd_charger/code/24_scope_power.py:120-129（节选；省略 else 抛错分支）
    if tr_ns is not None: bw_mhz = 0.35 / (tr_ns * 1e-9) / 1e6
    elif max_freq_mhz is not None: bw_mhz = max_freq_mhz
    return {"min_bw_mhz": round(bw_mhz, 3),
            "recommended_bw_mhz": round(2.0 * bw_mhz, 3),
            "recommended_fs_msa": round(oversample * bw_mhz, 3)}
```

- 输入上升时间 `tr_ns`：`BW_min = 0.35/tr`；输入最高频率 `max_freq_mhz`：`BW_min = f_max`；
- `recommended_bw = 2 × BW_min`：给探头/示波器滚降留余量；
- `recommended_fs = 5 × BW_min`：脚本的采样率规划口径（不是 5×最高频率；`max_freq` 模式下两者相同）；
- `memory_depth = fs × capture_window × channels`；
- 例：BMC tr=100ns → 3.5MHz min / 7MHz recommended / 17.5MSa/s；Buck 纹波 5 次谐波 1.5MHz → 1.5/3.0/7.5；负载瞬态 20µs → 0.017/0.035/0.087。

再次强调：`fs≈5×BW_min` 是下限规划；高采样率还要有足够存储深度。若 17.5MSa/s 的示波器只有 1M 点/通道，最多捕获约 `1M / 17.5M ≈ 57ms` 的单通道波形，双通道减半；要抓 100ms 就必须降低采样率或换更深存储的仪器。

## 进一步用法

### 1. 参数敏感性实验（模型）

以下变化都已实际运行脚本函数核对：

- **只提高 CMRR**：把 10x 探头的 CMRR 从 60dB 提到 80dB，`cm_error_mv` 从 `1.0` 降到 `0.1`，但 `in_range` 仍是 `False`，因为 20V 仍超过 8V 最大差分输入。提高 CMRR 不能弥补量程不足。
- **只换衰减/量程**：把探头改成 100x、CMRR=60dB、最大差分 8V，示波器端变成 0.2V，但 `in_range` 仍为 False；必须同时满足量程。
- **提高 ESR**：把 `droop_model()` 的 ESR 从 25mΩ 改为 50mΩ，`esr_mv` 从 50mV 增到 100mV，模型总 droop 从 `177.66mV` 增到 `227.66mV`。这说明输出电容 ESR 是瞬态压降的独立大头。
- **改采样/窗口**：纹波/瞬态/位时间的窗口和采样率要一起改；只提高采样率而不增加存储深度，会缩短可捕获时间。

### 2. `guided`：真实台架测量流程

1. **准备**：样机固定在绝缘台面，VBUS 接差分探头/高阻探头，电子负载接在连接器端；确认探头额定电压、衰减、带宽、接地方式，示波器探头补偿/校准。
2. **纹波**：设置 AC 耦合或差分 DC 偏置，记录测量带宽（如 20MHz 或全带宽，按测试计划）、探头地线、捕获窗口；在轻载/半载/满载分别测 Vpp、AC RMS，保存截图/CSV。
3. **负载瞬态**：电子负载设置电流阶跃与 slew，触发示波器抓 VBUS、负载电流和 enable；记录 droop、最低电压、恢复时间、是否触发 UVP/OCP；改变输出电容/ESR 或环路参数复测。
4. **效率**：用功率计/校准 DMM 同时测输入/输出 V/I，覆盖 25%/50%/75%/100% 负载；记录输入位置（DC 或 AC）、线缆、表计和预热时间；计算损耗与效率，不要用单点推断全负载。
5. **PF/THD**：用功率分析仪在 AC 输入测电压/电流、PF、位移因数、THD 和各次谐波；确认量程、基频同步、滤波器和谐波次数。
6. **BMC 位时间/边沿**：用高带宽差分探头或协议分析仪测 CC；先确认示波器带宽/采样率/存储深度，再测 bit time、抖动、边沿和 preamble/SOP；与协议 trace 对照（Ch 23）。

## 对比表

### 表 1：10x 与 100x 差分探头（本章模型）

| 指标 | 10x/100MHz/60dB | 100x/50MHz/80dB | 结论 |
|---|---|---|---|
| 20V 差分在示波器端 | 2.0001V | 0.2V | 100x 信号更小，噪声/量化更敏感 |
| 1V 共模泄漏 | 1.0mV | 0.1mV | 80dB CMRR 更好 |
| 最大差分输入 | 8V（模型） | 100V（模型） | 10x 对 20V 超量程，不能只看带宽 |
| 带宽 | 100MHz | 50MHz | 10x 带宽高，但量程不够 |
| 适用场景 | 低压差分/小信号 | 20V VBUS、较高共模 | 先满足量程和安全，再谈带宽/噪声 |

### 表 2：测量项、仪器与关键设置

| 测量项 | 主要仪器/探头 | 关键设置 | 本章合成/模型结果 |
|---|---|---|---|
| 差分探头误差 | 差分探头 + 示波器 | 衰减、CMRR、最大差分/共模、负载电容 | 10x 超量程；100x `in_range=True` |
| VBUS 纹波 | 差分/高阻探头 + 示波器 | AC 耦合/偏置、带宽限制、短地线、窗口 | `vpp=114.02mV, ac_rms=39.3mV` |
| 负载瞬态 | 电子负载 + 差分探头 | 电流阶跃/slew、触发、长存储、恢复容差 | `droop=180mV`，模型 `177.66mV`（1.32%） |
| 效率 | 功率计/校准 DMM + 电子负载 | 量程、同步采样、预热、输入/输出位置 | `94.63%`（65W/68.685W） |
| PF/THD | 功率分析仪 | 基频同步、谐波次数、通道带宽、量程 | `PF=0.8211, THD=33.54%` |
| BMC 位时间 | 高带宽示波器/协议分析仪 | 采样率、存储、探头负载、阈值 | `3.7037µs / 270kbps` |
| 带宽/采样/存储 | 示波器配置 | `BW≈0.35/tr`、`fs≈5×BW`、窗口×通道 | 见第 7 节表 |

## 踩雷集锦

1. **“用两个单端探头相减就能测 20V VBUS” → 错。** 两个探头的地线、电容和示波器 CMRR 不匹配，共模和地弹会直接进入差值；20V VBUS 应使用额定差分探头/高压差分探头，并注意量程。
2. **“10x 探头带宽高就可以测 20V” → 错。** 本章 10x 模型带宽 100MHz，但最大差分只有 8V，20V 直接超量程（`in_range=False`）。量程和安全电压优先于带宽。
3. **“纹波只报一个 Vpp 数字，不写带宽/耦合/地线” → 不可复现。** Vpp 对测量带宽、AC/DC 耦合、探头地线、捕获窗口和尖峰极敏感；必须记录设置和探头型号，否则不同人测出的数字无法比较。
4. **“效率 94.63% 就是墙插效率” → 错。** 这里输入是 24.1V/2.85A DC，属于 DC-DC 级；整机墙插效率还要包含 AC-DC、PFC、待机和控制损耗。
5. **“PF 只看相位差” → 错。** 非线性电流的 THD 会拉低 PF；`PF = displacement_pf / sqrt(1+THD²)`。本章 THD=33.54%，把 0.866 的位移因数拉到 0.8211。
6. **“2.7MSa/s 能看到 BMC 位时间，就能测 100ns 边沿” → 错。** 2.7MSa/s 的采样周期是 0.370µs，100ns 边沿不到 0.3 个采样点；边沿测量需要更高带宽/采样率，并确认探头带宽。
7. **“采样率足够就不用看存储深度” → 错。** 示波器存储不足会自动降采样或缩短窗口；`fs × 捕获时间 × 通道数` 必须小于/等于可用存储深度。
8. **“模型算出的 180mV/177.66mV 就是实测值” → 错。** 本章波形全部是合成/解析模型；真实 droop 还受负载 slew、线缆、电容降额、环路和探头影响，必须上电实测（`guided`）。
9. **“PF/THD 可以用示波器 Math 随便算” → 风险高。** 合规测量通常用功率分析仪，确认电压/电流通道带宽、相位校准、基频同步和谐波次数；示波器 Math 只适合粗看趋势。
10. **“把 20MHz 带宽限制无条件套到所有测量” → 错。** 纹波是否开带宽限制取决于测试计划/产品规格；BMC 边沿、瞬态和开关振铃需要足够带宽，不能一律限制到 20MHz。

## 进阶

- **探头校准与去偏**：测量前做探头衰减匹配、零点/偏置校准、通道 deskew；对差分探头确认 CMRR 随频率曲线和额定共模电压，而不是只看 DC 指标。
- **纹波测量方法学**：比较短地线弹簧、差分探头、同轴/电容耦合等方法的差异；记录带宽限制、AC 耦合、捕获窗口、负载和输出电容；区分开关纹波与高频尖峰。
- **负载瞬态与环路**：用不同电流阶跃幅度/slew 测 droop 和恢复，结合输出电容 ESR/容值、控制环路带宽和相位裕度；必要时做环路 Bode 测试，而不是只调大电容。
- **效率与热**：效率要在多个负载点测，结合热阻/温升和待机功耗；区分 DC-DC 效率、整机效率和平均效率；考虑表计不确定度和线缆压降。
- **PF/THD 与 PFC**：用功率分析仪测基波/谐波、位移因数、THD 和 PF；理解 PFC 拓扑、输入滤波和负载对 PF 的影响；按适用标准核对限值。
- **BMC/PD PHY 测量**：高带宽差分探头测 CC 边沿、位宽、抖动、过冲和 preamble/SOP；与协议分析仪 trace 对齐；注意探头电容对 CC 总线的影响。
- **自动化与 HIL**：SCPI 控制示波器/电子负载/功率计，自动保存波形和测量元数据；在 CI/HIL 中做版本间效率、纹波、瞬态对比；`guided` 实物实验必须保留仪器校准和样机状态记录。

## 动手练习

1. 运行脚本，手算 `Pout=20×3.25`、`Pin=24.1×2.85`、`eff`，与 `94.63%` 核对；说明为什么输入 24.1V/2.85A 是 DC 级效率。
2. 把第一个探头的 CMRR 从 60dB 改为 80dB，观察 `cm_error_mv` 从 1.0 降到 0.1，但 `in_range` 仍为 False；解释“量程”和“共模抑制”是两个独立约束。
3. 把 `droop_model()` 的 ESR 从 25mΩ 改为 50mΩ，验证模型总 droop 从 177.66mV 变为 227.66mV；再改 `t_response` 观察电容分量变化。
4. 在纹波合成式中把 600kHz 谐波幅度从 8mV 改为 16mV，运行并观察 Vpp/AC RMS 变化；解释为什么 Vpp 不一定是两个幅度直接相加。
5. 用 `bandwidth_plan()` 计算：BMC tr=100ns、Buck 纹波 1.5MHz、负载瞬态 20µs 的带宽/采样率；再算 17.5MSa/s 捕获 10ms/100ms 所需存储深度。
6. 把 BMC 样本改为 5.4MSa/s、20 采样/bit（保持 bit time 不变），观察 `bit_time_us` 和 `bit_rate_kbps`；再改成 5.4MSa/s、10 采样/bit，解释为什么结果变成 540kbps。
7. （`guided`）在 20V/3.25A 电源上测一次纹波、负载瞬态和效率：记录探头型号/衰减/CMRR、示波器带宽/采样率/存储深度、电子负载 slew、功率计型号与校准状态；把实测值与本章模型对照，列出误差来源。

## 本章重点整理

- 测量链包括探头、示波器前端、采样、存储和数学统计；任何一级不足都会改变结果。
- 10x/100MHz/60dB 探头对 20V 差分超量程（`in_range=False`）；100x/50MHz/80dB 满足量程和 CMRR，但示波器端只有 0.2V，需权衡噪声/带宽。
- 合成纹波：`mean=20000mV, vpp=114.02mV, ac_rms=39.3mV`；Vpp 对带宽、地线、尖峰和窗口敏感。
- 负载瞬态：`droop=180mV`、最低 19820mV、恢复 20µs；模型 `ESR 50mV + 电容 127.66mV = 177.66mV`，误差 1.32%。
- 效率：65W / 68.685W = `94.63%`，损耗 3.685W；这是 DC 输入效率，不是墙插效率。
- PF/THD：`PF=0.8211`、`THD=33.54%`、位移因数 0.866；`PF = displacement_pf / sqrt(1+THD²)`。
- BMC：2.7MSa/s、10 采样/bit → 半 bit 1.8519µs、bit 3.7037µs、270.0kbps、误差 0.00%。
- 带宽：`BW≈0.35/tr`；采样率规划 `fs≈5×BW_min`；存储深度 `fs×窗口×通道`；100ns 边沿需确认 17.5MSa/s 是否足够量化。
- 本章所有数值来自合成/模型；真实探头负载、CMRR、瞬态、效率、PF/THD 和 BMC 边沿均为 `guided`。

## 自我检核

- [ ] 能解释差分探头的衰减、CMRR 和最大差分/共模量程分别如何影响读数。
- [ ] 能解释 10x 探头为什么 `in_range=False`，100x 探头为什么 `in_range=True`。
- [ ] 能复算纹波 `vpp=114.02mV`、`ac_rms=39.3mV` 的统计口径，并说明测量带宽/地线的影响。
- [ ] 能写出 `droop_model` 的 ESR 与电容公式，并算出 50mV + 127.66mV = 177.66mV。
- [ ] 能区分 DC-DC 效率与墙插效率，并说明 94.63% 的输入条件。
- [ ] 能解释 PF 与位移因数的区别，复算 `0.866 / sqrt(1+0.3354²) ≈ 0.8211`。
- [ ] 能解释 BMC 3.7037µs/270kbps 的计算，以及位时间测量与边沿测量的采样率差异。
- [ ] 能用 `BW≈0.35/tr`、`fs≈5×BW` 和存储深度公式设计一次捕获，并核对示波器内存限制。
- [ ] 能列出真实台架测量必须记录的仪器/探头/带宽/采样率/存储/接地信息（`guided`）。

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：BMC 物理层、位速率、前导/SOP/EOP、定时器与电气要求。
  - **为什么读**：BMC 位时间、边沿和 PD 定时器的最终依据；认证/量产按具体修订版核对。
- **[Teledyne LeCroy Oscilloscopes](https://www.teledynelecroy.com/oscilloscope/)** — Teledyne LeCroy
  - **读哪里**：示波器/探头技术资料、测量基础、差分探头与电源测量应用笔记（按型号检索）。
  - **为什么读**：把本章的带宽/采样率/存储深度和差分探头模型对应到真实仪器设置。
- **[Keysight Oscilloscopes](https://www.keysight.com/us/en/products/oscilloscopes.html)** — Keysight
  - **读哪里**：示波器带宽、采样率、存储深度、探头负载与电源完整性测量资料。
  - **为什么读**：核对真实仪器的测量不确定度、探头附件和功率测量方法。
- **[Tektronix Oscilloscopes](https://www.tek.com/en/oscilloscopes)** — Tektronix
  - **读哪里**：示波器基础、探头（含 ABCs of Probes 等官方资料）、电源纹波/瞬态测量应用笔记。
  - **为什么读**：补充探头接地、差分测量、纹波/瞬态测试的工程细节。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2nd ed. 2023）
  - **读哪里**：调试、测量、功耗、可靠性与实验方法章节。
  - **为什么读**：把示波器/功率测量纳入嵌入式工程闭环，而不是只看单个数字。

> 下一章从“单台样机的波形和效率”走向“多设备、多线缆、多充电器的互操作与兼容性矩阵”。

## 下一章

→ [Ch 25 互操作与兼容性矩阵](./25-interop-compat.md)
