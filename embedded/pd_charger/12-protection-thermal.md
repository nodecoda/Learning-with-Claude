# Ch 12 — 保护、采样与热管理：把故障在变成事故前关掉

> **目标**：建立 PD 充电器的保护链：VBUS/IBUS/NTC 采样与换算、OVP/UVP/OCP/OTP/SCP 判据与去抖、软启动限流、结温计算与热降额，以及硬件比较器 + 软件确认的分工、故障安全态和重启策略。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5）、Linux x86_64。本章脚本 [`code/12_protection_thermal.py`](./code/12_protection_thermal.py) 复用 [`code/charger_power.py`](./code/charger_power.py) 的 `PowerStage`、`ProtectionMonitor`，已在 2026-12-23 重跑。阈值、热阻、软启动时间都是教学参数；真实保护整定、温升和安规测试需可编程电源、电子负载、示波器、温箱和认证实验室，标为 `guided`。

## 为什么需要这个？

协议握手成功不代表安全。20V/5A 是 100W，短路、过压、过流、过温和采样失效都可能在毫秒级造成损坏：

- VBUS 分压到 ADC 后只剩几伏；12-bit、7:1 分压的满量程是 `23.10V`，每 LSB `5.64mV`。如果分压算错，20V 可能被读成 18V，OVP 就会迟滞或误跳。
- NTC 在 25°C 输出 `1650mV`，125°C 只剩 `114.3mV`；温度越高电压越低。若 NTC 开路，ADC 看到接近 3.3V，软件可能误以为「很冷」，这是典型的故障安全漏洞。
- 负载阶跃或热插拔会产生 2ms 尖峰；如果一超阈值就跳闸，产品会频繁误动作；反过来如果只靠 5ms 软件去抖去保护短路，器件可能早已损坏。
- 20V 输出、470µF 电容、1ms 软启动需要 `9.40A` 充电电流；3A 限流会把实际上升时间拉长到 `3.2ms`。软启动不是「写个延时」，而是电流能力和输出电容的积分。
- 45°C 环境、`Rth=18°C/W`、20V/5A 时，教学模型算出 `Tj=180.5°C`；如果不降额，结温远超 125°C。热设计必须反馈到电流/功率策略，而不是等 OTP 才关。

保护不是「ADC 读一次、if 一下」。本章把采样、判据、时序、硬件/软件分工和热降额串成一条链。

## 先建立直觉

先看保护信号从哪来、到哪去：

```text
               ┌──────────────────── 采样与比较 ────────────────────┐
VBUS ──┬─ 7:1 分压 ──┬─ ADC ──► MCU 软件滤波/去抖/分类/日志
       │             └─ 窗口比较器 ──► 快速硬件故障信号
       │
IBUS ──┼─ 采样电阻 + 运放 ──┬─ ADC ──► 软件 OCP/SCP
       │                    └─ 逐周期比较器 ──► 限流/锁存
       │
NTC ───┴─ R_series 分压 ──┬─ ADC ──► 温度查表/OTP/降额
                            └─ 比较器 ──► 硬件 OTP
                                                    │
                                                    ▼
                                     ┌─────────────────────────┐
                                     │ 故障安全态              │
                                     │ PWM 关闭/Hi-Z           │
                                     │ gate driver disable     │
                                     │ VBUS 背靠背开关断开     │
                                     │ 记录 fault / 通知策略层 │
                                     └─────────────────────────┘
```

再看去抖的时间轴。去抖不是「延迟保护」，而是「确认故障是否持续」；快速硬件路径仍然要独立动作：

```text
2ms 尖峰（应拒绝）：
VBUS ──╱╲───────────────  阈值 ─────────────────────────
       2ms 后恢复          计数 2ms < 5ms → 清计数，不跳闸

6ms 持续故障（应锁存）：
VBUS ──╱───────────────  阈值 ─────────────────────────
       1ms 2ms 3ms 4ms 5ms 6ms
                         ↑ 达到 5ms：跳闸并锁存
```

记住三层：

1. **硬件比较器**：微秒级，直接关驱动/VBUS 开关，保器件安全，不依赖 MCU 是否卡死。
2. **软件确认**：毫秒级，负责去抖、分类、锁存、日志和重启策略，避免噪声误跳。
3. **热降额**：不是等 OTP 跳闸，而是在结温接近限值前主动降低可持续功率/电流。

## 核心概念与真实输出

### 1. VBUS ADC：23.10V 满量程与 5.64mV/LSB

脚本用 12-bit ADC、`Vref=3.3V`、7:1 分压：

```text
full_scale = Vref × divider = 3.3V × 7 = 23.10V
LSB = Vref × 1000 / (2^12 - 1) × divider = 5.64mV
code = clamp(round((Vbus / divider) / Vref × 4095), 0, 4095)
```

本机实测：

```text
== 1. VBUS ADC 采样（12-bit，Vref=3.3V，分压 7:1） ==
full_scale=23.10V lsb=5.64mV
vbus= 5000mV -> code= 886 -> decoded=  4997.9mV
vbus= 9000mV -> code=1595 -> decoded=  8997.4mV
vbus=15000mV -> code=2659 -> decoded= 14999.5mV
vbus=20000mV -> code=3545 -> decoded= 19997.4mV
vbus=21000mV -> code=3723 -> decoded= 21001.5mV
vbus=23000mV -> code=4077 -> decoded= 22998.5mV
```

怎么读：

- 21V PPS 上限和 23V 测试点都落在 23.10V 满量程内，留了一点过压检测余量；20V 时 ADC 码约 3545，离 4095 还有约 550 码。
- 每个码约 `5.64mV`，量化误差约 ±半 LSB（±2.82mV）；实际误差还要加参考电压、分压电阻容差、运放失调、ADC INL/DNL 和 RC 滤波误差。
- 7:1 分压是为 SPR/PPS 的 20–21V 范围设计的；**它不能直接测 28/36/48V EPR**。超过 23.1V 会饱和到 4095，无法区分 24V、36V 和 48V。做 EPR 必须换分压/量程切换，并满足高压安规间距。

### 2. NTC：温度越高，电压越低

NTC 分压链路是 `Vref → R_series → NODE → NTC → GND`，`R_series=10kΩ`、`R25=10kΩ`、`β=3950`：

```text
R_ntc(T) = R25 × exp(β × (1/T_K - 1/298.15))
V_ntc(T) = Vref × R_ntc / (R_series + R_ntc)
```

本机实测：

```text
== 2. NTC 分压（R25=10k, β=3950, R_series=10k, Vref=3.3V） ==
software OTP threshold at 110C: V_ntc=165.8mV
T= 25C R_ntc= 10000.0Ohm V_ntc=1650.0mV code=2048 hardware_otp=False
T= 60C R_ntc=  2486.2Ohm V_ntc= 657.1mV code= 815 hardware_otp=False
T= 85C R_ntc=  1086.7Ohm V_ntc= 323.5mV code= 401 hardware_otp=False
T=100C R_ntc=   697.5Ohm V_ntc= 215.2mV code= 267 hardware_otp=False
T=110C R_ntc=   529.1Ohm V_ntc= 165.8mV code= 206 hardware_otp=True
T=125C R_ntc=   358.8Ohm V_ntc= 114.3mV code= 142 hardware_otp=True
```

读法：

- 25°C 时 NTC=10kΩ，与上拉 10kΩ 等分，`V_ntc=1650mV`；随温度升高，NTC 阻值下降，节点电压下降，125°C 只剩 `114.3mV`。
- 110°C 对应 `165.8mV`，这就是软件 OTP 阈值，也是硬件比较器的参考点。脚本用 `mv <= otp_threshold_mv` 判断，110°C 和 125°C 都置 `hardware_otp=True`。
- 高温端电压很小：110°C 到 125°C 只有约 51.5mV 的间隔，ADC 噪声、参考漂移和比较器失调都会影响精度；阈值比较要有迟滞，避免在阈值附近抖动。
- **NTC 测量的是热敏电阻所在位置，不是芯片结温**。NTC 要靠近 MOSFET/变压器/整流器，考虑热耦合、热阻、热容和整机温升；`110°C` 板级阈值不能直接等同于 `Tj=110°C`。
- **开路/短路失效**：NTC 开路时节点被上拉接近 `Vref`（3.3V），看起来像「很冷」，硬件过温比较器不会跳；NTC 短路到地时电压接近 0，表现为极热。软件必须同时检查「温度过低/传感器开路」范围并进入安全态，不能只做高温判断。

### 3. 保护判据与 2ms 尖峰 / 5ms 持续故障

`ProtectionMonitor` 的默认判据（代码中可改）：

| 故障 | 判据 | 说明 |
|---|---|---|
| SCP | `Vbus <= 500mV` 且 `Ibus >= 500mA` | 先于 UVP 判断，避免短路被误分类为欠压 |
| OVP | `Vbus > 21500mV` | 高于 21.5V |
| OCP | `Ibus > 3300mA` | 长时/平均过流 |
| UVP | `Vbus < 4500mV` | 低于 4.5V |
| OTP | `Tj >= 110°C` | 温度达到阈值 |

脚本用 `debounce_ms=5`：连续 2ms 故障必须被拒绝，持续 6ms 故障应在第 5ms 跳闸并锁存。本机实测：

```text
== 3. 故障去抖（debounce=5ms；2ms 尖峰 vs 6ms 持续） ==
OVP spike_rejected=True trip_code=OVP trip_ms=5 latched=True
UVP spike_rejected=True trip_code=UVP trip_ms=5 latched=True
OCP spike_rejected=True trip_code=OCP trip_ms=5 latched=True
OTP spike_rejected=True trip_code=OTP trip_ms=5 latched=True
SCP spike_rejected=True trip_code=SCP trip_ms=5 latched=True
```

怎么读：

- 五种故障都满足 `spike_rejected=True`：2ms 故障后采样恢复正常，计数器清零，不误跳闸。
- 持续故障在 `trip_ms=5` 跳闸，`latched=True`；默认 `ProtectionFault.latched=True`，锁存后不会因为下一拍电压回落就自动恢复，必须走明确的清除/恢复流程。
- **去抖 5ms 不等于保护延迟 5ms**：短路/过压的硬件比较器仍应在 `<=1µs` 内关断；5ms 是软件确认、分类和锁存的时间，不能拿软件去抖替代硬件快速保护。
- `ProtectionMonitor` 的 `recover_ms=2000` 只在 `latched=False` 时用于自动恢复；本章默认锁存，所以不要期待 2s 后自己恢复。实际产品要明确每个故障是锁存、冷却重试还是禁止重试。

### 4. 软启动：1ms 目标为什么变成 3.2ms

输出电容 `Cout=470µF`、目标 `Vout=20V`，软启动所需平均电流：

```text
I_need = C × dV/dt = C × Vout / t_rise
```

如果电流限流为 3A，实际上升时间变成 `C × Vout / I_limit`。本机实测：

```text
== 4. 软启动浪涌抑制（Cout=470uF, Vout=20V, 限流 3A） ==
target_rise= 1.0ms i_needed=  9.40A limited= 3.00A actual_rise=  3.2ms
target_rise= 5.0ms i_needed=  1.88A limited= 1.88A actual_rise=  5.0ms
target_rise=20.0ms i_needed=  0.47A limited= 0.47A actual_rise= 20.0ms
```

读法：

- 1ms 充满 470µF 到 20V 需要 `0.00047 × 20 / 0.001 = 9.40A`；限流 3A 后，实际按 `0.00047 × 20 / 3 ≈ 3.13ms` 上升，0.1ms 离散仿真给出 `3.2ms`。
- 5ms/20ms 目标所需电流 `1.88A/0.47A` 都低于 3A，所以能按目标时间到达。
- 软启动保护输出电容、连接器、MOSFET SOA 和适配器；它还能避免热插拔/上电瞬间把 VBUS 拉低触发 UVP。工程上要协调：软启动期间是否屏蔽 UVP、何时允许 OVP/OCP、何时发 `PS_RDY` 或电源良好信号。
- 如果负载在软启动期间已经取电，实际电流还要加上负载电流，上升时间会更长；限流点要覆盖 `I_load + I_cap`，否则会卡在限流或热折返。

### 5. 热降额：45°C、Rth=18 时的 180.5°C

功率级损耗和结温：

```text
P_loss = P_out × (1/η - 1)
Tj = Tamb + P_loss × Rth
```

脚本 `hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)` 使用默认效率 0.93、降额点 95°C、最大结温 125°C。本机实测：

```text
== 5. 热降额（20V 输出，Tj 降额点 95C，最大 125C） ==
ambient=45C request=5000mA -> Tj=180.5C derate=0.0 p_out=100.0W
derated_to=1847mA -> p_out=36.94W Tj=95.0C
ambient=25C -> max_i=2585mA p_out= 51.7W Tj= 95.0C
ambient=35C -> max_i=2216mA p_out= 44.3W Tj= 95.0C
ambient=45C -> max_i=1847mA p_out= 36.9W Tj= 95.0C
ambient=55C -> max_i=1478mA p_out= 29.6W Tj= 95.0C
```

读法：

- 20V/5A 输出 100W；效率 0.93 时损耗约 `7.53W`；`45 + 7.53 × 18 = 180.5°C`，远高于 125°C，模型 `derate=0.0`，表示该工作点不可持续。
- 降额逻辑在 `Tj <= 95°C` 时 `derate=1.0`，95–125°C 线性下降，`>=125°C` 时 0。`max_current_for_derate()` 二分搜索找到满足 `Tj <= 95°C` 的最大电流：`1847mA`，输出 `36.94W`，结温正好 `95.0°C`。
- 环境 25/35/45/55°C 时最大可持续电流依次为 `2585/2216/1847/1478mA`，输出约 `51.7/44.3/36.9/29.6W`。这就是「同一块板，环境温度高就要降功率」的量化结果。
- 如果产品一定要在 45°C 输出 100W，按 `Rth <= (125-45)/7.53 ≈ 10.6°C/W` 只是不超最大结温；要避免进入降额，则 `Rth <= (95-45)/7.53 ≈ 6.64°C/W`。这必须靠更低损耗、更多铜皮/散热器、变压器/开关管选型和风道，而不是改 PDO 文本。
- 真实热模型还有热容（短时过载能撑多久）、多热源耦合、NTC 位置和外壳温升；这里的 `Rth` 是稳态集总参数，只用于理解趋势。

### 6. 硬件比较器 vs 软件确认

脚本给出的教学时序：

```text
== 6. 硬件比较器 vs 软件确认（教学时序） ==
OVP/SCP 硬件比较器        <=1us      直接关断 gate driver / VBUS 开关
OCP 逐周期比较器           <=1us      逐周期限流或锁存
MCU ADC 轮询 10kHz     100us/次    软件滤波 + 状态机确认
5 点软件去抖              500us      锁存故障、记录日志、按策略重试
策略：比较器先保安全，软件再去抖确认并在恢复条件满足后解锁。
boundary: thresholds/timing are teaching values; hardware_lab=guided for real trips
```

注意：这里的「5 点软件去抖 500us」是另一组教学时序示例，和第 3 节 `ProtectionMonitor(debounce_ms=5)` 的 5ms 不是同一配置。实际去抖时间由产品决定：要拒绝 2ms 尖峰就设大于 2ms，要更快锁存就缩短，但必须保留硬件快速路径。

分层职责：

- **硬件比较器**：窗口比较器/过流比较器监测 VBUS、IBUS、NTC，输出直接进 gate driver 的 disable 或 VBUS 开关驱动器；不依赖 MCU 时钟，MCU 死机也能关断。
- **逐周期限流**：OCP 比较器在每个开关周期限制峰值电流，防止电感饱和和 MOSFET 过流；它与「软件 OCP 锁存」不是同一层。
- **MCU ADC/中断**：10kHz 或更高采样，做滤波、平均、分类、去抖、日志和状态机；ADC 轮询 100µs/次，5 点确认约 500µs，但若配置 5ms 去抖就以配置为准。
- **故障分类优先级**：代码先判 SCP（低电压 + 大电流），再 OVP、OCP、UVP、OTP；短路时 VBUS 也会低，如果不先判 SCP 就会被误报成 UVP。
- **故障安全态**：PWM 关断/Hi-Z、gate driver 拉低、VBUS 背靠背开关断开（双向阻断）、必要时泄放 VBUS；通知 PD 策略层和日志，保持默认关闭直到允许恢复。
- **重启策略**：OTP 先冷却，温度回到阈值以下并留迟滞后允许有限重试；UVP 可在输入恢复后重试；OVP/OCP/SCP 通常锁存或限制重试次数，连续失败后要求重新插拔/断电。不能无限自动重启，否则会反复热冲击、拉弧或掩盖根因。
- **协议层协作**：故障时先由功率/硬件路径保安全，再让 PD 策略层进入安全态；Hard Reset 是协议恢复手段，不能替代硬件 OVP/SCP，也不应把所有故障都简单等同于 Hard Reset。

## 底层机制：采样、判断和关断怎样配合

- **ADC 前端**：VBUS 经电阻分压、RC 滤波后进 SAR ADC；分压比决定量程，RC 决定噪声与响应延迟的取舍。滤波器太大能抗尖峰，却会拖慢 OVP/UVP，所以快速保护走独立比较器。
- **NTC 分压**：NTC 阻值随温度指数下降，节点电压随之下降；β 模型只是近似，实际还要考虑 NTC 容差、β 容差、自热、引线电阻和 ADC 参考误差。开路/短路检测是独立诊断，不能只靠温度换算。
- **去抖状态机**：每次采样若故障成立就累加 `dt_ms`，正常就清计数；达到 `debounce_ms` 才置 `tripped`。锁存后只有明确清除条件（如温度回滞、冷却时间、重新上电）才允许恢复。
- **软启动**：用电流源/限流环给输出电容充电，`dV/dt` 由电流上限和电容决定；控制器要监控 VBUS 是否单调上升、是否卡在限流、是否触发 UVP。
- **热模型**：稳态 `Tj=Tamb+P_loss×Rth`；瞬态是热容充放电，短时脉冲可以靠热容撑住，但持续功率必须按稳态降额。NTC 和结温之间有热阻/热容，软件要用时间常数和限值做补偿。
- **故障安全态**：默认关闭、硬件拉低、双向阻断是「失效导向安全」；任何单点故障（MCU 死机、ADC 失效、NTC 开路、I2C 超时）都不应让 VBUS 无限输出。

## 进一步用法（正常 + 失败/边界）

### 正常用法

完整脚本入口：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/12_protection_thermal.py
```

上面的第 1–6 节就是这条命令的真实输出。热降额搜索与保护去抖可直接复用：

```python
# 路径：embedded/pd_charger/code/12_protection_thermal.py
from charger_power import ProtectionMonitor

mon = ProtectionMonitor(debounce_ms=5)
# 持续故障 5ms 后：mon.sample(22000, 2000, 55.0, dt_ms=1) 返回 OVP
# mon.tripped.code == "OVP"，mon.tripped.latched == True
```

### 边界与失败案例

下面命令实际验证了 24V 饱和、NTC 开路近似和 4ms/5ms 去抖边界：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=embedded/pd_charger/code \
  .scratch/radar-env/bin/python - <<'PY'
from charger_power import ProtectionMonitor
from importlib import import_module

m = import_module('12_protection_thermal')
print('adc_24v_sat=', m.vbus_to_code(24000),
      'decoded=', round(m.code_to_vbus(m.vbus_to_code(24000)), 1))
print('ntc_open_25k=', round(m.ntc_divider_mv(-40.0), 1), 'mV')

for ms in (4, 5):
    mon = ProtectionMonitor(debounce_ms=5)
    for _ in range(ms):
        mon.sample(22000, 2000, 55.0, dt_ms=1)
    print(f'ovp_{ms}ms_tripped=', mon.tripped.code if mon.tripped else None)
PY
```

本机实测输出：

```text
adc_24v_sat= 4095 decoded= 23100.0
ntc_open_25k= 3219.9 mV
ovp_4ms_tripped= None
ovp_5ms_tripped= OVP
```

边界解释：

- **24V 饱和**：超过 23.10V 满量程后码固定 4095，解码仍是 `23100.0mV`；无法知道真实是 24V 还是 48V。做 EPR 不能复用 7:1 分压，必须重新设计量程和安规。
- **NTC 开路/极冷**：-40°C 时 `V_ntc=3219.9mV`，接近 3.3V；若传感器开路也接近这个值，软件必须把「过高电压」判为传感器异常/安全态，而不是当成正常低温。
- **4ms 不跳、5ms 才跳**：`ovp_4ms_tripped=None`、`ovp_5ms_tripped=OVP`，正好验证去抖计数边界。2ms 尖峰被接受，持续 5ms 才触发锁存。
- **如果 ADC 只靠 10kHz 轮询，5ms 去抖可能错过快速短路**：10kHz 是 100µs/次，能采到，但关断延迟仍远大于硬件比较器的 `<=1µs`；短路能量必须由硬件路径先切断。
- **如果 NTC 只做高温判断**：开路时电压升高不会触发 OTP，可能继续满功率；要同时检查合理范围、开路/短路、变化率。

### 硬件台架（guided）

- 用可编程电源 + 电子负载扫 OVP/UVP/OCP/SCP，记录跳闸点、去抖、锁存和 VBUS 残余电压；用示波器看关断延迟。
- 用温箱/热风枪/热电偶验证 NTC 读数与 MOSFET/变压器温升，测试 NTC 开路、短路、漂移；测整机 25/45/55°C 降额曲线。
- 用示波器测软启动浪涌、输出电容充电、`dV/dt` 和 UVP 屏蔽窗口；带载/空载分别测。
- 做故障注入：比较器卡死、MCU 复位、I2C 超时、看门狗、VBUS 开关短路/开路；确认最终进入安全态。
- 安规和异常温升/短路/过载按 IEC 62368-1 等标准在认证实验室验证（`guided`）。

## 对比取舍表

### 硬件比较器 vs MCU 软件

| 维度 | 硬件比较器 | MCU ADC + 软件 |
|---|---|---|
| 响应时间 | 约 `<=1µs` | 采样/滤波/去抖，约 100µs–5ms |
| 独立性 | 不依赖 MCU 时钟/固件 | 依赖 MCU、时钟、ADC 和代码 |
| 灵活性 | 阈值固定/少量可调 | 可分类、日志、迟滞、策略/重启 |
| 成本/复杂度 | 比较器/基准/布局成本 | 复用 ADC，但软件验证工作量大 |
| 适合职责 | OVP/SCP/逐周期 OCP/硬件 OTP | 去抖确认、锁存、日志、降额、恢复 |
| 风险 | 阈值漂移、比较器故障 | 软件 bug、采样延迟、MCU 卡死 |

### 故障响应策略

| 策略 | 适用故障 | 优点 | 风险/限制 |
|---|---|---|---|
| 锁存，需重新上电/插拔 | OVP、SCP、严重 OCP | 防止反复拉弧/热冲击 | 用户体验差，需明确提示和日志 |
| 冷却后有限重试 | OTP、瞬时过载 | 可自恢复，减少插拔 | 需要迟滞、计数和最大重试次数 |
| 自动恢复（带迟滞） | UVP、输入恢复 | 简单 | 输入抖动时会反复开关，必须限制 |
| 禁止重启 | 硬件损坏、NTC 开路、比较器故障 | 失效安全 | 需诊断和售后策略 |

### 温度传感器

| 方案 | 优点 | 局限 | 关联 |
|---|---|---|---|
| NTC 分压 + ADC/比较器 | 成本低、响应快、可做硬件 OTP | 非线性、容差/自热、断开像冷 | 本章主模型 |
| 数字温度传感器（I2C） | 线性、易读、可多点 | 需要通信、失效诊断、响应较慢 | 可作为冗余/监测 |
| 芯片内部温度 | 接近 MOSFET/控制器 | 不等于电感/变压器热点 | 适合过温保护与降额 |

## 踩雷集锦

1. **错误直觉：有 5ms 软件去抖就能保护短路。**
   **正确认识**：短路电流和能量在微秒级就可能损坏器件；软件 5ms 只负责确认/锁存，OVP/SCP/OCP 必须另有 `<=1µs` 的硬件比较器和驱动关断路径。

2. **错误直觉：NTC 电压高说明温度高。**
   **正确认识**：本电路 NTC 在下臂，温度升高阻值下降、电压下降；高电压表示冷或开路，低电压表示热或短路。开路必须单独诊断并进入安全态。

3. **错误直觉：12-bit ADC 量程 23.1V，可以直接测 28/36/48V EPR。**
   **正确认识**：超过 23.1V 会饱和到 4095，无法区分高压值；EPR 要改分压/量程切换，并满足高压绝缘和安规间距。

4. **错误直觉：OTP 110°C 就是芯片结温 110°C。**
   **正确认识**：NTC 测的是板级热点，和结温之间有热阻、热容和位置差；阈值要留裕量并做温箱/热电偶校准。

5. **错误直觉：故障跳闸后自动重启越快越好。**
   **正确认识**：无限重启会反复热冲击、拉弧或掩盖根因；应按故障类型选择锁存、冷却重试、有限重试或禁止重启，并记录故障日志。

6. **错误直觉：软启动设定 1ms 就一定能 1ms 到达 20V。**
   **正确认识**：470µF、20V、1ms 需要 9.40A，3A 限流会把它拉长到 3.2ms；软启动还受负载、限流、UVP 屏蔽和热折返影响。

7. **错误直觉：`derate=0` 表示模型坏了。**
   **正确认识**：`derate=0` 表示该工作点结温已到/超过最大 125°C，不可持续；要热设计或降额到 `1847mA/36.94W` 这一档。

## 进阶：再往深一层

- **窗口比较器与冗余**：设计独立 OVP/UVP 窗口、硬件 OTP 和逐周期 OCP；关键安全路径要有独立基准、失效诊断和可测试点。
- **采样前端**：分析 RC 滤波、比较器传播延迟、前沿消隐（LEB）和噪声尖峰；在「抗误跳」与「快速保护」之间做定量取舍。
- **热瞬态与降额**：用 Foster/Cauer 热网络模拟短时过载、NTC 时间常数和多热源耦合；设计随温度连续降额或 PPS 调压，而不是只做二值 OTP。
- **故障注入与安全态**：模拟 MCU 复位、ADC 卡死、I2C 超时、NTC 开路、VBUS 开关短路；验证看门狗、硬件拉低、双路阻断和日志。
- **认证与异常测试**：按 IEC 62368-1/EMC 要求做短路、过载、异常温升、绝缘、接触电流和 ESD/EFT/浪涌；分清 desk 检查与实验室证据。
- **NVM 日志与恢复**：记录故障码、温度、VBUS/IBUS、重试次数；设计掉电保存、寿命和隐私边界，避免频繁写 Flash。

## 动手练习

1. 把 VBUS 分压从 7:1 改到 10:1/16:1，重新计算满量程和 LSB，验证 24V/48V 的饱和边界，并解释对 OVP 阈值的影响。
2. 把 `ProtectionMonitor(debounce_ms=5)` 改成 2ms/10ms，测试 2ms 尖峰、4ms、5ms 持续故障，画出误跳与延迟的取舍。
3. 把软启动限流从 3A 改到 2A/5A，计算 470µF、20V、目标 1ms 的实际上升时间；判断 UVP 屏蔽窗口需要多长。
4. 把 `Rth` 从 18 改到 10 和 6.6°C/W，环境 45°C，求 20V 下的最大可持续电流和功率；解释达到 100W 需要什么热设计。
5. 用 `ntc_r_ohm`/`ntc_divider_mv` 模拟 NTC 开路（R 很大）和短路（R≈0），设计合理范围、变化率和故障安全策略；说明为什么只看 `T>=110°C` 不够。
6. 写一个故障处理状态表：SCP/OVP/OCP/UVP/OTP 各自的硬件动作、软件去抖、锁存/重试、冷却时间、日志和恢复条件。

## 本章重点整理

- VBUS ADC（12-bit、7:1、3.3V）满量程 `23.10V`、LSB `5.64mV`；它覆盖 SPR/PPS，但不能直接测 28–48V EPR。
- NTC 分压随温度升高而下降：25°C `1650mV`，110°C `165.8mV`，125°C `114.3mV`；110°C 是软件/硬件 OTP 阈值的教学点。NTC 开路会看起来像冷，必须单独诊断。
- OVP/UVP/OCP/OTP/SCP 在 `debounce=5ms` 下，2ms 尖峰被拒绝，持续故障在第 5ms 跳闸并锁存。
- 软启动受输出电容和电流限流支配：470µF/20V/1ms 需要 9.40A，3A 限流使实际上升时间变为 `3.2ms`。
- 45°C、`Rth=18°C/W`、20V/5A、效率 93% 时结温 `180.5°C`；必须降额到约 `1847mA/36.94W`，或通过更低热阻/更高效率重新设计。
- 硬件比较器负责微秒级安全关断，软件负责毫秒级去抖、分类、锁存、日志和有限恢复；两者不能互相替代。
- 故障后要进入默认关闭的安全态，按故障类型选择锁存、冷却重试或禁止重启，不能无限自动重启。

## 自我检核

- [ ] 能由 3.3V、12-bit、7:1 分压算出 `23.10V` 满量程和 `5.64mV/LSB`
- [ ] 能解释 NTC 电压随温度下降，并说明开路/短路的失效表现
- [ ] 能说出 OVP/UVP/OCP/OTP/SCP 的判据、优先级和去抖行为
- [ ] 能解释 2ms 尖峰为什么不跳、5ms 持续故障为什么锁存
- [ ] 能算出 470µF/20V 软启动的浪涌电流，并解释 3A 限流为何把 1ms 拉到 3.2ms
- [ ] 能算出 20V/5A、45°C、Rth=18 时的 `Tj=180.5°C` 和降额到 `1847mA/36.94W`
- [ ] 能区分硬件比较器、逐周期限流和 MCU 软件确认的职责
- [ ] 能设计故障安全态和至少两种不同的重启策略

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：Source/Sink 策略引擎、Hard Reset/错误恢复、VBUS 上下电与过压/过流相关要求。
  - **学什么/关联**：分清协议恢复和硬件保护；本章的 OVP/UVP/OCP 是产品功率保护，不等于协议层的 Hard Reset。

- **[Linux Kernel Power Supply Class Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档
  - **读哪里**：`voltage_now`、`current_now`、`temp`、`health`、`online` 等属性与充电器状态。
  - **学什么/关联**：把本章的 VBUS/IBUS/NTC/故障状态映射到 Linux 侧可观测接口，便于系统日志与调试。

- **[Linux Kernel Thermal Sysfs API](https://docs.kernel.org/driver-api/thermal/sysfs-api.html)** — Linux 内核文档
  - **读哪里**：thermal zone、trip point、cooling device、governor 和温度阈值/迟滞。
  - **学什么/关联**：把 OTP、热折返和降额策略与内核 thermal 框架对照；理解 trip 的温度迟滞和冷却动作。

- **《Fundamentals of Power Electronics》** — Robert W. Erickson, Dragan Maksimović（Springer）
  - **读哪里**：开关损耗、器件应力、变换器效率与热设计相关章节。
  - **学什么/关联**：从损耗模型推导为什么 `Rth` 和效率会决定降额；本章的 `PowerStage` 是它的集总教学模型。

- **《The Art of Electronics》** — Paul Horowitz, Winfield Hill（Cambridge University Press）
  - **读哪里**：晶体管/MOSFET 开关、限流、比较器、热与保护电路相关章节。
  - **学什么/关联**：补齐硬件比较器、采样前端、软启动和故障安全态的电路直觉。

> 下一章进入原理图、PCB 与 EMI：把本章的采样、保护、热回路和功率器件真正落到布局与测量上。

→ [Ch 13 原理图、PCB 与 EMI](./13-schematic-pcb-emi.md)
