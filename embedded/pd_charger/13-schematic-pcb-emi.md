# Ch 13 — 原理图阅读、TVS/ESD、MOSFET 与 PCB/EMI 检查表

> **目标**：建立一套可复用的硬件审查顺序：先读原理图功能块，再做 VBUS TVS/ESD 与 MOSFET 选型估算，最后检查地平面、热回路和 EMI 布局。能解释 `13_schematic_pcb.py` 的每一行输出，并明确区分「教学检查表/参数化估算」与「EDA DRC、实物测量、认证实验室结论」。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4），本章脚本 [`code/13_schematic_pcb.py`](./code/13_schematic_pcb.py)（仅标准库）。本章涉及的效率、温升、浪涌、ESD、EMI 均以 `hardware_lab=guided` 标记，必须用示波器、电子负载、温箱、ESD/浪涌发生器和 EMC 暗室验证。

## 为什么需要这个？

协议跑通不代表硬件能卖。一个 65W/100W PD 充电器最常见的返工点，往往不在状态机，而在下面这些「看起来只是原理图/PCB 细节」的地方：

- VBUS 上放了 20V standoff 的 TVS，20V 合同下正常工作，但 21V 瞬态或 EPR 场景下先导通、漏电甚至烧毁。
- TVS 的钳位电压 `Vc` 高于后级芯片的绝对最大额定值，浪涌来了以后「TVS 没坏，后级先坏」。
- CC/D+/D- 上用了 5pF ESD 器件，ESD 等级看起来很高，但 USB2 High-Speed 眼图被电容吃掉。
- VBUS 开关选了 30V/20V 低压 MOSFET，静态算起来导通电阻很低，却没有留出漏极电压应力余量。
- MOSFET 只按 25°C 的 `Rds(on)` 算，忽略自热后 `Rds` 上升，结温一路爬到失效。
- 地平面被功率回路切出长槽，采样地和大电流回流共阻抗，ADC 读到的 VBUS/电流一直抖。
- SW 节点铜皮铺得很大、栅极驱动环路很长，传导/辐射发射在预兼容阶段就超标。

这些问题不会因为 Python 仿真通过而消失。脚本的定位是：把**选型检查条件和审查清单显式化**，让你在画板前先问对问题；它不是 EDA DRC，也不是示波器/暗室实测。真实项目要把本章清单变成硬件评审 gate，再用实验室数据闭环。

## 先建立直觉

### 直觉 1：TVS 选型是在两个电压边界之间找器件

```text
VBUS 正常最高电压                 下游芯片绝对最大额定值
      21 V                                 30 V
       │                                   │
       ▼                                   ▼
───────┬───────────────────────────────────┬──────────► 电压
       │                                   │
       │  TVS 在正常工作时必须“不动作”       │
       │  Vrwm >= 21V                      │
       │                                   │
       │        TVS 钳位后必须低于 30V      │
       │        Vc <= 30V                  │
       │                                   │
       │  Vbr 是击穿起点；Vc 是给定 Ipp 下的钳位电压
       │  还要看电容 C：VBUS 可较大，D+/D- 必须很小
```

读 TVS 数据手册时，至少分清四个量：

1. `Vrwm`（working voltage）：正常工作时允许长期施加的反向电压。
2. `Vbr`（breakdown voltage）：开始明显雪崩击穿的电压。
3. `Vc`（clamping voltage）：在指定浪涌电流 `Ipp` 下器件两端的钳位电压。
4. `C`（junction capacitance）：对高速信号和 EMI 都有影响。

直觉上，TVS 像一个「只在过压时打开的泄放阀」：正常电压下不能漏电/发热，过压时必须把电压压到后级能承受的范围。只看 `Vrwm` 不看 `Vc`，或者只挑低 `Vc` 不看电容，都会留下隐患。

### 直觉 2：MOSFET 的热是自洽的，不是一次算完

MOSFET 的导通电阻随温度上升，而损耗又让温度上升：

```text
Tj 未知
  │
  ├─► Rds_hot = Rds25 × [1 + α × (Tj - 25)]
  │
  ├─► Pcond = I² × Rds_hot
  ├─► Pgate = Qg × Vgs × fsw
  │
  └─► Tj_new = Ta + (Pcond + Pgate) × RthJA
          │
          └──────────► 用 Tj_new 再算一轮 Rds_hot
```

所以脚本做 4 次迭代，而不是拿 25°C 的 `Rds(on)` 直接乘电流平方。这个模型仍然很粗：没有开关交叠损耗、没有体二极管反向恢复、没有 PCB 铜箔瞬态热容、没有 MOSFET 之间的热耦合；但它足以把「40V DFN vs 20V SOT23」这类数量级错误提前暴露出来。

### 直觉 3：地平面和 EMI 的核心是「回路面积 + 回流路径」

```text
功率热回路（尽量小）:
  bulk cap ── MOS ── 变压器/SW ── 地回流
      │                                 │
      └────────── 高频 di/dt 环路 ──────┘
  面积越大 → 寄生电感越大 → 振铃/尖峰/辐射越强

采样回流（必须独立、Kelvin）:
  采样电阻两端 ── 差分走线 ── ADC
      不要与 SW/大电流回流共用一段地铜
```

EMI 不是最后「加几个电容」就能解决的事情。开关电源的辐射源和传导源，首先由**热回路面积、SW 节点 dv/dt、栅极驱动环路、Y 电容位置、输入滤波器与连接器之间的路径**决定。布局检查表要在画板阶段使用，暗室测试只是验证结果。

## 核心：运行脚本与真实输出

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/13_schematic_pcb.py
```

本机真实输出（已与 `.scratch/pd_samples/group1.txt` 对应段落逐行核对）：

```text
== 1. TVS/ESD 选型检查（VBUS max=21V，下游 abs max=30V） ==
VBUS-20V-standoff      Vrwm=20.0V Vbr=22.2V Vc=32.4V C=1000.0pF issues=['Vrwm 20.0V < 21.0V', 'Vc 32.4V > abs_max 30.0V']
VBUS-24V-standoff      Vrwm=24.0V Vbr=26.7V Vc=38.9V C=1000.0pF issues=['Vc 38.9V > abs_max 30.0V']
VBUS-24V-lowclamp      Vrwm=24.0V Vbr=26.7V Vc=29.5V C= 800.0pF issues=none

== 2. 信号线 ESD（CC/D+/D-，5.5V，USB2 HS 电容上限 1pF） ==
SIG-5.5V-lowcap      Vrwm= 5.5V Vc=12.0V C= 0.3pF issues=none
SIG-5.5V-highcap     Vrwm= 5.5V Vc=12.0V C= 5.0pF issues=['C 5.0pF > 1.0pF']

== 3. VBUS MOSFET 选型（I=5A，Vds stress=30V，Vgs=10V，f=300kHz，Ta=45C） ==
40V-DFN5x6-2.5m  Vds=  40V Id=50.0A Rds_hot= 2.76mOhm Pcond=0.069W Pgate=0.090W Tj= 51.4C issues=none
30V-DFN-2.0m     Vds=  30V Id=60.0A Rds_hot= 2.22mOhm Pcond=0.055W Pgate=0.105W Tj= 52.2C issues=['Vds 30.0V < 1.25x30V']
40V-SOT23-8m     Vds=  40V Id= 5.0A Rds_hot= 9.71mOhm Pcond=0.243W Pgate=0.036W Tj= 78.4C issues=['Id 5.0A < 1.5x5A']
20V-SOT23-40m    Vds=  20V Id= 2.5A Rds_hot=68.00mOhm Pcond=1.080W Pgate=0.012W Tj=200.0C issues=['Vds 20.0V < 1.25x30V', 'Id 2.5A < 1.5x5A', 'Tj > 200C (thermal runaway in linear model)']

== 4. 原理图阅读清单（逐项核对，不是实测） ==
[AC 输入     ] 保险丝/压敏/X-Y 电容/泄放电阻，额定电压与安规距离
[PFC/母线    ] 母线电容耐压与纹波电流，启动/浪涌路径
[反激变压器     ] 同名端、匝比、漏感尖峰吸收（RCD/钳位）、隔离带
[同步整流      ] SR 控制器供电、Vds 检测、死区与反向电流防止
[buck-boost] 输入/输出电容、电感饱和电流、SW 节点、栅极驱动
[VBUS 开关   ] 背靠背 MOSFET、体二极管方向、软启动与泄放
[CC/PD     ] CC1/CC2 串阻与 ESD、Rp/Rd、VCONN 开关、ADC 采样
[反馈/环路     ] 分压/基准、补偿网络、采样点 Kelvin 连接
[保护        ] OVP/UVP/OCP/OTP/SCP 阈值、去抖、锁存与恢复
[测试点       ] VBUS/CC/SW/栅极/地弹、可测性与调试接口

== 5. 地平面检查表 ==
[CHECK] 地平面完整性     功率热回路下方不切槽；按电流路径分区/单点连接
[CHECK] 采样地        VBUS/电流采样走 Kelvin 差分，远离 SW 节点
[CHECK] 散热地        MOSFET/电感散热焊盘 via 阵列与铜面积
[CHECK] 连接器地       Type-C 外壳/屏蔽地与信号地按 ESD/EMI 策略连接
[CHECK] 大电流回流      输入/输出电容回流路径最短，避免共阻抗耦合

== 6. EMI 布局检查表（实测需 spectrum/EMC chamber） ==
[CHECK] 热回路面积      bulk cap - MOS - 变压器/SW - 地回流最小化
[CHECK] SW 节点铜皮    短而小，避免天线效应；必要时加 RC 吸收
[CHECK] 栅极驱动环路     驱动电阻靠近 MOS，减小 dv/dt 与振铃
[CHECK] 输入滤波       共模电感、X/Y 电容、差模电感靠近输入端
[CHECK] 变压器/电感     屏蔽/磁芯方向，下方禁布高频走线
[CHECK] Y 电容       跨接隔离带，容量/耐压满足漏电流与安规
[CHECK] 时钟/数字      远离功率区，地平面完整，接口滤波
[CHECK] ESD 路径     TVS 靠近连接器，先经过 TVS 再进芯片
summary: schematic=10 ground=5 emi=8 items; hardware_lab=guided for measurements
```

### 1. TVS/ESD 结果怎么读

| 候选 | Vrwm | Vc | 电容 | 模型判定 | 关键原因 |
|---|---:|---:|---:|---|---|
| `VBUS-20V-standoff` | 20.0V | 32.4V | 1000pF | FAIL | `Vrwm < 21V` 且 `Vc > 30V` |
| `VBUS-24V-standoff` | 24.0V | 38.9V | 1000pF | FAIL | 耐压够，但高钳位把 38.9V 送到后级 |
| `VBUS-24V-lowclamp` | 24.0V | 29.5V | 800pF | PASS（模型） | 24V standoff 且 29.5V ≤ 30V，仅余 0.5V |

这里有两个独立的检查维度：

- **正常电压维度**：`Vrwm >= VBUS_max`。脚本取 21V，所以 20V standoff 先被淘汰。
- **钳位维度**：`Vc <= downstream_abs_max`。脚本取 30V，所以 38.9V 的高钳位版本被淘汰，只有 29.5V 低钳位版本通过。

注意 `PASS` 只说明它在这个简化条件下没有 `issues`。29.5V 对 30V 只有 0.5V 余量，实际还要叠加 TVS 容差、温度漂移、PCB 寄生电感造成的过冲、浪涌波形与 `Ipp` 降额。真实选型必须查数据手册曲线，并用浪涌发生器验证。

信号线部分，`SIG-5.5V-lowcap` 的 0.3pF 通过 1pF 上限；`SIG-5.5V-highcap` 的 5.0pF 被判为超过 USB2 High-Speed 的电容预算。这里脚本把 CC/D+/D- 都按 1pF 教学上限检查；真实项目中，CC 与 D+/D- 的电容要求、封装寄生和走线电容要分别核对规范与器件手册，不能把 5pF 器件随手放到 D+/D- 上。

### 2. MOSFET 结果怎么读

| 候选 | Vds / Id | Rds_hot | Pcond / Pgate | Tj | 模型判定 |
|---|---|---:|---:|---:|---|
| `40V-DFN5x6-2.5m` | 40V / 50A | 2.76mΩ | 0.069W / 0.090W | 51.4°C | PASS |
| `30V-DFN-2.0m` | 30V / 60A | 2.22mΩ | 0.055W / 0.105W | 52.2°C | FAIL：Vds 余量不足 |
| `40V-SOT23-8m` | 40V / 5A | 9.71mΩ | 0.243W / 0.036W | 78.4°C | FAIL：Id 余量不足 |
| `20V-SOT23-40m` | 20V / 2.5A | 68.00mΩ | 1.080W / 0.012W | 200.0°C（截顶） | FAIL：Vds、Id、热全部失败 |

需要特别说明：脚本中的 30V 候选是 `30V-DFN-2.0m`（不是 SOT23），它虽然 `Rds_hot` 只有 2.22mΩ、`Tj` 只有 52.2°C，仍因 `30V < 1.25×30V = 37.5V` 失败；若把 30V 候选换成 SOT23，Vds 仍低于 37.5V，结论不变。40V SOT23 虽然耐压通过，但 `Id=5A < 1.5×5A=7.5A` 失败。20V SOT23 则同时触犯 Vds、Id，并在自热迭代中到达 200°C 截顶，被标为线性模型热失控。结论不是「某个封装一定不行」，而是：**耐压、电流、封装热阻、导通电阻必须一起看；本模型中 30V/20V 候选均失败。**

### 3. 三张检查表的用途

脚本输出末尾统计为 `schematic=10 ground=5 emi=8`，共 23 个检查点。它们全部是人工审查清单，不是 EDA 自动检查：

| 清单 | 数量 | 用途 | 产出证据 |
|---|---:|---|---|
| 原理图阅读清单 | 10 | 按 AC 输入、母线、变压器、SR、buck-boost、VBUS、CC/PD、反馈、保护、测试点逐块读图 | 标注过的原理图、风险问题单 |
| 地平面检查表 | 5 | 检查热回路、采样地、散热地、连接器地、大电流回流 | PCB 叠层/地平面截图、回流路径标注 |
| EMI 布局检查表 | 8 | 检查热回路面积、SW 铜皮、栅极环路、输入滤波、磁性件、Y 电容、数字时钟、ESD 路径 | 布局评审记录、近场探头/暗室预扫数据 |

## 底层机制：它是怎么运作的？

### TVS 检查函数

脚本 [`code/13_schematic_pcb.py:28-37`](./code/13_schematic_pcb.py) 的核心逻辑是：

```python
# embedded/pd_charger/code/13_schematic_pcb.py:28-37
def check(self, vbus_max_v: float, downstream_abs_max_v: float,
          cap_limit_pf: float | None = None) -> list[str]:
    issues: list[str] = []
    if self.vrwm_v < vbus_max_v:
        issues.append(f"Vrwm {self.vrwm_v}V < {vbus_max_v}V")
    if self.vc_v > downstream_abs_max_v:
        issues.append(f"Vc {self.vc_v}V > abs_max {downstream_abs_max_v}V")
    if cap_limit_pf is not None and self.cap_pf > cap_limit_pf:
        issues.append(f"C {self.cap_pf}pF > {cap_limit_pf}pF")
    return issues
```

这里没有模拟 TVS 的 I-V 曲线，也没有模拟源阻抗、走线电感和浪涌波形；它只是把三个最常见的选型边界写成代码。真实 TVS 的关键在于：

- 浪涌电流波形（例如 8/20us、10/1000us）下的 `Vc` 会随电流变化；
- `Vrwm` 在最高工作温度和容差下的有效值；
- 结电容在目标频率下的影响，以及封装/走线寄生；
- 多次浪涌后的老化、漏电流和热失效；
- 器件靠近连接器的摆放顺序，是否先经过 TVS 再进入后级。

### MOSFET 自热迭代

脚本 [`code/13_schematic_pcb.py:52-92`](./code/13_schematic_pcb.py) 使用温度系数 `0.004/°C` 的线性模型：

```python
# embedded/pd_charger/code/13_schematic_pcb.py:66-70
for _ in range(4):
    p_cond = self.conduction_loss_w(i_a, min(tj_c, 200.0))
    p_gate = self.gate_loss_w(vgs_v, f_hz)
    raw_tj = ambient_c + (p_cond + p_gate) * self.rth_ja_c_per_w
    tj_c = min(raw_tj, 200.0)
    if raw_tj > 200.0:
        break
```

对 40V DFN 的 100W 检查条件（5A、30V 应力、Vgs=10V、300kHz、Ta=45°C）：

```text
Rds_hot = 2.5mΩ × (1 + 0.004 × (51.4 - 25)) ≈ 2.76mΩ
Pcond   = 5² × 2.76mΩ ≈ 0.069W
Pgate   = 30nC × 10V × 300kHz = 0.090W
Tj      = 45°C + (0.069 + 0.090) × 40°C/W ≈ 51.4°C
```

判定逻辑还包括：

- `Vds >= 1.25 × Vds_stress`：30V 应力要求至少 37.5V 耐压；
- `Id >= 1.5 × I`：5A 负载要求至少 7.5A 额定电流；
- `Vgs <= Vgs_max` 且 `Vgs >= Vgs_th + 2.5V`：既要防栅极过压，也要保证驱动余量；
- 结温目标：超过 100°C 报警，超过 200°C 在线性模型里视为热失控。

真实器件还要看 SOA、雪崩能量、体二极管反向恢复、栅极电荷与驱动损耗、封装热阻测试条件、PCB 铜面积和多个 MOSFET 的相互加热。这个模型适合筛选明显不合理的候选，不适合替代 datasheet 和实测。

### 为什么地平面和布局会改变波形

开关电源的电流不是连续的，而是以高 `di/dt` 在热回路里切换。回路面积 `A` 和寄生电感 `L` 会带来：

- 关断时的电压尖峰：`V_spike ≈ L × di/dt`；
- SW 节点振铃，抬高 MOSFET 的 Vds 应力；
- 共阻抗耦合，把功率回流噪声叠加到 ADC/CC 采样；
- 天线效应，把高频电流变成辐射发射。

所以地平面检查不是「地越多越好」，而是要让**大电流回流沿最小阻抗路径回到源端**，同时给采样信号保留独立的 Kelvin 差分路径。EMI 布局也不是追求某种神秘走线，而是缩小热回路、控制 SW 铜皮面积、缩短栅极驱动环路、把输入滤波器和 Y 电容放在正确位置，并让 ESD 电流先经 TVS 泄放。

## 进一步用法与重要变体

下面用同一份脚本做两个变体，均在本机实际运行：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=embedded/pd_charger/code PYTHONDONTWRITEBYTECODE=1 \
  .scratch/radar-env/bin/python - <<'PY'
from importlib import import_module
m13 = import_module("13_schematic_pcb")

t = m13.TVS("VBUS-24V-lowclamp", 24.0, 26.7, 29.5, 12.0, 800.0, "VBUS")
print("abs_max_29V:", t.check(21.0, 29.0))

m = m13.MOSFET("40V-DFN5x6-2.5m", 40.0, 50.0, 2.5, 20.0, 1.6, 30.0, 40.0)
print("65W_3.25A:", m.evaluate(3.25, 24.0, 10.0, 300_000.0, 45.0))
print("100W_5A:", m.evaluate(5.0, 30.0, 10.0, 300_000.0, 45.0))
PY
```

真实输出：

```text
abs_max_29V: ['Vc 29.5V > abs_max 29.0V']
65W_3.25A: {'rds_hot_mohm': 2.75, 'p_cond_w': 0.029, 'p_gate_w': 0.09, 'tj_c': 49.8, 'issues': []}
100W_5A: {'rds_hot_mohm': 2.76, 'p_cond_w': 0.069, 'p_gate_w': 0.09, 'tj_c': 51.4, 'issues': []}
```

读法：

- 把下游绝对最大额定值从 30V 收紧到 29V，原本通过的 29.5V 低钳位 TVS 立刻失败。这说明「余量 0.5V」不是稳健设计；实际 datasheet 容差和瞬态过冲很容易把它吃掉。
- 同一颗 40V DFN 在 65W（20V/3.25A、应力 24V）下 `Tj=49.8°C`，在 100W（20V/5A、应力 30V）下 `Tj=51.4°C`；因为栅极损耗占比不低，负载电流翻倍时温升并没有同比例翻倍。不要用「电流翻倍所以温度翻倍」的线性直觉做预算。
- 真实选型还要改变 `Ipp`、浪涌波形、环境温度、`RthJA` 的铜箔条件和 `Qg` 驱动电压；每次变更都重新跑检查，不要只改一个数字就下结论。

另一个重要变体是 **EPR/更高 VBUS 场景**：如果产品从 20V 扩展到 28V/36V/48V，原先的 24V standoff 和 30V 下游绝对最大值都失效。此时 TVS、MOSFET、连接器、走线间距和安规都必须重新做，不可以只把 PDO 表里的电压改大。

## 对比与取舍

### 表 1：不同证据等级能回答什么

| 证据等级 | 能回答的问题 | 不能替代 |
|---|---|---|
| 本章 Python 检查表 | 选型边界、明显不合理的耐压/电流/热预算、清单完整性 | EDA DRC、器件实测、浪涌/ESD/EMI 结果 |
| 原理图/PCB 评审 | 拓扑、回流路径、保护顺序、测试点、安规距离初筛 | 认证实验室报告 |
| 示波器/电子负载/温箱 | 实际波形、瞬态、温升、保护动作 | 暗室辐射/抗扰度结论 |
| EMC 暗室/认证实验室 | EN 55032/55035、IEC 61000-4-x、IEC 62368-1 等正式验证 | 量产一致性与供应链审核 |

### 表 2：封装与应力的取舍

| 选择 | 优点 | 代价/风险 | 适用直觉 |
|---|---|---|---|
| 40V DFN 大封装 | 耐压、电流、热阻余量较好；本模型 100W 通过 | 面积、成本、栅极电荷可能更大 | 100W/5A VBUS 开关优先考虑 |
| 30V 低 Rds 器件 | 导通损耗低、静态温升好看 | 30V 应力下耐压余量不足 | 不能只看 Rds，先过 Vds 降额 |
| 40V SOT23 | 耐压够、封装小 | 额定 Id 和热阻不足，5A 下失败 | 小封装不等于能扛大电流 |
| 20V SOT23 | 便宜、体积小 | Vds/Id/热全部不足，模型热失控 | 只能用于低压小电流支路，需重新核算 |

### 表 3：TVS 与 ESD 的取舍

| 需求 | 优先看 | 常见误判 |
|---|---|---|
| VBUS 浪涌 | Vrwm、Vc、Ipp、封装功率 | 只看 Vrwm，不看 Vc |
| D+/D- 高速 | 结电容、封装寄生、插损/眼图 | 只看 ESD 等级，忽略 5pF 电容 |
| CC 线 | 电容、钳位、靠近连接器 | 把 CC 当普通低速信号随意放 TVS |
| 多口/EPR | 更高 VBUS 下的 Vrwm 与 Vc | 沿用 20V 产品 BOM |

## 踩雷集锦

1. **把 20V standoff TVS 用在 21V VBUS 上**：20V 合同下可能正常，但 21V 瞬态、线缆振铃或 EPR 场景会先导通。选型必须用产品允许的最高 VBUS 加容差，而不是标称电压。
2. **只检查 TVS 的 Vrwm，不检查 Vc**：24V standoff 看起来「耐压足够」，但 38.9V 钳位会超过 30V 下游绝对最大值。TVS 不是稳压器，它的任务是泄放浪涌，不是把电压精确调到某个值。
3. **忽略 TVS/ESD 的电容**：5pF 对电源去耦可能无所谓，对 USB2 High-Speed 差分线却可能直接破坏眼图。CC、D+/D-、SBU 的电容预算要分别核对。
4. **用 25°C 的 Rds(on) 算 5A 温升**：自热会让 Rds 上升，形成正反馈；脚本用 4 次迭代，20V SOT23 直接到 200°C 截顶。真实器件还有 SOA 和封装热阻条件。
5. **把教学清单当成 EDA DRC 或实测**：脚本没有网络表、封装、爬电距离、铜厚、过孔、热耦合、示波器波形和暗室数据。`summary` 里的 `hardware_lab=guided` 不是装饰，所有测量项必须进实验室。
6. **地平面「铺满就好」**：如果热回路下面被切槽，回流绕远路，寄生电感上升；如果采样地与功率地共用长路径，ADC 会读到开关噪声。地平面要按电流路径设计，不是按面积堆铜。
7. **ESD 器件离连接器太远**：TVS 放在连接器旁边，才能让 ESD 电流先入地再进芯片；放在芯片旁边，走线本身就会把瞬态耦合到别处。

## 进阶：再往深一层

- **TVS 数据手册的细节**：看 `Ipp` 对应的波形、`Vc` 测试电流、动态电阻 `Rdyn`、漏电流随温度变化、结电容随偏压变化，以及封装的热阻。设计时用「实际浪涌电流下的 Vc」而不是表格里某一个测试点。
- **MOSFET 的 SOA 与雪崩**：Vds 降额只是第一步，还要看线性区 SOA、重复雪崩、体二极管反向恢复、栅极振铃和 dv/dt 引起的误导通。软启动、栅极电阻、RC 吸收和 TVS 要一起设计。
- **Kelvin 采样与地弹**：电流采样电阻两端走差分线，离开大电流回流路径；ADC 参考地、MCU 地、功率地要在原理图上明确连接策略，不能靠「最后铺铜」碰运气。
- **近场探头预扫**：在进暗室前，用近场探头扫变压器、SW 节点、输入滤波器和线缆，找出辐射热点；对比不同 RC 吸收、Y 电容和布局版本的频谱变化。
- **安规距离**：原副边爬电/电气间隙、Y 电容跨接、开槽、外壳开孔和材料可燃性等级属于 IEC 62368-1 的安全设计，不能用「EMI 看起来不错」替代。相关验证在 Ch 15 以 `guided` 展开。
- **热设计验证**：`RthJA` 依赖铜面积、过孔、风道和相邻器件；模型里的 40°C/W 是教学假设，真实板子要用热电偶/红外和温箱测量，并检查最热器件是否在降额区。

## 动手练习

1. 运行 `13_schematic_pcb.py`，把 `VBUS_max` 从 21V 改为 28V，观察三个 TVS 候选的 `issues` 如何变化；解释为什么 24V standoff 也不再够用。
2. 把下游 `abs_max` 从 30V 改为 29V，重跑并记录 `VBUS-24V-lowclamp` 的结果；再改为 31V，比较余量变化。
3. 在 MOSFET 列表里增加一个 `40V-DFN-2.5m` 的 3A 版本，分别用 `I=3.25A` 和 `I=5A` 评估，记录 `Rds_hot`、`Tj` 和 `issues`。
4. 把信号 ESD 的电容上限从 1pF 改为 0.5pF，重跑并说明为什么高速接口的 ESD 选型要提前和眼图/插损一起看。
5. 选一张真实充电器原理图，用本章 10 项原理图清单逐项标注；再对照 PCB 检查 5 项地平面和 8 项 EMI 布局，列出至少 3 个需要实测验证的风险。
6. 写一段 10 行的评审记录模板：每个风险写「现象/检查项/当前余量/需要的 guided 测量/负责人」，不要只写「已检查」。

## 本章重点整理

- 本章脚本是**教学检查表 + 参数化选型估算**，不是 EDA DRC，也不是实测；`hardware_lab=guided` 的项必须进实验室。
- TVS 选型要同时满足 `Vrwm >= VBUS_max`、`Vc <= downstream_abs_max`，并检查电容与浪涌波形；本模型 24V low-clamp `Vc=29.5V` 通过 30V 下游，20V standoff 与 24V 高钳位失败。
- 信号 ESD 的 0.3pF 通过 1pF 教学上限，5.0pF 失败；D+/D- 与 CC 的电容预算要分别核对。
- MOSFET 选型要同时过 Vds 1.25×、Id 1.5×、Vgs 驱动余量和自热迭代；40V DFN 在 5A/30V 下 `Rds_hot=2.76mΩ`、`Tj=51.4°C` 通过，30V DFN、40V SOT23、20V SOT23 分别因耐压、电流、热/耐压/电流失败。
- 原理图 10 项、地平面 5 项、EMI 布局 8 项检查表，核心是读图顺序、热回路面积、回流路径、采样 Kelvin、ESD 路径和滤波位置。
- 真实项目要把清单变成设计评审 gate，再用示波器、电子负载、温箱、ESD/浪涌发生器和 EMC 暗室数据闭环。

## 自我检核

- [ ] 能解释 `Vrwm`、`Vbr`、`Vc`、`Ipp`、结电容各自约束什么。
- [ ] 能说出为什么 20V standoff、24V 高钳位和 24V 低钳位 TVS 在本模型中分别通过/失败。
- [ ] 能解释为什么 0.3pF ESD 通过而 5pF 超过 USB2 HS 教学上限，并指出 CC 与 D+/D- 的差异。
- [ ] 能写出 MOSFET 自热迭代公式，并手算 40V DFN 的 `Rds_hot` 与 `Tj` 量级。
- [ ] 能说明 30V DFN、40V SOT23、20V SOT23 各自失败的原因，而不是笼统说「封装不行」。
- [ ] 能区分教学检查表、EDA DRC、示波器实测、EMC 暗室和认证实验室报告。
- [ ] 能列出至少 5 个地平面/EMI 布局检查点，并解释它们对应的物理机制。
- [ ] 能设计一个从原理图评审到 `guided` 实验室验证的闭环。

## 延伸阅读

1. **USB Power Delivery Specification（USB-IF 官方文档库）**：读 VBUS 电压/电流范围、PDO 与 EPR 相关章节，确认不同合同下的最高 VBUS 与保护要求。用于校准本章 21V/30V 教学假设，不要把教学数字直接当规范限值。
2. **USB Type-C Cable and Connector Specification（USB-IF 官方文档库）**：读 VBUS、CC、D+/D-、连接器针脚与电容/ESD 相关要求。用于理解为什么 CC、D+/D- 和 VBUS 的保护器件不能简单互换。
3. **USB-IF Compliance 官方页面（usb.org）**：查看当前 PD Compliance/PDA 测试计划和互操作性测试入口。用于把 Ch 15 的认证清单和本章的 VBUS/CC 保护设计与正式测试计划对齐。
4. **IEC 62368-1（音视频、信息与通信技术设备安全标准）**：读能量源分类、绝缘、爬电/电气间隙、温升和异常测试章节。用于理解原副边隔离、Y 电容和外壳开孔为什么不能只看 EMI。
5. **《The Art of Electronics》（第 3 版，Horowitz & Hill）**：读 MOSFET、电源、接地与噪声、ESD/保护相关章节。补足器件物理和模拟电路直觉，再回到本章公式做预算。
6. **《Switch-Mode Power Supplies》（Christophe Basso）**：读反激/降压变换器、缓冲吸收、环路和 EMI 布局章节。用于把 SW 节点振铃、RCD/RC 吸收和热回路面积连起来。

> 下一章从硬件检查转向电池与多口策略：1S/2S CC/CV、PDO 档位分配、适配器/线缆降级和热折返。

## 下一章

→ [Ch 14 电池充电与多口功率分配](./14-battery-multiport.md)
