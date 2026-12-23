# Ch 10 — 充电器系统拓扑：反激、LLC、同步整流与 buck-boost

> **目标**：把 65W USB-C PD 充电器的功率链拆成可计算的级：AC-DC 隔离（反激/LLC）、同步整流、DC-DC buck-boost、VBUS 开关。读完你能用效率链解释 65W 输出为什么需要 73.42W 墙插输入，能区分 buck 与 boost 的占空比和电感纹波，能判断同步整流、开关频率、VBUS 开关的取舍，并看懂 Source/Sink/DRP 与 PDO 校验。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5）、Linux x86_64。本章脚本 [`code/10_charger_topology.py`](./code/10_charger_topology.py) 与共享模型 [`code/charger_power.py`](./code/charger_power.py)、[`code/pd_core.py`](./code/pd_core.py) 已在 2026-12-23 本机重跑。效率、热阻、开关时间都是显式教学假设；真实效率、温升和 EMI 必须用功率计、示波器、电子负载与暗室验证，标为 `guided`。

## 为什么需要这个？

PD 协议只决定「对外声明什么电压电流」，真正把电送出去的是功率级。面试里常见的追问，最后都会落到拓扑：

- 为什么 65W 充电器不能只写一个 `20V/3.25A` PDO？因为前级要能供出 65W、效率链要算清、VBUS 开关和线缆要过 3.25A/5A。
- 为什么 5V/5A 输出要用同步整流？肖特基在 5A 下就有 `2.25W` 损耗，同步整流把它降到 `0.145W`。
- 为什么 buck-boost 在 12V 输入、20V 输出时占空比是 `0.4000`，而 24V 输入时是 `0.8333`？因为前者是 boost，后者是 buck。
- 为什么开关频率从 300kHz 提到 600kHz，效率会掉？开关损耗和栅极驱动损耗都随频率线性增加。
- 为什么背靠背 VBUS 开关要用两颗 MOSFET？为了在关断时同时阻断两个方向的体二极管，避免倒灌和无法真正断开。

不建立这张拓扑图，后面调 PPS 纹波、保护跳闸、热降额时就会把「协议问题」「控制问题」「器件损耗问题」混在一起。

## 先建立直觉

先看从墙插到 USB-C 的功率链路。每一级都有自己的效率、损耗和热：

```text
AC 85–264V
  │
  ├─ EMI 滤波 + 整流桥 + PFC ────────────── 约 0.97
  │
  ├─ 隔离 AC-DC：反激 / LLC / ACF ───────── 约 0.97（教学假设）
  │      │
  │      ├─ 变压器：隔离 + 变压
  │      └─ 副边同步整流（SR） ───────────── 约 0.985
  │
  ├─ DC bus（例如 24V / 27V / 36V）
  │
  ├─ DC-DC：4 开关 buck-boost ────────────── 约 0.96
  │      ├─ 电压环 + 电流环
  │      └─ 电感、MOSFET、驱动、采样
  │
  ├─ VBUS 路径：背靠背 MOSFET + 采样/保护 ── 约 0.995
  │
  └─ USB-C VBUS / GND
```

把 DC-DC 单独放大，buck 和 boost 的能量路径不同：

```text
Buck（Vin > Vout）：高边开关导通时给电感充电，关断时续流
  Vin ──[HS]──┬── L ──┬── Vout
              │       │
             [LS]    Cout
              │       │
             GND     GND
  平均关系：D = Vout / Vin          （占空比小于 0.5 时输出低于一半输入）

Boost（Vin < Vout）：低边开关先给电感储能，关断时电感向输出释放
  Vin ── L ──┬──[HS]── Vout
             │         │
            [LS]      Cout
             │         │
            GND       GND
  平均关系：D = 1 - Vin / Vout     （占空比随升压比增大）
```

记住三件事：

1. **拓扑决定能量怎么走，占空比只描述平均电压关系**；实际还有死区、寄生参数、模式切换和环路。
2. **损耗是逐级相加的**：65W 输出对应的墙插输入一定大于 65W，差值是热。
3. **频率和器件选择是取舍**：高频率减小电感/改善瞬态，却增加开关损耗和 EMI；同步整流降低导通损耗，却引入控制器、死区和反向电流风险。

## 核心概念与真实输出

### 1. 隔离级：反激与 LLC 各自解决什么问题

反激（flyback）在开关导通时把能量存进变压器励磁电感，关断时把能量送到副边。CCM 下有伏秒平衡：

```text
Vin · D = (Np/Ns) · Vout · (1 - D)
D = (Np/Ns) · Vout / (Vin + (Np/Ns) · Vout)
```

反激结构简单、成本低、适合中小功率和宽输入范围，但开关管要承受输入电压、反射电压和漏感尖峰，变压器漏感还会带来钳位损耗和 EMI。LLC 用谐振腔（`Lr`、`Cr`、`Lm`）和半桥/全桥实现软开关，适合更高功率和更高效率；代价是谐振参数设计、增益曲线、轻载/短路行为和控制器复杂度都更高，不能用上面那条简单占空比公式直接描述。

脚本只对反激做了公式计算，LLC 的参数与损耗属于 `guided` 硬件/仿真内容，不能用教学模型伪造 LLC 实测。

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/10_charger_topology.py
```

本机实测输出（反激部分，Vin=380V DC，`Np/Ns=8`）：

```text
== 1. 反激 CCM 占空比（Vin=380V DC，Np/Ns=8） ==
vout= 12.0V -> D=0.2017  primary_peak~96V reflected
vout= 24.0V -> D=0.3357  primary_peak~192V reflected
vout= 48.0V -> D=0.5026  primary_peak~384V reflected
```

读法：

- `primary_peak~...` 是反射到原边的电压 `Np/Ns × Vout`，不是开关管的总耐压。实际关断电压还要加上 380V 输入和漏感尖峰，例如 48V 输出时仅反射电压就 384V，总应力已经超过 764V，需更高耐压器件或改变匝比/拓扑。
- 24V 输出时 `D=0.3357`，48V 时 `D=0.5026`；占空比越大，关断时间和反射电压越高，原边开关和吸收电路压力越大。
- 12V/24V/48V 的 DC bus 选择会影响后级 buck-boost 的工作模式：24V bus 给 5–20V 输出主要走 buck，给 48V EPR 输出则必须 boost 或换更高 bus。

**设计取舍**：反激适合成本敏感、65W 以下或需要简单隔离的方案；LLC 适合更高效率、更大功率或需要 ZVS 的方案。65W 以上若用 LLC，后级 buck-boost 仍要处理 PPS 宽范围，不能只靠固定比变压器。

### 2. 65W 效率链：73.42W 墙插输入从哪里来

效率链按从墙插到输出的顺序相乘：

```text
η_total = η_pfc × η_flyback × η_sr × η_buckboost × η_vbus_switch
        = 0.97 × 0.97 × 0.985 × 0.96 × 0.995
        = 0.8853
```

脚本从 65W 输出反推每级输入与损耗，本机实测：

```text
== 2. 65W 效率预算（各值与总效率为教学假设） ==
pfc          p_in= 73.42W loss= 2.20W
flyback      p_in= 71.22W loss= 2.14W
sr           p_in= 69.08W loss= 1.04W
buckboost    p_in= 68.05W loss= 2.72W
vbus_switch  p_in= 65.33W loss= 0.33W
total_eff=0.8853 p_wall=73.42W total_loss=8.42W
```

逐行理解：

- 输出 65.00W；VBUS 级输入 65.33W，所以这一段损耗 `0.33W`。
- 反推到墙插是 `73.42W`，总损耗 `73.42 - 65.00 = 8.42W`。这 8.42W 最终都要通过外壳、PCB、变压器和散热结构散掉。
- 最大单级损耗是 `buckboost 2.72W`，其次是 `pfc 2.20W`、`flyback 2.14W`，三者合计 7.06W；同步整流 `1.04W`，VBUS 路径 `0.33W`。
- `0.8853` 是**整条链**的效率，不是每一级都只有 88.5%。各级效率看起来都在 96%–99.5%，但相乘后损失会累积。
- 这里的 `vbus_switch 0.33W` 是整段 VBUS 路径的教学假设，包含开关、采样、连接器等，不等于下一节单看两颗 MOSFET 的 `Rds_on` 损耗。

工程含义：若产品要求输出 65W，墙插输入和热预算要按 73.42W 量级准备；若在 45°C 环境里散热能力不足，只能降额或提高效率，不能靠把 PDO 改大解决。

### 3. 同步整流 vs 肖特基：5V/5A 的 2.105W 差距

低压大电流输出时，整流器件的导通损耗最敏感。肖特基近似为固定正向压降 `Vf`，同步整流 MOSFET 近似为 `I²·Rds_on` 加栅极驱动损耗：

```text
P_diode = I · Vf
P_sr    = I² · Rds_on + Qg · Vg · f_sw
```

脚本参数：`I=5A`、`Vf=0.45V`、`Rds_on=4mΩ`、`f=300kHz`、`Qg=30nC`、`Vg=5V`。本机实测：

```text
== 3. 同步整流 vs 肖特基（5V 输出，I=5A，f=300kHz） ==
diode_loss=2.250W sr_loss=0.145W saving=2.105W (93.6%)
```

计算对应关系：

- 肖特基：`5 × 0.45 = 2.250W`。
- 同步整流：导通 `25 × 0.004 = 0.100W`，栅极驱动 `30nC × 5V × 300kHz = 0.045W`，合计 `0.145W`。
- 节省 `2.105W`，相对二极管损耗减少 `93.6%`。在 5V/5A 只有 25W 输出的级里，这几乎是 8.4% 的效率差，直接决定温升和外壳设计。

为什么还要用 SR 控制器而不是普通二极管？SR 控制器通过检测 MOSFET 的 `Vds` 判断体二极管是否导通，再在合适时刻开/关沟道；死区太大会让体二极管导通，死区太小会直通。SR 的代价是控制器静态功耗、栅极驱动、误触发、反向电流和 EMI；极轻载时也可能不如简单二极管省电。因此 5V/5A 这种低压大电流场景收益最大，20V 小电流场景要重新算账。

### 4. Buck-boost 工作点：D、电感纹波与热

理想 CCM 占空比和电感纹波（`f_sw` 为开关频率，`L` 为电感）：

```text
Buck:  D = Vout / Vin          ΔI_L = (Vin - Vout) · D / (L · f_sw)
Boost: D = 1 - Vin / Vout      ΔI_L = Vin · D / (L · f_sw)
```

脚本设定 DC bus=24V、`L=10µH`、`f=300kHz`、效率 0.96，本机实测：

```text
== 4. buck-boost 工作点（前级 DC bus=24V） ==
vout= 5000mV i=3000mA mode=buck       D=0.2083 dI_L=1319.4mA p_out=15.00W loss=0.62W eff=0.960 Tj=30.0C
vout= 9000mV i=3000mA mode=buck       D=0.3750 dI_L=1875.0mA p_out=27.00W loss=1.12W eff=0.960 Tj=34.0C
vout=15000mV i=3000mA mode=buck       D=0.6250 dI_L=1875.0mA p_out=45.00W loss=1.88W eff=0.960 Tj=40.0C
vout=20000mV i=3250mA mode=buck       D=0.8333 dI_L=1111.1mA p_out=65.00W loss=2.71W eff=0.960 Tj=46.7C
boost example: vin=12000mV vout=20000mV i=3250mA mode=boost D=0.4000 dI_L=1600.0mA p_out=65.00W loss=2.71W
```

怎么读这张表：

- 24V bus 下，5V/9V/15V/20V 都低于输入，所以是 buck；占空比从 `0.2083` 升到 `0.8333`。20V 时输出已接近输入，buck 的余量变小。
- 电感纹波在 9V 和 15V 都是 `1875.0mA`，因为 `(Vin-Vout)·D` 在中间电压附近接近峰值；5V 时 `(24-5)×0.2083` 更小，20V 时 `(24-20)×0.8333` 更小。最大纹波通常出现在占空比接近 0.5 的位置，决定电感饱和电流和 EMI。
- 12V 输入、20V 输出必须 boost：`D=0.4000`，纹波 `1600.0mA`。这说明「buck-boost」不是一种固定模式，而是随 `Vin` 与 `Vout` 关系在 buck、boost 和过渡区之间切换。
- 20V/3.25A 时输出 65W，0.96 效率下损耗约 2.71W，结温 46.7°C（默认 `Rth=8°C/W`、`Tamb=25°C`）。如果把效率改成 0.93 或热阻改成 18°C/W，结温会显著上升，Ch 12 会看到 100W 时的热问题。

**4 开关 buck-boost** 在 `Vin≈Vout` 附近需要模式切换，实际还要处理死区、电感电流连续性和切换抖动；教学 `mode()` 在相等时返回 `buck-boost`、`duty=0.5`，但真实控制器会设计过渡区，避免占空比突变引起 VBUS 过冲/跌落。

### 5. 开关频率：150kHz → 600kHz 的损耗代价

MOSFET 的交叠开关损耗和栅极驱动损耗近似为：

```text
P_sw   ≈ 0.5 · Vds · I · t_rf · f_sw
P_gate = Qg · Vgs · f_sw
```

脚本参数：`Vds=24V`、`I=3.25A`、`t_rf=20ns`、`Qg=8nC`、`Vgs=5V`。本机实测：

```text
== 5. MOSFET 开关损耗随频率变化（Vds=24V, I=3.25A, trf=20ns, Qg=8nC） ==
f= 150kHz p_sw=0.117W p_gate=0.006W total=0.123W
f= 300kHz p_sw=0.234W p_gate=0.012W total=0.246W
f= 600kHz p_sw=0.468W p_gate=0.024W total=0.492W
```

频率翻倍，两项都翻倍：150→300kHz 总损耗从 `0.123W` 到 `0.246W`，300→600kHz 再到 `0.492W`。这个例子里开关损耗远大于栅极驱动损耗，因为 `Qg` 取了较小的 8nC；大电流 MOSFET 的 `Qg` 更大，600kHz 下栅极损耗会更明显。

**设计取舍**：

- 提高频率可以减小电感体积、降低纹波或加快瞬态，但增加开关损耗、驱动损耗、EMI 和栅极振铃。
- 降低频率效率更好、EMI 更低，但需要更大电感、可能更慢的负载瞬态，还要避开音频噪声频段。
- LLC 等软开关拓扑通过 ZVS 降低交叠损耗，不是靠简单提高频率硬扛。
- 开关损耗要与散热、EMI 滤波器、磁件尺寸一起选，不是单独的「频率越高越先进」。

### 6. VBUS 开关：背靠背 MOSFET 的压降与损耗

VBUS 需要真正断开、防止反向电流和隔离故障，常用两颗背靠背 N-MOSFET（体二极管方向相反）。单颗导通近似：

```text
V_drop = I · Rds_on
P_cond = I² · Rds_on
```

脚本在 `I=5A` 下打印的是单管基准，并注明双管约 2 倍，本机实测：

```text
== 6. VBUS 开关（背靠背 MOSFET，I=5A） ==
Rds_on= 5.0mOhm -> drop= 25.0mV p_cond=0.125W (双管背靠背约 2x)
Rds_on=10.0mOhm -> drop= 50.0mV p_cond=0.250W (双管背靠背约 2x)
Rds_on=20.0mOhm -> drop=100.0mV p_cond=0.500W (双管背靠背约 2x)
```

因此做产品预算时，背靠背两颗管应把每行数值乘 2：

| 单颗 `Rds_on` | 单管压降/损耗（脚本值） | 双管近似压降/损耗 | 5A 下 100W 输出的影响 |
|---|---:|---:|---|
| 5mΩ | 25mV / 0.125W | 50mV / 0.250W | 0.25% 电压损失、0.25W 热 |
| 10mΩ | 50mV / 0.250W | 100mV / 0.500W | 0.5% 电压损失、0.5W 热 |
| 20mΩ | 100mV / 0.500W | 200mV / 1.000W | 1% 电压损失、1W 热 |

注意 `Rds_on` 随结温升高而增大，规格书里的 5mΩ 往往是 25°C、特定 `Vgs` 下的值；热态、低栅压和浪涌电流下损耗更高。背靠背结构还涉及栅极驱动、SOA、软启动和 ESD；这些是 Ch 12 的主题。

### 7. Source / Sink / DRP 与 Source_Capabilities 校验

角色由 CC 电阻和策略决定，不由 PDO 数量决定：

```text
== 7. PD 角色与 Source_Capabilities 检查 ==
Source CC=Rp pull-up    广播 Source_Capabilities，供电并监控 OVP/OCP
Sink   CC=Rd pull-down  发送 Request/RDO，取电并跟踪合同
DRP    CC=Rp/Rd 交替      接入后先尝试 Source，可做角色切换
65W PDO count=5 validate_errs=none
dual_role PDOs=['Fixed 5000mV/3000mA (15.0W)']
boundary: efficiency/thermal/EMI numbers are teaching estimates; hardware_lab=guided
```

65W 教学 PDO 表实际展开为：

```text
Fixed 5000mV/3000mA (15.0W)      # 第一个 PDO，带 dual_role 标记
Fixed 9000mV/3000mA (27.0W)
Fixed 15000mV/3000mA (45.0W)
Fixed 20000mV/3250mA (65.0W)
PPS 3300-21000mV 3000mA (63.0W)
```

`validate_source_pdos()` 检查：至少一个 PDO、第一个必须是 5V Fixed、最多 7 个、5V Fixed 不带 e-marker 时电流不超过 3A、SPR Fixed 不超过 20V、PPS 在 3.3–21V 且电流不超过 5A。65W 表通过，所以 `validate_errs=none`。

`dual_role` 只是第一个 Fixed PDO 上的能力位，表示该 PDO 支持双角色电源能力；它不表示整份 PDO 表都能双角色，也不表示当前端口正在当 Sink。实际 Source/Sink 角色由 CC 连接、角色交换策略和状态机决定。

## 底层机制：损耗和热是怎样串起来的

- **反激能量传递**：MOSFET 导通时原边电流在励磁电感中储能，副边二极管/MOSFET 截止；关断时能量通过变压器送到副边。漏感能量需要 RCD 钳位或有源钳位吸收，否则变成电压尖峰和 EMI。
- **同步整流**：SR MOSFET 的体二极管先在死区导通，控制器检测到负向 `Vds` 后打开沟道，用 `I²Rds` 替代 `I·Vf`。死区、栅极驱动和反向电流检测决定它是否真的省电。
- **buck 与 boost 的伏秒平衡**：电感在一个周期内平均电压为零，直接得到 `D=Vout/Vin` 或 `D=1-Vin/Vout`。占空比不是独立可调的「效率旋钮」，而是输入输出电压关系的约束。
- **开关损耗**：MOSFET 在开通/关断瞬间同时承受电压和电流，交叠面积乘以频率就是损耗；输出电容 `Coss` 的充放电也随频率增加。高频率减少磁性元件体积，但把损耗转移到半导体和 EMI。
- **效率链与热**：每级 `P_in = P_out / η`，损耗 `P_in - P_out` 变成热；热通过 `Rth` 形成结温升。效率链里 8.42W 不是抽象数字，它决定散热器、铜皮、变压器和外壳温升。
- **VBUS 路径**：背靠背 MOSFET 关断时，两颗体二极管互相反向阻断；导通时两颗沟道串联，所以压降和损耗约翻倍。它既是通路器件，也是故障隔离器件。

## 进一步用法（正常 + 失败/边界）

### 正常用法

完整脚本就是正常入口：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/10_charger_topology.py
```

上面第 1–7 节的输出就是这条命令的真实结果。脚本中的核心计算都可以直接复用，例如：

```python
# 路径：embedded/pd_charger/code/10_charger_topology.py
from charger_power import PowerStage

stage = PowerStage(vin_mv=24000, inductance_uh=10.0,
                   freq_khz=300.0, efficiency=0.96)
op = stage.operate(20000, 3250)
# op["mode"] == "buck"；op["duty"] == 0.8333；op["ripple_ma"] == 1111.1
```

### 边界与失败案例

下面这条命令实际验证了模式边界、非法输入和 PDO 校验失败：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=embedded/pd_charger/code \
  .scratch/radar-env/bin/python - <<'PY'
from charger_power import PowerStage
from pd_core import FixedPDO, standard_source_pdos, validate_source_pdos

s = PowerStage(vin_mv=12000)
print('equal_bus_mode=', s.mode(12000), 'duty=', s.duty(12000))
try:
    s.duty(0)
except Exception as e:
    print('zero_vout=', type(e).__name__, str(e))

bad = [FixedPDO(5000, 5000), FixedPDO(28000, 5000)]
print('bad_pdo_errs=', validate_source_pdos(bad))
print('65w_pdos=', [p.describe() for p in standard_source_pdos('65w')])
PY
```

本机实测输出：

```text
equal_bus_mode= buck-boost duty= 0.5
zero_vout= ValueError vout must be positive
bad_pdo_errs= ['PDO #1: 5V fixed PDO >3A without e-marker', 'PDO #2: SPR fixed PDO >20V (use EPR path)']
65w_pdos= ['Fixed 5000mV/3000mA (15.0W)', 'Fixed 9000mV/3000mA (27.0W)', 'Fixed 15000mV/3000mA (45.0W)', 'Fixed 20000mV/3250mA (65.0W)', 'PPS 3300-21000mV 3000mA (63.0W)']
```

边界解释：

- **`Vin == Vout`**：模型返回 `buck-boost`、`duty=0.5`，提醒你控制上存在模式交接，不能把占空比直接从一个 buck 公式跳到 boost 公式。
- **`Vout=0`**：除零没有物理意义，脚本抛出 `ValueError`，比返回无穷大或 0 更安全。
- **5V/5A Fixed PDO**：没有 e-marker/特殊条件下超过 3A，校验报错。
- **28V SPR Fixed PDO**：超过 20V，校验要求走 EPR 路径；不能把 EPR 当成普通 SPR PDO 混进同一份能力表。
- **PDO 校验通过 ≠ 产品能输出**：校验只检查表的结构和规范约束，不检查效率、热、线缆、保护是否真的支持。产品级验证仍要 `guided` 实验。

## 对比取舍表

### 隔离级拓扑

| 维度 | 反激（Flyback） | LLC 谐振 | 4 开关 buck-boost（后级） |
|---|---|---|---|
| 位置 | AC-DC 隔离级 | AC-DC 隔离级（中大功率） | DC bus 到 VBUS 的可编程级 |
| 隔离 | 有变压器隔离 | 有变压器隔离 | 通常不隔离 |
| 控制 | 占空比 + 变压器匝比 | 频率/谐振腔增益 | buck/boost 模式与占空比 |
| 效率 | 中高，漏感/开关损耗明显 | 高，可实现 ZVS | 高，但模式切换和同步整流损耗 |
| 成本/复杂度 | 低/低 | 高/高 | 中/中 |
| 适合场景 | 成本敏感、中小功率 | 高功率、高效率、低 EMI | PPS 宽输出电压、65–240W 架构 |

### 整流器件与开关频率

| 维度 | 肖特基二极管 | 同步整流 MOSFET | 150kHz | 600kHz |
|---|---|---|---|---|
| 5V/5A 损耗 | 2.250W | 0.145W | 开关损耗低 | 开关损耗约为 150kHz 的 4 倍 |
| 复杂度 | 低 | 控制器、死区、驱动 | 低 | 高，栅极/EMI 更敏感 |
| 主要优点 | 简单、无反向恢复控制 | 低压大电流效率高 | 效率/EMI 好、电感大 | 电感小、瞬态快 |
| 主要代价 | 低压大电流发热 | 直通/反向电流/误触发 | 体积、瞬态受限 | 发热、EMI、驱动损耗 |

## 踩雷集锦

1. **错误直觉：65W 充电器墙插输入就是 65W。**
   **正确认识**：效率链 `0.8853` 下墙插输入是 `73.42W`，差出的 `8.42W` 是热；65W 是输出功率，不是输入功率，也不是散热预算。
2. **错误直觉：每一级效率都是 88.5%。**
   **正确认识**：`0.8853` 是各级效率的乘积；单级可能是 96%–99.5%，但五级串起来就降到 88.5%。评估单级时看单级，评估墙插与热时看总乘积。
3. **错误直觉：buck-boost 的占空比永远用 `Vout/Vin`。**
   **正确认识**：buck 用 `D=Vout/Vin`，boost 用 `D=1-Vin/Vout`。12V→20V 是 boost，`D=0.4000`；24V→20V 是 buck，`D=0.8333`。`Vin≈Vout` 还有模式交接问题。
4. **错误直觉：开关频率越高，电源越先进、效率越高。**
   **正确认识**：150→300→600kHz 时，交叠损耗和栅极损耗都翻倍，脚本总损耗从 `0.123W` 到 `0.492W`；频率高只换来更小磁件/更快瞬态，代价是热、EMI 和驱动设计。
5. **错误直觉：脚本打印的 VBUS 开关损耗就是双管总损耗。**
   **正确认识**：脚本打印的是单管值，并注明背靠背约 `2x`；5mΩ、5A 时双管约 `50mV/0.250W`，热态 `Rds_on` 还会更高。
6. **错误直觉：PDO 校验通过就代表 20V/5A 可以随便卖。**
   **正确认识**：校验只检查 PDO 结构/范围，没检查 e-marker、VBUS 器件、效率、热、保护和线缆；产品必须把协议声明与功率/热/保护一起验证。

## 进阶：再往深一层

- **4 开关 buck-boost 过渡区**：研究 `Vin≈Vout` 时如何平滑切换 buck/boost，避免电感电流和 VBUS 过冲；看控制器是否支持无缝过渡、死区和故障保护。
- **LLC 谐振腔**：推导 `Lr/Cr/Lm` 增益曲线，比较半桥/全桥、轻载突发模式、短路保护和 ZVS 条件；用实际控制器仿真，不靠教学公式硬套。
- **同步整流控制**：研究 `Vds` 检测、死区优化、反向电流保护和轻载模式；测量 SR 开通/关断波形与体二极管导通时间。
- **效率与热联合设计**：把每级效率、`Rth`、环境温度、外壳温升和 PDO 组合放一起优化；用功率分析仪测 25%/50%/100% 负载，而不是只看一个点。
- **从 PDO 反推硬件**：给定目标 PDO 表，反推前级 bus、buck-boost 范围、电感/开关管、VBUS 开关、采样和保护阈值；这会在 Ch 34 系统设计里再次出现。

## 动手练习

1. 把 `PowerStage(vin_mv=24000)` 改成 `12000`，重新运行 5V/9V/15V/20V 四个点，记录每个点的 `mode`、`duty`、`dI_L` 和 `Tj`。
2. 保持 20V/3.25A，分别把电感改成 `4.7µH`、`22µH`，把频率改成 `150/300/600kHz`，列出纹波和开关损耗的取舍。
3. 把 VBUS 开关 `Rds_on` 从 `5mΩ` 改到 `20mΩ`，分别计算单管和双管在 3.25A、5A 下的压降与损耗，判断哪个会影响 20V 输出精度。
4. 调用 `standard_source_pdos("100w")` 和 `"240w"`，比较 PDO 数量、5V 电流和最高电压；再构造一个非法 PDO，解释校验为什么拒绝。
5. 用 `EfficiencyChain` 把某一级效率降低 1%，观察总效率和墙插输入变化；说明为什么低效率级放在大损耗位置更敏感。

## 本章重点整理

- 65W 充电器不是单级变换，而是 PFC → 隔离反激/LLC → 同步整流 → buck-boost → VBUS 开关的损耗链。
- 65W 输出在本章教学假设下需要 `73.42W` 墙插输入，总损耗 `8.42W`；效率是各级相乘，不是单级效率。
- 反激用 `D = Nps·Vout / (Vin + Nps·Vout)`；LLC 靠谐振腔软开关，不能用同一条占空比公式描述。
- buck 用 `D=Vout/Vin`，boost 用 `D=1-Vin/Vout`；中间电压附近电感纹波最大，模式交接要专门设计。
- 同步整流在 5V/5A 下把整流损耗从 `2.250W` 降到 `0.145W`，但代价是控制器、死区、驱动和反向电流风险。
- 开关损耗随频率线性增长：150→600kHz 总损耗从 `0.123W` 增到 `0.492W`；VBUS 背靠背开关的压降/损耗约按单管 `2x` 预算。
- Source/Sink/DRP 是角色与 CC 行为，PDO 是能力声明；`validate_source_pdos` 通过不等于功率级、热和线缆都合格。

## 自我检核

- [ ] 能画出 PFC → 隔离级 → SR → buck-boost → VBUS 开关的功率链
- [ ] 能解释 65W 输出为什么对应 73.42W 墙插输入和 8.42W 损耗
- [ ] 能写出 buck/boost 占空比公式，并解释 12V→20V 与 24V→20V 的区别
- [ ] 能说明 5V/5A 下 SR 相对肖特基为什么省 2.105W，以及它的代价
- [ ] 能解释 150/300/600kHz 的开关损耗趋势和频率取舍
- [ ] 能说出背靠背 VBUS 开关为什么约按 2 倍 `Rds_on` 估算
- [ ] 能区分 Source/Sink/DRP 与 PDO 的 `dual_role` 标记
- [ ] 能列出 PDO 校验通过后仍必须验证的项目

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：Power Data Objects、Fixed/PPS/AVS APDO、Source_Capabilities 规则、Power Rules 与 EPR 相关章节。
  - **学什么/关联**：本章的 65W PDO 表、5V/3A 限制、PPS 范围和 EPR 路径都来自这里；读规范时对照 `pd_core.py` 的 `FixedPDO`、`PPSAPDO` 和 `validate_source_pdos`。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/usb-type-cr-cable-and-connector-specification)** — USB-IF
  - **读哪里**：CC 引脚、Rp/Rd/Ra、Source/Sink/DRP 检测、VCONN 与 e-marker。
  - **学什么/关联**：解释为什么 5A 线缆、角色检测和 VBUS 开关不是独立问题；与 Ch 03、Ch 08 一起读。
- **[Linux Kernel Power Supply Class Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档
  - **读哪里**：`power_supply` 属性与充电器/电池的 sysfs 接口，重点看电压、电流、充电类型和健康状态字段。
  - **学什么/关联**：把本章的 `p_out_w`、`i_load`、`vbus` 与 Linux 侧观测接口对应起来；做 Track B 调试时知道哪些量可以从 sysfs 读。
- **《Fundamentals of Power Electronics》** — Robert W. Erickson, Dragan Maksimović（Springer）
  - **读哪里**：Buck/Boost/Buck-Boost 稳态分析、开关实现与损耗、变压器/隔离变换器相关章节。
  - **学什么/关联**：补上占空比、伏秒平衡、CCM/DCM 和开关损耗的推导；本章的公式是它的简化教学版。
- **《The Art of Electronics》** — Paul Horowitz, Winfield Hill（Cambridge University Press）
  - **读哪里**：MOSFET/晶体管开关、电源电路、热与保护相关章节。
  - **学什么/关联**：用电路直觉理解 `Rds_on`、体二极管、栅极驱动和背靠背开关，避免只记公式不会看波形。

> 下一章进入闭环：协议给出的目标电压/电流，怎样变成 CC/CV、PPS/AVS 调压和稳定的 VBUS 瞬态。

→ [Ch 11 CC/CV、PPS/AVS 与闭环控制](./11-cv-loop-pps-avs.md)
