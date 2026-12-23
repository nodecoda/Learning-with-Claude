# Ch 14 — 电池充电、多口功率分配与热折返

> **目标**：理解 1S/2S 锂电池的预充、CC、CV、DONE 曲线，掌握多口 65W/100W 功率预算、PDO 档位对齐、适配器/线缆/非标准档位降级，以及热折返如何把 65W 总预算压到 37W 并重新分配给两个端口。能解释 `charger_power.Battery` 的采样顺序为什么会造成约 +6mV 快照偏差，以及 2S 电池为什么必须有 BMS/均衡边界。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4），本章脚本 [`code/14_battery_multiport.py`](./code/14_battery_multiport.py) 与功率库 [`code/charger_power.py`](./code/charger_power.py)。电池 OCV、内阻、热阻、效率和 PDO 档位均为教学假设；真实充电曲线、温升、均衡与多口策略需要按电芯规格书和硬件实测验证（`hardware_lab=guided`）。

## 为什么需要这个？

PD 充电器不是「把 VBUS 设成 20V」就结束了。系统还要回答四个互相牵制的问题：

1. **电池能不能吃下？** 1S 5000mAh 满电 4.2V，2S 是 8.4V；同 3A 电流，2S 能量/功率翻倍，但均衡和安全边界更复杂。
2. **多口怎么分？** 65W 不能简单各给 65W；100W 接三口还要向下对齐常见 PDO 功率档。
3. **线缆/适配器允许吗？** 100W 接 65W 适配器只能拿 65W；3A 线缆在 20V 下最多约 60W，PDO 写 100W 也要降级。
4. **散热允许吗？** 45°C、差热阻下结温会超限，必须热折返，把总功率降下来并重新协商各口。

本章把这些约束写成可重复的 Python 模型。它不是电芯规格书，也不是充电器固件：`Battery` 用线性 OCV 近似，`PowerStage` 用集中参数热阻，`allocate_power` 是教学分配策略，不是任何厂商的专有算法。真实产品要把这些策略换成查表、温度降额、BMS 保护、PD 重新协商和实验室验证。

## 先建立直觉

### 直觉 1：CC/CV 不是「一直 3A 充到满」

```text
电池电压 / 电流
  ▲       CC 恒流                CV 恒压
  │   ┌────────────┐       ┌────────────┐
  │   │ I = 3A     │       │ V = 4.2V/cell│
  │   │ V 上升     │       │ I 逐渐下降 │
  │   └─────┬──────┘       └─────┬──────┘
  │ PRECHARGE│                    │ I < 0.1×Icc
  │ 0.3A     │                    ▼
  └──────────┴──────────────────► DONE / 时间
```

- **PRECHARGE**：电芯电压很低时，先用小电流（本模型 0.3A）把电压抬起来，避免大电流损伤。
- **CC（Constant Current）**：以 3A 恒流充电，端电压随 SOC 上升。
- **CV（Constant Voltage）**：端电压达到设定值后，充电器保持电压，电流逐渐下降。
- **DONE**：当 CV 电流降到 `i_cc_ma // 10`（本模型 300mA）以下，终止充电。

模型里的 `Battery` 并不是把电芯当成理想电压源，而是 `OCV(SOC) + I × R_internal`：SOC 升高让 OCV 上升，充电电流在内阻上产生压降，端电压随之变化。真实锂电池的 OCV 是曲线/查表，内阻随温度、SOC、老化变化，CV 终止条件也由电芯规格书决定。

### 直觉 2：多口分配是「先保最小，再按需求分，再向 PDO 档位对齐」

```text
总预算 65W，laptop=65W、phone=20W
  ├─ 每口先保 min_w=5W
  ├─ 剩余 55W 按未满足需求比例分 → raw: laptop 49W，phone 16W
  ├─ 向下对齐 PDO 档位 → laptop 45W，phone 15W
  └─ 用剩余预算按请求上限贪心回补 → 45W + 20W = 65W
```

`allocate_power()` 负责「保最小 + 按比例」；`allocate_tiers()` 负责「向下对齐 + 回补」。两者分开，是为了让你看清：**连续比例分配看起来公平，但真正对外声明的是离散 PDO 档位**。PDO 档位不对齐，固件很难把 49.3W 这种数字准确协商给 Sink。

### 直觉 3：热折返不是「把效率调低」，而是「减少可持续输出功率」

```text
环境温度 Ta ──► 功率级损耗 Ploss ──► 结温 Tj = Ta + Ploss × Rth
                                             │
                               Tj > 95°C ────┴──► 降额/折返
                                             │
                         重新计算可持续总功率，再分给各口
```

`PowerStage` 的损耗随输出功率上升，`Tj` 随损耗和 `Rth` 上升。当 `Tj` 超过 `derate_tj_c=95°C` 时，模型给出降额；当 `Tj` 超过 `max_tj_c=125°C` 时，`derate=0.0`。本章用二分搜索找出「在给定 `Rth` 和环境温度下，20V 等效负载还能持续输出多少瓦」，再用这个总预算重新分配多口。

## 核心：运行脚本与真实输出

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/14_battery_multiport.py
```

本机真实输出（已与 `.scratch/pd_samples/group1.txt` 对应段落逐行核对）：

```text
== 1. 1S / 2S 电池 CC/CV（5000mAh，3A） ==
-- 1S: pack=3000-4200mV cells=1 energy~18.0Wh p_charge_max=12.6W
  mode=PRECHARGE soc=  0.05% v_term=3024mV v_cell=3024.0mV i=300mA
  mode=CC        soc=  0.60% v_term=3247mV v_cell=3247.0mV i=3000mA
  mode=CV        soc= 79.10% v_term=4189mV v_cell=4189.0mV i=3000mA
  mode=DONE      soc= 98.10% v_term=4177mV v_cell=4177.0mV i=0mA
  steps=255 duration=127.5min final_soc=98.1% max_cell=4206.0mV

-- 2S: pack=6000-8400mV cells=2 energy~36.0Wh p_charge_max=25.2W
  mode=PRECHARGE soc=  0.05% v_term=6049mV v_cell=3024.5mV i=300mA
  mode=CC        soc=  0.55% v_term=6493mV v_cell=3246.5mV i=3000mA
  mode=CV        soc= 80.05% v_term=8401mV v_cell=4200.5mV i=3000mA
  mode=DONE      soc= 98.07% v_term=8353mV v_cell=4176.5mV i=0mA
  steps=254 duration=127.0min final_soc=98.07% max_cell=4206.0mV
2S pack energy=36.0Wh vs 1S=18.0Wh; 2S 需要 BMS/均衡，单节电压仍需 <= 4.2V
note: Battery 的 v_term 快照使用更新后的 OCV + 本拍电流，max_cell 可能高出 CV 设定约一个采样步长（~6mV）

== 2. 多口分配（65W / 100W，含 PDO 档位对齐） ==
65W  laptop                   raw={'laptop': 65.0} -> tiers={'laptop': 65.0} used=65.0W leftover=0.0W
65W  laptop+phone             raw={'laptop': 49.0, 'phone': 16.0} -> tiers={'laptop': 45.0, 'phone': 20.0} used=65.0W leftover=0.0W
65W  laptop+phone+watch       raw={'laptop': 45.0, 'phone': 15.0, 'watch': 5.0} -> tiers={'laptop': 45.0, 'phone': 15.0, 'watch': 5.0} used=65.0W leftover=0.0W
100W laptop                   raw={'laptop': 100.0} -> tiers={'laptop': 100.0} used=100.0W leftover=0.0W
100W laptop+phone             raw={'laptop': 76.2, 'phone': 23.8} -> tiers={'laptop': 65.0, 'phone': 30.0} used=95.0W leftover=5.0W
100W laptop+phone+watch       raw={'laptop': 72.3, 'phone': 22.7, 'watch': 5.0} -> tiers={'laptop': 65.0, 'phone': 30.0, 'watch': 5.0} used=100.0W leftover=0.0W
100W laptop_a+laptop_b        raw={'laptop_a': 50.0, 'laptop_b': 50.0} -> tiers={'laptop_a': 45.0, 'laptop_b': 45.0} used=90.0W leftover=10.0W

== 3. 端口降级（适配器 / 线缆 / PDO 档位） ==
100W 设备接 65W 适配器           req=100.0W -> granted= 65.0W reasons=['adapter_cap=65W']
100W 设备 + 3A 线缆            req=100.0W -> granted= 60.0W reasons=['3A_cable_cap=60W']
65W 设备 + 3A 线缆             req= 65.0W -> granted= 60.0W reasons=['3A_cable_cap=60W']
非 PDO 档位请求 24W             req= 24.0W -> granted= 20.0W reasons=['pdo_snap=24->20W']
30W 请求                     req= 30.0W -> granted= 30.0W reasons=['none']

== 4. 热折返（20V 等效负载，Tj 降额点 95C） ==
Rth= 8.0C/W Ta=25.0C request= 65.0W -> sustain= 65.0W Tj= 64.1C
Rth= 8.0C/W Ta=25.0C request=100.0W -> sustain=100.0W Tj= 85.2C
Rth= 8.0C/W Ta=45.0C request= 65.0W -> sustain= 65.0W Tj= 84.1C
Rth= 8.0C/W Ta=45.0C request=100.0W -> sustain= 83.1W Tj= 95.0C
Rth=18.0C/W Ta=45.0C request= 65.0W -> sustain= 37.0W Tj= 95.0C
Rth=18.0C/W Ta=45.0C request=100.0W -> sustain= 37.0W Tj= 95.0C
Rth=18.0C/W Ta=60.0C request= 65.0W -> sustain= 25.9W Tj= 95.0C
Rth=18.0C/W Ta=60.0C request=100.0W -> sustain= 25.9W Tj= 95.0C
hot 65W scenario: sustained=37.0W -> {'laptop': 27.0, 'phone': 10.0} (thermal foldback)
boundary: OCV/thermal/PDO tiers are teaching models; hardware_lab=guided
```

### 1. 1S 与 2S CC/CV 结果怎么读

| 指标 | 1S | 2S | 说明 |
|---|---:|---:|---|
| 电芯数 × 容量 | 1 × 5000mAh | 2 × 5000mAh（串联） | 串联容量仍为 5000mAh，电压翻倍 |
| 电压范围 | 3.0–4.2V | 6.0–8.4V | 单节仍不得超过 4.2V |
| 估算能量 | 18.0Wh | 36.0Wh | `平均电压 × 5Ah` |
| 最大充电功率 | 12.6W | 25.2W | `V_full × 3A` |
| 进入 CV 的 SOC | 79.10% | 80.05% | 线性 OCV + 内阻压降模型 |
| 结束 SOC | 98.10% | 98.07% | CV 电流低于 300mA 即 DONE |
| 时长 | 127.5min | 127.0min | 同为 3A 恒流，时间接近 |
| `max_cell` | 4206.0mV | 4206.0mV | 快照顺序造成的约 +6mV 偏差 |

几个容易读错的点：

- **2S 的能量是 2 倍，不是 4 倍**：串联提高电压，容量（Ah）不变，所以 `Wh = V × Ah` 翻倍；如果并联，才是容量翻倍、电压不变。
- **2S 的最大充电功率是 25.2W**：`8.4V × 3A`。要由 PD 充电器提供，需要合适的电压/电流合同；不能拿 5V/3A 的 15W 档位去充 2S。
- **DONE 不是 100% SOC**：模型在 CV 电流降到 300mA 时终止，线性 OCV 下对应 SOC 约 98.1%。真实电池的充电终止条件由电芯规格书定义，100% SOC 与「终止充电」不是同一个概念。
- **`max_cell=4206mV` 不是电芯真的长期过充**：它来自 `Battery._snapshot()` 的采样顺序，下面单独解释。

### 2. 多口分配结果怎么读

| 场景 | 比例分配（raw） | PDO 档位（tiers） | 已用 / 剩余 |
|---|---|---|---:|
| 65W 单口 | laptop 65 | laptop 65 | 65.0 / 0.0W |
| 65W 双口 | laptop 49, phone 16 | **laptop 45, phone 20** | 65.0 / 0.0W |
| 65W 三口 | laptop 45, phone 15, watch 5 | **laptop 45, phone 15, watch 5** | 65.0 / 0.0W |
| 100W 单口 | laptop 100 | laptop 100 | 100.0 / 0.0W |
| 100W 双口 | laptop 76.2, phone 23.8 | **laptop 65, phone 30** | 95.0 / 5.0W |
| 100W 三口 | laptop 72.3, phone 22.7, watch 5 | **laptop 65, phone 30, watch 5** | 100.0 / 0.0W |
| 100W 双笔记本 | laptop_a 50, laptop_b 50 | laptop_a 45, laptop_b 45 | 90.0 / 10.0W |

读法：

- **65W 双口得到 45+20W**：raw 是 49+16，向下对齐后是 45+15，再用 5W 余量把 phone 补到 20W。
- **100W 双口得到 65+30W**：raw 是 76.2+23.8，对齐到 65+20 后有 15W 余量，phone 先补到 27W、再补到 30W，最后剩 5W；没有把 laptop 补到 100W，因为 65→100 需要 35W，余量不够。
- **100W 三口得到 65+30+5W**：watch 保最小 5W，laptop/phone 在剩余预算里分，最终对齐到 65/30/5。
- **65W 三口是 45+15+5W**，不是 45+20+5W：总预算只有 65W，三口都要保 5W 后，剩余只能让 phone 拿到 15W。不要只看「双口 65W 是 45+20」就套到三口。
- **100W 双笔记本是 45+45W，剩 10W**：两台都请求 65W，但合计需求超过预算；向下对齐到 45+45 后，剩余 10W 不足以把任一台补到 60W，于是保留余量。

### 3. 端口降级结果怎么读

| 场景 | 请求 | 授予 | 原因 |
|---|---:|---:|---|
| 100W 设备接 65W 适配器 | 100W | 65W | 适配器上限 |
| 100W 设备 + 3A 线缆 | 100W | 60W | 20V × 3A 上限 |
| 65W 设备 + 3A 线缆 | 65W | 60W | 原先 65W 超过 60W，降级 |
| 非 PDO 档位请求 24W | 24W | 20W | 向下对齐到最近档位 |
| 30W 请求 | 30W | 30W | 命中档位，无需降级 |

`degrade_port()` 的顺序是：先取 `min(requested_w, adapter_w)`，再在 `cable_3a_20v=True` 且预算大于 60W 时压到 60W，最后 `snap_down()` 到 PDO 档位。实际固件还要结合线缆 e-marker、PDO 的电压/电流组合、PPS/AVS 能力、端口优先级和热预算，不能只看一个功率数字。

### 4. 热折返结果怎么读

| `Rth` | 环境温度 | 请求 | 可持续功率 | 结温 |
|---:|---:|---:|---:|---:|
| 8.0°C/W | 25°C | 65W | 65.0W | 64.1°C |
| 8.0°C/W | 25°C | 100W | 100.0W | 85.2°C |
| 8.0°C/W | 45°C | 65W | 65.0W | 84.1°C |
| 8.0°C/W | 45°C | 100W | 83.1W | 95.0°C |
| 18.0°C/W | 45°C | 65W | **37.0W** | 95.0°C |
| 18.0°C/W | 45°C | 100W | **37.0W** | 95.0°C |
| 18.0°C/W | 60°C | 65W/100W | **25.9W** | 95.0°C |

关键观察：

- 散热好（`Rth=8°C/W`）时，65W 在 25°C/45°C 下都能持续，100W 在 45°C 下只能到 83.1W。
- 散热差（`Rth=18°C/W`）且环境 45°C 时，无论请求 65W 还是 100W，可持续总功率都只有 **37.0W**；这就是「热折返」的物理来源。
- 在 37W 下，两个端口 `laptop=65W`、`phone=20W` 的请求被重新分配为 **27W + 10W**，因为总预算已经降到 37W。
- 环境升到 60°C，可持续总功率进一步降到 **25.9W**；这时需要更激进地重新协商端口 PDO，而不是继续声明 65W/100W。

## 底层机制：它是怎么运作的？

### 1. `Battery` 的状态机和 OCV 近似

`Battery` 位于 [`code/charger_power.py:197-271`](./code/charger_power.py)。模型用线性 OCV 近似，并按 `cells` 缩放整包电压与内阻：

```python
# embedded/pd_charger/code/charger_power.py:197-224（节选）
class Battery:
    capacity_mah: float = 5000.0; soc_pct: float = 20.0; cells: int = 1
    v_full_mv: int = 4200; v_empty_mv: int = 3000; i_cc_ma: int = 3000
    r_internal_mohm: float = 80.0
    @property
    def v_ocv_mv(self) -> int:
        return int(self.v_empty_mv + (self.v_full_mv - self.v_empty_mv) * self.soc_pct / 100.0)
```

`step()` 先用更新前 OCV 判断 PRECHARGE/CC/CV 并算电流，再更新 SOC，最后调用 `_snapshot()`：

```python
# embedded/pd_charger/code/charger_power.py:230-249（节选）
if self.v_ocv_mv <= self.v_precharge_mv and self.soc_pct < 10.0:
    self.mode = "PRECHARGE"; i_target = self.i_cc_ma // 10
elif self._cc_terminal_mv() >= charger_v_mv - 20:
    self.mode = "CV"
    i_target = int((charger_v_mv - self.v_ocv_mv) / max(1e-6, self.r_internal_mohm / 1000.0))
else:
    self.mode = "CC"; i_target = self.i_cc_ma
i = max(0, min(i_target, charger_i_ma))
# ...更新 soc_pct 后调用 _snapshot(dt_s, charger_v_mv, i)
```

2S 的 `run_battery()` 传入 `cells=2`、`v_empty=6000mV`、`v_full=8400mV`、`r_internal_mohm=80Ω × 2`。3A 电流在整包 160Ω 上产生 480mV 压降，单节约 240mV；因此 2S 的 `v_term` 约为 `v_cell × 2`，但单节限压仍必须按电芯规格执行。

### 2. `Battery` 快照为什么会有约 +6mV 偏差

`step()` 的顺序是：

1. 用**更新前的 OCV** 判断模式，并计算本拍电流 `i`；
2. 更新 `soc_pct`；
3. 调用 `_snapshot()`；
4. `_snapshot()` 读取**更新后的 `v_ocv_mv`**，再加上 `i_ma × R_internal`。

```python
# embedded/pd_charger/code/charger_power.py:251-261（节选）
def _snapshot(self, dt_s: int, v_set_mv: int, i_ma: int) -> dict:
    return {
        "mode": self.mode, "soc_pct": round(self.soc_pct, 2),
        "v_ocv_mv": self.v_ocv_mv,
        "v_term_mv": int(self.v_ocv_mv + i_ma * self.r_internal_mohm / 1000.0),
        "i_ma": i_ma, "v_set_mv": v_set_mv,
    }
```

在 30 秒步长、3A、5Ah 下，每拍 SOC 增量是：

```text
ΔSOC = (3A × 30s / 3600s) / 5Ah × 100% = 0.5%
```

1S 的 OCV 范围是 `4200 - 3000 = 1200mV`，0.5% 对应 **6mV**；2S 的 OCV 范围是 `8400 - 6000 = 2400mV`，整包每拍上升 12mV，分摊到两节仍是 **6mV/节**。在 CV 阶段，电流是按更新前 OCV 算出的，但快照读取的是更新后的 OCV，于是显示端电压会高出 CV 设定约一个采样步长，出现 `max_cell=4206.0mV`。

这不是说真实电芯一定被充到 4.206V，而是**模型采样顺序造成的快照偏差**。真实 BMS 需要：

- 在同一个采样时刻对齐电压/电流/SOC；
- 按单节（而不是整包平均）做 OVP/UVP；
- 用连续滤波和去抖处理 ADC，避免把一次采样偏差当成保护依据；
- 在 CV 阶段按实际端电压闭环，而不是按上一拍 OCV 开环计算电流。

### 3. 2S 为什么要 BMS/均衡，不能只看整包 8.4V

2S 把两节电芯串联，整包电压是两节之和，但**充电电流完全相同**。如果两节容量、内阻、温度或老化不一致：

```text
电芯 A: 4.30V  ┐
               ├─ 整包 8.40V，看起来“正好等于 2×4.2V”
电芯 B: 4.10V  ┘
```

整包 8.4V 会掩盖 A 已经超过 4.2V 的事实。2S 必须至少具备：

- **单节电压采样与均衡**：每节独立 OVP/UVP，被动或主动均衡，减小 SOC/电压差；
- **BMS 保护**：过充、过放、过流、短路、温度（NTC）保护，必要时切断充放电 FET；
- **电池包边界**：短路能量、反接、热失控、保险/隔离和运输安全；
- **充电器侧协同**：2S 需要更高电压合同（本模型 8.4V/25.2W），不能复用 1S 的 4.2V/12.6W 策略。

本脚本的 `Battery(cells=2)` 只是把整包电压和整包内阻按 2 倍缩放，**没有单节差异、没有均衡、没有 BMS 故障**。它适合解释「能量翻倍、电压翻倍、同电流充电时间接近」，不适合作为 2S 电池包的安全设计依据。

### 4. 多口分配的两段算法

`allocate_power()` 位于 [`code/charger_power.py:284-309`](./code/charger_power.py)：

1. 每口先拿 `min_w`（默认 5W），保证小设备不掉电；
2. 剩余预算按 `requested_w - 已分配` 的比例分配；
3. 结果取 0.5W 小数，方便展示。

`allocate_tiers()` 位于 [`code/14_battery_multiport.py:31-50`](./code/14_battery_multiport.py)：

1. 调用 `allocate_power()` 得到 raw；
2. 每个口 `snap_down()` 到 `PDO_TIERS_W` 里不超过 raw 的最大档位；
3. 计算剩余预算，按请求上限贪心回补到更高档位；
4. 直到没有口能再升档，返回 `alloc`、`used_w`、`leftover_w`。

`PDO_TIERS_W = (5, 10, 15, 18, 20, 27, 30, 36, 45, 60, 65, 100)` 是教学档位，不是所有充电器的真实 PDO 表。真实 PDO 还包含固定电压/电流组合、PPS APDO 的 20mV/50mA 步进、AVS 的 100mV/50mA 步进，以及每个口是否支持 5A/e-marker。

### 5. 热折返的二分搜索

[`code/14_battery_multiport.py:93-103`](./code/14_battery_multiport.py) 的 `foldback_w()` 在 `[0, requested_w]` 区间做 30 次二分：

```python
# embedded/pd_charger/code/14_battery_multiport.py:93-103（节选）
lo, hi = 0.0, total_w
for _ in range(30):
    mid = (lo + hi) / 2.0
    i_ma = mid * 1_000_000.0 / vout_mv
    if stage.operate(vout_mv, int(i_ma))["tj_c"] <= stage.derate_tj_c:
        lo = mid
    else:
        hi = mid
```

在 `Rth=18°C/W`、`Ta=45°C`、`Tj` 降额点 95°C 下：

```text
5A/100W 时 Tj = 180.5°C，derate = 0.0
二分搜索得到可持续总功率 = 37.0W，此时 Tj = 95.0°C
等效电流约 1.85A（20V 输出）
```

然后把这个 37W 总预算交给 `allocate_tiers()`，双口 `laptop=65W`、`phone=20W` 得到 `27W + 10W`。这里的 `derate` 只是单点 `operate()` 的降额系数；固件真正要做的是「检测温度 → 计算可持续预算 → 重新选择 PDO/端口 → 与 Sink 重新协商 → 限流/告警」。不能只在内部把 `derate` 设成 0，却继续对 Sink 声明 100W。

## 进一步用法与重要变体

下面直接调用 `charger_power.Battery`，打印 1S/2S 的最大快照和最后一拍，验证 +6mV 偏差：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=embedded/pd_charger/code PYTHONDONTWRITEBYTECODE=1 \
  .scratch/radar-env/bin/python - <<'PY'
from charger_power import Battery
for cells, empty, full in ((1, 3000, 4200), (2, 6000, 8400)):
    bat = Battery(capacity_mah=5000, soc_pct=0, cells=cells, v_full_mv=full,
                  v_empty_mv=empty, v_precharge_mv=empty, i_cc_ma=3000,
                  r_internal_mohm=80.0 * cells)
    samples = bat.run(full, 3000, dt_s=30, max_steps=600)
    s = max(samples, key=lambda x: x["v_term_mv"])
    print(f"cells={cells} max: {s['mode']} soc={s['soc_pct']}% v_ocv={s['v_ocv_mv']}mV v_term={s['v_term_mv']}mV v_cell={s['v_term_mv']/cells:.1f}mV i={s['i_ma']}mA")
    last = samples[-1]
    print(f"last: {last['mode']} soc={last['soc_pct']}% v_term={last['v_term_mv']}mV i={last['i_ma']}mA")
PY
```

真实输出：

```text
cells=1 max: CV soc=81.56% v_ocv=3978mV v_term=4206mV v_cell=4206.0mV i=2850mA
last: DONE soc=98.1% v_term=4177mV i=0mA
cells=2 max: CV soc=81.51% v_ocv=7956mV v_term=8412mV v_cell=4206.0mV i=2850mA
last: DONE soc=98.07% v_term=8353mV i=0mA
```

- 1S 最大快照是 `v_ocv=3978mV`，加上 `2850mA × 80Ω = 228mV` 的 IR 压降，得到 `4206mV`；比 CV 目标 4200mV 高 6mV。
- 2S 整包最大快照是 `8412mV`，对应单节 `4206mV`；整包高 12mV，但单节仍是 6mV。
- `last` 在 DONE 时电流为 0，端电压回到 OCV，约 4177mV（1S）/8353mV（2S），这不是「电池掉压」，而是没有充电电流后的 IR 压降消失。

其它有用变体：

1. **把 `dt_s` 改为 60 秒，或只改 `cells`/`v_full` 不改 `r_internal_mohm`**：前者让快照偏差变大，后者得到错误的 2S 模型；串联内阻应按整包计算（脚本用 `80.0 * cells`）。
2. **把 `PDO_TIERS_W` 换成真实产品 PDO 表，或把 `Rth`/环境温度改成 8/18/30°C/W、25/45/60°C**：观察分配与热折返触发点如何变化，不要套用本章假设。

## 对比与取舍

### 表 1：1S 与 2S 电池包

| 维度 | 1S | 2S | 取舍 |
|---|---|---|---|
| 电压范围 | 3.0–4.2V | 6.0–8.4V | 2S 需要更高压 PD 合同，但同功率电流更小 |
| 同 5000mAh 能量 | 18Wh | 36Wh | 串联电压翻倍，能量翻倍 |
| 最大 3A 充电功率 | 12.6W | 25.2W | 2S 对充电器功率要求更高 |
| 均衡/BMS | 单节保护为主 | 必须单节采样 + 均衡 + BMS | 2S 成本、复杂度、失效模式更多 |
| 适合场景 | 手机、耳机、小功率设备 | 笔记本、移动电源、需要更高电压的设备 | 不是「2S 一定更好」，取决于功率/体积/安全 |

### 表 2：多口策略

| 场景 | 策略 | 优点 | 风险 |
|---|---|---|---|
| 65W 双口 | 45W + 20W | 笔记本可用，手机快充 | 65W 三口时 phone 只能 15W |
| 100W 双口 | 65W + 30W | 总预算高，手机更快 | 仍有 5W 未用，PDO 档位不连续 |
| 100W 三口 | 65W + 30W + 5W | 三口都能工作 | 小设备保底 5W，需求可能被压低 |
| 100W 双笔记本 | 45W + 45W | 公平，剩 10W 余量 | 单台无法达到 65W/100W |
| 热折返 37W | 27W + 10W | 结温回到 95°C | 必须重新协商 PDO，不能继续声明 65W |

## 踩雷集锦

1. **用整包平均电压代替单节电压**：2S 中 `4.30V + 4.10V = 8.40V` 看起来正常，但 A 已超 4.2V。BMS 必须逐节采样、逐节保护，并做均衡；本章模型只做整包缩放，不是 BMS。
2. **把 `max_cell=4206mV` 当成真实电芯长期过充**：这是 `step()` 先更新 SOC、再读取新 OCV 做快照造成的约 +6mV 采样顺序偏差。真实系统要对齐采样时刻并闭环控制，同时用连续滤波/去抖，不要把模拟器的一个快照点当硬件结论。
3. **把 65W 双口的 45+20W 直接套到三口**：65W 三口是 45+15+5W，因为 watch 也要保 5W；多口策略必须按实际端口数和请求重新计算。
4. **忽略线缆/适配器，只看 PDO 表**：PDO 写了 100W，但 65W 适配器只能给 65W，3A 线缆在 20V 下只能到 60W。固件要把适配器上限、e-marker、线缆电流、端口优先级和温度一起纳入。
5. **热折返后不重新协商**：内部把总功率从 65W 降到 37W，却继续对 Sink 发 65W 的 PDO/合同，会导致 VBUS 跌落、反复 Hard Reset 或设备重启。正确做法是重新选择 PDO/限流，与 Sink 完成新的合同。
6. **把线性 OCV 当成真实 SOC 表**：真实锂离子电池在 3.6–3.9V 区间很平，OCV 受温度、老化、滞回影响；本章的线性模型只适合演示 CC/CV 形状和能量量级，不适合做电量计。
7. **把 2S 充电电流直接按 1S 复用**：2S 的整包电压翻倍，若仍用 1S 的 4.2V CV 设定会严重欠充；若充电器功率不足，也无法维持 3A CC，必须按实际电压/功率降档。

## 进阶：再往深一层

- **真实 Li-ion OCV 与内阻**：OCV 是 SOC、温度、滞回的函数，内阻随 SOC/温度/老化变化；量产 BMS 会用查表、滤波和库仑计融合。用本章模型时，先明确它只回答「曲线形状和能量量级」。
- **JEITA/温度降额**：低温禁止大电流、高温降低充电电压/电流；NTC 采样与电芯温度模型要和 BMS 保护配合。热折返不仅是功率级结温，也包括电芯温度。
- **均衡策略**：被动均衡便宜但有耗散和发热，主动均衡效率高但成本/复杂度高；均衡只在充电/静置特定窗口进行，不能替代单节 OVP。
- **多口 PD 重新协商**：端口插入/拔出、热折返、适配器能力变化都可能触发 PDO 重新选择。固件要处理 `Accept/PS_RDY` 时序、VBUS 过渡、Sink 重试和故障回退。
- **PPS/AVS 直充**：手机/笔记本可能用 PPS 20mV/50mA 或 AVS 100mV/50mA 直接控制充电芯片；这时功率分配不仅是固定 PDO，还要考虑步进量化、环路稳定和线缆压降。
- **热模型校准**：`Rth` 不是 datasheet 上的单点值，而是封装、铜面积、风道、相邻热源和 PCB 叠层的综合结果；要用温箱/热电偶/红外测量并留降额余量（`hardware_lab=guided`）。
- **电池包安全**：短路、反接、过充、过放、热失控、运输 SoC、熔断和隔离都属于 IEC 62368-1/电芯认证/电池测试范围，不能只靠 Python 模型。

## 动手练习

1. 运行 `14_battery_multiport.py`，把 1S 的 `dt_s` 从 30 改成 60，重新运行并比较 `max_cell` 与 `duration`；解释为什么快照偏差会变大、充电时间为什么变化。
2. 修改 `run_battery()` 的 `soc0` 为 80%，观察 1S/2S 从 CV 附近开始的曲线；记录 DONE 时 SOC 和电压，说明为什么不是 100%。
3. 把 `PDO_TIERS_W` 中的 27W 删除，重跑 100W 双口和热折返 37W，观察 `27+10` 如何变化；解释档位表对分配结果的影响。
4. 用 `PowerStage` 计算 `Rth=18°C/W`、`Ta=45°C` 时 65W 和 37W 的 `p_loss_w`、`tj_c`、`derate`；再计算 `Ta=60°C` 的可持续功率，画出趋势。
5. 写一个 2S 反例：设电芯 A=4.30V、B=4.10V，整包 8.40V；说明为什么整包 OVP 通过但单节已经过压，并列出 BMS 至少 4 项保护。
6. 选一个真实多口充电器的铭牌，记录各口 PDO/功率，用本章 `allocate_tiers` 的思路手算「三口同时插」的分配；对比厂商说明，找出教学假设与真实策略的差异。

## 本章重点整理

- 1S 5000mAh 约 18.0Wh、最大 12.6W；2S 5000mAh 约 36.0Wh、最大 25.2W。同为 3A 恒流，充满时间都约 127min（1S 127.5min / 2S 127.0min），结束 SOC 约 98.1%/98.07%。
- CC/CV 顺序是 PRECHARGE → CC → CV → DONE；DONE 由 CV 电流低于 300mA 触发，因此线性 OCV 模型停在约 98.1%，不是 100%。
- `Battery._snapshot()` 在更新 SOC 后读取新 OCV，再加本拍电流的 IR 压降，导致单节快照可高出 CV 设定约 6mV（1S 4206mV、2S 整包 8412mV、单节 4206mV）。这是采样顺序偏差，不是硬件过充结论。
- 2S 必须逐节采样、均衡和 BMS 保护；整包 8.4V 不能证明两节都在 4.2V 内。
- 多口分配先保最小 5W、按需求比例分、再向下对齐 PDO 档位并贪心回补：65W 双口 45+20W，65W 三口 45+15+5W，100W 双口 65+30W（剩 5W），100W 三口 65+30+5W。
- 适配器、3A 线缆和 PDO 档位都会降级：100W→65W、100W/65W+3A→60W、24W→20W。
- 热折返：`Rth=18°C/W, Ta=45°C` 时可持续总功率约 37.0W，双口 65W 场景变为 27W+10W；`Ta=60°C` 进一步降到 25.9W。真实策略需重新协商 PDO。

## 自我检核

- [ ] 能画出 PRECHARGE → CC → CV → DONE，并解释进入 CV 与终止充电的条件。
- [ ] 能计算 1S/2S 5000mAh 的能量、最大充电功率，并解释为什么充电时间接近。
- [ ] 能解释 `max_cell=4206mV` 的 +6mV 来源，以及真实 BMS 应如何避免类似偏差。
- [ ] 能说明 2S 为什么必须逐节采样/均衡，并给出整包 8.4V 掩盖单节过压的例子。
- [ ] 能手算 65W 双口、65W 三口、100W 双口/三口的 raw 分配与 PDO 对齐结果。
- [ ] 能说出适配器、3A 线缆、非 PDO 档位分别如何降级。
- [ ] 能解释 `Rth=18°C/W, Ta=45°C` 下 65W 为什么折返到 37W，以及 27+10W 是怎么来的。
- [ ] 能区分教学模型、真实电芯规格书、BMS 保护和 `guided` 实测的边界。

## 延伸阅读

1. **USB Power Delivery Specification（USB-IF 官方文档库）**：读 Fixed PDO、PPS APDO、AVS、RDO 和 Source/Sink 功率协商章节。用于把本章的功率档位表格对应到真实 PDO/RDO，并理解 PPS 20mV/50mA 与 AVS 100mV/50mA 的量化。
2. **USB Type-C Cable and Connector Specification（USB-IF 官方文档库）**：读 VBUS、CC、e-marker、3A/5A 线缆和 EPR 相关章节。用于解释为什么 3A 线缆会把 20V 输出压到 60W。
3. **IEC 62368-1（音视频、信息与通信技术设备安全标准）**：读电池安全、能量源、温升与异常章节。用于把 2S BMS/均衡、电池包保护和热折返从「功能」提升到「安全边界」。
4. **USB-IF Compliance 官方页面（usb.org）**：查看当前 PD 合规测试、PPS/AVS、IOP 与线缆测试计划。用于把本章的多口/降级策略和 Ch 15 的预兼容/正式认证矩阵对齐。
5. **《The Art of Electronics》（第 3 版，Horowitz & Hill）**：读电源管理、电池充电、MOSFET/热设计和接地章节，补齐模拟电路直觉；配合《Battery Management Systems for Large Lithium-Ion Battery Packs》理解单节采样、均衡与 SOC 估算。

> 下一章把这些功能与安全边界放进认证流程：USB-IF、IEC 62368-1、CE、FCC、EMC 清单、11 行测试矩阵和预兼容 desk 检查。

## 下一章

→ [Ch 15 认证、安规与预兼容检查](./15-certification-safety.md)
