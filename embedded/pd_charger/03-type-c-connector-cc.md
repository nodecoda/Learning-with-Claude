# Ch 03 — Type-C 连接器、CC 检测与角色协商

> **目标**：看懂 USB-C 全功能 24-pin 的关键针脚，理解 CC1/CC2、Rp/Rd/Ra、电流广播、方向检测、VCONN、e-marker、dead battery 与 Source/Sink/DRP；能解释 `03_type_c_cc.py` 的每一行输出，并知道哪些结论只是教学分压模型、哪些必须以 Type-C 规范与硬件实测为准。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4），Linux x86_64；本章脚本 [`code/03_type_c_cc.py`](./code/03_type_c_cc.py)（依赖仅标准库）。完整运行命令见下文，所有输出均已在本机重跑核对。

## 为什么需要这个？

USB-C 插入后，PD 协议不会凭空开始。主机必须先回答四个物理问题：

1. **有没有设备插进来？** CC 上有没有 Sink 的 Rd，或 Source 的 Rp？
2. **正插还是反插？** 哪一根 CC 在通信，哪一根可以拿来做 VCONN？
3. **现在谁供电、谁受电？** Source、Sink，还是需要在 Rp/Rd 之间切换的 DRP？
4. **线缆有什么能力？** 普通被动线、带 e-marker 的 5A/EPR 线，还是有源线？

这些问题在 Type-C 里集中到两根引脚：**CC1 和 CC2**。它们既承担插入/方向/电流能力检测，又在 PD 协商时传输 BMC 信号；未用于通信的那根 CC 还可能被切换成 VCONN，给线缆里的 e-marker 或有源电路供电。

历史包袱也在这里：早期 USB 用 VBUS/D+/D- 和 BC1.2 做充电识别，不能可靠地表达 20V/5A、PPS、EPR、线缆身份和 Alt Mode。USB-C 用 CC 引脚把“物理连接与角色”和“PD 协议协商”解耦，再用 PD 消息层谈电压/电流合同。所以只背 `Source_Capabilities → Request → Accept → PS_RDY`，却不理解 CC，遇到“插上没反应”“只有 5V”“5A 线只跑 3A”“换方向就不识别”时根本无从下手。

本章先把 CC 的电阻/电压直觉建立起来，Ch 04 再把 CC 上的 BMC 波形拆开，Ch 05 进入消息层。

## 先建立直觉

### 直觉 1：CC 是一根“先对暗号、再传消息”的单线

```text
Source 侧                                       Sink 侧
                                                
5V ──[ Rp ]──┬──────────── CC1 / CC2 ────────────┬──[ Rd 5.1k ]── GND
             │                                  │
        ADC / 比较器                        ADC / 比较器
             │                                  │
       检测 CC 电压                        检测 Rp 分压
       判断 attach/电流                    判断 Source 能力
                                                
通信阶段：同一根 CC 线上跑 BMC 差分/单端波形（Ch 04）
VCONN 阶段：另一根未通信的 CC 被切到 5V，给线缆 e-marker/有源电路供电
```

把 CC 想成门口的一根对讲线：

- 没插线时，Source 端 Rp 把 CC 拉高到 5V；Sink 端没有 Rd，Line 没人对讲。
- 插入 Sink 后，Sink 的 Rd 把 CC 拉低，Source 测到分压，知道“有人来了”，并测出是在 CC1 还是 CC2。
- Rp 的阻值不同，分压不同；Sink 据此读出 Source 能广播多大的默认电流。
- 确定方向后，CC 才进入 PD 通信；另一根 CC 可用于 VCONN。

### 直觉 2：方向不是“插头正反”，而是“哪根 CC 在说话”

```text
正插（示意）                         反插（示意）
CC1 ── Rd ── 检测到                  CC1 ── 悬空/用于 VCONN
CC2 ── 悬空/VCONN                    CC2 ── Rd ── 检测到
   │                                    │
   └─ CC1 通信，CC2 可供电              └─ CC2 通信，CC1 可供电
```

Type-C 插头旋转 180° 后仍然能插入，但高速差分对、SBU 和 CC 的物理位置互换。**CC 检测出哪一根接 Rd，就确定了方向**，固件据此配置 USB2/SuperSpeed/SBU 多路复用器（mux）和 PD 收发通道。两根都见 5.1kΩ 不是正常 Source-Sink 连接，可能是音频/调试附件或非标线，必须按规范处理。

### 直觉 3：dead battery 时，先有 5V 才有 PD

```text
插入 → Sink 的 Rd 仍在（即使电池耗尽）
     → Source 检测 attach，等待 tCCDebounce
     → Source 打开 vSafe5V（默认 5V）
     → Sink 控制器的电源建立、启动
     → Sink 才能发 Request，进入 PD 协商
```

所以 Source 不能等“PD 握手成功”才给 5V；没有默认 5V，很多 dead battery 设备连 PD 控制器都起不来。

## 核心概念

### 1. USB-C 24-pin 的关键信号

全功能 24-pin USB-C 连接器把电源、USB2、SuperSpeed、CC、SBU 分布在 A/B 两排。下表是母座/接触点的信号集合（插头视角会镜像，硬件设计以对应规范图和 PCB 封装为准）：

| 接触点 | 信号 | 作用 | PD 课程关注点 |
|---|---|---|---|
| A1 / B1 / A12 / B12 | GND | 电源与信号地 | 大电流返回路径、压降、热 |
| A4 / B4 / A9 / B9 | VBUS | 供电总线 | 5V 默认、20V/48V、开关与保护 |
| A5 / B5 | CC1 / CC2 | 检测、BMC 通信、VCONN | 本章核心 |
| A6/B6 / A7/B7 | D+ / D- | USB2.0、传统快充 | Ch 09；PD 成功后通常不碰 |
| A2/A3, B2/B3 | TX1+/−, TX2+/− | SuperSpeed 发送对 | 方向 mux；PD 不直接传数据 |
| A10/A11, B10/B11 | RX2−/+, RX1−/+ | SuperSpeed 接收对 | 方向 mux |
| A8 / B8 | SBU1 / SBU2 | 边带信号 | DP Alt Mode 等场景 |

并非所有产品都焊满 24 针。市面上有 16-pin/12-pin 简化母座，裁剪高速对或 SBU；裁剪方案和额定电流必须核对器件规格书，不能默认“能插就能 5A/100W”。但无论怎么裁剪，**CC1/CC2、VBUS、GND 和默认 5V 路径**都是插上能不能识别、能不能协商的基础。

### 2. Rp、Rd、Ra：先把电阻表背成直觉

| 名称 | 典型值 | 出现在哪里 | 作用 |
|---|---|---|---|
| `Rp` | 56kΩ / 22kΩ / 10kΩ | Source 的 CC 上拉到 5V（或等效电流源） | 广播默认电流能力 |
| `Rd` | 5.1kΩ | Sink 的 CC 下拉到 GND | 表示“我是受电端”，触发 attach |
| `Ra` | 约 1kΩ | 线缆插头内、VCONN 引脚到 GND | 表示线缆需要 VCONN（有源线/e-marker 等） |

教学脚本把 Rp 简化成 5V 上拉、Rd 简化成 5.1kΩ 下拉，用分压算 CC 电压。真实 Type-C 规范还会规定 Rp 的实现方式、阈值窗口、容差、去抖和 Source/Sink 端口类型；硬件设计必须以规范原文为准。

### 3. 运行脚本看 Rp 广播、方向、VCONN 与 dead battery

下面是与脚本 [`code/03_type_c_cc.py`](./code/03_type_c_cc.py) 等价的**关键片段**（完整脚本还包含 `CcResult` 数据类和 `main()` 输出逻辑）。完整脚本已经实际运行，运行命令和真实输出如下：

```python
# 摘自 embedded/pd_charger/code/03_type_c_cc.py
RP_TABLE = {
    "default": (56_000, 900),    # 56k -> Default USB（500mA/900mA，按端口类型）
    "1.5A": (22_000, 1500),      # 22k -> 1.5A
    "3.0A": (10_000, 3000),      # 10k -> 3.0A
}
RD_OHM = 5_100
RA_OHM = 1_000

def detect_cc(cc1_ohm: int | None, cc2_ohm: int | None,
              rp_kind: str = "3.0A", v_pull_mv: int = 5000) -> CcResult:
    rp, current = RP_TABLE[rp_kind]

    def v(rd: int | None) -> int:
        if rd is None:
            return v_pull_mv
        return int(v_pull_mv * rd / (rp + rd))

    if cc1_ohm is not None and cc2_ohm is None:
        return CcResult(True, "CC1", current, v(cc1_ohm))
    if cc1_ohm is None and cc2_ohm is not None:
        return CcResult(True, "CC2", current, v(cc2_ohm))
    if cc1_ohm is not None and cc2_ohm is not None:
        return CcResult(True, "BOTH", current, min(v(cc1_ohm), v(cc2_ohm)))
    return CcResult(False, "NONE", 0, v_pull_mv)

def vconn_budget(cable: str, e_marked: bool) -> dict:
    if cable == "passive":
        need = e_marked
    elif cable == "active":
        need = True
    else:
        raise ValueError(cable)
    return {"e_marked": e_marked, "vconn_needed": need,
            "vconn_ma": 100 if need else 0, "vconn_voltage_mv": 5000 if need else 0}
```

运行完整脚本：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/03_type_c_cc.py
```

本机实测输出（Python 3.14.4）：

```text
== Rp 电流广播 ==
default  rp=56000Ω -> advertised_current=900mA
1.5A     rp=22000Ω -> advertised_current=1500mA
3.0A     rp=10000Ω -> advertised_current=3000mA

== CC 方向检测（简化分压模型） ==
cc1=5100 cc2=None -> attached=True orientation=CC1 current=3000mA cc_mv=1688
cc1=None cc2=5100 -> attached=True orientation=CC2 current=3000mA cc_mv=1688
cc1=5100 cc2=5100 -> attached=True orientation=BOTH current=3000mA cc_mv=1688
cc1=None cc2=None -> attached=False orientation=NONE current=0mA cc_mv=5000

== Rp 类型对 CC 分压的影响（Rd=5.1k） ==
rp=default  -> 900mA, simplified_cc_mv=417
rp=1.5A     -> 1500mA, simplified_cc_mv=940
rp=3.0A     -> 3000mA, simplified_cc_mv=1688

== VCONN 预算 ==
cable=passive e_marked=False -> {'e_marked': False, 'vconn_needed': False, 'vconn_ma': 0, 'vconn_voltage_mv': 0}
cable=passive e_marked=True -> {'e_marked': True, 'vconn_needed': True, 'vconn_ma': 100, 'vconn_voltage_mv': 5000}
cable=active  e_marked=True -> {'e_marked': True, 'vconn_needed': True, 'vconn_ma': 100, 'vconn_voltage_mv': 5000}

== Dead battery ==
Sink 无电池时，CC 上仍有 Rd；Source 先给 vSafe5V，Sink 才能上电并开始 PD 协商
dead_battery_5v_available=True, pd_ready_after_boot=True
```

### 4. 逐段读输出

**Rp 电流广播**：脚本把三档 Rp 映射为 `900mA / 1500mA / 3000mA`。真实 Type-C 里 `Rp` 不是“发一个数字包”，而是让 CC 上出现可测的电压/电流特征；Sink 通过比较器窗口判断 Source 能提供 Default USB、1.5A 还是 3.0A。`56000Ω → 900mA` 中的 900mA 是本脚本采用的教学口径；规范里的 Default USB 电流还会受端口类型和 USB 标准影响（常见 500mA/900mA；1.5A 是另一档 Rp 广播），不能只凭一个数字给所有端口下结论。

**CC 方向检测**：当 Rd=5100Ω、Rp=10kΩ 时，CC 分压是：

```text
V_CC = 5V × Rd / (Rp + Rd)
     = 5V × 5100 / (10000 + 5100)
     = 1688.3mV
```

脚本取整输出 `1688mV`。`cc1=5100, cc2=None` 判定为 `orientation=CC1`；反过来就是 `CC2`；两者都没接是 `NONE`；两者都接 `BOTH`，脚本把最小值作为 CC 电压，但真实固件不能把 BOTH 当成正常 Sink，必须按规范区分附件/故障/非标线。

**Rp 对分压的影响**：同样是 Rd=5.1kΩ，`56kΩ → 417mV`、`22kΩ → 940mV`、`10kΩ → 1688mV`。这三个值帮助建立“Rp 越小，CC 电压越高，广播电流越大”的直觉；真实硬件关心的是阈值窗口和容差，而不是精确到 1mV 的 1688mV。

**VCONN 预算**：普通被动线不需要 VCONN；带 e-marker 的被动线（例如 5A/EPR 线）和 active 线需要 VCONN。脚本把预算简化为 `5V / 100mA` 上限。真实设计还要看线缆类型、e-marker 电流、浪涌、VCONN 开关的限流与保护，以及 VCONN Swap 流程。

**Dead battery**：脚本用两行布尔值表达流程：Sink 没电时 Rd 仍在，Source 先提供 vSafe5V（5V），Sink 上电后再开始 PD。这里只是概念示意，不是完整启动状态机；实际还要考虑 `tCCDebounce`、VBUS 斜率、Sink 启动时间、e-marker 上电和异常重试。

## 底层机制

### 1. CC 分压与阈值检测

```text
Source 内部                          CC 线                    Sink 内部
                                                              
5V ── Rp ──┬──────────────────────────────────────────────┬── Rd ── GND
           │                                              │
        V_CC 节点                                      V_CC 节点
           │                                              │
     Source 比较器/ADC                              Sink 比较器/ADC
```

Source 在 CC1/CC2 上分别监测电压，判断：

- 电压接近 5V（无下拉）→ 未连接；
- 电压落在对应窗口 → 检测到 Sink，并根据窗口反推 Rp 档位；
- 另一根 CC 出现 Ra 特征 → 该线缆需要 VCONN，Source 可在该引脚打开 VCONN。

Sink 也监测 CC，用来判断“插上了”“哪根 CC 是通信脚”“Source 广播的是哪一档电流”。这解释了为什么 CC 不是单纯一根模拟检测线：**两端都在看，而且检测完成后同一根线还要承载 BMC 通信**。

### 2. 方向、mux 与 VCONN

```text
检测到 CC1 有 Rd：                    检测到 CC2 有 Rd：
  CC1 = 通信 / BMC                      CC2 = 通信 / BMC
  CC2 = 可切 VCONN                      CC1 = 可切 VCONN
  USB2/SBU/SS lanes 按方向配置           USB2/SBU/SS lanes 反向配置
```

- **方向检测**：决定哪根 CC 做 PD 通信，也决定 USB2、SuperSpeed 和 SBU 的 mux 选择。
- **VCONN**：给线缆里的 e-marker 或有源电路供电；Source 可在非通信 CC 上提供 VCONN，并支持 `VCONN_Swap` 把供电责任交给对端（如果双方都支持）。
- **Ra**：线缆插头在 VCONN 引脚呈现的约 1kΩ 下拉，表示线缆需要 VCONN。脚本定义了 `RA_OHM = 1_000`，但 `detect_cc()` 只模拟 Rd，没有把 Ra 纳入检测；这是教学模型的边界，真实固件必须单独处理 Ra/VCONN 状态。

### 3. Source / Sink / DRP 状态

```text
DRP（双角色）:
  Rp 上拉 ──(检测到 Sink Rd)──> 成为 Source
  Rd 下拉 ──(检测到 Source Rp)──> 成为 Sink
  未连接时按规范在 Rp/Rd 之间周期切换（具体时序按 Type-C 规范）

Source:
  Unattached ──> AttachWait(tCCDebounce) ──> Attached.SRC
                                              ├─ 打开 vSafe5V
                                              ├─ 检测 VCONN/Ra
                                              └─ 发 Source_Capabilities

Sink:
  Unattached ──> AttachWait(tCCDebounce) ──> Attached.SNK
                                              ├─ 取 vSafe5V 上电（含 dead battery）
                                              └─ 收 Source_Capabilities / 发 Request
```

角色不是永久的：`PR_Swap` 可以交换 Power Role，`DR_Swap` 可以交换 Data Role。Source 不等于 DFP，Sink 不等于 UFP；固件里要把 Power Role 和 Data Role 分开维护。DRP 在连接前还要按规范做 Rp/Rd 切换与去抖。

### 4. e-marker、active cable 与 VCONN 的关系

| 线缆类型 | 是否需要 VCONN | e-marker | 典型目的 |
|---|---|---|---|
| 普通被动线（≤3A） | 否 | 无 | 5V/3A 以内，不支持 5A/EPR |
| 5A/EPR 被动线 | 是 | 有 | 通过 SOP' 读身份，确认 5A/EPR 能力 |
| 有源线（Active） | 是 | 通常有 | 内置信号调理/重定时，需要 VCONN 供电 |
| 非标/无 e-marker 的“5A 线” | 视实现 | 无/不匹配 | 不能仅凭线材外观声称 5A，Source 应降级或拒绝 |

关键点：**VCONN 是供电能力，不是 5A 许可证书**。e-marker 通过 SOP'（见 Ch 04/08）报告线缆电流、EPR、active 等能力；Source 必须把线缆身份与 PDO、电流需求一起判断。脚本的 `vconn_budget()` 只看“是否需要 VCONN”，没有模拟 SOP' 身份读取，也没有拒绝 `active + e_marked=False` 的不一致组合；前者留给 Ch 08，后者在真实产品中应作为异常处理。

## 进一步用法与重要变体

下面补充两个正常场景和两个失败/边界场景。运行的是 `pd_core` 之外直接从 `03_type_c_cc.py` 导入的函数，输出均已实际核对：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=embedded/pd_charger/code PYTHONDONTWRITEBYTECODE=1 \
  .scratch/radar-env/bin/python - <<'PY'
from importlib import import_module
m = import_module("03_type_c_cc")

# 正常 1：反插，CC2 上有 Rd，Rp=22k（1.5A）
r = m.detect_cc(None, 5100, "1.5A")
print(f"CC2/1.5A: attached={r.attached} orientation={r.orientation} current={r.current_ma}mA cc_mv={r.cc_mv}")

# 边界 1：两根 CC 都有 Rd（BOTH）
r2 = m.detect_cc(5100, 5100, "3.0A")
print(f"BOTH Rd: attached={r2.attached} orientation={r2.orientation} current={r2.current_ma}mA cc_mv={r2.cc_mv}")

# 正常 2：带 e-marker 的被动线需要 VCONN
print("passive e-marked:", m.vconn_budget("passive", True))

# 失败：未知线缆类型直接抛 ValueError
try:
    m.vconn_budget("optical", False)
except ValueError as exc:
    print(f"unknown cable -> ValueError: {exc}")
PY
```

真实输出：

```text
CC2/1.5A: attached=True orientation=CC2 current=1500mA cc_mv=940
BOTH Rd: attached=True orientation=BOTH current=3000mA cc_mv=1688
passive e-marked: {'e_marked': True, 'vconn_needed': True, 'vconn_ma': 100, 'vconn_voltage_mv': 5000}
unknown cable -> ValueError: optical
```

怎么读这四个结果：

- **正常 1（CC2 + 1.5A）**：反插时方向变成 CC2；Rp=22kΩ 与 Rd=5.1kΩ 分压约 940mV，广播 1500mA。
- **边界 1（BOTH）**：脚本为了展示“两脚都有 Rd”返回 `BOTH` 和 1688mV，但真实 Source 不应盲目进入正常 PD；要按规范判断附件模式、错误或非标线。
- **正常 2（passive + e_marked）**：被动线本身不一定要 VCONN，但只要带 e-marker，就需要 5V/100mA 预算；这也意味着 Source 必须能打开 VCONN 并读 SOP'。
- **失败（未知线缆）**：传入 `optical` 直接抛 `ValueError: optical`。真实固件遇到未知/不支持的线缆类型应安全降级，而不是继续声明 5A/EPR。

## 对比与取舍

### 表 1：Source / Sink / DRP 的行为差异

| 维度 | Source | Sink | DRP |
|---|---|---|---|
| CC 初始呈现 | Rp | Rd | 在 Rp/Rd 间切换 |
| vSafe5V | 连接后提供 | 取电 | 取决于当前角色 |
| 典型设备 | 充电器、移动电源输出、笔记本供电口 | 手机、耳机、笔记本 | 移动电源、笔记本、扩展坞 |
| 关键风险 | 错误声明 5A/EPR、VCONN 过流 | 无法启动 dead battery、误判 Rp | 角色切换抖动、双方都成 Source/Sink |
| 需要关注的规范点 | Rp 档位、VCONN、e-marker | Rd、启动时序、Rp 阈值 | Rp/Rd 切换占空比、去抖、Try.SNK/Try.SRC |

### 表 2：教学分压模型 vs 真实 CC 硬件

| 维度 | 本章脚本 | 真实 Type-C/PD 设计 |
|---|---|---|
| Rp 实现 | 5V 上拉电阻 + 理想分压 | 规范定义的 Rp/电流源、容差、阈值窗口 |
| CC 电压 | 精确整数 mV（417/940/1688） | 比较器窗口 + 去抖 + 噪声/压降余量 |
| 方向检测 | 看哪一个参数非 None | CC1/CC2 分别检测 attach/极性，控制 mux/VCONN |
| Ra/VCONN | `vconn_budget` 抽象布尔值 | 物理检测 Ra、VCONN 开关限流/过流/换手 |
| e-marker | 只判断是否需要 VCONN | SOP' 身份读取、线缆能力匹配、EPR/5A 校验 |
| dead battery | 布尔示意 | vSafe5V 上电、启动时间、重试与异常恢复 |

### 表 3：线缆方案的取舍

| 方案 | 成本 | 能力 | 适用场景 | 代价 |
|---|---|---|---|---|
| 无 e-marker 被动线 | 最低 | ≤3A、USB2/基础供电 | 普通 5V/3A 设备 | 不能合法声明 5A/EPR |
| e-marker 被动线 | 中 | 5A、EPR 能力可被识别 | 高功率充电器 | 需要 VCONN、SOP' 读取 |
| Active 线 | 最高 | 长线/高速信号调理 | 高带宽扩展、长距离 | VCONN 功耗、成本、兼容性 |
| 简化多 pin 母座 | 低 | 视裁剪而定 | 只做 USB2/充电 | 失去高速/SBU，额定电流需核对 |

## 踩雷集锦

1. **“CC 测到 1688mV 就一定是 3A” → 错。** 1688mV 只是本脚本用 10kΩ/5.1kΩ 做的理想分压；真实规范有阈值窗口、Rp 容差、CC 压降和去抖，硬件不能拿一个精确电压点做唯一判据。
2. **“56000Ω 就一定等于 900mA” → 不完整。** 脚本用 900mA 作为 Default USB 教学值；真实 Default USB 电流还取决于端口类型和 USB 标准（常见 500mA/900mA；1.5A 对应另一档 Rp 广播），必须结合规范与端口能力。
3. **“CC1、CC2 都有 Rd 就是正常连接” → 错。** 正常 Source-Sink 只应在一根 CC 上看到 Rd；`BOTH` 可能对应音频/调试附件、非标线或故障，真实固件要按 Type-C 状态机处理。
4. **“有 e-marker 就一定能 5A” → 错。** e-marker 只提供身份/能力；Source 还要检查线缆电流、EPR/active 能力、PDO、VBUS 路径与热预算，必要时降级到 3A。
5. **“dead battery 不能做 PD” → 错。** Sink 电池耗尽时 Rd 仍在，Source 先给 vSafe5V，Sink 启动后才能进入 PD；没有默认 5V 才真的会“插上没反应”。
6. **“Source 一定等于 DFP，Sink 一定等于 UFP” → 错。** Power Role 与 Data Role 独立，`PR_Swap`/`DR_Swap` 后组合会变化；固件要分别维护两个角色位。
7. **“VCONN 只是给 e-marker 供电，随便开” → 危险。** VCONN 有电压/电流上限、限流和短路保护；错误地给不需要 VCONN 的引脚供电可能损坏线缆或附件。

## 进阶

- **比较器窗口与迟滞**：真实 CC 前端通常用带迟滞的比较器/ADC 窗口，而不是理想分压；要处理插拔抖动、线缆压降、VBUS 噪声和 ESD 后的恢复。
- **CC 去抖与故障恢复**：attach 判定要经过 `tCCDebounce`；拔出、CC 短路、VCONN 过流、Source/Sink 角色冲突都要进入安全状态并重试。
- **DRP 切换时序**：DRP 不是“随便在 Rp/Rd 之间切”，要满足规范规定的切换占空比、去抖和 Try.SNK/Try.SRC 流程，否则两个 DRP 可能同时变成 Source 或 Sink。
- **VCONN Swap**：扩展坞/双角色设备可能把 VCONN 供电责任交给对端；固件要跟踪谁是 VCONN Source，并防止两边同时供电。
- **e-marker 与 SOP' 联调**：用示波器/协议分析仪观察 CC 上的 Rp/Rd 建立、VCONN 上电、SOP' 请求和 e-marker 响应；Ch 08 会展开 VDM/Alt Mode。
- **硬件保护**：CC 引脚 ESD/TVS、VBUS 到 CC 的短路防护、VCONN 限流、VBUS 软启动和放电，都是“协议能跑”之外的产品必答题。

## 动手练习

1. 手算 Rp=56kΩ、22kΩ、10kΩ 与 Rd=5.1kΩ 的分压，验证脚本中的 417/940/1688mV，并解释为什么 Source 不能只看单一电压点。
2. 修改 `detect_cc()`，加入 `Ra=1kΩ` 的检测分支：当一根 CC 有 Rd、另一根有 Ra 时，输出“需要 VCONN”的状态；再为未知电阻写一个失败用例。
3. 画一张正插/反插的 CC、VCONN、USB2、SuperSpeed mux 选择图，标出哪根 CC 通信、哪根 CC 供 VCONN。
4. 假设手机电池完全耗尽，写出从插入到收到 `Source_Capabilities` 的时序，并标出 vSafe5V、`tCCDebounce` 和 Sink 启动时间。
5. 找一个手边的 USB-C 线缆，记录它是否带 e-marker（可用协议分析仪或已知设备测试）、额定电流和是否支持 EPR；说明 Source 应该如何降级。

## 本章重点整理

- USB-C 的 CC1/CC2 同时承担 attach 检测、方向判断、电流广播、PD 通信和 VCONN 入口。
- Source 用 Rp 广播能力，Sink 用 Rd 表示受电，线缆用 Ra 表示需要 VCONN；三者的阻值与阈值窗口是硬件设计基础。
- 本章脚本的 56000/22000/10000Ω → 900/1500/3000mA，以及 5100Ω 分压 1688mV，是**教学简化分压模型**，不是所有真实端口的精确测量值。
- 方向由哪根 CC 检测到 Rd 决定；VCONN 给 e-marker/active cable 供电，但 VCONN 不等于 5A/EPR 许可。
- dead battery 依赖 Source 先提供 vSafe5V；Source/Sink/DRP 和 DFP/UFP 是不同维度，不能混为一谈。

## 自我检核

- [ ] 能画出 Source Rp、Sink Rd 与 CC 分压的等效电路，并算出 1688mV
- [ ] 能解释 56000/22000/10000Ω 三档 Rp 与 900/1500/3000mA 的对应关系及模型边界
- [ ] 能说清 CC1/CC2 方向检测如何影响 VCONN 和 mux
- [ ] 能区分普通被动线、e-marker 被动线和 active cable 的 VCONN/5A/EPR 需求
- [ ] 能解释 dead battery 为什么必须先有 vSafe5V
- [ ] 能说出至少 3 个真实 CC 硬件比教学分压模型更复杂的地方

## 延伸阅读

- **[USB Type-C Cable and Connector Specification](https://www.usb.org/usb-type-cr-cable-and-connector-specification)** — USB-IF
  - **读哪里**：CC 引脚、Rp/Rd/Ra、Source/Sink/DRP 状态机、VCONN、e-marker 与线缆要求。
  - **学什么**：把本章的电阻分压直觉升级为规范定义的角色检测、阈值和线缆规则。
  - **和本章关联**：Ch 03 的所有结论最终都要回到这份规范；尤其注意“简化分压”和“规范阈值窗口”的区别。
- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：Architecture Overview、Physical Layer、Policy Engine 与 VCONN/线缆相关章节。
  - **学什么**：CC 检测完成后，PD 如何用 BMC 消息建立功率合同。
  - **和本章关联**：本章负责“插上并认出角色”，后续 Ch 04–07 负责“在 CC 上谈成电压/电流”。
- **[Linux Kernel Type-C and Power Supply Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核
  - **读哪里**：Type-C class、port/partner/cable、角色切换、mux/altmode。
  - **学什么**：Linux 如何把 Source/Sink/DRP、CC 方向、VCONN 抽象成驱动对象。
  - **和本章关联**：把本章硬件概念映射到 `typec_role`、`typec_data_role`、`typec_power_role`。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：PD 角色、SOP*、VCONN、线缆发现与策略状态相关定义。
  - **学什么**：真实开源充电器固件如何组织和命名 CC/VCONN/PD 状态。
  - **和本章关联**：为 Ch 04–05 的 SOP'/协议层实现做代码级对照。
- **《USB Complete: The Developer's Guide》** — Jan Axelson（Lakeview Research）
  - **读哪里**：USB 物理层、枚举、供电与 Type-C/PD 入门章节。
  - **学什么**：补足 USB 总线、描述符、端口供电与枚举的系统背景。
  - **和本章关联**：帮助理解为什么 PD 要独立于传统 USB 数据枚举，以及 VBUS/端口角色为何不能只看 D+/D-。

> 下一章进入 PD 的物理层：CC 上的 BMC 如何同时编码时钟与数据、SOP/SOP'/SOP'' 的区别、CRC-32 与前导/EOP 的边界。

→ [Ch 04 PD 物理层：BMC、SOP 与 CRC-32](./04-pd-phy-bmc.md)
