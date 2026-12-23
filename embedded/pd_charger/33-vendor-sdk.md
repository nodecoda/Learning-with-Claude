# Ch 33 — 厂商方案与芯片选型：STM32 UCPD、TPS25750、CCG、FUSB302 与国产协议芯片

> **目标**：建立一套可解释、可复核的 PD 充电器方案选型框架：用 `epr/pps/drp/fw/linux/bom/tools/supply` 8 个维度加权比较 STM32G0/G4 UCPD、TI TPS25750、Infineon CCG、FUSB302 + Linux TCPM、FUSB302 + MCU 自研与国产协议芯片；读懂综合前三（STM32G4 4.20、STM32G0 4.05、CCG 3.75）和四个场景排序，并能把“教学评分”还原成需要逐型号核实的工程证据。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，标准库）；脚本 [`code/33_vendor_sdk.py`](./code/33_vendor_sdk.py)。脚本中的“事实摘要”是公开资料概括，1–5 分是**教学打分**，不是厂商基准、实测或采购结论；选型前必须按具体子型号的 datasheet、勘误、SDK/许可、Linux 上游状态、样品、供货与合规逐项核实（`guided`）。

## 为什么需要这个？

PD 充电器选型最常见的失败，不是“没比较”，而是**比较的维度错了**：

- 只比较 MCU 主频和单价，忽略 UCPD 实例数、双口资源、PPS 环路和 48V 域安全；
- 只问“有没有 Linux 驱动”，忽略是 TCPM/TCPCI 还是 UCSI、是否上游、DT/ACPI 与 mux/altmode 是否齐全；
- 把“系列名”当“型号能力”：STM32G0/G4、Infineon CCG 系列、国产协议芯片内部差异很大，EPR/PPS/端口数/固件开放度不能靠系列名推断；
- 把 FUSB302 当成一个完整 PD 方案：它只是 CC/BMC PHY 和寄存器接口，策略要么跑 Linux TCPM，要么自己在 MCU 上实现；
- 把“Turnkey”理解成“不用调试”：配置工具能缩短上市时间，但配置限制、勘误、固件升级、认证和供应链仍要自己负责；
- 只看 BOM 单价，忽略隔离/驱动、采样、散热、认证、测试工装、二供和生命周期。

对 Linux 背景的工程师，选型还要多问一句：**这颗芯片/方案在目标产品里是“Linux 主机侧”还是“墙插充电器侧”？** FUSB302 + Linux TCPM 适合 SoC/笔记本/主机；STM32 UCPD 更像墙插/多口充电器的 MCU 方案；TPS25750/CCG 更偏独立控制器/Turnkey。不同场景权重完全不同，不能拿一个总分做所有产品。

## 先建立直觉

把选型看成一个“需求 → 权重 → 证据 → 样品 → 认证”的漏斗，而不是“找一颗最强的芯片”：

```text
需求：功率/端口/角色/EPR/PPS/Linux/成本/供货/认证
        │
        ▼
权重：8 维权重（不同产品不同）
        │
        ▼
初选：平台类别（MCU+UCPD / 独立控制器 / PHY+Linux / PHY+MCU / 国产协议）
        │
        ▼
证据：具体型号 datasheet + errata + SDK 许可 + Linux 上游 + 参考设计 + 供货
        │
        ▼
样品：协议分析仪 + 电子负载 + 温箱 + 真实设备兼容矩阵
        │
        ▼
放行：BOM/二供/认证/产线测试/OTA 与安全
```

先分清四类架构：

1. **MCU + UCPD（STM32G0/G4）**：固件可控，能同时做 PD 策略、PPS 环路、功率级控制、保护和产品逻辑；代价是团队要承担协议栈、认证与固件维护。
2. **独立 PD 控制器（TPS25750/CCG 系列）**：芯片/固件承担较多 Type-C/PD 工作，通过配置/参考设计缩短上市时间；可定制性、Linux 支持和具体能力随型号/固件版本变化。
3. **PHY + Linux TCPM（FUSB302）**：PHY 负责 CC/BMC，Linux TCPM 跑策略，适合已有 SoC/内核的主机、笔记本、扩展坞；EPR/PPS/mux/altmode 取决于内核、PHY 与平台。
4. **PHY + MCU 自研栈（FUSB302 + MCU）**：PHY 灵活，但 TCPM/策略/兼容性/认证都要自己做；适合有协议积累、需要高度定制或成本敏感的团队，不适合从零起步。
5. **国产协议芯片（占位类别）**：消费类快充常见，型号/协议版本/固件开放度/Linux 支持差异极大；本章只作为类别占位，不把某个具体型号当推荐。

## 核心：运行脚本与真实输出

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/pd_charger/code/33_vendor_sdk.py
```

本机真实输出（2026-12-23，Python 3.14.4；与 `.scratch/pd_samples/group4.txt` 的 33 段一致）：

```text
== 0. 边界声明 ==
事实摘要 = 公开资料概括；1-5 分为教学打分，非实测/非厂商对比结论；选型前逐项核实（guided）。

== 1. 方案事实摘要（需按具体型号/版本核实） ==
- STM32G0 + UCPD: Cortex-M0+ MCU 带 UCPD 外设，适合 Source/DRP 与功率级控制；UCPD 实例数与 PD 库/EPR 支持按具体型号核实。
- STM32G4 + UCPD: Cortex-M4F + 高分辨率定时器/ADC/运放 + UCPD，适合数字电源与 PPS 精细控制；EPR/实例数需核对。
- TI TPS25750: 独立 Type-C/PD 控制器，集成度高、配置式开发；PD 版本、EPR、Source/Sink 能力与固件可定制度需查 TI 文档。
- Infineon CCG 系列: EZ-PD CCG3/CCG5/CCG7/CCG8 等独立控制器，覆盖充电器/主机/扩展坞；型号间 PD 版本、EPR、端口数差异大。
- FUSB302 + Linux TCPM: Type-C/PD PHY（CC 逻辑 + BMC PHY）配 Linux tcpm/tcpci；适合 SoC/笔记本/主机，EPR 取决于内核与 PHY 能力。
- FUSB302 + MCU 自研栈: PHY 灵活但需自实现 TCPM/策略；协议一致性、认证与维护成本高，适合有协议积累的团队。
- 国产协议芯片（占位）: SC/IP/IW/SW 等系列型号众多，消费类快充常见；协议版本、PPS/AVS/EPR、固件开放度、Linux 支持差异极大。

== 2. 评分维度与权重（通用综合） ==
  epr    0.15  EPR/PD3.1 与 48V 能力
  pps    0.15  PPS/AVS 细调压与环路控制
  drp    0.10  Source/Sink/DRP 角色与协议栈成熟度
  fw     0.15  固件开放度/可定制性
  linux  0.10  Linux 上游支持（TCPM/TCPC/UCSI）
  bom    0.10  集成度与 BOM/面积
  tools  0.10  SDK/工具链/文档
  supply 0.15  供货、生命周期与第二来源

== 3. 综合加权评分表（1-5 教学分） ==
方案                          epr    pps    drp     fw  linux    bom  tools supply     总分
STM32G4 + UCPD                4      5      5      5      1      4      5      4   4.20
STM32G0 + UCPD                3      4      5      5      1      4      5      5   4.05
Infineon CCG 系列               4      4      5      3      2      4      4      4   3.75
TI TPS25750                   3      4      5      2      2      5      4      4   3.55
FUSB302 + Linux TCPM          3      4      4      3      5      3      3      3   3.45
国产协议芯片（占位）                    3      4      5      3      1      5      3      3   3.35
FUSB302 + MCU 自研栈             3      4      4      5      1      3      2      3   3.25

== 4. 场景加权排序（Top 3；权重随场景变化） ==
  65W 双口充电器（成本优先）         : STM32G0 + UCPD 4.45 | STM32G4 + UCPD 4.40 | Infineon CCG 系列 3.80
  240W EPR 充电器（PD3.1）     : STM32G4 + UCPD 4.35 | STM32G0 + UCPD 3.95 | Infineon CCG 系列 3.85
  Linux 主机/笔记本 Type-C     : FUSB302 + Linux TCPM 3.95 | STM32G4 + UCPD 3.35 | Infineon CCG 系列 3.35
  Turnkey 快速上市            : TI TPS25750 4.34 | STM32G0 + UCPD 4.22 | STM32G4 + UCPD 4.20

== 5. 场景化建议（需结合核实清单，不构成选型结论） ==
  [65W 双口充电器] 优先评估 STM32G0/G4（固件可控、PPS 灵活）与高集成国产/CCG 方案；双端口确认 UCPD 实例数或外挂 TCPC。
  [240W EPR 充电器] 只考虑明确支持 PD3.1 EPR 的子型号；先核实 48V 功率级、EPR e-marker 与 Enter_EPR/KeepAlive 测试，勿凭系列名选型。
  [Linux 主机/笔记本] 优先 Linux 上游 TCPM 路径（FUSB302/TCPCI 或 UCSI）；确认内核版本、DT/ACPI 与 mux/altmode 支持。
  [快速上市] 优先 Turnkey（TPS25750/CCG/国产成熟型号）；接受配置式开发对可定制性的限制，并准备第二来源。

== 6. 选型前必须核实清单（guided） ==
  1. PD 版本与 EPR/AVS 支持：按具体子型号 datasheet、勘误与 SDK 版本确认（不要用系列名推断）
  2. 角色：Source only / Sink only / DRP，是否支持 PR_Swap、Try.SRC/Try.SNK 与双端口
  3. PPS/AVS 精度与步进：20mV/50mA、EPR AVS 25mV RDO、环路与 ADC 分辨率
  4. 48V 域安全：VBUS 耐压、隔离/驱动、OVP/OCP/OTP、故障锁存与放电
  5. 固件开放度：SDK 许可、配置工具、补丁/源码可改范围、安全启动与升级
  6. Linux 支持：内核版本、驱动（tcpm/tcpci/fusb302/ucsi）、DT/ACPI 绑定、上游状态
  7. 供应链：第二来源、生命周期、封装/热、MOQ/交期与授权代理
  8. 合规与测试：USB-IF/PD 认证、EMC/安规、预认证报告与参考设计

== 7. 结论 ==
没有“通用最优”方案：65W 双口看固件/成本/双口资源；240W 看 EPR 实证；Linux 看上游驱动；量产看供货与工具链。
评分为教学决策框架，请用样片、协议分析仪、电子负载和温箱数据替换（guided）。
```

### 怎么读评分：先看权重，再看分数

**1. 综合前三不是“绝对最强”，是通用权重下的相对排序**

通用权重总和为 1.00：`epr 0.15 + pps 0.15 + drp 0.10 + fw 0.15 + linux 0.10 + bom 0.10 + tools 0.10 + supply 0.15`。总分公式：

```text
total = Σ(score[d] × weight[d]) / Σ(weight[d])
```

通用权重下 `Σ(weight)=1`，所以：

- `STM32G4 + UCPD`：`4×.15 + 5×.15 + 5×.10 + 5×.15 + 1×.10 + 4×.10 + 5×.10 + 4×.15 = 4.20`；
- `STM32G0 + UCPD`：`3×.15 + 4×.15 + 5×.10 + 5×.15 + 1×.10 + 4×.10 + 5×.10 + 5×.15 = 4.05`；
- `Infineon CCG 系列`：`4×.15 + 4×.15 + 5×.10 + 3×.15 + 2×.10 + 4×.10 + 4×.10 + 4×.15 = 3.75`。

这组分数说明的是：通用权重同时重视 EPR/细调压/固件/供货，STM32G4 的 `pps/fw/tools` 强，STM32G0 的 `supply` 强、`epr` 稍低，CCG 系列在 `epr/drp` 上均衡。**它没有说 G4 一定适合所有 65W 产品，也没有说 G0 不能做 EPR**；这两句话都必须回到具体型号和 SDK 核实。

**2. 场景权重会改变排序，甚至让同一方案从第一掉到第三**

脚本的四组场景权重如下：

| 场景 | 最高权重 | 结果 | 为什么 |
|---|---|---|---|
| 65W 双口充电器 | `fw 0.20`、`supply 0.20` | **STM32G0 4.45** > G4 4.40 > CCG 3.80 | 双口/固件/成本/供货优先，EPR 只占 0.05 |
| 240W EPR 充电器 | `epr 0.30` | **STM32G4 4.35** > G0 3.95 > CCG 3.85 | EPR 与 PPS/固件权重高，48V 能力必须先核实 |
| Linux 主机/笔记本 | `linux 0.35` | **FUSB302 + Linux TCPM 3.95** > G4 3.35 = CCG 3.35 | Linux 上游路径是第一约束，其他维度让位 |
| Turnkey 快速上市 | `bom 0.50` | **TI TPS25750 4.34** > G0 4.22 > G4 4.20 | 集成度/BOM/工具优先，可定制性权重很低 |

注意：场景排序是**同一批 1–5 分**换权重后的线性结果，不是重新测过芯片。比如 Turnkey 场景把 `bom` 提到 0.50，TPS25750 的 5 分被放大；并不代表它在 240W EPR 或 Linux 主机上更强。读表时要先问“这个产品的第一约束是什么”，再看谁在该权重下领先。

**3. 分数背后仍是“待核实事实”**

脚本第 1 段的每一条都带“按具体型号/版本核实”的前提：

- STM32G0 是 Cortex-M0+ + UCPD 的 MCU 方向，但 UCPD 实例数、PD 库版本、EPR 支持、PPS 精度要按具体型号/参考手册/勘误确认；
- STM32G4 是 Cortex-M4F + 高分辨率定时器/ADC/运放 + UCPD，适合数字电源/PPS 精细控制，但具体子型号差异要核对；
- TPS25750 是独立控制器/配置式开发，PD 版本、EPR、Source/Sink、固件可定制度必须查 TI 文档和配置工具；
- Infineon CCG 系列横跨 CCG3/CCG5/CCG7/CCG8 等，型号间 PD 版本、EPR、端口数和定位差异大；
- FUSB302 是 Type-C/PD PHY，Linux TCPM 路径的 EPR/PPS 取决于内核版本、驱动与 PHY 能力；FUSB302 + MCU 则需要自研 TCPM；
- “国产协议芯片（占位）”不是具体型号，不能用这个类别名去报价或评估 EPR/PPS；
- 本章**不提供**具体寄存器地址、价格、效率或认证结论，这些都需要样品/官方资料/实测（`guided`）。

## 底层机制：评分、SDK 与 Linux 支持怎么变成工程决策

### 1. 线性加权与权重敏感性

脚本 `weighted()` 做的是归一化加权平均：

```python
def weighted(scores, weights):
    total = sum(weights.values())
    return round(sum(scores[k] * weights[k] for k in weights) / total, 2)
```

因为权重和为 1，某一维每提高 1 分，对总分的贡献就是该维权重。例如：

- 通用权重下，`epr` 从 3 提到 4，只影响 `0.15`；
- 240W EPR 场景下 `epr` 权重是 `0.30`，同样 1 分差异放大到 `0.30`；
- Linux 主机场景下 `linux` 权重是 `0.35`，所以 FUSB302 + Linux TCPM 的 `linux=5` 能抵消它在 `bom/tools/supply` 上的低分。

这种线性模型的优点是透明、可复算；缺点是“1 分”本身是主观的，维度之间也可能相关（例如 `fw` 高往往意味着 `linux` 低，`bom` 高意味着可定制性低）。因此正确用法是：**用评分做初选和排序，用证据做放行**。

### 2. SDK 与 Turnkey 的真实数据流

一个厂商 SDK/方案通常包含四层：

```text
配置/代码生成工具（Power/Port/PDO/策略配置）
        │
        ▼
PD 协议库 + 驱动/寄存器抽象 + 电源控制算法（PPS/AVS/保护）
        │
        ▼
固件镜像（MCU 或独立控制器）+ 启动/升级/安全启动
        │
        ▼
CC/BMC PHY → 功率级（AC-DC/DC-DC）→ VBUS/电池/热保护
```

评估 SDK 时不要只问“有没有”，要问：

- **许可与源码边界**：协议库是否开源/可改？哪些是二进制库？配置工具生成的代码能否审计？商业许可是否限制量产/二供？
- **调试与量产**：是否有协议 trace、寄存器视图、生产编程、校准、bootloader/OTA、安全启动和密钥管理？
- **版本与维护**：SDK 更新频率、勘误修复、长期支持；是否绑定 IDE/编译器版本；升级后兼容性如何验证？
- **与硬件协同**：PPS/AVS 调压步进、ADC/PWM 分辨率、输入限流、OTP/OVP/OCP、48V 隔离和放电是否由硬件+固件闭环覆盖？
- **认证支持**：是否提供 USB-IF/PD/EMC/安规预测试参考、测试模式和认证文档？

Turnkey 省的是“从零写协议栈”的时间和认证风险，不是省掉系统验证。对 65W 双口产品，仍要确认两个端口共享功率时的重协商顺序、UCPD/TCPC 实例数、mux/电源路径和热折返；对 240W EPR，48V 功率级、e-marker、Enter_EPR/KeepAlive 和隔离必须逐项实测。

### 3. Linux 支持不是“有驱动”三个字

结合 Ch 31/32，评估 Linux 方案至少要拆成七项：

1. **内核版本与上游状态**：驱动是否在目标版本上游，还是 vendor patch/out-of-tree？升级内核要背多少补丁？
2. **路径**：TCPM + TCPC（`tcpm/tcpci/fusb302`）还是 UCSI（EC/固件）？两者策略归属不同。
3. **typec class 与 ABI**：是否注册 `typec_port`、partner/cable、alt-mode，属性是否符合目标 ABI？
4. **mux/retimer/altmode**：正反插、USB3/DP lane 切换和 DP Alt Mode 是否可用，谁提供 mux 驱动？
5. **power_supply/thermal**：合同信息、VBUS/电流、charger/fuel gauge、thermal zone 是否连通，单位是否符合 ABI？
6. **DT/ACPI**：binding 是否稳定，ACPI 平台是否有 UCSI/EC 支持，`_DSM` 是否依赖厂商固件？
7. **用户态与生态**：udev/systemd/桌面环境、电池管理守护进程、诊断工具能否识别；ABI 是否稳定？

FUSB302 + Linux TCPM 的 `linux=5` 正来自“Linux 主机侧路径成熟”；但它的 `fw=3`、`bom=3`，并不适合所有墙插充电器。FUSB302 + MCU 自研栈的 `fw=5` 表示可定制性高，不代表开发成本低；`tools=2`/`linux=1` 反映团队要自己承担协议栈、认证和调试工具。

## 进一步用法：自定义权重与证据表

### 1. 用一个自定义场景重算 Top 3（真实输出）

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python - <<'PY'
import sys, runpy
sys.path.insert(0, "embedded/pd_charger/code")
m = runpy.run_path("embedded/pd_charger/code/33_vendor_sdk.py", run_name="model")
w = {"epr": 0.05, "pps": 0.10, "drp": 0.10, "fw": 0.20,
     "linux": 0.05, "bom": 0.20, "tools": 0.10, "supply": 0.20}
for name, score in m["rank"](w)[:3]:
    print(f"{name}: {score:.2f}")
PY
```

本机真实输出（2026-12-23）：

```text
STM32G0 + UCPD: 4.40
STM32G4 + UCPD: 4.35
Infineon CCG 系列: 3.80
```

这组权重把 `fw/bom/supply` 各提到 0.20，仍由 STM32G0 领先，说明在“固件可控 + 成本 + 供货”同时重要时它更合适；但差距只有 0.05，实际选型还要看双口资源、PPS 精度、SDK 许可和供货证据。

### 2. 把分数还原成证据表（guided）

给每个候选方案建一张 8 行表，**只填有出处的结论**：

| 维度 | 需要填的事实 | 证据来源 | 状态 |
|---|---|---|---|
| epr | 具体型号/固件是否支持 PD3.1 EPR/AVS；48V 耐压与保护 | datasheet、errata、SDK release note、实测 | 待核实 |
| pps | 20mV/50mA 步进、环路/ADC/PWM 分辨率、精度 | 参考手册、参考设计、PPS 波形 | 待核实 |
| drp | Source/Sink/DRP、PR_Swap、Try.SRC/Try.SNK、双口 | datasheet、SDK、协议 trace | 待核实 |
| fw | 源码/库/配置工具许可、可改范围、OTA/安全启动 | SDK 许可、工具文档 | 待核实 |
| linux | 内核版本、上游驱动、DT/ACPI、mux/altmode、power_supply | 内核源码、ABI、目标机 sysfs | 待核实 |
| bom | 外围器件、隔离/驱动、采样、散热、面积 | 参考设计 BOM、原理图、热仿真 | 待核实 |
| tools | 调试/量产工具、协议 trace、校准、文档 | SDK/工具链、FAE 支持 | 待核实 |
| supply | 二供、生命周期、MOQ/交期、封装/热 | 授权代理、PCN/PDN、样品 | 待核实 |

评分只是把这张表压缩成一个数；没有这张表，分数就没有工程意义。

## 对比与取舍

### 1. 平台定位对比（概念层，具体以型号为准）

| 方案 | 策略/协议由谁做 | 适合的产品 | 主要优势 | 主要代价 |
|---|---|---|---|---|
| STM32G0 + UCPD | MCU 固件 | 65W 级双口充电器、成本/固件可控 | 集成 MCU + UCPD、工具链成熟、供货稳 | EPR/PPS/双口资源按型号核实；需自建协议/认证能力 |
| STM32G4 + UCPD | MCU 固件 + 数字电源外设 | 240W EPR、PPS/AVS 精细调压 | M4F + 高分辨率定时器/ADC/运放 | 成本/功耗/软件复杂度高；48V 安全需系统设计 |
| TI TPS25750 | 独立控制器 + 配置工具 | 快速上市、集成度优先 | 集成度高、配置式开发、BOM 小 | 可定制性/固件开放度有限；Linux 路径需核实 |
| Infineon CCG 系列 | 独立控制器/固件 | 充电器、主机、扩展坞多场景 | 型号覆盖广、生态/工具成熟 | 系列跨度大，必须按具体型号核实 EPR/端口/固件 |
| FUSB302 + Linux TCPM | Linux 内核 TCPM | SoC/笔记本/主机 Type-C | 上游路径、可观察、复用内核策略 | 依赖内核/DT/ACPI/PHY；不适合无 Linux 的墙插充电器 |
| FUSB302 + MCU 自研栈 | MCU 自研 TCPM/策略 | 有协议积累的定制产品 | PHY 灵活、完全可控 | 协议一致性/认证/维护成本最高 |
| 国产协议芯片（占位） | 芯片固件/配置 | 消费类快充、成本敏感 | 集成/成本潜力 | 型号差异极大，EPR/PPS/Linux/供货需逐项核实 |

### 2. 65W 双口 vs 240W EPR vs Linux 主机

| 约束 | 65W 双口 | 240W EPR | Linux 主机/笔记本 |
|---|---|---|---|
| 第一优先 | 固件可控、成本、双口资源、供货 | EPR/AVS、48V 安全、PPS 精度 | Linux 上游、TCPM/UCSI、mux/altmode |
| 典型候选 | STM32G0/G4、CCG、国产 | STM32G4、明确支持 EPR 的 CCG/独立控制器 | FUSB302 + TCPM、UCSI 平台 |
| 必须验证 | 双口重协商顺序、OTP、PPS、兼容矩阵 | Enter_EPR/KeepAlive、e-marker、48V 隔离/放电 | 内核版本、DT/ACPI、typec/power_supply/mux |
| 常见误判 | 只看 MCU 单价，忽略双口 UCPD/TCPC 资源 | 把系列名当 EPR 能力 | 把“有 Linux 驱动”当“上游完整支持” |

## 踩雷集锦

- **用系列名代替具体型号。** STM32G0/G4、CCG3/5/7/8、国产“SC/IP/IW/SW”内部差异很大；EPR、PPS、端口数、封装、固件开放度必须回到具体 SKU/datasheet/errata。
- **把教学评分当厂商排名。** 1–5 分是主观先验，线性加权只是把假设显式化；换权重排序就变，不能写成“某芯片性能第一”。
- **把 FUSB302 当完整 PD 方案。** FUSB302 是 CC/BMC PHY；Linux 上还需要 TCPM + tcpc_dev 驱动，MCU 上要自己实现 TCPM/策略、定时器和认证。
- **把“有 Linux 支持”当“Linux 上游完整支持”。** 要查内核版本、驱动（`tcpm/tcpci/fusb302/ucsi`）、DT/ACPI binding、mux/altmode、`power_supply`/thermal 和 ABI，不只看一句宣传。
- **认为 EPR 只是 PD 版本号。** 240W EPR 还涉及 48V 功率级、耐压/隔离、e-marker、Enter_EPR/KeepAlive、OVP/OCP/OTP、放电和认证；`epr` 分数高不代表系统安全已解决。
- **把“国产协议芯片”当一个统一方案。** 这是占位类别，不同型号的 PD 版本、PPS/AVS/EPR、固件开放度、Linux 支持和供货差异极大；不能凭类别做采购结论。
- **把 Turnkey 等于“零固件工作”。** 配置工具仍要处理 PDO 表、双口策略、热折返、保护、同兼容性、OTA/安全和认证；可定制性受限时要有二供/回退方案。
- **只看 BOM 评分，不看系统总成本。** 外部 MOSFET、隔离/驱动、采样、散热、认证、测试工装、二供和停产风险都可能吃掉单价优势。
- **忽略 48V 与热测试。** 高功率密度下，sample 点不亮、满载温升、热插拔尖峰和 EMC 往往比“协议能握手”更早暴露问题（`guided`）。
- **引用没有出处的寄存器/价格/参数。** 本章只给评分框架和公开资料概括；具体数值必须来自官方 datasheet、SDK、报价或实测，不能编造（`guided`）。

## 进阶：再往深一层

- **权重敏感性与断点**：对每个候选方案做一维扫描，找出“哪个维度变化会改变排名”；例如 EPR 权重从 0.15 升到 0.30 时 G4 与 G0 的交叉点。比单点总分更能暴露选型风险。
- **总拥有成本（TCO）**：芯片单价 + 外围 BOM + 认证/测试 + 研发工时 + 固件维护 + 产线校准 + 二供切换 + 召回风险；Turnkey 与自研的 TCO 往往在量产第二年才见分晓。
- **架构拆分**：MCU + 外挂 TCPC、MCU + 集成 UCPD、独立 PD 控制器 + DC-DC、PHY + Linux TCPM；双口产品还要看功率级通道、mux、UCPD 实例、I2C/中断资源和热耦合。
- **Linux 上游策略**：上游优先（可维护、可升级）还是 vendor kernel（上市快、补丁多）？要估算内核升级成本、ABI 兼容、DT/ACPI 支持和社区评审周期。
- **固件安全与升级**：安全启动、签名 OTA、回滚、防降级、密钥管理、产线烧录；PD 充电器连接高压和大功率，固件故障的后果不只是“不能充电”。
- **认证与测试前置**：把 USB-IF PD/Type-C、EMC、安规、温升、热插拔、短路/过流/过压/OTP 和兼容矩阵放进选型证据表；参考设计“能跑”不等于产品“能过”。
- **供应链工程**：二供 pin-to-pin 或方案级替代、PCN/PDN 监控、MOQ/交期、生命周期、授权代理和技术支持；消费类产品尤其要防单一型号停产。

## 动手练习

1. 跑 `33_vendor_sdk.py`，手算 STM32G4 的 4.20 和 STM32G0 的 4.05，验证脚本公式与表格一致。
2. 把通用权重里的 `epr` 从 0.15 提到 0.30，把 `supply` 从 0.15 降到 0.00（其余按比例归一化或重设总和为 1），重算 Top 3；解释为什么 G4/CCG 的相对位置变化。
3. 用“进一步用法”的自定义权重跑一遍，再改成 Linux 主机权重，观察 FUSB302 + Linux TCPM 如何从第三升到第一。
4. 选一个候选平台（如 STM32G0 或 TPS25750），按 8 维证据表逐项查官方 datasheet/SDK/上游源码；每一项写“来源、日期、具体型号、是否已核实”（`guided`）。
5. 为 65W 双口产品列出双口资源清单：UCPD/TCPC 实例、功率级通道、mux、电流采样、NTC、I2C 地址和中断；说明为什么只看 MCU 单价不够。
6. 为 240W EPR 产品列出 48V 安全清单：VBUS 耐压、隔离/驱动、OVP/OCP/OTP、放电、e-marker、Enter_EPR/KeepAlive 测试项（`guided`）。
7. 对比两个候选方案的 TCO：芯片/外围 BOM、SDK 许可、认证、测试工装、固件维护、二供；写出一页选型备忘录，明确“推荐/不推荐/待验证”。

## 本章重点整理

- 8 维教学权重：`epr 0.15 / pps 0.15 / drp 0.10 / fw 0.15 / linux 0.10 / bom 0.10 / tools 0.10 / supply 0.15`；总分是归一化线性加权，不是实测排名。
- 通用综合前三：**STM32G4 4.20、STM32G0 4.05、Infineon CCG 3.75**；TPS25750 3.55、FUSB302+Linux TCPM 3.45、国产占位 3.35、FUSB302+MCU 3.25。
- 场景第一：65W 双口 **STM32G0 4.45**；240W EPR **STM32G4 4.35**；Linux 主机 **FUSB302+Linux TCPM 3.95**；Turnkey **TI TPS25750 4.34**。
- 方案差异是“策略由谁做”：STM32 用 MCU 固件，TPS25750/CCG 用独立控制器/配置，FUSB302+Linux 用内核 TCPM，FUSB302+MCU 自研 TCPM。
- 选型前必须核实具体子型号/固件：PD 版本与 EPR/AVS、角色/双口、PPS 精度、48V 安全、固件许可、Linux 上游/DT/ACPI、供货、认证；不要编造寄存器/价格/参数。
- Turnkey 降的是开发时间，不是验证责任；Linux 支持要看完整栈，不是只看“有驱动”。
- 评分是教学决策框架，最终必须用样片、协议分析仪、电子负载、温箱、EMC/安规与真实兼容矩阵替换假设（`guided`）。

## 自我检核

- [ ] 能默写 8 个维度及其通用权重，并解释总分公式。
- [ ] 能复算 STM32G4 4.20、STM32G0 4.05、CCG 3.75，并说明它们不是厂商基准。
- [ ] 能解释四个场景为什么分别由 G0、G4、FUSB302+TCPM、TPS25750 领先，以及权重如何改变结果。
- [ ] 能区分 MCU+UCPD、独立控制器、PHY+Linux TCPM、PHY+MCU 自研四类架构的策略归属。
- [ ] 能指出 FUSB302 不是完整 PD 方案，并说明 Linux TCPM 路径还需要哪些内核组件。
- [ ] 能为 65W 双口、240W EPR、Linux 主机分别列出第一约束和必测项。
- [ ] 能写出 8 维证据表，并为“不编造寄存器/价格/参数”给出具体做法。
- [ ] 能解释 Turnkey、下游 SDK 许可、二供和 TCO 对选型的长期影响。

## 延伸阅读

- **ST 官方产品页 — STM32G0 系列**：<https://www.st.com/en/microcontrollers-microprocessors/stm32g0-series.html>。按具体型号查看 UCPD 实例、PD 库、定时器/ADC 与参考设计。
- **ST 官方产品页 — STM32G4 系列**：<https://www.st.com/en/microcontrollers-microprocessors/stm32g4-series.html>。重点看高分辨率定时器、ADC/运放、UCPD 与数字电源参考设计。
- **TI 官方产品页 — TPS25750**：<https://www.ti.com/product/TPS25750>。查看 datasheet、配置工具、参考设计与 PD 版本/角色能力，按子型号核实。
- **Infineon EZ-PD CCG 官方产品页**：<https://www.infineon.com/cms/en/product/universal-serial-bus/usb-type-c-and-power-delivery/ez-pd-usb-c-controllers/>。按具体 CCG 型号查看 PD 版本、端口数、固件与参考设计。
- **onsemi FUSB302B 官方产品页**：<https://www.onsemi.com/products/interfaces/usb-type-c/fusb302b>。重点看 CC/BMC PHY 能力与 datasheet；结合 Linux `fusb302`/TCPM 源码评估主机路径。
- **Linux kernel documentation — USB Type-C connector class**：<https://docs.kernel.org/driver-api/usb/typec.html>。评估 FUSB302/TCPM/UCSI 方案的 Linux 栈边界。
- **Linux kernel source — `drivers/usb/typec/`**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/drivers/usb/typec>。对照 `tcpm`、`ucsi`、`fusb302`、`mux` 与 `altmodes` 的上游状态。
- **Chromium EC USB PD 源码**：<https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/>。对照开源 PD 策略/定时器实现，评估自研 TCPM 的工作量。
- **USB-IF USB Power Delivery Specification**：<https://www.usb.org/document-library/usb-power-delivery-specification-revision-31>。核对 PD3.1 EPR/AVS、Enter_EPR/KeepAlive 与合规测试要求。
- **Linux kernel documentation — Power Supply Class**：<https://docs.kernel.org/power/power_supply_class.html>。把充电器/fuel gauge 方案放回 Linux 电源管理栈评估。

选型框架解决“用什么方案”；下一章把这些约束放进 65W 双口系统评审和面试场景，练习在有限信息下做架构决策、拆状态机与设计测试矩阵。

→ [Ch 34 系统设计与面试：65W 双口方案评审、状态机、测试矩阵与量产](./34-system-design-interview.md)
