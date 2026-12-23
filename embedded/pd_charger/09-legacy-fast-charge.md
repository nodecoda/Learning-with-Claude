# Ch 09 — 传统快充与多协议共存：BC1.2 / QC / AFC / SCP / UFCS

> **目标**：理解 USB-C PD 之外的传统快充如何占用 D+/D-，掌握 BC1.2（SDP/CDP/DCP）、QC2 的 D+/D- 电压编码、协议优先级与回退策略，并能逐段解释 `09_legacy_fast_charge.py` 的全部真实输出；对公开资料有限的 UFCS 保持“先实测、再声明”的工程边界。

> **环境**：Python 3.14.4（`.scratch/radar-env/bin/python`），Linux x86_64。本章脚本是纯协议/决策仿真，不连接真实充电器；真实 D+/D- 波形、QC/AFC/SCP/UFCS 握手和认证属于 `guided`，需要协议分析仪、示波器与真实设备。

## 为什么需要这个？

Ch 03–08 一直在讲 USB PD：CC 线上的 Rp/Rd、BMC、`Source_Capabilities`、`Request`、`Accept`、`PS_RDY`。但真实产品插上的设备不一定只认 PD：

- 老手机、配件、车载充电器可能只支持 BC1.2 或 QC2/QC3；PD 谈不成时，充电器不能直接停在 5V/0A 不管。
- 同一块 D+/D- 既可能走 USB 2.0 数据，也可能被 QC/AFC/SCP 用来做电压握手；如果 PD 成功后还继续拉 D+/D-，可能把 USB 数据或其他协议弄坏。
- 充电器要声明“兼容多协议”，就必须能解释：先试谁、失败后试谁、超时多久、什么时候回到 5V、怎么避免两个协议同时占用 D+/D-。
- UFCS（融合快充）等国内标准公开资料有限，不能靠猜寄存器或抄网上表格做产品；必须拿到官方规范/测试套件，再用真实设备实测。

所以本章的重点不是背一堆私有协议命令，而是建立**多协议共存的边界感**：PD 走 CC，传统快充走 D+/D-，两者通过电源策略和硬件隔离协同。下面的脚本只建模公开的 BC1.2 电流、QC2 的 D+/D- 电压表和协议优先级，不编造私有协议细节。

## 先建立直觉

把一个 USB-C 母座想成三条互相牵制的通道：

```text
USB-C 母座
├── CC1 / CC2 ── USB PD（BMC 编码、Source_Capabilities/Request/Accept/PS_RDY）
│                 └─ 线缆 e-marker、VCONN、EPR 也走这里
├── D+ / D-   ── BC1.2 / QC2 / QC3 / AFC / SCP / 私有快充
│                 └─ 也可能承载 USB 2.0 数据，不能随便占用
└── VBUS      ── 默认 vSafe5V；PD 或传统快充协商后再升压/调流
                  └─ 无论协议怎么谈，最终都受线缆、开关、采样和散热约束
```

关键直觉：

1. **PD 和传统快充不是一条线上的事**：PD 用 CC 做 BMC 通信，BC1.2/QC 用 D+/D- 做电压/电流握手。PD 成功时，D+/D- 应该保持“不被快充协议驱动”的状态，避免干扰 USB 数据。
2. **协议优先级是工程策略，不是自然规律**：本课采用 `PD → QC → AFC/SCP → BC1.2/5V`。真实产品可以按设备库、成本、认证要求调整顺序，但必须保证：一次只跑一个协议、失败有超时、最终能回到 5V 安全态。
3. **“协议支持”不等于“功率能力”**：即使协议谈成了 20V/5A，没有 5A e-marker 线缆、VBUS 开关或散热余量，也只能降额；协议层不能替代功率级和保护。
4. **资料有限的标准要留证据**：UFCS/AFC/SCP 的具体握手段位、时序和兼容性，必须以官方规范、厂商文档和实测记录为准；本脚本不模拟它们。

| 信号 | 主要用途 | 常见协议 | 典型风险 |
|---|---|---|---|
| CC1/CC2 | 连接检测、角色、PD 通信 | USB PD、Type-C | CC 短路/氧化、e-marker 缺失、Rp/Rd 配置错 |
| D+/D- | USB 2.0 数据、传统快充握手 | BC1.2、QC、AFC、SCP | 与 USB 数据冲突、两个协议同时驱动、D+/D- 停在高电平 |
| VBUS | 供电 | 所有协议 | 过压/过流、线缆压降、热、插拔瞬态 |

## BC1.2：SDP / CDP / DCP

BC1.2（USB Battery Charging 1.2）是 USB-IF 定义的充电端口规范，解决“设备怎么知道这个口能给我多大电流”的问题。三个端口类型：

| 端口类型 | 全称 | 最大电流（本脚本/规范） | D+/D- 特征 | 能否同时传数据 |
|---|---|---|---|---|
| SDP | Standard Downstream Port | 900mA（USB 3.x；USB 2.0 为 500mA） | 普通主机端口 | 能 |
| CDP | Charging Downstream Port | 1500mA | 支持充电检测，同时保留 USB 数据 | 能 |
| DCP | Dedicated Charging Port | 1500mA | D+ 与 D- 短接（典型 <200Ω） | 不能 |

真实 BC1.2 检测不是“看一眼 D+ 有没有短接”这么简单：设备会通过 D+/D- 上的 primary/secondary detection 区分 SDP、CDP、DCP，并可能先做 DCD（Data Contact Detect）确认数据线接触。具体电流源、阈值和时序以 BC1.2 规范为准。本课脚本只做教学简化（文件：`embedded/pd_charger/code/09_legacy_fast_charge.py`）：

```python
BC12_PORTS = {
    "SDP": 900,   # Standard Downstream Port；USB 2.0 为 500mA，USB 3.x 可 900mA
    "CDP": 1500,  # Charging Downstream Port（可同时传数据）
    "DCP": 1500,  # Dedicated Charging Port（D+ 与 D- 短接，不传数据）
}

# ...（此处省略 QC2_TABLE，见下一节）

@dataclass
class PortProbe:
    d_plus_v: float
    d_minus_v: float
    d_short: bool = False

    def bc12(self) -> str:
        if self.d_short:
            return "DCP"
        # 简化：有数据线活动/分压视为 SDP 或 CDP；这里只区分 DCP vs 非 DCP
        return "SDP"
```

读法：

- `BC12_PORTS` 表里同时列了 SDP/CDP/DCP，但 `PortProbe.bc12()` **只区分 DCP 和非 DCP**；非 DCP 一律返回 `SDP`，没有建模 CDP 的 primary/secondary detection。写兼容性代码时不能把这段当成完整 BC1.2 检测器。
- `d_short=True` 代表 D+/D- 短接，是对 DCP 的简化建模；真实硬件还要考虑短接电阻、线缆压降、ESD 和检测电流。
- SDP 的 900mA 是 USB 3.x 语境；USB 2.0 SDP 只有 500mA。把 900mA 当成所有 SDP 的电流上限，会在老主机口上出问题。

## QC2：D+/D- 电压表

QC2（Quick Charge 2.0）用 D+/D- 上的固定电压组合向充电器请求档位。公开资料中常见的 QC2 电压表如下（本脚本采用同一张表）：

| 请求电压 | D+ | D- | 说明 |
|---|---|---|---|
| 5V | 0.6V | 0.6V | 默认/5V |
| 9V | 0.6V | 2.0V | 常见 9V 档 |
| 12V | 0.6V | 2.7V | 常见 12V 档 |
| 20V | 0.6V | 3.3V | 20V 档；不是所有 QC2 适配器都支持 |

文件：`embedded/pd_charger/code/09_legacy_fast_charge.py`。

```python
QC2_TABLE = {
    5: (0.6, 0.6),
    9: (0.6, 2.0),
    12: (0.6, 2.7),
    20: (0.6, 3.3),
}

# ...（此处省略 PortProbe，见上一节）

def qc2_voltage(d_plus_v: float, d_minus_v: float) -> int | None:
    for mv, (dp, dm) in QC2_TABLE.items():
        if abs(d_plus_v - dp) < 0.15 and abs(d_minus_v - dm) < 0.15:
            return mv
    return None
```

读法：

- D+ 基本保持在 0.6V，D- 用 0.6/2.0/2.7/3.3V 四个台阶编码 5/9/12/20V；脚本用 `±0.15V` 容差匹配。
- 真实适配器的 D+/D- 电压会有容差、负载影响和厂商差异；表中是“典型/示意”值，不能当成所有 QC2 充电器的保证值。
- QC3 不是这张固定表：公开资料中 QC3 常用 D+/D- 脉冲/步进做连续调压（常见 200mV 步进），本脚本**没有建模 QC3**；代码里即使 `common` 含 `QC3`，只要 D+/D- 匹配 QC2 表，也会返回 `protocol: "QC2"`。这是教学简化，不要据此实现 QC3。
- QC4/QC4+ 转向 USB PD/PPS 体系，不在本章 D+/D- 表里。看到“支持 QC”时，先确认是 QC2、QC3 还是 QC4/PD，再决定软件路径。

## 协议优先级：PD → QC → AFC/SCP → BC1.2/5V

脚本的核心决策函数如下（完整文件在 `embedded/pd_charger/code/09_legacy_fast_charge.py`）：

```python
def choose_protocol(pd_ok: bool, device_legacy: tuple[str, ...],
                    charger_legacy: tuple[str, ...], probe: PortProbe) -> dict:
    """充电器的协议优先级（教学策略）：PD -> QC -> AFC/SCP -> BC1.2/5V。"""
    if pd_ok:
        return {"protocol": "PD", "reason": "PD negotiated is preferred; keep D+/D- untouched"}
    common = [p for p in device_legacy if p in charger_legacy]
    if "QC2" in common or "QC3" in common:
        v = qc2_voltage(probe.d_plus_v, probe.d_minus_v)
        if v is not None:
            return {"protocol": "QC2", "voltage_v": v, "reason": "D+/D- QC signature matched"}
    if common:
        return {"protocol": common[0], "reason": "legacy protocol intersection"}
    return {"protocol": "BC1.2", "port": probe.bc12(),
            "current_ma": BC12_PORTS[probe.bc12()], "reason": "fallback 5V"}
```

顺序读法：

1. **PD 成功**：直接返回 `PD`，并明确要求“keep D+/D- untouched”。即使 `probe` 看起来像 QC 9V（0.6/2.0），PD 也优先。
2. **PD 失败 + QC 签名**：先求 `common`（设备支持和充电器支持的协议交集）；如果交集里有 `QC2`/`QC3`，再看 D+/D- 是否符合 `QC2_TABLE`。匹配则返回 `QC2` 和对应电压。
3. **PD 失败 + 其他传统协议交集**：只要 `common` 非空（例如 `SCP`、`AFC`，或 QC 签名未匹配时的 `QC3`），就返回 `common[0]`。注意这是“按交集选协议”的占位逻辑：如果 `common` 里只有 `QC3` 但 D+/D- 不是有效 QC2 签名，本脚本仍会返回 `QC3`；真实固件应把它当作“需继续验证/回退”，不能仅凭交集就宣布成功。另外，`common` 的顺序由输入元组决定，真实产品应显式定义排序。
4. **交集为空**：回退 `BC1.2`，用 `PortProbe.bc12()` 得到端口类型，再查 `BC12_PORTS` 得到电流上限（5V 安全回退）。

为什么要这个顺序？

- PD 走 CC，和 D+/D- 数据/传统协议冲突最小，能力也最完整（PPS/AVS/EPR），所以先试 PD。
- PD 谈不成时，QC 的 D+/D- 签名最容易从 ADC/比较器上识别；再往后是 AFC/SCP 等厂商私有协议（需要更多设备知识和实测）。
- 最后回到 BC1.2/5V：这是最保守、兼容性最好的兜底，保证“至少能充”，而不是卡在某个私有握手。

但请记住：**这是教学策略，不是 USB-IF 强制顺序**。真实充电器可能因为 MCU 资源、认证要求、设备灰名单或硬件复用而调整顺序；无论怎么排，下面几条是硬边界：

- 一次只让一个协议占用 D+/D-；切换前先恢复/隔离 D+/D-。
- PD 成功后不要把 D+/D- 拉去跑 QC，避免破坏 USB 2.0 数据或其他协议。
- 任何私有握手失败都要有超时和重试上限，最终回到 5V 安全态。
- 协议选择结果要能写成日志/事件，方便和协议分析仪、示波器波形对照。

## 传统快充回退

把上面的优先级落到一个可实现的回退流程：

```text
上电/插入
  │
  ├─ VBUS = vSafe5V，CC 检测连接
  │
  ├─ 尝试 USB PD（CC）
  │     ├─ 成功 ──▶ 保持 PD 合同；D+/D- 不驱动（或恢复 USB idle）
  │     └─ 失败/超时 ──▶ 清理 PD 状态，隔离/释放 D+/D-
  │
  ├─ 传统快充探测（D+/D-）
  │     ├─ QC 签名匹配 ──▶ QC2/QC3（按实际能力）
  │     ├─ 设备/充电器交集含 AFC/SCP ──▶ 对应私有流程（需规范/实测）
  │     └─ 无匹配 ──▶ BC1.2（DCP/CDP/SDP）或 5V 默认
  │
  └─ 任何异常：超时、过流、过压、过温、拔出
        └─▶ 回到 vSafe5V，清空协议状态，等待下一次插入
```

实现时至少要考虑：

- **超时**：PD 侧有 `tSenderResponse`、`tSinkWaitCap` 等定时器（`pd_core.py` 的教学取值是 27ms/575ms，见 Ch 05）；传统协议的超时因协议而异，必须以规范和实测为准，不能无限等。
- **D+/D- 隔离**：用模拟开关/MOSFET/串联电阻把 D+/D- 从 MCU 的 QC 驱动电路切回 USB 数据或高阻态；切换时先确认对方不在驱动，避免两边对打。
- **状态清理**：拔出、Hard Reset、过流/过温后，清空协议状态、Message ID、定时器和“已选协议”标志；重新插入要重新探测。
- **5V 安全态**：任何不确定情况都回到 vSafe5V，并限制电流；不要为了“兼容”把 VBUS 留在 9V/12V/20V。
- **数据共存**：如果产品要同时支持 USB 2.0 数据，PD 成功时 D+/D- 必须留给数据；传统快充和 USB 2.0 高速数据通常不能同时占用同一对线，需要产品定义清楚“充电优先还是数据优先”。
- **硬件保护**：D+/D- 的 ESD/TVS、串联电阻、限流；VBUS 的 OVP/OCP/SCP/OTP 不能因为协议层“谈成了”就绕过。

## UFCS：公开资料有限，必须实测

UFCS（Universal Fast Charging Specification，融合快充）是面向 USB-C 的国内快充标准/产业方向。和 USB PD、BC1.2 不同，UFCS 的完整协议细节、测试规范、授权与版本差异在公开渠道并不充分，且不同厂商实现可能存在差异。因此本章明确：

- **本脚本不模拟 UFCS**，也不提供任何 UFCS 电压/电流档位或寄存器序列；脚本只在风险清单里提醒“公开资料有限，以实际兼容测试为准”。
- 不要把“某台手机支持 UFCS”当成“我的充电器支持 UFCS”。需要拿到官方规范/测试套件和厂商 SDK，确认版本、PDO/档位、线缆、温升、时序和异常处理。
- 实测至少记录：设备型号/固件、充电器版本、线缆、协议分析仪/示波器波形、VBUS/电流、温度、握手时间、失败回退行为。
- 对外声明要基于可复现的测试矩阵；没有测试证据时，产品应回退到 PD/BC1.2/5V，而不是猜测私有握手。

同样的态度也适用于 AFC、SCP 等厂商协议：本课只讲“如何纳入优先级、如何隔离、如何回退”，不编造它们的私有命令。

## 运行 09 脚本：完整真实输出

运行命令（在仓库根目录执行）：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/09_legacy_fast_charge.py
```

实测输出（2026-12-23，Linux x86_64）：

```text
== BC1.2 端口能力 ==
SDP: 900mA
CDP: 1500mA
DCP: 1500mA

== QC2 D+/D- 电压档位 ==
request  5V -> D+=0.6V D-=0.6V -> decode=5V
request  9V -> D+=0.6V D-=2.0V -> decode=9V
request 12V -> D+=0.6V D-=2.7V -> decode=12V
request 20V -> D+=0.6V D-=3.3V -> decode=20V

== 协议优先级决策 ==
PD 成功                -> {'protocol': 'PD', 'reason': 'PD negotiated is preferred; keep D+/D- untouched'}
PD 失败 + QC 签名        -> {'protocol': 'QC2', 'voltage_v': 9, 'reason': 'D+/D- QC signature matched'}
PD 失败 + 无匹配          -> {'protocol': 'BC1.2', 'port': 'DCP', 'current_ma': 1500, 'reason': 'fallback 5V'}
PD 失败 + SCP 交集       -> {'protocol': 'SCP', 'reason': 'legacy protocol intersection'}

== 兼容性风险清单（面试常问） ==
- PD 协商成功时不要继续拉 D+/D-（会破坏 USB 数据或其他协议）
- PPS 设备可能只接受特定电压/电流范围，需要 quirk/灰名单
- 线缆 e-marker 缺失时 5A/EPR 必须降级，不能只看 PDO
- 传统快充与 PD 切换要有超时和回退，避免两个协议同时占用 D+/D-
- UFCS 等国产融合快充公开资料有限，以实际兼容测试为准
```

这段输出共 23 行：4 个段标题、16 行数据和 3 个空行。下面按 4 段逐条解释全部数据：

1. **BC1.2 端口能力（3 行）**：`SDP: 900mA`、`CDP: 1500mA`、`DCP: 1500mA` 直接来自 `BC12_PORTS`。它告诉下游“这个口最多能给多少电流”；SDP 的 900mA 是 USB 3.x 口径（USB 2.0 为 500mA），CDP/DCP 都是 1500mA，区别在是否保留数据。
2. **QC2 D+/D- 电压档位（4 行）**：每一行把 `QC2_TABLE` 的 `(D+, D-)` 送进 `qc2_voltage()`，再打印 `decode=`。四行分别是 5V→(0.6,0.6)、9V→(0.6,2.0)、12V→(0.6,2.7)、20V→(0.6,3.3)，全部命中 ±0.15V 容差。
3. **协议优先级决策（4 行）**：
   - `PD 成功`：即使探针是 QC 9V 的 0.6/2.0，`pd_ok=True` 仍返回 `PD`，理由是保持 D+/D- 不动。
   - `PD 失败 + QC 签名`：设备/充电器交集含 QC3，探针 0.6/2.0 匹配 9V，返回 `QC2` 和 `voltage_v: 9`。
   - `PD 失败 + 无匹配`：设备只有 SCP、充电器只有 QC3/AFC，交集为空；探针 `d_short=True` 被识别为 `DCP`，回退 `BC1.2` 1500mA（5V）。
   - `PD 失败 + SCP 交集`：设备 SCP/QC3、充电器 SCP/AFC，交集是 `SCP`；探针 0.2/0.2 不是 QC 签名，返回 `SCP`（占位，不含私有电压细节）。
4. **兼容性风险清单（5 行）**：
   - PD 成功后继续拉 D+/D-：可能破坏 USB 数据或其他协议，必须保持 D+/D- 空闲/数据态。
   - PPS 设备只接受特定电压/电流范围：需要 quirk/灰名单，不能只看“支持 PPS”。
   - 线缆 e-marker 缺失时 5A/EPR 必须降级：协议 PDO 不能绕过线缆能力。
   - 传统快充与 PD 切换要有超时和回退：避免两个协议同时占用 D+/D-。
   - UFCS 公开资料有限：以实际兼容测试为准，不能编造握手。

> 说明：以上输出全部来自本机脚本运行；脚本不产生示波器波形，也不验证真实设备的协议时序。真实 BC1.2/QC/AFC/SCP/UFCS 行为属于 `guided` 实测范围。

## 对比表

| 标准/协议 | 物理通道 | 典型能力 | 数据共存 | 公开资料/获取 | 固件/兼容重点 | 本课覆盖 |
|---|---|---|---|---|---|---|
| USB PD | CC1/CC2（BMC） | 5–20V SPR、PPS/AVS；EPR 可到 48V/240W | 好，CC 与 D+/D- 分离 | USB-IF 规范与合规测试 | 状态机、定时器、PDO/RDO、e-marker、EPR | Ch 03–08、30 |
| QC2 | D+/D- 固定电压 | 5/9/12/20V（D+ 0.6V；D- 0.6/2.0/2.7/3.3V） | D+/D- 被占用，需切换/隔离 | Qualcomm 页面 + 厂商文档，完整细节有限 | D+/D- ADC/比较器、时序、回退 | 本章 |
| QC3 | D+/D- 脉冲/步进 | 常见 200mV 步进连续调压（以厂商文档/实测为准） | 同 QC2，需隔离 | 厂商文档为主，公开细节有限 | 脉冲控制、时序、与 QC2 区分 | 本章只提边界，未建模 |
| AFC | D+/D- 私有握手 | 档位以三星设备/充电器为准 | D+/D- 被占用 | 厂商/第三方资料有限 | 设备识别、超时、回退 | 本章只提优先级 |
| SCP | D+/D- / 私有握手 | 档位与电流以华为规范/实测为准 | D+/D- 被占用 | 公开资料有限 | 私有握手、热/电流限制、回退 | 本章只提优先级 |
| BC1.2 | D+/D- 检测 | 5V；SDP 0.9A（USB 3.x；USB 2.0 0.5A）、CDP/DCP 1.5A | SDP/CDP 可传数据；DCP 不可 | USB-IF BC1.2 规范 | 端口检测、电流限制、DCP/CDP 区分 | 本章 |
| UFCS | USB-C（具体以规范为准） | 公开资料有限，必须实测 | 以规范和产品定义为准 | 官方规范/测试套件/厂商 SDK | 版本、档位、时序、兼容矩阵、回退 | 本章仅风险提示 |

## 踩雷集锦

1. **PD 成功还去拉 D+/D-**：以为“多试几个协议更稳”，结果把 USB 2.0 数据或其他协议打断。PD 成功后的正确动作是保持 D+/D- 空闲/数据态，不要叠加 QC 握手。
2. **把 `PortProbe.bc12()` 当成完整 BC1.2 检测**：脚本只分 DCP/非 DCP，CDP 没建模；真实产品要做 primary/secondary detection，并处理 DCD、线缆压降和误判。
3. **把 QC2 表当所有 QC 的通用表**：QC2 是固定 D+/D- 电压，QC3 常见为 200mV 步进，QC4 走 PD/PPS；混用会导致握手失败或误判档位。
4. **忽略线缆/开关/散热**：协议谈成 20V/5A 或 48V/5A，不代表线缆（e-marker 3A/5A/EPR）、VBUS 开关、采样电阻和散热允许；必须降额或保护。
5. **没有超时、回退和状态清理**：D+/D- 停在 3.3V、协议状态机卡死、拔出后没清 Message ID/合同；下一次插入就会行为异常。任何路径都要能回到 5V 安全态。
6. **用一台设备/一次测试宣称支持 UFCS/AFC/SCP**：协议版本、线缆、固件、温度、电池 SOC 都会影响结果；没有可复现矩阵和测试报告，不要对外声明兼容。

## 进阶：再往深一层

- **把检测做成状态机**：`IDLE → CC_DETECT → PD_TRY → PD_ACTIVE / LEGACY_PROBE → QC/AFC/SCP → BC1.2 → 5V_SAFE`，每个状态有超时、重试上限和进入/退出日志。
- **D+/D- 隔离与采样**：设计模拟开关/MOSFET、串联电阻、ESD/TVS 和 ADC 分压；考虑 MCU 引脚耐压、漏电、切换瞬间的毛刺，以及 D+/D- 作为 USB 数据线时的容性负载。
- **用波形验证**：用示波器/协议分析仪观察 D+/D- 从 5V 请求到 9V/12V/20V 的电压台阶、QC3 的脉冲、PD 的 CC 波形；对比脚本里的 `QC2_TABLE` 和实际设备。
- **Linux/开源固件对照**：读 Linux `power_supply` 和 Chromium EC 的 charger/PD 代码，看真实系统如何抽象“充电器类型、在线状态、电流上限、协议优先级”。
- **建立兼容矩阵**：按“设备 × 充电器 × 线缆 × 温度/电量”记录协议、VBUS、电流、握手时间、失败原因和回退结果；这比“支持 10 种快充”的口号更有说服力。
- **UFCS 合规路径**：拿到官方规范和测试套件后，先做一致性测试，再做真实设备矩阵；任何私有细节都以文档和实测为准。

## 动手练习

1. 运行 `09_legacy_fast_charge.py`，把输出里的 16 行数据逐行对应到脚本中的 `BC12_PORTS`、`QC2_TABLE`、`choose_protocol` 的四个分支和风险清单。
2. 在**副本**里给 `cases` 增加：QC 12V（0.6/2.7）、QC 20V（0.6/3.3）、超容差（0.8/2.0）、无交集（设备 QC3、充电器 AFC）；先手算结果，再运行验证。
3. 在副本里把 `BC12_PORTS["SDP"]` 改成 500，解释 USB 2.0 与 USB 3.x 的差异，以及为什么产品规格书要写清楚口径。
4. 画出“PD + QC2 + BC1.2”充电器的回退状态机，标出每次切换时 D+/D- 的隔离动作、超时和 5V 安全态。
5. 设计一个 5 行的兼容性测试矩阵：至少包含 PD-only、QC-only、BC1.2-only、PD+QC 双模设备、不同线缆（3A/5A/EPR），并写出每行要测的指标。
6. `guided`：用 USB 测试仪/示波器观察已知 QC 充电器的 D+/D-；不要短接引脚，不要用普通万用表探针直接戳带电 USB-C 口，按实验室安全规范操作。

## 本章重点整理

- PD 走 CC，传统快充走 D+/D-；两者共享 VBUS 和功率级，但协议通道不同，不能同时驱动 D+/D-。
- BC1.2：SDP 900mA（USB 3.x；USB 2.0 500mA）、CDP 1500mA、DCP 1500mA；DCP 的 D+/D- 短接，CDP 可同时传数据。脚本只简化区分 DCP/非 DCP。
- QC2：D+ 0.6V，D- 0.6/2.0/2.7/3.3V 对应 5/9/12/20V；脚本容差 ±0.15V。QC3/QC4 不能用这张表硬套。
- 教学优先级：PD → QC → AFC/SCP → BC1.2/5V；真实产品可调整，但必须有超时、隔离、回退和 5V 安全态。
- 传统快充回退的核心不是“多试几个协议”，而是“一次只跑一个、失败能清理、最终能安全回到 5V”。
- UFCS 等公开资料有限的标准：不编造握手，拿官方规范/测试套件，用真实设备矩阵和波形说话。

## 自我检核

- [ ] 能解释 SDP/CDP/DCP 的最大电流、D+/D- 特征和是否能传数据
- [ ] 能背出 QC2 的四个 D+/D- 电压组合，并说出脚本容差和“示意表”的边界
- [ ] 能解释 `choose_protocol` 的四个分支，以及 `common[0]` 为什么依赖输入顺序
- [ ] 能画出 PD 失败后的传统快充回退流程，标出超时、D+/D- 隔离和 5V 安全态
- [ ] 能说出为什么 PD 成功后不能继续拉 D+/D-，以及它会怎样破坏 USB 数据
- [ ] 能说明 UFCS 为什么必须实测，以及本脚本为什么没有模拟它
- [ ] 能运行脚本并逐段解释全部 16 行数据输出

## 延伸阅读

- **[USB Battery Charging Specification 1.2](https://www.usb.org/document-library/battery-charging-v12-spec-and-adopters-agreement)** — USB-IF
  - **读哪里**：端口类型（SDP/CDP/DCP）、D+/D- 检测流程、充电电流限制、adopters agreement。
  - **为什么读**：BC1.2 的权威定义；先读端口类型和检测状态图，再对照本章脚本的简化模型。
- **[USB Charger / USB PD](https://www.usb.org/usb-charger-pd)** — USB-IF
  - **读哪里**：USB 充电与 PD 的合规入口、测试与认证信息。
  - **为什么读**：把“协议能跑”变成“能过合规测试”的工程视角；产品声明兼容性前要知道测试项。
- **[Qualcomm Quick Charge](https://www.qualcomm.com/products/features/quick-charge)** — Qualcomm
  - **读哪里**：Quick Charge 技术概览与代际说明。
  - **为什么读**：QC 的官方入口；注意区分营销代际（QC2/3/4）和具体 D+/D- 电气细节，后者仍以厂商文档/实测为准。
- **[Linux power_supply Class Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档
  - **读哪里**：`power_supply` 属性、充电器类型、在线状态、电流/电压上报。
  - **为什么读**：Linux 侧如何把 BC1.2/充电器检测结果暴露给用户空间；与你的内核背景直接相关。
- **[Chromium EC](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/)** — Chromium OS EC
  - **读哪里**：`include/usb_pd.h`、PD/charger 管理相关目录与文档。
  - **为什么读**：真实开源充电器固件的协议层与充电管理实现，适合对照本章的优先级和回退策略。
- **[Linux `drivers/power/supply`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/drivers/power/supply)** — Linux 内核源码
  - **读哪里**：充电器 IC 驱动、`power_supply` 注册、充电类型/电流限制上报。
  - **为什么读**：看真实驱动如何处理“充电器类型未知/BC1.2/PD”和异常回退。

> 下一章从协议转向功率级：把 5V/3A、20V/3.25A 和 48V/5A 的合同翻译成拓扑、损耗与温升预算。

→ [Ch 10 充电器系统拓扑与损耗预算](./10-charger-system-topology.md)
