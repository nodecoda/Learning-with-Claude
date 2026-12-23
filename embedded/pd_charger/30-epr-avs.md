# Ch 30 — EPR 与 AVS

> **目标**：理解 USB PD 3.1 EPR 的 48V/5A=240W 档位、e-marker/EPR 线缆门槛、Enter_EPR 与 KeepAlive 超时降级；分清 PPS 20mV、SPR AVS、EPR AVS 和 AVS RDO 25mV；能解释 240W 的热、线缆、连接器和 48V 前级安全边界。EPR 安全与 48V 前级必须用真实功率级、温箱、电子负载和协议分析仪验证（`guided`）。

> **环境**：Linux x86_64，Python 3.14.4，标准库 + [`code/pd_core.py`](./code/pd_core.py)、[`code/charger_power.py`](./code/charger_power.py)。本章脚本：[`code/30_epr_avs.py`](./code/30_epr_avs.py)。脚本中的消息类型码、AVS 步进、定时器与保护阈值是教学假设；做认证/量产前按 PD 3.1 规范、Linux `include/linux/usb/pd.h` 和器件 datasheet 核对。

## 为什么需要 EPR 与 AVS？

65W/100W 充电器通常停留在 20V、5A 以内的 SPR（Standard Power Range）。要走到 240W，不能只把 20V 提到 48V 而不改别的东西：

1. **电压高了**：48V 已进入 EPR（Extended Power Range）；VBUS 的绝缘、爬电距离、连接器、电容耐压、放电和安规边界全部变化。
2. **电流仍然 5A**：240W = 48V × 5A；线缆、连接器和 e-marker 必须支持 5A 与 EPR，否则只能降回 20V/5A=100W。
3. **合同要心跳**：EPR 运行期间需要 KeepAlive；丢 Ack 或超时不能继续维持 48V，必须退出 EPR 并降级。
4. **调压更细**：PPS 是 20mV/50mA；EPR AVS 的 APDO 范围按 100mV 编码，但 AVS RDO 可以按 25mV/50mA 请求。若把 APDO 粒度、RDO 粒度和 PPS 混为一谈，环路和协议都会错。

现场最常见的事故不是「240W 协议不会发」，而是：用了 3A 线还硬上 48V；KeepAlive 丢了仍保持 48V；只测了协议没测 18W 损耗和 48V 前级；e-marker 只读一个布尔值，没验证线缆 VDO/有源线缆/VCONN；OVP/OCP/OTP 只靠软件，硬件动作慢半拍。这一章把这些边界都摆到台面上。

## 先建立直觉

### 直觉 1：240W 是电压乘电流，不是「把 20V 拉到 12A」

```text
20V × 5A  = 100W  (SPR 上限附近)
28V × 5A  = 140W  (EPR Fixed)
36V × 5A  = 180W  (EPR Fixed)
48V × 5A  = 240W  (EPR Fixed / AVS 上限)
```

USB-C 线缆和连接器的电流上限是 5A（需要 e-marker/相关条件），所以想提高功率主要靠提高电压，而不是无限加电流。48V 也意味着同样的 240W 电流只有 5A，线损比「20V/12A」小；但高压带来的绝缘、放电、连接器间距、器件耐压和安全认证问题更多。

### 直觉 2：EPR 是一条有门槛、有入口、有心跳的路径

```text
SPR attach + 20V/5A 合同
   │  源/受电/线缆都支持 EPR？e-marker 是 5A 且 EPR-capable？
   ├─ 否 -> 拒绝 Enter_EPR，保持/降级到 SPR 20V/5A=100W
   └─ 是 -> Enter_EPR (tEnterEPR=500ms)
              -> EPR 合同 48V/5A=240W
              -> 周期 KeepAlive / Ack (窗口 375ms)
                   ├─ Ack 正常 -> 保持 EPR
                   └─ 丢 Ack/超时 -> 退出 EPR，VBUS 48V -> 20V，重协商 20V/5A=100W
```

脚本把 `Enter_EPR`、`EPR_KeepAlive`、`EPR_KeepAlive_Ack` 抽象成概念消息，输出 `tEnterEPR=500ms`、`window=375ms`。真实消息的 Header/类型码/方向/重试和定时器取值要以 PD 3.1 规范为准；本模型只证明「入口门槛 + 心跳 + 降级」的顺序关系。

### 直觉 3：三种「可调电压」不是一回事

- **PPS**：SPR 下 3.3–21V，RDO 常用 20mV/50mA 调压；手机直充/可编程电源常见。
- **SPR AVS**：SPR 下 9–20V，分 9–15V 和 15–20V 两段电流（本模型 3A/5A）；比 Fixed 细，但仍有 SPR 电压边界。
- **EPR AVS**：EPR 下 15–48V，PDP 240W；APDO 的范围编码按 100mV，RDO 可按 25mV/50mA 请求。
- **Fixed EPR**：28/36/48V 等固定档，配合 5A EPR 线缆，不需要 AVS 的连续调压。

一句话区分：PPS 的 20mV 是 RDO 调压粒度；EPR AVS 的 100mV 是 APDO 范围/档位粒度，真正 RDO 还有 25mV 粒度；SPR AVS 是 9–20V 的两段电流可调档，不是把 EPR AVS 直接用到 9V。

### 直觉 4：48V 的安全边界在物理层，不只是 Python

48V/5A 输出 240W，效率 0.93 时输入约 258.06W、损耗约 18.06W。即使协议完全正确，以下问题仍需实物验证（`guided`）：

- 48V 前级：PFC/AC-DC、母线电容、buck-boost MOSFET/电感/二极管/输出电容的耐压、降额、浪涌和 inrush；
- 连接器与线缆：5A 接触电阻、连接器温升、线缆压降、插拔寿命、e-marker/VCONN、有源线缆；
- 绝缘与安规：爬电距离/电气间隙、绝缘耐压、漏电流、VBUS 放电、故障隔离、外壳/阻燃；
- 保护：硬件 OVP/OCP/SCP/OTP 比软件更快，OVP 锁存和放电必须独立可靠；
- 热：18W 损耗在 48V/5A 下不是小数，Rth、风道、热点、降额曲线和温箱数据都要实测。

## 核心：跑一遍 EPR/AVS 模型

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 python3 embedded/pd_charger/code/30_epr_avs.py
```

2026-12-23 在本机实际运行得到的完整输出：

```text
== 1. 240W Source_Capabilities（标准 240W 档位） ==
PDO#1 0x2601912C Fixed 5000mV/3000mA (15.0W)
PDO#2 0x0002D12C Fixed 9000mV/3000mA (27.0W)
PDO#3 0x0004B12C Fixed 15000mV/3000mA (45.0W)
PDO#4 0x000641F4 Fixed 20000mV/5000mA (100.0W)
PDO#5 0x0008C1F4 Fixed 28000mV/5000mA (140.0W)
PDO#6 0x000B41F4 Fixed 36000mV/5000mA (180.0W)
PDO#7 0x000F01F4 Fixed 48000mV/5000mA (240.0W)
总功率上限 240W，EPR 电压上限 48V

== 2. EPR AVS / SPR AVS / PPS 对比 ==
EPR AVS: EPR AVS 15000-48000mV PDP=240W raw=0xD3C096F0
SPR AVS: 9-15V 3000mA / 15-20V 5000mA raw=0xE004B1F4
PPS/AVS 步进对照：PPS APDO 20mV/50mA；EPR AVS APDO 100mV 范围 + RDO 25mV/50mA；
charger_power.quantize_avs() 采用 100mV 教学简化，RDO 编码用 25mV 对齐 pd_core。
req 9003mV/3010mA: PPS(clamp 21V)=9000/3000 AVS(100mV)=15000/3000 AVS RDO=15000/3000 P=45.00W
req 28003mV/5010mA: PPS(clamp 21V)=21000/3000 AVS(100mV)=28000/5000 AVS RDO=28000/5000 P=140.00W
req 48013mV/5010mA: PPS(clamp 21V)=21000/3000 AVS(100mV)=48000/5000 AVS RDO=48000/5000 P=240.00W
req 52000mV/6000mA: PPS(clamp 21V)=21000/3000 AVS(100mV)=48000/5000 AVS RDO=48000/5000 P=240.00W

== 3. e-marker EPR 门槛（48V/5A 需 5A EPR e-marker 线缆） ==
passive-3a         48V/5A=REJECT ['no e-marker', 'not EPR-capable', 'rated 3000mA < 5A'] 20V/3A=ALLOW
e-marker-5a-spr    48V/5A=REJECT ['not EPR-capable']                     20V/3A=ALLOW
e-marker-5a-epr    48V/5A=ALLOW                                          20V/3A=ALLOW
active-5a-epr      48V/5A=ALLOW                                          20V/3A=ALLOW

== 4. Enter_EPR + KeepAlive 正常流程 ==
  t=   0ms Enter_EPR -> Accept -> PS_RDY (tEnterEPR=500ms)
  t= 500ms CONTRACT EPR 48000mV/5000mA 240W
  t= 875ms EPR_KeepAlive -> EPR_KeepAlive_Ack (window=375ms)
  t=1250ms EPR_KeepAlive -> EPR_KeepAlive_Ack (window=375ms)
  t=1625ms EPR_KeepAlive -> EPR_KeepAlive_Ack (window=375ms)
  48V/5A 功率级：out=240.0W in=258.06W eff=0.93 Tj=97.3C derate=0.925

== 5. KeepAlive 丢失 -> 超时降级 ==
final state=SPR_FALLBACK vbus=20000mV i=5000mA P=100W
  t=   0ms Enter_EPR -> Accept -> PS_RDY (tEnterEPR=500ms)
  t= 500ms CONTRACT EPR 48000mV/5000mA 240W
  t= 875ms EPR_KeepAlive -> EPR_KeepAlive_Ack (window=375ms)
  t=1250ms EPR_KeepAlive sent, no EPR_KeepAlive_Ack
  t=1625ms EPR KeepAlive timeout (no Ack) -> exit EPR
  t=1625ms VBUS 48V -> 20V, renegotiate 20V/5A (100W, degraded)

== 6. 拒绝进入 EPR 的场景（安全降级） ==
no e-marker        enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: cable ['no e-marker', 'not EPR-capable', 'rated 3000mA < 5A'] -> degrade SPR 20V/5A
3A non-EPR cable   enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: cable ['not EPR-capable', 'rated 3000mA < 5A'] -> degrade SPR 20V/5A
sink not EPR       enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: source/sink not EPR capable -> stay SPR 20V/5A
not at 20V         enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: current VBUS 15000mV != 20V

== 7. 故障与安全动作（教学阈值，需按规范/器件核实） ==
OVP > 51.8V (+8%)    -> SAFE_STATE   I<=0mA : 关断栅极并锁存，VBUS 放电
OCP > 5.5A (+10%)    -> SPR_FALLBACK I<=5000mA : 限流并重新协商 20V/5A
OTP > 100C           -> SPR_FALLBACK I<=3000mA : 退出 EPR，降额到 20V/3A；仍热则 5V/3A
KeepAlive 超时         -> SPR_FALLBACK I<=5000mA : 退出 EPR，20V/5A 100W
Cable unplug         -> SAFE_STATE   I<=0mA : VBUS 关断 + 放电 + Hard Reset

== 8. 结论 ==
EPR 240W = 48V/5A + EPR e-marker 线 + Enter_EPR/KeepAlive；任一条件失败都降级到 SPR 20V/5A。
AVS 负责细分调压，PPS 仍是 SPR 主流；真实 EPR 需协议分析仪、电子负载与温升验证（guided）。
```

先抓四个关键结果：

- **240W 档位**：PDO#7 `48000mV/5000mA (240.0W)`，总功率上限 240W，EPR 电压上限 48V。
- **功率/热**：`out=240.0W in=258.06W eff=0.93 Tj=97.3C derate=0.925`。这里的 97.3°C 是 25°C 环境、Rth=4°C/W、效率 0.93 的教学模型结果；真实 240W 必须实测。
- **KeepAlive 丢失**：1250ms 的 KeepAlive 没有 Ack，模型在 1625ms 超时，退出 EPR，`vbus=20000mV i=5000mA P=100W`。
- **安全拒绝**：无 e-marker、5A 但非 EPR 线、Sink 不支持 EPR、当前不在 20V，全部 `enter_ok=False`，停在 `SPR_20V` 或降级到 SPR 20V/5A。

## 底层机制：EPR 的入口、心跳与调压

### 1. 240W PDO 表与 EPR 电压档

`standard_source_pdos("240w")` 构造 7 个 Fixed PDO：

| PDO | 编码（实测） | 电压/电流 | 功率 |
|---|---|---|---|
| #1 | `0x2601912C` | 5V/3A | 15W |
| #2 | `0x0002D12C` | 9V/3A | 27W |
| #3 | `0x0004B12C` | 15V/3A | 45W |
| #4 | `0x000641F4` | 20V/5A | 100W |
| #5 | `0x0008C1F4` | 28V/5A | 140W |
| #6 | `0x000B41F4` | 36V/5A | 180W |
| #7 | `0x000F01F4` | 48V/5A | 240W |

`FixedPDO.encode()` 的电压字段是 `voltage_mv // 50`（50mV 步进），电流字段是 `max_current_ma // 10`（10mA 步进）。因此 48V 写成 `48000/50=960`，再左移 10 位，得到 PDO 高位的部分；5A 写成 `5000/10=500`。脚本输出 `0x000F01F4` 可与解码对照。

注意：这是**教学用 Source_Capabilities 表**。真实 EPR 的 PDO 组织、EPR 进入顺序、Source_Capabilities/Extended Message 的使用要按 PD 3.1 规范实现；不要把脚本里的 7 个 PDO 列表直接当成某个认证充电器的完整抓包。

### 2. e-marker/EPR 线缆门槛

`EprCable.check()` 的规则（`code/30_epr_avs.py`）：

```python
def check(self, voltage_mv: int, current_ma: int) -> tuple[bool, list[str]]:
    errs = []
    if voltage_mv > 20000:
        if not self.e_marked:
            errs.append("no e-marker")
        if not self.epr_capable:
            errs.append("not EPR-capable")
        if self.rated_current_ma < 5000:
            errs.append(f"rated {self.rated_current_ma}mA < 5A")
    elif current_ma > 3000 and not (self.e_marked and self.rated_current_ma >= current_ma):
        errs.append(f"current {current_ma}mA > 3A without matching e-marker")
    return not errs, errs
```

拆开看：

- 电压 `>20V`：必须同时满足有 e-marker、EPR-capable、额定电流 ≥5A，缺一项就拒绝 Enter_EPR。
- 电压 `<=20V` 但电流 `>3A`：必须有 e-marker 且额定电流 ≥请求值；例如 20V/5A 需要 5A e-marker。
- 3A 以下且 20V 以下：不因 e-marker 被拒；所以 `passive-3a` 在 20V/3A 输出 `ALLOW`，但在 48V/5A 被三项错误拒绝。

脚本里的四种线：

| 线缆模型 | 48V/5A | 20V/3A | 关键原因 |
|---|---|---|---|
| `passive-3a` | REJECT | ALLOW | 无 e-marker、非 EPR、3A <5A |
| `e-marker-5a-spr` | REJECT | ALLOW | 有 5A e-marker，但非 EPR-capable |
| `e-marker-5a-epr` | ALLOW | ALLOW | 5A + EPR e-marker |
| `active-5a-epr` | ALLOW | ALLOW | 模型标志与上者相同；真实有源线还有额外约束 |

真实产品不能只读这些布尔值。USB PD 要通过 SOP' 的 Discover Identity / Cable VDO 等发现线缆能力、当前额定值、EPR 能力、线缆类型（被动/主动）、VCONN 需求和方向；有源线缆还要验证其供电和功耗。仿冒/损坏的 e-marker 可能声称 5A/EPR 但实际线缆不满足温升和压降；最终要靠实线、温升和认证测试（`guided`）。

### 3. Enter_EPR 的四个拒绝分支

`enter_epr()` 的检查顺序是：

1. 已在 `EPR_ACTIVE`：忽略重复请求并返回 True；
2. Source 或 Sink 任一方不支持 EPR：拒绝，保持 SPR 20V/5A；
3. `cable.check()` 失败：拒绝并降级到 SPR 20V/5A；
4. 当前 VBUS 不是 20V：拒绝，要求先有 20V 合同。

脚本输出四个反例：

```text
no e-marker        enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: cable ['no e-marker', 'not EPR-capable', 'rated 3000mA < 5A'] -> degrade SPR 20V/5A
3A non-EPR cable   enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: cable ['not EPR-capable', 'rated 3000mA < 5A'] -> degrade SPR 20V/5A
sink not EPR       enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: source/sink not EPR capable -> stay SPR 20V/5A
not at 20V         enter_ok=False state=SPR_20V -> 0ms Enter_EPR REJECT: current VBUS 15000mV != 20V
```

这里「当前必须是 20V」是模型的教学入口规则；真实 PD 3.1 的 EPR 进入条件和消息序列以规范为准。工程上要保证：拒绝 EPR 不是让设备无电，而是安全停在 SPR 20V/5A 或退回 5V；同时要记录拒绝原因，便于现场定位是线缆、Sink 还是当前电压不满足。

### 4. KeepAlive 与超时降级

正常流程的时间线：

```text
t=0ms    Enter_EPR -> Accept -> PS_RDY (tEnterEPR=500ms)
t=500ms  合同生效: 48V/5A=240W；last_keepalive=500ms
t=875ms  KeepAlive -> Ack，距上次 375ms，更新 last=875
t=1250ms KeepAlive -> Ack，距上次 375ms，更新 last=1250
t=1625ms KeepAlive -> Ack，距上次 375ms，更新 last=1625
```

丢失 Ack 的时间线：

```text
t=0/500ms   进入 EPR，合同 48V/5A
t=875ms     KeepAlive -> Ack
t=1250ms    KeepAlive sent, no Ack
t=1625ms    KeepAlive timeout (no Ack) -> exit EPR
t=1625ms    VBUS 48V -> 20V, renegotiate 20V/5A (100W, degraded)
```

`EprSession.keepalive()` 的关键判断是（摘自 `code/30_epr_avs.py`）：

```python
window = PD_TIMING_MS["tSinkEPRKeepAlive"]  # 375ms
if at_ms - self.last_keepalive_ms > window:
    return self.timeout(at_ms, f"gap>{window}ms")
if not ack:
    self._log(at_ms, f"{MSG_KEEPALIVE} sent, no {MSG_KEEPALIVE_ACK}")
    return self.timeout(at_ms + window, "no Ack")
```

注意边界：`>` 才超时，间隔正好 375ms 仍允许；无 Ack 时模型把超时点排在 `当前时间 + 375ms`。脚本在打印 `final state` 时先输出最终状态，再输出按时间排序的事件日志，所以不要被输出顺序误导。真实实现要按 PD 3.1 的 KeepAlive 方向、发送方/接收方、超时、重试和状态转移实现，不能用主机定时器代替协议定时器（`guided`）。

### 5. 15–48V AVS 与 PPS 的步进

`code/pd_core.py` 的规则：`PPSAPDO` 范围字段 100mV/50mA，`encode_rdo_pps()` 用 20mV/50mA；`EPRAVSAPDO` 15–48V 按 100mV 编码、PDP=240W；`SPR_AVSAPDO` 9–20V、两段电流（9–15V/15–20V，10mA 步进）；`encode_rdo_avs()` 用 25mV/50mA（12 位电压字段）。

`code/30_epr_avs.py` 的 `quantize_epr_avs_rdo()` 明确把 RDO 按 25mV/50mA 对齐：

```python
def quantize_epr_avs_rdo(v_mv: int, i_ma: int) -> tuple[int, int]:
    """EPR AVS RDO 字段：25mV / 50mA 步进（APDO 的 100mV 是通告范围，不是 RDO 步进）。"""
    v = max(EPR_MIN_MV, min(EPR_MAX_MV, v_mv)) // 25 * 25
    i = max(0, min(EPR_MAX_MA, i_ma)) // 50 * 50
    return v, i
```

补充核对（用同一函数实算，不属于主脚本输出）：请求 `28037mV/5010mA` 得到 `28025mV/5000mA`，RDO 编码 `0x1008C264`；请求 `48037mV/5010mA` 被上限钳到 `48000mV/5000mA`，RDO `0x100F0064`。这验证了 25mV 粒度确实落在 RDO，而不是 100mV 的辅助量化上。

脚本主输出里的量化对照：

| 请求 | PPS（clamp 21V） | AVS(100mV) | AVS RDO | 说明 |
|---|---|---|---|---|
| 9003mV/3010mA | 9000/3000 | 15000/3000 | 15000/3000，45W | AVS 下限 15V；9V 应走 PPS/SPR |
| 28003mV/5010mA | 21000/3000 | 28000/5000 | 28000/5000，140W | PPS 被 21V/3A 钳位 |
| 48013mV/5010mA | 21000/3000 | 48000/5000 | 48000/5000，240W | EPR AVS 上限 |
| 52000mV/6000mA | 21000/3000 | 48000/5000 | 48000/5000，240W | 超范围钳位 |

`charger_power.quantize_avs()` 的默认下限是 15000mV、上限 48000mV、步进 100mV，它是 `value`/范围层面的教学简化；真正发 RDO 时还要通过 `quantize_epr_avs_rdo()` 和 `encode_rdo_avs()` 对齐 25mV/50mA。两者不能混用：把 `quantize_avs()` 的 100mV 结果直接当 RDO 会对不齐；把 9V 请求送进 EPR AVS 会钳到 15V，应改用 PPS 或 SPR 档位。

### 6. 240W 功率与热

`PowerStage(vin_mv=54000, rth_c_per_w=4.0, ambient_c=25.0)` 默认效率 0.93，`operate(48000, 5000)` 算得：`p_out=240.0W`、`p_in=258.06W`、`p_loss=18.06W`、`Tj=25+18.06×4.0=97.3°C`、`derate=(125-97.26)/(125-95)=0.925`。

- 93% 效率已产生 18.06W 损耗；若效率降到 90%，损耗约 26.7W，同样 Rth=4°C/W 会把 Tj 推到约 132°C，超过模型 `max_tj_c=125°C`。
- `derate=0.925` 只是系数，`PowerStage.operate()` 没有自动把电流降到 92.5%，仍返回请求的 240W。真实固件应在 Tj 超过降额阈值（模型 95°C）后主动折返/限功率；`Rth=4°C/W`、25°C 环境也是教学假设，必须实测 MOSFET/电感/电容/PCB/连接器/线缆温升（`guided`）。

### 7. 故障与安全动作：打印表 ≠ 已实现状态机

脚本第 7 节只是静态打印教学动作：OVP >51.8V(+8%) → SAFE_STATE、关栅/锁存/VBUS 放电；OCP >5.5A(+10%) → 限流并重协商 20V/5A；OTP >100°C → 退 EPR、降 20V/3A，仍热则 5V/3A；KeepAlive 超时 → 20V/5A；Cable unplug → 关断+放电+Hard Reset。

这不是已实现的故障状态机。真实实现要按器件/线缆/连接器/安规/PD 规范确定阈值，让硬件比较器/栅极驱动/保险丝先于软件动作；OVP 锁存后放电到安全电压，Cable unplug 快速关断放电，OTP 带滞回恢复；每次故障保存 VBUS 波形、电流、温度、故障码和时间戳。

## 进一步用法：把 EPR 做成可交付固件

### 1. 入口与心跳的顺序

推荐固件流程：

1. SPR attach，协商到 20V Fixed 合同，确认 VBUS/电流稳定；
2. 通过 SOP' Discover Identity 读取线缆 e-marker/VDO，确认 5A + EPR-capable；有源线还要确认 VCONN 和供电；
3. 确认 Source/Sink 都支持 EPR，发 Enter_EPR，等待 Accept/PS_RDY（`tEnterEPR` 按规范）；
4. 进入 EPR 后协商 48V/5A 或其他 EPR 档位；对 AVS，按 25mV/50mA RDO 量化；
5. 启动 KeepAlive 定时器；收到 Ack 刷新窗口；丢 Ack 或超时按策略重试，最终退出 EPR；
6. 超时/拒绝/故障时，先降 VBUS 到 20V/5A 或 5V 安全态，再决定是否重试；禁止在 48V 下无限重发。

真实协议栈还要处理 Message ID、GoodCRC、Soft/Hard Reset、Reject、Wait、Retry、定时器抖动和并发事件；本章 `EprSession` 只保留主路径。

### 2. 240W 热、线缆与连接器

| 对象 | 要验证什么 | 常见失效 | 证据 |
|---|---|---|---|
| 48V 前级 | 母线电容/开关/电感耐压、inrush、holdup、浪涌 | 过压击穿、启动冲击、掉电重启 | 示波器、AC 源/雷击浪涌、热像仪 |
| 功率级 | 效率、损耗、MOSFET/电感温升、环路稳定 | 18W 损耗导致热点、饱和、振荡 | 功率计、热电偶、电子负载瞬态 |
| 连接器 | 5A 接触电阻、插拔寿命、温升、爬电距离 | 接触发热、烧蚀、绝缘不足 | 温升测试、插拔寿命、耐压 |
| 线缆 | 5A EPR e-marker、线阻、压降、温升 | 假 e-marker、线缆过热、压降过大 | 线缆治具、负载、热像仪、e-marker 读取 |
| 保护 | 硬件 OVP/OCP/SCP/OTP、放电、锁存 | 软件卡死、动作慢、误恢复 | 故障注入、示波器、安规测试 |

这些项目都不是 Python 模型能替代的；240W 产品必须做实物验证（`guided`），并按 IEC 62368-1、USB-IF 合规和产品安规计划执行。

### 3. AVS 精度与环路

25mV RDO 并不等于输出精度 25mV。实际误差来自 DAC/PWM 分辨率、基准、ADC 采样、反馈分压、线缆压降、负载瞬态和环路带宽。工程上要：

- 用 remote sense/线损补偿区分「电源端」和「负载端」电压，验证 25mV 步进的单调性、建立时间和纹波；
- 在 5V–48V 全范围检查环路稳定性、保护阈值、负载阶跃的过冲/跌落/恢复；
- 对 PPS 20mV 与 AVS 25mV 的协议层/模拟层精度分别做预算。

### 4. EPR 真实测试矩阵（`guided`）

- **入口**：无 e-marker、5A SPR 线、5A EPR 线、有源线、不同长度、不同厂商；
- **协议**：20V→Enter_EPR→48V、AVS 25mV 点、拒绝/重试、KeepAlive 丢 Ack、Soft/Hard Reset；
- **功率**：48V/5A 满载、负载阶跃、短路、OCP、OVP、输入掉电/恢复；
- **热**：25/45/60°C、堵风道、长时间满载、连接器/线缆温升；
- **安全**：VBUS 放电、漏电流、耐压、爬电距离、故障锁存、重新上电；
- **兼容性**：不同笔记本/手机/移动电源/线缆，确认 EPR 失败时能稳定回到 20V/5A。

## 对比与取舍

### Fixed、PPS、SPR AVS、EPR AVS

| 类型 | 电压范围 | 电压粒度/步进 | 电流 | 典型用途 | 本课代码 |
|---|---|---|---|---|---|
| Fixed SPR | 5/9/15/20V | 固定档（PDO 50mV 编码） | 3A/5A | 通用充电、100W 以内 | `FixedPDO` |
| Fixed EPR | 28/36/48V | 固定档 | 5A | 140/180/240W | `standard_source_pdos("240w")` |
| PPS | 3.3–21V | RDO 20mV/50mA（APDO 范围 100mV） | 常用 3A | 手机直充、可编程调压 | `PPSAPDO`、`encode_rdo_pps` |
| SPR AVS | 9–20V | RDO 25mV/50mA（本课 APDO 编码两段电流） | 9–15V 3A，15–20V 5A | SPR 细调压 | `SPR_AVSAPDO`、`encode_rdo_avs` |
| EPR AVS | 15–48V | APDO 100mV / RDO 25mV/50mA | 5A，PDP 240W | 240W 细调压 | `EPRAVSAPDO`、`quantize_epr_avs_rdo` |

### 线缆与合同门槛

| 条件 | 20V/3A | 20V/5A | 48V/5A | 结果 |
|---|---|---|---|---|
| 无 e-marker 3A 线 | ALLOW | REJECT | REJECT | 只能 60W 或更低 |
| 5A e-marker 但非 EPR | ALLOW | ALLOW（满足 5A） | REJECT | 100W 可用，不能 240W |
| 5A EPR e-marker | ALLOW | ALLOW | ALLOW | 可进入 EPR |
| 有源 5A EPR 线 | ALLOW | ALLOW | ALLOW（模型） | 真实还需 VCONN/有源线验证 |

## 踩雷集锦

1. **只写协议，不管 48V 前级和安规。**
   240W 的 48V 输出意味着母线电容、MOSFET、电感、连接器、爬电距离和放电都要重新设计。Python 里 `48000mV` 只是一个整数；真实板子上 51.8V 就可能击穿耐压不足的器件。48V 前级、绝缘、温升和故障隔离必须实物验证（`guided`）。

2. **无 e-marker 或非 EPR 线也进 EPR。**
   模型明确拒绝：`passive-3a` 48V/5A 报 `no e-marker`、`not EPR-capable`、`rated 3000mA < 5A`；`e-marker-5a-spr` 报 `not EPR-capable`。拒绝后应停在 SPR 20V/5A=100W，而不是无电或硬拉 48V。

3. **把 APDO 的 100mV 当成 RDO 步进，或把 25mV RDO 当成 PPS 20mV。**
   `quantize_avs()` 用 100mV 是 APDO 范围层的教学简化；真正 RDO 用 `quantize_epr_avs_rdo()` 的 25mV/50mA，PPS 则是 20mV/50mA。把 9V 请求交给 EPR AVS 会钳到 15V（输出 `AVS(100mV)=15000/3000`），9V 应走 PPS/SPR。

4. **KeepAlive 丢一次 Ack 还继续维持 48V。**
   模型在 1250ms 无 Ack，于 1625ms 超时退出 EPR，降到 20V/5A=100W。真实产品必须按 PD 规范处理 KeepAlive 超时/重试，并先降 VBUS 再重协商；不能把 48V 当成「协议成功后就永久有效」。

5. **Tj=97.3°C 看见 240W 就认为可持续。**
   `PowerStage` 仍打印 `out=240.0W`，同时给出 `derate=0.925`；`derate` 只是系数，没有自动限流。真实固件要在 Tj 超过阈值时折返/限功率，并靠真实 Rth、风道和温箱验证；模型 25°C 环境、Rth=4°C/W 不是产品热签核。

6. **只读 e-marker 布尔值，或把教学 PDO 表当规范抓包。**
   脚本只有 `e_marked/epr_capable/rated_current_ma` 三个标志，真实线缆要通过 SOP' Discover Identity 读 Cable VDO，确认电流、EPR、有源/无源、VCONN 和方向；`active-5a-epr` 在模型里与被动线同样 ALLOW，但真实有源线功耗不能忽略。`standard_source_pdos("240w")` 也只是教学表，真实 EPR Source_Capabilities/Enter_EPR 顺序/消息格式以 PD 3.1 和 Linux 头文件为准。

7. **照抄 51.8V/5.5A/100°C 阈值，或把 48V 直接热切到 20V。**
   这些是教学阈值，真实阈值由器件/电容/连接器耐压、线缆电流、温升、安规和 PD 规范共同决定；硬件保护要独立于软件。模型输出 `VBUS 48V -> 20V` 只是一行日志，真实 VBUS 有电容和负载，必须先按安全策略关断/受控放电或斜坡再重协商，避免过冲、反灌和连接器打火。

## 进阶：再往深一层

1. **把消息层做成真实 PD 帧**：核对 Enter_EPR、EPR_KeepAlive、EPR_KeepAlive_Ack 的 Message Type、Header、方向、Message ID、GoodCRC/重试和定时器；用 `pd_core` 的 `PDMessage`/`PDHeader` 编码，并和协议分析仪抓包逐字段对照。
2. **把线缆发现做完整**：实现 SOP' Discover Identity、Cable VDO/Active Cable VDO 解析，区分被动/主动、3A/5A、EPR、VCONN 需求；e-marker 不匹配时拒绝 Enter_EPR 并记录原因。
3. **实现带滞回的 48V 热管理**：按 NTC/功率器件/连接器温度做分段折返，先退 EPR 到 20V/5A，再降 20V/3A、5V/3A；OTP 锁存、冷却恢复、故障日志。
4. **验证 48V 前级并建立 EPR HIL 矩阵**：覆盖输入 AC-DC/PFC、母线电容、buck-boost、inrush、holdup、浪涌、EMI、漏电流、耐压、放电；再叠加线缆（3A/5A/EPR/有源/假 e-marker）、电压（20/28/36/48V）、AVS 25mV 点、KeepAlive 丢 Ack、OVP/OCP/OTP、热插拔和兼容性，每项保存波形和协议 trace（`guided`）。

## 动手练习

1. 运行 `30_epr_avs.py`，核对 PDO#7 为 `48000mV/5000mA (240.0W)`、功率级 `out=240.0W eff=0.93 Tj=97.3C`、KeepAlive 超时后 `vbus=20000mV i=5000mA P=100W`。
2. 把默认线缆改成 `EprCable("passive-3a", False, 3000, False)`，分别调用 `check(48000,5000)` 和 `check(20000,3000)`，解释为什么一个 REJECT、一个 ALLOW。
3. 修改 `keepalive()` 的调用时间：在 875ms Ack 后，下一次 Ack 放到 1250ms 与 1251ms，验证 `gap=375ms` 与 `gap=376ms` 的区别；再模拟无 Ack，确认超时降级。
4. 把 `PowerStage` 的 `rth_c_per_w` 改为 6、环境温度改为 45°C，重新计算 48V/5A 的损耗、Tj 和 derate；说明为什么 240W 不能只靠 93% 效率的标称值。
5. 用 `quantize_epr_avs_rdo()` 和 `encode_rdo_avs()` 计算 `28037mV/5010mA` 与 `48037mV/5010mA` 的 RDO，确认前者为 `28025mV`、后者钳到 `48000mV`；再解释 APDO 100mV 与 RDO 25mV 的区别。
6. 设计一份 240W EPR 实物台架清单（`guided`）：至少包含 48V 前级耐压/浪涌、e-marker/EPR 线、连接器/线缆温升、18W 损耗热点、KeepAlive 丢 Ack、OVP/OCP/OTP、VBUS 放电和漏电流/耐压；写出每项的工具、阈值和原始证据。

## 本章重点整理

- 240W = 48V × 5A；EPR Fixed 档位为 28V/140W、36V/180W、48V/240W，PPS 仍是 SPR 主流。
- EPR 入口要求 Source/Sink 支持 EPR、当前 20V 合同、线缆有 e-marker 且 EPR-capable、额定 ≥5A；无 e-marker/非 EPR 线拒绝 Enter_EPR，保持 SPR 20V/5A=100W。
- KeepAlive 必须有 Ack；模型在 1250ms 无 Ack 后于 1625ms 超时，退出 EPR 并降到 20V/5A=100W。真实消息/方向/定时器以 PD 3.1 为准。
- 调压粒度要分清：PPS RDO 20mV/50mA；EPR AVS APDO 范围 100mV、RDO 25mV/50mA；SPR AVS 是 9–20V 两段电流（本模型 9–15V 3A、15–20V 5A）。
- 48V/5A 满功率 240W、效率 0.93 时输入约 258.06W、损耗约 18.06W、模型 Tj=97.3°C；`derate=0.925` 不会自动限流，真实固件要主动热管理。
- 240W 的 48V 前级、连接器/线缆 5A 温升、绝缘/爬电/耐压、放电、EMEA/安规和 EMC 都必须实物验证（`guided`）；脚本只验证协议/量化/状态逻辑。

## 自我检核

- [ ] 能解释为什么 240W 是 48V×5A，而不是继续增加电流；能写出 28/36/48V 的 Fixed EPR 功率。
- [ ] 能列出 EPR 入口的四个拒绝分支，以及无 e-marker/非 EPR 线时的安全降级结果。
- [ ] 能复述 KeepAlive 正常和丢 Ack 的时间线，说明为什么最终是 20V/5A=100W。
- [ ] 能区分 PPS 20mV、EPR AVS APDO 100mV、AVS RDO 25mV 和 SPR AVS 两段电流，不把它们混用。
- [ ] 能解释 `out=240.0W`、`eff=0.93`、`Tj=97.3C`、`derate=0.925` 的关系，以及为什么 `derate` 没有自动生效。
- [ ] 能说明 48V 前级、5A 线缆/连接器、e-marker 发现、OVP/OCP/OTP 和 VBUS 放电为什么必须实物验证（`guided`）。

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF：读 EPR、Enter_EPR、KeepAlive、EPR AVS、SPR AVS、PPS、RDO 编码、定时器与合规要求；本章的教学消息/阈值最终以规范和修订版为准。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF：读 e-marker、EPR 线缆、5A、VCONN、有源线缆和连接器要求；解释 48V/5A 为什么必须 5A EPR 线。
- **[USB-IF Compliance](https://www.usb.org/compliance)** — USB-IF：查看 PD/Type-C/EPR 合规测试和互操作要求；把内部 HIL 与正式认证区分开。
- **[Linux Kernel Type-C Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档：看 Type-C class、TCPM/TCPCI、角色与 mux/altmode，把 EPR/KeepAlive 状态机放到 Linux 框架中理解（Ch 31 展开）。
- **[Linux Power Supply Class Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档：看 `power_supply` 属性和热/充电管理接口，把 240W 功率/热限制映射到系统层。
- **[TI Power Management & USB Type-C/PD 产品页](https://www.ti.com/power-management/overview.html)** — TI：查 buck-boost、USB PD 控制器和 48V 前级参考设计，理解 240W 的效率、热和保护取舍。
- **[Chromium EC USB PD Source](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC：对照 PD 消息、定时器和状态定义，核对 `pd_core.py` 的教学简化。
- **《Making Embedded Systems》**（Elecia White，O'Reilly，2nd ed. 2023）：读电源、状态机、测试和调试章节，帮助把 EPR 入口/心跳/安全降级做成可验证的嵌入式实现。

## 下一章

EPR 把功率推到 48V/240W；下一章把视角切到 Linux，看看 Type-C class、TCPM/TCPCI、FUSB302/UCSI、mux/altmode 如何把这些协议和角色暴露给内核与用户态。

→ [Ch 31 Linux Type-C 与 PD](./31-linux-typec-pd.md)
