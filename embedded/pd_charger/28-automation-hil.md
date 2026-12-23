# Ch 28 — 自动化 HIL 与 CI

> **目标**：把电源、电子负载、协议分析仪和 PD 策略机放进可重复的自动化回归；能用 pytest 夹具模型管理仪器生命周期，能设计故障注入、通过判据和 CI 门禁；能分清**模拟 HIL**（本章脚本）与**真实 HIL**（带安全联锁、校准和真实仪器的台架，`guided`），不用一行 PASS 冒充硬件签核。

> **环境**：Linux x86_64，Python 3.14.4（`.scratch/radar-env/bin/python` 指向 `python3`），只依赖标准库和本课仓库模块。本章代码：[`code/28_automation_hil.py`](./code/28_automation_hil.py)、[`code/pd_core.py`](./code/pd_core.py)、[`code/charger_power.py`](./code/charger_power.py)、[`code/practice_d_compat.py`](./code/practice_d_compat.py)。脚本中的 PSU、电子负载、协议分析仪都是内存模型；真实仪器测试标为 `guided`。

## 为什么需要自动化 HIL？

手工测试充电器容易陷入「插上能亮、拔掉能重启」的错觉。真正的回归要回答：

- **协议**：20V/3.25A、PPS 9V/3A 是否仍能协商成功？
- **异常恢复**：一次 GoodCRC 丢失能否重试成功？连续丢失是否在有限次数后 Hard Reset？
- **保护**：OCP/OVP 是否去抖后锁存？重新上电能否清除？
- **线缆与热**：3A 线是否把 100W 合同钳到 60W？高热阻是否触发折返？
- **复位语义**：Soft Reset 后合同保持、Message ID 归零；Hard Reset 后合同清空回 5V。

人每次插拔、看表、抓包，成本高且不可重复；自动化 HIL 把「见过一次」变成「每次提交都能复现」。

先明确边界：**本章是模拟 HIL（Simulated HIL）**。PSU 的 `dropout` 只是 `return 0, 0`，电子负载的 `short` 只是返回 `(0, min(...))`，协议分析仪只包了一层 `PDSimulator`。它验证测试框架、判定逻辑和协议状态机，不验证 CC 波形、VBUS 瞬态、EMI 或真实器件安全。真实 PSU、电子负载、协议分析仪需要 `guided` 台架流程、仪器校准、限流/限压和急停联锁。

## 先建立直觉

### 测试金字塔：先快后慢，先模型后硬件

| 层级 | 做什么 | 速度/成本 | 能证明什么 |
|---|---|---|---|
| 单元测试 | CRC、PDO/RDO、量化、保护去抖 | 毫秒级、便宜 | 纯函数与边界 |
| 模拟 HIL（本章） | 内存 PSU + 负载 + 协议分析仪 + 策略机 | 秒级、便宜 | 状态机与回归框架 |
| 真实 HIL / 认证台架 | 真实 MCU/功率板 + 真实仪器 + 温箱 | 分钟/小时级、昂贵 | 物理层、热、安全、兼容性 |

### 一次自动化测试的生命线

```text
setup（关输出、禁负载、清故障、建分析仪）
   ↓
stimulus（attach / inject GoodCRC 丢失 / 注入 OVP）
   ↓
observe（合同、trace、保护状态、电压/电流）
   ↓
assert（阈值、锁存、重试次数、Hard Reset）
   ↓
teardown（PSU 关、负载关、分析仪 reset、清故障）
```

测试隔离的关键不是「每个测试都新建一个 Python 对象」，而是**每个用例结束后，所有会影响下一例的状态都被清掉**：PSU 输出、负载使能、故障集合、trace、保护锁存、Message ID 和合同。真实台架还要放电 VBUS、等待电容降到安全阈值、重置夹具并记录仪器误差。

只测正常路径，等于假设 GoodCRC 永远不丢、PSU 永远不掉电、负载永远不短路。故障注入不是「把系统弄坏」，而是**在可控边界内证明检测和恢复路径存在**：一次 GoodCRC 丢失应重试，连续丢失应收敛到 Hard Reset，dropout 应触发 UVP/重启，OVP 毛刺应早于负载动作，短路应触发 SCP/OCP，高热阻应触发折返。真实注入必须由硬件限流、保险丝、电子负载保护、急停和隔离夹具兜底；Python 注入只是逻辑演示。

## 核心：跑一遍模拟 HIL

在仓库根目录运行：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 python3 embedded/pd_charger/code/28_automation_hil.py
```

以下是 2026-12-23 在本机实际运行得到的完整输出（`PYTHONDONTWRITEBYTECODE=1`，避免在 `code/` 生成字节码）：

```text
== 1. pytest 夹具模型 ==
  hil_psu       scope=function deps=[] teardown=psu.output_off
  hil_load      scope=function deps=[] teardown=load.disable
  hil_analyzer  scope=function deps=[] teardown=analyzer.reset
  hil_harness   scope=function deps=['hil_psu', 'hil_load', 'hil_analyzer'] teardown=harness.teardown
  依赖链: hil_psu + hil_load + hil_analyzer -> hil_harness（每用例 setup/teardown）

== 2. 仪器抽象自检（模拟） ==
  PSU dropout -> vbus=0mV；OVP glitch -> vbus=31200mV
  Load 3A + cable 3A limit -> vbus=20000mV ibus=3000mA
  故障注入: dropout / ovp_glitch / short / drop_goodcrc / bad_crc / 3A 线缆 / 高热阻

== 3. 回归矩阵（模拟 HIL） ==
  PASS attach_fixed20     critical=True  contract=fixed pdo#4 20000mV/3250mA tx=4
  PASS pps_9v3a           critical=True  contract=pps pdo#5 9000mV/3000mA retries=0
  PASS goodcrc_retry      critical=True  retries=1 hard_resets=0
  PASS goodcrc_exhaust    critical=True  ok=False hard_resets=1
  PASS ocp_trip_latch     critical=True  trip=OCP latched=True power_cycle_clear=True
  PASS ovp_injection      critical=True  psu=31200mV trip=OVP
  PASS cable_3a_limit     critical=False contract=fixed pdo#4 20000mV/3000mA cable_limited=True
  PASS thermal_derate     critical=False tj=245.0C derate=0.0 eff=0.9
  PASS soft_reset         critical=False contract=fixed pdo#4 20000mV/3250mA soft_resets=1

== 4. CI 流程与通过判据 ==
  1_lint_type   ruff + mypy/pyright                gate: static 0 error
  2_unit        pd_core/practice 测试 + 6 脚本 smoke   gate: 100% pass
  3_hil_smoke   attach + 20V/3.25A + PPS 9V/3A     gate: 100% pass
  4_regression  全回归 + 故障注入                         gate: critical_failures == 0
  5_report      发布报告 + 与基线 diff                    gate: 无 >5% 时序/效率回退
  criterion 1: critical cases 100% pass（attach/fixed/PPS/GoodCRC/OCP/OVP）
  criterion 2: GoodCRC retry: retries <= 1 且 hard_resets == 0
  criterion 3: GoodCRC exhaust: hard_resets == 1 且无失控重试
  criterion 4: 握手时序满足 tSenderResponse / tPSTransition 预算
  criterion 5: 标称用例无非预期 OVP/OCP/OTP 跳闸
  criterion 6: 65W 效率 >= 90%，待机 <= 50mW（设计目标）

== 模拟 HIL 运行报告（simulated, not hardware） ==
  total=9 pass=9 fail=0 pass_rate=100.0% critical_failures=0 verdict=PASS
  限制：仪器与固件均为内存模型；真实 HIL 需安全联锁、真实仪器与校准。
```

先读四个结论：

- **9/9 通过**，汇总行是 `total=9 pass=9 fail=0 pass_rate=100.0% critical_failures=0 verdict=PASS`。
- `critical_failures=0` 只表示标记为 `critical=True` 的 6 个用例没有失败；第 172 行的 verdict 还要求 `passed == len(results)`，所以实际是「9 个全过才 PASS」。
- `thermal_derate` 的 `tj=245.0C` 是一个**模型反例**：它证明降额分支能被触发，不是安全热设计。真实产品在这个温度前早该 OTP 或限功率。
- `pass=9` / `PASS` 不是「6 条判据全部实测通过」。脚本没有模拟 tSenderResponse 波形、65W 稳态效率或待机功耗；判据 4、5、6 需要额外测试和真实台架证据。

## 底层机制：这些抽象在做什么？

### 1. pytest 夹具模型：依赖链与 teardown

脚本没有真正调用 pytest，而是把夹具声明写成四条元组（`code/28_automation_hil.py`）：

```python
PYTEST_FIXTURES = [
    ("hil_psu", "function", [], "psu.output_off"),
    ("hil_load", "function", [], "load.disable"),
    ("hil_analyzer", "function", [], "analyzer.reset"),
    ("hil_harness", "function", ["hil_psu", "hil_load", "hil_analyzer"], "harness.teardown"),
]
```

它表达的是 pytest fixture 的核心语义：

| 夹具 | scope | 依赖 | teardown | 目的 |
|---|---|---|---|---|
| `hil_psu` | `function` | 无 | 关输出 | 每个用例独立电源状态 |
| `hil_load` | `function` | 无 | 禁用负载 | 不让残留电流影响下一例 |
| `hil_analyzer` | `function` | 无 | 重建模拟器、清 capture | 清 trace、故障集合与 Message ID |
| `hil_harness` | `function` | 上面三个 | 统一 teardown | 把仪器与协议分析仪组合成一个闭环 |

`function` scope 的含义是**每个测试函数重新 setup、测试后 teardown**。在真实 pytest 中，依赖注入顺序是 `hil_psu`、`hil_load`、`hil_analyzer`，然后构造 `hil_harness`；teardown 按相反顺序执行。不要用 `session` scope 图省事：一旦一个用例把 PSU 设成 OVP、把负载设成短路，后续用例就会继承污染状态。

还要注意，本章脚本中的 `with HILHarness() as h:` 包住了整个 `for` 循环，并在每个 case 后显式调用 `h.teardown()`。这模拟了「每例隔离」，但不是 pytest 自动生成的 fixture 生命周期；改成真实 pytest 时，应让 fixture 的 `yield` 和 `finally` 负责清理。

### 2. 仪器抽象：PSU、电子负载、协议分析仪

PSU 和电子负载都只保留最小可测试模型（`code/28_automation_hil.py`）：

```python
class ProgrammablePSU:
    def __init__(self, voltage_mv: int = 24000, current_limit_ma: int = 5000):
        self.voltage_mv, self.current_limit_ma = voltage_mv, current_limit_ma
        self.enabled, self.fault = True, None
    def inject(self, fault: str | None) -> None: self.fault = fault
    def output(self) -> tuple[int, int]:
        if not self.enabled or self.fault == "dropout": return 0, 0
        if self.fault == "ovp_glitch": return int(self.voltage_mv * 1.3), self.current_limit_ma
        return self.voltage_mv, self.current_limit_ma
    def reset(self) -> None: self.fault, self.enabled = None, True
```

```python
class ElectronicLoad:
    def read(self, vbus_mv: int, contract_i_ma: int, cable_limit_ma: int = 5000) -> tuple[int, int]:
        if not self.enabled: return vbus_mv, 0
        if self.fault == "short": return 0, min(6000, contract_i_ma)
        return vbus_mv, min(self.set_ma, contract_i_ma, cable_limit_ma)
```

这三个抽象各有明确边界：

| 抽象 | 它模拟什么 | 它**没有**模拟什么 |
|---|---|---|
| `ProgrammablePSU` | 输出电压/限流、dropout、1.3× OVP 毛刺 | 真实输出电容、内阻、负载调整率、线损、过冲恢复、保护延迟 |
| `ElectronicLoad` | 使能、CC 设定值、短路返回、按合同/线缆限流 | CC/CV/CR/CP 模式切换、slew rate、最小工作电压、真实短路能量 |
| `ProtocolAnalyzer` | `PDSimulator` 的消息交换、GoodCRC/CRC 注入、trace | CC 电平、BMC 波形、SOP*/EOP、tSenderResponse 的 µs 级时间戳、真实 GoodCRC 方向 |

`ElectronicLoad.read()` 的 `min(self.set_ma, contract_i_ma, cable_limit_ma)` 很关键：它把「负载想拉多少」「PD 合同允许多少」「线缆允许多少」三者取最小值。自检输出 `Load 3A + cable 3A limit -> vbus=20000mV ibus=3000mA` 表示模型确实钳住了电流。真实台架里，还要用示波器和功率计确认线缆压降、负载瞬态和实际电流；这里的 `vbus=20000mV` 是理想值，不代表端子电压真的没有跌落。

`ProtocolAnalyzer` 只是包了一层 `PDSimulator`（`code/28_automation_hil.py`）：

```python
class ProtocolAnalyzer:
    def __init__(self, pdos, *, drop_goodcrc=(), bad_crc=()):
        self.pdos = list(pdos)
        self.faults = {"drop_goodcrc": tuple(drop_goodcrc), "bad_crc": tuple(bad_crc)}
        self.sim = PDSimulator(self.pdos, **self.faults)
        self.capture: list[str] = []
    ...
    def stats(self) -> dict:
        return {"tx": self.sim.tx_index, "retries": self.sim.retries,
                "hard_resets": self.sim.hard_resets, "soft_resets": self.sim.soft_resets}
```

它把「抓包」简化成 `self.sim.trace`，把「统计」简化成四个计数器。真实协议分析仪会给出带时间戳的 SOP/SOP'/SOP'' 帧、CRC、GoodCRC、重试和时序，且要解决探头衰减、触发、存储深度和时钟同步问题。`PDSimulator` 的 `trace` 适合做状态机回归，不适合直接作为 USB-IF 认证证据。

### 3. 仪器自检：先证明仪器和故障注入本身可信

自动化测试出问题时，最容易犯的错是先怀疑 DUT。真实 HIL 的第一条规则是：**先自检仪器，再测 DUT**。脚本的「仪器抽象自检」对应三个检查：

| 自检 | 模拟动作 | 实际输出 | 真实台架要补什么（`guided`） |
|---|---|---|---|
| PSU dropout | `psu.inject("dropout")` | `vbus=0mV` | 示波器确认输出真的掉到 0、放电时间、DUT 重启行为 |
| PSU OVP glitch | `psu.inject("ovp_glitch")` | `vbus=31200mV` | 确认 1.3× 电压设置安全、限流、DUT 硬件 OVP 不被损坏、急停有效 |
| 负载限流 | `load.set_ma=3000` + 线缆 3A | `vbus=20000mV ibus=3000mA` | 确认 CC 模式、最小电压、线缆压降、负载瞬态和实际电流 |
| 协议分析仪 | `drop_goodcrc`/`bad_crc` | 注入后产生重试/Hard Reset | 确认探头连接、CC 触发、时间戳、GoodCRC 过滤器和循环触发 |

真实仪器自检还应该包括：输出 off 检查、电压/电流零点与增益校准、负载短路保护、VBUS 放电时间、e-marker 仿真器存在性、协议分析仪 loopback。每次 CI 运行记录仪器序列号、校准日期、夹具版本、固件 hash 和测试日期；否则不同批次的结果不可比较。

### 4. 九项回归各自在验证什么

| 用例 | 关键输入/注入 | 判定 | 真实输出 |
|---|---|---|---|
| `attach_fixed20` | 65W PDO 表，Request PDO#4 3.25A | 合同为 20V/3.25A，tx=4 | `PASS ... contract=fixed pdo#4 20000mV/3250mA tx=4` |
| `pps_9v3a` | 100W PDO 表，PPS PDO#5 9V/3A | PPS 合同 9V/3A，retries=0 | `PASS ... contract=pps pdo#5 9000mV/3000mA retries=0` |
| `goodcrc_retry` | `drop_goodcrc=(2,)` | 重试 1 次成功，无 Hard Reset | `PASS ... retries=1 hard_resets=0` |
| `goodcrc_exhaust` | `drop_goodcrc=(2,3,4)` | 请求失败，Hard Reset=1 | `PASS ... ok=False hard_resets=1` |
| `ocp_trip_latch` | 3600mA 持续 6 个 1ms 采样 | 5ms 去抖后 OCP 锁存，新实例上电清除 | `PASS ... trip=OCP latched=True power_cycle_clear=True` |
| `ovp_injection` | PSU 输出 1.3×=31200mV | 6 个采样后 OVP 跳闸，reset PSU 后锁存仍在 | `PASS ... psu=31200mV trip=OVP` |
| `cable_3a_limit` | 100W 档 + laptop_100w + 3A 线 | 合同被钳到 20V/3A，`limited_by_cable=True` | `PASS ... contract=fixed pdo#4 20000mV/3000mA cable_limited=True` |
| `thermal_derate` | 20V/5A、45°C、Rth=18°C/W、Vin=27V | Tj>=95 且 derate<1 | `PASS ... tj=245.0C derate=0.0 eff=0.9` |
| `soft_reset` | 20V/3.25A 后 `soft_reset("sink")` | 合同保持，soft_resets=1 | `PASS ... contract=fixed pdo#4 20000mV/3250mA soft_resets=1` |

几个容易读错的细节：

- **`tx=4` 不是四帧波形**。它统计的是 `PDSimulator._exchange` 的消息发送次数（Source_Capabilities、Request、Accept、PS_RDY），不包括单独列出的 GoodCRC 回复。真实抓包中你会看到更多帧，且一秒内的时间戳会落在不同阶段。
- **`goodcrc_retry` 的重试是协议重试，不是测试用例重跑**。`PDSimulator` 在 `_exchange` 里对同一条消息最多重发 `max_retries + 1` 次；这里 `max_retries=2`，所以一次丢失后重发成功，`retries=1`、`hard_resets=0`。
- **`goodcrc_exhaust` 的 `ok=False` 是预期结果**。当 `drop_goodcrc=(2,3,4)` 让同一条 Request 的发送机会全部丢失，代码会执行 `_hard_reset()`，把合同清空并回到 5V。测试断言 `not r.ok and hard_resets == 1`，验证的是「失败要收敛到 Hard Reset」，不是「必须协商成功」。
- **OCP 的判定顺序**在 `ProtectionMonitor._classify()` 里：先看 SCP（`vbus <= 500mV` 且 `ibus >= 500mA`），再看 OVP、OCP、UVP、OTP。3600mA 高于默认 `ocp_ma=3300`，持续 5ms 才锁存。真实产品要看比较器/ADC 采样、去抖、熔断和限流环路谁先动作，不能只看固件变量。
- **`thermal_derate` 的 245°C 是危险信号，不是通过理由**。`PowerStage` 用 `Tj = ambient + P_loss × Rth`，在 `rth=18°C/W`、100W 输出、90% 效率时损耗约 11.11W，`45 + 11.11×18 ≈ 245°C`，超过 `max_tj_c=125°C`，所以 `derate=0.0`。测试只断言 `tj >= 95` 且 `derate < 1`，因此 PASS。备案时应把它当作「需要重新设计热路径或触发 OTP」的反例，而不是可交付工况。

### 5. 保护去抖、锁存与恢复

`ProtectionMonitor` 默认阈值是 OVP 21500mV、UVP 4500mV、OCP 3300mA、OTP 110°C、SCP 500mV/500mA、`debounce_ms=5`。每次 `sample()` 累加异常持续时间，超过 5ms 才把 `ProtectionFault` 挂到 `tripped`；`ProtectionFault.latched` 默认 `True`，所以异常消失后不会自动恢复。

脚本里的 `c_ocp_trip_latch` 做了两件事：

1. 用 3600mA、60°C 连续喂 6 次 `dt=1ms` 的采样，确认 OCP 跳闸且 `latched=True`；
2. 新建一个 `ProtectionMonitor`，喂 1000mA 10 次，确认新实例不会继承旧锁存，于是 `power_cycle_clear=True`。

这里的「上电清除」是**新建 Python 对象**的语义，不是硬件自动恢复。真实充电器的 OTP/OVP 锁存通常要求断电、放电、冷却到滞回阈值以下，再重新上电或收到明确的清除命令；并且要把故障原因写入 NVM/日志。不要把「新建对象就清」直接翻译成「软件里把 `tripped=None` 就完事」——那会绕过安全锁存。

OVP 用例同理：`c_ovp_injection` 让 PSU 输出 31200mV，喂 6 次保护采样，确认 `OVP`；随后 `h.psu.reset()` 只把 PSU 恢复，保护器仍然锁存。真实测试要确认 OVP 后栅极关断、VBUS 放电、负载和线缆不承受过压，并记录放电时间。

### 6. Soft Reset 与 Hard Reset 不是一回事

`soft_reset("sink")` 在 `PDSimulator` 中会发送 Soft Reset、复位双方 Message ID 为 0、对端回 Accept，并保留当前功率合同；所以输出 `contract=fixed pdo#4 20000mV/3250mA soft_resets=1`。Hard Reset 则会清空合同、回到 5V、状态进入 `SRC_DISABLED`，并增加 `hard_resets`。

这给自动化测试一个重要的断言模式：

- 偶发协议错误应尽量通过重试恢复，避免误触发 Hard Reset；
- 连续错误达到上限时必须 Hard Reset，不能无限重试；
- Soft Reset 不应把设备合同意外清成 5V；
- Hard Reset 后必须重新 attach/协商，不能沿用旧合同。

### 7. CI 五级门禁与六条通过判据

脚本打印的 CI 流程覆盖从静态检查到发布报告的五层（`code/28_automation_hil.py`）：

| 阶段 | 内容 | 门禁 | 本章脚本是否真正执行 |
|---|---|---|---|
| `1_lint_type` | ruff + mypy/pyright | 静态 0 错误 | 否，只打印 |
| `2_unit` | `pd_core`/practice 测试 + 6 个脚本 smoke | 100% 通过 | 否，只打印 |
| `3_hil_smoke` | attach、20V/3.25A、PPS 9V/3A | 100% 通过 | 模拟用例覆盖核心路径，但未单独命名为 stage |
| `4_regression` | 全回归 + 故障注入 | `critical_failures == 0` | 是，脚本运行 9 个用例并计算 |
| `5_report` | 发布报告 + 与基线 diff | 无 >5% 时序/效率回退 | 否，只打印 |

六条判据是：

```text
criterion 1: critical cases 100% pass（attach/fixed/PPS/GoodCRC/OCP/OVP）
criterion 2: GoodCRC retry: retries <= 1 且 hard_resets == 0
criterion 3: GoodCRC exhaust: hard_resets == 1 且无失控重试
criterion 4: 握手时序满足 tSenderResponse / tPSTransition 预算
criterion 5: 标称用例无非预期 OVP/OCP/OTP 跳闸
criterion 6: 65W 效率 >= 90%，待机 <= 50mW（设计目标）
```

要特别区分「打印出来」与「被测到」：

- 判据 1 由 6 个 critical 用例覆盖；判据 2/3 由 `goodcrc_retry`/`goodcrc_exhaust` 覆盖。
- 判据 4 需要带时间戳的协议分析仪或真实 HIL 记录 `tSenderResponse`、`tPSTransition`；本章的 `PDSimulator` 不带 µs 级时间戳。
- 判据 5 需要每个标称用例都挂保护监控并断言无意外跳闸；本章没有为 `attach_fixed20`/`pps_9v3a` 显式创建保护监控。
- 判据 6 需要实际功率计/电子负载测 65W 效率和待机功耗；本章 `thermal_derate` 中的 `eff=0.9` 只是功率模型输出，不是 65W 整机效率，也没有待机电流测量。

因此，脚本的 `verdict=PASS` 是「9 个内存回归用例全部通过、critical_failures=0」，而不是「6 条产品判据全部通过」。这正是证据边界：模型 PASS 可以放行到下一层真实 HIL，但不能替代硬件签核。

## 进一步用法：把模型变成可用的 HIL 框架

### 1. 把夹具改进真实 pytest

把 `HILHarness` 包成 `conftest.py` 中的 `function` scope fixture，用 `yield` 在 teardown 时关输出、禁负载、清分析仪，并参数化每个 case（示意，不是本章脚本的实测输出）：

```python
@pytest.fixture(scope="function")
def hil_harness():
    h = HILHarness()
    h.psu.reset(); h.load.reset()
    try:
        yield h
    finally:
        h.teardown()
```

按风险分层：`pytest -m smoke` 只跑 attach/20V/PPS；`pytest -m regression` 跑故障注入；`pytest -m hardware` 才连接真实仪器。硬件用例没有仪器或安全联锁未就绪时应 skip/error，不能偷偷降级成模拟结果。

### 2. 真实 HIL 台架的推荐顺序（`guided`）

1. **断电检查**：PSU 输出 off、负载 disabled、DUT 电容放电、急停可触达。
2. **接线与仪器自检**：VBUS/GND、CC1/CC2、探头衰减、共地；PSU 输出 5V/20V/48V 和限流；负载 CC 1A/3A/5A；分析仪能抓 GoodCRC。
3. **烧录与 Smoke**：记录固件 hash，确认保护默认态；跑 attach、5V 默认、20V/3.25A、PPS 9V/3A。
4. **故障注入**：GoodCRC 丢弃、CRC 错误、dropout、OVP 毛刺、负载短路、过温；逐项验证保护、恢复和日志。
5. **热与长稳**：温箱/热电偶、soak、满载、反复插拔；记录 Tj、效率、纹波。
6. **Teardown 与证据**：关输出、关负载、放电、恢复夹具、保存 trace/波形/报告和仪器校准信息。

真实自动化通常通过 SCPI、USBTMC、GPIB、VISA 或厂商 SDK；无论哪种接口，都要有超时、限值、互锁和「通信失败即关闭输出」的 fail-safe。真实台架不要在没有限流的被测板上直接做短路测试。

### 3. 测试隔离与可重复性检查清单

- **状态隔离**：每例前后 reset PSU/负载/分析仪/保护器；清 fault/trace；复位 Message ID。
- **输入确定性**：固定 PDO、固定时间序列与采样次数；不用 `sleep` 或随机数驱动判定。
- **时间预算**：仪器操作有超时，协议重试有上限，测试总时长有上限。
- **证据与重复性**：保存失败 trace、读数、固件 hash、仪器型号/校准日期；关键回归重复 N 次统计 flaky rate，不靠失败重跑刷绿。

## 对比与取舍

### 模拟 HIL、真实 HIL 与认证测试

| 维度 | 模拟 HIL（本章） | 真实 HIL 台架（`guided`） | 认证/合规测试（`guided`） |
|---|---|---|---|
| 被测对象 | Python 策略机/模型 | 真实 MCU/功率板 + 固件 | 真实产品 + 标准测试设备 |
| 仪器 | 内存类 | 可编程 PSU、电子负载、协议分析仪、示波器、温箱 | USB-IF/安规实验室设备 |
| 协议保真度 | 消息级，无 CC/BMC 时序 | 真实 CC/BMC/VBUS，能看 GoodCRC/时序 | 规范一致性、互操作、异常注入 |
| 物理效应 | 无 | 有压降、瞬态、热、噪声、线缆 | 有，且按标准测量不确定度处理 |
| 速度/成本 | 毫秒级、便宜 | 分钟级、设备与夹具成本高 | 小时/天级、费用高 |
| 安全风险 | 低 | 中高，需限流/联锁/放电 | 高，需实验室安全流程 |
| 适合回答 | 状态机/判定逻辑是否正确 | 固件+硬件能否稳定跑到边界 | 产品能否通过规范/认证 |

### 仪器模型的边界

| 模型 | 能验证 | 不能替代 |
|---|---|---|
| PSU dropout/OVP | 电压丢失/过压触发后的状态机分支 | 真实输出电容、放电曲线、过冲和硬件 OVP 响应 |
| 电子负载 short | 保护分类和限流逻辑 | 真实短路能量、MOSFET SOA、保险丝和线缆温升 |
| 协议分析仪 trace | 消息顺序、重试计数、Hard/Soft Reset | CC 电平、BMC 眼图、SOP 类型、µs 级 tSenderResponse |
| `ProtectionMonitor` | 去抖/锁存/分类顺序 | 比较器延迟、ADC 采样抖动、硬件关断路径 |
| `PowerStage` | 损耗/Tj/降额的分支逻辑 | 真实 Rth、热点、风道、电感饱和、EMI 与热瞬态 |

## 踩雷集锦

1. **把 `verdict=PASS` 说成「6 条判据全部通过」。**
   本章 `PASS` 只由 9 个用例的 `pass` 和 `critical_failures` 计算；时序、标称保护无跳闸、65W 效率和待机功耗并没有被脚本完整测量。报告里要分别写「模拟回归 9/9」与「真实 HIL 待测项」，不要把两者合并成一个结论。

2. **看到 `thermal_derate` PASS 就以为 245°C 可以接受。**
   该用例断言的是「Tj>=95 且 derate<1」，不是温度安全。245°C 已超过模型 `max_tj_c=125°C`，实际产品会提前 OTP/降功率。测试中的「通过」只说明分支逻辑可达，不能替代热设计。

3. **忘了在用例之间清故障、关输出或禁负载。**
   一个用例把 PSU 设成 31.2V，下一个用例却直接 attach，就会得到莫名其妙的 OVP 或损坏风险。模型里 `h.teardown()` 会 reset，真实 pytest 必须把清理放进 `finally`；真实台架还要放电 VBUS。

4. **把协议重试和测试重跑混为一谈。**
   `goodcrc_retry` 里的 `retries=1` 是 `PDSimulator._exchange` 对同一条 PD 消息的重发；CI 不应在测试失败后自动重跑用例直到变绿。后者会掩盖偶发时序/状态机问题，也无法证明重试上限和 Hard Reset 逻辑正确。

5. **把 `ProtocolAnalyzer` 的输出当作真实 CC 抓包。**
   内存模型没有 BMC 波形、CC 电平、SOP'、EOP 或 µs 时间戳。要证明 `tSenderResponse`、`tPSTransition` 和 GoodCRC 时序，必须用真实协议分析仪/示波器（`guided`）。

6. **在真实台架上用 OVP/短路注入却不做硬件兜底。**
   脚本里的 1.3× 毛刺只是整数乘法；真实 PSU 的 1.3× 输出可能超过 DUT/探头/线缆额定值。必须先设限流、限压、保险丝、急停和放电回路，再注入，且从低能量开始。

7. **只跑一次就宣称可重复。**
   单次 PASS 不能说明没有 flaky。真实 HIL 应在不同上电时序、温度、线缆和负载瞬态下重复；记录失败率和最坏值。模拟回归可以用固定输入验证确定性，但同样要避免 `random`、`sleep` 和未隔离的全局状态。

8. **把 Soft Reset 测成 Hard Reset，或反过来。**
   Soft Reset 保留合同、复位 Message ID；Hard Reset 清合同回 5V。两者的断言和失败处理完全不同。若测试只检查「最终还能通信」，就会漏掉合同被意外清空或设备掉到 5V 的问题。

## 进阶：再往深一层

### 1. 故障注入覆盖率与时间断言

给每个用例标注覆盖的故障模式，例如：GoodCRC 单次丢失→重试成功；GoodCRC 连续丢失→Hard Reset；CRC 错误→丢弃并重试；PSU dropout→UVP/重启；PSU OVP→锁存与放电；负载短路→SCP/OCP；3A/5A/EPR 线缆→裁剪或拒绝；高温→折返与 OTP。统计「注入类别 / 有断言捕获的类别」，比笼统说「做了 HIL」更有价值；覆盖率只相对故障模型，不代表全部真实失效。

本章 `PDSimulator` 只按逻辑顺序推进。要在 CI 中验证时序，可在 trace 中加单调时间戳，检查 `tSenderResponse`、`tPSTransition`、`tEnterEPR` 和 KeepAlive 窗口；真实 HIL 必须用协议分析仪的硬件时间戳，而不是主机 Python 的 `time.time()`。阈值要留 guard band：规范上限 33ms 时不能把断言卡在 32.999ms，要结合采样率和夹具延迟。

### 2. 证据包、安全边界与模型边界

一次发布回归保存：测试命令、提交/固件 hash、Python 依赖版本；仪器型号/序列号/校准日期/夹具版本；所有用例的 pass/fail、关键读数、trace；与基线的时延/效率/Tj/待机功耗 diff；失败用例的复现参数和原始波形。没有这些，半年后无法判断两次 PASS 是否同一条件。

真实 HIL 的风险不只在 DUT：48V、5A、短路能量、线缆/连接器发热、探头接地和急停都可能造成伤害。至少使用带限流/限压的可编程 PSU；负载设 OVP/OCP/OPP，短路用专用夹具和保险丝；48V/240W 前确认连接器、线缆、PCB 爬电距离和温升；脚本异常/超时默认关闭输出；人员知道急停位置且台架有放电指示。

以下结论不能由模拟 HIL 给出：CC/BMC 物理层、GoodCRC 时序、SOP 类型、眼图（要真实分析仪/示波器）；48V 前级、效率、热、EMI、浪涌、ESD、安规（要真实硬件和实验室，`guided`）；特定手机/笔记本兼容性（要真机矩阵和现场抓包）；认证（模拟只能预回归，不能替代 USB-IF/安规测试）。

## 动手练习

1. 跑 `28_automation_hil.py`，确认汇总行为 `total=9 pass=9 fail=0 pass_rate=100.0% critical_failures=0 verdict=PASS`。把 `drop_goodcrc=(2,)` 改成 `(2, 3)`，观察 `retries`/`hard_resets`，解释为什么不再满足判据 2。
2. 把 `c_goodcrc_exhaust` 的 `drop_goodcrc` 改成 `(2,)` 和 `(2,3)`，对比 `ok`、重试次数与 `hard_resets`，写出「一次丢失」和「连续丢失」的断言边界。
3. 把 `ProtectionMonitor(debounce_ms=5)` 改成 2 和 10，验证 6 个 1ms 采样何时跳闸；解释去抖时间与响应延迟的取舍。
4. 把 `thermal_derate` 的 `rth_c_per_w` 从 18 降到 4，观察 `tj_c`/`derate`；计算 Tj 不超过 95°C 的最大损耗，并说明为什么不能靠改参数宣称热设计通过。
5. 新增 `c_bad_crc_retry`：给 `ProtocolAnalyzer` 传 `bad_crc=(2,)` 断言重试成功、Hard Reset 为 0；再传 `(2,3,4)` 断言 Hard Reset。注意「预期失败」不是测试失败。
6. 写一个真实 pytest fixture 草图，保证每例结束后 `psu.reset()`、`load.reset()`、`analyzer.reset()`；再列出真实台架自检表（`guided`）和 6 条判据各自需要的证据。
## 本章重点整理

- 本章是**模拟 HIL**：PSU、电子负载、协议分析仪都是内存模型；它验证状态机和回归框架，不验证真实 CC/BMC、VBUS 瞬态、热、EMI 或安规。
- pytest 夹具模型的关键是 `function` scope、依赖链和 teardown：PSU 关输出、负载禁用、分析仪 reset、保护状态清理，避免跨用例污染。
- 仪器自检要先于 DUT 测试：dropout、OVP 毛刺、负载限流和协议注入都要先证明「故障真的注入到了」。
- 9 项回归输出为 `total=9 pass=9 fail=0 pass_rate=100.0% critical_failures=0 verdict=PASS`；`critical=True` 的 6 项无失败，verdict 还要求 9 项全过。
- 5 级 CI 是 lint/type → unit/smoke → HIL smoke → regression → report diff；6 条判据中，时序、标称无意外跳闸、65W 效率/待机不能由本章 9 个用例自动证明。
- 真实 PSU、电子负载、协议分析仪、温箱和 48V 台架必须按 `guided` 流程执行：安全联锁、校准、限流、放电和原始证据缺一不可。
- 故障注入要区分「偶发可恢复」与「耗尽后 Hard Reset」；Soft Reset 保合同，Hard Reset 清合同回 5V。

## 自我检核

- [ ] 能说出 `HILHarness`、`ProgrammablePSU`、`ElectronicLoad`、`ProtocolAnalyzer` 各自模拟了什么、没模拟什么。
- [ ] 能解释为什么夹具用 `function` scope，以及 teardown 至少要做哪四件事。
- [ ] 能复述 9 项回归的关键输入和通过判据，特别是 `goodcrc_retry` 与 `goodcrc_exhaust` 的区别。
- [ ] 能解释 `tx=4`、`retries=1`、`hard_resets=1`、`soft_resets=1` 的含义，不把它们混为帧数或测试重跑次数。
- [ ] 能说明为什么 `thermal_derate` 的 `tj=245.0C` 是反例，以及 6 条判据中哪些没有被本章脚本真正测量。
- [ ] 能画出真实 HIL 的安全测试顺序，并说出哪些动作需要急停、限流、放电或校准（`guided`）。

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF：读 Policy Engine、GoodCRC/重试、Soft/Hard Reset、定时器和合规测试；本章的 `tSenderResponse`、`tPSTransition` 和重试上限最终以规范为准。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF：读 CC 检测、DRP、e-marker、3A/5A 和 EPR 线缆要求；HIL 线缆矩阵不能只靠改 Python 布尔值。
- **[pytest 官方文档](https://docs.pytest.org/en/stable/)** — pytest：读 fixtures、scope、yield teardown、parametrize、markers 和测试隔离；把本章 `PYTEST_FIXTURES` 落成真实骨架。
- **[Chromium EC USB PD Source](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC：对照 PD 消息、定时器和重试定义，理解 `pd_core.py` 的教学简化。
- **[USB-IF Compliance](https://www.usb.org/compliance)** — USB-IF：查看 PD/Type-C 合规测试项目；把内部 HIL 和正式认证区分开。
- **《Making Embedded Systems》**（Elecia White，O'Reilly，2nd ed. 2023）：读测试、调试、仪器、功耗与工程流程章节，补上可持续的测试工程习惯。

## 下一章

自动化回归把兼容性和故障注入固定下来后，下一步进入真实的多口系统：当第二个口插入时，65W 共享功率级如何重新协商、如何热折返、DRP 如何切换角色。

→ [练习 D：兼容性矩阵与故障注入](./practice-d-compat-test.md)
