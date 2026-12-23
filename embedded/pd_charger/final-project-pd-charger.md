# Final Project — 端到端 PD 充电器：从 CC 引脚到 240W EPR 的 11 个场景

> **目标**：把全课 70% 以上的核心概念串成一个可运行、可回归的 PD 充电器仿真器；给定 11 个真实风格场景（固定档、PPS、AVS、48V EPR、线缆降级、GoodCRC 重试、Hard Reset 恢复、OVP 安全态、热降额、传统 QC 回退、多口分配），输出可解释的合同、功率、结温、电池与安全状态，并用 `pytest` 锁住行为。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4）、pytest 9.2.0。完整脚本：[`code/final_pd_charger.py`](./code/final_pd_charger.py)，测试：[`code/final_test.py`](./code/final_test.py)。

## 为什么做这个 Final？

前面的章节和练习都是「单点能力」：

- 练习 A 证明你会 PD 消息、PDO/RDO、GoodCRC 重试与线缆限制；
- 练习 B 证明你会功率级、CC/CV、保护、热降额与多口；
- 练习 C 证明你能在 QEMU Cortex-M3 上跑裸机 PD Source；
- 练习 D 证明你能做兼容矩阵与故障注入。

但真实岗位不会只给你一个单点题。面试官会说：

> 「做一个 65W 双口充电器，支持 PD Fixed/PPS，兼容一台 100W 笔记本和一台 Android 手机；线缆只有 3A 的时候怎么办？手机要 9V PPS，笔记本要 20V/5A，但 65W 总预算不够，怎么分配？如果 GoodCRC 丢了、如果 OVP 了、如果环境 45°C，系统应该怎么表现？」

这个 Final 就是回答这类问题的**端到端仿真**。它不模拟真实 PCB/CC 波形，而是把协议、功率、保护、兼容和策略放在同一个场景框架里，让你能：

1. 用命令复现每一个场景；
2. 用 `pytest` 做回归；
3. 在面试/评审中拿输出当证据，讲清每个决策。

## 系统架构

```text
                    ┌────────────────────────────────────────┐
                    │        final_pd_charger.py             │
                    │  11 个场景 + FinalReport + CLI          │
                    └───────────────┬────────────────────────┘
                                    │
          ┌─────────────────────────┼──────────────────────────┐
          │                         │                          │
  ┌───────▼────────┐       ┌────────▼─────────┐      ┌─────────▼────────┐
  │  practice_d    │       │  pd_core         │      │  charger_power   │
  │  兼容/线缆/     │       │  PDO/RDO/状态机   │      │  功率/保护/电池/  │
  │  quirk 矩阵     │       │  GoodCRC/重试     │      │  多口分配        │
  └───────┬────────┘       └────────┬─────────┘      └─────────┬────────┘
          │                         │                          │
          └─────────────────────────┼──────────────────────────┘
                                    │
                        ┌───────────▼───────────┐
                        │  FinalReport(ok,info) │
                        │  SCENARIO ... PASS    │
                        └───────────────────────┘
```

关键设计：

- **不改底层模型**：Final 只组合 `pd_core`、`charger_power`、`practice_d_compat`，这样前面练习的回归仍然有效。
- **场景函数独立**：每个 `scenario_*()` 返回 `FinalReport`，便于单独运行、单独测试、单独讲解。
- **输出结构化**：`info` 字段尽量包含「协议、合同、功率、效率、结温、电池、安全状态、线缆限制、恢复情况」等可解释数据。
- **明确边界**：功率/温度/效率是参数化教学模型；真实产品必须用示波器、电子负载、协议分析仪和温箱验证（`guided`）。

## 11 个场景一览

| # | 场景 | 输入/目的 | 期望输出要点 |
|---|---|---|---|
| 1 | `normal_20v` | 65W 充电器 + 65W 笔记本 + 3A 线缆 | 20V 合同被线缆钳到 3A，60W，结温 61.1°C，`cable_limited=True` |
| 2 | `pps_charge` | 100W 充电器 + Android PPS 手机 + 3A 线缆 | PPS 11V/3A，33W，电池 CC 30 步到 60%，结温 44.9°C |
| 3 | `avs_adjust` | EPR 240W AVS PDO，请求 28.003V/5.010A | AVS 量化到 28V/5A，140W，结温 67.2°C |
| 4 | `epr_48v` | 240W 充电器 + EPR 笔记本 + 5A EPR 线缆 | 48V/5A，240W，输入 258.06W，结温 97.3°C |
| 5 | `cable_3a_fallback` | 100W 笔记本 + 3A 线缆 | PDO 5A 被线缆降为 3A，20V/3A，`cable_limited=True` |
| 6 | `goodcrc_retry` | 65W + 笔记本，注入 GoodCRC 丢失（第 2 条消息） | 重试后恢复，20V 合同成功 |
| 7 | `hard_reset_recovery` | 第一次 Request 连续 3 次 GoodCRC 丢失 | 首次失败并 Hard Reset；重新 attach 后 5V/1.5A 恢复，状态 `SRC_READY` |
| 8 | `ovp_safe_state` | 22.5V 过压持续 5ms（`debounce_ms=5`） | 锁存 OVP，VBUS=0，`SAFE_STATE` |
| 9 | `thermal_derate` | 45°C、Rth=18°C/W、请求 20V/5A | 二分降额到 1847mA，36.94W，结温 95.0°C |
| 10 | `legacy_qc` | 只有 QC3 的传统手机 + 无 PD 充电器 | 回退 QC3 9V/2A，`fallback=True` |
| 11 | `multi_port` | 65W 双口：笔记本 65W + 手机 20W | 49W + 16W = 65W |

## 实测输出

运行全部场景：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/final_pd_charger.py
```

实测输出（2026-12-23）：

```text
SCENARIO normal_20v           PASS {'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3000mA', 'p_out_w': 60.0, 'eff': 0.93, 'tj_c': 61.1, 'cable_limited': True}
SCENARIO pps_charge           PASS {'protocol': 'PD PPS', 'contract': 'pps pdo#5 11000mV/3000mA', 'p_out_w': 33.0, 'tj_c': 44.9, 'battery_mode': 'CC', 'battery_soc': 60.0, 'battery_steps': 30}
SCENARIO avs_adjust           PASS {'pdo': 'EPR AVS 15000-48000mV PDP=240W', 'avs_request': (28000, 5000), 'p_out_w': 140.0, 'eff': 0.93, 'tj_c': 67.2}
SCENARIO epr_48v              PASS {'protocol': 'PD Fixed', 'contract': 'fixed pdo#7 48000mV/5000mA', 'p_out_w': 240.0, 'p_in_w': 258.06, 'eff': 0.93, 'tj_c': 97.3}
SCENARIO cable_3a_fallback    PASS {'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3000mA', 'cable_limited': True, 'notes': ['clamp 20000mV PDO 5000->3000mA by cable']}
SCENARIO goodcrc_retry        PASS {'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3000mA', 'recovered': True}
SCENARIO hard_reset_recovery  PASS {'first_ok': False, 'first_hard_resets': 1, 'recovery_contract': 'fixed pdo#1 5000mV/1500mA', 'state': 'SRC_READY'}
SCENARIO ovp_safe_state       PASS {'fault': 'OVP', 'latched': True, 'vbus': 0, 'state': 'SAFE_STATE'}
SCENARIO thermal_derate       PASS {'requested_ma': 5000, 'derated_ma': 1847, 'p_out_w': 36.94, 'tj_c': 95.0, 'derate': 0.998}
SCENARIO legacy_qc            PASS {'protocol': 'QC3', 'contract': 'legacy QC3 9000mV/2000mA', 'fallback': True}
SCENARIO multi_port           PASS {'allocation_w': {'laptop': 49.0, 'phone': 16.0}, 'total_w': 65.0, 'limit_w': 65.0}
FINAL SUMMARY scenarios=11 pass=True
```

单场景运行：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/final_pd_charger.py --scenario thermal_derate
```

## 结果字段速读

输出里每个字段都对应一个可验证的物理量或状态，读输出时按这个顺序核对：

| 字段 | 来自哪一层 | 单位/取值 | 什么时候该怀疑它 |
|---|---|---|---|
| `protocol` | 协议/兼容层 | `PD Fixed` / `PD PPS` / `QC3` | 与设备/profile 的偏好不符 |
| `contract` | 协议层 | `fixed pdo#4 20000mV/3000mA` | 索引、电压、电流任一与 PDO 表对不上 |
| `p_out_w` | 功率层 | W | 不等于 V×I 或超过 PDO 声称功率 |
| `p_in_w` | 功率层 | W | 小于 `p_out_w`（效率不可能 >1） |
| `eff` | 功率层 | 0–1 | 不在 0.85–0.95（本模型固定 0.93） |
| `tj_c` | 热层 | °C | 低于环境温度或高于 `derate_tj_c` 却未降额 |
| `cable_limited` | 线缆层 | bool | 3A 线 + 5A PDO 却为 False |
| `recovered` / `first_hard_resets` | 故障注入 | bool / int | 丢 1 次 GoodCRC 就 Hard Reset，或丢 3 次没触发 |
| `fault` / `latched` | 保护层 | 名称 / bool | 尖峰误跳或持续故障不锁存 |
| `fallback` | 兼容层 | bool | PD 失败却没有回退路径 |
| `allocation_w` | 多口策略 | dict | 各口之和超过总预算，或某口低于最小值 |

`FINAL SUMMARY scenarios=11 pass=True` 是最终门禁；只要某一行不是 `PASS`，先看该场景 `ok` 的判断条件（在 `final_pd_charger.py` 的 `scenario_*` 函数里），再对照上表定位字段。

## 场景拆解：每个数字怎么来的

### 1. `normal_20v`：线缆先于 PDO 生效

- 充电器是 65W，PDO 表包含 20V/3.25A。
- 但线缆是 3A（无 e-marker 或 rated 3A），`practice_d_compat._effective_pdos` 把 20V PDO 从 3.25A 钳到 3A，生成注释 `clamp 20000mV PDO 5000->3000mA by cable`，并把 `limited_by_cable=True` 记录在结果里。
- 合同为 20V/3A = 60W；`PowerStage(vin=24V)` 算得效率 0.93、损耗约 4.52W、结温 61.1°C（低于 95°C 降额阈值）。
- 这说明：**PDO 表是「充电器声称的能力」，合同是「充电器 + 线缆 + 设备交集后的结果」**。

### 2. `pps_charge`：PPS 调压 + 电池 CC

- 100W 充电器 PDO #5 是 PPS（3.3–21V/3A）；Android 手机 prefer_pps，请求 11V/3A。
- 合同为 PPS 11V/3A = 33W，结温 44.9°C。
- 电池从 30% 开始，以 60s/步跑 30 步（共 30 分钟），仍在 CC 模式，最终 SOC 60.0%。注意这里电池电压上限被设成 `max(voltage_mv, 4200)`，因为单节电芯不能承受 11V；这是教学简化，真实手机内部还有 buck/charge pump。
- 这说明：**PPS 是充电器按 20mV/50mA 调压，设备端再把它转换成电池充电电流**。

### 3. `avs_adjust`：AVS 100mV/50mA 量化

- EPR AVS PDO 范围 15–48V，PDP 240W。
- 请求 28003mV/5010mA → `quantize_avs` 向下取整到 28000mV/5000mA（100mV/50mA 步进）。
- 28V × 5A = 140W；`PowerStage(vin=54V, Rth=4°C/W)` 结温 67.2°C。
- 这说明：**EPR AVS 的电压/电流步进比 PPS 粗，但功率更高，前级与热设计完全不同**。

### 4. `epr_48v`：240W 的真实代价

- 240W 充电器 + EPR 笔记本 + EPR 5A 线缆；PDO #7 48V/5A。
- 输出 240W；效率 0.93 → 输入 258.06W，损耗 18.06W；`PowerStage(vin=54V, Rth=4°C/W)` 结温 97.3°C（超过 derate 阈值 95°C，模型给 `derate≈0.99`，接近临界）。
- 这说明：**240W 不是把 20V/5A 乘以 2.4 就行；需要 48V 级前级、更低热阻、EPR 线缆和更严格的保护**。

### 5. `cable_3a_fallback`：100W 笔记本 + 3A 线缆

- 100W 充电器 PDO 有 20V/5A；3A 线缆把电流钳到 3A。
- 合同 20V/3A = 60W，并记录 `notes`。
- 这说明：**线缆能力必须在选 PDO 之前参与裁剪**；否则会选到 5A 合同，设备端或线缆过流。

### 6. `goodcrc_retry`：丢 1 次 GoodCRC 的恢复

- `run_compat(..., drop_goodcrc=(2,))` 在消息 ID 2 上丢 GoodCRC，模拟物理层偶发错误。
- 协议层重试后成功，最终 20V 合同，`recovered=True`。
- 这说明：**偶发错误应该靠重试恢复，不应直接 Hard Reset**。

### 7. `hard_reset_recovery`：连续失败后的恢复路径

- 用 `PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2,3,4))` 让第一次 Request 的三次尝试都丢 GoodCRC。
- 结果 `first.ok=False`、`first.hard_resets=1`；这是规范/模型要求的 Hard Reset。
- 然后重新 attach，走 5V/1.5A 安全合同，最终状态 `SRC_READY`。
- 这说明：**Hard Reset 不是「死机」，而是恢复流程的一部分；重新连接后先给 5V，再重新协商**。

### 8. `ovp_safe_state`：5ms 去抖与锁存

- `ProtectionMonitor(debounce_ms=5)` 连续采样 22.5V（超过 21.5V OVP 阈值）。
- 第 5 次采样才跳闸（不是第 1 次），`fault=OVP`、`latched=True`；输出 `vbus=0`、`state=SAFE_STATE`。
- 这说明：**硬件比较器可以快，但软件确认要去抖；跳闸后必须锁存并进入安全态，不能自动重启打火**。

### 9. `thermal_derate`：二分找可持续电流

- 45°C 环境、Rth=18°C/W、20V/5A 请求，原始结温 180.5°C，远超 125°C。
- 二分找 `tj_c <= 95°C` 的最大电流，得到 1847mA、36.94W、结温 95.0°C、`derate≈0.998`。
- 这说明：**热降额是闭环策略，不是简单「减半」；它要结合环境温度、热阻和当前负载求解**。

### 10. `legacy_qc`：PD 不通时的回退

- `legacy_only` 充电器 + `legacy_phone`（只支持 QC3），没有 PD 合同。
- `run_compat` 回退到 `QC3 9000mV/2000mA`，`fallback=True`。
- 这说明：**传统快充回退必须有明确优先级与超时，不能在 PD 成功后继续拉 D+/D-**。

### 11. `multi_port`：65W 双口的分配

- 总预算 65W，笔记本请求 65W、手机请求 20W。
- `allocate_power` 先各保 5W，再按需求比例分剩余 55W：笔记本 60W 需求、手机 15W 需求 → 4:1 → 44W/11W，最终 49W/16W。
- 这说明：**多口分配是策略问题；真实产品还要考虑端口优先级、PDO 档位对齐、线缆限制和热折返**。

## 关键实现代码与设计理由

Final 不是把前面练习复制粘贴，而是把「协议 → 线缆 → 功率 → 保护 → 多口」串成同一条可验证链路。下面四段代码是核心。

### 1. 统一入口：场景表 + `FinalReport`

```python
SCENARIOS = [
    "normal_20v", "pps_charge", "avs_adjust", "epr_48v",
    "cable_3a_fallback", "goodcrc_retry", "hard_reset_recovery",
    "ovp_safe_state", "thermal_derate", "legacy_qc", "multi_port",
]

@dataclass
class FinalReport:
    scenario: str
    ok: bool
    info: dict

    def line(self) -> str:
        state = "PASS" if self.ok else "FAIL"
        return f"SCENARIO {self.scenario:<20} {state} {self.info}"
```

**设计理由**：测试、CLI、报告共用 `DISPATCH`，避免「脚本输出一套、测试断言另一套」。`info` 既给人读，也给 pytest 断言，不在日志里藏关键数字。

### 2. 协议 + 线缆 + 设备：先求交集再算功率

```python
def scenario_normal_20v() -> FinalReport:
    r = _run_compat("65w", "laptop_65w", "c3a")
    ps = _ps_for(r.voltage_mv) if r.ok else _ps_for(5000)
    op = ps.operate(r.voltage_mv, max(1, r.current_ma))
    ok = r.ok and r.voltage_mv == 20000 and r.current_ma == 3000 and r.limited_by_cable
    ...
```

**设计理由**：`r` 来自 `practice_d_compat.run_compat`，已经完成「充电器 PDO × 设备偏好 × 线缆限制 × quirk」的选合同。Final 不重复实现选合同，只在交集结果上做功率/热计算。注意 `max(1, r.current_ma)`：失败场景下电流可能为 0，避免除零或异常。

### 3. 故障语义：偶发丢包 vs 连续丢包

```python
def scenario_hard_reset_recovery() -> FinalReport:
    bad = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2, 3, 4))
    assert bad.attach()
    first = bad.request_fixed(4, 3250)      # 3 次重试都丢 -> Hard Reset
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(1, 1500)        # 重新 attach 后 5V 安全合同
    ok = (not first.ok) and first.hard_resets == 1 and res.ok and res.contract.voltage_mv == 5000
```

**设计理由**：`drop_goodcrc=(2,)` 与 `(2, 3, 4)` 分别模拟「偶发丢 1 次」和「连续丢 3 次」。前者应恢复，后者应进入 Hard Reset；恢复路径用重新 attach + 5V PDO，证明系统不是死机而是回到安全态。

### 4. 热降额与多口预算：二分 + 先保底再按比例

```python
hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
lo, hi = 0, 5000
while lo < hi:
    mid = (lo + hi + 1) // 2
    if hot.operate(20000, mid)["tj_c"] <= hot.derate_tj_c:
        lo = mid
    else:
        hi = mid - 1
```

**设计理由**：二分搜索不依赖效率/降额的分段解析式，只依赖 `tj_c` 随电流单调上升。多口则调用 `allocate_power(65.0, [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)])`，策略是「先保最小、再按缺口比例」，总输出永远不会超过预算。

## 代码结构：为什么这样组织

```python
SCENARIOS = [
    "normal_20v", "pps_charge", "avs_adjust", "epr_48v",
    "cable_3a_fallback", "goodcrc_retry", "hard_reset_recovery",
    "ovp_safe_state", "thermal_derate", "legacy_qc", "multi_port",
]

@dataclass
class FinalReport:
    scenario: str
    ok: bool
    info: dict

    def line(self) -> str:
        state = "PASS" if self.ok else "FAIL"
        return f"SCENARIO {self.scenario:<20} {state} {self.info}"

def run_scenario(name: str) -> FinalReport:
    return DISPATCH[name]()
```

- `FinalReport` 把「是否通过」和「可解释数据」分开：测试只断言关键不变量，报告则保留全部关键数值。
- `DISPATCH` 让 CLI、测试、报告共用同一入口，避免「文档里一套、脚本里另一套」。
- `_ps_for(voltage_mv)` 根据电压选择前级 bus 和热阻：>20V 用 54V/4°C/W（EPR 级假设），否则 24V/8°C/W（65W 级假设）。这是一个明确标注的教学假设，不是产品规格。
- `_battery_metrics()` 把协议合同转成电池曲线指标；`max(voltage_mv, 4200)` 是简化（单节电芯 4.2V 上限），真实系统有充电 IC/电荷泵。

## 测试与回归

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/final_test.py
```

实测结果：

```text
........                                                                 [100%]
8 passed in 0.04s
```

测试覆盖：

1. 全部 11 个场景 PASS，`FINAL SUMMARY scenarios=11 pass=True`；
2. `normal_20v` 合同为 20V/3A、60W、线缆限制；
3. `pps_charge` 为 PPS 11V/3A、33W、电池 CC；
4. `epr_48v` 为 48V/5A、240W、输入约 258W；
5. `cable_3a_fallback` 记录 5A→3A 的 clamp 注释；
6. `goodcrc_retry` 与 `hard_reset_recovery` 的恢复语义；
7. `ovp_safe_state` 的 OVP 锁存与安全态；
8. `thermal_derate`、`legacy_qc`、`multi_port` 的边界。

## 测试断言详解

`final_test.py` 只有 8 个测试函数，但每个都锁定了不同层次的不变量：

| 测试 | 断言的核心不变量 | 失败时说明什么 |
|---|---|---|
| `test_all_scenarios_pass` | 11 个场景 `ok=True` | 某场景的入口条件或期望值被改坏 |
| `test_normal_20v_metrics` | contract 为 20V/3A、60W、线缆限制、Tj<95°C | 线缆裁剪或功率计算回归 |
| `test_pps_and_avs_metrics` | PPS 11V/3A + 电池 CC；AVS 量化(28000,5000) + 140W | PPS/AVS 量化或电池路径回归 |
| `test_epr_240w` | 48V/5A、240W、Pin>240W | EPR 合同或效率模型回归 |
| `test_fault_scenarios` | OVP 安全态、Hard Reset 后 5V 恢复、1847mA/95°C | 故障去抖、重试或热降额回归 |
| `test_compat_and_multiport` | 3A 线裁剪、QC3 回退、65W 分配且笔记本>手机 | 兼容回退或多口策略回归 |
| `test_deterministic` | 连续两次运行 `info` 完全相等 | 引入了随机数/时间/全局可变状态 |
| `test_invalid_scenario` | 未知场景名抛 `KeyError`/argparse 错误 | CLI 校验或 `DISPATCH` 不一致 |

一个有用的习惯：**先用 `-x` 让 pytest 在第一个失败停住**，再看 `r.info` 的完整字典。失败通常是「一个字段差一点」，例如 `tj_c=95.1` 而不是 `<=95.0`，这时先检查二分返回的是 `lo` 还是 `hi`，而不是放宽断言。

## 如何扩展到真实项目

这个 Final 是「主机侧模型」，要落到产品还需要：

1. **协议层**：把 `pd_core` 的编解码翻译成 C（参考 Ch 20 的 `pd_protocol_host.c`），接到真实 TCPC（FUSB302/STM32 UCPD 等）。
2. **功率级**：把 `PowerStage` 的参数换成真实 buck-boost/反激的器件参数，用示波器和电子负载测效率/纹波/瞬态。
3. **保护**：把 `ProtectionMonitor` 的阈值换成你的采样链路（分压/分流/运放/ADC）和法规要求，加入硬件比较器、软启动、打嗝/锁存策略。
4. **MCU**：把状态机放进 Cortex-M 裸机/RTOS 事件循环（Ch 16–22），确保 27ms 内响应、看门狗、I2C 超时恢复。
5. **兼容性**：把 11 个场景扩展成设备×线缆×充电器矩阵（练习 D/Ch 25），加入真机 quirk 与回归。
6. **HIL/自动化**：用可编程电源、电子负载、协议分析仪跑 Ch 28 的 HIL 框架，把结果纳入 CI/产测。

## 11 场景断言条件与失败模式

把每个场景的 `ok` 条件拆开看，调试时就不必盲猜：

| 场景 | 场景内 `ok` 的关键条件 | 最常见失败模式 |
|---|---|---|
| `normal_20v` | 20V/3A、`cable_limited=True` | 忘记用 3A 线，或线缆裁剪没生效 |
| `pps_charge` | `protocol=PD PPS`、11V、电池 CC | 设备偏好被固定 PDO 抢先匹配 |
| `avs_adjust` | 量化结果 `(28000, 5000)`、140W | AVS 步进写成 20mV/50mA 而不是 100mV/50mA |
| `epr_48v` | 48V/5A、240W | EPR 线/设备能力未开启，降级到 20V |
| `cable_3a_fallback` | 5A PDO 被钳到 3A、notes 有 clamp | 只检查 `ok`，漏掉 `cable_limited` |
| `goodcrc_retry` | 丢 1 次后恢复、20V 合同 | 重试计数把首次也算成失败 |
| `hard_reset_recovery` | 首次失败 + 1 次 Hard Reset + 5V 恢复 | 丢包序列与 Request 次数错位 |
| `ovp_safe_state` | OVP、锁存、`SAFE_STATE` | 去抖次数不够，8 次采样未触发 |
| `thermal_derate` | 1847mA、36.94W、Tj≤95°C | 二分上界错或比较用了 `<` 而非 `<=` |
| `legacy_qc` | QC3 9V/2A、`fallback=True` | 兼容层没有 legacy 分支 |
| `multi_port` | 合计 65W、笔记本≥45W | 分配前没先扣最小保证 |

## 端到端排障路径

当你修改了模型或场景、导致 Final 不再全绿时，按下面的顺序排查，通常 5 分钟内能定位：

1. **先跑单场景**：`python final_pd_charger.py --scenario <name>`，确认是单个场景失败还是全部失败。
2. **再看 `info` 字典**：对照「结果字段速读」表，找出第一个不合理的字段；不要只看 `PASS/FAIL`。
3. **回到输入**：检查 `_run_compat` 的 charger/device/cable 名称，以及 `drop` 注入的序号。
4. **回到中间层**：若 `contract` 不对，先跑 `practice_d_compat.py --scenario ...`；若 `tj_c` 不对，先跑 `practice_b_charger.py --scenario thermal_limit`。
5. **检查状态污染**：本课模型应为纯函数/独立对象；如果连续运行结果不同，搜索模块级可变变量或随机数。
6. **跑全量回归**：`pytest -q embedded/pd_charger/code/*_test.py`，确认没有连带破坏其他练习。
7. **对照文档输出**：如果只有某一行数字变了，确认是你有意改参数，而不是浮点/四舍五入的偶然差异；有意改动要同步更新本章「实测输出」与测试断言。

一个真实项目中，这套路径对应「单测 → 模块回归 → 系统回归 → 文档/规格同步」；在面试里讲清这套路径，比只报「11/11 通过」更能体现工程能力。

## 面试中怎么讲这个项目

用 STAR 结构：

- **Situation**：需要一个 65W/100W/240W PD 充电器协议与功率联合仿真，覆盖 PPS/AVS/EPR、线缆、保护、热和多口。
- **Task**：在无硬件条件下先把协议、功率、兼容、安全状态跑通，形成可回归的测试基线。
- **Action**：实现 `pd_core`（CRC/BMC/Header/PDO/RDO/状态机）、`charger_power`（功率/保护/电池/多口）、兼容矩阵与 11 场景 Final；用 pytest 锁定 54+ 项测试；QEMU 跑裸机 PD Source。
- **Result**：11/11 场景 PASS；能定量解释线缆 3A 降级、GoodCRC 重试/Hard Reset、OVP 锁存、45°C 下 1847mA 热降额、240W 97.3°C 结温等关键行为。

常见追问：

- 「为什么 `normal_20v` 是 60W 而不是 65W？」→ 3A 线缆把 20V/3.25A 钳到 3A。
- 「为什么 `hard_reset_recovery` 第一次失败？」→ Request 的 3 次重试都丢 GoodCRC，触发 Hard Reset；重新 attach 后用 5V 安全合同恢复。
- 「为什么 `ovp_safe_state` 不是立刻跳？」→ 软件去抖 5ms，避免尖峰误触发；跳闸后锁存到 `SAFE_STATE`。
- 「为什么 240W 结温 97.3°C 就接近降额？」→ 效率 0.93、损耗 18.06W、Rth=4°C/W、环境 25°C；热设计是 240W 的核心约束。

## 高频追问 FAQ

**Q1：为什么 `normal_20v` 的输出是 60W，而充电器标称 65W？**
A：`65w` 充电器的 20V PDO 是 3.25A，65W 是满档；但场景插入的是 `c3a` 线缆，线缆把 20V PDO 钳到 3A，所以最终合同 20V/3A=60W，并标记 `cable_limited=True`。这正是「标称功率 ≠ 实际合同」的典型案例。

**Q2：`pps_charge` 里 11V 给单节电池充电，不会过充吗？**
A：会，如果直连。模型里 `_battery_metrics` 用 `max(voltage_mv, 4200)` 表示电池端最大 4.2V，并用 `min(current_ma, 3000)` 限制充电电流；11V 是 USB 侧合同，真实手机内部还有 buck/电荷泵把电压降到电芯电压。这个函数是教学简化，不是充电 IC 模型。

**Q3：既然有 OVP，为什么是 5ms 后才跳，而不是立刻？**
A：软件采样链会看到负载阶跃/插拔尖峰，立即跳会误触发。`ProtectionMonitor(debounce_ms=5)` 要求连续 5ms 超阈值才锁存；这是「抗误触」和「响应速度」的折中。真实产品还会叠加硬件比较器做快速保护。

**Q4：热降额为什么是 1847mA 这么怪的数？**
A：因为它是二分搜索在整数 mA 上的最大可行值，不是查表来的。45°C、Rth=18°C/W 下，损耗 `(95-45)/18=2.78W`，反推输出约 36.9W，除以 20V 得 1.847A。任何参数变化都会改变这个值。

**Q5：Hard Reset 之后为什么恢复到 5V，而不是原来的 20V？**
A：规范要求 Hard Reset 后重新走连接/能力协商，最安全的恢复点是默认 5V 合同。恢复后设备可以再次发 Request 升压；本场景只验证「能回到 `SRC_READY` 并有安全输出」，不验证再次升压。

**Q6：`legacy_qc` 回退时，为什么 PD 成功就不能再碰 D+/D-？**
A：D+/D- 上的 QC/AFC 电压会干扰 USB 数据与 PD 状态；多协议控制器必须互斥。回退只发生在 PD 明确失败/超时之后，并且有优先级和冷却时间。

**Q7：多口为什么是 49W/16W，而不是按 65:20 分？**
A：先每口保 5W，剩余 55W 按缺口（60W:15W=4:1）分，得 44W/11W，加上保底就是 49W/16W。这样手机至少能充电，笔记本仍拿到大部分功率；真实产品还会考虑端口优先级和热折返。

**Q8：这个 Final 能直接拿去面试当「项目经验」吗？**
A：可以，但要诚实说明边界：协议/功率/热是参数化仿真，QEMU 只验证裸机结构，真实效率、温升、EMI、认证必须 `guided` 用仪器验证。面试官更看重你能否解释「为什么这样设计、怎么验证、哪些还没验证」。

## 参考实现文件地图

Final 依赖的模块和本课章节的对应关系如下，排障时可以直接跳转：

| 文件/模块 | 作用 | 对应章节/练习 |
|---|---|---|
| `code/pd_core.py` | CRC、BMC、Header、PDO/RDO、PDSimulator 状态机 | Ch 04–07、练习 A |
| `code/charger_power.py` | 功率级、保护、电池、多口分配 | Ch 10–12、练习 B |
| `code/practice_a_pd_sim.py` | `Cable` 能力模型 | 练习 A、Ch 08 |
| `code/practice_d_compat.py` | 设备/充电器画像、选合同、回退、故障注入 | 练习 D、Ch 25 |
| `code/final_pd_charger.py` | 11 个端到端场景与 CLI | 本章 |
| `code/final_test.py` | 8 个 pytest 断言 | 本章 |
| `code/practice_c_firmware/` | Cortex-M3 裸机 PD Source（QEMU） | Ch 16–18、练习 C |

阅读顺序建议：先看 `final_pd_charger.py` 的 `scenario_*` 和 `DISPATCH`，再顺着 import 往下读 `practice_d_compat.py` → `pd_core.py` / `charger_power.py`。不要从 CRC 表开始逐行啃，先建立「场景 → 合同 → 功率 → 断言」的主干。

## 踩雷集锦

1. **把 PDO 当合同**：PDO 只是 Source 声称的能力；线缆、设备偏好、PPS quirk 都会改变最终合同（`normal_20v` 从 3.25A 降到 3A）。
2. **忘了线缆先裁剪**：如果先选 5A PDO 再查线缆，可能已经给设备和线缆施加了过流；必须在选合同前裁剪能力。
3. **Hard Reset 后不重新协商**：Hard Reset 会清合同/掉 VBUS，必须重新 attach 并走 5V 默认，再按设备请求升压。
4. **OVP 去抖太短或太长**：太短会被尖峰误触发，太长会烧负载；本 Final 用 5ms，真实阈值要结合硬件比较器、TVS 和法规。
5. **热降额只按固定比例**：降额必须结合环境温度、Rth、效率曲线；45°C/Rth=18 时 100W 直接不可持续。
6. **把教学模型当实测**：本 Final 的结温/效率/电池曲线都是参数化假设；真机必须用示波器、电子负载、温箱、功率计验证（`guided`）。

## 一分钟验收清单

- 42 篇教材中的代码都能在 `embedded/pd_charger/code/` 找到；
- `pytest -q embedded/pd_charger/code/*_test.py` 全绿；
- `final_pd_charger.py` 输出 `FINAL SUMMARY scenarios=11 pass=True`；
- QEMU 三个镜像（正常、OVP、I2C 故障）都能给出预期输出；
- 你能不看文档讲清 11 个场景中任意 3 个的「输入 → 合同 → 功率/热 → 断言」；
- 你能指出哪些结论是实测、哪些只是参数化模型、哪些必须 `guided` 真机验证。

## 动手练习

1. 修改 `scenario_normal_20v`，把线缆换成 `c5a`（5A e-marker），观察合同是否变成 20V/3.25A（65W）以及 `cable_limited` 变化。
2. 给 `scenario_goodcrc_retry` 把 `drop=(2,)` 改成 `drop=(2, 3, 4)`，解释为什么这会触发 Hard Reset，并补一个「恢复后成功」的测试。
3. 在 `scenario_thermal_derate` 里把环境温度从 45°C 改到 25°C，重新算降额电流；解释为什么 25°C 时可能不需要降到 1847mA。
4. 新增一个 `scenario_drp_swap`：模拟两个 DRP 端口通过 `PR_Swap` 交换 Source/Sink 角色，并输出 `typec_power_role` 的变化。
5. 把 11 个场景的 `info` 导出为 JSON，写一个脚本生成 Markdown 兼容性/测试报告，作为 Ch 28 HIL 的输入。

5. 给 `final_pd_charger.py` 增加第 12 个场景 `pps_short_circuit`：PPS 请求 11V/3A 时注入 SCP（200mV/800mA），断言进入安全态且 `latched=True`，并写对应 pytest。
6. 把 `thermal_derate` 的二分结果写成参数化测试：遍历 3 组 `(ambient, rth)`，每组都断言 `tj_c <= 95.0` 且 `derated_ma` 是最大可行整数。

## 本章重点整理

- Final 把「协议（PDO/RDO/GoodCRC/Reset）+ 线缆 + 功率/热/保护 + 多口 + 传统回退」串成 11 个可回归场景。
- 关键不变量：线缆先裁剪、合同是交集、GoodCRC 偶发丢失靠重试、连续失败 Hard Reset 后走 5V 恢复、OVP 去抖锁存安全态、热降额是二分求解、多口分配先保最小再按比例。
- 每个输出数字都有可解释的来源；教学模型边界必须明确标注，真实产品用仪器验证。
- 面试时用 STAR 讲清「为什么这样设计、如何验证、怎么扩展到真机」。

## 自我检核

- [ ] 能不看代码解释 11 个场景中任意一个的输入、输出与关键决策
- [ ] 能说出 `normal_20v` 为什么是 60W，`epr_48v` 为什么是 240W 但结温 97.3°C
- [ ] 能区分 GoodCRC 重试、Soft Reset、Hard Reset 的触发条件与后果
- [ ] 能解释 OVP 为什么需要去抖与锁存，以及安全态是什么
- [ ] 能说明 Final 的哪些结论是模型假设，哪些可用 pytest 证明

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Policy Engine、PDO/RDO、EPR/AVS、定时器与错误恢复。
  - **为什么读**：Final 的状态机和合同规则都从这里来；做真机时逐条核对。
- **[Linux `include/linux/usb/pd.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)** — Linux 内核
  - **读哪里**：PDO/RDO 位域、消息类型、定时器宏。
  - **为什么读**：与 Final 的 Python 位域对照，准备读内核 TCPM 驱动。
- **[Linux Kernel Type-C Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档
  - **读哪里**：Type-C class、TCPM、TCPCI、角色切换、mux/altmode。
  - **为什么读**：把 Final 的 Source/Sink/DRP 与 Linux 框架连接，对应 Track B。
- **[USB-IF Compliance](https://www.usb.org/compliance)** — USB-IF
  - **读哪里**：USB PD/Type-C 合规测试项目与认证流程。
  - **为什么读**：Final 只能证明逻辑/模型，量产前必须过合规测试。
- **《Fundamentals of Power Electronics》** — Robert W. Erickson, Dragan Maksimović（Springer）
  - **读哪里**：Buck/Boost/Buck-Boost、损耗、环路与热设计。
  - **为什么读**：把 Final 的 `PowerStage` 参数换成真实器件后，需要这些推导。

> 完成 Final 后，回到 [README](./README.md) 的课程地图，检查你的能力自评表；下一步是把模拟结果落到 QEMU 固件与真实硬件（guided）。
