# Ch 26 — 故障诊断树：7 类症状、第一现场证据与回归

> **目标**：建立“先保安全、再取第一现场证据、用二分/排除法缩小范围、最后修复并回归”的 PD 充电器诊断方法；掌握无输出、反复重启、握手失败、调压振荡、误过流、热保护、CC 短路/浮空 7 类诊断树，并能读懂 8 个案例的 `match=8 / mismatch=0`。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，标准库）；脚本 [`code/26_fault_debug.py`](./code/26_fault_debug.py) 是**症状诊断树教学模型**，输入症状与观测值，输出排查路径、排名根因和建议。阈值/权重是教学先验，不是真实故障统计；真实定位需要示波器、电子负载、协议分析仪、热成像和原理图（`guided`）。

## 为什么需要这个？

PD 充电器的故障现场很容易被“猜”带偏：

- 设备没电，第一反应是“协议不兼容”，但可能是 CC 开路、输入保险断、VBUS MOS 没开或负载短路；
- 充电器反复重启，可能是 UVP/过载、OTP 热循环、GoodCRC 超时触发 Hard Reset，也可能是看门狗复位；
- 握手失败，可能是 CC 信号完整性差导致 CRC 错误，也可能是 PHY 没回 GoodCRC、策略任务超时，或者策略层根本不接受 Request；
- PPS 电压抖动，可能是环路补偿、ADC 采样噪声或输出电容不足；
- 误过流，可能是真实过流、比较器没去抖、采样链路噪声或阈值失调；
- 热保护，可能是散热/Rth 不足、环境温度过高，或满载长期降额；
- CC 短路/浮空，可能是座子连锡、ESD 器件损坏、缺 Rd、线缆断芯或单边 CC 异常。

这些症状在示波器上可能只表现为“没输出”或“又重启了”。如果没有固定的第一现场证据和排除顺序，就会陷入换板、换线、改固件的随机试错。诊断树的价值不是替代仪器，而是让你在**拆机之前就知道该看哪个点、该先排除什么、什么证据能证伪一个假设**。

## 先建立直觉

把诊断想成一条“安全隔离 → 第一现场 → 二分排除 → 根因 → 修复 → 回归”的闭环：

```text
症状（无输出/重启/握手失败/振荡/误 OCP/热保护/CC 异常）
        │
        ▼
先保安全：断电、限流、隔离高压、确认无短路/过温
        │
        ▼
取第一现场：
  CC 电平 / VBUS 波形 / 协议 trace / 日志 / 温度 / 负载
        │
        ▼
二分与排除：
  输入级 → CC 附着 → VBUS 开关 → 协议握手 → 调压/保护
  每次只改变一个变量，记录“预期 vs 实测”
        │
        ▼
根因排序（规则打分/假设验证）→ 修复 → 回归（本用例 + 相邻用例）
```

诊断时记住三条纪律：

1. **先区分“没电”与“有电但协议不通”**：VBUS 是否为 5V、CC 是否有附着电平，往往一眼就能把问题分到电源级或协议级。
2. **第一现场优先于事后推断**：能保存的波形、trace、复位原因、温度曲线先保存；不要拆完再靠记忆描述“当时好像有 5V”。
3. **一次只改一个变量**：换线、换负载、换板、改去抖参数不能同时做，否则无法把结果归因到任何一项。

## 七类症状诊断树

### 1. 无输出（`no_output`）

**第一现场**：输入整流后的 DC bus、CC1/CC2 电压、VBUS、保险和 PSU 状态。程序检查三项：

- CC 电平：0.4–2.0V 分压或 5V 上拉（`cc_attached` 或 CC 电压非零）；
- 输入级：保险与 PSU 正常；
- VBUS 开关：附着后 VBUS ≥ 4500mV。

**二分/排除**：先测输入级，排除保险/整流/PSU；再测 CC，排除线缆/座子/CC 走线；最后测 VBUS MOS 驱动与策略状态。**常见根因**：`cc_open`（90）、`input_stage`（88）、`vbus_switch`（80）。**修复**：换线/补焊 CC、修输入级、查 VBUS MOS 与 Accept/PS_RDY 状态。**回归**：换线复测、20 次拔插、5V/9V/20V 逐档、短路保护不误动作。

### 2. 反复重启（`repeated_reboot`）

**第一现场**：VBUS 最小值/跌落、重启计数、结温、GoodCRC 和响应时间、复位原因日志。程序检查：`restart_count < 2`、`vbus_min >= 4500mV`、`temp < 95C`、`goodcrc_ok` 且 `t_response <= 27ms`。

**二分/排除**：先看是否热循环（温度/环境），再看 VBUS 是否跌落（UVP/过载/线缆压降），再看协议是否超时触发 Hard Reset，最后查看门狗/复位源。**常见根因**：`otp_cycle`（88）、`uvp_or_overload`（85）、`hard_reset_loop`（82）、`firmware_watchdog`（40）。**修复**：降载/加强散热、负载步进查 UVP、抓 CC trace 查 GoodCRC/CRC、检查喂狗时序。**回归**：25°C/45°C 满载 1 小时、负载阶跃、GoodCRC 丢失注入、复位原因可读。

### 3. 握手失败（`handshake_failure`）

**第一现场**：CC 附着、协议 trace 的 Source_Capabilities/Request/Accept/GoodCRC、CRC 错误计数、`tSenderResponse`。程序检查：`cc_attached=True`、收到 GoodCRC、`t_response <= 27ms`、`crc_errors == 0`。

**二分/排除**：先确认 CC 附着，再看 GoodCRC 是否缺失，再看响应时间是否超时，最后看 CRC 错误和策略层是否拒绝。**常见根因**：`signal_integrity`（90）、`phy_goodcrc_loss`（85）、`timing_timeout`（80）、`policy_reject`（75）。**修复**：缩短 CC 走线/调串阻与 ESD 电容、查 BMC 收发切换、优化中断优先级、核对 PDO/RDO 字段。**回归**：不同线缆长度、拔插、CRC/GoodCRC 故障注入、策略拒绝负例。

### 4. 调压振荡（`pps_oscillation`）

**第一现场**：PPS 输出纹波、调压步进偏差、负载阶跃响应、反馈 ADC 原始码。程序检查：`ripple < 100mV`、`pps_delta <= 40mV`、`load_step <= 2000mA`。

**二分/排除**：先区分是稳态纹波还是阶跃后振荡；再看反馈采样是否噪声/量化；最后查环路补偿和输出电容/ESR。**常见根因**：`loop_compensation`（88）、`adc_noise`（78）、`output_cap`（72）。**修复**：重调补偿网络并留相位裕度、加 RC/均值滤波并校准 ADC、增大输出电容或降 ESR。**回归**：PPS 5V/9V/15V/20V 逐点、负载 0.5A↔3A 阶跃、全温范围、连续调压不超调。

### 5. 误过流（`false_ocp`）

**第一现场**：实际负载电流、电流尖峰、OCP 比较器/ADC 波形、去抖时间、OCP 阈值。程序检查：`load <= OCP`、无超过阈值的窄脉冲、`debounce >= 5ms`。

**二分/排除**：先用电子负载确认是否真实过流；再看尖峰是否被去抖滤掉；再看采样链路噪声；最后校准阈值/比较器失调。**常见根因**：`real_overcurrent`（95）、`ocp_debounce`（88）、`current_sense_noise`（78）、`ocp_threshold_sensitivity`（35）。**修复**：降载/核对线缆规格、增加比较器或软件去抖、改开尔文采样/RC 滤波/增益校准、做高低温漂移测试。**回归**：真实过流必须跳、窄尖峰不误跳、短路锁存、恢复策略正确。

### 6. 热保护（`thermal_protection`）

**第一现场**：结温/壳温、环境温度、热阻 `Rth`、负载电流、降额曲线、OTP 日志。程序检查：`temp < OTP`、`ambient <= 45C`、`Rth <= 10 C/W`。

**二分/排除**：先确认环境温度和风道，再测真实 Rth 和满载损耗，最后区分“环境过高”“散热设计不足”“长期满载降额”。**常见根因**：`thermal_design`（88）、`ambient_high`（84）、`overload_thermal`（76）。**修复**：增大铜箔/散热片、改善风道、核对持续功率与降额曲线、必要时降额。**回归**：25°C/45°C 满载、热平衡后持续 1 小时、OTP 恢复点、降额后仍能保持合同。

### 7. CC 短路/浮空（`cc_short_or_float`）

**第一现场**：CC1/CC2 对地电压、断电后的对地阻抗、Rp/Rd 电阻、座子连锡/ESD 器件。程序检查：活跃 CC 是否在 0.4–2.0V、是否接近 0V（短路）、是否接近 5V（浮空/缺 Rd）。

**二分/排除**：先断电测 CC 对地阻抗，排除连锡/ESD 损坏；再查 Rd 与线缆通断；最后交叉换线看是否单边 CC 异常。**常见根因**：`cc_short`（92）、`cc_floating`（88）、`cc_asymmetric`（60）。**修复**：检查座子/补焊、更换 ESD、补 Rd、查线缆断芯、核对 CC1/CC2 对称性。**回归**：CC1/CC2 单边短路、对地短路、浮空、反插、不同线缆，确认保护关断且不误输出。

## 核心：运行脚本与真实输出

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/pd_charger/code/26_fault_debug.py
```

本机真实输出（2026-12-23，Python 3.14.4；与 `.scratch/pd_samples/group3.txt` 的 26 段一致）：

```text
== 支持症状 ==
  no_output=无输出 / repeated_reboot=反复重启 / handshake_failure=握手失败 / pps_oscillation=调压振荡 / false_ocp=误过流 / thermal_protection=热保护 / cc_short_or_float=CC 短路/浮空

CASE 01 no_output_cc_open | 症状=无输出 | root=cc_open (score=90.0)
  排查路径:
    [FAIL] CC 电平: 期望 0.4-2.0V 分压或 5V 上拉 -> CC 无电平 -> 查线缆/座子/CC 走线
    [PASS] 输入级: 期望 保险与 PSU 正常
    [FAIL] VBUS 开关: 期望 附着后 VBUS >= 4500mV -> 有附着无 VBUS -> 查 VBUS MOS/策略/负载短路
  最可能根因: cc_open — CC 线/座子开路或虚焊
  建议: 换线并用示波器查 CC 到 Rd/Rp；补焊/检查座子
  次选根因: input_stage=0.0, vbus_switch=0.0
  verdict: MATCH (expected=cc_open)

CASE 02 repeated_reboot_uvp | 症状=反复重启 | root=uvp_or_overload (score=85.0)
  排查路径:
    [FAIL] 重启计数: 期望 restart_count < 2 -> 反复重启 -> 查保护/看门狗
    [FAIL] VBUS 跌落: 期望 vbus_min >= 4500mV -> VBUS 跌落 -> UVP/过载/线缆压降
    [PASS] 结温: 期望 temp < 95C
    [PASS] 握手响应: 期望 goodcrc_ok 且 t_response <= 27ms
  最可能根因: uvp_or_overload — 过载/UVP 导致重启
  建议: 负载步进测 UVP；查线缆压降与限流
  次选根因: firmware_watchdog=40.0, otp_cycle=0.0
  verdict: MATCH (expected=uvp_or_overload)

CASE 03 handshake_crc_errors | 症状=握手失败 | root=signal_integrity (score=90.0)
  排查路径:
    [PASS] CC 附着: 期望 cc_attached=True
    [FAIL] GoodCRC: 期望 收到 GoodCRC -> GoodCRC 缺失 -> 查 PHY/时序/干扰
    [FAIL] tSenderResponse: 期望 t_response <= 27ms -> 响应超时 -> 查策略引擎/中断延迟
    [FAIL] CRC 错误: 期望 crc_errors == 0 -> CRC 错误 -> 查信号完整性/边沿
  最可能根因: signal_integrity — CC 信号完整性差导致 CRC 错误
  建议: 缩短 CC 走线、调串阻/ESD 电容，示波器看眼图
  次选根因: timing_timeout=80.0, phy_goodcrc_loss=0.0
  verdict: MATCH (expected=signal_integrity)

CASE 04 pps_loop_oscillation | 症状=调压振荡 | root=loop_compensation (score=88.0)
  排查路径:
    [FAIL] PPS 纹波: 期望 ripple < 100mV -> 纹波大 -> 环路补偿/输出电容
    [FAIL] 调压步进偏差: 期望 pps_delta <= 40mV -> 步进偏差大 -> 反馈采样噪声/量化错误
    [PASS] 负载阶跃: 期望 load_step <= 2000mA
  最可能根因: loop_compensation — PPS 电压环路补偿不足
  建议: 重调补偿网络，降低带宽并留相位裕度
  次选根因: adc_noise=0.0, output_cap=0.0
  verdict: MATCH (expected=loop_compensation)

CASE 05 false_ocp_debounce | 症状=误过流 | root=ocp_debounce (score=88.0)
  排查路径:
    [PASS] 实际负载: 期望 load <= OCP 阈值
    [FAIL] 电流尖峰: 期望 无 > 阈值的窄脉冲 -> 尖峰误触发 -> 查采样/比较器
    [FAIL] 去抖时间: 期望 debounce >= 5ms -> 去抖不足 -> 软件确认窗口过短
  最可能根因: ocp_debounce — OCP 去抖不足被尖峰误触发
  建议: 增加比较器/软件去抖（>=5ms），示波器验证尖峰
  次选根因: ocp_threshold_sensitivity=35.0, real_overcurrent=0.0
  verdict: MATCH (expected=ocp_debounce)

CASE 06 thermal_design | 症状=热保护 | root=thermal_design (score=88.0)
  排查路径:
    [FAIL] 结温: 期望 temp < OTP 阈值 -> 过温 -> 降额/散热
    [PASS] 环境温度: 期望 ambient <= 45C
    [FAIL] 热阻余量: 期望 Rth <= 10 C/W -> 热阻偏大 -> 散热设计不足
  最可能根因: thermal_design — 散热/Rth 设计不足
  建议: 增大铜箔/散热片或降额；量测真实 Rth
  次选根因: ambient_high=0.0, overload_thermal=0.0
  verdict: MATCH (expected=thermal_design)

CASE 07 cc_short | 症状=CC 短路/浮空 | root=cc_short (score=92.0)
  排查路径:
    [FAIL] CC 分压: 期望 活跃 CC 在 0.4-2.0V -> 不在分压窗口 -> 短路/浮空/损坏
    [FAIL] 对地短路: 期望 CC 不接近 0V -> CC 接近 0V -> 对地短路/ESD 损坏
    [PASS] 浮空: 期望 CC 不接近 5V
  最可能根因: cc_short — CC 对地短路/座子连锡
  建议: 断电测 CC 对地阻抗，检查座子连锡/ESD 器件
  次选根因: cc_floating=0.0, cc_asymmetric=0.0
  verdict: MATCH (expected=cc_short)

CASE 08 cc_floating | 症状=CC 短路/浮空 | root=cc_floating (score=88.0)
  排查路径:
    [FAIL] CC 分压: 期望 活跃 CC 在 0.4-2.0V -> 不在分压窗口 -> 短路/浮空/损坏
    [PASS] 对地短路: 期望 CC 不接近 0V
    [FAIL] 浮空: 期望 CC 不接近 5V -> CC 接近 5V -> 缺 Rd / 开路
  最可能根因: cc_floating — CC 浮空/缺 Rd 或线缆断芯
  建议: 查 Rd 电阻/线缆通断，示波器看 Rp 上拉
  次选根因: cc_short=0.0, cc_asymmetric=0.0
  verdict: MATCH (expected=cc_floating)

== 汇总 ==
cases=8 match=8 mismatch=0
说明：路径与根因按教学规则打分排序；阈值/权重为假设，非真实故障统计。
限制：真实诊断需示波器/电子负载/协议分析仪/热成像与原理图（guided）。
```

## 怎么读这 8 个案例

| 案例 | 症状 | 关键第一现场 | 模型根因 | 分数 | 结论 |
|---|---|---|---|---:|---|
| 01 `no_output_cc_open` | 无输出 | CC1=0、CC2=0、VBUS=0 | `cc_open` | 90 | 先查 CC 开路，而不是先改 PDO |
| 02 `repeated_reboot_uvp` | 反复重启 | VBUS min=4300mV、restart=7 | `uvp_or_overload` | 85 | VBUS 跌落触发 UVP/过载循环 |
| 03 `handshake_crc_errors` | 握手失败 | GoodCRC 缺失、CRC=5、tResp=45ms | `signal_integrity` | 90 | 多条证据指向 CC 信号完整性 |
| 04 `pps_loop_oscillation` | 调压振荡 | ripple=350mV、delta=600mV | `loop_compensation` | 88 | 环路/补偿优先于输出电容 |
| 05 `false_ocp_debounce` | 误过流 | load=2100mA、spike=4200mA、debounce=0 | `ocp_debounce` | 88 | 真实负载未超限，是窄尖峰误触发 |
| 06 `thermal_design` | 热保护 | Tj=112C、ambient=28C、Rth=14C/W | `thermal_design` | 88 | 环境不高，问题在热阻/散热 |
| 07 `cc_short` | CC 短路/浮空 | CC1=40mV、CC2=45mV | `cc_short` | 92 | 近 0V 指向对地短路/连锡 |
| 08 `cc_floating` | CC 短路/浮空 | CC1=4950mV、CC2=4920mV | `cc_floating` | 88 | 近 5V 指向缺 Rd/开路 |

读输出时要抓四个层次：

1. **`PASS/FAIL` 是检查项，不是根因**：例如 CASE 03 同时 FAIL 了 GoodCRC、响应时间和 CRC，但根因排到 `signal_integrity`，因为 `crc_errors=5` 直接命中 90 分规则。
2. **次选根因展示不确定性**：CASE 02 的次选是 `firmware_watchdog=40`，说明模型没有完全排除看门狗；真实排查要读复位源寄存器。
3. **`score` 是教学权重，不是概率**：分数用于排序，不能写成“90% 概率是 CC 开路”；真实诊断要靠波形证据和交叉验证。
4. **`match=8/8` 只证明规则与案例自洽**：案例是脚本预置的，模型与预期由同一套教学假设编写；它不证明真实故障诊断准确率是 100%。

## 底层机制：诊断树如何工作

`26_fault_debug.py` 的核心是 `TREES` 数据结构和 `diagnose()`（`26_fault_debug.py:117`）：

```python
tree = TREES[symptom]
path = [
    {"probe": p, "expected": e, "ok": bool(fn(obs)), "hint": "" if fn(obs) else h}
    for p, e, fn, h in tree["checks"]
]
ranked = [
    {"key": k, "desc": d, "score": round(float(s(obs)), 1), "fix": f}
    for k, d, s, f in tree["causes"]
]
ranked.sort(key=lambda x: x["score"], reverse=True)
```

每一类症状由两部分组成：

- `checks`：有序的检查路径。每项是一个布尔谓词和失败提示；输出按顺序打印 `PASS/FAIL` 和 `hint`。
- `causes`：根因候选。每项是一个打分函数，返回 0 或一个教学分数；按分数降序，第一名作为 `root`。

以 `handshake_failure` 为例：

```text
signal_integrity   = 90 当 crc_errors >= 3
phy_goodcrc_loss   = 85 当 goodcrc_ok=False 且 crc_errors < 3
timing_timeout     = 80 当 t_response > 27ms
policy_reject      = 75 当附着且 GoodCRC 正常但没有 Accept
```

这个结构的好处是**可解释、可回放、易加用例**；局限是：

- 规则之间可能同时成立，分数只是先验排序，不是贝叶斯后验；
- 阈值（27ms、95°C、5ms、2000mA、100mV）是教学值，真实产品要按规范、器件和场景重新标定；
- 观测数据缺失时使用默认值，可能掩盖“没测”与“测到正常”的区别；
- 没有建模时序先后和因果链，真实诊断需要把波形/日志按时间轴对齐。

## 第一现场证据清单：到现场先抓什么

| 症状 | 第一现场证据 | 先排除 | 再排除 | 关键判据 |
|---|---|---|---|---|
| 无输出 | 输入 DC bus、CC1/CC2、VBUS、保险/PSU | 输入级 | CC 附着、VBUS MOS | CC 无电平 vs 有附着无 VBUS |
| 反复重启 | VBUS min、restart_count、Tj、GoodCRC、复位日志 | 热循环 | UVP/过载、Hard Reset、看门狗 | 跌落时间与保护阈值 |
| 握手失败 | CC trace、GoodCRC、CRC、tSenderResponse、Request/Accept | CC 附着 | PHY、定时、策略 | CRC 错误率与响应延迟 |
| 调压振荡 | VBUS 纹波、PPS delta、负载阶跃、反馈 ADC | 稳态纹波 | 采样噪声、环路、输出电容 | 纹波频率/相位裕度 |
| 误过流 | 负载电流、尖峰、比较器波形、去抖、阈值 | 真实过流 | 去抖、采样噪声、阈值漂移 | 尖峰宽度 vs 去抖窗口 |
| 热保护 | Tj/壳温、环境温度、Rth、负载、降额日志 | 环境温度 | 散热/Rth、长期满载 | 热平衡与降额点 |
| CC 短路/浮空 | CC1/CC2 电压、对地阻抗、Rp/Rd、线缆通断 | 座子连锡/ESD | 缺 Rd、断芯、单边异常 | 0V vs 5V vs 分压窗口 |

## 进一步用法：把诊断树接到真实流程

### 1. 用 `diagnose()` 做批量 triage

在真实测试日志里，先抽取观测字段，再调用 `diagnose()` 得到候选顺序，人工只看前 2–3 个根因。这样能把“现场先看什么”标准化，但不能把输出直接当维修指令。

```python
# 伪代码：批量 triage，保留原始观测与模型版本
from importlib import import_module
m = import_module("26_fault_debug")
res = m.diagnose("handshake_failure", {
    "cc_attached": True, "goodcrc_ok": False,
    "crc_errors": 5, "t_response_ms": 45, "accept_seen": False,
})
print(res["root"]["key"], res["root"]["fix"])
```

### 2. 把“没测”与“正常”分开

当前 `v(o, key, default)` 在字段缺失时用默认值。生产日志应把观测字段标成三态：`measured_ok / measured_fail / not_measured`，避免“没测温度”被默认成 25°C 而误判为热正常。

### 3. 与保护/策略日志对齐

真实诊断要把三类日志放在同一时间轴：硬件保护（OVP/UVP/OCP/OTP/SCP）、协议 trace（GoodCRC/Request/Accept/PS_RDY）、软件日志（状态机、复位原因、重试计数）。只看单类日志很容易把“保护动作”误判成“协议失败”。

### 4. 安全边界（`guided`）

- 高压测量使用差分探头/隔离通道，确认探头额定电压和共模范围；
- 短路/过流测试使用限流电源和电子负载，先低能量再逐步升压；
- 拆机前断电并放电，测 CC 对地阻抗时不要带电；
- 热测试用热电偶/热成像，区分壳温、PCB 温度和估算结温；
- 真实 BOM/安规/EMI 结论必须由实验室和样机测试给出。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| 经验式“换线/换板” | 上手快 | 不可复现、容易误换、无法沉淀 | 临时救急，不能作为流程 |
| 规则诊断树（本章） | 可解释、可回放、能统一第一现场 | 阈值是假设、不能自动学因果 | 教学、初步 triage、回归 |
| 贝叶斯/统计诊断 | 能表达不确定性和历史先验 | 需要大量标注故障样本，易过拟合 | 有数据积累的量产售后 |
| 协议分析仪 + 示波器 | 能看到真实 BMC/时序/波形 | 设备贵、需要夹具和测试计划 | bench/实验室定位 |
| 保护日志 + 黑匣子 | 能追复位/故障历史 | 依赖固件埋点质量，不能替代波形 | 现场复现、售后分析 |

## 踩雷集锦

- **错误直觉：`match=8/8` 说明诊断准确率 100%。**
  正确认识：8 个案例和规则由同一教学模型编写，`match` 只证明“规则与预期自洽”。真实故障的阈值、噪声、时序和耦合更复杂，必须用 bench 证据验证。

- **错误直觉：看到 GoodCRC 缺失就一定是 PHY 坏了。**
  正确认识：GoodCRC 缺失也可能来自 CC 信号完整性差、CRC 错误、协议层没来得及回、线缆/座子问题。应同时看 `crc_errors`、`t_response`、CC 波形和策略 trace，再排序。

- **错误直觉：CC 接近 5V 是“正常上拉”，不是故障。**
  正确认识：在 Source 侧看到 CC 长期接近 5V 而设备未附着，通常意味着 Sink 侧缺 Rd、线缆断芯或 CC 浮空；要结合端口角色和 Rp/Rd 判断，不能只看一个电压。

- **错误直觉：温度 112°C 就是散热器不够大。**
  正确认识：先看环境温度和负载；如果环境只有 28°C 而 Rth 达到 14°C/W，才更像热设计问题。若环境 50°C，优先改善风道/降额，不要盲目加铜。

- **错误直觉：误过流就提高 OCP 阈值。**
  正确认识：先确认是真实过流、窄尖峰还是采样噪声。提高阈值会牺牲安全；正确顺序是区分负载/尖峰/去抖/采样链路，再决定改硬件还是改软件。

- **错误直觉：诊断只看“症状标签”，不需要时间轴。**
  正确认识：同一症状可能由不同时间尺度的原因造成（微秒级尖峰、毫秒级去抖、秒级热循环、分钟级看门狗）。没有时间轴，根因排序只是猜。

## 进阶：再往深一层

- **故障树与 FMEA 结合**：把每个根因的严重度、可检测性、发生频率映射到 FMEA；诊断树负责“怎么找”，FMEA 负责“为什么优先修”。
- **时序因果图**：把 GoodCRC 超时 → 重试 → Hard Reset → VBUS 跌落 → UVP 重启画成因果图，避免把下游现象当根因。
- **保护分层**：硬件比较器负责微秒级安全，软件去抖负责毫秒级确认，热降额负责秒/分钟级持续功率；诊断时先确认哪一层动作。
- **日志设计**：记录复位原因、保护快照、最后 N 条协议消息、温度/电流峰值；日志要带版本、时间戳和 CRC，且不能阻塞 ISR。
- **与 Ch 27 的衔接**：诊断出“效率低/热阻高/握手慢/误过流由噪声引起”后，进入性能优化模型；优化后必须回跑本章诊断树和回归用例。

## 动手练习

1. 跑 `26_fault_debug.py`，把 CASE 03 的 `crc_errors` 从 5 改成 0、`t_response_ms` 从 45 改成 20，观察根因如何从 `signal_integrity` 变成 `phy_goodcrc_loss`。
2. 给 `no_output` 增加一个“输入保险断”的案例，要求 `root=input_stage`、`cc_attached=True`、`fuse_ok=False`，并检查排查路径的 `PASS/FAIL` 是否合理。
3. 为 `false_ocp` 设计一个真实过流案例：`load_ma=4000`、`ocp_limit_ma=3300`、`debounce=0`，验证 `real_overcurrent` 排第一；再设计一个“尖峰但去抖足够”的案例，验证不会误判。
4. 给 `thermal_protection` 增加“45°C 环境 + 满载 + Rth=8”的案例，检查 `ambient_high` 与 `overload_thermal` 的排序，并写出你希望模型额外记录的证据。
5. **guided**：用示波器/协议分析仪设计一次 `handshake_failure` 第一现场记录表，包含 CC、VBUS、BMC trace、GoodCRC、响应时间、CRC 错误数和复位日志；没有仪器时写出测量步骤和误差来源。

## 本章重点整理

- 诊断顺序：先保安全 → 取第一现场 → 二分/排除 → 根因排序 → 修复 → 回归；不要先猜协议再拆机。
- 7 类症状：无输出、反复重启、握手失败、调压振荡、误过流、热保护、CC 短路/浮空；每类都有对应的 CC/VBUS/trace/日志/温度证据。
- 8 个案例全部 `MATCH`，汇总 `cases=8 match=8 mismatch=0`；这是**教学诊断树模型**的自洽性，不是真实故障统计。
- `score` 是规则先验排序，不是概率；`PASS/FAIL` 是检查项，不是根因。
- 真实诊断必须补齐：观测缺失标记、时间轴对齐、保护/协议/软件日志联合分析、示波器/电子负载/协议分析仪/热成像（`guided`）。
- 回归要覆盖本用例和相邻用例：真实故障必须跳、窄尖峰不能误跳、修复后不能引入新误报。

## 自我检核

- [ ] 能画出“安全隔离 → 第一现场 → 二分排除 → 根因 → 修复 → 回归”的诊断闭环。
- [ ] 能说出 7 类症状各自的第一现场证据和至少 2 个常见根因。
- [ ] 能解释 `match=8/8` 为什么不等于真机诊断准确率 100%。
- [ ] 能区分 `PASS/FAIL` 检查项与 `root` 根因排序，并说明 `score` 的含义。
- [ ] 能针对 `handshake_failure` 设计一次 trace + CC 波形 + 响应时间的第一现场采集。
- [ ] 能为一次 OCP 误触发写出“真实过流 / 去抖不足 / 采样噪声 / 阈值失调”的排除顺序和回归用例。

## 延伸阅读

- **USB-IF**，*USB Power Delivery Specification*（USB PD 3.1/3.2，官方规范）：重点读定时器、GoodCRC、Request/Accept/PS_RDY、Reset 和错误恢复章节。
- **USB-IF Compliance**（官方合规与测试程序页面）：查看 PD/Type-C 合规测试计划与故障注入项目，区分教学诊断与认证测试。
- **Linux kernel documentation**：`power_supply` 与 `thermal` 子系统文档，理解充电器/电池状态上报、温控与降额接口。
- **Chromium EC 源码**：`include/usb_pd.h`、`common/usb_pd_protocol.c`、`driver/tcpm/`，对照开源 PD 状态机、超时与重试实现。
- **TI 官方产品页与数据手册**：TPS25750 等 USB-C/PD 控制器资料，查看保护、故障报告和调试接口；**ST 官方产品页**：STM32G0/G4 + UCPD 参考手册。
- **Teledyne LeCroy / Keysight / Tektronix 官方测量文档**：查阅协议分析、电源完整性和差分探头应用资料，按具体仪器型号核对测量方法。

诊断树告诉我们“哪里坏了”，优化模型则回答“怎样让握手、效率、热、精度和 BOM 同时变好”。

→ [Ch 27 性能优化：握手、效率、热、PWM 精度与 BOM](./27-performance-optimization.md)
