# Ch 25 — 诊断与故障管理

> **目标**：理解雷达 ECU 的故障处理闭环：故障注入 → 防抖（debounce）→ DTC 生命周期与状态字节 → 冻结帧/快照 → 安全状态隔离 → UDS 0x19 读取 / 0x14 清除；并掌握 reset reason、看门狗、ECC/CRC 错误计数与黑匣子环形日志的工程写法。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，脚本只用标准库 `collections`/`dataclasses`）。`25_fault_mgmt.py` 是 DEM（Diagnostic Event Manager）的简化模型，用内存对象模拟 DTC 存储、原子操作循环、安全状态与日志，不依赖硬件、NVM 或真实看门狗。真实 SoC 的复位原因寄存器、ECC 中断、看门狗与 NVM 需按平台手册实现（`guided`）。

## 为什么需要这个？

雷达 ECU 的故障不是“报一个错就完事”。以毫米波雷达为例：

- **RF PLL 失锁**：雷达前端无法产生正确 chirp，检测结果不可信。若只在这一瞬间采样到一次异常就置 DTC、立刻切安全状态，线束噪声/电源毛刺会造成大量误报；若完全忽略，雷达可能在失锁时继续发目标，产生危险。
- **CAN 发送超时**：ECU 可能被总线错误、ACK 缺失或总线关闭卡住；要区分瞬时拥塞和持续故障，持续失败才确认 DTC 并降级。
- **SPI/通信 CRC 错误、片内 SRAM ECC 错误**：一次单比特 ECC 可纠正（SEC）往往是环境噪声/老化信号，连续多次说明内存可能劣化；不可纠正的 DED 必须立即进入安全状态。
- **看门狗复位/掉电复位**：重启后要能说清“为什么重启”，否则现场只会看到“ECU 偶尔重启”。

售后/产线/整车厂通过 UDS 读 DTC、冻结帧、扩展数据与复位原因来定位问题；功能安全又要求“检测到故障 → 在 FTTI 内进入安全状态”。所以诊断系统要同时做三件事：**记录证据**（DTC/快照/日志）、**隔离故障**（降级/安全状态）、**对外可读可清**（0x19/0x14，以及 Ch 23 的会话与安全访问）。只做记录不做隔离，是“有诊断无安全”；只隔离不记录，是“有安全无证据”。

## 先建立直觉

把故障处理想成一条有闸门和记录仪的生产线：

```text
传感器/任务每周期采样
   │  RF_PLL_lock、CAN TX 超时、SPI CRC、ECC SEC/DED ...
   ▼
┌──────────────┐   未达阈值：计数器加/减，不置位（防抖）
│ Debounce     │──────────────────────────────► 丢弃毛刺，不产生 DTC
│ 计数器/窗口   │
└──────┬───────┘ 达到阈值：maturing
       ▼
┌──────────────┐   维护 DTC 状态字节 + freeze frame
│ DTC 记录      │   testFailed / pending / confirmed / warning ...
│ (DEM)        │   支持 0x19 读、0x14 清
└──────┬───────┘
       ▼
┌──────────────┐   关键故障：SAFE_STATE；非关键：DEGRADED；无故障：NORMAL
│ 安全状态管理  │   —— 依据“实时故障 + 已确认 DTC”共同决定，不能只看内存
└──────┬───────┘
       ▼
┌──────────────┐
│ 黑匣子/复位原因│  环形日志，满时丢旧，绝不阻塞 ISR / 控制任务
└──────────────┘
```

这里有两个容易混的“时间尺度”：

- **防抖时间**（毫秒到秒）：过滤瞬态，决定故障是否算“成立”。
- **确认周期**（operation cycle，通常是点火循环/上电周期）：pending 跨周期继续出现才 confirmed；单次故障不一定立刻 confirmed。

## 底层机制：它是怎么运作的？

### DTC 生命周期与状态字节

UDS DTC 通常是 3 字节（例如 `C1 00 01`），加 1 字节状态（ISO 14229-1）。状态字节的 8 个 bit 在 Ch 22 已列过，这里从生命周期角度再看：

| 阶段 | 典型状态位（示例） | 含义与触发 |
|---|---|---|
| 初始/清故障后 | `0x50` = TNCSLC + TNCTOC | 自上次清故障后测试未完成；本操作循环测试未完成 |
| 本周期失败（防抖后） | `0x73` = TF + TFTOC + TFSLC + TNCSLC + TNCTOC | 测试确认失败；本周期失败过；自清故障后失败过；测试尚未在本周期完成（end-of-cycle 前） |
| 周期结束：首次确认 | `0xAF` = TF + TFTOC + PDTC + CDTC + TFSLC + WIR | 周期测试完成并判定失败，pending/confirmed 置位，warning 请求置位 |
| 故障消失但确认保留 | `0xAE` 或 `0xA8` | TF 清掉；PDTC/ TFSLC/ CDTC/WIR 仍保留，直到满足清除/老化/自愈策略 |
| 清除（0x14）后 | `0x50` | 状态位复位为“未完成”标志；**实时故障仍在时不代表安全状态可以解除** |

关键生命周期规则（与 Demo 一致，简化但仍保留核心语义）：

- **TF（testFailed）** 表示最近一次测试的判定；防抖确认故障时置 1，防抖确认愈合时清 0。
- **TFTOC（testFailedThisOperationCycle）** 在操作循环内只要失败过就保持 1，直到下一个 operation cycle 开始；周期结束测试完成时根据本周期是否失败再更新。
- **PDTC（pendingDTC）** 在周期测试失败时置位，连续一个完整无故障周期后清除；它比 confirmed 更敏感，适合早发现偶发问题。
- **CDTC（confirmedDTC）** 在连续/累计达到确认周期条件后置位（demo 里 RF_PLL 1 个失败周期即确认，CAN 超时需连续 2 个周期）；清除前保持，用于售后与故障记忆。
- **TFSLC（testFailedSinceLastClear）** 一旦失败就保持到 `0x14` 清除，即使故障已愈合。
- **TNCSLC/TNCTOC（not completed）** 反映“测试是否跑完”；新故障或清除后，在测试真正执行前它们是 1，不是故障，而是“还不知道”。
- **WIR（warningIndicatorRequested）** 是否点警告灯由项目定义；demo 对带 warning 的故障在 TF/PDTC/CDTC 存在时置位。

> UDS 的 0x19/0x14 只是 DEM 的外部接口；AUTOSAR DEM 还包含事件记忆、老化（aging）、自愈（healing）、去抖（counter/time-based）、快照/扩展数据记录、NvM 持久化与 primary/secondary memory 等机制。本章的 `Dem` 是教学模型，字段命名对齐概念，行为不是完整 AUTOSAR 实现。

#### 防抖：为什么不能“一次异常就置 DTC”

脚本对 `RF_PLL_UNLOCK` 用 3 次连续失败才成熟、3 次连续通过才愈合：

```python
if failed:
    rec.debounce = min(rec.defn.debounce, rec.debounce + 1)
    if rec.debounce >= rec.defn.debounce:
        rec.fault_active = True
        rec.status |= TF | TFTOC | TFSLC
        rec.cycle_failed = True
else:
    rec.debounce = 0
    if rec.fault_active:
        rec.heal = min(rec.defn.heal, rec.heal + 1)
        if rec.heal >= rec.defn.heal:
            rec.fault_active = False
            rec.status &= ~TF
```

- **计数器防抖**：失败一次加 1，成功一次清零；达到阈值才算故障成熟。适合周期性采样的数字故障。
- **时间窗口防抖**：例如“1 s 内累计 3 次 CRC 错误”或“PLL 连续失锁 50 ms”；本脚本的 `IntegrityMonitor` 用长度为 4 的滑动窗口统计 ECC SEC，是这种思路的离散简化。
- **上升/下降阈值分离**：故障成立阈值与恢复阈值不同（滞回），避免在阈值附近抖动；脚本用 `debounce` 与 `heal` 两个计数体现。
- **防抖状态机**：未成熟（debounce 累加）→ 成熟（fault_active）→ 愈合观察（heal 累加）→ 愈合；实际项目要注意复位/休眠后计数是否保留、操作循环切换时如何重置。

#### 安全状态与故障隔离

脚本把安全状态分成三档（具体映射按功能安全需求定义，Ch 28 会讲 ASIL/FTTI/安全状态）：

| 状态 | 触发（demo） | 雷达 ECU 的行为示例 |
|---|---|---|
| `NORMAL` | 无实时故障，且无 confirmed 关键/非关键 DTC | 正常输出目标与状态 |
| `DEGRADED` | 存在非关键实时故障，或非关键 DTC 的 PDTC/CDTC/WIR 置位 | 限制功能/降低更新率/置性能受限标志，但继续输出或进入受限模式 |
| `SAFE_STATE` | 存在关键实时故障，或关键 DTC 的 CDTC 仍置位（latch 到清除） | 停止发送不可信目标、置 invalid/故障状态、请求驾驶员接管/点亮警告 |

安全状态的判定必须由**实时故障状态与 DTC 状态共同计算**，并且每次状态变化（采样、周期结束、清除、ECC/CRC 事件）后重算。Demo 里 `_update_safety()` 只看实时 `fault_active` 与状态位，`force_safety()` 的 ECC/CRC 结果用 `safety_latch` 锁存到复位，避免下一次普通采样把它“降级掉”。

**清故障 ≠ 故障消失**：`0x14` 清掉的是故障记忆（DTC 状态、冻结帧、计数），不是物理世界。若执行 `0x14` 时 CAN 超时仍在持续，`fault_active` 仍为 True、`safety` 仍是 `DEGRADED`，并且下一轮测试很快会重新置位 DTC。这正是“清故障后状态不一致”踩雷的反面教材：清除后必须重算安全状态，且不能把隔离逻辑绑在 DTC 内存位而不是实时故障上。

### 冻结帧、黑匣子、复位原因、ECC/CRC

#### 冻结帧（freeze frame / snapshot）

故障首次成熟时，把当时的上下文存下来：车速、温度、电压、操作循环、BIST 结果等。脚本在 `RF_PLL_UNLOCK` 第一次成熟时记录：

```text
freeze frame: {'cycle': 1, 'temp_c': 78, 'speed_kmh': 60, 'voltage_mv': 12400, 'rf_bist': 3}
```

售后读 DTC 时，状态字节告诉“有没有、什么阶段”，冻结帧告诉“当时车/环境/雷达处于什么状态”。实现注意：

- 冻结帧保存在 DTC 记录里，`0x14` 清除后一起清；清除前再次故障通常不覆盖第一次快照（是否覆盖按项目规范）。
- 结构、字节序、DID 映射要与诊断规范（CDD/ODX）一致，Tester 才知道怎么解析。
- 真实系统里冻结帧也会占 NVM，不必每个事件都存；常见做法是首次 confirmed 或首次 testFailed 时存。

#### 黑匣子环形日志

黑匣子（black box）记录事件流：故障置位/愈合、安全状态切换、复位原因、ECC/CRC 超阈值、OTA 事件等。Demo 的 `BlackBox(capacity=8)`：

- 环形缓冲固定 8 条，满时 `popleft()` 丢最旧条目并 `dropped += 1`，**写入操作不会因满而阻塞**；
- 记录 total（累计事件数）、stored（当前保留条数）、dropped（丢弃数），便于判断日志是否被高频事件淹没；
- 输出最后几条保留了关键尾部证据：

```text
blackbox: capacity=8 stored=8 total=25 dropped=17
  last: safety stays DEGRADED (ECC SEC rate 3/4)
  last: ECC DED=1 total=1
  last: safety DEGRADED->SAFE_STATE (ECC DED=1)
  last: WATCHDOG reset: adaptive task missed 2 deadlines
```

量产实现里，黑匣子通常写在 RAM 的环形缓冲 + 周期性/事件触发写入 NVM（带掉电保护、磨损均衡、CRC 校验），不能在高优先级 ISR 里直接做 flash 编程；如果要在复位后保留，必须在掉电前落盘或在复位后从备份域/保留 RAM 恢复。

#### 复位原因与看门狗

- **复位原因（reset reason）**：上电复位、看门狗复位、软件复位、外部复位、掉电/欠压（brownout）、锁存错误等。很多 SoC 有复位状态寄存器，但上电后读取一次并存入保留域/NVM 才可靠；否则下次复位会覆盖。Demo 用 `reset_reason` 字段模拟（初始 `POWER_ON`，看门狗复位后变 `WATCHDOG`，`boot_count` 从 1 变 2）。
- **看门狗（watchdog）**：独立/窗口看门狗要求任务在时间窗内喂狗；只让“所有关键任务都健康”时才喂狗（Ch 15 的 RTOS 任务监督/心跳可复用）。不能在 `while(1)` 里无脑喂狗，否则任务卡死也会被“喂活”。看门狗复位后要记录原因并在启动时进入受限/自检流程。
- **ECC**：单比特可纠正（SEC）计数用来观察内存劣化；连续超阈值触发降级/维护提醒。双比特不可纠正（DED）通常立即进入安全状态并记录。计数要有窗口/阈值，避免单次宇宙射线引发过度反应；但 DED 不能等阈值。
- **CRC 错误计数**：SPI/通信链路 CRC 错误按帧数/错误率统计，超阈值说明链路完整性下降；脚本 `IntegrityMonitor` 在前 4 帧错 3 帧时触发 `DEGRADED`，并写入黑匣子。阈值是演示策略，量产按链路预算、FIT rate 与安全需求定。

## UDS 接口：0x19 读取与 0x14 清除

`Dem` 暴露两个最小接口：

```python
resp = bytearray([0x59, 0x02, 0xFF])          # 0x19 0x02: 命中 status & mask 的 DTC 追加 3B DTC + 1B status
rec.status = TNCSLC | TNCTOC                  # 0x14: 清状态位/冻结帧/occurrence
# 但不清 rec.fault_active / debounce：物理故障还在时，安全隔离必须保持
self._update_safety("clearDTC")               # 清后重算，结果不一定是 NORMAL
```

实测输出里的对应行：

```text
0x19 0x02 mask=0x08 -> 59 02 FF C1 00 01 A8 C1 00 02 AF
0x14 clear -> 54
after clear while CAN_TX_TIMEOUT still active: safety=DEGRADED (live fault still isolated)
0x19 0x02 mask=0x08 after clear -> 59 02 FF
```

- `0x19 0x02 0x08` 的 mask=0x08 只选 confirmedDTC 置位的 DTC；响应 `59 02 FF` 后每个 DTC 是 3 字节 DTC + 1 字节 status。
- `0x14 FF FF FF` 清除所有 DTC 组；demo 返回 `54`。真实 ECU 通常要求扩展会话 + 安全访问，清除后仍继续执行故障监控；如果故障物理存在，状态会再次进入 pending/confirmed。
- 清除时不能把实时故障状态与安全状态一起“归零”；否则仪表/ADAS 会在雷达仍失锁时收到正常状态。

## 跑脚本：故障注入到清除、日志与复位

脚本在 `embedded/mmwave_radar/code/25_fault_mgmt.py`：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/25_fault_mgmt.py
```

**实测输出**（2026-12-23，本机 `.scratch/radar-env`，Python 3.14.4）：

```text
== Ch 25 DEM / fault management demo == safety=NORMAL reset_reason=POWER_ON boot=1

-- cycle 1: 单点毛刺 vs 持续 RF_PLL_UNLOCK --
one-sample glitch: RF_PLL_UNLOCK status=0x50[TNCSLC,TNCTOC] active=False
after sustained fault: RF_PLL_UNLOCK status=0x73[TF,TFTOC,TNCSLC,TFSLC,TNCTOC] safety=SAFE_STATE
freeze frame: {'cycle': 1, 'temp_c': 78, 'speed_kmh': 60, 'voltage_mv': 12400, 'rf_bist': 3}
  RF_PLL_UNLOCK   status=0xAF[TF,TFTOC,PDTC,CDTC,TFSLC,WIR] db=3/3 active=True pending_cycles=1 occ=1
  CAN_TX_TIMEOUT  status=0x00[-] db=0/2 active=False pending_cycles=0 occ=0
  SPI_CRC_ERR     status=0x00[-] db=0/2 active=False pending_cycles=0 occ=0
  safety=SAFE_STATE

healed RF_PLL_UNLOCK but confirmed latched: status=0xAE[TFTOC,PDTC,CDTC,TFSLC,WIR] safety=SAFE_STATE

-- cycle 2 & 3: CAN_TX_TIMEOUT 需要连续 2 个 operation cycle 才 confirmed --
after cycle 2:
  RF_PLL_UNLOCK   status=0xA8[CDTC,TFSLC,WIR] db=0/3 active=False pending_cycles=0 occ=1
  CAN_TX_TIMEOUT  status=0xA7[TF,TFTOC,PDTC,TFSLC,WIR] db=2/2 active=True pending_cycles=1 occ=1
  SPI_CRC_ERR     status=0x00[-] db=0/2 active=False pending_cycles=0 occ=0
  safety=SAFE_STATE
after cycle 3:
  RF_PLL_UNLOCK   status=0xA8[CDTC,TFSLC,WIR] db=0/3 active=False pending_cycles=0 occ=1
  CAN_TX_TIMEOUT  status=0xAF[TF,TFTOC,PDTC,CDTC,TFSLC,WIR] db=2/2 active=True pending_cycles=2 occ=1
  SPI_CRC_ERR     status=0x00[-] db=0/2 active=False pending_cycles=0 occ=0
  safety=SAFE_STATE

-- UDS 0x19 读取与 0x14 清除（CAN_TX_TIMEOUT 仍处于物理故障中）--
0x19 0x02 mask=0x08 -> 59 02 FF C1 00 01 A8 C1 00 02 AF
0x14 clear -> 54
after clear while CAN_TX_TIMEOUT still active: safety=DEGRADED (live fault still isolated)
  RF_PLL_UNLOCK   status=0x50[TNCSLC,TNCTOC] db=0/3 active=False pending_cycles=0 occ=0
  CAN_TX_TIMEOUT  status=0x50[TNCSLC,TNCTOC] db=2/2 active=True pending_cycles=0 occ=0
  SPI_CRC_ERR     status=0x50[TNCSLC,TNCTOC] db=0/2 active=False pending_cycles=0 occ=0
  safety=DEGRADED
0x19 0x02 mask=0x08 after clear -> 59 02 FF

-- cycle 4: 故障修复后再清/再运行 --
  RF_PLL_UNLOCK   status=0x00[-] db=0/3 active=False pending_cycles=0 occ=0
  CAN_TX_TIMEOUT  status=0x00[-] db=0/2 active=False pending_cycles=0 occ=0
  SPI_CRC_ERR     status=0x00[-] db=0/2 active=False pending_cycles=0 occ=0
  safety=NORMAL
0x14 clear -> 54
  RF_PLL_UNLOCK   status=0x50[TNCSLC,TNCTOC] db=0/3 active=False pending_cycles=0 occ=0
  CAN_TX_TIMEOUT  status=0x50[TNCSLC,TNCTOC] db=0/2 active=False pending_cycles=0 occ=0
  SPI_CRC_ERR     status=0x50[TNCSLC,TNCTOC] db=0/2 active=False pending_cycles=0 occ=0
  safety=NORMAL

-- ECC / CRC 错误计数 --
crc after 3 frames (2 errors): crc_errors=2/3 safety=NORMAL
crc after 4th frame: crc_errors=3/4 safety=DEGRADED
ecc sec window sum=2/4 safety=DEGRADED
ecc sec threshold reached: sec_total=3 safety=DEGRADED
ecc ded: ded_total=1 safety=SAFE_STATE

-- reset reason / watchdog / black box --
after reboot: reset_reason=WATCHDOG boot_count=2 safety=NORMAL
blackbox: capacity=8 stored=8 total=25 dropped=17
  last: safety stays DEGRADED (ECC SEC rate 3/4)
  last: ECC DED=1 total=1
  last: safety DEGRADED->SAFE_STATE (ECC DED=1)
  last: WATCHDOG reset: adaptive task missed 2 deadlines
```

读输出时抓住这些转折：

1. **单点毛刺**：只失败 1 次，`debounce` 到 1/3，没有置 TF，DTC 状态仍是 `0x50`；持续注入到第 3 次成熟，状态变 `0x73`（end-of-cycle 前），并立刻把安全状态推到 `SAFE_STATE`。
2. **周期结束**：`finish_test_cycle()` 把 TNCSLC/TNCTOC 清掉，置 PDTC/CDTC/WIR，`RF_PLL_UNLOCK` 变 `0xAF`；之后愈合只清 TF，剩余 `0xAE` 与切换到下一周期后的 `0xA8` 保留 CDTC/TFSLC/WIR。
3. **CAN 超时需两周期**：周期 2 结束是 `0xA7`（pending 但未 confirmed），周期 3 结束变 `0xAF` 才 confirmed；说明 `confirm_cycles=2` 跨操作循环。
4. **清故障时实时故障仍在**：`0x14` 后所有状态回 `0x50`，但 `CAN_TX_TIMEOUT` 的 `active=True`，安全状态从 `SAFE_STATE` 落到 `DEGRADED` 而不是 `NORMAL`；周期 4 愈合后状态回 `0x00`、安全状态才回 `NORMAL`。
5. **ECC/CRC**：CRC 4 帧错 3 帧超阈值 → `DEGRADED`；ECC SEC 窗口累计 3 次 → `DEGRADED`；DED=1 立即 `SAFE_STATE`。看门狗复位后 `reset_reason=WATCHDOG`、`boot_count=2`，安全状态随重启回 `NORMAL`，但黑匣子保留了复位原因。
6. **黑匣子满**：容量 8、累计 25 条、丢弃 17 条；环形日志优先保留最近事件，丢最旧的不阻塞写入。

## 对比与取舍

| 决策点 | 方案 A | 方案 B | 取舍 |
|---|---|---|---|
| 故障判定 | 一次异常直接置位 | 防抖（计数/时间窗/滞回） | A 误报高、恢复抖；B 需调参，但要考虑防抖窗口内是否已有危险输出（安全机制可并行不等防抖） |
| DTC 记忆 | 只存 bool | 8-bit 状态 + pending/confirmed + 快照 | bool 无法区分偶发/确认/待定；状态字节可支撑售后与早期预警，NVM 与逻辑更复杂 |
| 安全状态依据 | 只看 DTC 状态位 | 实时故障 + DTC + 外部监控共同判定 | 只看 DTC：清除后可能错误解除隔离；只看实时：重启/愈合后无证据。两者结合并用 latch/策略明确 |
| 日志 | 直接写 flash/UART | 固定容量环形 RAM + 异步落 NVM | 直接写会阻塞、磨损、掉电损坏；环形日志需接受“丢旧”并记录 dropped |
| ECC 处理 | 所有 ECC 错误都立即停机 | SEC 计数阈值、DED 立即安全状态 | SEC 过度反应会频繁降级；DED 延迟会运行在不可信内存上 |
| 故障存储 | 放应用 RAM | NVM/保留域 + CRC | RAM 掉电丢失，无法跨复位定位；NVM 要处理磨损、掉电与老化 |

## 踩雷集锦

- **错误直觉：传感器读一次异常就立刻置 DTC、点亮警告，这样最安全。**
  正确认识：瞬态毛刺、EMI、采样抖动会产生大量误报和“狼来了”。诊断事件要防抖（计数/时间窗/滞回），但**功能安全的关键监控不能只等防抖**：对影响安全的故障，安全路径可以先用更快的监控触发限制输出，再按防抖规则记录/确认 DTC。两层职责分开。
- **错误直觉：执行 0x14 清除 DTC 后，说明故障没了，安全状态可以一起回 NORMAL。**
  正确认识：0x14 清的是故障记忆；实时故障仍在时，隔离必须保持（脚本演示清除后安全状态仍 `DEGRADED`）。反过来，故障确实修复后要重算安全状态，不能永远锁在 SAFE_STATE。清除逻辑和隔离逻辑要围绕“实时故障 + 状态位”统一重算。
- **错误直觉：黑匣子/日志直接写 flash 或 UART，反正低频。**
  正确认识：高频故障（CRC 错误风暴、PLL 抖动、总线错误）会让日志写满、阻塞任务或写爆 flash 磨损；ISR 里更不能同步写 flash。用固定容量环形缓冲 + 丢弃计数 + 异步落盘，并给日志加 CRC/长度/版本，避免掉电写出半条损坏记录。
- **错误直觉：DTC 记下来、仪表能看到就够了，不需要触发任何隔离。**
  正确认识：诊断记录是“证据”，故障隔离是“动作”。关键故障（RF PLL 失锁、ECC DED）必须触发安全状态或降级输出，否则 ECU 一边报故障一边继续输出不可信目标，功能安全形同虚设。隔离动作与 DTC 记录要能分别测试。
- **错误直觉：复位原因放普通变量，重启后读一下寄存器就行；看门狗只要喂就行。**
  正确认识：复位原因寄存器可能只表示“最近一次复位”，上电初始化会覆盖；应在启动早期读走并存保留域/NVM。看门狗要由“任务健康检查”决定是否喂（窗口看门狗更严），不能无条件喂；复位后记录原因并走自检/降级流程。
## 进阶：再往深一层

- **AUTOSAR DEM 事件记忆**：事件（event）有去抖算法（counter-based/time-based）、operation cycle 状态、aging（老化：长期无故障从 memory 移除）、healing（自愈：confirmed 在若干周期无故障后清除）、event memory（primary/secondary）、snapshot/extended data record；NvM 负责持久化。读 AUTOSAR DEM 规范时把本章 `Dem` 的 `FaultRecord` 对照过去，能快速理解量产配置项。
- **DTC 格式与 0x19 子功能**：3 字节 DTC 可映射 OBD-II 的 P/C/B/U 编码，也可直接用 OEM 自定义编码；`0x19 0x04` 读快照、`0x19 0x06` 读扩展数据、`0x19 0x0A` 读支持的 DTC、`0x19 0x0E` 读严重度等。DTCStatusAvailabilityMask 告诉 Tester 哪些状态位被支持；不要假设所有 ECU 都支持 WIR。
- **E2E 保护与通信故障**：AUTOSAR E2E（End-to-End）用 CRC + 计数器/DataID 保护安全相关报文，能区分“丢帧/重复/乱序/篡改”与普通 CRC 错误；雷达/域控之间如果传输安全相关数据，E2E 状态（OK/REPEATED/WRONG_SEQUENCE/CRC_ERROR）应喂给故障管理，而不是只统计 CAN 控制器错误。
- **FTTI 与看门狗预算**：故障检测 + 防抖 + 安全状态切换必须在 FTTI（Fault Tolerant Time Interval）内完成；看门狗窗口、任务周期、DTC 记录（可异步）要和 FTTI 预算一起排。Ch 28 会把 ISO 26262 的 ASIL、安全状态、FTTI 与安全机制展开。
- **黑匣子与现场诊断**：事件日志除了内部 RAM/NVM，还可以通过 UDS 0x19 扩展数据或 OEM 自定义 DID 导出；导出要有权限与速率限制，避免售后工具拉日志时影响雷达实时任务。日志格式最好带版本号、时间戳（同步时钟/上电 tick）、事件码、参数，便于跨固件版本解析。

## 动手练习

1. 把 `RF_PLL_UNLOCK` 的 `debounce` 改为 5、`heal` 改为 2，重跑并记录单点毛刺、持续故障、愈合三个阶段的状态字节与安全状态；解释 `heal` 太小会有什么风险。
2. 把 `CAN_TX_TIMEOUT` 的 `confirm_cycles` 改为 1 与 3，对比周期 2/3 的状态（`0xA7`/`0xAF`），并思考 continuous pending 与 confirmed 的差别对售后排查的价值。
3. 在 `uds_clear_dtc()` 中故意清掉 `fault_active`，复现“清除后安全状态错误回到 NORMAL”的 bug；然后写一个测试断言：物理故障仍在时清除后 `safety != "NORMAL"`。
4. 给 `BlackBox` 增加事件类型/时间戳/CRC 字段，并实现“每 10 条或安全状态变化时异步落盘”的伪代码；讨论掉电写入半条记录如何校验与恢复。
5. 给 `IntegrityMonitor` 增加窗口滑动打印（4 帧内 CRC 错误数序列），把 CRC 阈值改为 2 或 5，观察 DEGRADED 的触发时机；比较 CRC 与 ECC SEC/DED 的不同处理策略。
6. 增加一个模拟的 `reset_reason` 寄存器读取：启动时读取后清零，并把 `POWER_ON/WATCHDOG/SOFTWARE/BROWNOUT` 写入黑匣子；用两次运行验证 `boot_count` 与最近复位原因。
7. （`guided`）在真实 MCU/SoC 上找三项资料：复位原因寄存器、看门狗喂狗窗口、ECC 错误中断/状态位；写下从故障发生到安全状态动作的 FTTI 预算表（检测周期、防抖、执行时间）。

## 本章重点整理

- 故障处理是闭环：采样 → 防抖 → DTC 状态机 → 安全状态隔离 → 0x19/0x14 接口 → 黑匣子/复位原因证据。
- DTC 状态字节描述测试与确认生命周期：TF/TFTOC/PDTC/CDTC/TNCSLC/TFSLC/TNCTOC/WIR；单次毛刺不应成熟，confirmed 需跨周期条件，清除后回到“未完成”而清除实时故障。
- 防抖用计数/时间窗/滞回；关键安全监控可与诊断防抖并行，不能因为等防抖而延误安全状态动作。
- 安全状态必须由实时故障与 DTC 状态共同重算：清 DTC 不等于故障消失；关键故障 latch 到清除/复位，非关键降级；ECCSEC 用速率阈值，DED 立即安全。
- 冻结帧记录首次成熟时的上下文；黑匣子用固定容量环形缓冲、满时丢旧并计 dropped，写入不能阻塞 ISR/控制环；两者都要能跨复位保留。
- 复位原因要启动早期读走并存 NVM/保留域；看门狗由健康任务监督决定喂狗；日志与 DTC 存储要考虑掉电、磨损与校验。
- UDS 0x19 0x02 按 mask 读 DTC（3B DTC + 1B status），0x14 清组；量产通常还会配合 0x85/0x28 在刷写期间暂停记录与通信（Ch 24）。

## 自我检核

- [ ] 不看笔记，能画出故障从采样到 DTC、安全状态、黑匣子的处理链路，并标出防抖与 operation cycle 的位置。
- [ ] 能解释状态字节 `0x50`、`0x73`、`0xAF`、`0xA8` 各由哪些 bit 组成，以及 `0x19 0x02 0x08` 为什么会筛中或漏掉某条 DTC。
- [ ] 能说明“清故障后安全状态仍 DEGRADED”的原因，并指出如果清 DTC 时错误归零 `fault_active` 会造成什么后果。
- [ ] 能解释为什么 CAN 超时在周期 2 是 pending-only（`0xA7`）、周期 3 才 confirmed（`0xAF`），以及这样设计的好处。
- [ ] 能说出 SEC 与 DED 的处理差异、CRC 错误窗口阈值的意义，以及为什么所有错误都立即 SAFE_STATE 或都只记日志都不对。
- [ ] 能说明黑匣子环形缓冲在满时怎么做、为什么不能在 ISR 里直接写 flash，以及 dropped 计数有什么用。
- [ ] 能说出复位原因为什么要尽早读走并保存，看门狗“无条件喂狗”和“只由健康任务喂狗”的差别。
- [ ] 能指出本章 `Dem` 与完整 AUTOSAR DEM 的三个差异（例如 aging、healing、NvM/扩展数据），知道进阶要看什么。

## 延伸阅读

- **[ISO 14229-1:2020 — Unified diagnostic services (UDS) Part 1](https://www.iso.org/standard/72439.html)**
  - **读哪里**：DTC 状态字节定义、`0x19` ReadDTCInformation 各子功能、`0x14` ClearDiagnosticInformation、DTCStatusAvailabilityMask。
  - **能学到什么**：本章状态位与 0x19/0x14 响应的规范依据；写诊断规范或做诊断仪时的对照表。
  - **前提**：先跑通 Ch 23 的 UDS server 与本章脚本。
- **[AUTOSAR Classic Platform — Specification 文档集（DEM / DCM / NvM / E2E）](https://www.autosar.org/standards/classic-platform/)**
  - **读哪里**：DEM 的事件去抖、事件记忆、aging/healing、快照与扩展数据；E2E 协议规范的状态机。
  - **能学到什么**：把教学模型映射到量产 BSW 配置与分层；理解 Event、Operation Cycle、DTC 记忆的关系。
  - **前提**：了解本章 DTC 生命周期概念；规范篇幅大，按模块检索。
- **[ISO 26262:2018 — Road vehicles — Functional safety](https://www.iso.org/standard/68383.html)**
  - **读哪里**：安全状态、FTTI、安全机制、故障检测与降级相关概念（Part 4/5/6 视你的角色选读）。
  - **能学到什么**：为什么故障必须隔离到安全状态、FTTI 如何约束检测与防抖预算；Ch 28 会展开。
  - **前提**：先有本章“记录 vs 隔离”的区分；标准本身需要获取正式文本。
- **[AUTOSAR E2E Protocol Specification（PRS_E2EProtocol，在 AUTOSAR 标准页检索）](https://www.autosar.org/standards/classic-platform/)**
  - **读哪里**：E2E Profile 的 CRC、计数器、DataID 与接收端状态判断。
  - **能学到什么**：把“CRC 错误计数”从链路层提升到端到端安全通信，理解重复/丢失/乱序/篡改如何被检测并接入故障管理。
  - **前提**：了解 CAN 帧与 CRC；先读本章通信 CRC 计数部分。
- **[Linux Kernel Documentation — Watchdog API / CAN](https://docs.kernel.org/)**
  - **读哪里**：watchdog 子系统文档（`watchdog` 章节）与 CAN 错误帧/统计相关章节，用于域控 Linux 侧对照。
  - **能学到什么**：Linux 域控上看门狗设备与 `can_err` 统计如何接入用户态健康监控；与 MCU 看门狗/复位原因做平台对比。
  - **前提**：有 Linux 驱动/系统编程背景；具体 API 以你内核版本文档为准。

下一章从车内 CAN 诊断跳到车载以太网：DoIP 如何承载 UDS、SOME/IP 如何做面向服务通信，以及什么时候该用 CAN、什么时候该用以太网。

→ [Ch 26 DoIP 与 SOME/IP](./26-doip-and-someip.md)
