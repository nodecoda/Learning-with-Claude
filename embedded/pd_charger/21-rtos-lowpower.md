# Ch 21 — RTOS、实时性与低功耗：Superloop、优先级反转、看门狗与 Sleep/Wake

> **目标**：建立 PD 充电器固件的实时性直觉：比较 superloop 与抢占式 RTOS 的 GoodCRC 响应，理解优先级反转与 mutex 优先级继承，掌握定长队列的突发吸收与溢出策略、窗口看门狗、sleep/wake 的功耗/唤醒延迟取舍，以及栈高水位测量；运行 `21_rtos_lowpower.py`，核对 superloop 最坏等待 `2772µs` vs RTOS `12µs`、优先级反转 `7 ticks` vs 继承 `3 ticks`、`cap=4` 丢 4 条/`cap=8` 丢 0、看门狗 `gap=110ms -> RESET`、`20% RUN + 80% STOP` 平均 `3.04mA`、栈峰值 `408B`/剩余 `616B (60%)`。

> **环境**：Linux x86_64，Python 3.14.4（`.scratch/radar-env/bin/python`），本章脚本 [`code/21_rtos_lowpower.py`](./code/21_rtos_lowpower.py)。脚本是确定性离散仿真，不依赖真实 RTOS、MCU 或电流表；本机未运行 FreeRTOS/STM32 板级测试。所有时间、电流、栈帧大小都是**教学假设**，换 MCU/RTOS 后必须用逻辑分析仪、电流表、DWT/GPIO 打点和栈颜料/高水位 API 实测。

## 为什么需要这个？

PD 充电器的“实时”不是指每秒算多少条消息，而是**每个 deadline 前必须完成**：

- `GoodCRC` 在 PD 链路层是很短的时间窗口，接收端应在收到有效消息后尽快确认；主循环被 2ms 的 UI 刷屏卡住，链路就会超时重试；
- ADC/DMA 采样、功率环和 PPS 调压要在控制周期内完成，不能因为日志/通信任务抖一下就让环路失稳；
- TCPC 状态、VBUS/CC 状态和故障事件必须在保护窗口内响应，过流/过压不是“下一个 superloop 周期再看”；
- 低功耗模式要同时满足待机电流、CC attach 唤醒、VBUS 监测和 GoodCRC 唤醒延迟；
- 看门狗必须能发现真死锁/任务饿死，不能被低优先级任务或中断无脑喂狗掩盖；
- 栈必须在最坏嵌套中断/回调/RTOS 上下文切换后仍有安全余量。

桌面测试常只看“平均响应 100µs，挺快”。但嵌入式失效往往发生在最坏释放相位、最长任务、队列突发或一个中优先级任务插队时。本章用整数 tick 和确定性模型把“最坏情况”算出来，再映射到 FreeRTOS/Cortex-M 的实际配置与测量方法。

## 先建立直觉

### 1. Superloop 的等待时间 = 一轮所有任务 WCET 之和

脚本的五个任务（优先级数字越小越紧急）：

```text
pd_goodcrc   p1   12µs / 1ms
adc_dma      p2   60µs / 1ms
power_ctrl   p3  200µs / 1ms
comms        p4  500µs / 10ms
ui_log       p5 2000µs / 100ms
```

若把它们放在一个顺序执行的 superloop 里，GoodCRC 检查最坏要等前面/后面的所有任务跑完一轮：

```text
12 + 60 + 200 + 500 + 2000 = 2772µs
```

这已经远超一个 30µs 级的 GoodCRC 教学窗口。更糟的是，平均等待约 `1386µs`，但偶发的最坏等待 `2772µs` 才是协议超时的来源。RTOS 中若 `pd_goodcrc` 是最高优先级且能抢占，理想响应是 `12µs`（不含中断延迟、调度器开销和临界区）；但这要求长任务可被抢占，且 ISR 足够短。

```text
Superloop:  [pd 12][adc 60][power 200][comms 500][ui_log 2000] -> 最坏 2772µs
RTOS:       [pd 12]  <-- 高优先级到达可抢占长任务，理想 12µs
```

### 2. 优先级反转：高优先级被中优先级“间接堵住”

```text
t:       0    1    2    3    4    5    6    7
无继承:  L    M    M    M    M    L    L    H
有继承:  L    L    L    H    M    M    M    M
         ↑L持锁 ↑H等锁 ↑L继承H优先级并放锁 ↑H完成
```

- `L(p5)` 先拿到 I2C 锁；
- `H(p1)` 到达后需要同一把锁，被阻塞；
- `M(p3)` 到达并抢占 `L`，因为 `M` 比 `L` 高；
- 没有优先级继承时，`H` 只能等 `M` 跑完、`L` 再跑完并放锁，实测延迟 **7 ticks**；
- 有继承时，`L` 临时继承 `H` 的优先级，抢占 `M` 并尽快放锁，`H` 实测延迟 **3 ticks**。

注意：`sleep`/二值信号量不会继承优先级；保护共享资源要用带优先级继承的 **mutex**（FreeRTOS mutex）或优先级天花板资源协议（AUTOSAR OS）。ISR 内不允许拿 mutex，也不能阻塞等锁。

### 3. 队列是“吸收突发”，不是“无限缓存”

ISR 每 tick 生产 3 条事件，任务每 tick 消费 2 条。容量 4 时，队列很快满，6 tick 内丢 4 条；容量 8 时 6 tick 内不丢，深度轨迹升到 6。容量 8 只是把问题推迟：如果长期生产 3/tick、消费 2/tick，队列仍会涨到满。真正要解决的是**平均生产速率、任务 WCET、合并策略和关键事件保留**。

### 4. 低功耗是占空比问题，不是“选最省电模式”

```text
20% RUN（12mA） + 80% STOP（0.8mA）
= 0.2 × 12 + 0.8 × 0.8 = 3.04mA
```

纯 RUN 是 12mA，平均降到 3.04mA，约 3.9 倍。代价是 STOP 唤醒延迟 10µs、某些唤醒源和时钟被关闭；如果为了省电把 CC attach 或 VBUS 比较器也关了，可能无法按规范唤醒或漏掉保护事件。

## 核心实现与真实输出

### 运行命令

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/21_rtos_lowpower.py
```

### 实测输出（本机 Python 3.14.4）

```text
== 1. Superloop vs RTOS：GoodCRC 响应延迟 ==
任务表: [('pd_goodcrc', 'p1', '12us'), ('adc_dma', 'p2', '60us'), ('power_ctrl', 'p3', '200us'), ('comms', 'p4', '500us'), ('ui_log', 'p5', '2000us')]
superloop 一轮 WCET 总和=2772us；PD 任务最坏等待≈2772us (平均≈1386us)
RTOS 抢占：同优先级/更高优先级到达时立即抢占，PD 延迟≈12us
教学窗口 30us（GoodCRC 级）: superloop 无法满足，RTOS 也需要把长任务拆小并控 ISR
改进：把 ui_log 2000us 拆成 10x200us 或用 DMA/UART 中断分批；superloop 仅在拆分后仍可能错过 1386us 级事件

== 2. 优先级反转：L 持 I2C 锁，H 等锁，M 抢占 CPU ==
inherit=False 时间线(每 tick 运行任务)=['L(p5)', 'M(p3)', 'M(p3)', 'M(p3)', 'M(p3)', 'L(p5)', 'L(p5)', 'H(p1)'] H 延迟=7 ticks
inherit=True  时间线(每 tick 运行任务)=['L(p5)', 'L(p5)', 'L(p5)', 'H(p1)', 'M(p3)', 'M(p3)', 'M(p3)', 'M(p3)'] H 延迟=3 ticks
无继承：H 等 L，L 被 M 抢占 -> H 延迟 6 ticks；有优先级继承：L 临时提升到 H 的优先级 -> H 只需 2 ticks。真实 RTOS 用 mutex priority inheritance；ISR 内禁止拿 mutex。

== 3. 定长队列：ISR 生产 vs 任务消费 ==
cap=4 深度轨迹=[1, 2, 2, 2, 2, 2] dropped=4 结论=修复：增大队列/合并事件
cap=8 深度轨迹=[1, 2, 3, 4, 5, 6] dropped=0 结论=可吸收突发
队列满时必须显式计数/合并（例如 alert 事件合并为 1 bit），不能静默覆盖。

== 4. 看门狗：独立任务喂狗 vs 被长任务饿死 ==
  t= 50ms gap=50ms -> feed OK
  t=100ms gap=50ms -> feed OK
  t=150ms gap=50ms -> feed OK
  t=260ms gap=110ms >= timeout 100ms -> RESET
因此看门狗刷新应放在独立最高/次高优先级任务（或由定时器/窗口外设），并由运行态检查表确认各任务心跳都在推进。

== 5. Sleep / Wake：低功耗与唤醒延迟 ==
  RUN        12.000mA  wake_latency=0us
  SLEEP(WFI)  3.000mA  wake_latency=2us
  STOP        0.800mA  wake_latency=10us
  STANDBY     0.015mA  wake_latency=1ms
占空比 20% RUN + 80% STOP -> 平均 3.04mA（纯 RUN 12mA，静态功耗降 3.9x）
注意：CC attach / VBUS / ADC 过流比较器唤醒需在 STOP 下保持；唤醒后 100ms tCCDebounce 内完成去抖，GoodCRC 路径不能被低功耗延迟拖慢。

== 6. 栈高水位（颜料法 0xA5）==
  call main           frame= 48B SP_depth= 48B
  call pd_task        frame= 96B SP_depth=144B
  call protocol_send  frame=128B SP_depth=272B
  call crc32_loop     frame= 64B SP_depth=336B
  call isr_nested     frame= 72B SP_depth=408B
峰值使用=408B 剩余=616B (60%) 未涂改字节=616B
安全规则：高水位应保留 >=20% 余量（本栈需 <= 819B）；若再嵌套 1 层 ISR 72B -> 480B，仍 OK；多核/回调需单独算。
```

> **计法说明**：优先级反转的逐 tick 输出是 `7 ticks`（无继承）和 `3 ticks`（有继承），从 `H` 到达 tick `t=1` 计到完成 tick `t=7`/`t=3`（含首尾）；脚本末尾固定的说明文字仍写 `6/2 ticks`，那是旧文案，本章以时间线和输出行为准。`H` 到达 `t=1` 后，无继承完成于 `t=7`，含首尾共 7 ticks；继承后完成于 `t=3`，共 3 ticks。

### 关键数字一览

| 指标 | 实测值 | 含义 |
|---|---|---|
| superloop 一轮 WCET | `2772µs` | 所有任务顺序执行之和；GoodCRC 最坏等待 |
| RTOS 理想 PD 延迟 | `12µs` | 高优先级可抢占，不含 ISR/调度/临界区开销 |
| 优先级反转（无继承） | `7 ticks` | `L` 持锁被 `M` 抢占，`H` 被间接阻塞 |
| 优先级继承 | `3 ticks` | `L` 临时继承 `H` 优先级，尽快放锁 |
| 队列 `cap=4` | `dropped=4` | 3 生产/2 消费持续 6 tick，突发溢出 |
| 队列 `cap=8` | `dropped=0` | 同场景可吸收，深度最高 6 |
| 看门狗 `gap=110ms` | `RESET` | 超过 100ms 超时；窗口 20ms 内还会判过早 |
| 20% RUN + 80% STOP | `3.04mA` | 平均电流，纯 RUN 12mA 的约 1/3.9 |
| 栈峰值/剩余 | `408B / 616B (60%)` | 1024B 栈；再加 72B 嵌套 ISR 为 480B |

### 关键代码：任务表、优先级反转和队列

以下摘自 `embedded/pd_charger/code/21_rtos_lowpower.py`（第 11–17、45–82 行）；运行命令见上一节。

```python
TASKS = [  # (任务, 优先级, 单次 WCET us, 周期 ms)
    ("pd_goodcrc", 1, 12, 1),
    ("adc_dma", 2, 60, 1),
    ("power_ctrl", 3, 200, 1),
    ("comms", 4, 500, 10),
    ("ui_log", 5, 2000, 100),
]
```

```python
def inversion_run(inherit: bool) -> tuple[list[str], int]:
    tasks = [RTTask("L(p5)", 5, 0, 3, holds_mutex=True),
             RTTask("H(p1)", 1, 1, 1, needs_mutex=True),
             RTTask("M(p3)", 3, 1, 4)]
    holder: RTTask | None = None
    trace: list[str] = []
    h_finish = None
    for t in range(12):
        # ... 到达、阻塞/继承、选择最高优先级就绪任务并运行一个 tick ...
        elig.sort(key=lambda x: (x.boost if x.boost is not None else x.prio, x.name))
        cur = elig[0]
        trace.append(cur.name)
        cur.remaining -= 1
        # ... 持锁者记录、完成后释放 holder、清 boost ...
    return trace, (h_finish - 1 + 1) if h_finish is not None else -1
```

队列与看门狗的关键逻辑（第 95–130 行）：

```python
for t in range(6):
    for msg in range(3):          # 每 tick 3 条事件（如 PD RX + 状态）
        if len(q) >= cap:
            dropped += 1
        else:
            q.append(t * 10 + msg)
    for _ in range(2):            # 任务每 tick 消费 2 条
        if q:
            q.popleft()
    depth_log.append(len(q))
```

```python
for t in (50, 100, 150, 260, 310):
    gap = t - last
    if gap >= timeout_ms:
        print(f"  t={t:3d}ms gap={gap}ms >= timeout {timeout_ms}ms -> RESET")
        break
    if gap <= window_ms:
        print(f"  t={t:3d}ms gap={gap}ms <= window {window_ms}ms -> RESET(过早)")
        break
    print(f"  t={t:3d}ms gap={gap}ms -> feed OK")
    last = t
```

这段代码用确定性 tick 模拟优先级排序、阻塞、继承、队列生产和消费、窗口看门狗；它没有模拟真实 RTOS 的上下文切换、中断延迟和 tick 抖动，所以不能把 `12µs` 当成真实板级指标，只能用作设计预算的起点。

### 关键代码：sleep 与栈颜料法

以下摘自 `21_rtos_lowpower.py`（第 133–163 行）：

```python
modes = [("RUN", 12.0, "0us"), ("SLEEP(WFI)", 3.0, "2us"),
         ("STOP", 0.8, "10us"), ("STANDBY", 0.015, "1ms")]
avg_ma = 0.20 * 12.0 + 0.80 * 0.8
print(f"占空比 20% RUN + 80% STOP -> 平均 {avg_ma:.2f}mA（纯 RUN 12mA，"
      f"静态功耗降 {12.0 / avg_ma:.1f}x）")

stack_size = 1024
stack = bytearray([0xA5]) * stack_size
frames = [("main", 48), ("pd_task", 96), ("protocol_send", 128),
          ("crc32_loop", 64), ("isr_nested", 72)]
depth = 0
for name, size in frames:
    stack[depth:depth + size] = bytes([0x5A]) * size
    depth += size
```

栈颜料法（paint pattern）的原理是：启动时把未使用的栈区写成 `0xA5`，运行一段时间后从栈底往高地址扫描，第一次不再是 `0xA5` 的位置就是历史最低栈指针（高水位）。`408B` 是这组调用帧之和，`616B` 未涂改，说明按这个模型峰值占用 408B；真实目标还要用 `uxTaskGetStackHighWaterMark()`、栈溢出钩子或 MPU guard 实测。

## 底层机制

### 1. Superloop 与抢占式 RTOS 的边界

Superloop 的优点是简单、无锁、行为可预测；缺点是**每个任务的响应时间受所有其他任务影响**。若所有任务总 WCET 是 2772µs，GoodCRC 的最坏等待就是 2772µs（若它在队尾）或接近 2772µs（若它访问共享资源/等待）。把它拆成更短的任务、用 DMA/UART 中断分批，或提高其优先级，才有机会接近 30µs 窗口。

RTOS 的响应时间不是“WCET = 12µs”这么简单，至少包括：

```text
response = ISR latency + scheduler overhead + task WCET
         + higher-priority interference + blocking time
```

因此 RTOS 也需要：

- 保证 `pd_goodcrc`/协议任务优先级高于日志/UI；
- 把 `ui_log` 2000µs 拆成多个 ≤200µs 的片段，或交给 DMA/低优先级任务；
- 关中断临界区尽量短，ISR 只做“清中断 + 发队列/置位”，不要在 ISR 里跑 2ms 的日志；
- 用实际 DWT 周期计数或 GPIO 翻转测最坏响应，而不是只读平均值。

### 2. 优先级反转与继承

优先级反转有三个必要条件：高优先级任务等待低优先级任务持有的资源、中优先级任务可抢占低优先级任务、低优先级任务不能尽快释放资源。脚本的 `L(p5)` 持 I2C 锁、`H(p1)` 等锁、`M(p3)` 抢占，正好构成经典场景。

- **无继承**：`H` 等 `L` 放锁，但 `L` 被 `M` 抢占，`H` 实际等待 `M` 的 4 tick + `L` 剩余 3 tick，含到达首尾共 7 tick。
- **有继承**：`H` 阻塞时把 `L` 提升到 `p1`，`L` 在 `t=1,t=2` 连续运行并放锁，`H` 在 `t=3` 完成，共 3 tick。

工程要点：

- 保护共享外设/I2C 上下文用 **mutex**（支持优先级继承），不要用二值信号量替代；
- 临界区尽量短，锁内不做阻塞 I2C/等待/日志；
- 避免嵌套锁和锁顺序反转；继承不能解决死锁；
- ISR 里不能拿 mutex；ISR 与任务共享数据用 `FromISR` 队列/通知，而不是阻塞锁；
- AUTOSAR OS 可用 priority ceiling/resource 协议替代继承；FreeRTOS 的任务优先级数值越大越高，Cortex-M NVIC 数值越小越紧急，别混淆。

### 3. 定长队列与突发吸收

脚本的稳态假设是“每 tick 生产 3、消费 2”，所以**平均净增长 1/tick**。容量 4 时：

```text
t0: 产3 消2 -> 1
t1: 1+3=4 消2 -> 2
t2..t5: 先满到 4，每 tick 丢 1，再消 2 -> 2（共丢 4）
```

容量 8 时 6 tick 内最高到 6，没有丢；但如果再跑 3 tick，仍会到 8 并开始丢。因此：

1. **长期稳定条件**是平均生产速率 ≤ 消费能力（或生产有背压/合并）；
2. **突发吸收**靠容量和优先级：为关键事件留槽，低价值遥测可合并/丢弃；
3. **不要静默覆盖**：满队列时显式记 `dropped/high_water`，把“丢的是哪类事件”上报；
4. **ISR 生产用 `xQueueSendFromISR`**，检查返回值并在必要时 `portYIELD_FROM_ISR`；任务消费用阻塞 `xQueueReceive`，避免忙轮询。

### 4. 窗口看门狗与任务心跳

脚本设置 `window_ms=20`、`timeout_ms=100`：

- 喂狗间隔 `≤20ms` 会被窗口看门狗判为“过早”，可能复位；
- 间隔 `≥100ms` 判为超时，复位；
- 正常区间是 `(20ms, 100ms)`；测试在 50/100/150ms 喂狗均 OK，下一次 260ms 间隔 110ms，触发 RESET。

看门狗设计要点：

- 优先用**独立硬件看门狗**（如 STM32 IWDG，独立 LSI），不要只靠软件定时器；
- 喂狗放在独立高优先级监控任务，或由硬件窗口外设服务；不要放在 idle 任务或低优先级日志任务里，否则长任务会把喂狗饿死；
- 不要“无脑喂狗”：监控任务检查各任务心跳/状态机/关键标志，确认系统真的在推进才喂；
- 估算 LSI 容差（例如 ±40%）对窗口的影响，留足余量；
- 调试器暂停/断点可能触发看门狗，调试与量产配置要区分并记录。

### 5. Sleep / Wake 与 PD 约束

| 模式 | 电流（模型） | 唤醒延迟（模型） | 保留/代价 |
|---|---:|---:|---|
| RUN | `12.000mA` | `0µs` | 全部功能可用，功耗最高 |
| SLEEP(WFI) | `3.000mA` | `2µs` | CPU 停、外设时钟可保留，适合短空闲 |
| STOP | `0.800mA` | `10µs` | 多数时钟关闭，需配置唤醒源/保留关键比较器 |
| STANDBY | `0.015mA` | `1ms` | 更低功耗，唤醒慢，可能丢状态/需重新初始化 |

20% RUN + 80% STOP 的平均电流：

```text
I_avg = 0.20 × 12.000 + 0.80 × 0.800 = 3.04mA
```

进入 STOP 前必须确认：

- **CC attach / VBUS / ADC 过流比较器**能唤醒（或对应 EXTI/COMP 仍工作），否则插拔/故障被漏掉；
- 唤醒后能在 100ms `tCCDebounce` 窗口内完成去抖和状态确认；
- GoodCRC 等协议热路径不被低功耗延迟拖慢；如果协议活跃时进入 STOP，要保证发送/接收中断能及时唤醒并恢复 TCPC 状态；
- 时钟恢复、I2C TCPC 重新同步、ADC 采样有效性和看门狗计数都要在唤醒流程中处理；
- 用实测电流表 + 唤醒时间测量验证，而不是只把脚本中的 `0.8mA/10µs` 当产品指标。

### 6. 栈高水位与最坏调用链

脚本的调用链：

```text
main 48 + pd_task 96 + protocol_send 128 + crc32_loop 64 + isr_nested 72 = 408B
```

`stack_size=1024B`，剩余 `616B`，即 60% 空闲。安全规则要求至少 20% 余量，即使用峰值 ≤ `819B`；再加 72B ISR 仍为 480B，模型上 OK。但真实分析还要加：

- Cortex-M 异常入栈帧（MSP/PSP、xPSR、PC、LR、R12、R3–R0，可能 8 字 = 32B；FPU 扩展帧更大）；
- 嵌套中断、RTOS 上下文切换保存的 R4–R11/PSP；
- 库函数/回调/协议栈内部更深调用；
- 编译器栈对齐、局部数组和 `printf` 等临时缓冲；
- 多任务各自的栈，而不是一个全局栈。

测量方法：启动时用 `0xA5` 填满任务栈，运行覆盖所有模式/异常后检查最低未涂改地址；FreeRTOS 用 `uxTaskGetStackHighWaterMark()` 读取历史最小余量；溢出检测用 `configCHECK_FOR_STACK_OVERFLOW`、钩子或 MPU guard 页。不要把“仿真里还剩 60%”直接当目标板结论。

## 进一步用法

### 映射到 FreeRTOS/Cortex-M

1. **任务拆分**：`pd_goodcrc`/协议任务高优先级，`power_ctrl` 次之，`comms`/`ui_log` 低优先级；把 `ui_log` 拆成小块或 DMA 驱动，避免一次占用 2ms。
2. **静态创建**：开启 `configSUPPORT_STATIC_ALLOCATION`，任务/队列/信号量使用静态内存；为任务栈和队列控制块预留编译期预算。
3. **队列与 ISR**：ISR 使用 `xQueueSendFromISR`，退出时 `portYIELD_FROM_ISR`；把中断优先级限制在 `configMAX_SYSCALL_INTERRUPT_PRIORITY` 允许调用 OS API 的范围。
4. **周期与 tickless**：周期任务用 `vTaskDelayUntil` 而不是相对 `vTaskDelay`；支持时启用 `configUSE_TICKLESS_IDLE`，但先验证唤醒源、时钟恢复和看门狗。
5. **任务看门狗**：独立监控任务收集各任务心跳，只在所有关键心跳在窗口内更新时喂狗；否则停止喂狗让硬件复位。
6. **低功耗状态机**：`RUN → IDLE/SLEEP → STOP` 的进入条件、唤醒源、恢复顺序写成状态机；协议活跃、升级/产测、故障锁存时禁止进入深睡。
7. **实测**：用 DWT `CYCCNT`/GPIO 翻转测最坏响应，用电流表测 RUN/STOP 平均电流和唤醒时间，用栈颜料/高水位 API 测任务栈，用故障注入验证看门狗和队列溢出。

## 对比表

| 维度 | Superloop | 裸机中断 + 状态机 | 抢占式 RTOS |
|---|---|---|---|
| 响应 | 受一轮总 WCET 限制（本模型最坏 2772µs） | 取决于 ISR/临界区，主循环仍可能延迟 | 高优先级可抢占，理想 12µs + 开销 |
| 并发/同步 | 单线程，简单 | ISR-main 共享变量需 `volatile`/临界区 | 队列/mutex/通知，需处理优先级与栈 |
| 内存 | 最小 | 小到中 | 每任务栈 + TCB + 内核对象 |
| 可维护性 | 任务多时耦合 | 适合少量硬实时事件 | 适合多个异步任务/复杂产品 |
| 主要风险 | 长任务阻塞、抖动 | 共享数据竞态、ISR 过长 | 优先级反转、栈溢出、队列满、死锁 |
| 适用 | 极小资源、任务可拆短 | 单一控制环 + 少量中断 | 通信/显示/协议/多任务并存 |

| 机制 | 正确做法 | 常见错误 |
|---|---|---|
| 互斥 | mutex（优先级继承）或优先级天花板 | 用二值信号量保护资源，导致反转 |
| 队列 | 定长、显式满处理、关键事件保留 | 无限动态队列或静默覆盖 |
| 看门狗 | 高优先级监控 + 任务心跳 + 窗口检查 | 在 idle/低优先级或 ISR 里无脑喂 |
| 低功耗 | 保留 CC/VBUS/保护唤醒源，状态机进入/退出 | 关掉唤醒源或忽略 tCCDebounce/GoodCRC |
| 栈 | 颜料/高水位 + 异常帧 + 溢出钩子/MPU | 只估 main 栈，忽略 ISR/RTOS/FPU |

## 踩雷集锦

1. **用平均响应代替最坏响应**：本模型平均 1386µs 仍远超 30µs 窗口，平均看起来“还行”不代表 deadline 能过。实时性看 WCET、干扰、阻塞和抖动，不看一次 demo 的均值。
2. **用二值信号量保护共享资源**：二值信号量没有优先级继承，`L` 持锁被 `M` 抢占时 `H` 会被无限拖长；共享资源用 mutex（或 ceiling protocol），且锁内不要阻塞。
3. **队列满了静默覆盖或无限扩容**：覆盖会破坏事件顺序，`malloc` 队列会带来碎片和 WCET 不定。必须显式记录 `dropped/high_water`，为关键事件留槽或合并低价值事件。
4. **看门狗放在 idle/低优先级任务，或 ISR 里无条件喂**：前者会被长任务饿死，后者会掩盖死锁/任务停滞。应由独立监控任务验证心跳后喂狗，并使用硬件窗口看门狗。
5. **进入 STOP 前没有保留 CC/VBUS/过流唤醒**：省电模式把唤醒源关掉，插拔无反应或保护延迟；唤醒后还要恢复时钟、TCPC 状态和 100ms 去抖。
6. **只按主调用链估栈，忽略异常帧/ISR/FPU/RTOS**：本模型 408B/1024B 看似宽裕，但异常入栈、嵌套 ISR、FPU 上下文、回调可能再吃掉数百字节；必须用颜料/高水位/溢出钩子实测。
7. **把相对 `vTaskDelay` 当周期任务**：每次都从当前时刻延时，会累积漂移；周期任务用 `vTaskDelayUntil` 或硬件定时器，并测量 jitter。
8. **忘记 NVIC 与 RTOS 优先级方向相反**：FreeRTOS 数值越大优先级越高，Cortex-M NVIC 数值越小越紧急；配置错误会让“高优先级”任务实际被中断/任务反向压制。

## 进阶：再往深一层

- **WCET 与干扰分析**：为每个任务和 ISR 记录最坏执行时间，计算 `response = WCET + higher_priority_interference + blocking`；把 `ui_log` 拆分后的响应与 GoodCRC 窗口逐项比对。
- **优先级天花板**：AUTOSAR OS 的 resource + ceiling 或 RTOS 等价机制，比简单继承更可分析；确认锁顺序，避免死锁和继承链过长。
- **Tickless idle 的代价**：减少空闲 tick 中断，但唤醒时要补偿 tick、恢复外设时钟，并确认看门狗/协议定时器仍准确；省电收益要用电流表测。
- **低功耗状态机**：定义 `RUN/IDLE/STOP/STANDBY` 的进入条件、允许唤醒源、退出后恢复顺序、故障/升级/产测禁入条件；做“插拔唤醒、过流唤醒、GoodCRC 唤醒”故障注入。
- **栈与内存保护**：MPU guard 页、栈溢出钩子、`uxTaskGetStackHighWaterMark` 三件套；把最坏路径、异常/FPU、编译器版本都纳入回归。
- **实时性测量**：GPIO 在任务入口/出口翻转，示波器测最坏延迟；DWT 周期计数测局部 WCET；不要在热路径插 `printf`，用环形 trace。

## 动手练习

1. 运行脚本，确认 `2772µs / 12µs`、`7 / 3 ticks`、`cap=4/8`、`gap=110ms -> RESET`、`3.04mA`、`408B/616B`；记录你本机的 Python 版本和输出。
2. 把 `ui_log` 的 WCET 从 2000µs 改成 20000µs，重新计算 superloop 等待；再把它拆成 10×200µs，观察总 WCET 和“最坏等待”如何变化，说明拆分为什么不是简单把总量藏起来。
3. 在 `queue_demo` 中把每 tick 生产改 4、消费改 2，或把 cap 改成 6/10，记录 dropped 和深度轨迹；写出长期稳定条件。
4. 把看门狗喂狗时刻改成 `(10, 40, 80, 130, 250)`，分析哪些会触发“过早/超时”；设计一个 20ms 周期的心跳检查表。
5. 把 sleep 占空比改成 50% RUN + 50% STOP、10% RUN + 90% STOP，计算平均电流和相对纯 RUN 的倍数；说明 STOP 唤醒延迟对 GoodCRC 的影响。
6. 给栈再加 2 层 128B 回调或 1 层 FPU 异常帧，重新检查 1024B 栈是否仍满足 ≥20% 余量；写出目标板上测量高水位的具体步骤。
7. （`guided`，需真实板卡）在 FreeRTOS 上建立 `pd_goodcrc/power_ctrl/comms/ui_log` 四个任务，使用静态分配、mutex、定长队列和独立监控任务；用逻辑分析仪/电流表/栈高水位 API 替换脚本假设值。

## 本章重点整理

- Superloop 的 GoodCRC 最坏等待等于一轮任务 WCET 之和，本模型 `2772µs`；RTOS 理想抢占 `12µs`，但仍需控制 ISR、临界区和长任务，30µs 窗口不能靠“平均很快”。
- 优先级反转三要素：低优先级持锁、高优先级等锁、中优先级抢占；无继承 `7 ticks`，mutex 优先级继承后 `3 ticks`；ISR 不能拿 mutex。
- 定长队列要同时看容量、生产/消费速率和溢出策略：`cap=4` 丢 4 条，`cap=8` 丢 0 只是吸收当前突发，长期 3 产/2 消仍会满。
- 看门狗要区分窗口和超时：`gap=110ms` 超过 100ms 触发 RESET；独立高优先级监控 + 任务心跳 + 硬件窗口看门狗才可靠。
- 低功耗按占空比算平均：20% RUN + 80% STOP 为 `3.04mA`（约纯 RUN 的 1/3.9）；STOP 唤醒 10µs，但必须保留 CC/VBUS/保护唤醒源和去抖/GoodCRC 时序。
- 栈高水位用颜料法/高水位 API 实测：本模型峰值 `408B`、剩余 `616B (60%)`；还要加异常帧、嵌套 ISR、FPU、回调与 RTOS 上下文。

## 自我检核

- [ ] 能算出 superloop 最坏等待，并解释为什么平均等待不能代表 deadline。
- [ ] 能画出优先级反转时间线，说明无继承/继承的 tick 数以及 mutex 与二值信号量的区别。
- [ ] 能解释定长队列 `cap=4` 丢 4 条、`cap=8` 丢 0 的过程，以及为什么 cap=8 不是永久解决。
- [ ] 能说出窗口看门狗 20ms/100ms 的合法区间，以及 `gap=110ms` 为什么复位。
- [ ] 能计算占空比平均电流，并列出进入 STOP 前必须保留的唤醒源和退出后的恢复步骤。
- [ ] 能解释栈颜料法、`uxTaskGetStackHighWaterMark()`、溢出钩子和 MPU guard 各自作用。
- [ ] 能列出 FreeRTOS 中 `FromISR`、`configMAX_SYSCALL_INTERRUPT_PRIORITY`、静态分配和 tickless idle 的注意事项。

## 延伸阅读

1. **FreeRTOS 官方文档：Tasks、Queues、Mutexes/Semaphores、Interrupt Management、Tickless Idle、Stack Overflow**：重点读 `xQueueSendFromISR`、`portYIELD_FROM_ISR`、`configMAX_SYSCALL_INTERRUPT_PRIORITY`、`configCHECK_FOR_STACK_OVERFLOW`、`vTaskDelayUntil` 和 `uxTaskGetStackHighWaterMark` 的语义。把本章的队列/看门狗/栈模型映射到真实 API。
2. **Arm Cortex-M 技术参考手册与编程指南（Arm 官方文档）**：读异常/中断模型、MSP/PSP、SysTick、NVIC 优先级、低功耗模式和内存保护章节。理解 Cortex-M 的异常入栈、WFI/STOP 唤醒和栈帧开销。
3. **USB Power Delivery Specification（USB-IF 官方文档库）**：读 GoodCRC、发送/接收定时器、Hard Reset 与低功耗/角色相关要求。用于判断哪些唤醒延迟和协议响应窗口不能被省电模式破坏。
4. **Linux Kernel USB Type-C 文档（Linux 内核文档）**：读 Type-C class、TCPM/TCPC、角色与电源策略；对照 Linux 如何把 USB PD 策略、低功耗和设备模型分开。
5. **Jane W. S. Liu《Real-Time Systems》（Prentice Hall，2000）**：读周期任务、WCET、优先级反转、优先级继承/天花板和资源共享章节；把本章的 2772µs/12µs、7/3 ticks 放到理论框架中。
6. **Elecia White《Making Embedded Systems》（第 2 版，O'Reilly，2024）**：读实时性、低功耗、看门狗、栈与调试章节；用于把仿真指标转成目标板的测量和工程习惯。

> 下一章进入启动与升级：Bootloader、双 Bank OTA、校准参数区和产测模式，看看固件如何在断电和回滚中保持可启动。

→ [Ch 22 Bootloader、OTA 与校准参数](./22-bootloader-ota-calibration.md)
