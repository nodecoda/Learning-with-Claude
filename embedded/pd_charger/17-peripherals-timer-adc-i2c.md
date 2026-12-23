# Ch 17 — 外设时序：SysTick、PWM、ADC、DMA、NVIC 与环形缓冲

> **目标**：把 PD 充电器固件的实时外设链拆成可计算的数字：SysTick 重装值、PWM 频率与占空比分辨率、PPS 20mV 能否分辨、ADC 电流采样 LSB、DMA 环形缓冲、NVIC 抢占、1ms tick 抖动与晶振漂移。每个结论都要能回到一条公式和一次真实脚本输出。

> **环境**：Linux x86_64，`python3`（标准库）重跑本章脚本；`arm-none-eabi-gcc 14.2.1` + `qemu-system-arm 10.2.1` 可运行 `practice_c_firmware` 的裸机 PD Source。完整脚本 [`code/17_peripherals.py`](./code/17_peripherals.py) 已在本机重跑，输出与 `.scratch/pd_samples/group2.txt` 一致。真实 MCU 的时钟树、定时器位域和 ADC 采样时间须对照芯片参考手册。

## 为什么需要这个？

PD 协议层只看到 `Request(20V)`、`Request(PPS 9.000V)` 这样的数字；但固件最终要靠外设把这些数字变成真实 VBUS 和电流：

- `tSenderResponse=27ms`、`PS_RDY` 等待、100ms 去抖，都需要一个稳定的 1ms tick；
- PPS 要求 20mV 电压步进，若 300kHz PWM 在 170MHz 定时器上只有 566.7 个计数，占空比步进 0.176%，在 20V 上约 35mV，根本分辨不了 20mV；
- 5A 电流采样如果 ADC LSB 是 1.61mA，看似够用，但满量程只有 6.6A，浪涌/短路会先削顶；
- 4kHz ADC 生产、3kHz 消费，环形缓冲 cap=8 会溢出 3 次；cap=16 只是吸收突发，不改变长期速率不匹配；
- 如果 UART 日志或长临界区挡住 TCPC I2C 中断，策略状态机会错过消息窗口；如果 SysTick 用 LSI，1 小时能漂 36 秒。

所以外设配置不是“初始化完就行”，而是**分辨率、延迟、抖动、吞吐和优先级**的联合预算。Ch 16 解决了启动与平台，本章把时间轴和采样链算清楚。

## 先建立直觉

PD 充电器的控制闭环可以看成三条并行链：时间基准、功率调节、电流采样。

```text
                 ┌──────────────────── SysTick 1ms ───────────────────┐
                 │  协议定时器 / 状态机 / 看门狗心跳 / PPS 软启动       │
                 ▼                                                     │
PWM 定时器 ──> 功率级 ──> VBUS/IBUS ──> 分流器+放大 ──> ADC ──> DMA ──> 环形缓冲 ──> 控制任务
   ▲                                                                           │
   └──────────────────── 目标 V/I 与保护限值 ◄──────────────────────────────────┘
```

把 PWM 和 ADC 的时间轴画在同一张图上，才能看出采样窗口和分辨率：

```text
170MHz timer, f_pwm=300kHz
|<---------------- 566.7 counts = 3.333us ---------------->|
CNT:  0 ......................................................... ARR(566.7)
CCR:  |<-- 1 count 步进 = 1/566.7 = 0.176% = 20V 上约 35mV -->|
      ^ 20mV PPS 需要 0.1% 步进；1 count 已经超过它

ADC 采样（42MHz, 27.5 cycles/次 = 0.655us）
|<-- 0.655us -->|<-- 0.655us -->|      ... 每 PWM 周期采 2 次，间隔 1.667us
       ^ 4x 过采样总耗时约 2.619us，需在 3.333us 周期内调度
```

直觉结论：

- **SysTick** 是“毫秒心跳”，不是高精度采样时钟；
- **PWM** 的频率越高，周期计数越少，占空比分辨率越差；
- **ADC** 的 LSB 决定最小可测电流，满量程决定会不会削顶；
- **环形缓冲** 只能吸收突发，不能长期容纳“生产 4kHz、消费 3kHz”的速率差；
- **NVIC** 优先级决定谁能在谁的 ISR 里插队，平均值不能代替最坏延迟。

## 核心概念：逐个外设算一遍

### 1. SysTick：1kHz 怎么配

SysTick 是 24-bit 递减计数器，重装值与 tick 周期：

```text
LOAD   = f_CPU / f_tick - 1
period = (LOAD + 1) / f_CPU
有效上限：LOAD <= 0xFFFFFF = 16,777,215
```

完整脚本 `embedded/pd_charger/code/17_peripherals.py` 运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/17_peripherals.py
```

实测输出（第 1 段）：

```text
== 1. SysTick 重装值（24-bit LOAD 最大 0xFFFFFF=16777215）==
CPU=   64MHz tick=  1000Hz LOAD=    63999 fits24=True 实际周期=1000.000us
CPU=   64MHz tick= 10000Hz LOAD=     6399 fits24=True 实际周期=100.000us
CPU=  120MHz tick=  1000Hz LOAD=   119999 fits24=True 实际周期=1000.000us
CPU=  120MHz tick= 10000Hz LOAD=    11999 fits24=True 实际周期=100.000us
CPU=  170MHz tick=  1000Hz LOAD=   169999 fits24=True 实际周期=1000.000us
CPU=  170MHz tick= 10000Hz LOAD=    16999 fits24=True 实际周期=100.000us
提醒：LOAD 越大定时越长；需要 >~16ms@170MHz 时改用定时器或分频计数。
```

`170MHz / 1kHz - 1 = 169999`，`(169999+1)/170MHz = 1.000ms`。脚本最后一句的“~16ms”是旧口径的保守提醒，不是 24-bit 上限的精确换算：`16,777,215 / 170MHz ≈ 98.7ms`，超过这个量级才必须用预分频、软件计数或通用定时器。设计时直接按 `LOAD <= 0xFFFFFF` 和实际时钟算，不要背提醒语。

`practice_c_firmware/main.c`（完整路径 `embedded/pd_charger/code/practice_c_firmware/main.c`）用 MPS2 的 25MHz 系统时钟：

```c
/* 节选：embedded/pd_charger/code/practice_c_firmware/main.c */
#define CPU_HZ           25000000UL
#define TICK_HZ          1000UL
#define SYSTICK_RELOAD   (CPU_HZ / TICK_HZ - 1UL)
static void systick_init(void) {
    SYSTICK->LOAD = SYSTICK_RELOAD;
    SYSTICK->VAL = 0u;
    SYSTICK->CTRL = 7u;
}
```

`CTRL=7` 表示 ENABLE=1、TICKINT=1、CLKSOURCE=1（用处理器时钟）。`wait_ms()` 在等待时执行 `wfi` 并调用 `wdg_service()`；这比忙等省电，但前提是 SysTick 中断能正常唤醒并在 LSI 看门狗窗口内喂狗。

### 2. PWM：300kHz 为什么分辨不了 PPS 20mV

PWM 边沿对齐的频率、计数与分辨率：

```text
counts = f_timer / f_pwm
bits   = log2(counts)
step   = 1 / counts
```

170MHz 定时器实测表：

```text
== 2. PWM 频率与占空比分辨率（timer_clk=170MHz，边沿对齐）==
   f_pwm        周期计数      分辨率bit         占空比步进  可分辨20mV@20V?
   100kHz      1700.0       10.73        0.059%  是
   150kHz      1133.3       10.15        0.088%  是
   200kHz       850.0        9.73        0.118%  否
   300kHz       566.7        9.15        0.176%  否
   500kHz       340.0        8.41        0.294%  否
```

PPS 要求 20mV 步进，在 20V 上相对精度是：

```text
20mV / 20V = 0.001 = 0.1%
```

300kHz 时 `counts=566.7`，`bits=9.15`，`step=100/566.7=0.176%`；换算到 20V 是约 `35.3mV`，大于 20mV。所以**直接改 CCR 无法保证 20mV 分辨率**。100kHz/150kHz 的步进分别是 0.059%/0.088%，理论上能覆盖 0.1% 的要求，但还要算上死区、比较器偏移、采样误差、电源纹波和闭环稳态误差。

对策与代价：

- **降低 f_pwm**：100–150kHz 提高分辨率，但电感纹波电流增大，可能需要更大电感/电容；
- **提高 timer 时钟**：受芯片上限限制；170MHz 已是本章示例；
- **高分辨率定时器/HRTIM**：可细分占空比，但芯片更贵、配置复杂；
- **中心对齐**：降低纹波和 EMI，但同样 f_pwm 下周期要上下计数，计数跨度减半，分辨率更差，不是免费提升；
- **抖动/平均**：多周期平均可提高等效分辨率，但引入低频纹波和 EMI，不能替代逐周期保证。

### 3. ADC 电流采样：LSB 1.61mA，满量程 6.6A

采样链：分流器 `10mΩ` → 放大 `50x` → ADC `3.3V / 12bit`。

```text
V_LSB = Vref / 2^12 = 3.3 / 4096 = 805.7uV
I_LSB = V_LSB / (R_shunt × Gain) = 805.7uV / (0.010Ω × 50) = 1.611mA
I_FS  = 3.3V / (0.010Ω × 50) ≈ 6.60A
```

实测输出：

```text
== 3. ADC 电流采样与 DMA 节奏 ==
Vref=3.3V 12bit 分流器=10mΩ 增益=50x
LSB=805.7uV -> 1.61mA；满量程≈6600mA
  I= 500mA ->  0.250V -> code= 310 反算=0.500A
  I=1500mA ->  0.750V -> code= 930 反算=1.499A
  I=3250mA ->  1.625V -> code=2016 反算=3.248A
  I=5000mA ->  2.500V -> code=3103 反算=5.000A
ADC clk=42MHz，27.5 cycles/次 -> 0.655us/次
300kHz PWM 周期=3.333us，每周期采 2 次间隔=1.667us；单次 0.655us 足够，4x 过采样后约 2.619us
DMA 环形缓冲：4 通道 × 8 = 32 个半字(64B)，半满中断在 16 个转换后触发
```

读法：

- 1.61mA 的分辨率对 5A 量程足够做闭环和显示，但不能替代快速过流比较器；短路电流上升可能远快于 ADC 采样+软件判断。
- 6.6A 满量程对 5A 合同只有 1.6A 余量；启动浪涌、线缆短路或感性尖峰可能让 ADC 削顶。要确认采样电阻功率（`I²R=5²×0.01=0.25W`）、温漂、运放输出摆幅和 ADC 输入钳位。
- ADC 转换 0.655µs，300kHz PWM 周期 3.333µs，每周期 2 次采样间隔 1.667µs 足够放下一次转换；4x 过采样累计 2.619µs，仍小于周期，但会占掉大部分时间窗口，必须给触发、采样保持和软件开销留余量。
- 电流采样应避开 MOSFET 开关瞬间：在 PWM 中点触发，或加消隐（blanking）/同步采样；否则开关噪声会被当成真实电流。

### 4. DMA 环形缓冲与软件环形队列

DMA 的 `4 通道 × 8` 缓冲区是 32 个半字（64B），半满中断在 16 个转换后触发。它和软件环形队列解决的是不同问题：

```text
DMA 缓冲（硬件写）                软件环形队列（ISR 生产 / main 消费）
+----+----+----+----+             +---+---+---+---+---+---+---+---+
| ch0| ch1| ch2| ch3| ...         | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
+----+----+----+----+             +---+---+---+---+---+---+---+---+
  HT 半满 / TC 全满                  head -> 下一个写
  硬件搬运，减少中断频率              tail -> 下一个读
                                     count / overruns 统计
```

`17_peripherals.py` 的 `RingBuffer` 采用“满时丢最旧”策略，完整路径 `embedded/pd_charger/code/17_peripherals.py`：

```python
class RingBuffer:
    def __init__(self, capacity: int):
        if capacity <= 0 or capacity & (capacity - 1):
            raise ValueError("capacity 必须是 2 的幂")
        self.mask = capacity - 1
        self.buf = [0] * capacity
        self.head = self.tail = self.count = self.overruns = 0

    def push(self, value: int) -> None:
        if self.count == len(self.buf):
            self.overruns += 1
            self.tail = (self.tail + 1) & self.mask  # 丢弃最旧样本
            self.count -= 1
        self.buf[self.head] = value
        self.head = (self.head + 1) & self.mask
        self.count += 1
```

4kHz 生产、3kHz 消费的实测：

```text
== 4. 环形缓冲：4kHz 生产 vs 3kHz 消费 ==
cap= 8 占用轨迹=[1, 2, 3, 4, 5, 5, 5, 5] overruns=3 结论=需加大缓冲/降采样
cap=16 占用轨迹=[1, 2, 3, 4, 5, 6, 7, 8] overruns=0 结论=可吸收突发与抖动
```

为什么 `cap=8` 溢出 3 次：每个 1ms 先生产 4 个、再消费 3 个，净增 1；到第 5ms 队列已占 5，第 6/7/8ms 一批 4 个推入时会先撞满，于是每毫秒丢 1 个最旧样本，共 3 次。`cap=16` 在这 8ms 内不溢出，但生产 32 个、消费 24 个，最终仍有 8 个积压；如果长期保持 4kHz/3kHz，任何有限缓冲最终都会溢出。正确做法是让平均消费速率等于生产速率，或做降采样/聚合/丢弃策略并记录 `overruns`，不能静默覆盖。

工程上还要注意：ISR 只写 `head`、main 只写 `tail`（或反之）时，单生产者单消费者（SPSC）可以用无锁队列；但数据写入必须先于索引发布，Cortex-M 上需要 `volatile`/屏障，多生产者则要临界区或原子操作。

### 5. NVIC 抢占：谁可以打断谁

优先级数值越小越高；同优先级不抢占；只有更高优先级（数值更小）才能抢占当前 ISR。实测时间线：

```text
== 5. NVIC 抢占仿真（普通 UART 不能挡住 GoodCRC 时限）==
优先级数值越小越高；同优先级不抢占：
  t=  0us start   SysTick  p=15
  t=  5us preempt SysTick <- ADC p=2
  t=  5us start   ADC      p=2
  t= 10us preempt ADC <- DMA p=1
  t= 10us start   DMA      p=1
  t= 15us end     DMA
  t= 15us start   ADC      p=2
  t= 25us end     ADC
  t= 25us start   SysTick  p=15
  t= 38us preempt SysTick <- TCPC_I2C p=3
  t= 38us start   TCPC_I2C p=3
  t= 50us pending PWM p=4（不抢占 TCPC_I2C）
  t= 55us pending UART p=6（不抢占 TCPC_I2C）
  t= 68us end     TCPC_I2C
  t= 68us start   PWM      p=4
  t= 78us end     PWM
  t= 78us start   UART     p=6
  t= 86us end     UART
  t= 86us start   SysTick  p=15
  t= 88us end     SysTick
```

逐段看：

- t=5µs ADC（p=2）抢占 SysTick（p=15）；t=10µs DMA（p=1）又抢占 ADC。
- t=15µs DMA 结束，ADC 从剩余 10µs 继续；t=25µs SysTick 恢复。
- t=38µs TCPC_I2C（p=3）抢占 SysTick；t=50/55µs 到达的 PWM（p=4）和 UART（p=6）只能 pending，因为优先级数值更大。
- t=68µs TCPC_I2C 结束，PWM 先跑，UART 后跑，最后 SysTick 才恢复并在 88µs 结束。

要点：`pending` 不等于 `preempt`。如果所有中断设同一优先级，或长临界区关掉 `PRIMASK`，高优先级也插不进来。GoodCRC 由 TCPC/PHY 自动回复；MCU 的 TCPC I2C ISR 负责及时读 FIFO/状态、推进策略，不能被 UART 日志或长临界区拖住。推荐优先级层次：DMA/ADC/PWM 最高，TCPC I2C 次之，UART/日志最低；用 `BASEPRI` 做短临界区，不要用 `PRIMASK` 一把关到底。

### 6. SysTick 抖动与晶振漂移

```text
名义周期=1000us 捕获区间=[1001.0, 999.0, 1003.0, 998.0, 1001.0, 998.0, 1001.0, 1003.0, 997.0]
抖动(us)=[1.0, -1.0, 3.0, -2.0, 1.0, -2.0, 1.0, 3.0, -3.0] mean=0.11 max|j|=3 rms=2.08
HSE +20ppm       -> 1 小时漂移     72.0ms
LSI 32kHz ±1%    -> 1 小时漂移  36000.0ms
结论：SysTick 应由晶振驱动，PD 协议计时按 ms 级有充足裕量；但日志/UART 长 ISR 会造成 tick 抖动，影响 1us 级采样同步。
```

抖动计算：若第 `k` 次 ISR 进入延迟是 `l_k`，相邻两次观测间隔是 `T + l_k - l_{k-1}`。所以缓慢变化的固定延迟会被差分抵消，真正进入间隔的是**相邻延差**。这组样本的 RMS 是 2.08µs、最大绝对抖动 3µs；平均值 0.11µs 看起来很小，但硬实时要看 max/RMS，不是只看 mean。

漂移是另一回事：HSE +20ppm 每小时漂 `3600s × 20e-6 = 72ms`；LSI ±1% 每小时漂 `36s`。所以 PD 协议计时和 1ms tick 应来自 HSE/PLL，LSI 只适合做看门狗等对精度不敏感的功能（而且 Ch 16 已提醒 LSI 容差可达 ±40%）。

## 底层机制：位域、时序与内存

### 1. SysTick 寄存器位域

```text
CTRL (0xE000E010)
 bit 16  COUNTFLAG   RO  计数器归零时置 1（读清）
 bit  2  CLKSOURCE   RW  1=处理器时钟，0=外部参考时钟
 bit  1  TICKINT     RW  1=归零触发 SysTick 异常
 bit  0  ENABLE      RW  1=使能计数器
LOAD (0xE000E014)     24-bit 重装值，写 0 时计数器停止
VAL  (0xE000E018)     24-bit 当前值，写任意值清零
```

`LOAD=169999` 对应 170MHz 下 1ms。`VAL` 写 0 再使能，避免旧计数残留导致第一个周期偏短。注意 `COUNTFLAG` 是读清；不要在中断和轮询里同时依赖它做两套计时。

### 2. PWM 定时器寄存器与边沿/中心对齐

典型通用定时器：`PSC` 分频、`CNT` 当前计数、`ARR` 周期、`CCR` 比较值。

```text
边沿对齐：CNT 0 -> ARR，CCR 比较一次上升沿
  f_pwm = f_timer / ((PSC+1) × (ARR+1))
  duty  = CCR / (ARR+1)

中心对齐：CNT 0 -> ARR -> 0，周期变成两倍计数
  f_pwm = f_timer / (2 × (PSC+1) × ARR)
  同样 f_pwm 下 ARR 减半，占空比步进变大
```

因此 170MHz、300kHz 边沿对齐：`ARR+1 = 170MHz/300kHz ≈ 566.7`，只能取 566 或 567 个计数，分辨率约 9.15bit。若把 `ARR` 取 566，实际频率 `170MHz/567 ≈ 299.8kHz`，还要接受频率量化误差；这也是为什么高精度充电器会用更高时钟、HRTIM 或频率补偿。

### 3. ADC/DMA 时序与内存布局

```text
ADC 通道: VBUS / IBUS / TEMP / SPARE
DMA 缓冲区（循环）:
  [VBUS0][IBUS0][TEMP0][SPARE0][VBUS1][IBUS1][TEMP1][SPARE1] ... 共 32 个半字
   ^ 16 个转换后 HT 中断；32 个转换后 TC 中断
```

DMA 半满/全满中断只告诉你“哪一半可以读”，不替你做数据所有权和一致性。Cortex-M3 没有 D-Cache，场景简单；M4F/M7 若有 Cache，DMA 前后要 clean/invalidate。软件环形队列再加一层 `head/tail/count/overruns`，把“采样时间戳/通道值”交给控制任务；两层缓冲不要混为一谈。

## 进一步用法：正常配置与失败边界

### 正常配置示例

1. SysTick 用 HSE/PLL 的 170MHz，`LOAD=169999`，1ms tick，只在 ISR 里递增计数；
2. PWM 根据 PPS 需求选 100–150kHz，或使用高分辨率定时器；ARR/CCR 在更新事件同步写入，避免半周期毛刺；
3. ADC 由 PWM/定时器触发，在开关中点采样；4 通道 × 8 半字 DMA 循环，HT/TC 中断或 DMA 完成回调；
4. 软件环形缓冲 cap=16，记录 `overruns`；控制任务按平均速率消费，丢样本时上报降级；
5. NVIC：DMA/ADC/PWM 高，TCPC I2C 次之，UART/日志最低；临界区只保护索引/共享状态。

### 失败/边界路径

- **PPS 20mV 调不准**：300kHz/170MHz 步进 0.176%，20V 上约 35mV；现象是目标 20.000V 只能在 19.98/20.02V 附近跳，或闭环出现 limit cycle。先降 f_pwm 或换高分辨率定时器，再查 ADC 偏置和反馈分压。
- **ADC 削顶**：超过 6.6A 时 code 固定 4095，软件会以为电流只有 6.6A；短路/浪涌可能被低估。加模拟比较器/硬件 OCP，或调整分流器/增益并核算功率与温漂。
- **环形缓冲长期溢出**：4kHz 生产、3kHz 消费，cap=16 只推迟溢出；必须让消费平均速率匹配，或明确降采样/聚合策略，并统计 overruns。
- **中断抖动**：UART 长 ISR、Flash 擦写、关中断临界区会造成 tick 间隔抖动；用 max/RMS 量测，长任务拆片或放 DMA/RTOS 低优先级任务。
- **时钟源故障**：HSE 起振失败时切 HSI 并重算所有定时器；LSI 不能拿来做 1ms 协议计时；切时钟前后要重配 SysTick/PWM/ADC 分频。
- **DMA 与 CPU 竞争**：HT/TC 中断过频会占 CPU；缓冲太小会频繁中断，太大增加延迟；按控制环带宽和抖动预算折中。

## 对比与取舍表

| 选择 | 优点 | 代价/边界 |
|---|---|---|
| PWM 100–150kHz | 分辨率 0.059–0.088%，可覆盖 PPS 20mV 量级 | 电感纹波/尺寸增大，需重新算磁芯与电容 |
| PWM 300kHz | 纹波小、电感小 | 170MHz 下 0.176% 步进，直接满足不了 PPS 20mV |
| 中心对齐 PWM | 纹波/EMI 较低，适合电流采样 | 同频率计数减半，分辨率更差；配置更复杂 |
| 高分辨率定时器/HRTIM | 细分占空比，控制精度高 | 芯片/固件复杂度和成本上升 |
| 12bit ADC + 10mΩ×50 | 1.61mA/LSB，6.6A 满量程 | 5A 时余量仅 1.6A；需要校准和硬件 OCP |
| 4x 过采样 | 降噪、提高有效分辨率 | 2.619µs 延迟，占掉 300kHz 周期的大部分 |
| 环形缓冲丢最旧 | 保留最新数据，适合控制 | 会丢历史，必须计 overruns 并告警 |
| 环形缓冲丢最新/背压 | 不破坏已排队数据 | 要么丢新样本，要么阻塞生产者（ISR 不能阻塞） |
| ISR 直接处理 | 延迟低、实现简单 | 长 ISR 阻塞低优先级，易抖动；应 deferred |

## 踩雷集锦

1. **错误直觉**：“170MHz 定时器跑 300kHz PWM，12bit 分辨率肯定够 PPS 20mV。”  
   **正确认识**：300kHz 只有 566.7 个计数，约 9.15bit、0.176% 步进，20V 上约 35mV；20mV/20V=0.1%，直接 PWM 改 CCR 做不到。
2. **错误直觉**：“PWM 频率越高，控制越精确。”  
   **正确认识**：频率越高周期计数越少，分辨率越差；高频降低纹波但牺牲占空比粒度，必须和电感/EMI/分辨率一起取舍。
3. **错误直觉**：“ADC LSB 1.61mA，所以 5A 测量没问题。”  
   **正确认识**：12bit/3.3V/10mΩ×50 的满量程约 6.6A，5A 已接近量程；还要算运放摆幅、采样电阻功率 0.25W、温漂、偏置和短路削顶。
4. **错误直觉**：“cap=16 不溢出，就说明 4kHz 生产/3kHz 消费没问题。”  
   **正确认识**：cap=16 只吸收 8ms 突发，长期净增 1 样本/ms 仍会溢出；平均消费必须匹配生产，或明确降采样。
5. **错误直觉**：“SysTick 1ms 很准，抖动几微秒无所谓。”  
   **正确认识**：HSE 20ppm 每小时漂 72ms，LSI ±1% 漂 36s；UART 长 ISR 还会造成 µs 级抖动，1µs 级采样同步和协议超时要分开评估。
6. **错误直觉**：“所有中断都设最高优先级，响应最快。”  
   **正确认识**：同优先级不能互相抢占，长 ISR 会挡住紧急事件；要按 deadline 分层，并用 BASEPRI 缩短临界区。
7. **错误直觉**：“DMA 半满中断来了，缓冲区就可以随便读。”  
   **正确认识**：HT/TC 只表示哪一半完成；要遵守所有权/双缓冲协议，M7 还要处理 Cache clean/invalidate，ISR 不应长时间占用另一半。

## 进阶：再往深一层

- **HRTIM / 高分辨率 PWM**：用细分计数或延迟线实现亚纳秒级边沿，适合 PPS/AVS 细调；代价是时钟树、同步和失效安全更复杂。
- **PWM 与 ADC 同步**：用定时器 TRGO 触发 ADC，在开关中点采样；三相/多通道要留采样保持和消隐时间，避免桥臂直通噪声。
- **注入通道与硬件过流**：ADC 注入组/比较器可在 PWM 周期内快速触发保护，不依赖主循环；软件只负责恢复和记录。
- **抖动/平均与扩频**：多周期平均能提高等效占空比分辨率，但会引入低频纹波和 EMI；扩频降 EMI 又会增加电流纹波，需实测。
- **最坏延迟测量**：用 DWT CYCCNT 或 GPIO 翻转 + 逻辑分析仪测 ISR 入口到出口；平均值会掩盖偶发长延迟，必须看 max/p99。
- **PPS 闭环**：PWM 分辨率只是其中一环；还要校准 ADC/分压、补偿线缆压降、限制环路带宽，并防止调压时过冲。

## 动手练习

1. 修改 `17_peripherals.py` 的 `pwm_resolution_table()`，加入 `f_pwm=120kHz` 和 `f_timer=240MHz`，判断哪些组合满足 0.1%；解释为什么“提高时钟”和“降低频率”都能改善分辨率。
2. 把 ADC 分流器从 10mΩ 改成 5mΩ、增益从 50 改成 100，重算 LSB、满量程和 5A 时的 code；比较采样电阻功率与运放摆幅的取舍。
3. 修改 `ring_buffer_demo()`，把消费从 3 个/ms 改成 4 个/ms，观察 cap=8/16 是否还溢出；再把生产改成 4kHz、消费 3.5kHz，运行 100ms，解释为什么“加大缓冲”不是长期方案。
4. 在 NVIC 仿真里新增一个 p=0 的 `FAULT` 中断，在 t=12µs 到达；画出新的时间线并计算 TCPC_I2C 的启动延迟。再新增一个同优先级 p=3 的 `TCPC_ALERT`，验证同优先级不抢占。
5. 把 `tick_jitter_demo()` 的延迟样本改成 `[1, 1, 1, 1, 10, 1, 1, 1]`，重算 mean/RMS/max，并说明为什么 mean 会误导你。

<details>
<summary>参考思路（先自己做再看）</summary>

1. 120kHz@170MHz：计数 1416.7，步进 0.0706%，满足；240MHz@300kHz：计数 800，步进 0.125%，仍不满足 0.1%。分辨率看 `f_timer/f_pwm`，两者都提高计数。
2. 5mΩ×100 的跨阻仍是 0.5Ω，LSB 仍 1.61mA，满量程仍 6.6A；但采样电阻在 5A 时功耗从 0.25W 降到 0.125W，运放输入噪声/失调和共模范围要重新评估。
3. 消费 4 个/ms 时净增 0，cap=8/16 都不溢出；3.5kHz 消费时长期净增 0.5 样本/ms，100ms 多 50 个，cap=16 也会溢出。
4. p=0 的 FAULT 会在 t=12µs 抢占 TCPC_I2C；同 p=3 的 TCPC_ALERT 只能 pending 到 68µs 之后。延迟要按最坏嵌套算。
5. 大部分值为 1，偶发 10；mean 可能仍小，但 max=9、RMS 明显增大；硬实时看 max 和尾延迟。

</details>

## 本章重点整理

- SysTick：`LOAD=f_CPU/f_tick-1`；170MHz/1kHz 是 `169999`；24-bit 上限决定最长定时，协议 1ms tick 应由 HSE/PLL 驱动。
- PWM 分辨率：`counts=f_timer/f_pwm`，`step=1/counts`；170MHz/300kHz 只有 566.7 计数、9.15bit、0.176%，20V 上约 35mV，无法直接满足 PPS 20mV（0.1%）。
- ADC：12bit/3.3V/10mΩ×50 的 LSB 是 1.61mA，满量程约 6.6A；5A 合同接近量程，必须有硬件 OCP 和校准。
- 采样时序：42MHz/27.5 cycles 约 0.655µs；300kHz PWM 周期 3.333µs，2 次采样间隔 1.667µs；4x 过采样 2.619µs。
- DMA：4 通道 × 8 半字 = 64B，半满在 16 次转换；DMA 缓冲和软件环形队列是两层不同所有权。
- 环形缓冲：4kHz 生产/3kHz 消费，cap=8 溢出 3 次，cap=16 为 0；但长期速率不匹配仍会溢出，必须监控 overruns。
- NVIC：数值越小优先级越高，同优先级不抢占；DMA/ADC/PWM 高，TCPC I2C 次之，UART/日志最低；长 ISR/临界区会拉长延迟。
- 抖动与漂移：样本抖动 RMS=2.08µs、max=3µs；HSE +20ppm 漂 72ms/h，LSI ±1% 漂 36s/h。
- 所有数字都依赖时钟、分流器、增益和定时器配置；换芯片/换功率级必须重算，不能照抄。

## 自我检核

- [ ] 能写出 SysTick 的 LOAD 公式，并算出 170MHz/1kHz 的 `169999` 和 24-bit 最长定时。
- [ ] 能解释为什么 300kHz PWM 在 170MHz 下只有 9.15bit，且为什么满足不了 PPS 20mV。
- [ ] 能算出 10mΩ×50、3.3V、12bit ADC 的 LSB（1.61mA）和满量程（约 6.6A）。
- [ ] 能解释 4kHz 生产/3kHz 消费时 cap=8 为什么溢出 3 次、cap=16 为什么这次不溢出。
- [ ] 能画出 DMA 半满/全满与软件环形缓冲的 head/tail/count 关系，并说明 overruns 该怎么处理。
- [ ] 能根据优先级时间线判断哪个中断被抢占、哪个只是 pending。
- [ ] 能区分 jitter 与 drift，并算出 HSE 20ppm 和 LSI ±1% 的一小时漂移。
- [ ] 能说出至少三种改善 PWM 分辨率的方法及其代价。

## 延伸阅读

1. **STMicroelectronics STM32G4 Series 官方页** — <https://www.st.com/en/microcontrollers-microprocessors/stm32g4-series.html>
   - **读哪里**：产品选型、定时器/ADC 资源、参考手册与数据手册入口。
   - **学什么/关联**：对照本章 170MHz/12bit ADC/高级定时器示例，选择真实 SKU 并核对 PWM/ADC 实例数量。
2. **STM32G4 Reference Manual（RM0440）** — <https://www.st.com/resource/en/reference_manual/rm0440-stm32g4-series-advanced-armbased-32bit-mcus-stmicroelectronics.pdf>
   - **读哪里**：RCC、TIM1/TIM8 高级定时器、ADC、DMA、SysTick 与 NVIC 章节。
   - **学什么/关联**：核对 PSC/ARR/CCR、中心对齐、TRGO 触发 ADC、采样时间与 DMA 半满/全满标志的真实位域。
3. **ARMv7-M Architecture Reference Manual（DDI 0403）** — <https://developer.arm.com/documentation/ddi0403/latest/>
   - **读哪里**：B3 SysTick、B3.4 NVIC、异常优先级与抢占规则。
   - **学什么/关联**：验证本章的 LOAD/VAL/CTRL 位域、同优先级不抢占和异常进入延迟。
4. **USB Power Delivery Specification 页面** — <https://www.usb.org/document-library/usb-power-delivery>
   - **读哪里**：PPS 电压/电流步进、定时器与消息响应要求（按所用版本查表）。
   - **学什么/关联**：把 20mV/50mA 的协议要求映射到 PWM/ADC 分辨率预算；具体定时器数值以对应版本规范为准。
5. **《The Definitive Guide to ARM Cortex-M3 and Cortex-M4 Processors》（Joseph Yiu，第 3 版，2013）**
   - **读哪里**：SysTick、NVIC、异常延迟、低功耗与定时器章节。
   - **学什么/关联**：把本章的中断优先级、`wfi` 等待和抖动分析放回 Cortex-M 异常模型；书中示例需按你的 MCU 时钟重算。

下一章把 MCU 通过 I2C 接到独立 TCPC：寄存器模型、CC 状态、FIFO、GoodCRC、超时恢复与重试耗尽。

→ [Ch 18 TCPC 与 I2C：FUSB302 风格寄存器模型](./18-tcpc-i2c.md)
