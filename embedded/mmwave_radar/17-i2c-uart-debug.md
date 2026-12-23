# Ch 17 — I2C / UART 与调试链路

> **目标**：掌握雷达 ECU 中低速总线的两类典型用途：用 I2C 访问温度/IMU/EEPROM，用 UART 提供现场调试控制台；能处理 NACK、时钟拉伸、总线恢复，并把日志与命令 shell 做成不破坏实时性的结构。
> **环境**：Linux x86_64，Python 3.14.4 + NumPy 2.5.5，`gcc 15.2.0`；运行 `.scratch/radar-env/bin/python` 下的纯仿真脚本。串口波特率、EEPROM 写周期等参数为模型假设，已在输出中标注。

## 为什么需要这个？

雷达 ECU 不是只有“雷达数据”这一条链路。量产板子上还挂着：

- **温度传感器 / IMU / 电源监控**：I2C 低速、少引脚，用来做温度补偿、姿态/振动检测、电源健康监控；
- **EEPROM / FRAM**：保存校准参数、序列号、下线标定值、故障快照；
- **UART 调试口**：工厂产线、售后诊断、开发期命令 shell、日志输出。

这些链路看起来比 SPI 和高速串行简单，但现场问题往往出在这里：I2C 从设备忙时拉低 SCL，主机超时以为总线坏了；EEPROM 页写越界把前面的校准值覆盖了；ISR 里直接 `printf`，把 1 kHz 控制中断拖掉 5 ms；命令 shell 在栈上开了 4 KB 缓冲，任务栈一紧张就崩溃。

对 Linux 内核/驱动背景的读者，可以这样类比：I2C 像一条没有 DMA、没有硬件重传的慢速控制总线，ACK/NACK 和时钟拉伸都要驱动自己处理；UART 控制台像 `tty` + 环形缓冲 + 行规程（line discipline），只是这里的“行规程”和命令解析是我们自己写的，必须保证 ISR 只做最少的事。

## 先建立直觉

I2C 是两根开漏线（SCL、SDA）加共享上拉电阻。所有设备都只能把线拉低，不能主动拉高；高电平靠上拉电阻恢复。这决定了 ACK、时钟拉伸和总线恢复的全部行为：

```text
                 VCC
                  │
              ┌───┴───┐  R_pullup
              │       │
SCL ──────────┼───────┼──────────┬──────────┬──────────┐
SDA ──────────┼───────┼──────────┼──────────┼──────────┘
              │       │          │          │
         ┌────┴───┐ ┌─┴──────┐ ┌─┴───────┐ ┌┴────────┐
         │ Master │ │ 温度   │ │  IMU    │ │ EEPROM  │
         │ (SoC)  │ │ 0x48   │ │ 0x68    │ │ 0x50    │
         └────────┘ └────────┘ └─────────┘ └─────────┘
          每个设备都只能拉低 SCL/SDA（开漏），高电平由上拉电阻给
```

UART 调试链路则是“ISR 收字节 → 环形缓冲 → 任务拼行 → shell 执行 / 日志输出”的流水线：

```text
UART RX ISR                  deferred task                 shell / logger
  ├─ 读 RDR                   ├─ 从 ring 取字节             ├─ 拼出 "radar status\n"
  ├─ ring.push(byte)   ─────► ├─ 遇到 '\n' 触发执行  ─────► ├─ 解析命令、产生输出
  └─ 更新 head/tail           └─ 写日志环形缓冲             └─ TX ring → UART TX ISR
      （绝不 printf）              （按 level 过滤）              （绝不阻塞等发送完成）
```

先记住两条铁律：**ISR 里不做阻塞操作**；**共享缓冲必须有明确的单生产者/单消费者边界**。

## I2C：开漏总线上的小事务

一次 I2C 读/写由 START、地址字节（7-bit 地址 + R/W 位）、若干数据字节、ACK/NACK、STOP 组成；读操作常用重复 START（Sr）切换方向：

```text
写 EEPROM 0x50，地址 0x00，写 0xAA 0x55：
START  0x50(W)  ACK  0x00  ACK  0xAA  ACK  0x55  ACK  STOP
       └ addr=0x50<<1|0=0xA0 ──────────────────────────┘

读 EEPROM 0x50，从 0x00 读 2 字节：
START  0x50(W)  ACK  0x00  ACK  Sr  0x50(R)  ACK  0xAA  ACK  0x55  NACK  STOP
                                  └ 重复 START 切换为读 ──────────┘  最后一个字节 NACK
```

几个容易忽略的点：

| 现象 | 含义 | 主机侧处理 |
|---|---|---|
| 地址字节后 NACK | 总线上没有这个地址、设备未上电/复位中、或地址冲突 | 不要无限重试；确认地址、上拉、供电和复位脚 |
| 数据字节后 NACK | 从机忙（如 EEPROM 内部写周期未结束）或写保护 | 等写周期或用 ACK polling；超时后走总线恢复 |
| 读最后一字节回 NACK | 主机告诉从机“不要再发下一个字节” | 正常结束，接着发 STOP |
| SDA 被从机拉低不放 | 从机在字节中间掉电/复位，状态机卡住 | 9 个 SCL 时钟 + STOP 做总线恢复，再重置控制器 |

7-bit 地址在线上左移 1 位再拼 R/W，所以 `0x50` 写地址字节是 `0xA0`、读是 `0xA1`。很多“地址对不上”的 bug 就是把文档里的 7-bit 地址和驱动里要传的 8-bit 地址混用了。Linux 的 `i2c-dev` 用户态接口用 7-bit 地址；裸机驱动则要自己移位，务必在代码里写清楚约定。

## 时钟拉伸、EEPROM 页写与总线恢复

### 时钟拉伸（clock stretching）

从机在收到地址或数据后，如果内部还没准备好，可以在 ACK 之后**主动拉低 SCL**，迫使主机等待。主机必须检测 SCL 是否真的变高；如果没有，就继续等或超时。

模型里 EEPROM 写完一页需要 5000 µs 的内部写周期；主机超时设为 500 µs：

```python
stretch = dev.busy_until - self.now_us
if stretch > self.timeout_us:
    return False, f"START 0x{addr:02X}(W) SCL stretch {stretch} us > timeout {self.timeout_us} us -> TIMEOUT"
```

运行输出中，第一次写 `0x50` 后立刻再写，就会触发：

```text
START 0x50(W) SCL stretch 5000 us > timeout 500 us -> TIMEOUT
```

现实中的选择只有三种：把超时放宽到覆盖最坏写周期（5000 µs 只是典型值，要看器件手册最大 `t_WR`）、改用 ACK polling（每 100–500 µs 发一次地址，收到 ACK 说明写完成）、或发完写命令后让出 CPU，由定时器/任务稍后重试。**不要在 ISR 里死等 5 ms**。

### EEPROM 页写边界

EEPROM 内部有页缓冲，页大小是器件特定的（可能是 8/16/32/64 字节）。一次写事务如果跨页，地址计数器会在页内回绕，**覆盖页首**，而不是自动进入下一页。模型用 8 字节页演示：

```text
从 offset 0x05 一次写 6 字节: 0x11 0x22 0x33 0x44 0x55 0x66
实际落点:
  offset:   0    1    2    3    4    5    6    7
  value:  0x44 0x55 0x66 0xFF 0xFF 0x11 0x22 0x33
           ▲ 页首被回绕覆盖        ▲ 0x05 开始的三字节
```

输出中的 `mem[0..7]` 正是 `['0x44','0x55','0x66','0xFF','0xFF','0x11','0x22','0x33']`。正确做法是写之前按页边界切分：`0x05..0x07` 一页、`0x08..0x0A` 下一页，并在两页之间等待写周期。校准参数被“写坏”时，先查是不是这个原因。

### 总线恢复：9 个时钟 + STOP

如果主机复位时从机正好卡在某个字节中间，从机可能继续把 SDA 拉低；此时主机无法产生 STOP，也不能开始新事务。标准的总线清除流程是：主机释放 SDA，发送最多 9 个 SCL 时钟（8 个数据 bit + 1 个 ACK 位置），让从机把当前字节发完并释放 SDA，然后再发 STOP：

```text
SDA  ‾‾‾‾\____________/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾
SCL  ____|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_|‾|_____
         ①  ②  ③  ④  ⑤  ⑥  ⑦  ⑧  ⑨   ← 9 个时钟，从机释放 SDA
                                         └ STOP
```

模型 `bus_recovery(stuck_clocks=9)` 会打印在第 9 个时钟释放 SDA，然后发 STOP；如果只需要 3 个时钟就能释放，就停在 3。恢复后要重置 I2C 控制器状态机（清错误标志、重新配置时钟），并确认 SDA/SCL 都回到高电平再开始事务。

## UART 调试链路：从 ISR 到命令 shell

### 环形缓冲与丢/拒策略

UART 接收是“一个字节一次中断”的典型场景。ISR 把字节放进环形缓冲，后台任务再按行解析。容量有限时，满队列有两种策略：

| 策略 | 行为 | 适用 |
|---|---|---|
| `drop_oldest` | 丢掉最老的字节，保留最新 | 实时日志、控制台状态：宁要最新状态，不要旧数据 |
| `drop_newest` | 拒收新字节，保留已缓冲内容 | 命令输入/审计日志：不能破坏已收到的命令 |
| 阻塞等待 | 满了就等 | 绝不能在 ISR 使用；会直接拉长中断延迟 |

脚本把 24 字节塞进 cap=16 的缓冲演示：

```text
cap=16 policy=drop_oldest  kept=89ABCDEFGHIJKLMN dropped=8 rejected=0
cap=16 policy=drop_newest  kept=0123456789ABCDEF dropped=0 rejected=8
```

真实实现里 `head/tail` 用 `volatile` 或原子索引，保证单生产者（ISR 写 head）和单消费者（任务读 tail）不会互相踩；如果多生产者，就需要临界区或原子操作。缓冲区大小要按“最坏中断延迟内最多来多少字节”算，而不是拍脑袋给 32 字节。

### 命令 shell 与日志分级

命令 shell 的本质是**行缓冲 + 命令分发表**。UART 每次可能只来几个字节，任务要把字节拼成完整的行（遇到 `\n` 才执行），并且要处理超长行、空行、未知命令：

```text
输入分片: "radar " + "status\n" + "log " + "level warn\n"
任务拼行: "radar status"  → 查表 → 输出状态
          "log level warn" → 修改日志阈值
```

日志分级通常用 DEBUG/INFO/WARN/ERROR 四个等级，运行时可以动态调整阈值。注意“日志过滤”发生在格式化/写串口之前：如果先 `sprintf` 再判断等级，CPU 和栈开销已经付过了。脚本的 `Shell.log()` 就是先比较 `LEVELS[lvl] >= self.level`，再拼字符串：

```python
def log(self, lvl, tag, msg):
    self.time_us += 37
    if LEVELS[lvl] >= self.level:
        self.logs.append(f"[{self.time_us:6d} us] {lvl:<5} {tag}: {msg}")
```

### 为什么 ISR 里不能 `printf`

按 115200 8N1、一行 64 字节计算，串口发送本身就要：

```text
64 byte × 10 bit/byte ÷ 115200 bit/s = 5556 µs
```

如果 `printf` 同步阻塞等发送完成，1 kHz 的控制中断（每 1000 µs 一次）会错过约 5.6 个 tick。即使底层是中断驱动的 `putchar`，格式化本身也可能调用锁、动态内存、浮点转字符串，耗时不可控。正确做法：

```text
ISR:      只把 1 字节压入 ring，必要时置一个 "log pending" 标志（< 5 µs）
任务:     拼行、格式化、按 level 过滤、写入 TX ring
TX ISR:  从 TX ring 取字节写 UART，空了就关 TX 中断
```

脚本的模型输出：`blocking TX=5556 us`，`ISR push 2 us`（假设值），1 kHz tick 下直接 `printf` 会错过约 5.6 个 tick。即使你用了 DMA 发送，“在 ISR 里格式化和加锁”仍然不可取，因为耗时和栈占用都不可控。

### 栈上大缓冲的问题

在 ISR 或任务里声明 `char buf[4096]` 是嵌入式常见事故：中断可能在任何时刻使用当前任务栈，MCU 的 MSP/PSP 栈通常只有几 KB；一次日志格式化就能把栈打穿，表现为随机重启或返回地址被改写。原则是：

- 大缓冲用静态/全局或从专用池分配，不用栈；
- 日志行长度有上限，超长截断并计数；
- 在栈使用分析（链接器 `-fstack-usage`、运行时 paint stack）里给日志路径留出明确预算。

## 底层机制：它是怎么运作的？

把 I2C 和 UART 放到同一张“事件 → 延迟”图里看：

```text
I2C 事件                          软件响应
START/地址 ─► 从机 ACK/NACK ───► 驱动检查 ACK；NACK 分类（无设备/忙/写保护）
数据字节 ──► 从机拉低 SCL ─────► 主机检测 SCL 实际电平，超时/等待
异常卡死 ──► SDA 一直低 ──────► 9 clocks + STOP + 控制器复位 + 重新初始化
EEPROM 写 ─► 内部 5 ms 周期 ───► ACK polling 或等待；按页切分避免回绕

UART 事件                         软件响应
RX 字节 ──► RXNE 中断 ─────────► ring.push(byte)，更新 head；不在 ISR 解析
任务调度 ─► 从 ring 取字节 ────► 拼行；遇 '\n' 执行命令；超长行丢弃并计数
TX 请求 ──► 格式化/过滤 ───────► 写入 TX ring；TXE 中断逐字节发送
```

I2C 的 ACK 位是第 9 个时钟：发送方释放 SDA，接收方把它拉低表示 ACK，不拉低就是 NACK。因为总线是开漏“线与”，任何设备拉低都生效，所以主机读到低电平并不一定代表从机 ACK——可能是别的设备或故障。上拉电阻过大、总线电容过大、走线过长都会让上升沿变慢，表现为高速模式下 ACK 采样错误或时钟拉伸误判。硬件层面先保证上拉和布线，软件再谈协议。

UART 的 8N1 帧是 1 个起始位（低）、8 个数据位、1 个停止位（高），没有时钟线，双方靠预先约定的波特率采样。波特率误差超过约 ±2–3% 就可能采样错位（具体取决于过采样和停止位数量）；所以低精度 RC 时钟做高速 UART 容易出偶发乱码，量产板通常用晶振或校准后的 HSI。这里不展开电气层，但调试时遇到“偶发乱码”，先核对波特率误差、地线和电平，而不是先怀疑命令解析。

## 对比与取舍

| 对比项 | I2C | UART | SPI（Ch 16） |
|---|---|---|---|
| 线数 | 2（SCL/SDA，开漏上拉） | 2（TX/RX） | 4（SCLK/MOSI/MISO/CS） |
| 速率 | 100 k/400 k/1 MHz 级 | 常见 115200–几 Mbps | 1–80 MHz |
| 多设备 | 7-bit 地址（最多 127） | 点对点 | 每设备一根 CS |
| 错误反馈 | ACK/NACK（不告诉原因） | 无（靠校验/超时） | 无（靠 CRC/读回） |
| 典型用途 | 传感器、EEPROM、电源监控 | 调试终端、日志、命令 shell | MMIC 配置、高速外设 |

其他取舍：

| 方案 A | 方案 B | 取舍 |
|---|---|---|
| 环形缓冲 drop_oldest | drop_newest | 日志要新状态用 drop_oldest；命令输入要完整性用 drop_newest |
| ISR 直接输出 | ISR 入 ring + 任务输出 | 直接输出延迟不可控；ring + 任务延迟可预测，但需要容量规划和背压 |
| 硬件 I2C 控制器恢复 | GPIO 模拟 9 clocks | 控制器可能无法发 9 个时钟；GPIO bit-bang 恢复更通用，但需要先确认引脚可切换 |

## 跑一遍：I2C 事务与 UART 命令 shell

脚本：[`code/17_uart_shell.py`](./code/17_uart_shell.py)。命令：

```bash
.scratch/radar-env/bin/python embedded/mmwave_radar/code/17_uart_shell.py
```

实测输出（Linux x86_64，Python 3.14.4）：

```text
== 1. I2C normal write/read + NACK ==
write 0x50[0..1] ack=True: START 0x50(W) ACK 0x00 ACK 0xAA ACK 0x55 ACK STOP
read  0x50[0..1] ack=True data=aa55: START 0x50(W) 0x00 ACK Sr 0x50(R) ACK 0xAA 0x55 NACK STOP
write 0x51 (absent) ack=False: START 0x51(W) NACK

== 2. EEPROM page wrap + clock stretching ==
6B from 0x05 crosses page: ['0x44', '0x55', '0x66', '0xFF', '0xFF', '0x11', '0x22', '0x33']  (offset 0..2 overwritten)
immediate next write (timeout 500 us): ack=False: START 0x50(W) SCL stretch 5000 us > timeout 500 us -> TIMEOUT
split at page boundary: write1=True write2=True read_ok=True mem[5..10]=313233343536

== 3. I2C bus recovery (SDA stuck low) ==
before: SDA=low; pulse SCL 9x -> released=True; events=['clock 9: SDA released (high)', 'STOP condition']
partial stuck (3 clocks needed): pulse 3x -> released=True

== 4. UART ring buffer policy ==
cap=16 policy=drop_oldest kept=89ABCDEFGHIJKLMN dropped=8 rejected=0
cap=16 policy=drop_newest kept=0123456789ABCDEF dropped=0 rejected=8

== 5. ISR: direct printf vs ring push (model) ==
115200 8N1, 64B line: blocking TX=5556 us; ISR push 2 us (model assume)
1 kHz timer tick=1000 us -> direct printf misses ~5.6 ticks; ring push keeps ISR < 5 us
ISR burst 200B into cap=128: dropped=72 (deferred task must drain)

== 6. command shell over chunked UART input ==
> help
  commands: help | radar status | radar set <k> <v> | log level <L> | log test | i2c scan
> radar status
  radar: frame_period_us=50000 (20.0 fps) chirp_us=50 tx_enable=1
> radar set frame_period_us 20000
  OK frame_period_us=20000
> radar set frame_period_us 1000
  ERR frame_period_us=1000 < 64*chirp_us (3200)
> log level warn
  log level=WARN
> log test
  log test emitted 4 records
> log level debug
  log level=DEBUG
> log test
  log test emitted 4 records
> i2c scan
  i2c: 0x50 (EEPROM) 0x68 (IMU)
> foo bar
  ERR unknown command: foo
filtered log records at final level DEBUG:
  [   111 us] WARN  i2c: clock stretch 820 us
  [   148 us] ERROR dma: descriptor overrun
  [   185 us] DEBUG dsp: range bin 17 raw
  [   222 us] INFO  radar: frame 42 captured
  [   259 us] WARN  i2c: clock stretch 820 us
  [   296 us] ERROR dma: descriptor overrun
```

输出里有几个值得停下来看的细节：

- 写事务最后字节后从机 ACK、主机发 STOP；读事务的最后一个字节由主机回 NACK 表示结束。脚本的写 trace 做了简化，关键看地址不存在时的 `START 0x51(W) NACK`、读路径的重复 START 和末尾 NACK。
- 页写跨越 `0x07` 后，`mem[0..2]` 被 `0x44 0x55 0x66` 覆盖，这就是为什么校准镜像会莫名损坏。
- 9 个时钟恢复后 SDA 才释放；只发 STOP 而不发时钟，总线仍然卡死。
- 日志等级在 `WARN` 时只记录 WARN/ERROR；切到 `DEBUG` 后，第二次 `log test` 才把 DEBUG/INFO 也放出来。最终列表里前两条是第一次测试的 WARN/ERROR，后四条是第二次测试的全部记录，正好对应过滤逻辑。

## 踩雷集锦

1. **错误直觉：I2C 读不到就从设备坏了，换一个地址再试** → **正确认识**：先查上拉电阻和供电，再查 7-bit/8-bit 地址约定，最后查地址冲突（同一总线两个设备地址相同）。NACK 只表示“这一拍没人应答”，不告诉你原因；把 NACK 分类成“无设备/忙/写保护/地址错”，才能快速定位。
2. **错误直觉：从机忙时主机多等一会儿就行，超时设大一点** → **正确认识**：时钟拉伸可能长达数毫秒（EEPROM 写周期），在 ISR 或高优先级任务里死等会破坏实时性。用 ACK polling、异步等待或把超时提到业务层处理；超时阈值要按器件最大 `t_WR` 设，而不是拍脑袋。
3. **错误直觉：EEPROM 一次 write 可以写任意长度，驱动会自动翻页** → **正确认识**：大多数 EEPROM 的页缓冲跨页会回绕覆盖页首。写前按页切分，页间等待写周期；写完读回校验，校准镜像最好带 CRC/版本号。
4. **错误直觉：日志就是 `printf`，放在中断里也没关系** → **正确认识**：115200 下 64 字节就要约 5.5 ms，直接 `printf` 会让 1 kHz 控制中断丢 tick，甚至拖垮整机实时性。ISR 只入环形缓冲；格式化、过滤、发送都放到任务或 DMA 路径。
5. **错误直觉：大缓冲放局部变量最方便，反正栈够用** → **正确认识**：中断会叠加在任意任务栈上，几 KB 的局部缓冲很容易把栈打穿，表现为随机 HardFault。缓冲放静态区/专用池，限制单行长度，并用 `-fstack-usage` 或栈水位检查验证。

## 进阶：再往深一层

- **现场诊断与故障注入**：把 NACK、时钟拉伸、日志溢出做成可注入故障（脚本里的 shell 命令就是雏形），配合故障码/黑匣子日志可在实验室复现现场问题；系统化方法见 [Ch 25](./25-diagnostics-and-fault-management.md)。
- **命令 shell 的安全边界**：量产件通常只开放只读状态、受控参数写入、日志导出，并加口令/会话超时；不要在调试 shell 里暴露能改 RF 频率/功率或擦写校准区的命令而不带鉴权（参见 [Ch 28 功能安全与信息安全基础](./28-functional-safety-and-security.md)）。

## 动手练习

1. 运行 `17_uart_shell.py`，把 `I2CBus(timeout_us=500)` 改成 `10000` 再跑；观察立即写 EEPROM 的事务是否还超时，并解释为什么“把超时设大”不等于“驱动正确”。
2. 把 EEPROM 的 `page=8` 改成 `page=4`，再执行 6 字节从 `0x05` 开始的写，记录 `mem[0..7]` 的变化；写出正确的切分边界。
3. 修改 `RingBuffer`，让 `drop_oldest` 和 `drop_newest` 都统计“累计丢弃字节数”和“最早一条日志的年龄”；讨论哪种统计更适合现场故障诊断。
4. 在 shell 中加一条命令 `radar dump`，输出当前状态并检查参数合法性（例如 `chirp_us` 与 `frame_period_us` 的比例）；再故意输入超长行，确认不会越界。
5. 把 ISR 模型里的日志行从 64 字节改成 128 字节、波特率改成 9600，重新计算阻塞时间和对 1 kHz tick 的影响；给出两种降低影响的办法。

## 本章重点整理

- I2C 是开漏、线与总线：ACK/NACK 在第 9 个时钟，时钟拉伸由从机拉低 SCL 实现，主机必须检测 SCL 实际电平并设置超时。
- NACK 不等于“设备坏”：可能是地址错、忙、写保护、未上电或地址冲突；要分类处理。
- EEPROM 页写会跨页回绕覆盖页首；按页切分 + 写周期等待 + 读回校验是校准数据安全的最低要求。
- 总线卡死（SDA 常低）用最多 9 个 SCL 时钟加 STOP 恢复，再重置控制器；不要只发 STOP。
- UART 调试链路的核心是“ISR 只入环、任务做解析、输出有背压”；`printf` 和 5 ms 级等待绝不能出现在 ISR。
- 环形缓冲要明确容量、溢出策略（drop_oldest/drop_newest）和生产者/消费者同步；大缓冲不要放栈上。
- 日志分级要运行时可控，过滤在格式化之前发生；高速日志必须有背压/丢弃统计，现场默认 WARN/ERROR，开发再开 DEBUG。

## 自我检核

- [ ] 不看资料，能画出 I2C 写 EEPROM 和读 EEPROM 的完整事务，标出 ACK/NACK 和重复 START。
- [ ] 能解释为什么 I2C 需要上拉电阻、为什么从机能拉低 SCL 让主机等待，以及 9 个时钟恢复的原理。
- [ ] 给定 EEPROM 页大小和起始地址，能算出一次多字节写会在哪一页回绕，并写出正确切分方案。
- [ ] 能解释 `drop_oldest` 与 `drop_newest` 分别适合什么数据流，以及为什么 ISR 里不能阻塞。
- [ ] 能算出 115200 8N1 下发送一行 64 字节日志的时间，并说明它对 1 kHz 中断的影响。
- [ ] 如果现场日志偶发乱码，你会按什么顺序检查波特率误差、地线/电平、ISR 溢出和命令解析？
- [ ] 能说出命令 shell 在量产件上需要哪些安全限制，为什么不能无条件开放所有调试命令。

## 延伸阅读

- **[I2C Bus — Specification 与故障分析资料](https://www.i2c-bus.org/specification/)** — 读哪里：Specification 页的 START/STOP、ACK/NACK、clock stretching、arbitration，以及 i2c-primer 的 blocked-bus/no-acknowledge 小节；学什么：协议层行为的标准说明，尤其是从机拉伸和 9-clock 总线恢复；关联：本章 I2C 事务与恢复逻辑的规范来源。
- **[Linux Kernel Documentation — I2C and SMBus](https://docs.kernel.org/i2c/index.html)** — 读哪里：I2C 子系统概览、adapter/client 模型与 fault codes；学什么：Linux 如何把控制器能力、重试和错误码分层；关联：对照本章的主机侧状态机与 NACK 分类，理解内核驱动为什么把“传输失败”与“设备无响应”分开。
- **[Linux Kernel Documentation — Serial / TTY](https://docs.kernel.org/driver-api/serial/index.html)** — 读哪里：serial core 与 tty driver 的接收/发送路径；学什么：环形缓冲、流控、line discipline 如何在真实驱动里实现；关联：本章“RX 中断 → ring → 任务拼行”的内核版本。
- **[Microchip 24AA256/24LC256 Datasheet](https://ww1.microchip.com/downloads/en/DeviceDoc/20001203U.pdf)** — 读哪里：Page Write、Write Cycle Time、Acknowledge Polling 章节；学什么：真实 EEPROM 的页大小、最大写周期和写保护行为；关联：本章 EEPROM 页回绕与时钟拉伸模型对应的器件依据。

低速链路和调试通道打通后，下一章进入高速数据链路：ADC 原始数据如何经过 SerDes/LVDS/CSI-2 到达 SoC，以及 lane 对齐、字节序和 CRC 为什么是第一现场问题。

→ [Ch 18 LVDS / CSI-2 与原始数据链路](./18-lvds-csi2-raw-data.md)
