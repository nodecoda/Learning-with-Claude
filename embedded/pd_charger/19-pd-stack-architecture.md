# Ch 19 — PD 协议栈架构：分层、事件队列与静态内存预算

> **目标**：把 USB PD 固件拆成 PHY、Protocol、Policy、DPM 四层并划清职责；理解固定容量事件队列、3-bit MessageID、单线程事件循环和静态内存预算的设计取舍；能运行 `19_pd_stack_arch.py`，核对事件循环的 `processed=17`、`high_water=8/16`、`dropped=0`、65W/PPS 决策和 `1324/4096 B` 预算。

> **环境**：Linux x86_64，Python 3.14.4（`.scratch/radar-env/bin/python`），本章脚本 [`code/19_pd_stack_arch.py`](./code/19_pd_stack_arch.py)，复用 [`code/pd_core.py`](./code/pd_core.py) 与 [`code/charger_power.py`](./code/charger_power.py)。这是协议与策略模型：不做 bit-exact BMC，也不替代 TCPC/CC 电气测试；事件队列用 Python `heapq` 教学，目标固件应换成固定数组或环形缓冲区。

## 为什么需要这个？

PD 充电器不是“收到 Request 就输出 20V”这么简单。一个可量产的 Source 固件同时受四类约束：

- **电气/链路约束**：CC 附着、BMC 波形、SOP、CRC、GoodCRC 和重试，任何一步失败都可能让双方认为消息没收到；
- **消息语义约束**：Header、PDO、RDO、MessageID 和对象数量必须逐位正确，否则对方会 `Reject` 或直接丢弃；
- **状态机约束**：Attach → Source_Capabilities → Request → Accept → PS_RDY 有先后顺序、定时器和异常分支；
- **功率/热约束**：20V/3.25A 是 65W，已经贴着额定上限；结温升高后要拒绝或降额，不能只让协议层“嘴上答应”。

如果把这些逻辑全塞进一个大 `switch`，常见结果是：温度采样代码偷偷调用 `Accept`，协议重试代码同时改 MessageID，日志 `printf` 卡住 GoodCRC，或者队列用 `malloc` 在内存耗尽时死机。分层的价值不是“代码好看”，而是把**时间、字节、状态、功率**四种变化原因隔开，让每层有明确的输入、输出和测试边界。

本章的模型刻意把四层串在**一个线程的事件循环**里：没有锁、没有竞态，但每个 handler 都必须有最坏执行时间（WCET）预算。先用这个最小的确定性模型看清架构，再在 Ch 20 落到 C 位操作，在 Ch 21 加上 RTOS/低功耗。

## 先建立直觉

### 四层像一条流水线，不是四个互相调用的“万能对象”

```text
CC/VBUS 事件 ──► PHY ──► Protocol ──► Policy ──► DPM
                   │         │            │         │
                   │         │            │         └─ PDO/功率/热约束，回答 accept/reject
                   │         │            └─ 状态机、定时器、合同、Accept/PS_RDY
                   │         └─ 编解码、CRC、MessageID、GoodCRC 重试
                   └─ CC 附着、BMC、SOP、电气收发与链路错误
```

可以用“寄快递”来记：

- **PHY** 负责把包裹送上门，并确认“收到且 CRC 对”；
- **Protocol** 负责信封格式、编号和丢件重发；
- **Policy** 是前台经理，决定当前该说 `Accept`、`Reject` 还是继续等；
- **DPM** 是财务/功率审批，告诉经理“这个 20V/3.25A 合同能不能接、结温允不允许”。

PHY 的 GoodCRC 只代表**链路层收到**，不代表 Policy 同意供电；Policy 的 `Accept` 也不代表电压已经稳定，最后还要 `PS_RDY`。这条边界在第 02 章已经出现过，这里通过代码再看一次。

### 事件循环与突发

脚本先把四个事件放进容量 16 的队列：

```text
t=0  ATTACH
t=10 RX_REQUEST（20V/3.25A）
t=20 RX_REQUEST（PPS 9V/3A）
t=30 TICK
```

单线程循环每次只弹一个事件。处理 `ATTACH` 时会发送 `Source_Capabilities` 并推入一个状态事件；处理一次 `RX_REQUEST` 会依次推入：

```text
RX 事件（Protocol 解码成功）
DPM DECISION（功率/热决策）
TX Accept attempt 1（被注入的 GoodCRC 丢失）
TX Accept attempt 2（重发成功）
TX PS_RDY
CONTRACT（Policy 记录合同）
```

一次 Request 就能在队列里形成 6 条新事件。如果弹出时队列里还压着后续 Request 和 Tick，深度会瞬间升高。这就是为什么实测 `high_water=8/16`，而不是最初 4 个事件的“4/16”。

### 三个关键数字

```text
processed = 17        循环一共消费了 17 个事件
high_water = 8/16     队列曾达到 8 条，容量 16，仍有 8 个空位
dropped = 0           没有事件因满队列被丢弃
```

`high_water` 是**峰值**不是当前占用；事件被消费后队列会下降，但高水位保留，作为容量规划和诊断指标。生产固件应把它和 `dropped` 一起上报，而不是只看“现在队列是空的”。

## 核心实现与真实输出

### 运行命令

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/19_pd_stack_arch.py
```

### 实测输出（完整事件循环与预算）

```text
== 1. 单线程事件循环（PHY -> Protocol -> Policy -> DPM）==
t=  0ms [PHY     ] ATTACH     CC1 Rp=3A, VBUS valid
t=  0ms [Protocol] TX         type=1 id=0 attempt=1 crc=0xFB73623B goodcrc=True
t=  0ms [Policy  ] STATE      SRC_CAPABILITY
t= 10ms [PHY     ] RX_REQUEST frame(10B)
t= 10ms [Protocol] RX         SOP Request rev=2 id=0 objs=1 crc_ok=True goodcrc_sent
t= 10ms [DPM     ] DECISION   accepted V=20000mV I=3250mA P=65.0W Tj=64.1C derate=1.0
t= 10ms [Protocol] TX         type=3 id=1 attempt=1 crc=0x5DFAAC6F goodcrc=False
t= 10ms [Protocol] TX         type=3 id=1 attempt=2 crc=0x5DFAAC6F goodcrc=True
t= 10ms [Protocol] TX         type=6 id=2 attempt=1 crc=0xC9EEFD1F goodcrc=True
t= 10ms [Policy  ] CONTRACT   20000mV/3250mA
t= 20ms [PHY     ] RX_REQUEST frame(10B)
t= 20ms [Protocol] RX         SOP Request rev=2 id=1 objs=1 crc_ok=True goodcrc_sent
t= 20ms [DPM     ] DECISION   accepted V=9000mV I=3000mA P=27.0W Tj=41.3C derate=1.0
t= 20ms [Protocol] TX         type=3 id=3 attempt=1 crc=0x5A976876 goodcrc=True
t= 20ms [Protocol] TX         type=6 id=4 attempt=1 crc=0xC058B134 goodcrc=True
t= 20ms [Policy  ] CONTRACT   9000mV/3000mA
t= 30ms [SYS     ] TICK       1ms tick / watchdog service
processed=17 high_water=8/16 dropped=0 state=SRC_READY contract=9000mV/3000mA

== 2. 消息 ID（3-bit，0..7 回绕；重试保持原 ID）==
next ids: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 0 -> 1
tx_msg_id=5 retries=1 tx_frames=6 goodcrc=7

== 3. 静态内存预算（无 malloc 固定池）==
  PHY tx/rx buf + BMC                288 B
  Protocol tx/rx msg + retry ctx     288 B
  Policy PDO table(7) + state        156 B
  DPM policy + thermal               112 B
  TCPC driver context                 96 B
  EventQueue 16 x 16B                256 B
  Calibration / params               128 B
  合计 1324 B / 预算 4096 B，剩余 2772 B；另需主栈/中断栈与 DMA 缓冲
分层边界：PHY 管 CC/BMC/CRC，Protocol 管 msg_id/重试/GoodCRC，Policy 管状态机，DPM 管功率/热策略；单线程循环无竞态，但 handler 必须有 WCET 预算。
```

### 逐段解读

| 输出/现象 | 发生了什么 | 架构含义 |
|---|---|---|
| `ATTACH` → `Source_Capabilities` | PHY 收到 CC 附着事件，Policy 进入 `SRC_SEND_CAPS`，Protocol 用 `id=0` 发出能力表 | 附着是事件，不是轮询；发送能力是 Policy 的决策 |
| `Tj=64.1C derate=1.0` | DPM 用功率级模型算出 20V/3.25A 为 65.0W，结温未进入降额区 | 65W 恰好在 `max_w=65.0` 边界内；不是“PDO 写了就能给” |
| `goodcrc=False` 后同 `id=1` 重发 | PHY 注入了全局第 2 次 TX 丢 GoodCRC；Protocol 在同一 `msg_id` 上重试 | 重试不是新消息；MessageID 只在收到 GoodCRC 后递增 |
| `PS_RDY` → `CONTRACT` | Policy 进入 `SRC_TRANSITION`，发送 `PS_RDY` 后进入 `SRC_READY` | `Accept`、`PS_RDY`、合同记录分属协议阶段，不能合并成“一句 OK” |
| 第二个 Request 后合同变 9V/3A | 新的 RDO 指向 PPS APDO，DPM 重新计算为 27.0W、41.3C 并接受 | DPM 每次按请求重新计算，不缓存“上一个合同一定合法” |
| `processed=17` | 4 个初始事件加 13 个由处理过程产生的事件，全部被消费 | 事件循环的负载由“事件放大”决定，不能只按输入消息数估 WCET |

### 关键代码：固定容量队列与重试

以下摘自 `embedded/pd_charger/code/19_pd_stack_arch.py` 的 `EventQueue`（第 24–34 行）和 `ProtocolLayer.send`（第 45–65 行）；运行命令同上。

```python
class EventQueue:
    """按 (t_ms, seq) 排序的固定容量队列；满时计数丢弃，不阻塞、不 malloc。"""
    def __init__(self, cap: int = 16):
        self.heap, self.cap, self.seq, self.dropped, self.high_water = [], cap, 0, 0, 0
    def push(self, ev: Event) -> bool:
        if len(self.heap) >= self.cap:
            self.dropped += 1; return False
        heapq.heappush(self.heap, (ev.t_ms, self.seq, ev)); self.seq += 1
        self.high_water = max(self.high_water, len(self.heap)); return True
    def pop(self) -> Event | None:
        return heapq.heappop(self.heap)[2] if self.heap else None
```

```python
def send(self, msg_type: int, objects: list[int], *, power_role: str,
         data_role: str, t_ms: int) -> int | None:
    for attempt in range(1, 4):
        msg = (make_data(msg_type, objects, power_role=power_role, data_role=data_role,
                         msg_id=self.tx_msg_id) if objects else
               make_control(msg_type, power_role=power_role, data_role=data_role,
                            msg_id=self.tx_msg_id))
        raw = msg.encode(); ok = self.phy.send(raw)
        self.events.push(Event(t_ms, "Protocol", "TX",
            f"type={msg_type} id={self.tx_msg_id} attempt={attempt} "
            f"crc=0x{crc32_pd(raw[:-4]):08X} goodcrc={ok}"))
        if ok:
            used = self.tx_msg_id; self.tx_msg_id = (self.tx_msg_id + 1) & 0x7
            return used
        self.retries += 1
    self.events.push(Event(t_ms, "Protocol", "HARD_RESET", "GoodCRC exhausted -> id=0"))
    self.tx_msg_id = 0
    return None
```

这里有两个容易忽略的事实：

1. `push` 满时返回 `False` 并累加 `dropped`，**不会阻塞、不会 `malloc`、也不会静默覆盖**；但脚本的调用方没有检查返回值，所以它只适合演示“计数器可见”，量产代码必须检查并处理失败。
2. `ProtocolLayer.send` 把“重试”和“新消息”放在同一个 `tx_msg_id` 上，直到 `ok=True` 才执行 `(id+1)&7`；重试耗尽才回到 `id=0` 并产生 `HARD_RESET`。这就是 3-bit 回绕和链路恢复的基本骨架。

### 静态预算为什么是 1324 B 而不是“整个固件 1324 B”

```text
PHY 288 + Protocol 288 + Policy 156 + DPM 112
+ TCPC 96 + EventQueue 256 + Calibration 128 = 1324 B
4096 - 1324 = 2772 B（留给主栈、中断栈、DMA 与其它模块）
```

这张表核算的是**协议栈对象池**，不是链接器输出的完整 RAM 使用量。真实项目还要加上主栈、MSP、每个 RTOS 任务的 TCB/栈、DMA 描述符、外设缓冲区、日志/诊断和编译器的对齐填充。脚本把“另需主栈/中断栈与 DMA 缓冲”单独写出来，就是为了避免把 1324 B 误当成整机 RAM 预算。

## 底层机制

### 1. 四层的职责边界

| 层 | 负责 | 不负责 | 典型输入 → 输出 |
|---|---|---|---|
| PHY | CC 附着、BMC、SOP、CRC 校验、GoodCRC 收发、链路故障 | 不决定接受哪个 RDO，不保存 Policy 状态 | CC/模拟前端事件 → 帧/链路结果 |
| Protocol | Header/PDO/RDO 编解码、MessageID、重试、分包/分块 | 不计算功率/温度，不决定 `Accept` | 消息字节 ↔ 结构化消息 |
| Policy | 状态机、定时器、合同、Accept/Reject/PS_RDY、异常恢复 | 不直接改 PWM/ADC，不把热模型写进状态迁移 | 协议事件 + DPM 决定 → 协议动作 |
| DPM | PDO 范围、功率上限、热降额、口间分配策略 | 不直接发消息，不拥有协议 `msg_id` 或状态机 | RDO + 遥测 → 允许/拒绝/降额建议 |

`PolicyEngine.on_request` 的调用顺序很能说明边界（`19_pd_stack_arch.py:112–125`）：先让 Protocol 解码并校验，再让 DPM `evaluate`，只有 DPM 返回 `ok=True` 才发送 `Accept` 和 `PS_RDY`。DPM 的返回只包含数据和理由，不包含“发送哪条消息”的副作用；这样换一套功率级/热模型时，协议状态机不需要重写。

### 2. 为什么不用动态内存

在桌面 Python 里 `list`/`dict` 动态扩容很方便；在充电器 MCU 上，运行时 `malloc/free` 会带来四个问题：

- **最坏情况不可控**：分配可能失败或耗时不定，而 PD 的 `tSenderResponse` 和 GoodCRC 窗口是硬实时的；
- **碎片**：长时间运行、日志/诊断/异常恢复反复分配后，剩余总量够但连续块不够；
- **失败路径难审计**：每个 `malloc` 都要决定失败后怎么办，漏一个就是空指针或静默丢事件；
- **认证/安全证据**：静态池的地址和大小在链接期确定，更容易做内存预算、MPU 区域和栈/堆分析。

因此，本模型用固定容量队列 + 固定 PDO 数组 + 固定缓冲区。注意：`EventQueue 16 x 16B` 只是教学账本；C 里的事件元素应是一个固定大小的 `struct` 或 `union`，不能放 `void *` 指向临时栈变量，也不能为了省字节把不同生命周期的指针混在同一个池里。

### 3. 队列溢出的正确策略

队列满时，“丢弃”不是目的，**可观测、可恢复、按重要性取舍**才是目的。结合本模型可以分三层做：

1. **计数与诊断**：保留 `dropped`、`high_water`、最近一次丢弃的事件类型/时间；超过阈值触发日志或降级，而不是继续假装正常。
2. **保留关键槽位**：为 `ATTACH`、`HARD_RESET`、`FAULT` 等关键事件预留容量，普通 `TICK`/日志事件不得占用；或按层拆成几个小队列，避免 UI 事件淹没协议事件。
3. **合并可合并事件**：重复的 `ALERT`、遥测采样或状态广播可合并成 1 bit/最新值；但 `Request`、`Accept` 这类有顺序语义的消息不能随便合并，只能用“拒绝/触发恢复”显式处理。

脚本当前实现是“满了就丢新事件并计数”（`push` 返回 `False`），适合暴露容量不足；量产实现应进一步区分事件等级。还要明确：**丢弃协议状态事件通常比丢弃一条日志严重得多**，所以“统一丢最新”不能不加区分地照搬。

### 4. MessageID 与 GoodCRC 的时序

MessageID 只有 3 bit，取值 0–7，序号按 `(id+1)&7` 回绕。它的语义是“这是发送端的下一条新消息”，不是“重试次数”。因此：

```text
新消息 A：id=0  ──GoodCRC 丢失──► 重试 A：id=0 ──GoodCRC 成功──► 下一条 B：id=1
```

本脚本里，第一次 `Source_Capabilities` 成功后 `tx_msg_id=1`；`Accept` 第一次失败、第二次成功，仍然占用 `id=1`，下一条 `PS_RDY` 用 `id=2`；第二个 Request 的 `Accept`/`PS_RDY` 用 `id=3/4`，最终 `tx_msg_id=5`。`tx_frames=6` 是“物理发送次数”，`goodcrc=7` 包含 5 次 TX 成功 GoodCRC 加 2 次 RX Request 的 GoodCRC 计数，不能用它反推“成功消息数”。重试耗尽后 Protocol 把 `id` 归零并上报 `HARD_RESET`，让 Policy 进入恢复路径，而不是继续用旧序号发新消息。

### 5. 单线程事件循环的代价

单线程模型最大的优点是**没有共享内存竞态**：队列、PDO 表、DPM 状态都由一个上下文修改，不需要 mutex。代价是**任何 handler 都会阻塞后面的事件**：

- handler 中不能阻塞等待 I2C/TCPC，否则 CC 线上的下一条消息可能已到；
- `printf`/UART 日志不能放在 GoodCRC/协议热路径，最好只入环形日志或埋点；
- 一次 Request 可能放大成 6 条事件，`WCET` 要按最坏突发算，而不是按单条消息算；
- 若以后加入 RTOS，队列变成跨任务/ISR 边界，就要处理 `FromISR`、优先级和临界区，不能把单线程的“无锁”假设带过去。

## 进一步用法

### 把模型映射到目标固件

1. **事件结构固定化**：把 `Event` 的 Python `object` 载荷改成 `union`/固定 `struct`；时间戳和序号使用固定宽度整数，禁止在事件里保存指向局部变量的指针。
2. **队列实现替换**：如果事件按时间触发和立即事件分开，可用固定数组环形队列；如果必须按 `t_ms` 排序，用固定容量二叉堆并显式记录 `cap`、`head`、`size`。
3. **将 PHY 接到 TCPC**：把 `PHY.send` 的 CRC/GoodCRC 模拟替换成 TCPC I2C 寄存器读写；CRC/GoodCRC 仍由 Protocol 校验，BMC 与 CC 电气由 TCPC/模拟前端完成。
4. **DPM 使用真实遥测**：把 `PowerStage` 的 `Vin=24V、eff=0.93、Rth=8°C/W、ambient=25°C` 换成板级校准参数和 ADC/NTC 读数；上电默认值、传感器失效和降额回退都要定义。
5. **故障注入**：在 `drop_at`、RDO 越界、PPS 超范围、`max_w` 超限、热降额耗尽等位置注入错误，确认 Policy 能回到 `SRC_CAPABILITY`/安全状态，而不是只测正常路径。

### 建议的诊断字段

| 字段 | 用途 | 何时清零 |
|---|---|---|
| `processed` | 事件循环工作量/活性 | 启动或诊断窗口开始 |
| `high_water` | 队列容量是否接近上限 | 启动或周期性滚动 |
| `dropped` | 事件是否丢失 | 上电锁存 + 诊断读取 |
| `tx_msg_id` | 链路序号是否卡住 | 只看当前运行态，不手改 |
| `retries` / `hard_reset_count` | 链路质量与恢复频率 | 诊断计数器 |
| `contract` / `derate` | 当前合同与热状态 | 状态迁移或恢复时 |

## 对比表

| 维度 | 本章 Python 教学模型 | 量产 MCU 固件 | 设计提醒 |
|---|---|---|---|
| 事件载荷 | `object`，可放任意 Python 对象 | 固定 `struct`/`union` 或定长字节 | 不能把栈指针放进队列 |
| 队列 | `heapq` + `len` 上限 | 固定数组堆/环形队列 | 入队必须处理满队列 |
| 内存 | Python 堆，预算只是账本 | 链接期静态池 + 栈/ISR/DMA 核算 | 1324 B 不含完整栈 |
| 并发 | 单线程，无锁 | 单线程或 RTOS 多任务 | 跨任务必须用队列/锁 |
| 重试 | 3 次发送尝试，失败 `HARD_RESET` | 按规范定时器与 TCPC 状态实现 | 重试保持 `msg_id` |
| DPM | `PowerStage` 理想模型 | 校准参数 + ADC/NTC + 降额策略 | 模型数值不等于实测 |

| 方案 | 优点 | 代价 | 适用 |
|---|---|---|---|
| 单线程事件循环 | 简单、无竞态、易做确定性测试 | 任一 handler 阻塞全栈；WCET 要严控 | 小资源 MCU、协议栈+控制可预算 |
| RTOS 多任务 | 高优先级链路可抢占，功能解耦 | 优先级反转、栈/队列、同步复杂度 | 有显示/通信/多口等长任务 |
| 动态队列 | 编程方便、容量弹性 | 碎片、分配失败、WCET 不定 | 原型/上位机，不建议量产热路径 |
| 固定容量队列 | 可预算、可诊断、无碎片 | 要预先定容量和溢出策略 | 量产 PD 固件首选 |

## 踩雷集锦

1. **把 GoodCRC 当业务确认**：PHY 返回 `goodcrc=True` 只说明链路收到；Policy 还要等待/解析 `Accept`、`Reject`，并最终以 `PS_RDY` 完成合同。把两者混在一起，会在对方拒绝时仍然调压。
2. **重试时递增 MessageID**：重试必须复用同一个 `msg_id`；每次重试都加一，对方会把它当成新消息，可能出现重复 `Request`、重复 `Accept` 或序号失步。只在收到 GoodCRC 后 `(id+1)&7`。
3. **队列满了静默覆盖/阻塞**：覆盖会破坏事件顺序，阻塞会在 ISR/协议热路径里把 GoodCRC 拖死。至少要计数并提供恢复；量产还要给关键事件留槽或分层队列。
4. **在单线程 handler 里阻塞**：`wait_ms`、阻塞 I2C、同步 `printf` 都可能让下一条 CC 消息错过响应窗口。把耗时操作拆成状态/事件，日志走无阻塞环形缓冲。
5. **让 DPM 直接发协议消息**：DPM 只回答“功率/热是否允许”；发送 `Accept`/`Reject`、推进状态机是 Policy 的职责。边界一旦打破，热策略和多口策略会难以单测。
6. **只算全局变量，不算栈/ISR/DMA**：1324 B 只是协议对象池；真正的 RAM 还要加上主栈、MSP、任务栈、DMA 描述符和编译器对齐。预算表不写清“包含/不包含”，很容易在链接后才爆 RAM。
7. **用固定 `PDO table(7)` 却忘记运行时长度**：表容量 7 不代表 PDO 数量恒为 7；请求索引必须检查 `1..num_pdos`，越界要在 DPM 层拒绝，不能靠数组越界“碰巧不崩”。

## 进阶：再往深一层

- **WCET 分解**：给 `on_attach`、`on_request`、`Protocol.send`、`DPM.evaluate` 分别设微秒预算；统计一次 Request 放大后的事件数，按最坏 6 条事件而非 1 条事件估算响应时间。
- **事件优先级与准入控制**：把事件分为 `FAULT/HARD_RESET`、`PROTOCOL/RX/TX`、`POLICY`、`TELEMETRY/LOG` 四档；高优先级保留槽，低优先级可合并或丢弃并计数。不要用“所有事件同权”掩盖关键事件饥饿。
- **DPM 的可测试接口**：让 DPM 返回结构化 `Decision{allowed, reason, v_mv, i_ma, p_w, tj_c, derate}`，而不是只返回 bool；这样 Policy 日志、HIL 断言和故障注入都能复用。
- **多口扩展**：单口时 `max_w=65W` 是常量；多口时 DPM 还要按口分配预算、处理同时插入/拔出、线缆 e-marker 与热降额。把“分配结果”作为 DPM 输出，Policy 仍只负责与自己口上的 Sink 协商。
- **可观测性**：记录 `state` 迁移环、最近 N 条 TX/RX 摘要、`high_water/dropped`、`hard_reset_count`，但日志本身不能阻塞事件循环；先写固定环形日志，再由低优先级任务或调试口导出。

## 动手练习

1. 运行脚本，确认 `processed=17 high_water=8/16 dropped=0`；把 `queue = EventQueue(16)` 改成 `EventQueue(8)`、`EventQueue(4)`，记录 `high_water` 和 `dropped`，解释哪一类事件先被丢。
2. 把 `PHY(drop_at={2})` 改成 `{2, 3}` 或 `{2, 3, 4}`，观察 `retries`、`tx_frames`、`goodcrc` 和最终状态；说明为什么第 3 次重试失败会进入 `HARD_RESET`。
3. 把 `fixed_rdo = encode_rdo_fixed(4, 3250, 3250)` 的电流改成 5000mA（或把 `DPM(max_w=65.0)` 改成 50W），记录 DPM 的拒绝理由，确认 Policy 不发 `PS_RDY`。
4. 把 `PowerStage` 的 `rth_c_per_w` 调高或把环境温度调高，观察 `derate` 与接受条件；解释“协议合法”和“热上可接受”为什么必须分开判断。
5. 给 `EventQueue.push` 增加“关键事件保留槽”的伪代码：`ATTACH`、`HARD_RESET`、`FAULT` 永不丢，普通 `TICK` 可丢；说明你如何上报丢弃和恢复。
6. 用一张表列出目标 MCU 上这 1324 B 之外还要加哪些 RAM（主栈、MSP、DMA、RTOS TCB、日志），并给出每个数字的来源或测量方法。

## 本章重点整理

- PD 协议栈分四层：PHY 管链路/电气，Protocol 管字节/CRC/重试，Policy 管状态机/合同，DPM 管功率/热约束。
- 单线程事件循环没有竞态，但 handler 的 WCET 决定实时性；一次 Request 会放大成多条事件，实测 `processed=17`、`high_water=8/16`、`dropped=0`。
- 固定容量队列要显式计数满/丢/高水位；生产代码还要检查返回值、保留关键槽或合并低价值事件，不能静默覆盖。
- MessageID 是 3-bit（0..7），重试保持原 ID，收到 GoodCRC 后才递增；重试耗尽进入 `HARD_RESET`。
- DPM 对 20V/3.25A 给出 `P=65.0W, Tj=64.1C, derate=1.0`，对 PPS 9V/3A 给出 `P=27.0W, Tj=41.3C`；这些是模型值，真实产品要用遥测校准。
- 静态预算 `1324/4096 B` 只是协议对象池；还要另算栈、中断栈、DMA、日志和 RTOS 开销，避免“账面上够、链接后爆”。

## 自我检核

- [ ] 能画出 PHY → Protocol → Policy → DPM 的数据流，并说出每层不做什么。
- [ ] 能解释为什么一次 `RX_REQUEST` 会推入多条事件，以及 `high_water=8/16` 的来源。
- [ ] 能写出队列满时的三种策略（计数/保留槽/合并）及各自代价。
- [ ] 能解释 Retry 为什么保持 `msg_id`，以及 `tx_msg_id=5`、`retries=1`、`tx_frames=6` 的对应关系。
- [ ] 能说明为什么 DPM 不应直接发送 `Accept`，以及 Policy 与 DPM 的接口应包含哪些字段。
- [ ] 能解释为什么 1324 B 不是完整 RAM 占用，并列出至少四类遗漏项。
- [ ] 能说出单线程事件循环的两个优点和三个实时风险。

## 延伸阅读

1. **USB Power Delivery Specification（USB-IF 官方文档库）**：读 Architecture Overview、Policy Engine、Protocol Layer、Source/Sink 状态机、MessageID 与 GoodCRC/重试章节。把本章的四层映射到规范里的 Layer/Policy 术语，并核对具体版本的定时器要求。
2. **Linux Kernel USB Type-C 文档与 `include/linux/usb/pd.h`（Linux 内核文档/源码）**：读 Type-C class、PD Header 位定义和角色模型。Linux 的 `pd.h` 是第 20 章位布局的对照来源之一；注意内核代码是参考实现，不是产品认证结论。
3. **Chromium EC USB PD 文档（Chromium OS EC）**：读 TCPC/TCPM、PD 状态机、事件队列和策略实现。重点看开源固件如何把 PHY、Protocol、Policy 分层，以及如何在资源受限 MCU 上做静态分配。
4. **ARM Cortex-M 文档（Arm 官方文档：Cortex-M 编程指南/技术参考手册）**：读异常模型、MSP/PSP、SysTick、NVIC 与内存模型章节。它解释为什么单线程循环中的 ISR、栈和看门狗必须有独立预算。
5. **Elecia White《Making Embedded Systems》（第 2 版，O'Reilly，2024）**：读架构、事件驱动、内存预算、调试与实时性章节。适合把本章的“固定队列/静态内存”落实到实际固件习惯。
6. **Jane W. S. Liu《Real-Time Systems》（Prentice Hall，2000）**：读任务、WCET、优先级与资源共享章节。先建立“最坏情况而非平均值”的直觉，再进入下一章的 RTOS 模型。

> 下一章把这里的 Header/PDO/RDO/CRC 和重试逻辑落到可编译的 C 代码，并用 Python 逐项比对。

→ [Ch 20 协议层 C 实现：位操作、CRC-32 与 GoodCRC 重试](./20-protocol-c-impl.md)
