# Ch 20 — 协议层 C 实现：位操作、CRC-32 与 GoodCRC 重试

> **目标**：把第 19 章的协议对象落到可编译的 C 代码：用显式移位而不是依赖位域布局，正确实现 Header/PDO/RDO、little-endian 组帧、CRC-32 和 GoodCRC 重试；运行 `20_protocol_c_impl.py` 与 `pd_protocol_host.c`，核对 Python/C 14 项全部 OK、`crc32_123456789=0xCBF43926`、`header=0x1682`、`frame=821645150540130A96B0`、`frame_crc=0xB0960A13`、`retry_attempts=3`、`RESULT: PASS`。

> **环境**：Linux x86_64，Python 3.14.4（`.scratch/radar-env/bin/python`），gcc 15.2.0（host 工具链）。本章脚本 [`code/20_protocol_c_impl.py`](./code/20_protocol_c_impl.py) 会实际调用 `gcc -std=c11 -O2 -Wall -Wextra -Werror embedded/pd_charger/code/pd_protocol_host.c` 并在临时目录运行；不依赖真实 TCPC、CC 模拟前端或 BMC 波形。ARM 固件参考实现位于 [`code/practice_c_firmware/pd_protocol.c`](./code/practice_c_firmware/pd_protocol.c) 和 `main.c`，其运行环境属于后续板级/QEMU 验证，不由本章 host 程序替代。

## 为什么需要这个？

PD 报文是**逐位定义**的网络协议。Header 里 `msg_id` 占 3 bit，`num_objects` 占 3 bit；Fixed PDO 的电压步进是 50mV，PPS APDO 是 100mV/50mA；这些不是“内部数据结构”，而是对方芯片会按 bit 解出来的**线上格式**。只要有一个字段放错位，可能出现：

- 你以为是 `Request`，对方解成另一条消息或直接 CRC/Header 错误；
- PDO 的 20V/3.25A 被写成 20V/3.25A 的“近似值”，协商功率和温升预算一起错；
- GoodCRC 丢失时重发却递增了 `msg_id`，对方当作新消息，状态机乱序；
- 在 x86 上 `struct` 恰好对齐，换到 Cortex-M 或换编译器后字段顺序变了，桌面测试全绿、板子全挂。

Python 的 `int`、`to_bytes(4, "little")` 和高层 dataclass 很方便，但不能直接搬到 C：C 的 `struct` 会有 padding/对齐，位域的顺序和存储单元是**实现定义行为**（implementation-defined），`uint32_t` 与字节数组之间也涉及字节序。实际固件的可靠做法是：**所有线上字段用显式移位和掩码拼装，所有字节按 little-endian 逐字节写出**。本章用 Python 作为 oracle，用 C 作为被测实现，逐项比对 14 个结果，把“看起来一样”变成可重复的差分测试。

## 先建立直觉

### 一条 PD 报文的线上布局

```text
偏移 0        1        2        3        4        5        6
+--------+--------+--------+--------+--------+--------+--------+
| Header 低字节 | Header 高字节 |  Data Object 0（可选，4B） | CRC-32（4B）...
+--------+--------+--------+--------+--------+--------+--------+
```

本测试的 `Request` 报文长度是 10 字节：

```text
header 0x1682  ->  82 16           （little-endian）
rdo    0x40051545 -> 45 15 05 40   （little-endian）
crc    0xB0960A13 -> 13 0A 96 B0   （little-endian）
frame = 821645150540130A96B0
```

注意两点：

1. **值** `0x1682` 和**线上字节** `82 16` 不是一回事；日志里打印 `0x1682`，抓包/组帧里是 `82 16`。
2. CRC 覆盖的是 `Header + Data Objects`，不包含末尾 4 字节 CRC 本身；`frame_crc=0xB0960A13` 是计算结果，写进帧时仍按小端序写成 `13 0A 96 B0`。

### Header 位图

```text
15      14:12       11:9      8        7:6    5      4:0
+-------+-----------+---------+--------+------+------+--------+
| ext   | num_objs  | msg_id  | power  | rev  | data | msg_type|
| 1b    | 3b (0..7) | 3b(0..7)| role   | 2b   | role | 5b      |
+-------+-----------+---------+--------+------+------+--------+
```

本测试输入：`msg_type=2`（Request）、`power_role=sink(0)`、`data_role=ufp(0)`、`rev=2`（PD 3.0）、`msg_id=3`、`num_objs=1`、`ext=0`：

```text
h = (2 & 0x1F)
  | (0 << 8) | (0 << 5)
  | (2 << 6) | (3 << 9) | (1 << 12) | (0 << 15)
  = 0x1682
```

### PDO/RDO 位图（本测试用到的两类）

```text
Fixed PDO (bits 31..0)
[31:30] type=00 | [29:24] flags | [23:22] reserved | [21:20] peak | [19:10] V/50mV | [9:0] Imax/10mA
PPS APDO
[31:30] type=11 | [29:28] APDO=00 | [27:25] reserved | [24:17] Vmax/100mV | [16] reserved | [15:8] Vmin/100mV | [7] reserved | [6:0] Imax/50mA
Fixed RDO
[31:28] pdo_index | [27:24] flags | [23:20] reserved | [19:10] Iop/10mA | [9:0] Imax/10mA
PPS RDO
[31:28] pdo_index | [27:24] flags | [23:20] reserved | [19:9] Vout/20mV | [8:7] reserved | [6:0] Iop/50mA
```

测试值：Fixed PDO 20V/3.25A，PPS APDO 3.3–21V/3A，Fixed RDO 选第 4 个 PDO、3.25A，PPS RDO 选第 5 个 PDO、9V/3A。把这三组位拼出来，就得到输出中的 `0x00064145`、`0xC1A4213C`、`0x40051545`、`0x5003843C`。

## 核心实现与真实输出

### 运行命令（Python 驱动 + 显式 gcc）

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/20_protocol_c_impl.py

gcc -std=c11 -O2 -Wall -Wextra -Werror \
  embedded/pd_charger/code/pd_protocol_host.c -o /tmp/pd_protocol_host
/tmp/pd_protocol_host
```

第一条命令的输出包含编译状态、C 原始输出、14 项 Python/C 对照和最终 `RESULT: PASS`。第二条命令单独验证 `gcc` 编译命令和可执行文件输出；两次运行输出一致。若在源码目录执行，等价命令为 `cd embedded/pd_charger/code && gcc -std=c11 -O2 -Wall -Wextra -Werror pd_protocol_host.c -o /tmp/pd_protocol_host`。

### 实测输出：C 程序原始 key=value

```text
crc32_123456789=0xCBF43926
header=0x1682
fixed_pdo=0x00064145
pps_apdo=0xC1A4213C
rdo_fixed=0x40051545
rdo_pps=0x5003843C
frame_len=10
frame=821645150540130A96B0
frame_crc=0xB0960A13
bad_crc_result=DROP
retry_attempts=3
retry_result=OK
retry_next_msg_id=4
bitfield_match=1
```

### 实测输出：Python/C 14 项对比（全部 OK）

```text
== 3. Python pd_core vs C 对照 ==
key                 Python                    C                         match
crc32_123456789     0xCBF43926                0xCBF43926                OK
header              0x1682                    0x1682                    OK
fixed_pdo           0x00064145                0x00064145                OK
pps_apdo            0xC1A4213C                0xC1A4213C                OK
rdo_fixed           0x40051545                0x40051545                OK
rdo_pps             0x5003843C                0x5003843C                OK
frame_len           10                        10                        OK
frame               821645150540130A96B0      821645150540130A96B0      OK
frame_crc           0xB0960A13                0xB0960A13                OK
bad_crc_result      DROP                      DROP                      OK
retry_attempts      3                         3                         OK
retry_result        OK                        OK                        OK
retry_next_msg_id   4                         4                         OK
bitfield_match      1                         1                         OK

== 4. 解码结果（Python 侧）==
header fields: msg_type=2 rev=2 id=3 objs=1
fixed PDO: Fixed 20000mV/3250mA (65.0W)
PPS APDO:  PPS 3300-21000mV 3000mA (63.0W)
RDO fixed=0x40051545 -> pdo#4 3250mA
RDO PPS  =0x5003843C -> pdo#5 9000mV/3000mA

== 5. 关键结论 ==
- CRC-32：反射多项式 0xEDB88320、初值/终值 0xFFFFFFFF；校验向量 b'123456789' -> 0xCBF43926。
- Header/PDO/RDO 全部按 little-endian 上线；Python 与 C 的 14 项结果完全一致。
- GoodCRC 重试期间 msg_id 保持不变，收到 GoodCRC 后才 (id+1)&7；重试耗尽进入 Hard Reset。
- C bitfield 在本 gcc 工具链上匹配（bitfield_match=1），但布局实现定义，量产固件应像 pd_protocol.c 一样显式移位。

RESULT: PASS (Python 与 C 输出逐项一致)
```

### 关键代码：显式移位与组帧

以下摘自 `embedded/pd_charger/code/practice_c_firmware/pd_protocol.c`（第 17–68 行），这是固件应采用的写法；host 测试文件 `pd_protocol_host.c` 使用同一组公式，并用 `20_protocol_c_impl.py` 的常量驱动。运行/构建命令见上一节。

```c
uint16_t pd_header_build(uint8_t msg_type, uint8_t power_role, uint8_t data_role,
                         uint8_t rev, uint8_t msg_id, uint8_t num_objs, uint8_t ext) {
    uint16_t h = (uint16_t)(msg_type & 0x1Fu);
    if (power_role) h |= (uint16_t)(1u << 8);
    if (data_role) h |= (uint16_t)(1u << 5);
    h |= (uint16_t)((rev & 0x3u) << 6);
    h |= (uint16_t)((msg_id & 0x7u) << 9);
    h |= (uint16_t)((num_objs & 0x7u) << 12);
    if (ext) h |= (uint16_t)(1u << 15);
    return h;
}

uint32_t pd_fixed_pdo(uint32_t mv, uint32_t ma, uint32_t flags) {
    return (0u << 30) | flags | (((mv / 50u) & 0x3FFu) << 10) | (((ma / 10u) & 0x3FFu) << 0);
}

uint32_t pd_pps_apdo(uint32_t min_mv, uint32_t max_mv, uint32_t max_ma) {
    return (PDO_TYPE_APDO << 30) | (APDO_TYPE_PPS << 28) |
           (((max_mv / 100u) & 0xFFu) << 17) |
           (((min_mv / 100u) & 0xFFu) << 8) |
           (((max_ma / 50u) & 0x7Fu) << 0);
}

uint32_t pd_build_frame(uint8_t *buf, uint32_t cap, uint16_t header,
                        const uint32_t *objs, uint8_t n_objs) {
    uint32_t pos = 0;
    if (cap < (uint32_t)(2u + 4u * n_objs + 4u)) return 0;
    buf[pos++] = (uint8_t)(header & 0xFFu);
    buf[pos++] = (uint8_t)((header >> 8) & 0xFFu);
    for (uint8_t i = 0; i < n_objs; i++) {
        uint32_t o = objs ? objs[i] : 0u;
        buf[pos++] = (uint8_t)(o & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 8) & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 16) & 0xFFu);
        buf[pos++] = (uint8_t)((o >> 24) & 0xFFu);
    }
    uint32_t crc = pd_crc32(buf, pos);
    buf[pos++] = (uint8_t)(crc & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 8) & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 16) & 0xFFu);
    buf[pos++] = (uint8_t)((crc >> 24) & 0xFFu);
    return pos;
}
```

`pd_build_frame` 先检查 `cap`，不足时返回 0，不越界写；字段全部按 byte 0..3 显式切分，所以不依赖 CPU 是小端还是大端，也不依赖编译器如何排列 struct。

### 关键代码：CRC-32 与 GoodCRC 重试

以下摘自 `embedded/pd_charger/code/pd_protocol_host.c`（第 15–26、105–118 行）；构建命令见上面的 `gcc` 命令。

```c
static uint32_t crc32_pd(const uint8_t *data, uint32_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (unsigned b = 0; b < 8u; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

/* 模拟发送端在 GoodCRC 丢失时重发同一条消息：同一 msg_id，最多 2 次重试。 */
static unsigned retry_sim(unsigned drop_count, unsigned *next_msg_id, int *acked)
{
    for (unsigned attempt = 1; attempt <= 3; attempt++) {
        if (attempt > drop_count) {
            *next_msg_id = (3u + 1u) & 0x7u;
            *acked = 1;
            return attempt;
        }
    }
    *next_msg_id = 3u;
    *acked = 0;
    return 3u;
}
```

`drop_count=2` 时，attempt 1、2 没收到 GoodCRC，attempt 3 成功，输出 `retry_attempts=3`、`retry_result=OK`、`retry_next_msg_id=4`。注意这里的 `retry_sim` 只模拟链路重试和 ID 更新；如果三次都失败，`acked=0`、ID 保持 3，后续由协议/Policy 触发 Hard Reset，不能把“重试成功”当成默认分支。

### bitfield 只用来证明“它可能对”，不是可移植实现

`pd_protocol_host.c:86–103` 定义了 `struct pd_header_bits` 并用 union 检查 `bitfield_match`，本机 gcc 结果为 1。它说明**这个编译器、这个 ABI、这个目标**上布局恰好一致，不说明它跨 ARM/x86、跨编译器或跨优化级别都一致。C 标准不规定位域在存储单元里的分配方向和 padding；如果量产固件把网络报文直接映射到位域 struct，换工具链时就可能出现字段错位。正确做法仍是 `pd_protocol.c` 的显式移位，bitfield 仅可作为教学展示或编译期 ABI 断言。

## 底层机制

### 1. little-endian 与“值/字节”分离

PD Header 是 16-bit，PDO/RDO 是 32-bit，全部按 little-endian 上线。Python 中：

```python
hdr.to_bytes(2, "little")       # 0x1682 -> b'\x82\x16'
rdo.to_bytes(4, "little")       # 0x40051545 -> b'E\x15\x05@' = 45 15 05 40
```

C 中不要写 `*(uint32_t *)buf = value`：这会同时依赖对齐和主机字节序。应像 `pd_build_frame` 一样，先 `buf[pos++] = value & 0xFF`，再逐字节右移 8 位。这样即使未来把协议栈移植到大端 MCU，线格式也不变。

### 2. Header 字段的掩码为什么不能省

`msg_type` 只有 5 bit，如果调用者传入 `0x22` 而不先 `& 0x1F`，高位会污染 `msg_id`/`num_objs`；`msg_id` 只有 3 bit，传 8 会被 `(id & 0x7)` 折回 0，但“折回”应该是显式校验或明确回绕，而不是让未定义值悄悄溢出。脚本中的校验/掩码展现了两种防护：

- Python `PDHeader.encode` 对 `msg_type/msg_id/num_objects` 做范围检查，越界抛异常；
- C 生产者用 `(field & mask)` 保证不会写入本字段之外，并对 `mv/50`、`ma/10` 做量化，避免浮点数或未量化值直接进线上。

产品代码还应检查“值是否能被步进整除”：例如 Fixed PDO 电压必须是 50mV 的整数倍、PPS 电压必须是 100mV 的整数倍；如果业务层算出 9005mV，应明确舍入/拒绝，而不是靠 `mv / 50` 的整数除法悄悄截断。

### 3. CRC-32 的参数与计算边界

本章使用的是 USB PD 的 CRC-32，和 `zlib.crc32` 相同：

| 参数 | 值 |
|---|---|
| 多项式（正规表示） | `0x04C11DB7` |
| 反射多项式 | `0xEDB88320` |
| 初始值 | `0xFFFFFFFF` |
| 输入/输出反射 | 是 / 是 |
| 最终异或 | `0xFFFFFFFF` |
| 校验向量 `b"123456789"` | `0xCBF43926` |

C 的移位实现每次处理输入字节的最低位：`crc & 1` 为 1 时异或反射多项式，为 0 时右移；`mask` 用 `-(int32_t)(crc & 1)` 在 1 时得到全 1、0 时得到全 0。CRC 只覆盖 `Header + Data Objects`，因此 `build_frame` 在写 CRC 之前调用 `crc32_pd(buf, pos)`，接收端则用 `frame_crc` 之前的数据重算并比较末尾小端序的 4 字节。

### 4. GoodCRC 重试与 MessageID 的状态边界

GoodCRC 是接收端对“收到且 CRC 正确”的链路层确认，发送端据此推进 MessageID。一个可靠实现应把以下状态分开：

```text
请求发送态: (msg_id, attempts)
  ├─ 收到 GoodCRC：推进 msg_id，结束本次发送
  ├─ 未收到：attempts++，同一 msg_id 重发（最多 2 次重试）
  └─ 重试耗尽：上报链路失败，进入 Hard Reset / 恢复流程
```

`pd_protocol_host.c` 的最小重试函数没有真实定时器、没有接收 GoodCRC 的并发路径，也没有失败后的状态机；它只验证“同一条消息最多尝试 3 次、成功后的下一个 ID 是 4”。放到实际固件，必须由 TCPC/PHY 的发送完成/GoodCRC 中断或轮询结果驱动，不能用忙等把主循环卡死。

### 5. 为什么 Python 与 C 要双向验证

只测 C 的输出，很容易出现“C 程序自洽但语义错”；只测 Python，又发现不了 C 的整数提升、掩码、字节序和缓冲区越界问题。差分测试的价值在于：

- **同一输入向量**：Python `PDHeader/FixedPDO/PPSAPDO/encode_rdo_*` 生成期望值，C 独立计算；
- **同时覆盖组帧与解码**：`frame` 比较字节串，`header`/PDO/RDO 比较数值，`frame_crc` 比较校验值；
- **覆盖负例**：翻转 `bad[2] ^= 1`，确认算出 `DROP`，而不是只测 happy path；
- **覆盖重试语义**：`drop_count=2` 验证 attempts=3、下一次 ID=4。

这套方法可以扩展成 fuzz/属性测试：随机生成合法字段，Python 和 C 各自编码/解码，任何一项不一致就失败；对 `cap` 不足、越界 PDO index、非法步进值再加入断言。

## 进一步用法

### 把协议层接到练习固件

[`code/practice_c_firmware/main.c`](./code/practice_c_firmware/main.c) 使用同一组移位函数构造 `Source_Capabilities`，再处理两轮 `Request`：

```c
g_pdo_vals[0] = pd_fixed_pdo(5000u, 3000u, (1u << 29) | (1u << 26) | (1u << 25));
g_pdo_vals[1] = pd_fixed_pdo(9000u, 3000u, 0u);
g_pdo_vals[2] = pd_fixed_pdo(15000u, 3000u, 0u);
g_pdo_vals[3] = pd_fixed_pdo(20000u, 3250u, 0u);
g_pdo_vals[4] = pd_pps_apdo(3300u, 21000u, 3000u);
send_message(PD_DATA_SOURCE_CAP, 5u, g_pdo_vals);
```

这段代码的 `send_message` 用 `pd_header_build`、`pd_build_frame` 和 `pd_crc32_host` 组成一帧，再写入模拟 TCPC 寄存器；真实板子只需把 `mock_tcpc` 换成 I2C TCPC 驱动，保留协议层函数和长度检查。注意 `g_pdo_vals` 是静态数组、帧缓冲是栈上的固定数组 `uint8_t frame[64]`，符合第 19 章的静态预算思路。

### 工程化加固

1. **表驱动 CRC**：量产中可预生成 256 项表，按字节更新；先用 `b"123456789" -> 0xCBF43926` 和随机向量验证表实现与位串实现一致，再替换热路径。
2. **静态断言**：在 C11 用 `_Static_assert(sizeof(uint32_t) == 4 && sizeof(uint16_t) == 2, ...)` 固定基本类型宽度；对固定缓冲区长度、PDO 数量上限也做静态/运行时检查。
3. **传输层边界**：`pd_build_frame` 返回 0 时调用方必须走错误路径；接收端在解码前检查最小长度 `6`、最大长度、`num_objs` 与实际长度一致，不能只信任 Header。
4. **主机/目标双编译**：host 测试用 `-std=c11 -O2 -Wall -Wextra -Werror`；固件用目标 `arm-none-eabi-gcc` 编译同一源文件。本次额外验证 `pd_protocol.c` 单独编译通过（`-mcpu=cortex-m3 -mthumb -ffreestanding -nostdlib`，目标文件 text=672B），但板级 TCPC/BMC 仍需硬件验证。
5. **协议版本字段**：测试 Header 的 `rev=2` 代表 PD 3.0；不要把“版本号”与 `msg_type`/`msg_id` 混在一起。扩展消息（`ext=1`）还需要扩展 Header 和长度处理，本章只覆盖普通控制/数据消息。

## 对比表

| 维度 | Python `pd_core.py` | C 显式移位（`pd_protocol.c`） | C bitfield struct（仅演示） |
|---|---|---|---|
| 字段拼装 | `int` + `<<` / `&` | `uint16_t/uint32_t` + 显式掩码 | 编译器决定位域分配 |
| 线序 | `to_bytes(..., "little")` | 逐字节写出 | 依赖 ABI/字节序 |
| 可移植性 | 跨平台 Python 语义稳定 | C 标准移位，跨工具链可预测 | 实现定义，换编译器风险高 |
| 调试难度 | 可打印对象和字段 | 可用 hex/位掩码单步 | 字段偏移不透明 |
| 适用场景 | oracle、桌面仿真、测试向量 | 量产固件、协议栈 | 教学展示/编译期检查 |

| 实现选择 | 结果 | 风险 |
|---|---|---|
| `pd_header_build(..., 2, 0, 0, 2, 3, 1, 0)` | `0x1682` | 参数顺序或位宽写错会悄悄污染相邻字段 |
| `pd_fixed_pdo(20000, 3250, 0)` | `0x00064145` | 未按 50mV/10mA 量化会截断 |
| `pd_pps_apdo(3300, 21000, 3000)` | `0xC1A4213C` | 最小/最大电压字段写反会导致范围错 |
| `pd_rdo_fixed(4, 3250, 3250)` | `0x40051545` | PDO index 从 1 开始，0 为非法 |
| `pd_rdo_pps(5, 9000, 3000)` | `0x5003843C` | 20mV/50mA 步进不能混用 Fixed 的 10mA |
| `crc32_pd(b"123456789", 9)` | `0xCBF43926` | 初值/终值或反射多项式少一项就会全错 |

## 踩雷集锦

1. **用位域/结构体直接映射线上报文**：`struct` 的 padding、对齐和位域顺序是实现定义，x86 上 `bitfield_match=1` 不代表 Cortex-M 或另一个编译器也成立。线上格式一律显式移位 + 逐字节写。
2. **CRC 字节序写反**：数值 `0xB0960A13` 在帧里是 `13 0A 96 B0`。接收端如果按大端读，会算成错误 CRC，表现为“Python 对、板子一直 DROP”。
3. **重试时递增 `msg_id`**：GoodCRC 丢失时重发同一条消息必须保持同一 ID；只有收到 GoodCRC 才 `(id+1)&7`。否则对方可能把重试当成新消息，触发重复 `Request`/状态机错乱。
4. **忘记掩码/范围检查**：`msg_type` 只有 5 bit，`msg_id/num_objs` 只有 3 bit；输入越界时靠整数移位会污染高位，必须先检查再 `& mask`。
5. **把 `GoodCRC` 当业务 `Accept`**：前者是链路层确认，后者是 Policy 对合同的接受；正确流程是 Request → Accept → PS_RDY，GoodCRC 只是每一步的链路确认。
6. **用 `memcpy` 把 `uint32_t` 直接拷进帧**：在 little-endian 机器上“碰巧对”，在大端或不同对齐要求下不正确；而且 `uint32_t*` 可能未对齐。用逐字节移位最稳。
7. **只测合法向量**：`bad_crc_result=DROP` 和边界长度/非法索引必须进入测试；否则编码器可能在生产环境中遇到负例就卡死或越界。

## 进阶：再往深一层

- **CRC 查表**：实现 `crc32_table[256]`，每个输入字节 `crc = (crc >> 8) ^ table[(crc ^ byte) & 0xFF]`；先与位串实现逐位比对，再评估 Flash/代码大小与周期。
- **结构化协议对象**：C 侧保留 `pd_message_t { header, n_obj, obj[7], len }`，但序列化时仍逐字段移位；不要因为内存里有结构体就把它直接发到线上。
- **扩展消息与分块**：Extended Header、Chunked Extended Message 和 EPR 消息会增加长度/分块语义；不要把 `num_objects` 的 3-bit 上限误用到 Extended 消息。
- **定时与重试状态机**：把“发送 attempt、GoodCRC 超时、重试次数、Hard Reset”做成显式状态，所有超时由硬件/RTOS tick 驱动；用 fake clock 注入丢包和延迟，验证 `tSenderResponse` 边界。
- **差分 fuzz**：用 Python 生成边界向量（0、1、最大字段、非法步进、超长对象）喂给 C，比较 `encode/decode` 和错误码；在 ASan/UBSan 下跑 host 版本，先找越界和移位未定义，再上目标板。
- **与 TCPC 对接**：`pd_build_frame` 只生成报文，不生成 BMC 前导/SOP*/EOP；真实 TCPC 接口通常只接收 Header/Objects 或字节流，需查具体 TCPC 数据手册确认是否包含 CRC、谁负责 GoodCRC 和在哪个寄存器返回状态。

## 动手练习

1. 运行两条命令，确认 14 项全部 `OK` 和 `RESULT: PASS`；把 `frame` 手动按 2+4+4 字节切开，对照 `0x1682`、`0x40051545`、`0xB0960A13` 的小端序。
2. 修改 `20_protocol_c_impl.py` 之外不落盘的临时副本（或直接用 Python 一行计算）验证：如果把 `msg_id` 改成 4，Header 应变成什么？先手算，再让 `pd_core` 验证。
3. 在 `pd_protocol_host.c` 的临时副本里把 `bad[2] ^= 0x01u` 改成翻转 CRC 的某个字节，确认 `bad_crc_result` 仍为 `DROP`；再思考为什么不应只检查 Header。
4. 把 `retry_sim(2u, ...)` 的 `drop_count` 改成 3，观察 `retry_attempts=3` 但 `retry_result=DROP`、`retry_next_msg_id=3`；补出 Policy 应如何触发恢复。
5. 用 `arm-none-eabi-gcc -mcpu=cortex-m3 -mthumb -O2 -std=c11 -ffreestanding -nostdlib -Wall -Wextra -Werror -fno-common -c embedded/pd_charger/code/practice_c_firmware/pd_protocol.c -o /tmp/pd_protocol.o` 编译固件协议文件，确认无警告；再用 `git diff` 确认没有修改仓库源码。
6. 写一个 `_Static_assert` 检查 `sizeof(uint16_t)==2`、`sizeof(uint32_t)==4`，并给 `pd_build_frame` 补一个 `n_objs=0`、`cap=6` 的最小边界测试。

## 本章重点整理

- PD 线上格式是 little-endian 字节流：Header 2B + N×4B Data Object + 4B CRC；数值和字节序要分开看。
- Header 字段位：`ext[15]`, `num_objs[14:12]`, `msg_id[11:9]`, `power_role[8]`, `rev[7:6]`, `data_role[5]`, `msg_type[4:0]`；测试输入得到 `0x1682`。
- 显式移位与逐字节写出可移植；C 位域布局是实现定义，`bitfield_match=1` 只是当前工具链的局部证据。
- CRC-32 使用反射多项式 `0xEDB88320`、初值/终值 `0xFFFFFFFF`；`b"123456789"` 校验向量为 `0xCBF43926`，本章帧 CRC 为 `0xB0960A13`。
- 重试保持 `msg_id`，成功后才 `(id+1)&7`；`drop_count=2` 得到 `retry_attempts=3`、`OK`、下一 ID=4，重试耗尽要进入恢复。
- Python/C 14 项差分全部一致，最终 `RESULT: PASS`；再好的 host 测试也不能替代真实 TCPC/BMC 与板级验证。

## 自我检核

- [ ] 能画出 10 字节 Request 帧，并解释 `82 16`、`45 15 05 40`、`13 0A 96 B0` 各来自哪个值。
- [ ] 能从 `0x1682` 解出 `msg_type=2, rev=2, msg_id=3, num_objs=1`，并说明 `power_role`/`data_role` 位。
- [ ] 能写出 Fixed PDO、PPS APDO、Fixed RDO、PPS RDO 的关键移位公式及量化步进。
- [ ] 能解释为什么 C bitfield struct 不能作为线上报文布局，以及显式移位如何保证可移植。
- [ ] 能说明 CRC 覆盖范围、初值/终值、反射多项式，以及为什么 `frame_crc` 要按小端写入。
- [ ] 能描述 GoodCRC 丢失时 `attempts` 与 `msg_id` 的变化，以及 3 次失败后的恢复边界。
- [ ] 能独立运行 `gcc -std=c11 -O2 -Wall -Wextra -Werror pd_protocol_host.c` 并复现 `RESULT: PASS`。

## 延伸阅读

1. **USB Power Delivery Specification（USB-IF 官方文档库）**：读 Message Header、Data Object/PDO/RDO、MessageID、GoodCRC、Retry Counter 和 Hard Reset 章节。以具体修订版为准核对字段和重试上限，本章向量只覆盖教学子集。
2. **Linux Kernel `include/linux/usb/pd.h` 与 USB Type-C 文档（Linux 内核源码/文档）**：对照 PD Header、PDO/RDO 宏定义和 Type-C 角色模型。注意内核宏是参考实现，读版本差异后再与规范原文核对。
3. **Chromium EC USB PD 源码与文档（Chromium OS EC）**：重点看 `common/crc.c`、PD 协议编解码、GoodCRC 重试与 TCPC 接口。开源固件的分层和错误路径适合与 `practice_c_firmware` 对照。
4. **Arm Cortex-M 技术参考手册/编程指南（Arm 官方文档）**：读数据类型、内存模型、异常与栈章节；理解为什么 C 的位操作、对齐和中断上下文会影响固件可靠性。
5. **Elecia White《Making Embedded Systems》（第 2 版，O'Reilly，2024）**：读数据表示、协议实现、调试与测试章节，把位操作、缓冲区边界和差分测试变成工程习惯。
6. **Jane W. S. Liu《Real-Time Systems》（Prentice Hall，2000）**：读任务/资源与最坏响应章节，为下一章理解 GoodCRC 重试和 RTOS 调度预算做准备。

> 下一章把协议栈放进实时系统：比较 superloop 与 RTOS，分析优先级反转、定长队列、看门狗、sleep/wake 和栈高水位。

→ [Ch 21 RTOS、实时性与低功耗](./21-rtos-lowpower.md)
