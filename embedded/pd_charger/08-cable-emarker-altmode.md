# Ch 08 — 线缆 e-marker、VDM 与 Alt Mode：PD 侧的协商边界

> **目标**：从端口走到线缆插头：理解 SOP/SOP'/SOP''、e-marker 为什么需要 VCONN、5A/EPR 线缆的能力位；掌握 VDM header 的 32 位布局（SVID、structured、version、opos、cmd_type、cmd）与 Discover Identity/SVIDs/Modes/Enter Mode 流程；分清“PD 侧协商”和“mux/DP 状态机”各自属于谁。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5 + pytest 9.2.0），Linux x86_64；本章只跑 Python 协议模型与 VDM 编解码，不需要 gcc、QEMU、示波器或 DP 显示器。输出均为 2026-12-23 本机实跑。

## 为什么需要这个？

很多“充电器协议没问题，但就是充不快/上不了 5A/接显示器没反应”的问题，根因不在 PDO，而在**线缆和 VDM**：

- 充电器声明了 20V/5A，但线缆是普通 3A 线、没有 e-marker，实际只能按 3A 降级；如果固件只看 PDO 就拉 5A，可能烧线或触发保护。
- 240W 需要 48V/5A，线缆不仅要 5A，还要在 e-marker 里声明 EPR/50V 能力；只查 `current=5000mA` 不够。
- e-marker 不在对端 Sink 上，而在**线缆近端插头**，必须用 SOP' 去 Discover Identity，并且要给 VCONN 供电；用 SOP 去问线缆，永远问不到。
- Alt Mode 的 `Enter Mode` 只是 PD 侧“双方同意进入某个模式”；真正把 DP 信号切到 Type-C 引脚的是 mux、DP 控制器和链路训练（guided），两者不能混为一谈。

这一章把“线缆能力”从协议栈里独立出来，再用 VDM header 把发现流程串起来。Ch 07 的 3A 限流实验会在这里找到原因。

## 先建立直觉

### 端口、线缆插头与 SOP/SOP'/SOP''

```text
  Source 端口                      线缆                          Sink 端口
┌────────────┐     CC      ┌──────────────┐   ══════════   ┌──────────────┐      CC     ┌────────────┐
│   Source   │◄───────────►│   Plug A     │                │   Plug B     │◄───────────►│   Sink     │
│   (DFP)    │   SOP 对端   │   e-marker   │                │   e-marker   │  SOP 对端   │   (UFP)    │
└────────────┘             │  SOP'（近端） │                │ SOP''（远端）  │             └────────────┘
                           └──────────────┘                └──────────────┘
```

- **SOP**：端口到端口（Source ↔ Sink），PD 策略消息走这里。
- **SOP'**：端口到线缆近端插头；e-marker 的 Discover Identity 走这里。
- **SOP''**：线缆远端插头（如适用）；主动线缆/远端 e-marker 可能用到，本课模型不模拟。
- e-marker 需要 **VCONN** 供电；普通 passive 线缆没有 e-marker 时，SOP' 无响应是合法状态，不是“线缆坏了”。

### VDM header 的 32 位布局

```text
 31                              16 15 14 13 12 11 10  9  8  7  6  5  4  3  2  1  0
┌──────────────────────────────────┬──┬─────┬─────┬──────┬──────┬──┬──────────────┐
│              SVID                │ST│ ver │ rsv │ opos │ cmdt │s │     cmd      │
│            bits 31:16            │15│14:13│12:11│ 10:8 │ 7:6  │5 │    4:0       │
└──────────────────────────────────┴──┴─────┴─────┴──────┴──────┴──┴──────────────┘
        0xFF01 = DisplayPort          1= SVDM  0   1..7   0=init 0    1..31
```

### 5A / EPR 线缆规则

```text
≤ 3A                   普通 passive 线缆可以没有 e-marker
> 3A（5A）             必须有 e-marker，并声明 5A（Cable VDO bits 6:5）
> 20V（28/36/48V EPR） e-marker 还必须声明 EPR/50V 能力；48V/5A = 240W
active cable           需要 VCONN；可能有 SOP''；e-marker 报告 active
```

### Alt Mode：PD 侧 vs guided

```text
PD 侧（本课可跑）                        guided（需要硬件/仪器/驱动）
├─ Discover Identity（SOP'）             ├─ Type-C mux / 交叉开关配置
├─ Discover SVIDs（SOP）                 ├─ DP link training / DPCD
├─ Discover Modes（SOP）                 ├─ HPD 与显示器状态机
└─ Enter Mode（SOP, opos）               └─ SBU 极性、信号完整性、EMC
```

## 核心概念：VDM header 与发现流程

### vdm_header 的编码

完整脚本在 `embedded/pd_charger/code/08_cable_altmode.py`，关键函数：

```python
def vdm_header(svid: int, *, structured: bool = True, version: int = 0,
               opos: int = 0, cmd_type: int = CMDT_INIT, cmd: int = 0) -> int:
    h = (svid & 0xFFFF) << 16
    if structured:
        h |= 1 << 15
    h |= (version & 0x3) << 13
    h |= (opos & 0x7) << 8
    h |= (cmd_type & 0x3) << 6
    h |= cmd & 0x1F
    return h
```

字段与掩码：

| 字段 | bits | 宽度 | 说明 |
|---|---|---|---|
| SVID | 31:16 | 16 | 标准/厂商 ID：`0xFF01` DisplayPort、`0x8087` Thunderbolt |
| structured | 15 | 1 | 1 = Structured VDM（SVDM），0 = Unstructured |
| version | 14:13 | 2 | SVDM 版本字段；脚本默认 0，真实值按 spec/设备 |
| reserved | 12:11 | 2 | 保留，置 0 |
| opos | 10:8 | 3 | Object Position；Enter/Exit Mode 用 1..7 选择模式 |
| cmd_type | 7:6 | 2 | 0=Init，1=ACK，2=NAK，3=BUSY |
| reserved | 5 | 1 | SVDM 保留置 0；UVDM 里是 command type |
| cmd | 4:0 | 5 | 命令号：1 Identity、2 SVIDs、3 Modes、4 Enter Mode |

### 命令与脚本流程

| 步骤 | SOP | cmd | 脚本 header | 目的 |
|---|---|---|---|---|
| 1 | SOP' | 1 `Discover Identity` | `0x00008001` | 读线缆插头 e-marker（VID/PID/电流/EPR/active） |
| 2 | SOP | 2 `Discover SVIDs` | `0xFF018002` | 读端口支持的 SVID：`0xFF01`(DP)、`0x8087`(TBT) |
| 3 | SOP | 3 `Discover Modes` | `0xFF018003` | 读 DP 支持的模式列表（供 opos 选择） |
| 4 | SOP | 4 `Enter Mode` | `0xFF018104` | 进入 `opos=1` 的 DP Alt Mode |

脚本只画了**发起方（initiator，cmd_type=0）**的 header；真实交互还需要对端 ACK/NAK/BUSY 响应。把 `cmd_type` 改为 `CMDT_RSP_ACK=1` 会得到 `0xFF018042`（Discover SVIDs ACK）与 `0xFF018144`（Enter Mode ACK），见“进一步用法”。

### e-marker 发现

脚本用 `CableIdentity` 表示线缆能力，`discover_identity()` 模拟 SOP' 查询：

```python
@dataclass
class CableIdentity:
    vid: int
    pid: int
    current_ma: int
    epr_capable: bool
    active: bool = False

def discover_identity(sop: str, cable: CableIdentity | None) -> dict:
    if cable is None:
        return {"sop": sop, "ok": False, "error": "no response (no e-marker)"}
    return {"sop": sop, "ok": True, "identity": cable.describe(),
            "current_ma": cable.current_ma, "epr": cable.epr_capable}
```

四类线缆在 `main()` 中构造：`passive`（None）、`5A`、`epr`、`active`。注意脚本里的 `VID=0x0000/0x1234`、`PID=0x0001/0x0002/0x5678` 是**教学占位值**，不是真实 USB-IF 分配；真实 Cable VDO 字段更多，见本章“底层机制”。

## 运行脚本

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/08_cable_altmode.py
```

实测输出：

```text
== VDM header 编解码 ==
Discover_SVIDs header = 0xFF018002 -> {'svid': '0xFF01', 'structured': True, 'version': 0, 'opos': 0, 'cmd_type': 0, 'cmd': 2}
Enter_Mode header     = 0xFF018104 -> {'svid': '0xFF01', 'structured': True, 'version': 0, 'opos': 1, 'cmd_type': 0, 'cmd': 4}

== e-marker 发现（SOP'） ==
passive  -> {'sop': "SOP'", 'ok': False, 'error': 'no response (no e-marker)'}
5A       -> {'sop': "SOP'", 'ok': True, 'identity': 'VID=0x0000 PID=0x0001 current=5000mA epr=False active=False', 'current_ma': 5000, 'epr': False}
epr      -> {'sop': "SOP'", 'ok': True, 'identity': 'VID=0x0000 PID=0x0002 current=5000mA epr=True active=False', 'current_ma': 5000, 'epr': True}
active   -> {'sop': "SOP'", 'ok': True, 'identity': 'VID=0x1234 PID=0x5678 current=5000mA epr=True active=True', 'current_ma': 5000, 'epr': True}

== Alt Mode 流程（示意） ==
SOP'  cmd=1 hdr=0x00008001 -> Cable identity
SOP   cmd=2 hdr=0xFF018002 -> SVIDs: 0xFF01 (DP), 0x8087 (TBT)
SOP   cmd=3 hdr=0xFF018003 -> DP modes available
SOP   cmd=4 hdr=0xFF018104 -> Enter DP Alt Mode (opos=1)
注意：真实 Alt Mode 还需 USB-C 线缆/端口支持、mux 配置与 DP 状态机；本章只讲 PD 侧协商。
EPR cable check: 48V/5A 需要 e_marker=True 且 epr_capable=True
```

### 解读 0xFF018002 与 0xFF018104

- `0xFF018002`：`SVID=0xFF01 << 16 = 0xFF010000`；`structured` bit15 → `0x00008000`；`version=0`、`opos=0`、`cmd_type=0`；`cmd=2` → `0xFF018002`。语义是“向 DisplayPort SVID 发 `Discover SVIDs`”。
- `0xFF018104`：`0xFF010000 + 0x8000 + (opos=1 << 8 = 0x100) + cmd=4 = 0xFF018104`。语义是“进入 DisplayPort 的 `opos=1` 模式”。
- `0x00008001`：`SVID=0x0000`（Discover Identity 用 0）、`structured=1`、`cmd=1` → `0x00008001`。
- `0xFF018003`：同 SVID 与 structured，`cmd=3`（Discover Modes），`opos=0`。

### 解读四类线缆

| 线缆 | 脚本输入 | e-marker 响应 | 关键能力 | 适用场景 |
|---|---|---|---|---|
| `passive` | `None` | 无响应 | 无 e-marker，按 3A/20V 基线 | 普通 3A 线 |
| `5A` | `CableIdentity(0,1,5000,False)` | `ok=True` | 5A，非 EPR | 20V/5A（100W） |
| `epr` | `CableIdentity(0,2,5000,True)` | `ok=True` | 5A + EPR | 28/36/48V EPR（最高 240W） |
| `active` | `CableIdentity(0x1234,0x5678,5000,True,True)` | `ok=True` | 5A + EPR + active | 长线/高速主动线缆 |

注意 `passive` 不是“查询失败就报错”：无 e-marker 是合法状态，主机必须按 3A/无 EPR 降级，而不是拒绝充电。

## 底层机制：位域、SOP 与线缆能力

### 对照 Linux `include/linux/usb/pd_vdo.h`

Linux 的 VDM header 注释与宏（`include/linux/usb/pd_vdo.h`，节选）：

```c
/* VDM header
 * <31:16> :: SVID
 * <15>    :: VDM type (1b == structured, 0b == unstructured)
 * <14:13> :: Structured VDM version
 * <12:11> :: reserved
 * <10:8>  :: object position (1-7 valid ... used for enter/exit mode only)
 * <7:6>   :: command type (SVDM only?)
 * <5>     :: reserved (SVDM), command type (UVDM)
 * <4:0>   :: command
 */
#define VDO_SVDM_TYPE      (1 << 15)
#define VDO_SVDM_VERS(x)   ((x) << 13)
#define VDO_OPOS(x)        ((x) << 8)
#define VDO_CMDT(x)        ((x) << 6)
#define CMDT_INIT          0
#define CMDT_RSP_ACK       1
#define CMDT_RSP_NAK       2
#define CMDT_RSP_BUSY      3
#define CMD_DISCOVER_IDENT 1
#define CMD_DISCOVER_SVID  2
#define CMD_DISCOVER_MODES 3
#define CMD_ENTER_MODE     4
```

对应关系：

| 字段 | 本课 `vdm_header` | Linux `pd_vdo.h` | 访问器 |
|---|---|---|---|
| SVID | `(svid & 0xFFFF) << 16` | `<31:16> SVID` | `PD_VDO_VID(vdo)` |
| structured | `1 << 15` | `VDO_SVDM_TYPE` | `PD_VDO_SVDM(vdo)` |
| version | `(version & 0x3) << 13` | `VDO_SVDM_VERS(x)` | `PD_VDO_SVDM_VER(vdo)` |
| opos | `(opos & 0x7) << 8` | `VDO_OPOS(x)` | `PD_VDO_OPOS(vdo)` |
| cmd_type | `(cmd_type & 0x3) << 6` | `VDO_CMDT(x)` | `PD_VDO_CMDT(vdo)` |
| cmd | `cmd & 0x1F` | `<4:0> command` | `PD_VDO_CMD(vdo)` |

`PD_VDO_CMD` 与 `PD_VDO_CMDT` 的掩码也说明了为什么 `opos=8`、`cmd=32` 会被截断：3 位/5 位的字段放不下更宽的值，编码器用 `& 0x7`/`& 0x1F` 静默截断，调用方必须自己保证语义合法（例如 Enter Mode 的 opos 只能是 1..7）。

### Cable VDO 的关键能力位

Linux `pd_vdo.h` 的 Cable VDO 字段（节选）：

| 能力 | Linux 宏/字段 | 本课模型字段 |
|---|---|---|
| Vbus 电流 | `CABLE_CURR_3A=1`、`CABLE_CURR_5A=2`（bits 6:5） | `current_ma` |
| 最大 Vbus | `CABLE_MAX_VBUS_20V=0` … `CABLE_MAX_VBUS_50V=3`（bits 10:9） | `epr_capable`（简化） |
| 线端类型 | bits 12:11：`PCABLE_VCONN_NOT_REQ=0`、`PCABLE_VCONN_REQ=1`、`ACABLE_ONE_END=2`、`ACABLE_BOTH_END=3` | `active`（简化） |
| SOP'' 控制器 | bit 3：`SOP'' controller present` | 未建模 |
| 主动线缆 VDO2 | 温度、retimer/redriver、USB4 等 | 未建模 |

所以“脚本里的 `CableIdentity`”只是把最关键的 3 个能力抽出来做教学；bit-exact 的 Cable VDO 解析请对照 USB PD spec 的 Cable VDO 表（Table 6.30+）和 `pd_vdo.h` 的 `VDO_CABLE`/`VDO_ACABLE1`/`VDO_ACABLE2` 宏。

### SOP / SOP' / SOP'' 的分工

| 标签 | 对端 | 典型消息 | 本课 |
|---|---|---|---|
| SOP | 端口对端（Source/Sink） | `Source_Capabilities`、`Request`、VDM Discover SVIDs/Modes/Enter Mode | 模拟 |
| SOP' | 线缆近端插头 | Discover Identity（e-marker） | 模拟 |
| SOP'' | 线缆远端插头 | 远端 e-marker/主动线缆管理 | 未模拟（guided/进阶） |

e-marker 需要 VCONN 供电；Ch 03 的 VCONN 预算实测显示：`passive e_marked=False` 不需要 VCONN；`e_marked=True` 或 `active` 需要 `5V/100mA`（`embedded/pd_charger/code/03_type_c_cc.py`）。active 线缆还可能同时需要两端 VCONN。

### 5A/EPR 线缆规则与 `Cable.limit`

`embedded/pd_charger/code/practice_a_pd_sim.py` 的 `Cable` 类把线缆能力从协议栈独立出来：

```python
def limit(self, voltage_mv: int, current_ma: int) -> tuple[int, int, bool]:
    limited = False
    v = voltage_mv
    i = current_ma
    if i > 3000 and not (self.e_marked and self.rated_current_ma >= i):
        i = min(i, 3000)
        limited = True
    if i > self.rated_current_ma:
        i = self.rated_current_ma
        limited = True
    if v > 20000 and not (self.e_marked and self.epr_capable):
        v = 20000
        limited = True
    return v, i, limited
```

运行两个场景：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario epr_48v_cable_check
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario cable_3a_limit
```

```text
SCENARIO epr_48v_cable_check    {'good_cable': (48000, 5000, False), 'bad_cable': (20000, 3000, True), 'good_ok': True, 'bad_limited': True}
SCENARIO cable_3a_limit         {'ok': True, 'contract': 'fixed pdo#4 20000mV/3000mA', 'voltage_mv': 20000, 'current_ma': 3000, 'final_state': 'SRC_READY', 'tx': 4, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0, 'cable': (20000, 3000), 'cable_limited': True}
```

读法：

- `good_cable`（e_marked + 5A + EPR）得到 `(48000, 5000, False)`，没有被限流；`bad_cable`（passive 3A）被压到 `(20000, 3000, True)`。
- `cable_3a_limit` 中协议请求 5A，但 3A 线缆把合同压到 `20000mV/3000mA`；`cable_limited=True`。这就是“PDO 写了 5A、但线缆不允许”的真实后果。
- 规则顺序：先看电流是否 >3A 且无 e-marker（压到 3A），再看是否超过线缆额定电流，最后看电压是否 >20V 且无 EPR 能力（压回 20V）。

## 进一步用法：正常路径与失败边界

### 正常：ACK header 与 Enter Mode

真实 VDM 交互不只发 initiator header，还要收 ACK（`cmd_type=1`）。用脚本同款 `vdm_header` 计算：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python - <<'PY'
import sys; sys.path.insert(0, "embedded/pd_charger/code")
import importlib
m = importlib.import_module("08_cable_altmode")
for name, kw in [
    ("Discover_SVIDs_ACK", dict(svid=0xFF01, cmd=2, cmd_type=1)),
    ("Enter_Mode_ACK", dict(svid=0xFF01, cmd=4, opos=1, cmd_type=1)),
    ("Discover_Identity", dict(svid=0x0000, cmd=1)),
]:
    h = m.vdm_header(**kw)
    print(name, f"0x{h:08X}", m.parse_vdm_header(h))
PY
```

```text
Discover_SVIDs_ACK 0xFF018042 {'svid': '0xFF01', 'structured': True, 'version': 0, 'opos': 0, 'cmd_type': 1, 'cmd': 2}
Enter_Mode_ACK 0xFF018144 {'svid': '0xFF01', 'structured': True, 'version': 0, 'opos': 1, 'cmd_type': 1, 'cmd': 4}
Discover_Identity 0x00008001 {'svid': '0x0000', 'structured': True, 'version': 0, 'opos': 0, 'cmd_type': 0, 'cmd': 1}
```

`0xFF018042` 与 `0xFF018144` 分别是在 `0xFF018002`、`0xFF018104` 上把 `cmd_type` 从 0 改成 1；`cmd`/`opos`/`SVID` 保持不变。真实固件要按 ACK/NAK/BUSY 分别处理：ACK 继续、NAK 表示不支持、BUSY 稍后重试。

### 失败/边界：线缆能力不足、opos 语义、VCONN

1. **无 e-marker**：`passive` 输出 `ok: False, error: no response (no e-marker)`；Host 应降级到 3A/20V，而不是把“无响应”当成协议故障。
2. **5A 线缆但没有 EPR**：`epr_48v_cable_check` 的 `bad_cable` 被压到 `(20000, 3000, True)`；即使 PDO 声明 48V/5A，也必须按线缆能力降级或拒绝 EPR。
3. **opos 只能是 1..7**：脚本的 `vdm_header` 用 `opos & 0x7` 静默截断。实测 `opos=0` 与 `opos=8` 都编码成 `opos=0`：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python - <<'PY'
import sys; sys.path.insert(0, "embedded/pd_charger/code")
import importlib
m = importlib.import_module("08_cable_altmode")
for label, kw in [
    ("Enter_Mode opos=0", dict(svid=0xFF01, cmd=4, opos=0)),
    ("Enter_Mode opos=8", dict(svid=0xFF01, cmd=4, opos=8)),
    ("cmd=32", dict(svid=0xFF01, cmd=32)),
]:
    h = m.vdm_header(**kw)
    print(label, f"0x{h:08X}", m.parse_vdm_header(h))
PY
```

```text
Enter_Mode opos=0 0xFF018004 {'svid': '0xFF01', 'structured': True, 'version': 0, 'opos': 0, 'cmd_type': 0, 'cmd': 4}
Enter_Mode opos=8 0xFF018004 {'svid': '0xFF01', 'structured': True, 'version': 0, 'opos': 0, 'cmd_type': 0, 'cmd': 4}
cmd=32 0xFF018000 {'svid': '0xFF01', 'structured': True, 'version': 0, 'opos': 0, 'cmd_type': 0, 'cmd': 0}
```

   编码器不校验语义，固件必须在调用前检查 `1 <= opos <= 7` 和 `cmd <= 31`。
4. **主动线缆没有 VCONN**：active 线缆需要 VCONN 才能工作/访问 e-marker；Ch 03 的 VCONN 预算是 5V/100mA，固件要在供电预算里留出。
5. **Alt Mode 成功 ≠ 出图**：Enter Mode ACK 只表示 PD 侧同意；mux 切换、DP link training、HPD 都属于 guided 范围。

## 对比取舍表

### 四类线缆

| 线缆 | e-marker | 电流 | EPR | VCONN | 典型用途 | 本课输出 |
|---|---|---|---|---|---|---|
| passive | 无 | ≤3A | 否 | 不需要 | 普通充电/数据 | `ok=False, no response` |
| 5A | 有 | 5A | 否 | 需要 | 20V/5A（100W） | `current=5000, epr=False` |
| EPR | 有 | 5A | 是 | 需要 | 28/36/48V（最高 240W） | `current=5000, epr=True` |
| active | 有 | 5A | 可支持 | 需要（可能两端） | 长线/高速/主动信号 | `active=True` |

### PD 侧 vs guided 的职责边界

| 能力 | 归属 | 本课状态 | 说明 |
|---|---|---|---|
| Discover Identity / SVIDs / Modes / Enter Mode | PD 策略引擎 + 线缆 e-marker | 脚本实测 | VDM 消息在 PD 层协商 |
| e-marker 读取（SOP'） | PD 物理/协议层 + VCONN | 脚本实测 | 无 e-marker 则按 3A 降级 |
| Type-C mux / 交叉开关 | EC/SoC/硬件驱动 | guided | 需要板级与驱动配合 |
| DP link training / DPCD / HPD | GPU/DP 控制器 + 驱动 | guided | 与显示器、线缆信号完整性有关 |
| 眼图/EMC/认证 | 硬件/仪器 | guided | 需要示波器、协议分析仪、认证实验室 |

## 踩雷集锦

1. **只看 PDO 5A，不看 e-marker**：5A 不是 PDO 说了算；线缆没有 e-marker 或只支持 3A 时必须降级。`cable_3a_limit` 实测把 5A 压到 3A。
2. **用 SOP 去问 e-marker**：e-marker 在线缆近端插头，必须用 SOP'；SOP 问的是对端端口。普通 passive 线缆无响应当作正常，不要报错。
3. **把 Enter Mode ACK 当成“显示器已经点亮”**：PD 只完成模式协商；mux、DP link training、HPD、SBU 极性都是 guided。
4. **EPR 只查电流不查 EPR/50V 能力**：48V/5A 需要 e-marker 同时声明 5A 与 EPR/50V；只看到 `5000mA` 就进 EPR 会超出线缆耐压。
5. **VDM 字段宽度/位置错**：SVID 在 31:16、structured 在 15、opos 是 3 位、cmd 是 5 位、version 是 2 位；bit5 在 SVDM 里保留为 0。用 `opos=8` 会被截成 0，消息语义就变了。
6. **忘记 VCONN 预算**：e-marker/active cable 需要 VCONN（Ch 03 模型 5V/100mA）；供电预算漏掉会导致 e-marker 读不到。
7. **把教学 VID/PID 当真实厂商 ID**：脚本里的 `0x0000/0x0001/0x1234/0x5678` 是占位值；真实产品要使用 USB-IF 分配的 VID/PID。

## 进阶

- **读 `pd_vdo.h` 的完整 Cable VDO**：`VDO_CABLE` / `VDO_ACABLE1` / `VDO_ACABLE2`、`VDO_TYPEC_CABLE_TYPE`、`VDO_TYPEC_CABLE_SPEED`；把 bits 6:5（3A/5A）、10:9（20/30/40/50V）、12:11（passive/active/VCONN）、bit3（SOP''）逐位对照脚本的简化模型。
- **SVDM vs UVDM**：bit15=0 是 Unstructured VDM，bit15=1 是 Structured VDM；本课只讲 SVDM（Discover/Enter Mode）。UVDM 的 command 区域语义不同，读 spec 时注意区分。
- **Alt Mode 后续**：Enter Mode 之后还有 `Exit Mode`、`Attention`、DP 状态更新、Mux 选择、DPCD 配置；读 VESA DisplayPort Alt Mode 规范与 Linux `typec_altmode` 框架。
- **主动线缆与 SOP''**：主动线缆可能带远端 e-marker、需要两端 VCONN，并受温度/retimer/redriver 约束；这些在 `pd_vdo.h` 的 Active Cable VDO2 里有字段。

## 动手练习

1. 运行 `08_cable_altmode.py`，不看代码，手算 `0xFF018002` 与 `0xFF018104` 的每个字段，再用 `parse_vdm_header` 验证。
2. 用 `vdm_header(svid=0xFF01, cmd=3)` 构造 Discover Modes，用 `vdm_header(svid=0xFF01, cmd=4, opos=2)` 构造 Enter Mode opos=2，并解释两个 header 的差异。
3. 把 `CableIdentity(0, 1, 5000, False)` 传入 `Cable.limit(48000, 5000)`，解释为什么返回 `(20000, 3000, True)`；再把 `epr_capable` 改成 `True`，对比结果。
4. 把 `discover_identity("SOP'", None)` 改成 `discover_identity("SOP", None)`，观察返回的 `sop` 字段；说明为什么固件调用时必须区分 SOP/SOP'/SOP''。

## 重点整理

- SOP 是端口对端，SOP' 是线缆近端插头（e-marker），SOP'' 是远端（如适用）；e-marker 需要 VCONN。
- VDM header：SVID bits31:16、structured bit15、version bits14:13、opos bits10:8、cmd_type bits7:6、cmd bits4:0；对照 Linux `pd_vdo.h` 的 `VDO_SVDM_TYPE`/`VDO_OPOS`/`VDO_CMDT` 与 `PD_VDO_*` 访问器。
- Discover Identity（SOP'）→ Discover SVIDs（SOP）→ Discover Modes（SOP）→ Enter Mode（SOP，opos=1..7）；脚本 header 是 `0x00008001`、`0xFF018002`、`0xFF018003`、`0xFF018104`，ACK 是 `0xFF018042`、`0xFF018144`。
- 四类线缆：passive（无 e-marker，3A 基线）、5A（5000mA，非 EPR）、EPR（5000mA + EPR）、active（+ active，需要 VCONN，可能带远端 e-marker）。
- ≤3A 可不带 e-marker；>3A 必须 5A e-marker；>20V 必须 EPR/50V 能力；48V/5A = 240W。
- Alt Mode 的 PD 侧协商（VDM）与 mux/DP 状态机（guided）是两层；PD 协商成功不等于出图。

## 自我检核

- [ ] 能区分 SOP、SOP'、SOP''，并说出 e-marker 在哪一端
- [ ] 能手算 `0xFF018002`、`0xFF018104`、`0x00008001` 的每个字段
- [ ] 能说出 Discover Identity/SVIDs/Modes/Enter Mode 的顺序与每条 header
- [ ] 能解释 5A/EPR 线缆的 e-marker 要求，以及 `Cable.limit` 的限流顺序
- [ ] 能说明 Alt Mode 中哪些属于 PD 侧、哪些属于 guided（mux/DP/信号）
- [ ] 能运行 `08_cable_altmode.py` 并解释 passive/5A/epr/active 四类输出

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Structured VDM 章节的 Discover Identity/SVIDs/Modes/Enter Mode、Cable VDO/Active Cable VDO 表（Table 6.30+）与 SOP'/SOP'' 规则。
  - **学什么**：VDM header 位域、e-marker 能力位、5A/EPR 线缆的规范要求、ACK/NAK/BUSY 语义。
  - **关联**：本章的 `vdm_header`/`parse_vdm_header` 与 `CableIdentity` 是它的可运行简化模型。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF
  - **读哪里**：Cable e-marker、VCONN、3A/5A、EPR 与主动线缆相关章节。
  - **学什么**：为什么 >3A 需要电子标记、主动线缆为什么需要 VCONN、线缆耐压/电流与插头结构。
  - **关联**：对应 Ch 03 的 Rp/Rd/VCONN 预算与本章的 `Cable.limit` 规则。
- **[Linux `include/linux/usb/pd_vdo.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd_vdo.h)** — Linux 内核
  - **读哪里**：VDM header 注释与 `VDO_*`/`PD_VDO_*` 宏、`VDO_CABLE`/`VDO_ACABLE1`/`VDO_ACABLE2`、Cable VDO 字段定义。
  - **学什么**：如何用 C 宏表达 VDM header 与线缆能力位；bit-exact 解析的写法。
  - **关联**：本章的位域表与 Linux 宏逐条对应，适合作为“从教学模型到内核实现”的桥梁。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：PD 消息/VDM 命令常量、SOP 类型、策略引擎与 Alt Mode 相关定义。
  - **学什么**：开源充电器固件如何组织 SOP'/VDM 发现与 Alt Mode 流程。
  - **关联**：可结合 Ch 07 的状态机，理解真实固件里的 VDM 超时与重试。
- **[VESA DisplayPort Over USB-C](https://www.displayport.org/displayport-over-usb-c/)** — VESA / DisplayPort
  - **读哪里**：DisplayPort Alt Mode 的引脚分配、模式与 USB-C 协作概述。
  - **学什么**：PD 侧 Enter Mode 之后，DP 链路/mux 还需要哪些步骤；划清 PD 与 guided 的边界。
  - **关联**：本章最后的“Alt Mode 是 PD 侧协商，mux/DP 状态机属 guided”在这里有官方背景。

> 下一章离开 PD 主线，进入传统快充：BC1.2、QC2/QC3、AFC/SCP/UFCS 的 D+/D- 握手，以及 PD 失败时如何回退而不破坏 USB 数据与其它协议。

→ [Ch 09 传统快充与兼容回退](./09-legacy-fast-charge.md)
