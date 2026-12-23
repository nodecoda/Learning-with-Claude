# Ch 06 — PDO / RDO 与功率规则：Fixed、PPS、EPR AVS、SPR AVS

> **目标**：把 32 位 PDO/RDO 的每个字段拆到 bit 级；能手算并解释 Fixed、PPS、EPR AVS、SPR AVS 的编码与解码；理解 `Source_Capabilities` 的功率规则为什么不能随便填；能用脚本复现 65W/240W 表、RDO 编码和非法步进拒绝。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5 + pytest 9.2.0），Linux x86_64；本章只跑 Python 协议模型，不需要 gcc、QEMU 或实物仪器。下面的输出都是 2026-12-23 在本机实跑得到。

## 为什么需要这个？

`Source_Capabilities` 里的每个 32 位数据对象（PDO）都是充电器对 Sink 的**正式报价**；`Request` 里的 RDO 是 Sink 的**选择**。报价和选择都只有 32 位，但每一位都参与硬件行为：

- Fixed PDO 的电压字段是 10 位、50 mV 步进；写错 1 LSB，5V 档就变成 5.05V，20V 档就变成 20.05V。
- PPS APDO 的最大/最小电压是 100 mV 步进，但 PPS RDO 的输出电压是 20 mV 步进；把两套步进混用，调压就会偏 80 mV。
- EPR AVS 的最大电压是 9 位（bits 25:17），能编码到 48V；如果误按 PPS 的 8 位去解，48V 会被截成 16V 或更小。
- 5V 固定档超过 3A、没有 e-marker 却声明 5A、SPR 里塞 28V 固定档，都可能被主机/线缆/认证直接拒绝。
- 同样是 RDO，Fixed、PPS、AVS 的电压/电流字段位置和步进完全不同；固件里用错解码函数，协议 trace 看起来“有 Request”，实际功率完全不对。

这一章先把“菜单”和“点菜”的关系建立起来，再逐个拆位域，最后用脚本跑通正常与失败路径。后续 Ch 07 的策略引擎会直接调用这里的编码/解码函数，所以本章的位域必须记准。

## 先建立直觉

### PDO 是货源菜单，RDO 是点菜

```text
Source（充电器）                                  Sink（笔记本/手机）
   │                                                  │
   │  Source_Capabilities: [PDO#1, PDO#2, ..., PDO#7] │
   ├─────────────────────────────────────────────────►│
   │                                                  │ 从菜单里选一个 PDO
   │                                                  │ 生成 RDO（索引 + 电压/电流）
   │  ◄───────────────────────────────────────────────┤ Request(RDO)
   │                                                  │
   │  校验：索引存在？电压在范围？电流不超 PDO？       │
   ├─────────────────────────────────────────────────►│ Accept / Reject
   │                                                  │
```

菜单最多 7 项（RDO 的 index 只有 3 位，1..7）。PDO 描述“我能给什么”，RDO 描述“我要哪一个、要多少”。二者不是同一种 32 位格式，也不是同一套步进。

### 65W 适配器的 PDO 阶梯

```text
PDO#1  5V/3A      15W  ──► 必须第一个（vSafe5V），否则校验失败
PDO#2  9V/3A      27W
PDO#3 15V/3A      45W
PDO#4 20V/3.25A   65W  ──► 笔记本常用固定档
PDO#5 PPS 3.3–21V/3A 63W ──► 手机/平板细调压
```

### Fixed PDO 的 32 位布局

```text
 bit: 31 30 | 29 | 28 | 27 | 26 | 25 | 24 | 23 22 | 21 20 | 19 ........ 10 | 9 ........ 0
      ┌─────┬────┬────┬────┬────┬────┬────┬───────┬───────┬───────────────┬──────────────┐
      │ 00  │DR  │Susp│Ext │USB │DSwp│Unch│  rsv  │ Peak  │  V / 50mV     │  I / 10mA    │
      │type │    │    │    │comm│    │    │       │       │  (10 bit)     │  (10 bit)    │
      └─────┴────┴────┴────┴────┴────┴────┴───────┴───────┴───────────────┴──────────────┘
             bit29=1 时 0x2601912C 的高字节是 0x26：0x20(DR)+0x04(USB comm)+0x02(Data swap)
```

### APDO 的三种子类型

```text
APDO = type bits[31:30] = 11，再用 apdo bits[29:28] 区分子类型

PPS     (apdo=00):  [31:30]=11 [29:28]=00 [27:25]rsv [24:17]maxV/100mV [16]rsv [15:8]minV/100mV [7]rsv [6:0]maxI/50mA
EPR AVS (apdo=01):  [31:30]=11 [29:28]=01 [27:26]peak [25:17]maxV/100mV [16]rsv [15:8]minV/100mV [7:0]PDP(W)
SPR AVS (apdo=10):  [31:30]=11 [29:28]=10 [27:26]peak [25:20]rsv [19:10]I9-15V/10mA [9:0]I15-20V/10mA
```

记住三个“宽度陷阱”：PPS 的 maxV 是 8 位；EPR AVS 的 maxV 是 **9 位**；SPR AVS 的电流是两段各 10 位。位宽不同，掩码就不同。

## 核心概念：四种 PDO 与三种 RDO

### Fixed PDO

Fixed PDO 的字段（对照 `embedded/pd_charger/code/pd_core.py` 的 `FixedPDO` 和 Linux `include/linux/usb/pd.h`）：

| bits | 字段 | 含义 | 步进/说明 |
|---|---|---|---|
| 31:30 | type | PDO 类型 | `00` = Fixed |
| 29 | dual_role | 支持 Power Role Swap | 1 bit |
| 28 | suspend | Source: 支持 USB Suspend；Sink: 需要 >vSafe5V | 1 bit |
| 27 | ext_power | 外部供电 | 1 bit |
| 26 | usb_comm | 支持 USB 通信 | 1 bit |
| 25 | data_swap | 支持 Data Role Swap | 1 bit |
| 24 | unchunked_ext | 支持 Unchunked Extended Message | 1 bit |
| 23:22 | reserved | 保留 | 0 |
| 21:20 | peak_current | 峰值电流档 | 2 bit |
| 19:10 | voltage | 电压 | ×50 mV，10 bit |
| 9:0 | max_current | 最大电流 | ×10 mA，10 bit |

关键编码代码（完整文件：`embedded/pd_charger/code/pd_core.py`，`FixedPDO.encode`）：

```python
def encode(self) -> int:
    if self.voltage_mv % 50 or self.max_current_ma % 10:
        raise ValueError("fixed PDO voltage step=50mV, current step=10mA")
    pdo = (0 << 30)                      # type = Fixed
    pdo |= (self.voltage_mv // 50 & 0x3FF) << 10
    pdo |= (self.max_current_ma // 10 & 0x3FF) << 0
    if self.dual_role:  pdo |= 1 << 29
    if self.suspend:    pdo |= 1 << 28
    if self.ext_power:  pdo |= 1 << 27
    if self.usb_comm:   pdo |= 1 << 26
    if self.data_swap:  pdo |= 1 << 25
    if self.unchunked_ext: pdo |= 1 << 24
    pdo |= (self.peak_current & 0x3) << 20
    return pdo
```

### PPS APDO

PPS（Programmable Power Supply）用于 20 mV 细调压和 50 mA 细调流，常见于手机快充。字段：

| bits | 字段 | 步进 |
|---|---|---|
| 31:30 | type | `11` = APDO |
| 29:28 | apdo | `00` = PPS |
| 24:17 | max_voltage | ×100 mV（8 bit） |
| 15:8 | min_voltage | ×100 mV（8 bit） |
| 6:0 | max_current | ×50 mA（7 bit） |

其它位（27:25、16、7）保留。关键编码行（`PPSAPDO.encode`）：

```python
pdo = (3 << 30) | (0 << 28)                    # APDO, PPS
pdo |= ((self.max_voltage_mv // 100) & 0xFF) << 17
pdo |= ((self.min_voltage_mv // 100) & 0xFF) << 8
pdo |= ((self.max_current_ma // 50) & 0x7F) << 0
```

### EPR AVS APDO

EPR AVS（Extended Power Range Adjustable Voltage Supply）用于 28V/36V/48V 的 EPR 档，PD 3.1 引入。字段：

| bits | 字段 | 步进/说明 |
|---|---|---|
| 31:30 | type | `11` = APDO |
| 29:28 | apdo | `01` = EPR AVS |
| 27:26 | peak_current | 2 bit |
| 25:17 | max_voltage | ×100 mV（**9 bit**，可到 48V） |
| 15:8 | min_voltage | ×100 mV（8 bit） |
| 7:0 | PDP | 1W 步进，功率包络 |

关键编码行（`EPRAVSAPDO.encode`）：

```python
pdo = (3 << 30) | (1 << 28)                    # APDO, EPR AVS
pdo |= (self.peak_current & 0x3) << 26
pdo |= ((self.max_voltage_mv // 100) & 0x1FF) << 17   # 9 bit!
pdo |= ((self.min_voltage_mv // 100) & 0xFF) << 8
pdo |= self.pdp_w & 0xFF
```

注意：AVS 的 `max_voltage_mv` 与 `min_voltage_mv` 只允许 100 mV 步进；PDP 是功率包络，不是恒流值。

### SPR AVS APDO

SPR AVS（Standard Power Range Adjustable Voltage Supply）覆盖 9–20V，按 9–15V 与 15–20V 两段给电流。字段：

| bits | 字段 | 步进 |
|---|---|---|
| 31:30 | type | `11` = APDO |
| 29:28 | apdo | `10` = SPR AVS |
| 27:26 | peak_current | 2 bit |
| 19:10 | 9–15V max current | ×10 mA（10 bit） |
| 9:0 | 15–20V max current | ×10 mA（10 bit） |

关键编码行（`SPR_AVSAPDO.encode`）：

```python
pdo = (3 << 30) | (2 << 28)                    # APDO, SPR AVS
pdo |= (self.peak_current & 0x3) << 26
pdo |= ((self.max_current_9_15_ma // 10) & 0x3FF) << 10
pdo |= ((self.max_current_15_20_ma // 10) & 0x3FF) << 0
```

### RDO：Fixed / PPS / AVS 三套格式

RDO 不是 PDO 的镜像。字段位置和步进都不同：

| 类型 | 索引 | 电压 | 电流 | 其它 |
|---|---|---|---|---|
| Fixed RDO | bits 30:28（1..7） | 无（由 Fixed PDO 决定） | op bits 19:10 ×10mA；max bits 9:0 ×10mA | give_back bit27、cap_mismatch bit26、usb_comm bit25、no_suspend bit24 |
| PPS RDO | bits 30:28（1..7） | bits 19:9 ×20mV（11 bit） | bits 6:0 ×50mA（7 bit） | 同上 4 个 flag |
| AVS RDO | bits 30:28（1..7） | bits 20:9 ×25mV（12 bit） | bits 6:0 ×50mA（7 bit） | cap_mismatch bit26 |

对应 Linux `include/linux/usb/pd.h` 的宏是：`RDO_FIXED_OP_CURR_SHIFT=10`、`RDO_FIXED_MAX_CURR_SHIFT=0`；`RDO_PROG_VOLT_SHIFT=9`、`RDO_PROG_VOLT_MASK=0x7ff`、`RDO_PROG_VOLT_MV_STEP=20`；`RDO_SPR_AVS_VOLT=GENMASK(20,9)`、`RDO_SPR_AVS_OUT_VOLT_MV_STEP=25`。本课 `pd_core.py` 与这些宏一致。

## 运行脚本：65W / 240W / RDO / 非法步进

完整脚本在 `embedded/pd_charger/code/06_pdo_rdo.py`，从仓库根目录运行：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/06_pdo_rdo.py
```

实测输出：

```text
== 65W 适配器 PDO 表 ==
PDO #1: 0x2601912C  Fixed 5000mV/3000mA (15.0W)
PDO #2: 0x0002D12C  Fixed 9000mV/3000mA (27.0W)
PDO #3: 0x0004B12C  Fixed 15000mV/3000mA (45.0W)
PDO #4: 0x00064145  Fixed 20000mV/3250mA (65.0W)
PDO #5: 0xC1A4213C  PPS 3300-21000mV 3000mA (63.0W)
validate: OK

== 240W EPR / AVS PDO ==
0x000F01F4  Fixed 48000mV/5000mA (240.0W)
0xD3C096F0  EPR AVS 15000-48000mV PDP=240W
0xE004B12C  SPR AVS 9-20V 3000mA/9-15V 3000mA/15-20V

== RDO 编码 ==
Fixed RDO  pdo#4 20V/3.25A -> 0x40051545 {'pdo_index': 4, 'op_current_ma': 3250, 'max_current_ma': 3250, 'give_back': False, 'cap_mismatch': False, 'usb_comm': False, 'no_suspend': False}
PPS RDO    pdo#5 9V/3A     -> 0x5003843C {'pdo_index': 5, 'voltage_mv': 9000, 'op_current_ma': 3000}
AVS RDO    pdo#4 28V/5A    -> 0x4008C064 {'pdo_index': 4, 'voltage_mv': 28000, 'op_current_ma': 5000}

== 非法步进（应被拒绝） ==
Fixed 5001mV: rejected (fixed PDO voltage step=50mV, current step=10mA)
PPS 3010mA: rejected (PPS APDO step: 100mV voltage, 50mA current)
PPS RDO 9002mV: rejected (PPS RDO step: voltage 20mV, current 50mA)

== 规则检查：5V 必须第一个 / >20V 固定 PDO 走 EPR ==
9V first: ['PDO #1 must be a Fixed 5V PDO (vSafe5V)']
5V 5A no e-marker: ['PDO #1: 5V fixed PDO >3A without e-marker']
28V fixed in SPR: ['PDO #2: SPR fixed PDO >20V (use EPR path)']
```

手算过程（与 `pd_core.py` 的掩码逐一对应）：

- `0x2601912C`：type=`(>>30)&3`=0；V=`((>>10)&0x3FF)*50`=100×50=5000mV；I=`(0x12C)*10`=300×10=3000mA。高字节 `0x26` 来自 bit29（dual_role）+ bit26（usb_comm）+ bit25（data_swap）。
- `0xC1A4213C`：type=3，apdo=`(>>28)&3`=0；maxV=`((>>17)&0xFF)*100`=0xD2×100=21000mV；minV=`((>>8)&0xFF)*100`=0x21×100=3300mV；maxI=`(0x3C)*50`=60×50=3000mA。
- `0xD3C096F0`：type=3，apdo=1；maxV=`((>>17)&0x1FF)*100`=0x1E0×100=48000mV；minV=`((>>8)&0xFF)*100`=0x96×100=15000mV；PDP=`0xF0`=240W。
- `0xE004B12C`：type=3，apdo=2；9–15V 电流=`((>>10)&0x3FF)*10`=0x12C×10=3000mA；15–20V 电流=`(0x12C)*10`=3000mA。
- `0x40051545`：index=`(>>28)&7`=4；opI=`((>>10)&0x3FF)*10`=0x145×10=3250mA；maxI=`(0x145)*10`=3250mA。
- `0x5003843C`：index=5；V=`((>>9)&0x7FF)*20`=0x1C2×20=9000mV；I=`(0x3C)*50`=3000mA。
- `0x4008C064`：index=4；V=`((>>9)&0xFFF)*25`=0x460×25=28000mV；I=`(0x64)*50`=5000mA。

## 底层机制：位域、掩码与功率规则

### Fixed 的字段宽度为什么是 10 位

10 位无符号数最大 1023：电压最大 `1023×50mV = 51.15V`，电流最大 `1023×10mA = 10.23A`。这正好覆盖 Fixed 档（5V–20V，最多 5A 左右）的需求，同时给 flags 留出 bits 29:20。若用 8 位，20V 需要 400，放不下；用 12 位又会挤掉 flag 位。这是 spec 的位预算，不是随意选的。

### EPR AVS 的 maxV 必须是 9 位

48V/100mV = 480，需要 9 位（512 > 480）。Linux `pd.h` 用 `#define PDO_EPR_AVS_APDO_MAX_VOLT GENMASK(25, 17)` 明确标了 9 位；PPS 的 `PDO_PPS_APDO_VOLT_MASK` 是 `0xff`（8 位，最大 25.5V）。混用掩码是实际固件里常见的“48V 变 16V”根因。

### 规则检查 `validate_source_pdos`

脚本最后一段调用 `validate_source_pdos`（`pd_core.py`），检查：

```python
def validate_source_pdos(pdos: list) -> list[str]:
    errs: list[str] = []
    if not pdos:
        return ["Source_Capabilities must contain at least one PDO"]
    if len(pdos) > 7:
        errs.append("Source_Capabilities supports at most 7 PDOs")
    first = pdos[0]
    if not isinstance(first, FixedPDO) or first.voltage_mv != 5000:
        errs.append("PDO #1 must be a Fixed 5V PDO (vSafe5V)")
    for i, pdo in enumerate(pdos, 1):
        if isinstance(pdo, FixedPDO):
            if pdo.voltage_mv > 20000:
                errs.append(f"PDO #{i}: SPR fixed PDO >20V (use EPR path)")
            if pdo.voltage_mv == 5000 and pdo.max_current_ma > 3000:
                errs.append(f"PDO #{i}: 5V fixed PDO >3A without e-marker")
        elif isinstance(pdo, PPSAPDO):
            if pdo.min_voltage_mv < 3300 or pdo.max_voltage_mv > 21000:
                errs.append(f"PDO #{i}: PPS range must be within 3.3-21V")
            if pdo.max_current_ma > 5000:
                errs.append(f"PDO #{i}: PPS current >5A")
            if pdo.min_voltage_mv > pdo.max_voltage_mv:
                errs.append(f"PDO #{i}: PPS min > max")
    return errs
```

三条规则对应三个真实约束：

1. **第一个 PDO 必须是 5V Fixed**：Sink 刚插入时还没有能力解析高电压，Source 必须先给 vSafe5V；这也是 dead battery 能启动的前提（Ch 03）。
2. **5V 固定档 >3A 需要 e-marker**：Type-C 线缆在 5V 下超过 3A 同样需要电子标记（Ch 08）。
3. **SPR 的 Fixed PDO 不超过 20V**：28V/36V/48V 属于 EPR，要走 EPR 的 `Source_Capabilities` 路径；`06_pdo_rdo.py` 里 `FixedPDO(48000, 5000)` 是为了演示 48V 的位布局，不代表它应通过 SPR 校验器。

### 240W 示例怎么读

`06_pdo_rdo.py` 的 240W 段打印了三个字：

- `0x000F01F4`：Fixed 48V/5A → `48000/50=960=0x3C0`，`5000/10=500=0x1F4`，合起来 `0x000F01F4`。
- `0xD3C096F0`：EPR AVS 15–48V、PDP=240W。
- `0xE004B12C`：SPR AVS 9–20V、两段都是 3A。

PDP=240W 是 EPR AVS 的功率包络。实际能取多少电流还要看当前电压、线缆 5A 上限、端口/连接器额定值和峰值电流档；不能把 240W 当成“任何电压都能拉 16A”。

## 进一步用法：正常路径与失败边界

### 正常：编码结果进入策略引擎

PDO 编码不是终点，下一步是 `PDSimulator` 用这张表完成握手。运行练习 A 的两个场景：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario fixed_20v
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python embedded/pd_charger/code/practice_a_pd_sim.py --scenario pps_charge
```

```text
SCENARIO fixed_20v              {'ok': True, 'contract': 'fixed pdo#4 20000mV/3250mA', 'voltage_mv': 20000, 'current_ma': 3250, 'final_state': 'SRC_READY', 'tx': 4, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0}
SCENARIO pps_charge             {'ok': True, 'step1': 'pps pdo#5 9000mV/3000mA', 'step2': 'pps pdo#5 5000mV/2000mA', 'voltage_mv': 5000, 'current_ma': 2000, 'tx': 7}
```

`fixed_20v` 选的是 PDO#4（0x00064145），RDO 是 0x40051545；`pps_charge` 先请求 PDO#5 的 9V/3A（RDO 0x5003843C），再请求 5V/2A（RDO 0x5001F428）。两条路径都完整经过了 `Source_Capabilities → Request → Accept → PS_RDY`，细节在 Ch 07。

### 失败/边界：步进、索引与规则冲突

`06_pdo_rdo.py` 已经展示了三类非法步进被拒绝：

```text
Fixed 5001mV: rejected (fixed PDO voltage step=50mV, current step=10mA)
PPS 3010mA: rejected (PPS APDO step: 100mV voltage, 50mA current)
PPS RDO 9002mV: rejected (PPS RDO step: voltage 20mV, current 50mA)
```

再补两个边界：RDO 索引必须在 1..7；AVS RDO 的 25mV/50mA 步进同样严格：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python - <<'PY'
import sys; sys.path.insert(0, "embedded/pd_charger/code")
from pd_core import encode_rdo_fixed, encode_rdo_pps, encode_rdo_avs
for label, fn in [
    ("fixed RDO idx 0", lambda: encode_rdo_fixed(0, 3000, 3000)),
    ("fixed RDO idx 8", lambda: encode_rdo_fixed(8, 3000, 3000)),
    ("PPS RDO 9002mV", lambda: encode_rdo_pps(5, 9002, 3000)),
    ("AVS RDO 28001mV", lambda: encode_rdo_avs(4, 28001, 5000)),
    ("AVS RDO 5010mA", lambda: encode_rdo_avs(4, 28000, 5010)),
]:
    try:
        fn(); print(label, "UNEXPECTED ACCEPT")
    except ValueError as e:
        print(label, "->", e)
PY
```

```text
fixed RDO idx 0 -> pdo_index must be 1..7
fixed RDO idx 8 -> pdo_index must be 1..7
PPS RDO 9002mV -> PPS RDO step: voltage 20mV, current 50mA
AVS RDO 28001mV -> AVS RDO step: voltage 25mV, current 50mA
AVS RDO 5010mA -> AVS RDO step: voltage 25mV, current 50mA
```

规则冲突则来自 `validate_source_pdos` 的实测输出：

```text
9V first: ['PDO #1 must be a Fixed 5V PDO (vSafe5V)']
5V 5A no e-marker: ['PDO #1: 5V fixed PDO >3A without e-marker']
28V fixed in SPR: ['PDO #2: SPR fixed PDO >20V (use EPR path)']
```

## 对比取舍表

### 四种 PDO 的取舍

| 维度 | Fixed | PPS | EPR AVS | SPR AVS |
|---|---|---|---|---|
| 类型字段 | type=00 | type=11, apdo=00 | type=11, apdo=01 | type=11, apdo=10 |
| 电压范围 | 单点，5V–20V（SPR）或 48V（EPR） | 3.3–21V | 15–48V | 9–20V |
| PDO 电压步进 | 50 mV | 100 mV | 100 mV | 100 mV（分两段电流） |
| RDO 电压步进 | 无（由 PDO 决定） | 20 mV | 25 mV | 25 mV |
| 电流步进 | PDO 10 mA / RDO 10 mA | PDO 50 mA / RDO 50 mA | 由 PDP 与电压决定 | PDO 10 mA / RDO 50 mA |
| 典型用途 | 笔记本固定档、5V 起步 | 手机/平板细调压 | 240W EPR 大功率 | SPR 内可调压 |
| 固件复杂度 | 低 | 中（需处理调压请求） | 高（EPR 协商/保护） | 中 |
| 主要风险 | 档位/flag 校验 | 20mV 与 100mV 混用 | 9 位 maxV、PDP 预算 | 两段电流映射 |

### 三种 RDO 的字段对比

| 字段 | Fixed RDO | PPS RDO | AVS RDO |
|---|---|---|---|
| index | bits 30:28 | bits 30:28 | bits 30:28 |
| 电压 | — | bits 19:9 ×20mV | bits 20:9 ×25mV |
| 操作电流 | bits 19:10 ×10mA | bits 6:0 ×50mA | bits 6:0 ×50mA |
| 最大电流 | bits 9:0 ×10mA | — | — |
| 常用 flag | give_back/cap_mismatch/usb_comm/no_suspend | 同左 | cap_mismatch |

## 踩雷集锦

1. **PPS 的 100mV 与 PPS RDO 的 20mV 混用**：PDO 里写 `9000mV` 时按 100mV 编码（90），RDO 里写 `9000mV` 要按 20mV 编码（450）。拿错步进，请求会偏 80mV 或直接抛 `PPS RDO step` 异常。
2. **用 8 位掩码解 EPR AVS 的 maxV**：`48V` 需要 `480`，9 位；用 `0xFF` 会得到 `224`（22.4V）或直接丢高位。Linux `pd.h` 明确是 `GENMASK(25,17)`。
3. **5V/5A 没有 e-marker**：校验器直接报 `5V fixed PDO >3A without e-marker`；协议谈成了也可能被线缆/认证卡住。
4. **AVS RDO 用 20mV 步进**：实际是 25mV；`28001mV` 会被拒绝，`28000mV` 才合法。

## 进阶

- **对照内核宏**：打开 Linux `include/linux/usb/pd.h`，把 `PDO_FIXED_VOLT/CURR`、`PDO_PPS_APDO_*`、`PDO_EPR_AVS_APDO_*`、`PDO_SPR_AVS_APDO_*`、`RDO_FIXED`、`RDO_PROG`、`RDO_SPR_AVS` 与本章的掩码逐条对一遍；再读 `include/linux/usb/pd_vdo.h` 看 VDM 的 bit 布局（Ch 08）。
- **扩展消息与 PPS Status**：真实 PPS 还需要 `Get_PPS_Status` / `PPS_Status` 扩展消息，处理 `tPPSRequest` 等时序；本课在 Ch 11 的 CV/PPS 环路里会回到调压动态。
- **连接功率级**：PDO 表必须由前级 AC-DC/DC-DC、VBUS 开关、采样与保护共同兜底。把 65W 表的每一档代入 Ch 10 的功率预算，检查效率、损耗与结温。
- **回归测试**：`embedded/pd_charger/code/pd_core_test.py` 覆盖了 PDO/RDO 编解码与规则检查；运行 `PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q -p no:cacheprovider embedded/pd_charger/code/pd_core_test.py` 实测 `12 passed in 0.05s`。

## 动手练习

1. 用 `FixedPDO(12000, 2500).encode()` 算出一个 12V/2.5A 的 Fixed PDO，并手算它的电压字段和电流字段；再用 `decode_pdo` 验证。
2. 把 `standard_source_pdos("65w")` 的 PDO#4 改成 20V/2.25A，重新运行 `06_pdo_rdo.py` 的 RDO 段，观察 `encode_rdo_fixed(4, 2250, 2250)` 的结果。
3. 构造一个 `PPSAPDO(3300, 11000, 5000)` 和一个 `FixedPDO(5000, 5000)`，分别调用 `validate_source_pdos`，解释每条错误对应哪条规则。
4. 用 `decode_rdo_pps(0x5001F428)` 解出 `practice_a` 第二步请求的电压/电流，并与输出 `5000mV/2000mA` 对照。

## 重点整理

- PDO 是 Source 的 32 位报价，RDO 是 Sink 的 32 位选择；最多 7 个 PDO，index 1..7。
- Fixed PDO：type=00，V bits19:10 ×50mV，I bits9:0 ×10mA；5V vSafe5V 必须排第一。
- PPS APDO：type=11/apdo=00，maxV bits24:17 ×100mV（8 位），minV bits15:8 ×100mV，maxI bits6:0 ×50mA。
- EPR AVS：type=11/apdo=01，peak bits27:26，maxV bits25:17 ×100mV（9 位），minV bits15:8，PDP bits7:0 W。
- SPR AVS：type=11/apdo=10，9–15V 电流 bits19:10 ×10mA，15–20V bits9:0 ×10mA。
- Fixed RDO：index bits30:28，opI bits19:10 ×10mA，maxI bits9:0 ×10mA；PPS RDO：V bits19:9 ×20mV，I bits6:0 ×50mA；AVS RDO：V bits20:9 ×25mV，I bits6:0 ×50mA。
- 步进不是建议值，是编码边界；非法步进/越界索引必须在编码入口拒绝。

## 自我检核

- [ ] 不看表格，能写出 Fixed PDO 的 type、电压、电流字段位置与步进
- [ ] 能区分 PPS APDO 的 100mV 与 PPS RDO 的 20mV，以及 AVS RDO 的 25mV
- [ ] 能解释为什么 EPR AVS 的 maxV 是 9 位、SPR AVS 为什么有两段电流
- [ ] 能手算 `0x2601912C`、`0xC1A4213C`、`0xD3C096F0`、`0x40051545`、`0x5003843C`
- [ ] 能说出 `validate_source_pdos` 的三条核心规则，并解释每条背后的硬件/线缆原因
- [ ] 能运行 `06_pdo_rdo.py` 并解释每个非法步进/规则错误

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Chapter 6 的 Fixed/PPS/EPR AVS/SPR AVS PDO 与 Fixed/PPS/AVS RDO 字段表（含 Table 6.x 的 Source/Sink Capabilities）。
  - **学什么**：字段位宽、步进、保留位和 flag 的规范定义；认证测试会按这些表逐位检查。
  - **关联**：本章的位域与 `pd_core.py` 的 `encode/decode` 是它的可运行简化版；遇到厂商文档冲突时以 spec 为准。
- **[Linux `include/linux/usb/pd.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)** — Linux 内核
  - **读哪里**：`PDO_TYPE_*`、`PDO_FIXED_*`、`PDO_PPS_APDO_*`、`PDO_EPR_AVS_APDO_*`、`PDO_SPR_AVS_APDO_*`、`RDO_*` 宏与 `pdo_*`/`rdo_*` 内联函数。
  - **学什么**：把 spec 表格翻译成 C 宏/掩码的写法；GENMASK/FIELD_PREP 如何避免位宽错误。
  - **关联**：本章的字段宽度与 Linux 宏一一对应，读内核 Type-C 驱动时会反复遇到。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：PDO/RDO 相关宏、`PDO_FIXED`、`RDO_FIXED`、PPS 常量与策略引擎枚举。
  - **学什么**：开源充电器固件如何组织 PDO 表、如何把 PDO/RDO 接入状态机。
  - **关联**：可与 `pd_core.py` 对照，理解“教学模型”和“量产固件”的差距。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF
  - **读哪里**：Cable e-marker、VCONN、3A/5A 线缆与 EPR 相关章节。
  - **学什么**：为什么 5V/5A 和 EPR 48V/5A 不是只看 PDO，还要看线缆电子标记。
  - **关联**：对应 `validate_source_pdos` 的 5V >3A 与 >20V 规则，Ch 08 会展开。

> 下一章把 PDO/RDO 放进状态机：Attach 后谁先发、GoodCRC 丢了怎么重试、Reject 后停在哪个状态、Soft Reset 与 Hard Reset 有什么区别。

→ [Ch 07 策略引擎与状态机](./07-policy-engine-state-machine.md)
