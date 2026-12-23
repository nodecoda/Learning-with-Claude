# Ch 31 — Linux Type-C 与 PD：typec class、TCPM、TCPC 与 mux/altmode

> **目标**：从内核数据流而不是 API 清单理解 Linux Type-C/PD 栈：`typec class` 如何暴露连接与角色，TCPM 如何运行端口策略状态机，TCPC/TCPCI 与 FUSB302 如何把 CC/BMC 变成寄存器操作，UCSI 为什么是另一条平台路径，以及 mux/altmode 与 `power_supply` 如何接在合同之后；能读懂 CC attach → `tCCDebounce` 100ms → 20V/3.25A 合同 → DP Alt Mode → 拔出清理的事件链。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，标准库）；脚本 [`code/31_linux_typec.py`](./code/31_linux_typec.py)。脚本是**概念模型**，不访问内核 sysfs、debugfs 或真实 Type-C 硬件；本机没有 `/sys/class/typec`，脚本也明确输出“未实测”。路径/ABI 以目标机内核版本、驱动、平台固件与 `Documentation/ABI/testing/sysfs-class-typec` 为准（`guided`）。

## 为什么需要这个？

有 Linux 内核背景的人很容易把 Type-C/PD 理解成“几个驱动 + 几个 sysfs 文件”，但现场问题通常不按这个边界划分：

- 设备不认方向：可能是 CC1/CC2 比较器、`tCCDebounce` 去抖、TCPM 状态机或 `orientation` 上报链路，不是“USB 驱动没加载”；
- 插上能充电但数据不通：PD 合同已经建立，问题却在 data role、mux 或 DP Alt Mode 的 VDM 协商；
- 只有 5V：要先看 CC attach 是否成立、TCPC 是否发出 `IRQ`、TCPM 是否进入 PD 协商，再看 `power_supply` 的 VBUS；
- 日志里一会 `tcpm`、一会 `tcpci`、一会 `fusb302`、一会 `ucsi`：这些不是同一层，不能拿一个名字去解释所有平台；
- `/sys/class/typec/port0` 能看角色，却看不到完整 PDO 列表；合同细节可能在 `power_supply`、驱动日志、trace 或 debugfs，且 debugfs 不是稳定 ABI。

本章把控制路径、数据路径和电源路径分开看。你要能回答三个问题：**谁做决策（TCPM 或 UCSI 固件/EC）？谁操作 PHY/寄存器（TCPC）？谁把结果暴露给用户态（typec class、power_supply、mux）？**

## 先建立直觉

先看一张“控制面 + 数据面 + 电源面”的拓扑图：

```text
[SoC / AP]                               [TCPC / PHY]                 [USB-C Connector]
  typec class  <--- sysfs / uevent --->                                  CC1 / CC2
  TCPM 状态机  <--- tcpc_dev ops ---->  FUSB302 / TCPCI 寄存器          VBUS / GND
  typec mux    <--- mux/switch API -->  lane mux (SS / USB2 / DP)  ----> USB2 / SS / DP
  altmode bus  <--- VDM / PD 报文 ---->  DP Alt Mode 协商
  power_supply <--- VBUS 电压/电流 --->  charger / PMIC / fuel gauge
  UCSI 可选路径: SoC UCSI <-> EC/PD controller <-> Connector（与 TCPM 二选一，依平台）
```

关键分层：

1. **CC 与 BMC 是 PHY 侧**：CC 比较器判断 attach、方向和 Rp/Rd；BMC 收发 PD 报文。TCPC 驱动把这些动作映射成寄存器读写和中断。
2. **策略在 TCPM**：`tCCDebounce`、角色仲裁、PD 合同、VDM/Alt Mode、安全状态切换都由 TCPM 状态机推进；它通过 `tcpc_dev` 回调向 TCPC 要 CC/VBUS、设电流和发报文。
3. **用户态看 `typec class`**：`/sys/class/typec/` 是连接器类设备；角色、方向、PD 修订、对端/线缆 identity 和 alt-mode 通过属性与 uevent 暴露。
4. **数据通道由 mux/altmode 承担**：PD 合同只解决供电；SuperSpeed、USB2、DP lane 的方向与组合由 orientation switch、mux 和 alt-mode 驱动决定。
5. **电源侧由 `power_supply` 汇总**：TCPM 或平台 charger 驱动可以把 USB 供电能力、在线状态、当前电压/电流暴露成 `power_supply` 属性。

UCSI 是另一条路：有些平台的 PD 策略跑在 EC/PD 控制器固件里，SoC 通过 UCSI 命令/通知与它通信，而不是自己运行 TCPM。两者通常按平台选一条，不一味叠在一起。

## 核心：运行脚本与真实输出

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/pd_charger/code/31_linux_typec.py
```

本机真实输出（2026-12-23，Python 3.14.4；与 `.scratch/pd_samples/group4.txt` 的 31 段一致）：

```text
== 1. Linux Type-C/PD 栈拓扑（概念） ==
[SoC / AP]                                [TCPC / PHY]                [USB-C Connector]
  typec class  <--- sysfs / uevent --->                                   CC1 / CC2
  TCPM 状态机   <--- I2C / TCPCI ----->  FUSB302 / TCPCI 寄存器          VBUS / GND
  typec mux    <--- GPIO / I2C ------>   lane mux (SS/USB2/DP)  ------> USB2 / SuperSpeed / DP
  altmode bus  <--- VDM (PD 报文) ---->   DP Alt Mode 协商
  power_supply <--- ADC / fuel gauge ->   VBUS 电压电流
  UCSI 可选路径: SoC UCSI <-> EC/PD controller <-> Connector（与 TCPM 二选一，依平台）

职责：TCPM=端口策略状态机；TCPC=PHY/寄存器；TCPCI=统一寄存器接口；
      UCSI=平台固件/EC 接口；typec class=sysfs 用户态入口；mux/altmode=数据通道。

== 2. 事件序列：插入 -> 去抖 -> PD 合同 -> mux/DP Alt Mode ==
t=   0ms [TCPC       ] IRQ: CC attach detected (CC1/CC2 comparator)
t= 100ms [TCPM       ] tCCDebounce=100ms -> attached
t= 120ms [typec-class] port0: orientation=normal (CC1) power_role=source data_role=host vconn_role=source
t= 200ms [TCPM       ] SRC_CAPABILITY -> Request/Accept/PS_RDY: fixed pdo#4 20000mV/3250mA
t= 210ms [power_supply] VBUS 20000mV/3250mA online
t= 260ms [altmode    ] Discover Identity(SOP'/SOP)
t= 280ms [altmode    ] Discover SVIDs(0xFF01=DP)
t= 300ms [altmode    ] Discover Modes
t= 320ms [altmode    ] Enter_Mode(DP) -> mux=DP

== 3. TCPC 寄存器视图（教学简化；地址/位域以 datasheet 与 Linux fusb302.c 为准, guided） ==
  DEVICE_ID     TCPC 型号/版本（如 FUSB302 类 PHY；概念） | live=未写入/概念
  CONTROL0      HOST_CUR / INT_MASK（主机电流与中断屏蔽） | live=未写入/概念
  SWITCHES0     PU_EN(Rp/Rd) / CC1 / CC2 开关 | live={'PU_EN': '1 (Rp)', 'CC1': 'on', 'CC2': 'off'}
  SWITCHES1     POWERROLE / AUTO_CRC / TX_CC | live={'POWERROLE': 'source', 'AUTO_CRC': '1'}
  CONTROL3      SEND_HARD_RESET / AUTO_RETRY | live=未写入/概念
  MASK          M_BC_LVL / M_CRC_CHK / M_RX_EMPTY 等中断屏蔽 | live=未写入/概念
  STATUS0A/1A   BC_LVL / COMP / TOGDONE / RXSOP | live={'BC_LVL': '3 (3A Rp)', 'COMP': '1'}
  INTERRUPTA/B  I_CC / I_BC_LVL / I_TXSENT / I_CRC_CHK | live={'I_TXSENT': '1', 'I_CRC_CHK': '1'}
  FIFO          TX/RX 报文 FIFO（BMC 字节流） | live=未写入/概念

== 4. sysfs / typec class 视图（概念） ==
  /sys/class/typec/        [类目录，ABI 文档有定义；具体节点名随硬件/驱动变化, guided]
    port0/                 orientation=normal (CC1) power_role=source data_role=host vconn_role=source
    port0-partner/         对端 identity/PD 对象（若驱动导出；节点存在性 guided）
    PD 合同视图（概念）     fixed pdo#4 20000mV/3250mA | VBUS=20000mV/3250mA
    /sys/class/power_supply/ VBUS/充电节点名因平台而异（guided）

== 5. debugfs 视图与未实测提示（guided） ==
  host /sys/class/typec: 不存在（本机无 Type-C sysfs，未实测）
  debugfs: tcpm/typec 调试入口的目录与文件名随内核版本/配置变化（guided，不声明具体路径）
  核实方式：mount | grep debugfs; find /sys/kernel/debug -maxdepth 2 -iname '*tcpm*' 2>/dev/null
  说明：debugfs 不是稳定 ABI，生产诊断优先用 tracing/动态调试与 dmesg（guided）

== 6. 拔出清理 ==
t=3000ms [TCPC       ] IRQ: detach (CC open / Rd removed)
t=3100ms [TCPM       ] SRC_UNATTACHED: VBUS 0V, mux safe, altmode exit, typec attrs cleared
  结果: port0/                 orientation=none power_role=unattached data_role=unattached vconn_role=none | mux= safe(no lanes)

== 7. 目标机核实命令（guided） ==
  $ ls -l /sys/class/typec/
  $ cat /sys/class/typec/port0/{orientation,power_role,data_role,vconn_role}
  $ lsmod | grep -E 'tcpm|tcpci|fusb302|ucsi|typec'
  $ dmesg | grep -iE 'tcpm|typec|fusb302|tcpci|ucsi'
  $ find /sys/kernel/debug -maxdepth 2 \( -iname '*tcpm*' -o -iname '*typec*' \) 2>/dev/null
  $ ls /sys/class/power_supply/ && udevadm info -q property -p /sys/class/typec/port0

== 8. 结论 ==
Linux 侧：TCPM 管策略，TCPC 管寄存器/PHY，typec class 暴露角色与连接，mux/altmode 管数据通道。
不要把 debugfs 当稳定接口；移植/调试前先确认内核版本、驱动与平台固件路径（guided）。
```

### 怎么读这段输出

- `t=0ms` 是 TCPC 的 CC attach 中断；`t=100ms` 是模型用的 `tCCDebounce=100ms`。脚本 `pd_core.py` 把该值写成 100ms，并注释 100–200ms 范围；真实窗口和去抖实现要按 Type-C 规范版本、角色和系统状态核对。
- `t=120ms` 是模型把角色/方向上报给 `typec class` 的时间；真实内核在 attach、角色变化、partner 注册后通过属性与 `uevent` 更新，顺序不必与教学模型一致。
- `t=200ms` 才出现 20V/3.25A 合同，`t=210ms` 才把 VBUS 记到 `power_supply`。这说明**CC 附着成功 ≠ PD 合同成功 ≠ 充电器已经按合同供电**。
- `t=260–320ms` 是 Discover Identity、SVID、Mode、Enter_Mode 的 VDM 序列。真实系统可能在合同前后穿插查询，取决于策略、对端和 mux；DP Alt Mode 也不保证 4 lane，可能 2 lane + USB。
- `t=3000ms` 拔出，`t=3100ms` 清理完成。模型把 VBUS 归零、mux 回 safe、altmode 清空的动作合成一步；真实内核要处理放电、状态机回流、mux/altmode 退出和并发通知，不能把“100ms”当规范常数。

注意：输出里的 `vconn_role=source`、`orientation=none` 和“PD 合同视图”是脚本的**概念表达**。当前 `sysfs-class-typec` ABI 文档中，VCONN 相关属性名是 `vconn_source`（`yes`/`no`），`orientation` 取值是 `normal`/`reverse`/`unknown`；合同 PDO 也没有一个通用的 `contract` 文件。写用户态工具时必须以目标内核的 ABI 文档和实际 `ls` 结果为准。

## 底层机制：从 CC 附着到合同与 Alt Mode

### 1. typec class：连接器的用户态与驱动模型

`drivers/usb/typec/class.c` 是 Type-C class 核心。驱动注册端口后，用户态看到 `/sys/class/typec/<port>/`；端口驱动通过 `include/linux/usb/typec.h` 中的接口上报状态，例如：

```c
typec_register_port(parent, desc);
typec_set_data_role(port, role);
typec_set_pwr_role(port, role);
typec_set_vconn_role(port, role);
typec_set_orientation(port, orientation);
typec_register_partner(port, partner_desc);
typec_register_cable(port, cable_desc);
```

这些 API 的职责是**把硬件事实变成类设备状态**，不是执行 PD 策略。`typec class` 的价值在于：

- 用户态有一个不依赖具体 TCPC 的观察面：方向、power/data role、PD 修订、对端/线缆 identity、alt-mode；
- 角色切换可以通过属性写入请求，核心把请求交给端口驱动的 `dr_swap`/`pr_swap`/`vconn_swap` 等回调；
- 状态变化生成 `KOBJ_CHANGE` uevent，systemd/udev 或桌面服务可以响应。

但“类目录有定义”不等于“每台机器都有所有文件”：端口名（`port0` 还是 `port1`）、partner/cable 目录是否出现、alt-mode 子目录是否存在，取决于是否 attach、对端是否支持 PD/VDM、驱动是否注册了对应对象，以及内核版本。

还要注意 ABI 的显示语义：`power_role`/`data_role` 列出支持的对外角色，并用方括号标出当前角色（例如 `[host] device`、`[source] sink`），而脚本为了简洁只打印 `data_role=host`、`power_role=source`。读用户态工具输出时不要把“支持列表”误当成“当前值”。

### 2. TCPM 与 TCPC：策略与寄存器解耦

`drivers/usb/typec/tcpm/tcpm.c` 是 TCPM（Type-C Port Manager）核心。它维护端口状态机，负责 attach/detach、CC 去抖、角色偏好、PD 能力交换、Request/Accept/PS_RDY、软/硬复位、VDM/alt-mode、mux 切换和错误恢复。TCPM 不直接写 FUSB302 或某颗 TCPCI 芯片的寄存器，而是通过 `include/linux/usb/tcpm.h` 里的 `struct tcpc_dev` 回调访问硬件：

```c
struct tcpc_dev {
    int (*init)(struct tcpc_dev *dev);
    int (*get_vbus)(struct tcpc_dev *dev);
    int (*set_cc)(struct tcpc_dev *dev, enum typec_cc_status cc);
    int (*get_cc)(struct tcpc_dev *dev, enum typec_cc_status *cc1,
                  enum typec_cc_status *cc2);
    int (*set_polarity)(struct tcpc_dev *dev, enum typec_cc_polarity polarity);
    int (*set_vconn)(struct tcpc_dev *dev, bool on);
    int (*set_vbus)(struct tcpc_dev *dev, bool on, bool charge);
    int (*set_current_limit)(struct tcpc_dev *dev, u32 max_ma, u32 mv);
    int (*pd_transmit)(struct tcpc_dev *dev, enum tcpm_transmit_type type,
                       const struct pd_message *msg);
    /* 其余回调按内核版本和芯片能力变化 */
};
```

TCPC 驱动填充这些回调并调用 `tcpm_register_port()`；TCPM 只认这个接口。这样，同一套策略状态机可以跑在 FUSB302、TCPCI 芯片或平台自定义 PHY 上。协议状态机在 TCPM，寄存器时序和电气细节在 TCPC，这就是本章最重要的分层。

### 3. TCPCI、FUSB302 与 UCSI 的区别

- **TCPCI**：Type-C Port Controller Interface，是 TCPC 的标准化寄存器接口。`drivers/usb/typec/tcpm/tcpci.c` 提供通用 TCPC 驱动，把 TCPCI 寄存器映射为 `tcpc_dev` 回调；具体芯片驱动再补充 vendor 寄存器、IRQ 清理由和 quirk。
- **FUSB302**：它有自己的一套寄存器布局，Linux 驱动在 `drivers/usb/typec/tcpm/fusb302.c`（路径随版本可能变化）里直接实现 `tcpc_dev`，而不是假设自己遵循 TCPCI 通用寄存器。脚本里的 `DEVICE_ID`、`CONTROL0`、`SWITCHES0/1`、`STATUS0A/1A`、`INTERRUPTA/B`、`FIFO` 是帮助理解的**概念寄存器视图**；真实地址、位域、保留位和清中断顺序必须查 FUSB302 datasheet 与对应内核驱动。例如驱动中实际会出现 `FUSB_REG_SWITCHES0_CC1_PU_EN`、`FUSB_REG_SWITCHES1_AUTO_GCRC` 这类符号，不能把脚本里的 `AUTO_CRC` 当成寄存器位名。
- **UCSI**：USB Type-C Connector System Software Interface。平台 EC/PD 控制器固件实现策略，Linux 通过 UCSI 命令和通知获取连接器状态、角色、alt-mode、电源信息；驱动入口在 `drivers/usb/typec/ucsi/`。这条路径通常不运行 TCPM 的 Port Manager 状态机，所以不要把“没有 `tcpm` 日志”直接判成驱动缺失，要先确认平台走的是 TCPM 还是 UCSI。

### 4. 事件链：CC attach、合同与数据通道

把脚本的时间线翻译成内核动作：

1. **CC attach**：TCPC 的 CC 比较器看到 Rp/Rd 电平变化，产生中断；TCPM 读取 CC1/CC2 状态，判断 source/sink、DFP/UFP 和方向。
2. **去抖**：TCPM 等 `tCCDebounce`，避免插头弹跳/接触抖动导致误 attach。脚本用 100ms；真实实现按规范与驱动配置。
3. **typec 上报**：确认 attach 后，TCPM 注册/更新 partner、设置 orientation 与角色，`typec class` 通过 sysfs/uevent 暴露。
4. **PD 协商**：TCPM 发送 `Source_Capabilities`（或作为 sink 等对端能力），完成 `Request`/`Accept`/`PS_RDY`；模型选择 Fixed PDO#4，得到 20V/3.25A。
5. **power_supply 更新**：TCPM 或平台充电驱动把 VBUS/合同信息更新到 `power_supply`。在较新的内核里，TCPM 自身会注册一个 USB `power_supply`，暴露 `usb_type`、`online`、`voltage_now`、`current_now` 等；具体节点名和属性可见性依驱动/平台。
6. **Alt Mode/VDM**：`Discover Identity` → `Discover SVIDs` → `Discover Modes` → `Enter_Mode`。DP Alt Mode 进入后，TCPM 通过 `typec_mux`/`typec_switch` 把 lane 切到 DP 组合；若端口只支持 2 lane DP + USB，mux 状态会不同。
7. **detach 清理**：CC 开路/对端移除触发 detach；TCPM 退出 alt-mode、把 mux 放回 safe、关 VBUS 或放电、注销 partner/cable、清角色并通知 uevent。模型把清理压缩成 100ms，真实系统的放电和安全状态时序要按规范与实现检查。

### 5. mux 与 altmode：供电合同之外的数据面

`drivers/usb/typec/mux.c`、`drivers/usb/typec/mux/`、`drivers/usb/typec/altmodes/` 和 `include/linux/usb/typec_mux.h`/`typec_altmode.h` 处理“lane 怎么走”。常见驱动包括 GPIO/I2C mux、retimer、DisplayPort alt-mode 驱动等。要点：

- `orientation switch` 决定正反插的 SuperSpeed lane 映射；
- `mux` 决定 USB3、USB2、DP、sideband 的组合；
- alt-mode 驱动通过 VDM 与对端协商模式，再把期望状态设置给 mux；
- 拔出或模式退出时必须把 mux 放回安全状态，否则可能出现“能充电但 DP 黑屏”“正插正常反插不认”这类问题。

## sysfs、debugfs 与目标机核实

`sysfs-class-typec` 是 ABI 文档，但“文档有定义”和“目标机实际存在”要分开。下表是读法：

| 入口 | 是否稳定 ABI | 能说明什么 | 边界 |
|---|---|---|---|
| `/sys/class/typec/<port>/` | ABI 文档定义类与属性 | 方向、power/data role、PD 修订、port type | 节点名/属性随内核、驱动、平台；先 `ls` |
| `/sys/class/typec/<port>-partner/` | ABI 定义 partner 属性 | 对端 identity、支持 PD、alt-mode 数量 | 仅在 attach/识别成功且驱动导出时存在 |
| `/sys/class/typec/<port>-cable/` | ABI 定义 cable 属性 | e-marker/线缆 identity 与类型 | 无 e-marker 或未发现时不出现 |
| `/sys/class/power_supply/` | ABI 定义 power_supply 类 | VBUS/合同供电、充电状态 | 节点名随平台；合同细节并非都在 typec class |
| debugfs | **不是稳定 ABI** | 驱动内部状态、调试计数 | 目录名/文件名随内核版本和配置变化，不要写死 |

本机核实结果：`/sys/class/typec` 不存在，脚本第 5 段也打印“不存在（本机无 Type-C sysfs，未实测）”。因此下面的命令是**目标机核实命令（guided）**，不是本机执行结果：

```bash
ls -l /sys/class/typec/
cat /sys/class/typec/port0/{orientation,power_role,data_role,vconn_role} 2>/dev/null
lsmod | grep -E 'tcpm|tcpci|fusb302|ucsi|typec'
dmesg | grep -iE 'tcpm|typec|fusb302|tcpci|ucsi'
find /sys/kernel/debug -maxdepth 2 \( -iname '*tcpm*' -o -iname '*typec*' \) 2>/dev/null
udevadm info -q property -p /sys/class/typec/port0
ls /sys/class/power_supply/
```

注意命令里的 `vconn_role` 是脚本的概念名；在目标机上先 `ls` 再读，若 ABI 提供的是 `vconn_source`，就读 `vconn_source`。同样，`port0` 可能是 `port1`，不要假定编号。

## 进一步用法：用内核入口定位问题

按“看事实 → 找决策层 → 查数据面”的顺序读代码和日志：

1. **入口**：`Documentation/ABI/testing/sysfs-class-typec` 定 ABI；`Documentation/driver-api/usb/typec.rst`（文档站对应 `typec.html`）讲类模型；`include/linux/usb/typec.h` 看端口/角色/partner/cable API；`include/linux/usb/tcpm.h` 看 TCPM 与 TCPC 的契约。
2. **策略层**：`drivers/usb/typec/tcpm/tcpm.c` 找 attach/detach、PD 状态、VDM、mux 调用；`tcpm` 的日志通常能说明“卡在哪个状态”，但不代表 PHY 寄存器一定正确。
3. **PHY/寄存器层**：FUSB302 看 `fusb302.c`，TCPCI 芯片先看 `tcpci.c` 再看芯片驱动；对照 datasheet 的 CC 控制、IRQ 清除、FIFO、自动 GoodCRC 配置。
4. **平台路径**：`drivers/usb/typec/ucsi/` 看 UCSI 命令/通知与 ACPI/I2C 传输；如果平台固件实现策略，日志重点在 UCSI 事件和固件状态。
5. **数据面**：`drivers/usb/typec/mux.c`、`mux/`、`altmodes/` 看 mux 状态与 VDM；DP 不亮时，先确认 `Enter_Mode` 成功再查 mux/retimer。
6. **诊断工具**：优先 `dmesg`、`udevadm monitor`、function tracer/perf trace、`dynamic_debug`；debugfs 只做临时调查，不写进产品 ABI 依赖。

## 对比与取舍

| 方案/层 | 策略在哪 | Linux 接入 | 优点 | 代价/边界 |
|---|---|---|---|---|
| Linux TCPM + TCPCI | 内核 TCPM | `tcpm` + `tcpci` + 芯片驱动 | 上游成熟、可观察、复用状态机 | 依赖内核版本、DT/ACPI、PHY 能力 |
| Linux TCPM + FUSB302 | 内核 TCPM | `fusb302` 直接提供 `tcpc_dev` | 硬件简单、资料多、适合 SoC/主机 | FUSB302 寄存器布局非 TCPCI；EPR 取决于内核/PHY |
| UCSI 固件/EC | EC/PD 固件 | `ucsi` 驱动 + 固件命令 | 平台一致、SoC 侧简单 | 可调性取决于固件；调试靠 UCSI/EC 日志 |
| 独立 MCU/充电器方案 | MCU 固件 | 可不进 Linux Type-C 栈 | 成本/实时性好、独立认证 | Linux 侧只能通过 `power_supply`/EC 接口观察 |

## 踩雷集锦

- **把 `typec class` 当成 PD 策略实现。** `typec class` 是状态和用户接口，TCPM 才是策略状态机；改 sysfs 角色不等于 CC 物理层/PD 合同一定成功。
- **把 TCPC、TCPCI、FUSB302 当成同义词。** TCPCI 是寄存器接口标准；FUSB302 使用自己的寄存器布局；两者都通过 `tcpc_dev` 接到 TCPM，但驱动和调试路径不同。
- **把脚本里的 `vconn_role`、`orientation=none` 当 ABI。** 当前 ABI 文档写的是 `vconn_source`（yes/no）和 `orientation`（normal/reverse/unknown）；先看目标内核文档与实际 sysfs。
- **认为 `/sys/class/typec/port0/contract` 一定存在。** 没有这样的通用稳定合同文件；PDO/合同要从 `power_supply`、驱动日志、trace 或临时调试入口组合判断。
- **把 debugfs 路径写进生产脚本。** debugfs 不是稳定 ABI，目录名/文件随内核版本和驱动变化；生产诊断用 `dmesg`、trace、uevent 和 ABI 属性。
- **只验证 CC attach，不验证 mux 与数据角色。** 充电成功不代表 DP/USB3 正常；需要分别确认 data role、alt-mode 协商、mux/orientation 状态。
- **忽略拔出清理的时序。** 真实系统要经历放电和状态回退，mux 回 safe、altmode 退出、partner 注销与 uevent 可能异步发生；不能用固定 100ms 作为规范假设。
- **本机没有 Type-C 却声称“看到 sysfs”。** 本章脚本明确是概念模型；所有 `/sys` 命令必须在目标机重新核实（`guided`）。

## 进阶：再往深一层

- **角色切换与 Try.SRC/Try.SNK**：TCPM 结合端口偏好、`preferred_role`、对端能力和 `PR_Swap`/`DR_Swap` 做仲裁；分析失败时要把“用户态请求”和“规范允许的切换”分开。
- **PD 合同与 PPS/EPR**：合同不只是固定 PDO；PPS/AVS 涉及实时调压与 `power_supply` 的 programmable online 状态，EPR 还涉及 Enter_EPR、KeepAlive、e-marker 与 48V 安全，能力取决于内核版本和 TCPC 固件。
- **mux/retimer 与信号完整性**：DP Alt Mode 可能 2 lane/4 lane、USB3 可能被降级；mux 选择了正确模式但 retimer/线缆/PCB 仍可能让链路训练失败。
- **UCSI 与 ACPI**：UCSI 的传输（ACPI mailbox、I2C 等）和通知依赖平台固件，查看 DSDT/SSDT 与 EC 日志往往比只读 `dmesg` 更有用。
- **内核版本差异**：`typec`/`tcpm`/`ucsi` 持续演进，属性、回调、驱动位置都可能在版本间变化；移植补丁前先对照目标内核树，不要只对照文档网站的最新版。
- **并发与锁**：attach/detach、角色切换、mux 更新、power_supply 通知可能来自 IRQ、workqueue 和用户态写入；分析死锁/竞态时要画出状态机与锁顺序。

## 动手练习

1. 跑 `31_linux_typec.py`，把 `t0` 改成 5000ms，验证所有事件时间整体平移；说明为什么这不改变事件顺序。
2. 在目标 Linux 机器上执行本章“目标机核实命令”，记录 `ls /sys/class/typec`、驱动模块、dmesg 与 `power_supply` 节点；若没有 Type-C 硬件，记录“未实测”而不是伪造。
3. 对照 `Documentation/ABI/testing/sysfs-class-typec`，列出你目标内核实际支持的属性与脚本概念名的差异（至少找出 `vconn_source`、`orientation` 两项）。
4. 在 `drivers/usb/typec/tcpm/tcpm.c` 中找出一次 `typec_set_orientation` 或 `typec_set_pwr_role` 调用，说明它上游的 CC 状态判断来自哪个回调。
5. 在 FUSB302 内核驱动中找出 CC 上拉/下拉、IRQ 清除、FIFO 读写相关代码，写出一次 attach 中断从寄存器到 TCPM 的调用链（`guided`，以目标内核为准）。
6. 设计一个“能充电但 DP 不亮”的排查顺序：VBUS/合同 → data role → Discover Identity/SVID → Enter_Mode → mux/retimer，并说明每步用什么证据。

## 本章重点整理

- Linux Type-C/PD 是分层协作：**TCPM 做策略，TCPC 做 PHY/寄存器，TCPCI 提供通用寄存器接口，FUSB302 用自己的寄存器布局实现 `tcpc_dev`，UCSI 是平台固件/EC 路径**。
- `typec class` 通过 `/sys/class/typec/` 暴露连接器状态和角色；实际节点、属性、partner/cable 目录存在性依内核/驱动/平台，需目标机核实（`guided`）。
- 事件链：CC attach → `tCCDebounce`（模型 100ms）→ 角色/方向上报 → PD 合同 20V/3.25A → `power_supply` 更新 → VDM/DP Alt Mode → mux 切换 → detach 清理。
- TCPM 通过 `struct tcpc_dev` 与 TCPC 解耦；`tcpm_register_port()` 注册端口，FUSB302/TCPCI 驱动填充回调。
- `power_supply` 是电源侧观察/控制面；TCPM 可暴露 USB 供电类型、在线状态、电压/电流等，但具体属性与节点名依实现。
- debugfs 不是稳定 ABI；生产诊断优先 ABI sysfs、uevent、dmesg、trace，debugfs 只做临时定位。
- 本机没有 `/sys/class/typec`，脚本输出仅为概念模型；所有真实 sysfs/寄存器结论必须标注 `guided` 并在目标机验证。

## 自我检核

- [ ] 能画出 `typec class ↔ TCPM ↔ TCPC/TCPCI/FUSB302 ↔ connector` 的控制与数据流，并说明 UCSI 为什么是另一条路径。
- [ ] 能解释 `struct tcpc_dev` 的作用，以及 TCPM 为什么不直接写 TCPC 寄存器。
- [ ] 能复述事件链的时间点，并解释“CC 附着、PD 合同、power_supply 在线、Alt Mode 进入、detach 清理”分别意味着什么。
- [ ] 能区分脚本概念寄存器名与 FUSB302 实际 datasheet/驱动符号，不把 `AUTO_CRC` 当成寄存器位名。
- [ ] 能指出 `vconn_role`、`orientation=none`、`contract` 等脚本概念与当前 ABI 文档的差异。
- [ ] 能给出目标机核实命令，并说明 sysfs、debugfs、trace 的稳定性边界。
- [ ] 能设计“能充电但 DP 不亮”的排查顺序，并列出每步证据。

## 延伸阅读

- **Linux kernel documentation — USB Type-C connector class**：<https://docs.kernel.org/driver-api/usb/typec.html>。读类模型、端口/对端/线缆注册、通知和 alt-mode 接口。
- **Linux kernel ABI — sysfs-class-typec**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/ABI/testing/sysfs-class-typec>。以目标内核版本为准核对属性名、取值和读写语义。
- **Linux kernel source — `drivers/usb/typec/`**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/drivers/usb/typec>。重点看 `class.c`、`tcpm/`、`ucsi/`、`mux/`、`altmodes/`。
- **Linux kernel headers — `include/linux/usb/typec.h` / `tcpm.h` / `pd.h`**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/typec.h>。对照 `typec_port`、`tcpc_dev`、PD 消息/PDO 定义。
- **Linux kernel documentation — Power Supply Class**：<https://docs.kernel.org/power/power_supply_class.html>。理解 Type-C 合同如何接到电源/充电侧。
- **onsemi FUSB302B 官方产品页**：<https://www.onsemi.com/products/interfaces/usb-type-c/fusb302b>。核对 CC/BMC PHY 能力与 datasheet，不要依赖教学概念寄存器表。
- **Chromium EC USB PD 源码**：<https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/>。对照开源 TCPM/策略状态机、定时器与 `driver/tcpm/` 实现。
- **USB-IF USB Power Delivery Specification**：<https://www.usb.org/document-library/usb-power-delivery-specification-revision-31>。核对 `tCCDebounce`、合同、VDM 与 EPR 相关定时器。

Type-C 栈把连接、协议和数据通道分开；下一章沿电源路径继续向下，看 `power_supply`、charger IC、fuel gauge、thermal 与 DT/ACPI 如何把一份 PD 合同变成可控的充电电流。

→ [Ch 32 Linux 充电与电源管理：power_supply、charger、fuel gauge 与 thermal](./32-linux-charger-power.md)
