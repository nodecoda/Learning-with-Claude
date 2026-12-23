# Ch 34 — Linux SoC BSP 与雷达接入

> **目标**：把 Ch 33 的域控架构落到 Linux SoC：知道 Yocto/BSP、启动链、设备树、驱动与用户态接口怎么串起来；能设计一个低抖动的雷达接入守护进程；会用本机工具做 CPU/IRQ/网络/延迟验证，并分清哪些结论只在 board 上成立。
> **环境**：本机为 Linux x86_64（`7.0.0-44-generic`），8 vCPU（4 核 8 线程 i7-7700），Python 3.14.4（`.scratch/radar-env/bin/python`），gcc 15.2.0。关键工具版本：`iproute2 6.19.0`、`perf 7.0.14`、`ethtool 6.19`、`chrt util-linux 2.41.3`、`systemd 259`。本章在 x86 桌面/容器环境实测的部分只证明工具与机制，不代表车规 ARM SoC；板级 Yocto、设备树、PREEMPT_RT、PTP 硬件时间戳、OTA 槽切换都标 `guided`。

## 为什么需要这个？

雷达 SoC 固件关心“一颗芯片怎么把 ADC 变成稳定点云”；Linux SoC 岗位关心“板子怎么启动、驱动怎么把传感器数据送进用户态、多个服务怎么隔离、升级失败怎么回滚”。两者的知识结构不同：

- 雷达 SoC 常见裸机/RTOS/AUTOSAR MCAL，寄存器与周期预算是核心；Linux SoC 要面对 BootROM/ATF/U-Boot/内核/rootfs、设备树、内核驱动、systemd、容器、OTA、PTP、网络栈与性能调优。
- 跑 Linux 不等于没有实时性：PREEMPT_RT、CPU 隔离、IRQ 绑核、优先级调度、硬件时间戳、零拷贝与 lock-free 设计，都是把通用 OS 拉进车载实时预算的手段。但它们有边界，不能把桌面内核的测量结果直接当车规证据。

如果你有内核/驱动/网络背景，这一章是把旧经验接到车上的桥：你熟悉的 `probe()`、`sk_buff`、NAPI、`epoll`、`perf`、`ftrace`，在域控里全部用得上，只是约束从“吞吐优先”变成“最坏延迟 + 功能安全 + 可诊断 + 可升级”。

## 先建立直觉

先看两条链：一条从上电到服务，一条从雷达到融合。

```text
启动链（ARM SoC 典型，细节随 SoC 与 BSP 不同）
  BootROM（片内固化，验签/选启动介质）
     → ATF（EL3 安全监控/电源管理，建立 TrustZone 边界）
     → U-Boot（加载 FIT/内核/DTB，选择 A/B 槽，启动计数）
     → Linux kernel（解析 DTB，初始化驱动，mounted rootfs）
     → init / systemd（拉起 radar-ingest、ptp4l、fusion 服务）
     → 应用服务 / 容器

数据链
  雷达 ──CAN FD──▶ can0 ──SocketCAN──┐
       ──1000BASE-T1──▶ eth0 ──UDP───┤→ radar-ingest（校验/时间戳/零拷贝）
                                       │      ├→ 共享内存 → 融合进程
                                       │      └→ 环形日志（非 RT 线程）
                                       └→ gPTP（ptp4l/phc2sys）校准时间
```

对照 x86：本机走 UEFI/BIOS → 引导器 → 内核，没有 DTB，也没有 BootROM 验签链；具体 x86 启动机制见 [../../systems/linux_boot/README.md](../../systems/linux_boot/README.md)。ARM SoC 的差异不是“换了个 bootloader”，而是**设备树描述硬件、ATF 管安全世界、U-Boot 管 A/B 与验签、Linux 只认 DTB 与驱动匹配**。

## 核心概念

### Yocto / BSP：不是“编译一个内核”

BSP（Board Support Package）是让目标板可启动、可驱动、可升级的一整套软件：bootloader、ATF、kernel、DTB、驱动、rootfs、工具链与配置。Yocto/OpenEmbedded 是构建这套东西的主流框架：

| 概念 | 作用 | 你实际会改什么 |
|---|---|---|
| Layer | 按来源/用途叠加的元数据层 | 新建 `meta-<board>`，放 BSP 机器配置与驱动配方 |
| Machine conf | 定义 SoC、内核、串口、镜像类型 | `MACHINE = "..."`、`KERNEL_DEVICETREE`、`SERIAL_CONSOLES` |
| Recipe（`.bb`） | 描述一个软件包怎么取源码、打补丁、编译、安装 | 驱动模块、radar daemon、systemd unit 的配方 |
| `.bbappend` | 不改上游配方，追加/覆盖配置 | 给内核加补丁、给 busybox 加配置 |
| Image | 选择要装进 rootfs 的包 | `core-image-minimal` + 你的 daemon + 诊断工具 |
| SDK / eSDK | 给应用开发者交叉编译环境 | 编译用户态雷达工具与测试程序 |

读法：先看 [../../systems/yocto/README.md](../../systems/yocto/README.md) 的 layer/recipe/task 心法，再回到本章看 BSP 的启动与设备树如何被 recipe 打包。**不要**把 Yocto 当“另一个 Linux 发行版”；它产出的是可复现的镜像与 SDK，版本锁定、许可证清单、可追溯构建比交互式安装重要。

### 启动链：每一级信任谁

1. **BootROM**：片内不可改，读启动引脚/fuse 选介质，验第一级镜像签名；它是信任根（Root of Trust）。
2. **ATF（ARM Trusted Firmware）**：运行在 EL3，负责安全监控调用、电源状态协调、把控制权交给 normal world 的 U-Boot；部分平台把安全启动/密钥服务放这里。
3. **U-Boot**：初始化 DRAM/存储/串口，加载内核、DTB、initramfs；在 A/B OTA 中根据启动计数与槽状态选择 `A` 或 `B`，失败时回退。
4. **Linux kernel**：解析 DTB，匹配 `compatible` 与驱动，挂载 rootfs；命令行 `root=`、`rootwait`、`console=` 等由 U-Boot 传入。
5. **init/systemd**：拉起网络、时间同步、radar-ingest、融合、诊断；失败服务按 unit 策略重启并上报。

验证“启动到出点”时，不要只看串口最后一行；要在每一级打时间戳：BootROM→ATF、ATF→U-Boot、U-Boot→kernel、kernel→init、init→radar-ingest ready。量产还要求 **A/B 槽都可启动、掉电可恢复、启动失败自动回退**。板级启动时间与签名链细节标 `guided`，以你的 BSP 与 SoC 安全手册为准。

### 设备树：描述硬件，不描述驱动

设备树（Device Tree）把“板上有哪些设备、地址、中断、时钟、引脚复用”从内核源码里拆出来。关键字段：`compatible`（匹配驱动）、`reg`（寄存器/地址空间）、`interrupts`/`interrupt-parent`（中断）、`clocks`/`clock-names`（时钟）、`pinctrl-*`（引脚复用）、`status`（启用/禁用）、`phy`/`phy-mode`（以太网 PHY）。

| 总线/设备 | 设备树里要写清 | 驱动/用户态对接 |
|---|---|---|
| SPI 雷达配置口 | SPI 控制器节点、片选、`spi-max-frequency`、中断、复位 GPIO | `spi_driver`，或用 `spidev` 仅做原型 |
| I2C | 总线频率、从地址、电源/复位 | `i2c_driver`，传感器/EEPROM/PMIC |
| CAN FD | 控制器节点、收发器、时钟、`bus-off` 恢复策略 | `can` + `can_fd`，SocketCAN `can0` |
| 以太网 | MAC、PHY 地址、`phy-mode`、时钟、MDIO | `stmmac`/厂商 MAC 驱动 + PHYLIB |
| IIO（IMU/ADC） | SPI/I2C 挂载、中断、触发 | `/sys/bus/iio/devices/iio:deviceN` |

**不要照抄 x86 的设备树**：x86 用 ACPI 枚举硬件，ARM 板用 DTB；把 PC 的 `pci`/ACPI 节点复制到 ARM SoC 不会匹配任何驱动。正确做法是读 SoC 的 TRM、板级原理图与内核 `Documentation/devicetree/bindings/`，先确认控制器基地址、中断号、时钟与 pinctrl 都由硬件决定。设备树可用 `dtc` 编译、用 `fdtdump`/`dtc -I dtb -O dts` 反编译核对（本机未执行，标 `guided`，需你的 BSP 产物）。

### 驱动模型与用户态接口

Linux 驱动的核心是“总线/设备/驱动”匹配：设备树节点生成 `device`，驱动注册 `platform_driver`/`spi_driver`/`i2c_driver`，`probe()` 申请资源、注册接口；失败要回滚。用户态接口按用途分：

| 接口 | 典型用途 | 关键点 |
|---|---|---|
| SocketCAN（`PF_CAN`） | CAN FD、UDS/ISO-TP、诊断网关 | `CAN_RAW`/`CAN_RAW_FD_FRAMES`；用 `can-utils` 验证；错误帧与 bus-off 要处理 |
| V4L2 | 摄像头/视频采集 | `/dev/videoX`、格式协商、MMAP/DMABUF、时间戳 |
| IIO | IMU/ADC/传感器 | `/sys/bus/iio/devices/`、trigger/buffer、采样率与时间戳 |
| `spidev` | 原型验证、低速调试 | 简单但不适合复杂量产设备；生产用内核驱动，避免用户态时序抖动 |
| sysfs / debugfs | 状态、配置、调试 | sysfs 是 ABI，字段不要随意改；debugfs 仅调试，不用于量产逻辑 |

**时间戳路径**：车载雷达/摄像头帧要带采集时间戳，不是“用户态收到时间”。CAN 可用硬件时间戳（视控制器与驱动），以太网用 `SO_TIMESTAMPING` + PHC，视频用 V4L2 buffer 时间戳。应用应保存“设备时间戳 + 域控时间戳 + 到达时间”三者，才能定位同步与传输问题。

### PREEMPT_RT、调度与隔离

标准 Linux 内核在中断、自旋锁、定时器路径上可能有不可抢占区间，导致毫秒级抖动。PREEMPT_RT 把大部分内核临界区改为可抢占，缩短最坏调度延迟；从 Linux 6.12 起，主线内核已包含 RT 抢占支持，是否启用取决于配置（以目标内核 `CONFIG_PREEMPT_RT` 与厂商 BSP 为准）。

本机检查：`uname -a` 显示 `PREEMPT_DYNAMIC`，这是 Ubuntu 通用内核的动态抢占模型，**不是** PREEMPT_RT 的证据；本机也没有做 RT 延迟测量。板级验证要确认：

- 内核配置确实是 `CONFIG_PREEMPT_RT=y`（或厂商 RT 内核），不是只有 `PREEMPT_DYNAMIC`。
- 用 `cyclictest`/自建定时器测**最坏**延迟，而不是平均延迟；记录负载、CPU 频率、温度与 IRQ 状态。
- 中断线程化、优先级与 CPU 亲和性配合；高优先级任务不跑在隔离核上，隔离核不跑普通进程。
- 关闭或限制会引入长时间关中断/页错误的路径；RT 线程启动前完成内存分配（`mlockall`）与页表预热。

### systemd 服务、容器与隔离

- **systemd**：用 unit 管理 radar-ingest、ptp4l、融合服务；配置 `Restart=`、`WatchdogSec=`、`CPUAffinity=`、`MemoryMax=`、`TimeoutStartSec=`。服务失败要能被监控与诊断，而不是静默重启。
- **cgroup v2**：本机 `findmnt -no FSTYPE /sys/fs/cgroup` 输出 `cgroup2`，说明内核使用统一层级；可对服务限制 CPU/内存/IO、统计资源。
- **容器**：用命名空间隔离文件系统/进程/网络，用 cgroup 限资源，用只读 rootfs 与最小 capability 降低攻击面。但容器**不是**功能安全隔离，也不给实时性保证；安全关键控制与兜底仍应在独立 MCU/RTOS 或经安全论证的分区中。
- **最小权限**：radar 进程仅需 CAP_NET_RAW（若用 raw socket）或普通 UDP/SocketCAN 权限；不要给 `CAP_SYS_ADMIN`。

### OTA 与 A/B 回滚

量产 OTA 的关键不是“把包解压到分区”，而是**可验证、可回滚、防掉电、防降级**：

```text
（以下流程为 guided，未在本机执行）
1. 下载 → 校验 manifest 签名（RSA/ECDSA）+ 镜像 SHA-256
2. 写入非活动槽（B），写后读回校验
3. 更新 bootloader 槽元数据：尝试启动 B，boot_count=1
4. 重启进入 B：启动成功则清计数；失败/看门狗超时则 boot_count++，超限回退 A
5. 版本与防回滚（anti-rollback）检查；失败保留旧槽与日志
```

- **RAUC**：基于 bundle、槽与 D-Bus 的嵌入式更新框架；**SWUpdate**：基于镜像描述与 handler 的更新框架。两者都只是工具，是否可靠取决于你的分区布局、签名、启动计数、看门狗与测试。
- **不要只解压不校验**：没有签名验证的 OTA 等于给攻击者留后门；没有写后校验会在掉电/坏块时留下半镜像；没有防回滚会让已修复漏洞被旧版本覆盖。
- **回滚测试**要覆盖：下载中断、写槽掉电、首次启动崩溃、看门狗复位、签名错误、空间不足、版本不兼容。

### 雷达接入守护进程的设计

推荐把 `radar-ingest` 做成事件驱动的小进程：

```text
（以下为结构示意，不是完整代码）
初始化：打开 can0/PF_CAN 或 UDP socket；设置 SO_TIMESTAMPING；
        预分配环形缓冲/共享内存；mlockall；绑定接收线程到指定 CPU。
主循环：poll/epoll 等待 → 收包 → 校验版本/长度/CRC/序号/时间戳
        → 查表记录丢帧与乱序 → 写入无锁队列 → 通知融合进程
旁路：  错误计数、温度/遮挡/校准状态 → 诊断/日志线程（低优先级）
健康：  心跳给 systemd Watchdog；长时间无帧 → 上报 DTC / 降级权重
```

**硬规则**：

- RT 收包线程里不写日志、不 `printf`、不做动态内存分配、不阻塞在磁盘/锁上；日志走旁路队列，由低优先级线程落盘。
- 用 `recvmmsg`/批量收包与预分配 buffer 降低系统调用与分配开销；但批量不能破坏最坏延迟目标，要测。
- 序号/时间戳不连续时，先区分“网络丢包”“应用丢弃”“传感器没发”；统计口径要能对上。
- 数据面与控制面分开：点云/目标走共享内存或零拷贝，配置/诊断走控制通道；避免一个大锁把两者串在一起。

### PTP/gPTP 与硬件时间戳

在域控侧，gPTP 用 `ptp4l`（协议栈）与 `phc2sys`（PHC 与系统时钟同步）实现；网卡/交换芯片要支持硬件时间戳。验证顺序：

1. `ethtool -T <iface>` 确认支持 `hardware-transmit`/`hardware-receive` 与 PHC；只有 `software-*` 说明时间戳精度受协议栈调度影响。
2. `ptp4l -i <iface> -m` 看主从选择、偏移与路径延迟；`phc2sys` 把 PHC 同步到 `CLOCK_REALTIME`。
3. 应用用 `SO_TIMESTAMPING` 取硬件 RX 时间戳，和 PHC 时间基准对齐；记录同步状态与最大偏移。
4. 交换机若是透明时钟/边界时钟，要确认其 gPTP 配置与车载 profile 一致；VLAN 与优先级也要匹配。

本机 `lo` 的实测见下节：只有软件时间戳、没有 PHC。这能验证工具链，不能验证车规硬件同步。

### 性能调优工具箱

| 目标 | 手段 | 注意 |
|---|---|---|
| 保留 CPU 给 RT 收包/融合 | 内核参数 `isolcpus=`、`nohz_full=`、`rcu_nocbs=`；或 cgroup cpuset | 隔离核不跑普通任务；要确认内核版本与 BSP 支持 |
| 进程绑核 | `taskset -c 2`、systemd `CPUAffinity=` | 别把收包线程和融合线程塞同一核；看 IRQ 是否也落该核 |
| 实时调度 | `chrt -f 80`、`SCHED_FIFO`/`SCHED_RR` | 需 `CAP_SYS_NICE`；优先级反转与饿死要分析 |
| 中断亲和性 | `/proc/irq/<n>/smp_affinity_list`、`irqbalance` 关闭 | 网卡多队列与 RSS 一起看；别把全部中断压到 CPU0 |
| 网卡调优 | `ethtool -L/-C/-G/-K`、队列数、合并中断 | 降低中断频率可能增加延迟；要测最坏值 |
| 性能分析 | `perf stat/record`、`ftrace`/trace-cmd、`bpftrace` | 生产内核可能限制 `perf_event_paranoid`/debugfs；用采样与 hook 前先确认权限 |
| 延迟测量 | `cyclictest`、自建 `clock_nanosleep` + 时间戳、硬件 GPIO 翻转 | 记录负载、温度、CPU 频率与最坏值，不只看均值 |

核心原则：**先量最坏路径，再优化占比最大的段**。用 Ch 30 的 cycle/时间预算表驱动，避免在 0.1 ms 的链路延迟上做微优化，却放过 25 ms 的雷达处理或 10 ms 的页错误。

## 底层机制：从网卡中断到融合进程

把一帧以太网雷达点云进入域控的路径拆开：

1. **PHY/MAC 收帧**：1000BASE-T1 PHY 把差分信号解成以太网帧，MAC 校验 FCS；支持硬件时间戳的网卡在收帧时记录 PHC 时间。
2. **DMA 写 RX ring**：MAC 把帧 DMA 到驱动预分配的描述符 buffer；驱动在 NAPI 轮询中取包，构造 `sk_buff`。
3. **协议栈**：IP/UDP 校验、VLAN 剥离、socket 队列；`SO_TIMESTAMPING` 把硬件时间戳随 `cmsg` 交给用户态。
4. **唤醒用户态**：`epoll`/`poll` 唤醒 radar-ingest；调度延迟取决于 CPU 隔离、优先级、内核抢占与 IRQ 线程化。
5. **应用处理**：校验帧头/CRC/序号，查表更新接收统计；把点云元数据与 payload 写入共享内存 ring，通知融合进程。
6. **融合与规划**：融合进程按时间戳对齐多传感器，做关联/跟踪；输出给规划控制。

每一跳都可能引入抖动：NAPI 轮询批量、软中断 CPU、socket 队列上限、页错误、内存分配、锁竞争、日志 I/O、CPU 频率调节。把它们逐段测量，才能回答“为什么偶发 50 ms 延迟”而不是猜。

## 实测：本机 Linux 基线

下面所有输出都在本机真实执行；换机器/换内核会变。它们用来建立“怎么查”的基线，不代表车规 SoC。

```bash
uname -a
lscpu | grep -E '^(Architecture|CPU\(s\)|On-line|Model name|Thread\(s\)|Core\(s\)|Socket\(s\))'
taskset -c 0 sh -c 'taskset -pc $$'
cat /sys/devices/system/cpu/isolated
cat /proc/sys/kernel/sched_rt_runtime_us
ip -V
ip -br link
perf --version
ethtool --version
chrt --version
```

```text
Linux devpc 7.0.0-44-generic #44-Ubuntu SMP PREEMPT_DYNAMIC Fri Nov  6 02:38:04 UTC 2026 x86_64 GNU/Linux
Architecture:                            x86_64
CPU(s):                                  8
On-line CPU(s) list:                     0-7
Model name:                              Intel(R) Core(TM) i7-7700 CPU @ 3.60GHz
Thread(s) per core:                      2
Core(s) per socket:                      4
Socket(s):                               1
CPU(s) scaling MHz:                      96%
pid 36835's current affinity list: 0

950000
ip utility, iproute2-6.19.0, libbpf 1.6.3
lo               UNKNOWN        00:00:00:00:00:00 <LOOPBACK,UP,LOWER_UP> 
enp2s0           DOWN           8c:ec:4b:68:93:03 <NO-CARRIER,BROADCAST,MULTICAST,UP> 
wlp3s0           UP             5c:ea:1d:aa:60:0b <BROADCAST,MULTICAST,UP,LOWER_UP> 
docker0          DOWN           fa:fb:eb:2a:a3:ce <NO-CARRIER,BROADCAST,MULTICAST> 
perf version 7.0.14
ethtool version 6.19
chrt from util-linux 2.41.3
```

读法：
- `PREEMPT_DYNAMIC` 只说明内核支持动态抢占模式；不是 `PREEMPT_RT`。`/sys/devices/system/cpu/isolated` 为空说明没有 `isolcpus`；`sched_rt_runtime_us=950000` 是默认 RT 带宽上限（每 1 s 周期内 RT 最多跑 950 ms，留 50 ms 给非 RT；以你的内核配置为准）。
- `taskset -c 0` 把进程亲和性限制在 CPU 0；输出里的 PID 每次不同，这是正常现象。
- `docker0` 存在说明装了 Docker；`enp2s0` DOWN、`wlp3s0` UP 是当前网络状态，与车载以太网无关。`ip`/`perf`/`ethtool` 版本只能证明工具可用，不能证明网卡支持 PTP 硬件时间戳。

继续查权限与设备：

```bash
perf stat -e context-switches true 2>&1 | head -3
cat /proc/sys/kernel/perf_event_paranoid
chrt -f 10 true 2>&1
ethtool -T lo
ls /dev/video* /dev/iio* /dev/spidev* 2>&1
ls /sys/bus/iio/devices 2>&1
grep -m1 PREEMPT /boot/config-$(uname -r)
findmnt -no FSTYPE /sys/fs/cgroup
ls /sys/kernel/tracing 2>&1
```

```text
Error:
No supported events found.
Access to performance monitoring and observability operations is limited.
4
chrt: failed to set pid 0's policy: Operation not permitted
Time stamping parameters for lo:
Capabilities:
	software-transmit
	software-receive
	software-system-clock
PTP Hardware Clock: none
Hardware Transmit Timestamp Modes: none
Hardware Receive Filter Modes: none
ls: cannot access '/dev/video*': No such file or directory
ls: cannot access '/dev/iio*': No such file or directory
ls: cannot access '/dev/spidev*': No such file or directory
ls: cannot access '/sys/bus/iio/devices': No such file or directory
CONFIG_PREEMPT_BUILD=y
cgroup2
ls: cannot open directory '/sys/kernel/tracing': Permission denied
```

这组输出给出四个结论：
1. **容器/非特权环境会挡住调优与观测**：`perf_event_paranoid=4`、无 `CAP_SYS_NICE`、debugfs 无权限。不是工具坏了，是权限与内核策略；生产域控要按最小权限授予 `CAP_PERFMON`/`CAP_SYS_NICE` 或使用受控的 trace 服务。
2. **本机没有摄像头/IIO/spidev 设备**：不能在这里验证 V4L2/IIO/SPI 驱动；相关板级步骤只能标 `guided`，用真实 DTB 与硬件复验。
3. **`lo` 只有软件时间戳、无 PHC**：能看到 `SO_TIMESTAMPING` 的软件路径，但无法验证硬件时间戳；车规板要用 `ethtool -T eth0` 确认 PHC 与硬件收发时间戳。
4. **`cgroup2` 已启用**：可以演示资源隔离与统计；具体到板级 systemd/容器策略仍需在目标 rootfs 复验。
**板级 guided 命令（本机未执行）**：`ethtool -T eth0`（应出现 `hardware-transmit`/`hardware-receive` 与 `PTP Hardware Clock`）、`ptp4l -i eth0 -m`、`phc2sys -s eth0 -c CLOCK_REALTIME -m`、`cyclictest -m -p 80 -i 200 -h 400 -D 1h`。它们的输出必须来自目标板，不能拿本机 `lo` 的结果替代。

## 对比与取舍

| 选择 | 得到什么 | 代价/边界 | 适用 |
|---|---|---|---|
| Yocto | 可复现、可裁剪、许可证与 SDK 完整 | 学习曲线、构建时间长、BSP 维护成本 | 量产车载 Linux |
| Buildroot | 简单、镜像小、上手快 | 生态/包管理与长期维护弱 | 原型、资源受限设备 |
| Ubuntu/Debian | 工具全、开发快 | 镜像大、升级与裁剪不可控 | 研发台架、PoC |
| 内核驱动 | 时序可控、可做 DMA/PHY/时间戳 | 开发与验证成本高 | 量产外设 |
| `spidev` | 快速验证 | 用户态时序抖动、难做错误恢复 | 原型/调试 |
| PREEMPT_RT | 缩短最坏调度延迟 | 调试复杂、驱动需适配、吞吐可能下降 | 软实时控制/采集 |
| 独立 MCU/RTOS | 硬实时与安全兜底 | 多一套固件与 IPC | 安全关键控制 |
| A/B OTA | 掉电可回滚 | 双倍存储、启动逻辑复杂 | 量产域控 |
| 容器隔离 | 部署快、依赖隔离 | 不是安全认证、不保实时 | 非安全应用/工具 |

## 踩雷集锦

1. **照抄 x86 设备树/ACPI** → x86 用 ACPI 枚举，ARM 用 DTB + bindings；节点地址、中断、时钟、pinctrl 必须来自 SoC TRM、原理图和 `Documentation/devicetree/bindings/`，否则 `probe()` 根本不匹配。
2. **在 RT 路径里写日志/`printf`** → 标准 I/O 可能阻塞在锁、终端或磁盘上，一次日志就能把 1 ms 收包线程拖成几十毫秒；RT 路径只做校验与入队，日志走旁路低优先级线程。
3. **中断全绑 CPU0** → 收包、定时器、USB/存储中断挤在一个核，隔离核又没配置好；要结合 `/proc/irq/*/smp_affinity_list`、网卡多队列与 `isolcpus` 让 IRQ、RT 线程、普通任务分开。
4. **打了 RT 补丁就以为没有尖峰** → RT 只缩短内核不可抢占区，不消除页错误、内存分配、锁竞争、频率调节、DMA 抖动与驱动关中断；要用 `cyclictest` 在满载、温度与真实中断下测最坏值。
5. **OTA 只解压不校验** → 没有签名校验、写后回读、启动计数与防回滚，掉电/坏块/攻击都能让域控变砖或被降级到有漏洞版本；A/B 的每次状态转换都要可恢复并测试。

## 进阶：再往深一层

- **实时性证明**：PREEMPT_RT + `cyclictest` 只给测量，不给证明；功能安全要对最坏执行时间、中断禁用区间、DMA 延迟与共享内存竞争做分析，并用硬件看门狗/独立安全岛兜底。
- **设备树叠加与动态硬件**：overlay 可描述可选摄像头/雷达子板，但启动期探测、电源时序与 probe 顺序仍要确定；复杂板级尽量固定 DTB，避免量产依赖运行时猜测。
- **零拷贝与内存带宽**：从网卡 DMA 到共享内存再到 GPU/NPU，拷贝次数、cache 一致性（DMA 非一致性 SoC 的 clean/invalidate）与内存带宽 QoS 决定最坏延迟；先画数据路径再优化。
- **时间同步层级**：PHC、系统时钟、应用时间基准、传感器内部时间戳要建层级；gPTP 同步的是网络节点，传感器采样时钟仍需自身校准与时间戳映射。
- **安全启动与更新**：从 BootROM 到 U-Boot 到内核/rootfs 的每级验签、密钥吊销、A/B 元数据防篡改与 HSM 密钥保护；OTA 安全要覆盖供应链与签名服务，不只是设备端代码。
- **可观测性**：ftrace/perf/bpftrace 与车载日志/诊断的边界；量产要控制采样开销并保护隐私，出问题时能打开受控的诊断模式并带上时间戳。

## 动手练习

1. 画出一块假想雷达域控板的启动链与数据链，标出 BootROM、ATF、U-Boot、kernel、systemd、radar-ingest、融合进程；写出每级失败时谁负责回退。
2. 为一个 SPI 连接的 IMU 或雷达配置口写设备树节点草图（不要求编译），列出 `compatible`、`reg`、`interrupts`、`spi-max-frequency`、pinctrl 与电源/复位 GPIO；说明为什么不能复制 x86 ACPI 表。
3. 设计 `radar-ingest` 的线程/队列模型：收包、融合、日志、诊断线程的优先级、绑核与队列类型；说明哪些路径禁止阻塞。
4. 用本机命令验证：`taskset -c 0` 绑核是否生效、`chrt` 为什么失败、`perf` 为什么不能采样、`ethtool -T lo` 能看到什么；把每条输出解释成“权限/内核/硬件”哪一类限制。
5. （guided）在目标板执行 `ethtool -T eth0`、`ptp4l -i eth0 -m`、`cyclictest`，记录硬件时间戳能力、PTP 偏移与 RT 最坏延迟；把输出与本章本机基线对比。
6. 设计 A/B OTA 的失败矩阵：下载中断、写槽掉电、启动崩溃、看门狗复位、签名错误、版本回滚、空间不足；每个场景写预期行为与验证方法。
7. （可选，guided）在有 `vcan` 权限的机器上验证 SocketCAN：`sudo ip link add dev vcan0 type vcan`、`sudo ip link set vcan0 up`、用 `cansend`/`candump` 收发，结束后 `sudo ip link del vcan0`。本章未在本机执行这些需要 sudo 的命令。

## 本章重点整理

- BSP = bootloader + ATF + kernel + DTB + rootfs + 工具链；Yocto 用 layer/recipe/machine/image 组织，强调可复现与可追溯。
- 启动链：BootROM → ATF → U-Boot → kernel → rootfs/systemd；A/B 与启动计数让 OTA 可回退。
- 设备树描述硬件（`compatible`/`reg`/`interrupts`/`clocks`/pinctrl），驱动通过匹配 probe；x86 的 ACPI 经验不能照搬。
- 用户态接口按场景选：SocketCAN、V4L2、IIO、sysfs；`spidev` 适合原型，量产复杂设备用内核驱动。
- PREEMPT_RT 缩短内核不可抢占区，但不是万能药；最坏延迟靠隔离、绑核、IRQ 亲和、无阻塞 RT 路径与实测。
- 雷达接入守护进程：预分配、无锁队列、校验/时间戳、旁路日志、看门狗与诊断。
- 本机实测：`PREEMPT_DYNAMIC`、无 isolcpus、`chrt` 无权限、`perf_event_paranoid=4`、`lo` 无 PHC、无视频/IIO 设备；这些都标明了边界。
- OTA 必须签名校验、写后校验、启动计数、防回滚与掉电测试；只解压不校验不可接受。

## 自我检核

- [ ] 不看图，能讲清 BootROM→ATF→U-Boot→kernel→systemd 每一级做什么、失败谁兜底吗？
- [ ] 设备树里的 `compatible`、`reg`、`interrupts`、pinctrl 分别解决什么问题？为什么不能把 x86 ACPI 表复制过来？
- [ ] SocketCAN、V4L2、IIO 的用户态入口各是什么？为什么量产复杂设备不建议用 `spidev`？
- [ ] 为什么 RT 收包线程里不能 `printf`/写日志？你会把日志放在哪一层？
- [ ] 本机 `chrt` 失败与 `perf` 失败分别是哪类限制？在生产域控上怎么合规地打开？
- [ ] `PREEMPT_DYNAMIC` 与 `PREEMPT_RT` 有什么区别？怎么验证目标板真的启用了 RT？
- [ ] `ethtool -T lo` 的输出说明了什么？车规板要看到什么才算支持硬件时间戳？
- [ ] A/B OTA 的启动失败回退流程是什么？你会测哪些掉电/签名字场景？
- [ ] `radar-ingest` 如何检测丢帧并区分网络丢包、应用丢弃与传感器没发？

## 延伸阅读

- **Linux 内核文档 — `Documentation/admin-guide/rt/` 与 `Documentation/driver-api/`**：前者读 PREEMPT_RT 的配置、延迟来源与限制，后者读驱动模型与 DMA/内存屏障相关章节；对应本章 PREEMPT_RT 与驱动机制；前提是了解内核调度与中断基本概念。官方入口：<https://www.kernel.org/doc/html/latest/>。
- **Devicetree Specification（devicetree.org）**：读设备树结构、节点属性与中断/时钟绑定章节；对应本章设备树与驱动匹配；前提是知道寄存器、中断与总线的基本概念。官方入口：<https://www.devicetree.org/>。
- **Yocto Project Documentation**：读 “Overview and Concepts” 与 “BSP Developer’s Guide” 中 layer/machine/recipe 章节；对应本章 Yocto/BSP 小节；前提是能读 Makefile/CMake 与基本交叉编译流程。官方入口：<https://docs.yoctoproject.org/>。
- **Linux 内核文档 — `Documentation/networking/can.rst` 与 SocketCAN 工具文档**：读 SocketCAN 帧格式、`CAN_RAW_FD_FRAMES`、错误帧与接口配置；对应本章雷达 CAN FD 接入；前提是懂 Linux socket 与网络接口。
- **RAUC 与 SWUpdate 官方文档**：读 bundle/镜像描述、签名校验、槽与启动计数章节；对应本章 A/B OTA；前提是了解分区、引导器与嵌入式升级基本流程。

→ [Ch 35 面试、系统设计与项目叙事](./35-interview-and-system-design.md)
