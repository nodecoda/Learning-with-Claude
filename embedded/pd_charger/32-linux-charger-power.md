# Ch 32 — Linux 充电与电源管理：power_supply、charger、fuel gauge、thermal 与 DT/ACPI

> **目标**：沿一条真实充电功率路径理解 Linux 电源栈：PD 合同如何变成输入功率/电流上限，charger IC 如何执行输入限流与 CC/CV，fuel gauge 如何提供 OCV/SOC/温度，thermal 如何做折返与截止，`power_supply` 如何把这些状态暴露给用户态，以及 DT/ACPI 如何把板级拓扑交给驱动。重点掌握单位与边界：`voltage_now` µV、`current_now` µA、`temp` 0.1°C（以 ABI 文档为准）。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，标准库）；脚本 [`code/32_linux_charger.py`](./code/32_linux_charger.py)，电池/功率级模型来自 [`code/charger_power.py`](./code/charger_power.py)。脚本是**概念模型**，不访问真实内核接口；节点名、属性实现、DT binding、ACPI 方法都随内核/驱动/平台变化，均需目标机核实（`guided`）。

## 为什么需要这个？

Linux 充电问题最容易混淆三件事：**谁在控制、谁在测量、谁在展示**。

- PD/TCPM 只协商出一个供电合同（如 20V/3.25A）和 VBUS 能力，它不自动决定电池充多少安；
- charger IC 执行输入限流、CC/CV、终止、看门狗和硬件保护，可能是独立芯片，也可能集成在 PMIC；
- fuel gauge 测电池电压/电流/温度/SOC，可能和 charger 是同一颗芯片，也可能走另一条 I2C；
- `power_supply` 是 Linux 的统一展示/控制接口，但 mainline 并没有一个“万能充电策略”；策略可能在 charger 硬件、驱动、EC 固件或用户态守护进程里；
- thermal 框架可以观测温度并触发 cooling/降额，但真正的硬件 OTP 必须独立于 Linux 策略存在。

如果只会背 `voltage_now`/`current_now`，现场就会出现这些问题：PD 已经 20V，为什么只充 2A？为什么 `BAT0` 显示 47°C 但 charger 结温更高？为什么改了 `constant_charge_current_max` 电流没变？为什么 DT 里写了 `monitored-battery` 却没关联上？本章用可复算的模型把“合同 → 输入上限 → 电池电流 → 热折返 → sysfs 单位”串起来。

## 先建立直觉

先看数据流，再看四条控制回路：

```text
  AC/DC 或 USB-C VBUS
        │
        ├─[PD/TCPM 合同: 5V/9V/15V/20V, Ilim]──┐
        │                                      ▼
        │                         ┌──────────────────────────┐
        │                         │ Charger IC (buck/boost)  │──VBAT/IBAT──▶ Battery
        │                         │ 输入限流/CC-CV/终止/看门狗 │◀──I2C/ADC──── Fuel Gauge
        │                         └───────────┬──────────────┘                │
        │                                     │ Tj/IRQ                        │ OCV/SOC/Temp
        ▼                                     ▼                               ▼
  power_supply(USB/MAINS)           thermal framework              power_supply(BATTERY)
  online/voltage_now/current_now    zone trips / cooling                capacity/temp/status
        │                                     │                               │
        └──────────────▶ Charging Policy（内核驱动或用户态守护进程）◀──────────┘
                                   │
                                   ▼  sysfs / uevent / 日志 / 调试节点
```

四条回路：

1. **输入回路**：PD 合同给 VBUS 和最大电流；系统还要减去 CPU/屏幕等负载，再考虑 charger 效率，才得到可给电池的功率。
2. **充电回路**：charger IC 用 CC 恒流把电池拉到设定电压，再切 CV 恒压，电流衰减到终止阈值；电池内阻会让端电压高于 OCV。
3. **测量回路**：fuel gauge 通过电压/电流/温度估算 OCV 和 SOC，向 `power_supply` 上报 `capacity`、`voltage_now`、`current_now`、`temp`。
4. **热回路**：温度超过阈值后，策略降低充电电流；更高温度直接截止。热来源可能是电池、PCB、charger 结温或环境，不能混成一个数。

一个关键换算式：

```text
P_avail_to_battery ≈ η × P_input - P_system
I_charge_limit     ≈ P_avail_to_battery / V_battery
```

这也是为什么 15V/3A 和 20V/3.25A 在模型里都能跑满 3A 充电，而 5V/3A 只能给 2A：瓶颈是**功率**，不是 PD 合同里的电流数字本身。

## 核心：运行脚本与真实输出

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/pd_charger/code/32_linux_charger.py
```

本机真实输出（2026-12-23，Python 3.14.4；与 `.scratch/pd_samples/group4.txt` 的 32 段一致）：

```text
== 1. Linux 充电数据流（概念模型） ==
  AC/DC 或 USB-C VBUS
        │
        ├─[PD/TCPM 合同: 5V/9V/15V/20V, Ilim]──┐
        │                                      ▼
        │                         ┌──────────────────────────┐
        │                         │ Charger IC (buck/boost)  │──VBAT/IBAT──▶ Battery
        │                         │ 输入限流/CC-CV/终止/看门狗 │◀──I2C/ADC──── Fuel Gauge
        │                         └───────────┬──────────────┘                │
        │                                     │ Tj/IRQ                        │ OCV/SOC/Temp
        ▼                                     ▼                               ▼
  power_supply(USB/MAINS)           thermal framework              power_supply(BATTERY)
  online/voltage_now/current_now    zone trips / cooling                capacity/temp/status
        │                                     │                               │
        └──────────────▶ Charging Policy（内核驱动或用户态守护进程）◀──────────┘
                                   │
                                   ▼  sysfs / uevent / 日志 / 调试节点

== 2. power_supply class 角色（概念） ==
  USB/MAINS   适配器/端口供电能力与在线状态                    关键属性：online, voltage_now, current_now, usb_type
  BATTERY     电池状态与电量计结果                         关键属性：status, capacity, voltage_now, current_now, temp
  charger IC  驱动常注册充电器对象或通过 USB/MAINS 汇总         关键属性：status, charge_type, constant_charge_current_max
  thermal     独立 thermal zone / cooling device 与 charger 联动 关键属性：/sys/class/thermal/ 下 zone 名 platform-specific
  注意：/sys/class/power_supply/ 是稳定类目录；节点名/属性实现依驱动，未实测均 guided。

== 3. 输入功率上限映射（PD 合同 -> 可充电电流，教学效率 90%，系统负载 5W） ==
  5V/3A      15.0W -> I_charge<=2000mA (PD input power limit (15W))
  9V/2A      18.0W -> I_charge<=2650mA (PD input power limit (18W))
  15V/3A     45.0W -> I_charge<=3000mA (full CC)
  20V/3.25A  65.0W -> I_charge<=3000mA (full CC)

== 4. 常温 25C 充电（20% SOC, 5000mAh, 4.2V/3A CC-CV） ==
  step=  0 mode=CC        soc= 21.0% i=3000mA v_term=3492mV T=29.5C (full CC)
  step= 59 mode=CV        soc= 80.0% i=3000mA v_term=4200mV T=40.0C (full CC)
  final: soc=97.46% mode=CV steps=100 T=27.3C P_out=1.73W

== 5. 高温 38C 热折返充电（同一电池/策略） ==
  step=  0 mode=CC        soc= 21.0% i=3000mA T=42.5C (full CC)
  step=  1 mode=CC        soc= 21.9% i=2550mA T=45.0C (thermal derate (42.5C))
  step=  2 mode=CC        soc= 22.6% i=2150mA T=46.1C (thermal derate (45.0C))
  step=  3 mode=CC        soc= 23.2% i=1950mA T=46.6C (thermal derate (46.1C))
  step=  4 mode=CC        soc= 23.8% i=1850mA T=46.8C (thermal derate (46.6C))
  step=  5 mode=CC        soc= 24.4% i=1850mA T=46.9C (thermal derate (46.8C))
  step=  6 mode=CC        soc= 25.1% i=1800mA T=47.0C (thermal derate (46.9C))
  step=  7 mode=CC        soc= 25.6% i=1800mA T=47.0C (thermal derate (47.0C))
  step= 96 mode=CV        soc= 79.0% i=1800mA T=47.0C (thermal derate (47.0C))
  final: soc=80.85% mode=CV steps=100 T=47.0C

== 6. 高温 58C 截止保护 ==
  steps=20 final_mode=CC i=0mA limit=0mA reason=thermal cutoff (58.0C >= 55C)

== 7. power_supply 快照（概念映射） ==
  /sys/class/power_supply/<usb>/    (节点名 guided)  type=USB status=Charging online=1 voltage_now=20000000 current_now=419000 usb_type=PD
  /sys/class/power_supply/<battery>/ (节点名 guided) type=BATTERY status=Charging capacity=51 voltage_now=3761000 current_now=1800000 temp=470
  说明：voltage_now 单位 µV、current_now 单位 µA、temp 单位 0.1°C（ABI 文档）；实际属性名与单位以目标内核驱动为准（guided）

== 8. DT / ACPI 概念片段（property 名/方法随 binding 与平台变化, guided） ==
  /* Device Tree 示意：实际 compatible/reg/interrupts 以目标板 DT 与 binding 文档为准 */
  charger@6b {
      compatible = "<vendor>,<charger>";   /* 占位，需核对 binding */
      reg = <0x6b>;
      interrupts = <...>;                  /* GPIO/IRQ 由板级决定 */
      monitored-battery = <&battery>;      /* 常见 power_supply 关联方式之一（以 binding 为准） */
  };
  ACPI 平台：AC adapter / battery 由 ACPI AC/Battery 驱动暴露；充电 IC 可走 I2C/ACPI 设备节点，
  控制充电的 _DSM/厂商 method 因平台而异，需查 DSDT/SSDT 与厂商文档（guided）。

== 9. 结论 ==
Linux 充电 = power_supply 统一暴露 + charger IC/fuel gauge/thermal 协作 + 策略层限流。
调试顺序：确认 PD 合同 -> 输入限流 -> charger 寄存器/状态 -> gauge/thermal -> 策略日志（guided）。
```

### 怎么读这段输出

**1. 输入限流映射：先减系统负载，再按电池电压换算**

脚本 `ChargerPolicy.current_limit()` 的逻辑是：`p_avail = max(0, contract_w × 0.90 - 5.0)`，再算 `I = p_avail / 4.2V`，向下取整到 50mA，最后封顶 3000mA。逐项复算：

| 合同 | 合同功率 | 减系统负载并计 90% 效率 | 折算到 4.2V 后取整 | 最终限流 |
|---|---:|---:|---:|---:|
| 5V/3A | 15.0W | 13.5 - 5 = 8.5W | 2023 → 2000mA | **2000mA** |
| 9V/2A | 18.0W | 16.2 - 5 = 11.2W | 2666 → 2650mA | **2650mA** |
| 15V/3A | 45.0W | 40.5 - 5 = 35.5W | 8452 → 封顶 | **3000mA** |
| 20V/3.25A | 65.0W | 58.5 - 5 = 53.5W | 12738 → 封顶 | **3000mA** |

这里的 `I_charge` 是**电池侧充电电流上限**，不是 VBUS 输入电流。20V/3.25A 合同的 VBUS 输入电流上限由 PD 合同/充电器输入限流决定；电池侧还要经过 charger 效率和系统负载折算。真实系统还会考虑适配器电流能力、输入电容、线缆压降和动态系统负载。

**2. 25°C：100 步得到 97.46%，不是“电池只能充到 97.46%”**

电池是 5000mAh、20% SOC、4.2V/3A、内阻 80mΩ；每步 60s，100 步共 6000s（约 100 分钟）。模型：

- 初始 OCV = 3000 + 1200 × 20% = 3240mV；CC 端电压 = 3240 + 3A × 80mΩ = 3480mV，低于 4.2V，所以先 CC；
- `step=59` 时 CC 端电压接近 4.2V，进入 CV；此后电流按 `(4.2V - OCV) / R_internal` 衰减；
- `step=99` 结束时 SOC=97.46%，电流约 412mA（脚本内部行），仍高于 300mA 终止阈值（`i_cc_ma / 10`），因此没有自然进入 `DONE`。如果继续迭代，模型会继续充到 100% 并终止；
- 温度曲线用一阶热模型：`T_next = T + (T_ambient + 5 × I_A - T) × 0.3`。CC 阶段 3A 时目标温度 40°C，CV 电流下降后温度回落到 27.3°C。

所以 97.46% 是**固定 100 步窗口的截断结果**，不是电池化学上限。这个区别在真实系统里同样重要：`capacity` 的 100% 可能是 gauge 的 SOC 估算/满充学习结果，不等同于电芯已经完全截止。

**3. 38°C：热折返稳定在约 1800mA、47.0°C**

38°C 环境下，模型先以 3A 起步；第一步结束温度到 42.5°C，超过 `temp_warn_c=40°C`，下一步开始折返。折返公式：

```text
frac = (55 - T) / (55 - 40)
I_lim = 500 + frac × (3000 - 500)   // 结果向下取整到 50mA
```

当温度趋近 47.0°C 时，`frac = (55-47)/(55-40) = 8/15 ≈ 0.533`，`I_lim ≈ 500 + 0.533×2500 ≈ 1833mA`，向下取整为 **1800mA**。此时热模型目标温度是 `38 + 5×1.8 = 47.0°C`，刚好形成平衡点。因此输出稳定在 1800mA/47.0°C，100 步后 SOC 只有 80.85%。这不是“充电器坏了”，而是热策略把电流限制在可持续水平。

**4. 58°C：截止，但这不是完整的 OTP 实现**

`temp_c >= 55°C` 时 `current_limit()` 直接返回 0mA，所以 58°C 输出 `i=0mA`、`limit=0mA`、`reason=thermal cutoff`。注意模型仍然每步返回 `mode=CC`，没有锁存故障，也没有把 `status` 改成 `Not charging`；它只是策略函数返回 0。真实产品必须把热截止做成硬件/固件双层保护：charger OTP、电池 NTC、PCB 热敏电阻与软件折返各自有阈值和恢复条件，不能只依赖一个可被卡死的 Linux 策略进程（`guided`）。

**5. `power_supply` 快照：先换算单位，再看语义**

第 7 段 mid 时刻对应 38°C 折返中段。按 ABI 默认单位换算：

- USB：`voltage_now=20000000` µV = **20.0V**；`current_now=419000` µA = **0.419A**；`usb_type=PD`，`online=1`。
- Battery：`capacity=51` = **51%**；`voltage_now=3761000` µV = **3.761V**；`current_now=1800000` µA = **1.8A**；`temp=470` 个 0.1°C = **47.0°C**。
- 这里的 USB 电流是按电池侧功率 `P_out / 0.90 / 20V` 折算的概念值，没有加 5W 系统负载，也不是从真实 ADC 读到的 IBUS；真实 `power_supply` 应由 charger 驱动按硬件测量/寄存器上报。

## 底层机制：power_supply、charger、gauge 与 thermal

### 1. `power_supply` 不是“充电算法”，而是统一设备接口

内核入口在 `include/linux/power_supply.h` 与 `drivers/power/supply/`。驱动用 `struct power_supply_desc` 描述属性、类型和回调，通过 `power_supply_register()` / `devm_power_supply_register()` 注册；属性读写走 `get_property` / `set_property`，状态变化调用 `power_supply_changed()` 触发 uevent/轮询。用户态看到：

```text
/sys/class/power_supply/<name>/
  type          BATTERY / USB / MAINS / USB_PD ...
  status        Charging / Discharging / Not charging / Full
  online        USB/MAINS 是否在线（0/1/2，2 表示 programmable）
  usb_type      SDP / DCP / CDP / C / PD / PD_PPS ...
  voltage_now   微伏（µV）
  current_now   微安（µA；电池 Negative 表示放电、Positive 表示充电）
  capacity      电池百分比（0–100）
  temp          0.1°C
```

边界要分清：

- `type=USB` 表示这是一个 USB 供电对象；`usb_type=PD` 表示当前连接类型是 PD。两者不是同一个字段，脚本里 `type=USB ... usb_type=PD` 正是这个组合。
- `online` 的 ABI 取值是 0/1/2（Offline / Online Fixed / Online Programmable）；PPS 等可编程电源可能表现为 programmable，具体看驱动。
- ABI 还定义了 `input_current_limit`（µA）、`input_voltage_limit`（µV）、`input_power_limit`（µW）等输入限制属性；文档倾向优先用功率限制，不能解决时再用电流/电压限制。并非所有 charger 驱动都实现全部属性。
- `power_supply` 的 `temp` 对电池是 TBAT，对 USB 供电对象通常是 IC 内部温度（例如 Tj）；不要把两者混为一个“系统温度”。
- `status`/`capacity` 等属性由驱动/固件给出；`power_supply` 核心负责展示和通知，不自动实现 CC/CV 或热折返。

### 2. charger IC：执行输入限流、CC/CV、终止与保护

charger IC（buck/boost 或带电源路径的 charger）通常承担：

- 输入限流（IINDPM/输入电流限制）和输入电压跌落保护（VINDPM）；
- 电池 CC/CV 环路、充电终止、预充、看门狗、热调节；
- 电源路径管理：系统负载优先、电池补电/充电切换；
- 中断上报（插拔、故障、状态变化）和寄存器状态。

Linux 驱动一般通过 I2C/SPI + regmap 配置这些参数，把 `INPUT_CURRENT_LIMIT`、`CONSTANT_CHARGE_CURRENT_MAX`、`CHARGE_TYPE`、`STATUS` 等映射为 `power_supply` 属性，并在 IRQ 中更新/调用 `power_supply_changed()`。脚本把“charger IC”列成 `power_supply` 角色是一种功能归类；mainline 的 `enum power_supply_type` 并没有独立的 `CHARGER` 类型， charger 驱动通常注册为 `BATTERY` 或配合 `USB`/`MAINS` 供电对象出现（具体看驱动和平台）。

### 3. fuel gauge：OCV、内阻与 SOC

fuel gauge 测 `VBAT`、`IBAT`、`TBAT`，通过 OCV 曲线、库仑计数、内阻补偿和温度修正估算 SOC。脚本用最简单的线性 OCV 和固定 80mΩ 内阻：

```text
OCV = 3000mV + (4200mV - 3000mV) × SOC%
V_terminal = OCV + I_charge × R_internal
```

这能解释两个现场现象：

- 大电流时端电压高于 OCV，所以“电压到了 4.2V”不代表 OCV 到了 4.2V，CV 阶段电流会逐步下降；
- 温度变化会改变内阻和可用容量，真实 gauge 需要温度补偿和满充/空电学习，不能直接照搬线性模型。

gauge 可能作为独立 `power_supply`（`type=BATTERY`）注册，也可能由 charger 驱动合并上报；同一块板子上出现多个 battery 节点时，先确认谁代表电芯、谁代表 charger 侧估算、谁只是测试节点。

### 4. thermal framework：观测、trip、cooling 与策略的分工

thermal 框架入口在 `drivers/thermal/` 和 `include/linux/thermal.h`；常见对象是：

- **thermal zone**：一个温度传感器（电池、PCB、charger、SoC），暴露 `/sys/class/thermal/thermal_zoneN/{type,temp,trip_point_*}`；
- **cooling device**：可被降频/降流/关断的执行器，例如 charger 限流、CPU cooling、风扇；
- **trip point + governor**：温度越过 trip 后，governor 调整 cooling state；
- **绑定关系**：通过 thermal core 的 cooling map/绑定接口把 zone 与 cooling device 关联（具体 API 随内核版本变化）。

对本课充电器模型要注意一个关键差异：脚本的 `temp_c` 是电池温度模型（`ambient + 5×I_A`，一阶滞后），它驱动 `ChargerPolicy` 的 40°C 折返/55°C 截止；`PowerStage.operate()` 另外算出的 `tj_c` 只在行数据中保留，**没有反馈进策略**。真实系统往往同时有电池 NTC、charger Tj、PCB 温度，三者阈值和响应速度不同；设计时要明确“哪个温度控制哪条限制”，不能让一个传感器名字模糊掉所有热保护。

### 5. DT 与 ACPI：把板级拓扑交给驱动

**Device Tree（DT）** 的典型形态是：charger 挂在 I2C 下，电池/电量计作为另一个节点，通过 phandle 关联。脚本里的片段是**占位示意，不能直接编译**：

```dts
/* 占位示意：compatible/reg/interrupts 必须替换为真实 binding 与板级值 */
charger@6b {
    compatible = "<vendor>,<charger>";   /* 占位，需查具体 binding */
    reg = <0x6b>;
    interrupts = <...>;                  /* GPIO/IRQ 由板级决定 */
    monitored-battery = <&battery>;      /* power_supply core 的常用关联方式之一 */
};
```

`monitored-battery` 在 `power_supply` 核心中由 `power_supply_get_battery_info()` 解析，指向电池节点；但 charger 节点自身的 `compatible`、必需属性、IRQ 类型、电池节点属性（容量、电压、温度曲线等）都以具体驱动 binding 为准。没有 binding 文档支持的属性不能凭“看起来合理”写进 DT。

**ACPI 平台**通常由 ACPI AC/Battery 驱动暴露 AC adapter 和 battery（`_PSR`、`_BIF`/`_BIX` 等标准方法），充电 IC 可能作为 I2C/ACPI 设备出现，而控制充电的 `_DSM` 或厂商 method 属于平台实现，不是通用标准。排查时用 `acpidump` + `iasl -d` 反编译 DSDT/SSDT（工具可用性依环境），再对照厂商文档和驱动源码；不要把某个厂商的 `_DSM` 当成所有 ACPI 平台都支持。

## 进一步用法：参数实验与目标机调试

### 1. 复算不同环境温度（真实输出）

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python - <<'PY'
import sys, runpy
sys.path.insert(0, "embedded/pd_charger/code")
m = runpy.run_path("embedded/pd_charger/code/32_linux_charger.py", run_name="model")
for ambient in (25.0, 38.0, 45.0, 58.0):
    r = m["simulate"](ambient, contract_w=65.0)
    last = r.rows[-1]
    print(f"ambient={ambient:.0f}C steps={len(r.rows)} soc={last['soc']}% "
          f"mode={last['mode']} i={last['i_ma']}mA T={last['temp_c']}C "
          f"limit={last['limit_ma']}mA")
PY
```

本机真实输出（2026-12-23）：

```text
ambient=25C steps=100 soc=97.46% mode=CV i=412mA T=27.3C limit=3000mA
ambient=38C steps=100 soc=80.85% mode=CV i=1800mA T=47.0C limit=1800mA
ambient=45C steps=100 soc=59.4% mode=CC i=1150mA T=50.8C limit=1150mA
ambient=58C steps=100 soc=20.0% mode=CC i=0mA T=58.0C limit=0mA
```

这条实验线说明：环境温度升高时，策略把电流压到“热平衡电流”，所以 SOC 增长明显放慢；58°C 下电流为 0，SOC 停在 20%。如果把 `contract_w` 改成 15W，可再看到输入功率上限和热限制谁先成为瓶颈。

### 2. 目标机调试顺序（guided）

按“上游合同 → 输入限制 → charger → gauge/thermal → 策略”查，不要从电池节点一路猜：

```bash
# 1) PD 合同/USB 供电对象（节点名先 ls 再读）
ls /sys/class/power_supply/
cat /sys/class/power_supply/<usb>/type
cat /sys/class/power_supply/<usb>/online
cat /sys/class/power_supply/<usb>/usb_type
cat /sys/class/power_supply/<usb>/voltage_now
cat /sys/class/power_supply/<usb>/current_now

# 2) 输入/充电限制（属性存在性依驱动）
cat /sys/class/power_supply/<usb>/input_current_limit 2>/dev/null
cat /sys/class/power_supply/<usb>/input_power_limit 2>/dev/null
cat /sys/class/power_supply/<battery>/constant_charge_current_max 2>/dev/null

# 3) 电池/gauge
cat /sys/class/power_supply/<battery>/status
cat /sys/class/power_supply/<battery>/capacity
cat /sys/class/power_supply/<battery>/voltage_now
cat /sys/class/power_supply/<battery>/current_now
cat /sys/class/power_supply/<battery>/temp

# 4) thermal 与日志
ls /sys/class/thermal/
for z in /sys/class/thermal/thermal_zone*; do echo "$z $(cat $z/type 2>/dev/null) $(cat $z/temp 2>/dev/null)"; done
dmesg | grep -iE 'charger|battery|fuel|thermal|power_supply|tcpm'
udevadm monitor -p -s power_supply
```

本机核实：`/sys/class/power_supply/` 为空，无法验证真实 charger/battery 属性；`/sys/class/thermal/` 存在当前环境的 thermal zone，但不是目标板的 charger/电池热区。因此这些命令是目标机核实步骤；节点名、属性是否存在、单位实现都以目标内核为准（`guided`）。

## 对比与取舍

### 1. 输入功率限制 vs 输入电流限制 vs 充电电流限制

| 限制 | 作用点 | 典型单位/属性 | 何时成为瓶颈 |
|---|---|---|---|
| PD 合同功率 | VBUS 输入 | `voltage_now`/`current_now`、协议 PDO | 低功率适配器、5V/9V 档位 |
| 输入电流限制 | charger 输入侧 | `input_current_limit` µA | 线缆/适配器电流能力、输入保护 |
| 输入功率限制 | charger 输入侧 | `input_power_limit` µW | 系统热/适配器功率预算，ABI 文档优先 |
| 充电电流限制 | 电池侧 | `constant_charge_current_max` µA | 电芯规格、热折返、CC/CV |

不要把 `input_current_limit` 和 `constant_charge_current_max` 混为一谈：前者是 VBUS 入口能拉多少，后者是电池端允许多少；二者通过电压和效率换算，且系统负载会吃掉一部分输入功率。

### 2. sysfs、thermal 与 debugfs 的边界

| 接口 | 稳定性 | 适合做什么 | 不适合做什么 |
|---|---|---|---|
| `/sys/class/power_supply/` | ABI 文档定义类/属性 | 读状态、单位换算、受支持时写限制 | 假定节点名/所有属性都存在 |
| `/sys/class/thermal/` | ABI 文档定义 zone/trip | 读温度、trip 与 cooling 状态 | 假定 zone 名或 trip 数量固定 |
| `/sys/kernel/debug/` | 非稳定 ABI | 临时看驱动内部状态 | 写进生产脚本/工具依赖 |
| uevent (`power_supply`) | ABI 事件面 | 监听状态变化，触发用户态策略 | 替代硬件保护或保证实时性 |

## 踩雷集锦

- **把 `voltage_now` 当 mV、`current_now` 当 mA、`temp` 当 °C。** ABI 默认单位分别是 µV、µA、0.1°C；20V 要写 `20000000`，47°C 要写 `470`。驱动额外属性可能不按这个约定，先查 ABI 与驱动。
- **把 PD 合同直接当充电电流。** 20V/3.25A 是 VBUS 侧合同；电池侧还要减系统负载、乘效率、除以电池电压，并受电芯/热限制。
- **把 `type=USB` 和 `usb_type=PD` 混成一个字段。** `type` 是 power_supply 对象类型，`usb_type` 是当前 USB 连接类型；`usb_type` 还可能是 `PD_PPS`、`PD_PPS_SPR_AVS` 等，取决于内核/驱动。
- **认为 `power_supply` 自带 CC/CV 策略。** 核心负责属性与通知；CC/CV、终止、看门狗通常在 charger IC/驱动或 EC/用户态策略里。
- **把电池温度和 charger 结温混成一个 `temp`。** ABI 对 BATTERY 的 `temp` 是 TBAT，对 USB 供电对象可能是 IC 内部温度；热策略要明确传感器与阈值。
- **把 25°C 的 97.46% 解释成电池上限。** 模型固定跑 100 步；结束时电流约 412mA，尚未低于 300mA 终止阈值，继续运行才会到 100%/DONE。
- **把 DT 占位片段当可编译 binding。** `compatible="<vendor>,<charger>"` 是占位；`monitored-battery`、IRQ、电池节点属性都要按具体 binding 核实。
- **把 ACPI `_DSM` 当标准充电接口。** `_DSM` 和厂商 method 因平台而异；必须查 DSDT/SSDT 与厂商文档，不能假定跨平台可用。
- **让 Linux 策略成为唯一 OTP。** 热截止、过流、过压应有硬件/固件兜底；用户态或内核线程卡住时，硬件仍要能关断（`guided`）。

## 进阶：再往深一层

- **供给关系图**：`power_supply` 支持 supply 之间的关联（`power_supply_get_by_name`、phandle、`monitored-battery` 等）；理解“谁给谁供电”比只看单个节点更重要。
- **charger 看门狗与挂起**：很多 charger 有 I2C watchdog，驱动需定期喂狗或配置安全默认；系统 suspend/resume 后要确认限流、充电使能和 watchdog 状态。
- **thermal governor 与策略协同**：thermal 框架的 trip/cooling 是通用温度治理；充电策略还要考虑电芯低温/高温充电窗口、CV 终止、JEITA 类曲线和恢复滞回。
- **动态功率管理**：系统负载突变时，charger 需要输入限流/电源路径快速响应；CPU/GPU 峰值与适配器功率预算要联动，不能只看稳态。
- **gauge 学习与校准**：满充/空电学习、内阻随温度和老化变化、库仑计漂移；`capacity` 是估算值，不是电量计寄存器的原始值。
- **ACPI/UCSI/EC 协作**：有些平台由 EC 控制 charger，Linux 通过 ACPI/UCSI/EC 接口间接读写；此时 `power_supply` 可能只是 EC 的镜像，真正策略在固件里。
- **安全与故障注入**：验证 NTC 开路/短路、I2C 超时、watchdog 复位、输入跌落、电池过压、充电器过温；不能只在正常路径上跑一遍。

## 动手练习

1. 跑 `32_linux_charger.py`，手算 5V/3A、9V/2A、15V/3A、20V/3.25A 的 `p_avail`、`I_charge` 和取整结果，与输出逐项核对。
2. 把 `contract_w` 改成 15W，再用“进一步用法”的脚本跑 25°C/38°C/45°C，说明输入功率限制和热折返谁先触发。
3. 把 `temp_warn_c` 改为 38°C、`temp_cutoff_c` 改为 50°C，重跑 38°C 场景，观察稳定电流和温度；解释为什么电流下降后温度不一定按比例下降。
4. 用 25°C 场景打印每一步 `i_ma`，找出电流低于 300mA 需要多少步；解释为什么当前 100 步输出是 97.46%（`guided`，在副本中改代码或写脚本）。
5. 在目标机读一个 `power_supply` 节点的 `type/status/online/usb_type/voltage_now/current_now/temp`，把原始值换算成 V/A/°C，并写出每个属性的来源是硬件、驱动还是 EC（`guided`）。
6. 查目标板 DT 或 ACPI 表，找出 charger 与 battery 的关联方式；若只有 ACPI，记录 `_DSM`/厂商 method 的实际名字和调用条件（`guided`）。
7. 设计一个“20V 合同但只充 1.8A”的排查表：合同 → 输入限制 → charger 状态/寄存器 → 电池温度/热折返 → gauge/策略日志。

## 本章重点整理

- Linux 充电数据流：PD 合同 → 输入功率/电流限制 → charger IC（输入限流 + CC/CV + 保护）→ 电池；fuel gauge 测 SOC/电压/电流/温度；thermal 与策略做折返/截止；`power_supply` 统一暴露。
- 输入上限映射（模型：90% 效率、5W 系统负载、4.2V 电池）：5V/3A → **2000mA**，9V/2A → **2650mA**，15V/3A/20V/3.25A → **3000mA**；这是电池侧上限，不是 VBUS 输入电流。
- 25°C、100 步：`step 59` 进 CV，最终 **97.46%**，是固定步数窗口，不是电池上限；此时电流约 412mA，未到 300mA 终止阈值。
- 38°C：热折返稳定在 **1800mA / 47.0°C**，100 步后 **80.85%**；58°C：`>=55°C` 截止，**0mA**。
- `power_supply` 单位：`voltage_now` **µV**、`current_now` **µA**、`temp` **0.1°C**、`capacity` **%**；`type=USB` 与 `usb_type=PD` 是不同字段。
- DT/ACPI：`monitored-battery` 等是关联方式之一，具体 `compatible`/属性/ACPI `_DSM` 都需按 binding、DSDT/SSDT 和目标机核实（`guided`）。
- 调试顺序：PD 合同 → 输入限流/功率 → charger 状态 → gauge/thermal → 策略日志；硬件 OTP 必须独立兜底。

## 自我检核

- [ ] 能画出 PD 合同到电池充电电流的功率/效率/系统负载换算，并解释三个不同层级的电流限制。
- [ ] 能复算 5V/3A、9V/2A、15V/3A、20V/3.25A 的模型限流结果。
- [ ] 能解释 25°C 为什么最终是 97.46% 而不是 100%，以及 38°C 为什么稳定在 1800mA/47.0°C。
- [ ] 能说明 58°C 截止在模型里为何只是 `i=0`，真实产品还需要哪些硬件/固件兜底。
- [ ] 能把 `voltage_now/current_now/temp/capacity/online/usb_type` 的原始值换算成物理量并指出字段语义。
- [ ] 能指出 `power_supply` 核心与 charger IC、fuel gauge、thermal、策略层的职责边界。
- [ ] 能读懂 DT 占位片段并说明 `monitored-battery`、`compatible`、ACPI `_DSM` 分别需要核实什么。
- [ ] 能按“合同 → 输入限制 → charger → gauge/thermal → 策略”的顺序设计一份目标机调试清单。

## 延伸阅读

- **Linux kernel documentation — Power Supply Class**：<https://docs.kernel.org/power/power_supply_class.html>。理解 `power_supply` 的驱动接口、属性与用户态接口。
- **Linux kernel ABI — sysfs-class-power**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/ABI/testing/sysfs-class-power>。核对 `voltage_now`、`current_now`、`temp`、`online`、`input_power_limit` 等属性与单位。
- **Linux kernel documentation — Thermal Sysfs API**：<https://docs.kernel.org/driver-api/thermal/sysfs-api.html>。读 thermal zone、trip point、cooling device 与 governor 的用户态接口。
- **Linux kernel ABI — sysfs-class-thermal**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/ABI/testing/sysfs-class-thermal>。核对 `/sys/class/thermal/` 下属性语义。
- **Linux kernel source — `drivers/power/supply/`**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/drivers/power/supply>。对照 charger、fuel gauge、`power_supply_core.c` 和 supply 关联实现。
- **Linux kernel source — `drivers/thermal/`**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/drivers/thermal>。对照 thermal core、trip、cooling 与 governor。
- **Linux kernel DT bindings — power/supply**：<https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/Documentation/devicetree/bindings/power/supply>。查具体 charger/battery binding，不要只看通用片段。
- **Linux kernel documentation — ABI testing**：<https://docs.kernel.org/admin-guide/abi-testing.html>。了解 ABI 文档范围与稳定接口约定。

`power_supply` 解决“如何观察和控制电源”，但真正选型还要回答“用哪颗 MCU/协议芯片、SDK 和 Linux 路径”。下一章把 STM32 UCPD、TI TPS25750、Infineon CCG、FUSB302 与国产协议芯片放到同一张评分表里。

→ [Ch 33 厂商方案与芯片选型：STM32 UCPD、TPS25750、CCG、FUSB302 与国产协议芯片](./33-vendor-sdk.md)
