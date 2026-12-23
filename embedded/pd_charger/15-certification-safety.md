# Ch 15 — 认证、安规、EMC 与预兼容检查

> **目标**：理解 USB-IF、IEC 62368-1、CE、FCC、EMC 五类合规工作的边界，读懂 29 项认证检查清单、11 行测试矩阵和 9 项预兼容 desk 检查；明确区分「Python/桌面预兼容检查」与「认可实验室的正式认证」，知道哪些项必须 `hardware_lab=guided`，以及 `EPR_GATE`、`FW_SELF_TEST` 为什么只能是 `REVIEW`。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4），本章脚本 [`code/15_certification.py`](./code/15_certification.py)，依赖 [`code/charger_power.py`](./code/charger_power.py) 与 [`code/pd_core.py`](./code/pd_core.py)。协议分析仪、电子负载、温箱、hi-pot、ESD/EFT/浪涌发生器和 EMC 暗室均属于 `hardware_lab=guided`；本脚本只做教学清单和可计算项的 desk 预检查，不构成认证结论。

## 为什么需要这个？

PD 充电器从「能跑」到「能卖」，中间隔着一条证据链。开发板能握手 65W，不代表：

- PDO/PPS/AVS 的步进、范围、定时器和异常恢复符合 USB-IF 测试计划；
- 原副边绝缘、爬电/电气间隙、温升、异常故障和电容放电符合 IEC 62368-1；
- 传导/辐射发射、ESD、EFT、浪涌、传导抗扰度和电压暂降满足 EMC 要求；
- CE 技术文件、风险评估、DoC、FCC SDoC/标签、RoHS/ErP 等文档齐全；
- 不同手机、笔记本、线缆和 e-marker 的互操作性矩阵通过；
- 量产一致性、固件看门狗/欠压恢复/故障日志和变体管理可控。

更常见的情况是：团队把「Python 预检查 PASS」当成「已经合规」，或者把「实验室测过一次」当成「量产永远有效」。认证不是某一个 magic number，而是**设计、样机、测试、文档、变更管理**共同形成的可审计证据。本章把这条证据链拆成 29 项清单和 11 行测试矩阵，让你知道每一项应该用什么证据、在哪一层完成、什么情况下必须进实验室。

## 先建立直觉

### 直觉 1：合规是分层叠加，不是互相替代

```text
产品能力
  │
  ├─ USB-IF：PD 协议、Source_Capabilities、PPS/AVS、Reset、e-marker、IOP、标识
  ├─ IEC 62368-1：能量源、绝缘/间距、温升、异常、防火、泄漏、电容放电、电池安全
  ├─ CE：LVD/EMC/RoHS/ErP + 技术文件/DoC（按产品与市场适用）
  ├─ FCC：Part 15B 无意辐射、Part 15C（若含无线）、SDoC/标签
  └─ EMC：EN 55032/55035、IEC 61000-4-2/4-4/4-5/4-6/4-11
```

这些层次回答的问题不同：USB-IF 关心「PD 协议和互操作是否按规范工作」；IEC 62368-1 关心「人碰到、异常、绝缘、温升和电池是否安全」；CE/FCC 关心「进入市场的合规声明、标签、文档和法定要求」；EMC 关心「产品会不会干扰别人、能不能承受外部骚扰」。一个层通过，不能替代另一个层。

### 直觉 2：证据等级从 desk → bench → 认可实验室

```text
Level 0  Python/桌面检查（desk）
   PDO 规则、PPS/AVS 量化、保护逻辑、热折返模型
        │  只能提前发现问题，不能替代仪器
        ▼
Level 1  台架预兼容（bench / pre-compliance）
   示波器、电子负载、程控电源、温箱、近场探头
        │  能找到趋势和明显余量不足，仍不是正式报告
        ▼
Level 2  认可实验室（accredited lab / guided）
   协议分析仪、EMC 暗室、ESD/EFT/浪涌、hi-pot、泄漏仪
        │  出具测试报告，支撑认证/声明
        ▼
Level 3  认证机构/合规档案与量产一致性
   USB-IF 测试/注册、CE 技术文件/DoC、FCC SDoC、变更管理
```

本章脚本里的 `hardware_lab` 只有两个值：`desk` 和 `guided`。`desk` 表示「可以用 Python/文档检查提前做」；`guided` 表示「需要实物仪器或实验室，不能用仿真替代」。这个标记不是「难度」，而是**证据边界**。

### 直觉 3：预兼容检查 PASS 只说明模型里没算出问题

```text
PDO_65w PASS
  ≠ USB-IF 认证通过
  ≠ 真实 Sink 一定兼容
  ≠ 不需要协议分析仪

THERMAL_FOLDBACK PASS
  ≠ 真实温箱里 45°C 不超温
  ≠ IEC 62368-1 温升测试通过

OVP_TRIP PASS
  ≠ 硬件比较器 1us 内动作
  ≠ 所有浪涌/短路场景安全
```

所以本章的 `PASS/REVIEW/FAIL` 是**开发阶段的路标**，不是证书。真正的结论必须来自受控样机、规定测试条件、认可实验室报告和完整技术文件。

## 核心：运行脚本与真实输出

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/15_certification.py
```

本机真实输出（已与 `.scratch/pd_samples/group1.txt` 对应段落逐行核对）：

```text
== 1. 认证清单（hardware_lab 标记是否需要实物实验室） ==
[USB-IF      ] PD 协议一致性             hardware_lab=guided PD Compliance / PDA 测试计划 | evidence=协议分析仪 + 认证实验室
[USB-IF      ] Source_Capabilities  hardware_lab=desk   vSafe5V、PDO 数量/范围/5V 电流规则 | evidence=validate_source_pdos + 抓包
[USB-IF      ] PPS/AVS 调压           hardware_lab=guided 20mV/50mA、100mV/50mA 步进与定时器 | evidence=协议分析仪 + 电子负载
[USB-IF      ] Reset 恢复             hardware_lab=guided Hard/Soft Reset、GoodCRC 重试与回退 | evidence=状态机仿真 + 协议分析仪
[USB-IF      ] 线缆 e-marker          hardware_lab=guided 3A/5A、EPR、被动/主动线缆降级 | evidence=多线缆实测
[USB-IF      ] 互操作性 IOP             hardware_lab=guided 手机/笔记本/充电器交叉矩阵 | evidence=IOP 设备矩阵
[USB-IF      ] 注册与标识                hardware_lab=desk   Vendor ID、Test ID、USB-IF Logo 使用 | evidence=合规档案
[IEC 62368-1 ] 能量源分类                hardware_lab=guided ES1/ES2/PS1/PS2 与可触及能量 | evidence=电路分析 + 限值测量
[IEC 62368-1 ] 绝缘与间距                hardware_lab=guided 爬电/电气间隙、耐压（hi-pot） | evidence=结构检查 + 耐压仪
[IEC 62368-1 ] 温升与异常                hardware_lab=guided 正常/异常温升、故障器件短路 | evidence=温箱 + 热电偶/红外
[IEC 62368-1 ] 防火外壳                 hardware_lab=desk   外壳材料可燃性等级与开孔 | evidence=材料证书 + 结构审查
[IEC 62368-1 ] 接触电流                 hardware_lab=guided 泄漏电流、保护接地连续性 | evidence=泄漏电流测试仪
[IEC 62368-1 ] 电容放电                 hardware_lab=guided X/Y 电容断电后残压与插拔安全 | evidence=示波器 + 计时
[IEC 62368-1 ] 电池安全                 hardware_lab=guided 若含电池：电芯规格书、BMS/均衡保护 | evidence=电芯认证 + 电池测试
[CE          ] LVD 2014/35/EU       hardware_lab=guided AC 50-1000V 设备的安全符合性 | evidence=技术文件 + 耐压/温升
[CE          ] EMC 2014/30/EU       hardware_lab=guided 发射与抗扰度符合性 | evidence=EMC 测试报告
[CE          ] RoHS 2011/65/EU      hardware_lab=desk   BOM 与材料声明 | evidence=供应商声明 + BOM
[CE          ] ErP/能效               hardware_lab=guided 空载功耗与平均效率 | evidence=功率计 + 能效测试
[CE          ] 技术文件/DoC             hardware_lab=desk   风险评估、原理图、BOM、测试报告 | evidence=文档包评审
[FCC         ] Part 15B             hardware_lab=guided 无意辐射（传导/辐射发射） | evidence=EMC 暗室
[FCC         ] Part 15C             hardware_lab=guided 若含无线模块：射频测试与认证 | evidence=射频实验室
[FCC         ] SDoC/标签              hardware_lab=desk   合规声明与标签 | evidence=文档/样机审查
[EMC         ] EN 55032             hardware_lab=guided CISPR 32 传导/辐射发射 | evidence=暗室 + 频谱仪/LISN
[EMC         ] EN 55035             hardware_lab=guided 抗扰度综合评估 | evidence=EMC 实验室
[EMC         ] IEC 61000-4-2        hardware_lab=guided ESD（接触/空气等级按产品标准） | evidence=ESD 枪
[EMC         ] IEC 61000-4-4        hardware_lab=guided EFT 快速瞬变脉冲群 | evidence=EFT 发生器
[EMC         ] IEC 61000-4-5        hardware_lab=guided 浪涌（AC 端口/信号端口） | evidence=浪涌发生器
[EMC         ] IEC 61000-4-6        hardware_lab=guided 传导抗扰度 | evidence=CDN + 信号源
[EMC         ] IEC 61000-4-11       hardware_lab=guided 电压暂降/中断 | evidence=可编程 AC 源

== 2. 测试矩阵 ==
PDO 规则           USB-IF PD        n=3   hardware_lab=desk   method=Python desk + 抓包     criterion=0 条校验错误
PPS/AVS 量化       USB-IF PD        n=3   hardware_lab=guided method=协议分析仪 + 电子负载         criterion=步进/范围/定时正确
保护阈值             IEC 62368-1      n=3   hardware_lab=guided method=程控电源 + 电子负载          criterion=OVP/OCP/OTP 去抖后锁存
纹波/瞬态            设计规格             n=3   hardware_lab=guided method=示波器 + 负载阶跃           criterion=纹波/跌落/恢复达标
效率/空载            CoC/DoE          n=3   hardware_lab=guided method=功率计                  criterion=满足目标能效
ESD/EFT/浪涌       IEC 61000-4-x    n=3   hardware_lab=guided method=EMC 实验室              criterion=无损坏/误动作/重启
传导/辐射发射          EN 55032         n=3   hardware_lab=guided method=EMC 暗室               criterion=低于限值并留余量
耐压/泄漏            IEC 62368-1      n=3   hardware_lab=guided method=hi-pot + 泄漏仪         criterion=无击穿，泄漏达标
温升/热折返           IEC 62368-1      n=3   hardware_lab=guided method=温箱 + 热电偶             criterion=温升达标且能折返
互操作 IOP          USB-IF           n=5+  hardware_lab=guided method=设备矩阵                 criterion=全设备正常协商
线缆/EPR           USB-IF           n=3+  hardware_lab=guided method=多线缆实测                criterion=3A/5A/EPR 正确降级

== 3. 预兼容 desk 检查（Python 模型，仅覆盖可计算项） ==
PASS   PDO_65w            count=5 errs=none
PASS   PDO_100w           count=5 errs=none
PASS   PPS_STEP           9003/3010 -> 9000mV/3000mA
PASS   AVS_STEP           28003/5010 -> 28000mV/5000mA
PASS   OVP_TRIP           code=OVP latched=True
PASS   THERMAL_FOLDBACK   5A Tj=180.5C derate=0.0 safe_i=1847mA
PASS   SAFE_5V            PDO #1 is 5V <=3A
REVIEW EPR_GATE           EPR 48V/5A requires e-marker + separate EPR validation (guided)
REVIEW FW_SELF_TEST       review: watchdog / brownout / fault log / recovery (desk review)

== 4. 统计 ==
checklist_total=29 by_standard={'USB-IF': 7, 'IEC 62368-1': 7, 'CE': 5, 'FCC': 3, 'EMC': 7} by_lab={'guided': 23, 'desk': 6}
matrix_total=11 guided=10
boundary: desk checks are pre-compliance only; certification requires accredited lab evidence (hardware_lab=guided)
```

### 1. 29 项认证清单怎么读

输出第 4 节给出统计：

```text
checklist_total=29
by_standard={'USB-IF': 7, 'IEC 62368-1': 7, 'CE': 5, 'FCC': 3, 'EMC': 7}
by_lab={'guided': 23, 'desk': 6}
```

| 标准/领域 | 项数 | 主要范围 | 典型证据 |
|---|---:|---|---|
| USB-IF | 7 | PD 一致性、Source_Capabilities、PPS/AVS、Reset、e-marker、IOP、注册/标识 | 协议分析仪、认证实验室、设备矩阵、合规档案 |
| IEC 62368-1 | 7 | 能量源、绝缘/间距、温升/异常、防火外壳、接触电流、电容放电、电池安全 | 耐压仪、温箱、泄漏仪、材料证书、电池测试 |
| CE | 5 | LVD、EMC、RoHS、ErP/能效、技术文件/DoC | 技术文件、测试报告、BOM/材料声明、DoC |
| FCC | 3 | Part 15B、Part 15C（若含无线）、SDoC/标签 | EMC 暗室、射频实验室、文档审查 |
| EMC | 7 | EN 55032/55035、ESD/EFT/浪涌/传导抗扰度/电压暂降 | 暗室、LISN/频谱仪、ESD/EFT/浪涌发生器、可编程 AC 源 |

其中 6 个 `desk` 项是：

1. USB-IF `Source_Capabilities`：先用 `validate_source_pdos` 和抓包检查 PDO 数量/范围/5V 规则；
2. USB-IF `注册与标识`：核对 Vendor ID、Test ID、Logo 使用和合规档案；
3. IEC 62368-1 `防火外壳`：材料可燃性等级、开孔与结构审查；
4. CE `RoHS 2011/65/EU`：BOM 与材料声明；
5. CE `技术文件/DoC`：风险评估、原理图、BOM、测试报告包；
6. FCC `SDoC/标签`：合规声明与标签审查。

其余 23 项为 `guided`，因为它们依赖实物测量、仪器或实验室环境。特别注意：`desk` 项也不能只靠脚本自动通过，例如 RoHS/防火外壳/DoC 需要供应链证书和文档审查，脚本只能提醒你「这一项要有人负责」。

### 2. 11 行测试矩阵怎么读

测试矩阵共 11 行，其中 `guided=10`，只有 `PDO 规则` 是 `desk`：

| 测试 | 标准 | 样本数 | 证据等级 | 方法/判据 |
|---|---|---:|---|---|
| PDO 规则 | USB-IF PD | 3 | desk | Python desk + 抓包；0 条校验错误 |
| PPS/AVS 量化 | USB-IF PD | 3 | guided | 协议分析仪 + 电子负载；步进/范围/定时正确 |
| 保护阈值 | IEC 62368-1 | 3 | guided | 程控电源 + 电子负载；OVP/OCP/OTP 去抖后锁存 |
| 纹波/瞬态 | 设计规格 | 3 | guided | 示波器 + 负载阶跃；纹波/跌落/恢复达标 |
| 效率/空载 | CoC/DoE | 3 | guided | 功率计；满足目标能效 |
| ESD/EFT/浪涌 | IEC 61000-4-x | 3 | guided | EMC 实验室；无损坏/误动作/重启 |
| 传导/辐射发射 | EN 55032 | 3 | guided | EMC 暗室；低于限值并留余量 |
| 耐压/泄漏 | IEC 62368-1 | 3 | guided | hi-pot + 泄漏仪；无击穿，泄漏达标 |
| 温升/热折返 | IEC 62368-1 | 3 | guided | 温箱 + 热电偶；温升达标且能折返 |
| 互操作 IOP | USB-IF | 5+ | guided | 设备矩阵；全设备正常协商 |
| 线缆/EPR | USB-IF | 3+ | guided | 多线缆实测；3A/5A/EPR 正确降级 |

注意「样本数」不是「跑 3 次 Python」：`3` 通常表示至少 3 台/3 个样机或 3 个配置做一致性，`5+`/`3+` 表示设备/线缆组合要覆盖更多变体。真实测试计划还要定义最差样机、边界条件、测试顺序、恢复判据和失败重试规则。

### 3. 预兼容 desk 检查怎么读

| 检查 | 结果 | 真实输出 | 解释 |
|---|---|---|---|
| `PDO_65w` | PASS | `count=5 errs=none` | 65W PDO 表通过 `validate_source_pdos`，无规则错误 |
| `PDO_100w` | PASS | `count=5 errs=none` | 100W PDO 表同上 |
| `PPS_STEP` | PASS | `9003/3010 -> 9000mV/3000mA` | 20mV/50mA 向下量化，结果 mod 20/50 为 0 |
| `AVS_STEP` | PASS | `28003/5010 -> 28000mV/5000mA` | 100mV/50mA 向下量化 |
| `OVP_TRIP` | PASS | `code=OVP latched=True` | 22V 连续 6 拍、5ms 去抖后锁存 OVP |
| `THERMAL_FOLDBACK` | PASS | `5A Tj=180.5C derate=0.0 safe_i=1847mA` | 5A/100W 已过热降额，安全电流约 1.847A |
| `SAFE_5V` | PASS | `PDO #1 is 5V <=3A` | 第一档为 vSafe5V，5V 电流不超过 3A |
| `EPR_GATE` | REVIEW | `EPR 48V/5A requires e-marker + separate EPR validation (guided)` | 48V/5A 不在当前 desk 模型范围，需要 e-marker + EPR 专项验证 |
| `FW_SELF_TEST` | REVIEW | `watchdog / brownout / fault log / recovery (desk review)` | 固件自检需要代码/设计评审，不能由功率模型自动判定 |

特别注意 `THERMAL_FOLDBACK PASS` 的含义：它不是「硬件在 45°C 下通过」，而是「在脚本的 `Rth=18°C/W`、`Ta=45°C`、20V 等效负载模型里，5A 时 `derate=0.0`，二分搜索给出 `safe_i=1847mA`」。这能证明模型和逻辑在工作，但真实温升必须用温箱、热电偶/红外和样机测；真实保护动作还要看硬件比较器、去抖、锁存和恢复。

## 底层机制：它是怎么运作的？

### 1. 清单项与证据等级的数据结构

[`code/15_certification.py:23-39`](./code/15_certification.py) 用两个 dataclass 描述清单和测试矩阵：

```python
# embedded/pd_charger/code/15_certification.py:23-39（节选）
@dataclass(frozen=True)
class ChecklistItem:
    standard: str
    area: str
    check: str
    evidence: str
    hardware_lab: str

@dataclass(frozen=True)
class TestRow:
    test: str
    standard: str
    sample: str
    method: str
    hardware_lab: str
    criterion: str
```

`hardware_lab` 不是给脚本算力分类，而是给**证据来源**分类：`desk` 是「可以在办公桌/CI 里做的检查」，`guided` 是「必须由仪器/实验室完成的项目」。脚本末尾遍历 `CHECKLIST` 统计 `by_standard` 和 `by_lab`，得到 `guided: 23, desk: 6`，并用同样方式统计矩阵 `guided=10`。

### 2. `precompat_checks()` 做了什么

[`code/15_certification.py:89-126`](./code/15_certification.py) 只检查模型能计算的部分：

```python
# embedded/pd_charger/code/15_certification.py:89-126（节选）
for profile in ("65w", "100w"):
    pdos = standard_source_pdos(profile)
    errs = validate_source_pdos(pdos)
    results.append((f"PDO_{profile}", not errs, ...))
pps_v, pps_i = quantize_pps(9003, 3010, max_ma=5000)
avs_v, avs_i = quantize_avs(28003, 5010)
mon = ProtectionMonitor(debounce_ms=5)
# 连续 6 拍输入 22000mV/2000mA/55C，等待 5ms 去抖后锁存 OVP
stage = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
# 5A 输出检查 derate=0，再二分搜索 Tj<=95C 的最大电流
```

逐项解释：

- **`PDO_65w` / `PDO_100w`**：调用 `pd_core.standard_source_pdos()` 生成 5 个 PDO，再用 `validate_source_pdos()` 检查 Source_Capabilities 的基本规则（如 vSafe5V、PDO 数量/范围、5V 电流）。`count=5 errs=none` 只说明模型生成的 PDO 表合法，不等于真实设备能通过 USB-IF 合规测试。
- **`PPS_STEP`**：`quantize_pps(9003, 3010)` 向下取整到 20mV/50mA，得到 `9000mV/3000mA`；`9000 % 20 == 0`、`3000 % 50 == 0`。真实 PPS 还要验证 3.3–21V 范围、电流上限、定时器、瞬态和与 Sink 的 RDO 交互。
- **`AVS_STEP`**：`quantize_avs(28003, 5010)` 向下取整到 100mV/50mA，得到 `28000mV/5000mA`。AVS 属于 EPR/扩展功率范围的一部分，需要单独的协议和线缆条件验证。
- **`OVP_TRIP`**：`ProtectionMonitor(debounce_ms=5)`，连续 6 拍输入 22V/2A/55°C（每拍 1ms），第 5ms 触发 `OVP` 并锁存。真实 OVP 还要验证阈值容差、比较器响应时间、滤波/去抖、锁存恢复、VBUS 泄放和故障日志。
- **`THERMAL_FOLDBACK`**：`PowerStage` 在 `Rth=18°C/W`、`Ta=45°C`、20V/5A 下给出 `Tj=180.5°C`、`derate=0.0`；二分搜索找到 `Tj<=95°C` 的最大电流 `1847mA`，对应约 36.9W。它是热模型的数学结果，不是温箱结果。
- **`SAFE_5V`**：检查 65W PDO 表第一档为 5V 且电流 `<=3000mA`，对应 vSafe5V/默认 5V 的安全起点。真实设备还要处理 5V 先上电、dead battery、过流和短路保护。
- **`EPR_GATE`**：返回 `None`，状态 `REVIEW`。EPR 48V/5A 需要 e-marker、线缆/连接器、VBUS 保护、绝缘和专项协议验证；脚本没有把 EPR 检查伪装成 PASS。
- **`FW_SELF_TEST`**：返回 `None`，状态 `REVIEW`。看门狗、欠压（brownout）、故障日志、恢复/回滚属于固件和系统设计评审，应该由代码审查/故障注入/台架测试证明，而不是由功率公式给出 PASS。

### 3. 正式认证与预兼容的分界

| 领域 | 预兼容/desk 能做什么 | 正式认证需要什么 |
|---|---|---|
| USB-IF | 检查 PDO 规则、PPS/AVS 量化、状态机模型、日志分析 | 协议分析仪、PDA/Compliance 测试计划、IOP 设备矩阵、VID/Test ID/Logo 合规 |
| IEC 62368-1 | 能量源初步分析、结构/材料清单、原理图审查 | 温箱、热电偶/红外、hi-pot、泄漏仪、异常/故障测试、材料证书 |
| CE | BOM/RoHS 声明、技术文件清单、风险评估草稿 | 适用指令的测试报告、技术文件、DoC、标签/说明书、欧盟责任人信息 |
| FCC | 预扫计划、文档/标签核对 | Part 15B 暗室测试、若含无线则 Part 15C、SDoC/标签合规 |
| EMC | 近场探头预扫、滤波/布局评审、模型趋势 | EN 55032/55035、IEC 61000-4-2/4-4/4-5/4-6/4-11 等实验室测试 |

这里有两个常见误解：

1. **「CE 是自我声明，所以不用测」**：CE 的很多指令采用制造商自我声明/技术文件方式，但技术文件必须有测试/评估证据支撑，且部分产品/风险需要公告机构参与；没有测试报告和完整技术文件，自我声明只是空壳。
2. **「USB-IF 测试通过就等于安全」**：USB-IF 主要验证 PD 协议与互操作，不替代 IEC 62368-1 的安规、EMC 或电池安全；反过来，IEC 62368-1 通过也不证明 PD 协议兼容。

标准版本、限值、测试等级和适用指令会随地区、产品类别、输出功率和是否含无线/电池变化。量产前必须核对最新标准原文和认可实验室的测试计划；本章不提供固定限值，也不编造标准 URL。

## 进一步用法与重要变体

把本章清单变成项目 gate，可以按下面顺序使用：

```text
G0 设计输入：PDO 表、功率级拓扑、电池/多口策略、目标市场
G1 desk 预检查：PDO/PPS/AVS/OVP/热折返/SAFE_5V + 文档清单
G2 台架预兼容：示波器/电子负载/温箱/近场探头，先找明显余量不足
G3 认可实验室：USB-IF/EMC/安规/能效，按最差样机与测试计划执行
G4 量产与变更：报告范围、关键 BOM/固件版本、抽检/审计/变更再评估
```

下面这段代码直接读取清单和预兼容状态，可用于生成项目 gate 的摘要：

```bash
cd /data/Learning-with-Claude
PYTHONPATH=embedded/pd_charger/code PYTHONDONTWRITEBYTECODE=1 \
  .scratch/radar-env/bin/python - <<'PY'
from importlib import import_module
m15 = import_module("15_certification")
desk = [(i.standard, i.area) for i in m15.CHECKLIST if i.hardware_lab == "desk"]
print("desk_items:", desk)
print("desk_count:", len(desk))
print("precompat:", [(n, "REVIEW" if ok is None else ("PASS" if ok else "FAIL"))
                      for n, ok, _ in m15.precompat_checks()])
PY
```

真实输出：

```text
desk_items: [('USB-IF', 'Source_Capabilities'), ('USB-IF', '注册与标识'), ('IEC 62368-1', '防火外壳'), ('CE', 'RoHS 2011/65/EU'), ('CE', '技术文件/DoC'), ('FCC', 'SDoC/标签')]
desk_count: 6
precompat: [('PDO_65w', 'PASS'), ('PDO_100w', 'PASS'), ('PPS_STEP', 'PASS'), ('AVS_STEP', 'PASS'), ('OVP_TRIP', 'PASS'), ('THERMAL_FOLDBACK', 'PASS'), ('SAFE_5V', 'PASS'), ('EPR_GATE', 'REVIEW'), ('FW_SELF_TEST', 'REVIEW')]
```

变体使用建议：

- **新增 EPR 产品**：不要只在 `PDO_65w/100w` 后面加一个 48V 档就宣布通过。`EPR_GATE` 仍应是 `REVIEW`，直到 e-marker、线缆、连接器、VBUS 保护、绝缘/间距和独立 EPR 测试计划都有证据。
- **含无线模块**：FCC Part 15C 会从「不适用」变成 `guided`，需要射频实验室和模块认证/主机集成评估；电池/天线/外壳也会影响 EMC 和安规。
- **含电池包**：IEC 62368-1 的电池安全项和电芯认证/BMS/均衡测试要加入 gate；Ch 14 的 2S BMS 边界必须在这里形成证据。
- **硬件/固件变更**：换 MOSFET、变压器、Y 电容、线缆、固件 PDO 表、保护阈值或热折返策略，都可能影响已获得的报告；要做变更影响分析，必要时补测/重测。
- **多地区销售**：CE、FCC 只是常见市场示例；不同国家和地区的插头、安规、EMC、能效、无线和电池运输要求不同，不能只准备一套文档。

## 对比与取舍

### 表 1：desk、bench 与 formal 的区别

| 层级 | 典型工具 | 输出 | 不能替代 |
|---|---|---|---|
| desk | Python、PDO 表、原理图/BOM、文档审查 | 预检查结果、风险清单、gate 摘要 | 仪器测量、实验室报告 |
| bench/pre-compliance | 示波器、电子负载、程控电源、温箱、近场探头 | 波形、温升、保护动作、EMC 趋势 | 认可实验室的正式报告 |
| formal/accredited lab | 协议分析仪、EMC 暗室、ESD/EFT/浪涌、hi-pot、泄漏仪 | 测试报告、认证/声明证据 | 量产一致性与变更管理本身 |

### 表 2：五类合规的侧重点

| 领域 | 主要回答的问题 | 本章样本 | 典型失败模式 |
|---|---|---|---|
| USB-IF | PD 协议/互操作/线缆/标识是否合规 | 7 项，5 项 guided / 2 项 desk | PDO 规则对，但 Reset/IOP/e-marker 失败 |
| IEC 62368-1 | 人、异常、绝缘、温升、电池是否安全 | 7 项，6 项 guided | 只做功能测试，漏耐压/异常/电容放电 |
| CE | 欧盟市场指令、技术文件、DoC、材料/能效 | 5 项，3 项 guided | 有声明无技术文件/测试证据 |
| FCC | 美国无意辐射/无线/SDoC/标签 | 3 项，2 项 guided | 只做 CE，漏 Part 15B 或标签 |
| EMC | 发射/抗扰度/ESD/EFT/浪涌/暂降 | 7 项，全部 guided | 预扫通过但暗室/抗扰度余量不足 |

### 表 3：预兼容结果的处置

| 状态 | 含义 | 下一步 |
|---|---|---|
| PASS | 在当前模型/检查条件下无问题 | 仍要进入 bench/实验室，保留证据和余量 |
| REVIEW | 需要人工/实验室/专项验证 | 明确负责人、测试计划、样机和通过判据 |
| FAIL | 模型或检查已发现问题 | 先修设计/固件，再重跑；不要用文档绕过 |

## 踩雷集锦

1. **把 `PASS` 当证书**：`PDO_65w`、`PPS_STEP`、`OVP_TRIP` 的 PASS 只是模型里通过；它们不能替代协议分析仪、电子负载、温箱、hi-pot 或 EMC 暗室报告。
2. **只做 USB-IF，不做安规/EMC**：PD 协议兼容不代表绝缘、温升、异常、ESD、浪涌和辐射发射合格；反之，安规通过也不证明 PD 互操作。五类证据要分别闭环。
3. **CE 自我声明但没有技术文件**：CE 需要风险评估、原理图、BOM、测试/评估报告、DoC、标签/说明书等证据；没有技术文件的「自我声明」经不起市场监督。
4. **只测一台样机、一根线缆**：IOP 和线缆/EPR 矩阵明确需要多设备、多线缆（`5+`/`3+`）；只测理想样机或原装线，无法覆盖 3A/5A/EPR 降级和兼容性边界。
5. **忽略 `FW_SELF_TEST` 的 REVIEW**：看门狗、brownout、故障日志、恢复/回滚不是「功率模型能算」的东西；没有固件自检，现场掉电/死机后可能无法回到安全状态。
6. **换料/改固件不评估认证影响**：更换 MOSFET、变压器、Y 电容、保护阈值、PDO 表或热折返策略，都可能影响 EMC、安规、温升或协议一致性；旧报告未必覆盖新版本。
7. **把 `EPR_GATE` 用普通 PDO 检查替代**：48V/5A EPR 不只是多一个电压档，还涉及 e-marker、线缆/连接器、VBUS 保护、绝缘和专项测试；`REVIEW` 不是可以随手改成的 `PASS`。
8. **忽略标准版本和地区差异**：IEC/EN/FCC/CE 的版本、限值、测试等级、适用指令和标签要求会变化；量产前必须核对最新标准原文和认可实验室计划。

## 进阶：再往深一层

- **最差样机与测试顺序**：认证不是挑最好的样机。要定义最差 BOM 容差、最热/最低效率、最差线缆、最高/最低输入电压、最大负载和固件版本；某些测试有先后顺序（例如 ESD 后功能检查、异常后安全状态）。
- **余量与预扫**：正式测试前用近场探头、LISN/频谱仪、示波器和电子负载做预扫，目标不是「刚好低于限值」，而是留出批次、温度、线缆和布局差异的余量。
- **USB-IF 注册与 Logo**：Vendor ID、Test ID、Logo 使用、PDA/Compliance 测试计划、IOP 矩阵和产品变更通知要纳入合规档案；不要未授权使用 USB-IF Logo。
- **CE 技术文件**：风险评估、原理图、BOM、关键器件证书、测试报告、DoC、标签/说明书、欧盟责任人信息要形成可追溯文档包；不同指令的适用性要逐项确认。
- **FCC SDoC/Part 15**：无意辐射产品通常涉及 Part 15B，含无线模块还涉及 Part 15C 和模块集成条件；SDoC、标签、说明书和测试报告要保持一致。
- **EMC 抗扰度**：EN 55032 发射与 EN 55035 抗扰度要一起考虑；ESD/EFT/浪涌/传导抗扰度/电压暂降对应不同物理入口，layout、TVS、Y 电容、共模电感和固件恢复策略共同决定结果。
- **电池/2S 安全**：电芯认证、BMS/均衡、过充/过放/短路/温度、运输 SoC、热失控和外壳防火需要跨 Ch 14 与 IEC 62368-1/电芯标准验证；Python 模型只能做策略预演。
- **变更管理**：建立「关键器件/固件特性 → 受影响测试项 → 是否需要重测」的矩阵；换一个电容或改一行热折返阈值，都要能回答是否影响已获报告。

## 动手练习

1. 运行 `15_certification.py`，核对 `checklist_total=29`、`by_standard`、`by_lab`、`matrix_total=11 guided=10`；把 6 个 `desk` 项抄到项目检查表，并给每项指定负责人。
2. 修改 `precompat_checks()` 里的 `PPS`/`AVS` 请求值（例如 `9003/3010`→`9019/3049`），重跑并观察量化结果和 PASS/FAIL 条件；说明为什么 20mV/50mA 向下取整会带来最大近一个步进的误差。
3. 把 `OVP_TRIP` 的采样次数从 6 改成 4，重跑并解释为什么 5ms 去抖还没到，故障不会锁存；再思考硬件比较器 1us 动作与软件 500us 去抖的分工。
4. 将 `THERMAL_FOLDBACK` 的 `rth_c_per_w` 从 18 改为 8，重跑并记录 `safe_i` 如何变化；说明为什么「PASS」必须连同模型参数一起报告。
5. 选一个目标市场（EU 或 US），列出 CE（LVD/EMC/RoHS/ErP/DoC）或 FCC（Part 15B/15C/SDoC/标签）的最小证据包；标出哪些项必须 `guided`。
6. 设计一个「换料变更评估」表：列出 MOSFET、变压器、Y 电容、PDO 表、热折返阈值五类变更，分别判断影响 USB-IF、IEC 62368-1、EMC、FCC/CE 中的哪些测试。

## 本章重点整理

- 本章输出统计：`checklist_total=29`，分布为 USB-IF 7、IEC 62368-1 7、CE 5、FCC 3、EMC 7；证据等级为 `guided=23`、`desk=6`。
- 测试矩阵 11 行，`guided=10`；只有 `PDO 规则` 是 desk，其余 PPS/AVS、保护、纹波/瞬态、效率、ESD/EFT/浪涌、发射、耐压/泄漏、温升/热折返、IOP、线缆/EPR 都需要仪器或实验室。
- 预兼容 desk 检查：`PDO_65w`、`PDO_100w`、`PPS_STEP`、`AVS_STEP`、`OVP_TRIP`、`THERMAL_FOLDBACK`、`SAFE_5V` 为 PASS；`EPR_GATE`、`FW_SELF_TEST` 为 REVIEW。
- `THERMAL_FOLDBACK` 的 `5A Tj=180.5C derate=0.0 safe_i=1847mA` 是模型结果；真实温升、保护动作和恢复必须进温箱/台架/实验室。
- `EPR_GATE` 需要 e-marker + 独立 EPR 验证；`FW_SELF_TEST` 需要 watchdog/brownout/fault log/recovery 的代码与设计评审。
- 正式认证与预兼容的区别：desk 只能提前发现问题，正式结论需要认可实验室报告、受控样机、最差条件和完整技术文件；安规/EMC 必须 `guided`。
- 标准版本、限值、测试等级与地区要求会变化；量产前核对最新标准原文与认可实验室计划，不要编造或复用未经验证的要求。

## 自我检核

- [ ] 能说出 29 项清单在 USB-IF/IEC 62368-1/CE/FCC/EMC 的分布，以及 `guided=23/desk=6` 的含义。
- [ ] 能解释 11 行测试矩阵中为什么只有 `PDO 规则` 是 desk，其他 10 项必须 guided。
- [ ] 能逐项解释 `PDO_65w`、`PPS_STEP`、`AVS_STEP`、`OVP_TRIP`、`THERMAL_FOLDBACK`、`SAFE_5V` 的 PASS 依据。
- [ ] 能解释 `EPR_GATE` 和 `FW_SELF_TEST` 为什么是 REVIEW，分别需要什么证据才能关闭。
- [ ] 能区分预兼容 desk 检查、台架预扫、认可实验室报告和正式认证/声明。
- [ ] 能列出 USB-IF、IEC 62368-1、CE、FCC、EMC 各自的主要范围和典型证据。
- [ ] 能说明为什么 CE 自我声明仍需要技术文件/DoC，以及 FCC SDoC/标签不能省略。
- [ ] 能设计一个换料/固件变更后的认证影响评估流程。

## 延伸阅读

1. **USB-IF Compliance 官方页面（usb.org）**：查看当前 PD Compliance、PDA 测试计划、互操作性测试和注册/Logo 要求。用于把本章的 USB-IF 7 项清单与最新测试流程对齐。
2. **USB Power Delivery Specification（USB-IF 官方文档库）**：读 PDO/RDO、PPS/AVS、EPR、Hard/Soft Reset 和错误恢复章节。用于理解 `PDO_65w/100w`、`PPS_STEP`、`AVS_STEP` 与 `EPR_GATE` 背后的协议依据。
3. **USB Type-C Cable and Connector Specification（USB-IF 官方文档库）**：读 VBUS、CC、e-marker、3A/5A 线缆、EPR 和连接器要求。用于理解线缆/EPR 测试为什么必须多线缆实测。
4. **IEC 62368-1（音视频、信息与通信技术设备安全标准）**：读能量源分类、绝缘/间距、温升与异常、防火、接触电流、电容放电和电池安全章节。用于把 IEC 7 项清单映射到安全检查。
5. **FCC Part 15（美国联邦法规第 47 篇第 15 部分）**：读 Part 15B 无意辐射、Part 15C 无线和 SDoC/标签相关要求。用于理解 FCC 清单中的 3 项及含无线模块时的边界。
6. **EU CE / EMC 官方页面（European Commission）**：查阅 LVD 2014/35/EU、EMC 2014/30/EU、RoHS 2011/65/EU、ErP/生态设计、技术文件、DoC 和协调标准信息。用于核对 CE 5 项清单和最新适用要求。
7. **《The Art of Electronics》（第 3 版，Horowitz & Hill）**：读电源、接地/屏蔽、ESD/保护、低噪声与测量章节。用于把 EMC/ESD 测试失败追溯到布局、滤波和保护器件，而不是只在实验室「碰运气」。
8. **《Electromagnetic Compatibility Engineering》（Henry W. Ott）**：读接地、屏蔽、滤波、辐射发射、ESD 与抗扰度章节。用于把本章的 EN 55032/55035、IEC 61000-4-x 测试项和 PCB/线缆设计联系起来。

> 下一章进入练习 B：把功率级、保护、电池/多口和预兼容检查串成可运行的充电器仿真。

## 下一章

→ [练习 B 充电器仿真](./practice-b-charger-sim.md)
