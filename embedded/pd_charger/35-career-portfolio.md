# Ch 35 — 职业路线与项目作品集：把课程变成面试证据

> **目标**：把学到的 PD 协议、功率、MCU、Linux Type-C 能力转成可投递的作品集：选 Track A（充电器/MCU 固件）或 Track B（Linux Type-C/PD），用 STAR 讲项目、用 debug story 讲排障、用兼容性报告讲质量，并制定 30/60/90 天计划。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4）。脚本：[`code/35_career_portfolio.py`](./code/35_career_portfolio.py)。脚本里的技能评分、STAR、debug story、兼容性矩阵都是**示例/教学模板**，投递前必须替换成你的真实项目证据。

## 为什么需要这个？

学完 36 章不代表面试官知道你学了什么。招聘方只看到三样东西：

1. **简历**：能不能在 10 秒内看出你做过 PD、什么规模、什么结果；
2. **项目叙事**：能不能在 3 分钟里讲清背景、你的职责、技术动作、量化结果；
3. **排障能力**：能不能讲一个真实的 bug，从现象到根因到防复发，而不是「我们调了一下就好了」。

很多转岗者卡在最后一步：技术题会答，但项目讲成「我照着 SDK 做了个充电器」；debug 讲成「我改了个参数就好了」。这一章给你三个模板：

- **STAR**：项目/功能级叙事；
- **Debug story**：故障级叙事（现象→复现→证据→假设→根因→修复→验证→防复发）；
- **兼容性报告**：质量级叙事（设备×线缆×充电器矩阵、quirk、失败项）。

同时给你两条路线的差异和 30/60/90 天计划。注意：Track B 不是「更高级」，而是技能栈/反馈环/目标岗位不同；先用作品集验证兴趣再投入。

## 两条路线对比

| 维度 | Track A：充电器/MCU 固件 | Track B：Linux Type-C/PD |
|---|---|---|
| 核心能力 | MCU 外设/裸机/RTOS、PD 状态机、功率级/环路/热、硬件联调与认证 | Linux 内核 tcpm/tcpci/fusb302/ucsi、typec/mux/altmode、power_supply/thermal、DT/ACPI 与上游 |
| 典型去向 | 充电器/电源/消费电子厂；固件/系统工程师 | 笔记本/手机/SoC/OS 厂；内核/平台工程师 |
| 你的优势 | C/C++、状态机、调试、协议理解 | Linux 内核、驱动、子系统、上游社区经验 |
| 需要补 | CC 物理层、功率电子、CAN/EMC/认证 | PD 协议细节、USB-C 生态、硬件时序 |
| 作品集 | QEMU 裸机 PD Source、双口固件、兼容矩阵、热/保护仿真 | Linux TCPM/TCPC 阅读笔记、驱动 patch、power_supply/thermal 调试、兼容矩阵 |
| 反馈环 | 板子/仪器/固件迭代快，但依赖硬件 | 代码/日志/内核可本地复现，但依赖平台/上游 |

### 技能画像与路线匹配度（教学示例）

脚本给了一个示例画像：

```text
profile: {'mcu_fw': 4, 'power': 3, 'pd_proto': 4, 'linux': 2, 'c_embed': 4, 'debug': 3, 'sys_design': 3, 'compat': 3}
Track A 充电器/MCU            fit= 72.0  短板(<3)=无
Track B Linux Type-C/PD    fit= 61.0  短板(<3)=['linux']
建议：先补当前最想走路线的前两大短板；两条路线共用的 PD 协议/调试/系统设计可迁移。
```

注意：示例里 `linux=2` 是「按 PD 场景自评」，不是说你 Linux 能力差。你有强 Linux 内核背景，Track B 的 `linux` 项可以很快提到 4–5；真正要补的是 USB-C/PD 生态与硬件时序。

你可以这样改脚本里的 `profile`：

```python
profile = {"mcu_fw": 3, "power": 2, "pd_proto": 4, "linux": 5,
           "c_embed": 5, "debug": 4, "sys_design": 3, "compat": 2}
```

跑一遍看 Track A/B 的 fit，再决定先补哪两项。

## STAR：项目/功能级叙事

### 模板

```text
S（Situation）：背景/规模/约束（产品、功率、协议、时间/成本）
T（Task）：你的个人职责/所有权（不是团队做什么）
A（Action）：技术动作（可验证的架构/算法/调试/测试，至少 3 个关键词）
R（Result）：量化结果/影响（效率、兼容率、时延、缺陷率、认证/量产）
```

### 示例：65W 双口 PD 充电器固件（Track A）

```text
S: 课程/自研 65W 双口 PD 充电器，需支持 PD3.0/PPS、双口动态功率分配与 3A/5A 线缆兼容。
T: 负责协议状态机与功率分配策略：实现 PDO/PPS 协商、双口热插拔重协商、OCP/OTP 保护与产线测试接口。
A: 用 MCU + 2x TCPC 实现 Source 策略机：插入先降高优先级口（20V/3.25A->15V/3A）再升新口；加 tCCDebounce 去抖、PPS 20mV/50mA 量化、NTC 热折返与硬件 OVP 兜底；用协议分析仪抓 PDO/RDO/trace 做 12 款设备 x 3 种线缆矩阵测试。
R: 双口 45W+20W 契约稳定，20V/3.25A 满载效率 90.2%，PPS 调压误差 <20mV，兼容性矩阵 36 组通过率 100%（2 个 quirk 已记录）。
```

评分 100/100 的检查点：

- S 背景清晰（≥20 字）；
- T 明确个人职责/所有权；
- A 技术动作具体（≥3 个关键词）；
- R 结果可量化；
- R 有业务/质量影响；
- 篇幅精炼（100–500 字）。

> **重要**：示例中的 90.2%、<20mV、36 组 100% 都是课程合成数据。投递前必须换成你真实测到的数字，否则面试官追问「怎么测的」会露馅。

## Debug story：故障级叙事

### 模板

```text
现象 -> 复现/范围 -> 证据 -> 假设 -> 根因 -> 修复 -> 验证 -> 防复发
```

### 示例：双口插入手机时笔记本偶发 Hard Reset

```text
标题：双口插入手机时笔记本偶发 Hard Reset（20V 掉到 5V）

现象：已给笔记本 20V/3.25A 供电，再插入手机时约 1/20 次笔记本掉到 5V 并触发 Hard Reset。
复现：65W 双口样机，固件 v0.3；笔记本 20V/3.25A + 手机 9V/2A；插拔 200 次复现 11 次；1m 3A 线。
证据：协议抓包显示 B 口 Request/Accept/PS_RDY 早于 A 口降档；电流探头见 4.8A 尖峰 > OCP 4.5A；MCU 日志显示 A 口合同仍为 20V/3.25A。
假设：重协商顺序错误：先给 B 升压/加流，A 未降档，总输入功率超限触发 OCP。
根因：dual_port_attach() 先处理新口合同再调用 rebalance_port(A)，且输出缺少软启动斜坡。
修复：改为先发 A 口降档 Source_Capabilities 并等 PS_RDY，再给 B 升档；加 20ms 软启动与 max_total_power 断言。
验证：2000 次插拔 + 100 次满载热插拔 0 复现；尖峰 4.8A -> 3.4A，OCP 4.5A 不触发；A 口保持 20V/3.25A。
防复发：增加重协商顺序单元测试与 HIL 回归；OCP 事件写入故障日志并在产线抽测。
```

这个故事的亮点：

- **现象可观测**：用户/测试能看到 20V 掉 5V；
- **复现清楚**：环境 + 200 次复现 11 次，不是「偶尔」；
- **证据链**：协议抓包 + 电流探头 + MCU 日志，三类证据互相印证；
- **根因到代码位置**：`dual_port_attach()` / `rebalance_port(A)`，不是「时序问题」；
- **修复具体**：先降后升 + 软启动 + 断言；
- **验证量化**：2000 次 0 复现，尖峰 4.8A→3.4A；
- **防复发**：单元测试 + HIL 回归 + 故障日志 + 产线抽测。

面试时，这类故事比「我常用示波器」有说服力得多。

## 兼容性报告：质量级叙事

### 元数据与表头

一份兼容性报告至少要有：

- 充电器型号/硬件版本/固件版本/测试日期/测试人/仪器与线缆清单；
- 每行：设备、profile（请求 V/I）、线缆、请求、实际、协议、结果、备注；
- 统计：总数、PASS、PASS_WITH_QUIRK、FAIL、非失败率、一次通过率；
- 失败项：状态/owner/复现步骤/抓包附件；
- quirk：owner/复现步骤/原始抓包/固件版本。

### 示例矩阵

```text
device         profile     cable       req              neg              proto          result           note
laptop_65w     20V/3.25A   3A 1m       20V/3.25A        20V/3.25A        PD Fixed       PASS             满载 65W
laptop_100w    20V/5A      3A 1m       20V/5A           20V/3A           PD Fixed       PASS_WITH_QUIRK  3A 线限流，记录 quirk
android_pps    PPS 9V/3A   3A 1m       9003mV/3010mA    9000mV/3000mA    PD PPS         PASS             20mV/50mA 量化
phone_legacy   QC2 9V      3A 1m       9V               9V/2A            QC2            PASS             D+/D- 回退
laptop_epr     48V/5A      3A 1m       48V/5A           20V/3A           PD Fixed       PASS_WITH_QUIRK  非 EPR 线拒绝 EPR 并降级
bad_cable_5a   20V/5A      无 e-marker  20V/5A           20V/3A           PD Fixed       PASS_WITH_QUIRK  无 e-marker 限 3A
dead_battery   5V default  3A 1m       5V/3A            5V/3A            Type-C default PASS             dead-battery 启动
tablet_20v     20V/3A      5A e-mark   20V/3A           5V/3A            PD Fixed       FAIL             偶发 PD 协商超时（待定位）
```

统计：

```text
total=8 PASS=4 QUIRK=3 FAIL=1 非失败率=87.5% 一次通过率=50.0%
```

模板完整性评分 71/100，缺两项：

- 负例/故障注入（过流/短路/OTP）还没进矩阵；
- quirk 没有 owner/复现步骤/原始抓包。

这正是面试官会追问的地方：**「你的 FAIL 怎么定位？quirk 是谁负责？有没有原始抓包？」** 一份好报告不是「全 PASS」，而是能看出你如何管理未知。

## 30/60/90 天行动计划

### Track A（充电器/MCU 固件）

- **30 天**：完成 PD 状态机 + 功率级实验与测试基线（本课 Ch 03–15、练习 A/B）；
- **60 天**：双口分配/热/OCP 固件与 HIL（Ch 16–28、练习 C/D）；
- **90 天**：兼容性矩阵 + STAR/debug story + 认证预测试（Ch 29–35、Final）。

### Track B（Linux Type-C/PD）

- **30 天**：读 `tcpm`/`tcpci`/`power_supply` 源码，并在真机看 sysfs/uevent；
- **60 天**：写/改一个 TCPC 或 mux 驱动片段，跑通 probe/remove/中断；
- **90 天**：提上游补丁或完成一次真实 bug 的 debug story + 兼容性报告。

### 每周节奏建议

| 时间 | 动作 |
|---|---|
| 周一 | 选一个真实问题/场景，写清复现步骤与验收标准 |
| 周二–周四 | 读源码/跑脚本/改一个参数或驱动，记录证据 |
| 周五 | 写 1 页 debug 笔记/兼容性表格，更新作品集 |
| 周末 | 跑全部 pytest + Final，检查链接与数据是否过期 |

## 作品集就绪度检查

脚本输出：

```text
STAR=100 Debug=100 Compat=71 综合=90.3/100
检查清单：[ ] 1 个量化 STAR 项目  [ ] 1 个端到端 debug story  [ ] 1 份兼容性报告 [ ] 可复现代码/日志  [ ] 1 页项目架构图
结论：先补评分低于 80 的项，再按目标岗位定制简历；示例数据需替换为真实项目证据。
```

投递前的 5 件套：

1. **1 个量化 STAR 项目**：65W 充电器、PD 状态机、Linux TCPM 驱动任选其一；
2. **1 个端到端 debug story**：从现象到防复发，带抓包/日志/代码位置；
3. **1 份兼容性报告**：设备×线缆×充电器，含 quirk/FAIL/owner；
4. **可复现代码/日志**：本课 `embedded/pd_charger/code/` 可作为起点，最好再加自己的改动与测试；
5. **1 页项目架构图**：功率链 + 协议链 + 保护/测试闭环。

## 简历与面试话术

### 简历项目 bullet 示例

- **65W 双口 PD 充电器协议与功率仿真**：实现 PD Fixed/PPS/AVS 状态机、PDO/RDO、CRC-32/BMC、GoodCRC 重试与 Hard Reset；用 Python/QEMU 验证 11 个端到端场景与 105 行兼容矩阵；定位线缆 3A 降级、45°C 热降额（1847mA/36.94W）等边界。
- **Cortex-M3 裸机 PD Source 固件**：实现向量表/链接脚本/SysTick/UART/TCPC 寄存器模型，完成 Source_Capabilities→Request→Accept→PS_RDY 与 PPS 9V 调压；设计 OVP/I2C 超时安全态并通过 7 项 QEMU 回归测试。
- **Linux Type-C/PD 学习与调试**：梳理 `typec`/TCPM/TCPCI/`power_supply`/thermal 数据流；在目标机用 sysfs/uevent/dmesg 验证角色与充电属性（按实际经历填写）。

### 面试开场 60 秒

> 「我有多年 Linux 内核和 C/C++ 经验，最近系统补了 USB-C/PD 协议和充电器固件。我用 Python 建了 PD 协议/功率/兼容模型，做了 105 行兼容矩阵和 11 个端到端场景；又在 QEMU Cortex-M3 上写了裸机 PD Source，跑通了 Fixed/PPS 握手和 OVP/I2C 安全态。我的差异化是把协议状态机、功率/热和保护、以及 Linux Type-C/power_supply 连起来看，而不是只会调一个 SDK。」

### 常见追问

- **「你做过真实板子吗？」** 诚实说：本课是仿真+QEMU，真实板子/仪器是 `guided`；如果你后来补了真机，讲清板子型号、仪器、实测数据和差异。
- **「为什么从 Linux 转嵌入式？」** 强调共性（状态机、驱动、中断/并发、调试）与差异（确定性、功耗、硬件约束），不要贬低原方向。
- **「你最大的短板？」** 给出具体项（如真实功率级调参/EMC/认证经验），并说明你的补法（实验/仪器/导师/项目）。
- **「为什么选 Track A/B？」** 用作品集和 30/60/90 天计划说明，而不是「都行」。

## 踩雷集锦

1. **把课程数据当真实项目数据**：示例里的 90.2%、36 组 100% 是合成数据；简历/面试必须替换成你真实测到的数字，并能解释测量方法。
2. **STAR 只写团队成果**：面试官要你的个人职责与所有权；「我们做了」不如「我负责状态机与重协商顺序，具体改了…」。
3. **Debug story 没有根因到代码/机制**：只写「时序问题/改了个参数」没有说服力；要写函数名、寄存器、抓包证据、验证数据。
4. **兼容性报告只报 PASS**：真正的报告会列出 FAIL/quirk/owner/复现步骤/原始抓包；「全 PASS」通常意味着测得太少。
5. **把 Track B 当成「更高级」**：两条路线技能栈不同；先选目标岗位，再用作品集验证兴趣。
6. **简历堆关键词**：写了 PD3.1/EPR 但讲不清 Enter_EPR/KeepAlive/线缆门槛，面试一问就露馅；每个关键词都要有证据。

## 作品集目录与展示方式

一个能让面试官在 2 分钟内看懂的 PD 作品集，建议按下面结构组织（可以是一个 Git 仓库或一页 Notion/PDF）：

```text
pd-portfolio/
├── README.md              # 60 秒简介：目标岗位、3 个核心数字、目录
├── 01-star.md             # 一个量化 STAR（问题→方案→数据→结果）
├── 02-debug-story.md      # 一次端到端故障定位（含 trace 片段）
├── 03-compat-report.md    # 兼容性矩阵摘要 + 3 个典型 quirk
├── 04-architecture.md     # 65W 双口架构图 + 选型理由
├── 05-code/               # 链接到本课 code/ 或你自己的实现
└── 06-guided-plan.md      # 尚未完成、需要真机/仪器的验证计划
```

展示时遵守三条原则：

- **先给结论，再给证据**：第一页写「65W 双口 PD 3.1 Source，PPS/EPR，11 场景回归通过」，后面再展开。
- **数字必须可追溯**：每个数字旁边写清来自哪个脚本/测试/日志；没有真机就写「仿真」，不要含糊。
- **保留失败与边界**：面试官更想看你知道什么没做、为什么没做、准备怎么做。

## 面试反问清单与沟通

反问环节不是「随便问问」，而是展示你理解岗位的产品、团队和边界。可以准备 3 类问题：

| 类别 | 可问的问题 | 你在意的点 |
|---|---|---|
| 产品 | 主要做充电器、车充、Hub 还是笔记本主板？功率段和口数？ | 协议/功率/嵌入式哪块占比最大 |
| 技术栈 | MCU 是裸机还是 RTOS？用的是哪家 TCPC/PD 控制器？ | 你的 C/Linux 经验能否直接用上 |
| 协作 | 固件、硬件、测试怎么分工？兼容性问题的闭环流程？ | 跨职能协作是否成熟 |
| 验证 | 有没有协议分析仪、温箱、电子负载和 HIL？ | 你能否做「实测」而不只是仿真 |
| 成长 | 新人前 3 个月最重要的交付是什么？ | 岗位期望是否清晰 |

关于薪资与职级，建议不要在第一轮技术面主动报具体数字，而是：

1. 先问清岗位范围、汇报线、团队规模和产品阶段；
2. 用「我目前在看 X–Y 区间，具体取决于职责和整体包」给出区间，而不是单点；
3. 把「总包」拆成月薪、年终、股票/期权、补贴、签约金和成长机会；
4. 如果对方给的范围低于预期，先确认职级与职责是否匹配，再决定是否继续。

### 面试后的复盘

每次面试结束 24 小时内写 5 行复盘：

- 被问到但没答好的 1 个问题；
- 哪个项目故事讲得最顺、为什么；
- 面试官反复追问的点（往往就是岗位核心）；
- 下次要补的一个证据（脚本/图/数据）；
- 对这家公司的新判断。

坚持复盘 5 次，你会明显感觉到问题从「协议细节」收敛到「你能否交付」，这正是 JD 想招的人。

## 动手练习

1. 用 `35_career_portfolio.py` 的模板，写一份你自己的 STAR：把 S/T/A/R 换成你在本课做的真实改动（例如「修复 GoodCRC 重试」「实现 1847mA 热降额」）。
2. 写一个 debug story：从本课的一次失败/修改出发（例如 08 脚本语法错误、4ms/5ms 去抖边界、QEMU POST 失败），按 8 段模板写清证据与防复发。
3. 把练习 D 的 105 行矩阵导出成 Markdown 表格，补上 FAIL/quirk 的 owner 与复现步骤；算一次非失败率。
4. 选 Track A 或 Track B，写 30/60/90 天计划，每周至少一个可验证产出（代码/日志/报告/补丁）。
5. 找一位同学/同事做 15 分钟模拟面试：你讲 60 秒开场 + 1 个 STAR + 1 个 debug story，让对方追问「怎么测的/根因是什么/如果线缆不对会怎样」。

## 本章重点整理

- 作品集三件套：量化 STAR、端到端 debug story、带 quirk/FAIL/owner 的兼容性报告。
- STAR 要突出个人职责、技术动作与量化结果；debug story 要覆盖现象→复现→证据→假设→根因→修复→验证→防复发。
- Track A 偏充电器/MCU 固件，Track B 偏 Linux Type-C/PD；两者共用 PD 协议/调试/系统设计，先用作品集验证兴趣。
- 所有示例数据必须替换为真实证据；诚实标注 `guided`/未实测，比编造「实测」更可信。
- 30/60/90 天计划把学习变成可交付：代码、日志、报告、补丁、面试故事。

## 自我检核

- [ ] 能在 60 秒内讲清你的背景、本课项目与目标岗位
- [ ] 有 1 个 STAR，每个 R 都有可解释的测量方法和真实数字
- [ ] 有 1 个 debug story，根因能落到代码/机制，验证有前后对比
- [ ] 有 1 份兼容性报告，至少包含 FAIL/quirk/owner/复现步骤
- [ ] 能说出 Track A 与 Track B 的差异，以及你选哪一个、为什么
- [ ] 能列出 3 个你目前不会/需要 `guided` 的项，并给出补法

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：协议/策略/EPR/定时器；面试被追问细节时的最终依据。
  - **为什么读**：简历写 PD3.1/EPR 就要能讲清 Enter_EPR、KeepAlive、线缆门槛。
- **[Linux Kernel Type-C Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档
  - **读哪里**：typec class、TCPM、TCPCI、mux/altmode；Track B 面试的核心。
  - **为什么读**：你有内核背景，把 `typec`/`power_supply` 讲成故事是差异化优势。
- **[Linux Kernel Power Supply Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档
  - **读哪里**：属性、单位、充电/热管理接口；Ch 32 的延伸。
  - **为什么读**：面试 Track B 时常问「怎么从内核看充电状态」。
- **[USB-IF Compliance](https://www.usb.org/compliance)** — USB-IF
  - **读哪里**：PD/Type-C 合规测试项目。
  - **为什么读**：把「兼容矩阵」与「正式认证」区分开，面试时更专业。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2nd ed. 2023）
  - **读哪里**：工程习惯、调试、功耗、团队协作与项目交付。
  - **为什么读**：从「会写代码」到「能交付产品」的思维转变。
- **《The Linux Kernel Module Programming Guide》** — Peter Jay Salzman 等（开源）
  - **读哪里**：驱动模块、设备模型、中断/并发基础。
  - **为什么读**：Track B 写 TCPC/mux 驱动前的热身；配合内核源码阅读。

> 恭喜你走到这里。回到 [README](./README.md) 的课程地图，检查你的能力自评表，选一个 Final 场景继续深挖成自己的作品集项目。

→ [Final Project：端到端 PD 充电器](./final-project-pd-charger.md)
