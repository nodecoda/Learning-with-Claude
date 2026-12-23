# Ch 34 — 系统设计与面试：65W 双口 PD 充电器方案评审

> **目标**：把全课的协议、功率、热、保护、MCU、兼容、测试串成一次可执行的设计评审：从 10 条需求出发，完成器件选型、架构框图、状态机、热折返/OTP、测试计划、量产要点，并能在面试中回答「为什么用 24V 母线 + 双 buck」「双口插入如何避免过流」「MCU 死机如何保证安全」等问题。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4）。脚本：[`code/34_system_design.py`](./code/34_system_design.py)。本章的功率/热/状态机是教学评审模型；真实产品需要电子负载、温箱、协议分析仪、EMC/安规实验室（`guided`）。

## 为什么需要这个？

你前面已经学了：

- PD 协议：CC、BMC、Header、PDO/RDO、状态机、GoodCRC/Reset；
- 功率：buck-boost、CC/CV、保护、热、多口、认证；
- 固件：Cortex-M、TCPC、协议栈、RTOS、OTA；
- 测试：trace、示波器、兼容矩阵、HIL。

但面试官/评审不会按章节出题，而是给你一个**产品目标**：「做一个 65W 双口 PD 充电器，支持 PPS，兼容笔记本和手机，成本和体积有要求，怎么设计？」

这类问题考的是**系统权衡**，不是背答案。你需要：

1. 把模糊需求变成可验证的指标（REQ）；
2. 选拓扑、器件、MCU/TCPC、功率级；
3. 画出功率链与协议链；
4. 定义状态机，特别是双口插入、重协商、热折返、OTP 锁存/恢复；
5. 设计测试矩阵和量产校准；
6. 主动说出风险和未关闭项。

本章用一个 65W 双口案例把这些串起来；脚本输出可作为你面试/评审的「白板草稿」。

## 需求（教学示例）

脚本中的 10 条需求（REQ-01..10）：

| 编号 | 需求 | 验证方式 |
|---|---|---|
| REQ-01 | 输入 90–264Vac / 47–63Hz，满足目标市场安规与 EMC | 电网模拟器 + EMC/安规实验室 |
| REQ-02 | 双口总功率 65W：单口 20V/3.25A；双口 45W+20W | 电子负载 + 功率分析仪 |
| REQ-03 | PDO：5V/9V/15V/20V Fixed + PPS 3.3–21V/3A；BC1.2 回退 | PD 协议分析仪/合规套件 |
| REQ-04 | 效率 ≥89% @ 20V/3.25A；待机 <0.21W（按目标市场核对） | 功率分析仪 + 能耗法规核对 |
| REQ-05 | 25°C 满载可长期工作；45°C 降额；115°C OTP 保护 | 温箱 + 热电偶 + 满载老化 |
| REQ-06 | OVP/OCP/OTP/SCP；VBUS 放电到 vSafe0V；故障可诊断 | 故障注入 + 示波器 |
| REQ-07 | 安规/EMC：如 EN 62368-1、EN 55032 Class B（按市场） | 第三方认证预测试 |
| REQ-08 | 热插拔、3A/5A 线缆、dead-battery 5V 启动、插拔寿命 | 兼容性矩阵 + 插拔循环 |
| REQ-09 | 固件：看门狗、故障日志、产线校准与升级接口 | FCT/HIL + 故障注入 |
| REQ-10 | BOM/体积/散热目标与第二来源（具体数值由项目定义） | 成本表 + DFM 评审 |

注意 REQ-03 的陷阱：PPS 上限 3A，21V 时只有 63W，**不能宣称 65W PPS**；规格书必须如实写范围。这就是评审里的「规格诚实」。

## 器件选型与架构

### 选型表

| 模块 | 方案 | 理由 | 风险/未关闭项 |
|---|---|---|---|
| AC-DC 级 | 65–75W 反激 + 同步整流 + 安规器件 | 单路隔离输出，成本/效率平衡 | 变压器/EMI 需实测；65W 余量要够 |
| 中间母线 | 24V 母线（+ 电容/泄放） | 高于 20V 输出；成本低 | 输入跌落/满载时母线可能逼近 20V，需验证最低电压，预留 buck-boost |
| 输出功率级 | 双路同步 buck + 每口 VBUS load switch | 每口独立调压/限流/关断 | 双路 BOM/面积；20V 余量不足时改 buck-boost |
| 协议控制 | MCU（2× UCPD 或 MCU + 2× TCPC） | 单 UCPD 实例管不了双口；外挂 TCPC 复用协议栈 | 按键位/成本二选一；需确认具体 MCU 的 UCPD 实例数 |
| 采样保护 | 每口电流采样 + 独立硬件 OVP/OCP + NTC | 软件失效时硬件兜底 | 阈值/响应时间需示波器验证 |
| 放电/热管理 | VBUS 放电开关 + 变压器/功率管/PCB NTC | detach/故障快速泄放；采集最热点 | 放电时间、器件应力需实测 |

### 架构框图（脚本输出）

```text
  AC ─▶ EMI/保险丝 ─▶ 整流 ─▶ 65-75W 反激 ─▶ 24V 母线 ─┬─▶ Sync Buck A ─▶ Load SW A ─▶ USB-C A
                                                    └─▶ Sync Buck B ─▶ Load SW B ─▶ USB-C B
  MCU(协议+策略) ─ I2C/GPIO ─▶ TCPC/UCPD x2、功率级 PWM、电流采样、NTC、放电开关
  保护：每口硬件 OVP/OCP + 母线/变压器 OTP；VBUS 放电；PD 合同来自 TCPM/TCPC
```

为什么不是「单路 buck + 两个开关」？

- 双口需要不同电压（例如笔记本 20V、手机 9V）；单路只能输出一个电压，另一口只能 5V 或被动跟随。
- 双口需要独立限流/保护/断电；独立 buck + load switch 更容易隔离故障。
- 代价是双路电感/开关管/驱动/BOM；如果产品只需要「双口都 5V」或「共享同一电压」，单路 + 开关更便宜。

为什么不是「单 UCPD」？

- 每个 USB-C 口都需要独立的 CC 检测和 PD PHY；单 UCPD 通常只覆盖一个口（具体实例数以 MCU 手册为准）。
- 如果 MCU 只有 1 个 UCPD，就要外挂 TCPC（如 FUSB302）或选 2× UCPD 的型号。

## 状态机：双口插入、重协商与 OTP

脚本模拟了 5 个状态：

```text
IDLE / ACTIVE_SINGLE / ACTIVE_DUAL / RENEGOTIATE / FAULT_SAFE
```

### 关键时序

实测状态机轨迹：

```text
  t=  100ms [ACTIVE_SINGLE] CC attach A=laptop, tCCDebounce=100ms; Source_Capabilities -> Request/Accept/PS_RDY
  t=  100ms [ACTIVE_SINGLE] contract: A=20V/3.25A (65W) B=OFF
  t=  200ms [ACTIVE_DUAL] CC attach B=phone, tCCDebounce=100ms; Source_Capabilities -> Request/Accept/PS_RDY
  t=  200ms [ACTIVE_DUAL] contract: A=15V/3A (45W) B=9V/2.22A (20W)
  t=  225ms [RENEGOTIATE] foldback 95C: renegotiate: A=15V/2.96A (44.4W) B=5V/1A (5W)
  t=  250ms [RENEGOTIATE] foldback 105C: renegotiate: A=15V/2.26A (33.9W) B=5V/1A (5W)
  t=  255ms [FAULT_SAFE ] OTP 118C -> VBUS off + latch: A=OFF B=OFF
  t=  355ms [FAULT_SAFE ] detach A while FAULT_SAFE latched
  t=  355ms [FAULT_SAFE ] safe state: A=OFF B=OFF
  t=  455ms [FAULT_SAFE ] detach B while FAULT_SAFE latched
  t=  455ms [FAULT_SAFE ] safe state: A=OFF B=OFF
  t=  455ms [FAULT_SAFE ] plug A=laptop rejected: FAULT_SAFE latched; cool + reset required
  t=  955ms [IDLE       ] latch cleared after cool to 40C; replug required
  t=  955ms [IDLE       ] safe state: A=OFF B=OFF
  t= 1055ms [ACTIVE_SINGLE] CC attach A=laptop, tCCDebounce=100ms; Source_Capabilities -> Request/Accept/PS_RDY
  t= 1055ms [ACTIVE_SINGLE] contract: A=20V/3.25A (65W) B=OFF
```

解释：

1. **单口插入**：A 口 20V/3.25A=65W；B 口 OFF。
2. **双口插入**：先给 A 口降档到 15V/3A=45W，再给 B 口 9V/2.22A≈20W；总 65W。**必须先降后升**，否则瞬时总功率/电流超限触发 OCP（见 Ch 35 的 debug story）。
3. **热折返**：95°C 时 A 降到 15V/2.96A=44.4W、B 降到 5V/1A=5W；105°C 时 A 降到 33.9W；温度继续升到 118°C 触发 OTP，VBUS 全关并锁存。
4. **OTP 锁存**：在 `FAULT_SAFE` 期间拔出/插入都不恢复；需要冷却到 40°C 并重新插拔（脚本里的 `latch cleared after cool to 40C; replug required`）。
5. **恢复**：冷却 + 重新插入后回到 `ACTIVE_SINGLE` 65W。

为什么 OTP 要锁存而不是自动恢复？

- 自动恢复会让设备在过热临界点反复重启，形成打嗝/热循环，可能损坏器件或触发安规问题；
- 锁存 + 冷却 + 重新插拔给用户明确动作，也给硬件足够冷却时间；
- 真实策略可加 10°C 回差（如 115°C 触发、105°C 以下才允许恢复），并在故障日志里记录。

## 测试计划

| 编号 | 项目 | 阶段 | 内容 | 通过标准 |
|---|---|---|---|---|
| T-01 | PD 合规 | EVT/DVT | PD 协议分析仪/合规套件跑 PDO、Request/Accept/PS_RDY、Soft/Hard Reset、PPS | 全部通过 |
| T-02 | PPS 精度 | DVT | 20mV/50mA 步进、负载瞬态、纹波、不同线缆 | 误差/纹波在规格内 |
| T-03 | 保护 | EVT/DVT | OVP/OCP/OTP/SCP/短路/反接/线缆短路故障注入 | 按规格关断/锁存/恢复 |
| T-04 | 热与降额 | DVT/PVT | 25°C/45°C 满载 4h + 温升 + OTP 触发/恢复 | 不超温，降额符合曲线 |
| T-05 | 效率/待机 | DVT | 20V/3.25A、5V/3A、空载、待机功耗 | 满足 REQ-04 |
| T-06 | 兼容性 | DVT/PVT | 笔记本/手机/平板/游戏机 + 3A/5A/EPR 线 + 100+ 插拔 | 无死机/掉压/误判 |
| T-07 | EMC/安规 | DVT/PVT | 传导/辐射、ESD、浪涌、hi-pot、温升/异常测试 | 取得预认证通过 |
| T-08 | 量产测试 | PVT/MP | ICT/FCT、校准上下限、看门狗、固件升级/回滚 | 直通率与一致性达标 |

测试计划的要点：

- **T-01 合规**：不是只测「能握手」，还要测 Soft/Hard Reset、PPS、错误恢复、时序；
- **T-03 保护**：必须故障注入（短路、过压、过温、反接/线缆短路），并测量响应时间与 VBUS 放电；
- **T-04 热**：25°C/45°C 满载 4h，记录最热点（变压器/功率管/PCB/NTC）与降额曲线；
- **T-06 兼容**：设备矩阵 + 线缆矩阵 + 插拔循环，记录 quirk 与失败项；
- **T-07 认证**：EMC/安规必须第三方实验室（`guided`）；
- **T-08 量产**：ICT/FCT、校准、固件版本绑定、直通率。

## 量产要点

脚本列出的量产检查：

- **DFM/DFT**：测试点、ICT/FCT 夹具、烧录与校准工位、可维修性；
- **校准**：VBUS/IBUS 两点校准（增益+偏置）、OVP/OCP 阈值、PPS 精度抽检；
- **追溯**：SN 条码绑定固件版本、测试记录、关键器件批次；异常品隔离；
- **可靠性**：老化/burn-in、HALT、ORT 抽检、插拔寿命与跌落；
- **认证与变更**：USB-IF/安规/EMC 证书；PCN/ECN 与固件签名/回滚策略。

这里和 Ch 22 的 Bootloader/校准、Ch 15 的认证、Ch 28 的 HIL 是同一套体系：量产不是「烧个固件」，而是校准、追溯、可靠性、认证变更的闭环。

## 评审意见与结论

脚本给出「Conditional PASS」和 6 条意见：

1. **[架构]** 单个 UCPD 外设管不了双口 → 明确 2× UCPD 或 MCU+2× TCPC，按键位与成本二选一；
2. **[电源]** 24V 母线在输入跌落/满载时可能逼近 20V 输出 → 验证母线最低电压，预留 buck-boost 方案；
3. **[协议]** 双口插入时先降 A 再升 B；重协商顺序错会触发 OCP/VBUS 跌落 → 固件状态机强制顺序 + 软启动；
4. **[热]** OTP 锁存还是自动恢复 → 采用锁存到重新插拔（安全优先），并保留 10°C 回差测试项；
5. **[规格]** PPS 上限 3A，21V 时约 63W，不宣称 65W PPS → 规格书如实标注 PPS 范围；
6. **[范围]** 240W EPR 不在 65W 项目范围 → 明确 out of scope，记录下一代升级路径。

**结论**：条件通过；EVT 前必须关闭：双口 UCPD/TCPC 选型、24V 母线最低电压、重协商顺序与 OCP 验证。

这就是真实评审的样子：不是「都做完了」，而是列出关闭项、责任人和验证方法。

## 面试题与答案要点

### Q1：为什么用 24V 母线 + 双 buck？

- 24V 高于 20V 输出，buck 即可降压，成本低、效率高；
- 双 buck 让每口独立调压/限流/故障隔离，便于双口动态分配；
- 代价是双路 BOM/面积；要验证输入跌落/满载时母线最低电压，必要时改 buck-boost。

### Q2：双口插入如何避免 VBUS 跌落/过流？

- 先重协商高优先级口降功率，等 PS_RDY 完成后再给低优先级口升功率；
- 配合软启动、限流、电流前馈和 OCP 验证；
- 状态机强制「先降后升」，并记录合同变化日志。

### Q3：PPS 与 Fixed PDO 的区别？

- Fixed 是固定电压档（5/9/15/20V），RDO 只选 PDO 索引和电流；
- PPS APDO 支持 20mV/50mA 连续调压，RDO 带目标电压/电流；
- 对环路、ADC/DAC 精度、瞬态响应要求更高；21V/3A 只有 63W，不能宣称 65W PPS。

### Q4：MCU 死机如何保证安全？

- 独立硬件 OVP/OCP/OTP 比较器 + 栅极关断 + VBUS 放电；
- 看门狗 + 安全锁存 + 故障日志；
- 用 FMEA 验证单点故障，确保软件失效时硬件仍能关断。

### Q5：怎么做兼容性/协议测试？

- 充电器 × 设备 × 线缆矩阵 + 负例注入 + 协议抓包（PDO/RDO/trace）+ 长时老化；
- 输出兼容性报告与 quirk 列表；
- 真机覆盖笔记本/手机/平板/游戏机/legacy/EPR/dead-battery。

### Q6：3A/5A 线缆怎么处理？

- 5A 需要 e-marker 线；请求超出线缆能力必须降流（如 20V/3A）；
- 无 e-marker 时不得宣称 5A；EPR 还必须 `epr_capable`；
- 在选合同前裁剪 PDO，记录下来并提示用户。

### Q7：量产如何保证 20mV 精度？

- VBUS 采样两点校准（增益+偏置）+ 温度补偿；
- 产线上下限判定 + 批次抽检与统计过程控制；
- 用高精度源表/电子负载/协议分析仪验证。

### Q8：下一代 240W EPR 要改什么？

- 48V/5A 功率级与耐压/安规、EPR e-marker；
- PD3.1 Enter_EPR/KeepAlive；
- 热与保护重新评估（18W 损耗、Rth 更低）；
- 重新认证；连接器/线缆/PCB 铜厚/温升全部重算。

## 踩雷集锦

1. **把 PPS 21V/3A 说成 65W**：63W 就是 63W，规格书不要虚标；评审会直接问「你的 PPS 上限多少」。
2. **双口插入先升后降**：B 口先升压/加流，A 口还没降档，总功率/电流瞬间超限触发 OCP；必须先降 A 再升 B。
3. **单 UCPD 管双口**：CC 检测/TCPC 资源不够；要确认 MCU 的 UCPD 实例数或外挂 TCPC。
4. **24V 母线没有余量**：输入跌落或满载时母线可能掉到 20V 以下，buck 无法维持 20V 输出；要验证最低母线电压或改 buck-boost。
5. **OTP 自动恢复**：反复打嗝/热循环，可能损坏器件或违反安规；应锁存 + 冷却回差 + 重新插拔。
6. **只测能握手，不测错误路径**：Hard Reset、PPS 调压失败、线缆 3A、OVP/OCP/SCP 不测，量产后必炸。

## 系统设计评审怎么开

面试里的「系统设计」和公司里的评审会结构相似：先对齐需求，再看方案，最后收敛风险。把评审会拆成 60 分钟模板，你在白板上也能照这个顺序讲：

| 阶段 | 时长 | 主持人要问 | 产出 |
|---|---|---|---|
| 目标与边界 | 5 min | 产品形态？功率？口数？认证？ | 一句话目标 + 非目标 |
| 需求清单 | 10 min | 每条需求可测吗？优先级？ | REQ-01…REQ-nn |
| 架构与功率链 | 15 min | 母线电压？拓扑？效率/热预算？ | 框图 + 关键计算 |
| 协议与状态机 | 15 min | 谁主导？重协商顺序？错误恢复？ | 状态迁移 + 定时器 |
| 风险与验证 | 10 min | 最可能翻车的 3 件事？怎么提前发现？ | 风险登记表 |
| 结论与行动项 | 5 min | 谁在什么时候交付什么？ | owner + due date |

### 风险登记表示例

| ID | 风险 | 概率 | 影响 | 缓解措施 | Owner | 关闭条件 |
|---|---|---|---|---|---|---|
| R-01 | 3A 线缆导致 65W 降为 60W，用户投诉 | 高 | 中 | 在 PDO/包装标注；线缆检测；客服话术 | 产品/固件 | 兼容矩阵覆盖 + 说明文档评审 |
| R-02 | 双口同时插入时 OCP 误触发 | 中 | 高 | 先降后升 + 电流斜率限制 + 硬件比较器 | 固件/硬件 | 双口瞬态波形通过 |
| R-03 | 45°C 环境 240W 持续输出触发 OTP | 中 | 高 | 热降额 + 温度仿真 + 温箱验证 | 热/固件 | 温箱 45°C 连续 2h 无跳闸 |
| R-04 | I2C 干扰导致 TCPC 读失败 | 低 | 高 | 超时重试 + 安全态 + 看门狗 | 固件 | 故障注入 1000 次无死机 |
| R-05 | 认证 EMI 余量不足 | 中 | 中 | 预留 RC 吸收、展频、改板空间 | 硬件 | 预扫通过 |

### 需求变更怎么评估影响

评审后最常见的插曲是「加一个功能」。不要直接说「能做」，按四步评估：

1. **改哪条需求**：例如把 REQ-02 从 65W 双口改成 100W 双口。
2. **影响哪些模块**：功率级（bus/电感/开关管）、协议（PDO 表/EPR）、热（Rth/降额）、认证（温升/安规）、测试（矩阵/场景）。
3. **代价与风险**：BOM 成本、PCB 面积、开发周期、认证重跑。
4. **给选项**：A) 全量改；B) 先做 65W 预留 100W 焊盘；C) 不改，用单口 100W 替代。

面试官问「如果客户临时要加一个口怎么办」时，用这个框架回答比直接报工期更有说服力。

## 动手练习

1. 把 REQ-02 改成「双口 65W，A 口优先 65W，B 口最多 20W」，改写状态机的分配逻辑与测试用例。
2. 给状态机加 10°C 回差：115°C 触发 OTP，105°C 以下才允许清锁存；写出状态轨迹并用脚本验证。
3. 把 24V 母线改成 20V，重新评估 `buck` 是否还能维持 20V/3.25A；解释为什么需要 buck-boost。
4. 选一颗具体 MCU（如 STM32G0/G4）和 TCPC，核对 UCPD 实例数、I2C 地址、GPIO/中断、Flash/RAM 是否满足需求；写一页选型结论（`guided`）。

## 本章重点整理

- 系统设计 = 需求（REQ）→ 选型 → 架构 → 状态机 → 测试 → 量产 → 评审关闭项。
- 65W 双口典型方案：反激 + 24V 母线 + 双同步 buck + MCU + 2× UCPD/TCPC + 独立硬件保护。
- 双口重协商必须「先降后升」；热折返/OTP 锁存/冷却恢复要在状态机里明确。
- 规格要诚实：PPS 21V/3A=63W，不能标 65W；240W EPR 是下一代范围，不在 65W 项目里。
- 面试回答要落到「为什么这样选、代价是什么、怎么验证、风险是什么」。

## 自我检核

- [ ] 能画出 65W 双口的功率链与协议链，并解释为什么双 buck
- [ ] 能说清双口插入的重协商顺序与 OCP 风险
- [ ] 能解释 24V 母线余量问题与 buck-boost 备选
- [ ] 能说出 OTP 锁存/回差/恢复策略的理由
- [ ] 能回答 8 个面试题中的至少 6 个，并给出验证方法
- [ ] 能列出 EVT 前必须关闭的风险项

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Policy Engine、PPS/AVS、EPR、错误恢复与定时器。
  - **为什么读**：本章的状态机/合同/时序最终以 spec 为准。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF
  - **读哪里**：CC、e-marker、5A/EPR、连接器/线缆评级。
  - **为什么读**：解释 3A/5A/EPR 线与双口设计的物理边界。
- **[Linux Kernel Type-C Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档
  - **读哪里**：Type-C class、TCPM、TCPCI、mux/altmode、角色切换。
  - **为什么读**：Track B 面试会问 Linux 侧如何实现同样的角色/合同管理。
- **[IEC 62368-1](https://webstore.iec.ch/en/publication/27749)** — IEC
  - **读哪里**：安全、温升、过压/过流/防火外壳相关条款（需购买标准全文）。
  - **为什么读**：OTP/OVP/外壳/认证的法规依据；65W 产品必须过。
- **《Fundamentals of Power Electronics》** — Robert W. Erickson, Dragan Maksimović（Springer）
  - **读哪里**：Buck/Boost、损耗、环路、热设计。
  - **为什么读**：解释 24V 母线、双 buck、效率/损耗/热预算的底层公式。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2nd ed. 2023）
  - **读哪里**：需求、调试、功耗、量产工程习惯。
  - **为什么读**：把系统设计落到团队协作与工程流程。

> 下一章把技术能力转成职业叙事：Track A/B 路线、STAR 项目、debug story、兼容性报告与 30/60/90 天计划。

→ [Ch 35 职业路线与项目作品集](./35-career-portfolio.md)
