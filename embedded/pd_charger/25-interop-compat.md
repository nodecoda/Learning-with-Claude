# Ch 25 — 互操作兼容矩阵、线缆边界与 quirk 灰名单

> **目标**：把“设备 × 充电器 × 线缆”的组合展开成可审计的互操作矩阵；理解线缆裁剪、PPS/EPR 边界、传统快充回退和 quirk 灰名单如何影响最终合同；能用 150 组合的 modeled evidence 发现逻辑缺口，并设计真机测试计划、问题库和回归门禁。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，只用标准库）；脚本为 [`code/25_interop_compat.py`](./code/25_interop_compat.py)，核心兼容逻辑来自 [`code/practice_d_compat.py`](./code/practice_d_compat.py)，PD 报文与 PDO/RDO 模型来自 [`code/pd_core.py`](./code/pd_core.py)。本章全部矩阵行是**确定性教学仿真（modeled evidence）**，不是真机兼容报告，也不是 USB-IF 认证结果。

## 为什么需要这个？

协议能握手，只说明“这一条消息在模型里走通了”。真实产品还要回答更多问题：

- 同一款 65W 充电器，接手机、笔记本、平板、掌机和“只认 5V 的基础设备”，分别会拿到什么合同？
- 5A/EPR 请求遇到 3A 线、非 EPR 线时，是失败、降功率，还是把 PDO 钳位后继续谈？
- 设备声明了 PPS 偏好，但有 `pps_max_15v` 或 `no_pps` 这类 quirk，充电器会不会给出设备不接受的高压 PPS？
- 私有快充（QC3/QC4/AFC/SCP/UFCS）与 PD 的优先级怎么排，什么时候才回退到 5V/BC1.2？
- 矩阵 `ok=100%` 到底证明了什么，不能证明什么？如果明天换一根线、换一个固件版本，怎么知道没有回归？

互操作兼容不是“拿几台手机插一下”。它需要**可重复的组合矩阵 + 明确的证据等级 + 可追踪的 quirk 灰名单 + 真机回归**。本章先把这个组合空间缩成 150 行模型，再说明如何把它扩展成实验室里的真机测试计划。

## 先建立直觉

把一次兼容协商想成一条“先裁剪、再匹配、最后回退”的流水线：

```text
DeviceProfile                 ChargerProfile                Cable
  max V/I                       PDO 表                         e-marker
  prefer_pps                    legacy 列表                    rated current
  PPS 范围                      fault 注入                     EPR capable
  quirks 灰名单
        │                             │                            │
        └──────────────┬──────────────┴────────────────────────────┘
                       ▼
              _effective_pdos()
        5A 钳到线缆上限；非 EPR 线丢掉 >20V PDO
                       │
                       ▼
              选合同（设备偏好优先）
        PPS：取 PPS 上限并应用 quirk；Fixed：取最高可接受功率
                       │
          ┌────────────┴─────────────┐
          ▼                          ▼
      PD 合同成功                PD 无合适合同
      Fixed / PPS                    │
                                     ├─ 有共同 legacy → QC/AFC/SCP
                                     └─ 没有 → PD 5V 或 BC1.2 兜底
```

这里有两个容易混淆的概念：

1. **`ok=True` 只表示“模型给出了一个可用合同”**。它不表示功率达到设备期望，不表示 PPS 调压精度合格，也不表示真机不会因为 GoodCRC 丢失、线缆压降或热降额而掉合同。
2. **`cable_limited=True` 表示最终合同被线缆限制**。被限制不等于失败：可能从 20V/5A 降到 20V/3A，也可能从 48V/5A 降到 20V/5A；它恰恰是兼容性回归最该盯住的行。

## 核心：运行脚本与真实输出

在仓库根目录执行：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/pd_charger/code/25_interop_compat.py
```

本机真实输出（2026-12-23，Python 3.14.4；与 `.scratch/pd_samples/group3.txt` 的 25 段一致）：

```text
== 充电器能力（modeled） ==
  65w         pdos=5 max_power= 65.0W legacy=('QC3', 'AFC')
  100w        pdos=5 max_power=100.0W legacy=('QC4', 'SCP')
  240w        pdos=7 max_power=240.0W legacy=('QC4',)
  5v_only     pdos=1 max_power=  7.5W legacy=()
  legacy_only pdos=1 max_power=  7.5W legacy=('QC3', 'AFC')

== 线缆能力（modeled） ==
  c3a   e_marked=False rated=3000mA effective=3000mA epr=False
  c5a   e_marked=True  rated=5000mA effective=5000mA epr=False
  epr5a e_marked=True  rated=5000mA effective=5000mA epr=True

== 兼容矩阵（固定 3A 线缆 c3a；F=PD Fixed P=PD PPS *=线缆受限） ==
device (类别)             65w         100w        240w        5v_only     legacy_only 
phone_pps (手机)          P11V/3.0A   P11V/3.0A   F9V/3.0A    F5V/1.5A    QC39V/2.0A  
phone_legacy (手机)       F9V/2.0A    F9V/2.0A    F9V/2.0A    F5V/1.5A    QC39V/2.0A  
phone_pps_quirk (手机)    P15V/3.0A   P15V/3.0A   F20V/3.0A*  F5V/1.5A    F5V/1.5A    
laptop_65w (笔记本)        F20V/3.0A*  F20V/3.0A*  F20V/3.0A*  F5V/1.5A    F5V/1.5A    
laptop_100w (笔记本)       F20V/3.0A*  F20V/3.0A*  F20V/3.0A*  F5V/1.5A    F5V/1.5A    
laptop_epr (笔记本)        F20V/3.0A*  F20V/3.0A*  F20V/3.0A*  F5V/1.5A    F5V/1.5A    
tablet_pd (平板)          F15V/3.0A   F15V/3.0A   F15V/3.0A   F5V/1.5A    F5V/1.5A    
tablet_no_pps (平板)      F15V/3.0A   F15V/3.0A   F15V/3.0A   F5V/1.5A    F5V/1.5A    
handheld_15v (掌机)       P15V/3.0A   P15V/3.0A   F15V/3.0A   F5V/1.5A    F5V/1.5A    
basic_device (基础设备)     F5V/1.5A    F5V/1.5A    F5V/1.5A    F5V/1.5A    F5V/1.5A    

== 线缆敏感性（同一 charger/device，换 c3a/c5a/epr5a） ==
  laptop_100w@100w       c3a=F20V/3.0A*  c5a=F20V/5.0A  epr5a=F20V/5.0A
  laptop_epr@240w        c3a=F20V/3.0A*  c5a=F20V/5.0A*  epr5a=F48V/5.0A
  handheld_15v@65w       c3a=P15V/3.0A  c5a=P15V/3.0A  epr5a=P15V/3.0A

== 已知 quirk 统计（modeled） ==
  declared phone_pps_quirk  quirks=['pps_max_15v', 'no_pps_above_15v']
  declared tablet_no_pps    quirks=['no_pps']
  applied  pps_max_15v        6/150 combos
  applied  no_pps            15/150 combos
  applied  no_pps_above_15v   0/150 combos
  注：no_pps_above_15v 仅在 DeviceProfile 中声明，practice_d_compat 未实现该谓词 -> 需实测确认。

== 汇总（150 组合 = 10 设备 × 5 充电器 × 3 线缆） ==
  total=150 ok=150 failed=0 ok_rate=100.0%
  fallback=54 legacy_fallback=6 cable_limited=15 quirk_device_combos=30
  category 手机    ok= 45/45  (100.0%)
  category 笔记本   ok= 45/45  (100.0%)
  category 平板    ok= 30/30  (100.0%)
  category 掌机    ok= 15/15  (100.0%)
  category 基础设备  ok= 15/15  (100.0%)
  charger  65w         ok= 30/30  cable_limited=5
  charger  100w        ok= 30/30  cable_limited=5
  charger  240w        ok= 30/30  cable_limited=5
  charger  5v_only     ok= 30/30  cable_limited=0
  charger  legacy_only ok= 30/30  cable_limited=0

== Evidence 分类 ==
  [modeled] 150/150 行由 practice_d_compat.run_compat 确定性仿真生成。
  [bench-required] e-marker 实际读取、PPS 精度、线缆 IR 压降、热降额与真实设备灰名单。
  结论：本矩阵只证明模型行为与 quirk 逻辑，不代表实物兼容性认证。
```

## 怎么读这份矩阵

### 1. 150 组合从哪里来

矩阵不是随机抽取，而是固定三维笛卡尔积：

| 维度 | 取值 | 数量 | 作用 |
|---|---|---:|---|
| 设备 | 手机 3、笔记本 3、平板 2、掌机 1、基础设备 1 | 10 | 覆盖 PPS 偏好、无 PPS、EPR、legacy 和 5V-only |
| 充电器 | 65W、100W、240W、5V-only、legacy-only | 5 | 覆盖 Fixed/PPS/EPR、纯 5V 和传统快充 |
| 线缆 | c3a、c5a、epr5a | 3 | 覆盖无 e-marker 3A、e-marker 5A、EPR 5A |
| 合计 | 10 × 5 × 3 | **150** | 每行一个可复现组合 |

### 2. 汇总数字的真实含义

- `total=150 ok=150 failed=0 ok_rate=100.0%`：模型对每个组合都返回了合同。原因是 `run_compat()` 最后有 PD 5V 默认/BC1.2 兜底；它证明“不会无合同”，不是“每台设备都拿到满功率”。
- `fallback=54`：54 行走了回退路径。进一步拆分是 **48 行 PD 5V 默认回退 + 6 行传统快充回退**；其中 `legacy_fallback=6` 对应 QC3 协议（设备与充电器 legacy 交集命中）。
- `cable_limited=15`：15 行最终合同被线缆限制。按线缆拆分为 `c3a=10`、`c5a=3`、`epr5a=2`。这和“3A 线限制 5A 请求”“非 EPR 线丢掉 >20V PDO”一致。
- `quirk_device_combos=30`：声明了 quirk 的设备共 2 个 × 5 个充电器 × 3 根线 = 30 行；注意这是“带 quirk 设备参与的组合数”，不等于所有 quirk 都实际生效。
- `ok=45/45`、`45/45`、`30/30`、`15/15`、`15/15`：按类别统计全为 100%，再次说明 `ok` 是“可给电”的粗指标，不是体验或功率满足率。

### 3. 线缆敏感性：同一对设备只换线

最醒目的三行是：

```text
laptop_100w@100w   c3a=F20V/3.0A*  c5a=F20V/5.0A  epr5a=F20V/5.0A
laptop_epr@240w    c3a=F20V/3.0A*  c5a=F20V/5.0A*  epr5a=F48V/5.0A
handheld_15v@65w   c3a=P15V/3.0A  c5a=P15V/3.0A  epr5a=P15V/3.0A
```

- `laptop_100w@100w`：c3a 只能给 20V/3A，换成 c5a 才拿到 20V/5A；两者都 `ok=True`，但功率差 40W。
- `laptop_epr@240w`：c3a 被钳到 20V/3A，c5a 仍因非 EPR 丢掉 28V/36V/48V，只能 20V/5A；只有 epr5a 拿到 48V/5A。`c5a` 行的星号来自 `epr_limited`，不是失败。
- `handheld_15v@65w`：三根线都谈成 PPS 15V/3A。原因是设备的 PPS 上限就是 15V、电流 3A，线缆没有进一步限制合同；这提醒我们“线缆能力够”不等于“一定用满”。

### 4. quirk 统计：声明、命中、未实现要分开

- `phone_pps_quirk` 声明了 `pps_max_15v` 和 `no_pps_above_15v`。`pps_max_15v` 在 6/150 行命中：5 个充电器中只有 65W 和 100W 带 PPS，两台各配 3 根线，共 6 行记录 `quirk pps_max_15v applied`。
- `tablet_no_pps` 声明 `no_pps`。模型直接跳过 PPS，改走 Fixed，共 15/150 行（1 设备 × 5 充电器 × 3 线）。
- `no_pps_above_15v` 是 **0/150**：它只在 `DeviceProfile.quirks` 里声明，`practice_d_compat.py` 没有实现对应谓词。这个 0 不是“设备没问题”，而是“模型没测这个谓词”；必须进真机确认。

## 底层机制：一次合同是怎么选出来的

### 1. 线缆先裁剪 PDO

`practice_d_compat.py:68` 的 `_cable_rating()` 先算线缆上限：

```text
e_marked=False                  → max_i = min(3000, rated)
e_marked=True 且 rated>=5000    → max_i = 5000
e_marked=True 且 rated<5000     → max_i = rated
EPR capable = e_marked and epr_capable
```

`practice_d_compat.py:82` 的 `_effective_pdos()` 在选合同之前裁剪：

- Fixed PDO 电压 `>20000mV` 且线缆不支持 EPR：直接丢弃，并写 `drop ... cable not EPR`；
- Fixed/PPS 电流超过线缆上限：构造钳位后的 PDO，并写 `clamp ... by cable`；
- PPS 电压上限被限制在 `21000mV`，这是模型的 PPS 范围边界。

这一步的顺序很重要：**先裁剪再选合同**。否则会先选中 48V/5A，后来才发现线不存在，或者把已钳位的 `cable_limited` 记错。

### 2. 设备偏好与 quirk 决定候选

`run_compat()`（`practice_d_compat.py:116`）分别建立 PPS 候选和 Fixed 候选：

- 设备 `prefer_pps=True` 且没有 `no_pps`：遍历 PPS APDO，电压上限取 `min(PDO max, device.pps_max)`，若 `pps_max_15v` 命中再钳到 15V；电压向下取整到 20mV 步进，电流取 PDO 与设备上限的最小值。
- 设备不偏好 PPS 或 PPS 候选为空：使用 Fixed 候选，按设备可接受的最大电压和电流计算功率。
- 最终 `best = max(candidates, key=功率)`；Fixed 若只选到 5V 且设备需要更高电压，会触发 legacy 回退判断。

### 3. 回退顺序与“安全最后防线”

选择的优先级是：

```text
PD PPS（设备偏好且可用）
  → PD Fixed（最高可接受功率）
  → 共同 legacy 协议（QC3/QC4/AFC/SCP/UFCS 交集）
  → PD 5V 默认 / BC1.2（1500mA 级别）
  → 无可用合同时 ok=False
```

这个顺序解释了为什么 `fallback=54` 不是 54 个错误：多数是“设备本来只要 5V”或“5V-only 充电器”的合理落点。真正的错误应该把 `ok=False`、合同功率显著低于期望、`cable_limited` 异常、`notes` 出现非预期 drop/clamp 分开看，不能只盯 `ok`。

### 4. 模型里的 GoodCRC 注入

`run_compat()` 接受 `drop_goodcrc`，传入 `PDSimulator`（`pd_core.py:671`）。例如 `practice_d_compat.py` 的 `goodcrc_retry_compat` 场景在第 2 次发送丢 GoodCRC，模拟重试后仍能建立合同。它验证的是“重试逻辑不会把一次瞬时链路错误放大成谈判失败”；真实链路还要用协议分析仪抓 BMC 波形和 GoodCRC 时序，属于 `guided`。

## 证据等级：modeled evidence 与 real evidence 怎么标

这是本章最重要的工程习惯：**不要把仿真输出写成“兼容性结论”**。建议统一使用下面的标签：

| 证据等级 | 来源 | 能证明什么 | 不能证明什么 | 产物 |
|---|---|---|---|---|
| `modeled` | `25_interop_compat.py` / `practice_d_compat.py` | 行列逻辑、PDO 裁剪、quirk 谓词、回退顺序、统计一致性 | 真机接受度、e-marker 实读、PPS 精度、热/时序 | 150 行 CSV/JSON、脚本版本、参数快照 |
| `bench` | 示波器、电子负载、程控电源、温箱、协议分析仪 | 台架上的 VBUS/CC/BMC、稳态/瞬态、温升趋势 | 全量设备兼容、正式认证 | 波形、负载截图、原始日志 |
| `field` | 真实手机/笔记本/线缆，用户场景 | 特定样本的兼容性与体验 | 统计显著性、认证合规 | 样本清单、固件/线缆批次、复现步骤 |
| `certified` | 认可实验室 / USB-IF 合规测试 | 规范与认证范围内的符合性 | 所有第三方设备都一定兼容 | 报告编号、测试计划、样机版本 |

输出里的 `[modeled] 150/150`、`[bench-required]` 就是证据边界。写报告时可以这样标注：

```text
结论：150/150 组合在 practice_d_compat 模型中有可用合同（modeled evidence，
脚本 25_interop_compat.py@2026-12-23，未运行真机）。
待验证：e-marker 实读、PPS 20mV 精度、3A/5A 线缆 IR 压降、45C 热降额、
真实设备 quirk 灰名单；需按 Ch 24/28 的 bench/HIL 计划补证。
```

## 真机测试计划：从 150 行模型到实验室矩阵

模型只能筛选“该测什么”，不能替代真机。建议把真机计划分成四层：

### 第 1 层：装包冒烟（smoke）

- 选 1 台 65W、1 台 100W、1 台 240W 样机；每台配 1 根 3A、1 根 5A、1 根 EPR 5A 线。
- 选 3 台代表性设备：PPS 手机、Fixed 笔记本、5V-only 小设备。
- 每组合至少完成：attach、Source_Capabilities、Request、Accept、PS_RDY、稳态 5 分钟、拔插 20 次。
- 记录：合同 PDO/RDO、VBUS/IBUS、GoodCRC 次数、重试次数、异常复位、表面温度。

### 第 2 层：组合矩阵（matrix）

- 把模型中的 10 类设备换成真实样机，每类至少 2 个品牌/型号；线缆至少覆盖“随机附赠、第三方 3A、第三方 5A、EPR 5A”。
- 每个组合跑 `5V/9V/15V/20V` 与 PPS 关键点（如 5V、9V、11V、15V、20V），不要只测最高档。
- 对 `cable_limited` 行单独做功率核对：模型预测 20V/3A，不代表真机一定在 3A 内稳定工作；要测线缆压降、接触电阻和温升。
- 对 `legacy_fallback` 行单独测 QC/AFC 协议握手；确认是“设备接受”还是“只掉到 5V 后误判”。

### 第 3 层：异常与压力（stress）

- 热：25°C、45°C、满载、连续 1 小时；记录降额点和恢复点。
- 电：负载阶跃、短路、过流、输入跌落、VBUS 纹波；确认保护不误触发、不反复重启。
- 协议：GoodCRC 丢失、CRC 错误、硬复位、软复位、PPS 连续调压、EPR Enter/KeepAlive。
- 机械：插拔寿命、偏角、湿手/灰尘场景；CC 短路/浮空必须能被检测并安全关断。

### 第 4 层：证据归档

- 每个组合生成一条记录：设备型号/固件、线缆型号/e-marker、充电器版本、合同、波形文件、温度、结论、证据等级。
- 失败项进入问题库；修复后必须回跑同一组合和相邻组合，不能只跑失败那一行。

## quirk 灰名单管理：不要把它写成“魔法 if”

quirk 是设备/线缆/充电器之间的已知例外，不是规范外的永久补丁。建议把灰名单做成**版本化、可过期、可审计的规则表**：

```text
规则 ID：Q-0007
匹配条件：device_vid_pid / 设备能力声明 / 线缆 e-marker / 固件版本范围
作用域：仅 PPS 电压上限，不改 Fixed PDO，不影响其他设备
动作：PPS vmax = min(vmax, 15000mV)，并记录 applied 原因
证据：真机协议 trace + 复现次数 + 失效样本
状态：active / pending-verify / expired / disabled
负责人 / 到期日 / 关联 issue / 回归用例 ID
```

管理原则：

1. **声明与实现分离**：`declared` 是设备资料的假设，`applied` 是代码实际命中。像 `no_pps_above_15v` 这种只声明未实现的项，必须在报表里显示 `0/150` 并进入待办，而不是当作已覆盖。
2. **匹配条件最小化**：能用能力位/PDO 范围判断的，不要用“品牌 + 型号”硬编码；必须硬编码时，记录 VID/PID、固件范围和证据来源。
3. **作用域最小化**：`pps_max_15v` 只影响 PPS 电压上限，不应顺手改 Fixed 或全局 20V 能力。
4. **可过期**：每条 quirk 有到期日和复核条件；设备固件更新、线缆换批次后重新验证，避免“三年前的补丁永久生效”。
5. **可观测**：日志里打印规则 ID 和命中原因；否则现场只看到“电压怎么被限制了”，无法追责和回滚。

## 问题库与回归：把一次失败变成长期资产

问题库至少包含以下字段：

| 字段 | 示例 | 用途 |
|---|---|---|
| Issue ID | `IOP-0042` | 唯一追踪 |
| 症状 | 240W 接 5A 非 EPR 线只给 20V/5A | 人在现场能搜到 |
| 组合 | `laptop_epr × 240w × c5a` | 精确复现 |
| 证据 | 协议 trace、VBUS 波形、模型行号 | 区分 modeled/bench |
| 根因 | 线缆不支持 EPR，PDO 被裁剪 | 修逻辑还是修文档 |
| 修复 | 增加 `epr_limited` 标记/文档说明 | 可回滚 |
| 回归用例 | `matrix[epr_240w_bad_cable]` + 真机 smoke | 防止再犯 |
| 状态/负责人/期限 | open / closed / waived | 门禁管理 |

回归门禁建议：

- 每次改 PDO 表、线缆裁剪、quirk 或回退顺序，必须重跑 `25_interop_compat.py`，并对 `cable_limited`、`fallback`、`legacy_fallback` 三个计数做 diff。
- 真机回归至少保留“黄金组合”：一台 PPS 手机、一台 100W 笔记本、一台 EPR 设备、一根 3A 线、一根 5A 线、一根 EPR 线。
- 对新 quirk 增加一条负例：不命中时结果必须保持原合同；命中时只改变允许的字段。
- 报告里同时保存脚本输出和样本清单；只贴“100% pass”截图不算证据。

## 进一步用法：扩展矩阵和做差异分析

当前脚本的扩展点在 `25_interop_compat.py:31` 的 `interop_devices()`、`practice_d_compat.py:187` 的 `chargers()` 和 `:212` 的 `cables()`。建议保持“数据与逻辑分离”：

```python
# 伪代码：只新增数据，不改选合同逻辑
devs["phone_new"] = DeviceProfile(
    "phone_new", max_voltage_mv=11000, max_current_ma=3000,
    prefer_pps=True, pps_max_mv=11000, quirks=("pps_max_15v",),
)
# 增加一行后重跑，比较矩阵差异：
# total / ok / fallback / legacy_fallback / cable_limited / quirk applied
```

做差异分析时，不要只看总数。把旧矩阵和新矩阵按 `(device, charger, cable)` 对齐，输出四类变化：

- 合同从 Fixed 变 PPS，或 PPS 变 Fixed；
- 电压/电流/功率发生钳位变化；
- `cable_limited`、`fallback`、`legacy_fallback` 翻转；
- `notes` 新增/删除的 drop/clamp/quirk 证据。

这样才能回答“这个改动到底影响了 150 行里的哪几行”。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| 只测 1 台手机 + 1 根线 | 快、便宜 | 覆盖不到线缆/设备差异，最容易误判 | 早期冒烟，不可作为放行依据 |
| 150 行 modeled 矩阵 | 可重复、能穷举组合、能回归 | 不是真机，参数是教学假设 | 设计阶段筛选、代码回归 |
| 真机 bench 矩阵 | 能看到真实波形/温升/协议 | 成本高、样本有限、环境敏感 | 样机阶段、认证前预兼容 |
| 认可实验室 + USB-IF | 规范符合性证据 | 周期长、费用高、不等于所有第三方 | 量产前认证 |
| 版本化 quirk 灰名单 | 可解释、可过期、可回滚 | 维护成本高，需真实证据 | 量产设备兼容维护 |

## 踩雷集锦

- **错误直觉：`ok=150/150` 就是“150 种组合全部兼容”。**
  正确认识：`ok` 只表示模型给出了合同；48 行是 5V 默认回退，6 行是 legacy 回退，15 行被线缆限制。兼容报告必须同时看合同功率、`fallback`、`cable_limited` 和证据等级。

- **错误直觉：`cable_limited=True` 就是失败。**
  正确认识：它表示最终合同被线缆钳位/裁剪，可能是安全降级（20V/5A 线拿不到 48V，但仍可用 20V/5A）。真正要判断的是降级后功率是否满足设备需求、是否触发设备拒绝或掉电。

- **错误直觉：设备声明了 `no_pps_above_15v`，统计里 0/150 就说明它没问题。**
  正确认识：`no_pps_above_15v` 在模型里只有声明、没有实现谓词，所以 0/150 是“未覆盖”，不是“已验证”。这类字段必须显式标成待实现/待真机验证。

- **错误直觉：先选最高功率合同，再考虑线缆。**
  正确认识：必须先按线缆裁剪 PDO，再选合同。否则会选中不存在的 48V/5A 或 5A PDO，产生错误的 `ok` 和错误的 `cable_limited`。

- **错误直觉：quirk 就是给某品牌加一个 if，越早加越省事。**
  正确认识：无作用域、无过期、无证据的 quirk 会变成永久技术债；还会掩盖真正的 PDO 编码、线缆或固件问题。每条规则都要有匹配条件、作用域、证据和回归用例。

- **错误直觉：模型 100% 通过，就不需要真机矩阵。**
  正确认识：模型不包含 e-marker 实读、PPS 20mV 精度、线缆 IR 压降、接触电阻、热降额、EMI 和真实设备固件差异。真机测试计划是模型的下游，不是可选项。

## 进阶：再往深一层

- **能力协商的“声明 vs 实际”**：设备可能声明支持 20V，但在低电量、热降额或特定固件下只接受 9V；矩阵要记录“声明能力”和“实际稳态合同”两列。
- **线缆组合**：e-marker、C-to-C 线、A-to-C 线、转接头、延长线会改变 CC 和电流能力；把线缆当成独立维度，而不是充电器附件。
- **统计化灰名单**：当样本超过几十台时，用“设备族 + 固件区间 + 失败率”管理，而不是单台硬编码；但任何自动规则都要保留人工复核和回滚。
- **与 Ch 26/27 的衔接**：兼容矩阵发现“能谈但会振荡/误过流/过热”的行，进入 Ch 26 的诊断树；发现“握手慢/效率低/BOM 高”的版本差异，进入 Ch 27 的优化模型。
- **与 Ch 28 的衔接**：真机矩阵最终要落到 HIL/自动化回归，脚本输出、示波器波形和问题库记录应能自动归档。

## 动手练习

1. 跑 `25_interop_compat.py`，把 `c3a/c5a/epr5a` 三根线固定为同一设备/充电器，手算 `laptop_epr@240w` 的 PDO 裁剪过程，核对 `notes` 和最终合同。
2. 在 `interop_devices()` 里新增一个 `phone_no_pps`（`prefer_pps=True, quirks=("no_pps",)`），重跑并解释它为什么走 Fixed。
3. 实现 `no_pps_above_15v` 谓词：当 PPS 电压上限 >15V 时禁用 PPS，观察 `applied` 计数从 0/150 变成多少，并补一个“15V 以下仍可用 PPS”的负例。
4. 把 `chargers()` 里的 240W 改成不支持 EPR 的版本，跑矩阵并列出所有受影响的 `(device, cable)` 行；解释 `cable_limited` 与 `epr_limited` 的差别。
5. **guided**：为 `laptop_100w@100w` 写一份真机测试记录模板（设备型号、线缆 e-marker、合同、VBUS/IBUS、GoodCRC/重试、温度、证据等级），至少包含 3 个必填字段和 1 个失败判定条件。

## 本章重点整理

- 150 = 10 设备 × 5 充电器 × 3 线缆；本章输出是 **modeled evidence**，不是真机兼容报告。
- 汇总：`ok=150/150`、`ok_rate=100%`、`fallback=54`（48 个 5V + 6 个 legacy）、`legacy_fallback=6`、`cable_limited=15`。
- quirk：`pps_max_15v=6/150`、`no_pps=15/150`、`no_pps_above_15v=0/150`；最后一项是未实现谓词，不是已验证无问题。
- 正确顺序是“线缆裁剪 PDO → 设备偏好/quirk 选候选 → legacy/5V 回退”；`cable_limited` 是降级信号，不是失败信号。
- 证据要分层标注 `modeled / bench / field / certified`；真机计划至少覆盖冒烟、组合矩阵、异常压力和归档。
- quirk 灰名单要有规则 ID、匹配条件、作用域、证据、状态、到期日和回归用例；问题库要能追到具体组合和修复。
- 回归不要只看 `ok`，要同时 diff `fallback`、`legacy_fallback`、`cable_limited` 和 `notes`。

## 自我检核

- [ ] 能说出 150 组合的三个维度各是多少，以及为什么 `ok=100%` 仍不能宣称真机兼容。
- [ ] 能解释 `fallback=54` 中 48 和 6 分别来自哪里，`cable_limited=15` 为什么不是失败。
- [ ] 能画出 `_cable_rating()` → `_effective_pdos()` → 候选选择 → legacy/5V 回退的顺序。
- [ ] 能解释 `pps_max_15v=6/150` 与 `no_pps_above_15v=0/150` 的区别。
- [ ] 能写出 `modeled / bench / field / certified` 四类证据的边界和产物。
- [ ] 能为一个新 quirk 写出匹配条件、作用域、过期策略和至少一个负例回归。

## 延伸阅读

- **USB-IF**，*USB Power Delivery Specification*（USB PD 3.1/3.2，官方规范）：重点读 Source/Sink 能力、PDO/RDO、PPS/AVS、Reset 与互操作相关章节，按当前官方版本核对。
- **USB-IF**，*USB Type-C Cable and Connector Specification*（官方规范）：重点读 CC 逻辑、Rp/Rd、e-marker、5A 与 EPR 线缆要求。
- **USB-IF Compliance**（官方合规与测试程序页面）：查看 PD/Type-C 合规测试计划、测试工具和认证流程，区分预兼容与正式认证。
- **Linux kernel documentation**：`power_supply` 与 `thermal` 子系统文档，了解充电器/电池上报和热降额在 Linux 侧的接口边界。
- **Chromium EC 源码**：`include/usb_pd.h`、`common/usb_pd_protocol.c` 与 `driver/tcpm/`，对照开源 PD 策略和 TCPM 实现。
- **TI 官方产品页**：TPS25750 USB-C/PD 控制器数据手册与设计资料；**ST 官方产品页**：STM32G0/G4 与 UCPD 参考手册，核对具体型号的 PDO/EPR 能力。

模型帮我们找到“该测什么”，真机故障则会告诉我们“为什么模型不够”。下一章进入七类症状的诊断树。

→ [Ch 26 故障诊断树：7 类症状与第一现场证据](./26-fault-debug.md)
