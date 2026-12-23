# 练习 C — ADR + 架构评审报告

> **目标**：把 Ch 23–26 的产品约束、C4/ADR、容量成本与安全评审合成一次真实的架构决策：为“多租户冷链温度监控平台”写一份可执行 ADR、一份带风险与质量属性的评审报告，并用 SQL 找出当前数据里的 3 个问题、给出可验收的整改项。

> **环境**：Ubuntu 26.04 x86_64，PostgreSQL 18.7 + TimescaleDB 2.25.1（`postgres://iot:iot@127.0.0.1:5432/iotlab`），Python 3.14.4（只用标准库做容量复算）。本练习中的容量数字与 SQL 输出均为 2026-12-23 本机实测；真实云报价、MQTT 压测与生产集群行为标 `guided`。

## 背景与动机

一家做冷链物流的公司准备上线 **ColdChain 温度监控平台**，给食品/药品运输车队提供“多租户 + 设备管理 + 温度曲线 + 超温告警 + OTA”的服务。当前是 v1 内部试用版，已经暴露出一批问题，CTO 要求你在两周内完成一次架构评审，并给出一个明确的技术决策。

已知业务约束：

- 2 个租户（`acme`、`beta`），5,000 台温度设备；每 30 秒上报一条，payload 约 200 B；合同要求遥测保留 **180 天**。
- 12 个月内目标扩到 **10 倍设备（50,000 台）**，但团队只有 2 名后端、1 名前端、1 名固件工程师，没有专职 SRE。
- 设备侧：Teltonika 工业网关装在冷链车上，汇聚车内 BLE/RS485 温度传感器，再经蜂窝网络上行；部分场景是 ESP32 直连。
- 现有 v1 架构：

```
+----------------------+      MQTT/TCP 1883      +----------------------+
| Teltonika 网关 / ESP32| ----------------------> | Mosquitto 2.0.22     |
| (每辆车 1 台网关)     |                         | 单节点，开发期配置     |
+----------------------+                         +----------+-----------+
                                                            | 订阅
                                                            v
+----------------------+     SQL 5432             +----------------------+
| React 运维面板        | <-----WebSocket/HTTP----| Go 单体 API          |
| 查看曲线 / 下发命令    |                         | 接入 + 告警 + OTA     |
+----------------------+                         +----------+-----------+
                                                            |
                                              +-------------+-------------+
                                              | PostgreSQL 18 + TimescaleDB |
                                              | 设备/租户/影子/遥测/OTA      |
                                              +-----------------------------+
```

v1 已知问题（来自事故与值班记录）：

1. 一次联调中，`acme` 的面板看到了 `beta` 的设备记录；当时靠人工删缓存临时恢复，根因没查清。
2. 按当前保留策略粗略估算，遥测 180 天可能超过 1 TB，值班同学担心单机磁盘和备份窗口。
3. 一次 Mosquitto 重启后，大量设备同时重连，接入服务 CPU 打满；没有正式容量与重连退避方案。
4. OTA 目前只把固件放对象存储、设备通过 HTTPS 下载；没有强制验签与回滚门禁。
5. 监控、日志、数据库、Broker 的权限边界和故障演练都没有文档，评审没有“证据”。

你的任务不是“把 v1 推倒重写”，而是在现有团队能力与预算内，做一次有依据的架构决策与评审。

## 任务规格

### 产出 1：一份 ADR（三选一）

从下面三个决策中**任选一个**写一份 ADR，编号自定（例如 `ADR-0007`）：

- **A. 接入层选型**：Teltonika 网关直连 + Mosquitto 单节点，还是引入 EMQX；如果选 EMQX，说清集群、认证、ACL 与运维成本。注意 Teltonika 是网关厂商，不是 MQTT Broker，不要把两者混为一谈。
- **B. 遥测存储选型**：PostgreSQL + TimescaleDB vs InfluxDB vs ClickHouse。
- **C. 设备认证方案**：一机一密（每设备独立密钥/证书）vs mTLS 客户端证书 vs 配网 token + 短期凭证。

ADR 必填项（缺一项即扣分）：

| 部分 | 要求 |
|---|---|
| Title / Status / Date | 决策标题、状态（Proposed/Accepted/Superseded）、日期 |
| Context | 业务约束、当前架构、团队能力、不可变前提（至少 4 条） |
| Decision | 一句话结论 + 关键配置/边界（谁负责什么） |
| Alternatives | 至少 2 个被认真比较的替代方案，写清放弃原因 |
| Consequences | 正面、负面、风险缓解；不能只写优点 |
| Validation | 怎么证明决策有效：指标、压测、验收命令或评审证据 |
| Reversibility | 如果 6 个月后要换，迁移路径和不可逆成本是什么 |

ADR 模板（直接复制，填完再写正文）：

```markdown
# ADR-0007: <决策标题>

- Status: Proposed | Accepted | Superseded
- Date: 2026-12-23
- Owners: <角色/负责人>

## Context
<业务约束、当前规模、团队能力、现有架构、不可变前提（至少 4 条）>

## Decision
<一句话结论 + 关键配置/边界：谁负责什么、数据放哪、如何隔离>

## Alternatives
| 方案 | 优点 | 缺点 | 选择/放弃原因 |
|---|---|---|---|
| A | | | |
| B | | | |
| 现状 | | | |

## Consequences
- 正面：
- 负面：
- 缓解与触发重评条件：

## Validation
- 压测/测试/监控指标：

## Reversibility
- 迁移路径与不可逆成本：
```

### 产出 2：一份架构评审报告

必须包含：

1. **风险清单**：至少 6 条，字段：ID、风险、可能性、影响、等级（P0/P1/P2）、证据/触发条件、Owner、缓解动作。
2. **质量属性场景**：至少 4 条，用“来源 → 刺激 → 制品 → 环境 → 响应 → 度量”格式，覆盖安全、性能、可用性、可运维性。
3. **容量与成本粗算**：给出公式、假设与当前/10x 两档结果；每个数字要能复算，不能只写“大约够用”。
4. **3 个可执行整改项**：按优先级排序，每条含：问题、动作、验收标准（命令/测试/监控指标）、预计工作量（人日）。
5. **结论**：明确写“可以上线 / 有条件上线 / 不可以上线”，并列出阻断条件。

评审报告骨架（确保六块都在，评审时按顺序过）：

```markdown
# 架构评审报告：ColdChain v1

## 1. 范围与假设
<评审对象、版本、未覆盖的边界、容量假设>

## 2. 风险清单
<风险表：ID、风险、可能性、影响、等级、证据、Owner、缓解>

## 3. 质量属性场景
<安全 / 性能 / 可用性 / 可运维性，每条带度量>

## 4. 容量与成本
<公式、假设、当前与 10x 结果、敏感度>

## 5. 整改项
<P0/P1/P2、动作、验收命令、工作量、截止时间>

## 6. 结论
<可以上线 / 有条件上线 / 不可以上线 + 阻断条件 + 复评时间>
```

### 产出 3：排查与验证任务

在 `iotlab` 库里用下面前缀建 mock 数据（`prac_c_*`），找出至少 **3 个**数据或配置问题，并给出证据与修复建议（第 4 个为加分）：

```sql
SET client_min_messages TO warning;
DROP TABLE IF EXISTS prac_c_acl, prac_c_telemetry, prac_c_devices, prac_c_tenants;

CREATE TABLE prac_c_tenants (
  tenant_id text PRIMARY KEY,
  name text NOT NULL,
  expected_retention_days int NOT NULL,
  configured_retention_days int NOT NULL
);
CREATE TABLE prac_c_devices (
  device_id text PRIMARY KEY,
  tenant_id text NOT NULL REFERENCES prac_c_tenants(tenant_id),
  model text NOT NULL
);
CREATE TABLE prac_c_telemetry (
  device_id text NOT NULL,
  tenant_id text NOT NULL,
  msg_id text NOT NULL,
  ts timestamptz NOT NULL,
  temp_c numeric(5,2) NOT NULL
);
CREATE TABLE prac_c_acl (
  tenant_id text NOT NULL,
  username text NOT NULL,
  pattern text NOT NULL,
  permission text NOT NULL
);

INSERT INTO prac_c_tenants VALUES
  ('acme', 'Acme Cold Chain', 180, 180),
  ('beta', 'Beta Fresh', 180, 7);
INSERT INTO prac_c_devices VALUES
  ('dev-001', 'acme', 'sensor-v1'),
  ('dev-002', 'acme', 'sensor-v1'),
  ('dev-101', 'beta', 'sensor-v1');
INSERT INTO prac_c_telemetry VALUES
  ('dev-001', 'acme', 'm-001', '2026-12-23 10:00:00+00', -2.10),
  ('dev-001', 'acme', 'm-001', '2026-12-23 10:00:00+00', -2.10),
  ('dev-001', 'acme', 'm-002', '2026-12-23 10:00:30+00', -2.05),
  ('dev-002', 'acme', 'm-003', '2026-12-23 10:00:15+00', 2.40),
  ('dev-101', 'acme', 'm-004', '2026-12-23 10:00:20+00', -18.20),
  ('dev-101', 'beta', 'm-005', '2026-12-23 10:00:25+00', -18.30);
INSERT INTO prac_c_acl VALUES
  ('acme', 'acme-gw-01',  'telemetry/acme/dev-001/#', 'readwrite'),
  ('acme', 'acme-panel',  'telemetry/+/+',           'read'),
  ('beta', 'beta-gw-01',  'telemetry/beta/dev-101/#', 'readwrite'),
  ('beta', 'beta-panel',  'telemetry/beta/#',         'read');
```

要求：用 SQL/命令定位问题，把**真实输出**贴进报告；结束时执行 `DROP TABLE prac_c_acl, prac_c_telemetry, prac_c_devices, prac_c_tenants;` 清理，不在课程目录留临时文件。

### 约束与评分

- 所有数字给公式与假设；未实测的性能/压缩比要标“假设，需 benchmark 验证”。
- 只改自己的实验目录（`.scratch/iot_fullstack/`），不修改课程章节。

### 评分标准表（满分 100）

| 维度 | 权重 | 满分标准 | 常见扣分 |
|---|---:|---|---|
| ADR 决策质量 | 20 | 约束清楚；至少 3 个方案比较（含现状）；结论具体；负面后果与重评条件明确 | 只列优缺点不做决定；没有替代方案；没有验证方法 |
| 风险清单 | 15 | 6 条以上，含等级、证据/触发条件、Owner、缓解动作 | 泛泛写“安全风险”；无证据；无优先级 |
| 质量属性场景 | 15 | 4 条以上，来源/刺激/制品/环境/响应/度量齐全，覆盖安全、性能、可用性、可运维性 | 写“系统要快/要安全”；度量不可测 |
| 容量与成本 | 15 | 公式正确、假设显式、当前与 10x 都能复算，区分实测与假设 | 只给结论数字；单位错；把假设当实测 |
| 3 个整改项 | 15 | 按 P0/P1/P2 排序，有动作、验收命令/测试、工作量 | 整改项不可执行；没有验收标准 |
| SQL 排查 | 10 | 找出 3 个核心问题并贴真实输出，给出根因与修复 | 只贴查询不贴结果；修复无约束/测试 |
| 表达与证据 | 10 | 结论先行、表格清晰、引用文件/命令/输出，区分实测与 `guided` | 空话；无结论；把猜测写成事实 |
| 加分挑战 | +5–10 | 迁移 ADR 含切流/回滚；或 CI 检查脚本可运行且实测 | 只写想法不落地 |

## 期望输出示例

ADR 的结论应像这样（片段）：

```text
ADR-0007: 遥测存储采用 PostgreSQL + TimescaleDB
Status: Accepted (2026-12-23)
Decision: 单集群内使用 TimescaleDB hypertable 存遥测，按时间分 chunk，
          按 (device_id, time desc) 建索引；180 天保留 + 连续聚合降采样。
          暂不引入 InfluxDB/ClickHouse，触发条件见 Consequences。
```

评审报告的风险行示例：

| ID | 风险 | 可能性 | 影响 | 等级 | 证据 | Owner |
|---|---|---|---|---|---|---|
| R-01 | API 未按 tenant_id 过滤导致跨租户数据泄露 | 高 | 严重 | P0 | `prac_c_telemetry` 中 `dev-101` 归属与租户列不一致；无跨租户负向测试 | 后端 |

容量行示例（真实计算结果，假设见参考解答）：

```text
5,000 台 × 每 30s 一条 = 166.67 msg/s = 14,400,000 条/天
200 B × 14,400,000 = 2.88 GB/天（原始 payload）
180 天累计 518.4 GB；按 2.5x 行/索引开销 = 1,296 GB；按 5x 压缩 = 259.2 GB
```

SQL 证据示例：

```text
 device_id | msg_id | copies
-----------+--------+--------
 dev-001   | m-001  |      2
(1 row)
```

## 如果你卡住了

1. **ADR 写成技术对比表**：ADR 的核心是“在什么约束下做了什么决定、放弃了什么、怎么验证”。先把 4 条不可变前提写出来（团队能力、预算、保留期、现有 PostgreSQL），再选方案。
2. **容量算不清**：从“设备数 × 每天上报次数 × 单条字节”开始，单位统一用 GB（10^9 字节）；再单独乘行开销和压缩比，每个系数写来源或标“假设”。
3. **质量属性场景不可测**：不要写“系统要快”，写“5,000 台设备每 30 秒上报，接入服务 p95 入库延迟 < 100 ms，持续 30 分钟”。来源、刺激、响应、度量四件事缺一不可。
4. **风险清单太虚**：每条风险要能指向证据（SQL 结果、代码位置、配置片段、事故记录）和触发条件；没有证据的写成“待验证假设”，不要伪装成结论。
5. **SQL 找不到问题**：先看“同一实体在不同表的归属是否一致”（join），再看“同一去重键是否出现多次”（group by having），最后看“通配符是否跨租户”（正则匹配 `telemetry/+/+` 或 `#`）。


## 评审追问清单（现场用）

评审会不要逐页念文档，用下面 8 个问题逼出证据：

1. 租户 A 拿到租户 B 的 `device_id` 直接调 API，哪一层返回 404？有测试吗？
2. `tenant_id` 从 token 取还是从请求体/query 取？如果服务被内部调用，上下文怎么传？
3. MQTT 的 ACL 最小能收到什么主题？设备能不能订阅 `#` 或 `telemetry/+/+`？谁验证过？
4. 设备密钥/证书泄露后，如何只吊销这一台？证书有效期多长？
5. OTA manifest 由谁签名？私钥在哪？设备怎么防止降级到有漏洞的旧版？
6. Mosquitto/PostgreSQL 重启时，设备重连和积压数据怎么处理？有没有重连抖动与限流？
7. 180 天保留期是谁执行？如果保留任务失败，多久能发现？租户配置和合同一致吗？
8. 这次决策如果 6 个月后要推翻，迁移路径是什么？哪些表/接口会被锁死？

## 实现步骤建议

### Step 1：锁定约束与基线数字
列出不可变前提：5,000 台、30s、200 B、180 天、2 租户、10x 目标、2 后端/1 前端/1 固件、团队熟悉 Go/PG。先用 Python 或计算器算出 166.67 msg/s、2.88 GB/天、180 天原始量，写下所有假设。

### Step 2：写 ADR（三选一）
按模板写 `ADR-0007`：Context 里放基线数字与团队约束；Alternatives 至少 3 个（含现状）；Decision 要具体到表/索引/保留/认证方式；Consequences 写负面与迁移成本；Validation 写可执行验收。

### Step 3：写评审报告的风险与质量属性
从 v1 的 5 个已知问题出发，扩成 6–8 条风险；每条给等级与 Owner。再写 5 条质量属性场景，至少覆盖安全、性能、可用性、可运维性。

### Step 4：跑 SQL 排查并修复
把 mock SQL 存到 `.scratch/iot_fullstack/` 下执行，运行 4 条诊断查询并保存真实输出；给出每条的修复 SQL 或应用层修复。算完 10x 容量与成本。

### Step 5：整合、复算与自检
用评分表逐项对照；检查每个数字能否用公式复算，ADR 是否有两个以上替代方案，整改项是否都有验收命令，最后写“有条件上线”的阻断条件。

## 完整参考解答

**写完再看！不要偷看**，否则你只会得到一份“看起来像架构文档”的模板，学不到决策过程。

<details>
<summary>点开参考解答（完整 ADR + 评审报告 + SQL 证据）</summary>

### 1. ADR-0007：遥测存储采用 PostgreSQL + TimescaleDB

```text
Title:   遥测存储采用 PostgreSQL + TimescaleDB
Status:  Accepted
Date:    2026-12-23
Owners:  后端负责人（架构评审后 6 个月复评）
```

**Context**

- 当前业务：2 租户、5,000 台设备、30s 间隔、200 B/条、180 天保留；12 个月目标 50,000 台。
- 基线吞吐：5,000 / 30 = **166.67 msg/s**，14,400,000 条/天；原始 payload 2.88 GB/天，180 天 518.4 GB。
- 现有能力：Go + PostgreSQL 18 + TimescaleDB 2.25.1 已在用；团队熟悉 SQL/事务/RLS，没有专职 SRE。
- 不可变前提：设备/租户/影子/OTA 状态在关系库；查询以“单设备最近 N 小时 + 租户聚合”为主；预算按示例单价每月不超过约 $600。

**Decision**

继续在 PostgreSQL 18 内使用 TimescaleDB 存遥测：`hypertable` 按时间分 chunk，按 `(tenant_id, device_id, time desc)` 建索引；开启 180 天保留策略与 1 分钟/1 小时连续聚合；租户隔离继续使用应用过滤 + RLS 双保险。暂不引入第二套 TSDB。

**Alternatives**

| 方案 | 优点 | 缺点 | 为什么不选 |
|---|---|---|---|
| PostgreSQL + TimescaleDB | 与设备/影子/租户同库事务；SQL/RLS 复用；团队已会；连续聚合够用 | 单机写入与压缩需调优；大规模分析不如列存 | **选中**：当前规模与团队能力匹配，运维面最小 |
| InfluxDB | 写入模型简单、保留策略成熟、TSDB 生态好 | 多一套存储与备份；设备元数据要跨库 join；事务/RLS 弱 | 当前数据量与查询模式不需要第二套系统，跨库一致性成本高 |
| ClickHouse | 压缩与聚合扫描强，适合海量分析 | 偏分析型，单设备实时读写与更新不自然；运维/建模成本高 | 留作 10x 后的分析型副本，不作为主存储 |

**Consequences**

- 正面：少一套集群；租户隔离、备份、审计沿用现有体系；迁移与招聘成本低。
- 负面：单机 PostgreSQL 同时承担事务与遥测写入；压缩与 chunk 管理需要监控；分析型大查询可能影响在线流量。
- 缓解：读写分离/只读副本（规划）；连续聚合供面板查；对大查询限流；在 50,000 台或持续写入 > 2,000 msg/s 时评估 ClickHouse 只读副本或迁移分析流量。
- 触发重评条件：写入 p95 持续 > 200 ms、单节点存储 > 70%、在线查询影响写入、或团队增加 SRE。

**Validation**

- 上线前压测：5,000 台等效 166.67 msg/s 持续 30 分钟，入库 p95 < 100 ms，队列积压 < 5s，DB CPU < 70%。
- 观测：`timescaledb_information.hypertables`、chunk 大小、压缩前后字节、保留任务执行记录。
- 负向测试：跨租户查询返回 404/0 行；重复 `(device_id, msg_id)` 不新增行（见整改项）。

**Reversibility**

原始遥测表结构保持与厂商无关（`tenant_id, device_id, msg_id, ts, payload`）；需要迁移时可按时间导出 Parquet 到 ClickHouse 做分析副本。不可逆成本主要是连续聚合与 RLS 策略的重写，预计 3–5 人日；因此先保留原始表，不让业务逻辑依赖 Timescale 私有函数。

### 2. 架构评审报告

#### 2.1 风险清单

| ID | 风险 | 可能性 | 影响 | 等级 | 证据/触发条件 | Owner | 缓解 |
|---|---|---|---|---|---|---|---|
| R-01 | 跨租户数据泄露（API/查询/导出） | 高 | 严重 | P0 | v1 事故；mock 中 `dev-101` 的遥测租户=`acme`、设备租户=`beta` | 后端 | 服务端 tenant + RLS + 负向测试 |
| R-02 | MQTT ACL 过宽，订阅到其他租户 | 高 | 严重 | P0 | `acme-panel` 规则为 `telemetry/+/+` | 后端/运维 | 改为租户前缀；禁止跨租户通配 |
| R-03 | OTA 无签名/防回滚，固件可被替换 | 中 | 严重 | P0 | v1 仅 HTTPS 下载；无 manifest 验签 | 固件/后端 | manifest 签名 + SHA-256 + 防降级（Ch 11） |
| R-04 | 单 Mosquitto 重启引发重连风暴 | 中 | 高 | P1 | 值班记录；无重连退避与连接限速 | 后端/固件 | 指数退避+抖动；连接限流；评估 EMQX 集群 |
| R-05 | 遥测增长超过单机磁盘/备份窗口 | 高 | 中 | P1 | 180 天 1.3 TB（未压缩估算）；无保留任务监控 | 后端/运维 | 压缩、连续聚合、保留策略告警、容量预测 |
| R-06 | 重复消息导致重复行/统计膨胀 | 中 | 中 | P1 | mock 中 `(dev-001,m-001)` 出现 2 次；无唯一约束 | 后端 | `UNIQUE(device_id,msg_id)` + `ON CONFLICT DO NOTHING` |
| R-07 | 保留策略配置漂移（租户合同不一致） | 中 | 中 | P1 | mock 中 `beta` 期望 180 天、配置 7 天 | 后端/运维 | 配置校验脚本 + 变更审计 |
| R-08 | 密钥/日志泄露（CI、DEBUG 日志） | 中 | 中 | P2 | 无日志脱敏检查；CI 权限未审计 | 平台 | secret 扫描、日志脱敏、最小权限 |

#### 2.2 质量属性场景

| ID | 来源 | 刺激 | 制品 | 环境 | 响应 | 度量 |
|---|---|---|---|---|---|---|
| QA-01 安全 | 租户 B 的合法用户 | 用自己的 token 请求租户 A 的 device_id | API + DB | 正常运行 | 返回 404，不返回任何设备数据，记录审计 | 跨租户负向用例 100% 通过；响应体无 A 租户字段 |
| QA-02 性能 | 5,000 台设备 | 每 30s 各发一条遥测 | 接入服务 + TimescaleDB | 正常峰值 | 校验、去重、入库完成 | 166.67 msg/s 持续 30 分钟，入库 p95 < 100 ms |
| QA-03 可用性 | Mosquitto 重启 | Broker 进程被杀并 30s 内恢复 | 设备 + Broker + 后端 | 生产网络 | 设备退避重连，缓存数据补发，后端恢复消费 | 重连完成 < 60s，无持续重连风暴，缓存数据不丢 |
| QA-04 可运维 | 运维发布坏固件 | 灰度批次 1 台失败率 > 20% | OTA 状态机 | 灰度中 | 自动暂停发布并可回滚 | 1 个批次内暂停；回滚任务 < 5 分钟启动 |
| QA-05 可扩展 | 10x 设备（50,000） | 1666.67 msg/s 持续写入 | 存储 + 接入 | 扩容压测 | 分区/副本承载，延迟可控 | 写入 p95 < 200 ms，磁盘使用 < 70% |

#### 2.3 容量与成本粗算（可用 Python 复算）

```python
devices, period, payload, days = 5000, 30, 200, 180
overhead, compression = 2.5, 5.0          # 假设：行/索引/ WAL 开销与压缩比
price_storage = 0.10                      # 示例单价 USD/GB-month
price_api, price_broker, price_obs = 300.0, 150.0, 100.0  # 示例月价，按报价替换

msgs_day = devices * 86400 // period
msgs_s = devices / period
raw_day = msgs_day * payload / 1e9
raw_180 = raw_day * days
uncomp_180 = raw_180 * overhead
comp_180 = uncomp_180 / compression
comp_avg = comp_180 / 2
storage_month = comp_avg * price_storage
print(f"msgs/day={msgs_day:,} msgs/s={msgs_s:.2f}")
print(f"raw/day={raw_day:.2f} GB; raw180={raw_180:.1f} GB")
print(f"uncompressed(2.5x)180={uncomp_180:.1f} GB; compressed(5x)180={comp_180:.1f} GB")
print(f"avg retained compressed={comp_avg:.1f} GB; storage/month=${storage_month:.2f}")
print(f"total/month=${storage_month + price_api + price_broker + price_obs:.2f}")
```

本机实测输出：

```text
msgs/day=14,400,000 msgs/s=166.67
raw/day=2.88 GB; raw180=518.4 GB
uncompressed(2.5x)180=1296.0 GB; compressed(5x)180=259.2 GB
avg retained compressed=129.6 GB; storage/month=$12.96
total/month=$562.96
```

说明：2.5x 是行头、索引、WAL 与备份的综合假设；5x 是 TimescaleDB 压缩的目标假设，**上线前必须用真实数据 benchmark**，不能当实测结论。10x 时：1666.67 msg/s、28.8 GB/天原始、180 天压缩后 2,592 GB（稳态）、平均占用 1,296 GB；此时必须做分区/副本与计算扩容，并重估分析型查询是否需要 ClickHouse。

- 计算：API/DB 8 vCPU/32 GB $300/月、Broker 4 vCPU/8 GB $150/月、监控备份 $100/月（均为示例单价）。
- 存储：按稳态平均 129.6 GB × $0.10/GB-month ≈ $12.96/月；未压缩则 $64.80/月，所以压缩与保留策略直接影响预算。
- 结论：当前规模单集群可控；主要成本不是磁盘，而是工程与运维复杂度，因此不引入第二套 TSDB。

#### 2.4 三个可执行整改项

| 优先级 | 问题 | 动作 | 验收标准 | 估算 |
|---|---|---|---|---|
| P0 | 租户隔离靠人记得写 `WHERE` | API 从已验签 token 取 `tenant_id`；DB 用非 owner 角色 + RLS；遥测写入以设备归属为准 | 1) 用 A 的 token 查 B 的 device_id 返回 404；2) 删掉 API 过滤后 RLS 仍让查询返回 0 行；3) `tenant_id` 与设备归属不一致的行数为 0 | 3 人日 |
| P0 | MQTT ACL 跨租户 | 删除 `telemetry/+/+`；面板用 `telemetry/{tenant}/#`，设备用 `telemetry/{tenant}/{device}/#`；加订阅负向测试 | 1) 用 `acme-panel` 订阅 `telemetry/beta/#` 被拒绝；2) 用 `beta-gw-01` 发布到 `telemetry/acme/dev-001/telemetry` 被拒绝 | 2 人日 |
| P1 | 重复入库与保留策略漂移 | `UNIQUE(device_id,msg_id)` + `ON CONFLICT DO NOTHING`；租户配置由合同字段生成并校验；保留任务按配置执行并告警 | 1) 重放同 `msg_id` 后行数不变；2) `configured_retention_days <> expected_retention_days` 查询为空；3) 保留任务失败触发告警 | 2 人日 |

#### 2.5 排查结果与修复（真实输出）

用 mock 数据定位到 3 个核心问题 + 1 个加分问题：

**问题 1：遥测表的租户列与设备归属不一致（跨租户数据污染）**

```sql
SELECT t.device_id, t.tenant_id AS telemetry_tenant, d.tenant_id AS device_tenant, count(*) AS rows
FROM prac_c_telemetry t JOIN prac_c_devices d USING (device_id)
WHERE t.tenant_id <> d.tenant_id GROUP BY 1,2,3;
```

```text
 device_id | telemetry_tenant | device_tenant | rows
-----------+------------------+---------------+------
 dev-101   | acme             | beta          |    1
(1 row)
```

根因：`prac_c_telemetry.tenant_id` 是客户端/写入方自报的冗余列，没有约束保证它等于设备归属。修复：写入时从设备表推导租户；数据库加复合外键 `FOREIGN KEY (device_id, tenant_id) REFERENCES prac_c_devices(device_id, tenant_id)`（设备表先加 `UNIQUE(device_id, tenant_id)`），并对历史数据回填。

**问题 2：同一 `(device_id, msg_id)` 被写了两次**

```sql
SELECT device_id, msg_id, count(*) AS copies
FROM prac_c_telemetry GROUP BY 1,2 HAVING count(*) > 1;
```

```text
 device_id | msg_id | copies
-----------+--------+--------
 dev-001   | m-001  |      2
(1 row)
```

根因：没有幂等唯一约束；QoS 1 重复投递或客户端重试就会写两行。修复：`ALTER TABLE prac_c_telemetry ADD CONSTRAINT uq_telemetry_msg UNIQUE (device_id, msg_id);`，写入用 `INSERT ... ON CONFLICT (device_id, msg_id) DO NOTHING`，按 `RowsAffected()` 判断是否新写入。

**问题 3：MQTT ACL 允许跨租户通配订阅**

```sql
SELECT tenant_id, username, pattern, permission
FROM prac_c_acl WHERE pattern ~ '^telemetry/(\+|#)';
```

```text
 tenant_id |  username  |    pattern    | permission
-----------+------------+---------------+------------
 acme      | acme-panel | telemetry/+/+ | read
(1 row)
```

根因：`acme-panel` 的规则是 `telemetry/+/+`，匹配所有租户的所有设备。修复：面板按租户收窄为 `telemetry/acme/#`（如果面板只应看部分设备，再按设备收窄）；设备账号保持 `telemetry/{tenant}/{device}/#`；Broker 开启认证并拒绝匿名。修复后需加负向测试：用 A 用户订阅 B 的主题必须失败。

**加分问题 4：租户保留策略与合同不一致**

```sql
SELECT tenant_id, expected_retention_days, configured_retention_days
FROM prac_c_tenants WHERE configured_retention_days <> expected_retention_days;
```

```text
 tenant_id | expected_retention_days | configured_retention_days
-----------+-------------------------+---------------------------
 beta      |                     180 |                         7
(1 row)
```

根因：保留天数是手工配置，和合同字段没有一致性校验；`beta` 的数据会在 7 天后被删，属于合规/业务事故。修复：保留配置从合同字段派生、变更走审计；加定时校验 `configured = expected` 并告警；对已删除风险做备份核查。

#### 2.6 结论

**有条件上线**。阻断条件：P0 的租户隔离与 MQTT ACL 必须在生产流量前完成并留下负向测试证据；P1 的幂等约束与保留策略在首个计费周期前完成。OTA 验签作为下一迭代 P0（已在 Ch 11 给出实现），未完成前不建议对客户开放远程升级。30 天后按 QA-01～QA-05 复评容量与告警。

</details>

## 测试用例

| 输入/场景 | 预期输出/行为 | 说明 |
|---|---|---|
| 5,000 台 × 30s × 200B × 180 天 | 166.67 msg/s、14,400,000 条/天、2.88 GB/天原始 | 容量公式可复算 |
| 10x（50,000 台） | 1666.67 msg/s、28.8 GB/天原始、压缩稳态 2,592 GB | 证明需要扩容与重评 |
| ADR 缺少 Alternatives | 评审打回 | ADR 必须比较至少两个替代方案 |
| ADR 没有 Validation/Reversibility | 评审打回 | 决策必须可验证、可回退 |
| SQL 查跨租户归属 | 返回 `dev-101 / acme / beta` | 发现冗余租户列不一致 |
| SQL 查重复 msg_id | 返回 `dev-001 / m-001 / 2` | 发现缺幂等唯一约束 |
| SQL 查 ACL 通配 | 返回 `acme-panel / telemetry/+/+` | 发现跨租户订阅风险 |
| 修复后重放同 msg_id | 插入被忽略，总行数不变 | 验收幂等修复 |
| 用 A token 查 B 的 device_id | 404 且响应体无设备数据 | 验收租户隔离 |
| 清理 SQL | 4 张 `prac_c_*` 表全部删除 | 不污染 `iotlab` |

## 延伸挑战（加分）

- **再写一份迁移 ADR**：把单节点 Mosquitto 迁到 EMQX 集群（或把遥测迁到主备 PostgreSQL + 对象存储归档）。必须包含双跑/切流/回滚步骤与数据一致性验证。
- **写一个 CI 检查脚本**：读取租户合同与 ACL 配置，发现 `telemetry/+/+`、保留期不一致或缺少唯一约束时非零退出。
- **实测一次压缩比**：用 100 万行合成数据在 TimescaleDB 开启/关闭压缩，记录真实磁盘占用，替换本章的“5x 假设”。
- **补一条故障演练**：模拟 Broker 重启与数据库慢查询，验证 QA-02/QA-03 的度量是否可达，并把结果写回评审报告。

## 自我检核

- [ ] 我的 ADR 有 Context/Decision/Alternatives/Consequences/Validation/Reversibility，且每个结论能对应业务约束
- [ ] 风险清单每条都有等级、证据、Owner，不是泛泛的“注意安全”
- [ ] 质量属性场景包含来源、刺激、制品、环境、响应、度量，能用测试或监控验证
- [ ] 容量与成本数字可以用我写下的公式复算，假设与实测分得清
- [ ] 我能不看答案复现 3 个 SQL 问题并写出修复与负向测试
- [ ] 我知道模拟评审中“有条件上线”的阻断条件是什么，以及谁在什么时候复评

→ [Ch 27 Agentic 开发工作流：spec-driven、AGENTS.md、上下文工程与验证闭环](./27-ai-assisted-dev-workflow.md)
