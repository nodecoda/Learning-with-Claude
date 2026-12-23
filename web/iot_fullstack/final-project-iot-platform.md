# Final Project — 端到端 IoT 平台

> **目标**：把 Ch 00–31 收口为一个可演示、可压测、可评审的「多租户冷链温度监控平台」：设备端（Go 模拟器实测 + ESP32 `guided`）→ MQTT → Go 后端 → PostgreSQL/TimescaleDB → React 运维面板 → 云端 OTA → AI 测试台；同时交付 PRD、C4、ADR、威胁模型、OpenAPI 与可复现验收证据。不是再写一个 CRUD，而是把前面每章的关键机制放进同一条可被故障打断的数据流。

> **环境**：Ubuntu 26.04 x86_64；Go 1.26.8；PostgreSQL 18.7 + TimescaleDB 2.25.1（`127.0.0.1:5432`，DSN `postgres://iot:iot@127.0.0.1:5432/iotlab`）；Mosquitto 2.0.22（`127.0.0.1:1883`，**不要停止系统实例**）；Node 24.22.3 + npm 11.19.1；Python 3.14.4。服务端口只用 `18301–18320`；测试表统一 `final_` 前缀；实验目录 `.scratch/iot_fullstack/agent-final/`（gitignore）。ESP-IDF/ESP32 实板、外部 LLM、Kubernetes 集群统一标 `guided（需要 ...）`。

> **证据口径**：`实测` 指本文骨架在 2026-12-23 本机真实跑出的输出；`guided` 指需要实板、外部服务或真实压测，必须写清前提、命令与预期，不能伪造。非功能目标里的数字是待测 SLO，不是本文已经测到的结果。

## 项目背景与范围

ColdChain 是教学案例（数据为假设）：一家冷链物流公司要给食品/药品运输车提供多租户温度监控。现状是每 2 小时人工巡检、夜间超温平均 90 分钟才发现；第一期 2 个租户（`acme`、`beta`）、500 台温度探头、30 秒上报一次，12 个月目标 10,000 台。核心不是“有个看板”，而是：超温 5 分钟内通知到值班员、30 分钟内被确认处置、每条告警能回溯到遥测与设备影子，且设备断网、重启、升级失败后数据仍可解释。

### 一页 PRD / MVP 与指标

| 项 | 内容 |
|---|---|
| 用户与场景 | 值班员（夜间收超温告警并确认）、租户管理员（设备/权限/OTA）、设备运维（排障、证书、版本） |
| 问题 | 人工巡检慢；设备离线无感知；多租户可能串数据；OTA 失败不可见；告警无去重/审计 |
| MVP 切片 | 设备模拟器注册 → MQTT 遥测 → PostgreSQL/TimescaleDB → 告警 → SSE 面板 → 命令 ack → 一次签名 OTA 状态流；2 租户、500 台规模 |
| 北极星指标 | **超温告警确认中位时间**（目标 ≤ 30 min）；护栏：告警送达 P95 ≤ 5 min（假设/待压测）、遥测写入成功率 ≥ 99.9%、跨租户 0、重复遥测 0 |

### 范围与非目标

| 范围内（必须可演示） | 范围外 / 非目标 |
|---|---|
| 主机 Go 模拟器：注册、遥测、命令 ack、断网 spool、重连补发、OTA 状态上报 | ESP32 实板不是硬前提；固件路线只作 `guided` 展示/加分（Ch 17–22） |
| ESP32 固件路线 `guided`：ESP-IDF/FreeRTOS、Wi-Fi 重连状态机、MQTT over TLS、A/B OTA、NVS/掉电恢复 | 不做真实传感器标定、电气认证、量产良率、自动化 HIL 夹具 |
| Mosquitto 主题/ACL/QoS1/retained shadow；Go REST/OpenAPI、JWT+RBAC+租户隔离 | 只做本地演示 JWT 签发；不自建 OAuth2/OIDC IdP、SSO、计费/订阅 |
| 设备管理、影子 desired/reported/delta/version、告警去重/确认、命令状态机 | 不做多区域双活、跨云容灾、生产级 Kubernetes 集群（K8s 仅 Ch 13 的 `guided`） |
| TimescaleDB 超表/索引/连续聚合/保留策略；React+TS 面板；OTA 签名/灰度/回滚 | 不要求 10 万台生产压测；10k 容量只做模型与可复跑的 200–1000 台实验 |
| PRD、C4、≥2 ADR、STRIDE 威胁模型、评审清单、AI 工作流记录与测试台 | 默认 CI 不接外部 LLM；真实 LLM 归因/自动评审标 `guided`，不得进入阻断路径 |

### 课程概念覆盖（Final 如何收口 ≥70%）

| 课程块 | 在 Final 的落点与证据 |
|---|---|
| Ch 02 / 09 / 19 | 六平面架构、主题树、QoS1、retained shadow、在线/离线语义；topic 表 + Broker 实测 |
| Ch 03–05 | Go worker/背压、REST/OpenAPI、JWT `tenant_id`/RBAC、mTLS 设备身份；API 表 + 401/403/404 测试 |
| Ch 06–07 | 设备/影子/命令关系模型；遥测超表、复合索引、连续聚合与 30d/90d/730d 保留策略 |
| Ch 08 / 14–16 | SSE（或 WS）推送与断线续传；React+TS 列表/详情/实时曲线/命令/OTA，前端不替代后端授权 |
| Ch 10–11 / 20–21 | 影子版本 CAS、离线 desired 收敛；不可变固件、Ed25519 manifest、状态机、重试/回滚；NVS/掉电 `guided` |
| Ch 12–13 | 结构化日志、Prometheus 指标、健康检查、告警；Docker Compose、迁移、CI 质量闸与镜像版本 |
| Ch 17–18 / 22 | ESP32 任务划分、Wi-Fi 重连状态机、HIL 测试边界（`guided`）；主机模拟器复现协议与故障 |
| Ch 23–26 | 一页 PRD/MVP 与北极星指标；C4 L2 + 两份 ADR；STRIDE 威胁模型与架构评审清单 |
| Ch 27–31 | spec → plan → code → verify 记录、AI code review 闸门、属性/模糊/模型测试、故障注入测试台、LLM 边界与成本 |

## 系统架构

C4 L2（Container）视角：MVP 可以把 `api`、`ingest`、`alert`、`ota` 做进同一个 Go 进程，但边界、数据所有权和故障域必须分开；下图按可独立部署单元画。

```text
+--------------------- Device Zone (untrusted) ---------------------+
| ESP32 firmware (guided)             Go device simulator (must run) |
| FreeRTOS tasks / Wi-Fi FSM          register / telemetry / cmd ack |
| MQTT over TLS / spool / A-B OTA     offline spool / OTA status     |
+------------------------------+------------------------------------+
                               | MQTT/TLS: 8883 prod, 1883 dev
                               v
+---------------------- Access / Trust Boundary --------------------+
| Mosquitto 2.0.22: topic ACL, auth, QoS1, retained shadow snapshot |
| Go API :18301: REST /api/v1, SSE/WS, JWT, RBAC, OpenAPI, Web UI   |
+------------------+-------------------------------+----------------+
                   | publish/subscribe             | SQL :5432
                   v                               v
+---------------- Platform Services ---------------+  +-- Storage --------+
| ingest: validate -> dedup -> telemetry; alert   |  | PostgreSQL 18.7   |
| shadow: desired/reported/delta/version CAS      |  | + TimescaleDB     |
| command: pending -> publish -> ack/timeout      |  |  relational + TS  |
| OTA: manifest/rollout/status/CAS/retry/rollback |  |  cagg + retention |
| realtime hub: SSE/WS fan-out + bounded queues   |  |  firmware volume  |
+------------------+-------------------------------+  +-------------------+
                   |
                   v
+---------------- Application --------------------+
| React + TS ops console: device list/detail,     |
| live telemetry, commands, alerts, OTA status    |
+-------------------------------------------------+
```

| Container | 技术 / 端口 | 拥有的数据与职责 | 挂了会怎样 |
|---|---|---|---|
| Device（模拟器 / ESP32） | Go CLI / ESP-IDF；MQTT 1 | 本地 `seq`、spool、命令执行、OTA 状态 | 设备离线缓存；不能刷写/上报 |
| Mosquitto | 2.0.22；1883 dev / 8883 TLS | 会话、主题路由、ACL、retained shadow | 新遥测/下行中断；设备靠 spool 与重连恢复 |
| `api` + `worker` | Go `:18301`；可先合进程 | REST/OpenAPI、JWT/RBAC、SSE/WS、ingest、alert、OTA | UI 读写失败；若拆进程，ingest 仍可落库 |
| PostgreSQL / TimescaleDB | 18.7 / 2.25.1；5432 | 租户、设备、影子、遥测、命令、OTA、告警 | 平台不可用；`/readyz` 503，设备缓存 |
| React console | Node 24 构建静态资源 | 仅展示与触发 API；不保存权威状态 | 面板不可用，API/告警仍工作 |
| Firmware store | 本地卷/对象存储 + HTTPS | 不可变固件、manifest、签名 | OTA 下载失败；发布应自动暂停 |

### 数据流走查

1. **遥测上行（温度）**：设备采样 → 生成 RFC3339 `ts`、单调 `seq`、`msg_id` → `PUBLISH tenant/{t}/dev/{d}/telemetry` QoS1 → Broker `PUBACK` 只表示“Broker 收到” → ingest 校验主题/设备/JSON/范围 → 事务内写 `final_telemetry_dedup` 与 `final_telemetry`（重复 `msg_id` 只命中 dedup）→ 更新 `last_seen` → 告警评估 → SSE 推送面板。断网时设备写入本地 spool，重连后按 `seq` 补发，云端仍按幂等键折叠重复。
2. **命令下行（改采样周期）**：值班员 `POST /api/v1/devices/{id}/commands` 带 `Idempotency-Key` → 服务端从 JWT 取 `tenant_id`、校验 `operator/admin` → 写 `final_commands(status=pending, expires_at)`（生产加 outbox）→ worker 发布 `tenant/{t}/dev/{d}/cmd` QoS1 → 设备执行后发 `cmd/ack` → 服务端 `pending/published → acked|failed`；超时扫描器标 `timeout`。**PUBACK 不等于设备执行成功**，只有业务 ack 才闭环。
3. **OTA**：管理员上传不可变固件（`sha256` + Ed25519 签名 manifest）→ 创建 `final_ota_rollouts`（canary 批次）→ 为批次设备建 `final_ota_jobs` → 发 `ota` 命令或设备重连后拉取 → 设备 HTTPS 下载、验签、校验 SHA-256、写 A/B 分区（`guided`）→ 依次上报 `downloading → verifying → applying → success|failed|rolled_back` 到 `ota/status` → 服务端 CAS 更新并只追加事件；失败按 `max_attempts` 重试，安装失败回滚。
4. **告警**：ingest 对每条新遥测按租户规则（如冷藏 `temp_c > 8` 或 `< 0`、冷冻 `> -15` 或 `< -25`、湿度 `> 90%`、离线 `> 5 min`）评估 → 去重键 `(tenant, device, rule, 5m 窗口)` → 新告警写 `final_alerts(open)` → SSE/WS 推送 + `alerts_open_total` 指标；值班员 ack/resolve 也写审计。补发的历史遥测用事件时间 `ts` 判断，不用接收时间，避免离线恢复后补发导致告警风暴。
5. **影子收敛**：`PUT /devices/{id}/shadow` 修改 `desired` 并递增 `version`，retained 消息发布 delta；设备重连收到 `shadow` 后应用并上报 `reported`（带 `base_version`），服务端合并、计算新 delta，冲突返回 409 让客户端重读重试。

## 功能与非功能验收标准

### 功能验收（每项都要有命令或测试证据）

- [ ] **F1 租户与身份**：登录或签发 JWT 后，`acme` 只能看见 `acme`；用 `beta` token 访问 `acme/dev-001` 返回 `404`；`viewer` 调命令/OTA 返回 `403`；无 token 返回 `401`。
- [ ] **F2 设备生命周期与影子**：设备从 `registered → provisioning → active`；`GET/PUT /devices/{id}/shadow` 返回 desired/reported/delta/version；旧版本写入返回 `409`，重复提交不会覆盖新值。
- [ ] **F3 MQTT 遥测与幂等**：`mosquitto_pub -q 1` 同一 `msg_id` 发两次，`final_telemetry` 只增 1 行；非法 JSON、越界温度、未知设备、主题/设备不一致均被拒绝并记日志。
- [ ] **F4 HTTP 入口一致**：`POST /api/v1/telemetry` 与 MQTT 共用校验/去重；首次 `201`，重复 `200 duplicate:true`；请求体 >4096 B 返回 `413`。
- [ ] **F5 查询**：`latest` 区分 `not_found` 与 `no_telemetry`；历史查询必须带时间范围，原始数据最长 31 天，长区间走 5m/1h 连续聚合。
- [ ] **F6 命令闭环**：命令接口幂等（同 `Idempotency-Key` 重放同一结果）；状态覆盖 `pending → published → acked|failed`，超时进入 `timeout`；离线命令不直接丢，重连后可拉取，过期返回 `expired`。
- [ ] **F7 实时推送**：SSE（或 WebSocket）收到新遥测/告警；断线重连带 `Last-Event-ID`/`since` 可补齐；慢消费者触发有界队列丢弃/断开，内存不增长。
- [ ] **F8 设备模拟器**：`register` 幂等；`offline` 写入 spool 且超过 `SPOOL_MAX` 显式失败；`online` 先补发后实时；处理 `set_interval`/`ota` 并回 `cmd/ack`；上报完整 OTA 状态流。
- [ ] **F9 OTA**：固件按 `(hw_model, version)` 不可变；manifest 签名验证失败拒绝；灰度可 pause/resume/abort；重复 `success` 幂等；失败重试有上限；回滚状态可见。
- [ ] **F10 面板**：设备列表/筛选/详情/实时曲线/命令/OTA/告警；刷新后无跨租户闪烁；错误码映射到可读提示；无权限按钮隐藏且后端仍拒绝。
- [ ] **F11 契约**：`/openapi.json` 覆盖实际路由与错误体；MQTT topic/JSON schema/README 与代码一致；`go vet ./...`、`go test ./...`、`npm run build` 通过。
- [ ] **F12 文档**：一页 PRD/MVP、C4、≥2 ADR、STRIDE 威胁模型、架构评审清单、AI 工作流记录与测试报告齐全，并引用真实命令输出。

### 非功能验收（目标可测；本文骨架不证明吞吐）

| 维度 | 验收目标（交付时附实测/压测） | 验证方法 |
|---|---|---|
| 性能 | 10k 设备 × 30s = 333 msg/s 平均，按 3× 峰值 1000 msg/s 设计（Ch 24）；MVP 500 台约 16.7 msg/s。写入 p95 ≤ 500 ms（200 msg/s 本机压测目标） | Go 模拟器/压测脚本跑 5–10 min；记录 Broker 连接、ingest p95/p99、DB 写入与磁盘；`EXPLAIN (ANALYZE, BUFFERS)` 看查询 |
| 可靠性 | QoS1 重复不产生重复遥测；Broker 重启/设备断网后 spool 可补发；命令超时可恢复；OTA 失败可重试/回滚；服务重启 30 s 内恢复健康（目标） | 测试台注入 `loss_dup`、`reorder`、`broker_restart`、`clock_jump`、`offline`；对 DB 行数与状态机断言 |
| 安全 | 0 跨租户读写；JWT 算法白名单/iss/aud/exp 校验；RBAC 最小权限；MQTT 设备 ACL 隔离；密码/密钥不入库不入日志；固件验签；请求体限制与限流 | 负向 curl（401/403/404/409/413）、错误签名 OTA、跨租户 topic 发布/订阅；`go vet`、依赖扫描、日志抽查 |
| 可观测 | `/healthz`（进程）、`/readyz`（DB+MQTT）、`/metrics`；结构化 JSON 日志带 `request_id/tenant_id/device_id/msg_id`；核心指标与告警规则可查 | Prometheus 抓取 + 查询；人为断 MQTT/DB 看健康与指标；日志按 `msg_id` 追踪一条遥测 |
| 部署与 CI | `docker compose up` 可冷启动；迁移幂等；镜像 tag 用 commit；CI 跑 `vet → test → build`；`.env`/密钥不提交 | 新机器/干净目录执行 Compose；读 `docker compose ps`、健康检查、CI 日志 |

## 契约与数据模型

### MQTT 主题与 QoS

| Topic | 方向 | QoS / retain | 用途与幂等键 |
|---|---|---|---|
| `tenant/{tenant_id}/dev/{device_id}/telemetry` | 设备 → 云 | 1 / false | 遥测；`msg_id` 幂等，`seq` 单设备单调 |
| `tenant/{tenant_id}/dev/{device_id}/cmd` | 云 → 设备 | 1 / false | 下行命令；`request_id` 幂等，带 `expires_at`，禁止 retained |
| `tenant/{tenant_id}/dev/{device_id}/cmd/ack` | 设备 → 云 | 1 / false | 业务 ACK；`request_id` + `device_id` |
| `tenant/{tenant_id}/dev/{device_id}/ota/status` | 设备 → 云 | 1 / false | OTA 状态；`(device_id, version, state)` 幂等 |
| `tenant/{tenant_id}/dev/{device_id}/shadow` | 云 → 设备 | 1 / true | 影子 delta 快照；`version` 单调，retain 让重连设备立即拿到最新 |
| `tenant/{tenant_id}/dev/{device_id}/shadow/reported` | 设备 → 云 | 1 / false | 设备上报；`base_version` 做 CAS |

- **ACL 与信任**：设备只能订阅/发布 `tenant/{自己租户}/dev/{自己设备}/#`；云端服务账号订阅 `tenant/+/dev/+/telemetry`、`cmd/ack`、`ota/status`，只向 `cmd`/`shadow` 发布。租户/设备身份以 topic 段 + 认证上下文为准，payload 里的 `tenant_id` 不可信。
- **会话与幂等**：设备用固定 clientID `{tenant_id}:{device_id}` + `CleanSession=false`（或 MQTT 5 会话过期），保证 QoS1 离线队列；但 QoS1 是 at-least-once，业务层仍必须按 `msg_id`/`request_id` 幂等。retained 只用于 shadow 快照，不用于命令/OTA；命令带 `expires_at`，过期不可执行。
- **载荷示例**（顺序：cmd、ack、ota status、shadow delta、shadow reported）：

```json
{"request_id":"req-1001","type":"set_interval","params":{"seconds":5},"expires_at":"2026-12-23T18:10:00Z"}
{"device_id":"dev-001","request_id":"req-1001","status":"ok","result":{"interval_s":5}}
{"device_id":"dev-001","version":"1.4.2","state":"verifying","attempt":1,"error":""}
{"version":4,"delta":{"telemetry_interval_s":10}}
{"base_version":4,"reported":{"telemetry_interval_s":10,"fw_version":"1.4.1"}}
```

OTA 状态集合：`downloading`、`verifying`、`applying`、`success`、`failed`、`rolled_back`；允许转移及 CAS 规则见 Ch 11。

### 遥测 JSON Schema（`telemetry.v1`）

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "telemetry.v1",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema","device_id","msg_id","seq","ts","temperature_c","humidity_pct","fw_version"],
  "properties": {
    "schema": {"const": "telemetry.v1"},
    "device_id": {"type": "string", "pattern": "^[a-zA-Z0-9_-]{3,32}$"},
    "msg_id": {"type": "string", "pattern": "^[a-zA-Z0-9_.:-]{1,64}$"},
    "seq": {"type": "integer", "minimum": 1},
    "ts": {"type": "string", "format": "date-time"},
    "temperature_c": {"type": "number", "minimum": -40, "maximum": 85},
    "humidity_pct": {"type": "number", "minimum": 0, "maximum": 100},
    "battery_pct": {"type": "integer", "minimum": 0, "maximum": 100},
    "fw_version": {"type": "string", "pattern": "^\\d+\\.\\d+\\.\\d+$"}
  }
}
```

- `device_id` 必须等于 topic 中的 `{device_id}` 段（第 4 段）；`ts` 为 RFC3339 UTC，拒绝零值与 > now+5m 的未来时间。离线补发旧数据允许，但计入 `late` 指标。
- `msg_id` 是逻辑事件幂等键：同一个测量重发必须复用同一个；新测量复用旧 `msg_id` 会被 dedup 折叠。请求体上限 4096 B；未知字段、尾随垃圾、非法 JSON 一律 400。

### REST API、权限与错误模型

JWT 声明：`iss=iot-final`、`aud=coldchain-api`、`sub`、`tenant_id`、`role ∈ {viewer,operator,admin}`、`exp`（5–15 min）、`iat`、`jti`。`tenant_id` 只从验签后的 token 取，绝不信任 body/query；生产用 RS256 + JWKS 与密钥轮换，HS256 仅本课演示。错误体固定 `{"error":{"code":"...","message":"..."}}`；状态码 400/401/403/404/409/413/422/429/503。

| 方法 | 路径 | 权限 | 幂等 / 关键语义 |
|---|---|---|---|
| POST | `/api/v1/auth/login` | Public | 返回 access token；按账号/租户限流；演示用，生产接 OIDC |
| GET | `/healthz` `/readyz` `/metrics` `/openapi.json` | Public / 监控 | `/readyz` 查 DB+MQTT；`/metrics` 建议仅内网 |
| GET | `/api/v1/devices` | viewer+ | 游标分页 `limit ≤ 100`，按 `tenant_id` 过滤，可选 `state` |
| POST | `/api/v1/devices` | admin | `Idempotency-Key`；201 创建 / 200 重放；重复设备 409 |
| GET | `/api/v1/devices/{id}` | viewer+ | 跨租户与未知设备统一 404 |
| GET / PUT | `/api/v1/devices/{id}/shadow` | viewer+ / operator+ | GET 返回 desired/reported/delta/version；PUT 用 `If-Match` 版本 CAS，冲突 409 |
| GET | `/api/v1/devices/{id}/telemetry/latest` | viewer+ | 404 `not_found` 与 `no_telemetry` 分开 |
| GET | `/api/v1/devices/{id}/telemetry` | viewer+ | 必带 `from/to`；原始 ≤31d，长区间用 `bucket=5m` 或 `1h` |
| POST | `/api/v1/telemetry` | device / operator | 与 MQTT 共用校验；`(device_id,msg_id)` 幂等，201/200 |
| POST | `/api/v1/devices/{id}/commands` | operator+ | `Idempotency-Key` 必填；`request_id` 唯一；202 pending/published |
| GET | `/api/v1/devices/{id}/commands` | viewer+ | 分页返回状态、ack、错误与过期时间 |
| GET | `/api/v1/alerts` | viewer+ | 过滤 `status/severity/device`；`/alerts/{id}/ack`、`/resolve` 为 operator+ |
| POST | `/api/v1/ota/rollouts` | admin | `Idempotency-Key`；校验不可变 `(hw_model,version,sha256,signature)`；201 |
| GET | `/api/v1/ota/rollouts/{id}` | viewer+ | 批次进度、各状态计数、失败/回滚原因 |
| POST | `/api/v1/ota/rollouts/{id}/pause` 等 | admin | 另含 `/resume`、`/abort`；状态 CAS，重复操作返回当前状态 |
| GET | `/api/v1/events`（SSE） / `/api/v1/ws` | viewer+ | SSE 支持 `Last-Event-ID`；WS 双向可选；慢消费者断开/丢弃并计数 |

### PostgreSQL / TimescaleDB 表结构

| 表 | 主键 / 关键约束 | 作用与保留 |
|---|---|---|
| `final_tenants` | `id` PK | 租户根；所有业务表带 `tenant_id` |
| `final_devices` | `(tenant_id, id)` PK，状态 CHECK | 生命周期、硬件型号、固件版本、`last_seen_at` |
| `final_device_shadow` | `(tenant_id, device_id)` PK，FK 设备 | `desired/reported` JSONB、`version` 单调 CAS |
| `final_telemetry_dedup` | `(tenant_id, device_id, msg_id)` PK | QoS1/HTTP 重试幂等；可按时间窗口清理 |
| `final_telemetry` | TimescaleDB hypertable，按 `ts` 天分区；`(tenant_id, device_id, ts DESC)` 索引 | 原始遥测；按 Ch 07/24 做 30d 原始、5m/1h 连续聚合与保留 |
| `final_ota_rollouts` | `id` PK；`UNIQUE(tenant_id, firmware_id, version)` | 发布策略、哈希/URL/签名、灰度状态；另按 Ch 11 补 `final_ota_jobs` / `final_ota_events` |
| `final_commands` | `id` PK；`idem_key UNIQUE`；`(tenant_id, request_id)` UNIQUE | 命令状态机与 TTL；后台超时扫描 |
| `final_alerts` | `id` PK；`dedup_key UNIQUE` | 告警去重窗口、ack/resolve、审计 |

> TimescaleDB 要求 hypertable 上的唯一索引包含分区列 `ts`；不要直接在 `final_telemetry` 上建 `UNIQUE(device_id, msg_id)`，否则建表失败或无法正确去重。本文用 `final_telemetry_dedup` 做业务幂等，已在 CTE 中与遥测插入原子提交。

```sql
CREATE EXTENSION IF NOT EXISTS timescaledb;
DROP TABLE IF EXISTS final_alerts, final_commands, final_ota_rollouts, final_device_shadow,
  final_telemetry, final_telemetry_dedup, final_devices, final_tenants CASCADE;

CREATE TABLE final_tenants (
  id text PRIMARY KEY CHECK (id ~ '^[a-z0-9][a-z0-9_-]{1,31}$'), name text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE final_devices (
  tenant_id text NOT NULL REFERENCES final_tenants(id) ON DELETE CASCADE,
  id text NOT NULL CHECK (id ~ '^[a-zA-Z0-9_-]{3,32}$'), name text NOT NULL, model text NOT NULL,
  hw_model text NOT NULL DEFAULT 'esp32-s3', state text NOT NULL DEFAULT 'registered'
    CHECK (state IN ('factory','registered','provisioning','active','decommissioned')),
  fw_version text NOT NULL DEFAULT '1.0.0', last_seen_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (tenant_id, id)
);
CREATE INDEX final_devices_tenant_state_idx ON final_devices (tenant_id, state);

CREATE TABLE final_device_shadow (
  tenant_id text NOT NULL, device_id text NOT NULL,
  desired jsonb NOT NULL DEFAULT '{}'::jsonb, reported jsonb NOT NULL DEFAULT '{}'::jsonb,
  version bigint NOT NULL DEFAULT 1 CHECK (version > 0), updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, device_id),
  FOREIGN KEY (tenant_id, device_id) REFERENCES final_devices(tenant_id, id) ON DELETE CASCADE
);

CREATE TABLE final_telemetry_dedup (
  tenant_id text NOT NULL, device_id text NOT NULL, msg_id text NOT NULL,
  received_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (tenant_id, device_id, msg_id)
);

CREATE TABLE final_telemetry (
  ts timestamptz NOT NULL, tenant_id text NOT NULL, device_id text NOT NULL, msg_id text NOT NULL,
  seq bigint NOT NULL CHECK (seq > 0),
  temperature_c double precision NOT NULL CHECK (temperature_c BETWEEN -40 AND 85),
  humidity_pct double precision NOT NULL CHECK (humidity_pct BETWEEN 0 AND 100),
  battery_pct int CHECK (battery_pct BETWEEN 0 AND 100), fw_version text,
  source text NOT NULL CHECK (source IN ('mqtt','http')), received_at timestamptz NOT NULL DEFAULT now()
);
SELECT create_hypertable('final_telemetry', by_range('ts', INTERVAL '1 day'), if_not_exists => TRUE);
CREATE INDEX final_telemetry_device_ts_idx ON final_telemetry (tenant_id, device_id, ts DESC);

CREATE TABLE final_ota_rollouts (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id text NOT NULL REFERENCES final_tenants(id) ON DELETE CASCADE,
  firmware_id text NOT NULL, version text NOT NULL, hw_model text NOT NULL,
  sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'), url text NOT NULL, signature text NOT NULL,
  state text NOT NULL DEFAULT 'draft' CHECK (state IN ('draft','canary','rolling','paused','done','aborted')),
  batch_size int NOT NULL DEFAULT 1 CHECK (batch_size > 0),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, firmware_id, version)
);

CREATE TABLE final_commands (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id text NOT NULL, device_id text NOT NULL, request_id text NOT NULL,
  type text NOT NULL CHECK (type IN ('set_interval','reboot','ota')),
  payload jsonb NOT NULL DEFAULT '{}'::jsonb,
  status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','published','acked','failed','timeout','expired')),
  idem_key text NOT NULL UNIQUE, expires_at timestamptz NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), acked_at timestamptz, result jsonb,
  UNIQUE (tenant_id, request_id),
  FOREIGN KEY (tenant_id, device_id) REFERENCES final_devices(tenant_id, id) ON DELETE CASCADE
);
CREATE INDEX final_commands_device_idx ON final_commands (tenant_id, device_id, created_at DESC);

CREATE TABLE final_alerts (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id text NOT NULL, device_id text NOT NULL, rule text NOT NULL,
  severity text NOT NULL CHECK (severity IN ('warning','critical')),
  value double precision NOT NULL, threshold double precision NOT NULL,
  status text NOT NULL DEFAULT 'open' CHECK (status IN ('open','acked','resolved')),
  dedup_key text NOT NULL UNIQUE, opened_at timestamptz NOT NULL DEFAULT now(),
  acked_at timestamptz, resolved_at timestamptz,
  FOREIGN KEY (tenant_id, device_id) REFERENCES final_devices(tenant_id, id) ON DELETE CASCADE
);
```

## 里程碑与执行步骤

按 M0→M6 推进；每个里程碑先让验收命令失败，再写最小实现让它通过，最后把输出存入 `docs/evidence/`。全程使用端口 `18301–18320` 与 `final_` 前缀，结束清理进程/表。

### M0 — 环境与仓库（Ch 00, 02, 13）
- 产出：仓库骨架（`cmd/api`、`cmd/sim`、`migrations/`、`web/`、`docs/`、`harness/`）；`final_schema.sql`；Compose 草案；README 运行说明。
- 验收：`go version`、`psql "$DSN" -Atqc "SELECT extversion FROM pg_extension WHERE extname='timescaledb'"` → `go1.26.8` / `2.25.1`；`psql -f final_schema.sql` 成功且 `\dt final_*` 列出 8 张表；`./scripts/verify-env.sh` 输出 `ALL OK`（Ch 00）；期望：任何命令失败都能指出缺哪个工具/端口/扩展，而不是“环境问题”。

### M1 — 设备接入与遥测入库（Ch 04, 06–07, 09, 18, 练习 A/B）
- 产出：Mosquitto ACL/topic 约定；Go 模拟器 `register/online/offline`；ingest worker；TimescaleDB 超表与 dedup；验收脚本。
- 验收：`mosquitto_pub -q 1` 同一 `msg_id` 发两次 → `final_telemetry` 1 行、dedup 1 行；非法温度 99 被拒；断网 10 条 spool 重连后 `seq` 连续且无重复；期望：日志出现 `duplicate=true` 且 DB 行数不随重发增长；未知设备/主题不匹配被拒绝。

### M2 — API、告警、影子与命令（Ch 04–05, 08, 10, 12）
- 产出：REST/OpenAPI、JWT/RBAC/租户过滤、shadow CAS、命令 API+ack/超时扫描、告警规则与 SSE。
- 验收：`beta` token 查 `acme/dev-001` → 404；`viewer` 发命令 → 403；旧 `version` PUT shadow → 409；命令 `published → acked`，离线超时 → `timeout`；SSE 收到遥测事件；期望：`curl -i` 状态码与错误体符合契约；`psql` 查 `final_commands`/`final_alerts` 状态正确。

### M3 — React 运维面板（Ch 14–16）
- 产出：TypeScript + React 设备列表/筛选/详情/实时曲线/命令历史/OTA/告警；统一 API client 与错误码；权限隐藏。
- 验收：`npm ci && npm run build` 通过；浏览器（或 Playwright）登录 `acme` 看到 `dev-001` 实时更新，切 `beta` 看不到 `acme`；viewer 无命令按钮且直接调接口仍 403；期望：断线重连后不重复计数；刷新/重连能补齐遥测缺口。

### M4 — 云端 OTA（Ch 11, 20–21, 练习 B）
- 产出：不可变固件存储、Ed25519 manifest 签名/验签、rollout 灰度/暂停/中断、`final_ota_jobs` CAS/事件、模拟器 OTA 状态流。
- 验收：错误签名/损坏固件被拒；正常流程状态顺序为 `downloading>verifying>applying>success`；重复 `success` 不新增事件；`max_attempts` 用尽后停在 `failed`；回滚路径可见；期望：`psql` 的 `string_agg(state,'>' ORDER BY id)` 与 UI 一致。

### M5 — AI 测试台与故障注入（Ch 12, 22, 29–31, 练习 D）
- 产出：Go 多设备模拟器（seed、loss/dup/reorder/clock_jump/offline/broker_restart）、采集器、SQL 指标、规则归因报告（md/json）；可选 LLM prompt。
- 验收：跑 `normal/loss_dup/reorder/clock_jump/offline/broker_restart`；每个场景输出 PASS/FAIL、投递率、重复/乱序/时钟异常、重连次数；`broker_restart` 记录恢复情况与 QoS1 缓冲行为，QoS0 有损差异必须对比说明；期望：必要断言失败时进程非零退出；清理 `final_*` 与私有 Broker 端口。

### M6 — 文档与最终验收（Ch 23–28, 31）
- 产出：一页 PRD/MVP、C4 L1–L2、ADR-001（MQTT vs HTTP 轮询）、ADR-002（TimescaleDB vs InfluxDB/ClickHouse）、STRIDE 威胁模型与评审清单、AI spec/plan/review 记录、最终演示脚本与压测报告。
- 验收：按「功能与非功能验收标准」逐条勾选；`acceptance.sh` 退出码 0；文档中每个数字可复算；`git status` 无 `.env`/密钥/临时产物；期望：评审能指出至少 3 条残余风险与缓解/复审条件，而不是只展示成功路径。

## 可运行的最小骨架

**分工**：本节是参考骨架（已实测），只证明“schema + JWT 租户隔离 + MQTT QoS1 接入 + 幂等落库 + `/latest`”这条最小闭环。**必须自己完成**：完整 Go 模拟器（注册/离线 spool/命令 ack/OTA 状态）、REST 命令/影子/告警/历史/OTA/SSE 接口、React 面板、OTA 验签与灰度/回滚、Docker Compose/CI、架构文档与测试台。骨架代码不复述前面章节的完整实现：校验/入库思路来自练习 A，影子/命令/OTA 契约来自 Ch 10/11 与练习 B。

### 1）建表与 seed

把上一节的 DDL 保存为 `.scratch/iot_fullstack/agent-final/final_schema.sql`，然后执行（`create_hypertable` 输出 `(N,t)`，`t` 表示成功；`N` 是内部 id，每次重建可能不同）：

```bash
export PGPASSWORD=iot PGOPTIONS='--client-min-messages=warning'
DSN='postgres://iot:iot@127.0.0.1:5432/iotlab'
psql "$DSN" -v ON_ERROR_STOP=1 -q -f final_schema.sql
psql "$DSN" -q <<'SQL'
INSERT INTO final_tenants (id,name) VALUES ('acme','Acme Cold Chain'),('beta','Beta Fresh');
INSERT INTO final_devices (tenant_id,id,name,model,hw_model,state,fw_version) VALUES
 ('acme','dev-001','Truck 01 - Frozen','sensor-v1','esp32-s3','active','1.4.1'),
 ('beta','dev-101','Warehouse B - Chilled','sensor-v1','esp32-s3','active','1.4.1');
INSERT INTO final_device_shadow (tenant_id,device_id,desired,reported) VALUES
 ('acme','dev-001','{"telemetry_interval_s":30,"temp_min_c":-25,"temp_max_c":-15}','{"telemetry_interval_s":30,"fw_version":"1.4.1"}'),
 ('beta','dev-101','{"telemetry_interval_s":60,"temp_min_c":0,"temp_max_c":8}','{"telemetry_interval_s":60,"fw_version":"1.4.1"}');
SQL
```

### 2）参考服务 `finald`（Go，195 行，实测）

在 `.scratch/iot_fullstack/agent-final/finald/` 保存为 `main.go`，执行：

```bash
go mod init iotlab/finald
go get github.com/eclipse/paho.mqtt.golang@v1.5.2 github.com/golang-jwt/jwt/v5@v5.4.0 github.com/jackc/pgx/v5@v5.13.0 github.com/jackc/pgx/v5/pgxpool@v5.13.0
go build -o finald .
```

```go
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/eclipse/paho.mqtt.golang"
	"github.com/golang-jwt/jwt/v5"
	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

type claims struct {
	TenantID string `json:"tenant_id"`
	Role     string `json:"role"`
	jwt.RegisteredClaims
}

type telemetry struct {
	Schema       string    `json:"schema"`
	DeviceID     string    `json:"device_id"`
	MsgID        string    `json:"msg_id"`
	Seq          int64     `json:"seq"`
	TS           time.Time `json:"ts"`
	TemperatureC float64   `json:"temperature_c"`
	HumidityPct  float64   `json:"humidity_pct"`
	BatteryPct   *int      `json:"battery_pct,omitempty"`
	FWVersion    string    `json:"fw_version"`
}

type app struct {
	db     *pgxpool.Pool
	mq     mqtt.Client
	secret []byte
}

var (
	reDev = regexp.MustCompile(`^[a-zA-Z0-9_-]{3,32}$`)
	reID  = regexp.MustCompile(`^[a-zA-Z0-9_.:-]{1,64}$`)
)

func env(k, def string) string {
	if v := os.Getenv(k); v != "" { return v }
	return def
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, code int, c, m string) {
	writeJSON(w, code, map[string]any{"error": map[string]string{"code": c, "message": m}})
}

func (t telemetry) validate(topicDevice string) error {
	switch {
	case t.Schema != "telemetry.v1": return errors.New("schema must be telemetry.v1")
	case !reDev.MatchString(t.DeviceID) || t.DeviceID != topicDevice: return errors.New("device_id mismatch")
	case !reID.MatchString(t.MsgID): return errors.New("invalid msg_id")
	case t.Seq <= 0: return errors.New("seq must be > 0")
	case t.TS.IsZero() || t.TS.After(time.Now().Add(5*time.Minute)): return errors.New("ts out of range")
	case t.TemperatureC < -40 || t.TemperatureC > 85: return errors.New("temperature_c out of range")
	case t.HumidityPct < 0 || t.HumidityPct > 100: return errors.New("humidity_pct out of range")
	case t.BatteryPct != nil && (*t.BatteryPct < 0 || *t.BatteryPct > 100): return errors.New("battery_pct out of range")
	}
	return nil
}

// ingest：CTE 把 dedup 与遥测写入合成一条原子语句；返回 duplicate=true 表示幂等命中。
func (a *app) ingest(ctx context.Context, tenant, device string, t telemetry, source string) (bool, error) {
	var exists bool
	if err := a.db.QueryRow(ctx, `SELECT EXISTS(SELECT 1 FROM final_devices WHERE tenant_id=$1 AND id=$2)`, tenant, device).Scan(&exists); err != nil {
		return false, err
	}
	if !exists { return false, errors.New("unknown_device") }
	tag, err := a.db.Exec(ctx, `WITH d AS (
		INSERT INTO final_telemetry_dedup(tenant_id,device_id,msg_id) VALUES($1,$2,$3)
		ON CONFLICT DO NOTHING RETURNING 1)
		INSERT INTO final_telemetry(ts,tenant_id,device_id,msg_id,seq,temperature_c,humidity_pct,battery_pct,fw_version,source)
		SELECT $4,$1,$2,$3,$5,$6,$7,$8,$9,$10 FROM d`,
		tenant, t.DeviceID, t.MsgID, t.TS, t.Seq, t.TemperatureC, t.HumidityPct, t.BatteryPct, t.FWVersion, source)
	if err != nil { return false, err }
	if tag.RowsAffected() == 0 { return true, nil }
	_, err = a.db.Exec(ctx, `UPDATE final_devices SET last_seen_at=GREATEST(COALESCE(last_seen_at,$3),$3)
		WHERE tenant_id=$1 AND id=$2`, tenant, device, t.TS)
	return false, err
}

func (a *app) onMessage(_ mqtt.Client, m mqtt.Message) {
	p := strings.Split(m.Topic(), "/")
	if len(p) != 5 || p[0] != "tenant" || p[2] != "dev" || p[4] != "telemetry" { return }
	tenant, device := p[1], p[3]
	var t telemetry
	dec := json.NewDecoder(bytes.NewReader(m.Payload()))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&t); err != nil {
		log.Printf("reject tenant=%s device=%s err=%q", tenant, device, err); return
	}
	if err := t.validate(device); err != nil {
		log.Printf("reject tenant=%s device=%s msg_id=%s err=%q", tenant, device, t.MsgID, err); return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	dup, err := a.ingest(ctx, tenant, device, t, "mqtt")
	if err != nil {
		log.Printf("ingest_error tenant=%s device=%s err=%q", tenant, device, err); return
	}
	log.Printf("stored tenant=%s device=%s msg_id=%s duplicate=%v", tenant, device, t.MsgID, dup)
}

func (a *app) bearer(r *http.Request) (*claims, error) {
	raw, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if !ok || raw == "" { return nil, errors.New("missing bearer") }
	c := new(claims)
	tok, err := jwt.ParseWithClaims(raw, c, func(t *jwt.Token) (any, error) {
		if t.Method.Alg() != "HS256" { return nil, fmt.Errorf("unexpected alg %q", t.Method.Alg()) }
		return a.secret, nil
	}, jwt.WithValidMethods([]string{"HS256"}), jwt.WithIssuer("iot-final"), jwt.WithAudience("coldchain-api"), jwt.WithExpirationRequired())
	if err != nil || !tok.Valid { return nil, errors.New("invalid token") }
	return c, nil
}

func main() {
	ctx := context.Background()
	dsn, mqttURL := env("DATABASE_URL", "postgres://iot:iot@127.0.0.1:5432/iotlab"), env("MQTT_URL", "tcp://127.0.0.1:1883")
	port := env("PORT", "18301")
	a := &app{secret: []byte(env("JWT_SECRET", "final-dev-secret"))}
	var err error
	if a.db, err = pgxpool.New(ctx, dsn); err != nil { log.Fatal(err) }
	defer a.db.Close()
	if err := a.db.Ping(ctx); err != nil { log.Fatalf("db ping: %v", err) }

	ready := make(chan struct{}, 1)
	opts := mqtt.NewClientOptions().AddBroker(mqttURL).SetClientID(fmt.Sprintf("finald-%d", os.Getpid())).
		SetAutoReconnect(true).SetConnectRetry(true).SetKeepAlive(15 * time.Second).
		SetOnConnectHandler(func(c mqtt.Client) {
			go func() {
				c.Subscribe("tenant/+/dev/+/telemetry", 1, a.onMessage).Wait()
				select { case ready <- struct{}{}: default: }
			}()
		})
	a.mq = mqtt.NewClient(opts)
	if tok := a.mq.Connect(); !tok.WaitTimeout(5*time.Second) || tok.Error() != nil { log.Fatalf("mqtt: %v", tok.Error()) }
	select {
	case <-ready:
	case <-time.After(5 * time.Second):
		log.Fatal("mqtt subscribe timeout")
	}
	defer a.mq.Disconnect(250)

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		c, cancel := context.WithTimeout(r.Context(), time.Second); defer cancel()
		dbOK, mqOK := a.db.Ping(c) == nil, a.mq.IsConnected()
		code, status, db, mq := 200, "ok", "ok", "connected"
		if !dbOK || !mqOK { code, status = 503, "degraded" }
		if !dbOK { db = "down" }
		if !mqOK { mq = "disconnected" }
		writeJSON(w, code, map[string]any{"status": status, "db": db, "mqtt": mq})
	})
	mux.HandleFunc("GET /api/v1/devices/{id}/latest", func(w http.ResponseWriter, r *http.Request) {
		c, err := a.bearer(r)
		if err != nil { writeErr(w, 401, "unauthorized", err.Error()); return }
		id := r.PathValue("id")
		if !reDev.MatchString(id) { writeErr(w, 400, "invalid_device_id", "bad device id"); return }
		var ts *time.Time
		var msgID, fw, source, devID *string
		var seq *int64
		var temp, hum *float64
		err = a.db.QueryRow(r.Context(), `SELECT d.id, t.ts, t.msg_id, t.seq, t.temperature_c, t.humidity_pct,
			t.fw_version, t.source FROM final_devices d
			LEFT JOIN LATERAL (SELECT * FROM final_telemetry WHERE tenant_id=d.tenant_id AND device_id=d.id
				ORDER BY ts DESC LIMIT 1) t ON true
			WHERE d.tenant_id=$1 AND d.id=$2`, c.TenantID, id).
			Scan(&devID, &ts, &msgID, &seq, &temp, &hum, &fw, &source)
		if errors.Is(err, pgx.ErrNoRows) { writeErr(w, 404, "not_found", "device not found"); return }
		if err != nil { writeErr(w, 503, "db_error", "query failed"); return }
		if ts == nil { writeErr(w, 404, "no_telemetry", "no telemetry for device"); return }
		writeJSON(w, 200, map[string]any{"tenant_id": c.TenantID, "device_id": id, "ts": ts.UTC().Format(time.RFC3339),
			"msg_id": *msgID, "seq": *seq, "temperature_c": *temp, "humidity_pct": *hum, "fw_version": *fw, "source": *source})
	})
	log.Printf("finald listening on http://127.0.0.1:%s mqtt=%s", port, mqttURL)
	log.Fatal(http.ListenAndServe("127.0.0.1:"+port, mux))
}
```

### 3）验收命令与实测输出（2026-12-23 本机）

```bash
DSN='postgres://iot:iot@127.0.0.1:5432/iotlab'; export PGPASSWORD=iot DATABASE_URL="$DSN" MQTT_URL='tcp://127.0.0.1:1883' PORT=18301 JWT_SECRET='final-dev-secret'
( cd finald && exec ./finald ) > finald.log 2>&1 & PID=$!   # 结束时 kill "$PID"

mint() { python3 - "$1" "$2" <<'PY'
import base64, hashlib, hmac, json, sys, time
t, r = sys.argv[1:3]
b = lambda x: base64.urlsafe_b64encode(x).rstrip(b'=').decode()
h = b(json.dumps({"alg":"HS256","typ":"JWT"}, separators=(',',':')).encode())
p = b(json.dumps({"iss":"iot-final","aud":"coldchain-api","sub":"ops@"+t,"tenant_id":t,"role":r,"iat":int(time.time()),"exp":int(time.time())+300,"jti":"demo-"+t}, separators=(',',':')).encode())
s = b(hmac.new(b'final-dev-secret', f'{h}.{p}'.encode(), hashlib.sha256).digest())
print(f'{h}.{p}.{s}')
PY
}
ACME=$(mint acme operator); BETA=$(mint beta viewer)
MSG='{"schema":"telemetry.v1","device_id":"dev-001","msg_id":"m-001","seq":1,"ts":"2026-12-23T16:00:00Z","temperature_c":-18.2,"humidity_pct":62.5,"battery_pct":87,"fw_version":"1.4.1"}'
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t tenant/acme/dev/dev-001/telemetry -m "$MSG"
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t tenant/acme/dev/dev-001/telemetry -m "$MSG"
mosquitto_pub -h 127.0.0.1 -p 1883 -q 1 -t tenant/acme/dev/dev-001/telemetry -m '{"schema":"telemetry.v1","device_id":"dev-001","msg_id":"m-bad","seq":2,"ts":"2026-12-23T16:01:00Z","temperature_c":99,"humidity_pct":50,"fw_version":"1.4.1"}'
sleep 0.5
echo -n 'healthz: '; curl -sS http://127.0.0.1:18301/healthz
echo -n 'telemetry|dedup: '; psql "$DSN" -Atqc "SELECT (SELECT count(*) FROM final_telemetry)||'|'||(SELECT count(*) FROM final_telemetry_dedup);"
echo -n 'latest(acme): '; curl -sS -H "Authorization: Bearer $ACME" http://127.0.0.1:18301/api/v1/devices/dev-001/latest
echo -n 'no-token: '; curl -sS -w ' [%{http_code}]\n' http://127.0.0.1:18301/api/v1/devices/dev-001/latest
echo -n 'cross-tenant(beta): '; curl -sS -w ' [%{http_code}]\n' -H "Authorization: Bearer $BETA" http://127.0.0.1:18301/api/v1/devices/dev-001/latest
echo -n 'no-telemetry(beta/dev-101): '; curl -sS -w ' [%{http_code}]\n' -H "Authorization: Bearer $BETA" http://127.0.0.1:18301/api/v1/devices/dev-101/latest
grep -E 'stored|reject|listening' finald.log | head -6
```

实际输出（保留运行时的 `create_hypertable` 与日志；`cleanup` 行是脚本收尾）：

```text
 create_hypertable 
-------------------
 (17,t)
(1 row)

healthz: {"db":"ok","mqtt":"connected","status":"ok"}
telemetry|dedup: 1|1
latest(acme): {"device_id":"dev-001","fw_version":"1.4.1","humidity_pct":62.5,"msg_id":"m-001","seq":1,"source":"mqtt","temperature_c":-18.2,"tenant_id":"acme","ts":"2026-12-23T16:00:00Z"}
no-token: {"error":{"code":"unauthorized","message":"missing bearer"}}
 [401]
cross-tenant(beta): {"error":{"code":"not_found","message":"device not found"}}
 [404]
no-telemetry(beta/dev-101): {"error":{"code":"no_telemetry","message":"no telemetry for device"}}
 [404]
2026/12/23 18:20:20 finald listening on http://127.0.0.1:18301 mqtt=tcp://127.0.0.1:1883
2026/12/23 18:20:20 stored tenant=acme device=dev-001 msg_id=m-001 duplicate=false
2026/12/23 18:20:20 stored tenant=acme device=dev-001 msg_id=m-001 duplicate=true
2026/12/23 18:20:20 reject tenant=acme device=dev-001 msg_id=m-bad err="temperature_c out of range"
cleanup: final_*=0 port18301=0
```

清理（只删自己的表和进程；不要动 systemd 的 1883）：

```bash
kill "$PID"; wait "$PID" 2>/dev/null || true
psql "$DSN" -q -c 'DROP TABLE IF EXISTS final_alerts, final_commands, final_ota_rollouts, final_device_shadow, final_telemetry, final_telemetry_dedup, final_devices, final_tenants CASCADE;'
ss -ltn | grep 18301 || echo '18301 free'
```

## 分阶段提交清单与评分 rubric

总分 100。先勾选交付物，再按证据评分；没有命令输出/测试证据的项最多给一半分。阶段提交：P1 = M0–M2（后端+接入+API），P2 = M3–M4（前端+OTA），P3 = M5–M6（测试台+文档+最终演示）。

### 功能（30 分）
- [ ] 设备模拟器（8）：注册、遥测、命令 ack、断网 spool/重连、OTA 状态都能跑（附 1 条完整命令输出）
- [ ] MQTT 接入与幂等（7）：QoS1 重发只落 1 行；非法 payload/未知设备被拒；topic 与 payload 设备一致
- [ ] API 与租户隔离（7）：OpenAPI、JWT/RBAC、跨租户 404、影子 CAS、latest/history
- [ ] 命令/告警/实时（4）：命令 ack/超时、告警去重/ack、SSE/WS 可重连
- [ ] OTA 云端 + 面板（4）：灰度/暂停/回滚 + React 列表/详情/实时/命令/OTA

### 架构与文档（15 分）
- [ ] 一页 PRD/MVP 与北极星指标（4）：问题、非目标、验收指标可测，引用 Ch 23 模板
- [ ] C4 L1–L2 与数据流走查（3）：边界、数据所有权、协议、故障域一致
- [ ] 两份 ADR（4）：MQTT vs HTTP 轮询、TimescaleDB vs 替代方案；含约束/备选/后果/复审条件
- [ ] STRIDE 威胁模型 + 评审清单（4）：逐边威胁、控制、证据与残余风险

### 测试与可靠性（20 分）
- [ ] 单元/集成测试（5）：校验、幂等、状态机、租户隔离；`go test -race ./...` 通过
- [ ] 设备群模拟器（5）：确定性 seed、N 台、指标统计、可复跑命令
- [ ] 故障注入（5）：断网、重复、乱序、时钟跳变、Broker 重启；断言与退出码有效
- [ ] 压测/soak 与报告（5）：5–10 min 运行，记录吞吐、p95/p99、丢/重复、DB 增长与清理

### 安全（15 分）
- [ ] 认证与授权（4）：JWT alg/iss/aud/exp、RBAC、401/403；密钥不进仓库/日志
- [ ] 多租户隔离（4）：服务端 tenant 过滤 + 跨租户负向测试；RLS 或等价兜底
- [ ] 设备接入安全（4）：MQTT ACL、密码/证书不硬编码；TLS/mTLS 可 `guided`，但配置明确
- [ ] OTA 与输入安全（3）：Ed25519 验签、SHA-256、请求体上限、限流、错误签名负例

### 可观测与部署（10 分）
- [ ] 日志/指标/健康（4）：JSON 日志字段齐全；`/healthz` `/readyz` `/metrics`；核心指标可查
- [ ] 告警规则（2）：写入失败率、MQTT 重连、积压、OTA 失败率有阈值与处置
- [ ] Compose 与 CI（4）：一键冷启动、迁移幂等、镜像版本化、`vet/test/build` 门禁

### AI 工作流（10 分）
- [ ] spec/plan/verify 记录（3）：可复现的 AI 辅助开发过程与人工验收
- [ ] AI code review 闸门（3）：diff 审查、静态/race/测试缺口；AI 意见不替代人审
- [ ] AI 测试设计与边界（4）：属性/fuzz/oracle/故障场景；LLM 仅处理脱敏证据，记录成本与误报（真实 LLM 为 `guided`）

## 常见故障与排查

1. **QoS1 重复写入 / 日志重复但 DB 行数不变**：先看 `final_telemetry_dedup` 与 `msg_id`。重复是 QoS1 的正常语义；若 DB 增了两行，检查是否两条路径各写一套、或 dedup 与 telemetry 不在同一事务。用 `psql` 对比 `count(*)` 与 `count(DISTINCT msg_id)`。
2. **跨租户读到数据**：检查 token 的 `tenant_id` 是否只来自验签 claims、SQL 是否带 `WHERE tenant_id=$1`；若用 RLS，确认应用连接不是表 owner/superuser（owner 会绕过 RLS），并用两份 token 做 404/0 行测试。
3. **影子写入 409**：`version` 已变化。客户端必须重读 shadow 再合并，不要自动覆盖；确认 PUT 使用 `If-Match`/expected version 且服务端在事务内 `UPDATE ... WHERE version=$expected`。
4. **Broker 重启后订阅端收不到消息**：检查 clientID 是否每次变化、`CleanSession` 是否 true、是否只在启动时订阅一次。固定 clientID + 持久会话（或 MQTT 5 会话过期），并在断线重连后重新确认订阅；命令/影子不要用 retained 代替数据库状态。
5. **OTA 卡在 verifying / 反复失败**：核对 manifest 签名是否覆盖完整原始字节、设备公钥是否固定、SHA-256 是否匹配固件字节、`hw_model` 是否兼容、电量是否低于 `min_battery_pct`；检查 `final_ota_jobs.attempt/max_attempts` 与事件表，确认重复 `success` 被幂等忽略。
6. **时钟跳变导致告警风暴/延迟异常**：事件时间 `ts` 与接收时间分开存；拒绝 > now+5m 的未来时间；延迟/乱序统计按 `received_at` 与 `seq`，告警按 `ts` 去重；对 `|received_at - ts| > 60s` 的样本单独归类（Ch 22/30）。
7. **端口/进程冲突**：`ss -ltn | grep -E '1830[1-9]|1831[0-9]|18320'` 查占用；不要 kill 系统 1883；Broker 用私有端口做混沌实验；结束时 kill 自己启动的 PID 并 `DROP TABLE final_*`。

## 可选加分项

- **千台压测与成本估算**：1000 台模拟器、不同连接/发布策略；记录 Broker 连接与 `$SYS`、ingest p95、DB 写入/锁等待，说明从 200 到 1000 的瓶颈变化与改造；并按 Ch 24 公式复算 10k 台、30s、250B payload、30/90/730 天保留与出网流量，标清假设并做敏感度（payload/周期/保留期）。
- **mTLS 设备身份**：Mosquitto 8883 双向证书、设备证书轮换/吊销、错误 CA/过期证书负例；ESP32 侧标 `guided`（需要实板与证书烧写）。
- **本地 LLM 日志归因**：规则基线 + 本地模型聚类/归因；日志脱敏、把证据标为不可信、JSON 输出契约、误报/成本评测；外部 LLM API 标 `guided`。
- **灰度发布与自动止血**：1% → 10% → 100% 批次、失败率/回滚率阈值自动 `paused`，保留人工恢复开关与审计。

## 自我检核

- [ ] 不看图能否画出 C4 L2，并说出每个容器的数据所有权、信任边界和故障域？
- [ ] 能解释 PUBACK、Broker 持久会话、业务 ACK 的区别，以及为什么 QoS1 仍需 `msg_id` 幂等？
- [ ] 能手写影子 CAS 的 SQL 条件，解释 `desired/reported/delta/version` 与 409 的重试流程？
- [ ] 能说明 TimescaleDB 超表为什么要求唯一索引含时间列，以及 dedup 表如何与遥测写入保持一致？
- [ ] 能走查一次 OTA：manifest 签名、SHA-256、A/B 分区、状态机、重试上限、回滚分别由谁负责？
- [ ] 能解释 SSE/WS 背压策略与 `Last-Event-ID` 续传为什么不是 exactly-once？
- [ ] 能列出 5 种故障注入场景、对应指标、预期日志和恢复动作？
- [ ] 能说明 LLM 在日志归因/评审中的边界（数据脱敏、不可信内容、非阻断、成本）？
- [ ] 能证明结束时没有残留进程/端口/`final_*` 表，且没有修改无关章节？

## 延伸阅读

| 资源（真实链接） | 读哪里 / 学什么 | 与 Final 的关联 |
|---|---|---|
| [MQTT Version 5.0 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html) | §3.1.2 Session、§3.3 PUBLISH、§3.8 Retained Message、§4.7 Topic Filters；学会话过期、QoS1 重传与主题匹配 | topic 契约、shadow retained、命令/OTA 状态上报 |
| [PostgreSQL 18 — Row Security Policies](https://www.postgresql.org/docs/18/ddl-rowsecurity.html) | `CREATE POLICY`、`USING`/`WITH CHECK`、`FORCE ROW LEVEL SECURITY`、owner 例外；学数据库兜底隔离 | JWT + 租户过滤之外的 RLS 加固与测试 |
| [TimescaleDB Self-Hosted Docs](https://docs.tigerdata.com/self-hosted/latest/install/) | 安装/配置、hypertables、continuous aggregates、retention；学超表唯一索引与保留策略 | `final_telemetry` 分区、dedup 设计、降采样与成本 |
| [ESP-IDF — OTA Update](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/ota.html) | Partition Table、OTA workflow、A/B 槽与启动确认/回滚；注意是 `guided` | 云端 OTA 状态机对应的设备端落盘与回滚 |
| [OWASP Internet of Things Project](https://owasp.org/www-project-internet-of-things/) | IoT Top 10 与攻击面；学设备、云、API、供应链的风险清单 | STRIDE 威胁模型、MQTT/OTA/租户控制项 |
| [The Update Framework (TUF) Specification](https://theupdateframework.github.io/specification/latest/) | metadata roles、rollback/freeze attack；学单 manifest 之外的元数据防重放 | OTA 签名、版本防回滚、密钥轮换 |
| [Google SRE Book](https://sre.google/sre-book/table-of-contents/) | SLI/SLO、error budget、告警与 postmortem 章节 | 非功能验收、告警阈值、故障复盘 |

→ [回到课程地图](./README.md)
