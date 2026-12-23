# IoT 全栈学习笔记：从 ESP32 到云平台，再到 AI 驱动的系统测试

> 给有 Linux / C / C++ 与网络编程底子、想补齐 IoT 后端平台、架构与 AI 工程化能力的工程师。

这门课沿一个真实产品的数据流走：ESP32（或设备模拟器）→ MQTT → Go 后端 → PostgreSQL/TimescaleDB → React 运维面板 → OTA → AI 驱动的测试台。从 JD 拆解开始，补齐 IoT 后端核心、前端够用层、ESP32 生产级固件、架构与产品思维，最后把 AI 辅助开发与系统测试做成可复用的工程流程。学完你手里是一个能演示、能压测、带架构文档的端到端 IoT 平台，而不是零散 API 笔记。

全课 **32 章 + 4 个练习 + 1 个 Final Project + 本 README，共 38 篇**。

> **证据约定**：`实测` = 在本机（Ubuntu 26.04 x86_64，Go 1.26.8、PostgreSQL 18.7 + TimescaleDB 2.25.1、Mosquitto 2.0.22、Node 24.22.3 / npm 11.19.1、Python 3.14.4）真实运行得到的输出；`guided` = 需要真实 ESP32 开发板/ESP-IDF、外部云厂商或硬件外设，本课只给步骤与预期，不伪造输出。

## 为什么学这个？

- **岗位的真实重心**：这个「全栈」岗位以 IoT 后端平台为主，同时要求架构/产品思维，ESP32 是加分项。只懂嵌入式或只懂 CRUD 都不够，值钱的是把设备、云、应用、测试串起来的系统能力。
- **你的背景会被放大**：Linux 内核、C/C++、网络编程在设备接入、协议、并发、排障上是稀缺优势；缺的那半（后端平台、架构表达、AI 工程化）补齐后，正好对上 JD 的完整要求。
- **AI 能力分两层**：会聊天式补全不叫「精通 AI 辅助开发」；能跑完 spec → plan → code → verify 的 Agent 工作流，并能用 AI 设计、生成、分析系统测试，才是 JD 职责里写的东西。
- **用作品对冲年限门槛**：3 年后端 / 1 年架构是简历筛选门槛，学不出来；但一个可运行的端到端平台 + ADR/评审报告 + 压测与故障注入证据，是证明等价能力最直接的方式。

## 先修知识

| 领域 | 需要到什么程度 | 不要求 |
|---|---|---|
| Linux | 进程/线程、文件、信号、常用排障 | 本课不教内核开发 |
| C/C++ | 能读能写，指针/结构体/内存模型清楚 | 不要求 C++ 模板元编程 |
| 网络编程 | TCP/IP、socket、TLS 基本心智 | 不要求写过 TCP 协议栈 |
| 嵌入式 | 知道 MCU、外设、寄存器、中断 | 寄存器级协议可回看 [`embedded/protocols`](../../embedded/protocols/README.md) |
| Web 后端 / 前端 | 不要求 | 本课从 Go 与后端基础开始建立 |
| 架构 / 产品 | 不要求 | 用案例 + 练习建立 |

## 课程地图

### Part 0 — 地图与环境（Ch 00–02）
- [Ch 00 环境搭建：Go、Docker、EMQX、PostgreSQL、ESP-IDF 与模拟器](./00-environment-setup.md)
- [Ch 01 JD 拆解与能力矩阵](./01-jd-skills-map.md)
- [Ch 02 IoT 系统全景：设备 → 网关 → 云 → 应用](./02-iot-system-architecture-overview.md)

### Part 1 — IoT 后端核心（Ch 03–13 + 练习 A）
- [Ch 03 给 C/C++ 工程师的 Go：并发、接口与错误处理](./03-go-for-cpp-engineers.md)
- [Ch 04 HTTP/REST API 设计与 OpenAPI](./04-http-rest-api-design.md)
- [Ch 05 认证授权：OAuth2、OIDC、JWT、mTLS 与 RBAC](./05-auth-oauth-jwt-mtls.md)
- [Ch 06 PostgreSQL：建模、索引、事务与迁移](./06-postgres-data-modeling.md)
- [Ch 07 时序遥测：TimescaleDB、降采样与保留策略](./07-timeseries-telemetry.md)
- [Ch 08 实时推送：WebSocket、SSE、背压与限流](./08-realtime-websocket-sse.md)
- [Ch 09 MQTT Broker 原理：主题、QoS、会话、保留消息与桥接](./09-mqtt-broker-internals.md)
- [Ch 10 设备管理：配网、设备身份、设备影子与多租户](./10-device-management-shadow.md)
- [Ch 11 云端 OTA：版本、灰度、签名、回滚与状态机](./11-ota-cloud-side.md)
- [Ch 12 可观测性与可靠性：日志、指标、追踪、告警与故障注入](./12-observability-reliability.md)
- [Ch 13 部署与交付：Docker Compose、CI/CD 与 Kubernetes 基础](./13-deployment-cicd.md)
- [练习 A：后端 API + MQTT 设备接入](./practice-a-backend-mqtt-ingest.md)

### Part 2 — 前端够用层（Ch 14–16）
- [Ch 14 给后端工程师的 TypeScript + React 心智模型](./14-typescript-react-mental-model.md)
- [Ch 15 实时数据面板：WebSocket 接入、状态与图表](./15-realtime-dashboard.md)
- [Ch 16 设备运维 UI：列表、详情、控制、OTA 与权限](./16-device-ops-ui.md)

### Part 3 — ESP32 生产级固件（Ch 17–22 + 练习 B）
- [Ch 17 ESP-IDF 与 FreeRTOS 任务模型（对照 Linux 线程/IPC）](./17-esp-idf-freertos-tasks.md)
- [Ch 18 Wi-Fi/BLE 联网与重连状态机](./18-wifi-reconnect-state-machine.md)
- [Ch 19 设备端 MQTT over TLS：证书、断网缓存、命令与遥测](./19-mqtt-tls-device-client.md)
- [Ch 20 设备端 OTA、Secure Boot、Flash 加密与 NVS](./20-ota-secure-boot-flash.md)
- [Ch 21 低功耗与掉电可靠性](./21-low-power-power-loss.md)
- [Ch 22 设备端测试：HIL、仿真器与协议一致性](./22-device-testing-hil.md)
- [练习 B：设备端 + 模拟器 + 云端联调](./practice-b-device-cloud-integration.md)

### Part 4 — 架构与产品思维（Ch 23–26 + 练习 C）
- [Ch 23 产品思维：需求 → PRD → MVP → 指标 → 优先级](./23-product-thinking-prd-mvp.md)
- [Ch 24 架构方法论：C4、ADR、质量属性、容量与成本估算](./24-architecture-c4-adr.md)
- [Ch 25 架构演进：单体 → 模块化 → 微服务；IoT 平台案例](./25-architecture-evolution.md)
- [Ch 26 安全与架构评审：威胁建模、故障树与评审清单](./26-security-threat-model-review.md)
- [练习 C：ADR + 架构评审报告](./practice-c-architecture-review-adr.md)

### Part 5 — AI 辅助开发与系统测试（Ch 27–31 + 练习 D）
- [Ch 27 Agentic 开发工作流：spec-driven、AGENTS.md、上下文工程与验证闭环](./27-ai-assisted-dev-workflow.md)
- [Ch 28 AI 代码审查与质量闸：diff 审查、静态分析与测试缺口](./28-ai-code-review-quality-gates.md)
- [Ch 29 AI 测试设计：属性测试、模型驱动测试、fuzz 与 oracle 设计](./29-ai-test-design.md)
- [Ch 30 IoT 测试台：千台设备模拟、故障注入、soak/chaos 与 AI 日志归因](./30-iot-test-harness.md)
- [Ch 31 AI 使用边界：密钥、Prompt Injection、数据合规、成本与评测](./31-ai-boundaries-safety-cost.md)
- [练习 D：AI 驱动的系统测试台](./practice-d-ai-test-harness.md)

### Part 6 — Final Project
- [Final Project：端到端 IoT 平台](./final-project-iot-platform.md)

## 学习方式建议

1. **一条主线，不要散学**：每个 Part 都往同一个平台加东西（设备、接入、存储、面板、OTA、文档、测试台）。Final 只是把这条线收口，不是新开一个题。
2. **读底层机制，不只抄 API**：Broker 的 QoS/会话状态、Postgres 的索引与事务、TLS 握手、OTA 状态机——这些决定你在面试和故障现场能不能说清楚。
3. **故意把它弄坏**：断网、断电、证书过期、Broker 重启、设备时钟错乱、灰度回滚——故障注入是 IoT 最值钱的测试能力。
4. **架构文档当代码写**：每个 Part 留一份 ADR 或设计记录；最后它们和可运行系统一起构成你的作品集。
5. **AI 先当学徒再当副驾**：先要求它解释/审查/生成测试，再让它改代码；每条 AI 产出都要过验证闸，不通过就不合入。

## 精选资料库

这里列整门课最值得反复参照的资源，每章「延伸阅读」会指向具体小节。

### 规范与官方文档

- **[MQTT Version 5.0 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html)**
  - QoS、会话、保留消息、遗嘱、共享订阅的最终仲裁；Ch 09 与 Ch 19 的每个行为都回这里查。
- **[ESP-IDF Programming Guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/index.html)**
  - ESP32 生产固件的主手册：FreeRTOS、Wi-Fi、TLS、OTA、NVS、安全启动；Part 3 全程对照。
- **[EMQX Documentation](https://docs.emqx.com/en/emqx/latest/)**
  - Broker 配置、认证、规则引擎、桥接与集群；Ch 09–11 的实验底座。
- **[PostgreSQL Documentation](https://www.postgresql.org/docs/)**
  - 建模、索引、MVCC、事务隔离；Ch 06 的权威来源。
- **[RFC 6749 — The OAuth 2.0 Authorization Framework](https://www.rfc-editor.org/rfc/rfc6749)**
  - 授权码/客户端凭证/刷新令牌的原始定义；Ch 05 理解 JWT 之前的框架基础。
- **[React 官方文档 — Learn](https://react.dev/learn)**
  - 组件、状态、Effect 的心智模型；Ch 14–16 的主线。

### 架构与可靠性

- **[Google SRE Book](https://sre.google/sre-book/table-of-contents/)** 与 **[SRE Workbook](https://sre.google/workbook/table-of-contents/)**
  - 错误预算、SLI/SLO、告警与故障处理；Ch 12、Ch 24 的现实依据。
- **《Designing Data-Intensive Applications》** — Martin Kleppmann
  - 数据模型、复制、分区、消息传递；做 IoT 平台架构取舍时的通用底稿。
- **《Fundamentals of Software Architecture》** — Mark Richards & Neal Ford
  - 架构特征、权衡、演进；Ch 24–25 的术语和框架来源。
- **[OWASP Internet of Things Project](https://owasp.org/www-project-internet-of-things/)**
  - IoT 常见攻击面清单；Ch 26 威胁建模的检查表。

### 工程化与 AI 辅助

- **[Building effective agents](https://www.anthropic.com/research/building-effective-agents)** — Anthropic
  - 工作流 vs Agent、工具设计、验证回路；Ch 27–28 的设计直觉来源。
- **[Go Documentation](https://go.dev/doc/)**（含 **[Effective Go](https://go.dev/doc/effective_go)** 与 **[The Go Memory Model](https://go.dev/ref/mem)**）
  - 并发、接口、内存模型的官方口径；Ch 03 与 Ch 08 的对照手册。

## 相关课程

- [`embedded/protocols`](../../embedded/protocols/README.md) — 寄存器级 SPI/I2C/UART/CAN/BLE/LoRa/Ethernet，本课不重复
- [`systems/distributed_systems`](../../systems/distributed_systems/README.md) — 一致性、共识、容错的理论纵深
- [`systems/networking`](../../systems/networking/README.md) — TCP/IP、代理、网络排障
- [`systems/observability_tools`](../../systems/observability_tools/README.md) — strace/perf/valgrind 系统级观测
- [`web/firebase`](../firebase/README.md) — BaaS 视角的 Web 后端对照
