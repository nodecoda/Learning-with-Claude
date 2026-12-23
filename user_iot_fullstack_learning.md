---
name: iot_fullstack-course-scope
description: IoT 全栈课程（面向 Linux/C++ 系统工程师）— JD 拆解 + Go 后端/MQTT/时序库 + React 够用层 + ESP32 生产固件 + 架构与产品 + AI 开发与测试；32 章 + 4 练习 + 端到端 IoT 平台 final
metadata:
  type: project
---

`web/iot_fullstack/` 是一套面向系统工程师的 IoT 全栈教材：以一条真实数据流为轴（ESP32/模拟器 → MQTT → Go 后端 → PostgreSQL/TimescaleDB → React 面板 → OTA → AI 测试台），把一份「IoT 全栈开发工程师」JD 拆成可训练技能，并产出可演示的端到端平台。

**Why:** 用户提供 JD（全栈/IoT，要求系统架构+产品思维、后端≥3 年、架构≥1 年、精通 AI 辅助开发、IoT 经验优先、ESP32 加分；职责为 IoT 软件系统开发 + 借助 AI 做系统测试），并自述有很强 Linux 编程、熟悉 Linux 内核、丰富 C/C++、网络编程、嵌入式基本了解。用户确认按推荐大纲开课：后端语言 Go，ESP32 以模拟器优先、实板可选，规模 32 章 + 4 练习 + Final。目标是补齐 IoT 后端平台、架构表达、AI 工程化测试三块缺口，用作品对冲年限门槛。

**How to apply:**
- 文件结构：README + Ch 00–31（32 章）+ 练习 A–D（4 个）+ Final，共 38 篇（简体中文）。
- Part 0（00–02）：环境搭建、JD 拆解与能力矩阵、IoT 系统全景。
- Part 1（03–13 + 练习 A）：Go、REST API、认证（OAuth2/JWT/mTLS）、PostgreSQL、TimescaleDB、WebSocket、MQTT Broker、设备管理与影子、云端 OTA、可观测性、部署。
- Part 2（14–16）：TypeScript/React 心智模型、实时面板、设备运维 UI。
- Part 3（17–22 + 练习 B）：ESP-IDF/FreeRTOS、Wi-Fi 重连状态机、MQTT over TLS、OTA/Secure Boot/NVS、低功耗、设备测试/HIL。
- Part 4（23–26 + 练习 C）：产品思维（PRD/MVP/指标）、架构方法论（C4/ADR/质量属性/容量成本）、架构演进、安全与评审。
- Part 5（27–31 + 练习 D）：Agentic 开发工作流、AI 代码审查、AI 测试设计、IoT 测试台与故障注入、AI 安全/成本边界。
- Part 6：Final = 端到端 IoT 平台（设备/模拟器 + MQTT + Go 后端 + 时序库 + React 面板 + OTA + 架构文档 + AI 测试流水线）。
- 刻意涵盖：IoT 后端平台、架构与产品表达、AI 开发+测试工程化、前端够用层、ESP32 生产固件。
- 刻意不涵盖：C/C++/Linux/网络基础重讲、寄存器级协议（沿用 `embedded/protocols`）、纯前端深水区、真实云厂商运维。
- 衔接课程：`embedded/protocols`、`systems/distributed_systems`、`systems/networking`、`systems/observability_tools`、`web/firebase`。
- 证据纪律：代码/输出先在本机跑再贴；实板 ESP32、外部云服务等标 `guided`，不伪造输出。

状态：已完成 (2026-12-23)：38 篇（README + Ch 00–31 共 32 章 + 练习 A–D 共 4 篇 + Final）约 18,808 行；全文简体中文，索引同步。主要实验在本机实测（Go 1.26.8、PostgreSQL 18.7 + TimescaleDB 2.25.1、Mosquitto 2.0.22、Node 24.22.3、Python 3.14.4）；ESP32/ESP-IDF/实板/HIL、EMQX 集群/K8s 集群、外部 LLM 与云厂商部分逐处标 `guided`，未伪造输出。
