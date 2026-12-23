# Ch 00 — 环境搭建：Go、PostgreSQL/TimescaleDB、Mosquitto、Node 与设备模拟器

> **目标**：在一台 Linux 机器上把本课要用的全部组件装好、跑通、钉定版本，并得到一个可以反复执行的 `verify-env.sh`；同时明确 ESP32 实板路径与设备模拟器路径的边界。

> **环境**：Ubuntu 26.04 x86_64，Linux 7.0.0-44-generic，8 vCPU / 15 GiB RAM；Go 1.26.8、PostgreSQL 18.7 + TimescaleDB 2.25.1、Mosquitto 2.0.22、Node v24.22.3 / npm 11.19.1、Python 3.14.4。除特别标注 `guided` 外，本章输出均为 2026-12-23 本机实测。

## 为什么需要这个？

IoT 全栈课里会同时出现五类进程：设备（或模拟器）、MQTT Broker、Go 后端、PostgreSQL/TimescaleDB、React 前端。任何一环版本或配置不对，后面的章节都会以非常隐蔽的方式失败——典型如：

- TimescaleDB 没被 `shared_preload_libraries` 加载，`CREATE EXTENSION` 直接失败，Ch 07 全章卡住；
- PostgreSQL 走了 Unix socket 的 `peer` 认证，而 Go 程序连的是 `127.0.0.1`，报 `password authentication failed`；
- Mosquitto 2.x 默认只监听 localhost，容器或虚拟机里的设备模拟器连不上；
- 换一台机器后 Go 版本、模块代理不同，示例行为不一致。

所以这门课不假设“你应该已经装好了”。我们把基线一次性钉死，写成脚本，后面每一章只关心业务逻辑，不关心环境漂移。

另一个决定是**模拟器优先**：Ch 17–22 的 ESP32 固件会给出完整代码与构建步骤，但真正能在这台机器上反复跑的是用 Go/Python 写的设备模拟器（协议、状态机、断网重连、OTA 全部可测）。没有实板也能学完全课；有实板（ESP32 DevKitC 等）则把同样的逻辑烧进去做 HIL 对照，章节里会明确标 `guided`。

## 先建立直觉

先把整门课要跑起来的拓扑画出来。你现在只需要记住每个方框对应一个进程、每条线对应一个端口：

```
                (Ch 17-22, 可选实板)
              +------------------------+
              |  ESP32 / 设备模拟器     |
              +-----------+------------+
                          | MQTT over TCP 1883 (Ch 09, 19)
                          v
                  +---------------+
                  |  Mosquitto    |  <- 开发期单机 Broker
                  |  127.0.0.1    |     (Ch 09 讲 EMQX / 集群 / 认证)
                  +-------+-------+
                          | 订阅 / 桥接 / 规则（Go 服务消费）
                          v
   +----------------------------------------------+
   |  Go 后端 API（Ch 03-13）                      |
   |  REST :8080   WebSocket/SSE  /ws             |
   +-------------+------------------+-------------+
                 | SQL (5432)       | HTTP/WS
                 v                  v
   +--------------------------+   +---------------------+
   | PostgreSQL 18            |   | React 面板（Ch 14-16）|
   | + TimescaleDB 2.25.1     |   | Vite dev server      |
   +--------------------------+   +---------------------+
```

一条命令就能自检的版本清单（后面每次换环境先跑一遍）：

| 组件 | 本机实测版本 | 用途 | 章节 |
|---|---|---|---|
| Go | go1.26.8 linux/amd64 | 后端 API、模拟器、工具 | Ch 03+ |
| PostgreSQL | 18.7 (Ubuntu) | 设备/用户/配置等关系数据 | Ch 06+ |
| TimescaleDB | 2.25.1 | 遥测时序表、连续聚合 | Ch 07 |
| Mosquitto | 2.0.22 | 开发期 MQTT Broker | Ch 09、Ch 19 |
| mosquitto_pub/sub | 2.0.22 | 命令行收发测试 | 全课 |
| Node / npm | v24.22.3 / 11.19.1 | React 前端与构建 | Ch 14–16 |
| Python | 3.14.4 | AI 测试胶水脚本 | Ch 27–31 |
| Docker | 29.1.3（需 `sudo`） | 可选：EMQX/Timescale 容器 | 可选 |
| ESP-IDF | 未安装 | ESP32 固件（`guided`） | Ch 17–22 |

## 系统检查

先确认机器与权限。下面是在这台机器上的真实输出：

```bash
uname -a
nproc
free -h | head -2
```

```text
Linux devpc 7.0.0-44-generic #44-Ubuntu SMP PREEMPT_DYNAMIC Fri Nov 6 02:38:04 UTC 2026 x86_64 x86_64 x86_64 GNU/Linux
8
               total        used        free      shared  buff/cache   available
Mem:            15Gi       2.7Gi       5.0Gi        88Mi       7.7Gi        12Gi
```

后面所有命令都以 Ubuntu/Debian 系的 `apt` 为例；其它发行版把包名换成对应工具即可。练习需要 `sudo` 安装系统服务和修改 PostgreSQL 配置。

## 安装 Go 1.26

Go 是本课后端与模拟器的主语言。从发行版仓库装上即可，然后验证版本并跑一个最小模块：

```bash
sudo apt-get update
sudo apt-get install -y golang-go
go version
```

```text
go version go1.26.8 linux/amd64
```

最小验证（真实输出）：

```bash
mkdir -p ~/iot-lab/smoke && cd ~/iot-lab/smoke
cat > main.go <<'GOEOF'
package main

import "fmt"

func main() {
    fmt.Println("hello iot_fullstack")
}
GOEOF
go mod init example.com/smoke
go run .
```

```text
go: creating new go.mod: module example.com/smoke
hello iot_fullstack
```

`go env GOPROXY GOMODCACHE` 在本机输出：

```text
https://proxy.golang.org,direct
/home/ubuntu/go/pkg/mod
```

如果你在受限网络里，先把模块代理指到可访问的镜像，或把依赖 `go mod vendor` 后带进环境——这一点在 Ch 03 会用真实依赖再讲一遍。

## 安装 PostgreSQL 18 与 TimescaleDB

Ubuntu 26.04 仓库自带 PostgreSQL 18 与对应版本的 TimescaleDB 扩展包：

```bash
sudo apt-get install -y postgresql postgresql-18-timescaledb
```

安装后先确认 cluster 与版本：

```bash
pg_lsclusters
psql --version
```

```text
Ver Cluster Port Status Owner    Data directory              Log file
18  main    5432 online postgres /var/lib/postgresql/18/main /var/log/postgresql/postgresql-18-main.log
psql (PostgreSQL) 18.7 (Ubuntu 18.7-0ubuntu0.26.04.1)
```

**关键一步**：TimescaleDB 是预加载扩展，必须写进 `shared_preload_libraries` 并**重启** cluster（reload 不生效）：

```bash
echo "shared_preload_libraries = 'timescaledb'" | sudo tee -a /etc/postgresql/18/main/postgresql.conf
sudo pg_ctlcluster 18 main restart
psql "postgres://iot:iot@127.0.0.1:5432/iotlab" -c "SHOW shared_preload_libraries;"
```

创建本课专用角色和数据库（仅实验环境，所以先用 superuser 图省事；Ch 05 会讲如何把权限收窄）：

```bash
sudo -u postgres psql -qc "CREATE ROLE iot LOGIN PASSWORD 'iot' SUPERUSER;"
sudo -u postgres createdb -O iot iotlab
psql "postgres://iot:iot@127.0.0.1:5432/iotlab" -c \
  "CREATE EXTENSION IF NOT EXISTS timescaledb;"
```

确认扩展真的可用（实测输出）：

```bash
psql "postgres://iot:iot@127.0.0.1:5432/iotlab" -Atqc \
  "SELECT extversion FROM pg_extension WHERE extname='timescaledb';"
```

```text
2.25.1
```

再确认服务端版本（不要只信客户端 `psql --version`）：

```bash
psql "postgres://iot:iot@127.0.0.1:5432/iotlab" -Atqc \
  "SELECT current_database(), current_user, version();"
```

```text
iotlab|iot|PostgreSQL 18.7 (Ubuntu 18.7-0ubuntu0.26.04.1) on x86_64-pc-linux-gnu, compiled by gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0, 64-bit
```

本课统一使用下面这个 DSN（环境变量 `DATABASE_URL`）：

```text
postgres://iot:iot@127.0.0.1:5432/iotlab
```

## 安装 Mosquitto 2.0.22

```bash
sudo apt-get install -y mosquitto mosquitto-clients
systemctl is-active mosquitto
ss -ltn | grep 1883
```

```text
active
LISTEN 0      100        127.0.0.1:1883       0.0.0.0:*
LISTEN 0      100            [::1]:1883          [::]:*
```

注意两个事实（后面 Ch 09 会展开）：

1. 这台机器上的 Mosquitto 没有显式 `listener` 配置，**只监听 loopback**（上面 `ss` 输出是实测）；
2. 默认允许匿名本机连接，所以下面的 pub/sub 可以直接跑通。**这是开发期配置，不是生产配置**。

冒烟测试：后台起一个只收一条的订阅者，再发一条消息（实测输出）：

```bash
(timeout 2 mosquitto_sub -h 127.0.0.1 -p 1883 -t 'lab/smoke' -C 1 > sub.out 2>&1 &)
sleep 0.3
mosquitto_pub -h 127.0.0.1 -p 1883 -t 'lab/smoke' -m 'hello mqtt'
sleep 1
cat sub.out
```

```text
hello mqtt
```

如果 `mosquitto_pub` 没报错但订阅者收不到，先检查 topic 是否一致、Broker 是否在运行（`systemctl status mosquitto`）、以及是否被本机已有实例占用了端口。

## 安装 Node 24 与 npm 11

前端部分用 Node + Vite。本机已预装 Node 24；若你的机器没有，按 Node.js 官方安装页装 LTS 或当前版本即可（本课以 v24 为基线）：

```bash
node --version
npm --version
```

```text
v24.22.3
11.19.1
```

Ch 14–16 会新建一个最小的 React + Vite 工程；届时用 `npm create vite@latest` 生成，不在本节提前安装依赖。

## ESP-IDF 与实板路径（guided）

ESP32 固件章节（Ch 17–22）假定你有以下二者之一：

- **实板路径（推荐）**：ESP32 DevKitC / ESP32-S3 DevKitC + USB 线 + 可选逻辑分析仪；
- **纯软件路径**：没有实板也继续学——Ch 19、22 和练习 B 用 Go 写的设备模拟器完成同样的 MQTT/OTA 状态机实验，固件代码阅读与修改为主。

安装 ESP-IDF 需要下载工具链和子模块（数 GB），本课环境未安装它，因此固件相关段落会标 `guided`。标准步骤如下（**未在本机实测**，以 Espressif 官方文档为准）：

```bash
# guided：未实测。需要网络与数 GB 磁盘
git clone --recursive https://github.com/espressif/esp-idf.git
cd esp-idf
./install.sh esp32
. ./export.sh
idf.py --version
```

> 注：`install.sh` 的目标参数随 IDF 版本和芯片变化（`esp32` / `esp32s3` / `esp32c3`），以你克隆到的版本 README 为准；不要照抄旧教程的 `esp32s2` 之类参数。

## Docker 与可选容器（补充路径）

本机有 Docker 29.1.3，但这个用户的 daemon 需要 `sudo docker` 才能访问：

```bash
sudo docker --version
```

```text
Docker version 29.1.3, build 29.1.3-0ubuntu4.1
```

本课默认**不用容器**跑核心实验：本地原生服务启动快、日志直接、排障链路短。Ch 09 在介绍 EMQX 集群或 TimescaleDB 容器镜像时会给出可选的 `docker run` 命令，并标 `guided`（容器镜像拉取依赖网络与镜像源）。

如果你的环境里 PostgreSQL/Mosquitto 是 systemd 服务，重启组合是：

```bash
sudo systemctl restart postgresql
sudo systemctl restart mosquitto
```

## 一键环境自检：`verify-env.sh`

把上面所有检查收进一个脚本。失败就非零退出，方便在 CI 或换机时复用（以下脚本已在本机跑通）：

```bash
#!/usr/bin/env bash
set -euo pipefail

need() { command -v "$1" >/dev/null 2>&1 || { echo "MISSING: $1"; exit 1; }; }
for c in go psql mosquitto_pub mosquitto_sub node npm; do need "$c"; done

echo "go:        $(go version)"
echo "psql:      $(psql --version)"
echo "mosquitto: $(mosquitto -h 2>&1 | head -n1)"
echo "node:      $(node --version)"
echo "npm:       $(npm --version)"
echo "timescale: $(psql "postgres://iot:iot@127.0.0.1:5432/iotlab" -Atqc "select extversion from pg_extension where extname='timescaledb';")"
mosquitto_pub -h 127.0.0.1 -p 1883 -t 'lab/verify' -m ok
echo "mqtt:      publish ok"
```

```text
go:        go version go1.26.8 linux/amd64
psql:      psql (PostgreSQL) 18.7 (Ubuntu 18.7-0ubuntu0.26.04.1)
mosquitto: mosquitto version 2.0.22
node:      v24.22.3
npm:       11.19.1
timescale: 2.25.1
mqtt:      publish ok
```

## 对比与取舍

| 方案 | 优点 | 缺点 | 本课选择 |
|---|---|---|---|
| 原生 apt 服务（PG/Mosquitto） | 启动快、延迟低、日志直接、无镜像拉取 | 依赖系统环境，换机需重装 | **主线** |
| Docker Compose 全家桶 | 环境可复制、版本隔离 | 权限/网络/卷排障多一层，镜像拉取可能受限 | 可选（Ch 09/13 提及） |
| Mosquitto（开发） | 轻量、秒起、配置简单 | 集群/规则引擎弱 | Ch 09/19 使用 |
| EMQX（接近生产） | 集群、认证、规则引擎、桥接 | 资源重、配置多 | Ch 09 对比 + `guided` |
| 设备模拟器 | 无需硬件、可并行千台、可故障注入 | 不验证真实射频/外设时序 | 主线实验（Ch 19/22/Practice B） |
| ESP32 实板 | 真实时序、Wi-Fi、OTA、功耗 | 需要硬件与生活成本 | `guided` + 可选 HIL |

## 踩雷集锦

1. **错误直觉：装完 `timescaledb` 扩展包就能 `CREATE EXTENSION`。**
   实际：TimescaleDB 依赖 `shared_preload_libraries`，改完 `postgresql.conf` 必须 `restart` cluster；用 `SHOW shared_preload_libraries;` 验证，而不是靠猜。
2. **错误直觉：`psql -U iot` 能连就说明 DSN 也行。**
   实际：Unix socket 走 `peer` 认证（操作系统用户必须匹配），`127.0.0.1` 走密码认证。Go 程序连 TCP，必须先 `CREATE ROLE ... LOGIN PASSWORD ...`，并用完整 DSN 测试。
3. **错误直觉：Mosquitto 装上就能被其它机器/容器访问。**
   实际：Mosquitto 2.x 在未配置 `listener` 时只绑定 localhost（本机 `ss` 实测只有 `127.0.0.1:1883` 和 `[::1]:1883`）。跨主机要在 `mosquitto.conf` 显式写 `listener 1883 0.0.0.0`，并配置认证。
4. **错误直觉：`psql --version` 就是数据库版本。**
   实际：那是客户端版本。以 `SELECT version();` 或 `SELECT extversion FROM pg_extension ...` 为准——本课基线要求两者都核对。
5. **错误直觉：Go 代码只要写了就能跑，报错是代码问题。**
   实际：受限网络下 `go run` 可能卡在模块下载（`GOPROXY`）。先用最小 `main.go` 验证工具链，再引入依赖（Ch 03 会做）。
6. **错误直觉：手动再起一个 `mosquitto -c ...` 没事。**
   实际：systemd 已占用 1883，手动实例会 bind 失败（或你改了配置却没重载）。本课一律先用 `systemctl status mosquitto` 看现有实例。

## 进阶：再往深一层

- **固定版本而不是 `latest`**：本课把版本写进 README（Go 1.26.8、PG 18.7、TimescaleDB 2.25.1、Mosquitto 2.0.22、Node 24.22.3）。升级前先跑 `verify-env.sh`，再跑相关章节的最小实验，避免“升级顺手把教材跑坏”。
- **把验证脚本放进 CI**：Ch 13 的 CI 会再次用到这个模式——先验证基础设施，再跑单元/集成测试，最后跑端到端冒烟。
- **离线镜像/缓存**：Go 用 `GOMODCACHE` + `go mod vendor`；npm 用 `npm ci --offline` / 缓存目录；apt 可以提前 `apt-get install --download-only`。本课不要求离线，但你应该知道受限环境的备选路径。
- **端口与凭据统一走环境变量**：`DATABASE_URL`、`MQTT_URL`、`PORT`。从 Ch 03 开始，代码里不硬编码 `127.0.0.1`。

## 动手练习

**目标**：把 `verify-env.sh` 扩展成“基础设施 + 最小读写 + MQTT 往返”三项检查，任何一项失败都非零退出。

1. 在脚本中加入：`psql ... -Atqc "SELECT 1"`，验证数据库可读写（例如建临时表再删）。
2. 加入 MQTT round-trip：后台 `mosquitto_sub -C 1` 收一条，再 `mosquitto_pub` 发一条，比较收到的字符串（注意处理时序：先启动订阅再发布，用 `sleep 0.2` 或循环等待）。
3. 失败时打印人话错误（缺哪个工具、哪个端口/ping 不通），成功时打印 `ALL OK`。

期望输出示例（你的版本号可能略有不同，但结构应一致）：

```text
go:        go version go1.26.8 linux/amd64
psql:      psql (PostgreSQL) 18.7 (Ubuntu 18.7-0ubuntu0.26.04.1)
...
db:        read ok
mqtt:      round-trip ok (hello mqtt)
ALL OK
```

## 本章重点整理

- 这门课的基线是：Go 1.26.8 + PostgreSQL 18.7/TimescaleDB 2.25.1 + Mosquitto 2.0.22 + Node 24.22.3；每章输出以本机实测为准。
- TimescaleDB 必须 `shared_preload_libraries` + 重启；连接串统一 `postgres://iot:iot@127.0.0.1:5432/iotlab`。
- Mosquitto 2.x 无 `listener` 时仅监听 localhost，开发期匿名可用，生产必须配置认证与网络边界。
- ESP32 固件段标 `guided`；实验主线用设备模拟器，实板只作为加分 HIL。
- 环境问题用 `verify-env.sh` 自动化自检，而不是靠记忆。

## 自我检核

- [ ] 能说出 TimescaleDB 为什么需要重启 PostgreSQL、如何验证它已加载
- [ ] 能解释 Unix socket 的 peer 认证与 TCP 密码认证的差别，并知道 Go 程序该用哪个 DSN
- [ ] 知道 Mosquitto 2.x 的默认监听边界，能说出跨主机要改哪一行配置
- [ ] 能在没有 ESP-IDF 的机器上完成本课大部分实验，并知道哪些结论属于 `guided`

## 延伸阅读

- **[Go: Download and install](https://go.dev/doc/install)**
  - **读哪里**：Linux 安装段 + “Verify that you've installed Go”；
  - **学什么**：官方推荐的安装位置与 PATH 配置，避免 apt 与手动安装互相遮蔽；
  - **关联**：本章 Go 安装与“版本钉定”的权威来源。
- **[PostgreSQL 18 Documentation — Installation](https://www.postgresql.org/docs/18/installation.html)**
  - **读哪里**：Installation 章节与 Client Authentication（`pg_hba.conf`）；
  - **学什么**：peer vs scram 认证的机制，排查连接失败；
  - **关联**：本章 peer/密码踩雷与 Ch 06 的数据库连接配置。
- **[TimescaleDB — Install self-hosted TimescaleDB](https://docs.tigerdata.com/self-hosted/latest/install/)**
  - **读哪里**：“Configure PostgreSQL” 里 `shared_preload_libraries` 与 `CREATE EXTENSION` 两步；
  - **学什么**：为什么必须预加载、如何验证扩展版本；
  - **关联**：本章 TimescaleDB 2.25.1 的安装步骤与 Ch 07 时序表。
- **[Eclipse Mosquitto — mosquitto.conf(5)](https://mosquitto.org/man/mosquitto-conf-5.html)**
  - **读哪里**：`listener`、`allow_anonymous`、`password_file` 三节；
  - **学什么**：默认监听范围与生产认证配置；
  - **关联**：本章 `ss` 实测到的 loopback-only 行为，以及 Ch 09 的 Broker 配置。
- **[ESP-IDF — Get Started](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/get-started/index.html)**
  - **读哪里**：Linux 安装步骤 + `idf.py set-target`；
  - **学什么**：ESP-IDF 工具链安装与 hello world 编译流程（本章未实测）；
  - **关联**：Ch 17–22 的固件环境前提。

→ [Ch 01 JD 拆解与能力矩阵](./01-jd-skills-map.md)
