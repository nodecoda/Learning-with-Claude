# Ch 13 — 部署与交付：Docker Compose、CI/CD 与 Kubernetes 基础

> **目标**：把 Go API、PostgreSQL/TimescaleDB、Mosquitto 打成一个可复现的部署栈，理解镜像、健康检查、启动顺序、迁移任务、CI 流水线与滚动发布各自的边界，并能读改一份最小 Kubernetes 清单。

> **环境**：Ubuntu 26.04 x86_64，Docker 29.1.3（需要 `sudo`）、Docker Compose 2.40.3、Go 1.26.8。除明确标注 `guided` 的 Kubernetes 部分外，本章命令和输出均为 2026-12-23 本机实测。

## 为什么需要这个？

代码在开发机上能跑，不等于交付后能跑。常见断点有四个：

1. **环境漂移**：本机 PG 18.7、Go 1.26.8，测试机是另一个版本，甚至 `PATH` 里有两个 Go。
2. **进程依赖顺序错**：`docker compose up` 同时拉起 API 和 DB，API 第一次连接时数据库还在初始化；没有 healthcheck 的 `depends_on` 只保证“容器启动”，不保证“服务可用”。
3. **状态和配置混在镜像里**：把数据库密码写进 `Dockerfile` 或 `.env` 后 `COPY . .`，镜像一推送，凭据就跟着走了。
4. **发布不可回滚**：镜像只打 `latest`，没有版本号；新版本坏掉时不知道上一版是哪个 digest。

Docker 解决“打包与运行环境一致”，Compose 解决“本机/单机多服务编排”，CI 解决“每次提交自动验证”，Kubernetes 解决“多副本调度与滚动发布”。它们不是互相替代关系：本章先用 Compose 把栈跑通，再把同一镜像放到 Kubernetes 的最小 Deployment 里。

## 先建立直觉

把交付链路想成四级流水线：**源码 → 不可变镜像 → 带配置的进程 → 编排器里的副本**。

```
开发机 / CI                         运行时
+------------------+             +---------------------------+
| Go source        |             | Container 1: api          |
| go vet / go test | --build-->  |  非 root、healthcheck     |
| Dockerfile       |  image:tag  |  监听 :8080               |
+------------------+             +------------+--------------+
                                              | DNS: db / mqtt
                                 +------------v--------------+
                                 | PostgreSQL/TimescaleDB    |
                                 | Mosquitto                 |
                                 | （各自健康检查与卷）       |
                                 +---------------------------+
```

关键直觉只有一句：**镜像里放代码和运行时，环境里放配置和密钥，编排器里放启动顺序和副本数**。把这三类东西混在一起，后面的问题会互相伪装。

## 核心概念

### 镜像不是虚拟机，容器是隔离进程

Dockerfile 的每个指令形成一个只读层；容器启动时在镜像层上叠加一个可写层。删掉容器，可写层就没了，所以数据库必须把数据写到 volume。

最小 Go 服务包含两个端点：`/healthz` 检查数据库，`migrate` 模式执行幂等迁移。下面是本章使用的完整 `Dockerfile`：

```dockerfile
FROM golang:1.26.8-alpine AS build
ARG GOPROXY=https://proxy.golang.org,direct
ENV GOPROXY=${GOPROXY}
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/iot-api .

FROM alpine:3.21
RUN addgroup -S app && adduser -S -G app app
COPY --from=build /out/iot-api /usr/local/bin/iot-api
USER app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD wget -qO- http://127.0.0.1:8080/healthz >/dev/null || exit 1
ENTRYPOINT ["/usr/local/bin/iot-api"]
```

逐项解释：

- **多阶段构建**：编译阶段有 Go 工具链，运行阶段只有一个小 Alpine 和一个二进制。Go 的 `CGO_ENABLED=0` 生成静态 ELF，运行阶段不需要 libc。
- **先拷 `go.mod/go.sum` 再拷源码**：依赖没变时，`go mod download` 层可以命中缓存；改业务代码不会重新下载依赖。
- **非 root**：`adduser` 后 `USER app`，容器内是 `uid=100(app)`，不是 root。即使进程被攻破，能写的文件也有限。
- **HEALTHCHECK**：镜像自带健康检查，容器运行时可用；Compose/K8s 也可以覆盖成自己的 probe。
- **GOPROXY 参数**：默认走官方代理；如果容器网络访问不到，可用 `--build-arg GOPROXY=https://goproxy.cn,direct`。不要把这个值硬编码进镜像后忘了它只是构建期参数。

本机实际构建命令与结果（完整层日志较长，保留尾部）：

```bash
sudo docker build --build-arg GOPROXY=https://goproxy.cn,direct -t iot-api:ci-local .
```

```text
...
#15 naming to docker.io/library/iot-api:ci-local
#15 naming to docker.io/library/iot-api:ci-local done
#15 unpacking to docker.io/library/iot-api:ci-local 0.0s done
#15 DONE 0.7s
```

验证镜像元数据：`docker image inspect` 实测 `User=app`、`Healthcheck=[...wget.../healthz]`、镜像大小 `7475355` 字节；运行容器的 `id` 为 `uid=100(app)`，与下文 Compose 检查一致。

把镜像里的二进制拷出来检查，确认它不是动态链接：

```bash
cid=$(sudo docker create iot-api:ci-local)
sudo docker cp "$cid:/usr/local/bin/iot-api" /tmp/iot-api && sudo docker rm "$cid" >/dev/null
file /tmp/iot-api && ldd /tmp/iot-api 2>&1 || true
```

```text
/tmp/iot-api: ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, Go BuildID=..., stripped
	not a dynamic executable
```

（`file`/`ldd` 输出节选，路径随临时拷贝位置变化。）

## 底层机制：容器编排在做什么？

`docker run` 本身只是创建 namespace（PID、网络、挂载、UTS 等）和 cgroup 限制，然后执行镜像的 `ENTRYPOINT/CMD`。真正的“服务编排”发生在外面：

```
compose up
  ├─ 创建 network：service 名变成 DNS（api 能解析 db、mqtt）
  ├─ 创建 volume：db_data、mqtt_data 与容器生命周期解耦
  ├─ 启动 db / mqtt
  ├─ 轮询 healthcheck：healthy 才进入下一步
  ├─ 运行 migrate（一次性任务）
  └─ migrate 退出码 0 → 启动 api → 检查 api healthcheck
```

因此有两个容易混淆的点：

1. **`depends_on` 默认只看启动顺序**。要看健康状态，必须写 `condition: service_healthy`；要等迁移完成，必须写 `condition: service_completed_successfully`。
2. **容器内 `localhost` 是容器自己**。API 连数据库必须写 `db:5432`，不是 `127.0.0.1:5432`；后者只会连到 API 容器自己的 loopback。

`healthcheck` 是编排器对“服务是否准备好”的判断，不是业务健康度本身。`/healthz` 里检查 DB 连接是常见做法，但要区分 readiness（可以接流量）和 liveness（进程是否活着），后面 K8s 部分会展开。

## 进一步用法：把三服务栈跑起来

项目结构保持小而清楚：

```text
deploy-demo/
├── Dockerfile
├── docker-compose.yml
├── go.mod / go.sum
├── main.go              # /healthz + migrate 子命令
├── mosquitto/mosquitto.conf
├── .env.example
└── .github/workflows/ci.yml
```

### Compose：db、mqtt、migrate、api

下面的 `docker-compose.yml` 已在本机实测；注意 `migrate` 是一次性服务，`api` 通过 `service_completed_successfully` 等它结束：

```yaml
name: iot-ch13
services:
  db:
    image: timescale/timescaledb:2.25.1-pg18
    environment:
      POSTGRES_USER: iot
      POSTGRES_PASSWORD: ${DB_PASSWORD:?set DB_PASSWORD in .env}
      POSTGRES_DB: iotlab
    volumes: ["db_data:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -h 127.0.0.1 -U iot -d iotlab"]
      interval: 5s
      timeout: 3s
      retries: 12
  mqtt:
    image: eclipse-mosquitto:2.0.22
    volumes:
      - ./mosquitto/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro
      - mqtt_data:/mosquitto/data
    healthcheck:
      test: ["CMD-SHELL", "mosquitto_pub -h 127.0.0.1 -p 1883 -t healthcheck -m ok"]
      interval: 5s
      timeout: 3s
      retries: 12
  migrate:
    build: {context: ., args: {GOPROXY: "${GOPROXY:-https://proxy.golang.org,direct}"}}
    command: ["migrate"]
    environment:
      DATABASE_URL: postgres://iot:${DB_PASSWORD}@db:5432/iotlab?sslmode=disable
    depends_on: {db: {condition: service_healthy}}
    restart: "no"
  api:
    build: {context: ., args: {GOPROXY: "${GOPROXY:-https://proxy.golang.org,direct}"}}
    environment:
      DATABASE_URL: postgres://iot:${DB_PASSWORD}@db:5432/iotlab?sslmode=disable
      PORT: "8080"
    depends_on:
      migrate: {condition: service_completed_successfully}
      mqtt: {condition: service_healthy}
    ports: ["127.0.0.1:${API_PORT:-8080}:8080"]
    healthcheck:
      test: ["CMD-SHELL", "wget -qO- http://127.0.0.1:8080/healthz >/dev/null || exit 1"]
      interval: 10s
      timeout: 3s
      retries: 3
volumes:
  db_data:
  mqtt_data:
```

对应的 Mosquitto 开发配置（只允许本机实验网络，生产必须加认证）：

```conf
listener 1883 0.0.0.0
allow_anonymous true
persistence true
persistence_location /mosquitto/data/
```

`.env.example` 只写变量名，复制为 `.env` 后填 `DB_PASSWORD`，并把 `.env` 加入 `.gitignore`；容器访问不到官方 Go 代理时，在 `.env` 加 `GOPROXY=https://goproxy.cn,direct`。
本机 `.env` 写入 `DB_PASSWORD=ch13-local-pass`、`API_PORT=18081`、`GOPROXY=https://goproxy.cn,direct` 后执行（关键状态如下）：

```bash
sudo docker compose up -d --build --wait
```

```text
db Healthy · mqtt Healthy · migrate Exited · api Healthy
```

验证 API、数据库扩展、迁移结果和运行时身份：

```bash
curl -sS -i http://127.0.0.1:18081/healthz
sudo docker compose ps --format 'table {{.Service}}\t{{.Status}}'
sudo docker compose exec -T db psql -U iot -d iotlab -Atqc \
  "SELECT current_setting('shared_preload_libraries') || '|' || (SELECT extversion FROM pg_extension WHERE extname='timescaledb'); SELECT id FROM deploy_demo_meta;"
sudo docker compose exec -T api sh -c 'id; test ! -f .env && echo no-env-file'
```

```text
HTTP/1.1 200 OK
{"db":"ok","status":"ok"}
SERVICE   STATUS
api       Up 14 seconds (healthy)
db        Up 31 seconds (healthy)
mqtt      Up 31 seconds (healthy)
timescaledb|2.25.1
1
uid=100(app) gid=101(app) groups=101(app),101(app)
no-env-file
```

### 迁移为什么要单独做

迁移不是“启动时顺手跑一句 CREATE TABLE”那么简单：多副本同时启动时，两个进程可能同时执行 DDL；迁移半途失败还可能留下半成品。本课的 `migrate` 子命令用 PostgreSQL advisory lock 串行化：

```go
conn, err := pool.Acquire(ctx)
if err != nil { return err }
defer conn.Release()
if _, err := conn.Exec(ctx, "SELECT pg_advisory_lock($1)", 130013); err != nil {
    return err
}
defer func() { _, _ = conn.Exec(context.Background(), "SELECT pg_advisory_unlock($1)", 130013) }()

const schema = `
CREATE TABLE IF NOT EXISTS deploy_demo_meta (
  id integer PRIMARY KEY,
  applied_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO deploy_demo_meta (id) VALUES (1) ON CONFLICT (id) DO NOTHING;`
_, err = conn.Exec(ctx, schema)
return err
```

这里的 `130013` 是任意选定的应用级锁编号，只要同一套迁移代码使用同一个编号即可；它不控制业务锁。实测重复运行迁移任务，表里仍只有 1 行：

```bash
sudo docker compose run --rm migrate
sudo docker compose exec -T db psql -U iot -d iotlab -Atqc 'SELECT count(*) FROM deploy_demo_meta;'
```

```text
2026/12/23 15:52:54 migration complete
1
```

### 环境变量与密钥

镜像里只应有代码；`DATABASE_URL` 由运行时注入。检查最终镜像的 `Env` 确认没有把密码烤进去：

```bash
sudo docker image inspect iot-ch13-api:latest --format '{{json .Config.Env}}'
```

```text
["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"]
```

长度、字符集和轮换策略比“要不要放进 Secret”更重要：`DB_PASSWORD` 至少要长、随机、按环境隔离；不要把 `.env` 加进 `.dockerignore` 之外的地方，也不要写进日志。生产环境更稳的是外部 Secret 管理器或编排器 Secret，而不是把密钥提交到仓库。

### CI 流水线：先验证，再构建镜像

GitHub Actions 的工作流只做四件事：`vet`、`test`、静态编译、构建镜像（不推送）。下面 YAML 通过了本地语法解析，但**没有在 GitHub 托管 runner 上实际执行**，因此这部分是 `guided`：

```yaml
name: ci
on: [push, pull_request]
jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-go@v5
        with: {go-version: "1.26.8", cache: true}
      - run: go vet ./...
      - run: go test ./...
      - run: CGO_ENABLED=0 go build -trimpath -o bin/iot-api .
      - uses: docker/setup-buildx-action@v3
      - uses: docker/build-push-action@v6
        with: {context: ., push: false, tags: "iot-api:${{ github.sha }}"}
```

本地用脚本复现同一串检查并实测：

```bash
cat > scripts/ci-local.sh <<'SH'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
go vet ./...
go test ./...
CGO_ENABLED=0 go build -trimpath -o bin/iot-api .
sudo docker build --build-arg "GOPROXY=${DOCKER_GOPROXY:-https://proxy.golang.org,direct}" -t iot-api:ci-local .
echo "CI-LOCAL OK"
SH
chmod +x scripts/ci-local.sh
DOCKER_GOPROXY='https://goproxy.cn,direct' ./scripts/ci-local.sh
```

```text
ok  	iotlab/deploydemo	(cached)
...
#15 naming to docker.io/library/iot-api:ci-local done
CI-LOCAL OK
```

注意：`go test` 在本地输出时间可能因缓存变成 `(cached)`；CI 应使用全新环境，镜像 tag 用 commit SHA，而不是 `latest`。

### Kubernetes 基础：把同一镜像交给调度器

本机没有 Kubernetes 集群，也没有 `kubectl`，下面的清单只做了 YAML 语法解析，**未实际 apply**，所以整节标 `guided`。它的作用是让你把 Compose 的概念映射过去：ConfigMap 对应环境变量，Secret 对应密钥，Deployment 对应副本与滚动更新，readinessProbe 对应“什么时候接流量”：

```yaml
apiVersion: v1
kind: ConfigMap
metadata: {name: iot-api-config}
data: {PORT: "8080"}
---
apiVersion: v1
kind: Secret
metadata: {name: iot-api-secret}
type: Opaque
stringData: {DATABASE_URL: "postgres://iot:change-me@db:5432/iotlab?sslmode=disable"}
---
apiVersion: apps/v1
kind: Deployment
metadata: {name: iot-api}
spec:
  replicas: 2
  selector: {matchLabels: {app: iot-api}}
  strategy:
    type: RollingUpdate
    rollingUpdate: {maxUnavailable: 0, maxSurge: 1}
  template:
    metadata: {labels: {app: iot-api}}
    spec:
      containers:
        - name: api
          image: iot-api:0.1.0
          imagePullPolicy: IfNotPresent
          ports: [{containerPort: 8080}]
          envFrom:
            - configMapRef: {name: iot-api-config}
            - secretRef: {name: iot-api-secret}
          readinessProbe:
            httpGet: {path: /healthz, port: 8080}
            initialDelaySeconds: 3
            periodSeconds: 5
          livenessProbe:
            tcpSocket: {port: 8080}
            initialDelaySeconds: 10
            periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata: {name: iot-api}
spec:
  selector: {app: iot-api}
  ports:
    - {name: http, port: 80, targetPort: 8080}
```

与 Compose 的关键差异：

- Compose 的 `depends_on` 是“启动顺序”；Kubernetes 不会因为 DB 没起来就按顺序等你，应用必须自己重试连接，或用 initContainer/Job 做迁移。
- Deployment 不管理数据库和 Broker 的数据面；生产里 PostgreSQL/TimescaleDB 通常用 Operator 或托管服务，Mosquitto/EMQX 也有各自的 StatefulSet/Operator 方案。
- 日志要写到 stdout/stderr，方便 `kubectl logs` 或日志采集器收集；不要把业务日志只写容器内文件。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| 直接二进制 + systemd | 启动快、资源少、排障直接 | 环境依赖靠手工管理 | 单机、组件少、团队熟悉 Linux |
| Docker Compose | 一条命令起 API/DB/MQTT、卷与健康检查清楚 | 单机编排，没有跨节点调度 | 开发、演示、边缘网关、小型部署 |
| Kubernetes | 多副本、自愈、滚动发布、声明式资源 | 学习与运维成本高，网络/存储复杂 | 多服务、多团队、需要弹性与发布策略 |

发布策略同样有取舍（决策表）：

| 策略 | 切换方式 | 回滚速度 | 风险 | 代价 |
|---|---|---|---|---|
| 滚动更新 RollingUpdate | 逐批替换旧 Pod | 快，再滚回去 | 新旧版本短暂共存，接口需兼容 | 需要 readinessProbe 与兼容性纪律 |
| 蓝绿 Blue/Green | 两套环境整体切流量 | 最快，切回旧环境即可 | 双倍资源，数据库迁移要兼容 | 成本高 |
| 金丝雀 Canary | 小流量先试新版本 | 中等，按指标逐步扩大或回退 | 需要流量拆分与指标观测 | 路由/服务网格复杂 |

选型原则：小团队先用 Compose + 不可变 tag + 健康检查；真正需要多节点高可用时再上 K8s；没有观测能力就别急着上金丝雀，因为你无法判断“新版本变差”是流量还是代码造成的。

## 踩雷集锦

1. **容器里用 `localhost` 连 DB**：错误直觉是“和我本机一样”；实际上 `127.0.0.1` 是 API 容器自己。Compose 网络里用服务名 `db:5432`，K8s 里用 Service 名或集群 DNS。
2. **只写 `depends_on` 不等健康**：默认 `depends_on` 只保证容器已创建/启动，不保证 Postgres 已完成初始化。必须配合 `healthcheck` + `condition: service_healthy`，或者让应用有重试。
3. **镜像统一用 `latest`**：`latest` 不是版本号，重拉后内容可能变化，回滚也定位不到旧镜像。用语义版本或 commit SHA，并记录 digest。
4. **把密钥写进 ENV 日志或镜像层**：`echo $DATABASE_URL`、`docker inspect`、构建日志都会泄露。密钥只在运行时注入，日志要脱敏，`.env` 加到 `.gitignore`。
5. **迁移和多副本同时启动**：多个 API 副本同时跑 DDL 会竞争。迁移做成独立 Job/一次性服务，并用 advisory lock 或迁移工具保证串行。
6. **健康检查写成 liveness 查 DB**：DB 短暂抖动会让所有 API Pod 被重启，反而放大故障。readiness 可以查依赖；liveness 应尽量判断进程自身是否卡死。

## 进阶：再往深一层

- **优雅退出**：收到 `SIGTERM` 后停止接新请求，给在途请求留时间。本 Demo 的 `main` 用 `signal.NotifyContext` + `srv.Shutdown`，Compose 停止容器时才会看到它真正生效。
- **镜像最小化与可追溯**：`CGO_ENABLED=0`、`-trimpath`、`-ldflags="-s -w"` 减少体积和路径泄露；发布时同时记录镜像 digest，而不是只看 tag。
- **资源限制**：Compose 可用 `mem_limit`/`cpus`，K8s 用 requests/limits；不设限制的容器可能把节点的内存或 CPU 吃光。
- **发布兼容性**：滚动更新时新旧版本会短暂共存。数据库迁移先加列、再切代码、最后删旧列（expand/contract），比“一次改完”安全得多。
- **网络边界**：本章 Mosquitto 的 `allow_anonymous true` 只适合本机实验。生产要 TLS、用户名密码或客户端证书，并限制监听地址与端口。

## 动手练习

1. 把 `Dockerfile` 的 `USER app` 暂时删掉，重新构建并在容器里执行 `id`，观察变成 root；再改回来。
2. 把 `api` 的 `depends_on` 条件改成普通列表 `depends_on: [db, mqtt]`，再删掉 DB 的 healthcheck，多试几次 `docker compose up`，观察 API 偶发连接失败。
3. 把镜像 tag 从 `iot-api:ci-local` 改成 `iot-api:latest`，思考为什么在 CI 中要禁止这个做法；再给 `docker build` 加上 `--label org.opencontainers.image.revision=<sha>`。
4. 给 `migrate` 再增加一个幂等的 `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`，连续运行两次，确认不会报错。

## 本章重点整理

- 镜像是不可变交付物：多阶段构建、静态二进制、非 root、健康检查是基线。
- Compose 负责单机多服务：服务名就是 DNS，volume 保存状态，healthcheck + `depends_on` 条件决定启动顺序。
- 配置和密钥在运行时注入，不在镜像里；迁移应作为独立任务并处理并发竞争。
- CI 的最小闭环是 `vet → test → build → 镜像构建`；本地脚本可以先复现，但最终仍要在真实 CI 跑。
- Kubernetes 把副本、探针和滚动更新声明化；readiness 与 liveness 的职责不同，不能混用。

## 自我检核

- [ ] 能解释多阶段 Dockerfile 为什么把 `go mod download` 放在 `COPY . .` 之前
- [ ] 能说出 `depends_on` 默认行为和 `condition: service_healthy` 的差别
- [ ] 能解释为什么容器里连 `localhost:5432` 会失败，并给出 Compose 与 K8s 的正确地址
- [ ] 能说明为什么镜像不能用 `latest`，以及迁移为什么可能与多副本竞争
- [ ] 能区分 readinessProbe 和 livenessProbe 各自适合检查什么
- [ ] 能把一份最小 Deployment 的字段和 Compose 服务对应起来

## 延伸阅读

- **[Docker Docs — Multi-stage builds](https://docs.docker.com/build/building/multi-stage/)**
  - **读哪里**：Overview 与 “Use a multi-stage build” 示例；
  - **学什么**：构建阶段与运行阶段分离、层缓存、`COPY --from`；
  - **关联**：本章 Go 静态二进制 Dockerfile 的直接依据。
- **[Docker Docs — Controlling startup order in Compose](https://docs.docker.com/compose/how-tos/startup-order/)**
  - **读哪里**：`depends_on` 与 healthcheck 一节；
  - **学什么**：为什么 Compose 默认只等待启动，以及 `service_healthy` 的用法；
  - **关联**：本章 db/migrate/api 启动顺序与踩雷 2。
- **[GitHub Docs — Building and testing Go](https://docs.github.com/en/actions/use-cases-and-examples/building-and-testing/building-and-testing-go)**
  - **读哪里**：Using a Go workflow template 与 dependency caching；
  - **学什么**：`setup-go`、版本矩阵、缓存；
  - **关联**：本章 CI 示例在托管 runner 上的标准写法。
- **[Kubernetes Docs — Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)**
  - **读哪里**：Define a liveness command / HTTP request、Define a readiness probe；
  - **学什么**：三类探针的语义与失败后果；
  - **关联**：本章 Deployment 清单和踩雷 6。
- **[Kubernetes Docs — Deployments](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)**
  - **读哪里**：Deployment 生命周期、Rolling Update 参数；
  - **学什么**：`maxUnavailable`/`maxSurge` 如何影响发布过程；
  - **关联**：本章滚动更新取舍表。

→ [练习 A：后端 API + MQTT 设备接入](./practice-a-backend-mqtt-ingest.md)
