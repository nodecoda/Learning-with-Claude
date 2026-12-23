# Ch 10 — 设备管理：配网、设备身份、设备影子与多租户

> **目标**：把设备从"一条数据库记录"做成有生命周期、有身份、有期望状态与报告状态、且租户间强隔离的受管实体；用 Go + PostgreSQL + Mosquitto 跑通"注册 → desired 下发 → reported 上报 → version 合并"的完整回路。

> **环境**：Ubuntu 26.04 x86_64，Go 1.26.8（pgx/v5 5.7.6、paho.mqtt.golang 1.5.0）、PostgreSQL 18.7、Mosquitto 2.0.22。除标注 `guided` 外，本章代码与输出均为 2026-12-23 本机实测。

## 为什么需要这个？

IoT 平台最容易被低估的部分不是协议，而是"设备状态由谁说了算"。设备可能离线、重启、换网、时钟漂移；云端可能重复下发、并发修改、跨租户误查。没有设备管理，你只能把命令直接 `publish` 到 MQTT，然后祈祷设备在线——这正是大量 IoT 项目第一次上线就出问题的原因：

- **离线命令直接丢**：QoS 1 只保证消息到达 Broker，不保证设备收到；设备没有持久会话时，Broker 转发失败就结束。
- **状态不一致**：云端想改采样周期，设备还没上线；重连后云端不知道"设备现在实际是什么配置"。
- **并发覆盖**：运营页面和自动化策略同时改配置，后写者覆盖先写者，且没人知道。
- **租户越权**：一个漏写的 `WHERE tenant_id=` 就能让 A 租户读到 B 租户的设备。

设备影子（Device Shadow）把问题拆成两份文档：云端维护 `desired`（期望状态），设备上报 `reported`（实际状态），平台计算 `delta = desired - reported`，再配合单调递增的 `version` 做并发控制。设备离线时，改动只落在 `desired`；设备重连后拉取 delta 再收敛。多租户隔离则从表结构、查询约束和 PostgreSQL RLS 三层同时兜底。

## 先建立直觉

先看两条轴：**生命周期**回答"这台设备处于哪个业务阶段"，**连通性**回答"它最近有没有心跳"。不要把两者混成一个状态字段。

```
[factory] --注册--> [registered] --配网/身份--> [provisioning] --激活--> [active]
                                                                          |
                                        [online] <-- heartbeat/last_seen --> [offline]
                                                                          |
                                                                     [decommissioned]
```

影子则像一张"愿望清单 vs 实际清单"的对照表：

```
  云端 API/运营页面                   PostgreSQL                    设备（可能离线）
       |  desired={"led":"green"}         |                               |
       +--------------------------------->| ch10_shadow                   |
       |                                  | desired / reported / version  |
       |                                  | delta=desired-reporter        |
       |                                  +--- MQTT {tenant}/{device}/shadow
       |                                        {"version":2,"delta":{...}} |
       |                                                                   v
       |                                                            应用 delta
       |                                  +--- MQTT .../shadow/reported --+
       |<-- reported 合并, version+1 -----|  {"base_version":2,"reported":{...}}
       |<-- delta={} ----------------------|                               |
```

你只要记住：**desired 是云端意图，reported 是设备事实，delta 是两者差集，version 是让并发写者知道"自己看到的是不是旧快照"的修订号。**

## 设备生命周期与表结构

生命周期用显式状态机表达，并由数据库 `CHECK` 约束兜底；激活后的设备可以反复在线/离线，但永远不会回到 `factory`。退役（decommission）时保留记录用于审计，只撤销身份、归档影子，而不是物理删除。

| 状态 | 触发者 | 含义 | 典型下一步 |
|---|---|---|---|
| `factory` | 产线/导入 | 已录入设备身份，尚未分配给租户 | `registered` |
| `registered` | 平台 | 已绑定租户与产品型号 | `provisioning` |
| `provisioning` | 设备/App | 配网与首次身份交换进行中 | `active` |
| `active` | 平台 | 已激活，可收发遥测与命令 | `online`/`offline`/`decommissioned` |
| `online`/`offline` | 心跳/超时 | 可选的展示态（生产建议由 `last_seen` 推导） | 互为转换 |
| `decommissioned` | 运维 | 身份吊销、影子归档、禁止再接入 | 终态 |


## 设备身份与配网：谁在证明"我是 acme/dev-001"

设备身份必须回答三个问题：**设备是谁、属于哪个租户、凭证如何轮换/吊销**。常见方案对比如下：

| 方案 | 工作方式 | 优点 | 风险/成本 | 适用 |
|---|---|---|---|---|
| 预置证书 mTLS | 出厂写入客户端证书/私钥；Broker 或接入网关校验证书链与 CN | 强身份、可吊销、双向认证 | 证书生命周期管理、时钟与吊销列表、私钥保护 | 生产级直连 MQTT/TLS（见 Ch 05、Ch 19） |
| 配网 token / claim code | 设备标签或 App 展示一次性短码；设备用短码换取证书/凭据 | 产线无需预置云端密钥，配网体验好 | 短码被抢注/重放；需限速、绑定用户与租户、一次性消费 | Wi-Fi/BLE 配网首连 |
| 一机一密 | 每台设备唯一密钥（PSK 或派生密钥），用于 MQTT 用户名/密码或 HMAC | 实现简单、成本低 | 密钥批量泄漏=整批沦陷；轮换困难 | 成本敏感、封闭网络 |
| 预置共享密钥（反例） | 固件里写同一个密钥 | 最省事 | 一台被拆即全线失守，无法按设备吊销 | 不应出现在生产 |

几条硬规则：**固件镜像里不写共享密钥**；激活时把设备绑定到 `tenant_id`，并在该租户下生成复合主键；退役要吊销证书/禁用凭据；配网 token 必须一次性、短 TTL、失败限速。Ch 05 讲 OAuth2/JWT/mTLS 的认证框架，Ch 19 讲设备端 TLS 证书落地。

## 影子表：desired / reported / delta / version

影子表以 `(tenant_id, device_id)` 为复合主键，既天然支持租户隔离，也让外键能约束"影子只能属于已注册设备"。`desired` 与 `reported` 用 `jsonb` 存文档；`version` 每次成功变更都加一；`updated_at` 仅用于排障，不能代替 version。

```sql
DROP TABLE IF EXISTS ch10_shadow;
DROP TABLE IF EXISTS ch10_device;
DROP TABLE IF EXISTS ch10_tenant;

CREATE TABLE ch10_tenant (
  id   text PRIMARY KEY,
  name text NOT NULL
);

CREATE TABLE ch10_device (
  tenant_id  text NOT NULL REFERENCES ch10_tenant(id) ON DELETE CASCADE,
  id         text NOT NULL,
  product_key text NOT NULL,
  state      text NOT NULL DEFAULT 'registered'
             CHECK (state IN ('factory','registered','provisioning','active','online','offline','decommissioned')),
  last_seen  timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, id)
);

CREATE TABLE ch10_shadow (
  tenant_id  text NOT NULL,
  device_id  text NOT NULL,
  desired    jsonb NOT NULL DEFAULT '{}',
  reported   jsonb NOT NULL DEFAULT '{}',
  version    bigint NOT NULL DEFAULT 1,
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, device_id),
  FOREIGN KEY (tenant_id, device_id) REFERENCES ch10_device(tenant_id, id) ON DELETE CASCADE
);
```

`delta` 不落库，查询时实时计算，避免"三份数据两份真相"。真实平台还要支持嵌套对象合并、数组语义、用 `null` 表示删除键，以及 `desired` 的过期时间；这里先用扁平 JSON 展示核心不变量。

### Go 实现：版本 CAS 与 delta 收敛

下面的程序做了五件事：注册设备并推进到 `active`；修改 `desired`（version 1→2）并算出 delta；通过 MQTT 下发给设备；设备合并后上报 `reported`（version 2→3，delta 清空）；最后用两个基于 version 3 的写者演示乐观并发冲突。依赖与运行：`go mod init iotlab/ch10 && go get github.com/jackc/pgx/v5@v5.7.6 github.com/eclipse/paho.mqtt.golang@v1.5.0 && go mod tidy && go run .`。完整代码在本机跑通，输出紧随其后。

```go
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"time"

	mqtt "github.com/eclipse/paho.mqtt.golang"
	"github.com/jackc/pgx/v5/pgxpool"
)

const (
	dsn            = "postgres://iot:iot@127.0.0.1:5432/iotlab"
	broker         = "tcp://127.0.0.1:1883"
	tenant, device = "acme", "dev-001"
	base           = tenant + "/" + device + "/shadow"
)

type shadowMsg struct {
	Version int64          `json:"version"`
	Delta   map[string]any `json:"delta"`
}

type reportMsg struct {
	BaseVersion int64          `json:"base_version"`
	Reported    map[string]any `json:"reported"`
}

func delta(desired, reported map[string]any) map[string]any {
	out := map[string]any{}
	for k, dv := range desired {
		if rv, ok := reported[k]; !ok || fmt.Sprint(rv) != fmt.Sprint(dv) {
			out[k] = dv
		}
	}
	return out
}

func setDesired(ctx context.Context, db *pgxpool.Pool, desired map[string]any, expect int64) (int64, map[string]any, error) {
	tx, err := db.Begin(ctx)
	if err != nil {
		return 0, nil, err
	}
	defer tx.Rollback(ctx)
	var raw []byte
	var ver int64
	err = tx.QueryRow(ctx, `SELECT reported, version FROM ch10_shadow
		WHERE tenant_id=$1 AND device_id=$2 FOR UPDATE`, tenant, device).Scan(&raw, &ver)
	if err != nil {
		return 0, nil, err
	}
	if ver != expect {
		return 0, nil, fmt.Errorf("version conflict: have %d, expect %d", ver, expect)
	}
	var reported map[string]any
	_ = json.Unmarshal(raw, &reported)
	payload, _ := json.Marshal(desired)
	_, err = tx.Exec(ctx, `UPDATE ch10_shadow SET desired=$3, version=version+1, updated_at=now()
		WHERE tenant_id=$1 AND device_id=$2`, tenant, device, payload)
	if err != nil {
		return 0, nil, err
	}
	return ver + 1, delta(desired, reported), tx.Commit(ctx)
}

func applyReported(ctx context.Context, db *pgxpool.Pool, rep reportMsg) (int64, map[string]any, error) {
	tx, err := db.Begin(ctx)
	if err != nil {
		return 0, nil, err
	}
	defer tx.Rollback(ctx)
	var desiredRaw, reportedRaw []byte
	var ver int64
	err = tx.QueryRow(ctx, `SELECT desired, reported, version FROM ch10_shadow
		WHERE tenant_id=$1 AND device_id=$2 FOR UPDATE`, tenant, device).Scan(&desiredRaw, &reportedRaw, &ver)
	if err != nil {
		return 0, nil, err
	}
	if ver != rep.BaseVersion {
		return 0, nil, fmt.Errorf("version conflict: have %d, report based on %d", ver, rep.BaseVersion)
	}
	var desired, stored map[string]any
	_ = json.Unmarshal(desiredRaw, &desired)
	_ = json.Unmarshal(reportedRaw, &stored)
	for k, v := range rep.Reported {
		stored[k] = v
	}
	merged, _ := json.Marshal(stored)
	_, err = tx.Exec(ctx, `UPDATE ch10_shadow SET reported=$3, version=version+1, updated_at=now()
		WHERE tenant_id=$1 AND device_id=$2`, tenant, device, merged)
	if err != nil {
		return 0, nil, err
	}
	return ver + 1, delta(desired, stored), tx.Commit(ctx)
}

func must(err error) {
	if err != nil {
		log.Fatal(err)
	}
}

func main() {
	ctx := context.Background()
	db, err := pgxpool.New(ctx, dsn)
	must(err)
	defer db.Close()

	exec := func(q string, args ...any) {
		_, err := db.Exec(ctx, q, args...)
		must(err)
	}
	exec(`DELETE FROM ch10_tenant WHERE id=$1`, tenant)
	exec(`INSERT INTO ch10_tenant(id,name) VALUES ($1,'Acme')`, tenant)
	exec(`INSERT INTO ch10_device(tenant_id,id,product_key,state)
		VALUES ($1,$2,'sensor-v1','registered')`, tenant, device)
	exec(`UPDATE ch10_device SET state='provisioning' WHERE tenant_id=$1 AND id=$2`, tenant, device)
	exec(`UPDATE ch10_device SET state='active' WHERE tenant_id=$1 AND id=$2`, tenant, device)
	exec(`INSERT INTO ch10_shadow(tenant_id,device_id) VALUES ($1,$2)`, tenant, device)
	fmt.Println("[cloud] device registered: acme/dev-001 state=active shadow version=1")

	cloud := mqtt.NewClient(mqtt.NewClientOptions().AddBroker(broker).SetClientID("ch10-cloud"))
	if tok := cloud.Connect(); tok.Wait() && tok.Error() != nil {
		log.Fatal(tok.Error())
	}
	defer cloud.Disconnect(100)
	reportedCh := make(chan reportMsg, 1)
	cloud.Subscribe(base+"/reported", 1, func(_ mqtt.Client, m mqtt.Message) {
		var rep reportMsg
		if json.Unmarshal(m.Payload(), &rep) == nil {
			reportedCh <- rep
		}
	}).Wait()

	devReported := map[string]any{"fw": "1.4.0"}
	dev := mqtt.NewClient(mqtt.NewClientOptions().AddBroker(broker).SetClientID("ch10-device"))
	if tok := dev.Connect(); tok.Wait() && tok.Error() != nil {
		log.Fatal(tok.Error())
	}
	defer dev.Disconnect(100)
	dev.Subscribe(base, 1, func(_ mqtt.Client, m mqtt.Message) {
		var msg shadowMsg
		if json.Unmarshal(m.Payload(), &msg) != nil {
			return
		}
		fmt.Printf("[device] recv shadow version=%d delta=%v\n", msg.Version, msg.Delta)
		for k, v := range msg.Delta {
			devReported[k] = v
		}
		body, _ := json.Marshal(reportMsg{BaseVersion: msg.Version, Reported: devReported})
		dev.Publish(base+"/reported", 1, false, body).Wait()
		fmt.Printf("[device] publish reported=%s base_version=%d\n", body, msg.Version)
	}).Wait()

	ver, d, err := setDesired(ctx, db, map[string]any{"telemetry_interval_s": 30, "led": "green"}, 1)
	must(err)
	fmt.Printf("[cloud] set desired -> version=%d delta=%v\n", ver, d)
	body, _ := json.Marshal(shadowMsg{Version: ver, Delta: d})
	cloud.Publish(base, 1, false, body).Wait()

	select {
	case rep := <-reportedCh:
		nver, left, err := applyReported(ctx, db, rep)
		must(err)
		fmt.Printf("[cloud] merged reported -> version=%d delta=%v\n", nver, left)
	case <-time.After(3 * time.Second):
		log.Fatal("timeout waiting reported")
	}

	_, _, err = setDesired(ctx, db, map[string]any{"led": "green", "telemetry_interval_s": 30}, 3)
	must(err)
	_, _, err = setDesired(ctx, db, map[string]any{"led": "blue"}, 3)
	fmt.Printf("[cloud] stale writer rejected: %v\n", err)
}
```

真实输出（一次完整运行）：

```text
[cloud] device registered: acme/dev-001 state=active shadow version=1
[cloud] set desired -> version=2 delta=map[led:green telemetry_interval_s:30]
[device] recv shadow version=2 delta=map[led:green telemetry_interval_s:30]
[device] publish reported={"base_version":2,"reported":{"fw":"1.4.0","led":"green","telemetry_interval_s":30}} base_version=2
[cloud] merged reported -> version=3 delta=map[]
[cloud] stale writer rejected: version conflict: have 4, expect 3
```

> `reported` 合并时保留了设备本地字段 `fw`；冲突演示后 version 为 4，第二个写者仍拿 version 3 写入被拒。真实 API 把这个错误映射为 HTTP `409 Conflict`（见 Ch 04），客户端重读后重试。

## 多租户隔离：tenant_id 不是装饰品

只在每个 SQL 里手写 `WHERE tenant_id=$1` 是"靠自觉"的隔离，一次漏写或一次拼接变量就是跨租户越权。PostgreSQL 的行级安全策略（RLS）让数据库成为最后一道闸：连接绑定 `app.tenant_id` 后，任何查询/写入都只能看到并写入该租户的行；变量未设置时 `current_setting(..., true)` 返回 NULL，比较结果为 NULL，查询返回 0 行（失败关闭）。

```sql
-- 应用角色必须是非 superuser、非表 owner，否则 RLS 会被绕过（owner 默认 bypass）。
-- 重建角色前先执行：DROP OWNED BY ch10_app; DROP ROLE IF EXISTS ch10_app;
CREATE ROLE ch10_app LOGIN PASSWORD 'app';
GRANT USAGE ON SCHEMA public TO ch10_app;
GRANT SELECT,INSERT,UPDATE,DELETE ON ch10_device, ch10_shadow TO ch10_app;

ALTER TABLE ch10_device ENABLE ROW LEVEL SECURITY;
ALTER TABLE ch10_shadow ENABLE ROW LEVEL SECURITY;
CREATE POLICY p_device ON ch10_device
  USING (tenant_id = current_setting('app.tenant_id', true))
  WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
CREATE POLICY p_shadow ON ch10_shadow
  USING (tenant_id = current_setting('app.tenant_id', true))
  WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
```

先用 `iot`（superuser/owner）插入第二个租户与设备：`INSERT INTO ch10_tenant VALUES ('globex','Globex'); INSERT INTO ch10_device(tenant_id,id,product_key,state) VALUES ('globex','dev-001','sensor-v1','active'); INSERT INTO ch10_shadow(tenant_id,device_id) VALUES ('globex','dev-001');`，再用 `ch10_app` 验证隔离。下面是在本机 `psql` 的真实输出：

```sql
SET ROLE ch10_app;
SELECT current_setting('app.tenant_id', true) AS tenant;
SELECT count(*) FROM ch10_device;
SELECT set_config('app.tenant_id','acme',false) AS tenant;
SELECT tenant_id, id FROM ch10_device ORDER BY tenant_id;
INSERT INTO ch10_device(tenant_id,id,product_key) VALUES ('globex','evil','x');
RESET ROLE;
```

```text
SET
 tenant 
--------
 
(1 row)

 count 
-------
     0
(1 row)

 tenant 
--------
 acme
(1 row)

 tenant_id |   id    
-----------+---------
 acme      | dev-001
(1 row)

ERROR:  new row violates row-level security policy for table "ch10_device"
RESET
```

要点：`globex/dev-001` 真实存在，但在 `app.tenant_id` 未设置时一行都查不到；设为 `acme` 后只看到 `acme`；写入 `globex` 被 `WITH CHECK` 直接拒绝。应用连接池里要在事务开始时执行 `SELECT set_config('app.tenant_id',$1,true)`（等价于 `SET LOCAL`），不要用会话级 `SET`，否则连接复用时租户会串。`iot` 这类 superuser/owner 仍能绕过 RLS，这正说明**应用必须使用独立非 owner 角色**；需要连 owner 也受约束时可用 `ALTER TABLE ... FORCE ROW LEVEL SECURITY`。

## 上下线、last_seen 与写放大

设备每秒上报多条遥测，如果每条消息都 `UPDATE ch10_device SET last_seen=now()`，同一行的热点更新会把行锁、WAL 和 autovacuum 压力放大几个数量级。正确做法是**条件写 + 内存去抖 + 阈值推导在线**：只在 `last_seen` 超过阈值（如 30s）时才写库；面板展示 `online` 时用"最近 90s 内有心跳"计算，而不是每条消息都改布尔值。

```sql
UPDATE ch10_device SET last_seen=now()
WHERE tenant_id='acme' AND id='dev-001'
  AND (last_seen IS NULL OR last_seen < now() - interval '30 seconds');
```

第一次执行与紧接着的第二次执行（实测）：

```text
UPDATE 1
UPDATE 0
```

```sql
SELECT tenant_id, id, state,
       last_seen IS NOT NULL AND last_seen > now() - interval '90 seconds' AS online
FROM ch10_device ORDER BY tenant_id;
```

```text
 tenant_id |   id    | state  | online 
-----------+---------+--------+--------
 acme      | dev-001 | active | t
 globex    | dev-001 | active | f
```

多副本部署时，去抖状态放在单机内存会每副本各写一次；可接受（次数=副本数×30s 一次），或把心跳放进 Redis/时序表，由后台任务定期刷 `last_seen`。注意 **LWT（MQTT 遗嘱）是另一层**：它能在异常断开时尽快标记离线，但不能替代周期心跳；Ch 09 讲过遗嘱与会话，Ch 22 会把上下线测试纳入 HIL。

## MQTT 主题约定与离线命令

统一主题模板可以让 ACL、订阅和路由一次对齐：

| 主题 | 方向 | 载荷 | 说明 |
|---|---|---|---|
| `{tenant}/{device}/telemetry` | 设备 → 云 | 遥测 JSON/二进制 | 高频数据，QoS 0/1 按场景 |
| `{tenant}/{device}/cmd` | 云 → 设备 | 命令（含 `cmd_id`、TTL） | 在线即时下发；离线走命令表 |
| `{tenant}/{device}/shadow` | 云 → 设备 | `{"version":N,"delta":{...}}` | 期望状态增量 |
| `{tenant}/{device}/shadow/reported` | 设备 → 云 | `{"base_version":N,"reported":{...}}` | 设备实际状态 |
| `{tenant}/{device}/ota` | 云 → 设备 | OTA 任务/进度（Ch 11） | 见 Ch 11、Ch 20 |

离线时直接发 QoS 1 命令会怎样？实测（先发、后订阅，无持久会话）：

```bash
mosquitto_pub -h 127.0.0.1 -t 'acme/dev-001/cmd' -q 1 -m '{"op":"reboot"}'
timeout 2 mosquitto_sub -h 127.0.0.1 -t 'acme/dev-001/cmd' -C 1
echo "subscriber_exit=$?"
```

```text
subscriber_exit=124
```

`124` 是 `timeout` 到点，说明消息已经没了。加 `-r` 保留消息能"补发"（实测订阅者收到 `{"op":"reboot","id":"cmd-7"}`），之后要用 `mosquitto_pub ... -r -n` 清掉。但 retained 是"主题上最后一条"，新上线的设备会收到几天前的旧命令，不能当命令队列用。生产做法：命令先落库（`cmd_id`、状态 `pending/sent/acked/expired`、`expires_at`），设备上线后通过影子或命令拉取接口取未过期命令，执行后上报 ack。这样 QoS 1 的"至少一次"配合 `cmd_id` 去重，才是端到端语义。

## 底层机制：一次影子更新的完整时序

```
云端 API              PostgreSQL(ch10_shadow)               MQTT Broker             设备
   |                        |                                   |                    |
   |-- setDesired(v=1) ---->| BEGIN; SELECT ... FOR UPDATE      |                    |
   |                        | 校验 version==1; desired=新值      |                    |
   |                        | version=2; delta=desired-reported  |                    |
   |                        | COMMIT                            |                    |
   |<-- v=2, delta ---------|                                   |                    |
   |-- publish shadow(v=2) ----------------------------------->|-- 投递 QoS1 ------>|
   |                        |                                   |                    | 合并 delta
   |                        |                                   |                    | reported=fw+...
   |                        |<-- publish shadow/reported -------|<-- base_version=2 --|
   |-- applyReported ------>| BEGIN; SELECT ... FOR UPDATE      |                    |
   |                        | version==base_version(2) ?        |                    |
   |                        | merge reported; version=3         |                    |
   |                        | delta=desired-reported(空)         |                    |
   |                        | COMMIT                            |                    |
   |<-- v=3, delta={} ------|                                   |                    |
```

两个关键事务边界：

1. **写操作必须锁行再校验版本**：`SELECT ... FOR UPDATE` 让并发写者串行化，`version != expected` 返回冲突。只写 `UPDATE ... WHERE version=$expected` 也可以（影响 0 行即冲突），但无法在同一事务里返回最新 delta。
2. **reported 使用 `base_version` 而不是服务端当前 version**：设备只能基于它收到的那份 delta 合并；如果期间云端又改了 desired，`base_version` 对不上，服务端拒绝这次上报（或让设备重拉）。这样避免"设备把旧 desired 当成新 desired 确认"。

MQTT QoS 1 只保证 Broker 与设备之间至少一次投递，不保证业务幂等；影子版本号才是业务层的幂等/顺序令牌。设备重复上报同一 `base_version` 时，第二次会收到冲突，应重新拉取当前 desired 后再上报。

## 进一步用法与真实场景

- **设备分组与批量 desired**：`ch10_group(id, tenant_id, name)` 与 `ch10_group_member(tenant_id, group_id, device_id)`；批量下发时先写组级模板，再由 worker 按设备展开为影子 desired，并给每台设备保留单独覆盖值。展开要分批、可重试、记录每台结果，避免一次事务锁住上万行。
- **desired 的过期时间**：命令类 desired 带 `expires_at`；设备上线时发现已过期就不执行并上报 `reported` 当前值，云端清除过期 desired，避免"隔夜配置"生效。
- **退役流程**：`decommissioned` 是一个业务流程，不是 `DELETE`：吊销设备证书/禁用账号 → 删除或归档影子 → 保留审计事件（谁、何时、为何）→ 拒绝该设备 ID 再注册（保留 tombstone）。
- **跨章节衔接**：认证与证书轮换见 Ch 05；Broker 的会话/QoS/保留消息细节见 Ch 09；OTA 的版本与任务表见 Ch 11；设备端 TLS 与断网缓存见 Ch 19。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| 应用层 `WHERE tenant_id=?` | 实现简单、查询计划可控、单测直观 | 依赖每个查询都不漏写；一处遗漏即越权 | 单服务、严格 review、租户数少 |
| PostgreSQL RLS | 数据库强制隔离；新查询天然安全 | superuser/owner 会绕过；连接池需管理 `SET LOCAL`；策略复杂时调试成本高 | 多服务共享库、强租户隔离要求 |
| 影子存 PostgreSQL JSONB | 与业务数据同事务；版本控制清晰；易做审计 | 高频写会有行锁/JSONB 更新成本；文档大时需拆热字段 | 设备配置、命令状态、需要强一致 |

## 踩雷集锦

1. **错误直觉：影子直接 `INSERT ... ON CONFLICT DO UPDATE SET desired=...` 就行。** → **实际行为**：两个写者都基于 version 3 修改不同字段时，后写者把前者的变更整段覆盖，version 还没变或乱跳。影子必须把 `version` 当作 CAS 令牌：每次成功 mutation 加一，写入时校验 `expected version`（或 `base_version`），冲突返回 409/重试。
2. **错误直觉：加了 `tenant_id` 列就安全了。** → **实际行为**：只要有一个查询忘了 `WHERE tenant_id=?`，或应用用 superuser/owner 账号连接，RLS 也不生效（owner 默认 bypass）；`WITH CHECK` 缺失时还可能把行写进别的租户。用非 owner 角色 + RLS + 复合主键/外键三层防守。
3. **错误直觉：每条遥测都更新 `last_seen`，实时性最好。** → **实际行为**：同设备高频更新同一行造成行锁竞争与 WAL 膨胀；多个消费者还会互相阻塞。用条件更新（30s 阈值）+ 内存去抖，在线状态用查询时阈值推导，或把心跳写入独立时序/键值存储。
4. **错误直觉：MQTT QoS 1 发布命令，设备离线也不会丢。** → **实际行为**：无持久会话时 Broker 直接丢弃（实测 `subscriber_exit=124`）；`retained` 虽能补发，但会让新设备收到过期命令。命令要落库带 TTL/状态/ack，设备重连后拉取；QoS 1 只解决链路至少一次，不解决业务离线队列。
5. **错误直觉：把 online/offline 写进 `state` 生命周期字段。** → **实际行为**：一台 `active` 设备离线时到底算 `active` 还是 `offline`？状态会互相覆盖、历史丢失。生命周期与连通性是两条轴：`state` 记录业务阶段，`last_seen` 推导连通性。

## 进阶：再往深一层

- **递归合并语义**：示例 `delta()` 只比较顶层键；生产要对嵌套对象递归比较，并约定数组是"整体替换"还是"按元素合并"；用 JSON Schema 校验 desired/reported 的类型与大小，防止设备上报 10MB JSON 拖垮行存储。
- **RLS 与连接池**：pgsql 的 `SET LOCAL` 只在事务内有效，正好适配连接池；PgBouncer 的 transaction pooling 下不能依赖会话级 `SET`。把 `set_config('app.tenant_id',$1,true)` 放在每个事务开头，并确认连接角色不是 owner。
- **Outbox 模式**：desired 落库成功后还要可靠地发 MQTT。不要在同一事务里直接 publish，而是写 `shadow_outbox` 表，由独立 worker 发送并标记；这样 Broker 临时不可用不会丢 delta。Ch 12 会从可观测性角度追踪这类队列积压。

## 动手练习

1. **复现并修复丢失更新**：去掉 `FOR UPDATE` 与 version 检查，用两个 goroutine 同时改 `led` 与 `telemetry_interval_s`，观察字段丢失；再加上 `WHERE version=$expected`，确认冲突被正确返回。
2. **压测 last_seen 写放大**：用 `pgbench` 或 Go 循环对同一设备执行 1000 次"无条件更新"与"30s 条件更新"，对比 `UPDATE` 行数与执行时间；把结果写进实验记录。
3. **RLS 越权演练**：以 `ch10_app` 身份分别测试"未设 tenant"、"设错 tenant"、"INSERT 到别的 tenant"三种情况；再故意用 `iot` owner 连接跑同样查询，解释为什么 RLS 没拦住。

## 本章重点整理

- 设备管理 = 生命周期（业务阶段）+ 身份（mTLS/claim code/一机一密）+ 影子（desired/reported/delta/version）+ 租户隔离（tenant_id/RLS）。
- 每次影子变更必须让 `version` 单调加一，写入用 `expected version`，上报用 `base_version`；冲突返回 409，客户端重读后重试。
- RLS 只对非 owner/非 superuser 生效；应用连接池用事务内 `set_config('app.tenant_id', ..., true)`，未设置时失败关闭返回 0 行。
- MQTT QoS 1 不等于离线不丢；离线命令需要数据库队列 + TTL + ack，retained 消息只适合状态快照类场景。

## 自我检核

- [ ] 能不看书说出设备生命周期的状态与合法转移，并解释为什么 `online/offline` 不应混进 `state`
- [ ] 能对比预置证书 mTLS、配网 token、一机一密三种身份方案，并说出各自可被攻击的点
- [ ] 能手写 `setDesired` 与 `applyReported` 的 SQL 条件，并解释 `FOR UPDATE` 与 `version` 检查为什么缺一不可
- [ ] 能解释 RLS 在什么角色下会失效，以及 `current_setting(..., true)` 未设置时为什么返回 0 行

## 延伸阅读

- **[PostgreSQL 18 Documentation — Row Security Policies](https://www.postgresql.org/docs/18/ddl-rowsecurity.html)** — 读哪里：`CREATE POLICY`、`USING` 与 `WITH CHECK`、`FORCE ROW LEVEL SECURITY`；学什么：为什么 RLS 需要非 owner 应用角色及连接池绑定；关联：本章多租户隔离与踩雷 2。
- **[AWS IoT Device Shadow service](https://docs.aws.amazon.com/iot/latest/developerguide/iot-device-shadows.html)** — 读哪里：Shadow document、version、update/delete；学什么：成熟平台的 desired/reported/delta 语义与 null 删除；关联：本章影子模型参照。
- **[MQTT Version 5.0 — OASIS Standard](https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html)** — 读哪里：3.1.2 Session Expiry/Clean Start、3.3 QoS 1、3.8 Retained Message；学什么：为什么 QoS 1 不保离线消息、持久会话补什么；关联：本章离线命令实测与 Ch 09、Ch 19。
- **[RFC 8705 — OAuth 2.0 Mutual-TLS Client Authentication](https://www.rfc-editor.org/rfc/rfc8705)** — 读哪里：第 2、3 节 Mutual-TLS 与 Certificate-Bound Token；学什么：mTLS 身份与令牌绑定、证书轮换背景；关联：本章预置证书方案与 Ch 05。

→ [Ch 11 云端 OTA：版本、灰度、签名、回滚与状态机](./11-ota-cloud-side.md)
