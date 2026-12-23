# Ch 06 — PostgreSQL：建模、索引、事务与迁移
> **目标**：能为 IoT 平台设计带多租户约束的关系模型，读懂 `EXPLAIN (ANALYZE, BUFFERS)` 判断索引是否生效，用两个 psql 会话复现隔离级别差异与丢失更新，并用 Go `database/sql` + `pgx/v5` 写出事务与连接池配置正确的读写代码。
> **环境**：PostgreSQL 18.7（Ubuntu 18.7-0ubuntu0.26.04.1，DSN `postgres://iot:iot@127.0.0.1:5432/iotlab`）、`psql` 18、Go 1.26.8、`github.com/jackc/pgx/v5 v5.13.0`。除标注外均为 2026-12-23 本机实测；实验目录 `.scratch/iot_fullstack/agent-a2/ch06/`，所有表以 `ch06_` 开头，结束后清理。

## 为什么需要这个？
IoT 平台真正长期值钱的是数据：哪些租户、哪些设备、谁有权限、哪张证书还有效、设备现在什么状态、哪次 OTA 失败。消息队列和时序库解决“流”，关系库解决“账本与约束”。设备接入层要回答的问题几乎都是关系查询：按租户过滤设备列表、设备与凭据一对多、分组不能跨租户、同一设备同一时刻只能有一条活跃凭据。把这些不变量交给 PostgreSQL 的约束和索引，比让每个服务各写一遍校验可靠得多。反过来，缺索引、错误隔离级别、长事务或一次锁表迁移，也足以让线上写入排队、列表超时甚至数据写丢。

## 先建立直觉
```
ch06_tenants ──< ch06_users（UNIQUE(tenant_id, email)）
     │
     └──< ch06_devices ──< ch06_device_credentials
              │                 └─ 部分唯一索引：(device_id, kind) WHERE revoked_at IS NULL
              │
              └──< ch06_device_group_members >── ch06_device_groups
                       复合外键 (tenant_id, device_id) 强制“设备和分组属于同一租户”
```
把表想成“带约束的事实”，把索引想成“为某类查询预排的目录”，把事务想成“把多条语句放进同一个快照里”。建模先保证单条 SQL 无法写出坏数据（约束），再为真实查询路径建索引，最后用事务隔离级别决定并发时“看到什么”。

## 面向 IoT 的关系建模
设备是外部实体（ESP32、网关），`id` 用应用生成的外部 ID；用户、凭据、分组是内部记录，用 `bigint GENERATED ALWAYS AS IDENTITY` 做主键。凭据单独建表而不是塞进 `devices`，因为凭证会轮换、吊销、保留历史；分组关系统一放成员表，避免在设备行上存数组导致外键和租户一致性失守。`timestamptz` 统一存 UTC，展示时再转时区；`status` 这类取值少且稳定的枚举用 `CHECK` 约束，值经常变时改用字典表。
```sql
CREATE TABLE ch06_tenants (
  id text PRIMARY KEY,
  name text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE ch06_users (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id text NOT NULL REFERENCES ch06_tenants(id) ON DELETE CASCADE,
  email text NOT NULL,
  role text NOT NULL CHECK (role IN ('admin','operator','viewer')),
  password_hash text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, email)
);

CREATE TABLE ch06_devices (
  id text PRIMARY KEY,
  tenant_id text NOT NULL REFERENCES ch06_tenants(id) ON DELETE CASCADE,
  name text NOT NULL,
  model text NOT NULL,
  status text NOT NULL DEFAULT 'provisioned'
    CHECK (status IN ('provisioned','online','offline','disabled')),
  firmware_version integer NOT NULL DEFAULT 1 CHECK (firmware_version >= 0),
  last_seen_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, id),
  UNIQUE (tenant_id, name)
);

CREATE TABLE ch06_device_credentials (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  device_id text NOT NULL REFERENCES ch06_devices(id) ON DELETE CASCADE,
  kind text NOT NULL CHECK (kind IN ('psk','x509')),
  fingerprint text NOT NULL,
  revoked_at timestamptz,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX ch06_cred_active_uidx
  ON ch06_device_credentials (device_id, kind) WHERE revoked_at IS NULL;

CREATE TABLE ch06_device_groups (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id text NOT NULL REFERENCES ch06_tenants(id) ON DELETE CASCADE,
  name text NOT NULL,
  UNIQUE (tenant_id, id),
  UNIQUE (tenant_id, name)
);

CREATE TABLE ch06_device_group_members (
  tenant_id text NOT NULL,
  group_id bigint NOT NULL,
  device_id text NOT NULL,
  added_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (group_id, device_id),
  FOREIGN KEY (tenant_id, group_id) REFERENCES ch06_device_groups(tenant_id, id) ON DELETE CASCADE,
  FOREIGN KEY (tenant_id, device_id) REFERENCES ch06_devices(tenant_id, id) ON DELETE CASCADE
);
```
注意两个“同租户”技巧：`ch06_devices` 除了 `id` 主键外再建 `UNIQUE (tenant_id, id)`，`ch06_device_groups` 建 `UNIQUE (tenant_id, id)`；成员表用复合外键 `(tenant_id, device_id)` 引用设备、`(tenant_id, group_id)` 引用分组。这样即使应用把 `tenant_id` 写错，数据库也会拒绝跨租户关联。实测把 `tenant-b` 的 `dev-000006` 塞进 `tenant-a` 的分组：
```sql
INSERT INTO ch06_device_group_members (tenant_id, group_id, device_id)
SELECT 'tenant-a', g.id, 'dev-000006'
FROM ch06_device_groups g WHERE g.tenant_id = 'tenant-a' AND g.name = 'greenhouse-line-1';
```
```text
ERROR:  insert or update on table "ch06_device_group_members" violates foreign key constraint "ch06_device_group_members_tenant_id_device_id_fkey"
DETAIL:  Key (tenant_id, device_id)=(tenant-a, dev-000006) is not present in table "ch06_devices".
```
对照之下，把 `tenant-a` 自己的 `dev-000001` 加入同一分组返回 `INSERT 0 1`。外键级联也要按语义选：删设备级联删凭据合理；审计日志、OTA 记录不该级联删除，应改软删除或 `ON DELETE RESTRICT`，否则删一台设备会抹掉排障证据。

### 范式与务实反范式
- **规范化**：用户、设备、凭据、分组各管一件事；`tenant_id` 只存在有归属意义的表，避免一条设备改租户时凭据里的冗余 `tenant_id` 不一致。凭据通过 `device_id` 外键关联，不复制设备名。
- **有意的冗余**：`ch06_devices.status`、`firmware_version`、`last_seen_at` 是“当前态”快照；遥测明细放时序表（[Ch 07](./07-timeseries-telemetry.md)），列表页直接读设备行，避免每次都 `JOIN` 大表聚合最新一条。快照由写入管线维护，接受短暂不一致并在查询契约里写明。
- **JSONB 的边界**：设备上报的可变属性（传感器型号、标签）可放 `jsonb`；需要过滤、排序、唯一约束的字段必须是普通列，否则只能靠表达式索引和全表扫。不要把所有字段塞进一个 `jsonb` 逃避建模。
- **软删除**：设备有历史 OTA/告警时用 `deleted_at`，并在唯一约束上加 `WHERE deleted_at IS NULL` 的 partial unique index；直接 `DELETE` 只适合确实可丢弃的临时资源。

## 索引：先看执行计划，再决定建什么
造 20,000 台设备（3 个租户、4 种状态）后先不建任何二级索引，跑列表页最典型的查询——某租户在线设备按最后活跃倒序取 20 条：
```sql
INSERT INTO ch06_devices (id, tenant_id, name, model, status, last_seen_at)
SELECT 'dev-' || lpad(g::text, 6, '0'),
       CASE WHEN g % 10 < 5 THEN 'tenant-a' WHEN g % 10 < 8 THEN 'tenant-b' ELSE 'tenant-c' END,
       'device-' || g,
       CASE WHEN g % 3 = 0 THEN 'esp32-s3' WHEN g % 3 = 1 THEN 'esp32-c6' ELSE 'esp32-devkit' END,
       CASE WHEN g % 20 < 12 THEN 'online' WHEN g % 20 < 17 THEN 'offline'
            WHEN g % 20 < 19 THEN 'provisioned' ELSE 'disabled' END,
       now() - (g || ' minutes')::interval
FROM generate_series(1, 20000) AS g;
ANALYZE ch06_devices;
```
```sql
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, name, last_seen_at FROM ch06_devices
WHERE tenant_id = 'tenant-a' AND status = 'online'
ORDER BY last_seen_at DESC LIMIT 20;
```
```text
 Limit  (cost=711.66..711.71 rows=20 width=31) (actual time=3.189..3.191 rows=20.00 loops=1)
   Buffers: shared hit=255
   ->  Sort  (cost=711.66..726.66 rows=6000 width=31) (actual time=3.189..3.190 rows=20.00 loops=1)
         Sort Key: last_seen_at DESC
         Sort Method: top-N heapsort  Memory: 26kB
         Buffers: shared hit=255
         ->  Seq Scan on ch06_devices  (cost=0.00..552.00 rows=6000 width=31) (actual time=0.006..2.159 rows=7000.00 loops=1)
               Filter: ((tenant_id = 'tenant-a'::text) AND (status = 'online'::text))
               Rows Removed by Filter: 13000
               Buffers: shared hit=252
 Planning:
   Buffers: shared hit=424
 Planning Time: 0.653 ms
 Execution Time: 3.204 ms
(14 rows)
```
读法：`Seq Scan` 扫了全部 20,000 行，过滤掉 13,000 行（`Rows Removed by Filter`），剩下 7,000 行交给 `top-N heapsort` 取前 20；`shared hit=255` 是命中共享缓冲区的页数。`cost` 是规划器估算，`actual time` 才是实测；`rows=6000` 是估算 6000、实际 7000，说明统计信息还准。20k 行 3.2ms 看着不慢，但行数到千万级就是线性增长。

现在建两个索引：一个复合索引覆盖任意状态的排序，一个只收在线设备的部分覆盖索引：
```sql
CREATE INDEX ch06_devices_tenant_status_seen_idx
  ON ch06_devices (tenant_id, status, last_seen_at DESC) INCLUDE (id, name);

CREATE INDEX ch06_devices_online_cover_idx
  ON ch06_devices (tenant_id, last_seen_at DESC) INCLUDE (id, name)
  WHERE status = 'online';

VACUUM (ANALYZE) ch06_devices;

SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS size
FROM pg_stat_user_indexes WHERE relname = 'ch06_devices' ORDER BY indexrelname;
```
```text
            indexrelname             |  size   
-------------------------------------+---------
 ch06_devices_online_cover_idx       | 808 kB
 ch06_devices_pkey                   | 632 kB
 ch06_devices_tenant_id_id_key       | 1304 kB
 ch06_devices_tenant_id_name_key     | 1336 kB
 ch06_devices_tenant_status_seen_idx | 1424 kB
(5 rows)
```
重新跑同一查询，规划器选中了更小的部分索引，并且不需要回表：
```text
 Limit  (cost=0.29..1.31 rows=20 width=31) (actual time=0.053..0.056 rows=20.00 loops=1)
   Buffers: shared hit=1 read=2
   ->  Index Only Scan using ch06_devices_online_cover_idx on ch06_devices  (cost=0.29..309.29 rows=6000 width=31) (actual time=0.052..0.054 rows=20.00 loops=1)
         Index Cond: (tenant_id = 'tenant-a'::text)
         Heap Fetches: 0
         Index Searches: 1
         Buffers: shared hit=1 read=2
 Planning:
   Buffers: shared hit=474
 Planning Time: 0.738 ms
 Execution Time: 0.072 ms
(11 rows)
```
同一个查询，`Seq Scan + Sort` 变成 `Index Only Scan`：扫描行数从 20,000 降到 20，执行时间 3.204ms → 0.072ms，`Heap Fetches: 0` 说明索引里已经带了 `id/name`，且表页都在可见性映射里。部分索引只有 808 kB（复合索引 1424 kB），因为 `WHERE status='online'` 排除了约 40% 设备。查询 `tenant-b` 的离线设备时，部分索引不适用（谓词不蕴含），规划器改用复合索引：
```text
 Limit  (cost=0.41..1.56 rows=20 width=31) (actual time=0.086..0.089 rows=20.00 loops=1)
   Buffers: shared hit=1 read=3
   ->  Index Only Scan using ch06_devices_tenant_status_seen_idx on ch06_devices  (cost=0.41..86.41 rows=1500 width=31) (actual time=0.085..0.087 rows=20.00 loops=1)
         Index Cond: ((tenant_id = 'tenant-b'::text) AND (status = 'offline'::text))
         Heap Fetches: 0
         Index Searches: 1
         Buffers: shared hit=1 read=3
 Planning:
   Buffers: shared hit=474
 Planning Time: 0.832 ms
 Execution Time: 0.112 ms
(11 rows)
```
索引选型的关键是**等值列在前、排序列随后**：`(tenant_id, status, last_seen_at DESC)` 让两个等值过滤后直接按索引顺序吐数据，无需排序。唯一约束也是索引：`ch06_devices_pkey`、`ch06_devices_tenant_id_name_key` 和部分唯一索引 `ch06_cred_active_uidx` 都在插入时强制唯一性，并给出 23505。

## 事务、MVCC 与隔离级别
PostgreSQL 的 MVCC 让读不阻塞写、写不阻塞读：每次 `UPDATE` 产生新行版本（`xmin` 是新事务 ID），旧版本保留到没有事务需要它；`DELETE` 只是把旧版本标记 `xmax`；`VACUUM` 回收死元组。每条 SQL 在 `READ COMMITTED` 下取“语句开始时”的新快照，在 `REPEATABLE READ` 下整个事务复用第一条语句的快照。
```
时间轴（A、B 两个会话，行 dev-iso-2 初始 v=1）
t0 A: BEGIN ISOLATION LEVEL REPEATABLE READ → 快照 S0
t1 B: UPDATE v=2; COMMIT                 → 旧版本 v1 仍保留，新版本 v2 已提交
t2 A: SELECT ...                          → 仍读 S0 的 v1（可重复读）
t3 A: UPDATE 同一行                        → 快照冲突，ERROR 40001；A 必须重试整个事务
```
先建状态表并放入三行测试数据：
```sql
CREATE TABLE ch06_device_state (
  device_id text PRIMARY KEY,
  firmware_version integer NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO ch06_device_state (device_id, firmware_version) VALUES
  ('dev-iso-1', 1), ('dev-iso-2', 1), ('dev-lost', 10);
```
**演示一：READ COMMITTED 不可重复读。** 会话 A 在事务里读两次，中间休眠 1 秒；会话 B 在 0.3 秒时把它改成 2 并提交（`SELECT pg_sleep(...) \gset` 让 psql 执行等待但不打印空行）：
```sql
-- 会话 A（psql -X -At -f a.sql）
BEGIN ISOLATION LEVEL READ COMMITTED;
SELECT 'read-committed t0 v=' || firmware_version FROM ch06_device_state WHERE device_id = 'dev-iso-1';
SELECT pg_sleep(1) \gset
SELECT 'read-committed t1 v=' || firmware_version FROM ch06_device_state WHERE device_id = 'dev-iso-1';
COMMIT;
```
```sql
-- 会话 B（psql -X -At -f b.sql）
SELECT pg_sleep(0.3) \gset
BEGIN;
UPDATE ch06_device_state SET firmware_version = 2 WHERE device_id = 'dev-iso-1';
COMMIT;
```
```text
[A] BEGIN
[A] read-committed t0 v=1
[A] read-committed t1 v=2
[A] COMMIT
[B] BEGIN
[B] UPDATE 1
[B] COMMIT
```
同一事务里的两次 `SELECT` 读到不同值，就是不可重复读：`READ COMMITTED` 每条语句取新快照，适合大多数 OLTP 单语句写入。

**演示二：REPEATABLE READ 快照与序列化失败。** 会话 A 把隔离级别改为 `REPEATABLE READ`，对 `dev-iso-2` 读两次，然后尝试更新同一行；会话 B 在 0.3 秒时把它更新为 2 并提交。实测：
```text
[A] BEGIN
[A] repeatable-read t0 v=1
[A] repeatable-read t1 v=1
[A] psql:sess_a_rr.sql:5: ERROR:  could not serialize access due to concurrent update
[A] ROLLBACK
[B] BEGIN
[B] UPDATE 1
[B] COMMIT
final dev-iso-2 v=2
```
A 两次都读到 v1（整个事务固定快照 S0）；A 试图更新已被 B 提交改过的行时，PostgreSQL 检测到“快照之后行已变更”，抛 SQLSTATE `40001` 并中止事务。解决方式是应用层捕获 `40001` / `40P01` 后重试整个事务，或在 `READ COMMITTED` 下使用行锁。

**演示三：READ COMMITTED 的丢失更新。** A、B 都先读 `dev-lost` 的 `firmware_version=10`，再各自写回 `11`（比如“读版本号 +1 后写回”）：
```text
[A] read
[A] BEGIN
[A] lost-update A read=10
[A] UPDATE 1
[A] COMMIT
[B] BEGIN
[B] lost-update B read=10
[B] UPDATE 1
[B] COMMIT
final dev-lost v=11
```
两次自增后结果应是 12，实际是 11：两个事务都基于旧值计算并覆盖了对方，最后一次写入“赢”了，这就是 lost update。修复方式有两种：把“读-改-写”做成数据库原子表达式 `UPDATE ... SET firmware_version = firmware_version + 1`，或在事务里 `SELECT ... FOR UPDATE` 锁住行后再改（后面 Go 示例会实测）。

锁与死锁：`UPDATE`/`DELETE`/`SELECT ... FOR UPDATE` 会自动加行级排他锁，`CREATE INDEX`（非 CONCURRENTLY）、`ALTER TABLE` 等 DDL 会拿 `ACCESS EXCLUSIVE` 表锁。两个事务以相反顺序锁两行就会死锁，PostgreSQL 的 `deadlock_timeout`（默认 1s）检测后回滚一方并返回 `40P01`。实测交换锁序得到：
```text
ERROR:  deadlock detected
DETAIL:  Process 249892 waits for ShareLock on transaction 2233; blocked by process 249891.
```
约定所有事务按同一顺序访问多行（例如按 `device_id` 排序）、避免在事务里等外部网络，能显著减少死锁。

## 迁移与零停机：expand / contract
线上表不能“停服改完再发”。安全迁移是三阶段 **expand（加新、兼容旧）→ migrate（双写/回填/切换读）→ contract（删旧）**，且每一步都能被旧代码和新代码同时容忍。下面把 `ch06_devices.model` 平滑迁到带 `CHECK` 的 `model_code`（真实迁移演示例，旧代码只认 `model`，新代码只认 `model_code`）。先执行 expand：新列可空、加 `NOT VALID` 约束（只校验新写入，不扫描旧行），并看耗时：
```sql
\timing on
ALTER TABLE ch06_devices ADD COLUMN model_code text;
ALTER TABLE ch06_devices ADD CONSTRAINT ch06_devices_model_code_chk
  CHECK (model_code IN ('esp32-s3','esp32-c6','esp32-devkit')) NOT VALID;
```
```text
ALTER TABLE
Time: 3.367 ms
ALTER TABLE
Time: 1.722 ms
```
expand 是元数据操作（几毫秒）而非重写 20k 行表；随后分 5,000 行一批回填（每批独立事务，减少锁与 WAL 峰值）：
```sql
UPDATE ch06_devices SET model_code = model
WHERE id IN (SELECT id FROM ch06_devices WHERE model_code IS NULL ORDER BY id LIMIT 5000);
```
```text
UPDATE 5000
UPDATE 5000
UPDATE 5000
UPDATE 5000
UPDATE 0
```
回填完成后 `VALIDATE CONSTRAINT` 扫描表并标记约束有效（拿较弱锁），再 `SET NOT NULL`、删掉旧列：
```sql
ALTER TABLE ch06_devices VALIDATE CONSTRAINT ch06_devices_model_code_chk;
ALTER TABLE ch06_devices ALTER COLUMN model_code SET NOT NULL;
ALTER TABLE ch06_devices DROP COLUMN model;
```
```text
Time: 6.271 ms
ALTER TABLE
Time: 3.672 ms
ALTER TABLE
Time: 1.729 ms
```
（上面输出对应三条语句：VALIDATE、SET NOT NULL、DROP COLUMN；删除旧列是元数据操作，几毫秒。）实践提醒：`ADD COLUMN ... NOT NULL DEFAULT 常量` 在 PostgreSQL 11+ 通常也是元数据操作；`CREATE INDEX` 会阻塞写入，生产用 `CREATE INDEX CONCURRENTLY`，但它不能在事务块里执行，且失败会留下 `INVALID` 索引需重建；删列前至少经过一个发布周期，确认没有旧版本实例还在读写它。

## 用 Go `database/sql` + `pgx/v5` 读写
`database/sql` 只规定接口，驱动负责协议；`github.com/jackc/pgx/v5/stdlib` 把 pgx 注册成 `"pgx"` 驱动，既保留 `database/sql` 的事务与连接池 API，又能通过 `pgconn.PgError` 拿到 SQLSTATE 和约束名。装依赖（实测解析到 `pgx/v5 v5.13.0`）：
```bash
mkdir -p goapp && cd goapp
go mod init example.com/ch06sql
go get github.com/jackc/pgx/v5@latest
```
```go
package main

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/jackc/pgx/v5/pgconn"
	_ "github.com/jackc/pgx/v5/stdlib"
)

const dsn = "postgres://iot:iot@127.0.0.1:5432/iotlab"

func sqlState(err error) (code, constraint string, ok bool) {
	var pgErr *pgconn.PgError
	if errors.As(err, &pgErr) {
		return pgErr.Code, pgErr.ConstraintName, true
	}
	return "", "", false
}

func main() {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	db, err := sql.Open("pgx", dsn)
	if err != nil {
		log.Fatal(err)
	}
	defer db.Close()
	db.SetMaxOpenConns(10)
	db.SetMaxIdleConns(5)
	db.SetConnMaxLifetime(30 * time.Minute)
	db.SetConnMaxIdleTime(5 * time.Minute)
	if err := db.PingContext(ctx); err != nil {
		log.Fatal(err)
	}
	if _, err := db.ExecContext(ctx, `DELETE FROM ch06_devices WHERE id LIKE 'dev-go-%'`); err != nil {
		log.Fatal(err)
	}

	var version string
	if err := db.QueryRowContext(ctx, `SHOW server_version`).Scan(&version); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("connected version=%s max_open=%d max_idle=%d lifetime=%s\n",
		version, 10, 5, 30*time.Minute)

	var createdAt time.Time
	err = db.QueryRowContext(ctx, `
		INSERT INTO ch06_devices (id, tenant_id, name, model_code, status, last_seen_at)
		VALUES ($1,$2,$3,$4,'online',now()) RETURNING created_at`,
		"dev-go-9001", "tenant-a", "go-demo-9001", "esp32-s3").Scan(&createdAt)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("insert dev-go-9001 model_code=esp32-s3 created_at=%s\n",
		createdAt.UTC().Format(time.RFC3339))

	_, err = db.ExecContext(ctx, `
		INSERT INTO ch06_devices (id, tenant_id, name, model_code)
		VALUES ($1,$2,$3,$4)`, "dev-go-9001", "tenant-a", "go-demo-dup", "esp32-s3")
	code, constraint, _ := sqlState(err)
	fmt.Printf("duplicate id err=%v sqlstate=%s constraint=%s\n", err != nil, code, constraint)

	tx, err := db.BeginTx(ctx, &sql.TxOptions{Isolation: sql.LevelReadCommitted})
	if err != nil {
		log.Fatal(err)
	}
	if _, err := tx.ExecContext(ctx, `INSERT INTO ch06_devices (id, tenant_id, name, model_code)
		VALUES ('dev-go-9002','tenant-a','go-demo-9002','esp32-c6')`); err != nil {
		log.Fatal(err)
	}
	if _, err := tx.ExecContext(ctx, `INSERT INTO ch06_device_credentials (device_id, kind, fingerprint)
		VALUES ('dev-go-9002','x509','sha256:aaa')`); err != nil {
		log.Fatal(err)
	}
	if err := tx.Commit(); err != nil {
		log.Fatal(err)
	}
	fmt.Println("tx1 committed: dev-go-9002 + active x509 credential")

	tx2, err := db.BeginTx(ctx, nil)
	if err != nil {
		log.Fatal(err)
	}
	if _, err := tx2.ExecContext(ctx, `INSERT INTO ch06_devices (id, tenant_id, name, model_code)
		VALUES ('dev-go-9003','tenant-a','go-demo-9003','esp32-c6')`); err != nil {
		log.Fatal(err)
	}
	_, err = tx2.ExecContext(ctx, `INSERT INTO ch06_device_credentials (device_id, kind, fingerprint)
		VALUES ('dev-go-9002','x509','sha256:bbb')`)
	code, constraint, _ = sqlState(err)
	fmt.Printf("second active credential err=%v sqlstate=%s constraint=%s\n", err != nil, code, constraint)
	if err := tx2.Rollback(); err != nil {
		log.Fatal(err)
	}
	var count int
	if err := db.QueryRowContext(ctx, `SELECT count(*) FROM ch06_devices WHERE id='dev-go-9003'`).Scan(&count); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("tx2 rolled back: dev-go-9003 rows=%d\n", count)

	_, err = db.ExecContext(ctx, `INSERT INTO ch06_device_credentials (device_id, kind, fingerprint, revoked_at)
		VALUES ('dev-go-9002','x509','sha256:old','2026-01-01T00:00:00Z')`)
	fmt.Printf("revoked credential insert err=%v\n", err)

	tx3, err := db.BeginTx(ctx, nil)
	if err != nil {
		log.Fatal(err)
	}
	var fw int
	if err := tx3.QueryRowContext(ctx, `SELECT firmware_version FROM ch06_devices WHERE id='dev-go-9002' FOR UPDATE`).Scan(&fw); err != nil {
		log.Fatal(err)
	}
	if _, err := tx3.ExecContext(ctx, `UPDATE ch06_devices SET firmware_version=$1 WHERE id='dev-go-9002'`, fw+1); err != nil {
		log.Fatal(err)
	}
	if err := tx3.Commit(); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("for-update tx: dev-go-9002 firmware_version %d -> %d\n", fw, fw+1)

	st := db.Stats()
	fmt.Printf("pool stats: open=%d in_use=%d idle=%d\n", st.OpenConnections, st.InUse, st.Idle)
}
```
在完成迁移后的库上运行 `go run .`，真实输出：
```text
connected version=18.7 (Ubuntu 18.7-0ubuntu0.26.04.1) max_open=10 max_idle=5 lifetime=30m0s
insert dev-go-9001 model_code=esp32-s3 created_at=2026-12-23T16:16:52Z
duplicate id err=true sqlstate=23505 constraint=ch06_devices_pkey
tx1 committed: dev-go-9002 + active x509 credential
second active credential err=true sqlstate=23505 constraint=ch06_cred_active_uidx
tx2 rolled back: dev-go-9003 rows=0
revoked credential insert err=<nil>
for-update tx: dev-go-9002 firmware_version 1 -> 2
pool stats: open=1 in_use=0 idle=1
```
读法：重复 `id` 报 SQLSTATE `23505` 且约束名是主键 `ch06_devices_pkey`，API 层可据此映射 409；同一设备第二条活跃 x509 凭据被部分唯一索引 `ch06_cred_active_uidx` 拒绝，事务回滚后 `dev-go-9003` 一行也没留下（原子性）；`revoked_at` 非空的旧凭据不落在部分索引里，可以保留多条历史；`SELECT ... FOR UPDATE` 锁行后自增，避免演示三的丢失更新。生产里不要只打印错误，要 `errors.As` 后按 `Code`（`23505`、`23503`、`40001`、`40P01`）分支决定 409/重试。

## 连接池与进一步用法
`sql.Open` 不建立连接，第一次 `Ping`/查询才建；`*sql.DB` 本身是连接池，默认 `MaxOpenConns` 无上限，生产必须显式设置。本机实测 `SELECT current_setting(...)` 得到 `100|128MB|read committed`（`max_connections=100`、`shared_buffers=128MB`、默认隔离级别 `read committed`）。每个实例的 `MaxOpenConns` 乘以副本数要小于数据库 `max_connections` 减去运维/迁移余量；`SetConnMaxLifetime(30*time.Minute)` 让连接在负载均衡器或 PgBouncer 断开前先退役，`SetConnMaxIdleTime(5*time.Minute)` 回收空闲连接，`SetMaxIdleConns` 太小于并发会导致频繁建连。长事务会一直占着连接与快照，导致 `VACUUM` 无法回收死元组、IO 膨胀；给会话设 `statement_timeout`、`idle_in_transaction_session_timeout`，不要在请求事务里调用外部 HTTP。用 PgBouncer 的 transaction pooling 时注意 prepared statements 与 session 级参数（如 `SET app.tenant_id`）不跨事务保持，pgx 需配置简单协议或关闭 statement cache。

## 对比与取舍
| 方案 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| `READ COMMITTED` | 默认、并发高；每条语句看最新提交 | 同事务两次读可能不同；读改写需显式锁 | 绝大多数单行/短事务 |
| `REPEATABLE READ` | 事务内快照一致；冲突时报 40001 | 长事务多时冲突重试增加，需应用重试 | 多表一致读、报表、先读后写同批行 |
| `SERIALIZABLE` | 提供最强可串行化保证 | SSI 冲突回滚更多，吞吐下降 | 资金/库存等强一致场景；IoT 核心写入少用 |
| 普通 B-tree | 等值/范围/排序都支持，通用 | 写入多一份索引维护成本 | 高频过滤与排序列 |
| 部分索引 | 体积小、只索引关心的行 | 查询必须能蕴含谓词，否则不用 | 软删除未删行、在线设备、未处理告警 |
| 覆盖索引 `INCLUDE` | Index Only Scan 免回表 | 索引变大，更新列需同步维护 | 列表页只取少数几列 |
| 唯一约束/部分唯一索引 | 并发下由数据库保证不重复 | 冲突要转成业务错误 409 | 设备名、活跃凭据、幂等键 |
| 规范化 vs 反范式快照 | 一致性好 vs 读取快 | 规范要多 JOIN；冗余要维护同步 | 元数据规范化，设备当前态适度冗余 |

## 踩雷集锦
1. **错误直觉：应用里循环查每台设备的凭据（N+1）也没关系。** → 列表 100 台设备就是 1 + 100 次往返，连接池被占满、延迟随设备数线性涨；用一条 `JOIN`/`LEFT JOIN` 或 `WHERE device_id = ANY($1)` 批量取，再在内存组装。
2. **错误直觉：小表不用索引，全表扫很快。** → 实测 20k 行时 `Seq Scan` 过滤掉 13,000 行、耗时 3.2ms，建部分覆盖索引后只读 20 行、0.072ms；数据量一上来差距直接变成超时。
3. **错误直觉：`WHERE id = 101` 让 PostgreSQL 自己转类型就行。** → 实测直接报 `ERROR: operator does not exist: text = integer`；而且即使能隐式转，对列做函数/转换（如 `WHERE created_at::date = ...`）也会让普通索引失效。参数类型与列类型对齐，或显式写 `101::text`/建表达式索引。
4. **错误直觉：事务包住外部请求、等用户操作没关系。** → 长事务让 `idle in transaction` 占住连接和快照，`VACUUM` 回收不了死元组，行锁还会阻塞 OTA 状态更新；事务只包数据库读写，设置 `idle_in_transaction_session_timeout`，超时让请求失败重试。
5. **错误直觉：`OFFSET` 翻深页只是慢一点。** → 实测 `OFFSET 6000 LIMIT 20` 要扫描 6,020 个索引项、`Heap Fetches: 12016`（写后可见性映射未修复），只为返回 20 行；深分页应改用 `(last_seen_at, id)` 游标并让索引键包含排序列，且不要跳页计数。

## 进阶：再往深一层
- **Index Only Scan 与可见性映射**：`Heap Fetches: 0` 依赖 VACUUM 标记全可见页；大量写入后同一查询的 `Heap Fetches` 会上升（实测从 0 到 12,016），定期 autovacuum 与合适的 fillfactor 很关键。
- **多租户隔离**：复合外键保证关联不跨租户；若用 `ROW LEVEL SECURITY`，策略用 `tenant_id = current_setting('app.tenant_id')`，并注意连接池复用连接时必须 `SET LOCAL` 在事务内设置，避免上一个租户的值残留。
- **并发建索引与无效索引**：`CREATE INDEX CONCURRENTLY` 不阻塞写入，但失败会留下 `indisvalid = false` 的索引，查询不会用，需 `DROP INDEX` 后重建；用 `pg_index` 巡检。
- **规划器统计**：`ANALYZE` 后看 `pg_stats` 的 `n_distinct`/`most_common_vals`；`EXPLAIN (ANALYZE, BUFFERS)` 的 planning time 高可考虑 prepared statement，`shared hit` 高说明命中缓存。
- **时序与分区**：遥测表按时间范围分区/用 TimescaleDB hypertable，大表用 BRIN 索引按时间过滤；元数据留在普通表，避免把设备状态和设备遥测混在一张大表里（见 Ch 07）。
- **慢查询治理**：开启 `pg_stat_statements`，按 `total_exec_time` 排序找高耗 SQL；结合 `pg_stat_activity` 的 `state = 'idle in transaction'` 和 `wait_event` 定位锁等待。

## 动手练习
1. 把 `ch06_devices` 的 `last_seen_at` 更新为不同值后不加 `VACUUM` 重跑覆盖查询，观察 `Heap Fetches` 变化；再 `VACUUM (ANALYZE) ch06_devices` 对比。
2. 用两个 psql 会话复现死锁（A 锁 `dev-lock-a` 再锁 `dev-lock-b`，B 反向），记录 SQLSTATE `40P01` 与 `deadlock_timeout` 的作用。
3. 给 `ch06_devices` 加 `attrs jsonb` 并写入 `{"fw":"1.2.3","tags":["greenhouse"]}`，分别建普通列与表达式索引 `((attrs->>'fw'))`，用 `EXPLAIN` 对比过滤是否走索引。
4. 写一个 Go 函数把 `pgconn.PgError.Code` 映射成 HTTP 状态码（`23505`→409、`23503`→422、`40001/40P01`→重试或 503），并用单元测试覆盖每个分支。

## 本章重点整理
- 建模先用约束表达不变量：多租户用复合唯一/复合外键防跨租户，活跃凭据用部分唯一索引，时间统一 `timestamptz`；规范化元数据，谨慎冗余热字段。
- 索引按真实查询建：复合索引等值列在前、排序列在后；部分索引更小但要查询谓词匹配；`INCLUDE` 支持 Index Only Scan，依赖 VACUUM 的可见性映射。
- `EXPLAIN (ANALYZE, BUFFERS)` 同时看估算与实测：`Seq Scan`、`Rows Removed by Filter`、`Sort Method`、`Buffers`、`Heap Fetches` 是判断索引是否生效的核心信号。
- MVCC 下 `READ COMMITTED` 每条语句新快照，`REPEATABLE READ` 事务快照并在并发更新时抛 `40001`；读改写用原子 SQL 或 `SELECT ... FOR UPDATE`，冲突/死锁要有重试。
- 迁移走 expand/migrate/contract：先加兼容列与 `NOT VALID` 约束、分批回填、校验后切读、最后删旧列；在线建索引用 `CONCURRENTLY`。
- 连接池设 `MaxOpenConns`、`ConnMaxLifetime`、`ConnMaxIdleTime`，不把外部调用放进事务；数据库错误按 SQLSTATE 转为业务状态码。

## 自我检核
- [ ] 能画出 `tenants/devices/credentials/groups` 的关系，并说出复合外键如何阻止跨租户分组
- [ ] 能解释部分唯一索引为什么允许“一条活跃凭据 + 多条历史凭据”
- [ ] 拿到一段 `EXPLAIN (ANALYZE, BUFFERS)` 能指出扫描方式、估算/实际行数、排序、缓冲区与回表情况
- [ ] 能解释 `READ COMMITTED` 与 `REPEATABLE READ` 的快照差异、不可重复读与丢失更新的成因和修复
- [ ] 能写出 expand/contract 迁移步骤，并说明 `NOT VALID`、`VALIDATE`、`CONCURRENTLY` 各自避免什么锁
- [ ] 能说出 N+1、缺索引全表扫、隐式类型转换、长事务、深 OFFSET 的至少三个实际后果

## 延伸阅读
- **[PostgreSQL 18 — Constraints](https://www.postgresql.org/docs/18/ddl-constraints.html)**：读 §5.4 外键、§5.5 唯一约束与部分唯一索引；学如何把租户一致性与“单活跃凭据”下沉到数据库；对应本章建模与约束示例。
- **[PostgreSQL 18 — Indexes](https://www.postgresql.org/docs/18/indexes.html)**：读 §11.2 索引类型、§11.3 多列索引、§11.8 部分索引、§11.9 表达式索引；学索引列顺序与谓词匹配；对应本章索引与 `EXPLAIN` 实测。
- **[PostgreSQL 18 — Using EXPLAIN](https://www.postgresql.org/docs/18/using-explain.html)**：读 §14.1–14.3（EXPLAIN 输出、ANALYZE、统计信息）；学读 `cost/actual rows/Buffers/Heap Fetches`；对应本章执行计划解读。
- **[PostgreSQL 18 — Concurrency Control](https://www.postgresql.org/docs/18/mvcc.html)**：读 §13.2 隔离级别、§13.3 显式锁、§13.3.4 死锁；学 MVCC 快照与 `40001/40P01` 重试；对应本章两会话演示。
- **[pgx v5 — Go driver for PostgreSQL](https://pkg.go.dev/github.com/jackc/pgx/v5)**：读 `pgx/v5/stdlib` 与 `pgconn.PgError`、连接池章节；学 `database/sql` 与 pgx 的集成和错误处理；对应本章 Go 示例与连接池。
- **[Use The Index, Luke!](https://use-the-index-luke.com/)**：读“Anatomy of an Index”“Where Clause”“Pagination”部分；学 B-tree 最左前缀、覆盖索引与 keyset 分页；对应本章索引选型与深分页踩雷。

→ [Ch 07 时序遥测：TimescaleDB、降采样与保留策略](./07-timeseries-telemetry.md)
