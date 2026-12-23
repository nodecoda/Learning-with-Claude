# Ch 07 — 时序遥测：TimescaleDB、降采样与保留策略

> **目标**：能把 IoT 遥测表建成 TimescaleDB hypertable，用 chunk 分区、`time_bucket`、连续聚合/rollup、保留与压缩策略管理数据生命周期；能读懂执行计划，知道每条 SQL 为什么会走或绕过 chunk 裁剪。

> **环境**：PostgreSQL 18.7 + TimescaleDB 2.25.1（Ubuntu 包，`timescaledb.license = apache`）、Go 1.26.8 + `pgx/v5` v5.13.0，Ubuntu 26.04 x86_64。除标注 `guided` 外，本章 SQL 与输出均为 2026-12-23 在 `127.0.0.1:5432/iotlab` 实测，实验 schema 为 `ch07`，结束后已清理。

## 为什么需要这个？

Ch 06 用 PostgreSQL 建的是关系型业务表：设备、用户、租户、配置、OTA 任务——行数可控、按主键读写、需要事务和外键。遥测数据几乎相反：

- **持续追加、写多读少**：1000 台设备每 10 秒一条，一天 864 万行；
- **查询永远带时间窗**：「最近 5 分钟」「昨天每小时平均温度」，不会全表扫；
- **数据有生命周期**：原始秒级留 7 天，5 分钟聚合留 90 天，小时聚合留 2 年；
- **必须降采样**：看板查预聚合结果，不扫描上亿条原始点。

普通 PostgreSQL 表硬扛，常见做法是「按天建表 + 定时任务建新表 + `UNION ALL` + `DELETE` 旧数据」。能跑，但每个查询、保留任务、索引都要手工维护表名；删旧数据留下大量死元组，vacuum 压力大。

TimescaleDB 在 PostgreSQL 之上提供 **hypertable（逻辑单表）**、按时间自动切分的 **chunk**、时间桶函数 `time_bucket`、连续聚合、压缩和保留策略。重点不是背 API，而是理解 chunk 这个物理单位如何同时决定查询裁剪、保留删除和压缩粒度。

## 先建立直觉

把 hypertable 想成一个**按日期分格的档案柜**。逻辑上是一张表，物理上按时间范围放进不同抽屉（chunk）：

```
                        ch07.telemetry (hypertable)
  逻辑上是一张表：
  +-----------------------------------------------------------------+
  | ts | device_id | temperature | humidity | battery               |
  +-----------------------------------------------------------------+
  物理上是多个 chunk（每个 chunk 都是普通 PostgreSQL 表）：
    2026-12-18   2026-12-19   2026-12-20   2026-12-21   2026-12-22
    [_hyper_6_10] [_hyper_6_11] [_hyper_6_12] [_hyper_6_13] [_hyper_6_14]

  查询 WHERE ts >= '2026-12-22' AND ts < '2026-12-23'
                  ......................................^^^^^^^^^^^
                  计划器只扫最右边一个 chunk，其余直接跳过

  保留 / 压缩 / 删除都以 chunk 为最小操作单位
  原始数据 ──time_bucket('5 minutes')──> 5 分钟聚合 ──> 1 小时聚合
   (热)                                  (温)            (冷)
```

三个推论：

1. **时间条件直接写在 `ts` 上才能裁剪 chunk**；包进 `date_trunc(ts)` 这类表达式，计划器通常无法提前排除 chunk。
2. **保留策略不逐行删除**，只能整块丢弃满足条件的 chunk。chunk 太大，保留窗口会多滞后最多一个 chunk；chunk 太小，元数据和计划开销变重。
3. **降采样和原始保留要配套**：原始 chunk 被删后，聚合必须已经算好，否则数据永久缺失。

## 建 hypertable：一张逻辑表，多个物理 chunk

先建普通表，再调用 `create_hypertable`。`ts` 必须是 `timestamptz NOT NULL`：

```sql
CREATE SCHEMA ch07;
CREATE TABLE ch07.telemetry (
  ts          timestamptz NOT NULL,
  device_id   text        NOT NULL,
  temperature double precision,
  humidity    double precision,
  battery     smallint
);
SELECT create_hypertable('ch07.telemetry', by_range('ts', INTERVAL '1 day'));
```

```text
CREATE SCHEMA
CREATE TABLE
 create_hypertable 
-------------------
 (6,t)
(1 row)
```

`(6,t)` 是 PostgreSQL 对 `record` 的打印：`6` 是内部 hypertable id，`t` 表示创建成功。接着写入 5 天、3 台设备、每分钟一条，再加一条 10 月旧数据用于稍后的保留实验：

```sql
INSERT INTO ch07.telemetry (ts, device_id, temperature, humidity, battery)
SELECT g, d, 20 + 5 * sin(extract(epoch FROM g) / 3600.0) + (d = 'dev-2')::int * 2,
       40 + 10 * cos(extract(epoch FROM g) / 7200.0),
       90 - (extract(epoch FROM g)::bigint % 50)
FROM generate_series(timestamptz '2026-12-18 00:00:00+00',
                     timestamptz '2026-12-22 23:59:00+00',
                     INTERVAL '1 minute') AS g
CROSS JOIN (VALUES ('dev-1'), ('dev-2'), ('dev-3')) AS v(d);
INSERT INTO ch07.telemetry (ts, device_id, temperature, humidity, battery)
VALUES ('2026-10-01 00:00:00+00', 'dev-1', 21.5, 50, 77);
SELECT count(*) AS rows, min(ts), max(ts) FROM ch07.telemetry;
```

```text
INSERT 0 21600
INSERT 0 1
 rows  |          min           |          max           
-------+------------------------+------------------------
 21601 | 2026-10-01 00:00:00+00 | 2026-12-22 23:59:00+00
(1 row)
```

物理布局看 `timescaledb_information.chunks`：

```sql
SELECT chunk_name, range_start, range_end,
       pg_size_pretty(pg_total_relation_size(format('%I.%I', chunk_schema, chunk_name))) AS size
FROM timescaledb_information.chunks
WHERE hypertable_schema = 'ch07' AND hypertable_name = 'telemetry'
ORDER BY range_start;
```

```text
    chunk_name     |      range_start       |       range_end        |  size  
-------------------+------------------------+------------------------+--------
 _hyper_6_15_chunk | 2026-10-01 00:00:00+00 | 2026-10-02 00:00:00+00 | 32 kB
 _hyper_6_10_chunk | 2026-12-18 00:00:00+00 | 2026-12-19 00:00:00+00 | 464 kB
 _hyper_6_11_chunk | 2026-12-19 00:00:00+00 | 2026-12-20 00:00:00+00 | 464 kB
 _hyper_6_12_chunk | 2026-12-20 00:00:00+00 | 2026-12-21 00:00:00+00 | 464 kB
 _hyper_6_13_chunk | 2026-12-21 00:00:00+00 | 2026-12-22 00:00:00+00 | 464 kB
 _hyper_6_14_chunk | 2026-12-22 00:00:00+00 | 2026-12-23 00:00:00+00 | 464 kB
(6 rows)
```

chunk **按需创建**：先插 12 月数据得到 5 个 chunk；插入 10 月那条时才补建 `_hyper_6_15_chunk`。`\d+ ch07.telemetry` 还能看到 TimescaleDB 默认在分区列上建了 `"telemetry_ts_idx" btree (ts DESC)`，并把 chunk 挂成继承子表。这个默认索引只服务时间范围扫描；按设备查询还需要复合索引。

## time_bucket：按时间窗口聚合

`time_bucket` 把时间戳对齐到固定长度的桶。取 23:00–23:30 按 5 分钟、按设备求均值：

```sql
SELECT time_bucket('5 minutes', ts) AS bucket, device_id,
       round(avg(temperature)::numeric, 2) AS avg_temp,
       round(avg(humidity)::numeric, 2)    AS avg_hum,
       count(*)                            AS samples
FROM ch07.telemetry
WHERE ts >= '2026-12-22 23:00:00+00' AND ts < '2026-12-22 23:30:00+00'
GROUP BY bucket, device_id ORDER BY bucket, device_id LIMIT 9;
```

```text
         bucket         | device_id | avg_temp | avg_hum | samples 
------------------------+-----------+----------+---------+---------
 2026-12-22 23:00:00+00 | dev-1     |    24.66 |   48.25 |       5
 2026-12-22 23:00:00+00 | dev-2     |    26.66 |   48.25 |       5
 2026-12-22 23:00:00+00 | dev-3     |    24.66 |   48.25 |       5
 2026-12-22 23:05:00+00 | dev-1     |    24.79 |   48.01 |       5
 2026-12-22 23:05:00+00 | dev-2     |    26.79 |   48.01 |       5
 2026-12-22 23:05:00+00 | dev-3     |    24.79 |   48.01 |       5
 2026-12-22 23:10:00+00 | dev-1     |    24.89 |   47.76 |       5
 2026-12-22 23:10:00+00 | dev-2     |    26.89 |   47.76 |       5
 2026-12-22 23:10:00+00 | dev-3     |    24.89 |   47.76 |       5
(9 rows)
```

要点：

- 桶边界按 UTC/epoch 对齐；采集时间统一用 `timestamptz`，别混用无时区的 `timestamp`；
- `WHERE` 上下界写在 `ts` 上（左闭右开），既语义清楚，也给 chunk 裁剪留下条件；
- `time_bucket` 是普通函数，Apache 许可下可用；`time_bucket_gapfill` 才是 TSL 特性。

## 查询模式与索引：读懂执行计划

### 时间范围查询与 chunk 裁剪

```sql
EXPLAIN (ANALYZE, COSTS OFF)
SELECT time_bucket('5 minutes', ts), avg(temperature)
FROM ch07.telemetry
WHERE ts >= '2026-12-22 00:00:00+00' AND ts < '2026-12-23 00:00:00+00'
GROUP BY 1 ORDER BY 1;
```

实测计划（节选；完整计划 16 行，只扫 `_hyper_6_14_chunk`）：

```text
 Sort (actual time=1.343..1.353 rows=288.00 loops=1)
   Sort Key: (time_bucket('00:05:00'::interval, _hyper_6_14_chunk.ts))
   ->  HashAggregate (actual time=1.250..1.280 rows=288.00 loops=1)
         ->  Seq Scan on _hyper_6_14_chunk (actual time=0.007..0.342 rows=4320.00 loops=1)
 Planning Time: 1.111 ms
 Execution Time: 1.454 ms
```

6 个 chunk 只扫了 1 个。注意这里用 `Seq Scan` 而非索引：单个 chunk 4320 行、464 kB，顺序扫描更便宜。**裁剪 chunk 和走索引是两件事**：先裁剪到 1 个 chunk，块内再由计划器选择扫描方式。

反过来把时间列包进函数：

```sql
SELECT count(*) FROM ch07.telemetry
WHERE date_trunc('day', ts) = '2026-12-22 00:00:00+00';
```

`EXPLAIN` 实测里 `Chunks excluded during startup: 0`，6 个 chunk 全部 `Seq Scan`，耗时 3.751 ms。数据量小时差距不显眼，数据量上来就是 6 倍扫描量。**规则：时间过滤写 `ts >= ? AND ts < ?`，不要包函数。**

### 最新值查询：DISTINCT ON vs LATERAL

看板最常问：「每台设备最新一条遥测是什么？」最直观的写法是 `DISTINCT ON`：

```sql
SELECT DISTINCT ON (device_id) device_id, ts, temperature
FROM ch07.telemetry ORDER BY device_id, ts DESC;
```

建 `(device_id, ts DESC)` 索引之前，实测计划 `Append` 扫全部 6 个 chunk，再对 21601 行排序（节选）：

```text
 Unique (actual time=22.247..24.125 rows=3.00 loops=1)
   ->  Sort (actual time=22.246..22.914 rows=21601.00 loops=1)
         Sort Method: quicksort  Memory: 1612kB
         ->  Append (actual time=0.012..2.723 rows=21601.00 loops=1)
               ->  Seq Scan on _hyper_6_10_chunk ... rows=4320.00
               ->  Seq Scan on _hyper_6_11_chunk ... rows=4320.00
 Execution Time: 24.311 ms
```

建复合索引，再用 `LATERAL ... ORDER BY ts DESC LIMIT 1` 按设备取最新值：

```sql
CREATE INDEX ch07_telemetry_device_ts_idx ON ch07.telemetry (device_id, ts DESC);
ANALYZE ch07.telemetry;

EXPLAIN (ANALYZE, COSTS OFF)
SELECT d.device_id, l.ts
FROM (VALUES ('dev-1'),('dev-2'),('dev-3')) AS d(device_id)
CROSS JOIN LATERAL (
  SELECT ts FROM ch07.telemetry t
  WHERE t.device_id = d.device_id ORDER BY ts DESC LIMIT 1
) l;
```

实测计划（节选）：`ChunkAppend` 在新 chunk 用 `(ts DESC)` 索引取到 1 行就停，旧 chunk 全 `never executed`：

```text
 Nested Loop (actual time=0.025..0.036 rows=3.00 loops=1)
   ->  Limit (actual time=0.010..0.011 rows=1.00 loops=3)
         ->  Custom Scan (ChunkAppend) on telemetry t (actual time=0.010..0.010 rows=1.00 loops=3)
               Order: t.ts DESC
               ->  Index Scan using _hyper_6_14_chunk_telemetry_ts_idx ... (actual time=0.008..0.008 rows=1.00 loops=3)
               ->  Index Scan using _hyper_6_13_chunk_telemetry_ts_idx ... (never executed)
 Execution Time: 0.093 ms
```

同一查询 24.311 ms → 0.093 ms（本机小数据集实测；绝对数值随机器变化，`Append+Sort` 与 `ChunkAppend+LIMIT` 的结构差异稳定）。计划器在新 chunk 上用默认 `(ts DESC)` 索引加 `Filter: device_id=...`；`(device_id, ts DESC)` 主要服务「设备 + 时间窗」的块内定位，避免多扫行。

### 窗口聚合 + gap fill

设备断线会留下空桶。TimescaleDB 的 `time_bucket_gapfill` + `locf` 可以补洞，但它是 TSL 特性。本机 Apache 许可构建执行的真实报错：

```sql
SELECT time_bucket_gapfill('5 minutes', ts) AS bucket, avg(temperature)
FROM ch07.telemetry
WHERE ts >= '2026-12-22 23:00:00+00' AND ts < '2026-12-22 23:30:00+00'
GROUP BY 1 ORDER BY 1;
```

```text
ERROR:  function "time_bucket_gapfill" is not supported under the current "apache" license
HINT:  Upgrade your license to 'timescale' to use this free community feature.
```

> **guided（需要 timescale 许可构建）**：官方 TimescaleDB 包/受管服务上，`time_bucket_gapfill` 可配合 `locf`、`interpolate()` 使用，查询必须给出起止时间。本机缺 TSL 库，未实测成功。

没有 gapfill 时，用 `generate_series` 生成完整时间轴，左连接聚合结果，再用窗口函数把「最近一次非空值」带下去。先删掉 dev-3 在 23:10–23:20 的 10 条记录制造缺口（实测 `DELETE 10`）：

```sql
DELETE FROM ch07.telemetry WHERE device_id='dev-3'
  AND ts >= '2026-12-22 23:10:00+00' AND ts < '2026-12-22 23:20:00+00';

WITH buckets AS (
  SELECT generate_series(timestamptz '2026-12-22 23:00:00+00',
                         timestamptz '2026-12-22 23:25:00+00',
                         INTERVAL '5 minutes') AS bucket
), agg AS (
  SELECT time_bucket('5 minutes', ts) AS bucket, avg(temperature) AS avg_temp
  FROM ch07.telemetry
  WHERE device_id = 'dev-3'
    AND ts >= '2026-12-22 23:00:00+00' AND ts < '2026-12-22 23:30:00+00'
  GROUP BY 1
), joined AS (
  SELECT b.bucket, a.avg_temp FROM buckets b LEFT JOIN agg a USING (bucket)
), grouped AS (
  SELECT bucket, avg_temp, count(avg_temp) OVER (ORDER BY bucket) AS grp FROM joined
)
SELECT bucket, round(avg_temp::numeric, 2) AS raw_avg,
       round(max(avg_temp) OVER (PARTITION BY grp)::numeric, 2) AS locf
FROM grouped ORDER BY bucket;
```

```text
         bucket         | raw_avg | locf  
------------------------+---------+-------
 2026-12-22 23:00:00+00 |   24.66 | 24.66
 2026-12-22 23:05:00+00 |   24.79 | 24.79
 2026-12-22 23:10:00+00 |         | 24.79
 2026-12-22 23:15:00+00 |         | 24.79
 2026-12-22 23:20:00+00 |   25.00 | 25.00
 2026-12-22 23:25:00+00 |   24.99 | 24.99
(6 rows)
```

`count(avg_temp) OVER (ORDER BY bucket)` 给每个非空桶及其后续空桶打同一组号，`max(avg_temp) OVER (PARTITION BY grp)` 取组内唯一非空值，等价 LOCF。注意：**空桶是 NULL 不是 0**；温度/湿度 0 是合法值，填 0 会造假数据。

## 连续聚合、实时聚合与降采样

### 连续聚合（continuous aggregates）——`guided`

连续聚合是定义在 hypertable 上的物化视图，由后台策略增量刷新。官方写法：

```sql
-- guided（需要 timescale 许可；本机报错见下方）
CREATE MATERIALIZED VIEW ch07.agg_5m
WITH (timescaledb.continuous) AS
SELECT time_bucket('5 minutes', ts) AS bucket, device_id,
       avg(temperature) AS avg_temp, count(*) AS samples
FROM ch07.telemetry GROUP BY bucket, device_id;

SELECT add_continuous_aggregate_policy('ch07.agg_5m',
  start_offset => INTERVAL '3 days', end_offset => INTERVAL '5 minutes',
  schedule_interval => INTERVAL '1 minute');
```

本机执行 `CREATE MATERIALIZED VIEW ... WITH (timescaledb.continuous)` 的真实结果：

```text
ERROR:  functionality not supported under the current "apache" license. Learn more at https://tsdb.co/pdbir1r3
HINT:  To access all features and the best time-series experience, try out Timescale Cloud.
```

我还在临时实例上试过 `-c timescaledb.license=timescale`，初始化扩展时报 `could not access file "timescaledb-tsl-2.25.1"`：Ubuntu 的 `postgresql-18-timescaledb` 包没打包 TSL 共享库（`SHOW timescaledb.license` 默认 `apache`）。换官方包/受管 Timescale 才能用；不要只改 GUC 就期待生效。

实时聚合（real-time aggregation）的语义：查物化视图时，已物化的旧区间读聚合表，未刷新的新区间直接从原始 hypertable 计算，新数据不必等刷新任务。较新版本（官方文档 2.13+）默认对新视图开启，验证方式是看 `timescaledb_information.continuous_aggregates.materialized_only`（本机无 TSL，未实测）。

### 不依赖 TSL 的降采样：rollup 表 + 水位线

Apache 许可下用普通表做增量 rollup，`ON CONFLICT` 让重复刷同一个桶时覆盖旧值：

```sql
CREATE TABLE ch07.rollup_5m (
  bucket timestamptz NOT NULL, device_id text NOT NULL,
  avg_temp double precision, samples bigint NOT NULL,
  PRIMARY KEY (bucket, device_id)
);

INSERT INTO ch07.rollup_5m (bucket, device_id, avg_temp, samples)
SELECT time_bucket('5 minutes', ts), device_id, avg(temperature), count(*)
FROM ch07.telemetry
WHERE ts >= '2026-12-22 22:55:00+00' AND ts < '2026-12-22 23:30:00+00'
GROUP BY 1, 2
ON CONFLICT (bucket, device_id) DO UPDATE
SET avg_temp = EXCLUDED.avg_temp, samples = EXCLUDED.samples;

SELECT device_id, count(*) AS buckets, min(bucket), max(bucket)
FROM ch07.rollup_5m GROUP BY device_id ORDER BY device_id;
```

```text
CREATE TABLE
INSERT 0 19
 device_id | buckets |          min           |          max           
-----------+---------+------------------------+------------------------
 dev-1     |       7 | 2026-12-22 22:55:00+00 | 2026-12-22 23:25:00+00
 dev-2     |       7 | 2026-12-22 22:55:00+00 | 2026-12-22 23:25:00+00
 dev-3     |       5 | 2026-12-22 22:55:00+00 | 2026-12-22 23:25:00+00
(3 rows)
```

`dev-3` 只有 5 个桶，正是前面删掉 2 个桶的结果。生产里把这段放进定时任务（Go `time.Ticker`、cron 或工作流），只刷「已关闭」的桶，例如 `ts < date_trunc('minute', now()) - INTERVAL '1 minute'`。

要兼顾「新数据立刻能看」和「历史走预聚合」，按水位线拆两段：`cutoff` 之前读 rollup，之后读原始表。实测混合查询结果 19 行（节选）：

```sql
WITH cutoff AS (SELECT timestamptz '2026-12-22 23:25:00+00' AS wm)
SELECT r.bucket, r.device_id, round(r.avg_temp::numeric,2) AS avg_temp, r.samples
FROM ch07.rollup_5m r, cutoff WHERE r.bucket < cutoff.wm
UNION ALL
SELECT time_bucket('5 minutes', ts), device_id, round(avg(temperature)::numeric,2), count(*)
FROM ch07.telemetry, cutoff
WHERE ts >= cutoff.wm AND ts < '2026-12-22 23:30:00+00' GROUP BY 1, 2
ORDER BY bucket, device_id;
```

```text
         bucket         | device_id | avg_temp | samples 
------------------------+-----------+----------+---------
 2026-12-22 22:55:00+00 | dev-1     |    24.49 |       5
 2026-12-22 22:55:00+00 | dev-2     |    26.49 |       5
 2026-12-22 22:55:00+00 | dev-3     |    24.49 |       5
 ...（中间 16 行省略）...
(19 rows)
```

代价是两段 SQL、两份数据源要维护一致；有 TSL 时优先连续聚合 + 实时聚合，Apache 许可下这是可控替代。

## 保留策略与压缩

### 保留：策略是 `guided`，手动删 chunk 可用

```sql
-- guided（需要 timescale 许可；本机报错见下方）
SELECT add_retention_policy('ch07.telemetry', INTERVAL '30 days');
```

```text
ERROR:  function "add_retention_policy" is not supported under the current "apache" license
HINT:  Upgrade your license to 'timescale' to use this free community feature.
```

Apache 许可下可用 `drop_chunks` 手动按时间删，返回被删除的 chunk 名。删掉 2026-12-01 之前的 chunk（即 10 月那条数据所在的 `_hyper_6_15_chunk`）：

```sql
SELECT drop_chunks('ch07.telemetry', older_than => TIMESTAMPTZ '2026-12-01 00:00:00+00');
SELECT count(*) AS chunks FROM timescaledb_information.chunks
WHERE hypertable_schema='ch07' AND hypertable_name='telemetry';
```

```text
               drop_chunks               
-----------------------------------------
 _timescaledb_internal._hyper_6_15_chunk
(1 row)

 chunks 
--------
      5
(1 row)
```

`older_than` 的判断粒度是 **chunk 的结束时间**：chunk 整体都落在截止时间之前才会被删。chunk 是 1 天、保留 30 天，实际删除最多滞后 1 天。可以在 Go 定时任务里定期执行 `SELECT drop_chunks(...)`，或用 `older_than => INTERVAL '30 days'` 的相对时间形式。

### 压缩：`guided`

TimescaleDB 压缩把一个 chunk 内的行按列式结构重排，支持 `segmentby`（按设备分段）和 `orderby`（段内按时间排序）：

```sql
-- guided（需要 timescale 许可）；本机执行第一句即报错
ALTER TABLE ch07.telemetry SET (
  timescaledb.compress,
  timescaledb.compress_segmentby = 'device_id',
  timescaledb.compress_orderby   = 'ts DESC'
);
SELECT add_compression_policy('ch07.telemetry', INTERVAL '7 days');
```

本机执行 `ALTER TABLE ... SET (timescaledb.compress, ...)` 的真实报错：

```text
ERROR:  functionality not supported under the current "apache" license. Learn more at https://tsdb.co/pdbir1r3
HINT:  To access all features and the best time-series experience, try out Timescale Cloud.
```

`segmentby` 原则：按查询里最常等值过滤的维度分段（IoT 通常是 `device_id` / `tenant_id`），`orderby` 选时间列降序；别把 `ts` 本身或每行唯一的 `msg_id` 放进 `segmentby` 导致基数爆炸。压缩后的 chunk 仍可透明读取，但更新/删除会触发解压；把压缩策略排在保留策略之前：**先压缩冷却的 chunk，更晚再整块删**，不要压缩马上要删的 chunk。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| 普通 PostgreSQL 表 + 手工按天分区 | 无额外依赖、SQL 熟悉 | 分区创建/查询/删除全靠自己；`UNION ALL` 与索引多；删旧数据 vacuum 压力大 | 数据量小、保留期短、已有 PG 运维 |
| **TimescaleDB（本课主线）** | 兼容 PG 生态（pgx、事务、BI）；自动 chunk 裁剪；可选 TSL 连续聚合/压缩；SQL 查询 | 需要扩展与 `shared_preload_libraries`；Ubuntu 包默认 Apache 许可，TSL 特性要官方包/云服务 | 一个 PG 同时存关系数据 + 遥测；中小规模平台 |
| InfluxDB | 时序专用；line protocol 写入简单；保留/降采样内置 | 新查询语言（Flux/InfluxQL）；关系关联弱；多运维一个库 | 指标监控为主、关系数据少 |
| Prometheus | 拉取模型、PromQL、告警生态强 | 面向指标而非业务事件明细；默认本地存储保留期短 | 基础设施监控、SLO 告警（Ch 12） |
| ClickHouse | 列式 OLAP、聚合快、适合海量明细分析 | 独立集群与物化设计；事务/更新语义弱 | 大数据分析、离线报表 |

本课选 PostgreSQL + TimescaleDB：一个库同时承载设备/用户/OTA 与遥测，Go 侧只需 pgx；看板与告警由应用查询或 rollup 完成。只有写入吞吐/压缩比成为明确瓶颈且有专人运维时，再评估 InfluxDB/ClickHouse。任何方案都先定义**原始保留期、聚合粒度、查询延迟目标**。

## 踩雷集锦

1. **错误直觉：每台设备建一张表，隔离好又方便。**
   实际：1000 台设备就是 1000 张表/索引/序列，跨设备查「所有设备最新值」要拼 SQL，迁移和保留变成脚本噩梦。正确做法是一张 hypertable 用 `device_id` 区分，建 `(device_id, ts DESC)` 索引；多租户再加 `tenant_id`。

2. **错误直觉：建了 hypertable 就自动快；或只建默认 `(ts DESC)` 索引就够。**
   实际：时间窗查询靠 chunk 裁剪，但「每设备最新值 / 某设备某时段」没有 `(device_id, ts DESC)` 索引会全 chunk 扫。实测 `DISTINCT ON` 扫 21601 行耗时 24.311 ms，`LATERAL + LIMIT 1` 0.093 ms。把过滤写成 `date_trunc('day', ts) = ...` 还会让裁剪失效（实测 6 个 chunk 全扫）。

3. **错误直觉：主键/唯一约束随便写，Timescale 会自动处理。**
   实际：hypertable 的唯一索引必须包含分区列。实测在 `ts` 为分区列的表上建 `PRIMARY KEY (device_id)` 后调用 `create_hypertable` 失败：

   ```text
   ERROR:  cannot create a unique index without the column "ts" (used in partitioning)
   HINT:  If you're creating a hypertable on a table with a primary key, ensure the partitioning column is part of the primary or composite key.
   ```

   正确写法是 `PRIMARY KEY (device_id, ts)`；这也决定去重语义：同一设备同一时间戳只能一条。

4. **错误直觉：保留策略先删原始表，聚合表慢慢刷，反正数据还在。**
   实际：连续聚合/rollup 有刷新延迟；原始 chunk 被 `drop_chunks`/retention 删掉后，未刷新区间永久缺失。顺序应是先确认聚合计水位覆盖，再删原始 chunk；聚合表也要单独设保留，否则无限增长。

5. **错误直觉：`time_bucket_gapfill` 是标准 SQL，任何 TimescaleDB 都能跑。**
   实际：只在 TSL 许可构建可用；本机 Apache 包执行即报 `not supported under the current "apache" license`。gapfill 还必须显式给起止时间，空桶填 0 往往语义错误（0°C 是合法温度），优先 `locf` 并区分「无数据」与「值为 0」。

6. **错误直觉：高基数 `device_id` 直接秒级实时聚合，每次刷新全量扫。**
   实际：上千设备 × 秒级原始点 × 高频刷新会把 CPU/I/O 打满；实时聚合只覆盖窄尾部窗口，历史走预聚合。每台设备查最新值时，应用层按 `device_id` 限制查询频率或缓存，别让看板每秒扫描全部设备。

## 进阶：再往深一层

- **chunk 时间间隔权衡**：默认 1 天适合本章规模；数据大时缩到 1 小时/15 分钟，查询裁剪更细、压缩/删除粒度更小，但元数据和计划开销增加；数据小、保留长时可放大到 7 天。调整接口（如 `set_chunk_time_interval`）以所用版本文档为准，改完用 `timescaledb_information.chunks` 与 `EXPLAIN` 验证。
- **chunk 裁剪的边界**：裁剪依赖 `ts` 上的常量/参数边界；`ts + 0`、`date_trunc(ts)`、`to_char(ts, ...)` 会破坏它。把时间计算放在应用层传参最稳；`NOW()` 在部分版本可常量化（`enable_now_constify`），但不要依赖。
- **压缩段设计**：`segmentby` 列基数与查询模式的匹配，比压缩算法更影响性能。常用是 `tenant_id, device_id` 分段 + `ts DESC` 排序；压缩后若频繁按单设备查历史，段跳过（segment skip）和稀疏索引才发挥作用。
- **高写入的 Go 侧实践**：本章实验另用一个最小 Go 程序（`pgx/v5` v5.13.0）跑通了批量写入与聚合：`CopyFrom` 把 60 行写入 `dev-go`（时间 23:30–00:29），TimescaleDB 自动新建 `_hyper_6_16_chunk`，输出 `copied 60 rows`，随后按 10 分钟桶查询得到 6 行（23:30、23:40、…、00:20，每桶 `samples=10`）。实时写入用单行/批量 `Exec`，重试做成幂等（唯一键 `(device_id, ts)` + `ON CONFLICT DO NOTHING`）；长时间聚合优先异步 rollup。
- **监控 schema 健康度**：定期查 `timescaledb_information.chunks`、各 chunk 大小与压缩状态，关注「chunk 数量异常增长」「单 chunk 远大于内存」「最老 chunk 未按保留期删除」；把查询耗时、写入延迟、chunk 数接入 Ch 12 的指标看板。

## 动手练习

1. 用本章脚本建 `ch07.telemetry`，把 chunk 间隔改成 `INTERVAL '2 hours'` 再插入 5 天数据，比较 chunk 数与 `EXPLAIN` 变化。
2. 对比 `DISTINCT ON` 与 `LATERAL ... LIMIT 1`，加/删 `(device_id, ts DESC)` 索引各跑一次，记录 `EXPLAIN (ANALYZE, BUFFERS)` 的扫描 chunk 数与耗时。
3. 写一个 Go 定时任务，每 5 分钟把已关闭的 5 分钟桶 upsert 到 `rollup_5m`；用混合查询验证新数据实时可见。
4. 用 `drop_chunks` 模拟保留 3 天，记录删除前后的 chunk 数与磁盘大小，并解释「保留边界落在 chunk 中间」时会发生什么。
5. 把 `WHERE ts >= ...` 改成 `date_trunc('day', ts) = ...`，用 `EXPLAIN` 找出裁剪失效证据，再改回范围条件对比。

## 本章重点整理

- **hypertable = 逻辑单表 + 按时间切分的 chunk**；chunk 是裁剪、删除、压缩的共同单位。
- **时间过滤直接写 `ts` 范围**，不要包函数；默认索引只覆盖时间，按设备查询需要 `(device_id, ts DESC)`。
- **`time_bucket` 负责降采样**；连续聚合/实时聚合/压缩/retention policy/gapfill 是 TSL 特性，本机 Apache 包不可用，分别用 rollup 表、`drop_chunks`、`generate_series` LOCF 替代。
- **最新值查询用 `LATERAL + LIMIT 1`**，避免 `DISTINCT ON` 全量排序；小块 `Seq Scan` 可能比索引便宜，看计划而不是猜。
- **保留与聚合顺序**：先保证聚合水位覆盖，再删原始 chunk；空桶 NULL 不是 0。

## 自我检核

- [ ] 能画出 hypertable → chunk 的物理布局，并解释为什么 `WHERE ts >= ? AND ts < ?` 只扫一个 chunk，而 `date_trunc('day', ts) = ?` 不行
- [ ] 能说出默认 `(ts DESC)` 索引和 `(device_id, ts DESC)` 索引各自服务什么查询，并解释 `DISTINCT ON` 为什么慢
- [ ] 能写出 `time_bucket` 聚合、rollup upsert、`generate_series` + LOCF 三种 SQL，并说明空桶为何不能填 0
- [ ] 知道 `add_retention_policy`、`add_compression_policy`、`time_bucket_gapfill`、连续聚合在本机为什么报错，以及各自的可运行替代
- [ ] 能解释 `PRIMARY KEY (device_id)` 在 hypertable 上为什么失败，以及 `(device_id, ts)` 复合键的正确性影响
- [ ] 能用 `CopyFrom` 批量写入并运行带参数的 `time_bucket` 查询，处理超时与错误

## 延伸阅读

- **[TimescaleDB Docs — Hypertables and chunks](https://docs.tigerdata.com/use-timescale/latest/hypertables/)**：读 `create_hypertable`、chunk interval 与 chunk exclusion 小节；学分区列、唯一约束与 chunk 生命周期；关联本章「建 hypertable」「查询模式与索引」。
- **[TimescaleDB Docs — Continuous aggregates](https://docs.tigerdata.com/use-timescale/latest/continuous-aggregates/)**：读创建 CAGG、refresh policy、real-time aggregation 与 `materialized_only`；学刷新水位与实时合并机制；关联本章 `guided` 连续聚合段。
- **[TimescaleDB Docs — Data retention](https://docs.tigerdata.com/use-timescale/latest/data-retention/)**：读 `add_retention_policy` 与 `drop_chunks` 的小节；学按 chunk 删除的粒度与滞后；关联本章「保留策略与压缩」。
- **[PostgreSQL 18 Documentation — SELECT](https://www.postgresql.org/docs/18/sql-select.html)**：读 `DISTINCT ON`、`LATERAL`、窗口函数语法；学「排序后取每组第一行」与按外层行执行子查询；关联本章最新值查询与 LOCF 回填。
- **[pgx — PostgreSQL driver and toolkit for Go](https://github.com/jackc/pgx)**：读 README 的 `CopyFrom`、`Query` 与连接池用法；学批量写入、参数化查询和超时；关联本章进阶与 Ch 04/06 的 Go 数据访问。
- **[InfluxDB Documentation](https://docs.influxdata.com/influxdb/)**：读数据模型与 retention/downsampling 章节；学时序专用库概念映射；关联本章「对比与取舍」。

→ [Ch 08 实时推送：WebSocket、SSE、背压与限流](./08-realtime-websocket-sse.md)
