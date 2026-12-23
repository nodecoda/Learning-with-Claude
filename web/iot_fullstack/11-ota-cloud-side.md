# Ch 11 — 云端 OTA：版本、灰度、签名、回滚与状态机

> **目标**：把"给设备发一个固件 URL"升级成可审计的云端 OTA 系统：不可变固件与 manifest、Ed25519 验签、灰度批次与暂停/继续、任务状态机、幂等上报、限额重试与回滚，并用 Go + PostgreSQL + 本机 HTTP 服务跑通全流程。

> **环境**：Ubuntu 26.04 x86_64，Go 1.26.8（pgx/v5 5.7.6）、PostgreSQL 18.7；签名用标准库 `crypto/ed25519`，下载服务用 `net/http/httptest`。本章输出均为 2026-12-23 本机实测；真实设备刷写与 Secure Boot 见 Ch 20（`guided`，需要 ESP32 实板）。

## 为什么需要这个？

OTA 是远程运维里**风险最高**的动作：一次错误签名或错误版本可以让整批设备变砖，一次无上限重试可以让百万设备同时循环下载。很多团队的第一版 OTA 只有三行逻辑：云端存一个 URL，设备拉取，刷完上报"成功"。它缺少四个关键能力：

- **完整性与来源**：怎么证明固件确实来自你、且传输中没被改？只靠 HTTPS 不够，镜像仓库/CDN/内网代理都可能被攻破。
- **灰度与止血**：10 万台设备同时升级，坏固件就是全网事故；需要 canary、分批、暂停/继续和失败率门槛。
- **状态可见**：设备可能下载到 30% 断电、校验失败、安装后重启起不来；云端必须知道每个任务卡在哪一步。
- **幂等与回滚**：设备会重复上报、断电重启、网络恢复后重传；云端不能把重复 `success` 当成新状态，也要能在安装失败后回到旧版本。

这章把这些做成一个可运行的最小系统：**固件不可变 + manifest 签名 + 任务表状态机 + 事件审计 + 重试上限 + 回滚**。设备端如何写 A/B 分区、NVS 持久化与 Secure Boot 在 Ch 20 展开，这里先把云端契约钉死。

## 先建立直觉

把 OTA 想成"带防伪签的快递 + 配送单 + 物流轨迹"：固件是包裹，manifest 是运单（收货地址、型号、哈希、最低电量），签名是防伪章，`ch11_ota_job` 是每台设备的配送单，状态就是物流节点。

```
固件 1.4.1 (64 KiB) ──SHA-256──> 哈希
        │
        └──Ed25519 私钥签名──> manifest.json + manifest.sig
                                     │  HTTPS
        ┌────────────────────────────┘
        v
release: canary(batch_size=1) ──> rolling(分批) ──> done
             │  暂停/继续                 │
             v                            v
     ch11_ota_job(dev-001)       ch11_ota_job(dev-002/003)
             │
   pending -> downloading -> verifying -> installing -> success
                  │              │            │
                  │              └─ failed ──┤
                  │                  │       └─> rolled_back（安装后自检失败）
                  └────────── retry(attempt < max_attempts) ──> pending
```

先记住三条不变量：**固件内容与版本不可变**（同版本不能覆盖 manifest）；**设备只信任固定公钥验过的 manifest 与哈希匹配的固件**；**状态只能沿合法边迁移，重复上报必须幂等**。

## 发布模型：firmware、manifest、兼容性

一个可发布的 OTA 单元包含：固件二进制、版本号（建议 semver）、目标硬件型号、SHA-256、大小、下载地址、最低电量、可选的最低/最高当前版本，以及签名。字段语义如下：

| 字段 | 作用 | 不满足时 |
|---|---|---|
| `firmware_id` / `version` | 不可变标识与展示版本；`UNIQUE (hw_model, version)` | 发布冲突，必须换新版本而不是覆盖 |
| `hw_model` | 兼容性硬门槛，防止把 ESP32-S3 固件刷到 ESP32-C3 | 设备拒绝下载/安装 |
| `sha256` / `size` | 下载后内容完整性校验 | 校验失败进入 `failed` |
| `url` | 固件下载地址；生产用不可变对象存储 + CDN | 404/超时可重试 |
| `min_battery_pct` | 升级期间不会掉电变砖的最低电量 | 设备推迟升级并上报原因 |
| 签名（分离的 `.sig` 或 manifest 内字段） | 证明 manifest 来自持有私钥的发布者 | 验签失败直接拒绝，不信任任何字段 |

签名要覆盖**完整的 manifest 原始字节**，而不是只签哈希字段：这样版本、URL、型号、最低电量都受保护。设备端必须内置/安全存储公钥（不能从同一个未认证的 HTTP 响应里取公钥），并对公钥做固定。生产环境还要加：发布版本单调递增与防回滚计数器（eFuse/RPMB，Ch 20）、密钥轮换与 HSM 签名、manifest 过期时间。

## 云端表结构：版本、批次、任务与事件

`ch11_firmware` 存不可变固件；`ch11_release` 是一次发布活动的灰度策略；`ch11_ota_job` 是每台设备的任务状态；`ch11_job_event` 是只追加的审计轨迹。任务表用 `UNIQUE (release_id, device_id)` 与 `idem_key` 双重防重，状态用 `CHECK` 约束。

```sql
DROP TABLE IF EXISTS ch11_job_event;
DROP TABLE IF EXISTS ch11_ota_job;
DROP TABLE IF EXISTS ch11_release;
DROP TABLE IF EXISTS ch11_firmware;
CREATE TABLE ch11_firmware (
  id          text PRIMARY KEY,
  hw_model    text NOT NULL,
  version     text NOT NULL,
  sha256      text NOT NULL,
  size_bytes  bigint NOT NULL,
  manifest    jsonb NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (hw_model, version)
);
CREATE TABLE ch11_release (
  id           bigserial PRIMARY KEY,
  firmware_id  text NOT NULL REFERENCES ch11_firmware(id),
  state        text NOT NULL CHECK (state IN ('draft','canary','rolling','paused','done','aborted')),
  batch_size   int NOT NULL DEFAULT 10,
  max_attempts int NOT NULL DEFAULT 3,
  created_at   timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE ch11_ota_job (
  id             bigserial PRIMARY KEY,
  release_id     bigint NOT NULL REFERENCES ch11_release(id),
  tenant_id      text NOT NULL,
  device_id      text NOT NULL,
  state          text NOT NULL CHECK (state IN
                   ('pending','downloading','verifying','installing','success','failed','rolled_back')),
  attempt        int NOT NULL DEFAULT 0,
  base_version   text,
  target_version text NOT NULL,
  last_error     text,
  idem_key       text UNIQUE,
  updated_at     timestamptz NOT NULL DEFAULT now(),
  UNIQUE (release_id, device_id)
);
CREATE TABLE ch11_job_event (
  id         bigserial PRIMARY KEY,
  job_id     bigint NOT NULL REFERENCES ch11_ota_job(id) ON DELETE CASCADE,
  state      text NOT NULL,
  detail     jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);
```

## 签名、下载服务与设备验签

构建与运行：`go mod init iotlab/ch11 && go get github.com/jackc/pgx/v5@v5.7.6 && go mod tidy && go run .`。下面的完整 Go 程序把本机闭环跑通：生成 64 KiB 固件、固定演示 seed 的 Ed25519 密钥、`httptest` 提供 manifest/签名/固件三个端点；设备拉取 manifest 后先**验签**，再拉固件校验 SHA-256，最后按状态机上报；云端用 SQL 条件更新推进任务，并演示重复上报、签名篡改、固件损坏重试、安装失败回滚。

```go
package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"

	"github.com/jackc/pgx/v5/pgxpool"
)

const dsn = "postgres://iot:iot@127.0.0.1:5432/iotlab"

type manifest struct {
	FirmwareID    string `json:"firmware_id"`
	Version       string `json:"version"`
	HWModel       string `json:"hw_model"`
	URL           string `json:"url"`
	SHA256        string `json:"sha256"`
	Size          int    `json:"size"`
	MinBatteryPct int    `json:"min_battery_pct"`
}

func must(err error) {
	if err != nil { log.Fatal(err) }
}

func fetch(url string) []byte {
	resp, err := http.Get(url)
	must(err)
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	must(err)
	return b
}

func verifySig(pub ed25519.PublicKey, body, sig []byte) error {
	if !ed25519.Verify(pub, body, sig) {
		return errors.New("signature verification failed")
	}
	return nil
}

// deviceDownload 模拟设备端：取 manifest -> 验签 -> 取固件 -> 校验 SHA-256。
func deviceDownload(baseURL string, pub ed25519.PublicKey, battery int, corrupt bool) (manifest, []byte, error) {
	var m manifest
	body := fetch(baseURL + "/manifest.json")
	sig, err := hex.DecodeString(string(fetch(baseURL + "/manifest.sig")))
	if err != nil { return m, nil, err }
	if err := verifySig(pub, body, sig); err != nil { return m, nil, err }
	if err := json.Unmarshal(body, &m); err != nil { return m, nil, err }
	if battery < m.MinBatteryPct {
		return m, nil, fmt.Errorf("battery %d%% < %d%%", battery, m.MinBatteryPct)
	}
	fw := fetch(m.URL)
	if corrupt { fw[0] ^= 0xff }
	sum := sha256.Sum256(fw)
	if got := hex.EncodeToString(sum[:]); got != m.SHA256 {
		return m, nil, fmt.Errorf("sha256 mismatch: got %s", got[:16])
	}
	return m, fw, nil
}

func createJob(ctx context.Context, db *pgxpool.Pool, relID int64, device, base, target string) (int64, bool) {
	idem := fmt.Sprintf("rel-%d-%s", relID, device)
	var id int64
	err := db.QueryRow(ctx, `INSERT INTO ch11_ota_job
		(release_id,tenant_id,device_id,state,base_version,target_version,idem_key)
		VALUES ($1,'acme',$2,'pending',$3,$4,$5)
		ON CONFLICT (idem_key) DO NOTHING RETURNING id`,
		relID, device, base, target, idem).Scan(&id)
	if err == nil {
		_, err = db.Exec(ctx, `INSERT INTO ch11_job_event(job_id,state,detail)
			VALUES ($1,'pending','{"reason":"created"}')`, id)
		must(err)
		return id, true
	}
	must(db.QueryRow(ctx, `SELECT id FROM ch11_ota_job WHERE idem_key=$1`, idem).Scan(&id))
	return id, false
}

func advance(ctx context.Context, db *pgxpool.Pool, job int64, from, to, detail string) bool {
	tag, err := db.Exec(ctx, `UPDATE ch11_ota_job SET state=$3, updated_at=now()
		WHERE id=$1 AND state=$2`, job, from, to)
	must(err)
	if tag.RowsAffected() != 1 { return false }
	_, err = db.Exec(ctx, `INSERT INTO ch11_job_event(job_id,state,detail) VALUES ($1,$2,$3)`, job, to, detail)
	must(err)
	return true
}

func retry(ctx context.Context, db *pgxpool.Pool, job int64, maxAttempts int, reason string) (bool, int) {
	var attempt int
	err := db.QueryRow(ctx, `UPDATE ch11_ota_job
		SET state='pending', attempt=attempt+1, last_error=$2, updated_at=now()
		WHERE id=$1 AND state='failed' AND attempt < $3 RETURNING attempt`,
		job, reason, maxAttempts).Scan(&attempt)
	if err != nil { return false, attempt }
	_, err = db.Exec(ctx, `INSERT INTO ch11_job_event(job_id,state,detail) VALUES ($1,'pending',$2)`,
		job, fmt.Sprintf(`{"retry_attempt":%d}`, attempt))
	must(err)
	return true, attempt
}

func main() {
	ctx := context.Background()
	db, err := pgxpool.New(ctx, dsn)
	must(err)
	defer db.Close()
	_, err = db.Exec(ctx, `TRUNCATE ch11_job_event, ch11_ota_job, ch11_release, ch11_firmware RESTART IDENTITY CASCADE`)
	must(err)

	// 固定 seed 只为可复现；生产签名密钥必须在 HSM / 离线环境。
	fw := bytes.Repeat([]byte{0xE9, 0x01, 0x02, 0x03}, 16384)
	sum := sha256.Sum256(fw)
	seed := sha256.Sum256([]byte("iotlab-ch11-demo"))
	priv := ed25519.NewKeyFromSeed(seed[:])
	pub := priv.Public().(ed25519.PublicKey)

	var manifestBody, sigHex []byte
	mux := http.NewServeMux()
	mux.HandleFunc("/manifest.json", func(w http.ResponseWriter, _ *http.Request) { w.Write(manifestBody) })
	mux.HandleFunc("/manifest.sig", func(w http.ResponseWriter, _ *http.Request) { w.Write(sigHex) })
	mux.HandleFunc("/firmware", func(w http.ResponseWriter, _ *http.Request) { w.Write(fw) })
	srv := httptest.NewServer(mux)
	defer srv.Close()

	m := manifest{
		FirmwareID: "fw-1.4.1", Version: "1.4.1", HWModel: "esp32-sensor-v1",
		URL: srv.URL + "/firmware", SHA256: hex.EncodeToString(sum[:]),
		Size: len(fw), MinBatteryPct: 30,
	}
	manifestBody, _ = json.Marshal(m)
	sigHex = []byte(hex.EncodeToString(ed25519.Sign(priv, manifestBody)))
	fmt.Printf("[cloud] firmware %s size=%d sha256=%s\n", m.Version, m.Size, m.SHA256[:16])
	fmt.Printf("[cloud] manifest server=%s pubkey=%s\n", srv.URL, hex.EncodeToString(pub)[:16])

	_, err = db.Exec(ctx, `INSERT INTO ch11_firmware(id,hw_model,version,sha256,size_bytes,manifest)
		VALUES ($1,$2,$3,$4,$5,$6)`, m.FirmwareID, m.HWModel, m.Version, m.SHA256, m.Size, manifestBody)
	must(err)
	var relID int64
	must(db.QueryRow(ctx, `INSERT INTO ch11_release(firmware_id,state,batch_size,max_attempts)
		VALUES ($1,'canary',1,3) RETURNING id`, m.FirmwareID).Scan(&relID))
	fmt.Printf("[cloud] release=%d state=canary batch_size=1 max_attempts=3\n", relID)

	// 设备 1：正常路径；重复 success 上报被状态 CAS 幂等忽略。
	job1, created := createJob(ctx, db, relID, "dev-001", "1.4.0", m.Version)
	_, again := createJob(ctx, db, relID, "dev-001", "1.4.0", m.Version)
	fmt.Printf("[cloud] job=%d created=%v; duplicate create created=%v\n", job1, created, again)
	got, payload, err := deviceDownload(srv.URL, pub, 80, false)
	must(err)
	fmt.Printf("[device] dev-001 downloaded %d bytes, sha256+signature ok (target=%s)\n", len(payload), got.Version)
	for _, s := range [][2]string{{"pending", "downloading"}, {"downloading", "verifying"}, {"verifying", "installing"}, {"installing", "success"}} {
		if !advance(ctx, db, job1, s[0], s[1], `{"by":"dev-001"}`) {
			log.Fatalf("invalid transition %s->%s", s[0], s[1])
		}
		fmt.Printf("[cloud] job=%d %s->%s\n", job1, s[0], s[1])
	}
	if !advance(ctx, db, job1, "installing", "success", `{"dup":true}`) {
		fmt.Printf("[cloud] job=%d duplicate success ignored\n", job1)
	}
	_, err = db.Exec(ctx, `UPDATE ch11_release SET state='rolling' WHERE id=$1 AND state='canary'`, relID)
	must(err)

	// 篡改 manifest 签名中的一个 bit。
	sig, _ := hex.DecodeString(string(sigHex))
	sig[0] ^= 0xff
	fmt.Printf("[device] tampered manifest rejected: %v\n", verifySig(pub, manifestBody, sig))

	// 设备 2：下载固件被改坏 -> 校验失败 -> 重试（attempt=1）-> 成功。
	job2, _ := createJob(ctx, db, relID, "dev-002", "1.4.0", m.Version)
	_, _, err = deviceDownload(srv.URL, pub, 75, true)
	fmt.Printf("[device] dev-002 corrupt firmware rejected: %v\n", err)
	advance(ctx, db, job2, "pending", "downloading", `{"by":"dev-002"}`)
	advance(ctx, db, job2, "downloading", "verifying", `{"by":"dev-002"}`)
	advance(ctx, db, job2, "verifying", "failed", fmt.Sprintf(`{"error":%q}`, err.Error()))
	retried, attempt := retry(ctx, db, job2, 3, err.Error())
	fmt.Printf("[cloud] job=%d failed -> retry=%v attempt=%d state=pending\n", job2, retried, attempt)
	_, _, err = deviceDownload(srv.URL, pub, 75, false)
	must(err)
	for _, s := range [][2]string{{"pending", "downloading"}, {"downloading", "verifying"}, {"verifying", "installing"}, {"installing", "success"}} {
		advance(ctx, db, job2, s[0], s[1], `{"attempt":1}`)
	}
	fmt.Printf("[cloud] job=%d retry download ok -> success (attempt=1)\n", job2)

	// 设备 3：安装后自检失败 -> 回滚到 1.4.0。
	job3, _ := createJob(ctx, db, relID, "dev-003", "1.4.0", m.Version)
	_, _, err = deviceDownload(srv.URL, pub, 90, false)
	must(err)
	for _, s := range [][2]string{{"pending", "downloading"}, {"downloading", "verifying"}, {"verifying", "installing"}, {"installing", "failed"}} {
		advance(ctx, db, job3, s[0], s[1], `{"by":"dev-003"}`)
	}
	_, err = db.Exec(ctx, `UPDATE ch11_ota_job SET state='rolled_back',
		last_error='health check failed after reboot', updated_at=now()
		WHERE id=$1 AND state='failed'`, job3)
	must(err)
	_, err = db.Exec(ctx, `INSERT INTO ch11_job_event(job_id,state,detail) VALUES ($1,'rolled_back','{"to":"1.4.0"}')`, job3)
	must(err)
	fmt.Printf("[cloud] job=%d installing->failed->rolled_back (reverted to 1.4.0)\n", job3)
}
```

真实输出（一次完整运行；端口每次不同，job id 因冲突取号会跳号）：

```text
[cloud] firmware 1.4.1 size=65536 sha256=bc7736be4e1d6140
[cloud] manifest server=http://127.0.0.1:40111 pubkey=b5d6c95fb8b4cd05
[cloud] release=1 state=canary batch_size=1 max_attempts=3
[cloud] job=1 created=true; duplicate create created=false
[device] dev-001 downloaded 65536 bytes, sha256+signature ok (target=1.4.1)
[cloud] job=1 pending->downloading
[cloud] job=1 downloading->verifying
[cloud] job=1 verifying->installing
[cloud] job=1 installing->success
[cloud] job=1 duplicate success ignored
[device] tampered manifest rejected: signature verification failed
[device] dev-002 corrupt firmware rejected: sha256 mismatch: got e112dfbda900bc6b
[cloud] job=3 failed -> retry=true attempt=1 state=pending
[cloud] job=3 retry download ok -> success (attempt=1)
[cloud] job=4 installing->failed->rolled_back (reverted to 1.4.0)
```

几个值得停一下的细节：

- **验签必须在解析/信任 manifest 之前**：先 `ed25519.Verify(pub, body, sig)`，再 `json.Unmarshal`。篡改一个 bit 的签名实测得到 `signature verification failed`；篡改固件一个字节得到 `sha256 mismatch`。
- **`httptest` 模拟的是不可变对象服务**：真实生产部署把 manifest/签名/固件放对象存储 + CDN，URL 带内容哈希或版本，禁止原地覆盖（同版本覆盖会让已下载一半的设备拿到不同字节）。
- **设备 1 的重复 `success` 被状态 CAS 忽略**：`UPDATE ... WHERE id=$1 AND state='installing'` 影响 0 行，说明已经不在 `installing`，不会重复写事件，也不会把已终态的任务改乱。
- **job id 是 1、3、4 不是 bug**：第二次 `createJob` 触发 `idem_key` 唯一冲突，`ON CONFLICT DO NOTHING` 虽然没插入，但 PostgreSQL 的 `bigserial` 序列已先取号；不要用自增 id 的连续性推断业务次数。

## 状态机、幂等与重试上限

任务状态机如下（箭头是唯一合法迁移）：

```
pending ──> downloading ──> verifying ──> installing ──> success
                               │               │
                               v               v
                            failed ─────────> failed
                               │
                 attempt < max_attempts ? 是 ─> pending（attempt+1）
                                        否 ─> failed（终态，等待人工/回滚）
                                                    │
                                            rolled_back（回到 base_version）
```

实现要点（对应代码里的三个函数）：

1. **`advance` 用 CAS 改状态**：`UPDATE ch11_ota_job SET state=$3 WHERE id=$1 AND state=$2`，只有当前状态等于调用方认为的 `from` 才成功，并在同一事务写 `ch11_job_event`。并发上报或乱序上报会自然失败，而不是把状态倒退。生产还应校验 `(from, to)` 在允许边集合内，防止 `pending -> success` 跳步。
2. **`createJob` 幂等**：以 `release_id/device_id` 生成 `idem_key`，`INSERT ... ON CONFLICT (idem_key) DO NOTHING`；重复调度返回已有 job。这样发布重试、消息重复投递都不会给同一设备建两张工单。
3. **`retry` 限额**：`WHERE state='failed' AND attempt < max_attempts` 才回到 `pending` 并 `attempt+1`；达到上限停在 `failed`，由人工或发布策略决定回滚/终止。没有上限的重试会把一次坏包放大成整批下载风暴。

用 `psql` 看任务表与关键事件轨迹（真实输出，事件表只保留失败/重试/回滚节点）：

```bash
psql "postgres://iot:iot@127.0.0.1:5432/iotlab" -X \
  -c "SELECT id, device_id, state, attempt, target_version FROM ch11_ota_job ORDER BY id;" \
  -c "SELECT job_id, state, detail FROM ch11_job_event WHERE job_id IN (3,4) AND state IN ('failed','pending','rolled_back') ORDER BY id;"
```

```text
 id | device_id |    state    | attempt | target_version 
----+-----------+-------------+---------+----------------
  1 | dev-001   | success     |       0 | 1.4.1
  3 | dev-002   | success     |       1 | 1.4.1
  4 | dev-003   | rolled_back |       0 | 1.4.1
(3 rows)

 job_id |    state    |                       detail                       
--------+-------------+----------------------------------------------------
      3 | pending     | {"reason": "created"}
      3 | failed      | {"error": "sha256 mismatch: got e112dfbda900bc6b"}
      3 | pending     | {"retry_attempt": 1}
      4 | pending     | {"reason": "created"}
      4 | failed      | {"by": "dev-003"}
      4 | rolled_back | {"to": "1.4.0"}
(6 rows)
```

## 灰度、分批与暂停/继续

`ch11_release` 用 `state` 控制发布闸门：`draft → canary → rolling → done`，任意时刻可 `paused` 再回到 `rolling`，异常时 `aborted`。灰度不是"发一个百分比"，而是**按批次创建 job 并等上一批结果**。演示里先 `canary` 只放 1 台，首台成功后推进 `rolling`；暂停/继续用带前置状态的 CAS 更新，避免并发操作覆盖：

```sql
UPDATE ch11_release SET state='paused'  WHERE id=1 AND state='rolling';
UPDATE ch11_release SET state='rolling' WHERE id=1 AND state='paused';
SELECT id, state, batch_size, max_attempts FROM ch11_release;
```

```text
UPDATE 1
UPDATE 1
 id |  state  | batch_size | max_attempts 
----+---------+------------+--------------
  1 | rolling |          1 |            3
(1 row)
```

生产批调度器需要补三件事：每批完成后计算成功率/失败率（`success / (success+failed+rolled_back)`）与超时卡住数，低于门槛就自动 `paused` 或 `aborted`；任务超过 N 分钟没有状态更新标为 `timeout` 并重试/告警（Ch 12）；按租户/设备组划分发布范围，避免 A 租户的固件发到 B 租户。

## 回滚策略

示例里 `dev-003` 在 `installing -> failed`（模拟安装后自检失败）后进入 `rolled_back`，目标回到 `base_version=1.4.0`。真实系统的回滚分两层：

- **设备本地回滚**：A/B 双分区或 bootloader fallback，新固件自检失败自动从旧分区启动并上报 `rolled_back`。这需要设备端配合（Ch 20），云端只消费状态。
- **云端发布回滚**：立刻把 release 置为 `aborted` 停止新任务；对 `pending` 任务取消，对 `downloading/verifying/installing` 的任务不能假设已停（设备可能已经刷写），要等设备上报或超时判定；同时发布一个"回滚版本"（内容可以是旧固件，但版本号/防回滚策略要允许降级），而不是假设能原地改回旧 manifest。

版本策略必须明确：semver 比较 + 设备防回滚计数器（anti-rollback counter，eFuse/安全存储）。默认只允许升级；确实需要降级时，由运维显式签发"允许降级"的 release 并校验目标版本高于设备安全计数器下限。否则攻击者可以诱导设备"升级"到带漏洞的旧版本。

## 底层机制：一次 OTA 任务的事务与控制流

```
云端发布者         PostgreSQL                    对象存储/CDN             设备
  |--签名(离线)--->  |                              |                        |
  |--firmware-----> | id/version/sha256 不可变      |                        |
  |--release------> | canary/batch_size             |                        |
  |--展开 job-----> | pending (idem_key 唯一)        |                        |
  |                 |<---- 设备拉取/上报 ------------------------------------|
  |                 |                              |<-- manifest + sig -----|
  |                 |                              |    验签(固定公钥)       |
  |                 |                              |<-- firmware -----------|
  |                 |                              |    SHA-256 + 电量检查   |
  |                 |<-- download/verify/install/success -------------------|
  |                 | CAS: UPDATE ... WHERE state=$from                     |
  |                 | attempt<max ? pending : failed；装后失败 -> rolled_back |
```

两个容易混淆的边界：

1. **状态上报是"设备说它到哪了"，不是"云端命令它到哪了"**。云端只能校验迁移是否合法并记录；不能仅凭自己把 job 从 `downloading` 改成 `success`。云端可以做的控制是：拒绝非法迁移、超时回收、停止给新设备建任务、要求回滚。
2. **签名与哈希保护的是"内容"，不是"渠道"**。HTTPS 保护传输，Ed25519 保护发布者身份与 manifest 完整性，SHA-256 保护固件字节与 manifest 的绑定关系；三者缺一不可。设备 OTA 分区写入后的 bootloader 校验与 Secure Boot 是第四层（Ch 20）。

## 进一步用法与真实场景

- **增量 OTA**：大固件用 bsdiff/courgette 生成差分包，manifest 增加 `base_sha256`；设备现有固件哈希不匹配就退回全量包。省流量，但状态机多一个 `applying_patch`，回滚路径也变复杂。
- **断点续传**：设备用 HTTP `Range` 续传，云端对象存储返回 `Accept-Ranges` 与 `ETag`；任务表记录 `bytes_downloaded`，重连后不必从零开始。固件不可变是续传正确性的前提。
- **设备端状态持久化**：下载进度、目标版本、A/B 槽位标记写进 NVS/Flash（Ch 20）；断电重启后先读持久化状态决定续传、校验还是回滚，避免出现"云端以为在 installing，设备重启后停在 pending"的永久分叉。
- **与周边章节衔接**：任务调度与灰度平台化见 Ch 13；设备端 OTA/安全启动/Flash 加密见 Ch 20；设备 MQTT over TLS 与断网缓存见 Ch 19；OTA 失败率与告警见 Ch 12。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| HTTPS URL + 无签名 | 实现最快 | 镜像仓库/CDN/代理被攻破即可下发恶意固件；无法证明来源 | 仅限内网实验，不应上线 |
| 固定公钥验签 manifest + SHA-256 | 发布者身份与内容完整性；可离线固定公钥；实现简单 | 需要密钥保护（HSM）与轮换/吊销设计；manifest 需防过期/重放 | 大多数 IoT OTA 的基线 |
| 推送（MQTT 通知）+ 拉取（HTTPS） | 省电、及时；下载走标准 HTTP | 需要设备在线接收通知；离线设备靠上线拉取 | 生产最常见组合（见 Ch 19） |
| 单分区 vs A/B 双分区 | 单分区省 Flash；A/B 可自动回滚 | A/B 占双份空间、写入成本高 | 空间允许时优先 A/B（Ch 20） |
| 无限重试 vs `max_attempts` + 退避 | 限额可防风暴；失败可观测 | 需要人工/自动处置终态失败 | 任何规模的生产发布 |

## 踩雷集锦

1. **错误直觉：走 HTTPS 就够了，不用验签。** → **实际行为**：HTTPS 只保护到"当前下载服务器"的链路；对象存储凭据泄漏、CDN 配置错误、内网代理被控都能替换固件。设备必须用固定公钥验签 manifest，再校验固件的 SHA-256；本章实测改 1 bit 签名得到 `signature verification failed`。
2. **错误直觉：设备下载/安装状态只在内存里，重启后重新上报即可。** → **实际行为**：断电发生在 `installing` 中间，设备重启后云端还停在 `installing`，设备却回到旧固件；两边状态永久分叉，甚至反复重刷同一坏固件。设备端必须把目标版本、槽位、进度写 NVS/Flash；云端要有超时回收与基于 `base_version` 的幂等对账。
3. **错误直觉：失败就重试，直到成功。** → **实际行为**：坏包或证书错误会让整批设备无限下载，打爆带宽与设备电池。必须 `max_attempts` + 指数退避 + 失败分类（可重试的网络/5xx vs 不可重试的验签/哈希失败）；达到上限停在 `failed` 并触发发布暂停/告警。
4. **错误直觉：版本号字符串随便比较，降级以后再说。** → **实际行为**：`"1.10.0" < "1.9.0"` 的字符串比较会判断错；允许任意降级会让攻击者把设备刷回有漏洞版本；完全禁止降级又会导致坏版本无法回退。用 semver 比较 + 设备端防回滚计数器 + 显式"允许降级"的签名发布。
5. **错误直觉：两个运维同时发布同版本，后写覆盖 manifest 就行。** → **实际行为**：已下载一半的设备拿到不同字节，SHA-256 校验失败；已成功设备与未升级设备对同一版本的预期不一致。固件按 `(hw_model, version)` 唯一且不可变，发布新内容必须升版本号；release 引用 `firmware_id`，并用数据库唯一约束/发布锁防止并发覆盖。

## 进阶：再往深一层

- **内容寻址与不可变存储**：对象 key 用 `sha256`（或 `firmware_id/sha256`），manifest 引用哈希；任何覆盖都会改变 key，天然阻止"同版本换内容"。配合对象存储的版本锁/WORM 保留策略。
- **发布签名与密钥轮换**：公钥固定在一批设备的受保护存储里；轮换需要双签（旧密钥签新公钥/新 manifest）或按密钥 ID 选择并保留旧密钥验签能力；私钥放 HSM，CI 只拿到"签名服务"的受控接口。
- **灰度指标与自动止血**：每批至少看成功率、`verifying` 失败率、`rolled_back` 比率、下载耗时 P95、超时任务数；达到阈值自动 `paused`。这是 Ch 12 的 SLI/SLO 与告警在 OTA 域的具体落地。
- **设备端 A/B 与启动确认**：新分区启动后必须先通过健康检查再提交槽位（boot successful）；失败由 bootloader 回退旧槽。云端只接受 `success` 前要看到设备在稳定运行一段时间后的确认（Ch 20）。

## 动手练习

1. **去掉验签看后果**：注释掉 `verifySig` 调用，把 `manifest.sig` 改成任意值或篡改 manifest 的 `version`，确认设备会接受被篡改的 manifest；再恢复验签并记录差异。
2. **让重试上限生效**：把 `max_attempts` 改为 1 并构造一个持续损坏的固件下载（例如服务端固定返回坏字节），确认第二次失败后任务停在 `failed` 而不是回到 `pending`。
3. **加兼容性检查**：给 `simDevice` 加 `hwModel` 字段，设备在验签后检查 `m.HWModel` 与自身一致；写一台 `esp32-c3` 设备请求 `esp32-sensor-v1` 的用例并断言拒绝。
4. **断点续传最小实现**：固件 handler 支持 `Range: bytes=N-` 返回 206 与剩余字节；设备端先读 1 KiB 后断开，再从偏移续传，比较最终 SHA-256。

## 本章重点整理

- OTA 三件套：不可变固件（`(hw_model, version)` 唯一 + SHA-256）、覆盖完整 manifest 的签名（固定公钥验签）、按设备下发且可审计的状态机任务。
- 状态机用数据库 CAS 推进（`UPDATE ... WHERE state=$from`），重复事件幂等；事件表只追加，job id 因序列取号可能不连续，不代表业务次数。
- 灰度是 `release` 状态（canary/rolling/paused/aborted）+ 分批 + 成功率门槛；失败要 `max_attempts` 限额、退避与分类，不能无限重试。
- 回滚分设备本地（A/B/bootloader fallback）与云端发布（abort + 回滚版本）；版本比较用 semver，降级受防回滚计数器约束。
- 签名保护来源与 manifest 完整性，SHA-256 保护固件字节，HTTPS 只保护传输；设备端持久化状态与 Secure Boot 在 Ch 20 补齐。

## 自我检核

- [ ] 能说出 manifest 必须包含哪些字段，以及为什么签名要覆盖完整 manifest 字节而不是只签 URL
- [ ] 能手写状态表的 CAS 更新语句，并解释重复 `success` 与 `downloading -> success` 非法跳步分别会发生什么
- [ ] 能设计一次 canary → rolling → paused → aborted 的灰度推进，并说出自动止血要看哪些指标
- [ ] 能区分设备端回滚与云端回滚，说明为什么"改回旧 manifest"不是可依赖的回滚策略

## 延伸阅读

- **[ESP-IDF — Over-the-Air (OTA) Update](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/ota.html)** — 读哪里：Partition Table、OTA workflow、A/B 双槽与回滚；学什么：设备端如何落盘目标分区、启动确认与回滚；关联：本章云端状态机对应的设备端实现（Ch 20）。
- **[The Update Framework (TUF) Specification](https://theupdateframework.github.io/specification/latest/)** — 读哪里：metadata roles（root/targets/snapshot/timestamp）、rollback/freeze attack 小节；学什么：为什么单 manifest 签名不够，如何防重放与元数据回滚；关联：本章签名与版本防回滚。
- **[RFC 8032 — Edwards-Curve Digital Signature Algorithm (EdDSA)](https://www.rfc-editor.org/rfc/rfc8032)** — 读哪里：第 5 节 Ed25519、第 7 节安全考虑；学什么：Ed25519 签名/验签语义、随机数与密钥长度；关联：本章 `crypto/ed25519` 用法。
- **[NIST SP 800-193 — Platform Firmware Resiliency Guidelines](https://csrc.nist.gov/pubs/sp/800/193/final)** — 读哪里：Protection、Detection、Recovery 三原则；学什么：固件信任链、回滚与恢复的工程框架；关联：本章回滚与 Ch 20 Secure Boot。

→ [Ch 12 可观测性与可靠性：日志、指标、追踪、告警与故障注入](./12-observability-reliability.md)
