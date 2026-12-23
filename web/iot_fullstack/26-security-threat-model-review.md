# Ch 26 — 安全与架构评审：威胁建模、故障树与评审清单

> **目标**：在写代码前画清信任边界与数据流，用 STRIDE 逐边找威胁、用故障树（FTA）把“租户越权”拆到可修的最小根因，并用一份可执行的检查脚本把威胁模型变成评审闸门；评审时能要证据，而不是凭感觉说“应该安全”。

> **环境**：Ubuntu 26.04 x86_64，Python 3.14.4（仅标准库）、GNU grep；PostgreSQL 18.7 用于租户隔离语义对照。本章脚本、JSON 模型与 grep 输出均为 2026-12-23 本机实测。设备拆机、UART/JTAG、Flash 读取、Secure Boot、云 IAM 与真实渗透测试需要硬件或授权环境，标 `guided`。

## 为什么需要这个？

IoT 系统的攻击面比普通 Web 应用多一层：设备在客户现场、固件在闪存里、证书可能被提取、MQTT Broker 暴露在公网、OTA 走 CDN、运维面板能改设备影子。只要任何一个边界少校验一次，攻击者就能从“一台被拆开的冷柜传感器”走到“另一个租户的全量温度曲线”。

更麻烦的是，安全缺陷通常不在正常路径上。只测“登录成功、发一条遥测、面板能看”的测试永远发现不了：请求不带 `tenant_id` 会不会返回全量设备？MQTT 客户端订阅 `telemetry/+/+` 会不会收到别的租户？OTA manifest 被替换后设备会不会照刷？证书吊销后旧连接还能不能继续用？

所以架构评审不能只问“用没用 TLS”，而要回答三个可验证的问题：

1. **谁在一哪条边上证明身份？**（设备、用户、服务、运维各用什么凭据）
2. **谁在哪一层做授权与租户隔离？**（Broker ACL、API、DB、WebSocket、导出任务）
3. **出事时影响面多大、怎么发现、怎么止损？**（吊销、回滚、审计、告警）

威胁建模（Threat Modeling）和故障树（Fault Tree Analysis）就是把这些问题变成结构化产物的方法。前者从系统出发找“可能怎么被打”，后者从故障结果出发倒推“哪些条件组合会导致它”。评审清单则把这些结论固化成每次 PR/发布前都要过的闸门。

## 先建立直觉

把系统想成一条流水线：设备、Broker、平台 API、数据库、运维面板。安全不是“门口保安”一个人，而是在每道门上都问三句话：**你是谁、你能碰什么、你做的事有没有记录**。

```
                    +--------------------------+
                    |  设备 / 网关 (现场)       |
                    |  固件、私钥、本地缓存      |
                    +----+----------------+----+
         E7 物理/调试口  |                | E1 MQTT/TLS
     (UART/JTAG/Flash)  |                v
                   +-----+-----+     +------------------+
                   |  攻击者    |     |  MQTT Broker     |
                   +-----------+     |  认证 + Topic ACL |
                                     +----+--------+----+
                          E2 订阅         |        | E4 下行命令
                                          v        v
+------------------+   E5 HTTP/JWT   +------------------+
| 租户 A / 租户 B   |---------------->|  平台 API / 接入  |
| 面板、运维、CI    |                 |  租户上下文、校验  |
+--------+---------+                 +----+--------+----+
         | E8 部署/日志                     | E3 SQL  | E6 OTA 签名
         v                                  v        v
   +-----------+                    +-------------+  +--------------+
   | 运维/CI    |                    | PostgreSQL  |  | 固件存储/CDN  |
   | 密钥/日志  |                    | 影子/遥测    |  | manifest+sig |
   +-----------+                    +-------------+  +--------------+
```

> 如果对设备身份、mTLS、JWT 或影子模型还不熟，先回看 [Ch 05](./05-auth-oauth-jwt-mtls.md)、[Ch 10](./10-device-management-shadow.md) 和 [Ch 11](./11-ota-cloud-side.md)。

三条最重要的直觉：

- **认证 ≠ 授权**：设备连上 Broker 只说明“它是某台已注册设备”，不代表它能订阅任意 topic；用户登录只说明“他是某租户用户”，不代表他能读别的租户。
- **信任边界越多，越不能靠单点校验**：前端隐藏按钮、API 查一次、MQTT 配一次，任何一层漏了都可能越权；高风险操作要在数据源头（DB 查询/RLS、Broker ACL）再兜一层。
- **威胁模型是活文档**：架构加了 WebSocket 广播、导出任务、设备迁移租户，就要更新数据流和威胁表，否则文档只是“上次评审的纪念品”。

## IoT 安全全景：八个面

| 面 | 典型风险 | 主要控制 | 关联 |
|---|---|---|---|
| 设备 | 拆机读取 Flash、伪造设备、旁路传感器 | 安全启动、Flash 加密、Secure Element/TPM、防篡改外壳 | Ch 20 |
| 固件 | 硬编码口令/私钥、过时组件、调试后门 | 密钥外置、SBOM、版本扫描、关闭生产调试口 | Ch 17–20 |
| 配网 | 配网码被截获、默认口令、无主设备被认领 | 一次性配网 token、短有效期、绑定时校验 | Ch 10 |
| 通信 | 明文 MQTT、证书不校验、主题无 ACL | TLS 1.2+/mTLS、CA 校验、Broker ACL、限流 | Ch 05、09、19 |
| 云 | 过度权限、共享密钥、公网 DB、未隔离租户 | 最小权限角色、密钥托管、网络边界、RLS | Ch 06、10、13 |
| API | 缺少租户过滤、越权改影子、注入、批量导出泄露 | 服务端取 tenant、对象级授权、输入校验、审计 | Ch 04、05、10 |
| 运维 | 日志打 token、共享管理员账号、无审计 | 脱敏日志、个人账号+MFA、追加式审计、变更审批 | Ch 12、13 |
| 供应链 | 第三方库漏洞、CI 凭据泄露、镜像被替换 | 锁版本、依赖扫描、制品签名、CI 最小权限 | Ch 13、28 |

这八个面里，**云和 API 的越权通常最容易被利用**，因为它不需要接触硬件；**设备和供应链的风险最容易被低估**，因为“实验室里跑得好好的”。架构评审要同时看这两端。

## 威胁建模：STRIDE + 数据流图

STRIDE 是按“安全属性被破坏”分类的威胁清单：

| 字母 | 威胁 | 被破坏的属性 | IoT 场景 |
|---|---|---|---|
| S | Spoofing（伪造） | 认证 | 克隆设备证书、伪造遥测来源 |
| T | Tampering（篡改） | 完整性 | 改影子、改 OTA manifest、改固件 |
| R | Repudiation（抵赖） | 不可否认 | 运维改配置无审计、设备否认发过命令 |
| I | Information Disclosure（泄露） | 机密性 | 订阅他租户 topic、日志泄露 token、共享导出文件 |
| D | Denial of Service（拒绝服务） | 可用性 | 高频上报打满队列、连接风暴、超大 payload |
| E | Elevation of Privilege（提权） | 授权 | 设备订阅命令、普通用户调用管理员接口、跨租户访问 |

### 逐边标注

不要只列“系统有哪些威胁”，要沿着上图的每条边问 STRIDE，并写清攻击者起点与影响：

| 边 | 数据流 | 主要 STRIDE 威胁 | 场景 | 控制与证据 |
|---|---|---|---|---|
| E1 | 设备 → Broker | S、D、I | 设备被伪造、证书泄露后被冒用、重放、连接风暴 | 一机一密/mTLS、证书吊销、连接数与速率限制 |
| E2 | Broker → 接入服务 | I、T | 订阅到别家设备/租户；伪造 payload | 服务端订阅固定前缀、Broker ACL、payload 校验与来源绑定 |
| E3 | 接入服务 → DB | T、I | 写错租户、查询漏 `tenant_id`、SQL 注入 | 参数化查询、服务端租户上下文、RLS、非 owner 角色 |
| E4 | Broker → 设备 | S、T、E | 伪造命令、越权订阅命令主题 | 设备只能收自己 topic；命令带签名/序号/过期时间 |
| E5 | 租户/运维 → API | S、E、I | 越权读写影子、跨租户查询、JWT 泄露 | 验签+过期+aud/iss、对象级授权、`tenant_id` 从 token 取 |
| E6 | 云端 → 设备 | T、S | 替换 manifest/固件、降级到漏洞版本 | 离线签名 manifest、SHA-256、防回滚计数器、密钥轮换 |
| E7 | 物理/调试口 → 设备 | S、T、I | UART/JTAG 读 Flash 导致证书/私钥泄露、bootloader 进入命令行 | 关闭调试口、读保护、Flash 加密、Secure Boot、唯一密钥 |
| E8 | 运维/CI → 云 | S、E、I | CI 密钥泄露、共享管理员、日志含凭据 | 最小权限、短期凭据、环境隔离、日志脱敏、审计 |

> 这张表是评审的核心产出：每条威胁都要能对应到一个控制项和一条可验证证据（测试、配置、代码位置），否则就是“口头安全”。

## 攻击面清单：物理、调试口与更新

架构评审时，逐项确认下面这些“低成本高收益”的攻击点有没有被处理：

- **物理接触**：设备在客户现场，攻击者可拆机、断电、短接、替换传感器。防护是防篡改外壳、启动自检、传感器合理性校验、异常上报；不能只靠“客户不会拆”。
- **UART/JTAG/SWD**：生产固件必须关闭或熔断调试接口；bootloader 不能留可输入的 shell；串口日志不能打印密钥、token、完整配置。验证方式：`espefuse.py summary`（ESP32，`guided`，需要实板）与生产构建检查。
- **Flash 读取**：未加密的 SPI Flash 可以直接读出固件和 NVS 中的密钥。要求 Flash 加密 + 密钥不落明文；设备私钥优先放安全存储，至少要与固件镜像隔离。
- **默认口令/匿名接入**：`admin/admin`、`mosquitto` 匿名、默认 Wi-Fi 热点、未改的调试账号。生产配置必须默认关闭匿名并强制改密；评审时检查配置模板而不是只看某台机器。
- **不安全更新**：HTTP 下载、只校验 URL 不校验内容、无签名、无防回滚、无 A/B 回退。参考 Ch 11：manifest 签名 + 固件 SHA-256 + 版本单调 + 失败回滚。
- **网络暴露面**：Broker 1883 暴露公网、PostgreSQL 5432 对 `0.0.0.0`、管理面板无 IP 白名单。云安全组/防火墙与监听地址要一起查。
- **供应链**：固件和云服务依赖的第三方库是否锁定版本、是否有 SBOM、CI 是否能被 fork 的 PR 读取密钥。

## 故障树分析（FTA）：租户 A 看到租户 B 数据

STRIDE 是“从系统找攻击”，FTA 是“从事故倒推原因”。顶事件定为：**租户 A 的请求返回了租户 B 的数据**。把它拆成 OR/AND 门：

```
TOP: 租户 A 看到租户 B 数据
├─ OR G1 身份上下文错乱
│  ├─ JWT 缺 tenant claim，服务端回退读请求参数 tenant_id
│  ├─ 服务端缓存 key 未包含 tenant_id（A 的缓存命中 B 的响应）
│  └─ 设备迁移租户后旧 token/缓存未失效
├─ OR G2 数据访问缺过滤
│  ├─ API 查询忘记 WHERE tenant_id = $1
│  ├─ 查询用了 OR 条件导致优先级错误
│  └─ 导出/报表任务复用全局连接且未设租户上下文
├─ OR G3 基础设施层缺口
│  ├─ DB 连接用 owner/superuser，RLS 被绕过
│  ├─ MQTT ACL 允许 telemetry/+/+ 或 #
│  └─ WebSocket 广播房间只按 device_id、不按 tenant
└─ OR G4 数据模型不一致
   ├─ 遥测表冗余 tenant_id 与设备归属不一致（AND：写入时未校验设备归属）
   └─ 跨租户共享的设备组/固件包被错误引用
```

FTA 的价值在于**最小割集**：`{API 查询忘记过滤}` 单独就能导致顶事件；`{使用 owner 连接, RLS 被绕过}` 是另一个割集；`{MQTT ACL 用通配, 攻击者是租户 B 客户端}` 是第三个。每个割集都要对应一条负向测试：

- 不带 `tenant` 的 token 访问列表 → 401，不返回数据；
- 用租户 A 的 token 查租户 B 的 device_id → 404（不要 403 暴露存在性）；
- 租户 B 的 MQTT 客户端订阅 `telemetry/acme/#` → Broker 拒绝订阅；
- 用 owner 身份连库跑应用查询 → 评审直接判不合格（应用必须用非 owner 角色）。

## 安全评审清单

评审时不要问“你们注意安全了吗”，要问“给我看证据”。每条都要有代码位置、配置或测试输出：

| 类别 | 必问问题 | 可接受证据 | 常见不合格 |
|---|---|---|---|
| 认证 | token 是否验签、校验 `exp/iss/aud`？设备是否一机一密？ | 中间件代码 + 过期/错签名测试 | 只 base64 解码 JWT；所有设备共用密钥 |
| 授权 | 每个对象操作是否校验归属与角色？ | 路由到 handler 的授权点 + 越权测试 | 只在前端隐藏按钮 |
| 租户隔离 | `tenant_id` 来自哪里？DB 是否 RLS 兜底？ | 服务端取值代码 + RLS 策略 + 跨租户测试 | 从 query/body 取 `tenant_id` |
| 输入校验 | 大小、类型、范围、未知字段是否拒绝？ | schema/校验代码 + 非法输入测试 | 信任 `device_id` 自报 |
| 秘密管理 | 密钥/口令在哪？能否轮换和吊销？ | 环境/密钥管理配置 + 轮换演练 | 密钥进 Git、日志或镜像 |
| 依赖 | 版本是否锁定？漏洞如何响应？ | lockfile + 扫描报告 + 升级 SLA | `latest` 依赖、无 SBOM |
| 日志脱敏 | 是否记录 Authorization、token、密码？ | 日志样例 + grep 检查 | DEBUG 打印完整 header |
| 速率限制 | 认证、上报、命令、导出是否限流？ | 限流配置 + 压测结果 | 仅靠 Nginx 默认值 |
| 更新机制 | 固件/manifest 是否签名、防回滚、可回滚？ | 验签代码 + 篡改测试 + 回滚记录 | HTTPS 当签名、无版本约束 |
| 审计与响应 | 谁改了什么？能否追溯与吊销？ | 审计表/日志 + 事故演练记录 | 共享管理员账号、无审计 |

## 可运行：威胁建模打分与闸门脚本

下面的脚本读取一个 JSON 威胁模型：按 `likelihood × impact` 打分，标出未缓解的高危项，并检查必须存在的控制项。它不替代人的判断，但能作为评审/CI 的第一道闸门。

```python
#!/usr/bin/env python3
"""tm_check.py — STRIDE 威胁打分 + 控制项闸门（仅标准库）。"""
import json, sys

SEVERITY = [(15, "critical"), (10, "high"), (5, "medium"), (0, "low")]
REQUIRED = ["device_unique_credential", "broker_topic_acl", "ota_signature_verified",
            "tenant_filter_server_side", "secrets_not_in_repo", "logs_redact_tokens"]

def severity(score):
    for threshold, label in SEVERITY:
        if score >= threshold:
            return label
    return "low"

def main(path):
    with open(path, encoding="utf-8") as f:
        model = json.load(f)
    rows = []
    for t in model.get("threats", []):
        score = int(t["likelihood"]) * int(t["impact"])
        rows.append({"id": t["id"], "edge": t["edge"], "stride": t["stride"],
                     "risk": score, "severity": severity(score),
                     "fixed": bool(t.get("mitigation", "").strip()),
                     "scenario": t["scenario"]})
    rows.sort(key=lambda r: (-r["risk"], r["id"]))
    missing = [c for c in REQUIRED if not model.get("controls", {}).get(c, False)]
    open_high = [r for r in rows if not r["fixed"] and r["severity"] in ("critical", "high")]
    verdict = "PASS" if not missing and not open_high else "FAIL"

    print(f"{'ID':<5}{'EDGE':<6}{'STRIDE':<24}{'RISK':>5}  {'SEV':<9}{'FIXED':<6}SCENARIO")
    for r in rows:
        print(f"{r['id']:<5}{r['edge']:<6}{r['stride']:<24}{r['risk']:>5}  "
              f"{r['severity']:<9}{'yes' if r['fixed'] else 'NO':<6}{r['scenario']}")
    print(f"\nthreats={len(rows)}  open_high_or_critical={len(open_high)}  missing_controls={len(missing)}")
    if missing:
        print("missing controls: " + ", ".join(missing))
    if open_high:
        print("unmitigated high/critical: " + ", ".join(r["id"] for r in open_high))
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
```

准备一个冷库平台的威胁模型（节选，每行一条威胁）：

```json
{
  "system": "cold-chain telemetry platform (multi-tenant)",
  "controls": {
    "device_unique_credential": true, "broker_topic_acl": false,
    "ota_signature_verified": true, "tenant_filter_server_side": true,
    "secrets_not_in_repo": false, "logs_redact_tokens": true
  },
  "threats": [
    {"id": "T1", "edge": "E1", "stride": "Spoofing", "scenario": "克隆设备证书并伪造遥测", "likelihood": 3, "impact": 4, "mitigation": "一机一密 + 证书吊销"},
    {"id": "T2", "edge": "E4", "stride": "Elevation of Privilege", "scenario": "设备订阅其他租户命令主题", "likelihood": 4, "impact": 5, "mitigation": ""},
    {"id": "T3", "edge": "E6", "stride": "Tampering", "scenario": "OTA manifest 与固件被替换", "likelihood": 2, "impact": 5, "mitigation": "Ed25519 验签 + SHA-256"},
    {"id": "T4", "edge": "E5", "stride": "Information Disclosure", "scenario": "API 未按 tenant_id 过滤返回 B 租户数据", "likelihood": 3, "impact": 5, "mitigation": "服务端强制 tenant_id + RLS"},
    {"id": "T5", "edge": "E8", "stride": "Repudiation", "scenario": "运维改影子无审计记录", "likelihood": 3, "impact": 3, "mitigation": "追加式审计日志"},
    {"id": "T6", "edge": "E1", "stride": "Denial of Service", "scenario": "单设备高频上报打满入库队列", "likelihood": 4, "impact": 3, "mitigation": ""}
  ]
}
```

运行脚本（本机实测输出）：

```bash
python3 tm_check.py threats.json; echo "exit=$?"
```

```text
ID   EDGE  STRIDE                   RISK  SEV      FIXED SCENARIO
T2   E4    Elevation of Privilege     20  critical NO    设备订阅其他租户命令主题
T4   E5    Information Disclosure     15  critical yes   API 未按 tenant_id 过滤返回 B 租户数据
T1   E1    Spoofing                   12  high     yes   克隆设备证书并伪造遥测
T6   E1    Denial of Service          12  high     NO    单设备高频上报打满入库队列
T3   E6    Tampering                  10  high     yes   OTA manifest 与固件被替换
T5   E8    Repudiation                 9  medium   yes   运维改影子无审计记录

threats=6  open_high_or_critical=2  missing_controls=2
missing controls: broker_topic_acl, secrets_not_in_repo
unmitigated high/critical: T2, T6
VERDICT: FAIL
exit=1
```

读法：T2（越权订阅主题，20 分）和 T6（高频上报，12 分）没有缓解措施，且缺 Broker ACL、秘密不落库两个控制项，所以闸门返回非零。做法是复制一份 `threats_fixed.json`，把 `controls` 里 `broker_topic_acl`、`secrets_not_in_repo` 改为 `true`，并给 T2、T6 填上 `mitigation`。改完后再跑：

```bash
python3 tm_check.py threats_fixed.json; echo "exit=$?"
```

```text
ID   EDGE  STRIDE                   RISK  SEV      FIXED SCENARIO
T2   E4    Elevation of Privilege     20  critical yes   设备订阅其他租户命令主题
T4   E5    Information Disclosure     15  critical yes   API 未按 tenant_id 过滤返回 B 租户数据
T1   E1    Spoofing                   12  high     yes   克隆设备证书并伪造遥测
T6   E1    Denial of Service          12  high     yes   单设备高频上报打满入库队列
T3   E6    Tampering                  10  high     yes   OTA manifest 与固件被替换
T5   E8    Repudiation                 9  medium   yes   运维改影子无审计记录

threats=6  open_high_or_critical=0  missing_controls=0
VERDICT: PASS
exit=0
```

注意：脚本只能检查你写进模型的东西。如果模型里根本没有“租户越权”这条威胁，它会安静地 PASS；所以评审要先保证威胁清单覆盖了全部数据流边和八类攻击面。

## 隐私与合规要点

安全防的是“被攻破”，隐私与合规还要回答“即便有权限，收集和保存这些数据是否必要”：

- **数据最小化**：只收业务需要的字段。冷链监控通常不需要人员姓名、身份证、精确家庭住址；能上报设备位置就不要上报司机位置。
- **设备位置**：GPS 坐标属于高敏感信息，明确用途、精度、上报频率与访问角色；面板默认只显示到仓库/城市粒度，导出需审批与审计。
- **保留期限**：遥测、审计、原始固件、日志的保留期不同；合同写 180 天就真的在 180 天后删除或降采样，不能“配了 7 天”或其他租户不一致（见练习 C）。
- **目的限制与二次使用**：为计费收集的数据，未经同意不能直接拿去训练模型或做画像；聚合/匿名化后再分析。
- **删除与导出**：租户退租、设备解绑、用户注销时，要能定位到关联的遥测、影子、审计与备份；删除策略需写进架构文档。
- **跨境与委托处理**：使用外部云、CDN、日志平台时，明确数据落在哪、谁能访问、合同与审计是否覆盖。具体法律义务以法务意见为准，本节只给工程检查点。

## OWASP IoT Top 10 对照

| OWASP IoT Top 10 (2018) | 在 IoT 平台的落点 | 本课对应 |
|---|---|---|
| I1 Weak, Guessable, or Hardcoded Passwords | 默认口令、硬编码 Wi-Fi/设备密钥 | Ch 05、10、20 |
| I2 Insecure Network Services | 公网 1883/5432、未关闭调试服务 | Ch 09、13 |
| I3 Insecure Ecosystem Interfaces | API/Web/Cloud/Mobile 接口缺租户校验 | Ch 04、05、10 |
| I4 Lack of Secure Update Mechanism | 无签名、无防回滚、无 A/B 回退 | Ch 11、20 |
| I5 Use of Insecure or Outdated Components | 未锁版本、无 SBOM、旧 TLS | Ch 13、28 |
| I6 Insufficient Privacy Protection | 过度采集位置、保留期过长、无删除 | 本章隐私节 |
| I7 Insecure Data Transfer and Storage | 明文 MQTT、DB 未加密、日志含 token | Ch 05、09、12 |
| I8 Lack of Device Management | 无法吊销、无资产清单、无审计 | Ch 10、11 |
| I9 Lack of Secure Defaults | 默认匿名、默认口令、默认全开端口 | Ch 00、09、13 |
| I10 Poor Physical Security | 可读 Flash、调试口开放、无防拆 | Ch 20（`guided`） |

## 底层机制：为什么租户隔离会在四层同时失效

请求从浏览器/设备到数据库，会经过四层“租户上下文”的传递。每一层都可能独立出错：

```
token.tenant_id ──(1 认证层)──> request context ──(2 应用查询)──> SQL 参数
       │                              │                          │
       │ 未验签/claim 缺失            │ 从 body 覆盖              │ 忘记 WHERE tenant_id
       v                              v                          v
   伪造 JWT 越权                 混淆代理请求                返回全租户数据
                                         │
                                         v
                               (3 DB 层) RLS 是否生效？
                               owner/superuser 会绕过；连接池未 SET LOCAL 则失败关闭
                                         │
                                         v
                               (4 异步/广播层) MQTT ACL、WebSocket 房间、导出文件路径
```

1. **认证层**：`tenant_id` 必须来自已验签的 token/设备证书，不能从 query/body 覆盖。JWT 要校验 `alg`（只允许预期算法）、`exp`、`iss`、`aud`；设备用独立凭据，不能拿用户 token 当设备凭据。
2. **应用层**：所有对象查询带 `tenant_id` 条件，且对象级授权（设备归属、角色）在 handler 里显式判断。跨租户访问返回 404，避免枚举。
3. **数据库层**：应用连接用非 owner 角色，开启 RLS 并在事务内 `set_config('app.tenant_id', $1, true)`。RLS 是兜底，不是替代应用查询；如果连接角色是 owner/superuser，RLS 直接失效（Ch 10 实测）。
4. **异步/广播层**：MQTT ACL 要按 `tenant/device` 精确到主题，不能用 `telemetry/+/+` 或 `#`；WebSocket 房间、导出任务、缓存 key 都要包含 `tenant_id`。这是最容易被漏掉的一层。

**混淆代理（confused deputy）**是 IoT 里最常见的越权形态：后端服务本身有权限，但替调用者执行时没有把调用者的租户上下文带进去。例如设备上报 `device_id=dev-101`，服务端查了设备存在就写入，却没校验“该设备是否属于当前认证主体”。修复方式不是加一个 if，而是让所有写路径都经过同一个 `authorizeDevice(principal, deviceID)` 函数，并有负向测试覆盖。

## 进一步用法：把威胁模型接进发布流程

- **Threat model as code**：把 `threats.json` 和 `tm_check.py` 放进仓库，PR 修改认证/ACL/OTA/多租户代码时运行；新增未缓解的高危项直接阻断。
- **日志脱敏检查**：对日志样例跑 grep 作为 CI 步骤。样例 `sample.log`（含 Authorization 与 URL token）：

```text
2026-12-23T10:00:01Z INFO req=1 path=/api/v1/devices status=200
2026-12-23T10:00:02Z DEBUG req=2 headers="Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.demo.sig" status=200
2026-12-23T10:00:03Z WARN req=3 path=/login?token=abc123&user=alice status=401
```

本机实测：

```bash
grep -cE 'Bearer [A-Za-z0-9._-]+|token=[A-Za-z0-9]+' sample.log
```

```text
2
```

  计数大于 0 就有泄露风险。真实项目里抓的是日志框架输出/测试快照，而不是手工写的样本；但检查模式可以复用。
- **密钥与依赖治理**：密钥放密钥管理服务/环境注入，仓库只保留 `.env.example`；依赖锁定版本并定期跑漏洞扫描；固件发布密钥离线保管或放 HSM，CI 只有签名接口权限。
- **评审记录**：每次架构变更写清“新增了哪条边、威胁表加了哪几行、验证命令是什么”，让下一次评审能对比，而不是从零开始。

## 对比与取舍

| 方法 | 优点 | 缺点 | 适用时机 |
|---|---|---|---|
| STRIDE 数据流图 | 系统化覆盖六类威胁，团队易理解 | 偏定性，可能漏掉业务逻辑缺陷 | 架构设计/大改前 |
| 攻击树（Attack Tree） | 从攻击者目标出发，路径清晰 | 枚举成本高，易偏向已知攻击 | 高风险资产（OTA 签名、租户隔离） |
| 故障树（FTA） | 从事故倒推根因与最小割集 | 需要已知顶事件，难发现未知风险 | 事故复盘、关键不变量验证 |
| 评审清单 | 快、可重复、适合 PR 闸门 | 容易变成打勾形式主义 | 每次发布/PR |
| 渗透测试 | 发现真实可利用漏洞 | 有窗口期、成本高、不能替代设计评审 | 上线前/重大变更后 |

工具选择上，JSON + 脚本适合放进 Git 和 CI；图形化工具（如 OWASP Threat Dragon、Microsoft Threat Modeling Tool）适合工作坊和跨团队沟通。两者不冲突：图用来讨论，JSON 用来做闸门。

## 踩雷集锦

1. **错误直觉：安全是前端的事，按钮藏起来就安全了。** → 实际行为：攻击者直接调 API、连 MQTT Broker 或连 DB，前端完全不参与。每个入口都要独立认证与授权，前端隐藏只是体验优化。
2. **错误直觉：日志越详细越好，方便排障。** → 实际行为：`Authorization: Bearer ...`、URL 里的 `?token=`、请求体密码会进入日志、APM、错误上报甚至第三方 SaaS；拿到日志的人可重放会话。日志只记录必要元数据，身份用不可逆 ID。
3. **错误直觉：所有设备烧同一份密钥，出厂快、维护简单。** → 实际行为：拆一台就能伪造全部设备；某台设备丢失无法单独吊销；OTA/命令无法追溯到真实设备。必须一机一密或一机一证书，并有吊销/轮换流程。
4. **错误直觉：Broker 认证通过就能随便订阅。** → 实际行为：认证只证明“你是谁”，不限制“你能收哪些 topic”。没有 ACL 时，租户 B 的设备订阅 `telemetry/+/+` 或 `#` 就能看到所有租户数据。ACL 要按租户/设备前缀精确授权，并写负向测试。
5. **错误直觉：OTA 用 HTTPS 下载就够了。** → 实际行为：HTTPS 只保护传输，不证明固件来源；内部 CDN 配错、对象存储被写、设备 CA 信任链过宽都能替换固件。必须对 manifest 签名、校验固件哈希、防降级，并有回滚（Ch 11/20）。
6. **错误直觉：认证测试只要测“正确密码能登录”。** → 实际行为：安全缺陷集中在异常路径——过期 token、错签名、缺 `tenant`、跨租户 ID、重放、超大 body、非法 topic。没有负向测试就等于没测安全。

## 进阶：再往深一层

- **量化风险与残余风险台账**：给每条威胁记 likelihood/impact、已做控制、剩余风险 Owner 与复评日期。高分项必须有缓解计划，而不是只写“接受风险”。
- **密钥生命周期**：设备证书轮换与吊销（短有效期 + OCSP/CRL 或在线校验）、OTA 双签/密钥轮换、服务间短期凭据；把“怎么吊销”写进 runbook 并演练。
- **供应链与构建完整性**：CI 最小权限、受保护分支、制品签名、SBOM、依赖漏洞 SLA；固件构建可复现，发布包带 commit/工具链版本。
- **安全评审与事故演练**：定期用故障树做桌面推演（tabletop）：假设 B 租户数据出现在 A 面板，谁在几分钟内发现、怎么止血、怎么通知、怎么补测试。
- **威胁模型版本化**：模型与代码同仓同 PR 更新；重大架构变更（加 WebSocket、加导出、加设备转租）触发复审。

## 动手练习

1. **补全威胁表**：给本章 DFD 的 8 条边各写至少 1 条 STRIDE 威胁，填进 `threats.json`，用 `tm_check.py` 跑到 PASS，并至少保留 2 条真实未缓解项来验证 FAIL 分支。
2. **写一条租户越权负向测试**：用租户 A 的有效 token 访问租户 B 的 device_id，断言返回 404 且响应体不含 B 的数据；再把查询里的 `tenant_id` 条件删掉，确认测试失败。
3. **画自己的 FTA**：选“OTA 把带漏洞的固件推到生产”，拆出至少 3 个 OR 分支和 1 个 AND 条件，写出对应的检测/阻断控制。
4. **做一次日志脱敏审计**：在测试环境抓 100 行日志，用本章 grep 模式扫描，列出命中项并改成结构化字段（`user_id`、`token_id` 而非原值）。

## 本章重点整理

- IoT 安全要先画信任边界与数据流，再沿边做 STRIDE；每条威胁必须对应控制与可验证证据。
- 租户隔离不是一处判断，而是 token → API → DB RLS → MQTT/WS/导出四层同时成立；跨租户统一返回 404。
- 故障树从事故倒推最小割集，每个割集都要有负向测试；STRIDE 找风险，FTA 验证不变量。
- 物理攻击、调试口、Flash 读取、默认口令和不安全更新属于 IoT 特有攻击面，不能只靠云 WAF 解决。
- 把威胁模型写成 JSON 并接入 CI，用脚本做第一道闸门；人类评审负责模型是否覆盖完整、控制是否真的有效。

## 自我检核

- [ ] 能画出一条从设备到数据库的数据流，并在每条边上说出至少一个 STRIDE 威胁
- [ ] 能解释为什么“前端隐藏按钮”“MQTT 认证通过”“HTTPS 下载 OTA”都不构成授权或完整性保证
- [ ] 能写出“租户 A 看到租户 B 数据”的 FTA，并给出至少两个最小割集与对应测试
- [ ] 能说出 RLS 在什么角色下失效，以及应用层为什么仍必须带 `tenant_id`
- [ ] 能用 `tm_check.py` 把一个威胁模型从 FAIL 调到 PASS，并指出脚本覆盖不到的盲区
- [ ] 能列出至少 5 项安全评审必问证据，而不是只问“有没有做”

## 延伸阅读

- **[OWASP Internet of Things Project](https://owasp.org/www-project-internet-of-things/)**
  - **读哪里**：IoT Top 10 列表与每项的攻击面说明；
  - **学什么**：弱凭据、不安全网络服务、更新机制与物理安全的风险分类；
  - **关联**：本章 OWASP 对照表与八类攻击面。
- **[Microsoft — Threat Modeling Tool: Threat Categories (STRIDE)](https://learn.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats)**
  - **读哪里**：STRIDE 六类威胁的定义与示例；
  - **学什么**：如何把威胁映射到数据流图的边与信任边界；
  - **关联**：本章 STRIDE 表与逐边标注方法。
- **[NIST SP 800-213 — IoT Device Cybersecurity Guidance for the Federal Government](https://csrc.nist.gov/pubs/sp/800/213/final)**
  - **读哪里**：Device Cybersecurity Requirements 与 Non-Technical Supporting Capabilities；
  - **学什么**：设备身份、配置、更新、日志与生命周期管理的基线要求；
  - **关联**：本章攻击面清单与设备/固件控制项。
- **[NIST SP 800-193 — Platform Firmware Resiliency Guidelines](https://csrc.nist.gov/pubs/sp/800/193/final)**
  - **读哪里**：Protection、Detection、Recovery 三原则与信任链；
  - **学什么**：Secure Boot、固件完整性与回滚的工程框架；
  - **关联**：本章 Flash/调试口/OTA 攻击面与 Ch 20。
- **[Understanding the Mirai Botnet](https://www.usenix.org/conference/usenixsecurity17/technical-sessions/presentation/antonakakis)** — Antonakakis et al., USENIX Security 2017
  - **读哪里**：Abstract、攻击生命周期与弱口令扫描部分；
  - **学什么**：默认口令与暴露服务如何被大规模武器化，以及为什么设备管理/更新是底线；
  - **关联**：本章“默认口令”“网络暴露面”与 Ch 09/13。
- **《Threat Modeling: Designing for Security》** — Adam Shostack（Wiley, 2014）
  - **读哪几章**：第 1–3 章（威胁建模基础）与 STRIDE 相关章节；
  - **学什么**：如何组织建模工作坊、画数据流图、把威胁转成可执行控制；
  - **关联**：本章方法论与评审流程。

→ [练习 C：ADR + 架构评审报告](./practice-c-architecture-review-adr.md)
