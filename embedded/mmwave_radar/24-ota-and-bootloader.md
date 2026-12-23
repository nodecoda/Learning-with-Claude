# Ch 24 — OTA 与 Bootloader

> **目标**：理解车载 ECU 的启动链（Bootloader → App）、A/B 分区与元数据模型、镜像完整性（CRC/SHA-256/签名）、防降级、升级状态机与断电保护/回滚；能运行 `24_ota_state.py` 观察正常升级、坏签名、降级、下载/提交/试启动各阶段断电与连续启动失败后的回滚。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，脚本只用标准库：`hashlib`、`hmac`、`json`、`os`、`zlib`）。脚本在临时目录里模拟 flash 分区与元数据文件，用 `os.fsync + os.replace` 模拟原子落盘与断电注入；不依赖真实 flash/SoC。真实刷写与安全启动标为 `guided`。

## 为什么需要这个？

毫米波雷达 ECU 的固件包含雷达信号链参数、校准表、CAN/UDS 协议栈与功能安全监控。量产后发现 bug、法规更新或性能优化，不可能把车开回工厂拆机刷写；OTA（Over-The-Air）或售后诊断刷写是常态。刷写过程有三个硬约束：

1. **不能变砖**：车辆熄火、蓄电池亏电、CAN 掉线、看门狗复位可能发生在写 flash 的任何时刻。掉电后 ECU 必须还能启动到一个可用镜像。
2. **不能刷错**：坏镜像、传输位翻转、签名不匹配、旧版本回滚攻击都可能让 ECU 跑在错误或恶意的固件上。
3. **不能无记录**：刷到一半断电，重启后要能继续或回滚；连续启动失败要自动退回旧版本，而不是在 A/B 之间来回撞。

Bootloader 是 ECU 上电后最先运行的可信代码（或由 ROM 信任根验证后运行）；它决定从哪个分区启动、是否接受新镜像、失败几次回滚。OTA 客户端在应用里下载镜像并经 UDS `0x34/0x36/0x37` 写入非活动分区，Bootloader 再负责试启动与确认。

## 先建立直觉

把 flash 想成两个并排的“停车位”和一个只能由 Bootloader 改写的“停车场守则”：

```text
┌──────────────────────────────────────────────────────────────┐
│ Bootloader（只读/受保护，开机先跑）                            │
│   1) 读元数据（原子提交）                                      │
│   2) 有 pending？ -> 校验目标槽 -> boot_attempts++ -> 试启动   │
│   3) 无 pending？ -> 启动 active 槽                            │
│   4) 试启动失败次数到上限 / 完整性失败 -> 回滚到旧 active       │
├──────────────────────────────────────────────────────────────┤
│ Slot A: [version 1.0.0][image bytes][sha256][crc32]             │  ← 当前 active
├──────────────────────────────────────────────────────────────┤
│ Slot B: [version 1.1.0][image bytes][sha256][crc32]             │  ← staging / pending
├──────────────────────────────────────────────────────────────┤
│ 元数据 meta.json（active / slots / pending / boot_attempts）    │
└──────────────────────────────────────────────────────────────┘
```

一次成功升级的状态流：

```text
IDLE ──下载(0x34/0x36/0x37)──► VERIFYING ──签名/哈希/防降级通过──► PENDING(已原子提交)
                                                                        │ 重启
                                                                        ▼
                                                              TRIAL_BOOT(试启动)
                                                    ┌───────────────────┴───────────────────┐
                                          App 自检 OK / 确认          App 自检失败 / 启动超时
                                                    ▼                                       ▼
                                                CONFIRMED(切 active)             attempts+1;
                                                                                 到上限→ROLLBACK 到旧槽
```

关键点：**在 trial boot 成功并确认之前，`active` 一直指向旧槽**。新槽即使已经完整写入、签名也通过，也只是 `pending`；只有新应用真正启动并确认健康，Bootloader 才切换 `active`。这样“新镜像能通过签名但运行就崩”的情况仍能回滚。

## 启动链与角色划分

典型雷达 ECU 的启动链：

```text
上电/复位
  → 芯片 ROM（信任根，验签/验哈希 Bootloader，视安全启动方案）
  → Bootloader（初始化时钟/flash/看门狗，读元数据，选择槽位）
  → 校验并跳转到 App（设置向量表/栈，必要时做地址重映射）
  → App 启动：外设/雷达初始化 → 自检/BIST → 发送“启动成功/确认升级” → 正常运行
```

| 角色 | 负责 | 不负责 |
|---|---|---|
| Bootloader | 读元数据、选择槽位、校验镜像、试启动计数、回滚、擦写/校验入口 | 雷达信号处理、整车通信业务、APP 业务版本策略 |
| App | 下载/验签请求发起、启动自检、向 Bootloader 确认新镜像、上报状态 | 改写 Bootloader 自身（通常不可写） |
| 外部 Tester/OTA Server | 提供镜像、签名、版本信息；驱动 UDS 下载 | 决定 ECU 是否认可该镜像（密钥/策略在车端） |

工程上 Bootloader 与 App 的边界要写清楚：谁擦除、谁校验、谁写 `pending` 标记、谁清 `boot_attempts`、谁触发复位。最容易出的 bug 是“两边都以为对方会确认/回滚”，结果计数没人清或没人读。

## 底层机制：它是怎么运作的？

### A/B 分区、元数据与原子提交

#### 为什么用 A/B 而不是单分区

- **单分区**：擦除 App 后如果掉电或镜像校验失败，ECU 里就没有可启动的 App，需要售后刷写器救砖。Bootloader 自身也可能依赖 App 装配检查。
- **A/B 分区**：始终保留一个可启动的旧槽。新镜像写入非活动槽；确认前旧槽仍是 active；确认后才切换。代价是 flash 容量翻倍、还需要版本/元数据管理。
- **恢复分区**：介于两者之间（一个 App + 一个最小恢复镜像），成本低但恢复功能有限，更新体验不如 A/B。

本脚本用文件模拟 flash 槽：

- `slot_A.bin`：初始为 `b"RADAR-APP " + version + 40 字节` 的演示镜像；
- `slot_B.bin`：首次升级写入；
- `slot_X.tmp`：下载中的临时文件（真实 flash 中对应擦除后的写入区/暂存区）；
- `meta.json`：保存 `active`、每槽的 `version/size/crc32/sha256`、`pending`、`boot_attempts/max_boot_attempts`。

#### 原子提交：先写内容，再切指针

脚本的 `download()` 顺序是：

```text
1. 验签 / 解析版本与镜像（失败直接返回，不擦不写）
2. 防降级：新版本必须 > 当前 active 版本
3. 0x34 requestDownload：检查大小 <= 槽容量
4. 0x31 eraseRoutine：模拟擦除非活动槽
5. 0x36 transferData：分块写 .tmp（每块 flush）
6. 0x37 requestTransferExit：fsync
7. os.replace(tmp → slot_X.bin) + fsync 目录
8. 回读校验：字节一致、CRC32、SHA-256，0x31 checkMemory
9. 原子提交 meta.json：写入 slot 元数据 + pending + boot_attempts=0
   （写 meta.json.tmp → fsync → rename → fsync 目录）
```

这就是“**先写内容，再切指针**”的提交协议：`meta.json` 里 `pending` 是唯一提交标记。断电发生在第 9 步之前，重启后 `pending=None`，旧 `active` 照常启动；断电发生在第 9 步之后，内容已 fsync、元数据也已持久化，重启后 Bootloader 能继续试启动。文件系统的 `rename` 在 POSIX 上是原子的，但**原子性只覆盖元数据切换这一步**，所以前面的 `fsync` 与写入顺序仍然必须正确。

脚本的 `_persist()` 用 `meta.json.tmp` + `fsync` + `os.replace` + 目录 `fsync` 模拟这个小事务；真实 flash 文件系统/裸 flash 的掉电行为不同（需要日志结构文件系统、双备份元数据页或硬件原子写支持），思路是一样的。

#### trial boot 计数要落在哪里

`boot_attempts` 必须在**跳转到新应用之前**就写入持久存储并落盘；否则新应用启动中复位，计数永远停在 0，Bootloader 会无限重试。脚本在 `boot()` 里先 `meta["boot_attempts"] += 1; _persist(meta)`，再校验镜像与模拟启动。每次试启动消耗一次；达到 `max_boot_attempts=3` 后，下一次进入 Bootloader 就清 `pending`、清掉坏槽元数据并回滚。

### 完整性与真实性：CRC、哈希、签名

三个东西目标不同，不能互相替代：

| 机制 | 能防什么 | 不能防什么 | 在 demo 里的位置 |
|---|---|---|---|
| CRC32 | 传输/存储的随机位翻转（检错） | 恶意篡改（无密钥，可重算） | `0x31 checkMemory`、启动前核对元数据 |
| SHA-256 | 内容摘要匹配；发现镜像与元数据不一致 | 攻击者改镜像后同时改哈希（若哈希无保护） | 元数据记录 + 启动前完整性校验 |
| 签名 / 认证标签 | 来源真实性与完整性；攻击者没有密钥无法伪造 | 密钥泄漏、实现漏洞、回滚（需版本/计数器） | 本 demo 用 HMAC-SHA256 玩具级 |

脚本用 HMAC-SHA256 演示“**镜像 + 版本字符串一起被认证**”：

```python
body = version.encode("ascii") + b"\x00" + image
tag = hmac.new(key, body, hashlib.sha256).digest()
```

`verify_package()` 在擦写 flash 之前比较 `hmac.compare_digest(tag, expect)`，不匹配直接抛 `OtaError("signature verification failed")`，因此坏签名不会擦除 B 槽（实测场景 2）。版本字符串被一起认证，攻击者不能把旧镜像的 tag 配到新版本号上。

**必须明确这是玩具级设计**：HMAC 是对称密钥，验证方与签名方共享同一密钥；如果 ECU 里存着签名密钥，攻击者从 ECU 提取密钥后就能伪造镜像。量产安全启动通常用非对称签名（ECDSA/Ed25519/RSA）或厂商 HSM 方案：

- 私钥留在 HSM/离线签名服务器，车端只放公钥或公钥哈希；
- 公钥/哈希锚定在 ROM/OTP/eFuse 等不可改写的信任根；
- Root of Trust 先验 Bootloader，再逐级验 App 与标定数据（**安全启动链**）；
- 回滚保护依赖单调计数器（version counter / anti-rollback counter）存在 OTP/受保护 NVM，不能只放在可擦写的 `meta.json` 里；
- 密钥轮换、吊销与签名格式版本也要有策略。

“安全启动（Secure Boot）”和“镜像签名校验”不是同一层：前者是上电链式验证并拒绝未签名代码；后者是 OTA 包进入系统前的准入。两者都要，且要和调试口锁定、JTAG/SWD 保护、HSM 配置一起考虑（Ch 28 会从功能安全与信息安全角度再展开）。

### UDS 下载服务与 OTA 状态机

真实刷写通常走 UDS 的下载服务（认证/会话/安全访问之后）：

| 服务 | 作用 | 脚本里的对应 |
|---|---|---|
| `0x34` RequestDownload | 告诉 ECU：数据格式、目标地址/长度、最大块大小等；ECU 回 `maxNumberOfBlockLength` | `trace` 记录 `0x34 requestDownload size=62 max_chunk=32`（仅演示语义，未实现完整字节格式） |
| `0x36` TransferData | 带块序号传数据块；ECU 可回 `0x78` pending 表示写入中 | 每 32 字节一块，写临时文件并 `flush` |
| `0x37` RequestTransferExit | 结束传输，ECU 对整包做最终校验并落元数据 | fsync 后进入回读校验与 `pending` 提交 |
| `0x31` RoutineControl | 启动擦除、校验、写保护/刷写后处理等例程 | `eraseRoutine` 与 `checkMemory` 事件 |
| `0x10 0x02` / `0x27` / `0x11` | 编程会话、安全解锁、复位进 Bootloader/新应用 | 未在 `24_ota_state.py` 里重跑 UDS 层，Ch 23 的 server 可作为前置 |

脚本把注意力放在状态机与持久化顺序，所以 `0x34/0x36/0x37` 只是 `trace` 字符串，不是完整的 UDS 服务编码；真实项目里还要处理：编程会话前置条件（车速=0、电源稳定、无 DTC 阻塞）、块序号回绕、`0x78` 超时、`0x36` 重传/重复块、数据格式标识、地址与长度格式、以及刷写结束后 `0x11` 复位与重启时间。

## 跑脚本：九个场景实测

脚本在 `embedded/mmwave_radar/code/24_ota_state.py`：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/24_ota_state.py
```

**实测输出**（2026-12-23，本机 `.scratch/radar-env`，Python 3.14.4）：

```text
== 1) 正常 OTA：A(1.0.0) -> B(1.1.0)，trial boot 成功后切 active ==
init   : active=A(1.0.0) B=empty pending=None
download: {'target': 'B', 'version': '1.1.0', 'size': 62, 'crc32': 3281245981, 'sha256': '53e3a23b0c6f2219'}
trace  : verify signature ok -> 0x34 requestDownload size=62 max_chunk=32 -> 0x31 eraseRoutine slot=B -> 0x36 transferData chunk1(32B) -> 0x36 transferData chunk2(30B) -> 0x37 requestTransferExit -> 0x31 checkMemory crc32=0xC393D71D -> commit pending slot=B version=1.1.0
pre-boot: active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=0/3
boot   : {'result': 'confirmed', 'active': 'B', 'version': '1.1.0'}
final  : active=B(1.1.0) A=1.0.0 pending=None

== 2) 坏签名：Verify 失败，不擦写 B ==
rejected: signature verification failed
trace  : ['verify signature: FAILED (no erase, no write)']
status : active=A(1.0.0) B=empty pending=None
boot   : {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}

== 3) 版本降级：1.0.0 与 0.9.0 均被拒绝 ==
1.0.0: rejected: anti-downgrade: 1.0.0 <= active 1.0.0
0.9.0: rejected: anti-downgrade: 0.9.0 <= active 1.0.0
status : active=A(1.0.0) B=empty pending=None

== 4) 下载一半断电：临时文件残留，旧 A 正常启动 ==
power loss: mid_download
trace  : verify signature ok -> 0x34 requestDownload size=86 max_chunk=32 -> 0x31 eraseRoutine slot=B -> 0x36 transferData chunk1(32B)
after reset: tmp_exists=True tmp_bytes=32
status : active=A(1.0.0) B=empty pending=None
boot   : {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}

== 5) 写完未提交 pending 就断电：新文件在但无 pending 标记 ==
power loss: after_verify_before_commit
trace  : verify signature ok -> 0x34 requestDownload size=86 max_chunk=32 -> 0x31 eraseRoutine slot=B -> 0x36 transferData chunk1(32B) -> 0x36 transferData chunk2(32B) -> 0x36 transferData chunk3(22B) -> 0x37 requestTransferExit -> 0x31 checkMemory crc32=0xC5200CC6
slot_B_file_exists=True meta_pending=None
boot   : {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
status : active=A(1.0.0) B=empty pending=None

== 6) 提交 pending 后断电：重启后 bootloader 继续 trial ==
power loss: after_pending_commit
after reset: active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=0/3
boot   : {'result': 'confirmed', 'active': 'B', 'version': '1.1.0'}
final  : active=B(1.1.0) A=1.0.0 pending=None

== 7) trial boot 中途复位：boot_attempts 已持久化 ==
power loss: during_trial_boot
after reset: active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=1/3
boot   : {'result': 'confirmed', 'active': 'B', 'version': '1.1.0'}
final  : active=B(1.1.0) A=1.0.0 pending=None

== 8) 新镜像连续启动失败 3 次：回滚到 A ==
pre-boot: active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=0/3
boot1  : {'result': 'trial_failed', 'slot': 'B', 'version': '1.1.0', 'attempt': 1, 'max': 3} | active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=1/3
boot2  : {'result': 'trial_failed', 'slot': 'B', 'version': '1.1.0', 'attempt': 2, 'max': 3} | active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=2/3
boot3  : {'result': 'trial_failed', 'slot': 'B', 'version': '1.1.0', 'attempt': 3, 'max': 3} | active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=3/3
boot4  : {'result': 'rollback', 'active': 'A', 'reason': 'trial attempts exhausted (3/3)'} | active=A(1.0.0) B=empty pending=None
boot   : {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
final  : active=A(1.0.0) B=empty pending=None

== 9) staged 镜像位翻转：完整性校验失败，回滚 ==
injected: flip 1 bit in slot_B.bin
boot   : {'result': 'rollback', 'active': 'A', 'reason': 'staged image integrity mismatch'}
final  : active=A(1.0.0) B=empty pending=None
```

逐场景对照：

| 场景 | 断电/故障点 | 重启后状态 | 结果与机制 |
|---|---|---|---|
| 1 正常 | 无 | `pending=B` → boot 成功 | trial 确认后才把 `active` 从 A 切到 B；A 仍保留作旧版本 |
| 2 坏签名 | Verify 阶段 | A active、B 空 | 验签在任何擦写之前失败，B 没被写；`trace` 只有 verify failed |
| 3 降级 | 防降级检查 | 1.0.0 与 0.9.0 均被拒 | 新版本必须严格大于 active；回滚靠 Bootloader 切槽，不靠重下旧包 |
| 4 下载中断电 | 写第 1 块后 | `.tmp` 残留 32B；无 pending | 旧 A 照常启动；残留 tmp 不参与启动，后续下载会覆盖/清理 |
| 5 写完未提交 | 校验通过、commit 前 | 新文件已在 B，但 `pending=None` | 元数据提交标记没落盘，Bootloader 不认 B，仍启动 A |
| 6 提交后断电 | `pending` 已持久化、重启前 | `pending=B, attempts=0/3` | 重启后 Bootloader 看到 pending，试启动 B 成功并确认 |
| 7 试启动中复位 | `attempts=1` 已落盘、跳转前 | `attempts=1/3` 仍在 | 计数在跳转前持久化，不会因为复位丢计数；再次启动成功确认 |
| 8 连续启动失败 | App 健康检查失败 3 次 | 第 4 次启动进入 rollback | 最多试 3 次；达到上限清 pending、清坏槽元数据，回到 A |
| 9 暂存镜像位翻转 | 重启前翻转 B 第 10 字节 | 启动时 SHA/CRC 不符 | 完整性校验失败立即回滚到 A，B 元数据清空 |

## 对比与取舍

| 方案/机制 | 优点 | 代价/限制 | 适用场景 |
|---|---|---|---|
| 单分区更新 | flash 省一半，结构简单 | 刷写中断可能无可用 App，需要救砖 | 成本极敏感、有恢复模式的简单 ECU |
| A/B 分区 | 掉电可回滚，切换快，支持后台下载 | flash 翻倍，需元数据与版本管理 | 车载雷达/域控、法规要求高可用 |
| 恢复分区 | 成本低于 A/B | 恢复模式功能有限、更新窗口长 | 中等资源 ECU |
| 仅 CRC32 | 快、实现简单，能抓随机位翻转 | 不抗恶意篡改 | 片内传输/校验、配合签名使用 |
| SHA-256 哈希 | 内容摘要，配合受保护元数据可防替换 | 若元数据可写，攻击者可同时改哈希 | 完整性校验、A/B 槽一致性 |
| 非对称签名 + 安全启动 | 来源可信、不可伪造（密钥在 HSM/离线） | 验签耗时、密钥/时钟/吊销管理复杂 | 量产 ECU、法规与网络安全要求 |
| HMAC 玩具（本章） | 代码短，能演示“先验证再写入”的顺序 | 对称密钥在验证端，可被提取伪造 | 教学与单元测试，不可量产 |
| 整包 vs 差分包 | 差分包省流量/时间 | 差分生成、基线版本匹配、失败回退更复杂 | 大镜像、蜂窝 OTA 带宽受限场景 |

## 踩雷集锦

- **错误直觉：先把当前 App 擦掉，再慢慢写新镜像；反正写完就启动。**
  正确认识：擦除当前唯一可启动镜像后，任何断电/复位都可能变砖。必须写非活动槽（A/B）或至少保留可恢复镜像；脚本的 `eraseRoutine` 只碰 inactive 槽，且写 `pending` 前旧 `active` 始终可启动。
- **错误直觉：签名校验放在 App 启动后、或者激活之后再验。**
  正确认识：恶意/损坏镜像在验签前不该有任何执行机会，也不该被commit 为 pending；应在写入/提交前验证 OTA 包签名（脚本顺序：verify → erase → transfer → commit）。同时上电要走安全启动验签，不能只靠 OTA 客户端自律；签名没过就绝不切换 active。
- **错误直觉：有 A/B 分区就自动能回滚，不用数启动次数。**
  正确认识：若新镜像通过哈希但一启动就崩，`pending` 永远不清、`active` 永远不切；必须把 `boot_attempts` 在跳转前落盘，达到上限由 Bootloader 清 pending 并回滚。脚本场景 7/8 分别验证“计数不丢”和“到上限回滚”。
- **错误直觉：下载完了就把 `meta.json` 里 `pending` 写上，文件系统会保证顺序。**
  正确认识：文件内容与元数据是两个持久化对象；先写 `meta` 再写镜像、或没有 `fsync` 就 rename，掉电后可能出现“pending 指向半截镜像”。顺序必须是内容先落盘并校验、元数据后原子提交；场景 4/5/6 分别覆盖三种断电窗口。
- **错误直觉：升级时先把当前版本删掉或允许刷回同版本/旧版本，反正签名有效。**
  正确认识：同版本/旧版本重刷会重新打开已修复漏洞，必须有防降级策略（版本比较 + 单调计数器/OTP）；同时升级中要管理好看门狗与电源：flash 擦写耗时可能超过常规喂狗窗口，Bootloader/OTA 状态机要有受控的喂狗策略，不能一边写 flash 一边让 WDT 复位，也不能关掉所有保护。脚本只演示了版本比较与断电恢复，WDT/电源跌落（brownout）需要台架与硬件验证（`guided`）。

## 进阶：再往深一层

- **安全启动链与信任根**：芯片 ROM 验 Bootloader → Bootloader 验 App/标定 → App 验动态加载的雷达配置；每一级都要防降级（版本计数器）与防调试（锁定 JTAG/SWD、关闭不受限的 UART 控制台）。HSM/TrustZone 可以把密钥与验签隔离在安全域，量产方案还要考虑密钥注入产线、证书吊销、签名服务器权限分离。
- **差分升级与压缩**：整包 2–8 MB 对带宽受限的 CAN/蜂窝 OTA 很重；差分包（bsdiff/自定义）减小体积，但要求基线版本精确匹配，失败后仍要能回退到整包/旧槽。解压与写 flash 的临时空间、解压炸弹防护要一起设计。
- **flash 擦写特性与坏块**：NOR/NOR-like flash 擦除粒度（sector）、写前必须擦除、ECC、掉电时正在写的页可能变成“半写”；eMMC/UFS 有 FTL 与掉电保护但也不能假设 atomic。Bootloader 写元数据常用双页/日志结构 + 校验；读回校验（readback + hash）不能省。
- **UDS 刷写前置条件与网关**：`0x10 0x02` 编程会话、`0x27` 安全访问、`0x28` 停发应用报文、`0x85` 停记 DTC、检查车速/电源/无禁止刷写的 DTC；整车 OTA 还要经过网关路由、DoIP（Ch 26）与中央 OTA 管理器。
- **法规与流程**：ISO 24089 关注软件更新工程流程（需求、风险评估、验证、发布、记录、回滚），UNECE R156 关注软件更新管理体系（SUMS）；技术实现只是一部分，证据链、版本追溯、OTA 包签署权限同样要能过审。

## 动手练习

1. 调整 `max_attempts` 为 2 与 4，重跑场景 8，记录回滚发生在第几次 `boot()`，并解释为什么不是“失败 3 次的那一次”就立即回滚（提示：检查顺序是“先看计数是否到上限”）。
2. 在 `download()` 的 `mid_download` 断电后再调用一次正常 `download()`，验证残留 `.tmp` 被覆盖/清理，最终升级成功；检查 `slot_B.bin` 与 `meta` 的一致性。
3. 实现一个“篡改 meta.json 的 sha256 但不改镜像”的攻击场景，观察 Bootloader 校验是否能发现（提示：若 meta 可写，需要签名保护 meta 或把哈希放进受签名保护的包内）；再讨论如何用非对称签名替代 HMAC。
4. 增加一个 `confirmed` 后再次升级失败（B 已 active，目标 A）的场景，验证回滚到 B；画出两轮升级后的 `active`、槽元数据与 `pending`。
5. 让 `download()` 记录每个 `0x36` 块的序号（1..N，回绕到 1），并在写镜像时验证“重复块/跳块”会失败；思考真实 UDS `0x36` 的重传语义。
6. （`guided`）在真实 MCU/开发板上实现最小 Bootloader：双槽分区、CRC/哈希校验、启动计数写入备份页；用调试器在写 flash 时强制复位，验证能回到旧槽，并记录擦写时间与看门狗配置。

## 本章重点整理

- 启动链：ROM/信任根 → Bootloader → App；Bootloader 负责选槽、镜像校验、试启动计数与回滚，App 负责下载与启动确认。
- A/B 分区始终保留一个可启动旧槽；新镜像写 inactive 槽，确认前 `active` 不切换；`pending` 是唯一的提交标记。
- 提交顺序：验签 → 防降级 → 擦除/写入/校验内容并 `fsync` → 原子提交 `meta`（`pending` + 槽哈希）；断电落在任意窗口都不能让 `active` 指向半截镜像。
- `boot_attempts` 必须在跳转前持久化；达到上限或镜像完整性失败时清 `pending`、清除坏槽、回滚到旧 `active`。
- CRC32 抓随机错误，SHA-256 做内容摘要，签名/认证保证来源与不可伪造；本脚本 HMAC 是玩具级，量产应用非对称签名 + HSM/OTP 信任根 + 单调回滚计数。
- UDS `0x34/0x36/0x37` 负责下载，`0x31` 负责擦除/校验例程；本章脚本用 trace 模拟语义，真实刷写还需编程会话、安全访问、前置条件与复位流程。

## 自我检核

- [ ] 不看笔记，能画出 A/B 分区 + 元数据 + Bootloader 的结构图，并说明 `active`、`pending`、`boot_attempts` 在 trial boot 前后的变化。
- [ ] 能解释为什么 `meta` 的提交必须在镜像 `fsync` 与校验之后，以及场景 4/5/6 各自断电后为什么不会启动坏镜像。
- [ ] 能说出 CRC32、SHA-256、签名三者的区别，并解释 HMAC 玩具为什么不能用于量产安全启动。
- [ ] 能说明“签名校验放错阶段”的两种错误做法（激活后验、仅 App 自检）会造成什么后果。
- [ ] 能解释连续启动失败 3 次后回滚的具体触发时机，以及为什么 `boot_attempts` 要在跳转前写盘。
- [ ] 能列出防降级需要哪些机制（版本比较、单调计数器/OTP、签名覆盖版本号），并说明回滚与降级更新的区别。
- [ ] 能说出 OTA 期间看门狗与掉电风险各一个，以及你会如何在台架上验证（`guided`）。

## 延伸阅读

- **[The Update Framework (TUF) Specification](https://theupdateframework.github.io/specification/latest/)**
  - **读哪里**：角色（root/targets/snapshot/timestamp）、元数据签名、rollback/freeze/mix-and-match 攻击与更新工作流。
  - **能学到什么**：把本章“签名、元数据、防回滚”推到可落地的软件更新安全模型；理解为什么只签镜像不够，元数据也要被认证。
  - **前提**：了解哈希与数字签名的基本概念。
- **[Android A/B (Seamless) System Updates](https://source.android.com/docs/core/ota/ab)**
  - **读哪里**：A/B 槽布局、`boot_control` HAL、postinstall、回滚与更新流程。
  - **能学到什么**：工业界成熟的 A/B 分区与试启动/确认机制的真实工程细节，可与本章元数据模型对照。
  - **前提**：读过本章 A/B 与 `pending`/`boot_attempts` 状态机。
- **ISO 24089:2023 — Road vehicles — Software update engineering（在 ISO 官方目录检索标题）**
  - **读哪里**：软件更新工程流程、风险评估、验证确认、发布与回滚要求（章节标题以 ISO 目录页为准）。
  - **能学到什么**：把技术实现放进整车软件更新工程与证据链；量产项目/审核会问的问题。
  - **前提**：已有 OTA 技术概念；标准文本需通过 ISO 或公司标准渠道获取。
- **[ISO 14229-1:2020 — Unified diagnostic services (UDS) Part 1](https://www.iso.org/standard/72439.html)**
  - **读哪里**：`0x34/0x36/0x37` Download/Transfer 服务、`0x31` RoutineControl、编程会话与安全访问要求。
  - **能学到什么**：把本章 trace 级下载流程对到规范里的请求/响应字节、块序号与 NRC 处理。
  - **前提**：先跑通 Ch 23 的 UDS server/client。
- **[U-Boot Documentation — FIT / Verified Boot / Signature](https://docs.u-boot.org/en/latest/)**
  - **读哪里**：FIT image、签名验证、启动脚本与 verified boot 相关小节（按文档搜索 `fit signature`）。
  - **能学到什么**：嵌入式 Linux/域控 Bootloader 怎样用 FIT 镜像与公钥验签实现启动链；与 MCU Bootloader 概念对应。
  - **前提**：了解基本启动流程与公钥验签概念。

下一章处理“刷写成功/失败之外”的长期问题：雷达运行中故障怎样被防抖、记录成 DTC、触发降级/安全状态，并在重启后留下可查的证据。

→ [Ch 25 诊断与故障管理](./25-diagnostics-and-fault-management.md)
