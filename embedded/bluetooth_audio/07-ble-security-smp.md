# Ch 07 — BLE 安全与 SMP：配对、绑定、AES-CMAC 与隐私地址

> **目标**：理解 Legacy/LE Secure Connections 配对、四种关联模型、SMP 密钥体系、AES-128/CMAC、RPA 隐私地址与密钥存储；能判断“Just Works 为什么不够安全”。

> **环境**：`.scratch/radar-env/bin/python`，脚本 [`code/07_ble_security.py`](./code/07_ble_security.py) 已实测（AES-128 FIPS-197 与 AES-CMAC RFC 4493 向量均通过）。

## 为什么需要这个？

BLE 产品只开 Just Works，意味着任何附近设备都能配对；把 LTK 存明文 Flash，拆机就能克隆；用固定 passkey，等于没有配对。安全问题往往不是“加密没开”，而是：

- 关联模型选错（无 MITM 保护）；
- 密钥存储/调试接口泄漏；
- 隐私地址/RPA 实现或解析错；
- OTA 没有签名，只做 CRC。

## SMP 配对流程

```text
Pairing Request/Response（IO Capability、AuthReq、Key Size）
  → 选择关联模型：Just Works / Numeric Comparison / Passkey / OOB
  → 生成/交换公钥（LE Secure Connections）或 TK（Legacy）
  → 认证（确认值/数字比较/OOB）
  → 派生 LTK/IRK/CSRK 等密钥
  → 分发密钥 + 加密链路
  → 绑定（bonding）：把密钥/身份存到 Flash
```

| 关联模型 | 防 MITM | 适用 |
|---|---|---|
| Just Works | 否 | 无输入无显示、临时设备（风险高） |
| Passkey Entry | 是（6 位） | 有输入/显示的设备 |
| Numeric Comparison | 是 | 双方都有显示/确认 |
| OOB | 是（带外） | NFC/二维码/厂内配对 |

LE Secure Connections 使用 P-256 ECDH，Legacy 使用 TK/STK；新产品应优先 LESC + 绑定 + 合理 IO Capability。

## AES-128 与 AES-CMAC

SMP 的密码学原语是 AES-128；`f4/f5/f6/g2` 等用 AES-CMAC。脚本实现 AES-128-ECB 与 RFC 4493 CMAC，并用标准向量验证：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/07_ble_security.py
```

```text
aes128_fips197=69C4E0D86A7B0430D8CDB78070B4C55A ok=True
aes_cmac_empty=BB1D6929E95937287FA37D129B756746
aes_cmac_ok=True
ble_ah=0xEE657A
rpa=43:02:01:26:4C:6E
oob_check=token=6478eae7aa7605eb verify_ok=True
```

- FIPS-197：key `000102...0F`、明文 `001122...FF` → 密文 `69C4...C55A`。
- CMAC：key `2B7E1516...`、空消息 → `BB1D6929E95937287FA37D129B756746`。
- `ah(IRK, prand)`：生成 RPA 的 hash 部分；地址最高两位 `01` 表示可解析私有地址。

## 密钥与绑定

| 密钥 | 用途 |
|---|---|
| LTK | 链路加密/重连加密 |
| EDIV/Rand（Legacy） | 旧版 LTK 查找 |
| IRK | 解析 RPA 身份 |
| CSRK | 应用层签名（可选） |
| LDK（LE Audio） | LE Audio 广播/加密相关 |

绑定信息必须存非易失 Flash；量产要防读保护/调试口开放；密钥更新/解绑要有明确流程。

## RPA 与隐私

```text
prand = 24-bit random (top 2 bits = 01)
hash  = ah(IRK, prand) 24-bit
RPA   = hash || prand（按地址字节序显示）
```

- 设备周期性更换 RPA，避免被长期追踪；
- 对端用 IRK 解析 RPA 才能识别“老朋友”；
- RPA 是隐私特性，不等于“不可关联”；广播内容/时序仍可能指纹识别。

## OTA 安全与产线

- 固件必须有签名（ECDSA/Ed25519/HMAC 取决于威胁模型）+ CRC；仅 CRC 防不了恶意刷机。
- 关闭/保护 SWD 调试口，读保护（RDP/APPROTECT）与安全启动配合。
- 产线写入唯一 MAC/BT 地址、校准参数、密钥；测试密钥不能进量产固件。
- 记录配对失败/密钥损坏事件，支持恢复出厂。

## 踩雷集锦

1. **只开加密不做 MITM**：Just Works 链路可被中间人转发。
2. **固定 passkey**：等于公开密码。
3. **LTK 明文存 Flash**：拆机/调试口可读；要配合读保护。
4. **把 RPA 当绝对匿名**：广播数据仍可关联。
5. **OTA 只做 CRC**：攻击者改固件同时改 CRC；必须有签名/安全启动。

## 动手练习

1. 用脚本把 `generate_rpa` 的 prand 换一组，验证最高两位仍为 `01`。
2. 画出“手机 → 耳机”的配对/绑定/重连加密状态机。
3. 给你的 BLE 产品写 5 条安全需求：关联模型、密钥存储、调试口、OTA、恢复出厂。

## 本章重点整理

- 配对选关联模型；Just Works 无 MITM，产品按能力选 Numeric/Passkey/OOB。
- LESC 用 ECDH + AES-CMAC；Legacy 已不建议新设计。
- 绑定 = 分发并持久化 LTK/IRK/CSRK；存储安全与调试口保护同等重要。
- RPA = hash+prand，靠 IRK 解析，提供隐私但不等于不可追踪。

## 自我检核

- [ ] 能说出四种关联模型与 MITM 关系
- [ ] 能解释 LTK/IRK/CSRK 各自用途
- [ ] 能验证 AES-128/CMAC 标准向量
- [ ] 能列出 3 个 BLE 产品安全错误

## 延伸阅读

- **[Bluetooth Core Specification, Vol 6 Part H](https://www.bluetooth.com/specifications/specs/core-specification/)** — SIG
  - **读哪里**：SMP、配对方法、密钥分发、LESC；本章流程的权威定义。
- **[NIST FIPS 197](https://csrc.nist.gov/publications/detail/fips/197/final)** — NIST
  - **读哪里**：AES-128 标准；脚本 FIPS-197 向量来源。
- **[RFC 4493 — AES-CMAC](https://www.rfc-editor.org/rfc/rfc4493)** — IETF
  - **读哪里**：CMAC 定义与测试向量；`aes_cmac` 实现依据。

→ [Ch 08 BLE SDK 架构](./08-ble-sdk-architecture.md)
