# Ch 20 — 设备端 OTA、Secure Boot、Flash 加密与 NVS

> **目标**：把“下载完就重启”做成可回滚、抗断电、可验证的 A/B OTA：理解 ESP32 启动链与分区表，掌握 `esp_ota_*` 状态机、Secure Boot v2、Flash Encryption、NVS 加密与磨损均衡，并用主机模拟器复现验签失败、写一半掉电和确认前重启。

> **环境**：Ubuntu 26.04 x86_64，Python 3.14.4，OpenSSL 3.6.5；ESP-IDF v5.5 文档/API 核对。**本机没有 ESP-IDF、QEMU 或 ESP32 实板**，所有固件代码与 `idf.py` 命令均标 `guided（需要 ESP-IDF 环境 + ESP32 开发板）`，未在本机编译，不伪造编译输出；主机模拟器输出为 2026-12-23 本机实测。

## 为什么需要这个？

OTA 是远程运维里风险最高的动作：一次断电、一次错误哈希、一次没有回滚确认，就可能让整批设备停在启动循环里。云端 Ch 11 解决了“发什么、发给谁、灰度与审计”，设备端还要解决“怎么写、写坏了怎么退、谁有权启动”：

- **断电时机任意**：下载到一半、写 Flash 到一半、`otadata` 切换前/后、新固件首次自检中，任何一个时刻掉电都不能破坏当前可启动固件。
- **镜像可能坏或旧**：传输损坏、版本不兼容、manifest 被篡改、降级到有漏洞版本，都要在切换启动分区前拒绝。
- **安全边界不止一层**：manifest Ed25519 证明发布者；Secure Boot v2 让芯片只运行签名代码；Flash Encryption 保护 Flash 内容机密性；NVS 加密保护配网凭据与私钥。它们互不替代。
- **回滚必须有“最后一个好版本”**：A/B 分区 + `otadata` 状态 + 自检确认，决定失败后还能不能回到旧固件。

## 先建立直觉

把 Flash 想成两个并排的应用槽和一张“下次从哪启动”的便签：

```
Flash:
+--------+---------+---------+------------------+------------------+
| nvs    | otadata | factory | ota_0 (1.9.0)    | ota_1 (2.0.0)    |
+--------+---------+---------+------------------+------------------+
                              ^ running          ^ 只能写非运行槽

manifest.sig --Ed25519--> manifest --SHA256--> firmware
     │                       │                  │
     └─ 验签失败直接拒绝      └─ hw/version/size  └─ esp_ota_end + sha256
                                │
ota_1 写完后设 NEW ──重启──> PENDING_VERIFY ──自检成功──> VALID
                                      │
                                      └─ 未确认又重启 / 自检失败 ─> ABORTED/INVALID
                                                          └─ 回退 ota_0
```

核心不变量：**运行槽只读、目标槽可重写、`otadata` 只在新镜像完整校验后切换；新固件先以 `PENDING_VERIFY` 启动一次，确认失败就滚回旧槽。**

## 启动链、分区表与 A/B 槽位

ESP32 启动链是：**ROM bootloader → second-stage bootloader → app**。开启 Secure Boot v2 后，ROM 先用 eFuse 中的公钥摘要验证 second-stage bootloader，second-stage bootloader 再验证 app；未开启时只检查镜像格式，不证明代码来源。second-stage bootloader 读取 `otadata` 决定启动 `ota_0`、`ota_1` 还是恢复槽 `factory`。

一个典型 A/B 分区表（ESP-IDF v5.5 文档示例，补上 `nvs_keys`）：

```csv
# Name, Type, SubType, Offset, Size
nvs,      data, nvs,      0x9000,   0x4000
otadata,  data, ota,      0xd000,   0x2000
phy_init, data, phy,      0xf000,   0x1000
factory,  app,  factory,  0x10000,  1M
ota_0,    app,  ota_0,    0x110000, 1M
ota_1,    app,  ota_1,    0x210000, 1M
nvs_keys, data, nvs_keys, 0x310000, 0x1000
```

- `otadata` 为空（全 `0xFF`）时 bootloader 启动 `factory`；写入 OTA 记录后改从对应槽启动。`factory` 是恢复保险，不应被 OTA 覆盖。
- `nvs` 存配网、证书索引、OTA 断点等小状态；`nvs_keys` 是 NVS 加密密钥分区，最小 4 KB。
- A/B 规则：`esp_ota_get_next_update_partition(NULL)` 返回非运行 app 槽。**永远不要写当前运行的 app 分区**，也不要手工修改 `otadata`。
- 应用分区要留足镜像 + 末尾校验/签名块的余量；Secure Boot v2 会在镜像后追加签名块，分区不够会直接写失败。

## OTA 状态机与 esp_ota API

```text
IDLE -> MANIFEST_OK -> DOWNLOADING -> WRITING -> VERIFYING -> REBOOTING
          │               │             │           │              │
          v               v             v           v              v
        FAILED         断电恢复      写到一半    校验失败     NEW -> PENDING_VERIFY
                                                                     │        │
                                                          mark_valid │        │ reset / self-test fail
                                                                     v        v
                                                                   VALID   ABORTED/INVALID
                                                                              └─ 回退 ota_0 -> ROLLED_BACK
```

`esp_ota` 的调用顺序和边界：

1. `const esp_partition_t *p = esp_ota_get_next_update_partition(NULL);` 取非运行槽，必须判断非空。
2. `esp_ota_begin(p, OTA_WITH_SEQUENTIAL_WRITES, &handle)` 擦除目标槽并开始；`OTA_WITH_SEQUENTIAL_WRITES` 适合边收边写，`OTA_SIZE_UNKNOWN` 会直接擦整个分区。若当前应用处于 `PENDING_VERIFY`，`esp_ota_begin` 返回 `ESP_ERR_OTA_ROLLBACK_INVALID_STATE`——先确认当前版本。
3. 循环 `esp_ota_write(handle, buf, n)`；失败时 `esp_ota_abort(handle)`。`esp_ota_end(handle)` 校验镜像结构（启用 Secure Boot 时也校验签名），失败返回 `ESP_ERR_OTA_VALIDATE_FAILED`；**无论成功失败，`esp_ota_end` 后 handle 都已释放，不能再 `esp_ota_abort`**。
4. `esp_ota_set_boot_partition(p)` 写入 `otadata`，启用回滚时把槽状态设为 `NEW`；它也会校验镜像/签名，失败不要重启。成功后 `esp_restart()`。
5. 启动时用 `esp_ota_get_running_partition()` 和 `esp_ota_get_state_partition()` 查状态。若为 `ESP_OTA_IMG_PENDING_VERIFY`，运行自检：成功调用 `esp_ota_mark_app_valid_cancel_rollback()`；失败调用 `esp_ota_mark_app_invalid_rollback_and_reboot()`。
6. 在 `menuconfig` 打开 `CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE`。不开时 `NEW/PENDING_VERIFY` 状态不使用，两个回滚函数也不是自动恢复机制。

## 签名、Secure Boot v2、Flash 加密与 NVS

### 四层保护各管什么

- **manifest Ed25519**：与 Ch 11 云端契约一致，私钥签 `manifest.json` 原始字节，设备预置公钥验签，再检查 `hw_model`、`version`、`size`、`min_battery_pct` 与固件 SHA-256。它保护“版本与固件内容”，防止发布错误或被替换。
- **Secure Boot v2**：保护启动链，验证 second-stage bootloader 和 app 的 RSA-PSS 签名；它不保护数据机密性，也不验证你的 manifest 字段。
- **Flash Encryption**：保护 Flash 静态内容（固件、NVS、密钥）的机密性，使用 XTS-AES；它不证明代码来源，运行时 RAM 仍可能被调试/侧信道攻击。
- **NVS 加密**：在 Flash Encryption 之上保护 NVS 中的 Wi-Fi 密码、设备证书索引和状态机记录；性能/磨损仍取决于写入频率。

### Secure Boot v2 与 eFuse

Secure Boot v2 使用 RSA-PSS（ESP32 上为 RSA3072），启动时验证 bootloader/app 的签名块；公钥摘要写入 eFuse。ESP32 v3.0 文档中对应 `ABS_DONE_1`（使能）和 `BLK2`（存公钥 SHA-256 摘要）；`BLK2` 需要写保护，但不能读保护，否则启动时读不到摘要会验签失败。

```bash
# guided（需要 ESP-IDF 环境 + ESP32 开发板）
idf.py menuconfig                                      # Security features -> Enable hardware Secure Boot
idf.py secure-generate-signing-key --version 2         # 生成 RSA3072 签名私钥；生产在离线机/HSM 执行
idf.py bootloader                                      # 生成带签名块的 bootloader，按提示烧录
```

私钥只留在发布系统/HSM 中，设备只持有公钥或摘要；不要把私钥放进固件、NVS 或仓库。启用后不能随意更换根密钥；丢失私钥意味着不能发布新固件。

### Flash Encryption：开发模式与发布模式

Flash Encryption 用 XTS-AES 透明加解密 Flash，密钥保存在 eFuse 的 `flash_encryption` 块。**开发模式**允许继续用 UART 烧明文，启动时由 bootloader 原地加密，便于实验，但不适合生产；**发布模式**下 UART 下载不再执行加密，新的明文镜像只能经 OTA 写入（写入时由硬件加密），或由主机用密钥预加密后烧录。

```bash
# guided（需要 ESP-IDF 环境 + ESP32 开发板）
idf.py secure-generate-flash-encryption-key my_flash_encryption_key.bin
idf.py --port PORT efuse-burn-key flash_encryption my_flash_encryption_key.bin
idf.py encrypted-app-flash monitor                     # 开发模式重烧应用
idf.py secure-encrypt-flash-data --keyfile key.bin --address 0x110000 --output app.enc app.bin
```

eFuse 只能从 0 写成 1，不能回退。发布模式会烧写 `DISABLE_DL_ENCRYPT`/`DISABLE_DL_DECRYPT` 等位，导致常规 `idf.py flash` 写明文失败；量产前先在开发板验证密钥备份、预加密烧录和 OTA 路径。不要把 Flash Encryption 当成 Secure Boot：前者防“读 Flash”，后者防“运行未签名代码”。

### NVS 加密、磨损均衡与容量边界

NVS 是 key-value 存储：页大小 4096 B、条目 32 B；页头/条目状态位图和条目 CRC 一起支持掉电恢复，写入时轮换页来分摊擦除，属于 NVS 的磨损均衡。key 最长 15 字符，字符串最长 4000 B，blob 最大 `min(508000, 97.6% 分区大小 - 4000)` 字节。高频遥测和每次下载 chunk 都写 NVS 会加速磨损，应放 RAM/日志队列并批量提交。

NVS 加密使用 XTS-AES（按 IEEE P1619 思路，每个条目用相对地址作 tweak）。启用 Flash Encryption 时 ESP-IDF 默认开启 NVS 加密（`CONFIG_NVS_ENCRYPTION`）：`nvs_keys` 分区最小 4 KB，保存 XTS 密钥与 tweak，由 Flash Encryption 保护；`nvs_flash_init()` 处理默认分区，自定义分区可用 `nvs_flash_secure_init_partition()`，密钥生成可调用 `nvs_flash_generate_keys()`。删除敏感项后要 `nvs_erase_key()` + `nvs_commit()`；NVS 不保证单键“物理擦除”（旧条目可能留在页里直到页回收），需要彻底清除时应 `nvs_flash_erase_partition()` 擦整个分区，并依赖 Flash Encryption 保护残余数据。

### 防降级

`CONFIG_BOOTLOADER_APP_ANTI_ROLLBACK` 让 bootloader 比较 app 的 `security_version` 与 eFuse 中的计数，只允许 >= 的版本启动。默认按 32 位 eFuse 字段中置 1 的 bit 数表示版本（最多递增 32 次），该 eFuse 的编码方案需为 `NONE`，且不支持 `factory`/`test` 子类型；升级时单调递增 `CONFIG_BOOTLOADER_APP_SECURE_VERSION`，不要把防降级当成可回滚的替代品（回滚也必须满足版本策略）。

## 底层机制

**`otadata` 是提交点，不是镜像存储。** `otadata` 保存当前启动槽和状态，bootloader 从有效记录中选择；两个扇区交替写入，避免单点写坏。写新镜像时先擦/写非运行槽，直到 `esp_ota_set_boot_partition` 成功才改提交点，因此下载或写一半掉电时运行槽仍完整。 **状态机落盘与原子提交**同理：`written`、槽状态等记录必须先完整写入并做 CRC/长度校验，再切换有效标记；或用双缓冲/两个扇区交替提交，让旧记录在新记录提交完成前一直有效，绝不能原地覆盖唯一的一份状态。

**提交顺序决定故障语义**：

```text
验 manifest -> 写非运行槽 -> esp_ota_end 校验 -> set_boot_partition(NEW)
  -> reboot -> PENDING_VERIFY -> 自检 -> mark_valid(VALID)
                 └─ 再次复位未确认 -> ABORTED -> 旧槽
```

在 `CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE` 下，`NEW` 只能启动一次：bootloader 把 `NEW` 改成 `PENDING_VERIFY`；如果应用没来得及 `mark_valid` 就复位，下一次 bootloader 把 `PENDING_VERIFY` 改成 `ABORTED` 并选旧槽。`esp_ota_mark_app_invalid_rollback_and_reboot()` 则显式把当前槽标成 `INVALID` 后重启。若另一个槽也不是有效镜像，回滚失败，只能靠 `factory` 或串口恢复。

把顺序写全就是：**下载 → 验签 → 写分区 → 校验 → 切分区 → 重启 → 自检 → 确认**；任何一步失败都不推进提交点。**超时回滚**也走同一条路径：新固件启动后必须在自检确认窗口内调用 `esp_ota_mark_app_valid_cancel_rollback()`（或由看门狗/应用超时触发复位）；若窗口内未完成确认，bootloader 会发现 `PENDING_VERIFY` 被复位打断，将其标成 `ABORTED` 并回退旧槽。不要通过无限刷新看门狗把“卡死的自检”伪装成成功。

**ESP-IDF 不自动保存下载断点。** 掉电后可以简单擦除目标槽从头下载，也可以把 offset/CRC 持久化到 NVS 后用 HTTP Range + `esp_ota_write_with_offset` 续传；启用 Flash Encryption 时文档要求写入数据按 16 字节对齐。无论哪种，幂等校验和“重启后先确认目标槽、再决定续写或重写”必须由应用负责。本章模拟器把 `written` 写进 JSON，就是演示这层责任。

## 进一步用法：ESP-IDF OTA 骨架（guided）

`guided（需要 ESP-IDF 环境 + ESP32 开发板）`。以下省略 HTTP/TLS 初始化、manifest Ed25519 验签和错误上报，只保留 `esp_ota` 与回滚确认的调用顺序：

```c
// guided（需要 ESP-IDF 环境 + ESP32 开发板）；HTTP/TLS、manifest 验签与错误上报已省略
#include "esp_ota_ops.h"
#include "esp_system.h"

typedef int (*read_cb_t)(void *ctx, uint8_t *buf, size_t len);

void ota_write_from_stream(read_cb_t read_cb, void *ctx) {
    const esp_partition_t *part = esp_ota_get_next_update_partition(NULL);
    if (!part) return;
    esp_ota_handle_t handle = 0;
    esp_err_t err = esp_ota_begin(part, OTA_WITH_SEQUENTIAL_WRITES, &handle);
    if (err != ESP_OK) return;            // PENDING_VERIFY 时会返回 ESP_ERR_OTA_ROLLBACK_INVALID_STATE
    uint8_t buf[4096];
    int n;
    while ((n = read_cb(ctx, buf, sizeof(buf))) > 0) {
        err = esp_ota_write(handle, buf, (size_t)n);
        if (err != ESP_OK) { esp_ota_abort(handle); return; }
    }
    if (n < 0) { esp_ota_abort(handle); return; }
    err = esp_ota_end(handle);              // 校验镜像；启用 Secure Boot 时也校验签名
    if (err != ESP_OK) return;              // handle 已释放，不能再 abort
    if (esp_ota_set_boot_partition(part) == ESP_OK) esp_restart();
}

void app_main(void) {
    const esp_partition_t *run = esp_ota_get_running_partition();
    esp_ota_img_states_t state;
    if (esp_ota_get_state_partition(run, &state) == ESP_OK &&
        state == ESP_OTA_IMG_PENDING_VERIFY) {
        if (self_test_passes()) esp_ota_mark_app_valid_cancel_rollback();
        else esp_ota_mark_app_invalid_rollback_and_reboot();
    }
    // ... 正常业务
}
```

- `esp_ota_begin` 前先完成 manifest 验签、型号/电量/容量检查；不要把“已经下载完”当成“可启动”。
- 自检应在有限时间内完成，优先检查本地硬件、传感器、文件系统与看门狗；若必须联网确认，设置超时并让设备在确认前不要执行不可逆动作。
- 生产上报中记录 `esp_ota_get_last_invalid_partition()` 和回滚原因，云端才能发现灰度失败。

## 主机实测：验签、断电与回滚

先在实验目录生成 Ed25519 密钥、64 KiB 固件、manifest、坏固件和篡改 manifest（以下命令已在本机执行）：

```bash
mkdir -p ch20 && cd ch20
openssl genpkey -algorithm ED25519 -out ed25519_priv.pem
openssl pkey -in ed25519_priv.pem -pubout -out ed25519_pub.pem
python3 - <<'PY'
import hashlib, json
fw = ((b"ESP32-OTA-2.0.0\n" + bytes(range(256))) * 256)[:65536]
m = {"firmware_id":"fw-2.0.0","version":"2.0.0","hw_model":"esp32-sensor-v1",
     "min_battery_pct":30,"size":len(fw),"sha256":hashlib.sha256(fw).hexdigest()}
open("firmware.bin","wb").write(fw)
open("manifest.json","w").write(json.dumps(m,separators=(",",":"),sort_keys=True))
open("firmware_bad.bin","wb").write(fw[:-1]+bytes([fw[-1]^1]))
open("manifest_tampered.json","w").write(json.dumps(dict(m,version="2.0.1"),separators=(",",":"),sort_keys=True))
PY
openssl pkeyutl -sign -inkey ed25519_priv.pem -rawin -in manifest.json -out manifest.sig
```

验签成功与篡改 manifest 失败：

```text
$ openssl pkeyutl -verify -pubin -inkey ed25519_pub.pem -rawin -in manifest.json -sigfile manifest.sig
Signature Verified Successfully
$ openssl pkeyutl -verify -pubin -inkey ed25519_pub.pem -rawin -in manifest_tampered.json -sigfile manifest.sig 2>/dev/null; echo exit=$?
Signature Verification Failure
exit=1
```

`ota_sim_ch20.py` 把 A/B 槽、`otadata`、NVS 断点写成 JSON，按真实 API 语义模拟五个场景。运行 `python3 ota_sim_ch20.py` 的完整输出：

```python
#!/usr/bin/env python3
"""Ch 20 主机 OTA 模拟：A/B 分区、otadata 状态、断电重启、Ed25519 manifest 验签。"""
import hashlib, json, os, subprocess
STATE = "ota_state_ch20.json"

class PowerLoss(Exception): pass

def sha(b): return hashlib.sha256(b).hexdigest()

def verify_sig(manifest, sig="manifest.sig", pub="ed25519_pub.pem"):
    r = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", pub, "-rawin",
                        "-in", manifest, "-sigfile", sig], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout.strip() or r.stderr.strip()).splitlines()[-1]

def fresh():
    return {"boot": "ota_0",
            "slots": {"ota_0": {"ver": "1.9.0", "state": "VALID", "sha": "legacy"},
                      "ota_1": {"ver": None, "state": "INVALID", "sha": None}},
            "ota": {"state": "IDLE", "target": None, "written": 0, "error": None}}

class Device:
    def __init__(self): self.s = fresh(); self.save()
    def save(self):
        with open(STATE, "w") as f: json.dump(self.s, f)
    def summary(self):
        a, b = self.s["slots"]["ota_0"], self.s["slots"]["ota_1"]
        print(f"[state] boot={self.s['boot']} ota_0={a['state']}({a['ver'] or '-'}) "
              f"ota_1={b['state']}({b['ver'] or '-'}) ota={self.s['ota']['state']}")
    def boot(self, why):
        s, cur = self.s, self.s["boot"]
        st = s["slots"][cur]["state"]
        print(f"[boot] {why}: boot={cur} state={st}")
        if st == "NEW":
            s["slots"][cur]["state"] = "PENDING_VERIFY"
            print(f"[boot] {cur} NEW -> PENDING_VERIFY (first boot of new image)")
        elif st == "PENDING_VERIFY":
            s["slots"][cur]["state"] = "ABORTED"
            other = "ota_0" if cur == "ota_1" else "ota_1"
            s["boot"] = other
            s["ota"].update(state="ROLLED_BACK", error="reset before confirm")
            print(f"[boot] {cur} PENDING_VERIFY -> ABORTED, fallback {other}")
        if s["ota"]["state"] == "WRITING" and s["ota"]["written"]:
            w, tgt = s["ota"]["written"], s["ota"]["target"]
            print(f"[app] NVS resume={w} -> erase {tgt} and rewrite from 0")
            s["ota"]["written"] = 0
        self.save()
    def check_manifest(self, path):
        ok, tail = verify_sig(path)
        print(f"[ota] openssl verify {os.path.basename(path)}: {'OK' if ok else 'FAIL'} | {tail}")
        if ok:
            m = json.load(open(path))
            ok = m.get("hw_model") == "esp32-sensor-v1" and m.get("size", 0) == 65536
        self.s["ota"].update(state="MANIFEST_OK" if ok else "FAILED",
                             error=None if ok else "manifest signature/compat")
        self.save(); return ok
    def write(self, fw_path, target, drop_at=None, power_loss_at=None):
        data = open(fw_path, "rb").read()
        s = self.s
        s["ota"].update(state="DOWNLOADING", target=target, written=0, error=None)
        s["slots"][target] = {"ver": None, "state": "INVALID", "sha": None}
        self.save()
        off = 0
        while off < len(data):
            if drop_at is not None and off <= drop_at < off + 8192:
                print(f"[ota] packet loss at {drop_at}; HTTP Range resume at {drop_at}")
                drop_at = None; continue
            if power_loss_at is not None and off >= power_loss_at:
                s["ota"].update(state="WRITING", written=off)
                self.save(); raise PowerLoss(off)
            off = min(off + 8192, len(data))
            s["ota"].update(state="WRITING" if off > 16384 else "DOWNLOADING", written=off)
            self.save()
        s["ota"]["state"] = "VERIFYING"; self.save()
        return data
    def verify_and_select(self, data, manifest, target):
        got, want = sha(data), manifest["sha256"]; ok = got == want
        print(f"[ota] esp_ota_end sha256: {'OK' if ok else 'MISMATCH'} got={got[:16]} expect={want[:16]}")
        if not ok:
            self.s["slots"][target] = {"ver": manifest["version"], "state": "INVALID", "sha": got}
            self.s["ota"].update(state="FAILED", error="image sha256 mismatch")
            self.save(); return False
        self.s["slots"][target] = {"ver": manifest["version"], "state": "NEW", "sha": got}
        self.s["boot"] = target
        self.s["ota"].update(state="REBOOTING", error=None); self.save()
        print(f"[ota] esp_ota_set_boot_partition({target}) -> NEW, reboot pending")
        return True
    def mark_valid(self):
        cur = self.s["boot"]; self.s["slots"][cur]["state"] = "VALID"
        self.s["ota"].update(state="IDLE", error=None); self.save()
        print(f"[app] esp_ota_mark_app_valid_cancel_rollback() -> {cur} VALID")
    def mark_invalid(self):
        cur = self.s["boot"]; other = "ota_0" if cur == "ota_1" else "ota_1"
        self.s["slots"][cur]["state"] = "INVALID"; self.s["boot"] = other
        self.s["ota"].update(state="ROLLED_BACK", error="self-test failed"); self.save()
        print(f"[app] self-test failed -> esp_ota_mark_app_invalid_rollback_and_reboot(); fallback {other}")


M = json.load(open("manifest.json"))
print("=== 1. tampered manifest -> signature fail ===")
d = Device()
if not d.check_manifest("manifest_tampered.json"):
    d.s["ota"].update(state="FAILED", error="manifest signature invalid"); d.save()
    print("[ota] reject download; ota_0/ota_1 unchanged")
d.summary()

print("\n=== 2. packet loss + power loss at 49152 + reboot + confirm ===")
d = Device(); d.check_manifest("manifest.json")
try:
    d.write("firmware.bin", "ota_1", drop_at=32768, power_loss_at=49152)
except PowerLoss as e:
    print(f"[power] power loss at written={e}")
d.boot("after power loss"); data = d.write("firmware.bin", "ota_1")
d.verify_and_select(data, M, "ota_1"); d.boot("after switch"); d.mark_valid(); d.summary()

print("\n=== 3. reset before confirm -> rollback ===")
d = Device(); d.check_manifest("manifest.json"); data = d.write("firmware.bin", "ota_1")
d.verify_and_select(data, M, "ota_1"); d.boot("first boot")
print("[power] reset before mark_valid"); d.boot("second boot"); d.summary()

print("\n=== 4. self-test failed -> mark invalid rollback ===")
d = Device(); d.check_manifest("manifest.json"); data = d.write("firmware.bin", "ota_1")
d.verify_and_select(data, M, "ota_1"); d.boot("first boot"); d.mark_invalid()
d.boot("after rollback"); d.summary()

print("\n=== 5. corrupted firmware -> esp_ota_end fail ===")
d = Device(); d.check_manifest("manifest.json"); data = d.write("firmware_bad.bin", "ota_1")
d.verify_and_select(data, M, "ota_1"); d.summary()
```

```text
=== 1. tampered manifest -> signature fail ===
[ota] openssl verify manifest_tampered.json: FAIL | Signature Verification Failure
[ota] reject download; ota_0/ota_1 unchanged
[state] boot=ota_0 ota_0=VALID(1.9.0) ota_1=INVALID(-) ota=FAILED

=== 2. packet loss + power loss at 49152 + reboot + confirm ===
[ota] openssl verify manifest.json: OK | Signature Verified Successfully
[ota] packet loss at 32768; HTTP Range resume at 32768
[power] power loss at written=49152
[boot] after power loss: boot=ota_0 state=VALID
[app] NVS resume=49152 -> erase ota_1 and rewrite from 0
[ota] esp_ota_end sha256: OK got=0a7726e41b884e5c expect=0a7726e41b884e5c
[ota] esp_ota_set_boot_partition(ota_1) -> NEW, reboot pending
[boot] after switch: boot=ota_1 state=NEW
[boot] ota_1 NEW -> PENDING_VERIFY (first boot of new image)
[app] esp_ota_mark_app_valid_cancel_rollback() -> ota_1 VALID
[state] boot=ota_1 ota_0=VALID(1.9.0) ota_1=VALID(2.0.0) ota=IDLE

=== 3. reset before confirm -> rollback ===
[ota] openssl verify manifest.json: OK | Signature Verified Successfully
[ota] esp_ota_end sha256: OK got=0a7726e41b884e5c expect=0a7726e41b884e5c
[ota] esp_ota_set_boot_partition(ota_1) -> NEW, reboot pending
[boot] first boot: boot=ota_1 state=NEW
[boot] ota_1 NEW -> PENDING_VERIFY (first boot of new image)
[power] reset before mark_valid
[boot] second boot: boot=ota_1 state=PENDING_VERIFY
[boot] ota_1 PENDING_VERIFY -> ABORTED, fallback ota_0
[state] boot=ota_0 ota_0=VALID(1.9.0) ota_1=ABORTED(2.0.0) ota=ROLLED_BACK

=== 4. self-test failed -> mark invalid rollback ===
[ota] openssl verify manifest.json: OK | Signature Verified Successfully
[ota] esp_ota_end sha256: OK got=0a7726e41b884e5c expect=0a7726e41b884e5c
[ota] esp_ota_set_boot_partition(ota_1) -> NEW, reboot pending
[boot] first boot: boot=ota_1 state=NEW
[boot] ota_1 NEW -> PENDING_VERIFY (first boot of new image)
[app] self-test failed -> esp_ota_mark_app_invalid_rollback_and_reboot(); fallback ota_0
[boot] after rollback: boot=ota_0 state=VALID
[state] boot=ota_0 ota_0=VALID(1.9.0) ota_1=INVALID(2.0.0) ota=ROLLED_BACK

=== 5. corrupted firmware -> esp_ota_end fail ===
[ota] openssl verify manifest.json: OK | Signature Verified Successfully
[ota] esp_ota_end sha256: MISMATCH got=3cb94c6626422b6a expect=0a7726e41b884e5c
[state] boot=ota_0 ota_0=VALID(1.9.0) ota_1=INVALID(2.0.0) ota=FAILED
```

读输出时注意：

- 场景 1：只改了 manifest 的 `version`，签名仍对应原字节，Ed25519 直接失败，`ota_0/ota_1` 都未改。
- 场景 2：在 32768 丢包后按 Range 续传；到 49152 掉电，NVS 记录 `written=49152`；重启后 `ota_1` 被擦除重写，`esp_ota_end` 的 SHA-256 匹配后才 `set_boot_partition`，首次启动进入 `PENDING_VERIFY`，确认后 `VALID`。
- 场景 3：首次启动后没有 `mark_valid` 就再次复位，bootloader 把槽标成 `ABORTED`，回退 `ota_0`，状态为 `ROLLED_BACK`。
- 场景 4：自检失败调用 `esp_ota_mark_app_invalid_rollback_and_reboot()`，`ota_1` 变 `INVALID`，回退旧槽。
- 场景 5：manifest 签名有效，但固件最后一字节被改，SHA-256 不匹配，`esp_ota_end` 失败，不切换启动槽。

模拟器的 `check_manifest` 只检查 `hw_model` 和 `size` 这两个兼容字段；真实的 `min_battery_pct`、版本范围、过期时间和租户策略也应在下载前检查。它用文件写 `written` 是为了展示“应用必须自己持久化 OTA 进度”，并非 ESP-IDF 自动提供。

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|
| 单槽直刷 | 分区简单、省 Flash | 写一半断电或坏镜像直接变砖 | 仅开发板调试 |
| A/B 双槽 + rollback | 旧槽可启动，失败可回退 | 多占一份 app 分区，状态机复杂 | 生产设备默认方案 |
| 无 `factory` 的 A/B | 省空间 | 两个槽都坏时无法本地恢复 | 有信心做恢复模式或可串口救砖 |
| Secure Boot v2 | 启动链只运行签名代码 | 密钥/签名流程重；eFuse 不可逆 | 需要防篡改启动的设备 |
| Flash Encryption | Flash 静态内容不可直接读 | 不防运行时攻击；发布模式不能直接 UART 烧明文 | 含密钥/配网凭据的设备 |
| 开发模式加密 | 可反复烧明文，调试方便 | 仍可通过下载口读明文，安全弱 | 研发阶段 |
| NVS 存 OTA 状态 | 小数据、CRC、磨损均衡 | 容量有限；高频写会磨损 | 断点、版本、标志位 |
| 应用侧 manifest Ed25519 | 与云端 Ch 11 对齐，可灰度审计 | 设备需安全保存公钥并做版本/吊销策略 | OTA 发布策略控制 |

## 踩雷集锦

1. **错误直觉：写完直接 `esp_ota_set_boot_partition`，校验是多余开销。**
   **实际行为**：镜像可能截断或哈希不符；`esp_ota_end`/`set_boot_partition` 返回 `ESP_ERR_OTA_VALIDATE_FAILED`。跳过校验会把坏镜像设为启动槽，轻则回滚，重则没有旧槽时变砖。
2. **错误直觉：打开 OTA 就会自动回滚。**
   **实际行为**：需要 `CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE` 才会使用 `NEW -> PENDING_VERIFY`；应用还必须在自检后 `mark_app_valid_cancel_rollback()`。若另一个槽无效或没有 `factory`，回滚无处可去。
3. **错误直觉：签名私钥放设备里，设备就能自己验证和签发。**
   **实际行为**：设备只应持有公钥/摘要，私钥放发布系统或 HSM。私钥进固件或 NVS 后可被提取，攻击者能签任意固件，Secure Boot 与 OTA 信任链同时失效。
4. **错误直觉：签名了固件，所以 manifest 不用管；或者签名了 manifest，就不检查固件哈希。**
   **实际行为**：Ch 11 签的是 manifest 原始字节，设备先验 manifest，再核对下载固件的 SHA-256/大小；任一步缺失都可能让元数据被替换或固件被换包。
5. **错误直觉：Flash Encryption 发布模式只是个开关，随时能改回来。**
   **实际行为**：发布模式会烧 `DISABLE_DL_ENCRYPT`/`DISABLE_DL_DECRYPT` 等 eFuse，UART 无法再写明文；eFuse 不可回退。没有密钥备份/预加密/OTA 路径，设备可能无法重新烧录。
6. **错误直觉：NVS 是“小 Flash 文件系统”，可以把每个遥测样本或每个 chunk 都写进去。**
   **实际行为**：NVS 页会轮换擦除，频繁写会加速磨损并增加掉电窗口；容量、key 长度和 blob 上限也有限。高频数据放 RAM/专用日志分区，状态机只持久化关键提交点。

## 进阶

- **多级回滚**：除 A/B 外保留 factory 或 recovery 分区；新增 `esp_ota_get_last_invalid_partition()` 上报，云端暂停灰度。
- **差分/压缩 OTA**：减少下载量，但设备端必须校验重建后的完整镜像哈希；差分补丁和签名都要版本绑定。
- **安全元件与密钥隔离**：把 Ed25519 公钥、设备身份私钥放入安全芯片/ATECC；eFuse 只放摘要，减少固件提取面。
- **防降级与发布策略联动**：`security_version` 单调递增，云端 Ch 11 发布记录带最低版本；回滚只允许回到仍满足安全策略的版本。
- **自动化故障注入**：在 HIL 台架固定掉电点（下载/写/`otadata` 切换/首启自检），验证每次复位后都能回到可启动状态。

## 动手练习

1. 把 `ota_sim_ch20.py` 的 `power_loss_at` 依次改为 `0`、`32768`、`65535`，记录每个时刻的 `boot`、槽状态和 `ota` 状态。
2. 故意注释掉 `verify_and_select` 的 SHA-256 比较再运行，观察坏固件如何被设为 `NEW`；说明为什么 `esp_ota_end` 与 manifest 验签都不能省。
3. 把 `manifest_tampered.json` 用私钥重新签名，观察签名通过但哈希/字段检查仍应拦截的情况，补一条 `min_battery_pct` 与版本检查。
4. 给模拟器加 `ota_1` 也 `INVALID` 的故障场景，验证没有 `factory` 时回滚失败，并设计云端告警字段。
5. **guided**：在 ESP32 上打开 `CONFIG_BOOTLOADER_APP_ROLLBACK_ENABLE`，把 `self_test_passes()` 改成受控失败，断电/复位观察回滚；再打开 Flash Encryption 开发模式验证 `encrypted-app-flash` 流程。

## 本章重点整理

- 启动链是 ROM → second-stage bootloader → app；Secure Boot v2 在这条链上验签，Flash Encryption 保护 Flash 静态内容，两者不能互相替代。
- OTA 用 `ota_0`/`ota_1` 两个槽和 `otadata` 的 `NEW/PENDING_VERIFY/VALID/ABORTED/INVALID` 状态实现 A/B 与回滚，`factory` 是最后的恢复分区。
- 提交顺序固定：验 manifest → 写非运行槽 → `esp_ota_end` 校验 → `set_boot_partition` → 重启 → 自检 → `mark_valid`；任何一步失败都不能切启动槽。
- `esp_ota_end` 会释放 handle，失败后不能再 `abort`；开启 Secure Boot 时它还会校验镜像签名。
- ESP-IDF 不自动保存下载偏移；断点续传、双缓冲/CRC、NVS 写入频率都由应用设计。
- 私钥离线/HSM 保管；Secure Boot 公钥摘要与 Flash Encryption 密钥烧 eFuse 前必须确认不可逆影响。

## 自我检核

- [ ] 能画出 ESP32 启动链，并说出 Secure Boot v2 验哪两段、Flash Encryption 保护什么
- [ ] 能解释 `otadata`、`ota_0`、`ota_1`、`factory`、`nvs_keys` 的职责和 A/B 写入规则
- [ ] 能按正确顺序写出 `esp_ota_begin/write/end/set_boot_partition` 与启动确认/回滚 API
- [ ] 能说明断电发生在下载、写入、切分区、首次启动各阶段时设备会怎样恢复
- [ ] 能区分 manifest Ed25519 签名、Secure Boot RSA-PSS 签名、Flash Encryption 与 NVS 加密
- [ ] 能说出为什么 NVS 不能承载高频遥测，以及为什么私钥不能放在设备上

## 延伸阅读

- **[ESP-IDF v5.5 — Over The Air Updates (OTA)](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-reference/system/ota.html)**：读 “OTA Process Overview / App OTA State / Rollback Process / API Reference”；学 `esp_ota_*` 状态机、安全更新与 anti-rollback；关联本章 guided 代码与模拟器。
- **[ESP-IDF v5.5 — Secure Boot v2](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/security/secure-boot-v2.html)**：读 “Secure Boot v2 Process / eFuse Usage / Generating Secure Boot Signing Key / Restrictions”；学 RSA-PSS 签名链、公钥摘要与启用限制；关联本章 eFuse 与私钥管理。
- **[ESP-IDF v5.5 — Flash Encryption](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/security/flash-encryption.html)**：读 “Flash Encryption Configuration / Development Mode / Release Mode / OTA Updates”；学 XTS-AES、eFuse 和模式差异；关联发布模式与烧录风险。
- **[ESP-IDF v5.5 — NVS Encryption](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32/api-reference/storage/nvs_encryption.html)**：读 “Overview / NVS Key Partition / Encrypted Read/Write”；学 NVS 的 XTS-AES 密钥分区与初始化 API；关联 NVS 加密和 `nvs_keys`。
- **[The Update Framework (TUF) Specification](https://theupdateframework.github.io/specification/latest/)**：读 “Metadata / Roles / Rollback and Freeze Attacks”；学多角色签名、版本与过期防回滚思路；关联 Ch 11 manifest 与设备端版本策略。

→ [Ch 21 低功耗与掉电可靠性](./21-low-power-power-loss.md)
