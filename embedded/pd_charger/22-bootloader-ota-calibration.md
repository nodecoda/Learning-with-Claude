# Ch 22 — Bootloader、OTA 与校准

> **目标**：理解 PD 充电器 MCU 的双 Bank A/B 启动、trial boot/confirm、连续自检失败回滚、CRC 与签名拒绝坏镜像、校准参数双副本+CRC+序号、产测模式；能运行 `embedded/pd_charger/code/22_bootloader_ota.py` 复现 A v1.0 出厂→B v2.0 trial→confirm、A v3.0 连续 3 次自检失败后第 4 次回滚到 B、bad CRC/sig 被拒、slot1 损坏回退 slot0 并修复、factory 4 项 PASS。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4），本章脚本 [`code/22_bootloader_ota.py`](./code/22_bootloader_ota.py)，只依赖标准库 `hashlib`、`hmac`、`struct`、`zlib`。脚本用内存对象模拟 Flash 与 Bank；真实 MCU 的 OTA 安全启动/签名、Flash 擦写与掉电原子性、产测仪器测量均属于 `guided`，需要硬件与仪器验证。

## 为什么需要这个？

PD 充电器的固件不只是“发几条 PD 消息”。它同时包含：

- **协议与策略**：Source/Sink 角色、PDO/PPS/AVS 表、Request/Accept/PS_RDY 状态机、GoodCRC 重试和 Hard Reset；
- **功率与保护**：VBUS 调压、CC/CV 环路、OVP/OCP/OTP/SCP、热折返、多口功率分配；
- **校准参数**：VBUS/IBUS ADC 的增益与偏置、温度补偿、端口电流限值；这些值错了，保护阈值和功率合同都会偏；
- **产测信息**：序列号、硬件版本、校准结果、产测标志。

量产后修 bug、改 PDO 表、优化热折返，不可能把充电器拆开用调试器逐个刷。OTA 因此是充电器固件的必备能力，但它有三个硬约束：

1. **不能变砖**：升级时用户可能拔线、掉电、看门狗复位，VBUS 也可能仍在输出；任何时刻断电，设备都必须还能启动到可用镜像并回到安全输出状态。
2. **不能刷错**：传输位翻转、截断、旧版本回滚攻击、伪造镜像都可能让设备运行坏固件或恶意固件。
3. **不能把校准和产测搞丢**：校准区被覆盖、序号回退、双副本同时损坏，轻则功率/电流读数不准，重则保护阈值失真；产测标志误触发也可能让出厂设备进入测试模式。

本章的教学脚本把这些问题拆成六个可观察场景：双 Bank、trial boot、回滚、坏镜像拒绝、校准双副本、产测模式。它不实现真实的 Flash 驱动、ECDSA/Ed25519 验签、OTP 公钥和掉电原子元数据；这些在量产中必须补齐，并用硬件实测验证（`guided`）。

## 先建立直觉

### 直觉 1：两个并排的停车位 + 一个只由 Bootloader 改写的“守则”

```text
┌──────────────────────────────────────────────────────────────┐
│ Bootloader（上电先运行，受写保护）                            │
│   1) 读产测 flag？是 -> 进入产测模式，完成后清 flag           │
│   2) 找 TRIAL 槽：校验镜像 -> attempts++ -> 返回该槽试启动    │
│   3) attempts 超过上限 / 校验失败 -> 标记 INVALID，回滚       │
│   4) 没有可用 TRIAL -> 启动 CONFIRMED 槽                      │
├──────────────────────────────────────────────────────────────┤
│ Bank A: [v1.0.0] 出厂时 CONFIRMED；升级后可成为 BACKUP         │
│ Bank B: [v2.0.0] OTA 写入的新镜像，先 TRIAL，确认后才 CONFIRMED│
├──────────────────────────────────────────────────────────────┤
│ 元数据：version / size / crc32 / sig / state / attempts       │
└──────────────────────────────────────────────────────────────┘
```

关键点：**新镜像确认之前，`active` 仍指向旧槽。** 新镜像即使 CRC 和签名都通过，也只能以 `TRIAL` 启动；应用真正跑过自检并调用 `confirm()` 后，Bootloader 才把 `active` 切到新槽。这样“镜像完整但一运行就崩”的情况仍能回滚。

### 直觉 2：trial boot 的三次失败与第 4 次回滚

```text
stage inactive -> state=TRIAL, attempts=0
boot 1/2/3 -> verify OK -> attempts++ -> select TRIAL -> App 自检 FAIL -> reboot
boot 4     -> attempts=4 > 3 -> state=INVALID -> 继续找 CONFIRMED 槽 -> 回滚到 B
```

注意这里的“第 4 次”不是第 4 次 trial：前三次是真正的试启动，第四次是 Bootloader 发现尝试次数已经超过上限，执行回滚。真实实现必须把 `attempts` 写在跳转应用之前，否则应用刚起来就复位，计数永远回到 0，会无限重试同一个坏镜像。

### 直觉 3：校准参数不是一个 8 字节结构，而是双副本 + CRC + 序号

```text
slot0: seq=1, gain=1000, offset=-12, CRC OK
slot1: seq=2, gain=1005, offset= -8, CRC OK  <- 序号更大，优先
slot1 一位翻转 -> CRC 错，跳过 -> read_cal 回退 slot0 (seq=1)
重写 slot1 -> read_cal 恢复 slot1 (seq=2)
```

双副本解决“写到一半掉电”；CRC 解决“残片/位翻转”；序号解决“两个副本都有效时选最新”。三者缺一不可：只有双副本，写入中途可能两个都坏了；只有 CRC，旧副本可能比新副本更新；只有序号，损坏副本可能被当成最新。

### 直觉 4：产测模式是“启动前的特殊分支”，不是普通应用功能

```text
上电 -> factory_flag == 0xFA570001?
  ├─ 是 -> 产测 4 项 -> 记录结果/清 flag -> 下一次正常启动
  └─ 否 -> 正常选槽启动
```

产测模式必须在应用启动前完成，否则应用可能已经打开 VBUS 或初始化 PD 状态机。真实产线还要把测试结果写入校准区/序列号区，并保证测试失败时不误清 flag、不放行出货。

## 核心：运行脚本与真实输出

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/22_bootloader_ota.py
```

本机实测输出（2026-12-23，与 `.scratch/pd_samples/group2.txt` 的 22 段逐行一致）：

```text
== 1. 双 Bank 与 trial boot ==
factory image -> (True, 'staged bank A v1.0.0 TRIAL')
  [BOOT] select A v1.0.0 CONFIRMED
normal boot: (0, 'CONFIRMED') | A:CONFIRMED v1.0.0 try=0 | B:EMPTY | active=A

== 2. OTA 到 B：stage -> trial boot -> selftest -> confirm ==
stage B: (True, 'staged bank B v2.0.0 TRIAL')
  [BOOT] select B v2.0.0 TRIAL attempt=1/3
app selftest PASS -> confirm B
summary: A:BACKUP v1.0.0 try=0 | B:CONFIRMED v2.0.0 try=0 | active=B

== 3. Trial boot 失败回滚（A 连续 3 次自检失败）==
stage A: (True, 'staged bank A v3.0.0 TRIAL')
  [BOOT] select A v3.0.0 TRIAL attempt=1/3
  [APP] A v3.0.0 selftest FAIL (boot 1) -> reboot
  [BOOT] select A v3.0.0 TRIAL attempt=2/3
  [APP] A v3.0.0 selftest FAIL (boot 2) -> reboot
  [BOOT] select A v3.0.0 TRIAL attempt=3/3
  [APP] A v3.0.0 selftest FAIL (boot 3) -> reboot
  [BOOT] bank A trial 4 > 3 -> rollback
  [BOOT] select B v2.0.0 CONFIRMED
  [APP] fallback to B v2.0.0 mode=CONFIRMED
summary: A:INVALID v3.0.0 try=4 | B:CONFIRMED v2.0.0 try=0 | active=B

== 4. 拒绝坏镜像：CRC 错 / 签名错 ==
bad CRC: (False, 'CRC mismatch got=0xE75AFAA0 meta=0xE75AFAA1')
bad sig: (False, 'signature mismatch')
active unchanged: A:INVALID v4.0.0 try=0 | B:CONFIRMED v2.0.0 try=0 | active=B

== 5. 校准参数区：双副本 + CRC + 序号 ==
read cal (both valid): (2, 1005, -8, 1)
  [CAL] slot1 CRC bad -> skip
corrupt slot1 -> fallback: (1, 1000, -12, 0)
repaired slot1: (2, 1005, -8, 1)

== 6. 产测模式（boot flag / 测试点）==
  [FACTORY] magic=0xFA570001 -> production test mode
  [FACTORY] VBUS off         PASS
  [FACTORY] ADC offset       PASS
  [FACTORY] I2C TCPC@0x22    PASS
  [FACTORY] UART loopback    PASS
  [FACTORY] result stored in calibration area; flag cleared
factory boot: (-1, 'FACTORY')
  [BOOT] select B v2.0.0 CONFIRMED
next normal boot: (1, 'CONFIRMED') | A:INVALID v4.0.0 try=0 | B:CONFIRMED v2.0.0 try=0 | active=B

局限：HMAC 为共享密钥演示；量产需非对称验签 + OTP 公钥 + 防回滚版本号 + 元数据双副本/掉电原子提交；bank 切换前应校验 VBus 关闭（PS_RDY 安全边界）。
```

### 逐段读输出

**1）出厂 A v1.0.0 → 正常启动**

- `stage(0, "1.0.0", ...)` 返回 `(True, 'staged bank A v1.0.0 TRIAL')`：镜像写入 A，状态先是 `TRIAL`。
- `confirm(0)` 后，A 变成 `CONFIRMED`，`attempts=0`。
- `normal boot: (0, 'CONFIRMED')` 表示 Bootloader 返回槽 0；摘要 `A:CONFIRMED v1.0.0 try=0 | B:EMPTY | active=A` 说明只有 A 可用。现实中出厂镜像通常直接烧录并标记确认，等价于这个状态。

**2）OTA 到 B：stage → trial → confirm**

- `stage B` 成功后，B 是 `TRIAL`，A 仍是 `CONFIRMED`。
- `boot()` 先选 TRIAL 槽，输出 `[BOOT] select B v2.0.0 TRIAL attempt=1/3`，并把 `attempts` 加到 1。
- 应用自检通过后调用 `confirm(1)`：B 变 `CONFIRMED` 且 `attempts=0`，A 从 `CONFIRMED` 降为 `BACKUP`。最终 `active=B`，旧版本 A 仍保留，供下一次异常时回滚。

**3）A v3.0.0 连续 3 次自检失败，第 4 次回滚到 B**

- 升级时 A 是旧备份槽，新镜像写 A 后为 `TRIAL`。
- 第 1/2/3 次 `boot()` 分别把 `attempts` 记为 1/2/3，返回 A 试启动；脚本用 `[APP] ... selftest FAIL ... -> reboot` 模拟应用未确认就复位，没有调用 `confirm()`。
- 第 4 次 `boot()` 进入 A 的 TRIAL 分支时，`attempts` 先加到 4，满足 `4 > 3`，于是打印 `bank A trial 4 > 3 -> rollback`，把 A 标为 `INVALID`，继续遍历到 B 的 `CONFIRMED`。
- 最终摘要 `A:INVALID v3.0.0 try=4 | B:CONFIRMED v2.0.0 try=0 | active=B`。这就是“连续 3 次自检失败，第 4 次 rollback”。

**4）坏 CRC / 坏签名被拒绝，active 不变**

- `bad CRC: (False, 'CRC mismatch got=0xE75AFAA0 meta=0xE75AFAA1')`：脚本把正确 CRC 的最低 bit 翻转为错误值，`verify()` 重算后得到 `0xE75AFAA0`，元数据里是 `0xE75AFAA1`，两者相差 1 个 bit，立即拒绝。
- `bad sig: (False, 'signature mismatch')`：脚本把签名替换成 16 个 `0`，`hmac.compare_digest()` 失败。
- 两次失败都发生在非活动槽 A（当前 active 是 B），所以 `active unchanged`，B 仍可启动。A 的元数据被标为 `INVALID`，避免以后误选。
- 注意：这里显示 `A:INVALID v4.0.0` 是因为两次坏镜像都写到 A；真实 OTA 流程应保证**永不覆盖当前 active 槽**，且验签失败不产生可启动元数据。

**5）校准双副本 + CRC + 序号**

- 先写入 slot0 `(seq=1, gain=1000, offset=-12)` 和 slot1 `(seq=2, gain=1005, offset=-8)`；两者 CRC 都正确，`read_cal` 选择序号更大的 slot1，输出 `(2, 1005, -8, 1)`。
- 翻转 slot1 第 4 个字节（属于 body）后，CRC 不匹配，打印 `[CAL] slot1 CRC bad -> skip`，回退到 slot0 `(1, 1000, -12, 0)`。
- 重新 `write_cal(slot=1, seq=2, ...)` 后，slot1 再次有效，`read_cal` 恢复返回 `(2, 1005, -8, 1)`。

**6）产测模式 4 项 PASS**

- `bl.factory_flag = 0xFA570001` 后，`boot()` 首先进入 `_factory_test()`，打印 magic，再依次执行 `VBUS off`、`ADC offset`、`I2C TCPC@0x22`、`UART loopback` 四项，全部 `PASS`。
- 测试结果“写入校准区”，`factory_flag` 清零，返回 `(-1, 'FACTORY')`；下一次 `boot()` 回到正常 Bootloader，选择 B `CONFIRMED`。
- 这 4 个 `PASS` 在脚本里是硬编码的 `True`，用于演示流程；真实产测必须实测 VBUS 关断、ADC 零点/增益、TCPC I2C 应答和 UART 环回，并记录仪器结果（`guided`）。

## 底层机制

### 1. 镜像元数据与校验顺序

`verify()` 在 [`embedded/pd_charger/code/22_bootloader_ota.py:43-53`](./code/22_bootloader_ota.py)：

```python
# embedded/pd_charger/code/22_bootloader_ota.py:43-53（节选）
def verify(self, idx: int) -> tuple[bool, str]:
    bank, meta = self.banks[idx], self.banks[idx].meta
    if meta is None or not bank.data:
        return False, "empty bank"
    crc, sig = crc_sig(bank.data)
    if len(bank.data) != meta.size: return False, f"size {len(bank.data)} != {meta.size}"
    if crc != meta.crc32:
        return False, f"CRC mismatch got=0x{crc:08X} meta=0x{meta.crc32:08X}"
    if not hmac.compare_digest(sig, meta.sig):
        return False, "signature mismatch"
    return True, "ok"
```

检查顺序是：空槽 → 长度 → CRC → 签名。先检查长度和 CRC 可以快速拒绝截断/随机损坏；再用 `compare_digest` 做恒定时间比较，避免简单的时序侧信道。这里 `crc_sig()` 使用 `zlib.crc32(data) & 0xFFFFFFFF`，HMAC-SHA256 十六进制摘要只截取前 16 个字符（64 bit）：

```python
# embedded/pd_charger/code/22_bootloader_ota.py:14-20（节选）
OTA_KEY = b"pd-charger-ota-demo-key"
MAX_TRIAL_ATTEMPTS, BANK_CAPACITY = 3, 64 * 1024

def crc_sig(data: bytes) -> tuple[int, str]:
    crc = zlib.crc32(data) & 0xFFFFFFFF
    sig = hmac.new(OTA_KEY, data, hashlib.sha256).hexdigest()[:16]
    return crc, sig
```

这两个细节很重要：

- **CRC 不是签名**：CRC 只能发现随机位翻转/截断，攻击者改完镜像可以重算 CRC；签名解决“来源可信、不可伪造”。
- **HMAC 共享密钥不适合量产安全启动**：`OTA_KEY` 在固件里，攻击者能提取；截断到 64 bit 也降低了安全强度。真实产品应使用 ECDSA/Ed25519（或按平台要求用 RSA）验签，公钥哈希/公钥存放在 OTP/ROM 等不可改写的信任根中，签名覆盖镜像头（版本、长度、哈希）与镜像内容。

### 2. `stage()` 与 `boot()` 的状态转换

`stage()` 在 [`embedded/pd_charger/code/22_bootloader_ota.py:54-70`](./code/22_bootloader_ota.py) 中先检查容量，再计算 CRC/签名，随后写入 `bank.data` 和 `ImageMeta(state="TRIAL")`，最后立即 `verify()`；失败则把状态标成 `INVALID` 并返回错误。它演示了“写入后校验”的基本顺序，但真实 Bootloader 应进一步做到：

1. 只擦写 **inactive** 槽，不碰当前 active；
2. 镜像先写入 staging 区或直接写 inactive 槽，写完后对 Flash 内容做 CRC/哈希校验；
3. 校验通过后，再原子提交元数据（active 不切，只把 `pending`/`TRIAL` 指向新槽）；
4. 如果任何一步掉电，旧 active 仍不变。

`boot()` 的选择顺序在 [`embedded/pd_charger/code/22_bootloader_ota.py:71-100`](./code/22_bootloader_ota.py)：

```python
# embedded/pd_charger/code/22_bootloader_ota.py:76-99（节选，省略打印与 factory 分支）
    trials = [i for i, b in enumerate(self.banks) if b.meta and b.meta.state == "TRIAL"]
    confirmed = [i for i, b in enumerate(self.banks)
                 if b.meta and b.meta.state == "CONFIRMED" and i not in trials]
    for idx in trials + confirmed:
        meta = self.banks[idx].meta
        ok, why = self.verify(idx)
        if not ok:
            meta.state = "INVALID"
            continue
        if meta.state == "TRIAL":
            meta.attempts += 1
            if meta.attempts > MAX_TRIAL_ATTEMPTS:
                meta.state = "INVALID"
                continue
            self.active = idx
            return idx, "TRIAL"
        self.active = idx
        return idx, "CONFIRMED"
```

优先级是 `TRIAL` 先于 `CONFIRMED`。这保证刚升级的新镜像先接受自检；一旦 `attempts` 超限或完整性校验失败，就把该槽标成 `INVALID` 并继续尝试列表中的下一个槽。`confirm()` 则把目标槽设为 `CONFIRMED`、清零 `attempts`，把其他 `CONFIRMED`/`BACKUP` 槽降为 `BACKUP`，并更新 `active`。

真实实现中，“选槽”与“跳转”之间还有一个不可省略的动作：**在跳转前把 `attempts` 持久化**。若先跳转、应用崩溃复位时计数还没写盘，Bootloader 会永远看到 `attempts=0`，无限重试坏镜像。应用确认也不能只写内存变量，必须通过受保护的接口/原子写入落盘。

### 3. 校准参数布局：`<IHh` + CRC

[`embedded/pd_charger/code/22_bootloader_ota.py:121-137`](./code/22_bootloader_ota.py) 的校准写入/读取：

```python
# embedded/pd_charger/code/22_bootloader_ota.py:121-137（节选）
def write_cal(slots: list[bytes], slot: int, seq: int, gain_permille: int,
              offset_ma: int) -> None:
    body = struct.pack("<IHh", seq, gain_permille, offset_ma)
    slots[slot] = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)

def read_cal(slots: list[bytes]) -> tuple[int, int, int, int] | None:
    best = None
    for i, blob in enumerate(slots):
        if len(blob) != 12: continue
        body, crc = blob[:8], int.from_bytes(blob[8:], "little")
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
            print(f"  [CAL] slot{i} CRC bad -> skip")
            continue
        seq, gain, offset = struct.unpack("<IHh", body)
        if best is None or seq > best[0]:
            best = (seq, gain, offset, i)
    return best
```

12 字节布局如下（全部小端）：

| 偏移 | 大小 | 字段 | 类型/含义 |
|---:|---:|---|---|
| 0–3 | 4B | `seq` | `uint32`，只增序号；越大越新 |
| 4–5 | 2B | `gain_permille` | `uint16`，千分比增益（1000=1.000） |
| 6–7 | 2B | `offset_ma` | `int16`，电流偏置，单位 mA |
| 8–11 | 4B | `crc32` | 前 8 字节（body）的 CRC-32 |

读取时先检查长度必须为 12，再验证 body CRC；CRC 错就跳过并打印 `[CAL] slot1 CRC bad -> skip`，有效副本中选 `seq` 最大者。它同时解决了三个问题：

- **掉电撕裂**：正在写的 slot 可能半新半旧，CRC 会失败，另一个 slot 仍可用；
- **陈旧副本**：写完新 slot 后旧 slot 仍然有效，用 `seq` 选最新；
- **可修复性**：检测到坏副本后，重新写入即可恢复双副本冗余。

真实产品的校准区还要考虑 Flash 页对齐、写前擦除、ECC、磨损均衡、布局版本号/魔数、写保护，以及是否需要签名/访问控制；序号绕回也要有策略。若校准参数会影响保护阈值，应该把它纳入功能安全/信息安全评审，不能只靠 CRC 防恶意篡改。

### 4. 产测模式与启动 flag

`factory_flag == 0xFA570001` 是教学用的 magic。真实产品通常把产测请求放在：

- 专用测试点/GPIO 组合；
- 受保护的 NVM flag；
- 串口/诊断命令（带认证和超时）；
- 首次上电且校准区为空的流程。

产测流程必须满足：**VBUS 关闭并确认放电** → 测 ADC 零点/增益（可用已知电压/电流源）→ 检查 TCPC I2C 地址/寄存器 → UART/TX/RX 环回 → 记录结果与序列号 → 清 flag → 复位。脚本的 `_factory_test()` 只是把四项写成 `True` 来演示输出格式，真实测量不能硬编码 PASS（`guided`）。

### 5. 充电器场景的 VBUS 安全边界

OTA 不是纯软件行为。对 PD 充电器，更新期间必须切到安全状态：

```text
正常供电（可能 20V/3.25A）
  -> 收到升级请求 / 进入更新流程
  -> 结束或暂停 PD 合同，关闭 VBUS 开关，确认输出放电到安全电压
  -> 只写 inactive Bank，校验 CRC/签名
  -> 原子提交 pending/TRIAL，复位
  -> Bootloader trial boot -> App 自检 -> confirm
  -> 重新按默认 5V 启动 PD，必要时重新协商
```

“逻辑上把 PDO 设为 0”不等于 VBUS 已关闭；必须核对功率级使能、VBUS 放电和硬件保护。真实产品还应在 VBUS 未安全关断时拒绝擦写或切 Bank，并把此约束做成硬件/驱动层互锁，而不是只靠上层状态机自觉。脚本最后一行明确提醒了这一点，但模型本身没有实现 VBUS 联锁，属于 `guided` 验证项。

## 进一步用法

### 1. 把教学脚本扩展成“可验证的 OTA 状态机”

脚本的 `Bootloader` 已经具备最小状态：`TRIAL`、`CONFIRMED`、`BACKUP`、`INVALID`、`active`、`attempts`。可以按下面顺序扩展，每步都保留可回归输出：

1. **加防回滚**：在 `ImageMeta` 增加 `version_tuple` 或签名头里的单调版本；`stage()` 拒绝 `new_version <= active_version`。回滚（Bootloader 切回旧槽）与“降级安装”要分开：前者允许，后者拒绝。
2. **加双元数据副本**：把 `active/TRIAL/attempts` 存成两份带 CRC/序号的记录，启动时选最新有效副本；模拟在提交元数据时断电，验证仍能回到旧 active。
3. **加真实签名接口**：把 `hmac` 换成 `cryptography`/硬件安全模块的 ECDSA 或 Ed25519 验证；签名输入覆盖版本、长度、镜像哈希和元数据。注意不要在 MCU 上加载私钥，设备只保存公钥/公钥哈希。
4. **加 `pending` 与 `confirmed` 的分离**：脚本用 `state == "TRIAL"` 同时表达“已提交、待试启动”；量产可显式存 `pending_slot`、`boot_attempts`、`confirmed_slot`，启动流程更清晰。
5. **加应用确认的持久化接口**：`confirm()` 只在应用完成自检后调用；模拟“自检失败不调用 confirm + 看门狗复位”，验证第 4 次回滚。
6. **加版本/硬件兼容检查**：镜像头带 `hw_rev` 与 `min_bootloader`；不匹配时在擦写前拒绝。

### 2. 从教学到量产的补齐清单

| 教学脚本 | 量产要求 | 为什么 |
|---|---|---|
| 内存 `Bank` 对象 | 双 Bank Flash 分区 + 擦写驱动 | 掉电/坏块/擦写寿命必须真实处理 |
| `zlib.crc32` + HMAC 截断 64 bit | SHA-256/CRC + ECDSA/Ed25519 验签 | HMAC 密钥可提取；非对称签名才抗伪造 |
| `OTA_KEY` 硬编码 | OTP/ROM 公钥哈希、密钥轮换/吊销 | 防替换公钥、支持生命周期管理 |
| `attempts` 在内存 | 跳转前持久化 + 双副本元数据 | 复位不能丢计数，提交要原子 |
| 无版本比较 | 签名覆盖版本 + 单调计数器/OTP | 防回滚攻击，不能只靠字符串比较 |
| 产测 4 项写死 PASS | 仪器实测 + 结果落盘 + 失败不放行 | 产线必须证明 VBUS/ADC/I2C/UART 真正常 |
| 无 VBUS 联锁 | 关 VBUS、放电确认、硬件互锁 | 防止边输出边刷写/切槽造成安全风险 |

### 3. `guided`：真实硬件验证步骤

- 在目标 MCU 上划分 Bootloader、Bank A、Bank B、元数据双页、校准双页；确认链接脚本、向量表偏移和跳转地址。
- 用调试器/编程器在 `stage` 写入、元数据提交、跳转前、应用确认前分别强制断电；每次复位后检查是否仍能启动旧 active 或回滚。
- 用示波器/逻辑分析仪确认 OTA 开始前 VBUS 已关断并放电到安全电压，Bank 切换期间没有输出毛刺。
- 用真实密钥链验证：正确签名通过、改 1 bit 拒绝、换公钥拒绝、旧版本拒绝、签名头版本/长度被改拒绝。
- 在产测夹具上实测 VBUS off、ADC offset/gain、TCPC I2C@0x22、UART loopback；记录每台设备的校准值、序列号、测试时间与结果。

这些步骤不能由 Python 内存模型替代，必须在样机、仪器和产线夹具上完成（`guided`）。

## 对比表

| 机制/方案 | 优点 | 代价/限制 | 适用场景 |
|---|---|---|---|
| 单 Bank + 恢复模式 | Flash 省一半，结构简单 | 擦写当前镜像时掉电可能变砖；恢复模式能力有限 | 成本极敏感、可拆机/可救砖的产品 |
| 双 Bank A/B | 旧镜像始终可启动，支持后台写、确认后切换 | Flash 翻倍，需元数据/版本/回滚管理 | PD 充电器等要求高可用 OTA 的 MCU |
| 仅 CRC32 | 快、代码小，能抓随机损坏/截断 | 不抗恶意篡改；攻击者可重算 | 片内传输校验、与签名配合 |
| CRC + HMAC 共享密钥（本章） | 代码短，能演示“先验证再写入”和坏签名拒绝 | 密钥在设备内可提取；64 bit 截断偏弱 | 教学、单元测试，不可量产安全启动 |
| CRC/哈希 + ECDSA/Ed25519 | 来源可信、不可伪造，公钥可放 OTP | 验签耗时、密钥管理/吊销/版本头复杂 | 量产安全启动、法规/网络安全要求 |
| 单副本校准 | 简单、占 Flash 少 | 写到一半掉电/位翻转即丢失 | 不关键、可重新标定的参数 |
| 双副本 + CRC + 序号（本章） | 掉电可回退，能检测损坏并选最新 | 需要写入顺序、序号和修复策略 | VBUS/IBUS 校准、保护阈值、产测参数 |
| 产测 flag 启动分支 | 产测不依赖应用，流程可控 | flag 管理/超时/失败处理要严谨 | 出厂校准、I2C/ADC/UART 检查 |
| 产测命令/测试点 | 不需要 NVM flag，产线可控 | 需要夹具/权限/防误触 | 研发调试、售后诊断、自动产线 |

## 踩雷集锦

1. **“先把当前 App 擦掉，再写新镜像” → 极易变砖。** 当前唯一可启动槽被擦后，任何掉电/复位都可能没有可用镜像。A/B 必须先写 inactive 槽，确认前 active 不变。
2. **“签名校验放在切 active 之后” → 已经晚了。** 验签必须在擦写/提交/跳转之前完成；只靠应用启动后自检，会让坏镜像先跑起来，甚至来不及回滚。
3. **“HMAC 跑通就能量产安全启动” → 错。** 本章 HMAC 密钥硬编码且截断到 64 bit，只适合演示；量产需要非对称签名、OTP/ROM 公钥信任根、防回滚和密钥生命周期管理。
4. **“`attempts` 跳转后再写盘也行” → 错。** 应用崩溃/看门狗复位可能发生在写盘前；计数必须在跳转前持久化，否则无限试启动，永远不会触发第 4 次回滚。
5. **“校准双副本都有效就一定选新值” → 不一定。** 必须结合 CRC 和序号：CRC 过滤撕裂/损坏，序号选最新；只用序号会把损坏副本当最新。
6. **“CRC 通过就说明校准没被篡改” → 错。** CRC 只检错，不防恶意重算；如果校准影响安全/保护，应按威胁模型考虑签名或访问控制。
7. **“OTA 时 VBUS 还输出也没关系” → 危险。** 更新期间应结束/暂停合同、关闭 VBUS 并确认放电，Bank 切换与输出使能要有硬件互锁；否则可能出现输出毛刺、保护误动作或带载复位。
8. **“产测 4 项 PASS 就是实测通过” → 错。** 脚本里 4 个布尔值写死为 `True`；真实产测必须用仪器/夹具测量并记录，失败不得清 flag、不得放行。

## 进阶

- **安全启动链**：ROM → Bootloader → App 逐级验签；Bootloader 只信任 OTP/ROM 中的公钥哈希，应用镜像头包含版本、长度、镜像哈希、硬件版本和签名。考虑密钥轮换、吊销与防降级。
- **防回滚**：把单调版本号/计数器存入 OTP 或受保护 NVM；签名覆盖版本号；区分“故障回滚到旧槽”与“用户/攻击者主动安装旧版本”。后者应拒绝，前者由 Bootloader 内部完成。
- **掉电原子元数据**：元数据双副本 + CRC + 序号 + commit 记录；在每次擦除/写入/提交/跳转前注入掉电，验证任意时刻复位后都能选出一个有效槽。真实 Flash 还要处理页边界、写放大和 ECC。
- **差分/压缩 OTA**：差分包可减少传输时间，但必须绑定基线版本与签名，失败仍回滚到完整旧镜像；不要把“差分失败”变成“无镜像可启动”。
- **看门狗与升级窗口**：OTA 下载/擦写可能耗时数秒到数十秒，需合理喂狗、分块处理、防止长临界区阻塞 PD 中断；升级期间禁用输出，避免影响用户设备。
- **产测与校准自动化**：把 ADC 增益/偏置、VBUS/IBUS、温度、TCPC I2C、UART 环回、序列号写入做成夹具流程；每个结果带时间戳、量具编号和上下限，失败可追溯。
- **`guided` 硬件实验**：在真实 Cortex-M 开发板上实现双 Bank + 持久化 trial 计数 + 真实 ECDSA/Ed25519 验签；用示波器确认 VBUS 安全关断；用调试器在 Flash 写入中途强制复位，验证能回到旧槽。

## 动手练习

1. 运行脚本，把六段输出分别映射到 `TRIAL`、`CONFIRMED`、`BACKUP`、`INVALID`、`active`、`attempts` 六个状态字段，并画出 A/B 的时间线。
2. 在临时副本中把 `MAX_TRIAL_ATTEMPTS` 从 3 改为 2，重跑并解释为什么变成第 3 次 `boot()` 就回滚（预期出现 `trial 3 > 2 -> rollback`）。
3. 把 `bad CRC` 的注入从 `crc ^= 0x1` 改成翻转另一 bit，记录 `got` 与 `meta` 的差异，说明为什么 CRC 能发现单 bit 错误但不能证明来源可信。
4. 修改校准实验，改为破坏 slot0 而不是 slot1，观察 `read_cal` 是否选择 slot1 的 `seq=2`；再思考如果 slot0 被写成 `seq=99` 但 CRC 错，为什么不能采信。
5. 给 `stage()` 加一个最小防回滚检查：如果新 `version` 不高于当前 active 版本则拒绝；用 v1.0→v2.0→v1.5 三次调用验证，并说明“回滚槽”和“安装旧版本”的区别。
6. （`guided`）在真实 MCU 上实现 A/B 分区和原子元数据，在写 Flash 中途断电；用调试器/串口记录每次复位后的 active、trial 次数和回滚结果，并保存日志。
7. （`guided`）在样机上把 VBUS 接到电子负载，OTA 开始时用示波器确认 VBUS 已关断并放电；尝试在 VBUS 未关断时触发刷写，验证硬件/驱动互锁会拒绝。

## 本章重点整理

- 双 Bank A/B：新镜像只写 inactive 槽；`active` 在 `confirm()` 前不切换；旧槽保留为 `BACKUP`。
- trial boot：`boot()` 先选 `TRIAL` 再选 `CONFIRMED`；每次试启动把 `attempts` 加 1；连续 3 次失败后，第 4 次进入回滚（`4 > 3`），把坏槽标 `INVALID` 并启动旧 `CONFIRMED` 槽。
- 坏镜像拒绝：CRC 错输出 `got=0xE75AFAA0 meta=0xE75AFAA1`；坏签名输出 `signature mismatch`；非活动槽失效时 active 不变。
- CRC 检错，签名认证；本章 HMAC-SHA256 共享密钥且截断到 64 bit，仅用于演示。量产需 ECDSA/Ed25519、OTP/ROM 公钥信任根、防回滚、签名覆盖版本/长度/哈希。
- 校准参数为 12 字节：`seq(u32) + gain_permille(u16) + offset_ma(i16) + crc32(u32)`，全部小端；双副本 + CRC + 序号，slot1 损坏回退 slot0，重写后修复。
- 产测模式由 `factory_flag=0xFA570001` 触发；脚本展示 `VBUS off`、`ADC offset`、`I2C TCPC@0x22`、`UART loopback` 四项 PASS，但真实 PASS 必须由仪器测量（`guided`）。
- 充电器 OTA 的安全边界：更新前关闭 VBUS 并确认放电；Bank 切换/刷写需硬件互锁；元数据提交必须掉电原子；真实 OTA 安全启动和产测为 `guided`。

## 自我检核

- [ ] 能画出双 Bank + Bootloader + 元数据的结构图，并说明 `active`、`TRIAL`、`CONFIRMED`、`BACKUP`、`attempts` 的变化。
- [ ] 能解释为什么 A v3.0 连续 3 次自检失败后，第 4 次 `boot()` 才回滚，以及 `attempts` 为什么必须在跳转前持久化。
- [ ] 能解释 `bad CRC: got=0xE75AFAA0 meta=0xE75AFAA1` 的含义，并说明 CRC 与签名各自防什么。
- [ ] 能说出 HMAC 演示不能用于量产安全启动的三个原因，并列出量产替代方案。
- [ ] 能写出校准结构的字节布局，解释双副本、CRC、序号各自解决什么问题。
- [ ] 能解释产测模式为什么要放在应用启动前，以及真实产测 4 项应如何测量。
- [ ] 能说明 OTA 期间 VBUS 安全边界和掉电原子元数据的最低要求。
- [ ] 能设计一个掉电注入测试矩阵，覆盖 stage、commit、跳转前、应用确认前四个窗口。

## 延伸阅读

- **[Android A/B (Seamless) System Updates](https://source.android.com/docs/core/ota/ab)** — Android 官方文档
  - **读哪里**：A/B 槽、`boot_control`、更新流程、启动标记与回滚。
  - **为什么读**：把本章的双 Bank、trial/confirm、回滚放到工业界成熟的 A/B 更新模型里对照。
- **[RAUC Documentation](https://rauc.readthedocs.io/en/latest/)** — RAUC 官方文档
  - **读哪里**：bundle、签名验证、槽与启动计数、安装/激活流程。
  - **为什么读**：理解嵌入式 Linux 更新框架如何处理签名、slot 和失败恢复，与本课 MCU Bootloader 概念互通。
- **[MCUboot Documentation](https://docs.mcuboot.com/)** — MCUboot 官方文档
  - **读哪里**：image trailer、swap/overwrite 模式、确认与回滚、签名/哈希保护。
  - **为什么读**：MCUboot 是 MCU 上常见的安全 Bootloader，可直接对照本章的 `TRIAL`/`CONFIRMED` 与元数据设计。
- **[USB-IF USB Charger (USB PD) 页面](https://www.usb.org/usb-charger-pd)** — USB-IF
  - **读哪里**：PD 规范入口、充电器/供电设备相关文档与合规资料。
  - **为什么读**：把 OTA 期间的 VBUS 安全、PD 合同和电源输出约束放回 USB PD 产品背景。
- **《Making Embedded Systems》** — Elecia White（O'Reilly，2nd ed. 2023）
  - **读哪里**：启动、存储/NVM、调试、看门狗、可靠性与工程习惯章节。
  - **为什么读**：补足“从能跑的脚本到能量产固件”的工程判断，尤其是掉电与现场恢复。

> 下一章从“升级后怎么启动”转到“线上到底发生了什么”：用协议分析仪 trace 解析 PD 消息、CRC、GoodCRC、超时和重试。

## 下一章

→ [Ch 23 协议分析仪与 CC trace 解析](./23-protocol-analyzer-trace.md)
