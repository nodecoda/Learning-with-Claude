# 练习 D — 校准、BIST 与 OTA 故障注入

> **目标**：把 Ch 09、24、25、27、28、32 拼成一台可运行的雷达 ECU 仿真：从 EOL 校准数据加载、POST/BIST、运行期温度漂移与故障注入，到 DTC 去抖/读写/清除，再到 OTA A/B 分区、掉电恢复与坏签名回滚。完成后你能用状态迁移、DTC 状态字节和持久化证据证明系统在故障下进入了正确的安全状态。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4，pytest 9.2.0）。参考实现只用 Python 标准库；纯仿真，无雷达硬件与 HSM。真实 MCU、硬件看门狗、flash 掉电和 HSM 验签标为 `guided`。

## 背景与动机

一台雷达 ECU 的寿命不是“上电出点云”这么简单：

```text
EOL 下线校准
  └─▶ 校准记录写 A/B NVM（版本 + 温度参考 + 系数 + CRC）
        └─▶ 上电：读校准（坏 bank 回退）
              └─▶ POST/BIST：memory / registers / ADC / RF（长测试喂狗）
                    └─▶ RUN：帧处理 + 温度补偿
                          ├─▶ 温度超限（非关键）→ 去抖 → DEGRADED + DTC
                          ├─▶ 通道增益掉（关键）→ 去抖 → SAFE_STATE + DTC
                          └─▶ 诊断 0x19 读 DTC / 0x14 清 DTC（不能解除实时隔离）
                                └─▶ OTA：验签 → 写非活动槽 → 回读 → pending
                                      ├─▶ trial boot 成功 → 切换 active
                                      ├─▶ 下载/提交/试启动掉电 → 旧槽可启动
                                      └─▶ 坏签名 / 降级 / 连续试启动失败 → 拒绝或回滚
```

现实里，售后返件最怕两件事：一是故障发生了但 ECU 没有记录，二是记录了故障却继续输出不可信目标。OTA 也一样：升级包能下载不等于能启动，能启动不等于确认后不会回滚。这个练习故意把这两条链路放进同一个状态机，让你必须同时处理“证据”和“隔离”。

前置知识：校准记录与温度补偿见 [Ch 09](./09-radar-calibration.md)；A/B 元数据与 trial boot 见 [Ch 24](./24-ota-and-bootloader.md)；DTC 状态字节与去抖见 [Ch 25](./25-diagnostics-and-fault-management.md)；POST/BIST 与看门狗见 [Ch 27](./27-bist-and-self-test.md)；安全状态、防回滚与信任根见 [Ch 28](./28-functional-safety-and-security.md)；模块职责划分见 [Ch 32](./32-radar-soc-firmware-engineering.md)。

## 任务规格

### 输入、输出与模块边界

你要实现的公开接口与 `code/practice_d_ecu.py` 对齐：

| 模块 | 必须提供的接口 | 作用 |
|---|---|---|
| `CalibrationStore` | `write(rec, target=None)`、`read() -> (rec, bank)`、`corrupt(bank)` | A/B 校准 bank，校验 magic/schema/CRC，坏活动 bank 自动回退 |
| `PowerOnSelfTest` | `run() -> BistReport` | 顺序执行 memory → registers → ADC → RF，返回每项结果与喂狗次数 |
| `FaultManager` | `start_operation_cycle()`、`sample(name, failed, ctx)`、`finish_cycle()`、`raise_fault()`、`read_dtcs(mask)`、`clear_dtcs()` | 去抖、DTC 状态字节、冻结帧、安全状态联动 |
| `OtaManager` | `download(pkg, crash_stage=None)`、`boot(healthy, crash_stage=None)`、`describe()` | A/B 分区、验签、防降级、pending 提交、trial 计数与回滚 |
| `RadarEcu` | `start()`、`run_operation(...)`、`read_dtcs()`、`clear_dtcs()`、`stop()` | 把校准、BIST、运行故障与诊断串成顶层状态机 |

命令行入口：

```bash
PY=.scratch/radar-env/bin/python
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario normal-boot
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario calibration-fault
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario bist-fault
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario runtime-fault
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario ota-success
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario ota-bad-signature
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario ota-power-loss
$PY embedded/mmwave_radar/code/practice_d_ecu.py --scenario all
```

固定格式：

- **校准记录**：`b"RCAL"`（4 B）+ schema（`<H`，固定 1）+ 规范 JSON payload + CRC32（`<I`，覆盖前 6 B 与 payload）。payload 含 `cal_version/temp_ref_c/range_scale/range_bias_m/phase_slope_deg_per_c/channels/gain_corr`。`channels` 固定 8，`range_scale` 限制在 `[0.95, 1.05]`，`abs(range_bias_m) <= 2.0`。
- **OTA 包**：`body_len`（`>I`，4 B）+ `version.encode("ascii") + b"\x00" + image` + 32 B HMAC-SHA256 tag。包大小上限 `4096 B`；`version` 用点分十进制比较，必须严格大于当前 active 版本。
- **故障注入**：`FaultConfig(adc_stuck, rf_pll_unlock, ambient_temp_c)` 控制启动期故障；`RadarEcu.run_operation(frames, temp_c, overtemp_at, channel_fault_at)` 控制运行期故障注入帧。
- **输出**：`RadarEcu.events` 是 `(tick_ms, state, message)` 列表；`read_dtcs()` 返回 `(code, status, active)`；`OtaManager.trace` 记录 `verify → erase → transfer → check → commit` 顺序；`describe()` 输出 active/pending/attempts。

### 状态机

顶层 ECU 状态机：

```text
POWER_ON → CAL_LOAD ──(无有效 bank)──────────────▶ SAFE_STATE
               │
               ▼
          POST_BIST ──(ADC/RF BIST 失败或 WDT)────▶ SAFE_STATE
               │
               ▼
             RUN ──(非关键故障去抖/确认)──────────▶ DEGRADED
               │                                      │
               └──(关键故障去抖/确认)────────────────▶ SAFE_STATE
                                                      │
任意非 SAFE 状态 ──(key-off)─────────────────────────▶ SHUTDOWN
```

OTA 状态机：

```text
IDLE ──verify fail──────────────▶ IDLE（不擦除、不写，旧 active 可启动）
  │
  ├─verify ok/版本更高/尺寸合法─▶ DOWNLOADING(tmp) ─▶ STAGED(slot)
  │                                      │掉电              │掉电
  │                                      ▼                  ▼
  │                              旧 active 可启动      旧 active 可启动
  │                                                     │
  └──────────────────────────────────────────────▶ PENDING(meta) ──trial boot
                                                          │            │
                                                          │            ├─healthy→CONFIRMED(active=新槽)
                                                          │            ├─crash→attempts 已持久化，重启继续
                                                          │            └─失败达到上限/镜像损坏→ROLLBACK(旧槽)
                                                          └─pending 前掉电→旧 active 可启动
```

### 必须覆盖的 6 类场景

| # | 场景 | 注入/输入 | 必须观察到的结果 |
|---|---|---|---|
| 1 | 正常启动 | 有效校准 A、ADC/RF 正常 | `CAL_LOAD → POST_BIST → RUN`，`radar_available=True`，无 DTC |
| 2 | 校准数据缺失/损坏 | 两 bank 都缺失；或活动 bank CRC 坏、备份好 | 缺失→`SAFE_STATE`+`U0301`；活动坏→回退备份并继续启动 |
| 3 | RF/ADC BIST 失败 | `adc_stuck=True` 或 `rf_pll_unlock=True` | 停在 `POST_BIST → SAFE_STATE`，不进入 `RUN`，DTC 为 `C1002`/`C1003` |
| 4 | 运行中温度/通道故障 | 温度超限或通道增益掉，连续多帧注入 | 前 2 帧不置 DTC；第 3 帧成熟后去抖通过，周期结束确认 DTC；温度→`DEGRADED`，通道→`SAFE_STATE` |
| 5 | OTA 正常升级 | 合法 `1.1.0` 包 | 写非活动 B → pending → trial boot 健康 → active 切到 B，pending 清空 |
| 6 | OTA 断电或坏签名回滚 | 下载/写槽/提交后掉电；试启动掉电；坏签名；槽损坏 | 坏签名拒绝且不写旧槽；掉电后旧槽可启动；试启动失败达 3 次或镜像损坏→回滚旧槽 |

### 判定标准与容错约束

- **校准是准入门槛**：magic、schema、CRC、通道数与系数范围任一不合法都拒绝。活动 bank 无效时先尝试备份并记录 `fallback`；两个都无效则 `SAFE_STATE`，禁止 RF 初始化。
- **BIST 顺序不可乱**：memory → registers → ADC → RF；14 ms 总预算里看门狗超时 8 ms，必须按 4 ms 节奏喂狗（实测喂 3 次）。任一失败立即停测并置 DTC，不再进入后续测试和 `RUN`。
- **去抖与确认分离**：`sample()` 累计连续失败样本，`finish_cycle()` 确认 pending/confirmed DTC；单帧毛刺不得改变状态位。故障愈合计数与故障成熟计数分开配置。
- **DTC 清除不等于隔离解除**：`clear_dtcs()` 返回 `0x54`，把 DTC 状态位复位为 `0x50` 并清冻结帧，但必须保留 `fault_active`/去抖状态。物理故障仍在时，`safety` 必须仍是 `DEGRADED` 或 `SAFE_STATE`。
- **OTA 写入顺序**：验签/防降级/尺寸检查在最前面；只写非活动槽；内容 `fsync` 后回读 CRC32+SHA-256；最后用临时文件 + `fsync` + `replace` 原子提交 `pending` 元数据。坏签名不得擦除或写入。
- **trial boot 计数先落盘**：跳转新镜像前 `attempts += 1` 并持久化；达到 `max_attempts=3` 后在下次启动回滚，清理坏槽元数据与文件。累计失败次数必须跨掉电保持。
- **测试隔离**：测试只用内存存储或 pytest `tmp_path`，不得在仓库目录留下槽文件、元数据或 `.tmp`。真实 HSM、flash 掉电与看门狗硬件行为不在本仿真范围内（`guided`）。
- **教学密码学边界**：HMAC-SHA256 只演示“先验签再写”的顺序与密钥错误拒绝，不能替代量产非对称签名 + OTA 公钥哈希烧录 OTP/HSM + 单调版本计数器。

## 期望输出示例

以下均为 `code/practice_d_ecu.py` 的实际运行输出节选（`--scenario all` 可看全量）。

```text
== 场景 1：正常启动（校准 A/B -> POST/BIST -> RUN）==
   0 ms [CAL_LOAD  ] cal v3 loaded from bank A; temp_ref=25C
   0 ms [POST_BIST ] BIST rf: PASS | pll=locked chirps=24 tx_power=12.5 dBm
   0 ms [RUN       ] POST_BIST->RUN | wdt_feeds=3; radar available
   0 ms [RUN       ] run frames=2 temp=45C phase_comp=+1.20deg
  20 ms [RUN       ] frame 0: temp=45C points=8 state=RUN
final: state=SHUTDOWN available=True frames=2 dtcs=[]
```

```text
missing: SAFE_STATE ['U0301']
corrupt-active: RUN bank_events= ['fallback B->A']
adc-stuck: state=SAFE_STATE available=False dtc=['C1002'] expected=C1002
rf-pll: state=SAFE_STATE available=False dtc=['C1003'] expected=C1003
```

```text
overtemp: {'state': 'DEGRADED', 'safety': 'DEGRADED', 'frames_emitted': 6} dtc= ['C1005(OVERTEMP) status=0xAF[TF,TFTOC,PDTC,CDTC,TFSLC,WIR] active=True']
clear 0x14 -> 54 safety_after_clear= DEGRADED live_active= True freeze_frame_after_clear= None
channel: {'state': 'SAFE_STATE', 'safety': 'SAFE_STATE', 'frames_emitted': 4} dtc= ['C1006(CHANNEL_GAIN_DROP) status=0xAF[TF,TFTOC,PDTC,CDTC,TFSLC,WIR] active=True']
 100 ms [SAFE_STATE] RUN->SAFE_STATE | frame 4: critical fault; stop TX and output invalid
```

```text
== 场景 5：OTA 正常升级 A(1.0.0) -> B(1.1.0) ==
trace   : verify signature ok -> 0x34 requestDownload size=39 max_chunk=32 -> 0x31 eraseRoutine slot=B -> 0x36 transferData chunk1(32B) -> 0x36 transferData chunk2(7B) -> 0x31 checkMemory crc32=0xA8D97B7D -> commit pending slot=B version=1.1.0
pre-boot: active=A(1.0.0) B=1.1.0 pending=B(1.1.0),attempts=0/3
trial   : {'result': 'confirmed', 'active': 'B', 'version': '1.1.0'}
final   : active=B(1.1.0) A=1.0.0 pending=None
== 场景 6a：坏签名拒绝，旧版本仍可启动 ==
rejected: signature verification failed
trace   : ['verify signature: FAILED (no erase, no write)']
boot    : {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
== 场景 6b：下载中掉电与 trial 失败回滚 ==
power_loss: mid_download trace_tail= ['0x31 eraseRoutine slot=B', '0x36 transferData chunk1(32B)']
after_reset: active=A(1.0.0) B=empty pending=None boot= {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
boot3   : {'result': 'rollback', 'active': 'A', 'reason': 'trial attempts exhausted (3/3)'}
final   : active=A(1.0.0) B=empty pending=None boot= {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
```

## 边界输入

| 边界输入 | 预期行为 |
|---|---|
| A/B 校准都缺失或 CRC 都坏 | `SAFE_STATE`，DTC `U0301`，不得进入 POST/RF 初始化 |
| 活动 bank 坏、备份 bank 好 | 自动 `fallback` 到备份，记录事件，继续启动 |
| 校准 schema≠1、通道数≠8、系数非有限/越界 | `CalibrationError`，拒绝加载，不把坏系数用于补偿 |
| ADC 斜坡卡码、RF PLL 不锁 | 分别 DTC `C1002`/`C1003`，`radar_available=False` |
| 运行期只故障 1–2 帧后恢复 | 去抖清零，不置 DTC，安全状态不变 |
| 非关键温度故障持续 3 帧 | 周期结束后 `DEGRADED` + `C1005`，可继续输出降级标志 |
| 关键通道故障持续 3 帧 | 进入 `SAFE_STATE`，停止发点云，`C1006` confirmed |
| 物理故障仍在时执行 0x14 | 返回 `0x54`、清冻结帧，但 `fault_active` 与隔离状态保留 |
| OTA 同版本/低版本 | 返回 anti-downgrade 错误，不写槽、不改 pending |
| 坏签名/长度不符/空镜像 | 验签阶段拒绝，不擦除、不写槽，旧版本可启动 |
| 下载中/写槽后/提交后/试启动掉电 | 旧 active 可启动或 pending 可恢复；尝试计数跨掉电保留 |
| 3 次 trial 失败或 staged 镜像位翻转 | 回滚旧槽，清 pending 与坏槽元数据/文件 |

## 如果你卡住了

1. **把“诊断记忆”和“实时隔离”分开建模**：DTC 状态字节是证据，`fault_active` 才是当前物理故障。先画清楚 0x14 清除后哪些字段归零、哪些字段必须保留。
2. **先写失败用例再写提交顺序**：在 `download()` 的每个阶段抛出 `PowerLoss`，问自己“此时重启后 `active`、`pending`、slot 文件分别是什么”。答案不顺，说明写入顺序或 `fsync` 位置错了。
3. **去抖不要和周期确认混在一起**：`sample()` 只累计连续失败/愈合；`finish_cycle()` 才把 pending 升级为 confirmed。否则单次异常就会污染 DTC。
4. **校准校验按“信封 → schema → payload → 业务范围”分层**：先看 magic/长度，再看 CRC，再解析 JSON，最后检查通道数和系数范围。顺序错了会把损坏数据当成合法记录。
5. **trial 计数要在跳转前落盘**：把 `attempts += 1; persist()` 放在镜像完整性校验和模拟启动之前，再构造“试启动中掉电”的测试验证计数没有丢。

## 实作步骤建议

### Step 1：校准记录与 A/B store

实现 `CalibrationRecord.to_bytes/from_bytes` 和 `CalibrationStore`；先跑缺失、活动 CRC 坏回退、双坏三个用例，确认 `read()` 只返回通过校验的记录。

### Step 2：POST/BIST 与故障台账

实现 `PowerOnSelfTest` 的四项顺序测试与看门狗喂狗计数，再实现 `FaultManager` 的状态字节、去抖、周期确认、冻结帧与 `read_dtcs/clear_dtcs`。

### Step 3：运行故障与安全状态

在 `RadarEcu` 中串起 `CAL_LOAD → POST_BIST → RUN`，注入温度与通道故障，验证去抖前不置 DTC、成熟后 `DEGRADED`/`SAFE_STATE` 分支正确。

### Step 4：OTA A/B 与原子提交

实现 `verify_package`、非活动槽下载、回读 CRC/SHA-256、`pending` 原子持久化、trial 计数和回滚；给每个持久化边界加 `PowerLoss` 注入点。

### Step 5：CLI、pytest 与证据整理

补齐 `--scenario` 七个场景，用 pytest 覆盖正常、缺失、BIST、去抖、DTC 清除、OTA 成功/掉电/坏签名/降级，最后把真实命令和输出写进报告。

## 完整参考解答

**写完再看！不要偷看**，否则学不到东西。

<details>
<summary>点开参考实现（完整可运行核心版）</summary>

```python
# 完整核心参考实现（纯标准库；带完整 CLI/测试的版本见 code/practice_d_ecu.py）
from __future__ import annotations
import argparse, hashlib, hmac, json, math, os, struct, tempfile, zlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
KEY = b"practice-d-demo-key-not-for-production"
TF, TFTOC, PDTC, CDTC = 0x01, 0x02, 0x04, 0x08
TNCSLC, TFSLC, TNCTOC, WIR = 0x10, 0x20, 0x40, 0x80
class CalibrationError(RuntimeError): pass
class OtaError(RuntimeError): pass
class PowerLoss(RuntimeError):
    def __init__(self, stage): super().__init__(f"power loss at {stage}"); self.stage = stage
def ver_tuple(v):
    try: return tuple(int(x) for x in v.split("."))
    except (AttributeError, ValueError) as e: raise OtaError(f"bad version {v!r}") from e
@dataclass(frozen=True)
class CalibrationRecord:
    ver: int = 3; schema: int = 1; tref: float = 25.0; scale: float = 1.0
    bias: float = 0.0; slope: float = 0.06; n: int = 8
    gain: tuple[float, ...] = (1.0,) * 8
    def validate(self):
        if self.schema != 1 or self.n != 8 or len(self.gain) != 8: raise CalibrationError("bad schema/channels")
        vals = (self.tref, self.scale, self.bias, self.slope, *self.gain)
        if not all(math.isfinite(float(x)) for x in vals): raise CalibrationError("non-finite value")
        if not (0.95 <= self.scale <= 1.05) or abs(self.bias) > 2.0: raise CalibrationError("coefficient range")
    def temperature_compensation(self, temp_c): return self.slope * (temp_c - self.tref)
    def to_bytes(self):
        self.validate()
        p = json.dumps({"ver": self.ver, "tref": self.tref, "scale": self.scale,
                        "bias": self.bias, "slope": self.slope, "n": self.n,
                        "gain": list(self.gain)}, sort_keys=True, separators=(",", ":")).encode()
        body = b"RCAL" + struct.pack("<H", self.schema) + p
        return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    @classmethod
    def from_bytes(cls, blob):
        if len(blob) < 14 or blob[:4] != b"RCAL": raise CalibrationError("bad magic/length")
        body, crc = blob[:-4], struct.unpack("<I", blob[-4:])[0]
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc: raise CalibrationError("crc mismatch")
        schema = struct.unpack("<H", body[4:6])[0]
        try: rec = cls(schema=schema, **json.loads(body[6:]))
        except Exception as e: raise CalibrationError(f"bad payload: {e}") from e
        rec.validate(); return rec
class CalibrationStore:
    def __init__(self, root=None):
        self.root = Path(root) if root else None
        self.banks = {"A": None, "B": None}; self.active = "A"; self.events = []
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)
            for b in "AB":
                p = self.root / f"cal_{b}.bin"
                if p.exists(): self.banks[b] = p.read_bytes()
            m = self.root / "cal_meta.json"
            if m.exists():
                try: self.active = json.loads(m.read_text()).get("active", "A")
                except Exception: pass
    def write(self, rec, target=None):
        blob = rec.to_bytes()
        target = target or ("A" if self.banks["A"] is None and self.banks["B"] is None
                            else ("B" if self.active == "A" else "A"))
        if self.root:
            tmp = self.root / f"cal_{target}.tmp"; tmp.write_bytes(blob)
            with tmp.open("rb") as f: os.fsync(f.fileno())
            os.replace(tmp, self.root / f"cal_{target}.bin")
        self.banks[target] = blob; old = self.active; self.active = target
        if self.root:
            m = self.root / "cal_meta.json.tmp"; m.write_text(json.dumps({"active": target}))
            with m.open("rb") as f: os.fsync(f.fileno())
            os.replace(m, self.root / "cal_meta.json")
        self.events.append(f"write {target} v{rec.ver} ({old}->{target})"); return target
    def corrupt(self, bank=None):
        bank = bank or self.active; d = bytearray(self.banks[bank])
        d[len(d) // 2] ^= 0xFF; self.banks[bank] = bytes(d)
    def read(self):
        errs = []
        for b in [self.active, "B" if self.active == "A" else "A"]:
            blob = self.banks[b]
            if blob is None: errs.append(f"{b}=missing"); continue
            try: rec = CalibrationRecord.from_bytes(blob)
            except CalibrationError as e: errs.append(f"{b}={e}"); continue
            if b != self.active: self.events.append(f"fallback {self.active}->{b}"); self.active = b
            return rec, b
        raise CalibrationError("no valid calibration (" + ", ".join(errs) + ")")
@dataclass(frozen=True)
class FaultDef:
    code: str; critical: bool; debounce: int; heal: int
FDEFS = {
    "CAL_INVALID": FaultDef("U0301", True, 1, 1), "ADC_BIST": FaultDef("C1002", True, 1, 1),
    "RF_BIST": FaultDef("C1003", True, 1, 1), "OVERTEMP": FaultDef("C1005", False, 3, 2),
    "CHANNEL_GAIN_DROP": FaultDef("C1006", True, 3, 3),
}
@dataclass
class FaultRecord:
    d: FaultDef; status: int = TNCSLC | TNCTOC; db: int = 0; heal: int = 0
    active: bool = False; pending: int = 0; occ: int = 0
    freeze: dict | None = None; failed: bool = False; counted: bool = False
class FaultManager:
    def __init__(self):
        self.r = {k: FaultRecord(v) for k, v in FDEFS.items()}; self.safety = "NORMAL"
    def update(self):
        crit = any(x.d.critical and (x.active or x.status & CDTC) for x in self.r.values())
        deg = any(not x.d.critical and (x.active or x.status & (PDTC | CDTC | WIR))
                  for x in self.r.values())
        self.safety = "SAFE_STATE" if crit else ("DEGRADED" if deg else "NORMAL")
    def start_operation_cycle(self):
        for x in self.r.values():
            x.status &= ~TFTOC; x.status |= TNCTOC; x.failed = x.counted = False
        self.update()
    def sample(self, name, bad, ctx=None):
        x = self.r[name]; d = x.d
        if bad:
            x.heal = 0; x.db = min(d.debounce, x.db + 1)
            if x.db >= d.debounce:
                if not x.active: x.active = True; x.occ += 1; x.freeze = x.freeze or dict(ctx or {})
                x.status |= TF | TFTOC | TFSLC; x.failed = True
        else:
            x.db = 0
            if x.active:
                x.heal = min(d.heal, x.heal + 1)
                if x.heal >= d.heal: x.active = False; x.heal = 0; x.status &= ~TF
        self.update()
    def finish_cycle(self):
        for x in self.r.values():
            x.status &= ~(TNCSLC | TNCTOC)
            if x.failed:
                x.status |= TFTOC | TFSLC | PDTC
                if not x.counted: x.pending += 1; x.counted = True
                if x.pending >= 1: x.status |= CDTC
            else: x.pending = 0; x.status &= ~PDTC
            if x.status & (TF | PDTC | CDTC): x.status |= WIR
            else: x.status &= ~WIR
        self.update()
    def raise_fault(self, name, ctx=None):
        x = self.r[name]; x.active = True; x.occ += 1; x.freeze = dict(ctx or {})
        x.failed = x.counted = True; x.pending = 1
        x.status = TF | TFTOC | PDTC | CDTC | TFSLC | WIR; self.update()
    def read_dtcs(self, mask=CDTC):
        return [(x.d.code, x.status, x.active) for x in self.r.values() if x.status & mask]
    def clear_dtcs(self):
        for x in self.r.values():
            x.status = TNCSLC | TNCTOC; x.pending = 0; x.occ = 0
            x.freeze = None; x.failed = x.counted = False
        self.update(); return b"\x54"
@dataclass
class FaultConfig: temp_c: float = 25.0; adc_stuck: bool = False; rf_pll: bool = False
@dataclass
class BistResult: name: str; ok: bool; detail: str; fault: str | None = None
class PowerOnSelfTest:
    def __init__(self, cfg): self.cfg = cfg; self.feeds = 0; self.elapsed = 0; self.trace = []
    def _advance(self, ticks):
        for _ in range(ticks):
            self.elapsed += 1
            if self.elapsed >= 8: raise RuntimeError("watchdog expired")
            if self.elapsed >= 4: self.elapsed = 0; self.feeds += 1
    def run(self):
        for name, ticks in (("memory", 2), ("registers", 1), ("adc", 5), ("rf", 6)):
            self._advance(ticks)
            if name == "adc" and self.cfg.adc_stuck:
                self.trace.append(BistResult(name, False, "stuck code 0x7F0", "ADC_BIST")); return self.trace
            if name == "rf" and self.cfg.rf_pll:
                self.trace.append(BistResult(name, False, "PLL lock timeout", "RF_BIST")); return self.trace
            self.trace.append(BistResult(name, True, "ok"))
        return self.trace
class EcuState(str, Enum):
    POWER_ON = "POWER_ON"; CAL_LOAD = "CAL_LOAD"; POST_BIST = "POST_BIST"
    RUN = "RUN"; DEGRADED = "DEGRADED"; SAFE_STATE = "SAFE_STATE"; SHUTDOWN = "SHUTDOWN"
@dataclass
class Ev: tick: int; state: str; msg: str
class RadarEcu:
    def __init__(self, cfg=None, cal=None, root=None):
        self.cfg = cfg or FaultConfig(); self.store = CalibrationStore(root); self.faults = FaultManager()
        self.state = EcuState.POWER_ON; self.tick = 0; self.events = []; self.frames = 0
        self.available = False; self.cal = None
        if cal: self.store.write(cal)
    def log(self, msg): self.events.append(Ev(self.tick, self.state.value, msg))
    def go(self, state, msg): self.state = state; self.log(msg)
    def start(self):
        self.go(EcuState.CAL_LOAD, "read calibration A/B")
        try: self.cal, bank = self.store.read()
        except CalibrationError as e:
            self.faults.raise_fault("CAL_INVALID", {"err": str(e)}); self.go(EcuState.SAFE_STATE, str(e)); return False
        self.log(f"cal v{self.cal.ver} from {bank}; phase_comp={self.cal.temperature_compensation(self.cfg.temp_c):+.2f}deg")
        self.go(EcuState.POST_BIST, "memory/registers/adc/rf")
        self.post = PowerOnSelfTest(self.cfg); report = self.post.run()
        for r in report: self.log(f"BIST {r.name} {'PASS' if r.ok else 'FAIL'}: {r.detail}")
        bad = next((r for r in report if not r.ok), None)
        if bad:
            self.faults.raise_fault(bad.fault, {"test": bad.name})
            self.go(EcuState.SAFE_STATE, f"{bad.name} failed; RF TX disabled"); return False
        self.faults.start_operation_cycle(); self.available = True
        self.go(EcuState.RUN, f"wdt_feeds={self.post.feeds}; radar available"); return True
    def run_operation(self, frames=6, temp_c=25.0, overtemp_at=None, channel_at=None):
        if self.state not in (EcuState.RUN, EcuState.DEGRADED): raise RuntimeError(self.state.value)
        for i in range(frames):
            self.tick += 20
            if overtemp_at is not None: self.faults.sample("OVERTEMP", i >= overtemp_at, {"frame": i, "temp_c": temp_c})
            if channel_at is not None: self.faults.sample("CHANNEL_GAIN_DROP", i >= channel_at, {"frame": i, "temp_c": temp_c})
            if self.faults.safety == "SAFE_STATE":
                self.available = False; self.go(EcuState.SAFE_STATE, f"frame {i}: critical fault, stop TX"); break
            if self.faults.safety == "DEGRADED" and self.state != EcuState.DEGRADED:
                self.go(EcuState.DEGRADED, f"frame {i}: degraded output")
            self.frames += 1; self.log(f"frame {i}: temp={temp_c}C state={self.state.value}")
        self.faults.finish_cycle()
        if self.faults.safety == "SAFE_STATE" and self.state != EcuState.SAFE_STATE:
            self.available = False; self.go(EcuState.SAFE_STATE, "confirmed critical DTC")
        elif self.faults.safety == "DEGRADED" and self.state != EcuState.DEGRADED:
            self.go(EcuState.DEGRADED, "confirmed non-critical DTC")
        return {"state": self.state.value, "safety": self.faults.safety, "frames": self.frames}
def make_package(version, image, key=KEY):
    ver_tuple(version); body = version.encode() + b"\x00" + image
    return struct.pack(">I", len(body)) + body + hmac.new(key, body, hashlib.sha256).digest()
def verify_package(pkg, key=KEY):
    if len(pkg) < 37: raise OtaError("package too short")
    n = struct.unpack(">I", pkg[:4])[0]
    if len(pkg) != 4 + n + 32: raise OtaError("length mismatch")
    body, tag = pkg[4:4 + n], pkg[4 + n:]
    if not hmac.compare_digest(tag, hmac.new(key, body, hashlib.sha256).digest()):
        raise OtaError("signature verification failed")
    if b"\x00" not in body: raise OtaError("malformed package")
    version, image = body.split(b"\x00", 1); version = version.decode("ascii")
    ver_tuple(version); return version, image
class OtaManager:
    def __init__(self, d, version="1.0.0", max_try=3, key=KEY):
        self.dir = Path(d); self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "ota_meta.json"; self.key = key; self.trace = []
        if self.meta_path.exists(): self.meta = json.loads(self.meta_path.read_text()); return
        img = b"RADAR-APP " + version.encode() + bytes(32)
        (self.dir / "slot_A.bin").write_bytes(img)
        self.meta = {"active": "A", "slots": {"A": self._info(version, img), "B": None},
                     "pending": None, "attempts": 0, "max_try": max_try}; self._save()
    @staticmethod
    def _info(version, data):
        return {"version": version, "size": len(data), "crc": zlib.crc32(data) & 0xFFFFFFFF,
                "sha": hashlib.sha256(data).hexdigest()}
    def _slot(self, s): return self.dir / f"slot_{s}.bin"
    def _save(self):
        tmp = self.dir / "ota_meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, sort_keys=True))
        with tmp.open("rb") as f: os.fsync(f.fileno())
        os.replace(tmp, self.meta_path)
        fd = os.open(self.dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try: os.fsync(fd)
        finally: os.close(fd)
    def describe(self):
        a = self.meta["active"]; p = self.meta["pending"]
        return f"active={a}({self.meta['slots'][a]['version']}) pending={p and p['slot']} attempts={self.meta['attempts']}"
    def download(self, pkg, crash=None):
        self.meta = json.loads(self.meta_path.read_text()); self.trace = []
        if self.meta["pending"]: raise OtaError("update already pending")
        try: version, image = verify_package(pkg, self.key)
        except OtaError: self.trace.append("verify FAILED: no erase/write"); raise
        self.trace.append("verify ok")
        cur = self.meta["slots"][self.meta["active"]]["version"]
        if ver_tuple(version) <= ver_tuple(cur): raise OtaError(f"anti-downgrade {version}<={cur}")
        if len(image) > 4096: raise OtaError("image too large")
        tgt = "B" if self.meta["active"] == "A" else "A"; tmp = self.dir / f"slot_{tgt}.tmp"
        if tmp.exists(): tmp.unlink()
        self.trace.append(f"erase {tgt}")
        with tmp.open("wb") as f:
            for off in range(0, len(image), 32):
                f.write(image[off:off + 32]); f.flush(); self.trace.append(f"write {off // 32 + 1}")
                if crash == "mid" and off == 0: raise PowerLoss("mid_download")
            os.fsync(f.fileno())
        os.replace(tmp, self._slot(tgt)); self.trace.append(f"stage {tgt}")
        if crash == "slot": raise PowerLoss("after_slot_write")
        data = self._slot(tgt).read_bytes()
        if data != image: raise OtaError("readback mismatch")
        self.meta["slots"][tgt] = self._info(version, data)
        self.meta["pending"] = {"slot": tgt, "version": version}; self.meta["attempts"] = 0
        self._save(); self.trace.append(f"commit pending {tgt}")
        if crash == "commit": raise PowerLoss("after_pending_commit")
        return tgt
    def _rollback(self, why):
        p = self.meta["pending"]; bad = p["slot"] if p else None
        self.meta["pending"] = None; self.meta["attempts"] = 0
        if bad: self.meta["slots"][bad] = None
        self._save()
        if bad and self._slot(bad).exists(): self._slot(bad).unlink()
        if bad and self._slot(bad).exists(): self._slot(bad).unlink()
        return {"result": "rollback", "active": self.meta["active"], "reason": why}
    def boot(self, healthy=True, crash=None):
        self.meta = json.loads(self.meta_path.read_text()); p = self.meta["pending"]
        if p:
            s = p["slot"]; info = self.meta["slots"][s]
            if self.meta["attempts"] >= self.meta["max_try"]: return self._rollback("attempts exhausted")
            self.meta["attempts"] += 1; self._save()
            if crash == "trial": raise PowerLoss("during_trial_boot")
            data = self._slot(s).read_bytes() if self._slot(s).exists() else b""
            ok = (len(data) == info["size"] and (zlib.crc32(data) & 0xFFFFFFFF) == info["crc"]
                  and hashlib.sha256(data).hexdigest() == info["sha"])
            if not ok: return self._rollback("staged image integrity mismatch")
            if healthy:
                self.meta["active"] = s; self.meta["pending"] = None; self.meta["attempts"] = 0
                self._save(); return {"result": "confirmed", "active": s, "version": info["version"]}
            return {"result": "trial_failed", "attempt": self.meta["attempts"]}
        a = self.meta["active"]; info = self.meta["slots"][a]; data = self._slot(a).read_bytes()
        if hashlib.sha256(data).hexdigest() != info["sha"]: raise OtaError("active slot corrupt")
        return {"result": "boot_active", "active": a, "version": info["version"]}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scenario", default="normal-boot"); s = ap.parse_args().scenario
    if s in ("normal-boot", "runtime-fault", "calibration-fault", "bist-fault"):
        cfg = FaultConfig(adc_stuck=True) if s == "bist-fault" else FaultConfig()
        e = RadarEcu(cfg, None if s == "calibration-fault" else CalibrationRecord()); ok = e.start()
        if s == "runtime-fault": out = e.run_operation(6, 105.0, overtemp_at=1)
        elif s == "normal-boot" and ok: out = e.run_operation(2, 45.0)
        else: out = {"state": e.state.value}
        print(ok, out, e.faults.read_dtcs())
    else:
        with tempfile.TemporaryDirectory() as td:
            o = OtaManager(td); pkg = make_package("1.1.0", b"RADAR-FW-1.1.0" + bytes(24))
            if s == "ota-success": o.download(pkg); print(o.describe(), o.boot())
            elif s == "ota-bad-signature":
                try: o.download(make_package("1.1.0", b"RADAR-FW", key=b"attacker"))
                except OtaError as e: print("rejected:", e, o.boot())
            elif s == "ota-power-loss":
                try: o.download(pkg, crash="mid")
                except PowerLoss as e: print("loss:", e.stage, OtaManager(td).boot())
                o = OtaManager(td); o.download(pkg)
                try: o.boot(crash="trial")
                except PowerLoss as e: print("loss:", e.stage)
                n = OtaManager(td); print(n.boot(False), n.boot(False), n.boot(True), n.boot())
if __name__ == "__main__":
    main()
```

**解答说明**：`CalibrationStore` 把“格式校验 + A/B 回退”限制在加载边界；`FaultManager` 把实时故障 `active` 与历史状态字节分开，因此 0x14 不会误解除隔离；`OtaManager` 把内容持久化、元数据原子提交和 trial 计数拆成三个顺序步骤，掉电测试才能在每个边界上给出确定结果。完整的逐场景 CLI 输出和 18 项 pytest 在 `code/practice_d_ecu.py` 与 `code/practice_d_test.py`。

</details>

## 测试用例

| 输入 | 预期输出 | 说明 |
|---|---|---|
| 有效校准 + 正常 ADC/RF | `CAL_LOAD → POST_BIST → RUN`，无 DTC | 正常启动基线 |
| 校准为空 | `SAFE_STATE`，`U0301` | 校准是准入条件 |
| 活动校准 CRC 损坏 | 回退备份 bank，继续启动 | 双 bank 容错 |
| ADC 卡码 / RF PLL 失锁 | `SAFE_STATE`，`C1002` / `C1003` | BIST 失败阻断 TX |
| 连续 2 帧温度故障 | 不置 DTC，状态不变 | 去抖未成熟 |
| 连续 3 帧温度 / 通道故障 | `DEGRADED`/`SAFE_STATE`，`C1005`/`C1006` | 去抖成熟并确认 DTC |
| 物理故障仍在时清 DTC | 返回 `0x54`，状态字节 `0x50`，隔离保持 | 诊断记忆与实时隔离分离 |
| 合法 `1.1.0` OTA | B 槽 pending → trial 成功 → active=B | A/B 正常升级 |
| 下载中 / 试启动中掉电 | 旧 A 可启动；attempts 跨掉电保留，3 次后回滚 | 掉电原子性 |
| 坏签名 / 降级 / staged 镜像损坏 | 拒绝或回滚，旧 A 仍可启动 | 完整性与防回滚 |

运行命令与实测结果：

```bash
.scratch/radar-env/bin/python -m pytest embedded/mmwave_radar/code/practice_d_test.py -q
# 18 passed in 0.08s
.scratch/radar-env/bin/python embedded/mmwave_radar/code/practice_d_ecu.py --scenario all
```

## 延伸挑战（加分）

- **双分区元数据一致性**：同时保存主、备两份 `ota_meta.json`，带版本号、CRC 与单调提交序号；启动时选最大合法序号，模拟“主元数据半写、备元数据旧但完整”的恢复。
- **更细的掉电原子性**：在 `fsync(tmp)` 前后、`replace` 前后、`fsync(dir)` 前后分别注入掉电，断言每种组合都满足“只有一个槽被元数据引用，且旧 active 永远可启动”。
- **故障注入矩阵**：把 `adc_stuck/rf_pll_unlock/overtemp/channel_gain_drop/cal_corrupt/bad_signature/power_loss_*` 做参数化矩阵，记录“故障→检测→去抖→DTC→安全状态→恢复”的帧数与时间预算。
- **周期自检与老化**：在帧间空闲切片执行在线 loopback/CRC 监控；给 DTC 增加 aging/healing 周期，验证长期无故障后 confirmed 能按策略清除，而实时故障仍保持隔离。
- **（`guided`）真实硬件验证**：把状态机映射到 MCU flash A/B 分区与窗口看门狗，用 HSM 非对称验签替代 HMAC，并在台架上做真实电源跌落与 CAN UDS 0x19/0x14 验证。

## 自我检核

- [ ] 不看代码，能画出校准、POST/BIST、运行故障、DTC 与 OTA 的三条状态迁移，并指出每条失败路径的终点。
- [ ] 能解释为什么清 DTC 后物理故障仍在时不能回到 `NORMAL`，以及 `fault_active`、状态字节、冻结帧各自保存什么。
- [ ] 能说清楚 OTA 为什么必须“先验签、再写非活动槽、回读校验、最后原子提交 pending”，以及 trial 计数为什么要在跳转前落盘。
- [ ] 能说自己的实现与参考解答的差异，并解释在真实 flash/HSM/看门狗上还需要补哪些验证。

## 延伸阅读

- [Ch 24 — OTA 与 Bootloader](./24-ota-and-bootloader.md)：A/B 分区、元数据原子提交与 trial boot 计数。
- [Ch 25 — 诊断与故障管理](./25-diagnostics-and-fault-management.md)：DTC 状态字节、去抖、冻结帧与 0x19/0x14。
- [Ch 27 — BIST 与自检](./27-bist-and-self-test.md)、[Ch 28 — 功能安全与信息安全基础](./28-functional-safety-and-security.md)：POST/BIST 覆盖边界、安全状态与防回滚。

把本练习的故障注入矩阵扩成一张“故障→检测→安全状态→恢复”的证据表，再进入 Final Project 做端到端集成。

→ [Final Project — 端到端雷达 ECU 仿真](./final-project-radar-ecu-simulation.md)
