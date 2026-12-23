# 练习 D — 兼容性矩阵与故障注入：设备 × 线缆 × 充电器

> **目标**：把 Ch 23–28 的兼容性、线缆能力、PPS quirk、传统快充回退与 GoodCRC 故障注入做成一个可运行矩阵：11 个典型场景 + 105 行组合，输出协议、合同、是否回退、是否被线缆限制和注释；用 pytest 锁住 9 项回归。完成后你能回答「为什么同一台 100W 充电器，换根线就从 100W 变 60W」「为什么 Android 手机被 quirk 限到 15V」「为什么传统手机回退到 QC3」。

## 背景与动机

PD 握手成功只是「协议互通」；真实产品还要面对：

- **设备差异**：Android 手机偏好 PPS、笔记本要 20V/5A、老设备只支持 5V/1.5A、传统手机只支持 QC3；
- **线缆差异**：无 e-marker 的 3A 线、带 e-marker 的 5A 线、支持 EPR 的 5A 线；
- **充电器差异**：65W、100W、240W、5V-only、legacy-only；
- **quirk**：某类手机只接受 PPS ≤15V，或干脆不接受 PPS；
- **故障**：GoodCRC 偶发丢失后能否重试恢复；
- **矩阵爆炸**：5 充电器 × 7 设备 × 3 线缆 = 105 组合，手工测根本测不完。

练习 D 用 `practice_d_compat.py` 做两件事：

1. 对 10 个典型场景输出可读结果，观察协议优先级、线缆裁剪与 quirk 的影响；
2. 跑 105 行全矩阵，统计 `ok` 与 `cable_limited`，形成兼容性基线。

> **证据边界**：这是**教学模型**，不是真机兼容性认证。设备 quirk、线缆实际能力、充电器 PDO 和固件实现都可能与模型不同；真实产品必须做真机矩阵、协议抓包和仪器实测（`guided`），并按 Ch 25 的方式标注 `modeled evidence`。

## 任务规格

### 输入

- 脚本：[`code/practice_d_compat.py`](./code/practice_d_compat.py)，测试：[`code/practice_d_test.py`](./code/practice_d_test.py)。
- CLI：`--scenario all` 或以下 11 个场景之一：
  1. `android_pps`：65W 充电器 + Android PPS 手机 + 3A 线；
  2. `laptop_65w`：65W 充电器 + 65W 笔记本 + 3A 线；
  3. `laptop_100w_cable5a`：100W 充电器 + 100W 笔记本 + 5A e-marker 线；
  4. `laptop_100w_cable3a`：100W 充电器 + 100W 笔记本 + 3A 线；
  5. `epr_240w_good_cable`：240W 充电器 + EPR 笔记本 + EPR 5A 线；
  6. `epr_240w_bad_cable`：240W 充电器 + EPR 笔记本 + 普通 5A e-marker 线；
  7. `legacy_phone`：legacy-only 充电器 + QC3 手机 + 3A 线；
  8. `pps_quirk`：100W 充电器 + PPS quirk 手机（`pps_max_15v`）+ 3A 线；
  9. `basic_5v`：5V-only 充电器 + 基础设备 + 3A 线；
  10. `goodcrc_retry_compat`：65W + 65W 笔记本 + 3A 线，丢消息 ID 2 的 GoodCRC；
  11. `matrix`：5 × 7 × 3 = 105 组合。

### 输出

非矩阵场景一行：

```text
SCENARIO <name padded to 24> {'ok': ..., 'protocol': ..., 'contract': ..., 'fallback': ..., 'cable_limited': ..., 'notes': [...]}
```

矩阵场景：

```text
SCENARIO matrix total=105 ok=105 cable_limited=15
   {'charger': ..., 'device': ..., 'cable': ..., 'ok': ..., 'protocol': ..., 'contract': ..., 'cable_limited': ...}
```

### 验收标准

- `--scenario all` 退出码 0，11 个场景全部输出；
- `pytest -q practice_d_test.py` 全部通过（参考实现为 **9 passed**）；
- 线缆能力必须在选 PDO 之前裁剪（3A 线把 5A PDO 钳到 3A；非 EPR 线把 >20V PDO 丢掉）；
- GoodCRC 丢失场景必须体现重试并最终成功；
- quirk 必须生效（`pps_max_15v` 把 PPS 上限压到 15V 并留下 note）；
- 传统回退必须标记 `fallback=True`，并输出协议与合同；
- 矩阵统计必须与脚本一致：`total=105, ok=105, cable_limited=15`。

### 禁止事项

- 禁止把场景结果写成常量返回；每个场景必须调用 `run_compat()` 或 `PDSimulator` 真实计算。
- 禁止修改 `pd_core.py` / `charger_power.py` 来迁就某个场景；兼容逻辑在 `practice_d_compat.py` 内部实现。
- 禁止把 `modeled evidence` 说成真机兼容报告；真实设备测试标 `guided`。

## 期望输出示例

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_d_compat.py
```

实测输出（2026-12-23，Python 3.14.4）：

```text
SCENARIO android_pps              {'ok': True, 'protocol': 'PD PPS', 'contract': 'pps pdo#5 11000mV/3000mA', 'fallback': False, 'cable_limited': False, 'notes': ['clamp 20000mV PDO 3250->3000mA by cable']}
SCENARIO laptop_65w               {'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3000mA', 'fallback': False, 'cable_limited': True, 'notes': ['clamp 20000mV PDO 3250->3000mA by cable']}
SCENARIO laptop_100w_cable5a      {'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/5000mA', 'fallback': False, 'cable_limited': False, 'notes': []}
SCENARIO laptop_100w_cable3a      {'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3000mA', 'fallback': False, 'cable_limited': True, 'notes': ['clamp 20000mV PDO 5000->3000mA by cable']}
SCENARIO epr_240w_good_cable      {'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#7 48000mV/5000mA', 'fallback': False, 'cable_limited': False, 'notes': []}
SCENARIO epr_240w_bad_cable       {'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/5000mA', 'fallback': False, 'cable_limited': True, 'notes': ['drop 28000mV PDO: cable not EPR', 'drop 36000mV PDO: cable not EPR', 'drop 48000mV PDO: cable not EPR']}
SCENARIO legacy_phone             {'ok': True, 'protocol': 'QC3', 'contract': 'legacy QC3 9000mV/2000mA', 'fallback': True, 'cable_limited': False, 'notes': ['fallback to legacy protocol']}
SCENARIO pps_quirk                {'ok': True, 'protocol': 'PD PPS', 'contract': 'pps pdo#5 15000mV/3000mA', 'fallback': False, 'cable_limited': False, 'notes': ['clamp 20000mV PDO 5000->3000mA by cable', 'quirk pps_max_15v applied']}
SCENARIO basic_5v                 {'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#1 5000mV/1500mA', 'fallback': False, 'cable_limited': False, 'notes': []}
SCENARIO goodcrc_retry_compat     {'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3000mA', 'fallback': False, 'cable_limited': True, 'notes': ['clamp 20000mV PDO 3250->3000mA by cable']}
SCENARIO matrix total=105 ok=105 cable_limited=15
   {'charger': '65w', 'device': 'android_pps', 'cable': 'c3a', 'ok': True, 'protocol': 'PD PPS', 'contract': 'pps pdo#5 11000mV/3000mA', 'cable_limited': False}
   {'charger': '65w', 'device': 'android_pps', 'cable': 'c5a', 'ok': True, 'protocol': 'PD PPS', 'contract': 'pps pdo#5 11000mV/3000mA', 'cable_limited': False}
   {'charger': '65w', 'device': 'android_pps', 'cable': 'epr5a', 'ok': True, 'protocol': 'PD PPS', 'contract': 'pps pdo#5 11000mV/3000mA', 'cable_limited': False}
   {'charger': '65w', 'device': 'laptop_65w', 'cable': 'c3a', 'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3000mA', 'cable_limited': True}
   {'charger': '65w', 'device': 'laptop_65w', 'cable': 'c5a', 'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3250mA', 'cable_limited': False}
   {'charger': '65w', 'device': 'laptop_65w', 'cable': 'epr5a', 'ok': True, 'protocol': 'PD Fixed', 'contract': 'fixed pdo#4 20000mV/3250mA', 'cable_limited': False}
```

> 说明：`matrix` 模式只打印前 6 行样本，避免刷屏；统计行给出全部 105 行汇总。脚本会先跑 10 个场景再跑矩阵，所以 `all` 输出里场景会重复一次，这是当前 CLI 的实现行为。

单场景运行：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_d_compat.py --scenario matrix
```

## 关键场景解释

### `android_pps`：PPS 优先，但线缆仍会裁剪固定档

- 65W 充电器有 5V/9V/15V/20V Fixed + PPS 3.3–21V/3A。
- Android 手机 `prefer_pps=True`，选 PPS 11V/3A；`cable_limited=False`，因为 PPS 电流 3A 没超过 3A 线。
- 但 `notes` 里仍有 `clamp 20000mV PDO 3250->3000mA by cable`：因为线缆裁剪发生在选合同之前，20V PDO 被钳到 3A 作为候选；最终选的是 PPS，所以不影响合同，但 note 记录了裁剪行为。
- 这提醒你：**日志/notes 要能解释「为什么某个 PDO 被改了」，即使它最后没被选中**。

### `laptop_65w`：3A 线把 65W 变 60W

- 65W 充电器的 20V PDO 是 3.25A；无 e-marker 3A 线把它钳到 3A。
- 合同 `fixed pdo#4 20000mV/3000mA` = 60W，`cable_limited=True`。
- 如果换成 `c5a`（e-marker 5A），合同是 20V/3.25A = 65W，`cable_limited=False`。

### `laptop_100w_cable5a` vs `cable3a`

- 100W 充电器 20V PDO 是 5A；5A e-marker 线允许 5A → 100W，`cable_limited=False`。
- 3A 线把 5A 钳到 3A → 60W，`cable_limited=True`，note 明确 `5000->3000mA`。
- 同一台充电器，换线差 40W；这是「线缆 e-marker 不是可选项」的直接证据。

### `epr_240w_good_cable` vs `bad_cable`

- 240W 充电器有 28V/36V/48V 等 EPR PDO；EPR 5A 线（`e_marked=True, epr_capable=True`）允许 48V/5A → 240W。
- 普通 5A e-marker 线（`epr_capable=False`）让 `_effective_pdos` 丢掉所有 >20V 的 PDO，并留下三条 `drop ... cable not EPR` note；最终选 20V/5A = 100W，`cable_limited=True`。
- 注意：`bad_cable` 不是「失败」，而是「安全降级到 100W」；让设备有电比强行上 48V 更重要。

### `legacy_phone`：PD 不通时的回退

- `legacy_only` 充电器只有 5V/1.5A Fixed PDO，但有 QC3/AFC legacy 能力；手机也只支持 QC3。
- `run_compat` 先尝试 PD（失败/无合适合同），发现共同 legacy 能力 QC3，返回 `protocol='QC3'`、`contract='legacy QC3 9000mV/2000mA'`、`fallback=True`。
- 这对应 Ch 09 的协议优先级：**PD 成功时不要碰 D+/D-；PD 失败才回退传统快充**。

### `pps_quirk`：灰名单/兼容性补丁

- `pps_quirk_phone` 的 `quirks=("pps_max_15v", "no_pps_above_15v")`，且 `prefer_pps=True`。
- 100W 充电器 PPS 上限 21V；quirk 把 PPS 上限压到 15V，最终合同 `pps pdo#5 15000mV/3000mA` = 45W，note `quirk pps_max_15v applied`。
- 这说明：**兼容性不是只靠 spec；某些设备需要灰名单/上限/避开某些 PDO，且要有日志记录**。

### `goodcrc_retry_compat`：故障注入

- `run_compat(..., drop_goodcrc=(2,))` 在消息 ID 2 上丢 GoodCRC；协议层重试后成功。
- 结果与 `laptop_65w` 相同，但额外验证了「偶发链路错误不应导致谈判失败」。
- 如果连续丢 3 次，会走 Ch 05/07 的 Hard Reset 路径；那属于 Final 的 `hard_reset_recovery` 场景。

### `basic_5v`：最保守回退

- 5V-only 充电器 + 基础设备（max 5V/1.5A）+ 3A 线 → `fixed pdo#1 5000mV/1500mA`。
- 这说明：**任何兼容性策略的最后防线是 5V 安全合同**；即使所有快充都不通，也要给设备 5V。

### `matrix`：105 行意味着什么

- 5 充电器 × 7 设备 × 3 线缆 = 105 组合；全部 `ok=True`（因为模型保证最后回退 5V），其中 15 行被线缆限制。
- `ok=105` 不代表「真机 100% 兼容」；它只说明模型里的回退逻辑不会让任何组合完全无电。真正的兼容性还要看：功率是否够、PPS 调压是否稳、热是否过、设备是否接受 PPS/AVS、GoodCRC/重试、拔插抖动等。
- 15 行 `cable_limited` 是所有「5A 请求被 3A 线限制」或「EPR 请求被非 EPR 线限制」的组合；它们是重点回归对象。

## 如果你卡住了

1. **先看 `run_compat` 的返回结构**：`CompatResult` 有 `ok/protocol/contract/fallback/limited_by_cable/notes`；先跑 `--scenario laptop_65w` 看字段。
2. **线缆裁剪为什么要先做？** 因为 `_effective_pdos()` 会把 5A PDO 钳到 3A、把 EPR PDO 丢掉；如果先选合同再裁剪，就可能选到不存在的 5A/48V 合同。
3. **为什么 `android_pps` 的 `cable_limited=False` 但 notes 里有 clamp？** 因为 `cable_limited` 记录的是**最终合同**是否被线缆限制；notes 记录所有候选 PDO 的裁剪。PPS 合同 3A 没被限制，所以 `False`。
4. **为什么 `epr_240w_bad_cable` 还 `ok=True`？** 因为 240W 充电器还有 20V/5A 可以用；`_effective_pdos` 丢掉 >20V PDO 后，20V/5A 仍可谈，设备能拿到 100W，属于安全降级而不是失败。
5. **为什么 `legacy_phone` 是 QC3 不是 BC1.2？** `charger` 和 `device` 的 legacy 集合都有 QC3，`run_compat` 在 PD 无合适合同后先找 legacy 交集；只有交集为空才回退 BC1.2/5V。
6. **矩阵为什么 `ok=105`？** 因为 `run_compat` 最后总有 5V 默认/BC1.2 回退；如果你希望 `ok` 表示「达到设备期望功率」，需要另加字段，不能只看 `ok`。

## 分段实作建议

1. **第 1 步：数据结构**。定义 `DeviceProfile`（max V/I、prefer_pps、pps 范围、epr、legacy、quirks）、`ChargerProfile`（PDO 表、legacy、故障注入）、`CompatResult`（ok/protocol/contract/fallback/limited_by_cable/voltage_mv/current_ma/notes）。
2. **第 2 步：线缆裁剪**。实现 `_cable_rating()` 与 `_effective_pdos()`：无 e-marker 限制 3A；非 EPR 线丢掉 >20V PDO；裁剪时写 note。
3. **第 3 步：选合同**。遍历裁剪后的 PDO：Fixed 找设备可接受的最高功率；PPS 且设备 prefer_pps 时按 min/max V/I 和 quirk 选；返回合同、是否被线缆限制、notes。
4. **第 4 步：回退与故障**。PD 无合适合同 → 找 legacy 交集（QC3/AFC/SCP/QC4）→ 都没有则 5V/BC1.2；把 `drop_goodcrc` 传给 `PDSimulator` 验证重试。
5. **第 5 步：矩阵与 CLI**。用 `for charger × device × cable` 生成 105 行，统计 `ok`/`cable_limited`；`argparse` 支持 `--scenario all|单个`；写 pytest 覆盖 9 个断言。

## 完整参考解答

<details>
<summary>展开参考实现（关键代码 + 解释）</summary>

完整实现见 [`code/practice_d_compat.py`](./code/practice_d_compat.py)。核心结构：

```python
@dataclass
class DeviceProfile:
    name: str
    max_voltage_mv: int = 20000
    max_current_ma: int = 3250
    prefer_pps: bool = False
    pps_min_mv: int = 3300
    pps_max_mv: int = 11000
    pps_current_ma: int = 3000
    epr: bool = False
    legacy: tuple[str, ...] = ()
    quirks: tuple[str, ...] = ()

@dataclass
class ChargerProfile:
    name: str
    pdos: list
    legacy: tuple[str, ...] = ()
    fault_drop_goodcrc: tuple[int, ...] = ()
```

线缆裁剪：

```python
def _cable_rating(cable: Cable, epr_needed: bool) -> tuple[int, bool]:
    if cable.e_marked and cable.rated_current_ma >= 5000:
        max_i = 5000
    elif cable.e_marked:
        max_i = cable.rated_current_ma
    else:
        max_i = min(3000, cable.rated_current_ma)
    supports_epr = cable.e_marked and cable.epr_capable
    if epr_needed and not supports_epr:
        return max_i, False
    return max_i, supports_epr
```

`_effective_pdos()` 对每个 PDO：

- Fixed：若 `voltage > 20000` 且线缆不支持 EPR，直接丢弃并 note `drop ... cable not EPR`；若电流 > 线缆 max，则构造新的 `FixedPDO` 钳位并 note `clamp ... by cable`；
- PPS：若电流 > 线缆 max，钳位；电压上限限制在 21V；
- 其他 PDO 原样保留。

选合同（简化）：

```python
for idx, pdo in enumerate(pdos, 1):
    if isinstance(pdo, FixedPDO):
        if pdo.voltage_mv <= device.max_voltage_mv:
            cur = min(pdo.max_current_ma, device.max_current_ma)
            if pdo.voltage_mv == 5000:
                cur = min(cur, 3000)
            # 取功率最大的 Fixed 候选
    elif isinstance(pdo, PPSAPDO) and device.prefer_pps and "no_pps" not in device.quirks:
        vmax = min(pdo.max_voltage_mv, device.pps_max_mv)
        vmin = max(pdo.min_voltage_mv, device.pps_min_mv)
        if "pps_max_15v" in device.quirks:
            vmax = min(vmax, 15000)
        ...
```

仿真验证合同：

```python
sim = PDSimulator(pdos, drop_goodcrc=drop_goodcrc)
if not sim.attach():
    ...
res = sim.request_fixed(idx, cur)  # 或 request_pps(...)
```

回退顺序：

```python
common_legacy = [p for p in device.legacy if p in charger.legacy]
# 1) PD 合同（Fixed/PPS）
# 2) legacy 交集 -> QC3 等，fallback=True
# 3) 5V 默认 / BC1.2
```

矩阵：

```python
for cname, ch in chargers().items():
    for dname, dev in devices().items():
        for cable in ("c3a", "c5a", "epr5a"):
            r = run_compat(ch, dev, cables()[cable])
            rows.append({...})
```

**为什么这样写？**

- 把「裁剪」与「选择」分开，能清楚解释每个 PDO 为什么被丢弃/钳位；
- `notes` 是兼容性调试的关键：真机问题往往靠一条 `clamp`/`drop`/`quirk` 注释定位；
- 先裁剪再选合同，保证不会选出线缆承受不了的 5A/EPR 合同；
- 回退顺序明确：PD → legacy → 5V/BC1.2，避免「PD 成功后又去拉 D+/D-」的双协议冲突；
- 故障注入通过 `PDSimulator(drop_goodcrc=...)` 复用练习 A 的逻辑，不重复实现重试。

</details>

## 矩阵字段与统计口径

矩阵不是「一堆 ok」，而是一个可解释的兼容性数据模型。每一行至少包含以下字段：

| 字段 | 含义 | 例子 | 为什么重要 |
|---|---|---|---|
| `device` | 设备画像 ID | `laptop_65w` | 复现问题时能定位到具体机型类别 |
| `charger` | 充电器 PDO 表/功率 | `charger_65w` | 区分协议能力和线缆限制 |
| `cable` | 线缆能力（3A/5A/EPR） | `cable3a` | 解释「换线掉功率」的根因 |
| `protocol` | 最终协议 | `PD Fixed` / `PD PPS` / `QC3` | 兼容性结论的主字段 |
| `contract` | 最终合同（电压/电流） | `20000mV/3000mA` | 比「成功/失败」更可测 |
| `ok` | 是否完成了可接受的回退/握手 | `True` | 不等于满功率，只表示有可用合同 |
| `cable_limited` | 是否被线缆能力裁剪 | `True` | 区分「充电器不行」和「线不行」 |
| `fallback` | 是否走了传统快充回退 | `True` | 防止 PD 失败后无输出 |
| `notes` | 裁剪/降级/重试记录 | `clamp 5000->3000mA` | 给测试和硬件定位证据 |

统计时至少输出三个数字：总行数、`ok` 行数、`cable_limited` 行数。本练习的基线下：

```text
matrix rows=105 ok=105 cable_limited=15
```

`ok=105` 的含义是「所有组合都有可接受的结果」，不是「所有组合都跑满 240W」。如果某行 `ok=False`，应能回答：是协议不通、功率不够、还是回退也没触发？

### 故障注入规则

| 注入项 | 参数 | 期望行为 | 对应测试 |
|---|---|---|---|
| 偶发 GoodCRC 丢失 | `drop_goodcrc={2}` | 重试成功，合同达成 | `goodcrc_retry_compat` |
| 连续 GoodCRC 丢失 | 连续 3 次丢 | 触发 Hard Reset，重新 attach 后恢复 | 练习 A / Final 场景 7 |
| PPS 15V 上限 quirk | `pps_max_15v=True` | 11V PPS 被接受，>15V 被拒 | `pps_quirk` |
| 无 PD 能力 | `legacy_phone` + `legacy_only` | 回退 QC3 9V/2A | `legacy_phone` |
| 全部不匹配 | 仅 5V 设备 | 5V/BC1.2 保底 | `basic_5v` |
| EPR 坏线 | 非 EPR 线 + 48V 请求 | 降级到 ≤20V，不报错退出 | `epr_240w_bad_cable` |

### 常见失败与排查

- **`ok=0` 或大量 False**：先检查设备画像的 `prefer_pps` / `max_power_w` 和充电器 PDO 表是否匹配；再看线缆裁剪后是否还有可用 PDO。
- **`cable_limited=0`**：大概率是线缆裁剪没生效；确认 `_effective_pdos` 在选合同之前调用，且 3A 线确实把 5A PDO 钳到 3000mA。
- **EPR 场景直接失败而不是降级**：确认回退逻辑先尝试 ≤20V 的 Fixed PDO，而不是直接返回 None。
- **`legacy_phone` 没有 `fallback=True`**：检查 PD 失败分支是否调用了 legacy 交集；同时确认充电器支持 QC3 才会回退。
- **矩阵行数不是 105**：核对设备、充电器、线缆三个列表的笛卡尔积；先打印各自长度再排查。
- **测试之间互相影响**：不要在模块级修改全局 PDO 或设备画像；每次 `run_compat` 应无状态或显式传入配置。

建议先跑单场景观察 `notes`，再跑矩阵统计：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_d_compat.py --scenario android_pps
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_d_compat.py --scenario matrix
```

## 测试要求

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/practice_d_test.py
```

实测结果：

```text
.........                                                                [100%]
9 passed in 0.06s
```

测试覆盖：

1. `android_pps` 选择 PPS 11V/3A；
2. `laptop_65w` 3A 线限制到 20V/3A；
3. 100W + 5A 线与 3A 线的差异；
4. EPR 好线/坏线的 48V vs 20V 降级；
5. legacy 回退 QC3；
6. PPS quirk 上限 15V；
7. basic 5V 回退；
8. GoodCRC 重试成功；
9. 矩阵 105 行全部 ok 且统计一致。

## 加分挑战

1. **加 `no_pps_above_15v` 逻辑**：当前 `DeviceProfile.quirks` 里有这个字段，但 `practice_d_compat` 只实现了 `pps_max_15v` 和 `no_pps`；补上并写测试。
2. **加设备优先级**：多口时给设备分优先级（笔记本 > 手机），当总功率不够时先降手机；输出每个口的合同。
3. **加线缆温度模型**：5A 线在 60°C 环境下降额到 4A；模拟线缆温度并输出 `cable_derated`。
4. **加 PPS 调压失败**：模拟设备请求 11V 后，充电器调到 10.5V，设备回 `Reject` 或重试；验证状态机。
5. **导出兼容性报告**：把 105 行矩阵导出 CSV/Markdown，按设备类别统计 `ok`/`cable_limited`/`fallback`，作为 Ch 25/28 的输入。

## 本章重点整理

- 兼容性矩阵 = 充电器 PDO × 设备偏好/能力 × 线缆 e-marker/电流/EPR × quirk × 故障注入。
- 线缆必须在选合同前裁剪：无 e-marker → 3A；非 EPR → 不能 >20V；3A 线把 5A PDO 钳到 3A。
- 设备偏好与 quirk 会改变最终合同：PPS 优先、15V 上限、传统 QC3 回退、5V 保底。
- `ok=True` 不等于「体验/功率达标」；要同时输出 `cable_limited`、`fallback`、`notes`，并在真机上验证（`guided`）。
- 故障注入要覆盖偶发 GoodCRC 丢失（重试恢复）与连续丢失（Hard Reset），两者语义不同。

## 自我检核

- [ ] 能解释 `android_pps` 为什么 `cable_limited=False` 但 notes 里有 clamp
- [ ] 能说出 100W 笔记本 + 3A 线 vs 5A 线的合同差异（60W vs 100W）
- [ ] 能解释 EPR 坏线为什么不是「失败」而是「降级到 100W」
- [ ] 能说出 PD → legacy → 5V 的回退顺序，以及为什么不能 PD 成功后再碰 D+/D-
- [ ] 能解释 quirk `pps_max_15v` 如何改变合同
- [ ] 能说明矩阵 `ok=105` 的局限，以及真机验证需要补什么

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：Policy Engine、PPS/AVS、EPR、线缆相关规则。
  - **为什么读**：矩阵中的合同选择、PPS 上限与 EPR 限制最终要以 spec 为准。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF
  - **读哪里**：e-marker、3A/5A、EPR 线缆、VCONN。
  - **为什么读**：解释「换根线就掉 40W」的物理根因。
- **[USB Battery Charging Specification 1.2](https://www.usb.org/document-library/battery-charging-v12-spec-and-adopters-agreement)** — USB-IF
  - **读哪里**：SDP/CDP/DCP 端口类型与电流上限。
  - **为什么读**：5V/BC1.2 是最后的回退路径。
- **[Linux Kernel Power Supply Class Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档
  - **读哪里**：充电器/电池属性与状态上报。
  - **为什么读**：把兼容性结果映射到 Linux 侧的用户态/驱动接口。
- **[USB-IF Compliance](https://www.usb.org/compliance)** — USB-IF
  - **读哪里**：PD/Type-C 合规测试项目。
  - **为什么读**：矩阵是内部回归，正式兼容/认证需要合规实验室与真机。

> 下一章进入进阶系统：多口、DRP 与共享功率级，看看当两个口同时要电时，PD 合同如何重新协商。

→ [Ch 29 多口、DRP 与共享功率级](./29-multiport-drp.md)
