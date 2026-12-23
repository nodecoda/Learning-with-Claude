# 练习 B — 充电器功率、保护与多口预算仿真

> **目标**：把 Ch 10–15 的功率级、CC/CV、PPS/AVS 量化、OVP/UVP/OCP/OTP/SCP、热降额和多口分配拼成一个可运行、可断言的仿真器；完成后你能对着输出解释「为什么 20V/5A 会热到 180°C、为什么降额后只剩 36.94W、为什么 65W 双口分给笔记本 49W、手机 16W」。

## 背景与动机

你在 Ch 10–15 学了单点公式：

- buck-boost 的占空比与电感纹波；
- PPS 20mV/50mA、AVS 100mV/50mA 的量化；
- CC/CV 电池曲线；
- OVP/UVP/OCP/OTP/SCP 的去抖与锁存；
- 多口功率分配。

真实充电器不会只考其中一个公式。测试同事会问：

- 「20V/5A 在 45°C 环境、热阻 18°C/W 时还能满功率跑吗？如果不能，代码应该降到多少？」
- 「PPS 设备请求 21.01V/3.5A，你的量化逻辑会不会向上越界？」
- 「SCP 和 OCP 同时看起来像过流，怎么区分？」
- 「65W 双口同时插笔记本和手机，谁拿多少？如果只给 65W，怎么保证都不掉到 0？」

这个练习就是把这些问题做成一个可回归的模拟器：输入场景名，输出结构化字典；再用 pytest 锁住边界。它不替代真实电源/仪器实测，但能在写固件前把逻辑和公式跑通。

## 任务规格

### 输入

- 脚本位置：`embedded/pd_charger/code/practice_b_charger.py`（复用 `charger_power.py`）。
- 支持 `--scenario`：`all` 或 10 个场景之一：
  1. `pps_quantization`：PPS/AVS 量化；
  2. `power_65w`：24V bus、20V/3.25A；
  3. `power_epr_240w`：54V bus、48V/5A；
  4. `thermal_limit`：45°C、Rth=18°C/W、20V/5A 的降额；
  5. `battery_curve`：1S 5000mAh、0% → 充电完成；
  6. `protection_ovp`：22V → OVP；
  7. `protection_ocp`：3.5A → OCP；
  8. `protection_otp`：115°C → OTP；
  9. `protection_scp`：200mV/800mA → SCP；
  10. `multiport_65w`：65W 总预算、笔记本 65W + 手机 20W 请求。

### 输出

每个场景一行，格式：

```text
SCENARIO <name padded to 20> <python dict>
```

字典字段必须与场景语义一致，例如 `power_65w` 至少包含 `mode`、`p_out_w`、`eff`、`p_loss_w`、`tj_c`、`ripple_ma`；`thermal_limit` 至少包含 `raw_tj_c`、`safe_current_ma`、`safe_p_out_w`、`safe_tj_c`。

### 验收标准

- `python practice_b_charger.py --scenario all` 退出码 0，10 个场景全部输出。
- `pytest -q practice_b_test.py` 全部通过（参考实现为 **7 passed**）。
- `thermal_limit` 必须用二分查找找到「结温不超过 `derate_tj_c` 的最大电流」，不能直接写死 1847mA。
- 保护场景必须体现 `debounce_ms=5`：短尖峰不跳闸，持续故障才跳闸并锁存。
- 不能修改 `charger_power.py` 的物理模型来「凑」测试结果；如果模型有已知近似（如 Battery 快照 +6mV），在文档/注释中明说。

### 禁止事项

- 禁止用 `sleep`/随机数/网络；输出必须确定性可复现。
- 禁止把全部场景写成常量返回；每个场景必须调用 `PowerStage`/`Battery`/`ProtectionMonitor`/`allocate_power` 真实计算。
- 禁止伪造「实测效率/温升」；本练习是参数化教学模型，真实产品必须用电子负载、功率计、温箱和示波器验证（`guided`）。

## 期望输出示例

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_b_charger.py
```

实测输出（2026-12-23，Python 3.14.4）：

```text
SCENARIO pps_quantization     {'pps': [(9003, 3010, 9000, 3000), (21001, 3500, 21000, 3000), (3000, 500, 3300, 500), (15000, 2000, 15000, 2000)], 'avs': (48000, 5000)}
SCENARIO power_65w            {'mode': 'buck', 'p_out_w': 65.0, 'eff': 0.93, 'p_loss_w': 4.89, 'tj_c': 64.1, 'ripple_ma': 1111.1}
SCENARIO power_epr_240w       {'mode': 'buck', 'p_out_w': 240.0, 'eff': 0.93, 'p_loss_w': 18.06, 'tj_c': 97.3, 'p_in_w': 258.06}
SCENARIO thermal_limit        {'raw_tj_c': 180.5, 'raw_derate': 0.0, 'safe_current_ma': 1847, 'safe_p_out_w': 36.94, 'safe_tj_c': 95.0, 'safe_derate': 0.998}
SCENARIO battery_curve        {'modes': ['PRECHARGE', 'CC', 'CV', 'DONE'], 'steps': 128, 'final_soc': 98.15, 'terminated': True}
SCENARIO protection_ovp       {'fault': 'OVP', 'latched': True}
SCENARIO protection_ocp       {'fault': 'OCP', 'latched': True}
SCENARIO protection_otp       {'fault': 'OTP', 'latched': True}
SCENARIO protection_scp       {'fault': 'SCP', 'latched': True}
SCENARIO multiport_65w        {'laptop': 49.0, 'phone': 16.0}
```

单场景运行示例：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_b_charger.py --scenario thermal_limit
```

边界输入示例（PPS 量化）：

```text
请求 21001mV/3500mA -> 钳位到 PPS 21000mV/3000mA
请求  3000mV/ 500mA -> 钳位到 PPS  3300mV/ 500mA
请求 48333mV/5010mA -> 钳位到 AVS 48000mV/5000mA
```

## 输入参数与预期数值速查

动手前先核对下面这张表，避免把「模型假设」和「你的实现错误」混在一起：

| 场景 | 关键输入 | 期望输出 | 考察点 |
|---|---|---|---|
| `pps_quantization` | 9003/3010、21001/3500、3000/500、15000/2000；AVS 48333/5010 | 9000/3000、21000/3000、3300/500、15000/2000；AVS 48000/5000 | 先钳位再按步进向下取整 |
| `power_65w` | `vin=24V`，20V/3.25A | 65W，eff 0.93，损耗 4.89W，Tj 64.1°C，纹波 1111mA | 占空比、损耗、结温、电流纹波 |
| `power_epr_240w` | `vin=54V`，Rth=4°C/W，48V/5A | 240W，loss 18.06W，Tj 97.3°C，Pin 258.06W | 高压大功率的效率与热 |
| `thermal_limit` | 45°C，Rth=18°C/W，20V/5A | raw Tj 180.5°C；安全电流 1847mA；36.94W；95.0°C | 二分求「不超阈值」的最大电流 |
| `battery_curve` | 1S 5000mAh，0%，4.2V，3A，60s/步 | PRECHARGE→CC→CV→DONE，128 步，SOC 98.15% | 充电阶段与终止条件 |
| `protection_ovp` | 22V，持续 8ms | OVP，锁存 | 5ms 去抖后跳闸 |
| `protection_ocp` | 3.5A，持续 8ms | OCP，锁存 | 阈值 + 去抖 |
| `protection_otp` | 115°C，持续 8ms | OTP，锁存 | 温度保护与锁存 |
| `protection_scp` | 200mV/800mA，持续 8ms | SCP，锁存 | 低电压 + 电流同时判定 |
| `multiport_65w` | 65W 预算，笔记本 65W + 手机 20W | 49W + 16W | 先保最小再按比例分配 |

注意：`power_65w` 的 65W 是 **PDO 声称的最大值**，在 `PowerStage` 里按 20V/3.25A 计算；`normal_20v` 在 Final 里走 3A 线缆会被钳成 60W。两者不矛盾，是不同场景。

## 如果你卡住了

1. **先看 `charger_power.py` 的输入输出**：`PowerStage.operate(vout_mv, iload_ma)` 返回 dict，里面有 `tj_c`、`derate`、`p_loss_w`；先单独调用它，确认字段名。
2. **PPS/AVS 量化为什么 9003 → 9000？** 因为 PPS 电压步进 20mV，`(9003 // 20) * 20 = 9000`；电流步进 50mA，`(3010 // 50) * 50 = 3000`。先钳位再向下取整，顺序不同会导致边界（3000mV）结果不同。
3. **热降额为什么用二分？** `operate()` 的 `tj_c` 随电流增大而升高，但 `derate` 在 95–125°C 之间线性变化；直接用 `derate` 反推容易受效率/轻载分段影响。二分找「`tj_c <= 95` 的最大整数 mA」最稳。
4. **保护为什么循环 8 次？** `ProtectionMonitor(debounce_ms=5)` 每次 `sample(..., dt_ms=1)` 增加 1ms；持续故障第 5 次才跳闸。循环 8 次足够覆盖 5ms 去抖；不要一上来就断言第 1 次跳闸。
5. **多口为什么是 49/16 而不是 50/15？** `allocate_power` 先保每口 5W，再把剩余 55W 按需求比例分配；笔记本需求 60W、手机需求 15W，按 4:1 分得 44W/11W，加上 5W 后为 49W/16W。看懂这个分配策略后，再考虑更真实的产品策略。

## 分段实作建议

1. **第 1 步：量化函数**。实现 `run_pps_quantization`：对 4 组 PPS 请求调用 `quantize_pps`，对 1 组 AVS 请求调用 `quantize_avs`。先跑单场景，确认 4 个 tuple 和 `(48000, 5000)`。
2. **第 2 步：功率级**。实现 `power_65w` 与 `power_epr_240w`：分别用 `PowerStage(vin_mv=24000)` 和 `PowerStage(vin_mv=54000, rth_c_per_w=4.0)`；输出字段对齐期望。
3. **第 3 步：热降额**。实现 `thermal_limited_current` 二分（`lo=0, hi=requested_ma`），再实现 `run_thermal_limit`：先算 raw，再算 safe。注意 safe 的 `tj_c` 要 ≤ 95.0，safe `derate` 接近 1。
4. **第 4 步：电池与保护**。`Battery(capacity_mah=5000, soc_pct=0).run(4200, 3000, dt_s=60, max_steps=400)`；保护统一封装 `_protection(vbus, ibus, tj)`，循环 8 次采样并返回 `fault`/`latched`。
5. **第 5 步：多口与 CLI**。`allocate_power(65.0, [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)])`；用 `argparse` 支持 `--scenario all` 和单场景，最后跑全量 pytest。

## 完整参考解答

<details>
<summary>展开参考实现（关键代码 + 解释）</summary>

完整可运行文件在 [`code/practice_b_charger.py`](./code/practice_b_charger.py)，共约 130 行。核心路径如下：

```python
from charger_power import (
    Battery, PortRequest, PowerStage, ProtectionMonitor, allocate_power,
    quantize_avs, quantize_pps,
)


def thermal_limited_current(ps: PowerStage, vout_mv: int, requested_ma: int) -> int:
    """二分查找：在不触发降额（Tj <= derate_tj_c）前提下的最大电流。"""
    lo, hi = 0, requested_ma
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ps.operate(vout_mv, mid)["tj_c"] <= ps.derate_tj_c:
            lo = mid
        else:
            hi = mid - 1
    return lo


def run_power_65w() -> dict:
    ps = PowerStage(vin_mv=24000)
    op = ps.operate(20000, 3250)
    return {"mode": op["mode"], "p_out_w": op["p_out_w"], "eff": op["eff"],
            "p_loss_w": op["p_loss_w"], "tj_c": op["tj_c"],
            "ripple_ma": op["ripple_ma"]}


def run_power_epr_240w() -> dict:
    ps = PowerStage(vin_mv=54000, rth_c_per_w=4.0, ambient_c=25.0)
    op = ps.operate(48000, 5000)
    return {"mode": op["mode"], "p_out_w": op["p_out_w"], "eff": op["eff"],
            "p_loss_w": op["p_loss_w"], "tj_c": op["tj_c"],
            "p_in_w": op["p_in_w"]}


def run_thermal_limit() -> dict:
    hot = PowerStage(vin_mv=27000, rth_c_per_w=18.0, ambient_c=45.0)
    raw = hot.operate(20000, 5000)
    safe_i = thermal_limited_current(hot, 20000, 5000)
    safe = hot.operate(20000, safe_i)
    return {"raw_tj_c": raw["tj_c"], "raw_derate": raw["derate"],
            "safe_current_ma": safe_i, "safe_p_out_w": safe["p_out_w"],
            "safe_tj_c": safe["tj_c"], "safe_derate": safe["derate"]}
```

**为什么这样写？**

- `PowerStage` 默认 `vin_mv=24000`、`efficiency=0.93`、`rth_c_per_w=8.0`、`ambient_c=25.0`、`derate_tj_c=95.0`、`max_tj_c=125.0`。`operate()` 用 `p_out_w = V*I`、`p_in_w = p_out_w/eff`、`p_loss_w = p_in - p_out`、`tj_c = ambient + p_loss*Rth`。
- `thermal_limit` 的 raw 在 20V/5A（100W）时：`p_out=100W`，`p_in=107.53W`，`p_loss=7.53W`，`tj=45 + 7.53*18 = 180.5°C`，超过 `max_tj_c=125`，所以 `derate=0.0`（模型给出的降额系数为 0，表示满功率不可用）。二分找到 1847mA：此时 `p_out=36.94W`、`p_in=39.72W`、`p_loss=2.78W`、`tj=95.0°C`，刚好在降额阈值上，`derate` 约 0.998（浮点/取整）。
- 保护循环：

```python
def _protection(vbus_mv: int, ibus_ma: int, tj_c: float) -> dict:
    mon = ProtectionMonitor(debounce_ms=5)
    tripped = None
    for _ in range(8):
        f = mon.sample(vbus_mv, ibus_ma, tj_c)
        if f is not None:
            tripped = f.code
            break
    return {"fault": tripped, "latched": bool(mon.tripped)}
```

`ProtectionMonitor._classify` 的顺序是 SCP → OVP → OCP → UVP → OTP。SCP 要求同时满足 `vbus <= 500mV` 且 `ibus >= 500mA`；所以 200mV/800mA 判 SCP，不会误判成 UVP。OVP 是 `vbus > 21500mV`，OCP 是 `ibus > 3300mA`，OTP 是 `tj >= 110°C`。

- 电池曲线：

```python
def run_battery_curve() -> dict:
    bat = Battery(capacity_mah=5000, soc_pct=0)
    samples = bat.run(4200, 3000, dt_s=60, max_steps=400)
    modes = []
    for s in samples:
        if not modes or modes[-1] != s["mode"]:
            modes.append(s["mode"])
    return {"modes": modes, "steps": len(samples),
            "final_soc": samples[-1]["soc_pct"],
            "terminated": samples[-1]["terminated"]}
```

从 0% 开始先进入 `PRECHARGE`（小电流），然后 `CC`（3A），端电压接近 4.2V 后进入 `CV`（电流指数下降），最后在电流 < 300mA 时终止为 `DONE`，共 128 步（每步 60s），最终 SOC 98.15%。注意：模型是线性 OCV + 内阻近似，不是真实电芯查表；真实产品要根据电芯规格、温度、老化做充电策略，且 2S 还需要均衡/BMS。

- 多口：

```python
def run_multiport_65w() -> dict:
    reqs = [PortRequest("laptop", 65.0), PortRequest("phone", 20.0)]
    return allocate_power(65.0, reqs)
```

`allocate_power` 先给每口 `min_w=5W`，剩余 55W 按未满足需求比例分：笔记本 60W、手机 15W，总 75W，比例 4:1 → 44W/11W，最终 49W/16W。

</details>

## 逐场景手算过程

看懂公式比背输出更重要。下面按默认参数（`L=10µH`、`fsw=300kHz`、`η=0.93`、`Rth=8°C/W`、`Ta=25°C`）把关键数字手算一遍：

### 功率级 65W（buck）

- 输出：20V × 3.25A = **65.0W**。
- 损耗：`Ploss = Pout × (1/η - 1) = 65 × 0.07527 = 4.89W`。
- 结温：`Tj = Ta + Ploss × Rth = 25 + 4.89 × 8 = 64.1°C`。
- 占空比：`D = Vout / Vin = 20 / 24 = 0.8333`。
- 纹波：`ΔI = (Vin - Vout) × D / (L × fsw) = 4 × 0.8333 / (10e-6 × 300e3) = 1.111A = 1111mA`。

### EPR 240W（48V/5A）

- 输出：48 × 5 = **240W**；输入 `240 / 0.93 = 258.06W`；损耗 18.06W。
- 结温：`25 + 18.06 × 4 = 97.3°C`，已经贴近 95°C 降额区，说明 240W 的热余量比 65W 紧得多。
- 占空比：`D = 48 / 54 = 0.8889`；纹波 `ΔI = 6 × 0.8889 / 3 = 1.78A`。

### 热降额（45°C、Rth=18°C/W、20V/5A）

- 请求 5A 时 `Pout=100W`，`Ploss=7.53W`，`Tj=45+7.53×18=180.5°C`，远超 95°C，`derate=0.0`。
- 要在 95°C 内，允许损耗 `(95-45)/18 = 2.78W`；按 η=0.93 反推 `Pout ≈ 2.78×0.93/0.07 = 36.9W`。
- 对应电流 `36.9W / 20V ≈ 1.85A`，整数 mA 搜索得到 **1847mA**、**36.94W**、**95.0°C**。
- 二分法的价值：不用手推 η/降额分段，只依赖「`Tj` 随电流单调增加」这一性质。

### 电池曲线（1S 5000mAh）

- 0% 起步先 `PRECHARGE`（小电流唤醒），到阈值后进入 `CC`（3A 恒流），端电压接近 4.2V 后进入 `CV`（电流衰减），最后电流 < 300mA 终止。
- 128 步 × 60s ≈ 2.13 小时；最终 SOC 98.15%。这是线性 OCV + 内阻的简化模型，真实电芯还需温度、老化与查表。

### 多口 65W

- 先给两口各保 5W，剩余 55W。
- 缺口：笔记本 `65-5=60W`，手机 `20-5=15W`，总缺口 75W，按 60:15 = 4:1 分 55W。
- 笔记本 `5 + 44 = 49W`，手机 `5 + 11 = 16W`，总计正好 65W。

### 参数敏感性：改哪个数最影响结论

用 `PowerStage` 做几个单参数实验，能帮你建立「工程直觉」而不是死记输出：

| 改动 | 65W 结温变化 | 对设计的影响 | 现实中对应什么 |
|---|---|---|---|
| `efficiency` 0.93 → 0.90 | 64.1 → 69.7°C | 每降 1% 效率，损耗约多 0.8W | 选更低 Rds(on)/更好磁性元件 |
| `rth_c_per_w` 8 → 12 | 64.1 → 83.7°C | 散热面积/风道不足会迅速吃掉余量 | PCB 铜箔、外壳、导热垫 |
| `ambient_c` 25 → 45 | 64.1 → 84.1°C | 高温环境是降额的主要触发条件 | 密闭适配器、车载、夏季 |
| `inductance_uh` 10 → 4.7 | 纹波约翻倍 | 纹波大→电容/EMI 压力大 | 电感体积与成本 trade-off |
| `freq_khz` 300 → 150 | 纹波翻倍 | 低频损耗可能低但磁性元件大 | 开关损耗 vs 电感体积 |

这些改动不需要改模型代码，只要在脚本里临时改构造参数，再重跑 `--scenario all` 和 pytest（如果改的是默认值，记得改回）。

验收前最后确认三件事：

1. `python practice_b_charger.py --scenario all` 的 10 行输出与「期望输出示例」一致；
2. `pytest -q practice_b_test.py` 为 7 passed；
3. 随机抽一个场景，把公式手算一遍，确认不是照抄常量。

## 测试要求

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/practice_b_test.py
```

实测结果：

```text
.......                                                                  [100%]
7 passed in 0.03s
```

测试覆盖：

1. PPS/AVS 量化边界（向下取整与钳位）；
2. 65W 与 240W 功率级输出（效率/损耗/结温）；
3. 热降额二分结果（safe 电流/功率/结温）；
4. 电池充电路径包含 PRECHARGE→CC→CV→DONE；
5. OVP/OCP/OTP/SCP 四类保护均跳闸并锁存；
6. 多口分配总和不超过 65W；
7. 每个场景可由 CLI 单独触发且输出字段完整。

## 常见错误与排查

| 现象 | 可能原因 | 定位方法 | 修复 |
|---|---|---|---|
| `9003mV` 量化成 `9020mV` | 用了四舍五入或 `ceil` | 打印 `(v // 20) * 20` | 先 clamp 到 [3300, 21000] 再向下取整 |
| `3000mV` 被量化成 `3000mV` | 先量化后钳位 | 对照 3300mV 下限 | 顺序改成「先钳位、再量化」 |
| `safe_current_ma=2000` 而不是 1847 | 写死或二分上界错 | 打印二分区间和每次 `tj_c` | 在 `[0, requested]` 上找满足 `tj <= 95` 的最大值 |
| `safe_tj_c > 95.0` | 二分工整时取了上界 | 断言 `tj <= derate_tj_c` | 返回 `lo` 而不是 `hi`；浮点比较留 1e-6 |
| 保护第 1 次采样就跳闸 | 没计 `debounce_ms` | 打印每次 `trip` 与 `elapsed_ms` | 第 5 个 1ms 样本才锁存；前 4 次返回 `None` |
| SCP 被误判成 OCP | 判定顺序先查电流 | 看 `ProtectionMonitor.sample` 的顺序 | 先判 SCP（低电压+过流），再 OCP/OVP/UVP/OTP |
| 多口得到 50/15 | 直接按需求比例分 65W | 看 `allocate_power` 的最小保证 | 先每口 5W，再分剩余 55W，得到 49/16 |
| 电池步数偏少/偏多 | `dt_s` 或终止电流写错 | 打印最后 5 步电流/SOC | 终止条件 `I < 300mA`；1S 终止电压 4.2V |
| 纹波算成 0 | 没把电感电流纹波换算成 mA | 检查 `ripple_ma` 单位 | `ΔI = Vout*(1-D)/(L*fsw)`，单位 A→mA |
| 结果每次运行不同 | 用了随机/时间 | 搜 `random`、`time` | 全部确定性输入，禁止 sleep/随机数 |

调试时建议按「单场景 → 断言 → 全量」三步走：

```bash
# 1) 只跑一个场景，看完整 dict
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_b_charger.py --scenario thermal_limit

# 2) 跑对应测试，看断言的期望值
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/practice_b_test.py -x

# 3) 再跑全部场景，确认没有回归
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_b_charger.py --scenario all
```

## 加分挑战

1. **系统级热折返**：把 `thermal_limited_current` 扩展成「多口场景」：当总功率超过 65W 时，按端口优先级先降手机、再降笔记本，并输出新的合同（V/I）。
2. **PPS 环路量化**：给定目标 9.003V，模拟 12-bit PWM 在 20V 输出下的步进，计算最大稳态误差；再对比 16-bit PWM。
3. **保护去抖调参**：把 `debounce_ms` 改成 2/5/10，喂入 1ms 尖峰、3ms 持续、10ms 持续故障，画出「误跳闸 vs 响应延迟」的取舍表。
4. **多口 + OTP**：当 Tj ≥ 105°C 时把总预算降到 45W，≥ 118°C 时进入 OTP 安全态，冷却到 90°C 以下才允许恢复；用 pytest 断言状态轨迹。
5. **真实数据替换**：找一颗实际 buck-boost 控制器 datasheet，把 `efficiency`、`fsw`、`L`、`Rds_on` 换成真实参数，再解释为什么你的热余量够/不够。

## 交付清单

完成本练习后，你的目录里应当有：

- `code/practice_b_charger.py`：10 个场景的完整实现与 CLI；
- `code/practice_b_test.py`：7 项 pytest 断言；
- 一份自己的参数敏感性记录（至少改 2 个参数并解释结果）；
- 一段能向面试官讲清「1847mA 为什么不是拍脑袋」的 60 秒说明。

## 本章重点整理

- 功率级模型输入是目标 V/I 和板级参数（Vin、L、fsw、效率、Rth、Tj 阈值），输出是占空比、纹波、损耗、结温与降额；不要把 PDO 表当成孤立的协议数字。
- PPS/AVS 必须先钳位再按步进向下取整；20mV/50mA 与 100mV/50mA 是实现精度要求，不是装饰。
- 热降额是一个求解问题：给定 Rth/环境/阈值，反推允许的最大电流；二分法是清晰可靠的实现。
- 保护必须「去抖 + 锁存 + 安全态」；SCP/OVP/OCP/UVP/OTP 的判定顺序会决定故障码归类。
- 多口分配是策略问题：先保最小、再按需求比例、最后降级；真实产品还要考虑线缆、PDO 档位、优先级和热折返。

## 自我检核

- [ ] 能解释 `raw_tj_c=180.5` 是怎么从 100W 和 Rth=18 算出来的
- [ ] 能说出为什么 `safe_current_ma` 是 1847 而不是 2000 或 3000
- [ ] 能解释 9003mV 为什么量化到 9000mV，而 3000mV 为什么量化到 3300mV
- [ ] 能区分 SCP 与 OCP/UVP，并说明 `ProtectionMonitor` 的判定顺序
- [ ] 能说清 65W 双口 49W/16W 的分配过程，以及为什么不是 50W/15W
- [ ] 知道哪些结论只适用于教学模型，必须用真实仪器验证（`guided`）

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF
  - **读哪里**：PDO/RDO 的 PPS/AVS 字段、电流/电压步进、EPR 规则。
  - **为什么读**：练习中的量化和 PDO 档位最终要回到 spec；尤其是 20mV/50mA 与 100mV/50mA 的边界。
- **[IEC 62368-1](https://webstore.iec.ch/en/publication/27749)** — IEC
  - **读哪里**：音视频/IT 设备安全、温升、过压/过流/防火外壳相关条款（需购买标准全文）。
  - **为什么读**：保护与热设计不是「能跑就行」，最终要过安规；本练习的 OTP/OVP 只是软件侧一部分。
- **[Linux Kernel Power Supply Class Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档
  - **读哪里**：`POWER_SUPPLY_PROP_*`、充电电流/电压限制、状态机与热管理接口。
  - **为什么读**：把练习中的功率/热/电池模型映射到真实 Linux 充电框架，对应 Ch 32。
- **[TI Power Management & USB Type-C/PD 产品页](https://www.ti.com/power-management/overview.html)** — Texas Instruments
  - **读哪里**：buck-boost 控制器、USB PD 控制器、电池充电 IC 的应用笔记与数据手册。
  - **为什么读**：把教学模型里的效率、Rth、开关频率换成真实器件参数，练习选型。
- **《Fundamentals of Power Electronics》** — Robert W. Erickson, Dragan Maksimović（Springer）
  - **读哪里**：Buck/Boost/Buck-Boost 第 2–5 章、损耗与热设计相关章节。
  - **为什么读**：Ch 10–12 与本练习的公式来源；想进一步做环路补偿时读第 9–10 章。

> 下一章进入 MCU 固件：从 Cortex-M 启动、链接脚本、时钟和内存布局开始，把协议和功率模型落到真实芯片上。

→ [Ch 16 Cortex-M 启动与 MCU 平台](./16-mcu-boot-platform.md)
