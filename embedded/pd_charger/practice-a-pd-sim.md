# 练习 A — Type-C/PD 报文与 Source/Sink 状态机仿真

> 把 Ch 03–08 的 CC 检测、PDO/RDO、GoodCRC 重试、Soft/Hard Reset、PPS 调压、线缆 e-marker 串成一个可运行、可断言的 Python 仿真；用 pytest 把协议行为锁成可重复回归。

## 目标

完成本练习后，你能：

- 读懂 `pd_core.py` 的 `PDSimulator` 如何产生 `Source_Capabilities → Request → Accept → PS_RDY` 迹线，以及 `tx`、`retries`、`hard_resets` 的计数口径；
- 独立实现 9 个场景：`fixed_20v`、`pps_charge`、`reject_overcurrent`、`goodcrc_retry`、`goodcrc_exhaust`、`soft_reset`、`get_source_cap`、`cable_3a_limit`、`epr_48v_cable_check`；
- 用 `Cable.limit` 把“协议协商成功”和“线缆实际允许”分开，理解 3A/5A/EPR 的降级边界；
- 运行并解释 `practice_a_pd_sim.py` 的真实输出，以及 `practice_a_test.py` 的 11 项回归断言。

## 背景与动机

真实 PD 调试最常见的问题不是“PDO 不会编码”，而是**状态和计数对不上**：

- 为什么 65W 固定档握手是 4 条消息，而不是 5 条？GoodCRC 算不算 `tx`？
- 为什么请求 5A 被 Reject 后，电压还是 5000mV、电流却是 0mA？
- 为什么连续丢 3 次 GoodCRC 后 `retries=2`，而不是 3？Hard Reset 后合同去哪了？
- Soft Reset 为什么保留 20V/3.25A 合同，却把 `MessageID` 归零？
- 为什么 PDO 写了 5A，线缆却是 3A？为什么 48V/5A 需要 EPR e-marker？

这些问题在示波器上很难直接看出来，但在协议仿真里可以精确复现。本练习让你先把状态机、计数器和线缆策略跑通；等拿到真实硬件，再用协议分析仪去验证波形和时序。

参考实现和测试已经放在仓库里：

- 仿真脚本：`embedded/pd_charger/code/practice_a_pd_sim.py`
- 测试脚本：`embedded/pd_charger/code/practice_a_test.py`
- 协议核心：`embedded/pd_charger/code/pd_core.py`

建议先自己读 `pd_core.py` 的 `PDSimulator.request_fixed`、`request_pps`、`soft_reset`、`_exchange`，再对照本练习的实现。若你想重写，建议复制到临时目录或自己的练习分支，不要直接改课程代码。

## 任务规格

### 输入、输出与运行方式

| 项目 | 说明 |
|---|---|
| 输入 | 场景名（`fixed_20v` 等 9 个之一，或 `all`）；内部使用 `standard_source_pdos("65w")` / `standard_source_pdos("100w")` 生成 PDO 表 |
| 入口 | `SCENARIOS` 列表、`scenario(name)` 分发函数、`main()` 命令行 |
| 命令行 | `--scenario {all,fixed_20v,pps_charge,reject_overcurrent,goodcrc_retry,goodcrc_exhaust,soft_reset,get_source_cap,cable_3a_limit,epr_48v_cable_check}` |
| 输出 | 每个场景返回一个 `dict`；`main()` 打印时去掉 `trace`，输出 `SCENARIO <name> <brief>` |
| 公共字段（`_summary` 场景） | `ok`、`contract`、`voltage_mv`、`current_ma`、`final_state`、`tx`、`retries`、`hard_resets`、`soft_resets` |
| 场景字段 | `trace`、`step1`/`step2`、`before`/`after`、`src_msg_id`/`snk_msg_id`、`source_cap_frames`、`cable`/`cable_limited`、`good_cable`/`bad_cable`/`good_ok`/`bad_limited` |

`pps_charge`、`soft_reset`、`get_source_cap`、`epr_48v_cable_check` 返回自定义字典，字段以“期望输出”为准；其余场景通过 `_summary` 返回公共字段，并可按需附加 `trace` 等字段。

PDO 表背景（来自 `pd_core.standard_source_pdos`）：

- `65w`：PDO #1 5V/3A、#2 9V/3A、#3 15V/3A、#4 20V/3.25A、#5 PPS 3.3–21V/3A。
- `100w`：PDO #1 5V/3A、#2 9V/3A、#3 15V/3A、#4 20V/5A、#5 PPS 3.3–21V/3A。

注意 PDO 编号从 1 开始（`request_fixed(4, ...)` 选的是 #4），但 Python 列表访问是 `pdos[pdo_index - 1]`。

### 九个场景

| 场景 | 输入/触发 | 预期关键结果 |
|---|---|---|
| `fixed_20v` | 65W 表；`attach()`；`request_fixed(4, 3250)` | `ok=True`；`fixed pdo#4 20000mV/3250mA`；`SRC_READY`；`tx=4`；`retries=0` |
| `pps_charge` | 100W 表；`request_pps(5, 9000, 3000)`，再 `request_pps(5, 5000, 2000)` | `ok=True`；step1 `pps pdo#5 9000mV/3000mA`；step2 `pps pdo#5 5000mV/2000mA`；`tx=7` |
| `reject_overcurrent` | 65W 表；`request_fixed(4, 5000)`（PDO #4 上限 3250mA） | `ok=False`；仍 `5000mV/0mA`；`SRC_CAPABILITY`；`tx=2`；trace 含 `Reject` |
| `goodcrc_retry` | 65W 表；`drop_goodcrc=(2,)`；`request_fixed(4, 3250)` | 首次 Request GoodCRC 丢失，重试后成功；`ok=True`；`retries=1`；`tx=5`；`20000mV` |
| `goodcrc_exhaust` | 65W 表；`drop_goodcrc=(2, 3, 4)`；`request_fixed(4, 3250)` | 3 次 Request 都丢 GoodCRC；`ok=False`；`retries=2`；`hard_resets=1`；合同回默认；`SRC_DISABLED` |
| `soft_reset` | 65W 表；先 `fixed_20v` 握手；再 `soft_reset("sink")` | 合同保持 `20000mV/3250mA`；`soft_resets=1`；`src_msg_id=0`、`snk_msg_id=0` |
| `get_source_cap` | 65W 表；先 `fixed_20v` 握手；再 `get_source_cap()` | `ok=True`；合同不变；`Source_Capabilities` 在 trace 中出现 2 次 |
| `cable_3a_limit` | 被动 3A 线缆；100W 表（PDO #4 20V/5A）；`cable.limit(20000, 5000)` | 限制为 `(20000, 3000, True)`；请求 3000mA 成功；`20000mV/3000mA`；`cable_limited=True` |
| `epr_48v_cable_check` | 好线缆：e-marked/5A/EPR；坏线缆：被动 3A；均请求 48V/5A | 好线缆 `(48000, 5000, False)`；坏线缆 `(20000, 3000, True)`；`good_ok=True`、`bad_limited=True` |

几个必须记住的计数口径：

- `tx` 是**实际发送的 PD 消息尝试次数**，包括重试；GoodCRC 是接收方回给发送方的确认，不计入 `tx`。
- `retries` 是“重发次数”，不是“总尝试次数”。`max_retries=2` 表示最多 3 次尝试：`retries` 最多加到 2，第 3 次失败触发 Hard Reset。
- `drop_goodcrc` 用的是**全局 `tx_index`**（从 1 开始），不是“第几条业务消息”。`attach()` 的 `Source_Capabilities` 已经占用了 `tx_index=1`，所以第一次 Request 是 `tx_index=2`。
- `Contract.describe()` 的默认合同是 `default pdo#0 5000mV/0mA`：VBUS 仍是 vSafe5V，但还没有有效电流合同。

## 期望输出

运行全部场景：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_a_pd_sim.py
```

实测输出（2026-12-23，Linux x86_64）：

```text
SCENARIO fixed_20v              {'ok': True, 'contract': 'fixed pdo#4 20000mV/3250mA', 'voltage_mv': 20000, 'current_ma': 3250, 'final_state': 'SRC_READY', 'tx': 4, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0}
SCENARIO pps_charge             {'ok': True, 'step1': 'pps pdo#5 9000mV/3000mA', 'step2': 'pps pdo#5 5000mV/2000mA', 'voltage_mv': 5000, 'current_ma': 2000, 'tx': 7}
SCENARIO reject_overcurrent     {'ok': False, 'contract': 'default pdo#0 5000mV/0mA', 'voltage_mv': 5000, 'current_ma': 0, 'final_state': 'SRC_CAPABILITY', 'tx': 2, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0}
SCENARIO goodcrc_retry          {'ok': True, 'contract': 'fixed pdo#4 20000mV/3250mA', 'voltage_mv': 20000, 'current_ma': 3250, 'final_state': 'SRC_READY', 'tx': 5, 'retries': 1, 'hard_resets': 0, 'soft_resets': 0}
SCENARIO goodcrc_exhaust        {'ok': False, 'contract': 'default pdo#0 5000mV/0mA', 'voltage_mv': 5000, 'current_ma': 0, 'final_state': 'SRC_DISABLED', 'tx': 4, 'retries': 2, 'hard_resets': 1, 'soft_resets': 0}
SCENARIO soft_reset             {'ok': True, 'before': 'fixed pdo#4 20000mV/3250mA', 'after': 'fixed pdo#4 20000mV/3250mA', 'soft_resets': 1, 'src_msg_id': 0, 'snk_msg_id': 0}
SCENARIO get_source_cap         {'ok': True, 'contract': 'fixed pdo#4 20000mV/3250mA', 'source_cap_frames': 2}
SCENARIO cable_3a_limit         {'ok': True, 'contract': 'fixed pdo#4 20000mV/3000mA', 'voltage_mv': 20000, 'current_ma': 3000, 'final_state': 'SRC_READY', 'tx': 4, 'retries': 0, 'hard_resets': 0, 'soft_resets': 0, 'cable': (20000, 3000), 'cable_limited': True}
SCENARIO epr_48v_cable_check    {'good_cable': (48000, 5000, False), 'bad_cable': (20000, 3000, True), 'good_ok': True, 'bad_limited': True}
```

只跑一个场景（例如 `fixed_20v`）：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/practice_a_pd_sim.py --scenario fixed_20v
```

`main()` 打印时会去掉 `trace`，但测试会检查 `r["trace"]`。例如 `reject_overcurrent` 的 trace 必须包含 `Reject`，`goodcrc_exhaust` 的 trace 以 `EVT HARD_RESET ...` 收尾。需要看 trace 时，用 Python 调用 `scenario(name)["trace"]`，不要修改 `main()` 的输出格式。

## 如果你卡住了

- **导入失败**：从仓库根目录运行脚本时，Python 会把脚本所在目录加入 `sys.path`，所以 `from pd_core import ...` 能找到同目录的 `pd_core.py`；pytest 里则由 `practice_a_test.py` 第 5 行把 `code/` 插入 `sys.path`。如果你把代码复制到别处，记得同时复制 `pd_core.py` 或设置 `PYTHONPATH`。
- **PDO 编号对不上**：`request_fixed(4, 3250)` 用的是 1-based 的 #4；65W 表的 #4 是 20V/3.25A，100W 表的 #4 是 20V/5A。先打印 `standard_source_pdos("65w")` 和 `("100w")` 再写断言。
- **`tx` / `retries` / `hard_resets` 对不上**：先数“谁发了什么”，不要把 GoodCRC 算进去；重试的每一次重发都会让 `tx` 加 1。`fixed_20v` 是 `SourceCap + Request + Accept + PS_RDY = 4`，`pps_charge` 是 `1 + 3 + 3 = 7`。`max_retries=2` 是最多重试 2 次、总尝试 3 次；连续 3 次失败时 `retries=2`、`hard_resets=1`，`drop_goodcrc=(2, 3, 4)` 对应第 1 次 `Source_Capabilities` 之后的 3 次 Request 尝试。
- **线缆场景对不上**：先单独测 `Cable.limit(20000, 5000)` 和 `Cable.limit(48000, 5000)`；注意 `Cable.limit` 先看电流（>3000 且无 e-marker 就降到 3000，再按 `rated_current_ma` 钳制），再看电压（>20000 且无 EPR e-marker 就降到 20000）。
- **Soft Reset / Get_Source_Cap 计数对不上**：Soft Reset 保留 `Contract`，只把双方的 Message ID 归零；`get_source_cap()` 会再发一次 `Source_Capabilities`，所以 trace 里的 `Source_Capabilities` 出现 2 次。

## 分段实作建议

1. **先跑基线、读 PDO 表**：运行 `practice_a_pd_sim.py` 和 pytest，确认 11 项通过；用 Python 打印 `standard_source_pdos("65w")` / `("100w")` 的每个 PDO，记下 #4、#5 的电压/电流。
2. **先做纯函数 `Cable.limit`**：先实现 3A 被动线、5A e-marked 线、EPR 5A 线三种情况；用 `test_cable_limit_direct` 的两个断言锁定行为，再接入 `cable_3a_limit` 和 `epr_48v_cable_check`。
3. **做固定档和 PPS**：实现 `fixed_20v`、`pps_charge`、`reject_overcurrent`；重点核对 `tx`、`contract`、`final_state`，以及 Reject 分支为什么不发 `Request`。
4. **做 GoodCRC 故障注入**：实现 `goodcrc_retry`、`goodcrc_exhaust`，用 `drop_goodcrc=(2,)` 和 `(2, 3, 4)` 观察 `attempt=1/2/3`、`retries`、`hard_resets`；理解 `_exchange` 的重试循环。
5. **做 Soft Reset / Get_Source_Cap / 分发与 CLI**：实现 `soft_reset`、`get_source_cap`，再接 `DISPATCH`、`scenario()`、`main()`；最后跑 `pytest -q`，确保 9 个场景、确定性测试和线缆直测共 11 项全部通过。

## 完整参考解答

完整文件：`embedded/pd_charger/code/practice_a_pd_sim.py`；测试：`embedded/pd_charger/code/practice_a_test.py`。下面是关键代码与解释（节选，行号以当前仓库为准）。

<details>
<summary>点击展开：关键实现与逐段解释</summary>

### 1. 线缆能力：`Cable.limit`

```python
@dataclass
class Cable:
    """把线缆能力从协议栈里独立出来：协议协商成功 ≠ 线缆允许。"""

    name: str = "passive-3a"
    e_marked: bool = False
    rated_current_ma: int = 3000
    epr_capable: bool = False

    def limit(self, voltage_mv: int, current_ma: int) -> tuple[int, int, bool]:
        """返回实际可提供的 (voltage_mv, current_ma, limited)。"""
        limited = False
        v = voltage_mv
        i = current_ma
        if i > 3000 and not (self.e_marked and self.rated_current_ma >= i):
            i = min(i, 3000)
            limited = True
        if i > self.rated_current_ma:
            i = self.rated_current_ma
            limited = True
        if v > 20000 and not (self.e_marked and self.epr_capable):
            v = 20000
            limited = True
        return v, i, limited
```

解释：

- 没有 e-marker 的线缆不能超过 3A；即使有 e-marker，也不能超过 `rated_current_ma`。
- 超过 20V（进入 EPR 范围）必须同时满足 `e_marked=True` 和 `epr_capable=True`；否则电压钳回 20V。
- 返回的第三个布尔值 `limited` 表示是否发生了降级。`cable_3a_limit` 和 `epr_48v_cable_check` 都用它来断言“线缆确实限制了”。
- 真实产品应在 Source 选择 PDO/接受 Request 之前就检查线缆能力，而不是等 Sink 请求后再截断；这里的 `Cable` 是把这条策略独立出来，方便测试。

### 2. 统一摘要：`_summary`

```python
def _summary(res, **extra) -> dict:
    out = {
        "ok": res.ok,
        "contract": res.contract.describe(),
        "voltage_mv": res.contract.voltage_mv,
        "current_ma": res.contract.current_ma,
        "final_state": res.final_state,
        "tx": res.messages_sent,
        "retries": res.retries,
        "hard_resets": res.hard_resets,
        "soft_resets": res.soft_resets,
    }
    out.update(extra)
    return out
```

解释：`PDResult` 已经包含合同、状态机和计数；`_summary` 把它们转成可打印/可断言的字典，并允许用 `extra` 附加 `trace`、`cable`、`cable_limited`。`trace` 只用于测试，`main()` 会过滤掉它。

### 3. 固定档 / PPS / Reject

```python
def run_fixed_20v() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    return _summary(res, trace=res.trace)


def run_pps_charge() -> dict:
    sim = PDSimulator(standard_source_pdos("100w"))
    assert sim.attach()
    r1 = sim.request_pps(5, 9000, 3000)
    first = Contract(**r1.contract.__dict__)
    r2 = sim.request_pps(5, 5000, 2000)
    return {
        "ok": r1.ok and r2.ok,
        "step1": first.describe(),
        "step2": r2.contract.describe(),
        "voltage_mv": r2.contract.voltage_mv,
        "current_ma": r2.contract.current_ma,
        "tx": sim.tx_index,
        "trace": sim.trace,
    }


def run_reject_overcurrent() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(4, 5000)  # PDO #4 是 20V/3.25A
    return _summary(res, trace=res.trace)
```

解释：

- `fixed_20v`：`attach()` 发 `Source_Capabilities`（tx=1）；`request_fixed(4, 3250)` 发 `Request`（tx=2）、`Accept`（tx=3）、`PS_RDY`（tx=4），合同为 20V/3.25A，状态 `SRC_READY`。
- `pps_charge`：100W 表的 #5 是 PPS 3300–21000mV/3A；第一次请求 9V/3A（RDO `0x5003843c`），第二次请求 5V/2A（RDO `0x5001f428`）。注意 `request_pps` 允许在 `SRC_READY` 状态继续调压，所以第二次请求无需重新 attach。两次请求各 3 条消息，加上 `Source_Capabilities`，共 `tx=7`。`first = Contract(**r1.contract.__dict__)` 先保存第一步合同，因为第二次 `request_pps` 会覆盖 `sim.contract`；否则 `step1` 会变成第二步的值。
- `reject_overcurrent`：`request_fixed(4, 5000)` 在发 `Request` 之前就发现 `5000mA > 3250mA`，只记录 `EVT REQUEST ...` 并发 `Reject`；因此 `tx=2`（`Source_Capabilities` + `Reject`），状态停在 `SRC_CAPABILITY`，合同仍是默认 `5000mV/0mA`。

### 4. GoodCRC 重试与耗尽

```python
def run_goodcrc_retry() -> dict:
    # tx_index=1 是 Source_Capabilities，=2 是第一次 Request
    sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2,))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    return _summary(res, trace=res.trace)


def run_goodcrc_exhaust() -> dict:
    # Request 最多 3 次尝试（max_retries=2）：tx=2,3,4 全部丢 GoodCRC
    sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2, 3, 4))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    return _summary(res, trace=res.trace)
```

解释：

- `drop_goodcrc=(2,)` 让第一次 `Request` 的 GoodCRC 丢失；`_exchange` 在 `attempt=1` 失败后重发同一条 `Request`（Message ID 不变，`attempt=2`），第二次收到 GoodCRC 后继续 `Accept`/`PS_RDY`。总 `tx=5`（SourceCap + 2 次 Request + Accept + PS_RDY），`retries=1`。
- `drop_goodcrc=(2, 3, 4)` 让 3 次 Request 尝试全部丢 GoodCRC；`max_retries=2`，第 3 次失败后调用 `_hard_reset("GoodCRC retry exhausted (lost)")`。结果：`tx=4`（SourceCap + 3 次 Request）、`retries=2`、`hard_resets=1`、合同清回默认、状态 `SRC_DISABLED`。
- 这里的 GoodCRC 丢失是“发送方没收到链路层确认”，不是 `Reject`；它触发的是重试/Hard Reset，而不是业务层拒绝。

### 5. Soft Reset 与 Get_Source_Cap

```python
def run_soft_reset() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    before = res.contract.describe()
    ok = sim.soft_reset("sink")
    after = sim.contract.describe()
    return {
        "ok": ok and before == after,
        "before": before,
        "after": after,
        "soft_resets": sim.soft_resets,
        "src_msg_id": sim.source_msg_id,
        "snk_msg_id": sim.sink_msg_id,
        "trace": sim.trace,
    }


def run_get_source_cap() -> dict:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    r = sim.request_fixed(4, 3250)
    ok = sim.get_source_cap()
    caps = sum(1 for line in sim.trace if "Source_Capabilities" in line)
    return {
        "ok": r.ok and ok,
        "contract": r.contract.describe(),
        "source_cap_frames": caps,
        "trace": sim.trace,
    }
```

解释：

- `soft_reset("sink")`：Sink 发 `Soft_Reset`（`id=0`）；Source 把 `source_msg_id` 归零并回 `Accept`（`id=0`）；Sink 再把 `sink_msg_id` 归零。`Contract` 不变，所以 `before == after`；`soft_resets=1`，双方 Message ID 都是 0。注意 Soft Reset 与 Hard Reset 的区别：前者保合同、重置协议计数；后者清合同、回到 `SRC_DISABLED`。
- `get_source_cap()`：在固定档握手后，Sink 发 `Get_Source_Cap`，Source 重新回 `Source_Capabilities`。`caps` 统计 trace 中含 `Source_Capabilities` 的行：attach 一次 + 这次响应一次 = 2。合同和状态不变。

### 6. 线缆限制与 EPR

```python
def run_cable_3a_limit() -> dict:
    cable = Cable("passive-3a", e_marked=False, rated_current_ma=3000)
    v, i, limited = cable.limit(20000, 5000)
    sim = PDSimulator(standard_source_pdos("100w"))
    assert sim.attach()
    res = sim.request_fixed(4, min(5000, i))
    return _summary(res, cable=(v, i), cable_limited=limited, trace=res.trace)


def run_epr_48v_cable_check() -> dict:
    good = Cable("epr-5a", e_marked=True, rated_current_ma=5000, epr_capable=True)
    bad = Cable("passive-3a", e_marked=False, rated_current_ma=3000, epr_capable=False)
    gv, gi, gl = good.limit(48000, 5000)
    bv, bi, bl = bad.limit(48000, 5000)
    return {
        "good_cable": (gv, gi, gl),
        "bad_cable": (bv, bi, bl),
        "good_ok": (gv, gi) == (48000, 5000),
        "bad_limited": bl and bv == 20000 and bi == 3000,
    }
```

解释：

- `cable_3a_limit`：100W 表 #4 是 20V/5A，但被动 3A 线缆把 `(20000, 5000)` 钳成 `(20000, 3000, True)`；随后按 3000mA 请求，成功得到 `20000mV/3000mA`。这说明“PDO 写 5A”和“线缆允许 5A”是两件事。
- `epr_48v_cable_check`：`Cable.limit` 对 48V/5A 做两次钳制：坏线缆先因无 e-marker 把电流降到 3000mA，再因无 EPR 能力把电压降到 20000mV，得到 `(20000, 3000, True)`；好线缆满足 `e_marked=True`、`rated_current_ma=5000`、`epr_capable=True`，保持 `(48000, 5000, False)`。
- 本场景只检查线缆策略，不启动 `PDSimulator`；真实 EPR 还需要 `Enter_EPR`、EPR PDO/AVS 等流程（见 Ch 30）。

### 7. 分发与 CLI

```python
DISPATCH = {
    "fixed_20v": run_fixed_20v,
    "pps_charge": run_pps_charge,
    "reject_overcurrent": run_reject_overcurrent,
    "goodcrc_retry": run_goodcrc_retry,
    "goodcrc_exhaust": run_goodcrc_exhaust,
    "soft_reset": run_soft_reset,
    "get_source_cap": run_get_source_cap,
    "cable_3a_limit": run_cable_3a_limit,
    "epr_48v_cable_check": run_epr_48v_cable_check,
}


def scenario(name: str) -> dict:
    return DISPATCH[name]()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    args = ap.parse_args()
    names = SCENARIOS if args.scenario == "all" else [args.scenario]
    for name in names:
        r = scenario(name)
        brief = {k: v for k, v in r.items() if k != "trace"}
        print(f"SCENARIO {name:<22} {brief}")
```

解释：`SCENARIOS` 的顺序就是 `all` 的打印顺序，也是测试遍历的顺序；`scenario(name)` 只做分发；`main()` 通过 `argparse` 支持单场景，打印前过滤 `trace`，避免输出过长。注意 `main()` 不捕获异常，非法场景由 `argparse` 的 `choices` 拦住。

</details>

## 测试要求

从仓库根目录运行测试：

```bash
cd /data/Learning-with-Claude
pytest -q embedded/pd_charger/code/practice_a_test.py
```

实测结果（2026-12-23）：

```text
...........                                                              [100%]
11 passed in 0.04s
```

> 说明：上面是本次实测记录；不同机器或负载下耗时可能在 0.03–0.05s 之间波动，关键结果是 `11 passed`（无失败、无跳过）。

如果 PATH 里的 `pytest` 不是课程环境，可以用课程 Python 运行：

```bash
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/pd_charger/code/practice_a_test.py
```

本次实测同样是 `11 passed`（0.04s）。两种方式都必须通过；测试脚本第 5 行会把 `code/` 插入 `sys.path`，所以从仓库根目录运行也能导入同目录的 `practice_a_pd_sim` 和 `pd_core`。

11 项测试分别锁住：

| 测试 | 断言要点 |
|---|---|
| `test_all_scenarios_deterministic` | 9 个场景各跑两次，结果完全一致（字典相等） |
| `test_fixed_20v_contract` | `ok`、20000mV、3250mA、`SRC_READY`、`tx=4`、`retries=0` |
| `test_pps_two_steps` | `ok`、step1 `pps pdo#5 9000mV/3000mA`、step2 `pps pdo#5 5000mV/2000mA`、`tx=7` |
| `test_reject_overcurrent_stays_at_5v` | `not ok`、5000mV、0mA、`SRC_CAPABILITY`、trace 含 `Reject` |
| `test_goodcrc_retry_success` | `ok`、`retries=1`、20000mV |
| `test_goodcrc_exhaust_triggers_hard_reset` | `not ok`、`retries=2`、`hard_resets=1`、默认合同、`SRC_DISABLED` |
| `test_soft_reset_keeps_contract_and_resets_ids` | `ok`、before==after、`soft_resets=1`、双方 msg id 为 0 |
| `test_get_source_cap_reports_twice` | `ok`、`source_cap_frames=2` |
| `test_cable_3a_limit` | `ok`、20000mV、3000mA、`cable_limited=True` |
| `test_epr_cable_requirement` | `good_ok`、`bad_limited`、好/坏线缆元组 |
| `test_cable_limit_direct` | 3A 线把 3250mA 钳到 3000mA；5A EPR 线允许 48V/5000mA |

验收标准：

- [ ] `pytest -q embedded/pd_charger/code/practice_a_test.py` 输出 `11 passed`（本次实测 0.04s）；
- [ ] 各场景输出字段（`tx`/`retries`/`hard_resets`/`soft_resets` 等）与本文“期望输出”一致；
- [ ] `goodcrc_retry` 的 `tx=5`、`retries=1`；`goodcrc_exhaust` 的 `tx=4`、`retries=2`、`hard_resets=1`；
- [ ] `reject_overcurrent` 保持 `5000mV/0mA`，且 trace 包含 `Reject`；
- [ ] 线缆场景能把“协议成功”和“线缆限制”分开解释。

## 加分挑战

1. 增加 `reject_pps_out_of_range`：请求 PPS 电压不在 3.3–21V、或步进不是 20mV/50mA，验证 `Reject` 与状态保持。
2. 增加 `bad_crc` 场景：用 `PDSimulator(..., bad_crc=(2,))` 注入 CRC 错误，比较 `bad_crc` 与 `drop_goodcrc` 的重试日志。
3. 给 `PDSimulator` 增加可选的“时间推进”字段（例如 `tSenderResponse`、`tPSHardReset`），让 trace 带上相对时间，观察超时与重试的时间预算。
4. 增加 `cable_limit_matrix`：3A/5A/EPR 线缆 × 5V/9V/15V/20V/28V/48V × 1A/3A/5A，输出允许的 `(V, I, limited)` 表，并用 pytest 参数化断言。
5. 模拟一个“PD 成功后再请求 QC”的冲突场景：在 `PDSimulator` 外加一层 D+/D- 状态，断言 PD 成功后 D+/D- 不被驱动。
6. 把 `soft_reset` 的 Message ID 行为扩展到 `hard_reset`，对比两者对合同、状态和 `msg_id` 的不同影响。

## 本章重点

- 一次完整的 PD 固定档握手是 `Source_Capabilities → Request → Accept → PS_RDY`；每条消息都要有 GoodCRC，但 GoodCRC 不计入 `tx`。
- `tx` 统计实际发送尝试（含重试）；`retries` 统计重发次数；`max_retries=2` 意味着最多 3 次尝试，耗尽后 Hard Reset。
- `reject_overcurrent` 在发 `Request` 前检查 PDO 上限，只发 `Reject`，因此 `tx=2`，状态停在 `SRC_CAPABILITY`，合同仍是 `5000mV/0mA`。
- PPS 可以连续调压，每次请求仍走 `Request → Accept → PS_RDY`；`pps_charge` 两次调压共 `tx=7`。
- Soft Reset 保留合同、重置 Message ID；Hard Reset 清合同、回 `SRC_DISABLED`；`get_source_cap()` 会再发一次 `Source_Capabilities`。
- 协议 PDO 不能绕过线缆能力：被动 3A 线把 20V/5A 降到 3A；48V/5A 需要 e-marked 且 EPR-capable 的线缆。
- `practice_a_test.py` 的 11 项测试是这套行为的回归锁；改动任何计数或状态机后，先让 `pytest -q` 重新全绿。

## 延伸阅读

- **[Linux `include/linux/usb/pd.h`](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/include/linux/usb/pd.h)** — Linux 内核
  - **读哪里**：PD Header、Message Type、PDO/RDO 位域宏；与 `pd_core.py` 的字段对照。
  - **为什么读**：把本练习的位布局映射到真实 C 宏，是读内核 Type-C/PD 驱动的入口。
- **[Chromium EC `include/usb_pd.h`](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC
  - **读哪里**：PD 消息类型、定时器、RDO/PDO 宏、状态机枚举。
  - **为什么读**：开源充电器固件的协议层参考，可与 Linux `pd.h` 和本练习的 `pd_core.py` 三方对照。
- **[Chromium EC Documentation](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/docs/)** — Chromium OS EC
  - **读哪里**：PD/TCPC/充电管理等文档。
  - **为什么读**：理解真实固件如何组织协议层、策略层和板级驱动，而不只是单个消息编码。
- **[USB Charger / USB PD](https://www.usb.org/usb-charger-pd)** — USB-IF
  - **读哪里**：USB 充电与 PD 的合规入口、测试信息。
  - **为什么读**：把“仿真通过”与“合规测试通过”区分开；真实产品还要测时序、电气和互操作。
- **[Linux Kernel Type-C Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档
  - **读哪里**：Type-C class、TCPM、TCPCI、角色与 mux/altmode。
  - **为什么读**：如果走 Track B（Linux Type-C/PD），这里是把协议状态机接到内核框架的路线图。

> 下一章进入功率级：把本练习里的 20V/3.25A、20V/5A、48V/5A 合同翻译成拓扑、损耗和温升预算。

→ [Ch 10 充电器系统拓扑与损耗预算](./10-charger-system-topology.md)
