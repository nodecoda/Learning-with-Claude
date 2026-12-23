# Ch 29 — 多口、DRP 与共享功率级

> **目标**：理解 65W 双口充电器如何在笔记本和手机同时插入时共享一个功率级；能算出单口 65W、双口 45W+20W 的合同，以及 95/105/112/118°C 下的热折返/OTP；能解释 DRP 空闲 CC 翻转、Try.SRC、PR_Swap 和重协商顺序。所有功率、热和角色结果都来自教学模型，真实功率级、线缆、时序和温升需按 `guided` 在台架上验证。

> **环境**：Linux x86_64，Python 3.14.4，标准库 + [`code/charger_power.py`](./code/charger_power.py)。本章脚本：[`code/29_multiport_drp.py`](./code/29_multiport_drp.py)，依赖 `PortRequest` 和 `allocate_power`。模型中的 65W 总预算、端口上限、热曲线和 DRP 仲裁是教学假设，不是任何厂商的专有算法。

## 为什么需要这个？

单口充电器只回答「把 VBUS 设成几伏、限流多少」；多口充电器还要回答三个互相冲突的问题：

1. **共享功率级**：一个 65W 反激/DC-DC 不能同时给 A 口 65W、B 口 45W。第二个口插入时，必须重新分配总预算并让设备重新协商合同。
2. **热与保护**：满载、环境温度、风道和器件损耗决定结温。温度升高要先折返功率，还是直接 OTP 关断？关断后能不能自动恢复？
3. **角色可逆**：如果产品带 DRP（Dual-Role Power），空闲时既可能做 Source 也可能做 Sink；两台 DRP 对接时谁供电、谁受电？能不能在运行中通过 PR_Swap 交换角色？

现实里这些问题经常以现场故障出现：手机一插，笔记本掉到 5V 或重启；双口同时满载，输入保险丝/OCP 动作；充电器在 48°C 环境里热到关机；两台支持反向供电的显示器/笔记本对接，CC 角色争抢导致反复重连。把功率预算、热折返和角色状态机放在同一个模型里，才能看清它们如何互相影响。

## 先建立直觉

### 直觉 1：65W 是总预算，不是每口预算

```text
65W 共享功率级
  ├─ 单口 A：笔记本请求 65W -> A 拿 20V/3.25A = 65W
  └─ 双口：
       A 优先级 1，单口上限 65W，共享上限 45W，min 15W
       B 优先级 2，单口上限 45W，共享上限 20W，min 5W
       先保 A/B 的 min，再按优先级补足
       -> A 15V/3A = 45W（grant 45W）
       -> B 9V/2.22A = 19.98W（grant 20W，10mA 向下取整）
```

注意「grant 20W」和「合同 19.98W」不是矛盾：预算先给 B 20W，但合同要落到离散 PDO 档位。B 选 9V 档，电流按 10mA 向下取整为 2220mA，所以实际合同是 19.98W。多口固件必须同时跟踪**预算分配值**和**最终 PDO/RDO 合同**，不能只看前端功率守恒就认为实际输出等于预算。

### 直觉 2：重协商不是「改一个变量」

```text
B 口插入
  -> 检测 attach / CC 去抖
  -> 计算新预算: A 45W, B 20W
  -> 先让 A 从 20V/3.25A 降到 15V/3A（等合同生效/PS_RDY）
  -> 再让 B 从 OFF 升到 9V/2.22A
  -> 更新总功率/热模型，确认没有 OCP/过冲
```

如果反过来先给 B 升压、再降 A，短时间内两个口同时按旧/新合同吃电，输入功率可能冲过 65W，触发输入 OCP 或让母线跌落。脚本事件日志把 A 的降档排在 B 的升档之前，但它只是**计算顺序**，没有建模真实的 Accept/PS_RDY 等待、软启动和母线电容；真实固件必须显式实现顺序和过渡。

### 直觉 3：热折返是「降预算再重协商」，OTP 是「锁存关断」

```text
Tj 上升
  <=80°C          100% 预算，正常分配
  80..105°C       线性降到 60%
  105..115°C      继续降到 30%
  >=115°C         0% 预算 + OTP 锁存，全口 OFF
```

折返不是把效率调低，而是把**可持续总功率**降低，再重新计算每口合同；OTP 不是「降一点」，而是进入锁存安全态，必须断电/重新初始化并确认冷却后才允许恢复。模型在 `Tj>=115°C` 置位 `otp_latched`，所以脚本用 `118°C` 展示全关断；不是只有 118°C 才触发。

### 直觉 4：DRP 是「空闲时两边都可能当供电方」

- **Source-only**：只广播 Rp，只供电。
- **Sink-only**：只广播 Rd，只受电。
- **DRP**：空闲时在 Rp（Source）/Rd（Sink）之间翻转；连接后由 CC 状态、Try.SRC 和角色策略决定谁供电。
- **PR_Swap**：已经连接的 Source/Sink 通过 PD 消息交换功率角色，不拔线；模型里只是把 `role` 取反，真实实现还要走请求、Accept、功率过渡和 PS_RDY。

多口充电器通常做 Source-only；带反向供电的移动电源、显示器、笔记本适配器才需要 DRP。把 DRP 放进多口章节，是因为同一个 USB-C 口可能既给设备充电，又在另一场景从适配器取电，功率级和策略必须支持方向切换。

## 核心：跑一遍多口与 DRP 模型

运行命令：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 python3 embedded/pd_charger/code/29_multiport_drp.py
```

2026-12-23 在本机实际运行输出：

```text
== 1. 共享功率级（65W 双口：A=笔记本 prio1 65/45W，B=手机 prio2 45/20W） ==
  策略：先保 min -> 按优先级补足 -> 超温折返重协商 -> OTP 锁存关断

== 2. DRP 空闲翻转与角色解析 ==
idle toggle: Rp(advertise Source) -> Rd(advertise Sink) -> Rp(advertise Source) -> Rd(advertise Sink)
fixed SOURCE vs SINK               -> SOURCE
fixed SINK vs DRP                  -> SINK
DRP vs SOURCE                      -> SINK
DRP vs DRP (this try_src)          -> SOURCE
DRP vs DRP (peer try_src)          -> SINK
DRP vs DRP (both try_src, pref)    -> SOURCE
PR_Swap: PORT-A SOURCE -> SINK (对端 Source<->Sink 同步交换)

== 3. 分配策略对比：比例基线 vs 优先级分配 ==
charger_power.allocate_power(65W): {'A': 49.6, 'B': 15.4}
single port: budget=65.0W -> A[laptop-65W]=20V/3.25A/65.0W | B[-]=OFF/0.0W
dual port  : A[laptop-65W]=15V/3.00A/45.0W | B[phone-20W]=9V/2.22A/19.98W (45W+20W 共享上限)
EVT ATTACH A laptop-65W request=65.0W
EVT [plug] A(laptop-65W) renegotiate OFF -> 20V/3.25A (grant=65.0W)
EVT ATTACH B phone-20W request=20.0W
EVT [plug] A(laptop-65W) renegotiate 20V/3.25A -> 15V/3.00A (grant=45.0W)
EVT [plug] B(phone-20W) renegotiate OFF -> 9V/2.22A (grant=20.0W)
说明：Source_Capabilities 变化后 Sink 重新 Request，Source Accept -> PS_RDY

== 4. 热折返与 OTP ==
Tj= 85.0C budget=59.80W -> A[laptop-65W]=15V/3.00A/45.0W | B[phone-20W]=5V/2.96A/14.8W
Tj= 95.0C budget=49.40W -> A[laptop-65W]=15V/2.96A/44.4W | B[phone-20W]=5V/1.00A/5.0W
Tj=105.0C budget=39.00W -> A[laptop-65W]=15V/2.26A/33.9W | B[phone-20W]=5V/1.00A/5.0W
Tj=112.0C budget=25.35W -> A[laptop-65W]=9V/2.26A/20.34W | B[phone-20W]=5V/1.00A/5.0W
Tj=118.0C budget= 0.00W -> A[laptop-65W]=OFF/0.0W | B[phone-20W]=OFF/0.0W
OTP latched: True

== 5. 拔掉手机后的功率恢复 ==
after detach: A[laptop-65W]=20V/3.25A/65.0W | B[-]=OFF/0.0W | EVT: [unplug] A(laptop-65W) renegotiate 15V/3.00A -> 20V/3.25A (grant=65.0W)

== 6. 结论 ==
多口核心：共享预算 + 端口优先级 + 合同重协商；DRP 核心：CC 翻转 + 角色仲裁 + PR_Swap。
真实实现需与 PD 规范时序、线缆 e-marker、功率级瞬态和认证测试对齐（guided）。
```

关键读数：

- 单口：`20V/3.25A/65.0W`。
- 双口：A `15V/3.00A/45.0W`，B `9V/2.22A/19.98W`；B 的 grant 是 20.0W，但实际 PDO 合同是 19.98W。
- 热折返的 A 口：95°C 为 `44.4W`，105°C 为 `33.9W`，112°C 为 `20.34W`；B 口保持最低 `5V/1A = 5.0W`。
- 118°C：预算 0W，A/B 都 OFF，`OTP latched: True`。
- 拔掉 B 后，A 恢复 `20V/3.25A/65.0W`；但脚本用新的 `_stage()` 演示恢复，**不是** OTP 锁存后自然恢复。

## 底层机制：预算、量化与重协商

### 1. `Port` 与 `SharedPowerStage`

脚本用两个 dataclass 建 65W 双口模型（`code/29_multiport_drp.py`）：

```python
@dataclass
class Port:
    name: str; priority: int; max_single_w: float; max_shared_w: float
    min_w: float = 5.0; attached: bool = False; device: str = ""
    requested_w: float = 0.0; contract: tuple[int, int, str] = (0, 0, "OFF")
```

A 口优先级 1，单口上限 65W，共享上限 45W，最小 15W；B 口优先级 2，单口上限 45W，共享上限 20W，最小 5W。端口有两个功率上限，是因为「只有一个设备时」可以吃满功率级，但「两个设备同时在线时」必须给另一个口留出最低份额，也防止某个口独占共享预算。

`SharedPowerStage._allocate()` 分两轮（摘自 `code/29_multiport_drp.py`）：

```python
active = sorted((p for p in self.ports if p.attached), key=lambda p: p.priority)
cap = lambda p: p.max_single_w if n == 1 else p.max_shared_w
for idx, p in enumerate(active):          # 第一轮：按优先级保 min
    reserve = sum(min(q.min_w, cap(q)) for q in active[idx + 1:])
    give = min(p.min_w, cap(p), max(0.0, remaining - reserve))
    grants[p.name], remaining = round(give, 1), round(remaining - give, 2)
for p in active:                           # 第二轮：剩余按优先级补需求
    extra = max(0.0, min(p.requested_w, cap(p)) - grants[p.name])
    give = min(extra, remaining)
    grants[p.name], remaining = round(grants[p.name] + give, 1), round(remaining - give, 2)
```

翻译成规则：

1. 按优先级排序，第一轮先给每个已连接口保留 `min_w`，同时为后续更低优先级口预留它们的 `min_w`；
2. 第二轮把剩余预算按优先级补到 `min(requested_w, cap)`；
3. 如果剩余不足以满足所有请求，高优先级先拿满，低优先级拿剩余；
4. 预算再交给 `select_contract()`，按固定 PDO 档位量化。

### 2. 单口/双口预算是怎么算出来的

**单口**：active=[A]，`cap(A)=65`。第一轮 A 拿 min 15W，剩余 50W；第二轮 A 需求 `min(65,65)-15=50`，拿满 50W，grant=65W。`select_contract(65)`：

- 5V 需要 13A > 3A，跳过；
- 9V 需要 7.22A > 3A，跳过；
- 15V 需要 4.33A > 3A，跳过；
- 20V 需要 3.25A，在 0.5..3.25A 内，得到 `20V/3.25A/65.0W`。

**双口**：active=[A,B]，`cap(A)=45`，`cap(B)=20`。

- 第一轮：A 为 B 预留 min 5W，A 拿 15W；剩余 50W。B 拿 5W；剩余 45W。
- 第二轮：A 需要 `min(65,45)-15=30W`，高优先级先拿满 30W，grant(A)=45W；剩余 15W。B 需要 `min(20,20)-5=15W`，拿满，grant(B)=20W。
- `select_contract(45)`：5V 需 9A >3A；9V 需 5A >3A；15V 需 3.0A，得到 `15V/3.00A/45.0W`。
- `select_contract(20)`：5V 需 4A >3A；9V 需 `int(20e6/9000 // 10 * 10)=2220mA`，得到 `9V/2.22A/19.98W`（不是 20.00W）。

`select_contract()` 的关键是「先选最低能满足预算的固定电压档，再按 10mA 向下取整」，而不是直接返回 `W/V` 的浮点值。真实产品不能这样独立选档：充电器要发布 Source_Capabilities，Sink 按其能力发 Request；如果笔记本只接受 20V、手机只接受 9V/12V，固件必须按设备偏好/能力表选择，而不是只按功率预算。

### 3. 热折返曲线与每档结果

`thermal_factor()` 分三段：

| Tj 范围 | 公式 | 因子 | 65W 预算 |
|---|---|---|---|
| `<=80°C` | 1.0 | 1.000 | 65.0W |
| `80..105°C` | `1 - (Tj-80)/25 × 0.4` | 1.0 → 0.6 | 65 → 39W |
| `105..115°C` | `0.6 - (Tj-105)/10 × 0.3` | 0.6 → 0.3 | 39 → 19.5W |
| `>=115°C` | 0（并锁存 OTP） | 0 | 0W |

脚本实际采样点：

| Tj | 因子 | 预算 | A 合同 | B 合同 | 实际合同合计 |
|---|---|---|---|---|---|
| 85°C | 0.92 | 59.80W | 15V/3.00A = 45.0W | 5V/2.96A = 14.8W | 59.8W |
| 95°C | 0.76 | 49.40W | 15V/2.96A = 44.4W | 5V/1.00A = 5.0W | 49.4W |
| 105°C | 0.60 | 39.00W | 15V/2.26A = 33.9W | 5V/1.00A = 5.0W | 38.9W |
| 112°C | 0.39 | 25.35W | 9V/2.26A = 20.34W | 5V/1.00A = 5.0W | 25.34W |
| 118°C | 0（OTP） | 0.00W | OFF | OFF | 0W |

为什么 105°C 预算 39.00W，合同合计只有 38.9W？因为 A 的 grant 是 34.0W，15V 档按 10mA 向下取整为 2260mA，得到 33.9W；B 的 5W 是精确的 5V/1A。同理 112°C 的 25.35W 预算落到 20.34+5.0=25.34W。这个差额来自离散量化，不是代码算错；真实产品也要接受「预算 ≥ 实际合同」并记录余量，而不能把预算值直接当作端口输出。

### 4. OTP 锁存、恢复与拔口恢复

`rebalance()` 第一行就把 OTP 锁住：

```python
self.otp_latched = self.otp_latched or tj_c >= 115.0
factor = 0.0 if self.otp_latched else self.thermal_factor(tj_c)
budget = round(self.total_w * factor, 2)
grants = ({p.name: 0.0 for p in self.ports} if self.otp_latched else self._allocate(budget))
```

所以一旦 Tj 到 115°C，`otp_latched` 永久为真（对于这个 `SharedPowerStage` 实例）；以后即使把温度降到 25°C 再调 `rebalance()`，预算仍是 0，端口保持 OFF。脚本第 5 步没有复用这个被锁存的 `stage`，而是用 `_stage()` 新建对象演示「拔掉手机后恢复」，因此这一步**不证明 OTP 自动恢复**。

真实产品的 OTP 恢复策略至少要考虑：

- 锁存原因和故障日志（NTC 开路/短路、过温、风扇故障）；
- 硬件先关断，软件再记录，避免软件卡死时持续输出；
- 冷却到滞回阈值（例如低于 OTP 阈值 10–15°C，具体按器件/安规）以下再允许恢复；
- 恢复方式是重新上电、显式清除命令或重新插拔，取决于产品安全策略；
- 48V/高功率场景要额外处理 VBUS 放电和热插拔。

拔掉 B 后的恢复（无 OTP 情况下）在模型里是立即把 A 从 15V/3A 拉回 20V/3.25A。真实电源要加软启动/斜坡、限制 dv/dt 和 di/dt，避免输出过冲、输入涌流和线缆/连接器瞬态；如果 A 是笔记本，还要考虑它是否能接受「无重新枚举」的升压。

### 5. 重协商顺序与事件日志

脚本打印的事件顺序：

```text
EVT ATTACH B phone-20W request=20.0W
EVT [plug] A(laptop-65W) renegotiate 20V/3.25A -> 15V/3.00A (grant=45.0W)
EVT [plug] B(phone-20W) renegotiate OFF -> 9V/2.22A (grant=20.0W)
```

它表明模型的意图：**先降已有高优先级口，再给新口升档**。`rebalance()` 只是遍历端口并生成新的合同，并没有发送 PD 消息、等待 `Accept`/`PS_RDY` 或控制功率级斜坡；输出里的说明「Source_Capabilities 变化后 Sink 重新 Request，Source Accept -> PS_RDY」是协议方向提示，不是模型模拟的时序。

真实固件应把重协商做成显式状态机：

1. 检测 B 口 attach，完成 CC 去抖（`tCCDebounce` 等）和设备能力读取；
2. 计算新预算和候选合同，检查总功率、每口上限、线缆额定值和热余量；
3. 先通知 A 口降档：更新 Source_Capabilities/等待新的 Request → Accept → 调节功率级 → PS_RDY；
4. 确认 A 的实际功率/电流下降后，再给 B 口建立新合同；
5. 更新总账，运行 OCP/OVP/OTP 监控；若任一步超时/被 Reject，回滚并保持 5V 安全态。

练习 D 的 debug story 里有一个典型反例：先给 B 升档、A 仍保持 20V/3.25A，输入电流瞬间到 4.8A，触发 4.5A OCP，A 掉到 5V。多口固件的难点不是「会算 45+20」，而是**把合同变更按正确顺序和时序落地**。

### 6. 比例分配 vs 优先级分配

脚本同时打印 `charger_power.allocate_power(65W)` 的结果 `{'A': 49.6, 'B': 15.4}` 和优先级结果 `45W+19.98W`。两者都先保最小，再分剩余，但策略不同：

- **比例分配**：A 请求 65W、B 请求 20W，保底 A 15W/B 5W 后，剩余 45W 按未满足需求 50:15 分。A 得 `15 + 45×50/65 = 49.62W`，B 得 `5 + 45×15/65 = 15.38W`，四舍五入为 49.6/15.4。它看起来公平，但没有业务优先级。
- **优先级分配**：A 先拿共享上限 45W，B 拿剩余 20W，再各自量化成 PDO 合同。它牺牲了「按请求比例」的公平性，换来笔记本优先保住较多功率、手机至少保 5W。

真实产品常把两种策略混合：先保每口最低可充电功率，再保关键设备（笔记本/显示器）到某个阈值，最后才按比例分；并加滞回，避免温度/请求在边界抖动时反复重协商。

### 7. DRP 空闲翻转、Try.SRC 与 PR_Swap

`DrpRoleModel.idle_toggle(4)` 输出：

```text
Rp(advertise Source) -> Rd(advertise Sink) -> Rp(advertise Source) -> Rd(advertise Sink)
```

这只表达「空闲 DRP 在 Source 和 Sink 之间交替广播」。真实 Type-C 的 DRP 还要遵循 CC 状态机的定时和检测流程（例如去抖、Try.SRC/Try.SNK、Preferred Role），还要用示波器看 CC 电平/Rp-Rd 切换；本章模型没有 CC 电压、无源/有源线缆和 VCONN 细节，不能用来签核物理层。

角色解析结果：

| 场景 | 模型结果 | 直觉 |
|---|---|---|
| fixed SOURCE vs SINK | SOURCE | 固定 Source 对固定 Sink，直接供电 |
| fixed SINK vs DRP | SINK | 固定 Sink 不抢供电，DRP 让出 Source |
| DRP vs SOURCE | SINK | 对端固定 Source，本方当 Sink |
| DRP vs DRP（this try_src） | SOURCE | 只有本方 Try.SRC，优先尝试 Source |
| DRP vs DRP（peer try_src） | SINK | 对端 Try.SRC，本方让出 Source |
| DRP vs DRP（both try_src, pref） | SOURCE | 两边 Try.SRC 相同，按 `preferred` 选 Source |

`attach()` 的代码优先级是：固定角色 > 对端固定角色 > `try_src` 差异 > `preferred`。这是一个确定性的教学仲裁，不是完整 Type-C Try.SRC 状态机；真实设备在 Try.SRC 失败后还要重试/退回 Sink，并且不同角色组合涉及定时和错误恢复。

`PR_Swap` 输出 `PORT-A SOURCE -> SINK`。模型中的 `pr_swap()` 只检查已 attach，然后把本地 `role` 取反；注释写「对端 Source<->Sink 同步交换」。真实 PD 的 Power Role Swap 要通过 PD 消息协商、双方 Accept、功率过渡和 PS_RDY，且要保证 VBUS 不会同时由两边驱动；Power Role 和 Data Role 是两条独立概念，PR_Swap 不等于 DR_Swap。若在 VBUS 还带电时直接翻转 GPIO/功率级，可能造成反灌、过流或设备损坏。

## 进一步用法：把多口策略做成产品逻辑

### 1. 端口策略表

不要把所有设备当成同一种负载。产品可以把端口策略配置成：

| 端口 | 角色 | 最小功率 | 单口上限 | 共享上限 | 优先级 | 备注 |
|---|---|---|---|---|---|---|
| A | Source | 15W | 65W | 45W | 1 | 笔记本/USB-C 显示器优先 |
| B | Source | 5W | 45W | 20W | 2 | 手机/耳机，保 5W |

策略表是产品定义，不是随手写 `if/else`。每口还要记录设备能力（PDO/PPS/EPR/5A）、线缆能力、当前合同、实际电流和温度；能力未知时先保守 5V，再协商升档。

### 2. 重协商的工程顺序

推荐把重协商拆成 `plan -> lower -> wait -> raise -> verify` 五步：

1. **plan**：根据端口请求、共享上限、线缆、温度、历史故障计算目标合同；
2. **lower**：先降低已有端口的合同/电流，避免总输入功率超限；
3. **wait**：等待协议 Accept/PS_RDY，确认实际电流下降；
4. **raise**：再给新端口或升档端口发能力、等 Request、升压/升流；
5. **verify**：检查 VBUS 精度、电流、Tj、OCP/OVP，超时则回滚到 5V 安全态。

每次变更要有超时和重试上限；如果 Sink 发 Reject，应保留 5V 默认供电或使用设备已知的安全档位，而不是无限重试。涉及 PPS 时，20mV/50mA 的调压步进和量测误差要纳入；涉及 EPR 时，还要先满足 e-marker 和 20V SPR 入口条件（见下一章）。

### 3. 热管理：多点测温与滞回

模型只有一个 `Tj`。真实产品至少有功率器件 NTC、变压器/电感热点、PCB 铜箔、连接器和线缆温度。建议：

- 每个测温点做滤波、开路/短路诊断和超时；
- 折返曲线用查表或分段线性，留器件降额余量；
- 折返/恢复加滞回（例如 105°C 降档，95°C 才恢复一档），避免在阈值附近抖动；
- 高温时先降非关键端口（B/C），保 A 的最低充电功率；再不够就整机限功率；
- OTP 独立于软件，硬件比较器/热关断兜底；软件只负责记录和恢复策略。

这些阈值都要用真实功率级的热仿真 + 温箱/热电偶验证（`guided`）。本章 `Rth` 和 `Tj` 都是显式假设，不能直接抄进 datasheet。

### 4. 真实多口/DRP 测试矩阵（`guided`）

| 测试类别 | 关键组合 | 观察量 | 工具 |
|---|---|---|---|
| 插拔/重协商 | 单口→双口→三口→拔掉 | 合同顺序、VBUS 过冲、输入电流 | 协议分析仪、示波器、功率计 |
| 线缆 | 3A/5A e-marker、非 EPR 线、不同长度 | 线损、限流、合同裁剪 | 线缆治具、电子负载 |
| 热 | 25/45/60°C、满载、堵风道 | Tj、折返点、OTP 恢复 | 温箱、热电偶/热像仪 |
| 保护 | 短路、OVP、OCP、NTC 开路 | 关断时间、放电、锁存 | 可编程负载、PSU、示波器 |
| DRP | DRP-DRP、Try.SRC、PR_Swap、拔插 | CC 电平、角色、VBUS 反向 | CC 差分探头、协议分析仪 |
| 兼容性 | 笔记本/手机/移动电源/显示器 | 是否掉 5V、是否重启、是否重协商 | 真机矩阵 |

## 对比与取舍

### 多口分配策略对比

| 策略 | 做法 | 优点 | 风险 | 适用 |
|---|---|---|---|---|
| 比例分配 | 先保 min，剩余按需求比例 | 公平、实现简单 | 不保关键设备；可能无法落 PDO | 低价多口、设备同质 |
| 优先级分配 | 按端口优先级填空 | 保笔记本/显示器；可预测 | 低优先级口可能只有 5W | 65W 笔电+手机 |
| 固定切分 | A/B 各预留固定瓦数 | 设计简单、最坏情况可算 | 单口时浪费功率 | 固定用途适配器 |
| 先到先得 | 先插的口占满，后插的降级 | 体验直觉 | 后插设备可能反复重启 | 不推荐 |
| 混合策略 | min + 关键设备阈值 + 比例 + 滞回 | 平衡体验与功率 | 状态多、测试复杂 | 量产产品 |

### 热状态与合同

| Tj | 热因子 | 总预算 | A 合同 | B 合同 | 说明 |
|---|---|---|---|---|---|
| 85°C | 0.92 | 59.80W | 45.0W | 14.8W | 开始折返 |
| 95°C | 0.76 | 49.40W | 44.4W | 5.0W | A 仍 15V，B 回最低 |
| 105°C | 0.60 | 39.00W | 33.9W | 5.0W | A 仍 15V，电流下降 |
| 112°C | 0.39 | 25.35W | 20.34W | 5.0W | A 降到 9V 档 |
| 118°C | 0 / OTP | 0.00W | OFF | OFF | OTP 锁存，需安全恢复 |

### Source、Sink、DRP 对比

| 角色 | 空闲 CC | 连接后 | 适合产品 | 典型风险 |
|---|---|---|---|---|
| Source-only | Rp | 只供电 | 墙插充电器 | 不能反向取电 |
| Sink-only | Rd | 只受电 | 手机/笔记本 | 不能给外设供电 |
| DRP | Rp/Rd 交替 | 由对端/Try.SRC 决定 | 移动电源、显示器、双向适配器 | 角色争抢、反复重连 |
| DRP + Try.SRC | 交替 | 优先尝试 Source，失败退 Sink | 想优先供电的 DRP | 时序/兼容性复杂 |

## 踩雷集锦

1. **把 65W 当成每口都能拿 65W。**
   总预算是共享的。单口 65W 可以吃满，双口时 A 的共享上限只有 45W、B 只有 20W；不重算预算就会过载或触发 OCP。设计时先画功率树，再写端口策略。

2. **先给新口升档，再降旧口。**
   错误顺序会让两个口短时间同时按高功率取电，输入电流尖峰触发 OCP/保险丝或让母线跌落。应先降旧口、等 PS_RDY/实际电流下降，再升新口；脚本事件顺序只是意图，真实固件要等协议和功率反馈。

3. **把 grant 当成实际合同。**
   B 的 grant 是 20.0W，但 `9V×2.22A=19.98W`；A 在 105°C 的 grant 是 34.0W，合同是 33.9W。固件要分别保存预算、目标合同和实测功率；只看 grant 会误判余量，只看合同会误判分配是否公平。

4. **OTP 之后冷却一点就自动恢复。**
   模型在 `Tj>=115°C` 锁存，同一实例不会因为降温自动清零；脚本第 5 步用新 `stage` 只是演示拔口恢复，不是 OTP 恢复。真实产品要有滞回、故障日志、放电/重新上电策略，不能让 `Tj=114°C` 就反复重启。

5. **把 DRP 空闲翻转当成完整 Type-C。**
   模型只打印 Rp/Rd 交替，没有 CC 电压、去抖、Try.SRC 失败重试、VCONN、线缆 e-marker 或 SOP 通信。真实 DRP 是 CC 状态机 + PD 协议 + 角色策略的组合，必须用 Type-C 规范、CC 波形和协议分析仪验证（`guided`）。

6. **PR_Swap 就是改一个 `role` 变量。**
   模型里 `pr_swap()` 只取反；真实 PR_Swap 涉及对端协商、Accept、VBUS 过渡和 PS_RDY，还要防止两边同时驱动 VBUS。Power Role Swap 和 Data Role Swap 也不是一回事。

7. **拔掉一个口就立即把另一个口升到满功率。**
   模型里 A 立即从 15V/3A 回到 20V/3.25A；真实输出有电容、线缆电感和负载瞬态，需要软启动/斜坡和过冲/过流检查。没有软启动，可能出现 VBUS 过冲或输入涌流。

8. **忽略线缆和连接器温度。**
   多口同时 5A/大电流时，线缆/连接器的接触电阻和温升可能比芯片更早成为瓶颈。模型只看端口功率，不看线缆温度/压降；真实产品要有线缆补偿、限流、连接器温升和安规验证。

## 进阶：再往深一层

把 `SharedPowerStage.rebalance()` 从「立即改合同」升级为事件驱动状态机：每个端口维护 `OLD_CONTRACT -> LOWERING -> WAIT_PS_RDY -> RAISING -> READY`，事件包括 `ATTACH/DETACH/REQUEST/ACCEPT/PS_RDY/REJECT/TIMEOUT/OTP`；任何超时都回到 5V 安全态并记录原因，这样测试能验证「A 降档未完成时 B 不能升档」，而不是只看最终合同。

工程上还要加防抖与滞回：CC attach/detach 去抖和最小稳定时间；热折返恢复滞回（降档比恢复容易，恢复多等几度）；同一合同变更的最小间隔/最大频率；失败退避和重试上限；记录每次重协商的原因、前后合同和耗时。否则手机请求在 18W/20W 之间波动、Tj 在 105°C 上下浮动或插头接触不良，都会变成重协商风暴。

多口叠加 PPS/EPR 时：PPS 的 20mV/50mA 步进和电流上限要重算；EPR 48V/5A 只在 20V SPR 合同稳定且 e-marker/EPR 线缆满足后进入；线缆能力要按端口分别裁剪 PDO，不能把 A 口的 5A 线借给 B 口；低优先级口即使只要 5W，也可能占着 PPS 合同影响 A 口档位，策略表要同时看电压/电流需求。

真实 DRP 应把 CC 状态（Unattached.SRC/Unattached.SNK/Attached.SRC/Attached.SNK/Try.SRC/Try.SNK 等）、Rp/Rd、CC 电压、角色偏好和 PD 消息分开建模；PR_Swap 要有请求/接受/过渡/完成阶段，VBUS 过渡期间禁止两边同时驱动。测试时用 CC 差分探头和协议分析仪同时看，不能只看 Python 的 `role` 字段。

## 动手练习

1. 运行 `29_multiport_drp.py`，核对单口 `20V/3.25A/65W`、双口 `45W+19.98W` 以及 95/105/112/118°C 的合同；手算一次 112°C 的 A 口 grant 和 PDO 量化，解释为什么合同是 20.34W。
2. 把 B 口的 `max_shared_w` 改成 15W，重新运行，观察双口和热折返结果；再改成 A 的 `min_w=25W`，解释哪些档位无法满足。
3. 给 `_stage()` 增加 C 口（优先级 3、单口 20W、共享 10W、min 5W），模拟 A+B+C 同时插入，检查总合同不超过 65W，并写出你的分配策略。
4. 在同一个 `stage` 上先触发 118°C OTP，再调用 `rebalance("cool", 25.0)`，确认预算仍为 0、端口仍 OFF；解释为什么不能自动恢复，并设计一个带滞回的恢复流程。
5. 修改 `DrpRoleModel.attach()`，加入 `both try_src=False` 时按 `preferred` 选择，验证结果；再模拟 `PR_Swap` 前未 attach 的异常，确保报错而不是静默切换。
6. 用逻辑分析仪/CC 差分探头（`guided`）观察真实 DRP 连接时的 CC 电压和角色切换，记录 Rp/Rd 时序、去抖时间和 VBUS 变化；不要用本章的 `idle toggle` 输出当作 Type-C 物理层证据。

## 本章重点整理

- 65W 是共享总预算，不是每口预算；单口 20V/3.25A=65W，双口按优先级重分配为 A 15V/3A=45W、B 9V/2.22A=19.98W。
- 分配算法先保每口 min，再按优先级把剩余预算补到 `requested_w/max_shared_w`；最后按固定 PDO 档位和 10mA 向下取整。
- 热折返在 85/95/105/112°C 把 A 口合同压到 45/44.4/33.9/20.34W，B 口保持 5V/1A=5W；118°C 预算 0W、OTP 锁存、全口 OFF。
- OTP 是锁存安全态，不是降温自动恢复；脚本用新 `stage` 演示的是拔口恢复，不是 OTP 恢复。OTP 锁存恢复需要冷却、滞回、断电/清除策略和日志。
- 重协商应先降已有口、等合同生效，再升新口；模型只算最终合同和事件顺序，不模拟 Accept/PS_RDY 时序和软启动。
- DRP 空闲在 Rp/Rd 间翻转；Try.SRC 决定 DRP-DRP 谁先尝试 Source；PR_Swap 是已连接后的功率角色交换，必须走协议和 VBUS 过渡。
- 真实功率级、热曲线、线缆/连接器、DRP CC 时序和多口兼容性都要按 `guided` 用仪器验证。

## 自我检核

- [ ] 能画出 65W 双口从 A 单口到 A+B 双口的预算变化，并解释为什么是 45W+19.98W 而不是 45W+20.00W。
- [ ] 能复述 95/105/112/118°C 的总预算、A/B 合同和 OTP 状态。
- [ ] 能解释 `otp_latched` 的作用，以及为什么脚本第 5 步的「恢复」不是 OTP 自动恢复。
- [ ] 能说出重协商的正确顺序和错误顺序会造成的电气后果。
- [ ] 能区分比例分配、优先级分配、固定切分和混合策略的适用场景与风险。
- [ ] 能解释 DRP 空闲翻转、Try.SRC 和 PR_Swap 在模型里如何实现，以及真实 Type-C 还要补哪些时序和物理层验证（`guided`）。
- [ ] 能列出多口/DRP 真实测试矩阵中的插拔、线缆、热、保护和角色切换项目。

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery-specification-revision-31)** — USB-IF：读 Source/Sink 策略引擎、Source_Capabilities/Request/Accept/PS_RDY、PR_Swap、供电规则和热/保护相关章节；把本章的「重协商顺序」对应到真实消息流程。
- **[USB Type-C Cable and Connector Specification](https://www.usb.org/document-library/usb-type-c-cable-connector-specification-revision-21)** — USB-IF：读 DRP、Try.SRC/Try.SNK、Rp/Rd、CC 去抖、e-marker 和 VCONN；本章 `idle toggle` 只是概念，物理层以 Type-C 规范为准。
- **[Linux Kernel Type-C Documentation](https://docs.kernel.org/driver-api/usb/typec.html)** — Linux 内核文档：看 Type-C class、TCPM/TCPCI、角色切换和 mux/altmode；把多口/DRP 的固件策略映射到内核框架（Ch 31 展开）。
- **[TI Power Management & USB Type-C/PD 产品页](https://www.ti.com/power-management/overview.html)** — TI：查 buck-boost、USB PD 控制器和参考设计，理解真实多口功率级的热、效率和保护取舍。
- **[Chromium EC USB PD Source](https://chromium.googlesource.com/chromiumos/platform/ec/+/refs/heads/main/include/usb_pd.h)** — Chromium OS EC：对照 PD 消息、角色和定时器定义，理解开源 EC 如何组织多口策略与状态机。
- **《Making Embedded Systems》**（Elecia White，O'Reilly，2nd ed. 2023）：读状态机、测试、功耗和故障处理章节，帮助把多口策略做成可调试、可回归的嵌入式系统。

## 下一章

多口和热折返解决「同样 65W 怎么分」；下一章把电压和功率推到 48V/240W，讨论 EPR、AVS、e-marker 门槛、KeepAlive 降级和 48V 安全边界。

→ [Ch 30 EPR 与 AVS](./30-epr-avs.md)
