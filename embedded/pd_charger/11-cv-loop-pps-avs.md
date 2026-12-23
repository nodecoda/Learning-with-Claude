# Ch 11 — CC/CV、PPS/AVS 与闭环控制

> **目标**：把协议目标值变成真实 VBUS：理解 PPS `20mV/50mA` 与 AVS `100mV/50mA` 的量化、1S 电池 CC→CV→DONE 曲线、ADC/PWM 分辨率、静态误差预算、负载阶跃跌落与环路恢复，并能区分「分辨率」「精度」「稳定性」「瞬态」四件不同的事。

> **环境**：`.scratch/radar-env/bin/python`（Python 3.14.4 + NumPy 2.5.5）、Linux x86_64。本章脚本 [`code/11_cv_pps_loop.py`](./code/11_cv_pps_loop.py) 复用 [`code/charger_power.py`](./code/charger_power.py) 的 `Battery`、`quantize_pps`、`quantize_avs`，已在 2026-12-23 重跑。环路是一阶教学近似；真实稳定性/纹波/瞬态必须用示波器、电子负载和环路分析仪验证，标为 `guided`。

## 为什么需要这个？

PD 协议把电压/电流目标发过来，只完成了「说要多少」；充电器还要「真的稳在多少」：

- Sink 要 PPS `9003mV/3010mA`，Source 只能按 20mV/50mA 步进回 `9000mV/3000mA`，而且 VBUS 实际值还会受 ADC、PWM、纹波、噪声和温漂影响。
- 手机充电不是一直恒流：1S 电池先 CC，端电压到设定值后进 CV，电流逐渐减小，低于截止电流才 DONE；本课 1S 模型约为 CV `79.10%`、DONE `98.10%`（完整参考曲线）或 `79.00%/98.09%`（30s 步长章节实验）。
- PPS 要求细步进，10-bit PWM 每码 `20.53mV` 已经大于 20mV，不能用；12-bit 每码 `5.13mV` 才够。
- 负载从 0 突跳到 1.5A，输出先跌 `30mV`，环路要在毫秒内拉回；带宽越高恢复越快，但稳定性、噪声和开关频率会反过来限制它。

只会说「PI 调一下」不够。面试官常追问：20mV 步进需要几位 PWM？为什么平均 16 次 ADC 不能提高分辨率？为什么 30mV 跌落不等于环路一定稳？这一章把这些问题拆开算。

## 先建立直觉

先看 1S 电池的充电曲线。横轴是 SOC，纵轴是电压/电流：

```text
电压/电流
  ^
  │   CC 恒流：I=3000mA，V 随 SOC 上升
  │   ┌──────────────────────────┐
  │   │                          │  CV：V 钳在 4200mV
  │   │                          │  I 逐渐下降
  │   │                          │  ┌──────────────
  │   │                          │  │              DONE：I≈0
  │   │                          │  │              截止阈值 300mA
  └───┴──────────────────────────┴──┴──────────────► SOC
      10.5%                      79%              98.1%
      CC 起点                    CC→CV             DONE
```

再看闭环：目标不是直接接到功率级，而是经过采样、比较、补偿和 PWM/DAC：

```text
目标 V/I（来自 PD contract）
        │
        ▼
  ┌───────────┐   误差 e   ┌──────────────┐   u(t)   ┌────────────┐
  │  比较器   ├───────────►│ PI/Type II/III├─────────►│ PWM / DAC  │
  └─────▲─────┘            └──────┬───────┘          └──────┬─────┘
        │                         │ anti-windup / clamp     │
        │                         ▼                         ▼
        │                  ┌──────────────┐        ┌────────────────┐
        └──────────────────┤ ADC / 平均    │◄───────┤ buck-boost 功率级│
          VBUS/IBUS 采样    └──────────────┘        │ → 电感 → Cout   │
                                                   └───────┬────────┘
                                                           ▼
                                                       VBUS 负载
```

记住四层区别：

1. **量化**：目标值能分成多少格（PPS 20mV/50mA）。
2. **分辨率**：ADC/PWM 每格代表多少 mV。
3. **静态精度**：量化、参考、纹波等误差加起来后，实际输出偏离目标多少。
4. **动态性能**：负载阶跃时跌多少、多久恢复、是否振荡。

## 核心概念与真实输出

### 1. PPS 与 AVS：先把请求值量化

PPS APDO 用 `20mV` 电压步进、`50mA` 电流步进；PD 3.1 EPR AVS 用 `100mV` 电压步进、`50mA` 电流步进。脚本先把请求钳位到 APDO 范围，再向下取整：

```text
v_clamped = clamp(req_v, min_mv, max_mv)
v_out     = floor(v_clamped / step_v) * step_v
i_out     = floor(clamp(req_i, 0, max_ma) / 50) * 50
```

运行：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/11_cv_pps_loop.py
```

本机实测输出（PPS 与 AVS）：

```text
== 1. PPS 20mV/50mA 量化（向下取整 + 范围钳位） ==
req= 9003mV/3010mA -> pps= 9000mV/3000mA err=(-3mV,-10mA)
req= 9019mV/3049mA -> pps= 9000mV/3000mA err=(-19mV,-49mA)
req= 2000mV/ 500mA -> pps= 3300mV/ 500mA err=(+1300mV,+0mA)
req=22000mV/5000mA -> pps=21000mV/5000mA err=(-1000mV,+0mA)

== 2. AVS 100mV/50mA 量化（PD 3.1 EPR） ==
req=28003mV/5010mA -> avs=28000mV/5000mA err=(-3mV,-10mA)
req=15049mV/5049mA -> avs=15000mV/5000mA err=(-49mV,-49mA)
req=14000mV/ 500mA -> avs=15000mV/ 500mA err=(+1000mV,+0mA)
req=49000mV/6000mA -> avs=48000mV/5000mA err=(-1000mV,-1000mA)
```

逐行读：

- `9003/3010` 向下量化到 `9000/3000`，误差 `-3mV/-10mA`，这是「不超过请求」的保守量化。
- `9019/3049` 是最坏向下误差：电压差 `-19mV`、电流差 `-49mA`，都接近一个步进。
- `2000/500` 低于 PPS 下限 3300mV，函数钳位到 `3300mV`，误差变成 `+1300mV`。这说明量化器**不会判断请求是否合法**，只负责钳位；固件必须单独拒绝超范围 RDO。
- `22000/5000` 高于 PPS 上限 21000mV，钳位后 `21000/5000`。注意 Ch 11 脚本显式传入 `max_ma=5000`，所以这里保留 5A；实际产品仍要受线缆、e-marker 和热限制。
- AVS `15049/5049` 因为 100mV 步进，向下到 `15000/5000`，误差 `-49mV/-49mA`；`14000` 低于 AVS 下限 15000，钳位向上，误差 `+1000mV`；`49000/6000` 被钳到 `48000/5000`。

**关键点**：`20mV` 是 PPS 的请求分辨率，不是输出电压精度；`50mA` 同理。量化误差最大约一个步进，还要叠加 ADC/PWM、纹波、参考和温漂误差。

### 2. 1S 电池：CC → CV → DONE

`Battery` 用线性 OCV 近似、内阻 `Rint=80mΩ`、满充 `4200mV`、CC 电流 `3000mA`：

```text
V_ocv = 3000 + (4200 - 3000) × SOC/100
V_term = V_ocv + I_charge × R_int
CC 条件：V_ocv + 3000mA × 80mΩ < 4200mV - 20mV
CV 电流：I = (4200mV - V_ocv) / 80mΩ
DONE 条件：CV 电流 < 300mA（CC 的 10%）
```

本章脚本从 `SOC=10%`、`dt=30s` 起跑，本机实测：

```text
== 3. CC/CV 曲线：1S 5000mAh，充电器 4200mV/3000mA ==
mode=CC        soc= 10.50% v_term=3366mV i=3000mA
mode=CV        soc= 79.00% v_term=4188mV i=3000mA
mode=DONE      soc= 98.09% v_term=4177mV i=0mA
steps=233 final_mode=DONE final_soc=98.09% cv_max_err=12mV
```

为什么题面常引用 `79.10% / 98.10%`？那是完整 1S 参考曲线 [`code/14_battery_multiport.py`](./code/14_battery_multiport.py) 从 0% SOC、`dt=60s` 起跑的结果，重跑后对应行为：

```text
-- 1S: pack=3000-4200mV cells=1 energy~18.0Wh p_charge_max=12.6W
  mode=PRECHARGE soc=  0.05% v_term=3024mV v_cell=3024.0mV i=300mA
  mode=CC        soc=  0.60% v_term=3247mV v_cell=3247.0mV i=3000mA
  mode=CV        soc= 79.10% v_term=4189mV v_cell=4189.0mV i=3000mA
  mode=DONE      soc= 98.10% v_term=4177mV v_cell=4177.0mV i=0mA
  steps=255 duration=127.5min final_soc=98.1% max_cell=4206.0mV
```

实验差异解释：

- 两个实验的起点和离散步长不同（10%/30s vs 0%/60s），所以 CV 起点 `79.00%` 与 `79.10%`、DONE `98.09%` 与 `98.10%` 差 0.01–0.10 个百分点；这不是物理矛盾，不能把某个 SOC 点当电池化学常数。
- **为什么不是 100%**：当 CV 电流降到 300mA（CC 的 10%）就判定 DONE，终止时仍有少量容量未充入，所以约 98.1%，不是 100%。
- **`cv_max_err=12mV`**：进入 CV 的第一拍快照 `v_term=4188mV`，比设定 4200mV 低 12mV；后面因 OCV 更新和整数截断会略微过冲（参考曲线 `max_cell=4206.0mV`）。这是离散模型/采样顺序造成的误差，真实产品要控制采样点、校准和内阻压降补偿。
- 真实锂电池 OCV 非线性、随温度变化，充电策略还受电芯规格、JEITA、预充/截止电流和平衡策略约束；这里的线性模型只用于理解趋势。

### 3. ADC/PWM 分辨率：10-bit 为什么不够

`LoopPlant` 定义 `Vref=3.3V`、ADC 分压 8:1、输出电压满量程 21V：

```text
ADC LSB = Vref × 1000 / 2^N × divider
PWM 步进 = 21000mV / (2^N - 1)
```

脚本判断 `max(adc_lsb, pwm_step) < 20mV` 才 `OK`。本机实测：

```text
== 4. 采样与 PWM/DAC 分辨率 vs PPS 20mV 步进 ==
bits=10 adc_lsb=25.78mV pwm_step=20.53mV 20mV_codes= 0.97 verdict=INSUFFICIENT
bits=12 adc_lsb= 6.45mV pwm_step= 5.13mV 20mV_codes= 3.90 verdict=OK
bits=14 adc_lsb= 1.61mV pwm_step= 1.28mV 20mV_codes=15.60 verdict=OK
```

读法：

- **10-bit**：ADC 每码 `25.78mV`，PWM 每码 `20.53mV`，一个 20mV PPS 步进只有 `0.97` 个 PWM 码，无法逐格覆盖；`INSUFFICIENT`。
- **12-bit**：ADC `6.45mV`、PWM `5.13mV`，20mV 大约 `3.90` 个 PWM 码；`OK`，但仍需要校准和误差预算。
- **14-bit**：PWM `1.28mV`、20mV 约 `15.60` 码；分辨率更细，但成本、噪声、线性度和 PCB 布局要求更高。
- 这里 ADC 用 8:1 分压、`2^N` 码数，故 12-bit `6.45mV`；Ch 12 的 VBUS 遥测用 7:1 分压、`2^N-1` 满量程，所以是 `5.64mV`。两者是不同的前端假设，不要混着背。
- **分辨率 ≠ 精度**：12-bit 只表示理想码距，实际还有参考电压误差、分压电阻容差、运放失调、INL/DNL、温漂和噪声。PWM 还受死区、功率级增益、输入电压扰动影响。

### 4. 静态误差预算：27.78mV 是怎么加出来的

脚本用 12-bit、1S 环路做最坏情况线性相加：

```text
量化半步进         10.00mV   （20mV / 2）
ADC 半 LSB          3.22mV   （6.45 / 2）
PWM 半步进          2.56mV   （5.13 / 2）
纹波半峰峰值       12.00mV   （24mVpp / 2）
----------------------------------------
static_total       27.78mV
```

本机实测：

```text
== 5. 静态误差预算（12-bit ADC/PWM，1S 环路） ==
pps_quant_half_step    10.00mV
adc_quant_half_lsb      3.22mV
pwm_quant_half_step     2.56mV
ripple_half_pkpk       12.00mV
static_total=27.78mV ripple=24.0mVpp
adc_avg= 1 noise_reduction=1.00x (quantization unchanged)
adc_avg= 4 noise_reduction=2.00x (quantization unchanged)
adc_avg=16 noise_reduction=4.00x (quantization unchanged)
```

怎么理解：

- `27.78mV` 是**算术最坏情况**相加，比均方根（RSS）保守；真实设计要把系统误差（量化、参考、分压）和随机噪声分开，再留裕量。
- 纹波占 `12.00mV` 一半，是最大单项。24mVpp 的输出纹波直接吃掉 20mV 步进的大半，所以 PPS 产品通常要优化输出电容/ESR、开关频率、环路和测量点。
- ADC 平均 4 次/16 次可把**随机噪声**降低 `sqrt(N)`：2×/4×；但量化误差、PWM 步进和开关纹波不会因此消失。平均还会引入群延迟，影响环路相位和瞬态。
- `27.78mV` 已经超过一个 20mV PPS 步进；这说明「12-bit 够用」只是分辨率结论，不等于「系统精度自动满足」。是否需要校准、DAC 细调、纹波抑制，要看产品指标和规范容差。

### 5. 负载瞬态：1.5A 阶跃与 30mV 跌落

`LoopPlant` 用输出阻抗 `Zout=20mΩ`、目标 20V、负载从 0 突跳到 1500mA：

```text
droop = ΔI × Zout = 1.5A × 20mΩ = 30mV
一阶恢复：v[k+1] = v[k] + (1 - e^{-2π·fc·dt})(V_set - v[k])
```

本机实测：

```text
== 6. 负载瞬态：0 -> 1500mA 阶跃，Zout=20mOhm，目标 20V ==
fc=    2kHz droop= 30.0mV peak= 30.0mV settle_5mV=0.145ms final_err=0.0mV
fc=   20kHz droop= 30.0mV peak= 30.0mV settle_5mV=0.015ms final_err=0.0mV
fc=  100kHz droop= 30.0mV peak= 30.0mV settle_5mV=0.005ms final_err=0.0mV
boundary: first-order loop model; stability/transient/ripple need scope measurement (hardware_lab=guided)
```

读法：

- **跌落幅度**最初由 `ΔI×Zout` 决定，三行都是 `30.0mV`；提高带宽不会消除最初的跌落，只能让恢复更快。要减小跌落，需要更低输出阻抗/更大电容/更快电流前馈或更强功率级。
- 恢复时间随带宽提高：2kHz→`0.145ms`，20kHz→`0.015ms`，100kHz→`0.005ms`。粗略估算，一阶时间常数 `τ=1/(2πfc)`，从 30mV 回到 5mV 需要 `ln(6)·τ≈1.79τ`，2kHz 时约 `0.142ms`，与输出吻合。
- `final_err=0.0mV` 是理想积分/一阶模型收敛结果，不代表真实环路没有静差；真实运放/ADC 失调、积分饱和和占空比限制都会留下误差。
- 模型假设负载阶跃瞬时完成、输出阻抗固定、没有电感电流斜率限制、没有控制饱和、没有右半平面零点/LC 谐振；因此它只能用来理解趋势，不能证明真实环路稳定。

### 6. 环路稳定性、采样噪声与 CC/CV 切换

一个可编程 PD 输出通常有两条环：

- **恒压环（CV）**：目标 `V_set`，误差经补偿器调占空比/DAC，稳定 VBUS。
- **恒流环（CC）**：目标 `I_set`，误差经补偿器限制电流；电池充电时先 CC，端电压到限值后切 CV，必须无扰切换，避免过冲和积分饱和。

稳定性要看的不只是「带宽高」：

- 功率级有 LC 双极点、输出电容 ESR 零点、采样/数字延迟、PWM 延迟；补偿器要提供足够相位裕量（常见目标 45°–60°）和增益裕量。
- 带宽越高，负载瞬态越快，但越容易放大开关噪声、采样混叠和 PCB 寄生耦合；实际开关频率 300kHz 时，环路带宽通常远低于开关频率，并要避开 LC 谐振点。
- ADC 采样要避开开关节点噪声，必要时在 PWM 中点采样、硬件 RC 滤波或数字平均；平均降低噪声但增加延迟，延迟会吃相位裕量。
- PPS 调压是连续小步请求，需要软启动/斜率限制、输出电容充放电和电压变化率控制，避免过冲、欠压或听得到的啸叫。

CC→CV 切换时，电流环输出不能「突跳」；常见做法是双环取小（电流环与电压环竞争）、积分器抗饱和、在切换点做 bumpless transfer。教学 `Battery` 只做模式判断，没有真实双环补偿，所以它给出曲线，不证明切换无扰。

## 底层机制：从数字码到 VBUS

- **量化**：整数除法向下取整保证请求范围内的输出不超过请求，但钳位向上会把低于下限的非法请求变成最低合法值；固件必须把「钳位」和「合法性校验」分开。
- **ADC 采样**：SAR ADC 把分压后的 VBUS 变成码，`1 LSB` 是理想最小分辨单位；参考电压、分压比和运放增益的误差是乘性/加性系统误差。平均只压随机噪声，不改善量化台阶。
- **PWM/DAC**：PWM 占空比经 LC 滤波得到平均电压；分辨率受定时器位数和开关频率限制。DAC 可以更细，但也要看参考、噪声和输出缓冲。
- **一阶闭环**：反馈每拍把误差按比例修正，时间常数由环路带宽决定；模型里的 `alpha` 是离散化的一阶系数。真实环路是至少二阶以上，存在相位和振铃。
- **电池 CC/CV**：CC 阶段电流固定、端电压随 OCV 和内阻压降上升；达到设定后转为电压控制，电流由 `(Vset - Vocv)/Rint` 决定并逐渐衰减；截止阈值决定 DONE 的 SOC 不是 100%。
- **误差预算**：系统误差按最坏情况相加，随机噪声按 RSS 合成；设计必须明确哪些项可校准、哪些项随温度漂移、哪些项由纹波决定。

## 进一步用法（正常 + 失败/边界）

### 正常用法

直接运行脚本即可复现上面的全部输出：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python \
  embedded/pd_charger/code/11_cv_pps_loop.py
```

脚本中的量化函数可以直接用于请求预处理，但记得再做范围/角色校验：

```python
# 路径：embedded/pd_charger/code/charger_power.py
from charger_power import quantize_pps, quantize_avs

v, i = quantize_pps(9003, 3010, max_ma=5000)
# v == 9000, i == 3000
v2, i2 = quantize_avs(28003, 5010)
# v2 == 28000, i2 == 5000
```

### 边界与失败案例

下面命令实际验证了 CV 误差采样点、非法请求钳位和慢环路不收敛：

```bash
cd /data/Learning-with-Claude
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=embedded/pd_charger/code \
  .scratch/radar-env/bin/python - <<'PY'
from charger_power import Battery, quantize_pps, quantize_avs
from importlib import import_module

m = import_module('11_cv_pps_loop')
b = Battery(capacity_mah=5000, soc_pct=10.0, cells=1,
            v_full_mv=4200, i_cc_ma=3000, r_internal_mohm=80.0)
s = b.run(4200, 3000, dt_s=30, max_steps=600)
errs = [(abs(x['v_term_mv'] - x['v_set_mv']), x['soc_pct'],
         x['v_term_mv'], x['i_ma']) for x in s if x['mode'] == 'CV']
print('max_cv_err_sample=', max(errs))
print('pps_below_min=', quantize_pps(3299, 49, max_ma=5000))
print('pps_bad_request=', quantize_pps(0, 0, max_ma=5000))
print('avs_above_max=', quantize_avs(50000, 6000))
p = m.LoopPlant(bandwidth_hz=10.0)
print('slow_loop_10Hz=', p.step_response(20000, 1500, settle_mv=5.0, max_ms=5.0))
PY
```

本机实测输出：

```text
max_cv_err_sample= (12, 79.0, 4188, 3000)
pps_below_min= (3300, 0)
pps_bad_request= (3300, 0)
avs_above_max= (48000, 5000)
slow_loop_10Hz= {'droop_mv': 30.0, 'peak_mv': 30.0, 'settle_ms': None, 'final_error_mv': 21.912}
```

边界解释：

- `max_cv_err_sample=(12, 79.0, 4188, 3000)` 精确指出 `cv_max_err=12mV` 来自 CV 第一拍，不是随机噪声；优化检查逻辑时要看切换点采样。
- `quantize_pps(0,0)` 返回 `3300/0`，看起来像合法值，实际原请求完全非法；不能把量化结果直接当成「请求有效」。
- `avs_above_max` 被钳到 `48000/5000`；是否允许 Sink 请求这么高，还要看 EPR、e-marker、线缆和产品策略。
- `slow_loop_10Hz` 在 5ms 窗口内 `settle_ms=None`，还剩 `21.912mV` 误差；测试框架必须把「超时未恢复」判为失败，而不是把 `None` 忽略。
- 如果 10-bit PWM 用在 PPS，`20.53mV > 20mV`，会出现相邻 PPS 步进映射到同一码或跳变不均，必须换 12-bit 以上或加细调 DAC/校准。

### 硬件台架（guided）

- 电子负载做 0→1.5A、1.5→3A、3→0A 阶跃，测跌落、过冲、恢复时间、振铃。
- 示波器用差分探头在 USB-C 座处测 VBUS 纹波、PPS 调压斜率和负载瞬态；不要只测板内测试点。
- 环路分析仪注入扰动测 Bode 图，确认增益裕量/相位裕量；同时在不同输入电压、输出电压、负载和温度下测。
- 用协议分析仪抓 PPS Request/Accept/PS_RDY，确认调压时序与 VBUS 实际变化一致。

## 对比取舍表

### Fixed / PPS / AVS

| 维度 | Fixed PDO | PPS APDO | AVS APDO（EPR） |
|---|---|---|---|
| 电压步进 | 固定档（常见 5/9/15/20V） | 20mV | 100mV |
| 电流步进 | 10mA 编码/请求 | 50mA | 50mA |
| 范围（本课模型） | SPR 最高 20V | 3.3–21V | 15–48V |
| 控制重点 | 档位切换、瞬态、过冲 | 细分辨率、低纹波、连续调压 | 高压安全、隔离、弧光/放电 |
| 硬件要求 | 12-bit 左右可覆盖精度预算 | ADC/PWM 至少 12-bit，需校准/滤波 | 高压前端、EPR 线缆/e-marker、绝缘 |
| 典型用途 | 手机/笔记本固定档快充 | 手机直充、热管理、细调压 | 高功率笔记本/设备 EPR 供电 |

### 分辨率选择

| 方案 | ADC LSB（8:1 分压） | PWM 步进（21V 满量程） | 20mV PPS 码数 | 取舍 |
|---|---:|---:|---:|---|
| 10-bit | 25.78mV | 20.53mV | 0.97（不足） | 成本低，但无法逐格覆盖 PPS |
| 12-bit | 6.45mV | 5.13mV | 3.90（可用） | 主流选择，需校准参考/分压/纹波 |
| 14-bit | 1.61mV | 1.28mV | 15.60（充足） | 分辨率高，噪声/成本/布局要求更高 |

## 踩雷集锦

1. **错误直觉：PPS 是 20mV 步进，所以输出精度就是 20mV。**
   **正确认识**：20mV 只是请求分辨率；本章 12-bit 预算最坏相加已经 `27.78mV`，还不含参考/分压温漂。分辨率、精度和纹波要分开算。

2. **错误直觉：ADC 平均 16 次，分辨率就提高 4 倍。**
   **正确认识**：平均只把随机噪声降低约 `sqrt(16)=4×`，量化台阶、PWM 步进、开关纹波和系统失调不会消失；平均还增加延迟，可能降低相位裕量。

3. **错误直觉：10-bit PWM 每码 20.53mV，差不多能覆盖 20mV PPS。**
   **正确认识**：`20.53mV > 20mV`，20mV 只有 `0.97` 码，无法逐格表示；12-bit 每码 `5.13mV`、约 `3.90` 码才够基础分辨率。

4. **错误直觉：环路带宽越高，瞬态一定越好、越安全。**
   **正确认识**：高带宽缩短恢复时间（2k→100k 时 0.145→0.005ms），但会放大采样噪声、逼近 LC 谐振/开关频率并吃掉相位裕量；真实设计要同时看 Bode 图和振铃。

5. **错误直觉：CV 阶段电流立刻掉到 0，DONE 就一定是 100% SOC。**
   **正确认识**：CV 电流按 `(Vset-Vocv)/Rint` 逐渐衰减；截止电流 300mA 时判定 DONE，模型停在 `98.1%`，不是 100%。

6. **错误直觉：`79.10%` 是所有 1S 电池固定的 CC→CV 点。**
   **正确认识**：该点取决于 OCV 曲线、内阻、CC 电流、CV 设定、采样步长和终止条件；本章两个实验就得到 `79.00%` 与 `79.10%`。

7. **错误直觉：量化函数返回了值，请求就合法。**
   **正确认识**：`quantize_pps(0,0)` 会返回 `3300/0`，因为函数只钳位/取整，不校验 RDO、角色和范围；合法性必须在策略层单独检查。

## 进阶：再往深一层

- **数字补偿器**：实现 PI、Type II/III 数字滤波器，加入积分抗饱和、参考斜坡、CC/CV 双环 bumpless transfer，并在不同输入/输出条件下验证相位裕量。
- **PWM 同步采样**：在开关中点触发 ADC，避开 SW 节点振铃；研究数字平均、移动平均、IIR 滤波和群延迟对环路的影响。
- **误差校准**：使用精密源/电子负载做两点或多点校准，测量参考、分压、运放失调和温漂；比较校准前后静态误差和 PPS 阶梯。
- **PPS 斜率与热管理**：限制 `dV/dt`，结合温度/电池状态调整电压电流；研究 PPS 调压时的输出电容充放电、过冲和 VBUS 放电。
- **环路测量**：用环路分析仪测 Bode、相位裕量、增益裕量和输出阻抗；用负载阶跃检查时域，两者互相验证。
- **实际电池模型**：把线性 OCV 换成查表 + 温度 + 老化 + 内阻模型，加入 JEITA、预充、截止和平衡，观察真实 CC/CV 曲线如何变化。

## 动手练习

1. 把 `Battery.run` 的 `dt_s` 从 30 改成 5 和 60，记录 CV 起点、DONE SOC 和 `cv_max_err`；解释步长如何改变切换点。
2. 把 `Rint` 从 `80mΩ` 改到 `150mΩ`，重新运行 CC/CV；CV 会提前还是延后？为什么？
3. 用 `LoopPlant` 分别设置 `fc=2k/20k/100k`、`Zout=10/20/50mΩ`，列出 1.5A 阶跃的 droop 和 `settle_5mV`，说明哪个参数控制跌落、哪个控制恢复。
4. 把 PWM/ADC 改成 10/12/14-bit，计算 20mV 对应码数；再改变 ADC 分压 7:1/8:1，解释 LSB 差异。
5. 将静态误差预算改为 RSS（平方和开方），和 `27.78mV` 线性相加比较；说明为什么安全相关预算更偏向最坏情况。
6. 设计一个 PPS 请求校验函数：检查 min/max、步进、电流上限、角色和线缆能力；对 `0/0`、`22000/5000`、`9003/3010` 分别给出接受/拒绝/量化的结果。

## 本章重点整理

- PPS 用 `20mV/50mA` 量化，AVS 用 `100mV/50mA`；向下取整保证不超过请求，但钳位不等同于请求合法。
- 1S 模型 CV 起点约 `79%`、DONE 约 `98.1%`；完整参考曲线 `79.10%/98.10%`，本章 30s 步长实验 `79.00%/98.09%`，差异来自起点和离散化。
- 10-bit PWM `20.53mV` 无法覆盖 20mV PPS；12-bit `5.13mV` 才够基础分辨率，14-bit 更细但成本和噪声要求更高。
- 12-bit 静态误差预算 `27.78mV` 是算术最坏相加；ADC 平均降低随机噪声，但不改善量化/纹波。
- 1.5A 阶跃在 `20mΩ` 下先跌 `30mV`；带宽 2k/20k/100k 的恢复时间约 `0.145/0.015/0.005ms`。
- 环路的稳定性、噪声、采样延迟和 CC/CV 双环切换必须一起设计；一阶模型只能解释趋势，不能替代实测。

## 自我检核

- [ ] 能解释 PPS 20mV/50mA 与 AVS 100mV/50mA 的区别和量化规则
- [ ] 能说明 1S 电池为什么在约 79% 进 CV、约 98.1% 截止，而不是 100%
- [ ] 能算出 10/12/14-bit PWM 的步进，并解释 10-bit 为什么不足
- [ ] 能复述 27.78mV 静态误差预算的组成，以及 ADC 平均能/不能改善什么
- [ ] 能解释 1.5A 阶跃的 30mV 跌落和环路带宽对恢复时间的影响
- [ ] 能说出至少三个影响环路稳定性的因素
- [ ] 能区分量化、分辨率、静态精度和动态性能
- [ ] 能设计一个 PPS 请求的合法性校验流程

## 延伸阅读

- **[USB Power Delivery Specification](https://www.usb.org/document-library/usb-power-delivery)** — USB-IF
  - **读哪里**：PPS APDO/RDO、AVS APDO/RDO、Source/Sink 策略引擎、PPS 调压与定时要求。
  - **学什么/关联**：核对 20mV/50mA、100mV/50mA、范围与 Request/Accept/PS_RDY 时序；本章的量化函数是它的教学简化。

- **[Linux Kernel Power Supply Class Documentation](https://docs.kernel.org/power/power_supply_class.html)** — Linux 内核文档
  - **读哪里**：`power_supply` 的电压/电流/充电类型/健康属性，以及充电器与电池如何通过 sysfs 暴露状态。
  - **学什么/关联**：把 `V_set`、`I_set`、`v_term`、`soc` 映射到 Linux 的观测属性，方便做 Track B 调试和日志对齐。

- **[Linux Kernel Thermal Sysfs API](https://docs.kernel.org/driver-api/thermal/sysfs-api.html)** — Linux 内核文档
  - **读哪里**：thermal zone、trip point、cooling device 和 governor。
  - **学什么/关联**：把本章的环路限流/降额与系统热策略连接起来；Ch 12 会具体做 OTP 与热折返。

- **《Fundamentals of Power Electronics》** — Robert W. Erickson, Dragan Maksimović（Springer）
  - **读哪里**：AC 等效电路、变换器传递函数、反馈控制与补偿器设计相关章节。
  - **学什么/关联**：理解 LC 双极点、ESR 零点、相位裕量和带宽限制；本章的一阶环路是它的极简版。

- **《The Art of Electronics》** — Paul Horowitz, Winfield Hill（Cambridge University Press）
  - **读哪里**：运算放大器、反馈、精密测量与低噪声电路相关章节。
  - **学什么/关联**：把 ADC/参考/分压/平均/误差预算的电路直觉补齐，理解为什么分辨率不等于精度。

> 下一章进入保护与热：采样和保护怎样分层，2ms 尖峰如何被拒绝，5ms 持续故障如何锁存，以及 180.5°C 结温怎样逼出降额。

→ [Ch 12 保护、采样与热管理](./12-protection-thermal.md)
