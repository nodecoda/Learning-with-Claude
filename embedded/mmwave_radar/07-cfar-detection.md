# Ch 07 — CFAR 与目标检测

> **目标**：把 range-Doppler-角度上的复数/幅度变成「哪些 cell 是目标」，掌握局部噪声估计、门限因子 α 与 Pfa 的关系、CA/OS/GO/SO 的差异、1D/2D 窗口与边缘处理，并能用仿真量出 Pfa 与检测率。

> **环境**：Python 3.14.4 + NumPy 2.5.5（`.scratch/radar-env/bin/python`），Linux x86_64；纯仿真，无雷达硬件。不依赖 `arm-none-eabi-gcc` 或 `qemu-system-arm`。

## 为什么需要这个？

Ch 05/06 得到的是距离-速度-角度上的能量图。最直接的想法是「设一个固定门限，超过就是目标」，但雷达噪声和杂波随距离、速度、环境变化：

- 近处路面/护栏回波强，远处噪声底低；同一个固定门限要么在近处满屏虚警，要么在远处漏掉弱目标；
- ADC 量化噪声、热噪声、残留直流、距离旁瓣、Doppler 旁瓣都会抬高某些 cell 的底噪；
- ADAS 下游（跟踪、CAN/以太网输出）能承受的虚警率有限；虚警太多会建立假航迹、占满带宽，漏检则直接丢目标。

CFAR（Constant False Alarm Rate，恒虚警率检测）的做法是：**对每个待检测 cell，用它周围一圈训练 cell 估计局部噪声，再按目标 Pfa 计算门限**。这样门限随局部噪声自动升降，而虚警概率在设计上保持近似恒定。上面 Ch 03–06 的峰值是「有信号」，CFAR 才把峰值变成带统计含义的「检测（detection）」，供 Ch 08 做聚类与跟踪。

## 先建立直觉

一维 range profile 上的滑动窗口：

```
                  训练 cell        保护 cell   待测   保护 cell        训练 cell
               ┌──────────────┐   ┌────┐   ┌──┐   ┌────┐   ┌──────────────┐
  功率:  ...   │ 16 个 cell    │   │ 2  │   │ C │   │ 2  │   │ 16 个 cell    │  ...
               └──────────────┘   └────┘   └──┘   └────┘   └──────────────┘
                      │ 估计本地噪声 μ̂               │
                      └──────────────┬───────────────┘
                                     ▼
                         门限 T = α · μ̂
                         若 P[CUT] > T → 检测为 1
```

三个区域的分工：

- **CUT（Cell Under Test）**：当前要判定的距离/速度 cell。
- **Guard cells（保护单元）**：紧挨 CUT 的若干 cell，不参与噪声估计。原因：目标能量会泄漏到相邻 cell（窗函数旁瓣、距离/速度扩展、多普勒展宽）；若把邻近目标能量算进噪声，会抬高门限，把目标自己压掉。
- **Training cells（训练单元）**：再外侧的一圈 cell，用来估计局部噪声功率。它们假设与 CUT 来自同一统计分布（homogeneous）；如果训练窗里混进了别的目标、杂波边缘或强干扰，估计就会偏高。

把窗口沿距离轴滑动，每个 cell 都有自己的门限。2D range-Doppler CFAR 则把训练/保护区域扩展成矩形，在 `(range, Doppler)` 平面上滑动：

```
                 Doppler →
             ┌─────────────────────┐
   range ↓   │  training ring      │
             │   ┌─────────────┐   │
             │   │ guard ring  │   │
             │   │   ┌───┐     │   │
             │   │   │CUT│     │   │
             │   │   └───┘     │   │
             │   │             │   │
             │   └─────────────┘   │
             │                     │
             └─────────────────────┘
```

## Pfa、门限因子 α 与 CA-CFAR

设平方律检波后的噪声功率 `X` 服从均值为 `μ` 的指数分布（复高斯噪声取模平方的标准结果）。若噪声均值已知，固定门限 `T` 的虚警概率是：

```
Pfa = P(X > T) = exp(-T/μ)   →   T = -μ · ln(Pfa)
```

但实际 `μ` 未知，要用 `N` 个训练 cell 的均值 `μ̂ = (1/N) Σ X_i` 来估计。对 CA-CFAR（Cell Averaging，单元平均），可以证明：

```
Pfa = (1 + α/N)^(-N)       （α 是门限因子，T = α · μ̂）
→ α = N · ( Pfa^(-1/N) - 1 )
```

当 `N` 越大，`μ̂` 的方差越小，`α` 越接近 `-ln(Pfa)`。脚本里 `guard=2, train=16`，每侧 16 个，总 `N = 2 × 16 = 32`，实测/计算的门限因子：

```text
CA threshold factor alpha(N_train=32): Pfa=1e-02->4.953, Pfa=1e-03->7.710, Pfa=1e-04->10.673
```

这解释了两个常见误解：

- `α` 不是 `Pfa`。`Pfa=1e-3` 对应 `α=7.710`（N=32），不是 0.001，也不是 3；
- `α` 依赖 `N` 和 Pfa，也依赖检测器/窗模式。改变 guard/train 大小后必须重新算或重新标定。

### 四种 1D CFAR

| 模式 | 噪声估计 | 优点 | 缺点 | 典型场景 |
|---|---|---|---|---|
| CA | 左右训练 cell 的总均值 | 计算最简单、同质噪声下估计方差小 | 训练窗被目标/干扰污染时门限被抬高 | 同质噪声、目标稀疏 |
| OS | 训练 cell 排序后取第 k 个（常用 `k≈0.75N`） | 对少量强干扰鲁棒（最多容忍约 `N-k` 个污染） | 需要排序/选择，存在 CFAR 损失，计算更重 | 多目标、干扰较多 |
| GO | `max(左均值, 右均值)` | 杂波边缘处控制虚警（取大的一侧） | 单侧干扰时门限被抬高，易漏检 | 杂波边缘/地形变化 |
| SO | `min(左均值, 右均值)` | 单侧有干扰时用干净一侧，保留检测 | 杂波边缘可能抬高虚警 | 单侧干扰、目标邻近强目标 |

## 仿真：Pfa 标定与 CA vs OS

脚本在 `embedded/mmwave_radar/code/07_cfar.py`。先跑纯噪声标定：对每种模式在 20 万噪声 cell 上取 `ratio = 功率 / 噪声估计` 的 `1-Pfa` 分位数作为 scale，再用新的 40 万 cell 测实测 Pfa。CA 用解析 α 做对照：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/07_cfar.py
```

```text
== 1D CFAR：Pfa 标定与实测（guard=2, train=16, N_train=32, target Pfa=1e-3）==
CA threshold factor alpha(N_train=32): Pfa=1e-02->4.953, Pfa=1e-03->7.710, Pfa=1e-04->10.673
mode       scale   measured_Pfa note                                  
ca        7.7100        0.00110 analytic alpha=7.7100                 
so        9.4198        0.00109 empirical quantile on 200k noise cells
go        6.9469        0.00095 empirical quantile on 200k noise cells
os        5.9895        0.00105 empirical quantile on 200k noise cells
CA analytic alpha=7.7100 on 1M cells -> measured Pfa=1.015037e-03
```

读法：

- CA 的解析 `α=7.710` 在 100 万噪声 cell 上实测 `Pfa=1.015e-3`，与目标 `1e-3` 一致（有限样本涨落约 ±5%）。
- SO/GO/OS 的 scale 不能直接和 CA 的 α 比大小，因为它们乘的统计量不同：CA 乘总均值，SO/GO 乘半窗均值的最小/最大，OS 乘第 24 个顺序统计量。每个模式、每组 guard/train、每个 Pfa 都要单独标定或查表。
- 注意 `measured_Pfa` 是统计量，不是保证值；40 万 cell 在 `Pfa=1e-3` 下期望 400 次虚警，实际 420–450 次属于正常涨落。

### 多目标场景：CA 为什么会被干扰打穿

在 bin 200 放一个 SNR 15 dB 的目标（CUT），在 bin 210 放一个 SNR 25 dB 的强干扰。`guard=2, train=16` 时，bin 210 落在 CUT 200 的右训练窗（203–218）内。实测：

```text
== 多目标场景：CUT=bin200(SNR15dB)，干扰=bin210(SNR25dB，落在右训练窗) ==
mode    noise_est  threshold  cut_power  detect
ca          10.79      83.19      23.83   False
so           0.56       5.34      23.83    True
go          21.02     145.48      23.83   False
os           1.45       8.82      23.83    True
```

- **CA**：右训练窗被强干扰抬高，`noise_est=10.79`（真实噪声均值约 1），门限 83.19 > CUT 功率 23.83，漏检。
- **OS**：取 32 个训练 cell 的第 24 个（75%）顺序统计量，约 1/4 的训练 cell 可以容忍污染；这里只有一个强干扰，噪声估计 1.45、门限 8.82，检测成功。
- **SO**：取左右半窗均值的较小者（`min(0.56, 21.02)=0.56`），干净一侧救了它；门限 5.34，检测成功。
- **GO**：取较大者（`max(0.56, 21.02)=21.02`），在单侧干扰下最差，门限 145.48，漏检。GO 的适用场景是**杂波边缘**（防止一侧杂波抬升导致大量虚警），不是单侧多目标。

这也说明为什么不能只用一个「CA-CFAR」交差：检测器要和场景匹配，并且要在多目标、杂波边缘、噪声非均匀下分别验证。

## 1D/2D CFAR 与边缘处理

### 2D CA-CFAR

2D 版本在 `(range, Doppler)` 平面上滑动矩形窗口：`guard=(2,2)`、`train=(4,6)`。外窗口尺寸 `(2(4+2)+1) × (2(6+2)+1) = 13 × 17 = 221`，内保护窗（含 CUT）`5 × 5 = 25`，所以训练单元数 `N_train = 221 - 25 = 196`。`Pfa=1e-4` 时：

```
α = 196 × ((1e-4)^(-1/196) - 1) = 9.4302
```

脚本在 128×64 的 range-Doppler map 上加两个目标（SNR 20 dB 与 15 dB）：

```text
== 2D CA-CFAR（range-Doppler map 128×64，guard=(2,2)，train=(4,6)）==
N_train=196 alpha=9.4302
targets=[(40, 20, 20.0), (95, 40, 15.0)]
detected_targets=[(40, 20), (95, 40)] noise_false_alarms=[(12, 38), (15, 26)]
2D homogeneous noise: maps=200 cells=1113600 FA=108 measured_Pfa=9.698e-05
2D edge valid   : inner FA=32 interior_Pfa=1.149e-04 border=blind
2D edge zero-pad: inner FA=32 interior_Pfa=1.149e-04
2D edge zero-pad: border FA=527 border_Pfa=4.017e-03
```

- 两个目标 cell 都被检出；同一张 map 的 `(12,38)`、`(15,26)` 是噪声虚警。200 张纯噪声图共 1,113,600 个有效 cell，实测 `Pfa=9.698e-5`，与目标 `1e-4` 吻合；但单张图出现 0–2 个虚警是正常统计现象，下游需要跟踪/聚类确认。
- 2D 训练窗的方差比 1D 小（196 个训练单元），因此在同质噪声下门限更稳定；代价是边缘盲区更大、对非均匀杂波更敏感。

### 边缘怎么处理

当窗口靠近地图边界时，训练窗会越界。几种做法：

1. **valid（只检测有完整窗口的内部）**：边界区域不检测（blind），统计特性最干净。脚本的 1D 输出：`valid` 只测 714,000 个 interior cell，实测 `Pfa=1.017e-3`；边界 54,000 cell 直接判盲。
2. **zero-pad（越界补 0，分母仍按 N_train）**：分母不变但实际训练 cell 变少，噪声均值被低估，边缘门限偏低。实测 1D 边界 `Pfa=1.193e-2`（比目标高约 12 倍），2D 边界 `Pfa=4.017e-3`（比 interior 高约 35 倍）。
3. **截断/反射（truncate/reflect）并按实际 cell 数重算 α**：可以用，但必须保证 `α` 与真实 `N_train` 匹配；否则仍会有 Pfa 偏差。
4. **wrap**：距离轴不是周期性的，不能把远距离的噪声当成近距离的邻居；Doppler 轴虽然来自 FFT，但 wrap 会把正负边界的多普勒混在一起，除非你有意利用循环特性。一般不推荐直接 wrap。

工程上常用「valid + 边缘掩码」或「按实际训练 cell 数动态算 α」，并接受一定宽度的边缘盲区；也可以在边缘单独使用低阶窗口并做 Pfa 验证。不要为了「看起来每个 cell 都有输出」而补零。

## 门限、SNR 与检测率

脚本用 CA-CFAR、`guard=2, train=16`、Swerling I 目标（回波功率服从指数分布，均值 `1+SNR`）做 1000 次/点仿真。实测检测率：

```text
== CA-CFAR 检测率 vs SNR 与 Pfa（Swerling I 目标，1000 次/点，guard=2, train=16）==
SNR(dB) Pfa=1e-02 Pfa=1e-03 Pfa=1e-04
    8.0      0.514      0.362      0.260
   10.0      0.661      0.532      0.410
   12.0      0.761      0.616      0.510
   15.0      0.869      0.789      0.720
   18.0      0.923      0.880      0.838
```

- 同一 SNR 下，Pfa 从 `1e-2` 降到 `1e-4`，15 dB 的 `Pd` 从 0.869 降到 0.720：降低虚警的代价是漏检增加，这就是检测折衷（ROC 曲线）。
- 同一 Pfa 下，SNR 越高 Pd 越高，但即使 18 dB、`Pfa=1e-3` 也只有 0.880；Swerling I 目标的功率起伏会让某些帧的回波掉到门限以下。
- CFAR 门限不是「理论最优」：用有限训练 cell 估计噪声会带来 CFAR 损失（CA 的 α>–ln(Pfa)）；OS 为了抗干扰还会再付出统计效率损失。系统预算要把这部分算进去，而不是直接用理想检测公式。
- 这里的 SNR 是线性功率比换算的 dB：`SNR_dB = 10 log10(P_signal/P_noise)`。不要在代码里把 dB 直接和线性门限比较，也不要拿「SNR 15 dB 一定检出」做验收标准。

## 底层机制：它是怎么运作的？

- **训练窗长度**：N 越大，`μ̂` 的相对标准差约 `1/√N`，Pfa 越稳定，但窗口占用更宽，遇到非均匀杂波的概率更高，边缘盲区也更大。1D 中 `train=16` 每侧、总 N=32 是常见起点；2D 中训练 cell 数 196 让门限更稳，但窗口跨 13×17 个 cell（距离×多普勒），对目标/杂波扩展更敏感。
- **保护单元宽度**：应覆盖目标主瓣/旁瓣扩散的宽度。Ch 04/05 的窗函数主瓣约 1–1.7 bin，旁瓣更宽；若目标跨多个距离/速度 bin（大 RCS、窗、LFM 泄漏、多普勒扩散），guard 太窄会把目标自身能量算进噪声。具体宽度要跟波形/窗/目标扩展联合测试。
- **实现结构**：1D CA/SO/GO 用累加和/前缀和做滑动窗口，复杂度近 `O(L)`；OS 需要排序或选择，可用直方图/部分排序硬件化。2D CA 用积分图（integral image）把矩形求和降到每 cell 4 次查表：128×64=8192 个 cell，若逐 cell 累加 196 个训练 cell 是约 1.6M 次操作；积分图只需 `O(R×D)`。脚本的 `cfar_2d_ca` 就是用积分图。
- **检测后处理**：2D CFAR 输出通常不是最终对象，而是二值图或点列表；需要做邻域合并、角度维检测（Ch 06）、聚类（Ch 08）。同一个目标可能在相邻距离/速度/角度 cell 上产生多个检测点，或一个强目标的旁瓣形成多个假点；这些要在检测/聚类层处理，而不是把 CFAR 门限无限调高。
- **实时位置**：CFAR 在 range-Doppler map 之后、角度估计/聚类之前；在雷达 SoC 上可放在 HWA/SPT（Ch 31）或 DSP，MCU 接收检测结果。帧周期 20–50 ms 内要完成 2D FFT、CFAR、角度、跟踪（Ch 15、Ch 20）。

## 对比与取舍

| 决策 | 选择 A | 选择 B | 如何取舍 |
|---|---|---|---|
| 噪声估计 | 全局均值/固定门限 | 局部训练窗 CFAR | 全局会被强目标/杂波主导；局部窗假设同质，需防污染 |
| 检测器 | CA（简单、低方差） | OS（抗干扰） | 目标稀疏/干扰少用 CA；多目标/干扰多用 OS，接受排序成本和 CFAR 损失 |
| GO vs SO | GO 控杂波边缘虚警 | SO 抗单侧干扰 | 看主要风险是边缘虚警还是邻近目标漏检；也可用 VI/OSGO 等自适应组合 |
| 边缘 | valid（盲区） | zero-pad/reflect | 安全优先用 valid + 掩码；补零会显著抬高边界虚警，必须避免 |
| 1D vs 2D | 1D 沿距离（每 Doppler bin） | 2D range-Doppler | 1D 简单、边缘窄、对多普勒非均匀更稳；2D 利用二维邻域，门限更稳但更重、对目标扩展更敏感 |
| Pfa 目标 | 1e-2（高 Pd、多虚警） | 1e-4（少虚警、高漏检） | 按下游跟踪容量、总线带宽、功能安全要求设预算；用实测 Pfa 校准 |

## 踩雷集锦

1. **用全局均值/固定门限**
   - 错误直觉：「整帧取个平均当噪声底，或者调一个固定门限，省事」。
   - 正确认识：强目标、杂波边缘、距离/多普勒非均匀都会把全局均值抬高或拉低；门限必须逐 cell 用局部训练窗估计，并且要验证不同距离/速度/角度区域的实际 Pfa。

2. **训练单元污染**
   - 错误直觉：「训练 cell 越多越好，其他目标/干扰不影响」。
   - 正确认识：CUT 的右训练窗混入 25 dB 干扰后，CA 的 `noise_est` 从约 1 抬到 10.79，门限 83.19 把 15 dB 目标（23.83）漏掉；OS/SO 因抗单侧污染而检出。必须用多目标、干扰、杂波边缘场景测，而不是只测单目标。

3. **边缘截断/补零直接算**
   - 错误直觉：「边缘补 0、分母不变，先输出再说」。
   - 正确认识：zero-pad 把边界训练窗的噪声低估，1D 边界实测 Pfa=1.193e-2（目标 1e-3），2D 边界 4.017e-3（interior 1.149e-4）。边缘要么标盲、要么按实际训练 cell 数重算 α/门限，并单独验证边界虚警。

4. **门限因子与 SNR 误算**
   - 错误直觉：「α 就是 Pfa」「dB 直接乘门限」「OS/GO/SO 可以用 CA 的 α」。
   - 正确认识：CA 的 `α = N(Pfa^(-1/N)-1)`，N=32、Pfa=1e-3 时为 7.710；换成 N、Pfa、检测器模式都要重算/重标定。SNR 要化成线性功率比；dB 只用于显示和比较。不要把 15 dB 当成「必检」。

5. **只追 Pfa 或只追 Pd**
   - 错误直觉：「Pfa 越低越好」或「检测率越高越好」。
   - 正确认识：同一 15 dB 下 Pfa 1e-2→1e-4 会把 Pd 从 0.869 压到 0.720；高虚警会建立假航迹、占满下游带宽，高漏检会丢目标。必须按系统预算同时看 Pfa、Pd、检测延迟/边缘盲区，并在实测数据上校准。

## 进阶：再往深一层

- **CFAR 变体**：VI-CFAR（根据左右/参考窗方差自适应选 CA/GO/SO）、OSGO-CFAR、adaptive CFAR、双参数 CFAR；思想都是「先判断训练窗是否同质/是否有干扰，再选估计器」。
- **杂波图与多帧积累**：静止杂波在距离-多普勒图上稳定存在，可用长期杂波图（clutter map）或跟踪反馈抑制；MTI/MTD 后再 CFAR；多帧积累提高弱目标 Pd，但会引入延迟和运动模糊。
- **2D CFAR 的替代方案**：先按 Doppler bin 做 1D range CFAR，再在角度维做检测/峰值；或用 RD map 的局部最大值 + 自适应门限。不同顺序对应不同非均匀假设，需要实测比较。
- **检测与跟踪联合**：低 SNR 下可做 track-before-detect（TBD），把多帧能量沿假设航迹积累再判决；代价是计算量和延迟，适合远距/弱目标（Ch 08、Ch 31）。
- **硬件/实时**：2D 积分图、直方图选择器、门限比较器可以在 HWA/SPT 流水线化；检测结果的数据量、DMA 对齐、与下一帧采集的 ping-pong 关系会影响是否满足帧周期（Ch 14、Ch 20、Ch 29、Ch 31）。

## 动手练习

1. 修改 `07_cfar.py` 的 `GUARD=2, TRAIN=16` 为 `(2, 8)`、`(4, 24)`，重新跑 Pfa 标定与实测，观察 α、Pfa 和边缘盲区如何变化；用公式手算 `Pfa=1e-4` 的 α 并与脚本对照。
2. 在多目标场景里把干扰从 bin 210 改到 bin 206（紧邻保护单元）或改成两个较弱干扰，比较 CA/OS/SO/GO 的检测结果；解释 OS 的 `k=24` 在几个干扰下会失效。
3. 实现 `edge='reflect'` 或「按实际训练 cell 数重算 α」的 1D/2D CFAR，测边界 Pfa，和 zero-pad/valid 对比；给出你建议的边缘策略。
4. 用 `part_pd_curve` 的框架把目标模型换成固定幅度（Swerling 0）或把 `Pfa=1e-5`，跑出新的 Pd 表；解释为什么不同起伏模型/更低 Pfa 会改变结论。
5. 在 2D map 上把目标扩散成 2×2 或 3×3 个 cell（模拟窗/多普勒展宽），观察 guard=(2,2) 与 guard=(1,1) 时目标功率是否泄漏进训练窗，调整 guard 并验证 Pfa 不漂移。

<details>
<summary>练习验收标准</summary>

- 每次改窗口/Pfa/模式，都要同时报告解析/标定 scale、实测 Pfa、目标 Pd（若含目标）和边缘盲区宽度。
- 多目标/边缘实验要给出「谁漏检、谁虚警、为什么」的因果解释，不只看总检测数。
- 边缘策略要在 1D 与 2D 上都用纯噪声测出边界 Pfa，且说明接受的盲区范围。

</details>

## 本章重点整理

- CFAR 用局部训练 cell 估计噪声，`T = α · μ̂`；CA 的 `α = N(Pfa^(-1/N)-1)`，`N` 是训练 cell 总数（不含 guard/CUT）。
- Guard cell 保护目标自身泄漏；训练 cell 必须与 CUT 同分布，否则 CA 会被污染；OS 在少量强干扰下更鲁棒，GO/SO 针对不同边缘/干扰场景。
- 1D/2D 都要选对窗口并处理边缘：valid 产生盲区，zero-pad 会显著抬高边界虚警，reflect/truncate 必须重算 α。
- Pfa、Pd、SNR、检测器模式相互耦合；15 dB、Pfa=1e-3 的 Swerling I 目标 Pd 约 0.789，不是必然检出。
- 2D CA-CFAR 用积分图降低计算量；检测结果要经过聚类/跟踪（Ch 08）才能变成稳定对象。
- 所有门限/Pfa 结论都要用纯噪声实测与目标注入验证，不能只靠公式或单张图。

## 自我检核

- [ ] 不看公式，能画出 1D CFAR 的 CUT/guard/training 布局，并解释 guard 为什么不能省。
- [ ] 能从 `Pfa = (1+α/N)^(-N)` 推导 α，并手算 N=32、Pfa=1e-4 的 α。
- [ ] 能解释 CA 在 bin 200 为什么漏检、OS/SO 为什么检出、GO 为什么也漏检。
- [ ] 能说出 valid、zero-pad、reflect、wrap 四种边缘处理各自的 Pfa 风险和适用条件。
- [ ] 给定 SNR 与 Pfa，能说出 Pd 是升是降，并解释 Swerling I 起伏带来的影响。
- [ ] 如果测试同事只测了单目标、均匀噪声，你会补哪三类测试来证明检测器可用？
- [ ] 能说明 CFAR 之后为什么还需要聚类与跟踪，而不是直接把每个检测点当目标。

## 延伸阅读

- **H. M. Finn, R. S. Johnson, "Adaptive detection mode with threshold control as a function of spatially sampled clutter-level estimates", *RCA Review*, 29(3), 1968**
  - 读什么：CA-CFAR 的原始模型、训练窗噪声估计与门限因子推导。
  - 能学到什么：为什么「局部均值 + 乘性门限」能在未知噪声均值下保持 Pfa，以及 N 与 Pfa 的关系。
  - 前提知识：指数分布/伽马分布、Ch 05 的 range-Doppler map。
- **H. Rohling, "Radar CFAR Thresholding in Clutter and Multiple Target Situations", *IEEE Transactions on Aerospace and Electronic Systems*, 1983**
  - 读什么：OS-CFAR 的提出、顺序统计量门限、多目标下的鲁棒性分析。
  - 能学到什么：OS 的 k 选择、CFAR 损失与抗干扰的折衷，对应本章的 CA vs OS 仿真。
  - 前提知识：顺序统计量与概率基础、CA-CFAR。
- **V. G. Hansen, J. H. Sawyers, "Detectability Loss Due to 'Greatest Of' Selection in a Cell-Averaging CFAR", *IEEE Transactions on Aerospace and Electronic Systems*, 1980**
  - 读什么：GO-CFAR 的动机、杂波边缘的虚警控制与检测率损失。
  - 能学到什么：为什么杂波边缘用 GO、以及它在单侧干扰下为什么表现差。
  - 前提知识：本章的 CA/GO/SO 对比。
- **G. V. Trunk, "Range Resolution of Targets Using Automatic Detectors", *IEEE Transactions on Aerospace and Electronic Systems*, 1978**
  - 读什么：SO-CFAR 与邻近多目标检测问题。
  - 能学到什么：SO 如何在单侧干扰下保留检测，以及其边缘虚警代价。
  - 前提知识：CA-CFAR 与多目标场景。
- **Merrill I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001**
  - 读什么：Detection of Signals in Noise 一章，重点看 Pfa/Pd、Swerling 起伏模型与检测门限。
  - 能学到什么：把本章的仿真结果放回雷达检测理论框架，理解检测率与 SNR、Pfa、起伏模型的关系。
  - 前提知识：概率统计基础与本章的指数分布噪声模型。

CFAR 把能量图变成检测点；下一章把这些点聚成簇、关联成带稳定 ID 和速度的航迹，并输出给 ADAS。

→ [Ch 08 点云、聚类与跟踪](./08-tracking-and-pointcloud.md)
