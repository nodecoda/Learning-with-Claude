# Ch 24 — RF、天线与共存：链路预算、VSWR 与 2.4GHz 干扰

> **目标**：会用自由空间损耗/链路预算估算 BLE 距离；能解释天线增益、灵敏度、回波损耗/VSWR；能说清 BLE 与 Wi-Fi/微波炉在 2.4GHz 的共存问题和 PCB 设计约束。

> **环境**：`.scratch/radar-env/bin/python`；脚本 [`code/24_rf_link.py`](./code/24_rf_link.py) 已实测。理想模型只用于建立数量级直觉；真实距离/匹配/共存必须用 VNA、频谱仪、空口测试或暗室验证（`guided`）。

## 为什么需要这个？

蓝牙产品最常见现场问题：

- 同样固件，有的机器 10m 断连，有的 30m 稳定 → 天线/匹配/结构/干扰差异；
- 手机放口袋/手握耳机，链路突然掉 → 人体吸收与天线失谐；
- Wi-Fi 一开，BLE 断连/音频卡顿 → 2.4GHz 同频/邻频干扰与共存调度；
- 金属外壳/电池靠近天线，距离暴跌 → PCB 净空与地平面问题；
- 传导指标好、整机 OTA 差 → 天线效率/方向图/壳体影响。

软件不能只写“连接参数”，还要能和 RF/硬件一起判断问题边界。

## 底层机制

### 1. 自由空间损耗与链路预算

```text
FSPL(dB) = 20log10(d) + 20log10(f) + 32.44   // d 用 km，f 用 MHz
Prx(dBm) = Ptx + Gtx + Grx − L_extra − FSPL
Margin = Prx − Sensitivity
```

脚本用 0dBm 发射、0dBi 天线、6dB 额外损耗（线缆/匹配/遮挡近似）、-95dBm 灵敏度：1m 余量约 +48.8dB，10m 约 +28.8dB，30m 约 +19.3dB，100m 约 +8.8dB；理论无遮挡极限约 276m。这个数字不可当产品距离：真实天线效率、人体、墙体、干扰、晶体偏差和板级噪声都会吃掉余量。

### 2. 回波损耗与 VSWR

天线/匹配网络的失配用反射系数 Γ 表示：

```text
Return Loss = −20log10(|Γ|)
VSWR = (1+|Γ|)/(1−|Γ|)
```

|Γ|=0.1 → RL 20dB、VSWR 1.22；0.2 → 14dB、1.50；0.33 → 9.6dB、1.99；0.5 → 6dB、3.0。匹配差会把发射功率反射回功放，也降低接收效率。蓝牙 2.4GHz PCB 天线常用匹配网络调谐，但软件工程师至少要能看测试报告里的 S11/VSWR 与方向图。

### 3. 2.4GHz 共存

Wi-Fi 20MHz 信道 ch1 约 2401–2423MHz、ch6 2426–2448MHz、ch11 2451–2473MHz；BLE 广播 ch37=2402MHz 与 ch1 重叠，ch38=2426MHz 与 ch6 重叠，ch39=2480MHz 不在 Wi-Fi 1/6/11 主信道内。经典 BLE 数据信道会自适应跳频（AFH/信道映射），但 Wi-Fi 占空比高、BLE 连接间隔短、音频重传多时仍会碰撞。

共存手段：Wi-Fi/BT PTA（Packet Traffic Arbitration）仲裁、优先音频/连接事件、合理连接参数、信道地图、天线隔离与滤波、结构净空；系统级还要看手机/路由器/微波炉场景。

## 脚本实测

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/24_rf_link.py
```

```text
link budget 0dBm TX, 0dBi antennas, 6dB extra loss, -95dBm sensitivity:
  d=  1m fspl= 40.2dB rx= -46.2dBm margin=+48.8dB
  d= 10m fspl= 60.2dB rx= -66.2dBm margin=+28.8dB
  d= 30m fspl= 69.7dB rx= -75.7dBm margin=+19.3dB
  d=100m fspl= 80.2dB rx= -86.2dBm margin=+8.8dB
range at -95dBm limit ~ 276 m (free-space, 无遮挡)
reflection |Γ|=0.10 -> return_loss=20.0dB VSWR=1.22:1
reflection |Γ|=0.20 -> return_loss=14.0dB VSWR=1.50:1
reflection |Γ|=0.33 -> return_loss= 9.6dB VSWR=1.99:1
reflection |Γ|=0.50 -> return_loss= 6.0dB VSWR=3.00:1
Wi-Fi 20MHz channels: ch1 2401-2423, ch6 2426-2448, ch11 2451-2473 MHz
BLE adv ch37=2402MHz overlaps Wi-Fi channels=['1']
BLE adv ch38=2426MHz overlaps Wi-Fi channels=['6']
BLE adv ch39=2480MHz overlaps Wi-Fi channels=[]
coexistence: 2.4GHz 与 Wi-Fi/微波炉共享频段；BLE 跳频 + 信道映射 + Wi-Fi/BT 仲裁/PTA；PCB 天线净空与地平面同样关键
```

## 天线与 PCB 要点

- 2.4GHz 波长约 12.5cm，PCB 天线尺寸与净空相关；天线下方/附近不要铺地或放金属；
- 电池、金属壳、屏幕、摄像头、人体都会改变天线阻抗和方向图；
- 匹配网络（串联/并联电感电容）要按实际板子调，不是抄参考设计就结束；
- 晶振/时钟/高速数字线远离开关电源与 RF；射频走线短、50Ω 控制、参考地连续；
- 软件可提供测试模式：定频发射、连续调制、接收 RSSI/PER、信道选择、功率控制。

## 踩雷集锦

1. **把理论 276m 当产品距离**：0dBi/6dB 损耗只是模型，实际壳体/人体/干扰会大幅缩水。
2. **只看传导功率不看匹配**：功放输出前面反射大，效率和 EVM 都变差。
3. **连接间隔越短越稳**：占空比/功耗/共存都变差，还可能和 Wi-Fi 抢得更凶。
4. **天线附近放电池/金属**：结构评审没参与，OTA 指标直接崩。
5. **忽略晶振频偏**：BLE 载波频偏+接收灵敏度余量不足，误包率上升。

## 动手练习

1. 把额外损耗从 6dB 改成 20dB，重算 10m/30m 余量与理论极限距离。
2. 若天线 |Γ|=0.33，算回波损耗与 VSWR，说明发射功率损失大约多少。
3. 画一个 BLE+Wi-Fi 共存场景，列出 3 个软件可调的连接参数和 2 个硬件措施。

## 本章重点整理

- 链路预算 = 发射功率 + 增益 − 损耗 − FSPL，和接收灵敏度比较得到余量。
- 理想模型用于估算；真实距离受天线效率、人体、结构、干扰和频偏影响。
- 回波损耗/VSWR 反映匹配质量，天线净空和地平面是板级设计关键。
- 2.4GHz 共存靠跳频、信道地图、PTA、连接参数与物理隔离共同解决。

## 自我检核

- [ ] 能写链路预算公式并算余量
- [ ] 能解释 |Γ|、回波损耗、VSWR 的关系
- [ ] 能说出 BLE 广播信道与 Wi-Fi 信道的重叠关系
- [ ] 能列出 5 个影响整机射频距离的物理因素

## 延伸阅读

- **[Bluetooth Core Specification — RF/PHY](https://www.bluetooth.com/specifications/specs/core-specification/)** — Bluetooth SIG
  - **读哪里**：2.4GHz 频段、信道、发射功率/接收灵敏度、调制。
- **[FCC RF Exposure / Equipment Authorization](https://www.fcc.gov/general/equipment-authorization)** — FCC
  - **读哪里**：认证测试与合规概念；按销售市场确认具体法规。
- **[Antenna Theory / Smith Chart Basics](https://www.antenna-theory.com/)** — Antenna Theory
  - **读哪里**：阻抗匹配、VSWR、天线方向图与效率。

→ [Ch 25 电源、电池与热设计](./25-power-battery-thermal.md)
