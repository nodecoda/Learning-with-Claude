# Final Project — 端到端雷达 ECU 仿真

> **目标**：把一辆车的毫米波雷达 ECU 从冷启动、校准加载、POST/BIST、FMCW 检测，到 CAN FD/ISO-TP/UDS 诊断、故障安全状态与 OTA A/B 回滚，串成一条可重复运行、可测试、能对照验收判据的端到端仿真。完成后你手上会有一套能解释每一帧日志、每一个 DTC、每一次 OTA 状态迁移的参考实现，而不是只会背概念的笔记。

> **环境**：Linux x86_64，`.scratch/radar-env/bin/python`（Python 3.14.4、NumPy 2.5.5、python-can 4.7.0、pytest 9.2.0）。本文所有运行输出都在本环境真跑得到；C 定点可执行、QEMU Cortex-M 固件、SocketCAN vcan、真实 HIL 未在本机主链路执行，统一标为 `guided`。

## 为什么把全课收在这一条链上

前面每一章都解决一个局部问题：Ch 03–07 给 FMCW 信号链，Ch 09 给校准与 NVM，Ch 21–23 给 CAN FD/ISO-TP/UDS，Ch 24 给 OTA，Ch 25/27/28 给 DTC、BIST 与安全状态，Ch 29–30 给定点与实时预算。量产现场遇到的故障却很少只落在一章里：一台雷达 ECU 在冷启动时没有校准，会先走 `SAFE_STATE` 并被诊断仪读出 `U0301`；RF BIST 失败会阻止 TX 并留下 `C1003`；OTA 包签名不对时，升级必须停在“不擦除、不写槽、旧版本照常启动”；跑起来以后温度超限要降级，通道增益掉要停 TX。

这个 Final Project 的立场很明确：**仿真不是把几个脚本顺序打印一遍，而是让模块之间的状态、证据和边界真的连起来**。验收看四类证据：可重复的场景运行、真实的 CAN/UDS 往返、可追踪的 DTC/OTA 状态、以及能在 pytest 里复现的断言。

## 系统边界与目标

### 一辆车的雷达 ECU 生命周期

```text
EOL 校准写入 A/B NVM
  |
  v
POWER_ON -> CAL_LOAD ----(缺失/两 bank 都坏)----> SAFE_STATE + U0301
              |
              v
           POST_BIST ----(ADC/RF BIST 失败)-----> SAFE_STATE + C1002/C1003
              |
              v
             RUN ----(OVERTEMP 去抖 3 帧)-------> DEGRADED + C1005
              |
              +----(CHANNEL_GAIN_DROP 去抖 3 帧)-> SAFE_STATE + C1006
              +----(FMCW 帧 -> Q15 回环 -> CFAR/角度)-> CAN FD 0x210 点云摘要
              +----(UDS tester: 0x22/0x19/0x27/0x31/0x14/0x3E)
              |
              v
          OTA A/B：验签 -> 写非活动槽 -> pending -> trial boot
              +--trial 成功------------------> active 切到 B，版本 1.1.0
              +--坏签名------------------------> 拒绝，A/1.0.0 仍可启动
              +--下载/试启动掉电 + 连续失败----> 回滚 A，B 槽清空
```

基线只模拟**一台雷达 ECU**：自己的校准 NVM、自己的 BIST、自己的故障管理、自己的 A/B 分区、自己的 CAN 诊断节点。它不会假装自己是整车网络：没有网关路由、没有多 ECU 仲裁、没有真实 MMIC SPI 时序、没有 HSM 与硬件安全岛。Linux/ADAS 域控侧的接入点放在架构边界和加分挑战里，主链路保持纯 Python、可重复、30 秒内跑完。

### 覆盖的核心概念（超过全课 70%）

按“核心机制是否由参考代码直接执行或明确建模”统计，下表 16 个主题里 11 个直接跑通，其余是明确接口或 `guided` 扩展，整体超过全课核心概念 70%：

| 领域 | 核心概念 | 本项目落点 | 来源章节/练习 | 验证方式 |
|---|---|---|---|---|
| FMCW 信号链 | chirp、range/Doppler/angle FFT、CFAR | `SignalChain.run_frame` 调 `PA.simulate_frame`/`PA.detect` | Ch 03–07 + Practice A | `normal` 4 帧 × 3 目标 |
| 点云/跟踪 | 检测列表、点云输出 | `FRAME` 日志 + CAN FD `0x210` 摘要帧 | Ch 08 | `detections=12`；完整跟踪列扩展 |
| 校准/NVM | A/B bank、CRC、温度补偿 | `CalibrationRecord/Store`、`CAL` 日志 | Ch 09 + Practice D | `missing_cal`；`normal` bank A v3 |
| 启动/BIST | 上电顺序、POST/BIST、喂狗 | `RadarEcu.start`、`PowerOnSelfTest` | Ch 11、27 | `fault_rf` 失败，正常 BIST PASS |
| 故障管理/DTC | 去抖、确认、DTC 状态字节 | `FaultManager`、`DTC` 日志、UDS `0x19` | Ch 25 | 过温/通道故障测试 |
| 功能安全 | SAFE_STATE、隔离保持 | `SAFE_STATE` 停 TX；清 DTC 不解隔离 | Ch 28 | `fault_rf`、清 DTC 隔离测试 |
| CAN FD | FD 帧、虚拟总线 | python-can `virtual`、`0x210` FD 帧 | Ch 21 | `can_tx` 与 CAN 日志 |
| ISO-TP | FF/CF/FC 多帧 | 20 B VIN 响应、`CanFdIsoTpTransport` | Ch 22 | `0x22 F1 90` 日志 |
| UDS | 会话/安全/读写 DID/DTC/例程 | `EcuUdsNode` 子类化 `UdsDiagnosticNode` | Ch 23 + Practice B | UDS 往返与断言 |
| OTA A/B | 验签、pending、trial、回滚 | `OtaManager`、三个 OTA 场景 | Ch 24 + Practice D | `ota_ok/bad_sig/powerloss` |
| 安全启动 | 防降级、坏签名拒绝 | HMAC 教学模型 + 版本单调性 | Ch 28 | 坏签名拒绝；量产 HSM 标 `guided` |
| 定点化 | Q15 量化、SQNR、检测一致性 | `q15_roundtrip` + Q15 detect 对照 | Ch 29 + Practice A C | SQNR≈91 dB、`q15_match=True` |
| 实时性/丢帧 | 帧预算、队列容量、丢帧策略 | `CH20.compute_stages`/`simulate` | Ch 15、20、30 | `PIPELINE drops=0`、长跑与过载测试 |
| 雷达 SoC 固件 | 分层、状态机、NVM/诊断边界 | 模块划分与状态机映射 | Ch 31–32 | 架构表与场景验收 |
| Linux/域控 | 诊断接入、日志、扩展点 | `--json`、工件目录、`--interface` 钩子 | Ch 19、26、33、34 | 扩展接口；vcan/DoIP 标 `guided` |
| 系统设计 | 故障叙事与取舍 | 场景矩阵、DTC/OTA 证据 | Ch 35 | 自我检核与总结报告 |

### 明确不做的部分

- **不做完整多目标跟踪/聚类**：`practice_a_radar.py` 输出检测点，`final_ecu_sim.py` 把每帧检测数和一个目标摘要送到 `0x210`。Ch 08 的卡尔曼跟踪与航迹管理留给扩展。
- **不做真实 MMIC 寄存器/SPI 时序**：RF 配置、ADC 采样与 SPI 错误恢复在 Ch 16、20 与 Practice C/QEMU 里；Final 基线用 `practice_d_ecu.py` 的 `PowerOnSelfTest` 和 `FaultConfig` 复现 BIST 行为。
- **不做量产安全启动/HSM**：OTA 验签复用练习 D 的 HMAC-SHA256 教学模型，量产必须换成 HSM/安全岛中的 ECDSA P-256 / Ed25519 与只读信任根。
- **不做完整 DoIP/SOME-IP/DDS 栈**：只保留 Linux/域控消费 JSON 摘要、CAN 日志和 vcan 的接口；协议栈接入列在加分挑战。

## 架构与模块划分

### 顶层数据流

```text
                 +--------------------------------------+
                 | Tester / ADAS DC / pytest / CLI      |
                 | UdsClient / final_test.py / --json   |
                 +------------------+-------------------+
                                    | can.Message
                                    | python-can virtual / socketcan
                                    v
                 +--------------------------------------+
                 | virtual CAN bus                      |
                 | 0x7E0/0x7E8 UDS, 0x210 data frame    |
                 +--------+--------------------+--------+
                          |                    |
              +-----------v---------+   +------v----------------+
              | EcuUdsNode          |   | CAN FD 0x210          |
              | (practice_b 适配)   |   | state/frame/dets/...  |
              | 0x10/0x27/0x22/0x19 |   +-----------------------+
              | 0x14/0x31/0x3E      |
              +-----------+---------+
                          | RuntimeContext(ecu, ota, vin)
              +-----------+--------------------+
              |                            |
              v                            v
     +----------------------+     +----------------------+
     | RadarEcu             |     | OtaManager           |
     | (practice_d_ecu)     |     | (practice_d_ecu)     |
     | CalibrationStore A/B |     | slot_A / slot_B      |
     | PowerOnSelfTest      |     | pending / attempts   |
     | FaultManager / DTC   |     | trial / rollback     |
     +----------+-----------+     +----------------------+
                | RUN / DEGRADED
                v
     +---------------------------------------------+
     | SignalChain                                 |
     | practice_a_radar: simulate_frame + detect   |
     | q15_roundtrip (Ch 29)                       |
     | 20_pipeline_timing: stage budget + simulate |
     +---------------------------------------------+
```

### 模块职责

| 文件/模块 | 公开入口 | 在本项目中的职责 |
|---|---|---|
| `code/final_ecu_sim.py` | `RadarEcuSim`、`EcuUdsNode`、`SignalChain`、`execute_scenario`、`run_scenario`、`main` | 集成层、场景编排、结构化日志/摘要/JSON、UDS 适配、验收判据 |
| `code/practice_a_radar.py` | `simulate_frame`、`detect`、`scenario_targets`、`export_fixed_input` | FMCW 帧生成与 range/Doppler/angle/CFAR 检测（Ch 03–07） |
| `code/practice_d_ecu.py` | `CalibrationRecord/Store`、`PowerOnSelfTest`、`FaultManager`、`RadarEcu`、`OtaManager`、`make_package` | 校准 A/B NVM、POST/BIST、DTC/安全状态、OTA A/B/回滚 |
| `code/practice_b_uds_node.py` | `UdsDiagnosticNode`、`CanFdIsoTpTransport`、`UdsClient`、`toy_key` | ISO-TP 与 UDS 服务端/客户端、会话与安全访问 |
| `code/20_pipeline_timing.py` | `compute_stages`、`simulate` | HWA/CPU 阶段耗时、帧预算、排队丢帧模型 |
| `code/final_test.py` | 10 个 pytest 用例 | 端到端验收、长跑、故障注入、CLI/JSON 可重复性 |

集成层不复制信号链公式、不复制 OTA 持久化逻辑、不复制 ISO-TP 状态机。它做三件事：**适配**（把 UDS 请求映射到真实 ECU 状态）、**编排**（按场景驱动状态迁移）、**取证**（日志、摘要、pytest 断言）。

### 与各章/练习的映射

| 章节/练习 | 用到的机制 | 在 `final_ecu_sim.py` 的落点 |
|---|---|---|
| Ch 03–07 + Practice A | chirp、range/Doppler/angle、CFAR 门限 | `SignalChain.run_frame` -> `PA.simulate_frame` / `PA.detect` |
| Ch 08 | 点云与航迹 | `FRAME` 检测列表、`0x210` FD 摘要帧；完整跟踪为扩展 |
| Ch 09 + Practice D | 校准记录、温度补偿、A/B bank | `CAL` 日志、`CalibrationStore`、`phase_comp` |
| Ch 11 | 启动顺序与链接 | 上电状态机 `POWER_ON->CAL_LOAD->POST_BIST->RUN`；MCU 启动代码在 Practice C/QEMU guided |
| Ch 12–14 | MMIO/DMA/cache | 不假装寄存器级仿真；接口与 QEMU 加分项衔接 |
| Ch 15、20、30 | 实时预算、队列、WCET | `PIPELINE`、`pipeline_stats`、`CH20.compute_stages`/`simulate` |
| Ch 21 | CAN FD | `0x210` CAN FD 帧、`python-can virtual` |
| Ch 22 | ISO-TP 多帧 | 20 B VIN 读响应（FF/CF/FC）、`CanFdIsoTpTransport` |
| Ch 23 + Practice B | UDS 会话/安全/DID/DTC/例程 | `EcuUdsNode`：`0x10/0x27/0x22/0x19/0x14/0x31/0x3E` |
| Ch 24 + Practice D | OTA A/B、pending、trial、回滚 | `ota_ok`、`ota_bad_sig`、`ota_powerloss` |
| Ch 25 | DTC 去抖、状态字节、清除 | `FaultManager`、`DTC` 日志、`0x19`/`0x14` |
| Ch 27 | POST/BIST、看门狗喂狗 | `PowerOnSelfTest`、`BIST` 日志 |
| Ch 28 | 安全状态、防降级、安全启动 | `SAFE_STATE`、版本单调、HMAC 教学验签 |
| Ch 29 | Q15 定点与 SQNR | `q15_roundtrip`、首帧 Q15 检测对照 |
| Ch 31–32 | 雷达 SoC 固件分层 | 模块边界与状态机映射；真实固件在 QEMU guided |
| Ch 33–34 | ADAS 域控/Linux 集成 | `--json`、工件目录、CAN/接口钩子；vcan/DoIP/DDS guided |
| Ch 35 | 系统设计与项目叙事 | 场景矩阵、故障证据、验收报告 |

## 任务规格

### CLI 与场景

从仓库根目录进入代码目录后运行：

```bash
cd embedded/mmwave_radar/code
PY=/data/Learning-with-Claude/.scratch/radar-env/bin/python
$PY final_ecu_sim.py --scenario all
$PY final_ecu_sim.py --scenario normal --frames 8 --seed 7
$PY final_ecu_sim.py --scenario normal --frames 6 --overtemp-at 1
$PY final_ecu_sim.py --scenario normal --frames 6 --channel-fault-at 2
$PY final_ecu_sim.py --scenario all --json
$PY -m pytest -q final_test.py
```

六个必做场景与期望结果：

| 场景 | 注入条件 | 期望状态 | 期望检测 | DTC | 活动分区 | 版本 | OTA 结果 |
|---|---|---|---|---|---|---|---|
| `normal` | 无故障；校准 A/B 正常 | `RUN` | 4 帧 × 3 = 12 | 无 | A | 1.0.0 | `none` |
| `fault_rf` | `FaultConfig(rf_pll_unlock=True)`，POST 阶段 RF BIST 失败 | `SAFE_STATE` | 0 | `C1003` | A | 1.0.0 | `none` |
| `ota_ok` | 1.1.0 包、签名正确、trial boot 健康 | `RUN` | 4 帧 × 3 = 12 | 无 | B | 1.1.0 | `confirmed` |
| `ota_bad_sig` | 1.1.0 包用 attacker key 签名 | `RUN` | 4 帧 × 3 = 12 | 无 | A | 1.0.0 | `rejected` |
| `ota_powerloss` | 下载中掉电 + trial boot 掉电 + 3 次试启动失败 | `RUN` | 4 帧 × 3 = 12 | 无 | A | 1.0.0 | `rollback` |
| `missing_cal` | 不写入任何校准 bank | `SAFE_STATE` | 0 | `U0301` | A | 1.0.0 | `none` |

### 输入参数

| 参数 | 默认 | 含义 |
|---|---|---|
| `--scenario` | `all` | `normal`、`fault_rf`、`ota_ok`、`ota_bad_sig`、`ota_powerloss`、`missing_cal` 或 `all` |
| `--frames` | `4` | 每场景运行的 FMCW 帧数；OTA 场景在重启后运行 |
| `--seed` | `7` | 噪声与信号链随机种子；第 i 帧用 `seed + i` |
| `--temp` | `25.0` | 环境温度（摄氏度），用于校准相位补偿 |
| `--workdir` | 临时目录 | 仿真工件父目录；每次运行在其下创建新子目录，避免复用脏状态 |
| `--keep` | 关闭 | 保留本次工件目录；默认用 `TemporaryDirectory` 自动清理 |
| `--interface` | `virtual` | `virtual`（已验证）或 `socketcan`（vcan 加分项，标 `guided`） |
| `--channel` | 随机 UUID | virtual 可省略；socketcan 必填，例如 `vcan0` |
| `--overtemp-at` | 无 | 从第 N 帧起注入 `OVERTEMP`，仅单场景使用 |
| `--channel-fault-at` | 无 | 从第 N 帧起注入 `CHANNEL_GAIN_DROP`，仅单场景使用 |
| `--json` | 关闭 | 只输出 JSON 摘要数组，不打印场景日志 |

### 输出：结构化日志与摘要表

每条日志固定为 `[tick ms] STAGE message`，`STAGE` 取值：`BOOT`、`ECU`、`CAL`、`BIST`、`STATE`、`DTC`、`UDS`、`OTA`、`RESET`、`CAN`、`FRAME`、`PIPELINE`。日志里的 tick 是仿真时间：启动为 0 ms，之后每帧加 50 ms，与 Ch 20 的 20 fps 帧周期一致。

摘要表字段固定：`scenario / state / frames / drops / dets / dtcs / active / version / ota / uds_version / result`。`result=PASS` 表示 `ScenarioResult.checks` 全为真：

1. `state`、`frames`、`detections`、`dtcs`、`active`、`version`、`ota` 与上表一致；
2. `frames_dropped == 0`；
3. `uds_version` 等于活动版本映射出的 12 字节 DID；
4. 校准存在性与场景一致（仅 `missing_cal` 无校准）；
5. BIST 通过性与场景一致（`fault_rf`、`missing_cal` 为失败，其余通过）。

### UDS 服务、DID 与 DTC 编码

所有 UDS 请求经 `0x7E0` 发出、`0x7E8` 返回，走练习 B 的 `CanFdIsoTpTransport`（FD 帧，经典 SF/FF/CF/FC 分段）。`EcuUdsNode` 继承练习 B 的会话/安全访问状态机，只覆写与 ECU 真实状态相关的服务：

| 服务 | 请求示例 | 响应/语义 |
|---|---|---|
| 诊断会话控制 `0x10` | `10 03` | `50 03`，进入扩展会话 |
| 安全访问 `0x27` | `27 01` -> `67 01 <seed>`；`27 02 <key>` -> `67 02` | `key = toy_key(seed)`；失败 NRC `0x35`，锁定 `0x36/0x37` |
| 读 DID `0x22` | `22 F1 90` | VIN 17 B；20 B 响应触发 ISO-TP FF+CF+FC |
| 读 DID `0x22` | `22 F1 95` | 12 B 版本：`RDR-01.00.00`（1.0.0）或 `RDR-01.01.00`（1.1.0） |
| 读 DID `0x22` | `22 01 00` | 雷达配置 4 B；不可用时末字节为 `00` |
| 读 DTC `0x19` | `19 02 08` / `19 01 08` | 按状态掩码返回 DTC+状态 / DTC 数量 |
| 清除 DTC `0x14` | `14 FF FF FF` | 需扩展会话且已解锁，响应 `54`；不解除物理故障隔离 |
| 例程控制 `0x31` | `31 01 02 01` | BIST 结果：`71 01 02 01 00` 通过，`... 01` 失败 |
| TesterPresent `0x3E` | `3E 00` | `7E 00` |

DTC 采用 3 字节编码 + 1 字节状态：

| DTC | 3 字节编码 | 故障名 | 触发点 |
|---|---|---|---|
| `U0301` | `D0 03 01` | `CAL_INVALID` | 两个校准 bank 都缺失/损坏 |
| `C1002` | `C1 00 02` | `ADC_BIST` | ADC BIST 失败 |
| `C1003` | `C1 00 03` | `RF_BIST` | RF BIST（PLL 未锁）失败 |
| `C1004` | `C1 00 04` | `RF_PLL_UNLOCK` | 运行期 PLL 解锁 |
| `C1005` | `C1 00 05` | `OVERTEMP` | 温度超限，非关键故障 |
| `C1006` | `C1 00 06` | `CHANNEL_GAIN_DROP` | 通道增益异常，关键故障 |

状态字节沿用练习 D：`TF=0x01`、`TFTOC=0x02`、`PDTC=0x04`、`CDTC=0x08`、`TNCSLC=0x10`、`TFSLC=0x20`、`TNCTOC=0x40`、`WIR=0x80`。启动期硬失败 `raise_fault` 会一次置位确认位，例如 `C1003` 的 `0xAF = TF|TFTOC|PDTC|CDTC|TFSLC|WIR`，因此 `19 02 08`（mask=CDTC）能读出 `C1 00 03 AF`。

### 信号链、定点与实时性

- **目标与参数**：沿用 `practice_a_radar.py` 的 demo 三目标（8 m/+7 m/s/-12°、14 m/-5 m/s/+20°、22 m/+4 m/s/+4°），77 GHz、B=1 GHz、Tc=40 us、Fs=10 MHz、256 range × 64 chirp、4 RX、PFA=1e-5。
- **Q15 定点回环**：每帧做 `q = clip(round(x * 32767), -32768, 32767) / 32767`，计算 SQNR；首帧额外在 Q15 重建帧上跑一次 `detect`，要求检测数与距离/速度在 0.2 m / 0.2 m/s 内一致。实测 SQNR≈91.03 dB、`q15_match=True`。
- **实时预算**：`CH20.compute_stages()` 给出 range/Doppler/CFAR/angle/tracking 共 974.8 us；采集 3200 us；帧周期 50000 us；截止余量 45825.2 us。
- **丢帧模型**：`CH20.simulate(period_ms=50, service_ms=proc_ms, n, cap=2, policy="drop_oldest")`。正常 20 fps 下 4 帧和 48 帧长跑均 `drops=0`；单测把服务时间放大 100 倍，验证 `drops>0` 且 `done + drops == n`。
- **运行期故障注入**：`FaultManager.start_operation_cycle()` 后逐帧 `sample`；`OVERTEMP` 去抖 3 帧后进入 `DEGRADED` 并继续输出（带降级标志）；`CHANNEL_GAIN_DROP` 去抖 3 帧后进入 `SAFE_STATE` 并停止发帧；循环结束 `finish_cycle()` 确认 DTC。

### OTA A/B 与断电回滚规格

```text
IDLE --(签名错/版本不升/包过大)--> IDLE（不擦除、不写槽，旧 active 仍启动）
  |
  +--(验签通过、版本 > active、size <= 4096)--> 写 slot_<target>.tmp
                                                      | 掉电：旧 active 可启动，tmp 忽略
                                                      v
                                                 STAGED -> pending(meta)
                                                      | 掉电：pending + attempts 持久化
                                                      v
                                                  TRIAL BOOT
                                                    +--healthy--> CONFIRMED(active=新槽)
                                                    +--crash---> attempts++ 持久化
                                                    +--attempts>=3 / CRC/hash 不匹配
                                                         --> ROLLBACK(active=旧槽, 新槽清空)
```

- **包格式**：4 B 长度 + `version\0` + image + 32 B HMAC-SHA256；`OTA_MAX_IMAGE=4096`，分块 32 B；版本必须严格大于 active，防降级。
- **三个场景的验收证据**：`ota_ok` 最终 `active=B(1.1.0)`、`pending=None`、UDS `F195` 返回 `RDR-01.01.00`；`ota_bad_sig` 最终 `active=A(1.0.0)`、`B=empty`、无 `slot_B.bin`；`ota_powerloss` 覆盖下载中掉电（旧槽可启动、tmp 残留）与 trial boot 掉电（attempts=1 持久化），连续失败后回滚 `active=A(1.0.0)`、`B=empty`、无残留 `slot_B.bin/tmp`。
- **安全边界**：HMAC 只用于教学演示“先验签、再擦写、再提交”的顺序；量产应把签名验证放进 HSM/安全岛，使用非对称签名与只读信任根。

## 期望输出示例（真实运行）

以下输出来自本机实际执行：

```bash
cd embedded/mmwave_radar/code
/data/Learning-with-Claude/.scratch/radar-env/bin/python final_ecu_sim.py --scenario all
```

```text
===== SCENARIO normal =====
[00000 ms] BOOT     scenario=normal channel=radar_final_4325509f8a interface=virtual workdir=/tmp/radar_final_normal_ra17m_us
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=RUN POST_BIST->RUN | wdt_feeds=3; radar available
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=PASS wdt_feeds=3 passed=True
[00000 ms] STATE    state=RUN radar_available=True safety=NORMAL
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF
[00000 ms] UDS      req=22 F1 90 -> resp=62 F1 90 4C 53 56 41 4D 34 31 38 37 43 32 31 38 34 33 32 31
[00000 ms] UDS      req=10 03 -> resp=50 03
[00000 ms] UDS      req=27 01 -> resp=67 01 A6 C4 03 01
[00000 ms] UDS      req=27 02 93 89 B5 7D -> resp=67 02
[00000 ms] UDS      req=14 FF FF FF -> resp=54
[00000 ms] UDS      req=31 01 02 01 -> resp=71 01 02 01 00
[00000 ms] UDS      req=3E 00 -> resp=7E 00
[00050 ms] CAN      id=0x210 fd len=8 data=00 00 03 1F 03 B6 02 74
[00050 ms] FRAME    idx=0 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00100 ms] CAN      id=0x210 fd len=8 data=00 01 03 1F 03 B6 02 74
[00100 ms] FRAME    idx=1 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00150 ms] CAN      id=0x210 fd len=8 data=00 02 03 1F 03 B6 02 74
[00150 ms] FRAME    idx=2 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.04dB
[00200 ms] CAN      id=0x210 fd len=8 data=00 03 03 1F 03 B6 02 74
[00200 ms] FRAME    idx=3 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00200 ms] DTC      cycle_end safety=NORMAL state=RUN dtcs=[]
[00200 ms] PIPELINE frames=4 drops=0 avg_lat_ms=4.17 max_lat_ms=4.17 proc_us=974.8 slack_us=45825.2
[00200 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00200 ms] UDS      req=19 02 08 -> resp=59 02 FF

===== SCENARIO fault_rf =====
[00000 ms] BOOT     scenario=fault_rf channel=radar_final_8e271828c3 interface=virtual workdir=/tmp/radar_final_fault_rf_5jq6qp5d
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=SAFE_STATE POST_BIST->SAFE_STATE | BIST failed at rf; RF TX disabled
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=FAIL wdt_feeds=3 passed=False
[00000 ms] STATE    state=SAFE_STATE radar_available=False safety=SAFE_STATE
[00000 ms] DTC      after_boot dtcs=['C1003'] safety=SAFE_STATE
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF C1 00 03 AF
[00000 ms] UDS      req=10 03 -> resp=50 03
[00000 ms] UDS      req=31 01 02 01 -> resp=71 01 02 01 01
[00000 ms] FRAME    skipped n=4 state=SAFE_STATE radar_available=False
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF C1 00 03 AF

===== SCENARIO ota_ok =====
[00000 ms] BOOT     scenario=ota_ok channel=radar_final_7823a5faf8 interface=virtual workdir=/tmp/radar_final_ota_ok_o2qs99lb
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=RUN POST_BIST->RUN | wdt_feeds=3; radar available
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=PASS wdt_feeds=3 passed=True
[00000 ms] STATE    state=RUN radar_available=True safety=NORMAL
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF
[00000 ms] OTA      requestDownload version=1.1.0 package=81B target=inactive
[00000 ms] OTA      download target=B size=39 crc32=0xA8D97B7D sha256=9edc7aee3b99534b...
[00000 ms] OTA      trace: verify signature ok
[00000 ms] OTA      trace: 0x34 requestDownload size=39 max_chunk=32
[00000 ms] OTA      trace: 0x31 eraseRoutine slot=B
[00000 ms] OTA      trace: 0x36 transferData chunk1(32B)
[00000 ms] OTA      trace: 0x36 transferData chunk2(7B)
[00000 ms] OTA      trace: 0x31 checkMemory crc32=0xA8D97B7D
[00000 ms] OTA      trace: commit pending slot=B version=1.1.0
[00000 ms] OTA      trial boot -> {'result': 'confirmed', 'active': 'B', 'version': '1.1.0'}
[00000 ms] RESET    power cycle ECU; OTA metadata reloaded from disk
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=RUN POST_BIST->RUN | wdt_feeds=3; radar available
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=PASS wdt_feeds=3 passed=True
[00000 ms] STATE    state=RUN radar_available=True safety=NORMAL
[00050 ms] CAN      id=0x210 fd len=8 data=00 00 03 1F 03 B6 02 74
[00050 ms] FRAME    idx=0 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00100 ms] CAN      id=0x210 fd len=8 data=00 01 03 1F 03 B6 02 74
[00100 ms] FRAME    idx=1 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00150 ms] CAN      id=0x210 fd len=8 data=00 02 03 1F 03 B6 02 74
[00150 ms] FRAME    idx=2 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.04dB
[00200 ms] CAN      id=0x210 fd len=8 data=00 03 03 1F 03 B6 02 74
[00200 ms] FRAME    idx=3 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00200 ms] DTC      cycle_end safety=NORMAL state=RUN dtcs=[]
[00200 ms] PIPELINE frames=4 drops=0 avg_lat_ms=4.17 max_lat_ms=4.17 proc_us=974.8 slack_us=45825.2
[00200 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 31 2E 30 30
[00200 ms] UDS      req=19 02 08 -> resp=59 02 FF

===== SCENARIO ota_bad_sig =====
[00000 ms] BOOT     scenario=ota_bad_sig channel=radar_final_99c83e7f74 interface=virtual workdir=/tmp/radar_final_ota_bad_sig_5djq41io
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=RUN POST_BIST->RUN | wdt_feeds=3; radar available
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=PASS wdt_feeds=3 passed=True
[00000 ms] STATE    state=RUN radar_available=True safety=NORMAL
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF
[00000 ms] OTA      requestDownload version=1.1.0 signed by untrusted key
[00000 ms] OTA      download rejected: signature verification failed
[00000 ms] OTA      trace: verify signature: FAILED (no erase, no write)
[00000 ms] OTA      old slot boot -> {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
[00000 ms] RESET    power cycle ECU; OTA metadata reloaded from disk
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=RUN POST_BIST->RUN | wdt_feeds=3; radar available
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=PASS wdt_feeds=3 passed=True
[00000 ms] STATE    state=RUN radar_available=True safety=NORMAL
[00050 ms] CAN      id=0x210 fd len=8 data=00 00 03 1F 03 B6 02 74
[00050 ms] FRAME    idx=0 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00100 ms] CAN      id=0x210 fd len=8 data=00 01 03 1F 03 B6 02 74
[00100 ms] FRAME    idx=1 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00150 ms] CAN      id=0x210 fd len=8 data=00 02 03 1F 03 B6 02 74
[00150 ms] FRAME    idx=2 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.04dB
[00200 ms] CAN      id=0x210 fd len=8 data=00 03 03 1F 03 B6 02 74
[00200 ms] FRAME    idx=3 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00200 ms] DTC      cycle_end safety=NORMAL state=RUN dtcs=[]
[00200 ms] PIPELINE frames=4 drops=0 avg_lat_ms=4.17 max_lat_ms=4.17 proc_us=974.8 slack_us=45825.2
[00200 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00200 ms] UDS      req=19 02 08 -> resp=59 02 FF

===== SCENARIO ota_powerloss =====
[00000 ms] BOOT     scenario=ota_powerloss channel=radar_final_10060fe747 interface=virtual workdir=/tmp/radar_final_ota_powerloss_eyqlv3ob
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=RUN POST_BIST->RUN | wdt_feeds=3; radar available
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=PASS wdt_feeds=3 passed=True
[00000 ms] STATE    state=RUN radar_available=True safety=NORMAL
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF
[00000 ms] OTA      phase1: power loss during download
[00000 ms] OTA      power loss stage=mid_download slot_B.bin=False slot_B.tmp=True
[00000 ms] OTA      recovered after download power loss -> {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
[00000 ms] OTA      phase2: clean download then power loss during trial boot
[00000 ms] OTA      power loss stage=during_trial_boot
[00000 ms] OTA      after reset pending={'slot': 'B', 'version': '1.1.0'} attempts=1/3
[00000 ms] OTA      trial boot failed -> {'result': 'trial_failed', 'slot': 'B', 'version': '1.1.0', 'attempt': 2, 'max': 3}
[00000 ms] OTA      trial boot failed -> {'result': 'trial_failed', 'slot': 'B', 'version': '1.1.0', 'attempt': 3, 'max': 3}
[00000 ms] OTA      trial boot failed -> {'result': 'rollback', 'active': 'A', 'reason': 'trial attempts exhausted (3/3)'}
[00000 ms] OTA      old slot boot after rollback -> {'result': 'boot_active', 'active': 'A', 'version': '1.0.0'}
[00000 ms] RESET    power cycle ECU; OTA metadata reloaded from disk
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=CAL_LOAD cal v3 loaded from bank A; temp_ref=25C
[00000 ms] ECU      t=0 state=POST_BIST CAL_LOAD->POST_BIST | POST/BIST start; temp=25C phase_comp=+0.00deg
[00000 ms] ECU      t=0 state=RUN POST_BIST->RUN | wdt_feeds=3; radar available
[00000 ms] CAL      bank=A v3 temp_ref=25C phase_comp=+0.00deg
[00000 ms] BIST     memory=PASS registers=PASS adc=PASS rf=PASS wdt_feeds=3 passed=True
[00000 ms] STATE    state=RUN radar_available=True safety=NORMAL
[00050 ms] CAN      id=0x210 fd len=8 data=00 00 03 1F 03 B6 02 74
[00050 ms] FRAME    idx=0 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00100 ms] CAN      id=0x210 fd len=8 data=00 01 03 1F 03 B6 02 74
[00100 ms] FRAME    idx=1 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00150 ms] CAN      id=0x210 fd len=8 data=00 02 03 1F 03 B6 02 74
[00150 ms] FRAME    idx=2 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.04dB
[00200 ms] CAN      id=0x210 fd len=8 data=00 03 03 1F 03 B6 02 74
[00200 ms] FRAME    idx=3 state=RUN dets=3 [7.99m +6.94m/s -12.0deg; 14.02m -5.05m/s +20.0deg; 22.01m +3.94m/s +4.0deg] q15_sqnr=91.03dB
[00200 ms] DTC      cycle_end safety=NORMAL state=RUN dtcs=[]
[00200 ms] PIPELINE frames=4 drops=0 avg_lat_ms=4.17 max_lat_ms=4.17 proc_us=974.8 slack_us=45825.2
[00200 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00200 ms] UDS      req=19 02 08 -> resp=59 02 FF

===== SCENARIO missing_cal =====
[00000 ms] BOOT     scenario=missing_cal channel=radar_final_66e0b1b2d9 interface=virtual workdir=/tmp/radar_final_missing_cal_q5l5x3di
[00000 ms] ECU      t=0 state=CAL_LOAD POWER_ON->CAL_LOAD | read calibration A/B banks
[00000 ms] ECU      t=0 state=SAFE_STATE CAL_LOAD->SAFE_STATE | calibration invalid: no valid calibration (A=missing, B=missing)
[00000 ms] CAL      no valid calibration loaded (A=missing, B=missing)
[00000 ms] BIST     skipped (calibration load failed)
[00000 ms] STATE    state=SAFE_STATE radar_available=False safety=SAFE_STATE
[00000 ms] DTC      after_boot dtcs=['U0301'] safety=SAFE_STATE
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF D0 03 01 AF
[00000 ms] UDS      req=10 03 -> resp=50 03
[00000 ms] UDS      req=31 01 02 01 -> resp=71 01 02 01 01
[00000 ms] FRAME    skipped n=4 state=SAFE_STATE radar_available=False
[00000 ms] UDS      req=22 F1 95 -> resp=62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30
[00000 ms] UDS      req=19 02 08 -> resp=59 02 FF D0 03 01 AF

==================== FINAL SUMMARY ====================
scenario      state      frames drops  dets dtcs    active version ota        uds_version  result
-------------------------------------------------------------------------------------------------
normal        RUN             4     0    12 -       A      1.0.0   none       RDR-01.00.00 PASS
fault_rf      SAFE_STATE      0     0     0 C1003   A      1.0.0   none       RDR-01.00.00 PASS
ota_ok        RUN             4     0    12 -       B      1.1.0   confirmed  RDR-01.01.00 PASS
ota_bad_sig   RUN             4     0    12 -       A      1.0.0   rejected   RDR-01.00.00 PASS
ota_powerloss RUN             4     0    12 -       A      1.0.0   rollback   RDR-01.00.00 PASS
missing_cal   SAFE_STATE      0     0     0 U0301   A      1.0.0   none       RDR-01.00.00 PASS
```

补充说明：每个场景使用随机 virtual CAN channel 与独立临时目录，所以 `channel=` 与 `workdir=` 每次会变化；其余固定参数下的检测结果、DTC、OTA 状态与摘要表一致，可直接重复运行核对。

## 五步实现建议

### Step 1：搭好模块加载与启动骨架

先实现 `_load` 按路径加载 `practice_a_radar.py`、`practice_d_ecu.py`、`practice_b_uds_node.py`、`20_pipeline_timing.py`。注意 Python 3.14 的 `dataclass` 会通过 `sys.modules[cls.__module__]` 找模块，加载器必须在 `exec_module` 前把模块注册进 `sys.modules`。创建 `RadarEcuSim`：建独立临时目录、写 `factory_calibration()`、调用 `RadarEcu.start()`，打印 `ECU/CAL/BIST/STATE` 日志。

验收：运行 `--scenario normal` 能看到 `POWER_ON->CAL_LOAD->POST_BIST->RUN`、`BIST ... passed=True`、`state=RUN radar_available=True`。

### Step 2：接入 FMCW 信号链、Q15 与实时统计

实现 `SignalChain`：调 `PA.simulate_frame(targets, seed=seed+i)` 与 `PA.detect(frame)`；首帧做 Q15 回环与检测一致性检查；用 `CH20.compute_stages()` 算预算，用 `CH20.simulate` 算丢帧。每帧打印 `FRAME`（检测列表 + SQNR）和 `PIPELINE`（frames/drops/latency/slack）。

验收：`--scenario normal` 出现 4 条 `FRAME`，每条 3 个检测，SQNR≈91 dB；`PIPELINE frames=4 drops=0 ... slack_us=45825.2`。

### Step 3：把 UDS 诊断节点接到真实 ECU 状态

在 `EcuUdsNode` 里继承 `PB.UdsDiagnosticNode`，用 `RuntimeContext` 持有 `ecu`/`ota`/`vin`。覆写 `_svc_read_did`（`F190`、`F195`、`0100`）、`_svc_read_dtc`（把 `FaultManager` 的 `DtcEntry` 映射成 3 字节 DTC + 状态字节）、`_svc_clear_dtc`、`_svc_routine`（`0201` 返回真实 BIST 结果）。在每个场景启动 UDS 服务端，用 `UdsClient` 发 `22 F1 95`、`19 02 08`、`22 F1 90`、`10 03`、`27 01/02`、`31 01 02 01`、`3E 00`。

验收：`normal` 日志出现 `62 F1 95 52 44 52 2D 30 31 2E 30 30 2E 30 30`（`RDR-01.00.00`）与 20 B VIN 多帧响应；`fault_rf` 的 `19 02 08` 返回 `59 02 FF C1 00 03 AF`。

### Step 4：补齐故障注入与三个 OTA 流程

在 `run_frames` 里加入 `OVERTEMP`/`CHANNEL_GAIN_DROP` 的逐帧采样与 `finish_cycle()`，在 `SAFE_STATE` 时停止发帧。OTA 部分按三个函数实现：`ota_ok`（下载 -> trial 健康 -> confirmed -> 重启 ECU）、`ota_bad_sig`（attacker key -> 拒绝 -> 旧槽启动）、`ota_powerloss`（`mid_download` 掉电 -> 重开 `OtaManager` -> 正常下载 -> `during_trial_boot` 掉电 -> 重开 -> 3 次失败 -> rollback -> 旧槽启动）。每次模拟断电都重新构造 `OtaManager` 从磁盘重读元数据。

验收：`ota_ok` 摘要 `active=B/1.1.0/confirmed`；`ota_bad_sig` 为 `A/1.0.0/rejected`；`ota_powerloss` 为 `A/1.0.0/rollback`；过温/通道故障分别为 `DEGRADED/C1005`、`SAFE_STATE/C1006`。

### Step 5：把判据写进测试，固化摘要与可重复性

把场景期望抽成 `expected_outcome`，生成 `checks` 与 `passed`；实现摘要表和 `--json`；清理 UDS/总线/临时目录；每个场景用独立随机 channel。编写 `final_test.py` 覆盖：正常检测、UDS 版本/DTC/清 DTC 隔离、RF BIST 故障、缺失校准、OTA 成功、坏签名、断电回滚、48 帧长跑与过载丢帧统计、运行期过温/通道故障、CLI all/JSON 与重复 channel。

验收：`pytest -q final_test.py` 10 项通过；`final_ecu_sim.py --scenario all` 六个场景全部 `PASS`，总耗时远低于 30 秒。

## 关键参考实现说明

<details>
<summary>点开：关键实现决策、片段与踩坑（先自己写，再对照）</summary>

参考实现：`code/final_ecu_sim.py`（约 1091 行）与 `code/final_test.py`（约 195 行）。完整代码在仓库里，下面只解释决定结构的关键点，避免把文件贴成第二份正文。

### 1. 为什么用 `RuntimeContext` 间接持有 ECU/OTA

OTA 试启动成功或回滚后，ECU 要“重启”：`RadarEcu` 和 `OtaManager` 都需要重新构造，从磁盘重读校准与 OTA 元数据；但 UDS 服务端线程和客户端总线不需要跟着重建。`RuntimeContext` 是一个可变引用盒，UDS 适配层每次请求都读 `self.ctx.ecu` / `self.ctx.ota`，所以 `_reboot_after_ota()` 只需替换 `ctx` 里的对象。

```python
@dataclass
class RuntimeContext:
    ecu: Any = None
    ota: Any = None
    vin: bytes = VIN
    temp_c: float = DEFAULT_TEMP_C
```

这样做的代价是 `ctx.ecu` 可能为 `None`（尚未 boot），适配层需要显式处理；好处是避免在 UDS 线程里持有过期 ECU 引用。

### 2. UDS 适配层：覆写 4 个方法，而不是复制服务端

`EcuUdsNode` 继承 `PB.UdsDiagnosticNode`，复用 ISO-TP 拆包、会话、安全访问、CanFd 帧发送。只覆写真正依赖 ECU 状态的服务：`_svc_read_did` 动态读 `F195` 版本与 `0100` 可用性；`_svc_read_dtc` 把 `FaultManager` 的 DTC 映射成 3 字节；`_svc_clear_dtc` 调 `RadarEcu.clear_dtcs()`；`_svc_routine` 的 `0201` 返回 `bist_report.passed`。

```python
def _svc_read_dtc(self, req: bytes) -> list[bytes]:
    if len(req) != 3:
        return [PB.neg(0x19, 0x13)]
    sub, mask = req[1], req[2]
    entries = self.ctx.ecu.read_dtcs(mask=mask) if mask else []
    if sub == 0x02:
        resp = bytearray([0x59, 0x02, 0xFF])
        for entry in entries:
            resp.extend(encode_dtc(entry.code))
            resp.append(entry.status & 0xFF)
        return [bytes(resp)]
    if sub == 0x01:
        return [bytes([0x59, 0x01, 0xFF, 0x01]) + struct.pack(">H", len(entries))]
    return [PB.neg(0x19, 0x12)]
```

注意 `0x19 02 08` 的 mask 是 `CDTC`（确认位），所以启动期 `raise_fault` 和运行期 `finish_cycle` 必须把确认位真正置上；只置 `TF` 或 `PDTC` 时诊断仪会“看不见故障”。

### 3. 帧循环与故障循环的接缝

`RadarEcu.start()` 成功时已经调用 `faults.start_operation_cycle()`。`run_frames` 每帧先采样故障，再判断安全状态，最后才做信号链与发帧；循环结束统一 `finish_cycle()` 确认 DTC，并把 `DEGRADED`/`SAFE_STATE` 同步回 `RadarEcu.state` 与 `radar_available`。`SAFE_STATE` 时直接 `break`，保证关键故障后不再输出点云。

```python
if self.ecu.faults.safety == "SAFE_STATE":
    self.ecu.radar_available = False
    self.ecu.state = PD.EcuState.SAFE_STATE
    self.log("STATE", f"frame={i} critical fault -> SAFE_STATE; TX disabled")
    break
```

`FaultManager.clear_dtcs()` 有意不清 `fault_active`/`debounce`，所以诊断仪清完 DTC 后如果物理故障仍在，`safety` 仍是 `SAFE_STATE`。测试里专门验证了这一点。

### 4. OTA 断电回滚：重开 `OtaManager` 就是“断电再上电”

`OtaManager` 的持久化在 `ota_meta.json` 和 `slot_*.bin`；测试里用 `crash_stage` 在指定阶段抛 `PowerLoss`。模拟断电恢复不需要特殊 API：重新构造 `OtaManager(self.dir)`，它会从磁盘重读元数据，再 `boot()` 就能看到 pending、attempts 或回滚结果。

```python
try:
    self.ota.boot(healthy=True, crash_stage="during_trial_boot")
except PD.PowerLoss as exc:
    self.log("OTA", f"power loss stage={exc.stage}")
self._reload_ota()                     # 重新构造 = 断电重启
self.log("OTA", f"attempts={self.ota.meta['boot_attempts']}/3")
result = self.ota.boot(healthy=False)  # attempts 2
result = self.ota.boot(healthy=False)  # attempts 3
result = self.ota.boot(healthy=True)   # 达到上限 -> rollback
```

### 5. 实时与丢帧：复用 Ch 20 的离散事件模型

`pipeline_stats` 直接调 `CH20.simulate`，服务时间来自 `CH20.compute_stages()` 的 974.8 us。正常 20 fps（period=50 ms）远低于预算；把 `overload_factor` 调到 100，`simulate` 会按 `cap=2`、`drop_oldest` 统计丢帧，测试断言 `done + drops == n`。这比手写一个“永远不会丢帧”的假统计更能说明问题。

### 6. 几个容易踩的坑

- **Python 3.14 加载 dataclass 报错**：`importlib` 加载后必须把模块放进 `sys.modules` 再 `exec_module`，否则 `dataclasses` 取 `sys.modules[cls.__module__]` 得到 `None`。
- **`0x31` 在默认会话会 NRC `0x7F`**：先发 `10 03` 进扩展会话，再发例程控制。
- **清 DTC 不解隔离**：`0x14` 只清状态位；物理故障的 `fault_active` 保留，安全状态不能“靠清故障码解除”。
- **DTC 掩码**：读已确认故障用 `19 02 08`；`19 02 10` 看历史/未确认位会得到不同结果。
- **临时目录与 channel**：每次运行独立临时目录与随机 virtual channel，避免上一条 OTA/校准状态或 CAN 队列污染下一次测试。

</details>

## 验收测试

`code/final_test.py` 共 10 个用例，全部可重复运行（`tmp_path`/临时目录、随机 channel）：

| 用例 | 验证目标 |
|---|---|
| `test_normal_end_to_end_detections_and_uds` | 正常启动到 RUN、4 帧 12 检测、Q15 一致性、UDS 版本/VIN/例程、BIST、预算余量 |
| `test_uds_query_version_dtc_and_clear_isolation` | `0x22 F195` 精确响应、`0x19` 读 DTC/计数、`0x27` 解锁、`0x14` 清 DTC 后安全隔离保持 |
| `test_fault_rf_enters_safe_state_with_dtc` | RF BIST 失败 -> SAFE_STATE、0 检测、`C1003`、UDS 可读 |
| `test_missing_cal_rejects_boot` | 无校准 -> SAFE_STATE、`U0301`、不进入 BIST |
| `test_ota_ok_switches_active_partition_and_version` | 1.1.0 确认、active B、UDS 版本 `RDR-01.01.00`、重启后仍可出点 |
| `test_ota_bad_signature_rejected_old_version_available` | 坏签名拒绝、无 slot B 痕迹、旧 A/1.0.0 启动并出点 |
| `test_ota_powerloss_rolls_back_and_old_slot_boots` | 下载掉电与 trial 掉电、3 次失败回滚、无残留槽、旧版本出点 |
| `test_long_run_no_crash_and_drop_statistics` | 48 帧长跑 0 丢帧；100 倍过载模型正确统计丢帧 |
| `test_runtime_overtemp_degrades_and_channel_fault_safes` | 过温去抖 -> DEGRADED/`C1005`；通道故障 -> SAFE_STATE/`C1006` |
| `test_cli_all_json_and_repeatable_channels` | CLI `all --json` 六场景全通过、字段正确、重复运行 channel 不同 |

在代码目录实际运行：

```bash
cd embedded/mmwave_radar/code
/data/Learning-with-Claude/.scratch/radar-env/bin/pytest -q final_test.py
```

真实输出：

```text
..........                                                               [100%]
10 passed in 2.11s
```

注意：`fault_rf`/`missing_cal` 场景里 `0x19 02 08` 能读出 DTC，证明 ECU 在 `SAFE_STATE` 下诊断通道仍然可用；这也是量产车要求“故障后还能被诊断仪读到现场”的基本能力。

## 加分挑战（guided）

以下扩展能把你从“跑通仿真”推到“接近台架/量产接口”，但都没有在本机主链路里执行验证，统一标 `guided`。做的时候给每项写出自己的验收标准和真实输出。

1. **接入 C 定点可执行**：用 `gcc` 编译 `practice_a_fixed.c`，用 `practice_a_radar.py --export` 导出 Q15 int16 帧，对比 C 与 Python `SignalChain` 的检测结果、距离/速度误差和运行耗时。验收：同一帧检测数一致、距离误差小于一个 range bin、给出 C vs Python 的 μs/帧对比。`guided`（本机 Final 主链路只验证 Python Q15 回环；C 可执行路径未跑）。
2. **QEMU Cortex-M 固件联调**：把 Practice C 的 `11_startup.c`、`13_irq_sim.c`、`14_dma_pingpong.c` 与 `27_bist.py` 的 BIST 思路搬到 `arm-none-eabi-gcc` + `qemu-system-arm`（如 `lm3s6965evb`/`mps2-an385`），用 UART 输出启动/BIST 日志，再通过主机桥接或串口转发接入 UDS。验收：QEMU 中能看到启动 -> BIST -> RUN（或 SAFE_STATE）的日志，主机侧能收到并解析。`guided`。
3. **SocketCAN vcan 实跑**：在 Linux 上 `modprobe vcan`、`ip link add dev vcan0 type vcan`、`ip link set up vcan0`，用 `--interface socketcan --channel vcan0` 运行并同时 `candump vcan0` 观察 `0x7E0/0x7E8/0x210`。参考实现已留出 `interface` 分支与 FD 开关，但本环境未加载 vcan，未验证。验收：`candump` 能看到 UDS 多帧与 `0x210` FD 帧，`final_test` 的 virtual 用例不依赖 root 仍全过。`guided`。
4. **录制与回放**：增加 `--record FILE` 把 `0x7E0/0x7E8/0x210` 连同相对时间戳写成 JSONL 或 candump 文本；增加 `--replay FILE` 按时间戳回放并比较最终摘要。验收：同一录制文件回放两次得到相同状态/DTC/版本/检测数；回放不访问真实 ECU 对象也能驱动 UDS 适配层。`guided`。
5. **HIL 抽象**：把 `can.Bus`、时钟、NVM 目录抽成 `CanBackend`/`Clock`/`NvmBackend` 协议，virtual 作为默认实现，再接硬件 CAN、真实 flash/文件系统与故障注入 GPIO。验收：同一套场景与 pytest 在 virtual 与 HIL 后端上只换配置不换场景代码；HIL 下记录实际 CAN 负载与掉电复位次数。`guided`。
6. **Linux/域控侧集成**：让域控进程消费 `--json` 摘要或 0x210 日志，映射到 SOME-IP/DDS/ROS 话题；把诊断入口扩成 DoIP（`0x13400`）或加一个 OTA 编排器。验收：域控端能按版本号决定是否接受升级、把 DTC 转为告警、对丢失的帧序列报错。`guided`。

## 自我检核

- [ ] 能不看代码画出从 `POWER_ON` 到 `SAFE_STATE`/`DEGRADED`/`RUN` 的状态机，并解释每次迁移的触发条件
- [ ] 能说出 `fault_rf` 为什么是 `C1003` 而不是 `C1004`，以及 `19 02 08` 为什么能读出来
- [ ] 能解释 `0x14` 清 DTC 后为什么 `safety` 仍是 `SAFE_STATE`
- [ ] 能解释 OTA `pending`、`attempts`、`rollback` 在磁盘上分别落在哪些字段，以及掉电后为什么旧槽还能启动
- [ ] 能算出 20 fps 下的帧预算余量，并说明什么条件下 `CH20.simulate` 会丢帧
- [ ] 能解释 Q15 SQNR≈91 dB 的含义，以及为什么首帧要做检测一致性对照
- [ ] 能指出 Final 没有做什么（完整跟踪、真实 MMIC 寄存器、量产 HSM、完整 DoIP），并说明对应的扩展入口
- [ ] 能独立跑通 `--scenario all` 与 `pytest -q final_test.py`，并根据日志定位一个故意注入的故障

## 延伸阅读

- [Ch 03–07 FMCW 信号链](./03-fmcw-principles.md) 与 [练习 A](./practice-a-fmcw-signal-chain.md)：先把 range/Doppler/angle/CFAR 的公式与 Python/C 定点对照读透，再回到本项目的 `SignalChain`。
- [Ch 09 雷达校准](./09-radar-calibration.md) 与 [练习 D](./practice-d-calibration-bist-ota.md)：校准 A/B、温度补偿、BIST、DTC 去抖与 OTA 回滚的完整背景。
- [Ch 21–24 CAN FD、ISO-TP、UDS、OTA](./21-can-and-canfd.md)：`0x7E0/0x7E8`、多帧流控、会话/安全访问与 A/B 分区的规范细节。
- [Ch 25 诊断与故障管理](./25-diagnostics-and-fault-management.md)：DTC 状态字节、去抖、冻结帧与安全状态联动。
- [Ch 27 BIST](./27-bist-and-self-test.md) 与 [Ch 28 功能安全与信息安全](./28-functional-safety-and-security.md)：POST/BIST、看门狗、ASIL/FTTI 与安全启动的边界。
- [Ch 29 定点优化](./29-fixed-point-optimization.md) 与 [Ch 30 实时性能](./30-real-time-performance-tuning.md)：Q15、SQNR、HWCET、HWA 预算与丢帧取舍。
- [Ch 31–32 雷达 SoC 架构与固件工程](./31-radar-soc-architecture.md)：把本项目的模块划分映射到 TI/NXP/Infineon 平台的 MCAL/BSW/HWA 边界。
- [Ch 33–34 ADAS 域控与 Linux SoC 接入](./33-adas-domain-controller-architecture.md)：域控侧如何消费雷达结果、做时间同步与 OTA 编排。
- **ISO 14229-1（UDS）**、**ISO 15765-2（ISO-TP）**、**ISO 11898-1（CAN/CAN FD）**、**ISO 26262（功能安全）**：协议与安全要求的最终仲裁来源；本项目是教学级仿真，量产实现以这些规范与 OEM 需求为准。

→ 回到 [课程 README](./README.md)
