# Final Project — 端到端蓝牙音频设备仿真

## 目标

把 BLE 控制面、LC3/ADPCM 音频管线、TWS 漂移补偿、低电降级、麦克风故障、双 Bank OTA（CRC+HMAC+断电回滚）和场景测试集成为一台可演示的蓝牙音频设备仿真；用 8 个场景和 pytest 证明系统行为。

## 背景与动机

这是全课的收束项目，对应 JD 的“独立完成蓝牙/音频产品开发、系统联调、问题定位”：

- BLE 广播/连接/MTU/PHY/连接间隔参数要体现在设备配置；
- 音频不是抽象开关，而是实际 16kHz/20ms、丢包/抖动、PLC 和 TWS 漂移；
- 低电/麦克风故障/RF 故障要区分“降级保连接”和“安全关机”；
- OTA 要能确认、校验失败回滚、trial 期间断电回滚；
- 所有场景必须可重复运行，作为回归基线。

## 任务规格

1. **设备** `BtAudioDevice`：
   - 配置默认 MTU=247、PHY=2M、interval=15ms、LC3/96kbps/10ms；
   - `boot` POST memory/flash/rf/mic，失败进入 `SAFE_STATE` 并记录 C1001/C2001/C3001；
   - `connect(phone)`、`configure_audio(codec, bitrate, frame_ms)`、`start_audio()`、`stream_audio(frames, loss)`；
   - `low_battery(pct)`：≤10% 停音频、退回 CONNECTED、保 BLE；
   - `mic_fault()`：停音频、退回 CONNECTED、保 BLE、记录 C2001；
   - `rf_fault()`：音视频关、断连接、进入 SAFE_STATE、记录 C1001。
2. **音频管线**：复用 Practice C 的 `run_pipeline`，输出 fade SNR、underrun；`stream_audio` 同时跑 300,000 帧 TWS 20ppm 漂移（带补偿）。
3. **OTA** `OtaManager`：
   - `download` 写闲置槽位，记录 CRC32 与 HMAC-SHA256 截断签名；
   - `trial_boot(valid, power_loss)`：校验失败回滚；trial 断电保持原 active；成功才切槽位/版本；
   - `ota_update` 进入 DFU、关音频、下载并 trial；返回 `confirmed` / `rollback_verify` / `rollback_powerloss`。
4. **场景**：`normal`、`rf_fail`、`mic_fail`、`low_batt`、`ota_ok`、`ota_bad`、`ota_powerloss`、`tws_drift`；
5. **测试**：8 个场景全部 PASS；正常音频指标、OTA 校验/回滚、trial 断电、麦克风降级、TWS 补偿、非法操作、确定性。

## 如果你卡住了

- 先跑 Practice C：Final 的 `stream_audio` 直接调用 `run_pipeline`，`normal` 的 `fade_snr`/`underruns` 来自那里；理解指标再集成。
- 先跑 Practice D：设备状态、DTC 和 OTA 的基本思路相同；Final 多了音频指标、HMAC 签名和 TWS 补偿。
- 区分三种 OTA 失败：
  - `rollback_verify`：镜像 CRC/签名不匹配，trial 前/中验证失败；
  - `rollback_powerloss`：trial 期间断电，下次启动必须保持旧槽位；
  - `confirmed`：校验通过并成功 trial，切到闲置槽位。
- `mic_fault` 是“音频故障降级”，BLE 仍保持连接（`connected_to="Phone"`）；`rf_fault` 是“无线故障安全态”，连接清空。
- TWS 模型：`TwsStream(ppm=20)` 不补偿会产生 underrun；补偿会记录 `corrections`，但 underrun 归零；这是简化模型，真实实现还要重采样/交叉淡化。

## 完整参考解答

代码：[`code/final_bt_device.py`](./code/final_bt_device.py)，测试：[`code/final_test.py`](./code/final_test.py)。

运行：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/final_bt_device.py --scenario all
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/bluetooth_audio/code/final_test.py
```

实测输出：

```text
SCENARIO normal         PASS {'state': 'STREAMING', 'snr': 9.9, 'underruns': 2, 'tws_corr': 2}
SCENARIO rf_fail        PASS {'state': 'SAFE_STATE', 'dtc': 'C1001'}
SCENARIO mic_fail       PASS {'state': 'CONNECTED', 'audio': False, 'ble': 'Phone'}
SCENARIO low_batt       PASS {'state': 'CONNECTED', 'audio': False, 'battery': 8}
SCENARIO ota_ok         PASS {'result': 'confirmed', 'slot': 'B', 'version': '1.2.0'}
SCENARIO ota_bad        PASS {'result': 'rollback_verify', 'slot': 'A', 'version': '1.0.0'}
SCENARIO ota_powerloss  PASS {'result': 'rollback_powerloss', 'slot': 'A', 'version': '1.0.0'}
SCENARIO tws_drift      PASS {'no_comp_underruns': 1, 'comp_corrections': 2}
FINAL SUMMARY scenarios=8 pass=True
```

测试结果：`8 passed`（Final）。

关键点：

- 正常场景输出 `snr=9.9`、`underruns=2`、`tws_corr=2`；这是 Practice C 丢包 `{5,17}` 与 TWS 20ppm 补偿的联合结果；
- `mic_fail` 与 `low_batt` 都是“保连接、停音频”，区别是原因和 DTC；
- `rf_fail` 直接 SAFE_STATE，说明 RF/无线故障不能只降级音频；
- OTA 三场景分别证明确认、校验失败回滚、断电回滚；active slot 与 version 均保持旧值；
- `tws_drift` 证明补偿前后 underrun 差异。

## 验收标准

- [ ] 8 个场景全部 PASS，`FINAL SUMMARY scenarios=8 pass=True`；
- [ ] 正常音频 SNR/underrun/TWS 补偿指标与 Practice C 一致；
- [ ] 麦克风故障保 BLE、RF 故障进 SAFE_STATE，两条路径可区分；
- [ ] OTA 三场景分别确认、校验失败回滚、断电回滚；
- [ ] `pytest` 8 项全过，含非法调用和确定性检查。

## 常见错误与排查

| 现象 | 可能原因 | 排查 |
|---|---|---|
| normal SNR 变差/underrun 增 | 改了 Practice C 或 loss 集合 | 对照 `run_pipeline` 默认值与测试断言 |
| mic_fail 后连接断了 | 把麦克风故障当 RF 故障 | 音频故障降级保 BLE；RF 故障才断连接 |
| OTA 坏包仍切换 | 只检查 CRC 没检查签名/回滚顺序 | 先 verify 再 trial，失败保持 active |
| trial 断电后版本变了 | 先写 active 后试启动 | 试启动成功后再提交槽位/版本 |
| tws_drift 没差异 | 补偿开关/ppm 参数没传给模型 | 检查 `TwsStream(ppm=20, compensate=...)` |

## 交付清单（面试可讲）

1. 架构图：BLE 控制、音频管线、TWS 同步、OTA、DTC/日志；
2. 运行命令 + 8 场景输出；
3. 指标：SNR/underrun/延迟/码率/TWS 补偿次数；
4. 2 个 debug story：OTA 回滚、麦克风降级；
5. 边界声明：这是纯仿真；厂商 SDK/真实 RF/声学/功耗需要 `guided` 实测。

## 扩展挑战

1. 把 Final 的 `OtaManager.verify` 改成真实 ECDSA/Ed25519 验签（用 Python cryptography 库）；
2. 增加多点连接/来电抢占/ANC 状态，合并 Ch 30 的 TWS 模型；
3. 把 `run_audio` 的 LC3 码率与连接参数（MTU/PHY/interval）联动，输出功耗/延迟/吞吐三角报告。

## 自我检核

- [ ] 能画出 Final 的模块与数据流
- [ ] 能解释 8 个场景各自验证的约束
- [ ] 能区分校验失败与断电回滚
- [ ] 能说明仿真结果与真实产品验证的边界

→ 返回 [README](./README.md)
