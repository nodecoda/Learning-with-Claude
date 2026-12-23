# 练习 D — BLE+音频产品集成仿真：校准、BIST、低电与 OTA

## 目标

把 BLE 连接、音频配置/流、低电降级、POST/故障诊断（DTC）和双 Bank OTA 组合成一台设备；用 6 个场景和单元测试验证状态迁移、故障安全与回滚。

## 背景与动机

单章练习容易“协议会、音频会，但合起来不会”。真实产品故障往往是组合的：RF 自检失败时不能广播；codec 故障要进入安全态；低电时先停音频保连接；OTA 校验失败/断电要回滚；恢复必须等故障源清除。这个练习先在没有音频 DSP 的层面把“设备生命周期”锁住，Final 再加入真实音频指标。

## 任务规格

1. `Device` 状态：`BOOT → ADVERTISING → CONNECTED → CONFIGURED → STREAMING`，支持 `stop_audio`、`disconnect`、`low_battery`、`recover`；
2. `boot()` POST 检查 memory/flash/rf/codec：失败记录 DTC（RF=C1001、codec=C2001、flash=C3001）并进入 `SAFE_STATE`；
3. `connect` 只允许在 ADVERTISING；`configure` 只允许在 CONNECTED；`start_audio` 只允许在 CONFIGURED，且电量 ≤10% 拒绝；
4. `stream(frames, loss)` 输出正常/丢帧 PLC fade 事件，返回帧数与 gaps；
5. `stage_ota` 计算 CRC32；`ota_commit(valid_crc)` 成功切到另一 Bank，失败记录 C4001 并保持原 Bank；
6. 场景：`normal`、`rf_fault`、`audio_fault`、`low_battery`、`ota_ok`、`ota_bad`；
7. pytest：所有场景 PASS、事件 trace、非法迁移、故障恢复条件、OTA 回滚、确定性。

## 如果你卡住了

- 先画状态迁移图：正常路径和异常路径分开画；`SAFE_STATE` 不是“重启”，必须保留 DTC 并等待 `rf_ok/codec_ok/flash_ok` 全为真才能 `recover`；
- `low_battery(8)` 应把 `audio` 关掉并把状态从 `STREAMING` 退回 `CONNECTED`，但不要断开连接；
- OTA 用 `zlib.crc32(image)` 做完整校验模拟；真实产品还需要签名（Final 会加 HMAC）；
- 失败回滚要保证 `active_slot/version` 不变，且记录 DTC；成功才切换到闲置槽位；
- 不要用异常控制正常流程；非法调用用 `RuntimeError`，测试会明确断言。

## 完整参考解答

代码：[`code/practice_d_device.py`](./code/practice_d_device.py)，测试：[`code/practice_d_test.py`](./code/practice_d_test.py)。

运行：

```bash
.scratch/radar-env/bin/python embedded/bluetooth_audio/code/practice_d_device.py
PYTHONDONTWRITEBYTECODE=1 .scratch/radar-env/bin/python -m pytest -q \
  embedded/bluetooth_audio/code/practice_d_test.py
```

实测输出：

```text
SCENARIO normal       PASS {'state': 'ADVERTISING', 'version': '1.0.0', 'gaps': 1}
SCENARIO rf_fault     PASS {'state': 'SAFE_STATE', 'dtc': 'C1001'}
SCENARIO audio_fault  PASS {'state': 'SAFE_STATE', 'dtc': 'C2001'}
SCENARIO low_battery  PASS {'state': 'CONNECTED', 'audio': False, 'battery': 8}
SCENARIO ota_ok       PASS {'slot': 'B', 'version': '1.1.0'}
SCENARIO ota_bad      PASS {'slot': 'A', 'version': '1.0.0', 'dtc': 'C4001'}
SUMMARY all_pass=True scenarios=6
```

测试结果：`6 passed`（练习 D）。

关键点：

- `rf_fault`/`audio_fault` 在上电 POST 阶段就失败，直接进入安全态；
- `low_battery` 保持连接、关闭音频，符合 Ch 28 的“低电优先降功能保连接”；
- `ota_bad` 回滚到 A/1.0.0 并保留 C4001，证明失败不会破坏当前可启动镜像；
- `recover()` 在故障源未清除时仍拒绝；清除后回到 ADVERTISING 并清 DTC。

## 验收标准

- [ ] 6 个场景全部 PASS，`SUMMARY all_pass=True scenarios=6`；
- [ ] `boot` 失败按故障源写 C1001/C2001/C3001 并进 SAFE_STATE；
- [ ] `low_battery(8)` 停音频、保连接、状态回 CONNECTED；
- [ ] `ota_bad` 回滚 A/1.0.0 且 DTC 含 C4001；
- [ ] 非法状态迁移抛 `RuntimeError`，`pytest` 6 项全过。

## 场景对照表

| 场景 | 触发 | 预期状态 | 关键证据 |
|---|---|---|---|
| normal | 启动→连接→配置→播放→断连 | ADVERTISING | gaps=1，无 DTC |
| rf_fault | POST rf=False | SAFE_STATE | C1001 |
| audio_fault | POST codec=False | SAFE_STATE | C2001 |
| low_battery | 播放中电量 8% | CONNECTED | audio=False |
| ota_ok | 合法镜像 commit | 切换槽位 | slot=B, version=1.1.0 |
| ota_bad | 非法镜像 commit | 保持槽位 | slot=A, DTC=C4001 |

## 常见错误与排查

| 现象 | 可能原因 | 排查 |
|---|---|---|
| 故障后还能 connect | `boot()` 返回 False 但状态未设 SAFE | 断言状态/DTC，不要只看返回值 |
| 低电把连接也断了 | 调用了 disconnect 而不是 stop_audio | 明确“降功能”和“退状态”的边界 |
| OTA 失败改了 version | 先改 active/version 再校验 | 先校验/试启动，成功后才提交 |
| 恢复后 DTC 还在 | `recover()` 未清 DTC | 仅在故障源全部清除时恢复并清 DTC |
| 测试互相影响 | 全局状态/可变默认参数 | 每个场景新建 Device，保持确定性 |

## 扩展挑战

1. 给 `Device` 增加 `enter_dfu` 与 `dfu_done` 状态，确保 DFU 与音频互斥；
2. 把 OTA 改成 trial boot 次数计数（尝试 3 次未确认自动回滚）；
3. 增加传感器故障 DTC/降级路径：传感器坏了但 BLE 连接保持，上报环境数据无效。

## 自我检核

- [ ] 能画出正常路径与故障安全路径
- [ ] 能说出每个 DTC 对应的故障源
- [ ] 能解释低电为什么先停音频而不是断连接
- [ ] 能证明 OTA 校验失败不会改变 active slot/version

→ [Ch 28 BLE 产品固件架构](./28-ble-product-firmware.md)
