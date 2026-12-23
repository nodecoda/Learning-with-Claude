#!/usr/bin/env python3
"""Ch 09：常见 GATT 服务/特征与产品场景映射。"""
from __future__ import annotations

SERVICES = [
    ("0x180F", "Battery Service", "Battery Level", "read/notify", "电量百分比"),
    ("0x180A", "Device Information", "Manufacturer/Model/FW", "read", "产测与固件版本"),
    ("0x1812", "HID over GATT", "Report/Input/Output", "read/write/notify", "键盘鼠标/遥控器"),
    ("0x181A", "Environmental Sensing", "Temperature/Humidity", "read/notify", "传感器节点"),
    ("0x181C", "User Data", "Name/age", "read/write", "穿戴设备"),
    ("0x184E", "Audio Input Control", "Gain/Mute", "read/write/notify", "LE Audio 麦克风"),
    ("0x184F", "Volume Control", "Volume/Offset", "read/write/notify", "耳机音量"),
]


def main() -> None:
    print("uuid   service                     characteristic           access                use")
    for uuid, svc, ch, acc, use in SERVICES:
        print(f"{uuid} {svc:<27} {ch:<24} {acc:<21} {use}")
    print("custom service 128-bit: 尽量一个 service 聚合相关特征；控制点用 write + notify 回报状态")
    print("product rule: 广播包只放必须信息(<=31B legacy)；大信息走 GATT；连接参数按业务/功耗选择")


if __name__ == "__main__":
    main()
