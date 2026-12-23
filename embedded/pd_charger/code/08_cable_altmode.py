#!/usr/bin/env python3
"""Ch 08：USB-C 线缆 e-marker、VDM/Alt Mode 协商（教学模型）。

VDM header 位布局对照 Linux include/linux/usb/pd_vdo.h：
<31:16> SVID, <15> VDM type(1=structured), <14:13> version,
<10:8> object position, <7:6> command type, <4:0> command.
e-marker 的 VDO 字段很多，本脚本只保留电流/EPR/线型等关键能力位；
bit-exact 的 VDO 解析请对照 USB PD spec Table 6.30+。
"""
from __future__ import annotations

from dataclasses import dataclass

SVID_DISPLAYPORT = 0xFF01
SVID_THUNDERBOLT = 0x8087
CMD_DISCOVER_IDENT = 1
CMD_DISCOVER_SVID = 2
CMD_DISCOVER_MODES = 3
CMD_ENTER_MODE = 4
CMDT_INIT = 0
CMDT_RSP_ACK = 1


def vdm_header(svid: int, *, structured: bool = True, version: int = 0,
               opos: int = 0, cmd_type: int = CMDT_INIT, cmd: int = 0) -> int:
    h = (svid & 0xFFFF) << 16
    if structured:
        h |= 1 << 15
    h |= (version & 0x3) << 13
    h |= (opos & 0x7) << 8
    h |= (cmd_type & 0x3) << 6
    h |= cmd & 0x1F
    return h


def parse_vdm_header(h: int) -> dict:
    return {
        "svid": f"0x{(h >> 16) & 0xFFFF:04X}",
        "structured": bool((h >> 15) & 1),
        "version": (h >> 13) & 0x3,
        "opos": (h >> 8) & 0x7,
        "cmd_type": (h >> 6) & 0x3,
        "cmd": h & 0x1F,
    }


@dataclass
class CableIdentity:
    vid: int
    pid: int
    current_ma: int
    epr_capable: bool
    active: bool = False

    def describe(self) -> str:
        return (f"VID=0x{self.vid:04X} PID=0x{self.pid:04X} "
                f"current={self.current_ma}mA epr={self.epr_capable} active={self.active}")


def discover_identity(sop: str, cable: CableIdentity | None) -> dict:
    """SOP' 访问线缆插头 e-marker；无 e-marker 时无响应/超时。"""
    if cable is None:
        return {"sop": sop, "ok": False, "error": "no response (no e-marker)"}
    return {"sop": sop, "ok": True, "identity": cable.describe(),
            "current_ma": cable.current_ma, "epr": cable.epr_capable}


def main() -> None:
    print("== VDM header 编解码 ==")
    h = vdm_header(SVID_DISPLAYPORT, cmd=CMD_DISCOVER_SVID)
    print(f"Discover_SVIDs header = 0x{h:08X} -> {parse_vdm_header(h)}")
    h2 = vdm_header(SVID_DISPLAYPORT, cmd=CMD_ENTER_MODE, opos=1, cmd_type=CMDT_INIT)
    print(f"Enter_Mode header     = 0x{h2:08X} -> {parse_vdm_header(h2)}")

    print("\n== e-marker 发现（SOP'） ==")
    cables = {
        "passive": None,
        "5A": CableIdentity(0x0000, 0x0001, 5000, epr_capable=False),
        "epr": CableIdentity(0x0000, 0x0002, 5000, epr_capable=True),
        "active": CableIdentity(0x1234, 0x5678, 5000, epr_capable=True, active=True),
    }
    for name, c in cables.items():
        sop = "SOP'"
        print(f"{name:<8} -> {discover_identity(sop, c)}")

    print("\n== Alt Mode 流程（示意） ==")
    flow = [
        ("SOP'", CMD_DISCOVER_IDENT, "Cable identity"),
        ("SOP", CMD_DISCOVER_SVID, "SVIDs: 0xFF01 (DP), 0x8087 (TBT)"),
        ("SOP", CMD_DISCOVER_MODES, "DP modes available"),
        ("SOP", CMD_ENTER_MODE, "Enter DP Alt Mode (opos=1)"),
    ]
    for sop, cmd, desc in flow:
        hdr = vdm_header(SVID_DISPLAYPORT if cmd != CMD_DISCOVER_IDENT else 0x0000,
                         cmd=cmd, opos=1 if cmd == CMD_ENTER_MODE else 0)
        print(f"{sop:<5} cmd={cmd} hdr=0x{hdr:08X} -> {desc}")
    print("注意：真实 Alt Mode 还需 USB-C 线缆/端口支持、mux 配置与 DP 状态机；本章只讲 PD 侧协商。")
    print("EPR cable check: 48V/5A 需要 e_marker=True 且 epr_capable=True")


if __name__ == "__main__":
    main()
