#!/usr/bin/env python3
"""USB PD 协议核心教学模型。

覆盖：
- USB PD 使用的 CRC-32（与 zlib.crc32 相同：反射多项式、初值/终值 0xFFFFFFFF）
- BMC 双相标记编码/解码
- 16-bit PD Message Header（位布局与 Linux include/linux/usb/pd.h 一致）
- Fixed / PPS / AVS PDO 与 Fixed / PPS / AVS RDO 编解码
- PD Message 编解码（header + data objects + CRC-32）
- Source/Sink 策略引擎简化模型（Capabilities → Request → Accept → PS_RDY）

边界：
- 这是协议层教学模型，不做 bit-exact 的 BMC 前导/SOP*/EOP 波形，
  也不模拟 CC 线上的电气冲突与真实模拟前端；这些内容在 Ch 03/04/13/24 讲解。
- 位域定义以 Linux include/linux/usb/pd.h 为对照（PD 3.0/3.1 字段），
  CRC-32 与 Chromium EC common/crc.c 的 PD 实现一致。
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 常量：Message Type（值来自 Linux include/linux/usb/pd.h）
# ---------------------------------------------------------------------------
PD_REV_10 = 0
PD_REV_20 = 1
PD_REV_30 = 2

CTRL_GOOD_CRC = 1
CTRL_GOTO_MIN = 2
CTRL_ACCEPT = 3
CTRL_REJECT = 4
CTRL_PING = 5
CTRL_PS_RDY = 6
CTRL_GET_SOURCE_CAP = 7
CTRL_GET_SINK_CAP = 8
CTRL_DR_SWAP = 9
CTRL_PR_SWAP = 10
CTRL_VCONN_SWAP = 11
CTRL_WAIT = 12
CTRL_SOFT_RESET = 13
CTRL_NOT_SUPP = 16
CTRL_GET_SOURCE_CAP_EXT = 17
CTRL_GET_STATUS = 18
CTRL_FR_SWAP = 19
CTRL_GET_PPS_STATUS = 20
CTRL_GET_COUNTRY_CODES = 21
CTRL_GET_SINK_CAP_EXT = 22
CTRL_GET_REVISION = 24

DATA_SOURCE_CAP = 1
DATA_REQUEST = 2
DATA_BIST = 3
DATA_SINK_CAP = 4
DATA_BATT_STATUS = 5
DATA_ALERT = 6
DATA_GET_COUNTRY_INFO = 7
DATA_ENTER_USB = 8
DATA_REVISION = 12
DATA_VENDOR_DEF = 15

EXT_SOURCE_CAP_EXT = 1
EXT_STATUS = 2
EXT_GET_BATT_CAP = 3
EXT_GET_BATT_STATUS = 4
EXT_BATT_CAP = 5
EXT_GET_MANUFACTURER_INFO = 6
EXT_MANUFACTURER_INFO = 7
EXT_SECURITY_REQUEST = 8
EXT_SECURITY_RESPONSE = 9
EXT_FW_UPDATE_REQUEST = 10
EXT_FW_UPDATE_RESPONSE = 11
EXT_PPS_STATUS = 12
EXT_COUNTRY_INFO = 13
EXT_COUNTRY_CODES = 14
EXT_SINK_CAP_EXT = 15

# 常见 PD 定时器（ms）。数值范围来自 USB PD 规范，表中取 Chromium EC include/usb_pd.h
# 的常用中间值，用于教学模拟；做认证前请按具体 PD 修订版核对规范原文。
PD_TIMING_MS = {
    "tCCDebounce": 100,          # 100-200ms
    "tSenderResponse": 27,       # PD 3.1/3.2: 27-33ms；PD 2.0: 24-30ms
    "tPSHardReset": 500,         # 450-550ms
    "tPSTransition": 500,        # 450-550ms
    "tSrcTransition": 25,        # 25-35ms
    "tSinkWaitCap": 575,         # 310-620ms
    "tHardResetComplete": 5,     # 4-5ms
    "tDiscoverIdentity": 45,     # 40-50ms
    "tEnterEPR": 500,            # 450-550ms
    "tSinkEPRKeepAlive": 375,    # 250-500ms
}

CTRL_NAMES = {
    CTRL_GOOD_CRC: "GoodCRC",
    CTRL_GOTO_MIN: "GotoMin",
    CTRL_ACCEPT: "Accept",
    CTRL_REJECT: "Reject",
    CTRL_PING: "Ping",
    CTRL_PS_RDY: "PS_RDY",
    CTRL_GET_SOURCE_CAP: "Get_Source_Cap",
    CTRL_GET_SINK_CAP: "Get_Sink_Cap",
    CTRL_DR_SWAP: "DR_Swap",
    CTRL_PR_SWAP: "PR_Swap",
    CTRL_VCONN_SWAP: "VCONN_Swap",
    CTRL_WAIT: "Wait",
    CTRL_SOFT_RESET: "Soft_Reset",
    CTRL_NOT_SUPP: "Not_Supported",
    CTRL_GET_SOURCE_CAP_EXT: "Get_Source_Cap_Extended",
    CTRL_GET_STATUS: "Get_Status",
    CTRL_FR_SWAP: "FR_Swap",
    CTRL_GET_PPS_STATUS: "Get_PPS_Status",
    CTRL_GET_COUNTRY_CODES: "Get_Country_Codes",
    CTRL_GET_SINK_CAP_EXT: "Get_Sink_Cap_Extended",
    CTRL_GET_REVISION: "Get_Revision",
}

DATA_NAMES = {
    DATA_SOURCE_CAP: "Source_Capabilities",
    DATA_REQUEST: "Request",
    DATA_BIST: "BIST",
    DATA_SINK_CAP: "Sink_Capabilities",
    DATA_BATT_STATUS: "Battery_Status",
    DATA_ALERT: "Alert",
    DATA_GET_COUNTRY_INFO: "Get_Country_Info",
    DATA_ENTER_USB: "Enter_USB",
    DATA_REVISION: "Revision",
    DATA_VENDOR_DEF: "Vendor_Defined",
}


# ---------------------------------------------------------------------------
# CRC-32 / BMC
# ---------------------------------------------------------------------------
def crc32_pd(data: bytes) -> int:
    """USB PD 使用的 CRC-32。

    与 zlib.crc32 相同：反射多项式 0xEDB88320（正规写法 0x04C11DB7）、
    初值 0xFFFFFFFF、结果再 XOR 0xFFFFFFFF。校验向量 b"123456789" -> 0xCBF43926。
    """
    return zlib.crc32(data) & 0xFFFFFFFF


def bmc_encode(bits: str, start_level: int = 0) -> list[int]:
    """BMC（Biphase Mark Coding）教学模型。

    每个 bit 周期开始必有一次跳变；bit=1 在周期中点再跳变一次，bit=0 不跳变。
    返回 2x 过采样电平数组（0/1），每个 bit 对应两个采样点。
    """
    level = start_level & 1
    out: list[int] = []
    for ch in bits:
        if ch not in "01":
            raise ValueError(f"bit must be 0/1, got {ch!r}")
        level ^= 1
        first = level
        second = level
        if ch == "1":
            level ^= 1
            second = level
        out.extend((first, second))
    return out


def bmc_decode(levels: list[int], start_level: int = 0) -> str:
    """BMC 解码：检查每个 bit 起始跳变，按中点是否跳变还原 0/1。"""
    if len(levels) % 2:
        raise ValueError("levels must have even length (2 samples per bit)")
    if not levels:
        return ""
    if levels[0] == (start_level & 1):
        raise ValueError("missing start transition at bit 0")
    prev_second = start_level & 1
    bits: list[str] = []
    for i in range(0, len(levels), 2):
        first, second = levels[i] & 1, levels[i + 1] & 1
        if first == prev_second:
            raise ValueError(f"missing start transition at bit {i // 2}")
        bits.append("1" if first != second else "0")
        prev_second = second
    return "".join(bits)


def bmc_waveform(bits: str, start_level: int = 0) -> str:
    """把 BMC 电平画成 ASCII 波形：低电平 '_'，高电平 '-'。"""
    levels = bmc_encode(bits, start_level)
    return "".join("-" if lv else "_" for lv in levels)


# ---------------------------------------------------------------------------
# Header / Message
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PDHeader:
    """16-bit PD Message Header（字段位布局对照 Linux include/linux/usb/pd.h）。"""

    msg_type: int
    power_role: str = "source"  # "source" -> bit8=1, "sink" -> 0
    data_role: str = "dfp"      # "dfp" -> bit5=1, "ufp" -> 0
    revision: int = PD_REV_30
    msg_id: int = 0
    num_objects: int = 0
    extended: bool = False

    def encode(self) -> int:
        if not 0 <= self.msg_type <= 31:
            raise ValueError("msg_type must be 0..31")
        if not 0 <= self.msg_id <= 7:
            raise ValueError("msg_id must be 0..7")
        if not 0 <= self.num_objects <= 7:
            raise ValueError("num_objects must be 0..7")
        if self.power_role not in ("source", "sink"):
            raise ValueError("power_role must be source/sink")
        if self.data_role not in ("dfp", "ufp"):
            raise ValueError("data_role must be dfp/ufp")
        h = self.msg_type & 0x1F
        if self.power_role == "source":
            h |= 1 << 8
        if self.data_role == "dfp":
            h |= 1 << 5
        h |= (self.revision & 0x3) << 6
        h |= (self.msg_id & 0x7) << 9
        h |= (self.num_objects & 0x7) << 12
        if self.extended:
            h |= 1 << 15
        return h

    @classmethod
    def decode(cls, value: int) -> "PDHeader":
        return cls(
            msg_type=value & 0x1F,
            power_role="source" if (value & (1 << 8)) else "sink",
            data_role="dfp" if (value & (1 << 5)) else "ufp",
            revision=(value >> 6) & 0x3,
            msg_id=(value >> 9) & 0x7,
            num_objects=(value >> 12) & 0x7,
            extended=bool(value & (1 << 15)),
        )


def message_name(header: PDHeader) -> str:
    if header.extended:
        return f"Ext({header.msg_type})"
    # Control 消息 type 1..15；Data 消息 type 1..15 也共用数值空间，
    # 由 num_objects 区分：Control 一定为 0 个 Data Object。
    if header.num_objects == 0:
        return CTRL_NAMES.get(header.msg_type, f"Ctrl({header.msg_type})")
    return DATA_NAMES.get(header.msg_type, f"Data({header.msg_type})")


@dataclass(frozen=True)
class PDMessage:
    """一条 PD 报文（不含 BMC 前导/SOP*/EOP）。"""

    header: PDHeader
    data_objects: tuple[int, ...] = ()
    sop: str = "SOP"
    ext_header: int | None = None
    ext_data: bytes = b""

    def payload_bytes(self) -> bytes:
        if not self.header.extended and len(self.data_objects) > 7:
            raise ValueError("PD data message supports at most 7 data objects")
        hdr = PDHeader(
            msg_type=self.header.msg_type,
            power_role=self.header.power_role,
            data_role=self.header.data_role,
            revision=self.header.revision,
            msg_id=self.header.msg_id,
            num_objects=(self.header.num_objects if self.header.extended else len(self.data_objects)),
            extended=self.header.extended,
        )
        raw = hdr.encode().to_bytes(2, "little")
        for obj in self.data_objects:
            raw += (obj & 0xFFFFFFFF).to_bytes(4, "little")
        if self.header.extended:
            if self.ext_header is None:
                raise ValueError("extended message needs ext_header")
            raw += (self.ext_header & 0xFFFF).to_bytes(2, "little")
            raw += self.ext_data
        return raw

    def encode(self, include_crc: bool = True) -> bytes:
        raw = self.payload_bytes()
        if not include_crc:
            return raw
        return raw + crc32_pd(raw).to_bytes(4, "little")

    @classmethod
    def decode(cls, raw: bytes) -> "PDMessage":
        if len(raw) < 6:
            raise ValueError("PD message too short (need header 2B + CRC 4B)")
        payload, crc_wire = raw[:-4], int.from_bytes(raw[-4:], "little")
        if crc32_pd(payload) != crc_wire:
            raise ValueError(f"CRC mismatch: got {crc_wire:#010x}, calc {crc32_pd(payload):#010x}")
        header = PDHeader.decode(int.from_bytes(payload[:2], "little"))
        pos = 2
        objs: list[int] = []
        if header.extended:
            if len(payload) < 4:
                raise ValueError("extended message missing extended header")
            ext_hdr = int.from_bytes(payload[pos:pos + 2], "little")
            pos += 2
            ext_data = payload[pos:]
            return cls(header=header, ext_header=ext_hdr, ext_data=ext_data)
        for _ in range(header.num_objects):
            if pos + 4 > len(payload):
                raise ValueError("truncated data object")
            objs.append(int.from_bytes(payload[pos:pos + 4], "little"))
            pos += 4
        if pos != len(payload):
            raise ValueError("trailing bytes after data objects")
        return cls(header=header, data_objects=tuple(objs))

    def describe(self) -> str:
        name = message_name(self.header)
        return (f"{self.sop} {name} rev={self.header.revision} "
                f"id={self.header.msg_id} objs={len(self.data_objects)}")


def make_control(msg_type: int, *, power_role: str, data_role: str,
                 msg_id: int = 0, revision: int = PD_REV_30, sop: str = "SOP") -> PDMessage:
    return PDMessage(
        header=PDHeader(msg_type=msg_type, power_role=power_role, data_role=data_role,
                        revision=revision, msg_id=msg_id, num_objects=0),
        sop=sop,
    )


def make_data(msg_type: int, objects: list[int], *, power_role: str, data_role: str,
              msg_id: int = 0, revision: int = PD_REV_30, sop: str = "SOP") -> PDMessage:
    return PDMessage(
        header=PDHeader(msg_type=msg_type, power_role=power_role, data_role=data_role,
                        revision=revision, msg_id=msg_id, num_objects=len(objects)),
        data_objects=tuple(obj & 0xFFFFFFFF for obj in objects),
        sop=sop,
    )


# ---------------------------------------------------------------------------
# PDO / RDO
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FixedPDO:
    voltage_mv: int
    max_current_ma: int
    dual_role: bool = False
    suspend: bool = False
    ext_power: bool = False
    usb_comm: bool = False
    data_swap: bool = False
    unchunked_ext: bool = False
    peak_current: int = 0  # 0..3，字段含义见 PD spec Table 6.4

    def encode(self) -> int:
        if self.voltage_mv % 50 or self.max_current_ma % 10:
            raise ValueError("fixed PDO voltage step=50mV, current step=10mA")
        pdo = (0 << 30)
        pdo |= (self.voltage_mv // 50 & 0x3FF) << 10
        pdo |= (self.max_current_ma // 10 & 0x3FF) << 0
        if self.dual_role:
            pdo |= 1 << 29
        if self.suspend:
            pdo |= 1 << 28
        if self.ext_power:
            pdo |= 1 << 27
        if self.usb_comm:
            pdo |= 1 << 26
        if self.data_swap:
            pdo |= 1 << 25
        if self.unchunked_ext:
            pdo |= 1 << 24
        pdo |= (self.peak_current & 0x3) << 20
        return pdo

    @classmethod
    def decode(cls, pdo: int) -> "FixedPDO":
        if (pdo >> 30) & 0x3 != 0:
            raise ValueError("not a Fixed PDO")
        return cls(
            voltage_mv=((pdo >> 10) & 0x3FF) * 50,
            max_current_ma=((pdo >> 0) & 0x3FF) * 10,
            dual_role=bool(pdo & (1 << 29)),
            suspend=bool(pdo & (1 << 28)),
            ext_power=bool(pdo & (1 << 27)),
            usb_comm=bool(pdo & (1 << 26)),
            data_swap=bool(pdo & (1 << 25)),
            unchunked_ext=bool(pdo & (1 << 24)),
            peak_current=(pdo >> 20) & 0x3,
        )

    def power_w(self) -> float:
        return self.voltage_mv * self.max_current_ma / 1_000_000.0

    def describe(self) -> str:
        return f"Fixed {self.voltage_mv}mV/{self.max_current_ma}mA ({self.power_w():.1f}W)"


@dataclass(frozen=True)
class PPSAPDO:
    min_voltage_mv: int
    max_voltage_mv: int
    max_current_ma: int

    def encode(self) -> int:
        if self.min_voltage_mv % 100 or self.max_voltage_mv % 100 or self.max_current_ma % 50:
            raise ValueError("PPS APDO step: 100mV voltage, 50mA current")
        pdo = (3 << 30) | (0 << 28)  # APDO, PPS
        pdo |= ((self.max_voltage_mv // 100) & 0xFF) << 17
        pdo |= ((self.min_voltage_mv // 100) & 0xFF) << 8
        pdo |= ((self.max_current_ma // 50) & 0x7F) << 0
        return pdo

    @classmethod
    def decode(cls, pdo: int) -> "PPSAPDO":
        if (pdo >> 30) & 0x3 != 3 or (pdo >> 28) & 0x3 != 0:
            raise ValueError("not a PPS APDO")
        return cls(
            min_voltage_mv=((pdo >> 8) & 0xFF) * 100,
            max_voltage_mv=((pdo >> 17) & 0xFF) * 100,
            max_current_ma=((pdo >> 0) & 0x7F) * 50,
        )

    def power_w(self) -> float:
        return self.max_voltage_mv * self.max_current_ma / 1_000_000.0

    def describe(self) -> str:
        return (f"PPS {self.min_voltage_mv}-{self.max_voltage_mv}mV "
                f"{self.max_current_ma}mA ({self.power_w():.1f}W)")


@dataclass(frozen=True)
class EPRAVSAPDO:
    """EPR Adjustable Voltage Supply APDO（PD 3.1，15-48V / 100mV 步进）。

    字段位布局对照 Linux include/linux/usb/pd.h 的 EPR AVS 定义：
    peak current bits 27:26，max voltage bits 25:17，min voltage bits 15:8，PDP bits 7:0。
    """

    min_voltage_mv: int
    max_voltage_mv: int
    pdp_w: int
    peak_current: int = 0

    def encode(self) -> int:
        if self.min_voltage_mv % 100 or self.max_voltage_mv % 100:
            raise ValueError("AVS voltage step=100mV")
        pdo = (3 << 30) | (1 << 28)  # APDO, EPR AVS
        pdo |= (self.peak_current & 0x3) << 26
        pdo |= ((self.max_voltage_mv // 100) & 0x1FF) << 17
        pdo |= ((self.min_voltage_mv // 100) & 0xFF) << 8
        pdo |= self.pdp_w & 0xFF
        return pdo

    @classmethod
    def decode(cls, pdo: int) -> "EPRAVSAPDO":
        if (pdo >> 30) & 0x3 != 3 or (pdo >> 28) & 0x3 != 1:
            raise ValueError("not an EPR AVS APDO")
        return cls(
            min_voltage_mv=((pdo >> 8) & 0xFF) * 100,
            max_voltage_mv=((pdo >> 17) & 0x1FF) * 100,
            pdp_w=(pdo >> 0) & 0xFF,
            peak_current=(pdo >> 26) & 0x3,
        )

    def describe(self) -> str:
        return (f"EPR AVS {self.min_voltage_mv}-{self.max_voltage_mv}mV "
                f"PDP={self.pdp_w}W")


@dataclass(frozen=True)
class SPR_AVSAPDO:
    """SPR AVS APDO（PD 3.2，9-20V；9-15V 与 15-20V 两档电流）。"""

    max_current_9_15_ma: int
    max_current_15_20_ma: int
    peak_current: int = 0

    def encode(self) -> int:
        if self.max_current_9_15_ma % 10 or self.max_current_15_20_ma % 10:
            raise ValueError("SPR AVS current step=10mA")
        pdo = (3 << 30) | (2 << 28)  # APDO, SPR AVS
        pdo |= (self.peak_current & 0x3) << 26
        pdo |= ((self.max_current_9_15_ma // 10) & 0x3FF) << 10
        pdo |= ((self.max_current_15_20_ma // 10) & 0x3FF) << 0
        return pdo

    @classmethod
    def decode(cls, pdo: int) -> "SPR_AVSAPDO":
        if (pdo >> 30) & 0x3 != 3 or (pdo >> 28) & 0x3 != 2:
            raise ValueError("not an SPR AVS APDO")
        return cls(
            max_current_9_15_ma=((pdo >> 10) & 0x3FF) * 10,
            max_current_15_20_ma=((pdo >> 0) & 0x3FF) * 10,
            peak_current=(pdo >> 26) & 0x3,
        )

    def describe(self) -> str:
        return f"SPR AVS 9-20V {self.max_current_9_15_ma}mA/9-15V {self.max_current_15_20_ma}mA/15-20V"


def decode_pdo(pdo: int):
    """按 PDO type 字段自动解码为 Fixed/PPS/EPR AVS/SPR AVS。"""
    pdo_type = (pdo >> 30) & 0x3
    if pdo_type == 0:
        return FixedPDO.decode(pdo)
    if pdo_type == 3:
        apdo_type = (pdo >> 28) & 0x3
        if apdo_type == 0:
            return PPSAPDO.decode(pdo)
        if apdo_type == 1:
            return EPRAVSAPDO.decode(pdo)
        if apdo_type == 2:
            return SPR_AVSAPDO.decode(pdo)
    raise ValueError(f"unsupported PDO type {pdo_type} / apdo")


def encode_rdo_fixed(pdo_index: int, op_current_ma: int, max_current_ma: int | None = None,
                     *, give_back: bool = False, cap_mismatch: bool = False,
                     usb_comm: bool = False, no_suspend: bool = False) -> int:
    """Fixed/Battery Request Data Object。pdo_index 从 1 开始。"""
    if not 1 <= pdo_index <= 7:
        raise ValueError("pdo_index must be 1..7")
    if op_current_ma % 10:
        raise ValueError("fixed RDO current step=10mA")
    if max_current_ma is None:
        max_current_ma = op_current_ma
    if max_current_ma % 10:
        raise ValueError("fixed RDO current step=10mA")
    rdo = (pdo_index & 0x7) << 28
    rdo |= (op_current_ma // 10 & 0x3FF) << 10
    rdo |= (max_current_ma // 10 & 0x3FF) << 0
    if give_back:
        rdo |= 1 << 27
    if cap_mismatch:
        rdo |= 1 << 26
    if usb_comm:
        rdo |= 1 << 25
    if no_suspend:
        rdo |= 1 << 24
    return rdo


def decode_rdo_fixed(rdo: int) -> dict:
    return {
        "pdo_index": (rdo >> 28) & 0x7,
        "op_current_ma": ((rdo >> 10) & 0x3FF) * 10,
        "max_current_ma": ((rdo >> 0) & 0x3FF) * 10,
        "give_back": bool(rdo & (1 << 27)),
        "cap_mismatch": bool(rdo & (1 << 26)),
        "usb_comm": bool(rdo & (1 << 25)),
        "no_suspend": bool(rdo & (1 << 24)),
    }


def encode_rdo_pps(pdo_index: int, voltage_mv: int, op_current_ma: int,
                   *, give_back: bool = False, cap_mismatch: bool = False,
                   usb_comm: bool = False, no_suspend: bool = False) -> int:
    """PPS Request Data Object：20mV 电压步进，50mA 电流步进。"""
    if not 1 <= pdo_index <= 7:
        raise ValueError("pdo_index must be 1..7")
    if voltage_mv % 20 or op_current_ma % 50:
        raise ValueError("PPS RDO step: voltage 20mV, current 50mA")
    rdo = (pdo_index & 0x7) << 28
    rdo |= (voltage_mv // 20 & 0x7FF) << 9
    rdo |= (op_current_ma // 50 & 0x7F) << 0
    if give_back:
        rdo |= 1 << 27
    if cap_mismatch:
        rdo |= 1 << 26
    if usb_comm:
        rdo |= 1 << 25
    if no_suspend:
        rdo |= 1 << 24
    return rdo


def decode_rdo_pps(rdo: int) -> dict:
    return {
        "pdo_index": (rdo >> 28) & 0x7,
        "voltage_mv": ((rdo >> 9) & 0x7FF) * 20,
        "op_current_ma": ((rdo >> 0) & 0x7F) * 50,
    }


def encode_rdo_avs(pdo_index: int, voltage_mv: int, op_current_ma: int,
                   *, cap_mismatch: bool = False) -> int:
    """AVS Request Data Object（25mV 电压，50mA 电流；字段对照 Linux SPR AVS RDO）。"""
    if not 1 <= pdo_index <= 7:
        raise ValueError("pdo_index must be 1..7")
    if voltage_mv % 25 or op_current_ma % 50:
        raise ValueError("AVS RDO step: voltage 25mV, current 50mA")
    rdo = (pdo_index & 0x7) << 28
    rdo |= (voltage_mv // 25 & 0xFFF) << 9
    rdo |= (op_current_ma // 50 & 0x7F) << 0
    if cap_mismatch:
        rdo |= 1 << 26
    return rdo


def decode_rdo_avs(rdo: int) -> dict:
    return {
        "pdo_index": (rdo >> 28) & 0x7,
        "voltage_mv": ((rdo >> 9) & 0xFFF) * 25,
        "op_current_ma": ((rdo >> 0) & 0x7F) * 50,
    }


# ---------------------------------------------------------------------------
# 功率规则辅助
# ---------------------------------------------------------------------------
def validate_source_pdos(pdos: list) -> list[str]:
    """返回 Source_Capabilities 的规则检查结果（空列表=通过）。

    检查项：
    - 至少 1 个 PDO，且第 1 个必须是 5V Fixed PDO（vSafe5V）；
    - 5V PDO 电流不超过 3A（标准 Type-C 端口；5A 需 e-marker/特殊条件）；
    - 固定 PDO 不超过 20V（EPR 之外的 SPR 范围）；
    - PPS 范围必须在 3.3-21V、最大电流 <= 5A（教学简化）。
    """
    errs: list[str] = []
    if not pdos:
        return ["Source_Capabilities must contain at least one PDO"]
    if len(pdos) > 7:
        errs.append("Source_Capabilities supports at most 7 PDOs")
    first = pdos[0]
    if not isinstance(first, FixedPDO) or first.voltage_mv != 5000:
        errs.append("PDO #1 must be a Fixed 5V PDO (vSafe5V)")
    for i, pdo in enumerate(pdos, 1):
        if isinstance(pdo, FixedPDO):
            if pdo.voltage_mv > 20000:
                errs.append(f"PDO #{i}: SPR fixed PDO >20V (use EPR path)")
            if pdo.voltage_mv == 5000 and pdo.max_current_ma > 3000:
                errs.append(f"PDO #{i}: 5V fixed PDO >3A without e-marker")
        elif isinstance(pdo, PPSAPDO):
            if pdo.min_voltage_mv < 3300 or pdo.max_voltage_mv > 21000:
                errs.append(f"PDO #{i}: PPS range must be within 3.3-21V")
            if pdo.max_current_ma > 5000:
                errs.append(f"PDO #{i}: PPS current >5A")
            if pdo.min_voltage_mv > pdo.max_voltage_mv:
                errs.append(f"PDO #{i}: PPS min > max")
    return errs


# ---------------------------------------------------------------------------
# 策略引擎简化模拟
# ---------------------------------------------------------------------------
@dataclass
class Contract:
    pdo_index: int = 0
    voltage_mv: int = 5000
    current_ma: int = 0
    kind: str = "default"

    def describe(self) -> str:
        return f"{self.kind} pdo#{self.pdo_index} {self.voltage_mv}mV/{self.current_ma}mA"


@dataclass
class PDResult:
    ok: bool
    contract: Contract
    trace: list[str] = field(default_factory=list)
    messages_sent: int = 0
    retries: int = 0
    hard_resets: int = 0
    soft_resets: int = 0
    final_state: str = ""


class PDSimulator:
    """PD Source/Sink 策略引擎简化模型。

    模拟内容：
    - attach 后 Source 发送 Source_Capabilities；
    - Sink 发送 Request，Source 回复 Accept + PS_RDY；
    - 每条消息带 Message ID，接收方回 GoodCRC；
    - 可注入 GoodCRC 丢失/CRC 错误，观察重试与 Hard Reset；
    - 支持 PPS 调压、Soft Reset、Hard Reset、Get_Source_Cap。
    """

    def __init__(self, source_pdos: list, *, drop_goodcrc: tuple[int, ...] = (),
                 bad_crc: tuple[int, ...] = (), max_retries: int = 2,
                 verbose: bool = False):
        self.source_pdos = list(source_pdos)
        self.drop_goodcrc = set(drop_goodcrc)
        self.bad_crc = set(bad_crc)
        self.max_retries = max_retries
        self.verbose = verbose
        self.trace: list[str] = []
        self.tx_index = 0
        self.retries = 0
        self.hard_resets = 0
        self.soft_resets = 0
        self.source_msg_id = 0
        self.sink_msg_id = 0
        self.contract = Contract()
        self.source_state = "SRC_DISCONNECTED"
        self.sink_state = "SNK_DISCONNECTED"

    # -- logging / helpers -------------------------------------------------
    def _log(self, tag: str, text: str) -> None:
        line = f"{tag} {text}"
        self.trace.append(line)
        if self.verbose:
            print(line)

    def _next_id(self, sender: str) -> int:
        if sender == "src":
            mid = self.source_msg_id
            self.source_msg_id = (self.source_msg_id + 1) & 0x7
        else:
            mid = self.sink_msg_id
            self.sink_msg_id = (self.sink_msg_id + 1) & 0x7
        return mid

    # -- message exchange --------------------------------------------------
    def _exchange(self, sender: str, msg: PDMessage) -> PDMessage | None:
        """发送一条消息并等待 GoodCRC；失败重试；超过上限触发 Hard Reset。"""
        role = ("source", "dfp") if sender == "src" else ("sink", "ufp")
        msg = PDMessage(
            header=PDHeader(
                msg_type=msg.header.msg_type,
                power_role=role[0], data_role=role[1],
                revision=msg.header.revision, msg_id=msg.header.msg_id,
                num_objects=(msg.header.num_objects if msg.header.extended else len(msg.data_objects)),
                extended=msg.header.extended,
            ),
            data_objects=msg.data_objects, sop=msg.sop,
            ext_header=msg.ext_header, ext_data=msg.ext_data,
        )
        raw = msg.encode()
        decoded = PDMessage.decode(raw)
        tag = "SRC" if sender == "src" else "SNK"

        for attempt in range(self.max_retries + 1):
            self.tx_index += 1
            idx = self.tx_index
            name = message_name(decoded.header)
            self._log(f"{tag}->TX", f"{name} id={decoded.header.msg_id} "
                      f"objs={len(decoded.data_objects)} crc={crc32_pd(raw[:-4]):#010x} "
                      f"attempt={attempt + 1}")
            if idx in self.bad_crc:
                self._log("RX", "CRC error -> drop (no GoodCRC)")
                if attempt < self.max_retries:
                    self.retries += 1
                    continue
                self._hard_reset("GoodCRC retry exhausted (CRC)")
                return None
            if idx in self.drop_goodcrc:
                self._log("RX", "GoodCRC lost")
                if attempt < self.max_retries:
                    self.retries += 1
                    continue
                self._hard_reset("GoodCRC retry exhausted (lost)")
                return None
            self._log("RX", f"GoodCRC id={decoded.header.msg_id}")
            return decoded
        return None

    def _send_control(self, sender: str, msg_type: int, *, msg_id: int | None = None) -> PDMessage | None:
        role = ("source", "dfp") if sender == "src" else ("sink", "ufp")
        mid = self._next_id(sender) if msg_id is None else msg_id
        msg = make_control(msg_type, power_role=role[0], data_role=role[1], msg_id=mid)
        return self._exchange(sender, msg)

    def _send_data(self, sender: str, msg_type: int, objects: list[int]) -> PDMessage | None:
        role = ("source", "dfp") if sender == "src" else ("sink", "ufp")
        mid = self._next_id(sender)
        msg = make_data(msg_type, objects, power_role=role[0], data_role=role[1], msg_id=mid)
        return self._exchange(sender, msg)

    # -- policy state transitions -----------------------------------------
    def attach(self) -> bool:
        self.source_state = "SRC_STARTUP"
        self.sink_state = "SNK_STARTUP"
        self._log("EVT", "ATTACH cc=connected vbus=5000mV")
        objects = [pdo.encode() for pdo in self.source_pdos]
        if self._send_data("src", DATA_SOURCE_CAP, objects) is None:
            return False
        self.source_state = "SRC_CAPABILITY"
        self.sink_state = "SNK_CAPABILITY"
        return True

    def request_fixed(self, pdo_index: int, op_current_ma: int,
                      max_current_ma: int | None = None) -> PDResult:
        if self.source_state != "SRC_CAPABILITY":
            raise RuntimeError("request_fixed before attach/without Source_Capabilities")
        if not 1 <= pdo_index <= len(self.source_pdos):
            raise ValueError("pdo_index out of range")
        pdo = self.source_pdos[pdo_index - 1]
        if not isinstance(pdo, FixedPDO):
            self._log("EVT", f"REQUEST pdo#{pdo_index} rejected: not a Fixed PDO")
            self._send_control("src", CTRL_REJECT)
            return self._result(False)
        if op_current_ma > pdo.max_current_ma:
            self._log("EVT", f"REQUEST pdo#{pdo_index} {op_current_ma}mA > PDO max {pdo.max_current_ma}mA")
            self._send_control("src", CTRL_REJECT)
            return self._result(False)
        rdo = encode_rdo_fixed(pdo_index, op_current_ma, max_current_ma)
        self._log("EVT", f"SINK request fixed pdo#{pdo_index} {pdo.voltage_mv}mV/{op_current_ma}mA "
                          f"rdo={rdo:#010x}")
        if self._send_data("sink", DATA_REQUEST, [rdo]) is None:
            return self._result(False)
        self.source_state = "SRC_NEGOTIATE_CAPABILITY"
        if self._send_control("src", CTRL_ACCEPT) is None:
            return self._result(False)
        self.source_state = "SRC_TRANSITION_SUPPLY"
        self._log("EVT", f"TRANSITION vbus 5000mV -> {pdo.voltage_mv}mV")
        if self._send_control("src", CTRL_PS_RDY) is None:
            return self._result(False)
        self.contract = Contract(pdo_index, pdo.voltage_mv, op_current_ma, "fixed")
        self.source_state = "SRC_READY"
        self.sink_state = "SNK_READY"
        self._log("EVT", f"CONTRACT {self.contract.describe()}")
        return self._result(True)

    def request_pps(self, pdo_index: int, voltage_mv: int, op_current_ma: int) -> PDResult:
        if self.source_state != "SRC_CAPABILITY" and self.source_state != "SRC_READY":
            raise RuntimeError("request_pps before attach")
        if not 1 <= pdo_index <= len(self.source_pdos):
            raise ValueError("pdo_index out of range")
        pdo = self.source_pdos[pdo_index - 1]
        if not isinstance(pdo, PPSAPDO):
            self._log("EVT", f"PPS REQUEST pdo#{pdo_index} rejected: not a PPS APDO")
            self._send_control("src", CTRL_REJECT)
            return self._result(False)
        if voltage_mv % 20 or op_current_ma % 50:
            self._log("EVT", "PPS REQUEST rejected: step must be 20mV/50mA")
            self._send_control("src", CTRL_REJECT)
            return self._result(False)
        if not (pdo.min_voltage_mv <= voltage_mv <= pdo.max_voltage_mv):
            self._log("EVT", f"PPS REQUEST {voltage_mv}mV outside PDO range")
            self._send_control("src", CTRL_REJECT)
            return self._result(False)
        if op_current_ma > pdo.max_current_ma:
            self._log("EVT", f"PPS REQUEST {op_current_ma}mA > PDO max")
            self._send_control("src", CTRL_REJECT)
            return self._result(False)
        rdo = encode_rdo_pps(pdo_index, voltage_mv, op_current_ma)
        self._log("EVT", f"SINK request PPS pdo#{pdo_index} {voltage_mv}mV/{op_current_ma}mA "
                          f"rdo={rdo:#010x}")
        if self._send_data("sink", DATA_REQUEST, [rdo]) is None:
            return self._result(False)
        self.source_state = "SRC_NEGOTIATE_CAPABILITY"
        if self._send_control("src", CTRL_ACCEPT) is None:
            return self._result(False)
        self.source_state = "SRC_TRANSITION_SUPPLY"
        self._log("EVT", f"PPS ADJUST vbus -> {voltage_mv}mV/{op_current_ma}mA")
        if self._send_control("src", CTRL_PS_RDY) is None:
            return self._result(False)
        self.contract = Contract(pdo_index, voltage_mv, op_current_ma, "pps")
        self.source_state = "SRC_READY"
        self.sink_state = "SNK_READY"
        self._log("EVT", f"CONTRACT {self.contract.describe()}")
        return self._result(True)

    def get_source_cap(self) -> bool:
        if self.source_state not in ("SRC_CAPABILITY", "SRC_READY"):
            raise RuntimeError("get_source_cap before attach")
        if self._send_control("sink", CTRL_GET_SOURCE_CAP) is None:
            return False
        objs = [pdo.encode() for pdo in self.source_pdos]
        return self._send_data("src", DATA_SOURCE_CAP, objs) is not None

    def soft_reset(self, sender: str = "sink") -> bool:
        """Soft Reset：协议层复位（Message ID 归零），保功率合同；对端回 Accept。"""
        other = "src" if sender == "sink" else "sink"
        self._log("EVT", f"SOFT_RESET from {sender}")
        if self._send_control(sender, CTRL_SOFT_RESET, msg_id=0) is None:
            return False
        # 接收方复位自己的 Message ID，并回 Accept（Message ID 从 0 开始）
        if sender == "sink":
            self.source_msg_id = 0
        else:
            self.sink_msg_id = 0
        if self._send_control(other, CTRL_ACCEPT, msg_id=0) is None:
            return False
        if sender == "sink":
            self.sink_msg_id = 0
        else:
            self.source_msg_id = 0
        self.soft_resets += 1
        self._log("EVT", f"SOFT_RESET done contract={self.contract.describe()}")
        return True

    def _hard_reset(self, reason: str) -> None:
        self.hard_resets += 1
        self.source_msg_id = 0
        self.sink_msg_id = 0
        self.contract = Contract()
        self.source_state = "SRC_DISABLED"
        self.sink_state = "SNK_DISCONNECTED"
        self._log("EVT", f"HARD_RESET reason={reason} vbus=5000mV contract=cleared")

    def hard_reset(self, reason: str = "requested") -> None:
        self._hard_reset(reason)

    def _result(self, ok: bool) -> PDResult:
        return PDResult(
            ok=ok,
            contract=Contract(**self.contract.__dict__),
            trace=list(self.trace),
            messages_sent=self.tx_index,
            retries=self.retries,
            hard_resets=self.hard_resets,
            soft_resets=self.soft_resets,
            final_state=self.source_state,
        )


def standard_source_pdos(profile: str = "100w") -> list:
    """常见适配器 PDO 表（教学用，按 PD 3.0/3.1 常见组合构造）。"""
    if profile == "65w":
        return [
            FixedPDO(5000, 3000, dual_role=True, usb_comm=True, data_swap=True),
            FixedPDO(9000, 3000),
            FixedPDO(15000, 3000),
            FixedPDO(20000, 3250),
            PPSAPDO(3300, 21000, 3000),
        ]
    if profile == "100w":
        return [
            FixedPDO(5000, 3000, dual_role=True, usb_comm=True, data_swap=True),
            FixedPDO(9000, 3000),
            FixedPDO(15000, 3000),
            FixedPDO(20000, 5000),
            PPSAPDO(3300, 21000, 3000),
        ]
    if profile == "240w":
        return [
            FixedPDO(5000, 3000, dual_role=True, usb_comm=True, data_swap=True),
            FixedPDO(9000, 3000),
            FixedPDO(15000, 3000),
            FixedPDO(20000, 5000),
            FixedPDO(28000, 5000),
            FixedPDO(36000, 5000),
            FixedPDO(48000, 5000),
        ]
    raise ValueError(f"unknown profile {profile}")


def main() -> None:
    print("== CRC-32 / BMC ==")
    print(f"crc32('123456789') = {crc32_pd(b'123456789'):#010x}")
    bits = "10110010"
    levels = bmc_encode(bits)
    print(f"BMC {bits} -> levels={levels}")
    print(f"BMC waveform: {bmc_waveform(bits)}")
    print(f"BMC decode -> {bmc_decode(levels)}")

    print("\n== PDO / RDO ==")
    for pdo in standard_source_pdos("65w"):
        raw = pdo.encode()
        dec = decode_pdo(raw)
        print(f"0x{raw:08X}  {dec.describe()}")

    print("\n== 65W 固定档握手 ==")
    sim = PDSimulator(standard_source_pdos("65w"), verbose=True)
    sim.attach()
    res = sim.request_fixed(4, 3250)
    print(f"result ok={res.ok} contract={res.contract.describe()} "
          f"tx={res.messages_sent} retries={res.retries} state={res.final_state}")

    print("\n== 100W PPS 调压 ==")
    sim2 = PDSimulator(standard_source_pdos("100w"), verbose=True)
    sim2.attach()
    r = sim2.request_pps(5, 9000, 3000)
    print(f"result ok={r.ok} contract={r.contract.describe()}")


if __name__ == "__main__":
    main()
