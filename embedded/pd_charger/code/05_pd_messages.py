#!/usr/bin/env python3
"""Ch 05：PD 消息层——16-bit header、Message ID、GoodCRC/重试、扩展消息。"""
from __future__ import annotations

from pd_core import (
    CTRL_ACCEPT, CTRL_GOOD_CRC, CTRL_PS_RDY, DATA_REQUEST, DATA_SOURCE_CAP,
    FixedPDO, PD_REV_30, PDHeader, PDSimulator, PDMessage, PD_TIMING_MS,
    crc32_pd, decode_rdo_fixed, encode_rdo_fixed, make_control, make_data,
    message_name, standard_source_pdos,
)


def header_fields(h: int) -> dict:
    return {
        "type": h & 0x1F,
        "pwr_role": (h >> 8) & 1,
        "data_role": (h >> 5) & 1,
        "rev": (h >> 6) & 3,
        "msg_id": (h >> 9) & 7,
        "objs": (h >> 12) & 7,
        "ext": (h >> 15) & 1,
    }


def main() -> None:
    print("== Header 位域 ==")
    h = PDHeader(DATA_SOURCE_CAP, "source", "dfp", PD_REV_30, msg_id=0, num_objects=5)
    print(f"Source_Capabilities header = 0x{h.encode():04X}, fields={header_fields(h.encode())}")
    h2 = make_control(CTRL_GOOD_CRC, power_role="sink", data_role="ufp", msg_id=3).header
    print(f"GoodCRC header             = 0x{h2.encode():04X}, fields={header_fields(h2.encode())}")

    print("\n== 常用消息 ==")
    for msg in [
        make_data(DATA_SOURCE_CAP, [FixedPDO(5000, 3000).encode(), FixedPDO(9000, 3000).encode()],
                  power_role="source", data_role="dfp", msg_id=0),
        make_data(DATA_REQUEST, [encode_rdo_fixed(2, 3000)], power_role="sink", data_role="ufp", msg_id=0),
        make_control(CTRL_ACCEPT, power_role="source", data_role="dfp", msg_id=1),
        make_control(CTRL_PS_RDY, power_role="source", data_role="dfp", msg_id=2),
    ]:
        raw = msg.encode()
        dec = PDMessage.decode(raw)
        print(f"{dec.describe():<44} len={len(raw)}B crc={int.from_bytes(raw[-4:], 'little'):#010x}")
    print("Request RDO decode:", decode_rdo_fixed(encode_rdo_fixed(2, 3000)))

    print("\n== 扩展消息（示意：Extended header + data） ==")
    ext = PDMessage(
        header=PDHeader(msg_type=12, power_role="source", data_role="dfp",
                        revision=PD_REV_30, msg_id=4, num_objects=1, extended=True),
        ext_header=0x0005, ext_data=b"\x11\x22\x33\x44",
    )
    raw = ext.encode()
    print(f"Extended bytes={raw.hex(' ')} len={len(raw)}B")
    try:
        dec = PDMessage.decode(raw)
        print(f"ext_header={dec.ext_header:#06x} ext_data={dec.ext_data.hex()}")
    except Exception as exc:
        print("decode note:", exc)

    print("\n== GoodCRC / 重试 / Hard Reset ==")
    for drop, label in [((2,), "丢 1 次 GoodCRC"), ((2, 3, 4), "连续丢 3 次 GoodCRC")]:
        sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=drop)
        assert sim.attach()
        res = sim.request_fixed(4, 3250)
        print(f"{label}: ok={res.ok} retries={res.retries} hard_resets={res.hard_resets} "
              f"state={res.final_state} contract={res.contract.describe()}")

    print("\n== 关键定时器（ms；范围见 PD 规范/Chrome EC include/usb_pd.h） ==")
    for k in ("tCCDebounce", "tSenderResponse", "tPSTransition", "tSinkWaitCap",
              "tHardResetComplete", "tDiscoverIdentity", "tEnterEPR"):
        print(f"{k:<20} {PD_TIMING_MS[k]} ms")


if __name__ == "__main__":
    main()
