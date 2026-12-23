#!/usr/bin/env python3
"""Ch 06：PDO / RDO 与功率规则——Fixed / PPS / EPR AVS 编解码与校验。"""
from __future__ import annotations

from pd_core import (
    EPRAVSAPDO, FixedPDO, PPSAPDO, SPR_AVSAPDO, decode_pdo, decode_rdo_avs,
    decode_rdo_fixed, decode_rdo_pps, encode_rdo_avs, encode_rdo_fixed,
    encode_rdo_pps, standard_source_pdos, validate_source_pdos,
)


def main() -> None:
    print("== 65W 适配器 PDO 表 ==")
    pdos = standard_source_pdos("65w")
    for i, pdo in enumerate(pdos, 1):
        raw = pdo.encode()
        dec = decode_pdo(raw)
        print(f"PDO #{i}: 0x{raw:08X}  {dec.describe()}")
    print("validate:", validate_source_pdos(pdos) or "OK")

    print("\n== 240W EPR / AVS PDO ==")
    for pdo in [
        FixedPDO(48000, 5000),
        EPRAVSAPDO(15000, 48000, 240),
        SPR_AVSAPDO(3000, 3000),
    ]:
        raw = pdo.encode()
        print(f"0x{raw:08X}  {decode_pdo(raw).describe()}")

    print("\n== RDO 编码 ==")
    r_fixed = encode_rdo_fixed(4, 3250, 3250)
    print(f"Fixed RDO  pdo#4 20V/3.25A -> 0x{r_fixed:08X} {decode_rdo_fixed(r_fixed)}")
    r_pps = encode_rdo_pps(5, 9000, 3000)
    print(f"PPS RDO    pdo#5 9V/3A     -> 0x{r_pps:08X} {decode_rdo_pps(r_pps)}")
    r_avs = encode_rdo_avs(4, 28000, 5000)
    print(f"AVS RDO    pdo#4 28V/5A    -> 0x{r_avs:08X} {decode_rdo_avs(r_avs)}")

    print("\n== 非法步进（应被拒绝） ==")
    for label, fn in [
        ("Fixed 5001mV", lambda: FixedPDO(5001, 3000).encode()),
        ("PPS 3010mA", lambda: PPSAPDO(3300, 21000, 3010).encode()),
        ("PPS RDO 9002mV", lambda: encode_rdo_pps(5, 9002, 3000)),
    ]:
        try:
            fn()
            print(f"{label}: UNEXPECTED ACCEPT")
        except ValueError as exc:
            print(f"{label}: rejected ({exc})")

    print("\n== 规则检查：5V 必须第一个 / >20V 固定 PDO 走 EPR ==")
    for label, table in [
        ("9V first", [FixedPDO(9000, 3000)]),
        ("5V 5A no e-marker", [FixedPDO(5000, 5000)]),
        ("28V fixed in SPR", [FixedPDO(5000, 3000), FixedPDO(28000, 5000)]),
    ]:
        print(f"{label}: {validate_source_pdos(table)}")


if __name__ == "__main__":
    main()
