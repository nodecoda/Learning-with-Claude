from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from pd_core import (
    CTRL_ACCEPT, DATA_SOURCE_CAP, EPRAVSAPDO, FixedPDO, PDHeader, PDMessage,
    PDSimulator, PPSAPDO, PD_REV_30, SPR_AVSAPDO,
    bmc_decode, bmc_encode, crc32_pd, decode_pdo, decode_rdo_avs,
    decode_rdo_fixed, decode_rdo_pps, encode_rdo_avs, encode_rdo_fixed,
    encode_rdo_pps, make_control, make_data, standard_source_pdos,
    validate_source_pdos,
)


def test_crc32_pd_check_value() -> None:
    assert crc32_pd(b"123456789") == 0xCBF43926


def test_bmc_roundtrip_and_waveform() -> None:
    bits = "10110010"
    lv = bmc_encode(bits)
    assert bmc_decode(lv) == bits
    assert len(lv) == 2 * len(bits)
    # 缺少起始跳变必须被拒绝
    bad = [0, 0] + lv[2:]
    with pytest.raises(ValueError):
        bmc_decode(bad)


def test_header_bit_layout() -> None:
    h = PDHeader(DATA_SOURCE_CAP, "source", "dfp", PD_REV_30, 0, 5)
    # type=1, pwr=bit8, data=bit5, rev=2<<6, cnt=5<<12
    assert h.encode() == 0x51A1
    assert PDHeader.decode(0x51A1) == h


def test_message_roundtrip_and_bad_crc() -> None:
    msg = make_data(DATA_SOURCE_CAP, [FixedPDO(5000, 3000).encode()],
                    power_role="source", data_role="dfp", msg_id=3)
    raw = msg.encode()
    dec = PDMessage.decode(raw)
    assert dec == msg
    corrupt = raw[:-1] + bytes([raw[-1] ^ 1])
    with pytest.raises(ValueError):
        PDMessage.decode(corrupt)


def test_fixed_pps_avs_pdo_roundtrip() -> None:
    fixed = FixedPDO(20000, 3250, dual_role=True, usb_comm=True, data_swap=True)
    assert decode_pdo(fixed.encode()) == fixed
    pps = PPSAPDO(3300, 21000, 3000)
    assert decode_pdo(pps.encode()) == pps
    avs = EPRAVSAPDO(15000, 48000, 240)
    assert decode_pdo(avs.encode()) == avs
    spr = SPR_AVSAPDO(3000, 3000)
    assert decode_pdo(spr.encode()) == spr


def test_rdo_roundtrip() -> None:
    r = encode_rdo_fixed(4, 3250, 3250)
    d = decode_rdo_fixed(r)
    assert d["pdo_index"] == 4 and d["op_current_ma"] == 3250 and d["max_current_ma"] == 3250
    rp = encode_rdo_pps(5, 9000, 3000)
    dp = decode_rdo_pps(rp)
    assert dp == {"pdo_index": 5, "voltage_mv": 9000, "op_current_ma": 3000}
    ra = encode_rdo_avs(4, 28000, 5000)
    da = decode_rdo_avs(ra)
    assert da["voltage_mv"] == 28000 and da["op_current_ma"] == 5000


def test_pdo_step_validation() -> None:
    with pytest.raises(ValueError):
        FixedPDO(5001, 3000).encode()
    with pytest.raises(ValueError):
        PPSAPDO(3300, 21000, 3010).encode()
    with pytest.raises(ValueError):
        encode_rdo_pps(5, 9002, 3000)


def test_source_pdo_rules() -> None:
    assert validate_source_pdos(standard_source_pdos("65w")) == []
    bad = [FixedPDO(9000, 3000), PPSAPDO(3300, 21000, 3000)]
    errs = validate_source_pdos(bad)
    assert any("PDO #1" in e for e in errs)
    assert validate_source_pdos([FixedPDO(5000, 5000)])  # 5V >3A
    assert validate_source_pdos([FixedPDO(5000, 3000), FixedPDO(28000, 5000)])  # >20V fixed


def test_handshake_and_reject() -> None:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    assert res.ok and res.contract.voltage_mv == 20000 and res.contract.current_ma == 3250
    assert res.final_state == "SRC_READY"
    sim2 = PDSimulator(standard_source_pdos("65w"))
    assert sim2.attach()
    rej = sim2.request_fixed(4, 5000)
    assert not rej.ok and rej.final_state == "SRC_CAPABILITY"


def test_retry_and_hard_reset() -> None:
    sim = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2,))
    assert sim.attach()
    res = sim.request_fixed(4, 3250)
    assert res.ok and res.retries == 1
    sim2 = PDSimulator(standard_source_pdos("65w"), drop_goodcrc=(2, 3, 4))
    assert sim2.attach()
    res2 = sim2.request_fixed(4, 3250)
    assert not res2.ok and res2.hard_resets == 1 and res2.contract.voltage_mv == 5000
    assert res2.final_state == "SRC_DISABLED"


def test_soft_reset_keeps_contract() -> None:
    sim = PDSimulator(standard_source_pdos("100w"))
    assert sim.attach()
    assert sim.request_pps(5, 9000, 3000).ok
    assert sim.soft_reset("sink")
    assert sim.contract.voltage_mv == 9000 and sim.contract.current_ma == 3000
    assert sim.soft_resets == 1
    assert sim.source_msg_id == 0 and sim.sink_msg_id == 0


def test_get_source_cap() -> None:
    sim = PDSimulator(standard_source_pdos("65w"))
    assert sim.attach()
    assert sim.request_fixed(4, 3250).ok
    assert sim.get_source_cap()
    assert sum("Source_Capabilities" in line for line in sim.trace) == 2
