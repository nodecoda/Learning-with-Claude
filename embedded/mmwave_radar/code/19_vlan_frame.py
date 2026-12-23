"""Ch 19 车载以太网：802.1Q VLAN 帧构造/解析、MTU 与 100BASE-T1/1000BASE-T1 带宽延迟估算。"""
from __future__ import annotations

import struct
import zlib

TPID = 0x8100
ETHERTYPE_DEMO = 0x88B5  # IEEE 802 Local Experimental EtherType；真实 SOME/IP 走 0x0800+UDP/30490


def mac(text: str) -> bytes:
    return bytes(int(x, 16) for x in text.split(":"))


def build_vlan_frame(
    dst: bytes, src: bytes, vid: int, pcp: int, payload: bytes, dei: int = 0, tagged: bool = True
) -> bytes:
    tci = (pcp << 13) | (dei << 12) | (vid & 0x0FFF)
    if tagged:
        head = dst + src + struct.pack(">HHH", TPID, tci, ETHERTYPE_DEMO)
    else:
        head = dst + src + struct.pack(">H", ETHERTYPE_DEMO)
    body = head + payload
    fcs = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", fcs)  # FCS 在线上按 LSB-first 发送


def parse_eth(frame: bytes) -> dict[str, object]:
    if len(frame) < 18 + 4:
        raise ValueError("frame too short")
    body, fcs_wire = frame[:-4], frame[-4:]
    calc = zlib.crc32(body) & 0xFFFFFFFF
    fcs = struct.unpack("<I", fcs_wire)[0]
    dst, src, ethertype = body[0:6], body[6:12], struct.unpack(">H", body[12:14])[0]
    info: dict[str, object] = {
        "dst": dst,
        "src": src,
        "ethertype": ethertype,
        "fcs_ok": fcs == calc,
        "fcs": fcs,
        "payload": b"",
    }
    off = 14
    if ethertype == TPID:
        tci, inner = struct.unpack(">HH", body[14:18])
        info.update(
            tagged=True,
            pcp=(tci >> 13) & 0x7,
            dei=(tci >> 12) & 0x1,
            vid=tci & 0x0FFF,
            inner_type=inner,
            payload=body[18:],
        )
    else:
        info.update(tagged=False, payload=body[14:])
    return info


def bandwidth_latency() -> None:
    print("\n== 3. bandwidth / latency (radar stream, modeled) ==")
    stream_bps = 4 * 256 * 64 * 16 * 20  # 20.97 Mbps，与 Ch 18 一致
    payload_b = 1200
    l2 = 18 + payload_b + 4            # VLAN tag 4 + 14B 头 + payload + FCS
    wire = l2 + 8 + 12                 # preamble/SFD 8 + IFG 12
    fps = stream_bps / (payload_b * 8)
    wire_bps = fps * wire * 8
    print(f"stream={stream_bps/1e6:.2f} Mbps, payload={payload_b}B -> L2={l2}B wire={wire}B, frames/s={fps:.1f}")
    print(f"wire rate={wire_bps/1e6:.2f} Mbps (VLAN+Ethernet+FCS+preamble+IFG)")
    for name, rate in (("100BASE-T1", 100e6), ("1000BASE-T1", 1000e6)):
        ser = wire * 8 / rate * 1e6
        one_hop = 2 * ser
        queued = 3 * ser + one_hop
        print(f"{name:11s}: utilization={wire_bps/rate*100:5.2f}%  serialization={ser:6.2f} us  store-fwd 1-hop>={one_hop:6.2f} us  +3 queued>={queued:6.2f} us")


def main() -> None:
    print("== 1. build / parse 802.1Q VLAN frame ==")
    payload = b"RADAR\x00\x01" + struct.pack(">4h", 10, -20, 30, -40)
    frame = build_vlan_frame(mac("02:00:00:00:00:01"), mac("02:00:00:00:00:02"), vid=100, pcp=5, payload=payload)
    info = parse_eth(frame)
    tci = (5 << 13) | 100
    print(f"payload={len(payload)}B  L2 frame={len(frame)}B  TCI=0x{tci:04X}  FCS=0x{info['fcs']:08X}")
    print(f"head hex: {frame[:22].hex()}  (dst6 src6 8100 TCI 88B5)")
    print(f"parse: dst={info['dst'].hex(':')} src={info['src'].hex(':')} tagged={info['tagged']} pcp={info['pcp']} dei={info['dei']} vid={info['vid']} inner=0x{info['inner_type']:04X} fcs_ok={info['fcs_ok']}")
    print(f"payload roundtrip={info['payload'] == payload}")

    bad = bytearray(frame)
    bad[20] ^= 0x01
    bad_info = parse_eth(bytes(bad))
    print(f"1-bit flip in payload: fcs_ok={bad_info['fcs_ok']} (MAC drops frame)")

    print("\n== 2. VLAN tag vs MTU / wire size ==")
    for tag, l2_hdr in (("untagged", 14), ("802.1Q", 18), ("802.1Q+QinQ", 22)):
        frame_len = l2_hdr + 1500 + 4
        print(f"{tag:12s}: L2={frame_len}B  wire(+preamble8+IFG12)={frame_len+20}B")
    untagged = build_vlan_frame(mac("02:00:00:00:00:01"), mac("02:00:00:00:00:02"), vid=100, pcp=5, payload=b"x" * 46, tagged=False)
    p = parse_eth(untagged)
    print(f"untagged frame parsed as VLAN? tagged={p['tagged']} ethertype=0x{p['ethertype']:04X}")

    bandwidth_latency()

    print("\n== 4. PCP -> traffic class mapping (example) ==")
    for pcp, traffic in ((5, "radar raw / video"), (6, "gPTP + control"), (0, "best effort diagnostics"), (7, "network control")):
        print(f"PCP={pcp} -> {traffic}")


if __name__ == "__main__":
    main()
