"""Ch 26 DoIP（ISO 13400-2）与 SOME/IP / SOME/IP-SD：构造、解析、TCP loopback 与边界用例。

所有 IP 地址与端口为演示值；真实车载网络需要按项目规范配置 VLAN、IP、多播与 TLS。
"""
from __future__ import annotations

import socket
import struct
import threading
import time

DOIP_PORT = 13400
SD_PORT = 30490
SD_MULTICAST = "224.224.224.245"
MAX_DOIP_PAYLOAD = 16 * 1024 * 1024

DOIP_TYPES = {
    0x0001: "VehicleIdentificationRequest",
    0x0002: "VehicleIdentificationRequestWithEID",
    0x0003: "VehicleIdentificationRequestWithVIN",
    0x0004: "VehicleAnnouncement/Response",
    0x0005: "RoutingActivationRequest",
    0x0006: "RoutingActivationResponse",
    0x0007: "AliveCheckRequest",
    0x0008: "AliveCheckResponse",
    0x8001: "DiagnosticMessage",
    0x8002: "DiagnosticMessagePositiveAck",
    0x8003: "DiagnosticMessageNegativeAck",
}


class DoIpError(ValueError):
    pass


class SomeIpError(ValueError):
    pass


# ===================== DoIP =====================
def doip_pack(payload_type: int, payload: bytes = b"") -> bytes:
    """DoIP generic header: version(1) inverse(1) payload type(2) payload length(4) + payload, 大端。"""
    return struct.pack(">BBHI", 0x02, 0xFD, payload_type, len(payload)) + payload


def doip_parse(data: bytes) -> dict:
    if len(data) < 8:
        raise DoIpError(f"frame too short: {len(data)}B")
    version, inverse, ptype, length = struct.unpack(">BBHI", data[:8])
    if version != 0x02 or inverse != 0xFD:
        raise DoIpError(f"protocol version/inverse mismatch: {version:02X} {inverse:02X}")
    if length > MAX_DOIP_PAYLOAD:
        raise DoIpError(f"payload length too large: {length}")
    if len(data) != 8 + length:
        raise DoIpError(f"length mismatch: header={length} actual_payload={len(data)-8}")
    return {
        "version": version,
        "payload_type": ptype,
        "type_name": DOIP_TYPES.get(ptype, f"Unknown(0x{ptype:04X})"),
        "length": length,
        "payload": data[8:],
    }


def doip_vehicle_id_request() -> bytes:
    return doip_pack(0x0001)


def doip_vehicle_announcement(vin: bytes, eid: bytes, gid: bytes, further_action: int = 0x00, sync_status: int = 0x00) -> bytes:
    if len(vin) != 17 or len(eid) != 6 or len(gid) != 6:
        raise DoIpError("VIN must be 17B, EID/GID 6B")
    payload = vin + eid + gid + bytes([further_action, sync_status])
    return doip_pack(0x0004, payload)


def parse_vehicle_announcement(payload: bytes) -> dict:
    if len(payload) < 31:
        raise DoIpError("vehicle announcement payload < 31B")
    return {
        "vin": payload[0:17].decode("ascii", errors="replace"),
        "eid": payload[17:23].hex(" "),
        "gid": payload[23:29].hex(" "),
        "further_action": payload[29],
        "sync_status": payload[30],
    }


def doip_routing_activation_request(source_addr: int, activation_type: int = 0x00) -> bytes:
    # 2010 形式：source(2) + activation type(1) + reserved(4)；OEM 特定激活类型会追加 4B
    payload = struct.pack(">HB", source_addr, activation_type) + b"\x00" * 4
    return doip_pack(0x0005, payload)


def doip_routing_activation_response(tester_addr: int, entity_addr: int, code: int = 0x10) -> bytes:
    payload = struct.pack(">HHB", tester_addr, entity_addr, code) + b"\x00" * 4 + b"\x00" * 4
    return doip_pack(0x0006, payload)


def doip_diag_message(source_addr: int, target_addr: int, uds: bytes) -> bytes:
    return doip_pack(0x8001, struct.pack(">HH", source_addr, target_addr) + uds)


def doip_diag_ack(pos: bool, source_addr: int, target_addr: int, code: int = 0x00) -> bytes:
    return doip_pack(0x8002 if pos else 0x8003, struct.pack(">HHB", source_addr, target_addr, code))


def parse_diag_message(payload: bytes) -> dict:
    if len(payload) < 4:
        raise DoIpError("diagnostic message payload < 4B")
    source, target = struct.unpack(">HH", payload[:4])
    return {"source": source, "target": target, "uds": payload[4:]}


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"socket closed with {n-len(buf)} bytes missing")
        buf.extend(chunk)
    return bytes(buf)


def recv_doip_frame(sock: socket.socket) -> bytes:
    """TCP 是字节流：先读满 8B 头，再按 length 读满 payload。"""
    header = recv_exact(sock, 8)
    (length,) = struct.unpack(">I", header[4:8])
    if length > MAX_DOIP_PAYLOAD:
        raise DoIpError(f"payload length too large: {length}")
    return header + (recv_exact(sock, length) if length else b"")


def demo_doip_headers() -> None:
    print("== DoIP header / UDP 消息构造与解析 ==")
    req = doip_vehicle_id_request()
    print(f"vehicle id request: {req.hex(' ')} -> {doip_parse(req)['type_name']} len=0")
    vin = b"LSVAM4187C2184321"
    ann = doip_vehicle_announcement(vin, bytes.fromhex("001122334455"), bytes.fromhex("66778899AABB"))
    parsed = doip_parse(ann)
    print(f"announcement frame len={len(ann)} type={parsed['type_name']} payload_len={parsed['length']}")
    print(f"  parsed: {parse_vehicle_announcement(parsed['payload'])}")
    ra = doip_routing_activation_request(0x0E80)
    print(f"routing activation req ({len(ra)}B): {ra.hex(' ')}")

    bad_inv = bytearray(req)
    bad_inv[1] = 0x00
    try:
        doip_parse(bytes(bad_inv))
    except DoIpError as exc:
        print(f"bad inverse byte: {exc}")
    try:
        doip_parse(ann[:-1])
    except DoIpError as exc:
        print(f"truncated frame: {exc}")
    # 用错字节序读 length：32 -> 0x20000000
    wrong_len = struct.unpack("<I", ann[4:8])[0]
    print(f"little-endian length would read {wrong_len} (>16MiB guard -> reject)")


def demo_doip_tcp() -> None:
    print("\n== DoIP over TCP loopback（临时端口；标准端口 13400/TCP）==")
    tester, radar = 0x0E80, 0x2001
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    seen: dict[str, object] = {}

    def server() -> None:
        try:
            conn, _ = srv.accept()
            with conn:
                act = doip_parse(recv_doip_frame(conn))
                seen["act"] = act
                src, atype = struct.unpack(">HB", act["payload"][:3])
                seen["src"], seen["atype"] = src, atype
                conn.sendall(doip_routing_activation_response(tester, radar, 0x10))

                diag = doip_parse(recv_doip_frame(conn))
                dm = parse_diag_message(diag["payload"])
                seen["diag"] = dm
                conn.sendall(doip_diag_ack(True, dm["source"], dm["target"], 0x00))
                uds_resp = b"\x62\xF1\x90" + vin
                conn.sendall(doip_diag_message(radar, tester, uds_resp))
        except Exception as exc:  # noqa: BLE001
            seen["error"] = f"{type(exc).__name__}: {exc}"

    th = threading.Thread(target=server, daemon=True)
    th.start()
    client = socket.create_connection(("127.0.0.1", port), timeout=2.0)
    try:
        ra = doip_routing_activation_request(tester, 0x00)
        # 故意切成 5B + 剩余：验证接收端按 8B 头 + length 重组 TCP 流
        client.sendall(ra[:5])
        time.sleep(0.01)
        client.sendall(ra[5:])
        print(f"sent routing activation in 2 TCP writes ({len(ra[:5])}B+{len(ra)-5}B)")
        act_resp = doip_parse(recv_doip_frame(client))
        t, e, code = struct.unpack(">HHB", act_resp["payload"][:5])
        print(f"routing activation response: tester=0x{t:04X} entity=0x{e:04X} code=0x{code:02X}")

        diag = doip_diag_message(tester, radar, b"\x22\xF1\x90")
        client.sendall(diag)
        ack = doip_parse(recv_doip_frame(client))
        a_src, a_tgt, a_code = struct.unpack(">HHB", ack["payload"][:5])
        print(f"ack: {ack['type_name']} sa=0x{a_src:04X} ta=0x{a_tgt:04X} code=0x{a_code:02X}")

        resp = doip_parse(recv_doip_frame(client))
        rm = parse_diag_message(resp["payload"])
        print(
            f"diag resp: {resp['type_name']} src=0x{rm['source']:04X} tgt=0x{rm['target']:04X} "
            f"uds={rm['uds'][:3].hex(' ')}... ({len(rm['uds'])}B)"
        )
    finally:
        client.close()
        th.join(timeout=2.0)
        srv.close()
    print(f"server parsed: activation_src=0x{seen.get('src', 0):04X} atype=0x{seen.get('atype', 0):02X} "
          f"diag_uds={seen.get('diag', {}).get('uds', b'').hex(' ')}")  # type: ignore[union-attr]
    if "error" in seen:
        raise RuntimeError(seen["error"])


# ===================== SOME/IP =====================
SOMEIP_TYPES = {0x00: "REQUEST", 0x01: "REQUEST_NO_RETURN", 0x02: "NOTIFICATION", 0x80: "RESPONSE", 0x81: "ERROR"}
SOMEIP_RETURNS = {0x00: "OK", 0x01: "Not OK", 0x02: "UnknownService", 0x03: "UnknownMethod", 0x04: "NotReady"}


def someip_pack(
    message_id: int,
    request_id: int,
    msg_type: int,
    payload: bytes = b"",
    *,
    proto_ver: int = 0x01,
    iface_ver: int = 0x01,
    return_code: int = 0x00,
) -> bytes:
    length = 8 + len(payload)  # Request ID(4)+Proto/Iface/Type/Return(4)+payload
    return (
        struct.pack(">IIIBBBB", message_id, length, request_id, proto_ver, iface_ver, msg_type, return_code)
        + payload
    )


def someip_parse(data: bytes) -> dict:
    if len(data) < 16:
        raise SomeIpError(f"message too short: {len(data)}B")
    message_id, length, request_id, proto, iface, mtype, ret = struct.unpack(">IIIBBBB", data[:16])
    if length < 8 or len(data) != 8 + length:
        raise SomeIpError(f"length mismatch: header length={length}, total={len(data)}B")
    if proto != 0x01:
        raise SomeIpError(f"unsupported protocol version 0x{proto:02X}")
    if mtype not in SOMEIP_TYPES:
        raise SomeIpError(f"unknown message type 0x{mtype:02X}")
    return {
        "message_id": message_id,
        "service_id": message_id >> 16,
        "method_id": message_id & 0xFFFF,
        "length": length,
        "request_id": request_id,
        "client_id": request_id >> 16,
        "session_id": request_id & 0xFFFF,
        "proto": proto,
        "iface": iface,
        "msg_type": mtype,
        "type_name": SOMEIP_TYPES[mtype],
        "return_code": ret,
        "return_name": SOMEIP_RETURNS.get(ret, f"0x{ret:02X}"),
        "payload": data[16:],
    }


def encode_radar_target(target_id: int, distance_m: float, azimuth_deg: float, velocity_mps: float, flags: int) -> bytes:
    # 大端、紧凑序列化：uint16 + float32 + int16(0.01deg) + int16(0.01m/s) + uint8 = 11B
    return struct.pack(
        ">HfhhB",
        target_id,
        distance_m,
        int(round(azimuth_deg * 100)),
        int(round(velocity_mps * 100)),
        flags,
    )


def decode_radar_target(payload: bytes) -> dict:
    if len(payload) != 11:
        raise SomeIpError(f"radar target payload must be 11B, got {len(payload)}")
    tid, dist, az, vel, flags = struct.unpack(">HfhhB", payload)
    return {"target_id": tid, "distance_m": dist, "azimuth_deg": az / 100.0, "velocity_mps": vel / 100.0, "flags": flags}


def someip_sd_build_offer(
    service_id: int,
    instance_id: int,
    major: int,
    minor: int,
    ttl_s: int,
    ip: str,
    port: int,
    l4_proto: int = 0x11,
) -> bytes:
    """构建一个 OfferService（type=0x01）+ IPv4 Endpoint option（type=0x04）的 SD 通知。"""
    if not 0 <= ttl_s <= 0xFFFFFF:
        raise SomeIpError("TTL out of 24-bit range")
    offer = (
        bytes([0x01, 0x00, 0x00, 0x10])  # type, idx1st, idx2nd, #options(高 4 位=1)
        + struct.pack(">HHB", service_id, instance_id, major)
        + ttl_s.to_bytes(3, "big")
        + struct.pack(">I", minor)
    )
    ipv4 = socket.inet_aton(ip)
    option = bytes([0x09, 0x04, 0x00]) + ipv4 + bytes([0x00, l4_proto]) + struct.pack(">H", port)
    sd_payload = (
        bytes([0xC0, 0x00, 0x00, 0x00])  # flags: reboot(0x80)+unicast(0x40), 3B reserved
        + struct.pack(">I", len(offer))
        + offer
        + struct.pack(">I", len(option))
        + option
    )
    return someip_pack(0xFFFF8100, 0x00000000, 0x02, sd_payload)


def someip_sd_parse(sd_payload: bytes) -> dict:
    if len(sd_payload) < 12:
        raise SomeIpError("SD payload too short")
    flags = sd_payload[0]
    (entries_len,) = struct.unpack(">I", sd_payload[4:8])
    entries = sd_payload[8 : 8 + entries_len]
    off = 8 + entries_len
    if len(entries) % 16 != 0:
        raise SomeIpError("SD entries length not multiple of 16")
    (options_len,) = struct.unpack(">I", sd_payload[off : off + 4])
    options = sd_payload[off + 4 : off + 4 + options_len]
    offers = []
    for i in range(0, len(entries), 16):
        e = entries[i : i + 16]
        etype = e[0]
        nopts = e[3]
        if etype == 0x01:
            service_id, instance_id, major = struct.unpack(">HHB", e[4:9])
            ttl = int.from_bytes(e[9:12], "big")
            minor = struct.unpack(">I", e[12:16])[0]
            offers.append(
                {
                    "type": "OfferService",
                    "service_id": service_id,
                    "instance_id": instance_id,
                    "major": major,
                    "minor": minor,
                    "ttl_s": ttl,
                    "first_options": nopts >> 4,
                    "second_options": nopts & 0x0F,
                }
            )
    endpoints = []
    pos = 0
    while pos + 2 <= len(options):
        olen, otype = options[pos], options[pos + 1]
        opt = options[pos + 2 : pos + 2 + olen]
        if otype == 0x04 and len(opt) >= 9:
            endpoints.append(
                {
                    "ip": socket.inet_ntoa(opt[1:5]),
                    "proto": "UDP" if opt[6] == 0x11 else ("TCP" if opt[6] == 0x06 else f"0x{opt[6]:02X}"),
                    "port": struct.unpack(">H", opt[7:9])[0],
                }
            )
        pos += 2 + olen
    return {"flags": flags, "reboot": bool(flags & 0x80), "unicast": bool(flags & 0x40), "offers": offers, "endpoints": endpoints}


def demo_someip() -> None:
    print("\n== SOME/IP method request / response / error ==")
    service, method = 0x1234, 0x0001
    client_id, session_id = 0x0001, 0x0001
    target_payload = encode_radar_target(7, 12.5, -3.25, 2.10, 0x05)
    req = someip_pack((service << 16) | method, (client_id << 16) | session_id, 0x00, target_payload)
    print(f"request bytes ({len(req)}B): {req.hex(' ')}")
    parsed = someip_parse(req)
    print(
        f"parsed: service=0x{parsed['service_id']:04X} method=0x{parsed['method_id']:04X} "
        f"client=0x{parsed['client_id']:04X} session=0x{parsed['session_id']:04X} "
        f"type={parsed['type_name']} length={parsed['length']} (=8+{len(target_payload)})"
    )
    t = decode_radar_target(parsed["payload"])
    print(
        f"target: id={t['target_id']} dist={t['distance_m']:.2f}m az={t['azimuth_deg']:.2f}deg "
        f"vel={t['velocity_mps']:.2f}m/s flags=0x{t['flags']:02X}"
    )

    resp = someip_pack(
        (service << 16) | method,
        (client_id << 16) | session_id,
        0x80,
        encode_radar_target(7, 12.51, -3.24, 2.12, 0x05),
    )
    rp = someip_parse(resp)
    rt = decode_radar_target(rp["payload"])
    print(
        f"response: type={rp['type_name']} return=0x{rp['return_code']:02X}({rp['return_name']}) "
        f"target id={rt['target_id']} dist={rt['distance_m']:.2f}m vel={rt['velocity_mps']:.2f}m/s"
    )

    err = someip_pack((service << 16) | 0x0099, (client_id << 16) | 0x0002, 0x81, b"", return_code=0x03)
    ep = someip_parse(err)
    print(f"error: type={ep['type_name']} return=0x{ep['return_code']:02X}({ep['return_name']}) payload={len(ep['payload'])}B")

    try:
        someip_parse(req[:-1])
    except SomeIpError as exc:
        print(f"truncated message: {exc}")
    raw_dist = target_payload[2:6]
    good = struct.unpack(">f", raw_dist)[0]
    bad = struct.unpack("<f", raw_dist)[0]
    print(f"byte order: big-endian float32={good:.2f} vs little-endian misread={bad:.3e}")


def demo_sd() -> None:
    print(f"\n== SOME/IP-SD OfferService（UDP {SD_PORT} 多播 {SD_MULTICAST}）==")
    frame = someip_sd_build_offer(0x1234, 0x0001, 1, 0, 3, "192.168.1.10", 30501)
    hdr = someip_parse(frame)
    print(f"sd frame len={len(frame)} service=0x{hdr['service_id']:04X} method=0x{hdr['method_id']:04X} type={hdr['type_name']}")
    print(f"sd payload hex: {frame[16:].hex(' ')}")
    sd = someip_sd_parse(hdr["payload"])
    print(f"parsed: flags=0x{sd['flags']:02X} reboot={sd['reboot']} unicast={sd['unicast']}")
    for o in sd["offers"]:
        print(f"  offer: service=0x{o['service_id']:04X} instance=0x{o['instance_id']:04X} major={o['major']} minor={o['minor']} ttl={o['ttl_s']}s options={o['first_options']}/{o['second_options']}")
    for ep in sd["endpoints"]:
        print(f"  endpoint: {ep['proto']} {ep['ip']}:{ep['port']}")


vin = b"LSVAM4187C2184321"


def main() -> None:
    demo_doip_headers()
    demo_doip_tcp()
    demo_someip()
    demo_sd()


if __name__ == "__main__":
    main()
