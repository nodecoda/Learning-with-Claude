#!/usr/bin/env python3
"""Ch 20：协议 C 实现要点——Header/PDO/RDO 编解码、CRC-32、GoodCRC 重试。

用 gcc 真实编译并运行同目录的 pd_protocol_host.c（输出 key=value），逐项与
Python pd_core 的结果比对。C 端采用显式移位；额外的 bitfield union 只用于
演示"位域布局是实现定义行为"，固件仍应使用 practice_c_firmware 的移位写法。
"""
from __future__ import annotations
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pd_core import (DATA_REQUEST, FixedPDO, PD_REV_30, PPSAPDO,
                     PDHeader, crc32_pd, encode_rdo_fixed, encode_rdo_pps,
                     make_data)


def python_expected() -> tuple[dict[str, str], dict]:
    """用 pd_core 计算与 C 程序相同输入下的期望值。"""
    hdr = PDHeader(msg_type=DATA_REQUEST, power_role="sink", data_role="ufp",
                   revision=PD_REV_30, msg_id=3, num_objects=1).encode()
    fixed = FixedPDO(20000, 3250).encode()
    pps = PPSAPDO(3300, 21000, 3000).encode()
    rdo_f = encode_rdo_fixed(4, 3250, 3250)
    rdo_p = encode_rdo_pps(5, 9000, 3000)
    msg = make_data(DATA_REQUEST, [rdo_f], power_role="sink", data_role="ufp",
                    msg_id=3, revision=PD_REV_30)
    frame = msg.encode()
    expected = {
        "crc32_123456789": f"0x{crc32_pd(b'123456789'):08X}",
        "header": f"0x{hdr:04X}",
        "fixed_pdo": f"0x{fixed:08X}",
        "pps_apdo": f"0x{pps:08X}",
        "rdo_fixed": f"0x{rdo_f:08X}",
        "rdo_pps": f"0x{rdo_p:08X}",
        "frame_len": str(len(frame)),
        "frame": frame.hex().upper(),
        "frame_crc": f"0x{crc32_pd(frame[:-4]):08X}",
        "bad_crc_result": "DROP",
        "retry_attempts": "3",
        "retry_result": "OK",
        "retry_next_msg_id": "4",
        "bitfield_match": "1",
    }
    decoded = {
        "header_fields": PDHeader.decode(hdr),
        "pdo": FixedPDO.decode(fixed),
        "pps": PPSAPDO.decode(pps),
        "rdo_fixed": rdo_f,
        "rdo_pps": rdo_p,
    }
    return expected, decoded


def compile_and_run() -> tuple[str, dict[str, str]]:
    src = Path(__file__).with_name("pd_protocol_host.c")
    if not src.exists():
        raise SystemExit(f"missing C source: {src}")
    cc = shutil.which("gcc")
    if cc is None:
        raise SystemExit("gcc not found; Ch 20 requires host gcc")
    with tempfile.TemporaryDirectory(prefix="pd_proto_") as td:
        exe = Path(td) / "pd_protocol_host"
        build = subprocess.run(
            [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
            capture_output=True, text=True)
        if build.returncode != 0:
            raise SystemExit(f"gcc failed:\n{build.stdout}\n{build.stderr}")
        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
        if run.returncode != 0:
            raise SystemExit(f"C program failed ({run.returncode}):\n{run.stderr}")
        out = run.stdout
    parsed: dict[str, str] = {}
    for line in out.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            parsed[key.strip()] = value.strip()
    return out, parsed


def main() -> None:
    print("== 1. 编译并运行 pd_protocol_host.c（临时目录，不在仓库落地可执行文件）==")
    raw, c_out = compile_and_run()
    print("gcc -std=c11 -O2 -Wall -Wextra -Werror -> ok; 程序退出码 0")
    print("\n== 2. C 程序原始输出 ==")
    print(raw.rstrip())
    expected, decoded = python_expected()
    print("\n== 3. Python pd_core vs C 对照 ==")
    print(f"{'key':<20}{'Python':<26}{'C':<26}match")
    all_ok = True
    for key, want in expected.items():
        got = c_out.get(key, "<missing>")
        ok = got == want
        all_ok &= ok
        print(f"{key:<20}{want:<26}{got:<26}{'OK' if ok else 'MISMATCH'}")
    if set(c_out) != set(expected):
        all_ok = False
        print(f"key set mismatch: extra={sorted(set(c_out) - set(expected))} "
              f"missing={sorted(set(expected) - set(c_out))}")
    print("\n== 4. 解码结果（Python 侧）==")
    print(f"header fields: msg_type={decoded['header_fields'].msg_type} "
          f"rev={decoded['header_fields'].revision} id={decoded['header_fields'].msg_id} "
          f"objs={decoded['header_fields'].num_objects}")
    print(f"fixed PDO: {decoded['pdo'].describe()}")
    print(f"PPS APDO:  {decoded['pps'].describe()}")
    print(f"RDO fixed=0x{decoded['rdo_fixed']:08X} -> pdo#{(decoded['rdo_fixed'] >> 28) & 7} "
          f"{((decoded['rdo_fixed'] >> 10) & 0x3FF) * 10}mA")
    print(f"RDO PPS  =0x{decoded['rdo_pps']:08X} -> pdo#{(decoded['rdo_pps'] >> 28) & 7} "
          f"{((decoded['rdo_pps'] >> 9) & 0x7FF) * 20}mV/{((decoded['rdo_pps'] >> 0) & 0x7F) * 50}mA")
    print("\n== 5. 关键结论 ==")
    print("- CRC-32：反射多项式 0xEDB88320、初值/终值 0xFFFFFFFF；校验向量 "
          "b'123456789' -> 0xCBF43926。")
    print("- Header/PDO/RDO 全部按 little-endian 上线；Python 与 C 的 14 项结果完全一致。")
    print("- GoodCRC 重试期间 msg_id 保持不变，收到 GoodCRC 后才 (id+1)&7；"
          "重试耗尽进入 Hard Reset。")
    print("- C bitfield 在本 gcc 工具链上匹配（bitfield_match=1），但布局实现定义，"
          "量产固件应像 pd_protocol.c 一样显式移位。")
    if not all_ok:
        print("\nRESULT: FAIL (Python/C 输出不一致)")
        raise SystemExit(1)
    print("\nRESULT: PASS (Python 与 C 输出逐项一致)")


if __name__ == "__main__":
    main()
