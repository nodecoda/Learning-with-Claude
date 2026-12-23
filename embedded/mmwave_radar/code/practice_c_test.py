"""Practice C 测试：MPS2-AN385 裸机雷达固件（正常 + RF PLL 故障注入）。

跑法：
    .scratch/radar-env/bin/python -m pytest embedded/mmwave_radar/code/practice_c_test.py -v
"""
from __future__ import annotations

import os
import re
import selectors
import shutil
import subprocess
import time
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent
FW_DIR = CODE_DIR / "practice_c_firmware"
BUILD_DIR = FW_DIR / "build"
NORMAL_ELF = BUILD_DIR / "radar_fw.elf"
FAULT_ELF = BUILD_DIR / "radar_fw_fault.elf"

QEMU = shutil.which("qemu-system-arm") or "qemu-system-arm"
ARM_GCC = shutil.which("arm-none-eabi-gcc") or "arm-none-eabi-gcc"

DET_RE = re.compile(
    r"^\[DET\] frame=(\d+) bin=(\d+) range_mm=(\d+) power_q24=(\d+)$", re.MULTILINE
)
FRAME_RE = re.compile(
    r"^\[FRAME\] frame=(\d+) peaks=(\d+) halves=(\d+) dma_drops=(\d+) wdg_fault=(\d+)$",
    re.MULTILINE,
)


def _run_firmware(elf: Path, done_marker: str, timeout_s: float = 8.0) -> str:
    """启动 QEMU 读 UART 输出，看到最终行标记后主动 terminate，避免超时消息。"""
    cmd = [QEMU, "-M", "mps2-an385", "-nographic", "-kernel", str(elf)]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    selector = selectors.DefaultSelector()
    selector.register(fd, selectors.EVENT_READ)
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            events = selector.select(0.05)
            if events:
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    chunk = b""
                if chunk:
                    buf.extend(chunk)
                    if done_marker.encode() in buf:
                        break
                elif proc.poll() is not None:
                    break
            elif proc.poll() is not None:
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    chunk = b""
                if chunk:
                    buf.extend(chunk)
                    continue
                break
    finally:
        selector.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
        proc.stdout.close()

    text = buf.decode("utf-8", errors="replace")
    assert done_marker in text, (
        f"marker {done_marker!r} not seen within {timeout_s}s; output:\n{text}"
    )
    return text


@pytest.fixture(scope="module")
def built_firmware() -> tuple[Path, Path]:
    assert shutil.which("arm-none-eabi-gcc") or Path(ARM_GCC).exists(), (
        "arm-none-eabi-gcc not found"
    )
    assert shutil.which("qemu-system-arm") or Path(QEMU).exists(), (
        "qemu-system-arm not found"
    )
    proc = subprocess.run(
        ["make", "-C", str(FW_DIR), "all"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"make failed:\n{proc.stdout}\n{proc.stderr}"
    assert NORMAL_ELF.is_file() and NORMAL_ELF.stat().st_size > 0
    assert FAULT_ELF.is_file() and FAULT_ELF.stat().st_size > 0
    return NORMAL_ELF, FAULT_ELF


@pytest.fixture(scope="module")
def normal_output(built_firmware: tuple[Path, Path]) -> str:
    return _run_firmware(built_firmware[0], "dtc=0\n")


@pytest.fixture(scope="module")
def fault_output(built_firmware: tuple[Path, Path]) -> str:
    return _run_firmware(built_firmware[1], "reason=RF_PLL_LOCK_TIMEOUT\n")


def test_normal_boot_and_post(normal_output: str) -> None:
    assert "[BOOT] mps2-an385 reset ok" in normal_output
    m = re.search(r"mock_regs=0x([0-9A-Fa-f]+)", normal_output)
    assert m is not None, normal_output
    addr = int(m.group(1), 16)
    assert 0x20000000 <= addr < 0x20400000, f"mock regs not in data SRAM: 0x{addr:08X}"
    assert "[POST] clock=OK sram=OK spi_crc=OK spi_badcrc=NACK" in normal_output


def test_spi_config_and_pll_lock(normal_output: str) -> None:
    assert (
        "[SPI] chip_id=0x00001630 profile=0x00400801 "
        "frame_cfg=0x00140100 readback=OK"
    ) in normal_output
    assert "[RF] init=OK pll_lock=OK" in normal_output
    assert "[SAFE_STATE]" not in normal_output
    assert "[DTC]" not in normal_output


def test_fixed_point_range_detection(normal_output: str) -> None:
    rows = [tuple(map(int, m.groups())) for m in DET_RE.finditer(normal_output)]
    assert len(rows) == 6, rows
    by_frame: dict[int, list[tuple[int, int, int]]] = {}
    for frame, bin_idx, range_mm, power_q24 in rows:
        by_frame.setdefault(frame, []).append((bin_idx, range_mm, power_q24))
    assert set(by_frame) == {1, 2, 3}
    for frame in (1, 2, 3):
        dets = by_frame[frame]
        assert [d[0] for d in dets] == [10, 27], (frame, dets)
        assert [d[1] for d in dets] == [2340, 6318], (frame, dets)
        assert all(d[2] >= 9_000_000 for d in dets), (frame, dets)
        assert dets[0][2] > dets[1][2], "target at bin 10 should be stronger"

    frames = [tuple(map(int, m.groups())) for m in FRAME_RE.finditer(normal_output)]
    assert len(frames) == 3, frames
    for expected_idx, (frame, peaks, halves, drops, wdg_fault) in enumerate(frames, 1):
        assert (frame, peaks, halves, drops, wdg_fault) == (expected_idx, 2, 2, 0, 0)


def test_dma_pingpong_watchdog_and_completion(normal_output: str) -> None:
    assert normal_output.count("[ACQ] frame=") == 3
    assert "[ACQ] frame=1 samples=512 halves=2" in normal_output
    m = re.search(r"^\[DONE\] (.+)$", normal_output, re.MULTILINE)
    assert m is not None, normal_output
    kv = dict(tok.split("=", 1) for tok in m.group(1).split())
    assert kv["frames"] == "3"
    assert kv["peaks"] == "6"
    assert kv["ht_events"] == "3"
    assert kv["tc_events"] == "3"
    assert kv["dma_drops"] == "0"
    assert kv["wdg_fault"] == "0"
    assert int(kv["wdg_services"]) > 0
    assert kv["dtc"] == "0"


def test_fault_injection_dtc_and_safe_state(fault_output: str) -> None:
    assert "[BOOT] mps2-an385 reset ok" in fault_output
    assert "[POST] clock=OK sram=OK spi_crc=OK spi_badcrc=NACK" in fault_output
    assert "[SPI] chip_id=0x00001630" in fault_output
    assert (
        "[FAULT] code=0x00000001 name=RF_PLL_LOCK_TIMEOUT waited_ms=50"
        in fault_output
    )
    assert (
        "[DTC] code=0x00000001 name=RF_PLL_LOCK_TIMEOUT status=0x00000009"
        in fault_output
    )
    assert (
        "[SAFE_STATE] rf_en=0 tx_inhibit=1 dma=0 reason=RF_PLL_LOCK_TIMEOUT"
        in fault_output
    )
    assert "[DET]" not in fault_output
    assert "[DONE]" not in fault_output


def test_normal_and_fault_are_distinct_and_deterministic(
    built_firmware: tuple[Path, Path], normal_output: str, fault_output: str
) -> None:
    for marker in ("[FAULT]", "[DTC]", "[SAFE_STATE]"):
        assert marker not in normal_output
    for marker in ("[ACQ]", "[DET]", "[DONE]", "[FRAME]"):
        assert marker not in fault_output

    second = _run_firmware(built_firmware[0], "dtc=0\n")
    assert DET_RE.findall(normal_output) == DET_RE.findall(second)
    assert len(DET_RE.findall(second)) == 6
