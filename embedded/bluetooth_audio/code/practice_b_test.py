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
FW_DIR = CODE_DIR / "practice_b_firmware"
BUILD_DIR = FW_DIR / "build"
NORMAL_ELF = BUILD_DIR / "node_fw.elf"
FAULT_ELF = BUILD_DIR / "node_fw_fault.elf"
QEMU = shutil.which("qemu-system-arm") or "qemu-system-arm"
ARM_GCC = shutil.which("arm-none-eabi-gcc") or "arm-none-eabi-gcc"


def _run(elf: Path, marker: str, timeout_s: float = 8.0) -> str:
    proc = subprocess.Popen(
        [QEMU, "-M", "mps2-an385", "-nographic", "-kernel", str(elf)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if sel.select(0.05):
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    chunk = b""
                if chunk:
                    buf.extend(chunk)
                    if marker.encode() in buf:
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
        sel.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=1.0)
        proc.stdout.close()
    text = buf.decode(errors="replace")
    assert marker in text, f"marker {marker!r} not seen; output:\n{text}"
    return text


@pytest.fixture(scope="module")
def built() -> tuple[Path, Path]:
    assert shutil.which("arm-none-eabi-gcc") or Path(ARM_GCC).exists()
    assert shutil.which("qemu-system-arm") or Path(QEMU).exists()
    p = subprocess.run(["make", "-C", str(FW_DIR), "all"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stdout + p.stderr
    return NORMAL_ELF, FAULT_ELF


@pytest.fixture(scope="module")
def normal(built: tuple[Path, Path]) -> str:
    return _run(built[0], "dtc=0\n")


@pytest.fixture(scope="module")
def fault(built: tuple[Path, Path]) -> str:
    return _run(built[1], "reason=SENSOR_I2C_TIMEOUT\n")


def test_boot_and_post(normal: str) -> None:
    assert "[BOOT] bt-node mps2-an385 reset ok" in normal
    assert "[POST] clock=OK sram=OK sensor=OK" in normal
    m = re.search(r"mock=0x([0-9A-F]{8})", normal)
    assert m and 0x20000000 <= int(m.group(1), 16) <= 0x20400000


def test_ble_adv_and_connect(normal: str) -> None:
    assert "[BLE] ADV ch=37,38,39 addr=C1B2A3B4C5D6 interval_ms=100" in normal
    assert "[BLE] CONNECT interval_ms=30 mtu=247" in normal


def test_sensor_notify_timeline(normal: str) -> None:
    sensors = re.findall(r"^\[SENSOR\] t=(\d+) temp_mc=(\d+) batt_mv=(\d+)$", normal, re.M)
    notifies = re.findall(r"^\[BLE\] NOTIFY seq=(\d+) temp_mc=(\d+) batt_mv=(\d+)$", normal, re.M)
    assert len(sensors) == 3 and len(notifies) == 3
    assert [int(s[0]) for s in sensors] == [120, 140, 160]
    assert [int(s[1]) for s in sensors] == [25000, 25100, 25200]
    assert [int(s[2]) for s in sensors] == [3900, 3895, 3890]
    assert [int(n[0]) for n in notifies] == [0, 1, 2]


def test_done_and_watchdog(normal: str) -> None:
    m = re.search(r"^\[DONE\] (.+)$", normal, re.M)
    assert m, normal
    kv = dict(tok.split("=", 1) for tok in m.group(1).split())
    assert kv["adv"] == "1" and kv["connect"] == "1" and kv["notify"] == "3"
    assert kv["errors"] == "0" and kv["dtc"] == "0"
    assert int(kv["wdg_services"]) > 0


def test_fault_injection_safe_state(fault: str) -> None:
    assert "[FAULT] code=0x00000001 name=SENSOR_I2C_TIMEOUT" in fault
    assert "[SAFE_STATE] radio=off led=red reason=SENSOR_I2C_TIMEOUT" in fault
    assert "[DONE]" not in fault
    assert "[BLE] ADV" not in fault


def test_deterministic(built: tuple[Path, Path], normal: str) -> None:
    again = _run(built[0], "dtc=0\n")
    assert re.findall(r"^\[SENSOR\].*$", normal, re.M) == re.findall(r"^\[SENSOR\].*$", again, re.M)
