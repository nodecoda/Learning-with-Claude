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
NORMAL_ELF = BUILD_DIR / "pd_src.elf"
OVP_ELF = BUILD_DIR / "pd_src_ovp.elf"
I2C_ELF = BUILD_DIR / "pd_src_i2c.elf"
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
def built() -> tuple[Path, Path, Path]:
    assert shutil.which("arm-none-eabi-gcc") or Path(ARM_GCC).exists()
    assert shutil.which("qemu-system-arm") or Path(QEMU).exists()
    p = subprocess.run(["make", "-C", str(FW_DIR), "all"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stdout + p.stderr
    return NORMAL_ELF, OVP_ELF, I2C_ELF


@pytest.fixture(scope="module")
def normal(built: tuple[Path, Path, Path]) -> str:
    return _run(built[0], "contract=pps5 vbus=9000mV ibus=3000mA\n")


@pytest.fixture(scope="module")
def ovp(built: tuple[Path, Path, Path]) -> str:
    return _run(built[1], "reason=OVP\n")


@pytest.fixture(scope="module")
def i2c(built: tuple[Path, Path, Path]) -> str:
    return _run(built[2], "reason=TCPC_I2C_TIMEOUT\n")


def test_boot_and_post(normal: str) -> None:
    assert "[BOOT] pd-src mps2-an385 reset ok" in normal
    assert "[POST] clock=OK sram=OK tcpc=OK" in normal
    assert "[ADC] vbus=20000mV ibus=3250mA temp=45C" in normal


def test_source_capabilities_and_fixed_request(normal: str) -> None:
    assert "[PD] TX Source_Capabilities id=0 objs=5 crc=0xFB73623B" in normal
    assert "[PD] RX Request id=0 pdo=4 fixed 20000mV/3250mA" in normal
    assert "[PD] TX Accept id=1 objs=0 crc=0x5DFAAC6F" in normal
    assert "[PD] TX PS_RDY id=2 objs=0 crc=0xC9EEFD1F" in normal
    assert "[PD] PS_RDY vbus=20000mV ibus=3250mA kind=fixed" in normal


def test_pps_transition(normal: str) -> None:
    assert "[PD] RX Request id=1 pdo=5 pps 9000mV/3000mA" in normal
    assert "[PD] PS_RDY vbus=9000mV ibus=3000mA kind=pps" in normal
    assert "[DONE] tx=5 rx=2 errors=0" in normal
    assert "contract=pps5 vbus=9000mV ibus=3000mA" in normal


def test_done_counters_and_watchdog(normal: str) -> None:
    m = re.search(r"wdg_services=(\d+)", normal)
    assert m and int(m.group(1)) > 0


def test_ovp_fault_injection(ovp: str) -> None:
    assert "[FAULT] code=0x00000002 name=OVP" in ovp
    assert "[SAFE_STATE] vbus=off reason=OVP" in ovp
    assert "[DONE]" not in ovp


def test_i2c_fault_injection(i2c: str) -> None:
    assert "[POST] clock=FAIL sram=OK tcpc=FAIL" in i2c
    assert "[FAULT] code=0x00000001 name=TCPC_I2C_TIMEOUT" in i2c
    assert "[SAFE_STATE] vbus=off reason=TCPC_I2C_TIMEOUT" in i2c
    assert "[DONE]" not in i2c


def test_deterministic(built: tuple[Path, Path, Path], normal: str) -> None:
    again = _run(built[0], "contract=pps5 vbus=9000mV ibus=3000mA\n")
    assert re.findall(r"^\[PD\].*$", normal, re.M) == re.findall(r"^\[PD\].*$", again, re.M)
