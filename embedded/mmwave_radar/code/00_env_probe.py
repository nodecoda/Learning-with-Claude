"""Ch 00 环境探针：Python/NumPy/FFT、host gcc、python-can 虚拟总线与第一帧数据。"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import can
import numpy as np

C = 299_792_458.0  # 光速 m/s


def probe_python() -> None:
    print("== Python / NumPy ==")
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    print(f"platform: {platform.platform()}")
    print(f"numpy: {np.__version__}")
    print(f"python-can: {can.__version__}")

    n = 64
    k = 7
    tone = np.exp(2j * np.pi * k * np.arange(n) / n)
    spec = np.fft.fft(tone)
    peak = int(np.argmax(np.abs(spec)))
    back = np.fft.ifft(spec)
    err = float(np.max(np.abs(back - tone)))
    print(f"fft_selfcheck: peak_bin={peak} peak_mag={abs(spec[peak]):.1f} roundtrip_err={err:.2e}")


def probe_gcc() -> bool:
    print("== host gcc ==")
    gcc = shutil.which("gcc")
    if gcc is None:
        print("gcc: NOT FOUND (guided)")
        return False
    ver = subprocess.run([gcc, "--version"], capture_output=True, text=True, check=True)
    print(f"gcc: {ver.stdout.splitlines()[0]}")
    source = '#include <stdio.h>\nint main(void) { printf("gcc_host_ok %d\\n", 6 * 7); return 0; }\n'
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe.c"
        exe = Path(td) / "probe"
        src.write_text(source, encoding="utf-8")
        subprocess.run([gcc, "-std=c11", "-O2", "-Wall", "-Wextra", "-o", str(exe), str(src)], check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        print(f"gcc_run: {out.stdout.strip()}")
    return True


def probe_virtual_can() -> None:
    print("== python-can virtual bus ==")
    bus_a = can.Bus(interface="virtual", channel="radar_virtual")
    bus_b = can.Bus(interface="virtual", channel="radar_virtual")
    try:
        frame = can.Message(
            arbitration_id=0x1F0,
            data=bytes([0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
            is_extended_id=False,
        )
        bus_a.send(frame)
        rx = bus_b.recv(timeout=1.0)
        if rx is None:
            print("virtual_roundtrip: FAILED (timeout)")
            return
        print(
            f"virtual_tx: id=0x{frame.arbitration_id:03X} dlc={frame.dlc} data={frame.data.hex()}"
        )
        print(
            f"virtual_rx: id=0x{rx.arbitration_id:03X} dlc={rx.dlc} data={rx.data.hex()} "
            f"match={rx.arbitration_id == frame.arbitration_id and rx.data == frame.data}"
        )
    finally:
        bus_a.shutdown()
        bus_b.shutdown()


def probe_optional_tools() -> None:
    print("== embedded toolchain (optional) ==")
    arm = shutil.which("arm-none-eabi-gcc")
    qemu = shutil.which("qemu-system-arm")
    print(f"arm-none-eabi-gcc: {arm if arm else 'NOT FOUND (guided)'}")
    if arm:
        ver = subprocess.run([arm, "--version"], capture_output=True, text=True, check=True)
        print(f"arm_version: {ver.stdout.splitlines()[0]}")
        source = "int add(int a, int b) { return a + b; }\n"
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "add.c"
            obj = Path(td) / "add.o"
            src.write_text(source, encoding="utf-8")
            subprocess.run(
                [arm, "-mcpu=cortex-m3", "-mthumb", "-c", "-o", str(obj), str(src)], check=True
            )
            print(f"arm_compile_ok: {obj.stat().st_size} bytes")
    print(f"qemu-system-arm: {qemu if qemu else 'NOT FOUND (guided)'}")
    if qemu:
        ver = subprocess.run([qemu, "--version"], capture_output=True, text=True, check=True)
        print(f"qemu_version: {ver.stdout.splitlines()[0]}")
        machines = subprocess.run([qemu, "-machine", "help"], capture_output=True, text=True, check=True)
        names = {line.split()[0] for line in machines.stdout.splitlines() if line.strip()}
        wanted = ["lm3s6965evb", "mps2-an385", "netduinoplus2"]
        print("qemu_machines: " + " ".join(f"{m}={'yes' if m in names else 'no'}" for m in wanted))


def first_frame() -> None:
    print("== first radar frame (simulated) ==")
    # 条件：77 GHz FMCW；B=1 GHz、Tc=40 us（与采样窗同长）、Fs=10 MHz、N=400。
    b_hz = 1e9
    tc_s = 40e-6
    fs_hz = 10e6
    n = 400
    slope = b_hz / tc_s
    t = np.arange(n) / fs_hz
    range_m = 12.0

    # 一个实数 beat 信号（余弦）；真实 ADC 还会有 DC offset 与噪声。
    beat = 0.05 + np.cos(2 * np.pi * (2 * slope * range_m / C) * t)
    mag = np.abs(np.fft.rfft(beat, n=n))
    mag[:3] = 0.0  # 避开 DC/极低频泄漏
    peak_bin = int(np.argmax(mag))
    bin_hz = fs_hz / n
    est_range = C * (peak_bin * bin_hz) / (2 * slope)
    print(f"params: B={b_hz/1e9:.1f} GHz Tc={tc_s*1e6:.0f} us Fs={fs_hz/1e6:.0f} MHz N={n}")
    print(f"true_range: {range_m:.2f} m")
    print(f"peak_bin: {peak_bin} range_est: {est_range:.2f} m range_res: {C/(2*b_hz):.2f} m")


def main() -> None:
    probe_python()
    probe_gcc()
    probe_virtual_can()
    probe_optional_tools()
    first_frame()


if __name__ == "__main__":
    main()
