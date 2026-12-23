"""Practice A 测试：Python 参考实现 + C Q15 定点实现（>=6 个测试）。

跑法：
    .scratch/radar-env/bin/python -m pytest embedded/mmwave_radar/code/practice_a_test.py -v
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import practice_a_radar as radar  # noqa: E402

FIXED_C = CODE_DIR / "practice_a_fixed.c"
DEFAULT_PFA = radar.DEFAULT_PFA


# ---------------------------------------------------------------- helpers
def _scenario_frame(name: str, *, seed: int = radar.DEFAULT_SEED, amplitude_scale: float = 1.0) -> np.ndarray:
    targets = [
        radar.Target(t.range_m, t.velocity_mps, t.angle_deg, t.amplitude * amplitude_scale)
        for t in radar.scenario_targets(name)
    ]
    return radar.simulate_frame(targets, seed=seed)


def _parse_dets(text: str) -> list[dict]:
    dets: list[dict] = []
    for line in text.splitlines():
        if not line.startswith("DET "):
            continue
        row: dict = {}
        for tok in line.split()[1:]:
            key, val = tok.split("=", 1)
            row[key] = int(val) if key in ("r_bin", "d_bin") else float(val)
        dets.append(row)
    return dets


def _match_by_range(dets: list[dict], expected_range: float) -> dict:
    return min(dets, key=lambda d: abs(d["range_m"] - expected_range))


@pytest.fixture(scope="module")
def fixed_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("practice_a_fixed") / "practice_a_fixed"
    proc = subprocess.run(
        ["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-o", str(out), str(FIXED_C), "-lm"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"gcc failed:\n{proc.stderr}"
    assert out.exists()
    return out


def _run_fixed(fixed_bin: Path, frame: np.ndarray, tmp_path: Path, pfa: float = DEFAULT_PFA) -> tuple[str, list[dict]]:
    bin_path = tmp_path / "frame_q15.bin"
    radar.export_fixed_input(frame, bin_path)
    proc = subprocess.run(
        [str(fixed_bin), str(bin_path), f"{pfa:.12g}"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"fixed binary failed:\n{proc.stderr}"
    return proc.stdout, _parse_dets(proc.stdout)


# ---------------------------------------------------------------- tests
def test_single_target_range_velocity_angle() -> None:
    frame = _scenario_frame("single")
    dets = radar.detect(frame)
    assert len(dets) == 1, dets
    det = dets[0]
    assert abs(det["range_m"] - 9.0) < 0.25
    assert abs(det["velocity_mps"] - 7.0) < 0.4
    assert abs(det["angle_deg"] - 12.0) < 2.0
    assert det["snr_db"] > 30.0


def test_two_target_range_resolution() -> None:
    frame = _scenario_frame("dual")
    dets = radar.detect(frame)
    assert len(dets) == 2, dets
    d1 = _match_by_range(dets, 8.0)
    d2 = _match_by_range(dets, 9.2)
    assert d1 is not d2
    assert abs(d1["range_m"] - 8.0) < 0.25
    assert abs(d2["range_m"] - 9.2) < 0.25
    assert abs(d1["angle_deg"] - (-15.0)) < 2.0
    assert abs(d2["angle_deg"] - 18.0) < 2.0
    # 两个目标都在同一速度 bin，靠距离维分开；间距应大于一个距离分辨率 cell
    assert d2["range_m"] - d1["range_m"] > radar.RANGE_BIN_M
    assert abs(d1["velocity_mps"] - 4.0) < 0.4
    assert abs(d2["velocity_mps"] - 4.0) < 0.4


def test_velocity_sign_convention() -> None:
    frame = _scenario_frame("velocity")
    dets = radar.detect(frame)
    assert len(dets) == 2, dets
    receding = _match_by_range(dets, 10.0)
    approaching = _match_by_range(dets, 18.0)
    assert abs(receding["velocity_mps"] - 8.0) < 0.5
    assert receding["velocity_mps"] > 0.0
    assert abs(approaching["velocity_mps"] - (-5.0)) < 0.5
    assert approaching["velocity_mps"] < 0.0
    assert abs(receding["angle_deg"] - (-10.0)) < 2.0
    assert abs(approaching["angle_deg"] - 15.0) < 2.0


def test_velocity_aliasing_beyond_vmax() -> None:
    vmax = radar.V_MAX_MPS
    v_true = 30.0
    assert v_true > vmax  # 超过单 TX 无模糊速度
    expected_alias = ((v_true + vmax) % (2.0 * vmax)) - vmax
    frame = _scenario_frame("alias")
    dets = radar.detect(frame)
    assert len(dets) == 1, dets
    det = dets[0]
    assert abs(det["range_m"] - 12.0) < 0.25
    assert abs(det["velocity_mps"] - expected_alias) < 1.0
    assert det["velocity_mps"] < 0.0  # 30 m/s 折到负速度半边


def test_cfar_false_alarm_and_missed_detection_boundary() -> None:
    # 1) 纯噪声：在 10 帧上统计 CFAR 虚警，远低于目标 Pfa 的宽松上界
    pfa = 1e-3
    R, D = radar.R_BINS, radar.N_CHIRP
    valid_cells = (R - 2 * radar.CFAR_GUARD[0] - 2 * radar.CFAR_TRAIN[0]) * (
        D - 2 * radar.CFAR_GUARD[1] - 2 * radar.CFAR_TRAIN[1]
    )
    rng = np.random.default_rng(2024)
    total_fa = 0
    total_cells = 0
    for _ in range(20):
        z = (rng.normal(size=(R, D)) + 1j * rng.normal(size=(R, D))) / math.sqrt(2.0)
        power = np.abs(z) ** 2
        det, _, _ = radar.cfar_2d_ca(power, pfa=pfa)
        total_fa += int(det.sum())
        total_cells += det[6:-6, 8:-8].size
    measured_pfa = total_fa / total_cells
    assert total_cells == 20 * valid_cells
    assert 0.4 * pfa < measured_pfa < 2.5 * pfa, (measured_pfa, pfa)

    # 2) 固定阈值边界：同一噪声底上，略高于门限的 cell 检出，略低于门限的漏检
    alpha = radar.cfar_alpha(pfa)
    flat = np.ones((R, D), dtype=float)
    flat[40, 20] = alpha * 1.10
    flat[90, 40] = alpha * 0.90
    det, _, _ = radar.cfar_2d_ca(flat, pfa=pfa)
    assert bool(det[40, 20]) is True
    assert bool(det[90, 40]) is False

    # 3) 端到端：noise-only 无检测；弱目标漏检；强目标检出
    assert radar.detect(_scenario_frame("noise")) == []
    assert radar.detect(_scenario_frame("weak")) == []
    strong = radar.detect(_scenario_frame("single"))
    assert len(strong) == 1


def test_fixed_vs_float_error(fixed_bin: Path, tmp_path: Path) -> None:
    for name in ("single", "dual", "demo", "velocity", "alias"):
        frame = _scenario_frame(name)
        ref = radar.detect(frame)
        _stdout, got = _run_fixed(fixed_bin, frame, tmp_path)
        assert len(got) == len(ref), f"{name}: fixed={got} float={ref}"
        for f in ref:
            c = min(got, key=lambda d: abs(d["range_m"] - f["range_m"]))
            assert abs(c["range_m"] - f["range_m"]) < 0.05, (name, c, f)
            assert abs(c["velocity_mps"] - f["velocity_mps"]) < 0.10, (name, c, f)
            assert abs(c["angle_deg"] - f["angle_deg"]) < 0.50, (name, c, f)
            assert abs(c["snr_db"] - f["snr_db"]) < 0.50, (name, c, f)


def test_fixed_saturation_and_overflow(fixed_bin: Path, tmp_path: Path) -> None:
    # 1) 定点基础算子自检：饱和、舍入、int32 钳位
    proc = subprocess.run([str(fixed_bin), "--selftest"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout.strip()
    assert "PASS" in out
    assert "sat_add=32767" in out
    assert "sat_sub=-32768" in out
    assert "sat_mul=32767" in out
    assert "sat32=2147483647" in out

    # 2) 满量程输入：DC 与 Nyquist 交替都不应崩溃/无限循环/输出非有限值
    full_dc = np.full((radar.N_RX, radar.N_CHIRP, radar.N_RANGE), 32767.0 / 32767.0)
    stdout, dets = _run_fixed(fixed_bin, full_dc, tmp_path)
    assert "FRAME mode=fixed_q15" in stdout
    assert dets == []

    altern = np.ones((radar.N_RX, radar.N_CHIRP, radar.N_RANGE), dtype=float)
    altern[:, :, 1::2] = -32768.0 / 32767.0
    stdout, dets = _run_fixed(fixed_bin, altern, tmp_path)
    assert "FRAME mode=fixed_q15" in stdout
    for d in dets:
        for key in ("range_m", "velocity_mps", "angle_deg", "snr_db"):
            assert math.isfinite(d[key])
