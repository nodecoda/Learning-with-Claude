"""Ch 20 雷达采集流水线：内存/带宽估算、分级耗时预算、双缓冲、丢帧策略与时间戳。"""
from __future__ import annotations

import heapq

N_RX, N_SAMPLES, N_CHIRPS, FPS = 4, 256, 64, 20
CHIRP_US = 50
ACQ_US = N_CHIRPS * CHIRP_US
HWA_MHZ = 300
HWA_BFLY_PER_CYCLE = 4


def compute_stages() -> tuple[dict[str, float], float]:
    hwa_bflies_per_us = HWA_MHZ * HWA_BFLY_PER_CYCLE  # 1200 butterflies/us
    range_fft_us = (N_RX * N_CHIRPS * ((N_SAMPLES // 2) * 8) / hwa_bflies_per_us)
    doppler_fft_us = (N_RX * N_SAMPLES * ((N_CHIRPS // 2) * 6) / hwa_bflies_per_us)
    cfar_cells = N_RX * N_SAMPLES * N_CHIRPS
    cfar_us = cfar_cells * 2 / HWA_MHZ  # 2 cycles/cell
    angle_us = 64 * ((8 // 2) * 3) / hwa_bflies_per_us + 5.0  # 64 detections, 8-pt angle FFT
    track_us = 150.0  # CPU: 50 tracks x 3 us association+update
    stages = {
        "range FFT (256x256pt)": range_fft_us,
        "Doppler FFT (1024x64pt)": doppler_fft_us,
        "CFAR (65536 cells)": cfar_us,
        "angle FFT (64 det)": angle_us,
        "tracking (50 tracks)": track_us,
    }
    total = sum(stages.values())
    return stages, total


def print_stage_budget(stages: dict[str, float], total: float) -> None:
    print("== 2. per-frame processing budget (model) ==")
    engine = {"range FFT (256x256pt)": "HWA", "Doppler FFT (1024x64pt)": "HWA", "CFAR (65536 cells)": "HWA", "angle FFT (64 det)": "DSP", "tracking (50 tracks)": "CPU"}
    for name, us in stages.items():
        print(f"  {engine[name]:3s} {name:26s} {us:7.1f} us")
    print(f"  total processing = {total:.1f} us; acquisition = {ACQ_US} us; frame period = {1e6/FPS:.0f} us")
    print(f"  deadline slack (capture end -> next frame start) = {1e6/FPS - ACQ_US - total:.1f} us")


def mem_report(proc_us: float) -> None:
    print("== 1. memory footprint / bandwidth ==")
    adc_b = N_RX * N_SAMPLES * N_CHIRPS * 2
    cube_b = N_RX * N_SAMPLES * N_CHIRPS * 4  # complex int16 (I,Q) 各 2B
    det_b = 64 * 16
    print(f"ADC int16 cube = {adc_b} B ({adc_b/1024:.0f} KiB), complex range/doppler cube = {cube_b} B ({cube_b/1024:.0f} KiB)")
    print(f"double-buffer ADC 2x = {2*adc_b/1024:.0f} KiB; +1 working cube = {(2*adc_b+cube_b)/1024:.0f} KiB; align64={adc_b % 64 == 0 and cube_b % 64 == 0}")
    traffic = adc_b + (adc_b + cube_b) + (2 * cube_b) + (cube_b + det_b) + det_b
    naive = traffic + 2 * (2 * cube_b)  # 两次额外整块拷贝/转置
    print(f"ideal traffic/frame = {traffic/1024:.0f} KiB ({traffic/1024/1024:.2f} MiB), @ {FPS} fps = {traffic*FPS/1e6:.1f} MB/s")
    print(f"with 2 extra cube copies = {naive/1024:.0f} KiB/frame (+{(naive/traffic-1)*100:.0f}%), @ {FPS} fps = {naive*FPS/1e6:.1f} MB/s")
    print(f"in-place Doppler keeps footprint at {cube_b/1024:.0f} KiB but still reads+writes every element")
    print(f"HWA+CPU pipeline utilization = {proc_us/(1e6/FPS)*100:.1f}% of {1e6/FPS:.0f} us frame period")


def simulate(period_ms: float, service_ms: float, n: int, cap: int, policy: str) -> dict[str, float]:
    """离散事件：帧在 capture 完成时 ready，单处理器服务，队列容量 cap。"""
    acq_ms = ACQ_US / 1000.0
    events: list[tuple[float, int, int, float]] = []
    for i in range(n):
        capture_start = i * period_ms
        ready = capture_start + acq_ms
        heapq.heappush(events, (ready, 1, i, capture_start))  # kind 1 = arrival
    queue: list[tuple[float, int, float]] = []
    busy = False
    drops = 0
    lat: list[float] = []
    max_queue = 0
    while events:
        t, kind, fid, cap_start = heapq.heappop(events)
        if kind == 0:  # completion
            lat.append(t - cap_start)
            busy = False
            if queue:
                r, qid, qcap = queue.pop(0)
                heapq.heappush(events, (t + service_ms, 0, qid, qcap))
                busy = True
        else:  # arrival
            if not busy and not queue:
                heapq.heappush(events, (t + service_ms, 0, fid, cap_start))
                busy = True
            else:
                if len(queue) < cap:
                    queue.append((t, fid, cap_start))
                else:
                    drops += 1
                    if policy == "drop_oldest":
                        queue.pop(0)
                        queue.append((t, fid, cap_start))
                max_queue = max(max_queue, len(queue))
    return {
        "drops": drops,
        "avg_lat_ms": sum(lat) / len(lat),
        "max_lat_ms": max(lat),
        "min_lat_ms": min(lat),
        "max_queue": max_queue,
        "done": len(lat),
    }


def main() -> None:
    stages, proc_us = compute_stages()
    mem_report(proc_us)
    print_stage_budget(stages, proc_us)

    print("\n== 3. overload & drop policy (queue cap=1) ==")
    cpu_proc_ms = sum(v for k, v in stages.items() if "tracking" not in k) / 1000 * 20 + stages["tracking (50 tracks)"] / 1000
    cases = [
        ("20 fps  HWA", 50.0, proc_us / 1000, 1, "drop_oldest"),
        ("50 fps  HWA", 20.0, proc_us / 1000, 1, "drop_oldest"),
        ("100 fps HWA", 10.0, proc_us / 1000, 1, "drop_oldest"),
        ("100 fps CPU-only", 10.0, cpu_proc_ms, 1, "drop_oldest"),
        ("100 fps CPU-only", 10.0, cpu_proc_ms, 1, "drop_newest"),
        ("100 fps CPU-only", 10.0, cpu_proc_ms, 64, "drop_oldest"),
    ]
    print(f"CPU-only service time model = HWA stages x20 + tracking = {cpu_proc_ms:.1f} ms")
    for name, period, service, cap, policy in cases:
        r = simulate(period, service, 50, cap, policy)
        print(f"{name:18s} period={period:4.0f}ms service={service:5.1f}ms cap={cap:<2d} {policy:12s} -> done={r['done']:2.0f} drops={r['drops']:2.0f} lat avg/max={r['avg_lat_ms']:5.1f}/{r['max_lat_ms']:5.1f} ms maxq={r['max_queue']}")

    print("\n== 4. ping-pong buffers and timestamp ==")
    print(f"frame N  : capture 0..{ACQ_US} us -> bufA ; process {ACQ_US}..{ACQ_US+proc_us:.0f} us (timestamp = capture start 0 us)")
    print(f"frame N+1: capture 50000..{50000+ACQ_US} us -> bufB ; process {50000+ACQ_US}..{50000+ACQ_US+proc_us:.0f} us")
    print(f"end-of-processing timestamp on frame N would be {ACQ_US+proc_us:.0f} us late; with 3 queued frames at 100 fps +{3*10:.0f} ms more")
    print(f"consumer age = now - capture_ts; use capture_start latched by hardware at chirp 0")


if __name__ == "__main__":
    main()
