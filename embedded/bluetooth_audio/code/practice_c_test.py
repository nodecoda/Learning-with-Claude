from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from practice_c_audio import (
    FRAME_N, decode_frame, encode_frame, jitter_playout, make_signal,
    run_pipeline, simulate_channel, snr_db,
)


def test_frame_size_and_codec_roundtrip() -> None:
    x = make_signal(1)[:FRAME_N]
    payload = encode_frame(x)
    assert len(payload) == FRAME_N // 2
    y = decode_frame(payload)
    assert len(y) == FRAME_N
    assert snr_db(x, y) > 10.0


def test_channel_simulation_drops_and_reorders() -> None:
    frames = [make_signal(1)[:FRAME_N] for _ in range(10)]
    arrivals = simulate_channel(frames, drop={1, 4}, jitter=[0, 1])
    assert len(arrivals) == 8
    assert {seq for _, seq, _ in arrivals} == {0, 2, 3, 5, 6, 7, 8, 9}
    assert any(arrival == seq + 1 for arrival, seq, _ in arrivals)


def test_plc_modes_fill_gaps() -> None:
    frames = [make_signal(1)[:FRAME_N] for _ in range(4)]
    arrivals = simulate_channel(frames, drop={1, 3}, jitter=[0])
    y_zero, u0 = jitter_playout(arrivals, 4, depth=2, mode="zero")
    y_fade, u1 = jitter_playout(arrivals, 4, depth=2, mode="fade")
    assert u0 == 2 and u1 == 2
    assert len(y_zero) == 4 * FRAME_N and len(y_fade) == 4 * FRAME_N


def test_pipeline_metrics() -> None:
    r = run_pipeline({2, 10})
    assert r["frames"] == 25
    assert r["pcm_bytes"] == 25 * FRAME_N * 2
    assert r["adpcm_bytes"] == 25 * FRAME_N // 2
    assert r["underruns"] == 2
    assert r["latency_ms"] == 80
    assert r["fade_snr"] > 8.0
    assert r["codec_snr"] > 10.0


def test_deterministic() -> None:
    assert run_pipeline() == run_pipeline()


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
