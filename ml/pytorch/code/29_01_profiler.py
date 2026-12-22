"""Ch 29 — torch.profiler：schedule、shape/memory 记录、表格与 chrome trace。

用法：
    /data/Learning-with-Claude/.scratch/pytorch-env/bin/python ml/pytorch/code/29_01_profiler.py
"""
from __future__ import annotations

import json
import os
import tempfile

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule


def main() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 16)).eval()
    x = torch.randn(32, 64)

    print("supported_activities:", torch.profiler.supported_activities())

    def step() -> torch.Tensor:
        with torch.inference_mode(), record_function("inference_step"):
            y = model(x)
            return (y * 2).sum()

    with tempfile.TemporaryDirectory() as tmpdir:
        trace_path = os.path.join(tmpdir, "chrome_trace.json")
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            profile_memory=True,
            schedule=schedule(wait=1, warmup=1, active=2, repeat=1),
        ) as prof:
            for _ in range(6):
                step()
                prof.step()

        averages = prof.key_averages()
        print("key_averages events:", len(averages))
        print("op call counts:")
        for evt in sorted(averages, key=lambda e: e.key):
            if evt.key.startswith("aten::") or evt.key == "inference_step":
                print(f"  {evt.key:22s} count={evt.count}")

        table = prof.key_averages(group_by_input_shape=True).table(
            sort_by="cpu_time_total", row_limit=10
        )
        print(table)

        prof.export_chrome_trace(trace_path)
        print("chrome trace bytes:", os.path.getsize(trace_path))
        with open(trace_path) as f:
            data = json.load(f)
        events = data["traceEvents"]
        cpu_ops = [e for e in events if e.get("cat") == "cpu_op"]
        print("trace keys:", sorted(data.keys()))
        print("trace events:", len(events), "cpu_op events:", len(cpu_ops))
        print("first cpu_op:", cpu_ops[0]["name"])


if __name__ == "__main__":
    main()
