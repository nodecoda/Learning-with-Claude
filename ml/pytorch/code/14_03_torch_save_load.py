from __future__ import annotations

import re
import tempfile
from pathlib import Path

import torch
from torch import nn


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def clean_lines(exc: Exception) -> list[str]:
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(exc))
    return [line.strip() for line in text.splitlines() if line.strip()]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        full_model = root / "full.pt"
        torch.save(Net(), full_model)
        try:
            torch.load(full_model)
        except Exception as exc:
            lines = clean_lines(exc)
            reason = next(line for line in lines if "Unsupported global" in line)
            print("default full-model load:", type(exc).__name__, lines[0])
            print("reason:", reason.split("Please use")[0].strip())

        loaded_model = torch.load(full_model, weights_only=False)
        print("weights_only=False:", type(loaded_model).__name__)

        checkpoint = root / "checkpoint.pt"
        net = Net()
        torch.save({"model": net.state_dict(), "epoch": 3}, checkpoint)
        loaded = torch.load(checkpoint)
        print("checkpoint keys:", list(loaded), "epoch:", loaded["epoch"])
        print("default tensor device:", loaded["model"]["lin.weight"].device.type)

        on_meta = torch.load(checkpoint, map_location="meta")
        print("map_location meta:", on_meta["model"]["lin.weight"].device.type)
        on_cpu = torch.load(checkpoint, map_location="cpu")
        print("map_location cpu:", on_cpu["model"]["lin.weight"].device.type)


if __name__ == "__main__":
    main()
