from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, load_model, save_file, save_model
from torch import nn


class Tied(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(2, 2, bias=False)
        self.b = nn.Linear(2, 2, bias=False)
        self.b.weight = self.a.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        linear = nn.Linear(2, 1)
        state = {k: v.detach().clone() for k, v in linear.state_dict().items()}
        path = root / "model.safetensors"
        save_file(state, path, metadata={"format": "pt", "step": "3"})
        loaded = load_file(path)
        print("keys:", sorted(loaded))
        print("shapes:", {k: tuple(v.shape) for k, v in loaded.items()})
        print("all cpu:", all(v.device.type == "cpu" for v in loaded.values()))
        print("equal:", all(torch.equal(loaded[k], state[k]) for k in state))
        with safe_open(path, framework="pt", device="cpu") as handle:
            print("metadata:", sorted(handle.metadata().items()))

        noncontig = torch.arange(6.0).reshape(2, 3).t()
        try:
            save_file({"w": noncontig}, root / "noncontig.safetensors")
        except Exception as exc:
            sentence = str(exc).split(". ")[0] + "."
            print("non-contiguous:", type(exc).__name__, sentence)

        shared = torch.randn(2, 2)
        try:
            save_file({"a": shared, "b": shared}, root / "shared.safetensors")
        except Exception as exc:
            message = next(line.strip() for line in str(exc).splitlines() if line.strip())
            print("shared:", type(exc).__name__, message.split(": [")[0] + ":")

        try:
            save_file({"w": shared}, root / "meta.safetensors", metadata={"step": 3})
        except Exception as exc:
            print("metadata int:", type(exc).__name__, str(exc).splitlines()[0])

        tied = Tied()
        tied_path = root / "tied.safetensors"
        save_model(tied, str(tied_path))
        with safe_open(tied_path, framework="pt", device="cpu") as handle:
            print("save_model keys:", list(handle.keys()), "metadata:", handle.metadata())
        restored = Tied()
        missing, unexpected = load_model(restored, str(tied_path))
        print(
            "restored sharing:",
            restored.a.weight is restored.b.weight,
            "issues:",
            missing,
            unexpected,
        )


if __name__ == "__main__":
    main()
