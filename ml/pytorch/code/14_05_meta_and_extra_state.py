from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import torch
from torch import nn


class Extra(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 1)
        self.epoch = 0

    def get_extra_state(self) -> dict[str, object]:
        return {"epoch": self.epoch, "tag": "v1"}

    def set_extra_state(self, state: dict[str, object]) -> None:
        self.epoch = int(state["epoch"])
        self.tag = str(state["tag"])


def main() -> None:
    with torch.device("meta"):
        meta_net = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    print(
        "meta params:",
        [(n, tuple(p.shape), p.device.type) for n, p in meta_net.named_parameters()],
    )
    with torch.device("meta"):
        x_meta = torch.empty(2, 3, device="meta")
        y_meta = meta_net(x_meta)
    print("meta forward:", tuple(y_meta.shape), y_meta.device.type)
    try:
        meta_net[0].weight.detach().numpy()
    except Exception as exc:
        print("meta numpy:", type(exc).__name__, str(exc).splitlines()[0])

    source = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    state = source.state_dict()
    meta_net.to_empty(device="cpu")
    print(
        "after to_empty:",
        meta_net[0].weight.device.type,
        tuple(meta_net[0].weight.shape),
    )
    meta_net.load_state_dict(state)
    print("to_empty+load matches:", torch.equal(meta_net[0].weight, source[0].weight))

    with torch.device("meta"):
        meta_copy = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        meta_copy.load_state_dict(state)
    print(
        "default load warnings:",
        len(caught),
        "still meta:",
        meta_copy[0].weight.device.type,
    )
    print("warning sample:", str(caught[0].message).split(" (Did")[0])
    meta_copy.load_state_dict(state, assign=True)
    print(
        "assign=True:",
        meta_copy[0].weight.device.type,
        "matches:",
        torch.equal(meta_copy[0].weight, source[0].weight),
    )

    extra = Extra()
    extra.epoch = 7
    extra_state = extra.state_dict()
    print("extra keys:", list(extra_state), "value:", extra_state["_extra_state"])
    restored = Extra()
    restored.load_state_dict(extra_state)
    print("restored extra:", restored.epoch, restored.tag)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "extra.pt"
        torch.save(extra_state, path)
        loaded_state = torch.load(path)
        saved = Extra()
        saved.load_state_dict(loaded_state)
        print("torch.save extra:", saved.epoch, saved.tag)


if __name__ == "__main__":
    main()
