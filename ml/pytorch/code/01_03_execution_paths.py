import tempfile
from pathlib import Path

import torch


class ScaleAdd(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 + 1.0


def main() -> None:
    x = torch.tensor([1.0, 2.0, 3.0])
    model = ScaleAdd()

    eager = model(x)
    compiled = torch.compile(model)(x)
    print("eager:", eager.tolist())
    print("compiled:", compiled.tolist())
    print("equal:", torch.equal(eager, compiled))

    ep = torch.export.export(model, (x,))
    print("exported type:", type(ep).__name__)
    print("graph nodes:", [node.op for node in ep.graph.nodes])
    print(
        "call targets:",
        [str(node.target) for node in ep.graph.nodes if node.op == "call_function"],
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scale_add.pt2"
        torch.export.save(ep, path)
        loaded = torch.export.load(path)
        print("reloaded type:", type(loaded).__name__)
        print("reloaded output:", loaded.module()(x).tolist())

    print(
        "jit trace/script exposed:",
        hasattr(torch.jit, "trace"),
        hasattr(torch.jit, "script"),
    )


if __name__ == "__main__":
    main()
