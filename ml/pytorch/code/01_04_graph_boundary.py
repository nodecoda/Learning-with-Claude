import contextlib
import io

import torch


class DataBranch(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum().item() > 0:
            return x + 1.0
        return x - 1.0


def main() -> None:
    x = torch.tensor([-1.0, 2.0])
    model = DataBranch()

    with contextlib.redirect_stderr(io.StringIO()):
        explanation = torch._dynamo.explain(model)(x)
    print("eager:", model(x).tolist())
    print("explain graphs:", explanation.graph_count)
    print("explain graph breaks:", explanation.graph_break_count)
    print("break reason:", explanation.break_reasons[0].reason.splitlines()[0])

    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            torch.export.export(model, (x,))
    except Exception as exc:
        first_line = str(exc).splitlines()[0] if str(exc) else ""
        print("export error:", type(exc).__name__)
        print("export message:", first_line)


if __name__ == "__main__":
    main()
