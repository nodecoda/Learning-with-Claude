#!/usr/bin/env python3
"""Capture a tiny torch.compile graph and inspect Dynamo guards / graph breaks."""
from __future__ import annotations

import torch


class Tiny(torch.nn.Module):
    def forward(self, x):
        return (x * 2 + 1).relu()


def main() -> None:
    torch.manual_seed(0)
    torch._dynamo.reset()
    m = torch.compile(Tiny(), backend="eager")
    x = torch.randn(4)
    print("compiled output:", m(x))

    explanation = torch._dynamo.explain(Tiny())(x)
    print("graph_count:", explanation.graph_count)
    print("graph_break_count:", explanation.graph_break_count)
    print("ops_per_graph:", [[str(op) for op in ops] for ops in explanation.ops_per_graph])
    print("guard_count:", len(explanation.out_guards))
    print("first_guards:", [(g.create_fn.__name__, g.code_list) for g in explanation.out_guards[:4]])


if __name__ == "__main__":
    main()
