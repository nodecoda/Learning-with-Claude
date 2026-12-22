"""Ch 22 实测 3：自定义 backend 接口、aot_eager、动态形状重编译与错误返回。"""

import torch


def main():
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    w = torch.randn(3, 8)

    def f(x, w):
        return torch.relu(x @ w.t() + 1.0)

    # 1) 自定义 backend：Dynamo 把 FX GraphModule 交给你，返回可调用对象
    seen = []

    def my_backend(gm, example_inputs):
        seen.append((len(list(gm.graph.nodes)), tuple(type(t).__name__ for t in example_inputs)))
        for node in gm.graph.nodes:
            print(f"  node: {node.op:14s} {node.name:12s} target={node.target}")
        return gm.forward

    torch._dynamo.reset()
    cf = torch.compile(f, backend=my_backend)
    out = cf(x, w)
    print("custom backend calls:", len(seen), "example input types:", seen[0][1])
    print("custom backend matches eager:", torch.allclose(out, f(x, w)))

    # 2) aot_eager：走 AOTAutograd，但不进 Inductor；验证前向与梯度
    xr = torch.randn(4, 8, requires_grad=True)
    wr = torch.randn(3, 8, requires_grad=True)
    aot = torch.compile(f, backend="aot_eager")
    y_aot = aot(xr, wr)
    y_eager = f(xr, wr)
    g_aot = torch.autograd.grad(y_aot.sum(), (xr, wr))
    g_eager = torch.autograd.grad(y_eager.sum(), (xr, wr))
    print("aot_eager forward close:", torch.allclose(y_aot, y_eager))
    print("aot_eager grads close:", all(torch.allclose(a, b) for a, b in zip(g_aot, g_eager)))

    # 3) dynamic=False / True / None 的重编译次数
    def run_dynamic(dynamic):
        torch._dynamo.reset()
        compiled_inputs = []

        def counting_backend(gm, example_inputs):
            input_types = tuple(type(t).__name__ for t in example_inputs)
            tensor_shapes = [
                tuple(int(d) for d in t.shape)
                for t in example_inputs
                if hasattr(t, "shape")
            ]
            compiled_inputs.append((input_types, tensor_shapes))
            return gm.forward

        def g(t):
            return torch.relu(t @ t.t() + 1.0)

        compiled_g = torch.compile(g, backend=counting_backend, dynamic=dynamic)
        for shape in [(4, 8), (4, 8), (8, 8), (4, 8), (16, 8)]:
            compiled_g(torch.randn(*shape))
        print(f"dynamic={dynamic}: compile calls={len(compiled_inputs)} inputs={compiled_inputs}")

    for flag in (False, True, None):
        run_dynamic(flag)

    # 4) backend 返回非 callable 的真实错误
    torch._dynamo.reset()
    try:
        bad = torch.compile(f, backend=lambda gm, example_inputs: 42)
        bad(x, w)
    except Exception as exc:  # noqa: BLE001
        lines = [line for line in str(exc).splitlines() if line.strip()]
        print("bad backend error:", type(exc).__name__, "|", " | ".join(lines[:2]))


if __name__ == "__main__":
    main()
