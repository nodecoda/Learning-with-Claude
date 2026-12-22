"""Ch 22 实测 2：graph break 的常见来源、fullgraph 报错与 torch.compiler.disable。

运行（仓库根目录）：
    .scratch/pytorch-env/bin/python ml/pytorch/code/22_02_graph_breaks.py
"""

import logging

import torch

# 屏蔽 Tensor.item() 的重复 warning 日志，break 原因仍从 explain 读取
logging.getLogger("torch._dynamo.variables.tensor").setLevel(logging.ERROR)


def describe(name, fn, *args):
    ex = torch._dynamo.explain(fn)(*args)
    print(f"[explain] {name}: graphs={ex.graph_count} breaks={ex.graph_break_count}")
    print(f"          ops={ex.ops_per_graph}")
    for reason in ex.break_reasons[:1]:
        first = str(reason.reason).splitlines()[0]
        print(f"          reason={first}")
    return ex


def fullgraph_result(name, fn, *args):
    try:
        out = torch.compile(fn, fullgraph=True)(*args)
        print(f"[fullgraph] {name}: OK shape={tuple(out.shape)}")
    except Exception as exc:  # noqa: BLE001 - 故意展示真实异常类型
        first = str(exc).splitlines()[0]
        print(f"[fullgraph] {name}: {type(exc).__name__}: {first}")


def main():
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    print("config defaults: capture_scalar_outputs=",
          torch._dynamo.config.capture_scalar_outputs,
          "trace_numpy=", torch._dynamo.config.trace_numpy)

    # 1) Tensor.item()：非 fullgraph 默认按 scalar 输出 graph break
    def f_item(t):
        scale = t.sum().item()
        return t * scale

    describe("item", f_item, x)
    fullgraph_result("item", f_item, x)

    # 2) 打开 capture_scalar_outputs 后，非 fullgraph 也能单图捕获
    old_capture = torch._dynamo.config.capture_scalar_outputs
    try:
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.reset()
        describe("item+capture_scalar_outputs", f_item, x)
    finally:
        torch._dynamo.config.capture_scalar_outputs = old_capture
        torch._dynamo.reset()

    # 3) 数据相关 if：Tensor 比较结果参与 Python 分支
    def f_if(t):
        if t.sum() > 0:
            return t * 2.0
        return t * -2.0

    describe("data-dependent if", f_if, x)
    fullgraph_result("data-dependent if", f_if, x)

    # 4) print：2.16 非 fullgraph 下副作用不切图；fullgraph 直接拒绝
    def f_print(t):
        print("  (print side effect ran)")
        return t * 2.0

    describe("print", f_print, x)
    fullgraph_result("print", f_print, x)

    # 5) .numpy()：2.16 默认 trace_numpy=True，可进图
    def f_numpy(t):
        return torch.from_numpy(t.detach().numpy() * 2.0)

    describe("numpy (default trace_numpy=True)", f_numpy, x)
    fullgraph_result("numpy (default)", f_numpy, x)

    old_numpy = torch._dynamo.config.trace_numpy
    try:
        torch._dynamo.config.trace_numpy = False
        torch._dynamo.reset()
        describe("numpy (trace_numpy=False)", f_numpy, x)
    finally:
        torch._dynamo.config.trace_numpy = old_numpy
        torch._dynamo.reset()

    # 6) torch.compiler.disable：被标记函数保持 eager，其余部分仍可成图
    @torch.compiler.disable
    def blocked(t):
        print("  blocked() ran outside the graph")
        return t * 3.0

    def f_disabled(t):
        return blocked(t) + 1.0

    graphs = []

    def count_backend(gm, example_inputs):
        graphs.append([node.name for node in gm.graph.nodes])
        return gm.forward

    torch._dynamo.reset()
    cf = torch.compile(f_disabled, backend=count_backend)
    y = cf(x)
    print("[disable] backend calls:", len(graphs), "graph nodes:", graphs[0])
    print("[disable] matches eager:", torch.allclose(y, f_disabled(x)))


if __name__ == "__main__":
    main()
